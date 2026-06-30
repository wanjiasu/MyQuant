"""简洁的择时回测工具。

输入为已经包含买卖信号的 `DataFrame`，输出为回测汇总、明细交易和指标结果。
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Callable, Optional, List

class StrategyBacktest:
    """基于日频信号执行单标的多空外的空仓/满仓择时回测。"""

    def __init__(
        self,
        annual_trading_days: int = 252,
        fee_rate: float = 0.0,
        slippage_rate: float = 0.0,
        close_on_end: bool = True,
        risk_free_rate: float = 0.0,
    ):
        self.annual_trading_days = annual_trading_days
        self.fee_rate = fee_rate
        self.slippage_rate = slippage_rate
        self.close_on_end = close_on_end
        self.risk_free_rate = risk_free_rate
    
    def backtest(
        self,
        df_with_signals: pd.DataFrame,
        *,
        strategy_name: Optional[str] = None,
        return_full: bool = False,
    ) -> Dict[str, Any]:
        """执行回测。

        约定:
        - `signal=1` 表示当日发出买入信号，目标仓位切换为满仓。
        - `signal=-1` 表示当日发出卖出信号，目标仓位切换为空仓。
        - `signal=0` 表示沿用上一期仓位。
        """
        df = df_with_signals.copy()

        required_fields = ['trade_date', 'close', 'pct_chg', 'signal']
        for field in required_fields:
            if field not in df.columns:
                raise ValueError(f"DataFrame必须包含{field}字段")

        if len(df) == 0:
            raise ValueError("DataFrame为空，无法回测")

        # 统一字段类型，避免后续计算被字符串或脏数据污染。
        df = df.sort_values('trade_date').reset_index(drop=True)
        df['trade_date'] = pd.to_datetime(df['trade_date'], errors='raise')
        df['close'] = pd.to_numeric(df['close'], errors='raise')
        df['pct_chg'] = pd.to_numeric(df['pct_chg'], errors='raise')
        df['signal'] = pd.to_numeric(df['signal'], errors='raise').fillna(0).astype(int)
        invalid_signals = set(df['signal'].unique()) - {-1, 0, 1}
        if invalid_signals:
            raise ValueError(f"signal只能包含-1/0/1，发现: {sorted(invalid_signals)}")

        # 信号转换成目标仓位，再以前值填充形成持仓序列。
        desired_position = pd.Series(np.nan, index=df.index, dtype='float64')
        desired_position[df['signal'] == 1] = 1.0
        desired_position[df['signal'] == -1] = 0.0
        df['position'] = desired_position.ffill().fillna(0.0).astype(int)

        # 当日收益由前一日收盘后的持仓决定，换仓成本在调仓当日一次性扣除。
        df['returns'] = df['pct_chg'] / 100
        prev_position = df['position'].shift(1).fillna(0).astype(int)
        df['turnover'] = (df['position'] - prev_position).abs()
        costs = df['turnover'] * (self.fee_rate + self.slippage_rate)
        df['strategy_returns'] = df['returns'] * prev_position - costs

        trades = self._get_trade_list(df)
        trades_df = pd.DataFrame(trades)
        metrics = self._calculate_metrics(df, trades_df, strategy_name=strategy_name)
        summary = self._format_metrics(metrics)

        if return_full:
            return {
                'summary': summary,
                'metrics': metrics,
                'trades': trades_df,
                'daily': df,
            }

        return summary

    def evaluate(
        self,
        df: pd.DataFrame,
        indicators: Dict[str, Callable[..., pd.DataFrame]],
        *,
        param_grid: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        split_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """批量评估多个信号函数，并可按时间切分样本内/样本外结果。"""
        df_base = df.copy()
        df_base['trade_date'] = pd.to_datetime(df_base['trade_date'], errors='raise')
        df_base = df_base.sort_values('trade_date').reset_index(drop=True)

        grid = param_grid or {}
        rows: List[Dict[str, Any]] = []

        for name, fn in indicators.items():
            params_list = grid.get(name, [{}])
            for params in params_list:
                df_signal = self._apply_indicator(fn, df_base, params)
                full = self.backtest(df_signal, strategy_name=name, return_full=True)
                row = self._row_from_full_result(name=name, params=params, tag='ALL', full=full)
                rows.append(row)

                if split_date is not None:
                    # `split_date` 之前视为样本内，之后视为样本外。
                    split_ts = pd.to_datetime(split_date)
                    left = df_signal[df_signal['trade_date'] < split_ts].reset_index(drop=True)
                    right = df_signal[df_signal['trade_date'] >= split_ts].reset_index(drop=True)
                    if len(left) > 0:
                        full_left = self.backtest(left, strategy_name=name, return_full=True)
                        rows.append(self._row_from_full_result(name=name, params=params, tag='IS', full=full_left))
                    if len(right) > 0:
                        full_right = self.backtest(right, strategy_name=name, return_full=True)
                        rows.append(self._row_from_full_result(name=name, params=params, tag='OOS', full=full_right))

        return pd.DataFrame(rows)

    def _apply_indicator(
        self,
        fn: Callable[..., pd.DataFrame],
        df: pd.DataFrame,
        params: Dict[str, Any],
    ) -> pd.DataFrame:
        """执行外部指标函数，兼容不接收参数的简单函数。"""
        df_input = df.copy()
        try:
            df_out = fn(df_input, **params)
        except TypeError:
            df_out = fn(df_input)
        return df_out

    def _row_from_full_result(
        self,
        *,
        name: str,
        params: Dict[str, Any],
        tag: str,
        full: Dict[str, Any],
    ) -> Dict[str, Any]:
        """把完整回测结果压平成适合比较和导出的单行记录。"""
        metrics = full['metrics']
        daily = full['daily']
        signal = daily['signal']
        buys = int((signal == 1).sum())
        sells = int((signal == -1).sum())
        nonzero = int((signal != 0).sum())

        row: Dict[str, Any] = {}
        row['名称'] = name
        row['分段'] = tag
        row['参数'] = params
        row['买入信号天数'] = buys
        row['卖出信号天数'] = sells
        row['信号天数'] = nonzero

        for k, v in metrics.items():
            row[k] = v
        return row
    
    def _get_trade_list(self, df: pd.DataFrame) -> list:
        """根据仓位变化提取成交区间。

        这里的开平仓价格都使用信号所在行的收盘价，适合做日频近似回测。
        """
        trades = []
        entry_price = None
        entry_date = None

        for i in range(len(df)):
            if entry_price is None and df.iloc[i]['position'] == 1:
                entry_price = float(df.iloc[i]['close'])
                entry_date = df.iloc[i]['trade_date']
            elif entry_price is not None and df.iloc[i]['position'] == 0:
                exit_price = float(df.iloc[i]['close'])
                exit_date = df.iloc[i]['trade_date']
                trade_return = (exit_price - entry_price) / entry_price
                trades.append(
                    {
                        'entry_date': entry_date,
                        'exit_date': exit_date,
                        'return': float(trade_return),
                        'holding_days': int((exit_date - entry_date).days),
                    }
                )
                entry_price = None
                entry_date = None

        if self.close_on_end and entry_price is not None:
            # 如果回测结束时仍持仓，则按最后一个收盘价强制平仓。
            exit_price = float(df.iloc[-1]['close'])
            exit_date = df.iloc[-1]['trade_date']
            trade_return = (exit_price - entry_price) / entry_price
            trades.append(
                {
                    'entry_date': entry_date,
                    'exit_date': exit_date,
                    'return': float(trade_return),
                    'holding_days': int((exit_date - entry_date).days),
                }
            )

        return trades
    
    def _calculate_metrics(
        self,
        df: pd.DataFrame,
        trades_df: pd.DataFrame,
        *,
        strategy_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """按常见量化口径计算回测指标。"""
        strategy_returns = df['strategy_returns'].fillna(0.0)
        benchmark_returns = df['returns'].fillna(0.0)
        total_trades = len(trades_df)

        if total_trades == 0:
            win_trades = 0
            loss_trades = 0
            holding_win_rate = 0.0
            avg_win = 0.0
            avg_loss = 0.0
            odds = 0.0
        else:
            winning_trades = trades_df[trades_df['return'] > 0]
            losing_trades = trades_df[trades_df['return'] < 0]
            win_trades = int((trades_df['return'] > 0).sum())
            loss_trades = int((trades_df['return'] < 0).sum())
            holding_win_rate = win_trades / total_trades
            avg_win = float(winning_trades['return'].mean()) if len(winning_trades) > 0 else 0.0
            avg_loss = float(losing_trades['return'].mean()) if len(losing_trades) > 0 else 0.0
            odds = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0

        # 策略净值与基准净值都从 1.0 起算。
        equity_curve = (1.0 + strategy_returns).cumprod()
        benchmark_curve = (1.0 + benchmark_returns).cumprod()
        cumulative_return = float(equity_curve.iloc[-1] - 1.0)
        benchmark_cumulative_return = float(benchmark_curve.iloc[-1] - 1.0)

        years = len(df) / float(self.annual_trading_days)
        annual_return = (1.0 + cumulative_return) ** (1.0 / years) - 1.0 if years > 0 else 0.0
        benchmark_annual_return = (1.0 + benchmark_cumulative_return) ** (1.0 / years) - 1.0 if years > 0 else 0.0
        annual_excess_return = float(annual_return - benchmark_annual_return)

        daily_std = strategy_returns.std(ddof=0)
        annual_volatility = float(daily_std * np.sqrt(self.annual_trading_days))
        rf_daily = (1.0 + self.risk_free_rate) ** (1.0 / self.annual_trading_days) - 1.0
        daily_excess = strategy_returns - rf_daily
        sharpe_ratio = float(daily_excess.mean() / daily_std * np.sqrt(self.annual_trading_days)) if daily_std != 0 else 0.0

        # 回撤按净值相对历史最高点的跌幅计算，并转成正值输出。
        rolling_max = equity_curve.cummax()
        drawdown = equity_curve / rolling_max - 1.0
        max_drawdown = float(abs(drawdown.min()))

        annual_turnover_count = float(df['turnover'].sum() / years) if years > 0 else 0.0

        return {
            '策略名称': strategy_name or '',
            '择时周期': f"{df['trade_date'].iloc[0]} - {df['trade_date'].iloc[-1]}",
            '交易次数': int(total_trades),
            '盈利次数': int(win_trades),
            '亏损次数': int(loss_trades),
            '累计收益率': float(cumulative_return),
            '基准累计收益率': float(benchmark_cumulative_return),
            '年化收益': float(annual_return),
            '基准年化收益': float(benchmark_annual_return),
            '年化超额': float(annual_excess_return),
            '年化波动': float(annual_volatility),
            '夏普比率': float(sharpe_ratio),
            '持仓胜率': float(holding_win_rate),
            '赔率': float(odds),
            '最大回撤': float(max_drawdown),
            '年均换仓次数': float(annual_turnover_count),
        }

    def _format_metrics(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """把原始数值指标格式化为适合展示的字符串。"""
        return {
            '择时周期': metrics.get('择时周期', ''),
            '夏普比率': f"{float(metrics.get('夏普比率', 0.0)):.2f}",
            '年化收益': f"{float(metrics.get('年化收益', 0.0)):.2%}",
            '年化超额': f"{float(metrics.get('年化超额', 0.0)):.2%}",
            '年化波动': f"{float(metrics.get('年化波动', 0.0)):.2%}",
            '持仓胜率': f"{float(metrics.get('持仓胜率', 0.0)):.2%}",
            '赔率': f"{float(metrics.get('赔率', 0.0)):.2f}",
            '最大回撤': f"{float(metrics.get('最大回撤', 0.0)):.2%}",
            '年均换仓次数': f"{float(metrics.get('年均换仓次数', 0.0)):.2f}",
        }
    
    def print_results(self, results: Dict[str, Any]):
        """以控制台表格形式打印回测摘要。"""
        if 'summary' in results and isinstance(results['summary'], dict):
            results = results['summary']
        print("\n" + "="*80)
        print("回测结果")
        print("="*80)
        
        for key, value in results.items():
            print(f"{key:<20}: {value}")
        print("="*80)
