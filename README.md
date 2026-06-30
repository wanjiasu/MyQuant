# quant

一个面向日频数据的极简择时回测脚本，核心入口是 `backtest.py` 中的 `StrategyBacktest`。

## 功能概览

- 接收已经包含交易信号的 `pandas.DataFrame`
- 根据信号自动生成持仓序列
- 计算策略收益、交易次数、年化收益、夏普比率、最大回撤等指标
- 支持批量评估多个信号函数
- 支持通过 `split_date` 做样本内 / 样本外拆分

## 项目结构

```text
quant/
├── backtest.py
├── project.toml
└── README.md
```

## 依赖

当前项目使用的第三方依赖已经记录在 `project.toml` 中：

- `numpy`
- `pandas`

安装示例：

```bash
pip install numpy pandas
```

## 输入数据要求

传入 `StrategyBacktest.backtest()` 的 `DataFrame` 必须至少包含以下字段：

| 字段名 | 含义 |
| --- | --- |
| `trade_date` | 交易日期 |
| `close` | 当日收盘价 |
| `pct_chg` | 当日涨跌幅，单位是百分比，例如 `1.25` 表示 `1.25%` |
| `signal` | 择时信号，只能是 `-1 / 0 / 1` |

信号约定：

- `1`：买入，目标仓位切换为满仓
- `-1`：卖出，目标仓位切换为空仓
- `0`：不发出新信号，延续上一期仓位

## 快速开始

```python
import pandas as pd

from backtest import StrategyBacktest

df = pd.DataFrame(
    {
        "trade_date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        "close": [10.0, 10.3, 10.1, 10.6],
        "pct_chg": [0.0, 3.0, -1.94, 4.95],
        "signal": [1, 0, -1, 0],
    }
)

backtester = StrategyBacktest(
    annual_trading_days=252,
    fee_rate=0.001,
    slippage_rate=0.0005,
    close_on_end=True,
    risk_free_rate=0.02,
)

result = backtester.backtest(df, strategy_name="demo", return_full=True)

print(result["summary"])
print(result["trades"])
print(result["daily"].head())
```

## 批量评估示例

如果你已经有多个信号生成函数，可以使用 `evaluate()` 统一比较：

```python
import pandas as pd

from backtest import StrategyBacktest


def always_long(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["signal"] = 0
    out.loc[out.index[0], "signal"] = 1
    return out


def every_third_day_exit(df: pd.DataFrame, step: int = 3) -> pd.DataFrame:
    out = df.copy()
    out["signal"] = 0
    out.loc[out.index[0], "signal"] = 1
    out.loc[out.index[step::step], "signal"] = -1
    return out


backtester = StrategyBacktest()
evaluation = backtester.evaluate(
    df,
    indicators={
        "always_long": always_long,
        "exit_step": every_third_day_exit,
    },
    param_grid={
        "exit_step": [{"step": 2}, {"step": 3}],
    },
    split_date="2024-06-01",
)

print(evaluation)
```

## 输出说明

`backtest(..., return_full=True)` 会返回一个字典，包含：

- `summary`：格式化后的展示摘要
- `metrics`：原始数值指标
- `trades`：逐笔交易列表
- `daily`：逐日回测明细，包含持仓、换手和策略收益

## 指标说明

- `累计收益率`：策略净值相对初始净值的总收益
- `基准累计收益率`：标的本身持有的总收益
- `年化收益`：基于交易日数折算的年化收益
- `年化超额`：策略年化收益减去基准年化收益
- `年化波动`：策略日收益波动折算成年化值
- `夏普比率`：基于无风险利率调整后的风险收益比
- `最大回撤`：净值相对历史高点的最大跌幅
- `年均换仓次数`：平均每年仓位切换次数

## 注意事项

- 当前回测是单标的、空仓 / 满仓模型，不包含分批建仓和多资产组合
- 开平仓价格使用信号所在行的收盘价，适合日频近似分析
- `pct_chg` 输入必须是百分比数值，不是小数收益率
- 如果回测结束时仍持仓，且 `close_on_end=True`，会按最后一个收盘价强制平仓
