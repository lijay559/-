# AIFusionQuantSystem V1 —— AI 多因子量化交易系统

面向 QuantDinger 平台的可部署 AI 多因子量化系统。分层架构、模块化、高内聚低耦合；
部署层为单文件自包含策略（QuantDinger 沙箱要求），研究层可离线扩展完整机器学习。

## 架构总览

```mermaid
flowchart TD
    A[Data Layer 数据层<br/>东方财富/AkShare 行情路由] --> B[Factor Layer 因子工程<br/>动量/趋势/波动/量价/形态]
    B --> C[Regime Detection 市场状态<br/>牛/熊/震荡 x 高/低波动]
    C --> D[AI Layer 打分<br/>线性模型 + 树桩集成 + 动态权重]
    D --> E[Decision Layer<br/>买入/卖出分析 + 星级]
    E --> F[Risk Layer 风控<br/>回撤门/Kelly 仓位/ATR 止损]
    F --> G[Execution Layer<br/>order_target_percent + 保护参数]
    G --> H[Backtest Layer<br/>QuantDinger 回测中心]
    H --> I[Optimization Layer<br/>离线训练 → 导出参数]
    I --> D
```

## 模块清单

| 层 | 文件 | 功能说明 | 测试 |
|---|---|---|---|
| 部署入口 | `quantdinger_strategy.py` | 沙箱自包含策略：因子→状态识别→打分→风控→下单，固定 12 项 AI 输出 | `tests.py` |
| 数据层 | 平台内置 | OHLCV（东方财富/AkShare 路由），科创板 688 与北交所 BJ 已排除 | 回测数据来源校验 |
| 因子层 | 部署文件内 `compute_features` | 动量(3/5/10/20/60)、趋势(MA结构/BB/唐奇安)、波动(ATR/RV/EWMA)、量价(OBV/量比/VWAP)、形态(HH/LL/吞没/锤子/十字星) | `tests.py::TestFeatures` |
| 状态识别 | `detect_regime` | 股票池等权指数的 MA20/MA60 与斜率 → 牛/熊/震荡；波动分位 → 高/低波动；组合 CVaR | `tests.py::TestRegime` |
| AI 层 | `score_symbol` | 线性打分（动态权重）+ 3 棵树桩集成；离线 `train_export.py` 可替换参数 | `tests.py::TestScore` |
| 决策层 | `star_rating` / `_log_analysis` | 5 星评级；固定 12 项输出（市场/板块/个股/形态/成长/Alpha/动量/Transformer代理/风险/信号/仓位/信心） | `tests.py::TestDecision` |
| 风控层 | `position_target` / `stop_from_features` | 回撤门(15%减半/24%清仓)、单票上限、ATR 止损、订单数上限、Kelly 近似仓位 | `tests.py::TestRisk` |
| 执行层 | `order_target_percent` | 目标比例下单 + 止损/移动止损保护参数 | 回测订单审计 |
| 优化层 | `train_export.py` | 离线训练逻辑回归/随机森林（可选 sklearn），导出模型权重 | `tests.py::TestExport` |

## 关键约束（重要）

QuantDinger 策略沙箱只允许 `numpy/pandas/math/json/datetime/collections/...` 等基础库，
且策略为单文件执行、禁止文件读写与模型库导入。因此：

- 深度学习（Transformer/LSTM/GRU/LightGBM/XGBoost 等）只能离线训练；
- 部署策略内嵌“已训练参数”（`MODEL_WEIGHTS` / `TREE_STUMPS`），运行期只做推理；
- 沙箱无行业/财务/Level2 数据，成长类因子以趋势代理（文档中如实标注）。

## 使用步骤

1. 把 `quantdinger_strategy.py` 内容粘贴到平台「策略」→ 新建脚本，保存并验证；
2. 回测中心选择日期与初始资金运行；本仓库回测用 10000 CNY、1d 周期（最长约 3 年含预热）；
3. 离线优化：`python train_export.py`（可选装 sklearn）拟合新权重后，替换部署文件顶部常量。

## 回测结果（2026-08-06，账号：lxz15078127611@qq.com）

| 版本 | 区间 | 收益 | 年化 | 最大回撤 | 夏普 | runId |
|---|---|---|---|---|---|---|
| 旧均值回归策略 | 2025-08 ~ 2026-08 | -16.91% | - | -18.81% | 负 | 10 |
| V3 精简多因子 | 2025-08 ~ 2026-08 | +11.47% | +11.55% | -14.09% | 0.60 | 11 |
| AI 系统 V1 | 2025-08 ~ 2026-08 | +3.34% | +3.36% | -8.81% | 0.40 | 19 |
| AI 系统 V1 | 2024-04 ~ 2026-06 | +23.09% | +9.70% | -12.58% | 0.74 | 20 |

> 结论：复杂因子组合在 A 股小账户上并非越复杂越好；AI 系统胜在风控（回撤小、换手受控）与
> 可扩展性，V3 精简版胜在收益弹性。二者共用同一套风控与执行框架。
