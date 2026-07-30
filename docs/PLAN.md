# QuantFactory — 阶段化执行计划

> 与 `ARCHITECTURE.md` 配套。本文件定义**可独立验证的最小执行单元**。
> 原则：每个阶段 = 一个独立交付 + 一个可执行的验证标准。不通过不进入下一阶段。

---

## 总览

```
P0  基建与数据        (3-4 天)     跑通"拉数→存盘→查数"
P1  回测骨架          (3 天)       跑通"baseline 策略→回测"
P2  评价与报告        (2 天)       跑通"回测→聚宽风格报告"
P3  AI 策略生成       (4 天)       跑通"AI 写代码→自动回测"
P4  双重优化          (3 天)       跑通"参数寻优 + AI 代码迭代"
P5  过拟合防控        (4 天)       跑通"6 道防线完整"
P6  模拟盘            (2 天)       跑通"每日增量 + 偏差监控"
P7  端到端打磨        (3 天)       跑通 CLI + 配置 + 文档

总计 ~24 天
```

---

## P0 基建与数据

### P0.1 项目骨架 + 环境隔离
**交付**：
- conda 环境 `quant_factory` 装好
- 目录结构按 ARCHITECTURE.md 搭好
- `pyproject.toml` / `requirements.txt` / `environment.yml`
- `.env.example` 含 TUSHARE_TOKEN / OPENAI_API_KEY 等占位
- `.gitignore` 屏蔽 data/、reports/、.env

**验证**：
```bash
conda activate quant_factory
python -c "import sys; print(sys.executable)"  # 应指向 quant_factory
python -c "import qlib; print(qlib.__version__)"  # Qlib 装上
python -c "import tushare; print(tushare.__version__)"  # Tushare 装上
ls -la  # 目录结构对得上 ARCHITECTURE.md
```

**通过门槛**：4 个 import 都成功，目录结构对得上。

---

### P0.2 Tushare 日线拉数 + Parquet 缓存
**交付**：
- `src/utils/tushare_client.py`：Tushare Pro 单例 + .env 加载
- `src/data_layer/tushare_fetcher.py`：封装拉数逻辑
  - 日线（行情 + 复权因子）
  - 股票基础信息
  - 交易日历
  - 增量拉取 + 限流处理 + 失败重试
- `cli/data.py`：CLI 入口（pull / check / list-universe）
- `data/universe/stock_pool.csv`：10 只多行业股票池
  - 范围：2023-01-01 ~ 2025-12-31

**验证**：
```bash
python -m cli.data list-universe
# 应输出 10 只股票清单
python -m cli.data pull --table daily --start 2023-01-01 --end 2025-12-31
ls data/raw/daily/  # 应有 parquet 文件
python -m cli.data check --table daily
# 输出：每只股票行数、起止日期、空值比例
```

**通过门槛**：
- 10 只股票 3 年日线全部拉取成功
- 每只股票 ≥ 700 交易日（3 年 × 244 ≈ 732）
- 关键字段（open/high/low/close/volume/amount）零空值
- 复权因子完整

---

### P0.3 财务/基本面数据 ~~（用户已选择跳过 P0.3）~~

**状态**：⏸️ 跳过。用户选择 P0.3 财务数据延后处理，先做价量策略。基本面的 PE/PB 已经在 P0.2 的 `daily_basic` 里拉到了，足够支撑当前阶段。

**后续**：如果后续策略需要 ROE/营收增速等，需要再回来补这步。

---

### P0.4 Qlib bin 转换
**交付**：
- `src/data_layer/qlib_converter.py`：把 Parquet 转成 Qlib bin 格式
- 标准化字段名（open/high/low/close/volume/amount/factor）

**验证**：
```bash
python -m cli.data convert --source raw --target qlib
ls data/qlib/  # 应有 calendars/instruments/features
python -c "
import qlib
from qlib.tests.data import GetData
# 写一个验证脚本，列出 instruments、读某只股票一天的数据
"
```

**通过门槛**：Qlib 能正常读取，至少能 `D.features(['SH600000'], ['$close'], start='2024-01-01')`。

---

## P1 回测骨架

### P1.1 FileFeatureExchange ✅
**交付**：
- 继承 `qlib.backtest.exchange.Exchange`
- 覆盖 `get_quote_from_qlib()`，**完全不走 D.features / joblib**
- 自己从 FileFeatureStorage 构造 quote_df
- `src/backtest/quote_provider.py`：从 bin 文件读取并构造 quote_df
- `src/backtest/file_exchange.py`：FileFeatureExchange 类

**验证**：
```bash
python tests/verify_qlib_storage.py  # 底层 storage 0.01s
```

**通过门槛**：✅ 0.3s 初始化 5 只股票 × 242 天

---

### P1.2 A 股交易成本和交易限制 ✅
**交付**：
- `src/backtest/costs.py`：CostConfig + 佣金/印花税/过户费/滑点/冲击/100 手/参与率上限
  - 印花税按日期分阶段（2008-09 起仅卖出，2023-08-28 起减半）
- `src/backtest/a_share_rules.py`：A 股涨跌停规则
  - 主板 ±10%、创业板 2020-08-24 后 ±20%、科创板 ±20%、北交所 ±30%
  - ST ±5%
  - 上市初期不设涨跌幅（科创板/创业板/北交所 5 日）
  - 限买（涨停不能买）/ 限卖（跌停不能卖）/ 停牌处理

**验证**：嵌入到 baseline 回测中，费用正确扣除

**通过门槛**：✅ 印花税、佣金、过户费都按 A 股实情扣除

---

### P1.3 自定义日频回测 runner ✅
**交付**：
- `src/backtest/runner.py`：DailyBacktestRunner
  - 每日循环：策略 → 目标权重 → T+1 提交 order → 次日 open 价成交
  - 完整处理 T+1 信号、T+1 卖出限制、涨跌停停牌、100 整数手
  - 滑点、佣金、印花税、过户费、过户费、冲击成本
  - 输出：净值曲线、持仓、交易流水、订单记录

**验证**：
```bash
python -m cli.backtest run --strategy double_ma --save
```

**通过门槛**：✅ 跑通 10 只 × 242 天，444 笔交易，4 文件输出齐全

---

### P1.4 双均线 baseline + 强制测试 ✅
**交付**：
- `src/strategy_factory/registry/baselines/double_ma.py`：5/20 双均线
- `tests/test_no_d_features.py`：**monkeypatch D.features 强制测试**

**验证**：
```bash
python tests/test_no_d_features.py
# ✅ 任何 D.features 调用都抛 AssertionError
# 但 baseline 回测仍能完整跑通
```

**通过门槛**：✅ 强制测试通过，回测完整跑通

---

### P1.5 完整 baseline 报告 ✅
**交付**：
- CLI: `python -m cli.backtest run --strategy double_ma --start 2024-01-02 --end 2024-12-31 --save`
- 输出：`reports/backtest/double_ma/<date>_<date>/`
  - `daily.parquet` 每日净值
  - `trades.csv` 交易流水
  - `holdings.csv` 每日持仓
  - `summary.json` 关键指标

**验证结果**（2024-01-02 ~ 2024-12-31，10 只多行业，1M 初始资金）：
| 指标 | 值 |
|------|----|
| 总收益 | -2.38% |
| 年化 | -2.39% |
| 最大回撤 | -18.16% |
| 夏普 | -0.00 |
| 交易 | 444 笔 (买 215 / 卖 229) |
| 佣金合计 | 5,990.88 |
| 印花税合计 | 7,819.39 |
| 过户费合计 | 320.61 |

> 双均线在 2024 震荡市表现一般，符合预期。下一阶段会用更好的策略对比。

**通过门槛**：✅ 所有 P1.1-P1.4 全部跑通，D.features 强制测试通过

---

## P2 评价与报告

### P2.1 13 个核心指标
**交付**：
- `src/evaluation/metrics.py`：年化、最大回撤、夏普、卡玛、IR、胜率、盈亏比、换手率、连续亏损、贝塔、阿尔法、波动率、信息比率

**验证**：
```bash
python -m cli.test metrics
# 跑 8 个用例：手算对比、边界、复利 vs 单利
```

**通过门槛**：手算 vs 库算误差 < 0.1%。

---

### P2.2 风格归因 + 收益日历数据
**交付**：
- `src/evaluation/attribution.py`：Brinson 风格归因
- 收益日历、月度收益热力图数据准备

**验证**：
```bash
python -c "from src.evaluation.attribution import brinson; print(brinson(...))"
```

**通过门槛**：手算一个小组合，库算结果对得上。

---

### P2.3 HTML 报告生成
**交付**：
- `src/evaluation/reports/html_report.py`：生成聚宽风格 HTML
- 图表：收益曲线、回撤曲线、持仓行业分布、月度热力图、日历收益、K 线、关键指标卡

**验证**：
```bash
python -m cli.report generate --strategy double_ma
open reports/backtest/double_ma/index.html  # 浏览器打开
```

**通过门槛**：报告能打开，所有图表正常显示，13 个指标齐全。

---

## P3 AI 策略生成

### P3.1 LLMClient 多模型接口
**交付**：
- `src/strategy_factory/llm_client.py`：抽象 `LLMClient`
- 实现 OpenAI / Anthropic / DeepSeek / Qwen 4 个 backend
- 配置文件切换

**验证**：
```bash
python -m cli.test llm_client
# 4 个 backend 各发一条 hello，验证返回正常
```

**通过门槛**：4 个 backend 都能用（如果有 key）或至少 1 个能用、其他走 mock。

---

### P3.2 中文提示词模板（三种形态）
**交付**：
- `src/strategy_factory/prompts/factor_expr.txt`（Alpha 表达式）
- `src/strategy_factory/prompts/factor_func.txt`（Python 函数）
- `src/strategy_factory/prompts/full_strategy.txt`（完整类）
- 每个含：背景、约束、示例、Qlib 算子白名单、输出格式

**验证**：
- 每个模板给一个手工用例输入，输出格式可解析

**通过门槛**：3 个模板的输出都能被解析为可执行信号。

---

### P3.3 信号适配器（三种形态）
**交付**：
- `src/backtest/signals/expr_signal.py`：Alpha 表达式 → Qlib 算子
- `src/backtest/signals/func_signal.py`：Python 函数 → Qlib Expression
- `src/backtest/signals/class_signal.py`：完整策略类 → 自定义容器

**验证**：
- 每个适配器接一个手工策略，能跑回测

**通过门槛**：3 种形态各跑通一个样例。

---

### P3.4 校验器（AST + 沙箱）
**交付**：
- `src/strategy_factory/validator.py`：
  - AST 检查：禁危险 import、禁网络调用、禁文件 IO
  - 沙箱跑通：RestrictedPython 或 subprocess + timeout
  - 接口契约检查：函数签名/返回类型对得上

**验证**：
```bash
python -m cli.test validator
# 8 个用例：危险 import、文件 IO、无限循环、慢计算、错误返回类型
```

**通过门槛**：8 个用例全过，所有危险代码被拦下。

---

### P3.5 端到端：AI 生成 → 回测 → 报告
**交付**：
- `src/strategy_factory/generator.py`：调 LLM → 校验 → 注册 → 触发回测
- 一次生成 5-10 个候选策略，输出对比报告

**验证**：
```bash
python -m cli.generate run --pool csi300 --n 5
open reports/generate_*/index.html
```

**通过门槛**：AI 生成的 5 个策略至少 3 个能跑通、产出报告。

---

## P4 双重优化

### P4.1 参数寻优
**交付**：
- `src/optimization/param_opt.py`：贝叶斯（Optuna）+ 网格双模式
- `src/optimization/search_space.py`：从策略代码注释自动提取参数空间

**验证**：
- 对 double_ma 跑 50 次 trial，输出最优参数
- 验证：在 train 段表现显著优于默认

**通过门槛**：Optuna 跑通，最优参数 train 段夏普提升 > 20%。

---

### P4.2 AI 代码迭代
**交付**：
- `src/optimization/code_iter.py`：拿回测结果 → 让 AI 改代码 → 验证 → 注册
- 控制：最多 N 轮、保留历史版本、可回退

**验证**：
- 选 1 个 AI 生成的策略，跑 3 轮代码迭代
- 看每轮指标变化

**通过门槛**：3 轮中至少 1 轮指标提升、且代码仍能跑通。

---

### P4.3 双重优化联动
**交付**：
- `cli/optimize.py`：`--code-iter N --param-trials M`
- 一次跑完代码迭代 + 参数寻优

**验证**：
```bash
python -m cli.optimize run --strategy <id> --code-iter 3 --param-trials 50
```

**通过门槛**：完整流程跑通，输出"最终优化版"报告。

---

## P5 过拟合防控

### P5.1 三段切分
**交付**：
- `src/anti_overfit/splitter.py`：train(50%)/valid(20%)/test(30%) 切分
- 报告里明确标注"test 段是 OOS，永远不参与优化"

**验证**：
- 切分脚本对默认时间范围（近 5 年）输出三段时间
- 用 1 个手写策略验证：test 段夏普不参与筛选

**通过门槛**：切分正确（边界对齐到交易日），脚本可复现。

---

### P5.2 Walk-forward 滚动前向
**交付**：
- `src/anti_overfit/walk_forward.py`：3-5 个滚动窗口
- 每个窗口：train → valid → test
- 综合各窗口 test 表现

**验证**：
- 对 1 个策略跑 3 窗口 WF
- 输出：每窗口 test 指标、聚合指标

**通过门槛**：3 窗口全跑通，聚合指标 = 各窗口均值。

---

### P5.3 Combinatorial Purged CV
**交付**：
- `src/anti_overfit/cv.py`：CPCV 实现（参考 Marcos López de Prado）
- 输出：策略表现的置信区间

**验证**：
- 对 1 个策略跑 CPCV（N=5 块）
- 输出 Sharpe 95% CI

**通过门槛**：CI 上下界合理，bootstrap vs CPCV 结果接近。

---

### P5.4 Holm 多重假设检验
**交付**：
- `src/anti_overfit/stats_test.py`：
  - 单策略 t 检验
  - Holm-Bonferroni 校正（家族内多策略时）

**验证**：
- 跑 10 个 AI 生成的策略，校正后看哪些仍显著
- 校验：单策略显著但家族不显著的情况被正确拒绝

**通过门槛**：校正逻辑正确，p 值排序对。

---

### P5.5 策略容量估计
**交付**：
- `src/anti_overfit/capacity.py`：基于波动率 + 换手率 + 流动性，估算可容纳资金

**验证**：
- 对 1 个策略估容量
- 验证：手动按容量减半跑回测，夏普衰减 < 30%

**通过门槛**：容量估计保守，缩减后回测结果不崩。

---

### P5.6 参数平原
**交付**：
- `src/anti_overfit/robustness.py`：参数 ±10% 随机扰动 100 次，看指标分布
- 输出：参数平原比 = 扰动后夏普 ≥ 0.8 × 原始夏普 的比例

**验证**：
- 对 1 个策略跑扰动
- 验证：参数平原比 > 0.7

**通过门槛**：扰动测试跑通，平原比计算正确。

---

### P5.7 完整防控链路
**交付**：
- `cli/anti_overfit.py`：一键跑完 6 道防线
- 输出：综合"过拟合风险评分"

**验证**：
- 对 3 个策略（一个好的、一个过拟合的、一个平庸的）跑完整链路
- 验证：评分排序合理（好 > 平庸 > 过拟合）

**通过门槛**：评分能区分好坏策略。

---

## P6 模拟盘

### P6.1 虚拟账户
**交付**：
- `src/simulation/portfolio.py`：虚拟账户（资金、持仓、净值、交易记录）

**验证**：
- 单元测试：买入、卖出、停牌处理、涨跌停、复权

**通过门槛**：单元测试全过，账户状态正确。

---

### P6.2 每日增量回测
**交付**：
- `src/simulation/live_runner.py`：拉最新数据 → 增量回测 → 更新虚拟账户
- macOS launchd / cron 调度

**验证**：
- 手动触发一次：拉最新数据、跑策略、更新账户
- 看账户净值变化

**通过门槛**：能跑通，更新数据正确。

---

### P6.3 模拟盘 vs 回测偏差监控
**交付**：
- `src/simulation/drift_monitor.py`：对比模拟盘和回测同期表现
- 报警：偏差超阈值时发通知

**验证**：
- 跑 1 周模拟盘
- 验证：偏差报告正确生成，报警逻辑正确

**通过门槛**：1 周模拟盘跑通，偏差数据可信。

---

## P7 端到端打磨

### P7.1 CLI 完善
**交付**：
- 完整 CLI：`data` / `generate` / `backtest` / `optimize` / `report` / `simulate`
- 统一 --help / --config / --dry-run

**验证**：
- 每个 CLI 命令的 --help 输出完整
- 跑一遍主流程：拉数→生成→优化→回测→报告

**通过门槛**：主流程 CLI 一键跑通。

---

### P7.2 配置系统
**交付**：
- YAML 配置 + 环境变量覆盖 + .env
- 配置校验

**验证**：
- 改一个配置项，不改代码就能影响行为

**通过门槛**：5 个关键配置项可运行时切换。

---

### P7.3 文档
**交付**：
- `README.md`：项目介绍 + 快速开始
- `docs/STRATEGY_LIFECYCLE.md`：策略生命周期
- `docs/ANTI_OVERFIT.md`：过拟合防控详解
- `docs/USAGE.md`：使用手册

**验证**：
- 新人按 README 能在 1 小时内跑通 baseline

**通过门槛**：本地实测，按 README 跑通。

---

### P7.4 测试覆盖
**交付**：
- 单元测试（核心模块）
- 集成测试（端到端冒烟）
- CI 配置（GitHub Actions 或本地 pre-commit）

**验证**：
```bash
pytest tests/ -v
```

**通过门槛**：核心模块测试覆盖 > 60%，全绿。

---

### P7.5 最终验收
**交付**：
- 一个完整 demo：股票池 → AI 生成 10 个策略 → 双重优化 → 过拟合防控 → 报告 → 模拟盘跑 1 周
- 完整截图和录屏

**验证**：
- 给非技术人讲解一遍，能听懂

**通过门槛**：demo 全流程跑通。

---

## 执行原则

1. **每完成一个阶段就跑验证**，不通过先修，不掩盖。
2. **每个阶段都提交一次代码**（git commit）。
3. **任何阶段发现架构问题**，停下来调整架构，不硬走。
4. **慢一点没关系，扎实最重要**。
5. **每个阶段结束都发个简短汇报**：完成了什么、验证结果、遇到什么问题、下一阶段计划。
