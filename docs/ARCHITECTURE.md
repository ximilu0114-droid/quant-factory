# QuantFactory — 量化策略工厂 项目架构设计

> 状态：v0.1 设计稿，待你确认后进入实施
> 最后更新：2026-07-30

---

## 1. 项目定位

**一句话**：给定股票池 → AI 自动生成策略 → 多重防过拟合验证 → 聚宽风格报告 → 本地模拟盘持续跟踪。

**核心矛盾**：AI 生成代码的"自由度" vs "过拟合防控"——给 AI 越多自由，越容易产出"看起来很美"的伪策略。所以整套架构的成败不在 AI 写得多漂亮，而在**过拟合防控的严谨度**。

---

## 2. 关键决策汇总（已与用户确认）

| 维度 | 决策 |
|------|------|
| 策略生成 | AI 生成代码，多产出形态（Alpha 表达式 / Python 因子函数 / 完整策略类） |
| 优化范围 | 代码迭代 + 参数寻优 双重优化 |
| 回测引擎 | Qlib（微软，AI-first） |
| 数据频率 | 日线 + 基本面 |
| 数据源 | Tushare（2100 积分） |
| 数据存储 | 本地 Parquet / Qlib bin 格式 |
| 股票池 | 手动清单 / 指数成分股 / 条件筛选，多源可配置 |
| 过拟合防控 | **最严谨档**：三段切分 + Walk-forward + Combinatorial Purged CV + 多重假设检验（Holm） + 策略容量估计 + 参数平原 |
| 回测时间范围 | 可配置（默认近 5 年） |
| 风控约束 | 不加硬约束（让 AI 自由发挥，靠评价与过拟合防控筛选） |
| AI 接入 | 多模型可换（OpenAI/Claude/DeepSeek/Qwen） |
| AI 生成约束 | 结构化提示词模板 + AST 校验 + 沙箱跑通 |
| 初始资金 | 可配置（运行时传参） |
| 模拟盘 | Qlib 拓扑 + 滑点/手续费/冲击成本，本地纯模拟，不接券商 |
| 报告 | 聚宽风格 HTML（年化、回撤、夏普、卡玛、IR、胜率、盈亏比、换手率、连续亏损、贝塔/阿尔法、风格归因、收益日历、持仓热力图） |
| 部署 | macOS 本地 + 环境隔离（conda/venv） |
| 使用场景 | 架构按团队能力预留（多用户/权限/报告分享位），MVP 个人用 |

---

## 3. 总体架构（一页纸）

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 0  入口                                               │
│   CLI / Jupyter / （未来）Web                                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 1  编排层 (orchestration)                             │
│   pipeline.py — 端到端流程编排：股票池→生成→回测→优化→报告   │
│   scheduler.py — 模拟盘每日定时                              │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 2  策略工厂 (strategy_factory) ← 项目核心             │
│   prompts/         结构化提示词模板                          │
│   llm_client.py    多模型统一接口                            │
│   generator.py     AI 调用生成策略                           │
│   validator.py     AST 校验 + 沙箱跑通验证                   │
│   registry.py      策略注册表（版本/血缘/产物）              │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 3  回测 (backtest, Qlib-based)                        │
│   runner / batch_runner                                       │
│   execution/  滑点 · 手续费 · 冲击成本                       │
│   signals/    表达式 · 函数 · 完整类 三种信号适配             │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 4  优化 (optimization)                                │
│   param_opt.py   贝叶斯/网格寻参                             │
│   code_iter.py   AI 代码迭代（看回测结果改代码）             │
│   search_space.py                                              │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 5  过拟合防控 (anti_overfit) ← 整套系统的"保险绳"     │
│   splitter.py        三段切分 (train/valid/test)             │
│   walk_forward.py    滚动前向验证                            │
│   cv.py              Combinatorial Purged CV (CPCV)         │
│   stats_test.py      多重假设检验 (Holm-Bonferroni)          │
│   capacity.py        策略容量估计                            │
│   robustness.py      参数平原 / 扰动测试                      │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 6  评价与报告 (evaluation)                            │
│   metrics.py         聚宽完整指标                            │
│   attribution.py     风格归因                                │
│   reports/           HTML 报告 + 图表                        │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 7  模拟盘 (simulation)                                │
│   live_runner.py     每日增量跑                              │
│   portfolio.py       虚拟账户                                │
│   drift_monitor.py   模拟盘 vs 回测 偏差监控                 │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 8  数据层 (data_layer)                                │
│   tushare_fetcher    Tushare 拉取 + 缓存                     │
│   qlib_converter     转 Qlib bin                             │
│   universe           股票池构建                              │
│   fundamentals        基本面数据                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. 目录结构

```
quant_factory/                            # 项目根
├── README.md
├── pyproject.toml
├── environment.yml                       # conda 环境隔离
├── .env.example                          # TUSHARE_TOKEN / OPENAI_API_KEY 等
│
├── configs/                              # 全局配置（YAML）
│   ├── default.yaml
│   ├── data.yaml                         # 拉数 / 缓存 / 股票池
│   ├── backtest.yaml                     # 默认回测参数
│   ├── optimization.yaml                 # 优化器
│   ├── anti_overfit.yaml                 # 过拟合阈值
│   ├── sim_live.yaml                     # 模拟盘
│   └── llm.yaml                          # 模型选择
│
├── data/                                 # 数据层（不提交 git）
│   ├── raw/                              # Tushare 原始数据 (Parquet)
│   ├── qlib/                             # Qlib bin
│   └── universe/                         # 股票池快照
│
├── src/
│   ├── data_layer/
│   │   ├── tushare_fetcher.py
│   │   ├── universe.py
│   │   ├── qlib_converter.py
│   │   └── fundamentals.py
│   │
│   ├── strategy_factory/
│   │   ├── prompts/
│   │   │   ├── factor_expr.txt           # Alpha 因子表达式
│   │   │   ├── factor_func.txt           # Python 因子函数
│   │   │   └── full_strategy.txt         # 完整策略类
│   │   ├── llm_client.py
│   │   ├── generator.py
│   │   ├── validator.py
│   │   └── registry.py
│   │
│   ├── backtest/
│   │   ├── runner.py
│   │   ├── batch_runner.py
│   │   ├── execution/
│   │   │   ├── slippage.py
│   │   │   ├── commission.py
│   │   │   └── impact.py
│   │   └── signals/
│   │       ├── expr_signal.py
│   │       ├── func_signal.py
│   │       └── class_signal.py
│   │
│   ├── optimization/
│   │   ├── param_opt.py
│   │   ├── code_iter.py
│   │   └── search_space.py
│   │
│   ├── anti_overfit/
│   │   ├── splitter.py
│   │   ├── walk_forward.py
│   │   ├── cv.py
│   │   ├── stats_test.py
│   │   ├── capacity.py
│   │   └── robustness.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── attribution.py
│   │   └── reports/
│   │       ├── html_report.py
│   │       └── charts/                   # 图表封装
│   │
│   ├── simulation/
│   │   ├── live_runner.py
│   │   ├── portfolio.py
│   │   └── drift_monitor.py
│   │
│   ├── orchestration/
│   │   ├── pipeline.py
│   │   ├── scheduler.py
│   │   └── config_loader.py
│   │
│   └── utils/
│       ├── logging.py
│       ├── paths.py
│       └── tushare_client.py
│
├── cli/                                  # 命令行入口
│   ├── data.py
│   ├── generate.py
│   ├── backtest.py
│   ├── optimize.py
│   ├── report.py
│   └── simulate.py
│
├── reports/                              # 报告输出
│   ├── backtest/<date>/<strategy_id>/
│   └── sim_live/<date>/
│
├── tests/                                # 单元 + 集成
│
└── docs/
    ├── ARCHITECTURE.md                   # ← 本文档
    ├── STRATEGY_LIFECYCLE.md
    ├── ANTI_OVERFIT.md
    └── USAGE.md
```

---

## 5. 核心数据流（端到端）

```
[Tushare API]
    ↓ tushare_fetcher (增量 + 全量)
[Parquet (data/raw/)]
    ↓ qlib_converter
[Qlib bin (data/qlib/)]
    ↓
[universe]  ←  manual / 指数 / 筛选
    ↓
[AI 策略工厂]
    ├─ prompts/*  →  llm_client  →  generator
    └─ validator (AST + sandbox)
    ↓ 策略代码（带版本/血缘）
[回测 runner]
    ├─ execution: 滑点 + 手续费 + 冲击
    └─ 产出: 收益序列、交易明细
    ↓
[优化]
    ├─ param_opt (贝叶斯/网格)
    └─ code_iter (AI 改代码)
    ↓
[过拟合防控]
    ├─ 三段切分
    ├─ Walk-forward
    ├─ CPCV
    ├─ Holm 检验
    ├─ 容量估计
    └─ 参数平原
    ↓  通过门槛的策略
[评价 + 报告]
    ├─ metrics (聚宽完整)
    ├─ attribution (风格归因)
    └─ HTML 报告 (charts)
    ↓
[模拟盘]
    ├─ live_runner (每日)
    ├─ portfolio (虚拟账户)
    └─ drift_monitor (回测-实盘偏差)
```

---

## 6. 关键技术决策与设计要点

### 6.1 AI 策略生成（核心）

**挑战**：AI 生成的代码五花八门，质量参差。

**设计**：
- **三种产出形态**对应三种信号适配器：
  1. **Alpha 表达式**（如 `$close / Ref($close, 20) - 1`）— 走 Qlib 内置算子，最安全
  2. **Python 因子函数**（接收 DataFrame，返回 Series）— 走 Qlib DataHandler
  3. **完整策略类**（信号 + 仓位 + 调仓）— 走自定义策略容器，自由度最高
- **提示词模板**：每种形态一个模板，含示例、约束、Qlib 算子白名单
- **多模型接口**：`LLMClient` 抽象类，支持 OpenAI/Anthropic/DeepSeek/Qwen 切换
- **三道安全栏**：
  1. 提示词约束（"调仓频率在合理区间"等）
  2. AST 静态校验（禁止危险 import/调用）
  3. 沙箱跑通（RestrictedPython 或 Docker）

### 6.2 过拟合防控（整套系统的"保险绳"）

按你选的"最严谨档"，分六道：

1. **三段切分**：train(50%) / valid(20%) / test(30%)
   - 优化在 train+valid 上，test 永远只看不碰
2. **Walk-forward 滚动前向**：3-5 个滚动窗口，每个窗口 train→valid→test
   - 综合各窗口 test 表现，避免单点过拟合
3. **Combinatorial Purged CV (CPCV)**：多路径交叉验证，给出策略表现的置信区间
4. **多重假设检验 (Holm-Bonferroni)**：当你一次生成 N 个策略时，校正"瞎猫碰死耗子"
   - 单策略显著不够，要全家族中仍显著
5. **策略容量估计**：基于波动率、换手率、资金量级，估算策略"最多能容纳多少资金仍有效"
6. **参数平原 / 扰动测试**：参数 ±10% 范围内指标不应剧变

**门槛**（默认）：
- WF 各窗口 Sharpe 均值 - 标准差 > 阈值
- Holm 校正后 p < 0.05
- 策略容量 ≥ 设定资金量
- 参数平原比 > 0.7

### 6.3 交易成本模型（A 股实情）

| 项目 | 默认值 | 来源 |
|------|--------|------|
| 佣金 | 万 1.5（买卖双边，最低 5 元） | 券商普遍 |
| 印花税 | 千 1（卖出） | 监管 |
| 过户费 | 万 0.1（双边） | 监管 |
| 滑点 | 0.1%（可配） | 实测估算 |
| 冲击成本 | 基于订单簿 + 成交量比例 | Qlib 内置 |

**流动性过滤**：单日成交额 < 阈值 的股票剔出股票池（默认 5000 万）

### 6.4 Qlib 集成方式

- **数据**：用 `qlib.contrib.data` 接入自定义 DataHandler，把 Tushare 数据转成 Qlib bin
- **因子**：
  - 表达式 → Qlib `parser`
  - 函数 → 自定义 `Expression` 子类
  - 完整策略 → 自定义 `TopkDropoutStrategy` 容器
- **回测**：`qlib.contrib.evaluate.backtest` + 自定义 `CommonInfrastructure`
- **评价**：Qlib 内置指标 + 自定义扩展（卡玛、连续亏损、风格归因）

### 6.5 模拟盘设计

- **不接券商**，本地纯模拟
- 每日定时拉最新数据，Qlib 增量回测，更新虚拟账户净值
- **关键监控**：模拟盘 vs 回测的偏差
  - 收益偏差、滑点偏差、换手偏差
  - 偏差过大时报警

---

## 7. 阶段实施计划（Roadmap）

| 阶段 | 内容 | 交付物 | 估时 |
|------|------|--------|------|
| **P0 基建** | 环境/项目结构/数据层/Tushare 拉数 | 可拉数 + 转 Qlib bin | 2-3 天 |
| **P1 回测骨架** | Qlib 接入 + 交易成本 + 单策略回测 | 跑通一个手写策略 | 2-3 天 |
| **P2 评价 + 报告** | 聚宽指标 + 风格归因 + HTML 报告 | 完整报告可看 | 2 天 |
| **P3 AI 策略生成** | 提示词 + 多模型 + 校验 + 三种信号适配 | AI 生成→回测→报告 | 3-4 天 |
| **P4 优化** | 参数寻优 + AI 代码迭代 | 双重优化跑通 | 3 天 |
| **P5 过拟合防控** | 三段切分 + WF + CPCV + Holm + 容量 + 平原 | 全套防控跑通 | 3-4 天 |
| **P6 模拟盘** | 每日增量 + 虚拟账户 + 偏差监控 | 模拟盘能跑 | 2 天 |
| **P7 端到端 + 打磨** | CLI / 配置 / 文档 / 测试 | MVP 完整交付 | 3-4 天 |

**总估时：~20-25 天**（一个人全情投入）

---

## 8. 风险点与应对

| 风险 | 影响 | 应对 |
|------|------|------|
| Tushare 限流 / 数据缺失 | 拉数慢 / 缺关键字段 | 增量拉取 + 缓存 + 字段缺失告警 |
| Qlib 学习曲线 | 开发慢 | 优先用 Qlib 内置能力，自定义仅在必要时 |
| AI 生成代码质量不稳 | 沙箱爆炸 / 跑不通 | 多层校验 + 失败重试 + 提示词迭代 |
| 过拟合防控太严 → 通过率 0 | 没策略可用 | 阈值分级（严格/宽松两档），先宽松跑通链路 |
| 计算资源 | 大股票池 + 多策略慢 | 优先用 vectorbt-style 向量化；可切到 LightGBM/GBDT 加速 |
| macOS Qlib 兼容 | 偶有 wheel 问题 | conda 优先；备选 Docker |

---

## 9. 还需要你确认的细节

下面这几条不确认我也能开工，但确认后会更顺：

1. **AI 模型默认选哪个？** OpenAI/Claude/DeepSeek/Qwen（影响提示词风格和成本）
2. **回测默认基准**？沪深 300 / 中证 500 / 可配
3. **股票池流动性阈值**？默认 5000 万日成交额，可配
4. **AI 提示词语言**？中/英（影响 token 成本和生成质量）
5. **第一阶段要不要先跑一个示例策略**（如经典双均线）作为 baseline？

---

## 10. 立即可执行的下一步

如果你看完这份设计觉得 OK，下一步建议：

1. **环境搭建**：conda 环境 + Qlib + Tushare SDK + 基础依赖
2. **数据层打通**：Tushare 拉日线 + 财务 → 转 Qlib bin → 跑通 `data_check.py`
3. **跑通 baseline**：写个最简双均线策略，走完"回测 → 报告"链路，验证整个管线
4. **然后再上 AI 生成层**

**预计 1 周内可以给你看第一个完整报告（基于手写 baseline 策略）。**

---

## 附录 A：技术栈实际版本（P0.1 落地后）

| 组件 | 实际版本 | 备注 |
|------|----------|------|
| Python | 3.11.15 | conda 环境 `quant_factory` |
| Qlib | pyqlib 0.9.7 | **PyPI 包名是 `pyqlib`，模块名仍是 `qlib`**。注意区别于同名小库 `qlib 0.0.2.dev20`（已废弃） |
| Tushare | 1.4.29 | |
| pandas | 3.0.5 | 跨大版本，注意与 Qlib 的兼容性 |
| numpy | 2.4.6 | 较新 |
| optuna | 4.9.0 | 参数寻优 |
| plotly | 6.9.0 | 图表 |

### Qlib 0.9.7 API 路径变化（与官方旧文档对比）

| 旧版路径 | 0.9.7 新路径 |
|----------|--------------|
| `qlib.contrib.strategy.strategy.TopkDropoutStrategy` | `qlib.contrib.strategy.signal_strategy.TopkDropoutStrategy` |
| `qlib.contrib.evaluate.backtest` | `qlib.backtest.backtest` / `qlib.backtest.backtest_loop` |
| `qlib.contrib.evaluate.analysis` | `qlib.contrib.evaluate_portfolio`（工具函数） |
| 老的 `R` 实验管理 | `qlib.workflow.R`（保留） |

代码中遇到老路径找不到时，按上表替换。
