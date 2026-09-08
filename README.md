<div align="center">

<h1>QuantFactory</h1>

<p><strong>为 A 股日频研究而生的 AI 策略工厂</strong></p>
<p>不可变数据 · 因果回测 · 反过拟合 · 可重放证据</p>

<p>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Regression suite" src="https://img.shields.io/badge/tests-regression%20suite-00C896?logo=pytest&logoColor=white">
  <img alt="Local only" src="https://img.shields.io/badge/runtime-local--only-5B8FF9?logo=fastapi&logoColor=white">
  <img alt="Core engineering contracts tested" src="https://img.shields.io/badge/engineering-core%20contracts%20tested-00A6A6">
  <img alt="Research status demo unverified" src="https://img.shields.io/badge/research-DEMO%20%2F%20UNVERIFIED-F0A202">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-8A63D2"></a>
</p>

<p>
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#why-quantfactory"><strong>Why</strong></a> ·
  <a href="#architecture"><strong>Architecture</strong></a> ·
  <a href="#project-status"><strong>Status</strong></a> ·
  <a href="#documentation"><strong>Docs</strong></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/quantfactory-workbench.png" alt="QuantFactory 本机研究工作台" width="100%">
  <br>
  <sub>本机 DEMO 与证据管理工作台；正式研究执行尚未开放。</sub>
</p>

> [!IMPORTANT]
> QuantFactory 当前是**单用户、本机运行的研究平台**。它不连接券商、不发送真实订单，
> Web UI 提供思路生成、回测、固定轮数 AI 优化和一键数据处理。正式研究证据工具保留在 CLI/SDK。现有快照和结果均为
> `DEMO / UNVERIFIED`，不能解读为收益承诺或实盘可用证明。
> 数据认证与执行批准分开核验；签名固定批次、连续账户、完整历史 M7 及晋级证据适配已有工程实现，实际历史数据来源与研究独立性仍未认证。

2026-09-08 新增了[独立性验签与固定批次晋级复核](docs/CERTIFIED_PROMOTION.md)：验真完整
研究历史、冻结排序第一名、复核 Locked 回执并归档全部原始账本。自写候选通过开发筛选，
但真实历史来源证据及独立 Locked 结果仍缺失，不能作为正式研究合格策略。

## Quickstart

### 1. 启动本机工作台

```bash
git clone <repository-url> quant-factory
cd quant-factory
conda env create -f environment.yml
conda run -n quant_factory python -m pip install -e ".[dev]"
conda run -n quant_factory python -B -m cli.web serve \
  --host 127.0.0.1 --port 8000 --open
```

打开「策略」，输入思路后点击「生成并回测」，也可以直接让 AI 自己生成；
回测完成后选择优化轮数，点击「开始自动优化」。数据、成本、股票池和执行校验由后台处理，
无需填写研究审批表。已有 MiniMax 凭据会自动使用，真实模型失败不会伪装成 mock。

「数据」集中提供检查数据、更新行情、停止更新；历史成分发现、行情采集和发布自动完成。
「结果」可重新打开已完成的回测。详细运行规则见 [简化 Web 操作](docs/SIMPLE_WEB.md)。
每次尝试仍留在原始总账中，AI 只收到训练期反馈；完成固定轮数后才检查保留时段，
不会把检查结果回灌给 AI 或据此自动宣称研究合格。


### 2. 发布数据并跑第一次回测

将 Tushare token 放入当前进程环境，不要写入代码或提交到 Git：

```bash
export TUSHARE_TOKEN='<your-token>'

conda run -n quant_factory python -B -m cli.data publish-snapshot \
  --snapshot-id dev-2023-2024 \
  --start 2023-01-02 --end 2024-12-31 \
  --pool src/data_layer/resources/stock_pool.csv \
  --tables all \
  --fields open,high,low,close,pre_close,volume,amount,adj_factor,up_limit,down_limit

conda run -n quant_factory python -B -m cli.backtest run \
  --strategy double_ma \
  --start 2024-01-02 --end 2024-12-31 \
  --data-snapshot dev-2023-2024 --html
```

日期、初始资金、成本、股票池和基准属于**回测场景**；调仓频率、持有逻辑和选股规则属于
**策略合同**。平台不会替策略决定这些行为，也不会默认选择指数。

<details>
<summary><strong>开发者验证命令</strong></summary>

```bash
conda run -n quant_factory ruff check src cli tests
conda run -n quant_factory black --check src cli tests
conda run -n quant_factory python -B -m pytest -q
```

测试通过只证明实现契约和工程回归通过，不证明市场数据完整或策略有效。

</details>

## Why QuantFactory

| | 能力 | 设计目标 |
|---|---|---|
| ![Data](https://img.shields.io/badge/-DATA-00A6A6?style=flat-square) | 不可变数据快照 | Tushare 响应、请求范围、文件哈希与 Qlib 转换结果绑定；越权或缺证据即阻断。 |
| ![Simulation](https://img.shields.io/badge/-SIM-5B8FF9?style=flat-square) | A 股因果仿真 | 下一开盘、T+1、涨跌停、停牌、部分成交、最低佣金、税费和公司行动进入同一账本。 |
| ![AI](https://img.shields.io/badge/-AI-8A63D2?style=flat-square) | 可追溯策略生成 | LLM 输出必须固化为 `StrategyArtifact`；参数、字段、回看窗口与代码哈希可审计。 |
| ![Evidence](https://img.shields.io/badge/-EVIDENCE-F0A202?style=flat-square) | 证据而非截图 | 指标、订单、成交、持仓、基准和环境可重建；反过拟合与 locked OOS 采用失败关闭。 |

QuantFactory 不追求“跑出好看的曲线”。它追求同一策略、同一输入、同一执行口径能被独立重放，
并能解释与聚宽等外部平台逐日对账时的每一个差异。

## Architecture

```mermaid
flowchart LR
    A[Tushare Pro] --> B[Immutable DEV Snapshot]
    B --> C[Data Session & Research Protocol]
    G[LLM / Built-in Strategy] --> D[StrategyArtifact]
    C --> E[DailyBacktestRunner]
    D --> E
    E --> F[Ledger & Evidence Bundle]
    F --> H[Anti-overfit / Locked OOS]
    H --> I[Export Candidate]
    J[Local Operator Web UI] -->|explicit snapshot / protocol / run| C
    J -->|validated StrategyArtifact| D
    J -->|signed lifecycle / receipt import| H
    J -. inspect / export .-> F

    classDef source fill:#0f766e,stroke:#5eead4,color:#fff;
    classDef core fill:#1d4ed8,stroke:#93c5fd,color:#fff;
    classDef evidence fill:#6d28d9,stroke:#c4b5fd,color:#fff;
    classDef ui fill:#92400e,stroke:#fcd34d,color:#fff;
    class A,B source;
    class C,D,E core;
    class F,H,I evidence;
    class G,J ui;
```

稳定执行边界是 [`quantfactory.core-execution.v1`](docs/CORE_INTERFACE_V1.md)。Qlib 负责本地
数据存储与读取；订单撮合、账户状态和证据生成由项目自己的 `DailyBacktestRunner` 完成。

## Project Status

| 阶段 | 状态 | 当前结论 |
|---|---|---|
| M0–M4 | Covered engineering contracts passed | 协议、数据、仿真、指标、签名跨家族总账、单候选执行合同和曝光隔离已有工程验证；真实数据认证与正式 M6/M7 批次证据适配仍未完成。 |
| M5–M7 | Covered engineering contracts passed | AI 生成、家族内受约束优化、反过拟合与容量链路已有实现；唯一 locked OOS 评估器尚未对真实候选执行。 |
| M8 | Optional capability | 本机 Web 已覆盖数据发布、协议、生成/回测、M6/M7、签名晋级、Locked 交接、导出审批和安全设置；可选前向观察不作为导出前置条件。 |
| M9 | Engineering foundation | 可重放导出、签名审批和撤销已实现；上游工程缺口与真实 campaign 证据仍阻断交付。 |

2026-09-05 的[准确性审计](docs/CORRECTNESS_AUDIT.md)在原有 1,153 项测试全部通过后，仍复现并
修复了回测、策略输入和试验计数缺陷。请以该审计与实际验证输出评估完成度。
当前真实快照仍未取得研究资格；正式结论必须绑定已封存协议、已验证的数据能力、唯一
locked OOS 和角色分离签名，不能从“工程测试通过”直接推导。

严格数据认证及签名授权的操作步骤见 [研究流程](docs/RESEARCH_WORKFLOW.md)。该入口核验原始事实
和授权范围；数据权限不等于策略晋级，普通 DEMO 入口仍不能自行切换到正式研究。
2026-09-06 新增独立签名的 `cli.research execute-backtest`：实际隔离三种策略形态，
原子核对 campaign 完整历史并占用试验、注入认证公司行动、重算账本风险。完整合成场景已有
成交及现金/送转权益。新增 `execute-batch` 将固定候选、完整训练/验证窗口、执行预算及
评分规则绑定到同一签名，每项完成即持久化账本，失败不会退还试验额度。

持仓期限可由策略决定：`CHRONOLOGICAL_DAILY_NAV` 以逐日已确定净值评分，验证只计连续
回放的验证段；逐折 OOS 延续真实持仓和待成交订单，不强制期末平仓。签名批次 v2 现支持显式
连续账户起点与完整历史账本前缀核对；v3 支持从冻结候选准备、签署、执行和复核完整 M7 成本/容量压力网格。
`prepare-stress-batch → execute-batch → batch-statistics` 已接入既有 M7 聚合评估。
真实来源认证、研究独立性、持久记忆合同和最终晋级仍需各自证据。
面向使用者的摘要只展示费用后收益、日胜率、最大回撤及验证状态，完整证据留存可查。
两条原始 MiniMax 候选的执行故障已修复，固定重放的验证收益分别为 +3.4421% 和 -1.7565%；
两者均被原标准淘汰，未交付合格策略。原失败记录完整保留，未据此再调参或读取 Locked。
执行决策与实际结果见 [代理执行记录](docs/DELEGATED_EXECUTION_POLICY.md)。

## Research Workflow

以下是目标晋级路径，并非当前已经开放的正式研究执行流程。数据认证、执行合同和
campaign 独立性必须有实际证据；操作步骤见研究流程与 [campaign 总账流程](docs/CAMPAIGN_WORKFLOW.md)。

```text
协议草案/封存 → 快照发布与来源认证 → 执行合同与试验累计 → 策略生成 → 日频回测 → M6/M7
             → 候选冻结与角色签名 → 唯一 locked OOS → 策略证据包 → 导出审批
```

- `DEMO` 用于开发和场景验证，可以反复运行，但不能冒充未见样本。
- 正式候选必须先封存完整 train / valid / locked 窗口和全部阈值；入口可用不代表门禁通过。
- 旧 P5 综合分及区间式 CPCV 永久为 `EXPERIMENTAL`，不能推动策略晋级。
- 外部平台交叉验证属于 owner 自主复核，不是 QuantFactory 的数据源或运行依赖。

## Project Layout

```text
src/                 data, backtest, strategy, optimization, evidence, web
cli/                 thin command-line entry points
tests/               regression and boundary tests
data/protocols/      research protocol templates
docs/                architecture, stage gates, semantics and ADRs
scripts/             reproducible engineering and replay checks
```

市场数据、Qlib store、报告、日志、密钥和签名私钥都被排除在 Git 之外。克隆仓库后需要自行
获取 Tushare 数据；仓库不会附带任何私有行情或历史报告。

## Documentation

| 文档 | 用途 |
|---|---|
| [`PLAN.md`](docs/PLAN.md) | 权威阶段路线、研究门禁与后续工作 |
| [`STAGE_STATUS.md`](docs/STAGE_STATUS.md) | M0–M9 的完成状态与剩余 blocker |
| [`DAILY_PAPER.md`](docs/DAILY_PAPER.md) | 每日操作：交易日 09:00 工作台更新、启用方法与模拟回放 |
| [`CORRECTNESS_AUDIT.md`](docs/CORRECTNESS_AUDIT.md) | 2026-09-05 准确性、防未来信息与过拟合审计 |
| [`RESEARCH_WORKFLOW.md`](docs/RESEARCH_WORKFLOW.md) | 原始证据核验与签名数据授权操作 |
| [`CERTIFIED_BATCH_EXECUTION.md`](docs/CERTIFIED_BATCH_EXECUTION.md) | 固定目录批次、不可退还的执行预算和逐项证据保存 |
| [`DELEGATED_EXECUTION_POLICY.md`](docs/DELEGATED_EXECUTION_POLICY.md) | 本轮代理执行口径与真实候选运行结果 |
| [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 组件边界、数据流和信任边界 |
| [`CORE_INTERFACE_V1.md`](docs/CORE_INTERFACE_V1.md) | 回测、优化、Web 共用的冻结执行合同 |
| [`PARITY.md`](docs/PARITY.md) | 与外部平台进行逐日账户对账的方法 |
| [`LOCKED_EVALUATOR.md`](docs/LOCKED_EVALUATOR.md) | 唯一 locked OOS 的独立评估协议 |

## Contributing

开始修改前请阅读 [`AGENTS.md`](AGENTS.md) 和 [`CONTRIBUTING.md`](CONTRIBUTING.md)。PR 必须
说明影响的阶段/协议、测试结果和已知限制；Web 或报告改动需要截图。不要引入会影响日期、
股票池、成本、风险或研究晋级的隐式默认值。

安全问题请按 [`SECURITY.md`](SECURITY.md) 私下报告。不要在 issue 中粘贴 token、私钥、
原始行情、本机路径或账户信息。

## License

QuantFactory is released under the [MIT License](LICENSE).

<div align="center">
  <sub>Research infrastructure, not investment advice. No broker connection. No live orders.</sub>
</div>
