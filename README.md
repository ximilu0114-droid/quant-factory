<div align="center">

<h1>QuantFactory</h1>

<p><strong>为 A 股日频研究而生的 AI 策略工厂</strong></p>
<p>不可变数据 · 因果回测 · 反过拟合 · 可重放证据</p>

<p>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Tests 1153 passed" src="https://img.shields.io/badge/tests-1153%20passed-00C896?logo=pytest&logoColor=white">
  <img alt="Local only" src="https://img.shields.io/badge/runtime-local--only-5B8FF9?logo=fastapi&logoColor=white">
  <img alt="Engineering gates M0 to M7 passed" src="https://img.shields.io/badge/engineering-M0--M7%20passed-00A6A6">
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
  <sub>本机研究工作台；操作入口已开放，研究结论仍由证据门禁决定。</sub>
</p>

> [!IMPORTANT]
> QuantFactory 当前是**单用户、本机运行的研究平台**。它不连接券商、不发送真实订单，
> Web UI 开放快照发布、协议封存、DEMO 生成/回测、M6/M7、签名晋级、Locked 请求/回执和导出审批。现有快照和结果均为
> `DEMO / UNVERIFIED`，不能解读为收益承诺或实盘可用证明。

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

快照若由另一个本机审计账本发布，启动时必须显式绑定原账本；平台不会猜测或
伪造发布凭证：

```bash
conda run -n quant_factory python -B -m cli.web serve \
  --data-audit-ledger logs/<original-data-audit>.sqlite3
```

已有快照时，打开「AI 工厂」、「日频回测」或「M6 优化」，显式选择快照、
股票池/历史指数成分、日期、资金和执行参数即可运行。策略文本、快照和完整成本参数
会进入幂等任务哈希；回测保存真实 HTML 收益报告。M6 只评估预声明的不可变候选，
产物固定为 `EXPERIMENTAL`，包含收益曲线/HTML 对比报告，并可把完整家族交给 M7。
旧版 M6 运行如缺少 `candidate_traces.json` 或封存报告，须用当前版本重跑；
M7 选择器会将这些历史运行标记为不兼容并禁止选择。
股票池可在 Web 中上传，但每次运行仍必须显式选择。运行环境页支持 API Key
只写更新（永不回显）；候选晋级采用浏览器本地 Ed25519 签名。Locked OOS 的请求和回执可在
Web 管理，但 Locked 原始数据只允许独立 evaluator 读取。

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
| M0–M4 | Engineering gate passed | 协议、数据、仿真、指标、实验隔离和 locked 数据边界已失败关闭。 |
| M5–M7 | Engineering gate passed | AI 生成、受约束优化、反过拟合与容量链路已实现；唯一 locked OOS 评估器已实现，但尚未对真实候选执行。 |
| M8 | Optional capability | 本机 Web 已覆盖数据发布、协议、生成/回测、M6/M7、签名晋级、Locked 交接、导出审批和安全设置；可选前向观察不作为导出前置条件。 |
| M9 | Foundation complete | 可重放导出、签名审批和撤销已实现；等待一个真实 research campaign 通过上游门禁。 |

当前仓库已通过 **1,153 项回归测试**。这代表工程门禁完成度，不代表已经产生研究级策略。
正式结论必须绑定已封存协议、被接受的数据能力、唯一 locked OOS 和角色分离签名。

## Research Workflow

```text
协议草案/封存 → 数据计划/快照发布 → 策略生成 → 日频回测 → M6/M7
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
