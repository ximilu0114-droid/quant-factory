# QuantFactory 架构事实基线

> 状态：事实校准稿（2026-09-05）
>
> 本文只描述当前仓库事实、明确的边界和已知规划。研究门禁、可信度定义和阶段计划以
> [`PLAN.md`](PLAN.md) 为准。
>
> 阶段门禁只覆盖对应测试合同，不能代表整体无缺陷。本轮发现及修复、真实数据的
> 剩余阻断见 [`CORRECTNESS_AUDIT.md`](CORRECTNESS_AUDIT.md)。

## 1. 产品边界

QuantFactory 是一个单用户、本机运行的 A 股策略研究平台。它的职责是生成、评估和记录
策略候选，并输出供人工复核的研究证据。

平台当前或规划中可以负责：

- 数据拉取、存储和本地读取；
- 策略候选的生成、校验和日频模拟回测；
- 指标、HTML 报告和研究过程的证据输出；
- 不下单的前向影子观察：记录信号、目标仓位和理论订单，并在后续数据到达后回放。

平台不负责：

- 券商或交易所连接；
- 真实订单路由、账户资金管理和盘中风控；
- 对实盘收益作保证；
- 用回测成交价替代外部系统的执行验证。

Web 仅是本机单用户薄工作台，已确认只允许回环客户端，不提供多人、局域网或
公网部署。如未来改变边界，必须新建协议版本并单独处理认证、授权、密钥管理和审计。

## 2. 当前实现状态

| 范围 | 状态 | 事实 |
|---|---|---|
| P0–P3 | 已实现并已跟踪 | 数据层、日频回测、评价/HTML 报告、策略生成与校验已有实现和测试。 |
| 回测内核 | ADR 已接受 | [`ADR-0001`](adr/0001-retain-a-share-daily-runner.md) 固定 `DailyBacktestRunner` 为唯一日频订单、持仓、成本和记账内核。 |
| Qlib | 已实现并已跟踪 | 用于本地 bin 数据存储和读取，不是当前原生执行回测引擎。 |
| P5 反过拟合 | 旧原型，非晋级路径 | 旧 P5 综合分/CPCV 输出永久为 `EXPERIMENTAL`，不可用于策略晋级。 |
| P4/M6 参数/代码优化 | M6 工程门禁通过 | 参数网格与不可变 `StrategyArtifact` 候选统一进入有预算、硬约束、可暂停/拒绝/显式冻结的 orchestrator；排名可复现，但没有封存批次证据时不得晋级。 |
| 本地 Web | 精确写入白名单 + 持久作业 | FastAPI/静态界面仅允许回环客户端。数据采用计划后原子发布；协议版本不可变；`generate`/`backtest`/M6/M7 绑定严格场景；冻结、晋级和导出使用角色分离签名。浏览器只在本地读取审批私钥，服务端只存公钥/签名。Locked 原始数据不进入 Web，页面只生成/验签请求并导入 evaluator 回执。 |
| M8 前向观察 | 可选诊断能力 | Runner 可生成下一交易日订单 proof，并在次日重放后写入不可变审计链；该能力不参与晋级或导出门禁，是否运行由 owner 决定。 |
| M0 运行/隔离门禁 | 已有覆盖合同通过 | 真实回测、生成、优化、P5 与 Web 计算路径均强制 `DevDataSession`；`permit` 绑定 context/window/root/resource/inode。DEMO 子窗口仅可缩小；RESEARCH 数据权限必须覆盖证书完整物理范围。owner 签名数据授权与独立 Locked evaluator 分属不同权限，当前数据授权不开放策略的 RESEARCH 执行。 |
| 审计与 vault 管理 | 工程边界已实现 | append-only hash-chain SQLite 审计及 locked vault 的 reserve/seal/status 管理已实现，且刻意不向开发进程提供 locked read API。独立 `locked_evaluator` 包已实现 owner 签名请求、封存 reservation 绑定、原子一次性消费、全文件复验、冻结 `StrategyArtifact`/显式判定策略到既有 Runner 的固定入口和 evaluator 签名回执；真实批次仍需把该固定入口与密钥部署到独立主机。 |
| M0 锁定 OOS | 已有工程合同，尚无真实批次 | legacy 共享缓存永远只能作 `DEMO`，不能追溯成为未见锁定集或冒充封存快照。每个正式批次封存自己的 train/valid/locked 分区与数值；签名跨家族总账已接线；认证数据到实际策略执行仍有工程缺口。 |
| M1 staged ingest 与 snapshot | 工程门禁通过，当前快照未获研究认证 | 已实现 10 个 `<=2100` 或项目账户实测的 Tushare 白名单 endpoint；默认 `all` 使用其中 8 个，参数化的 `index_weight` / `index_daily` 必须显式选择。生产 capture 固定 HTTPS 且禁止跳转，把每次 JSON response body 原字节内嵌到对应 DataFrame Parquet，发布时复验 request/body hash 和 body→DataFrame 等价性。另有项目级跨进程限流、staged Qlib conversion、不可变 snapshot/manifest、sealed DEV session、完整证券×会话质量网格、请求范围内跨快照内容差异和相应 CLI。`stk_limit`、生命周期、点时指数日程、DEMO 基准、dividend 诊断和精确 `suspend_d` S/R 成交状态均已贯通。历史 available-at、`suspend_d` 完整性、公司行动来源、基准收益口径和供应商修订语义继续作为每个快照/批次的显式 blocker。 |
| M2 仿真/会计 | 工程门禁通过 | 继续复用 `DailyBacktestRunner`；A 股成交路径具有账户级 T+1、下一开盘因果时序、涨跌停/停牌/部分成交/费用路径、独立逐日 NAV 恒等式和确定性账本 hash。显式现金/送转指令不推断税务、日期或分数股规则，并绑定 schema-v3 证据重建。13 类非抵消金标已可执行；研究晋级仍需具体批次快照的数据源认证，owner 的外部平台比较不是项目门禁。 |
| M3 指标/证据 | 工程门禁通过 | 自校验证据包、精确日期分区指标、严格 Brinson 归因平账和独立账务/指标/账本重建已通过；基准收益口径与干净环境策略重执行仍阻断研究级结论。 |
| M4 实验隔离 | 工程门禁通过 | append-only family/attempt 按 `(run_id, attempt)` 计数，SSE 日历嵌套 walk-forward 的候选评分、唯一 OOS、精确收益日程与 result hash 由聚合门逐项重建，再与冻结前零 LOCKED 访问证明绑定；错误 CPCV 入口关闭。唯一次 locked-vault 访问/签名回执及冻结策略固定执行入口已实现；独立主机部署和正式 campaign 仍阻断研究晋级。 |
| M5 AI 生成 | 已有覆盖合同通过 | 真实 MiniMax-M3 与 mock 可区分；不可变 `StrategyArtifact` 绑定模型、代码、字段、时序、策略自定调仓/持有和参数约束；AST、受限子进程及输入裁切已有回归保护。任意 Python 的 OS 隔离降级与 class 持久状态仍未认证，候选晋级还依赖具体批次的 M0–M4 证据。 |
| M6 自动优化 | 工程门禁通过 | 单一 orchestrator 统一参数/代码候选，绑定 sealed 数据与基准，记录所有成功/失败，用硬约束和确定性排名推荐候选；只有人工动作能冻结，且不等于研究晋级。 |
| M7 稳健性/容量 | 开发侧覆盖合同通过 | 完整家族 bootstrap/Reality Check/DSR、精确同日历 CSCV/PBO、有预算的串行扰动回放、AUM×参与率×流动性订单回放与身份绑定聚合门已有验证；签名跨家族总账与全历史 M7 核验已接线，唯一 locked OOS 尚未运行，不能研究晋级。 |
| M8 工作台/前向 | 可选工程能力 | 本机 Web 已有 DEMO 策略生成/回测/有界 M6/规范 M7 白名单与 job/hash-chain 监督面板，前向决策和次日 M2 回放可作为诊断；未运行不会阻塞导出。 |
| M9 产品化 | 工程基础完成，等待正式 campaign | 角色分离 Ed25519 生命周期允许 `LOCKED_OOS_PASS` 直接进入导出审批，也兼容可选 `FORWARD_OBSERVED`；导出包含确定性重放契约，导出即为项目终点。 |

当前实现中的数据和研究限制包括静态股票池、点时市场状态不完整、公司行动来源尚未认证和
基准口径未固化。这些限制意味着现有结果只能按 `PLAN.md` 的可信度标签使用，不能被描述
为研究级或可实盘。

新增数据认证路径只签发 `DEV_DATA_ONLY` 权限。七类来源签名事实必须与不可变快照实际
RAW/Qlib 对象逐项一致；独立来源信任策略、owner 签名请求和封存协议共同绑定权限。
认证 v1 支持已证实无公司行动的完整快照；v2 支持源事实完备、固定净额税处理且无需推断
日期或零股规则的现金/送转及组合事件。合成证据不能取得生产权限。
独立 `execute-backtest` 入口核验额外的 owner 执行签名、真实 campaign 历史和试验额度，
通过既有 Runner 执行严格隔离的三种无持久记忆策略，并重算全部成交风险。策略进程只能
读取裁切后的序列化行情及声明的运行依赖目录，无法读取工作区、凭据或 Locked 对象；
当前 macOS 后端不可用时拒绝执行，不降级。完整环境身份仍不是外部远程证明。
该路径不能绕过 M2/M4/M7、候选生命周期或一次 Locked OOS；普通 CLI/Web 的策略入口
仍保留 DEMO 限制，正式 M6/M7 批次执行、持仓期限/purge 和持久状态合同仍缺接线。
具体合同与操作边界见 [`RESEARCH_WORKFLOW.md`](RESEARCH_WORKFLOW.md)。

`data/protocols/default.yaml` 是 `0.0.0` 未封存草案，当前包含展开后的
`TBD-USER` 字段。这是有意的 fail-closed 状态，不是已设定的默认研究参数。

## 3. 当前已跟踪组件

```
src/
├── data_access/              # context/permit、审计、不可变 DEV snapshot、locked vault 骨架
├── data_layer/
│   ├── tushare_fetcher.py
│   ├── staged_ingest.py
│   ├── data_quality.py
│   ├── corporate_actions.py
│   ├── index_universe.py
│   ├── universe.py
│   └── qlib_converter.py
├── backtest/
│   ├── runner.py              # DailyBacktestRunner
│   ├── settlement.py          # A 股 T+1 可卖/冻结结算恒等式
│   ├── costs.py
│   ├── a_share_rules.py
│   ├── file_exchange.py
│   ├── quote_provider.py
│   └── signals/
├── strategy_factory/
│   ├── generator.py
│   ├── llm_client.py
│   ├── validator.py
│   └── registry/baselines/
├── evaluation/
│   ├── metrics.py
│   ├── attribution.py
│   ├── corporate_action_reconciliation.py
│   └── reports/
├── anti_overfit/              # P5 EXPERIMENTAL 原型
├── optimization/              # 参数优化基础
├── forward_validation/       # 可选决策冻结、次日 M2 回放与 review 诊断
├── productization/           # M9 签名生命周期、撤销、clean replay 与不可变导出候选
├── research_protocol/
├── research_certification/   # 七类来源事实、物理快照对账、不可伪造的进程内认证对象
└── web/                       # 本机 operator UI + 精确写白名单 + 持久幂等作业
```

CLI 包含 `data`、`backtest`、`generate`、`optimize`、`anti_overfit` 和 `research`。`research`
只负责证据核验、准备未签请求、验签和授权诊断，不读取私钥或启动策略。目录和文件名
不代表研究门禁已经通过；CLI 只应作为应用入口，不应复制回测、验证或晋级逻辑。

M9 的批准是导出包之外的签名投影，避免循环 hash；撤销是另一条只追加签名链，不会改写
原 `EXPORT_APPROVED` 事件。`EXPORT_CANDIDATE` 自身始终保持 `export_approved=false`，只有当前
未撤销且绑定同一 manifest 的生命周期状态才能生成有效批准收据。evidence-only clean replay
只证明 frozen lock 下 wheel 安装和证据重建，固定声明没有执行策略。full-strategy
clean replay 则从 evidence 绑定的 execution recipe 重建全部输入，用安装后的 CLI
重跑策略，并比较账本、会话、成交/订单、会计残差和指标指纹。benchmark owner approval
也作为 inventory-bound 输入在安装态重验；2026-08-17 的检查点报告 hash 为
`e97bb96d…6d0cd53`。它只关闭确定性工程缺口，
不能将 DEMO/EXPERIMENTAL 输入晋级成研究或实盘结论。

## 4. 当前运行路径

当前不可变 DEV 数据路径是：

```text
Tushare allowlist（≤2100 权限）
  → 固定 HTTPS，禁止 redirect/content decoding
  → 隔离 workspace 中逐请求 JSON body + DataFrame Parquet shards
  → 校验并转换为新的 Qlib tree
  → canonical manifest + 全对象 hash + 原子只读 DEV snapshot
  → sealed DevDataSession
  → FileFeatureExchange / FileQuoteProvider
  → DailyBacktestRunner
  → 指标与 HTML 报告
```

所有公开 CLI 和 Web 计算入口在进入该路径前均须取得 `DevDataSession`。其 `permit` 绑定
context、window、root、resource 与 inode，DEMO 派生子窗口只能缩小。普通 `DEMO` 回测的 `start/end`
是每次运行自行选择的窗口，并不设置锁定 OOS；legacy 共享缓存也永远只可用于此用途。正式
研究批次在 `ResearchProtocol` 封存前选择完整 train/valid/locked 分区，封存后不得修改；换
分区必须新建或 clone 批次。即使用户提供已封存协议，在 M1/M2/M4 尚未认证时也不会开放
策略的 `RESEARCH` 执行。复制或改名批次不证明数据重新未见，也不能清空相关试验。

独立的 `authorize_research_run` 验证 owner 请求签名、证书及信任策略 hash、协议/快照身份、
股票池、基准口径、完整 DEV 范围与到期时间后，记录审计并签发进程内数据 capability。
`DevDataSession` 在根目录和资源使用时重验该 capability；普通构造对象或诊断 JSON
不能升级权限，传统 `authorize_run(research_capable=True)` 仍不授予研究资格。
本版 RESEARCH session 日期必须精确等于证书完整快照范围；若需缩小范围，必须先物理隔离为
新 snapshot 并重新认证。底层策略执行适配器也拒绝用 `DEV_DATA_ONLY` 直接运行策略。
完整来源事实不会由当前历史回填推断生成；现有真实快照继续 `DEMO/UNVERIFIED`。

M1 的基础垂直链已经贯通。`staged_ingest` 在网络前冻结完整请求计划，只允许十个
`<=2100` 或经项目账户实测可访问的 endpoint；默认 `all` 使用其中八个，
`index_weight` / `index_daily` 都必须同时给出显式指数代码。`index_weight` 额外请求前一
完整月作为窗口起点的因果种子。为打破“抓行情前必须知道历史成员、知道历史成员前又要先抓
权重”的循环，`discover-index-pool` 可先生成 create-only 的 `PLANNING_ONLY` 成分并集；它只
绑定请求计划与响应 body hash，不是数据快照或研究证据。来源协议只用于审计；与 DEV 内容
快照相同，规划并集可跨批次复用。正式 snapshot 必须在相同窗口和指数请求合同下由当前协议
重新授权、请求并封存权重，发现池漏掉任何返回成分就 fail-closed。生产 adapter 保留每次 HTTPS JSON body 的原字节，
严格解析出 DataFrame 后深拷贝、校验并单独写入 Parquet，
再回读复验，绝不并入 legacy cache。`convert_staged` 使用官方 SSE 开市日历，将这些 shards
转换到新的 Qlib tree，并校验日期、主键、OHLC、数值范围及 raw/qlib content sets。publisher
逐对象哈希、记录上海市场日期的信息水位，写 canonical manifest 并原子发布为只读 snapshot；
加载时先检查当前协议窗口，再验证审计、manifest 和全部对象，最后签发 sealed
`DevDataSession`。生产 CLI 为 `python -m cli.data publish-snapshot`；回测、带回测的生成、
参数/代码优化和 P5 可用 `--data-snapshot` 选择已发布内容，运行 manifest 同时记录 snapshot
ID、manifest hash 与授权窗口。选择失败绝不回退 legacy cache。旧 `pull`/`convert` 仍
fail-closed。
`publish-snapshot --plan-only` 在创建 store/staging 或网络客户端前输出脱敏请求成本和 plan
hash。正式抓取对瞬时网络异常使用有上限退避重试；供应商拒绝、凭据回显、响应格式或数据
合同错误不会重试。

`data_quality` 只从 sealed manifest 库存取表名，再通过 `DevDataSession` 的同一文件描述符
内容 hash 复验读取每个 Parquet shard。`assess-snapshot` 复验全局/逐 endpoint request plan，
把授权 SSE 日历与股票池展开为状态网格，并输出逐股缺失日期、数值/生命周期异常、
逐源字段及内容集 hash。`compare-snapshots` 以规范 `endpoint + params` 为比较范围：
范围新增/删除与相同范围的响应内容变化分开记录，不推断供应商修订顺序、业务主键或停牌原因。
sealed 回测把规范质量报告作为 evidence artifact，并在 `run_config` 中绑定其 hash 和 blocker；
证据复验会严格重建报告并交叉核对 data snapshot 身份、授权窗口及 blocker 集合。

新生产 capture 在 Arrow schema metadata 中封存 identity-encoded Tushare HTTPS JSON body
原字节，manifest 绑定 request/body/Parquet hash，sealed reader 通过同一文件描述符重验。
测试注入的 DataFrame-only adapter 以及旧快照仍会保留原始响应缺失 blocker；不做追溯认证。
DEV snapshot 是可跨研究批次复用的内容快照；每次读取仍由当前批次的 permit 和 OOS 边界重新
授权，只有 LOCKED vault 按研究批次隔离。固定限流状态在本项目内跨进程共享，但无法协调使用
同一 token 的其他项目。`stk_limit` 的每日官方上下限价已随快照转换并由成交规则优先使用；
publisher 也输出基础覆盖摘要。回测消费层逐个授权并合并 `stock_basic` shards，依据
`list_date/delist_date` 区分 ACTIVE、NOT_LISTED、DELISTED 与 UNKNOWN_NO_QUOTE；退市持仓没有终止处置事件时立即 fail-closed。
封存的 `index_weight` 由授权 loader 还原为带完整日程 hash 的点时成员表；只有显式选择
`--index-universe` 时启用，不存在平台默认指数，也不会回退静态池。Runner 按信号日过滤策略
可见成员，并记录成分快照年龄和池外持仓。供应商 `trade_date` 的历史 available-at 尚未独立
证实，因此该链仍为 `DEMO/UNVERIFIED`；官方规则与认证缺口记录在
[`INDEX_UNIVERSE_SEMANTICS.md`](INDEX_UNIVERSE_SEMANTICS.md)。`dividend` 保持 RAW
passthrough；sealed ledger 只保留
`div_proc == 实施` 候选，记录 process 计数、异常、歧义和确定性 hash，不采用 latest-wins。
精确重复的 provider 行保留多重性并将对应候选标为阻断异常，不静默去重或重复入账。对账器只比较
同一 data-session 谱系中独立观测的官方前收、复权因子与唯一无异常事件；因子反推前收不得作为证据，
无法解释的变化标记 `UNKNOWN_ACTION`。两个 sealed ledger 还可比较完整行指纹多重集，分别记录新增与
消失的指纹；由于供应商没有业务主键、修订序号或完整性契约，消失不等于取消，新增也不被命名为修订。
该账本/对账/差异诊断始终 `research_ready=false`，不参与 Runner 入账。
封存的 `index_daily` 只在显式 `--benchmark-index` 时加载，复验完整请求集合并要求逐日匹配 SSE
开市日；回测证据包保存点位和口径诊断。接口本身不能证明代码是价格指数还是全收益指数。
可选 semantics attestation 会安全读取并哈希发行方方法文档、provider 映射和独立官方点位，要求
参考点位完整覆盖同一 SSE 日历，并使用调用方显式给出的误差容限逐点比较。该机制不解析文档
替 owner 作判断，也不认证 URL、历史 `available_at` 或 provider 完整性。Owner 已将
`000300.SH` 的价格指数含义和 `0.0051` 点容差绑定到内容哈希决策记录；加载后状态为
`DEMO_SEMANTICS_OWNER_CONFIRMED`，但仍不是 campaign 选择或密码学晋级签名。封存的
`suspend_d` 以精确 `S/R` 事件构建
可空状态日程，只有明确 `S` 才将证券会话标记为 `SUSPENDED`；缺行仍为未知。
M1 平台工程门禁已通过；当前真实快照仍不具备真实指数覆盖认证、
`suspend_d` 返回完整性、可供精确入账的公司行动事实源、campaign 明确选择的
基准、逐字段 PIT available-at 和跨快照供应商修订/异常认证，
因此它们保持 `DEMO/UNVERIFIED`，不得晋级具体研究批次。

`DailyBacktestRunner` 使用 A 股规则、交易成本和日频数据进行模拟；Qlib 只负责数据存储
与读取。M2 工程门已确认保留该内核作为统一回测、稳健性回放和前向影子回放核心；
这不等于研究级认证，后者仍需 M1 事实源认证。
CLI、优化、服务和未来本机 UI 的公共默认已冻结为
[`quantfactory.core-execution.v1`](CORE_INTERFACE_V1.md)，其 canonical hash 是
`a50ea683a204f3df9ddbee0a295b70ef60031d07551911b182af78690352db04`；
任何语义变化都必须新建契约版本，不能静默修改现有默认。

2026-08-12 对 Qlib、RQAlpha 和 LEAN 的公开架构进行了取舍。不整体替换当前内核：
Qlib 现有的 strategy/executor/exchange 解耦适合继续作为研究数据与执行边界，但其通用默认
不替代本项目已实现的 A 股日频因果时序；RQAlpha 是可扩展的中国市场事件引擎，
但迁移会重做 sealed data session、实验审计和 evidence 重建；LEAN 的组合架构更庞大，
且其默认现实模型不是 A 股账户规则。本项目只吸收 LEAN 最有价值的结构原则：将成交、
费用、滑点/冲击、结算与公司行为做成独立、可替换、可重放的 reality models，仍由
同一 `DailyBacktestRunner` 编排。
架构依据见 [Qlib backtest 组件](https://qlib.readthedocs.io/en/v0.6.2/component/backtest.html)、
[RQAlpha 项目说明](https://github.com/ricequant/rqalpha) 和
[LEAN reality modeling](https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/key-concepts)。

该内核现在还会从现金、独立收盘估值、应收、其他资产和负债重新计算逐日 NAV；仅使用
IEEE-754 运算误差容差，任何不平立即终止。订单、成交、公司行动、日账、持仓和配置进入
确定性账本 hash。`AShareEquityT1SettlementModel` 在账户层记录总持仓、可卖和当日买入冻结股数，
每日硬校验 `total = sellable + frozen`；普通账本使用 schema v2，显式公司行动日程则
使用带 schedule hash 的 schema v3，并将结算模型与日证据一同
封存，旧 v1 证据仅作兼容重建。这里复用了原执行架构，只增强 A 股边界和可核查性。

评价层把 full/development/window-OOS/locked-OOS/forward 的精确收益日集分开计算，
不会用 `min..max` 重新纳入留出日。证据重建先校验全部文件 hash，然后从日账、
持仓、订单和成交重算会计恒等式、指标与账本 hash。这是结果重建，不是干净环境的
策略代码重执行；后者仍需完整封存传递依赖。

M6 只通过 `run_bounded_optimization` / `cli.optimize orchestrate` 统一评估预先声明的
参数和不可变 AI 策略候选。训练与验证共用同一 sealed DEV snapshot、成本、基准和
seed；执行前记账，并将同一家族的所有 run 累计到既有预算。完整记录失败候选，预算耗尽时
fail-closed。M4 的 pre-freeze proof 把 family
全部 run ID 与 data-access audit 哈希链绑定；任意 LOCKED 访问尝试（包括 deny）都使逻辑证明
失败。该证明明确返回 `research_ready=false`，不代替外部物理隔离。

## 5. P5 的固定限制

仓库中旧 P5 原型涵盖三段切分、Walk-forward、错误的区间式 CPCV、Holm、启发式容量估计和
参数平原等组件。这些旧 P5 报告永久标记为 `EXPERIMENTAL`，公开的不安全 CPCV 入口保持
fail-closed，不能用于冻结候选或解锁锁定 OOS。

M7 工程路径与旧原型分离：`family_statistics.py` 在同一 OOS 日历上完成共享重采，
`pbo.py` 只分析预先计算的同日历收益矩阵，`perturbation.py` 与 `capacity_surface.py`
串行新建现有 `DailyBacktestRunner`。`m7_gate.py` 拒绝候选/家族/日历身份错配，且没有可抵消
关键失败的综合分。这些开发报告仍固定 `research_ready=false`；它们只证明 M7 工程合同，
不代替正式批次的唯一外部 locked OOS。
Web M7 还须从真实注册表复核完整家族及内容 hash。旧版缺少执行前记账或完整家族证据的
报告不能自动沿用；必须保留全部历史与已用预算，清空记录或改名不会使证据有效。

## 6. 不构成研究晋级的工作区能力

以下代码已作为工程/交互能力交付，但不得据此宣称候选已通过研究晋级：

- `cli/web.py` 与 `src/web/`：本机 FastAPI Web 交互层；M0 边界限制回环客户端和
  精确 DEMO 写白名单。它只能调用共享生成/回测/M6/M7 服务，不提供研究晋级权限。
- `src/optimization/code_iter.py` 不再是可独立晋级的选择器；只有 M6 orchestrator 统一
  记账和约束后的候选评估才算 M6 工程产物。

这些原型可以继续用于开发，但它们不能借用已经通过的 M0–M4 工程结论冒充研究级能力；
具体批次仍须提交并逐项通过自己的协议、数据、内核和实验隔离证据。

## 7. 规划中的目标路径

目标研究路径不是把现有组件直接串联后自动晋级，而是遵循 `PLAN.md` 的硬门禁：

```text
人工研究协议
  → 不可变数据与策略产物
  → 统一因果仿真内核
  → 开发集与内层 Walk-forward
  → 受预算约束的优化
  → 人工冻结候选
  → 唯一一次锁定 OOS
  → 人工审批与策略证据包导出
```

该路径中的股票池、基准、风险约束、流动性阈值和每个研究批次的 train/valid/locked 分区仍需要
由用户在研究协议中确认；分区封存后不可修改，改窗口须新建或 clone 批次。Web 范围已确认为
local-only。持有与调仓属于策略产物；初始资本以及普通回测的 `start/end` 属于逐次运行场景，均
不再作为平台初始化问题反复询问。系统不得自行发明会影响研究结论的默认值。
这些参数决策之外，单候选签名执行与严格隔离已有工程验证，正式批次执行及持久状态仍须完成认证；跨家族累计的签名账本须绑定实际批次证据；
新建或 clone 批次必须保留相关历史，不能恢复已查看数据的未见属性。

P6 已收敛并归入 M8 的可选前向诊断，而不是虚拟账户或交易系统。
`ForwardObservationLedger` 只记录已封存数据身份、理论信号/订单、次日 M2 回放和人工复核；
它不下单、不接券商、不承担执行验证责任，也不构成导出门禁。若使用 `LIVE_FORWARD`，决策
仍必须在信号日首次固化，次日回放必须使用更晚可用的封存数据。

2026-09-08 owner 授权的“每日模拟盘”使用 `src/simulation/daily.py` 与单独的
`daily-paper.sqlite3` 只追加记录，通过本机 Web 调度可终止子进程。它冻结已有回测场景，
在交易日 09:00 使用截至前一收盘的完整 DEV 快照产生今日理论操作，并通过同一
`run_forward_replay` 内核验证此前到期计划。盘前实际生成时间不会回填为信号日冻结时间，
因此不冒充 `LIVE_FORWARD` 证明，也不改变任何导出或研究门禁。详见
[`DAILY_PAPER.md`](DAILY_PAPER.md)。

## 8. Owner 项目外可选交叉检查

外部平台不属于 QuantFactory 架构、数据源、阶段或导出门禁。Owner 如在项目外自行交叉检查，
本项目不跟踪、审批或记录其结果。
为使比较有意义，应使用相同的：

- 日期范围和交易日历；
- 股票池；
- 价格与复权口径；
- 成本、滑点和成交参与率；
- 信号时点、交易时点及成交规则。

仓库提供的通用逐日账户比较器只帮助 owner 定位首个差异；它不改变项目门禁，
也不得为了强行对齐而调整仿真假设。

## 9. 开发与验证命令

```bash
conda env create -f environment.yml
conda run -n quant_factory python -m pip install -e ".[dev]"
conda run -n quant_factory python -B -m pytest -q
conda run -n quant_factory ruff check src cli tests
conda run -n quant_factory black --check src cli tests
```

`environment.yml` 声明 Python 3.11；项目依赖和可选开发依赖由 `pyproject.toml` 声明。不要把
某台机器的临时安装版本写成仓库已验证的长期架构事实。
