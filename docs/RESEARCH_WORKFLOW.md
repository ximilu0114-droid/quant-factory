# 研究数据认证、授权诊断与受控执行

本流程把研究数据权限绑定到已封存的具体批次、已发布的 DEV snapshot、逐项数据事实、独立信任的数据来源公钥及 owner 签名。数据诊断命令不运行策略；单候选及固定目录 DEV 批次执行入口还要求独立执行签名、完整 campaign 历史和实际 OS 隔离。它们不自动封存批次或解锁 Locked OOS，也不把执行完成等同于策略通过防过拟合验证。状态核对日期：2026-09-06。

当前仓库尚未完成真实生产数据认证。现有 Tushare 快照缺少的历史可用时点、修订完整性和公司行动事实等来源证据，必须由可核查的来源补齐；`BLOCKED` 是预期结果。合成测试只证明工程契约，永久标为 `SYNTHETIC_TEST_ONLY`，即使 owner 正确签名也不能取得生产研究权限。

TuShare 安全连接已在显式 `direct` 路由下恢复，固定两次真实 `trade_cal`/`daily` 请求成功；
这是安全传输和小样本原始数值检查，尚不是历史数据认证。对应入口与证据见
[DATA_EVIDENCE_FEASIBILITY.md §8](DATA_EVIDENCE_FEASIBILITY.md#8-2026-09-06直连成功来源诊断入口已可执行)。

## 输入文件与信任边界

2026-09-06，owner 已明确委托按合理方式直接推进实现、测试及策略迭代。既有授权范围内的
日期、股票池、风险计量和数值限制可由受委托的实现者预先选定、说明并固化，不再以等待
逐项指标确认作为工程阻断。新批次采用已选的双边换手与同证券同日累计参与率口径；
具体定义见 [EXECUTION_RISK_MEASUREMENT_PROPOSAL.md](EXECUTION_RISK_MEASUREMENT_PROPOSAL.md)。
本委托不改变已封存历史，也不允许根据试验结果降低门槛、填造来源事实或恢复已用预算。

**决策委托与密码学身份是两个职责。** 正式协议及执行请求仍需完整字段，并由既有
`RESEARCH_OWNER` 签名身份绑定具体授权范围；来源签名仍须来自独立可信来源。
这不要求为同一授权重复向用户征求口径确认，也不允许 CLI 自动填写遗漏数值、生成新的
来源身份、自动裁切日期或沿用其他批次的 Locked OOS。

| 输入 | 要求 |
| --- | --- |
| `--protocol` | 完整、已封存且通过 `assert_research_ready` 的协议 YAML。封存仍使用独立的现有协议流程。 |
| `--snapshot-store` | 已原子发布的不可变 DEV snapshot store；不接受普通 raw/Qlib 目录替代。 |
| `--data-audit-ledger` | 该 snapshot 发布时的原始审计账本。新建空账本不能证明发布来源。验证会向原审计链追加核验或授权诊断事件。 |
| `--evidence-request` | `quantfactory.research-data-certifier.v1` 或显式公司行动 `v2` 的严格请求 JSON，指定完整 snapshot 范围和七类源文件 hash。不是 `ready=true` 声明。 |
| `--evidence-root` | 上述源签名事实文件所在目录。相对路径、内容 hash、来源签名及事实均须通过验证。 |
| `--data-trust-policy` | 独立配置的可信数据来源公钥、允许的证据类型及来源类别。不得从证据包自动接受来源自带的新公钥。 |
| `--approved-data-trust-policy-hash` | 数据核验/请求准备时独立批准并固定的策略 hash。正式授权诊断从 owner 已签请求读取这个 hash。 |
| `--approval-trust-policy` | 现有 `quantfactory.lifecycle-trust-policy-public.v1` 公钥 JSON，覆盖五种审批角色。运行请求必须由 `RESEARCH_OWNER` 角色签名。 |

CLI JSON 必须是 UTF-8 object，拒绝重复字段、NaN、Infinity、数值溢出、未知 schema 字段及越界路径。外部操作文档最多 8 MiB，采用单次打开同一文件描述符的有界读取和前后身份检查；拒绝符号链接、硬链接、多用户可写文件及非普通文件。snapshot 和来源事实由各自的专用验证器读取。

CLI 不提供私钥参数，不创建密钥，不载入或保存审批私钥。公钥与签名请求可以进入操作目录；私钥留在已有的独立审批环境。

## 七类数据事实

v1 `evidence-request` 的 `scope` 必须精确包含 `protocol_hash`、`snapshot_id`、`manifest_hash`、`window`、`securities`、`fields`、`universe_id`、`benchmark_id`、`benchmark_return_basis`、`session_cutoffs`；v2 还必须包含 `corporate_action_account_policy`。窗口和证券/字段范围覆盖完整 snapshot，不能只认证根目录的一小部分后开放整个根目录。每个开市会话的决策截止时刻必须明确且带时区。

| 证据类型 | 核验目的 |
| --- | --- |
| `availability_revision_journal.v1` | 每个数据单元的完整修订序列、发布时间与可用版本；决策时刻之后的数据不能进入。 |
| `security_lifecycle.v1` | 上市/退市及其可用时点。 |
| `daily_universe.v1` | 每个会话当时的成员及其可用时点。 |
| `daily_market_state.v1` | 明确的逐证券逐日市场状态；UNKNOWN 不能冒充 ACTIVE。 |
| `daily_corporate_actions.v1` / `v2` | v1 证明无公司行动；v2 核对有源事实的现金、送转及组合事件，生成实际入账指令。动态持仓期补税、未确定到账/可售日期或零股处理仍阻断。 |
| `daily_benchmark.v1` | 基准身份、价格/全收益口径、逐日数值和可用时点。 |
| `daily_completeness.v1` | 完整日历及每个证券/字段/会话的数据观测。 |

来源事实还须与已发布 snapshot 的实际 raw/Qlib 字节、证券和字段清单对账。签名只证明来自配置的来源，不能代替缺失的事实、把合成数据改成生产数据，或覆盖不一致的数值。精确 schema 由 `src/research_certification/contracts.py` 定义；版本变化必须重新准备并审阅请求。

v1 的支持范围有限：RAW 必须符合验证器的精确列合同，Qlib 对象、内嵌 provider response 和
Parquet 元数据也必须通过范围检查；无法解释的额外字段不会被忽略。默认采集得到的宽表、
有公司行动的历史和现有未认证快照，不能直接套上来源签名就通过。v2 还要求 owner scope
固定账户税/零股合同，并核对原始完整事件行、版本、登记/公告/除权/到账/可售时点及复权因子。
`suspend_timing` 可作为全空的兼容列；非空盘中时段尚无对应源事实合同，继续阻断。来源事实 JSON 每类最多
64 MiB，超出时明确阻断，不截断事实或抽样放行。该上限是解析资源边界，不是研究阈值。
决策截止时刻可使用等价的带时区表示，但必须属于上海市场的相应会话日期。

## 1. 核验数据证据

以下环境变量表示在既有授权范围内已明确并记录的文件与值，示例本身不提供运行时默认参数。先分别设置这些值，再运行命令。

```sh
conda run -n quant_factory python -B -m cli.research data verify \
  --protocol "$PROTOCOL" \
  --evidence-request "$EVIDENCE_REQUEST" \
  --evidence-root "$EVIDENCE_ROOT" \
  --data-trust-policy "$DATA_TRUST_POLICY" \
  --approved-data-trust-policy-hash "$APPROVED_DATA_POLICY_HASH" \
  --snapshot-store "$SNAPSHOT_STORE" \
  --data-audit-ledger "$DATA_AUDIT_LEDGER" \
  --actor "$ACTOR"
```

成功退出码为 `0`，返回 `status=VERIFIED`、证书/范围/快照 hash、证据类别及 `research_authorized=false`。这只是数据证据诊断。失败退出码为 `2`，返回 `status=BLOCKED` 和脱敏原因。

## 2. 准备未签名请求

```sh
conda run -n quant_factory python -B -m cli.research request prepare \
  --protocol "$PROTOCOL" \
  --evidence-request "$EVIDENCE_REQUEST" \
  --evidence-root "$EVIDENCE_ROOT" \
  --data-trust-policy "$DATA_TRUST_POLICY" \
  --approved-data-trust-policy-hash "$APPROVED_DATA_POLICY_HASH" \
  --approval-trust-policy "$APPROVAL_TRUST_POLICY" \
  --snapshot-store "$SNAPSHOT_STORE" \
  --data-audit-ledger "$DATA_AUDIT_LEDGER" \
  --actor "$ACTOR" --run-id "$RUN_ID" --nonce "$NONCE" \
  --purpose "$PURPOSE" --start "$RUN_START" --end "$RUN_END" \
  --expires-at "$EXPIRES_AT" --output "$UNSIGNED_REQUEST"
```

`PURPOSE` 只能为 `backtest`、`generate`、`optimize` 或 `anti_overfit`；它记录审批意图，不启动该操作。`RUN_ID` 和 `NONCE` 必须显式填写并保留；`EXPIRES_AT` 必须是带时区时间。本版运行日期必须精确等于证书完整 snapshot 日期，且全部位于协议 train/valid 内，不能申请小窗口后获得整个数据根。需要更小范围时须准备物理隔离的新 snapshot 并重新认证。

命令重新核验证据，在 `UNSIGNED_REQUEST` 创建可审阅 JSON，拒绝覆盖已有文件。准备请求时须核对批次、用途、日期、证书 hash、两类 trust-policy hash 和失效时间；随后按既有授权及密钥职责在独立审批环境中签名。该步骤记录实际授权身份，不替代来源核验，也不表示日常实现需要重新获得口径授权。该 CLI 没有签名命令。签名对象为未签请求 `to_dict()` 的 UTF-8 canonical JSON（字段排序、无额外空白、禁止非有限数），外层已签请求包含 `request`、`request_hash`、`key_id`、`algorithm="Ed25519"`、base64 `signature` 和版本化 schema。协议库的 `ResearchRunRequest`/`SignedResearchRunRequest` 定义精确字节合同。

## 3. 检查已有签名

```sh
conda run -n quant_factory python -B -m cli.research request verify \
  --signed-request "$SIGNED_REQUEST" \
  --approval-trust-policy "$APPROVAL_TRUST_POLICY"
```

成功只表示请求 hash、owner 角色签名和失效时间通过检查，返回 `SIGNATURE_VERIFIED`。此命令不读取 snapshot 或数据事实，不授予研究权限。

## 4. 完整授权诊断

```sh
conda run -n quant_factory python -B -m cli.research authorize-diagnostic \
  --signed-request "$SIGNED_REQUEST" \
  --approval-trust-policy "$APPROVAL_TRUST_POLICY" \
  --protocol "$PROTOCOL" \
  --evidence-request "$EVIDENCE_REQUEST" \
  --evidence-root "$EVIDENCE_ROOT" \
  --data-trust-policy "$DATA_TRUST_POLICY" \
  --snapshot-store "$SNAPSHOT_STORE" \
  --data-audit-ledger "$DATA_AUDIT_LEDGER"
```

该命令先验证 owner 签名，再按其绑定的信任策略、批次及 snapshot 范围加载已发布数据，重验原始来源事实，最后申请本进程内的 `DEV_DATA_ONLY` 数据权限。假签名、过期请求、缺证据、错误原审计账本、Locked 越界及合成证据均明确 `BLOCKED`。

只有全部条件满足时才返回 `AUTHORIZED_DIAGNOSTIC`。输出明确标记 `capability_exported=false`、`execution_started=false` 和 `existing_cli_web_research_paths_enabled=false`：诊断 JSON 不能在另一个进程中恢复为 capability，也不能用于把普通构造的 `RunAuthorization` 变成已授信权限。后续实际执行入口必须在本进程内重新验证并持有真实 capability，不能读取诊断 JSON 自行升级。

本命令不会开放现有 DEMO-only 回测、生成、优化 CLI 或 Web 的研究路径；底层策略执行适配器仍拒绝直接使用 `DEV_DATA_ONLY`。跨家族累计已有独立的签名总账和全历史 M7 入口，见 [CAMPAIGN_WORKFLOW.md](CAMPAIGN_WORKFLOW.md)；其工程验证不认证研究独立性。候选生命周期、一次 Locked OOS 及人工导出审批仍是独立门禁；`DEV_DATA_ONLY` 不代表 `RESEARCH_CANDIDATE`、`LOCKED_OOS_PASS` 或任何交易许可。

准备新请求、修复证据或重放 M7 时必须保留原审计账本、实验记录和已用预算。删除历史、换 run ID、改名家族或 clone 批次不能恢复试验额度，也不能把已查看的数据变成未见 OOS。

## 5. 独立签名的单候选 DEV 回测

实现位置：`src/research_protocol/execution_contract.py` 定义执行合同的全部必填字段；
`src/research_protocol/execution.py` 负责封闭执行，不接受调用方替换策略工厂、Exchange 或回测回调。
执行请求使用已有 `RESEARCH_OWNER` 公钥策略验证，不增加审批角色，也没有私钥 CLI 参数。

执行签名绑定同一数据批准、证书/快照/协议、campaign/revision/authority、已注册 family 与
attempt、总账 head 和包含终态结果的完整 history、artifact/参数、完整成本、初始资金、
warmup/score 窗口、cutoff、公司行动合同及日程、风险与资源合同、nonce/expiry。各项必须明确
填写，不提供数值默认。风险计量的具体定义见 [EXECUTION_RISK_MEASUREMENT_PROPOSAL.md](EXECUTION_RISK_MEASUREMENT_PROPOSAL.md)，须随该批执行合同明确签名。

```sh
conda run -n quant_factory python -B -m cli.research execute-backtest \
  --protocol "$PROTOCOL" \
  --signed-request "$SIGNED_DATA_REQUEST" \
  --signed-execution-request "$SIGNED_EXECUTION_REQUEST" \
  --approval-trust-policy "$APPROVAL_TRUST_POLICY" \
  --evidence-request "$EVIDENCE_REQUEST" --evidence-root "$EVIDENCE_ROOT" \
  --data-trust-policy "$DATA_TRUST_POLICY" \
  --snapshot-store "$SNAPSHOT_STORE" --data-audit-ledger "$DATA_AUDIT_LEDGER" \
  --campaign-ledger "$CAMPAIGN_LEDGER" --campaign-authority "$CAMPAIGN_AUTHORITY" \
  --campaign-trust-policy "$CAMPAIGN_TRUST_POLICY" \
  --artifact "$ARTIFACT" --output "$EXECUTION_EVIDENCE"
```

现支持 close→next_open、真实 A 股交易单位及历史税费模式、已认证指数池、previous_day
成交量参考。OHLC、前收、成交量/额、复权因子和官方上下限价必须全部有证据；物化后的未知
规则不能通过拒绝全部订单变成“成功空仓”。源认证的完整公司行动指令直接进入 Runner。
现已支持 `FreshAccountCorporateActionInitialization`：起点、初始现金和完整公司行动
日程 hash 必须一致，且账户没有持仓、应收、待成交订单或历史流水。只有起点之前登记的
权益设为零，并写入带初始化合同 hash 的账本标记；起点当日及之后仍按真实登记日收盘
持仓确定权益。原始事件、来源 hash 和完整 schedule hash 均保留，不因后来买入而补发旧权益。
已有账户不能套用该零权益初始化；缺失来源事实或其他无法解释的初始化继续阻断。

三种策略形态均在严格执行时使用 macOS Seatbelt：不继承凭据环境，不执行 site/.pth，
只读已选 Python 依赖根和必要系统路径，拒绝外部文件、网络及额外进程。OS 不支持或
隔离失败不会退回普通 Python。墙钟、CPU、输出、文件和描述符边界及 Python hash seed 来自显式合同；内存使用
父进程 RSS 监测并杀掉超限 worker，**不是内核分配硬配额或远程 attestation**。依赖环境本身
是受信任的操作边界，不能兼作数据/凭据目录。当前只支持明确的 `STATELESS_VERIFIED`：
实例、类、用户函数和模块状态变动会失败，不清空状态后冒充同一策略。需要持久记忆的策略
尚未取得正式执行支持，DEMO 行为保持原契约。

同一 SQLite 事务比较 head/history、永久消耗一个 campaign trial，再启动内核。失败、
超时、中断或隔离不可用都不退还该 trial。成功输出含原始账本、风险重算、执行合同、
实现与依赖身份及实际 claim/终态定位，保持 `research_ready=false`、`promotion_allowed=false`。
执行 JSON 不能恢复为权限。发生 CLI 写出等错误时，应先检查持久账本，不得直接重试来恢复额度。

该入口提供单候选回测合同；固定目录 DEV 批次入口见下一节。两者均尚未接成 M6/M7 的
正式重放与研究独立性证明，因此 campaign 的正式研究晋级仍阻断。没有真实生产证书，
也没有执行真实 Locked OOS；完整合成源→发布→隔离 worker→成交/权益→风险的整合测试仅是
工程证据。现实数据缺口见 [DATA_EVIDENCE_FEASIBILITY.md](DATA_EVIDENCE_FEASIBILITY.md)。

## 6. 一次签名的固定目录 DEV 批次

`src/research_protocol/batch_execution_contract.py` 定义有限候选目录与统一评价合同，
`src/research_protocol/batch_execution.py` 拥有逐项执行器。一个批次签名绑定所有候选的
artifact/参数、每个 train/validation 窗口、warmup、family/attempt/nonce、成本与资源、
数据和 campaign 身份，以及实际执行实现 hash。每个候选必须拥有同一完整窗口集合；
训练执行先于对应验证，评分窗口不能跨越封存的 train/validation 边界，验证日期不可重复计算。
签名预算等于目录中的执行项数；一个候选的训练和验证是分别登记的两项执行。

```sh
conda run -n quant_factory python -B -m cli.research execute-batch \
  --protocol "$PROTOCOL" \
  --signed-request "$SIGNED_DATA_REQUEST" \
  --signed-batch-request "$SIGNED_BATCH_EXECUTION_REQUEST" \
  --approval-trust-policy "$APPROVAL_TRUST_POLICY" \
  --evidence-request "$EVIDENCE_REQUEST" --evidence-root "$EVIDENCE_ROOT" \
  --data-trust-policy "$DATA_TRUST_POLICY" \
  --snapshot-store "$SNAPSHOT_STORE" --data-audit-ledger "$DATA_AUDIT_LEDGER" \
  --campaign-ledger "$CAMPAIGN_LEDGER" --campaign-authority "$CAMPAIGN_AUTHORITY" \
  --campaign-trust-policy "$CAMPAIGN_TRUST_POLICY" \
  --output-directory "$BATCH_EVIDENCE_DIRECTORY"
```

输出目录必须不存在。每项执行前原子比较完整 campaign head/history 并永久登记 trial；
并发插入、终态注释、版本变更及预算不足不得静默并入当前授权。目录不允许追加临时候选，
也不允许失败后换参数重试。批次 v1 使用 `FLAT_PER_WINDOW`：每个训练/验证窗口单独从
签名指定的空账户开始；它不是连续实盘模拟账户。该明确的新建现金账户现已支持起点前
登记权益为零的初始化，完整历史公司行动日程及其 hash 保留。窗口内的真实登记日照常
记录持仓；已有账户和缺少来源事实的情形不能借此放行。

逐项留证修复已通过本轮最终工程验收：控制器将原始账本与 item report 原子写入 `item-NNNN.json`
并同步落盘后，才登记对应 SUCCESS；终态 sidecar 和最终 `manifest.json` 分别保存完成定位。
中途失败保留已写出的前序账本和永久 trial，缺失最终 manifest 的目录不得称为完整批次。
本轮完整回归 **1,846 项通过（87.68 秒）**，仅有一项既有 Starlette/httpx 弃用警告；
Ruff 全部通过、Black 检查 316 个文件通过、diff 检查通过。这是工程验收，不能替代
真实生产数据认证或策略收益验证。

目录完成后按预先签名的规则进行 DEV 排序：费用后验证收益优先，日胜率用于约定排序，
同时检查回撤、会话数和至少一次实际验证成交。零成交不能因空仓而成为合格候选。
`selected_dev_candidate_id` 只表示这个有限开发目录的排序结果，不保证正收益或高交易胜率。
报告始终保持 `research_ready=false`、`promotion_allowed=false`；正式 M6/M7 证据适配、
研究独立性及一次性 Locked 仍是未完成的独立环节。

## 7. 无固定持仓期限的连续 DEV 验证

持仓期限由策略决定。`max_holding_sessions=None` 可以表示按退出信号持有，不要求策略
虚填固定天数。`TemporalStrategyContract(validation_mode="CHRONOLOGICAL_DAILY_NAV")`
通过 `src/optimization/nested_opt.py::optimize_nested_grid` 提供独立的 DEV 连续回放接口；
要求不可变 artifact、显式严格运行合同、close/next_open、不使用前视监督标签以及
`STATELESS_VERIFIED`，不接受任意调用方评分回调。

该路径按当日收盘已确定的净值评分，不把未来卖出盈亏算回训练期。开发 OOS 会话必须连续；
账户从首个 OOS 会话初始化一次，并接续持仓、应收权益、结算和待成交订单。更换候选只在
明确的会话收盘生效，已冻结待成交意图继续执行；区间末尾按收盘估值，不强制清仓制造成交。
这些开发 OOS 窗口不是永久封存的 Locked OOS。

**旧 batch v1 仍是独立账户；新增签名 batch v2 已接入显式连续回放与完整账本前缀比对，
batch v3 已接入预先签定的 M7 压力执行及只读聚合。** 操作见 [批次执行](CERTIFIED_BATCH_EXECUTION.md)。
两者的账户初始化不同，不能把独立窗口收益拼成持续账户净值，也不能把其工程测试称为
无固定持仓策略已取得正式研究资格。持久策略记忆、真实来源认证和最终晋级仍需各自证据。

## 8. 本轮真实候选执行记录

`reports/audits/2026-09-06/delegated-screen-02/` 保存了两次真实 MiniMax 生成的
表达式 artifact、预先固定的计划与全部实验结果。两个 artifact 均通过生成验证，但候选
执行均以 `evaluation_error` / `ERROR` 结束；没有完整评分账本，也没有候选收益或胜率结论。
实验 family 为 `2e645d07422337186338e2adf3e59de08b5a4c9db1384a9070cfe19615f55fd5`。

原执行记录仅保留 `RuntimeError` 类型，没有保存具体异常文本或 traceback，因此原始原因
尚未确认。不能把静态推测写成已定位原因，不能将执行 ERROR 解释为策略收益低于门槛；
两次已用试验保留，不降低严格公司行动模式、阈值或费用来追求表面通过，也不抹掉失败重新计数。
