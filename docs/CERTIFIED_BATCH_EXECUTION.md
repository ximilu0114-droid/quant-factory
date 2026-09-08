# 有界认证批次执行

`src/research_protocol/batch_execution.py::run_certified_batch` 是固定候选集合的
DEV train/validation 执行控制器。一次 owner 签名授权完整有限目录；它不接受
调用者提供的回测或评价回调，也不会把这份批次 manifest 当作 M7 通过证据。

## 一次签名封存的内容

`ResearchBatchExecutionRequest` 明确包含批次 ID、所有 `BatchExecutionItem`、
等于目录长度的总执行次数、固定评价规则和实际执行代码/环境身份哈希。
每一项包含 candidate ID、window ID、train 或 validation 阶段、完整策略 artifact
和完整单次执行请求。数值设置没有自动填入的默认值。

所有项必须使用同一数据认证、数据授权、campaign、初始 head/history、费用、风险、
资金和隔离资源设置。同一候选跨阶段和窗口不能更换 artifact、参数或 family。
所有候选必须具备完全相同的窗口目录；train 必须先于对应 validation，二者不能
重叠；validation 窗口之间也不能重叠以重复累计观测天数。窗口严格位于协议
各自的 train/validation 日期范围内。Locked 不在可执行阶段列表中。

固定评价先比较各验证窗口费用后总收益率的算术均值，再比较日胜率、窗口最大
回撤，最后用 candidate ID 确定完全相同结果的顺序。日胜率是每天净值相对前日
净值（首日相对初始现金）上涨的天数除以全部验证天数，包含零收益日；它不是
闭合交易胜率。回撤上限和最低验证天数必须显式写入签名。验证期完全没有成交
的候选不能入选。排序仅表示 DEV 候选优先级，不保证收益或正式可推广。

## 每次执行与留证

控制器首先核验数据授权、生产数据证书、owner 签名、实际代码身份、全部策略
和窗口，并要求 campaign 剩余额度足够整批。每次内核运行前以 SQLite 原子操作
永久登记 claim，同时匹配全局 head 和完整 campaign history。

`evidence_directory` 是必填的新目录。控制器自行创建，不接受已存在目录或
用户可控 symlink。每个 JSON 文件最多 8 MiB，使用独占普通文件、不可覆盖的
原子发布与 fsync；未完成写入保留 `.incomplete` 后缀。

1. `batch-request.json` 在第一次 claim 前保存批次合同和实际执行身份。
2. 每项真实内核返回后，先保存并 fsync `item-NNNN.json` 中的报告与完整账本。
3. 只有账本成功持久化，campaign 才写 SUCCESS，绑定文件名、文件哈希、报告
   哈希与账本哈希。随后写 `item-NNNN-terminal.json` 回执。
4. 异常或取消永久保留 claim，写 ERROR，不退预算，并在存储可写时保存 error
   回执。后续项停止；此前 SUCCESS 的原始账本依然可以复查。
5. 全部完成且账本只出现本批预期事件，才最后写 `manifest.json`。

若 terminal 回执写入时磁盘故障，先前已 fsync 的原始账本和 SQLite SUCCESS
仍然是可核查证据；批次停止，没有完整 manifest，也不追加矛盾的第二终态。
原始账本落盘失败则记录 ERROR。已有批次不能靠相同授权重跑或覆盖文件。

## 完成批次的只读复核

`cli.research verify-batch` 通过 `src/research_protocol/batch_evidence.py` 读取已完成
批次和真实 campaign 总账。它直接核验原始签名、逐项文件与账本哈希、完整
claim/terminal 链、签名前后历史、预算与候选排序，并重建每日净值、费用后
收益、日胜率和回撤。后续试验历史保留在当前总账中，不能裁掉后续试验制造
独立性。签名有效期按实际 claim 时间检查，复核不会重新发放执行权限。

输出是绑定原始来源的事实回执；不启动策略、不读取 Locked，也不等同于 M7 通过。
正式批次复核拒绝 DEV 来源因子修订记账与 DEV 停牌除息估值参考。

加 `--recompute-market-risk` 时，在相同证书、manifest 和完整 DEV 授权范围内
重读原始 daily 数据，并按认证时核对过的 Qlib float32 表示重建成交量/成交额。
每项只取签定的 warmup/完整账户回放范围；缺报不补零，未来行不进入历史参考量。
不创建策略或执行权限，直接用完整日账与原风险合同重算日/年换手、历史流动性
和实际成交参与率；结果必须逐项等于原终态绑定的风险报告。任一不一致均阻断，
不修改原文件或账本。只有所有项通过，事实回执才标记 `market_risk_recomputed=true`。
该标记不证明未留存在账本中的策略目标，也不代替压力测试或 M7 晋级。

## 固定 M6 目录与 M7 统计接线

`cli.research prepare-batch --protocol ... --plan ... --output ...` 将已有固定
artifact 和参数目录展开成未签名 `ResearchBatchExecutionRequest`。计划必须完整包含
`batch_id`、`artifacts`、`parameter_sets`、`execution_template`、`windows`、
`total_execution_budget`、`evaluation_policy`；不提供影响结果的隐式默认值。
每个 window 显式给出 `window_id`、`train_score_window`、`train_warmup_window`、
`validation_score_window`、`validation_warmup_window`。日期对象为 start/end，
不用 warmup 时也必须写 null。模板锚定首候选的训练项；全部候选使用同一组窗口，
预算精确等于候选数乘窗口数乘二。生成目录不调用 AI、策略工厂或执行内核，不签名。
之后仍须走现有 owner 签名、来源认证与 `execute-batch`。

`cli.research batch-statistics` 接受可重复的 `--batch-directory`，以及
`--campaign-id`、`--campaign-ledger`、`--campaign-authority`、
`--campaign-trust-policy`、`--policy`、`--output` 和与 `verify-batch` 相同的
来源/公钥参数。它在本进程重新复核原始批次文件，不接受成绩 JSON 作为凭证。
所有批次必须覆盖 campaign 的全部真实 claim，失败或遗漏试验不能从统计里消失。
训练/验证每对保留两个执行 claim，统计中作为一个候选假设；跨批次重复候选不合并。
所有假设要求一致的费用、风险、账户初始化、日期及执行设置。

该统计入口自动要求上述市场风险重算，再读取同证书、同 manifest、同授权 DEV 范围
的封存基准。来源证书已将逐日
基准值和收益类型与实际快照核对；通用行情加载器本身不授予认证。独立账户首日
相对初始现金计算；连续账户验证首日相对前一日实际 NAV，保留首日费用及损失；基准缺前收盘时阻断，不补零。
统计调用既有全家族 Reality Check/DSR 和 CSCV/PBO，使用 campaign 预先签定的
M7 policy。样本不足时记录阻断。这个入口不重跑策略、不消耗新试验预算；提供完整签名
压力批次时会重建容量、扰动和 M7 聚合报告，但不产生晋级或 Locked 权限。

## 连续账户和签名压力网格

单项执行 v2 显式指定 `account_replay_window`，批次 v2 指定
`portfolio_initialization=CONTINUOUS_REPLAY_PREFIX_VERIFIED`。每次从同一账户起点
完整回放至评分结束；训练/验证重叠部分的日账、持仓、订单、成交和公司行动逐字节核对，
评分只取签署的尾段。股票、应收权益、T+1 和待单不在验证边界重置，不强制固定持仓天数。
未来分红曾触发 Pandas 将历史整数零改为浮点零；日账现在在记录时固定金额类型，保持前缀稳定。
旧 v1 字段和签名哈希保留；不能将旧独立账户证据重新标记成连续账户。

`cli.research prepare-stress-batch` 读取 `--source-batch-directory` 原始文件并重新验真，
使用显式 `--execution-template`、预先登记的 `--policy`、`--batch-id`、`--output`，
以及与 `verify-batch` 相同的来源和 campaign 参数，生成未签名 v3 目录。
冻结源批次排序首个合格候选及其全部验证窗口，每窗只有原基线、成本压力和完整 AUM×参与率网格；
不得替换策略、参数、来源、引擎或窗口。政策必须与 campaign 原签名哈希一致，成本增加、
参与率不超过原风险上限、完整预算包含原批次与压力执行。更低参与率是更严格的成交限制，
并不放宽原风险合同。

owner 签署 v3 后通过 `execute-batch --source-batch-directory ...` 执行。每次均占用实际
claim，基线必须与原验证完整账本哈希相同；失败不退额度、不写完成 manifest。
`batch-statistics --batch-directory <原批次> --batch-directory <压力批次>` 从同一当前
总账重新验真所有批次，核对来源和基线，提取评分段实际订单/成交及费用。压力执行计入
总试验数，但不伪装成新增候选假设。每个验证窗口单独评估，不能平均掉失败窗口。
容量网格全部通过仍为 `LOWER_BOUND_ONLY`，不被当成已证明的容量上限。
单独 `verify-batch` 的压力回执标记 `stress_source_cross_binding_required=true`；只有
与原批次共同消费后才完成来源交叉核对。

## 尚未开放的环节

2026-09-08 已增加独立性 challenge/验签、最终批次冻结审阅、完整原始账本归档，以及
生命周期和 Locked 消费适配。操作与严格边界见 [固定批次晋级复核](CERTIFIED_PROMOTION.md)。
这补上工程入口，不代表已取得下述真实来源和独立性证据。

合成证书不能获得生产执行权限。真实认证来源尚缺证据时仍阻断。当前固定批次
已完成上述连续账户与 M7 签名压力重放接线，尚未获得真实研究独立性或历史来源认证；
manifest 显式保留 `research_ready=false`、`promotion_allowed=false` 及阻断原因。
新的 AI 生成候选或参数变更必须进入预先登记的后续目录并计入同一 campaign，
不能扩大全局预算或修改先前的比较口径。

完成批次的逐项原始账本和真实 claim/terminal 已有只读复核入口。M6 待签名目录
及 M7 全家族统计、签名压力和连续账户消费已接入；最终晋级仍需真实 campaign 的独立性、Locked 和导出证据；
不得接受调用者自制的成绩 JSON 替代真实执行证据。
