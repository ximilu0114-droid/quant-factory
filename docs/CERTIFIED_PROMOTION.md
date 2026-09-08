# 固定批次的独立性和晋级复核

2026-09-08。本文说明已实现的工程入口，不是任何实际策略的研究证书。
当前真实行情快照仍为 DEMO；没有签发历史来源证书，没有运行新的 Locked 评估。

## 独立性材料

`cli.research prepare-independence` 先重验来源证书、完整 campaign 总账和原始数据访问审计，
输出供独立评价器审阅的未签名 challenge。`verify-independence` 验证独立评价器签名及全部
相同原始事实。两者都使用现有来源、公钥、协议参数，并要求：

- `--campaign-id`、`--campaign-ledger`、`--campaign-authority`、`--campaign-trust-policy`；
- `--audit-ledgers`：命名到原始 SQLite 审计路径的 JSON；缺失文件不能自动新建空历史；
- `--deployment`：完整的独立部署声明；`--output` 只能创建新文件；
- 准备时显式给出 `--nonce`、`--expires-at`；验证时给出 `--signed-independence`。

deployment 包含 `development_environment_hash`、`evaluator_environment_hash`、
`evaluator_identity_hash`、`locked_vault_reservation_hash`、`locked_window`。
开发环境与评价环境必须不同。最终晋级要求完整 Locked 区间与封存协议一致，且不得与
实际已见 DEV 信息范围重叠。这里的 `locked_vault_reservation_hash` **精确等于已冻结
LockedEvaluationRequest.request_hash**；它绑定预约、数据 manifest、一次性 credential hash、
策略包、评价规则、环境、有效期以及永久曝光请求。先准备该请求，再交独立评价器审阅。
不得随便填入一个哈希或换成文件名、截图、凭据原文。

签名格式是 `{attestation, key_id, signature}`，signature 为 Ed25519/base64，签署规范化的
attestation JSON。评价器公钥必须来自独立批准的 trust policy，角色是
`INDEPENDENT_EVALUATOR`。本地零访问记录本身不能证明物理隔离；评价器还必须实际确认
Locked 字节与私钥不在开发环境、固定入口只运行一次，以及提供了全部历史与审计。
代码不创建这个生产身份、不替它签事实声明。合成证书只能得到不授权的合成检查结果。

任何已记录 Locked 尝试（包括拒绝访问）、遗漏的真实研究 run、追加的研究访问、总账
变更或过期声明都阻断。后续独立的来源元数据复核可以追加审计，但必须保留签署时的精确
审计前缀。完成一次 Locked 后，只能用可信总账认证的唯一曝光尾事件恢复冻结前视图，
不可任意截断历史；后续试验、其他 campaign 事件或伪造曝光回执继续阻断。

## 批次晋级材料

`cli.research prepare-promotion` 重新打开全部 `--batch-directory`，重算市场风险、完整
家族统计、每个验证窗口的成本/容量压力证据，并核验上述独立性签名。还需要
`--policy`、`--source-batch-request-hash`、`--archive-root`，以及上述来源、审计、部署、
公钥和 campaign 参数。输出是冻结审阅材料和全部原始账本封存副本，不是授权 token。

规则包括：

1. 仅接受真实 PRODUCTION 来源凭证；调用者 JSON、合成标签和只给报告的调用均不能授权。
2. 全局总账必须覆盖所有实际执行，比较政策必须一致；只能冻结固定排序中的全局第一名。
3. 原批次与签名压力批次必须完整，每一个验证窗口都要通过聚合 M7。样本不足、容量仅有
   下界、某窗失败等状态不能被平均掉，也不能选择另一个看起来通过的候选。
4. 输出冻结 artifact、精确参数、canonical OptimizationCandidate、完整 M6 投影、M7 聚合
   及原统计、独立性声明、全部批次 manifest 和逐文件哈希；每次实际消费仍重读原始材料。
5. M6 投影为兼容既有生命周期对象保留首个显式 train/validation 对；完整窗口矩阵保留在
   签署目录中，分数明确是验证窗口均值，不伪装成首窗或拼接账户收益。

程序入口是 `src.productization.certified_batch.review_certified_batch_promotion`。
它返回必须在消费时重新验证的 `CertifiedBatchPromotionReview`，可交给既有
`engineering_valid_request`、`research_candidate_request` 和 `locked_oos_pass_request`。
工程阶段仍要求原有 M2/M3/M4 证据，不因此跳过门禁。

`prepare_certified_batch_freeze(review, approved_by=..., approval_reference=...)` 准备未签名
冻结提案。它不会把审批注释写进已经签署的研究试验总账，从而避免使独立性证明立即过期。
真正授权依旧来自独立的生命周期总账中研究所有者的签名转换；提案和收益排名都不是批准。

Locked 消费再次核对所有原始证据，并比对独立审阅时冻结的完整请求 hash、环境、评价者
身份、实际曝光区间、owner 签名、同一评价器签名的曝光与结果。声明必须仍在有效期内；
没有实现无限期重用旧独立性声明的例外。原 legacy campaign 绑定仍不能取得新批次研究权限。

导出沿用既有签名生命周期和六部分完整公开 archive；对于新 schema，`campaign_m7_report`
必须是 review 内的完整 `m7_statistics`。所有 `batch_archives` 对应的原始文件必须以封存
bundle 纳入导出，逐文件再次核对原字节。只复制 manifest/成绩哈希、漏掉任何批次或改写
账本都会阻断。原始数据和密钥不纳入这些副本；复制的是执行证据 JSON。

## 真实候选与限制

本轮新增固定的低波动正趋势候选：61 个会话形成 60 日动量，正动量股票中选择最低波动的
最多 20 只，每只目标 5%，每 20 个交易会话调仓。持仓退出由策略决定，不额外设固定期限。
单候选目录在运行前保存。一次数据结构使用错误发生在产生任何成绩之前，原失败保留，
随后仅修复 Series/MultiIndex 转表方式；没有看到收益后修改参数或约束。

2024-01-02 至 06-28 训练回测 +14.72%；2024-07-01 至 12-31 开发验证 +20.13%，最大回撤
9.47%，净值上涨日占 54.4%。这不是闭合交易胜率。两段原账本分别 117/125 个交易日、
132/175 笔成交，独立现金/持仓/分红应收/T+1 核算通过；该核算不额外证明行情价格来源。

证据：`reports/audits/2026-09-08/authored-screen-02/` 和
`reports/audits/2026-09-08/certified-promotion-phase/`。这些是曾被观察过的 DEV 区间，
独立现金账户比较也不是正式连续账户批次。尚缺历史来源证据、真实研究独立性及唯一
Locked 结果；个人递延红利税未建模。因此不能把 +20.13% 宣称为实盘收益或正式合格策略。
