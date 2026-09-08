# Campaign 操作与试验计数

Campaign 把同一研究问题的多个 family、prompt、代码版本、seed 和协议修订记入同一个 owner 签名绑定的账本。总预算、开发窗口、快照 manifest 谱系、股票池、基准和 M7 analysis policy hash 均必须显式给定。协议修订不得变更 campaign 固定合同或重置已用次数。

本地 CLI 只读公钥和已签文件，不接收私钥，不替 owner 签名，也没有默认总预算或重置命令。

```sh
python -B -m cli.campaign prepare --document unsigned-revision.json --out reviewed-revision.json
python -B -m cli.campaign verify --signed-document signed-revision.json --trust-policy public-policy.json
python -B -m cli.campaign register --ledger /absolute/path/campaign.sqlite3 --authority signed-authority.json --trust-policy public-policy.json --signed-revision signed-revision.json
python -B -m cli.campaign status --ledger /absolute/path/campaign.sqlite3 --authority signed-authority.json --trust-policy public-policy.json --campaign-id campaign-id
```

`prepare` 输入完整的 `CampaignLedgerAuthority`、`CampaignRevision` 或 `LockedExposureRequest` JSON，仅严格解析、输出规范文档和内容 hash。它不生成预算、nonce、窗口或审批结论，也不覆盖既有输出。`verify` 仅验签；`register` 才将已签 campaign 修订追加到账本。`status` 以只读方式展示完整修订、family、claim、历史 hash、剩余预算和晋级阻断原因。

M6、参数搜索和代码迭代 CLI 可同时传入以下四项：

```sh
--campaign-ledger /absolute/path/campaign.sqlite3 \
--campaign-authority signed-authority.json \
--campaign-trust-policy public-policy.json \
--campaign-revision-hash REGISTERED_REVISION_SHA256
```

缺少其中任何一项都会拒绝；签名 authority 的账本也不接受省略 campaign 修订的新 family。旧的无绑定 DEMO 历史继续保留，但不能追认成正式研究证据或新的未见 OOS。

每次 claim 与 STARTED 在同一个 SQLite 事务中写入，发生在执行回测或下一轮生成之前。计数单位如下，失败、中断、拒绝和同码退出均不返还已占用资格：

| 入口 | 计数单位 |
| --- | --- |
| M6 bounded family | 一个候选的 train + validation 评估占 1 次 |
| Nested walk-forward | 每 fold 每候选 train + validation 占 1 次；冻结候选的该 fold OOS 另占 1 次 |
| 参数 TPE / grid | 每个 train trial 占 1 次；最终 best 的 validation 另占 1 次 |
| 代码迭代 | 初始 baseline 占 1 次；每轮在调用 LLM 前再占 1 次 |

静态股票池身份为 `static:<members_hash>`，其中 hash 对排序后的证券代码列表作无空白 UTF-8 JSON SHA-256。PIT 身份为 `index:<index_code>:<schedule_hash>`；封存清单同时保存实际成员、数量、成员 hash 和 PIT diagnostics。M6 campaign 会核对合同与实际 Exchange 的证券范围、基准、快照谱系和开发窗口。

M6 CLI 封存 `optimization_result.json`、`candidate_manifest.json`、`candidate_traces.json`、`run_manifest.json`，后者绑定曲线文件 hash、campaign 身份和实际执行政策。完整 catalog 可以保留未尝试候选，统计只接受账本中已 claim 的试验。失败或缺少曲线的历史不会被静默删除。

```sh
python -B -m cli.campaign m7-inspect \
  --ledger /absolute/path/campaign.sqlite3 --authority signed-authority.json \
  --trust-policy public-policy.json --campaign-id campaign-id \
  --bundle /absolute/path/sealed-m6-run-1 --bundle /absolute/path/sealed-m6-run-2 \
  --artifact /absolute/path/strategy-artifact.json
```

`m7-inspect` 核验全 campaign 历史及每次试验的封存曲线，不执行新评分。缺少任意 claim 的可验证曲线或无法统一日历、基准时返回 BLOCKED。独立研究问题的隔离尚未认证，数据认证与生产执行门禁仍独立生效；受预算 DEMO 和合成测试通过都不等于研究可晋级。

需要执行统计重放时使用 `m7-run`，保留上述 ledger、authority、trust-policy、campaign-id、bundle 和 artifact 参数，并显式增加：

```sh
--protocol sealed-protocol.yaml --snapshot-store /absolute/path/snapshots \
--data-audit-ledger /absolute/path/original-data-audit.sqlite3 \
--policy complete-m7-policy.json --selected-trial-id TRIAL_ALIAS_HASH \
--out /absolute/path/new-campaign-report.json
```

该命令只执行 DEMO，输出仍为 EXPERIMENTAL。输入加载器从已封存 M6 记录恢复窗口、现金、成本、warmup、股票池和基准；policy 每个字段都必填并须与 campaign 固定 hash 一致。所选对象使用 `m7-inspect` 返回的 `evidence.trials[].trial_id`（alias hash），不是原始 claim event hash；同一策略重复运行的历史保留独立 trial ID。重放前后复核完整账本与证据，逐元素核对基线收益后才计算统计。输出文件不得预先存在，门禁失败时不生成报告。

Campaign 会在进入 Exchange、策略或下一轮 LLM 之前核对 store 验证的完整物理快照范围。逻辑 session 窗口较窄不能遮蔽物理 root 覆盖的更宽日期。快照加载本身会读字节进行 hash 验证；这一层是访问合同验证，不是操作系统隔离，也不证明 AI 进程之外的其它程序从未读过这些文件。

物理信息上界沿用快照现有合同：`information_date = max(event_time.end, as_of, available_at, fetched_at)`，因此可晚于最后一根 K 线。Campaign 开发范围须覆盖这些已封存的信息日期，它不是交易日历；不能只填交易日期并忽略归档或可见时间，也不能为通过检查而改写旧 manifest。

Campaign Locked 的执行与晋级消费是两个独立边界。执行请求使用 owner 签名的 v2 `LockedEvaluationRequest`，绑定独立评估者签署的 `LockedExposureRequest` hash。注册只登记元数据；执行先消费一次性凭据，再向可信总账永久 claim，最后才读取封存目录。审批窗必须精确覆盖实际 warm-up 与评分窗，历史 DEV/Locked 重叠、失败和中断都不能通过换名称或重试变回未见数据。

Python 消费 API `locked_oos_pass_request` 已支持完整 campaign 链：必须提供 owner 签名请求和可信 owner 公钥政策、`CampaignPromotionBinding`、真实持久 `LockedExposureReceipt`、冻结策略包及独立评估者公钥。消费时重新核验可信总账，要求曝光事件是唯一当前尾事件，恢复曝光前完整 M7 历史，并匹配候选、artifact、协议、campaign/revision、物理窗口及 signed outcome 的 claim/request hashes。缺少任一证据仍为 BLOCKED；Web 目前只传入已验签 owner request，尚未提供上述完整 registry 上下文，因此 campaign 晋级请求仍会阻断，不能靠漏写 campaign 证据回退到旧路径。

`verify_campaign_promotion_binding` 从可信账本和全部已封存 M6 bundles 重建 trial alias→原候选映射，核验当前历史/head、固定 policy 与逐值曲线，再重算 family/PBO、扰动和容量 assessment 及 M7 gate。它只建立工程证据绑定。`research_candidate_request` 对 campaign 仍要求尚未接入的正式 M6/M7 批次执行证明，不能使用 data-only 认证或自 hash 报告代替；M4/M7 的 `research_ready` 不被改为 true。

一旦工程阶段绑定 `campaign_binding_hash`，每个后续签名生命周期阶段都必须保持该 hash；Locked 阶段另持久保存 exposure event/request/receipt hashes。导出包必须包含全部历史 M6 bundles，以及由 binding locator 指向的完整公开 archive：`binding`、`binding_hash`、`campaign_m7_report`、`exposure_receipt`、`signed_owner_request`、`locked_receipt`。缺项、替换或导出审批时剥离绑定均被拒绝。合成签名链测试通过不表示真实研究审批或数据认证已完成。

旧 v1 单次评估回执保留原有转换行为，但不能携带 campaign 证据，也不能证明跨 campaign 的未见 OOS。直接调用转换器且持有 owner 已验签 request 的代码必须传入 `expected_request`；回执本体仍为 v1，只通过不可逆的 request hash 间接绑定 owner 请求版本。这一兼容路径不表示真实数据认证已完成或生产研究晋级已开放。
