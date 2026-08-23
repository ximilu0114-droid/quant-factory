# QuantFactory

> 单用户、本机运行的 A 股策略研究平台：生成策略候选，进行日频模拟回测与证据输出；不连接券商、不发送真实订单。

## 当前状态

本仓库已完成 M0–M7 平台工程门禁，当前重点是具体研究批次的数据认证与证据建设。
研究门禁、可信度标签和后续计划以
[`docs/PLAN.md`](docs/PLAN.md) 为准；逐阶段门禁结论见
[`docs/STAGE_STATUS.md`](docs/STAGE_STATUS.md)。
回测、优化、服务和未来本机 UI 共用的稳定执行边界已冻结为
[`quantfactory.core-execution.v1`](docs/CORE_INTERFACE_V1.md)；改变默认执行语义必须发布新版本和新哈希。

- **已实现并已跟踪**：P0–P3 的数据、日频回测、评价报告、策略生成与基础测试；P5
  反过拟合原型也已提交。
- **P5 的限制**：旧 P5 综合分和区间式 CPCV 输出永久标记为
  `EXPERIMENTAL`，不可用于策略晋级或实盘结论。
- **M0–M7 工程门禁已通过**：M0 已将研究协议、数据能力、审计和
  locked-OOS 管理边界失败关闭；M1 已完成 Tushare-only 不可变抓取、转换、
  封存读取和逐源质量 blocker。M2 的 13 类可执行金标覆盖
  下一开盘、T+1、涨跌停、停牌、部分成交、最低佣金、显式现金/送转事件、退市与
  未知事件阻断，并以源码 hash 绑定验收报告；M3 可独立重建账务、指标与账本 hash，
  严格分区指标与 Brinson 归因会拒绝混样本或不平；M4 将 append-only 尝试、
  精确嵌套 OOS 和冻结前零 LOCKED 访问证明聚合为不可抵消的身份绑定门；
  M5 的真实 MiniMax-M3 与显式
  mock 已可区分，严格
  `StrategyArtifact`、参数/时序合同和受限子进程已通过因果与安全回归。它只证明生成通道
  可控；M6 已用同一 sealed snapshot 和真实基准统一编排参数/代码候选，完整记账成功与
  失败，并在参数网格展开前强制预算；M7 新工程路径提供完整家族统计、精确
  CSCV/PBO、串行扰动回放、AUM×参与率×流动性订单回放和身份绑定聚合门。
  这些工程门禁都不证明策略有效，也不能绕过具体研究批次的
  M0–M4 证据或唯一 locked OOS。
- **M8 为可选诊断能力**：append-only 账本可冻结信号、目标仓位和理论订单，并在下一
  SSE 交易日绑定 M2 回放。它不要求等待 20/60 个真实交易日，也不阻塞策略导出。
- **M9 产品化基础已实现，等待正式 campaign**：角色分离的 Ed25519 生命周期要求通过
  locked OOS，但允许从 `LOCKED_OOS_PASS` 直接进入导出审批；前向观察是可选旁路。
  `EXPORT_CANDIDATE` 原子封存嵌套证据、策略、机器可读执行契约、已知限制和依赖，并拒绝密钥、
  原始行情/Qlib、本机绝对路径和危险 archive member。导出批准可由绑定原批准事件与 package
  manifest 的独立签名永久撤销。证据重建工具保留了明确的“不执行策略”边界；
  另一条 full-strategy clean replay 会用 `uv.lock` 安装 wheel，重验外部不可变快照，
  并按 evidence 内的精确 execution recipe 重跑策略。DEMO 检查点已取得完全一致的结果指纹；
  2026-08-17 的新检查点还完整绑定了 owner benchmark approval，报告 hash 为
  `e97bb96d…6d0cd53`。
  上游 campaign 门禁和独立密钥保管仍未完成，因此当前没有 `EXPORT_APPROVED`。
  项目在可重放策略包导出后结束，不包含实盘、前向表现或外部忠实度验证流程。
- **M0 工程门禁已通过**：真实回测、生成、优化、P5 和 Web 计算路径均强制使用
  `DevDataSession`。`permit` 同时绑定 context、window、root、resource 与 inode，且子窗口
  只能缩小，不能扩大；未经封存批次和独立评估器授权的 `RESEARCH` 运行
  fail-closed 为 `BLOCKED`。默认协议保留 TBD 是“尚无真实批次”，不是 M0 工程未完成。
- **数据隔离现状**：legacy 共享缓存永远只能作为 `DEMO` 使用；`DEMO` 没有锁定 OOS。
  正式研究批次在创建 `ResearchProtocol` 时预先选择完整的 train/valid/locked 分区，封存后
  不可修改；换分区必须新建或 clone 批次。已经被开发过程见过的 legacy 历史数据不能追溯
  标为未见锁定集，也不能冒充封存快照。M1 已实现不可变 DEV snapshot 发布，以及隔离
  staged Tushare capture、全新 Qlib tree 转换和原子发布链。每次允许的 API 响应单独保存为
  不合并的 Parquet shard，并记录请求、权限、日期、接收时间、行数和哈希；随后校验 SSE
  日历、日期/主键/OHLC/数值、raw/qlib content-set binding，再发布只读 manifest。正式入口是
  `cli.data publish-snapshot`。历史 `index_weight` 已进入同一封存链，并可由回测、生成、优化和
  P5 显式选择；平台不设置默认指数，也不会在失败时退回今天的静态成分。不过供应商
  `trade_date` 的历史可用时点仍未独立核验，因此当前只能标记为 `DEMO`。`dividend`
  已进入封存 capture，并可生成绑定 snapshot/manifest 的“实施”候选账本、行情/因子
  对账和跨封存快照的完整行指纹多重集差异诊断。供应商精确重复行原样保留，
  重复次数会进入 manifest 和 blocker，不会被静默去重或重复入账。差异只记录新增/消失的原始行实例，不把它们
  解释成供应商修订、撤销或取消；该链始终是 `DEMO/UNVERIFIED`，不向 Runner 记入现金、股份或账户税费。
  显式 `index_daily` 基准也可进入同一封存链，并在回测报告中要求与 SSE 开市日逐日对齐；
  但平台不推断价格/全收益及股息口径。Runner 已能执行显式现金/送转指令，
  `assess-snapshot` 会从 manifest 登记的同一文件描述符重验所有 RAW shard，
  展开证券×SSE 会话状态、缺失日期、异常和逐源字段可用性；`compare-snapshots`
  只在相同请求范围上报告响应内容变化，不把范围扩展或内容变化冒充业务修订。
  sealed 回测会自动把完整质量报告纳入 evidence；复验器会重新计算报告 hash，并交叉核对
  snapshot ID、manifest hash、授权窗口和全部质量 blocker，不能只靠外层文件 hash 冒充绑定。
  封存的 `suspend_d` 现能以精确 `S/R` 事件区分已观测停牌/复牌，并把明确
  `S` 直接接入 Exchange 成交阻断；没有事件行时仍保持未知，不猜测为非停牌。
  但研究级的停复牌响应完整性、退市和公司行动完整性/PIT/税务/到账来源尚未认证；
  基准口径也尚未固化。指数成分可用时点与普通个人账户红利税的已证规则/缺口分别见
  [`INDEX_UNIVERSE_SEMANTICS.md`](docs/INDEX_UNIVERSE_SEMANTICS.md) 和
  [`INDIVIDUAL_ACCOUNT_SEMANTICS.md`](docs/INDIVIDUAL_ACCOUNT_SEMANTICS.md)。legacy
  Tushare raw client/pull、
  `convert()` 与 CLI pull/convert
  继续在网络、删除或写入前为 `BLOCKED`，legacy cache 不能被封存。
- **真实管线检查**：2026-08-12 已发布并核验一份 10 股、2024–2025、485 个 SSE 开市日的
  sealed DEV snapshot；真实供应商边界（包括 `stock_basic` 额外状态和 `stk_limit.pre_close`
  缺失）均按原始数据保留并 fail-closed/交叉验证。新质量报告复验出 4,850 个
  `ACTIVE_OBSERVED` 网格、0 缺行、0 结构异常，report hash 为 `e102d578…1ba51`。
  该快照仍为 `DEMO/UNVERIFIED`；这些数字不能证明停复牌、历史可用时点或修订完整性。
- **原始响应检查**：2026-08-16 又发布一份 4 股×2 交易日的小型 transport smoke，
  5 个 HTTPS JSON response body 的原字节均经 manifest 和同文件描述符重验；质量报告
  `396d0c55…d9c8c` 已不含 raw-response blocker。它只证明 transport 闭环，不证明 PIT/完整性。
- **两年新快照**：同日完成 4 只蓝筹、485 个 SSE 开市日、默认七表的完整封存；
  25/25 个原始 response body 复验通过，1,940 个证券×会话网格全部为
  `ACTIVE_OBSERVED`，0 缺行、0 结构异常，report `e0b6c4b1…d9df850`。仍保留 4 个
  PIT/修订/停牌硬 blocker，不得标记为研究级。
- **当前八表快照**：增加 `suspend_d` 后重新封存同一四股两年窗口；29/29 个
  Tushare HTTPS 响应、71 个文件全部进入 manifest。1,940 个状态网格仍全为
  `ACTIVE_OBSERVED`、0 异常，report `ec7b63f8…de558bb`。停牌 blocker 已从“来源缺失”
  缩小为“供应商未公布完整性合约”。M1 平台工程门禁已经通过，但该快照仍未获得
  具体研究批次所需的数据源认证。
- **真实停复牌检查**：同日通过正式 Tushare capture 封存
  `000657.SZ` 的 6 个 `S` 交易日和 1 个 `R` 事件；质量网格与 Exchange 均得到
  6 个已观测停牌日和 1 个活跃日。该快照仍保留
  `suspension_source_completeness_unverified`，不把账户可访问性当成供应商完整性证明。

## 当前实现

- **回测内核**：[`ADR-0001`](docs/adr/0001-retain-a-share-daily-runner.md) 已确认复用
  自研 `DailyBacktestRunner` 执行日频订单、持仓、成本和记账；逐日独立
  校验账户恒等式，并为订单、成交、公司行动、持仓和配置生成确定性账本 hash。
- **数据读取**：Qlib 用于本地 bin 数据的存储与读取；它不是当前的原生执行回测引擎。
- **数据来源**：项目市场数据统一来自 Tushare Pro。外部平台仅是 owner
  在 QuantFactory 之外的可选交叉检查，不是项目数据源、依赖或门禁。
  Tushare 仅通过固定的 `<=2100`/账户实测白名单进入隔离 workspace；逐请求
  固定 HTTPS 返回的 JSON body 原字节和解析后 DataFrame 共同封存于不可合并
  Parquet shard，再转换为全新 Qlib tree 并原子发布 DEV snapshot。
  旧共享缓存的 pull/convert 仍为 `BLOCKED`。
- **报告**：Plotly HTML，采用本地量化研究报告风格。净值与基准的非有限值、重复索引和非正
  点位会直接阻断；无有效分母的 Sharpe、Calmar 和盈亏比显示为未定义，不再伪装成 0。
- **本机作业监督**：持久 job registry 保留幂等身份和 append-only 状态；direct-exec
  适配器以进程组 TERM/KILL 并在回收后确认取消。现有线程式 Web 业务尚未迁移，因此 Web
  写入口仍关闭，不能把 `cancel_requested` 当作已终止。只读“监督台”可查看脱敏 job 结果
  和逐事件 hash-chain，不提供启动、取消或审批控件。
- **自动优化**：`cli.optimize orchestrate` 是唯一统一的参数/代码候选编排入口；预先固定预算、
  目标、硬约束、数据、基准与 seed，达到预算无合格候选时返回“无候选”，不自动放宽。
- **稳健性与容量**：M7 严格模块使用同日历收益矩阵和现有 Runner 逐点回放；
  任何工作量上限与结论阈值均由调用方显式给出。开发报告永久
  `research_ready=false`，不会自动读取 locked OOS。
- **AI 策略生成**：表达式、函数和完整策略类都必须先形成不可变 `StrategyArtifact`；策略
  自行声明字段、回看、调仓、持有、选股与参数边界，平台不替策略决定频率。完整 Python 类
  仍是较高风险的 `EXPERIMENTAL` 通道。

未显式选择历史指数时仍使用静态股票池；点时市场状态、公司行动来源认证和基准口径也仍有限制。
因此，现有回测、旧 P5 原型和 M7 开发报告都不能宣称为研究级或可实盘。
append-only hash-chain SQLite 审计，以及 locked vault 的 reserve/seal/status 管理边界已实现；
开发进程刻意不存在 locked read API。独立 `locked_evaluator` 边界已实现 owner
签名请求、sealed reservation 绑定、一次性 credential 原子消费、全文件 hash
复验与 evaluator 签名回执，详见 [`docs/LOCKED_EVALUATOR.md`](docs/LOCKED_EVALUATOR.md)。
固定策略入口已在独立 VPS 的无网络、只读运行时中完成合成部署烟雾；
每个正式研究批次的持久密钥保管/evaluator 实例以及协议数值、基准、股票池仍必须单独封存；
未创建批次时不影响 M0 工程阶段结论。

## 安装与验证

```bash
conda env create -f environment.yml
conda run -n quant_factory python -m pip install -e ".[dev]"
conda run -n quant_factory python -B -m pytest -q
```

全量回归数以本节上方的 `pytest` 命令当次输出为准；历史计数不作为门禁。
Ruff 与 Black 也必须在当前工作树重新运行。这些只证明实现契约和格式检查通过，
不证明研究方法或策略收益有效。

贡献者还可运行：

```bash
conda run -n quant_factory ruff check src cli tests
conda run -n quant_factory black --check src cli tests
```

唯一次 locked evaluator 协议可用合成对象重放；固定策略入口会把 canonical
`StrategyArtifact` package、显式 decision policy 与既有 Runner 绑定。这里的输出仍只是
工程证据，不是策略或行情结论：

```bash
conda run -n quant_factory python -B scripts/locked_evaluator_smoke.py
conda run -n quant_factory python -B scripts/locked_strategy_evaluator_smoke.py
```

对已经精确绑定 `StrategyArtifact` 的 M3 证据，可生成并复核 clean-venv 重建记录：

```bash
conda run -n quant_factory python -B scripts/m9_clean_replay.py \
  --evidence-bundle reports/path/to/evidence \
  --strategy-artifact reports/path/to/strategy_artifact.json \
  --output data/productization/clean-replays/<candidate-id>

conda run -n quant_factory python -B -m cli.productize verify-clean-replay \
  data/productization/clean-replays/<candidate-id>
```

输出中的 `EVIDENCE_RECONSTRUCTION_ONLY / NOT_PERFORMED` 是硬边界：它不代表策略已在新环境
重新访问同一封存数据并完整执行，也不能单独推动生命周期晋级。

对包含 `execution_recipe.json` 的 artifact 回测证据，可执行更强的完整策略重跑：

```bash
conda run -n quant_factory python -B scripts/m9_clean_strategy_replay.py \
  --evidence reports/path/to/artifact-evidence \
  --snapshot-store data/snapshots/dev \
  --data-audit-ledger logs/data_access.sqlite3 \
  --output data/productization/clean-replays/<candidate-id>-full

conda run -n quant_factory python -B -m cli.productize verify-clean-strategy-replay \
  data/productization/clean-replays/<candidate-id>-full
```

该路径会重建无 system-site-packages 的 venv，从 wheel 运行 CLI，重验封存快照，
再对比原始与新 evidence 的账本、会话、成交/订单、会计残差和指标指纹。
`PASSED` 只证明该冻结输入可确定性重执行，不证明策略有效、数据已认证或可实盘。

### 小 VPS 资源基线

项目以 4 核/4–8GB 为完整版目标，当前已在更小的 2 核/3.6GiB AlmaLinux VPS 完成
合成压力验收：100 股×485 交易日（48,500 行）完整跑过现有 `DailyBacktestRunner`，
980 笔订单、T+1 恒等式全通过，耗时 5.34 秒，峰值 165.3MiB。macOS 与 Linux
账本 hash 完全一致。该结果只验证资源与确定性，不代表真实行情准确性。可重放：

```bash
conda run -n quant_factory python -B scripts/vps_resource_smoke.py \
  --stocks 100 --sessions 485 --max-rss-mib 2048 --max-seconds 120
```

行情矩阵请求上限为 300,000 个“股票×交易日”行；参数网格、PBO、扰动和容量回放
超过调用方显式预算时会在展开/回放前拒绝。这是工程资源上限，不是策略参数默认值。

检查默认研究协议草案：

```bash
conda run -n quant_factory python -m cli.protocol validate \
  --protocol data/protocols/default.yaml
```

该文件是未封存的 `0.0.0` 草案，任何 `TBD-USER` 都会阻断 `RESEARCH`。封存版本使用
完整 SHA-256、父版本链和拒绝覆盖的版本存储。

新建正式研究批次时，预先填写完整 train/valid/locked 分区；单次 `DEMO` 回测的 `start/end`
仍是每次运行单独选择的窗口，并不创建锁定集：

```bash
python -m cli.protocol draft create \
  --name momentum_2026q1 \
  --output data/protocols/momentum_2026q1.yaml \
  --train-start 2020-01-01 --train-end 2024-12-31 --valid-end 2025-06-30 \
  --locked-oos-start 2025-07-01 --locked-oos-end 2025-12-31 --min-effective-n 100

python -m cli.protocol draft clone \
  --protocol data/protocols/momentum_2026q1.yaml \
  --name momentum_2026q2 --output data/protocols/momentum_2026q2.yaml \
  --train-start 2020-07-01 --train-end 2025-06-30 --valid-end 2025-12-31 \
  --locked-oos-start 2026-01-01 --locked-oos-end 2026-06-30 --min-effective-n 100
```

上述命令只创建草案；填写所有必填研究参数并封存后才可进入 `RESEARCH`。不得将已被开发
过程见过的历史数据倒追为锁定 OOS。

## 发布不可变 DEV 数据快照

将 token 只放在当前进程环境，不写入仓库；命令会使用固定的项目级跨进程限流状态，按请求
保存响应、转换并原子发布到 `data/snapshots/dev/`：

```bash
export TUSHARE_TOKEN='<your-token>'
conda run -n quant_factory python -B -m cli.data publish-snapshot \
  --snapshot-id dev-2023-2024 \
  --start 2023-01-02 --end 2024-12-31 \
  --pool src/data_layer/resources/stock_pool.csv \
  --tables all \
  --fields open,high,low,close,pre_close,volume,amount,adj_factor,up_limit,down_limit
```

长窗口先在同一命令末尾加 `--plan-only`：它只校验协议、discovery 和完整请求计划，输出逐
endpoint 请求数、理论限流下限与 plan hash；不会创建 snapshot/store/staging，也不会联网。
生产抓取只重试有上限的瞬时网络错误；供应商拒绝、响应格式或数据合同错误立即失败。

发布后，回测、带回测的策略生成、参数/代码优化和 P5 均可显式选择该快照。请求窗口包含
warm-up，因此快照起点必须早于回测起点：

```bash
conda run -n quant_factory python -B -m cli.backtest run \
  --strategy double_ma --start 2024-01-02 --end 2024-12-31 \
  --data-snapshot dev-2023-2024 --html
```

运行产物会记录 snapshot ID、manifest hash 和实际授权窗口；找不到 store、原始审计链或请求
超出快照覆盖时会直接阻断，不会回退到 legacy cache。

发布结果同时输出按数据源划分的响应数、行数、空响应、日期覆盖、证券数和 Qlib
字段清单。这是快照结构摘要，不是供应商完整性证明。若包含
`stk_limit`，回测会优先用每日官方上下限价判定可成交性，缺失时才回退到板块/ST 规则推导。
回测也会逐个授权并合并快照中的 `stock_basic` shards，用 `list_date/delist_date`
区分未上市、已退市和活跃行情。若快照包含 `suspend_d`，只有明确 `S` 事件才解释为停牌；
已上市期间无行情但无 `S` 证据时仍显式标为 unknown。已知退市持仓缺少终止事件时会立即阻断，
不能用最后收盘价无限冻结资产。

对已发布快照执行完整网格诊断，或比较两次封存抓取：

```bash
conda run -n quant_factory python -B -m cli.data assess-snapshot \
  --data-snapshot dev-2023-2024 --start 2023-01-02 --end 2024-12-31 \
  --data-audit-ledger logs/data_access.sqlite3

conda run -n quant_factory python -B -m cli.data compare-snapshots \
  --previous-snapshot dev-2023-2024-v1 --data-snapshot dev-2023-2024-v2 \
  --start 2023-01-02 --end 2024-12-31 \
  --data-audit-ledger logs/data_access.sqlite3
```

第一条命令列出逐证券缺失会话和状态，并永久保留未认证 blocker。第二条命令将
相同 `endpoint + params` 的内容变化与新增/删除请求范围分开；它不猜测供应商修订顺序或业务主键。

`all` 当前包含
`stock_basic,trade_cal,daily,adj_factor,daily_basic,stk_limit,suspend_d,dividend`，
不含需要额外参数的 `index_weight` 或 `index_daily`。`dividend` 按证券保存一个供应商定义的全历史
固定字段响应，作为 RAW passthrough 封存，不转为 Qlib 特征。供应商未公布返回上限、
分页、修订顺序或历史可用时点，因此“全历史”只描述请求范围；完整性为 `UNVERIFIED`，
截断状态为 `INDETERMINATE`。空响应只表示抓取时观察为空；精确重复行保留并标记，不静默去重。对账仅使用同一快照中独立观测的
官方前收与相邻复权因子；因子反推的前收不能当作对账证据。

基准也不是隐式默认值。发布时须显式包含 `index_daily` 并传入
`--benchmark-codes 000300.SH`；回测再用同一 sealed snapshot 显式传入
`--benchmark-index 000300.SH`。loader 会复验请求集合/hash、数值与 OHLC，并要求点位逐日匹配
授权窗口内的 SSE 开市日。HTML 可据此显示 DEMO 主动指标，但运行产物会永久记录
`UNVERIFIED_PRICE_OR_TOTAL_RETURN`；在用户确认代码、价格/全收益和股息口径前不得晋级。
若已取得发行方方法文档、provider→官方代码映射和覆盖全部交易日的独立官方点位，可按
[`docs/BENCHMARK_SEMANTICS.md`](docs/BENCHMARK_SEMANTICS.md) 生成本地证据目录，并同时传入
`--benchmark-semantics-evidence` 与显式的 `--benchmark-max-absolute-error`。匹配成功只会升级为
`EVIDENCE_BOUND_SEMANTICS_MATCHED/DEMO`。Owner 已于 2026-08-17 确认
`000300.SH` 的价格指数/不再投资股息口径及 `0.0051` 点容差；传入
`--benchmark-owner-approval data/protocols/decisions/benchmark-000300-price-v1.json`
后会绑定为 `DEMO_SEMANTICS_OWNER_CONFIRMED`。该记录不替未来 campaign 选择默认基准，
历史 `available_at` 与 provider 完整性也仍是阻断项。启用产物封存时，批准文件会连同
语义证据一起进入 execution-recipe inventory，干净环境策略重放必须复验同一 hash。
对沪深 300 价格指数或全收益指数，可从已封存的 Tushare 基准直接抓取与之对齐的
中证官方原始 JSON；该命令不选基准，也不自动接受任何误差：

```bash
conda run -n quant_factory python -B -m cli.data capture-benchmark-evidence \
  --data-snapshot dev-csi300-2023-2024 --start 2023-01-02 --end 2024-12-31 \
  --benchmark-index 000300.SH --output .cache/csi300-price-evidence \
  --data-audit-ledger logs/data_access.sqlite3
```

历史成分池不能用“今天的 300 只”回填。先运行一次只读规划发现；它只保存经校验的成分并
记录每个 `index_weight` HTTPS 响应哈希，永久标记为 `PLANNING_ONLY`，不能用于回测或研究：

```bash
conda run -n quant_factory python -B -m cli.data discover-index-pool \
  --discovery-id csi300-2023-2024 --start 2023-01-02 --end 2024-12-31 \
  --index-codes 000300.SH
```

若同一 snapshot 同时需要默认八表、历史成分和基准，发布时必须明确列出十表。正式发布会
重新请求并封存全部 `index_weight`；规划文件漏掉任一历史成分都会使发布失败：

```bash
conda run -n quant_factory python -B -m cli.data publish-snapshot \
  --snapshot-id dev-csi300-2023-2024 --start 2023-01-02 --end 2024-12-31 \
  --index-discovery data/universe/index-discovery-csi300-2023-2024.json \
  --tables stock_basic,trade_cal,daily,adj_factor,daily_basic,stk_limit,suspend_d,dividend,index_weight,index_daily \
  --benchmark-codes 000300.SH \
  --fields open,high,low,close,pre_close,volume,amount,adj_factor,up_limit,down_limit
```

历史指数成分不是 `--tables all` 的隐式组成部分。发布时须显式追加
`index_weight`；使用 discovery 时会从其中绑定同一窗口、指数代码及前置种子月的历史
成分并与静态 `--pool` 互斥。也可继续手工提供完整 CSV 与 `--index-codes`，但漏成分同样
fail-closed。发布后可在四条研究路径中显式选择同一指数；指数与静态 `--pool` 互斥，
加载失败会直接阻断：

```bash
conda run -n quant_factory python -B -m cli.backtest run \
  --strategy double_ma --start 2024-01-02 --end 2024-12-31 \
  --data-snapshot dev-csi300-2023-2024 --index-universe 000300.SH \
  --benchmark-index 000300.SH --html
```

运行产物记录完整成分日程 hash、生效日期、快照年龄和池外持仓。策略在每个信号日只能看到
当时已知成员，不会用未来首个成分快照回填历史。`index_weight.trade_date` 到底何时对历史
研究者可见仍是 `UNVERIFIED`，在补齐独立 available-at 证据前不得据此晋级研究结果。
官方方法、当前运行解释及正式认证缺口见
[`docs/INDEX_UNIVERSE_SEMANTICS.md`](docs/INDEX_UNIVERSE_SEMANTICS.md)。

生产环境入口会保存每个 Tushare HTTPS JSON response body 的原字节，并证明它与
同 shard DataFrame 逐值一致。旧快照不会被追溯补认证；2026-08-12 的真实快照仍明确
保留 `provider_raw_http_bytes_not_preserved` blocker。信息水位
采用实际接收时刻对应的上海市场日期；因此今天回补的历史数据不能伪装成今天以前从未见过的
锁定 OOS。内容相同的 DEV snapshot 可由不同研究批次重新授权使用；LOCKED 数据才按批次隔离。

## Owner 项目外可选交叉检查

外部平台与 QuantFactory 没有产品或架构关系，也不属于项目阶段或验收门禁。Owner 如在项目外自行交叉检查，
比较时应使用相同的日期、价格、成本、交易时点和股票池。项目保留一个通用逐日账户比较器，
只用于定位首个差异；比较结果不改变阶段状态，也不得反调仿真假设凑数。

可选工具和严格逐日 NAV/现金比较命令见 [`docs/PARITY.md`](docs/PARITY.md)。比较器先复验
本地 evidence bundle，拒绝交易日缺口，且要求调用方显式给出绝对/相对误差上限。

## Web 与可选前向诊断

Web 仅规划为单用户、本机的薄工作台，研究逻辑必须位于应用服务中。当前 Web 代码为未
跟踪原型；M0 期间只允许本机只读访问，所有 HTTP 计算或写入请求均被阻断。没有注入
`DevDataSession` 时 data status 返回 `503`，dashboard 显示 `BLOCKED`；不能作为网络服务发布。

`ForwardObservationLedger` 已实现这条不下单链：`LIVE_FORWARD` 决策只能在信号
交易日首次固化，并且必须早于下一交易日数据的可用时刻；之后的回放绑定原
理论订单 hash、相邻 SSE 日历和 M2 A 股 T+1 账本。人工批注、审批、拒绝、冻结和异常
解释都只追加新事件。CLI 已覆盖注册、决策固化、次日回放、人工 review、时间线和
诊断报告。该能力不属于导出门禁；若主动运行 `LIVE_FORWARD`，决策先由回测 CLI 的
收盘冻结模式生成：

```bash
conda run -n quant_factory python -B -m cli.backtest run \
  --strategy-artifact strategy_artifact.json --start 2026-01-01 --end 2026-08-17 \
  --data-snapshot <snapshot-through-signal-day> \
  --forward-execution-session 2026-08-18 \
  --forward-decision-output data/forward/decision-2026-08-17.json
conda run -n quant_factory python -B -m cli.forward decision \
  --campaign-id <sha256> --actor owner --data-start 2026-01-01 \
  --signal-session 2026-08-17 --execution-session 2026-08-18 \
  --strategy-artifact-hash <sha256> --decision-json decision.json \
  --data-snapshot <snapshot-id> --data-audit-ledger <audit.sqlite3>
conda run -n quant_factory python -B -m cli.backtest run \
  --strategy-artifact strategy_artifact.json --start 2026-01-01 --end 2026-08-18 \
  --data-snapshot <snapshot-through-execution-day> \
  --forward-replay-decision decision.json \
  --forward-replay-output runner-replay.json
conda run -n quant_factory python -B -m cli.forward replay \
  --campaign-id <sha256> --decision-hash <sha256> --actor owner \
  --m2-ledger-json runner-replay.json --monitoring-json monitoring.json \
  --data-snapshot <snapshot-id> --data-audit-ledger <audit.sqlite3>
conda run -n quant_factory python -B -m cli.forward events --campaign-id <sha256>
conda run -n quant_factory python -B -m cli.forward verify
conda run -n quant_factory python -B -m cli.forward report --campaign-id <sha256>
```

`decision.json` 顶层必须精确包含 `signals`、`target_weights` 和
`theoretical_orders`；次日必须由同一 `DailyBacktestRunner` 从原始起点全量重放，
逐项复验策略动作、目标权重、理论订单和决策前账本 hash，再冻结
Runner replay envelope。`replay` 从已冻结 decision 推导两个相邻 SSE 交易日，
不接受调用者改写日期。`LIVE_FORWARD` 会拒绝手写 M2 JSON，并复验
Runner proof、StrategyArtifact hash 和当前 sealed data session。

`HISTORICAL_DRILL` 只验证契约。该链不下单、不接券商，不影响导出资格；
实盘、前向表现和外部忠实度验证都不在本项目范围内。
2026-08-17 的首个完整历史演练已将 5 个冻结订单用 Runner 原生回放全部成交，
账本 replay hash 为 `0711ff0e…bee1a08`；报告仍明确为
`historical_drill_replay_count=1, forward_eligible_replay_count=0`。

## 项目结构

已跟踪的主要实现位于：

```
src/
├── data_access/         # 数据会话、permit、审计、快照与 locked-vault 骨架
├── data_layer/          # Tushare 拉取、股票池、Parquet → Qlib bin
├── backtest/            # 日频内核、显式 T+1 结算、成本、A 股规则、Qlib 数据读取
├── strategy_factory/    # 策略生成、校验、基线策略
├── evaluation/          # 指标、归因与 HTML 报告
├── anti_overfit/        # 旧 P5 原型 + M7 严格开发门
├── optimization/        # M6 有预算参数/代码候选统一编排
├── experiments/         # append-only 家族/尝试账本与 pre-freeze 逻辑证明
├── locked_evaluator/    # 独立一次性 LOCKED 访问、审计与签名回执
├── forward_validation/  # 不下单决策/次日 M2 回放/人工复核 hash-chain
├── research_protocol/   # 研究协议数据结构与决策记录
└── web/                 # 本机只读 UI 与持久幂等作业监督基础

cli/                     # 数据、回测、生成、优化和 P5 命令行入口
tests/                   # 单元与集成测试
docs/                    # 计划与架构文档
```

`cli/web.py` 与 `src/web/` 仍是本机只读原型。`code_iter` 不可独立做候选选择；
只有通过 M6 orchestrator 的统一预算、硬约束和完整试验记账才属于已验证工程路径。

## 许可证

MIT
