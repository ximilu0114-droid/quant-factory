# 正式执行风险计量合同提案

状态：**2026-09-06 owner 已授权代理自行选择合理口径并继续实施；本轮采用同证券同日累计参与率。具体生产执行仍绑定完整批次合同；本文及工程测试不授予正式研究执行权。**
核查日期：2026-09-06。数值限制仍从该批次封存的 `ResearchProtocol` 逐值提取，
本文不填写任何预算、风险上限、流动性下限或回看长度。

正式执行除了六个风险数值，还必须有 owner 签名绑定的完整
`risk_measurement_contract`。原协议没有唯一规定换手率分母、双边或单边口径、
流动性平均的缺失值处理、参与率按单笔还是按日累加；不能把实现者的选择冒充既定要求。
缺少合同、存在未知字段或选择未实现口径时，正式入口应返回 `BLOCKED`。

## 需要签名的全部字段

下表列出当前 v1 能精确复算的选项。所有字段必填，无默认值。
现已依据 owner 的本轮授权选择表内共同定义及按日累计参与率；单笔模式仅保留兼容能力，
不会成为新批次的隐含替代口径。各批仍显式固化全部字段，不修改已封存历史合同。

| 字段 | v1 支持值 | 确切含义 |
| --- | --- | --- |
| `schema_version` | `quantfactory.research-risk-measurement.v1` | 固定本版完整计量合同。 |
| `target_exposure` | `SUBMITTED_LONG_ONLY_TARGET_WEIGHTS` | 在每次策略提交目标时检查非负权重、单票上限和权重总和上限。 |
| `daily_turnover` | `TWO_SIDED_TRADED_VALUE_OVER_PRETRADE_NAV` | 每日买入成交额加卖出成交额，除以下述明确的 NAV 分母。 |
| `annual_turnover` | `CALENDAR_YEAR_SUM_OF_DAILY_TWO_SIDED_RATIOS` | 同一完整新建模拟账户，在每个自然年内累加每日比率。 |
| `nav_basis` | `PREVIOUS_SESSION_CLOSE_NAV_OR_INITIAL_CASH` | 前一已记录交易日收盘 NAV；模拟账户首日为明确的初始现金。 |
| `liquidity_average` | `FULL_PREVIOUS_N_MARKET_SESSIONS_ARITHMETIC_MEAN` | 成交日前严格 N 个完整市场交易日的成交额算术平均。 |
| `liquidity_amount_unit` | `TUSHARE_THOUSAND_CNY` | 当前认证源及 Qlib 字段单位为千元，乘 1000 后与协议的元比较。 |
| `liquidity_scope` | `EACH_EXECUTED_SECURITY_DAY` | 对每个实际发生成交的证券与日期执行流动性下限检查。 |
| `participation` | 本轮选择 `DAILY_TWO_SIDED_SHARES_OVER_CAUSAL_REFERENCE_VOLUME`；兼容已显式签名的 `PER_FILL_SHARES_OVER_CAUSAL_REFERENCE_VOLUME` | 本轮使用同证券同日买卖双边股数之和作为分子；分母见下文。 |

数值合同仍是 `gross_exposure_cap`、`single_name_weight_cap`、
`daily_turnover_cap`、`annual_turnover_cap`、`min_avg_daily_amount`、
`max_participation_rate` 六项，分别匹配协议对应字段。合法数值范围沿用
`src/research_protocol/validation.py`：年度累计可大于 1，不因旧类型注释把它收窄为 1；
日换手上限仍在 `[0,1]`，流动性下限与最大参与率必须为正。
显式 `CostConfig.volume_lookback_sessions` 是 N，不能从缺失历史自动缩短。

## 换手率和净值

对完整模拟账户的交易日 d，令 `A_d = sum(fill.price * fill.shares)`，包括买入和卖出。
成交金额使用 runner 已记录的实际执行价格，价格中已有滑点；佣金、印花税、过户费和
单独记账的冲击费用不重复加入成交金额。费用仍影响账户现金与后续 NAV。
取消、拒绝和未成交部分不计入金额；部分成交只计实际股数。

令 `D_d` 为前一模拟交易日收盘 NAV；第一天使用签名指定的初始现金。
计算 `T_d = A_d / D_d`，并逐日与 `daily_turnover_cap` 比较。
每个自然年 y 计算 `T_y = sum(T_d for d in y)`，与 `annual_turnover_cap` 比较。
不除以 2，不乘 252，不使用平均 NAV，不按当前已观察天数外推全年。
零成交日必须保留，不能从账本删除后重置分母或隐藏累计。

这里的 `PRETRADE_NAV` **明确采用前收盘 NAV 口径**，不是当日开盘重新估值的 NAV。
不能调用 `DailyBacktestRunner._nav(day)` 来取得开盘前分母：该函数会读取 day 的收盘价格。
公司行动晨间处理也不会回写前一日已经确定的分母；其后续权益由完整日账本记录。
若需要真正的开盘 NAV、外部现金流校正、滚动 12 个月或单边口径，应另明确规则并实现对应证据合同。

账户从本次签名指定资本、空持仓开始。跨自然年只重置年度分组，不重置账户状态。
年中开始的运行报告的是该新模拟账户在该年的已执行累计，不声称覆盖一个已有账户的更早交易，
也不是未来全年风控保证。不能取训练或评分的局部流水来替代完整运行账本。

旧 `src/evaluation/metrics.py` 的展示指标使用单边、平均 NAV、年化口径，
本合同不拿该 `turnover` 数字作风控判定。保留旧报表语义，避免修改历史结果含义。

## 流动性和实际成交参与率

市场日历必须来自认证数据，不能从恰好有行情的证券行推断交易日。
完整认证日历可以宽于本次 materialized 行情区间；行情区间内部必须覆盖每个交易日。
每个实际成交证券还必须具有成交日前 N 个市场交易日的逐日成交额和成交量。
逐值为有限、非负数才可使用；明确记录的零成交额参与平均，缺行、NaN 和停牌缺报均不自动补零。
历史不足返回 `liquidity_history_incomplete`，缺失或不合法的数值也返回具体 `BLOCKED` 原因。

当前 Qlib converter 将 TuShare `daily.amount`、`daily.vol` 原值写入 amount、volume；
官方定义分别为千元和手。因此成交额乘 1000，`volume_unit_multiplier` 必须显式为 100。
owner 签名不能改变源数据的单位事实；错误倍数返回 `tushare_volume_unit_mismatch`。
其他源或其他单位需要独立认证与新合同，不能套用本版。[TuShare 日线官方字段定义](https://tushare.pro/document/2?doc_id=27)

v1 参与率只支持 `CostConfig.volume_reference='previous_day'`：在上述 N 个市场交易日内，
倒序取最近一个明确为正的成交量，乘 100 转成股数，与 runner 的因果参考量一致。
不读取成交日的收盘后全日成交量。历史量全为零或缺少可验证参考量时返回 `BLOCKED`。
`open_auction` 需要另外证明竞价量的可见时刻，`none` 无法复核参与率，本版均阻断。

按单笔模式，每笔实际股数除以该参考股数；按日累计模式，同一证券同日全部买卖股数相加，
再除以同一参考量，拆单不能降低该日累计参与率。二者可能给出不同风险结论，必须明确选择。
这衡量的是相对于可见历史参考量的模拟参与率，不声称预知当日实际全市场成交量。

## 执行和证据边界

组件在 `src/backtest/research_risk.py`：

- `RiskMeasurementContract` / `risk_measurement_contract_from_dict`：不可变的严格字段合同。
- `ResearchRiskPolicy.from_protocol` / `research_risk_policy_from_dict`：提取明确数值，保留协议限制。
- `validate_research_target_weights`：在撮合前拒绝超限目标；不替策略剪裁或自动再分配权重。
- `validate_research_executed_fills`：绑定完整 runner 流水哈希与同一 CostConfig，核对订单与实际成交数目、
  完整日历、每日会计恒等式，再输出日/年换手、逐证券流动性及实际成交参与率证据。

报告绑定 `ledger_hash`、计量合同哈希与数值政策哈希。算术报告本身不能授予 RESEARCH、
签发数据证书或替代 owner 签名。真实源事实、完整行情与日历、签名批准、策略隔离、campaign
原子试验占用仍由各自可信入口提供；自行传入 DataFrame 或重算一个假账本的 hash 不会获得权限。
成交后风险不通过时不得封存为合格结果；已占用的真实试验预算不因此释放。

本版目标限制不宣称价格漂移后持仓仍持续满足单票或总敞口上限，也不宣称对未成交订单、
闲置持仓实施了额外流动性规则。若 owner 要求这些行为，需要先明确如何处置被动超限、
停牌与无法卖出状态，不能由实现偷偷增加强制调仓。依据本轮委托，后续协议数值由实现者
在查看候选表现前明确固化，再经既有签名身份流程绑定，不再等待 owner 逐项选择口径。
此提案本身不启动真实研究，不触碰 Locked 数据或放宽 TuShare 2100 白名单。
