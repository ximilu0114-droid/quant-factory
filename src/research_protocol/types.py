"""M0 阶段核心：版本化 ResearchProtocol 数据结构。

对应 ``docs/PLAN.md`` §7 M0：建立版本化 ResearchProtocol，至少包含
PLAN §1.3 / §7 M0 列出的所有约束；并把正式研究协议封存前仍需确认的
项目显式建模为 ``TBD-USER`` 哨兵。普通 DEMO 可以保留 TBD；每个研究
批次在晋级前各自补齐并封存，不存在项目级全局锁定日期。

设计原则：
- ``ResearchProtocol`` 是不可变的版本化对象；任何字段变化必须产生新
  版本（``compute_content_hash`` + 自增 ``version``）。
- ``TBD-USER`` 哨兵用单例字符串 ``"TBD-USER"`` 表示，``is_decided()``
  会对所有 Optional 字段扫描。
- 复杂约束（成本模型、晋级门禁）用嵌套 dataclass 表达，保持扁平 yaml
  可序列化。
- 不引入外部依赖（除了 stdlib + 项目内 dataclass），保证零依赖增量。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .decisions import TBD_USER

# ---- 协议/研究批次的 TBD-USER 决策项（PLAN §1.3 表格） ----
TBD_USER_FIELDS: tuple[str, ...] = (
    "asset_scope",  # 资产范围
    "default_universe",  # 兼容字段名；实义为本研究批次股票池
    "benchmark",  # 本研究批次基准 + 是否全收益
    "single_name_weight_cap",  # 单票权重上限
    "turnover_cap",  # 日/年换手上限
    "liquidity_floor",  # 最低流动性 + 最大成交参与率
    "locked_oos_window",  # 本研究批次的切分、锁定区间和最低有效样本量
)


# ---- 嵌套结构 ----


class BacktestKernel(str, Enum):
    """Repository execution kernel fixed by ADR-0001."""

    SELF_BUILT = "self_built"  # DailyBacktestRunner; Qlib is the data/feature layer
    TBD = TBD_USER


class WebDeploymentScope(str, Enum):
    """Web 部署范围；当前产品边界已确认为仅本机。"""

    LOCAL_ONLY = "local_only"  # 仅本机
    LAN = "lan"  # 局域网
    PUBLIC = "public"  # 需额外安全审查
    TBD = TBD_USER


@dataclass(frozen=True)
class Benchmark:
    """业绩基准 + 股息口径。"""

    code: str = TBD_USER  # 例: "000300.SH"（沪深300）
    total_return: bool = TBD_USER  # True=全收益, False=价格指数
    risk_free_code: str = TBD_USER  # 例: "ZERO" / 国债收益率序列标识


@dataclass(frozen=True)
class LiquidityFloor:
    """最低流动性 + 最大成交参与率。"""

    min_avg_daily_amount: float = TBD_USER  # 元；如 5_000_0000
    max_participation_rate: float = TBD_USER  # 0~1；如 0.10


@dataclass(frozen=True)
class TurnoverCap:
    """换手上限（日 / 年）。"""

    daily_max: float = TBD_USER  # 0~1
    annual_max: float = TBD_USER  # 0~1


@dataclass(frozen=True)
class OOSWindow:
    """本研究批次的 train/valid/locked-OOS 切分。

    这些日期不是普通回测的全局起止日期；每次 DEMO 回测仍显式选择
    ``start/end``。只有准备封存正式研究批次时才必须补齐本结构。
    """

    train_start: str = TBD_USER  # ISO
    train_end: str = TBD_USER  # ISO
    valid_end: str = TBD_USER  # ISO
    locked_oos_start: str = TBD_USER  # ISO；锁定集开始
    locked_oos_end: str = TBD_USER  # ISO；锁定集结束
    min_effective_n: int = TBD_USER  # 最低有效样本量


@dataclass(frozen=True)
class CostProfile:
    """成本模型（基础 + 压力）。"""

    commission_bps: float = TBD_USER  # 1 bp = 0.01%
    commission_min: float = TBD_USER  # 单笔最低佣金（元）
    stamp_tax_bps: float = TBD_USER  # 卖出印花税；历史分段须在 M2 认证
    transfer_fee_bps: float = TBD_USER  # 过户费
    slippage_bps: float = TBD_USER  # 基础滑点
    impact_enabled: bool = TBD_USER  # 是否启用冲击成本
    stress_multiplier: float = TBD_USER  # 压力测试 = 基础 × multiplier


@dataclass(frozen=True)
class PromotionGate:
    """晋级硬门禁（PLAN §2 / §7 M7）。"""

    min_wf_robustness: float = TBD_USER
    min_cpcv_ci_low: float = TBD_USER
    max_holm_p_adjusted: float = TBD_USER
    min_param_plateau: float = TBD_USER
    min_locked_oos_effective_n: int = TBD_USER
    significance_alpha: float = TBD_USER
    min_statistical_power: float = TBD_USER


@dataclass(frozen=True)
class ExecutionTiming:
    """平台级信号 / 执行时点；策略周期由 StrategyArtifact 声明。"""

    signal_decision_time: str = TBD_USER  # close / open_next
    execution_time: str = TBD_USER  # close / open_next / vwap_next
    strategy_timing_source: str = "strategy_artifact"


@dataclass(frozen=True)
class CapitalPolicy:
    """资本是逐次运行场景，不是平台或策略的全局常数。"""

    initial_capital_source: str = "per_run_explicit"
    capacity_sweep_required: bool = True


@dataclass(frozen=True)
class TrialBudget:
    """试验预算（PLAN §7 M6）。"""

    max_candidates: int = TBD_USER
    max_wallclock_seconds: int = TBD_USER
    max_family_size: int = TBD_USER


@dataclass(frozen=True)
class HumanApproval:
    """人工审批与产品责任边界。"""

    freeze_requires_signature: bool = True
    export_requires_signature: bool = True
    internal_forward_observation_required: bool = False
    external_fidelity_validation_required: bool = False


# ---- 主结构 ----


@dataclass(frozen=True)
class ResearchProtocol:
    """版本化研究协议（PLAN §7 M0）。

    不可变 + 内容哈希。任何字段变化必须生成新版本。
    缺省所有 TBD-USER 字段都是 ``"TBD-USER"`` 字符串，强制
    ``is_decided()`` 返回 False，阻止"协议未确认就开跑"的情况。
    """

    # ---- 元信息 ----
    name: str = "default"
    version: str = "0.0.0"  # 由 compute_content_hash 自动维护
    content_hash: str = ""  # 完整 SHA-256（封存后填写）
    parent_content_hash: str = ""  # 修订来源；首版为空
    created_at: str = ""  # 带时区 ISO 时间
    # 审计确认人；不是密码学签名，也不能代替后续人工审批凭证。
    author: str = ""

    # ---- 已硬性确认的约束（PLAN §1.2 / §7 M0） ----
    tushare_credit_limit: int = 2100  # 积分上限
    no_short: bool = True  # 无做空
    no_leverage: bool = True  # 无杠杆
    ai_locked_oos_blocked: bool = True  # AI 不得接触锁定集
    shadow_no_real_orders: bool = True  # 影子验证不下单

    # ---- 协议/研究批次的 TBD-USER 决策项（PLAN §1.3） ----
    # Repository owner accepted ADR-0001: keep the A-share DailyBacktestRunner.
    backtest_kernel: str = BacktestKernel.SELF_BUILT.value
    asset_scope: str = TBD_USER
    # Legacy serialized name; selection is campaign-specific, never a platform default.
    default_universe: str = TBD_USER
    benchmark: Benchmark = field(default_factory=Benchmark)
    capital_policy: CapitalPolicy = field(default_factory=CapitalPolicy)
    gross_exposure_cap: float = TBD_USER  # 总仓位上限 0~1
    single_name_weight_cap: float = TBD_USER  # 0~1
    turnover_cap: TurnoverCap = field(default_factory=TurnoverCap)
    liquidity_floor: LiquidityFloor = field(default_factory=LiquidityFloor)
    locked_oos_window: OOSWindow = field(default_factory=OOSWindow)
    # 仓库 owner 已确认：Web 只允许本机回环访问。
    web_deployment_scope: str = WebDeploymentScope.LOCAL_ONLY.value

    # ---- 已硬性确认的具体规则（PLAN §7 M0 列表） ----
    cost: CostProfile = field(default_factory=CostProfile)
    execution: ExecutionTiming = field(default_factory=ExecutionTiming)
    trial_budget: TrialBudget = field(default_factory=TrialBudget)
    promotion_gate: PromotionGate = field(default_factory=PromotionGate)
    human_approval: HumanApproval = field(default_factory=HumanApproval)

    def to_dict(self) -> dict[str, Any]:
        """转纯 dict（嵌套 dataclass 递归展开），供 hash / YAML 用。"""
        return _to_dict(self)

    def tbd_user_fields(self) -> list[str]:
        """返回所有仍是 ``TBD-USER`` 状态的字段路径。"""
        from .decisions import find_undecided

        return find_undecided(self)

    def is_decided(self) -> bool:
        """正式研究所需决策是否已确认；False 仍可运行 DEMO。"""
        return len(self.tbd_user_fields()) == 0

    def short_summary(self) -> str:
        """一行状态摘要，方便 CLI / 日志。"""
        n_tbd = len(self.tbd_user_fields())
        hash_label = self.content_hash[:8] if self.content_hash else "UNSEALED"
        if n_tbd == 0:
            return f"protocol={self.name} v{self.version} hash={hash_label} DECIDED"
        return f"protocol={self.name} v{self.version} hash={hash_label} TBD-USER × {n_tbd}"


def _to_dict(obj: Any) -> Any:
    """递归把 dataclass 转 dict；其他原样返回。"""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_dict(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, Enum):
        return obj.value
    return obj
