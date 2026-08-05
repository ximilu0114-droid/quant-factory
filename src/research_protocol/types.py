"""M0 阶段核心：版本化 ResearchProtocol 数据结构。

对应 ``docs/PLAN.md`` §7 M0：建立版本化 ResearchProtocol，至少包含
PLAN §1.3 / §7 M0 列出的所有约束；并把 §1.3 仍需用户确认的 9 项
``TBD-USER`` 决策显式建模为 ``TBD-USER`` 哨兵，由 M0 验收门禁"协议
不得包含 TBD-USER"强制用户在研究运行前补齐。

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

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any

from .decisions import TBD_USER


# ---- 9 项 TBD-USER 决策项的字段名（PLAN §1.3 表格） ----
TBD_USER_FIELDS: tuple[str, ...] = (
    "backtest_kernel",            # 1. 自研 runner vs Qlib
    "default_universe",           # 2. 默认股票池
    "benchmark",                  # 3. 默认基准 + 是否全收益
    "aum",                        # 4. 研究资金规模
    "single_name_weight_cap",     # 5. 单票权重上限
    "turnover_cap",               # 6. 日/年换手上限
    "liquidity_floor",            # 7. 最低流动性 + 最大成交参与率
    "locked_oos_window",          # 8. 锁定样本长度 + 最低有效样本量
    "web_deployment_scope",       # 9. Web 部署范围
)


# ---- 嵌套结构 ----

class BacktestKernel(str, Enum):
    """回测内核选择。PLAN §1.3 / §7 M0 待用户确认。"""
    SELF_BUILT = "self_built"   # 自研 DailyBacktestRunner（当前默认）
    QLIB_NATIVE = "qlib_native"  # Qlib 原生执行器
    TBD = TBD_USER


class WebDeploymentScope(str, Enum):
    """Web 部署范围。PLAN §1.3 第 9 项。"""
    LOCAL_ONLY = "local_only"   # 仅本机
    LAN = "lan"                 # 局域网
    PUBLIC = "public"           # 需额外安全审查
    TBD = TBD_USER


@dataclass(frozen=True)
class Benchmark:
    """业绩基准 + 股息口径。"""
    code: str = TBD_USER            # 例: "000300.SH"（沪深300）
    total_return: bool = TBD_USER   # True=全收益, False=价格指数
    risk_free_code: str = ""        # 例: "国债ETF"或"活期"；可为空


@dataclass(frozen=True)
class LiquidityFloor:
    """最低流动性 + 最大成交参与率。"""
    min_avg_daily_amount: float = TBD_USER  # 元；如 5_000_0000
    max_participation_rate: float = TBD_USER  # 0~1；如 0.10


@dataclass(frozen=True)
class TurnoverCap:
    """换手上限（日 / 年）。"""
    daily_max: float = TBD_USER     # 0~1
    annual_max: float = TBD_USER    # 0~1


@dataclass(frozen=True)
class OOSWindow:
    """样本外窗口边界。"""
    train_start: str = TBD_USER     # ISO
    train_end: str = TBD_USER       # ISO
    valid_end: str = TBD_USER       # ISO
    locked_oos_start: str = TBD_USER  # ISO；锁定集开始
    locked_oos_end: str = TBD_USER    # ISO；锁定集结束
    min_effective_n: int = TBD_USER  # 最低有效样本量


@dataclass(frozen=True)
class CostProfile:
    """成本模型（基础 + 压力）。"""
    commission_bps: float = 15.0          # 佣金 万1.5
    commission_min: float = 5.0           # 最低 5 元
    stamp_tax_bps: float = 10.0           # 印花税 千1（卖出）
    transfer_fee_bps: float = 1.0         # 过户费 万0.1
    slippage_bps: float = 10.0            # 滑点 0.1%
    impact_enabled: bool = True           # 是否启用冲击成本
    stress_multiplier: float = 2.0        # 压力测试 = 基础 × multiplier


@dataclass(frozen=True)
class PromotionGate:
    """晋级硬门禁（PLAN §2 / §7 M7）。"""
    min_wf_robustness: float = 0.6        # walk-forward robustness 阈值
    min_cpcv_ci_low: float = 0.0          # CPCV CI 下界
    max_holm_p_adjusted: float = 0.05     # Holm 校正后 p
    min_param_plateau: float = 0.4        # 参数平原比
    min_capacity_aum: float = 10_000_000.0  # 容量 ≥ 1000 万
    min_locked_oos_effective_n: int = 60  # 锁定 OOS 最低有效样本


@dataclass(frozen=True)
class ExecutionTiming:
    """信号 / 执行时点、持有周期、再平衡频率。"""
    signal_decision_time: str = "close"   # close / open_next
    execution_time: str = "open_next"     # close / open_next / vwap_next
    holding_period_days: int = TBD_USER   # 平均持有天数
    rebalance_freq_days: int = TBD_USER   # 再平衡频率


@dataclass(frozen=True)
class TrialBudget:
    """试验预算（PLAN §7 M6）。"""
    max_candidates: int = 200
    max_wallclock_seconds: int = 3600
    max_family_size: int = 50


@dataclass(frozen=True)
class HumanApproval:
    """人工审批点（PLAN §7 M8 / M9）。"""
    freeze_requires_signature: bool = True
    export_requires_signature: bool = True
    forward_observation_days: int = 60     # 行为观察
    engineering_observation_days: int = 20  # 工程稳定性


# ---- 主结构 ----

@dataclass(frozen=True)
class ResearchProtocol:
    """版本化研究协议（PLAN §7 M0）。

    不可变 + 内容哈希。任何字段变化必须生成新版本。
    缺省所有 TBD-USER 字段都是 ``"TBD-USER"`` 字符串，强制
    ``is_decided()`` 返回 False，阻止"协议未签字就开跑"的情况。
    """

    # ---- 元信息 ----
    name: str = "default"
    version: str = "0.0.0"           # 由 compute_content_hash 自动维护
    content_hash: str = ""           # 内容哈希（hex 16 字符）
    created_at: str = ""             # ISO 时间
    author: str = ""                 # 创建者 / 签字人

    # ---- 已硬性确认的约束（PLAN §1.2 / §7 M0） ----
    tushare_credit_limit: int = 2100             # 积分上限
    no_short: bool = True                        # 无做空
    no_leverage: bool = True                     # 无杠杆
    ai_locked_oos_blocked: bool = True           # AI 不得接触锁定集
    shadow_no_real_orders: bool = True           # 影子验证不下单

    # ---- 9 项 TBD-USER 决策项（PLAN §1.3） ----
    backtest_kernel: str = TBD_USER
    default_universe: str = TBD_USER
    benchmark: Benchmark = field(default_factory=Benchmark)
    aum: float = TBD_USER                         # 元
    single_name_weight_cap: float = TBD_USER       # 0~1
    turnover_cap: TurnoverCap = field(default_factory=TurnoverCap)
    liquidity_floor: LiquidityFloor = field(default_factory=LiquidityFloor)
    locked_oos_window: OOSWindow = field(default_factory=OOSWindow)
    web_deployment_scope: str = TBD_USER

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
        """所有必填决策项是否已签字。False ⇒ 阻止任何 RESEARCH 运行。"""
        return len(self.tbd_user_fields()) == 0

    def short_summary(self) -> str:
        """一行状态摘要，方便 CLI / 日志。"""
        n_tbd = len(self.tbd_user_fields())
        if n_tbd == 0:
            return f"protocol={self.name} v{self.version} hash={self.content_hash[:8]} DECIDED"
        return f"protocol={self.name} v{self.version} hash={self.content_hash[:8]} TBD-USER × {n_tbd}"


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
