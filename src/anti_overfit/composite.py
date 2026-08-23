"""P5.7 综合过拟合风险评分。

整合 P5.1 ~ P5.6 的结果，输出一个 0~1 的综合过拟合风险分数。
0 = 高风险（强烈不建议实盘），1 = 低风险。

各维度子分数（每项 0~1）：
- P5.1 test 段夏普 > 0 → 1，否则 0
- P5.2 walk-forward robustness_score 直接用
- P5.3 CPCV：mean > 0 AND ci_low > 0 → 1，否则按 ci_low 缩放
- P5.4 Holm p_adjusted < 0.05 → 1，否则 0
- P5.5 容量：>= 100M → 1，10M~100M → 0.7，1M~10M → 0.4，< 1M → 0
- P5.6 plateau_ratio 直接用

权重（总和 = 1.0）：
- p5.1: 0.10
- p5.2: 0.25
- p5.3: 0.25
- p5.4: 0.15
- p5.5: 0.10
- p5.6: 0.15

最终 risk_level:
- score >= 0.7: "low" (低风险)
- 0.4 <= score < 0.7: "medium"
- score < 0.4: "high"
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.anti_overfit.credibility import EXPERIMENTAL, is_promotable


@dataclass
class DefenseScores:
    """各道防线的子分数和原始结果摘要。"""

    p51_test_sharpe: float  # P5.1 test 段夏普
    p52_robustness: float  # P5.2 walk-forward robustness_score
    p53_cpcv_mean: float  # P5.3 CPCV mean sharpe
    p53_cpcv_ci_low: float  # P5.3 CPCV 95% CI 下界
    p54_holm_p_adjusted: float  # P5.4 Holm 校正后 p
    p55_recommended_aum: float  # P5.5 推荐 AUM
    p56_plateau_ratio: float  # P5.6 plateau ratio

    # 子分数（0-1）
    s51: float
    s52: float
    s53: float
    s54: float
    s55: float
    s56: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OverfitRiskReport:
    """综合过拟合风险评估报告。

    可信度字段（PLAN §10）：
    - ``credibility``: 可信度标签。``compute_overfit_risk`` 当前固定写
      ``"EXPERIMENTAL"``。这是旧 P5 综合分接口；即使 M0–M4 工程模块已经落地，
      该输出也没有绑定具体批次的逐项研究证据，综合分不可用于晋级判断。
    - ``promotion_allowed``: 是否允许晋级到 ``RESEARCH_CANDIDATE``。
      当前永远为 ``False``，由 ``credibility`` 白名单统一控制。
    """

    strategy_name: str
    score: float  # 0=高风险, 1=低风险
    risk_level: str  # "low" / "medium" / "high"
    weights: dict[str, float]
    subscores: dict[str, float]
    raw: DefenseScores
    notes: list[str]
    # 旧 P5 兼容字段（PLAN §10）
    credibility: str = EXPERIMENTAL
    promotion_allowed: bool = False

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "score": self.score,
            "risk_level": self.risk_level,
            "weights": self.weights,
            "subscores": self.subscores,
            "raw": self.raw.to_dict(),
            "notes": list(self.notes),
            "credibility": self.credibility,
            "promotion_allowed": self.promotion_allowed,
        }

    def can_promote(self) -> bool:
        """是否允许晋级到下一步研究流程。PLAN §10 P1：当前必返回 False。"""
        return is_promotable(self)


WEIGHTS: dict[str, float] = {
    "p5.1": 0.10,
    "p5.2": 0.25,
    "p5.3": 0.25,
    "p5.4": 0.15,
    "p5.5": 0.10,
    "p5.6": 0.15,
}


def _subscore_p51(test_sharpe: float) -> float:
    if test_sharpe > 0:
        return 1.0
    if test_sharpe > -0.5:
        return 0.5
    return 0.0


def _subscore_p52(robustness: float) -> float:
    if not (robustness >= 0):
        return 0.0
    return float(min(1.0, max(0.0, robustness)))


def _subscore_p53(mean: float, ci_low: float) -> float:
    """mean > 0 AND ci_low > 0 → 1; ci_low < 0 → 衰减; 都负 → 0。"""
    if mean > 0 and ci_low > 0:
        return 1.0
    if mean > 0:
        # ci_low < 0 但 mean > 0 → 部分分
        return max(0.0, min(0.7, 0.5 + 0.5 * (ci_low / mean) if mean != 0 else 0.0))
    return 0.0


def _subscore_p54(p_adjusted: float) -> float:
    if not (p_adjusted >= 0):
        return 0.0
    if p_adjusted < 0.01:
        return 1.0
    if p_adjusted < 0.05:
        return 0.7
    if p_adjusted < 0.10:
        return 0.4
    return 0.0


def _subscore_p55(recommended_aum: float) -> float:
    if recommended_aum >= 100e6:
        return 1.0
    if recommended_aum >= 10e6:
        return 0.7
    if recommended_aum >= 1e6:
        return 0.4
    if recommended_aum > 0:
        return 0.1
    return 0.0


def _subscore_p56(plateau_ratio: float) -> float:
    if not (plateau_ratio >= 0):
        return 0.0
    return float(min(1.0, max(0.0, plateau_ratio)))


def compute_overfit_risk(
    strategy_name: str,
    *,
    p51_test_sharpe: float = 0.0,
    p52_robustness: float = 0.0,
    p53_cpcv_mean: float = 0.0,
    p53_cpcv_ci_low: float = 0.0,
    p54_holm_p_adjusted: float = 1.0,
    p55_recommended_aum: float = 0.0,
    p56_plateau_ratio: float = 0.0,
) -> OverfitRiskReport:
    """根据各防线结果计算综合过拟合风险评分。

    Args:
        strategy_name: 策略名
        p51_test_sharpe: P5.1 test 段夏普
        p52_robustness: P5.2 walk-forward robustness_score
        p53_cpcv_mean: P5.3 CPCV mean sharpe
        p53_cpcv_ci_low: P5.3 CPCV 95% CI 下界
        p54_holm_p_adjusted: P5.4 Holm 校正后 p_value（单策略时用 sharpe_significance p）
        p55_recommended_aum: P5.5 推荐 AUM
        p56_plateau_ratio: P5.6 参数平原比
    """
    s51 = _subscore_p51(p51_test_sharpe)
    s52 = _subscore_p52(p52_robustness)
    s53 = _subscore_p53(p53_cpcv_mean, p53_cpcv_ci_low)
    s54 = _subscore_p54(p54_holm_p_adjusted)
    s55 = _subscore_p55(p55_recommended_aum)
    s56 = _subscore_p56(p56_plateau_ratio)

    score = (
        WEIGHTS["p5.1"] * s51
        + WEIGHTS["p5.2"] * s52
        + WEIGHTS["p5.3"] * s53
        + WEIGHTS["p5.4"] * s54
        + WEIGHTS["p5.5"] * s55
        + WEIGHTS["p5.6"] * s56
    )
    score = float(max(0.0, min(1.0, score)))
    if score >= 0.7:
        level = "low"
    elif score >= 0.4:
        level = "medium"
    else:
        level = "high"

    notes: list[str] = []
    if s51 < 0.5:
        notes.append(f"⚠ P5.1 test 段夏普 {p51_test_sharpe:.2f} ≤ 0，样本外表现不佳")
    if s52 < 0.5:
        notes.append(f"⚠ P5.2 walk-forward robustness {p52_robustness:.2f} 偏低，跨窗口表现不稳")
    if s53 < 0.5:
        notes.append(
            f"⚠ P5.3 CPCV 均值 {p53_cpcv_mean:.2f} 或 CI 下界 {p53_cpcv_ci_low:.2f} 暗示结果不显著"
        )
    if s54 < 0.5:
        notes.append(f"⚠ P5.4 Holm p={p54_holm_p_adjusted:.3f} > 0.05，家族检验下不显著")
    if s55 < 0.4:
        notes.append(f"⚠ P5.5 推荐 AUM {p55_recommended_aum/1e6:.1f}M 偏低，策略容量小")
    if s56 < 0.4:
        notes.append(
            f"⚠ P5.6 plateau_ratio {p56_plateau_ratio:.2f} < 0.4，参数高原小，可能过拟合最优"
        )
    if level == "low":
        # NOTE（PLAN §10 P1）：risk_level 仅描述反过拟合防线得分的高低，
        # 不构成"可实盘"建议；本报告被强制打 EXPERIMENTAL 标签、禁止晋级。
        notes.append(f"⚠ 综合过拟合防线分 {score:.2f} 较低，但本结果仍属 EXPERIMENTAL，禁止晋级")
    elif level == "medium":
        notes.append(f"⚠ 综合过拟合风险 {score:.2f} 中等，建议更多验证（如增加 WF 窗口数）")
    else:
        notes.append(f"⚠ 综合过拟合风险 {score:.2f} 较高，**不构成晋级依据**")

    raw = DefenseScores(
        p51_test_sharpe=p51_test_sharpe,
        p52_robustness=p52_robustness,
        p53_cpcv_mean=p53_cpcv_mean,
        p53_cpcv_ci_low=p53_cpcv_ci_low,
        p54_holm_p_adjusted=p54_holm_p_adjusted,
        p55_recommended_aum=p55_recommended_aum,
        p56_plateau_ratio=p56_plateau_ratio,
        s51=s51,
        s52=s52,
        s53=s53,
        s54=s54,
        s55=s55,
        s56=s56,
    )
    return OverfitRiskReport(
        strategy_name=strategy_name,
        score=score,
        risk_level=level,
        weights=dict(WEIGHTS),
        subscores={
            "p5.1": s51,
            "p5.2": s52,
            "p5.3": s53,
            "p5.4": s54,
            "p5.5": s55,
            "p5.6": s56,
        },
        raw=raw,
        notes=notes,
    )
