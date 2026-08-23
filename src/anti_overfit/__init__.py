"""Anti-overfitting evaluation primitives."""

from src.anti_overfit.capacity_replay import (
    CapacityReplayAssessment,
    CapacityReplayError,
    CapacityReplayObservation,
    CapacityReplayReport,
    evaluate_capacity_replay,
    replay_runner_capacity,
)
from src.anti_overfit.capacity_surface import (
    CapacitySurfaceError,
    CapacitySurfaceReport,
    CapacitySurfaceScenario,
    CapacitySurfaceSlice,
    replay_runner_capacity_surface,
)
from src.anti_overfit.family_statistics import (
    CandidateFamilyStatistic,
    FamilyStatisticsError,
    FamilyStatisticsReport,
    evaluate_oos_candidate_family,
)
from src.anti_overfit.m7_gate import (
    M7EngineeringReport,
    M7GateError,
    evaluate_m7_engineering_gate,
)
from src.anti_overfit.pbo import (
    PBOCombinationResult,
    PBOError,
    PBOReport,
    estimate_probability_of_backtest_overfitting,
)
from src.anti_overfit.perturbation import (
    PerturbationAssessment,
    PerturbationError,
    PerturbationObservation,
    PerturbationReport,
    PerturbationSpec,
    evaluate_perturbation_matrix,
    replay_runner_perturbations,
)

__all__ = [
    "CandidateFamilyStatistic",
    "CapacityReplayAssessment",
    "CapacityReplayError",
    "CapacityReplayObservation",
    "CapacityReplayReport",
    "CapacitySurfaceError",
    "CapacitySurfaceReport",
    "CapacitySurfaceScenario",
    "CapacitySurfaceSlice",
    "FamilyStatisticsError",
    "FamilyStatisticsReport",
    "M7EngineeringReport",
    "M7GateError",
    "PBOCombinationResult",
    "PBOError",
    "PBOReport",
    "PerturbationAssessment",
    "PerturbationError",
    "PerturbationObservation",
    "PerturbationReport",
    "PerturbationSpec",
    "estimate_probability_of_backtest_overfitting",
    "evaluate_capacity_replay",
    "evaluate_m7_engineering_gate",
    "evaluate_oos_candidate_family",
    "evaluate_perturbation_matrix",
    "replay_runner_capacity",
    "replay_runner_capacity_surface",
    "replay_runner_perturbations",
]
