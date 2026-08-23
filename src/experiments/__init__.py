"""Immutable experiment identity, isolation proof, and attempt accounting."""

from .isolation import (
    IsolationProofError,
    PreFreezeIsolationProof,
    build_prefreeze_isolation_proof,
)
from .m4_gate import M4EngineeringReport, M4GateError, evaluate_m4_engineering_gate
from .nested_walk_forward import (
    FoldSelectionResult,
    NestedWalkForwardFold,
    NestedWalkForwardResult,
    NestedWalkForwardSchedule,
    NoEligibleCandidateError,
    TemporalStrategyContract,
    WalkForwardDesignError,
    build_nested_walk_forward_schedule,
    evaluate_nested_walk_forward,
)
from .registry import (
    ExperimentEvent,
    ExperimentFamily,
    ExperimentIntegrityError,
    ExperimentRegistry,
    ExperimentRegistrySnapshot,
    ExperimentStatus,
)

__all__ = [
    "ExperimentEvent",
    "ExperimentFamily",
    "ExperimentIntegrityError",
    "ExperimentRegistry",
    "ExperimentRegistrySnapshot",
    "ExperimentStatus",
    "FoldSelectionResult",
    "IsolationProofError",
    "M4EngineeringReport",
    "M4GateError",
    "NestedWalkForwardFold",
    "NestedWalkForwardResult",
    "NestedWalkForwardSchedule",
    "NoEligibleCandidateError",
    "PreFreezeIsolationProof",
    "TemporalStrategyContract",
    "WalkForwardDesignError",
    "build_nested_walk_forward_schedule",
    "build_prefreeze_isolation_proof",
    "evaluate_m4_engineering_gate",
    "evaluate_nested_walk_forward",
]
