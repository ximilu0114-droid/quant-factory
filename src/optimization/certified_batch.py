"""Construct an unsigned fixed M6 catalogue for the existing research batch verifier.

This adapter does not consume optimization results, call candidate factories,
read market data, sign requests, or grant execution/research authority.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import timedelta

from src.data_access import DateWindow
from src.optimization.m6 import UnifiedStrategyCandidate, build_artifact_candidates
from src.optimization.orchestrator import OptimizationCandidate
from src.research_protocol import execution
from src.research_protocol.batch_execution_contract import (
    BatchExecutionItem,
    ResearchBatchExecutionRequest,
)
from src.research_protocol.execution_contract import (
    ResearchExecutionRequest,
    _identifier,
    execution_contract_hash,
    research_execution_request_from_dict,
)
from src.research_protocol.runtime import RunBlockedError
from src.research_protocol.types import ResearchProtocol
from src.research_protocol.validation import assert_research_ready
from src.strategy_factory.artifact import StrategyArtifact, strategy_artifact_from_dict


def _fail(message: str) -> None:
    raise RunBlockedError("M6 certified batch construction: " + message)


@dataclass(frozen=True, slots=True)
class M6BatchWindow:
    """One explicit train/validation pair; None explicitly means no warmup."""

    window_id: str
    train_score_window: DateWindow
    train_warmup_window: DateWindow | None
    validation_score_window: DateWindow
    validation_warmup_window: DateWindow | None

    def __post_init__(self) -> None:
        _identifier(self.window_id, "window_id")
        for stage in ("train", "validation"):
            score = getattr(self, stage + "_score_window")
            warmup = getattr(self, stage + "_warmup_window")
            if type(score) is not DateWindow or (
                warmup is not None and type(warmup) is not DateWindow
            ):
                _fail("typed score windows and explicit warmup windows required")
            if warmup is not None and warmup.end >= score.start:
                _fail("warmup must precede score without overlap")
        if self.train_score_window.end >= self.validation_score_window.start:
            _fail("training must precede validation without overlap")


def m6_batch_window_from_dict(value: Mapping[str, object]) -> M6BatchWindow:
    """Parse the exact JSON window shape without filling omitted warmup fields."""
    if not isinstance(value, Mapping) or set(value) != {
        field.name for field in fields(M6BatchWindow)
    }:
        _fail("window has missing or unsupported fields")
    converted = {"window_id": value["window_id"]}
    for name in (field.name for field in fields(M6BatchWindow) if field.name != "window_id"):
        raw = value[name]
        if raw is None and name.endswith("warmup_window"):
            converted[name] = None
        elif isinstance(raw, Mapping) and set(raw) == {"start", "end"}:
            window = DateWindow(**raw)
            if window.to_dict() != dict(raw):
                _fail("window dates require canonical ISO strings")
            converted[name] = window
        else:
            _fail("each score/warmup window requires exact start/end or explicit warmup null")
    return M6BatchWindow(**converted)


def _canonical_candidates(candidates, parameter_sets):
    if type(candidates) is not tuple or not candidates or not isinstance(parameter_sets, Mapping):
        _fail("nonempty fixed candidate tuple and explicit parameter_sets mapping required")
    if all(type(item) is StrategyArtifact for item in candidates):
        artifacts = tuple(strategy_artifact_from_dict(item.to_dict()) for item in candidates)
        return build_artifact_candidates(artifacts, parameter_sets=parameter_sets)
    if not all(type(item) is UnifiedStrategyCandidate for item in candidates):
        _fail("catalogue must contain only StrategyArtifact or only UnifiedStrategyCandidate")
    if parameter_sets:
        _fail("UnifiedStrategyCandidate parameters are already bound; overrides are forbidden")
    rebuilt = []
    for item in candidates:
        if type(item.candidate) is not OptimizationCandidate:
            _fail("typed canonical OptimizationCandidate required")
        public = item.candidate.to_dict()
        payload = public["payload"]
        if "artifact" not in payload:
            _fail("candidate must contain its complete frozen strategy artifact")
        artifact = strategy_artifact_from_dict(payload["artifact"])
        parameters = public["payload"].get("parameters", {})
        definitions = build_artifact_candidates(
            (artifact,),
            parameter_sets={artifact.artifact_hash: (parameters,)} if parameters else {},
        )
        if len(definitions) != 1 or definitions[0].candidate.to_dict() != public:
            _fail("candidate identity differs from the canonical artifact/parameter catalogue")
        rebuilt.append(definitions[0])
    return tuple(rebuilt)


def build_m6_research_batch_request(
    *,
    batch_id: str,
    candidates: tuple[StrategyArtifact, ...] | tuple[UnifiedStrategyCandidate, ...],
    parameter_sets: Mapping[str, Sequence[Mapping[str, object]]],
    execution_template: ResearchExecutionRequest,
    windows: tuple[M6BatchWindow, ...],
    protocol: ResearchProtocol,
    total_execution_budget: int,
    evaluation_policy: Mapping[str, object],
) -> ResearchBatchExecutionRequest:
    """Expand the identical fixed catalogue across explicitly declared DEV windows.

    The complete template anchors the first candidate's train execution. Every
    item preserves its family, owner, campaign, data, risk, costs and runtime
    settings. Attempts increment from its explicit starting attempt; nonces are
    deterministic hashes of its nonce plus the exact candidate/window/stage.
    The existing batch validator enforces the exact execution budget and paired
    catalogue. The engine hash is measured locally, never supplied by a caller.
    """
    if type(execution_template) is not ResearchExecutionRequest:
        _fail("complete typed execution_template required")
    template = research_execution_request_from_dict(execution_template.to_dict())
    if type(protocol) is not ResearchProtocol:
        _fail("sealed ResearchProtocol required to exclude Locked dates")
    assert_research_ready(protocol)
    if template.protocol_hash != protocol.content_hash:
        _fail("template protocol hash differs from the sealed window authority")
    if (
        type(windows) is not tuple
        or not windows
        or any(type(item) is not M6BatchWindow for item in windows)
    ):
        _fail("complete nonempty explicit window tuple required")
    if len({item.window_id for item in windows}) != len(windows):
        _fail("window identifiers must be unique")
    boundary = protocol.locked_oos_window
    train_scope = DateWindow(boundary.train_start, boundary.train_end)
    validation_scope = DateWindow(train_scope.end + timedelta(days=1), boundary.valid_end)
    dev_scope = DateWindow(boundary.train_start, boundary.valid_end)
    for window in windows:
        for stage, allowed in (("train", train_scope), ("validation", validation_scope)):
            score = getattr(window, stage + "_score_window")
            warmup = getattr(window, stage + "_warmup_window")
            if not allowed.contains(score) or (
                warmup is not None and not dev_scope.contains(warmup)
            ):
                _fail(
                    "window crosses its sealed train/validation or DEV boundary; Locked forbidden"
                )
    catalogue = _canonical_candidates(candidates, parameter_sets)
    if (
        type(total_execution_budget) is not int
        or total_execution_budget != len(catalogue) * len(windows) * 2
    ):
        _fail("explicit budget must equal the complete candidate/window catalogue")
    first = catalogue[0].candidate
    first_window = windows[0]
    if (
        template.artifact_hash != first.payload["artifact_hash"]
        or dict(template.parameters) != dict(first.parameters)
        or dict(template.score_window) != first_window.train_score_window.to_dict()
        or (dict(template.warmup_window) if template.warmup_window is not None else None)
        != (
            first_window.train_warmup_window.to_dict() if first_window.train_warmup_window else None
        )
    ):
        _fail("template artifact, parameters and windows must anchor the first training item")
    items = []
    for candidate in catalogue:
        definition = candidate.candidate
        for window in windows:
            for stage in ("train", "validation"):
                score = getattr(window, stage + "_score_window")
                warmup = getattr(window, stage + "_warmup_window")
                nonce = execution_contract_hash(
                    {
                        "batch_id": batch_id,
                        "template_nonce": template.nonce,
                        "candidate_id": definition.candidate_id,
                        "window_id": window.window_id,
                        "stage": stage,
                    }
                )
                request = replace(
                    template,
                    attempt_number=template.attempt_number + len(items),
                    artifact_hash=definition.payload["artifact_hash"],
                    parameters=definition.parameters,
                    score_window=score.to_dict(),
                    warmup_window=warmup.to_dict() if warmup is not None else None,
                    account_replay_window=(
                        {
                            "start": template.account_replay_window["start"],
                            "end": score.end.isoformat(),
                        }
                        if template.account_replay_window is not None
                        else None
                    ),
                    nonce=nonce,
                )
                items.append(
                    BatchExecutionItem(
                        definition.candidate_id,
                        window.window_id,
                        stage,
                        definition.payload["artifact"],
                        request,
                    )
                )
    return ResearchBatchExecutionRequest(
        batch_id=batch_id,
        items=tuple(items),
        total_execution_budget=total_execution_budget,
        evaluation_policy=evaluation_policy,
        execution_engine_identity_hash=execution_contract_hash(
            execution.execution_engine_identity()
        ),
    )
