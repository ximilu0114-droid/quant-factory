"""One owner signature for a finite, comparable DEV execution catalogue.

The catalogue is an execution authorization, not a strategy-quality certificate.
It permits no adaptive additions, policy changes, hidden retries, or Locked reads.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from src.data_access import DateWindow
from src.productization.lifecycle import ApprovalRole, LifecycleError, LifecycleTrustPolicy
from src.strategy_factory.artifact import strategy_artifact_from_dict, validate_strategy_parameters

from . import execution_contract as single
from .runtime import RunBlockedError

SCHEMA = "quantfactory.research-batch-execution-request.v1"
CONTINUOUS_SCHEMA = "quantfactory.research-batch-execution-request.v2"
STRESS_SCHEMA = "quantfactory.research-batch-execution-request.v3"
SIGNED_SCHEMA = "quantfactory.signed-research-batch-execution-request.v1"
_SECRET = secrets.token_bytes(32)
_EVALUATION_CONSTANTS = {
    "schema_version": "quantfactory.batch-evaluation-policy.v1",
    "return_measure": "ARITHMETIC_MEAN_VALIDATION_TOTAL_RETURN_AFTER_COSTS",
    "win_rate_measure": "POSITIVE_VALIDATION_NAV_CHANGES_OVER_ALL_VALIDATION_NAV_CHANGES",
    "drawdown_measure": "MAX_WITHIN_VALIDATION_WINDOW_DRAWDOWN",
    "tie_break": "RETURN_DESC_WIN_RATE_DESC_DRAWDOWN_ASC_CANDIDATE_ID_ASC",
    "failure_policy": "STOP_BATCH_KEEP_CLAIMS",
    "portfolio_initialization": "FLAT_PER_WINDOW",
    "validation_activity": "AT_LEAST_ONE_FILL_REQUIRED",
    "promotion": "M7_REQUIRED",
}
_VARIABLE_REQUEST_FIELDS = frozenset(
    {
        "family_id",
        "attempt_number",
        "artifact_hash",
        "parameters",
        "warmup_window",
        "score_window",
        "nonce",
        "account_replay_window",
    }
)


def _fail(message):
    raise RunBlockedError("research batch execution: " + message)


@dataclass(frozen=True, slots=True)
class BatchExecutionItem:
    candidate_id: str
    window_id: str
    stage: str
    artifact: Mapping
    execution: single.ResearchExecutionRequest

    def __post_init__(self):
        single._identifier(self.candidate_id, "candidate_id")
        single._identifier(self.window_id, "window_id")
        if self.stage not in {"train", "validation", "stress"}:
            _fail("only train, validation and signed stress stages are permitted")
        if type(self.execution) is not single.ResearchExecutionRequest:
            _fail("each item requires a complete execution request")
        artifact = strategy_artifact_from_dict(single._plain(self.artifact))
        if artifact.artifact_hash != self.execution.artifact_hash:
            _fail("catalogue artifact differs from execution artifact_hash")
        validate_strategy_parameters(artifact, self.execution.parameters)
        object.__setattr__(self, "artifact", single._freeze(artifact.to_dict()))

    def to_dict(self):
        return {
            "candidate_id": self.candidate_id,
            "window_id": self.window_id,
            "stage": self.stage,
            "artifact": single._plain(self.artifact),
            "execution": self.execution.to_dict(),
        }

    @property
    def item_hash(self):
        return single.execution_contract_hash(self.to_dict())


def batch_execution_item_from_dict(value):
    single._exact(value, {field.name for field in fields(BatchExecutionItem)}, "batch item")
    return BatchExecutionItem(
        **{name: value[name] for name in ("candidate_id", "window_id", "stage", "artifact")},
        execution=single.research_execution_request_from_dict(value["execution"]),
    )


@dataclass(frozen=True, slots=True)
class ResearchBatchExecutionRequest:
    batch_id: str
    items: tuple[BatchExecutionItem, ...]
    total_execution_budget: int
    evaluation_policy: Mapping
    execution_engine_identity_hash: str
    stress_plan: Mapping | None = None

    def __post_init__(self):
        single._identifier(self.batch_id, "batch_id")
        single._sha(self.execution_engine_identity_hash, "execution_engine_identity_hash")
        if (
            type(self.items) is not tuple
            or not self.items
            or any(type(item) is not BatchExecutionItem for item in self.items)
            or type(self.total_execution_budget) is not int
            or self.total_execution_budget != len(self.items)
        ):
            _fail("explicit budget must equal the complete nonempty execution catalogue")
        single._exact(
            self.evaluation_policy,
            {*_EVALUATION_CONSTANTS, "max_drawdown_cap", "minimum_validation_nav_changes"},
            "batch evaluation policy",
        )
        if any(
            self.evaluation_policy[name] != value
            for name, value in _EVALUATION_CONSTANTS.items()
            if name != "portfolio_initialization"
        ):
            _fail("unsupported evaluation policy; no implicit metric or selection defaults")
        continuous = (
            self.evaluation_policy["portfolio_initialization"]
            == "CONTINUOUS_REPLAY_PREFIX_VERIFIED"
        )
        if (
            not continuous
            and self.evaluation_policy["portfolio_initialization"] != "FLAT_PER_WINDOW"
        ):
            _fail("unsupported portfolio initialization")
        anchors = set()
        cap = self.evaluation_policy["max_drawdown_cap"]
        single._number(cap, "max_drawdown_cap")
        count = self.evaluation_policy["minimum_validation_nav_changes"]
        if cap > 1 or type(count) is not int or count < 1:
            _fail("drawdown cap must be within [0,1] and minimum validation count positive")
        object.__setattr__(
            self, "evaluation_policy", single._freeze(single._plain(self.evaluation_policy))
        )
        if self.stress_plan is not None:
            from .stress_batch import validate_stress_catalogue

            object.__setattr__(self, "stress_plan", single._freeze(single._plain(self.stress_plan)))
            validate_stress_catalogue(self)
            if any(
                continuous != (item.execution.account_replay_window is not None)
                for item in self.items
            ):
                _fail("stress account initialization differs from source semantics")
            return
        if any(item.stage == "stress" for item in self.items):
            _fail("stress execution requires the complete signed stress plan")
        baseline = self.items[0].execution.to_dict()
        common = {
            key: value for key, value in baseline.items() if key not in _VARIABLE_REQUEST_FIELDS
        }
        candidates, windows, keys, attempts, nonces = {}, {}, set(), set(), set()
        pairs = {}
        for item in self.items:
            request = item.execution
            if continuous != (request.account_replay_window is not None):
                _fail("portfolio initialization must match every signed account replay contract")
            if continuous:
                anchors.add(
                    (
                        request.account_replay_window["start"],
                        single.execution_contract_hash(request.warmup_window),
                    )
                )
            if request.purpose != "backtest":
                _fail("batch items use the closed backtest kernel only")
            if {
                key: value
                for key, value in request.to_dict().items()
                if key not in _VARIABLE_REQUEST_FIELDS
            } != common:
                _fail("all items must share data, campaign, owner and execution settings")
            identity = (
                request.artifact_hash,
                single.execution_contract_hash(request.parameters),
                request.family_id,
            )
            if candidates.setdefault(item.candidate_id, identity) != identity:
                _fail("a candidate cannot change artifact, parameters or family between windows")
            key = (item.candidate_id, item.window_id, item.stage)
            attempt = (request.family_id, request.attempt_number)
            if key in keys or attempt in attempts or request.nonce in nonces:
                _fail("duplicate catalogue item, attempt or nonce")
            keys.add(key)
            attempts.add(attempt)
            nonces.add(request.nonce)
            window = (single._plain(request.warmup_window), single._plain(request.score_window))
            if windows.setdefault((item.window_id, item.stage), window) != window:
                _fail("all candidates must use identical warmup and score windows")
            pair = pairs.setdefault((item.candidate_id, item.window_id), {})
            if item.stage == "validation" and "train" not in pair:
                _fail("the declared training execution must precede its validation execution")
            pair[item.stage] = DateWindow(**request.score_window)
        expected = {(window_id, stage) for window_id, stage in windows}
        for candidate in candidates:
            if {
                (window_id, stage) for name, window_id, stage in keys if name == candidate
            } != expected:
                _fail("every candidate must have the complete identical window catalogue")
        for pair in pairs.values():
            if (
                set(pair) != {"train", "validation"}
                or pair["train"].end >= pair["validation"].start
            ):
                _fail("every window requires nonoverlapping train and subsequent validation")
        validation_windows = sorted(
            (
                DateWindow(**window[1])
                for (_window_id, stage), window in windows.items()
                if stage == "validation"
            ),
            key=lambda window: window.start,
        )
        if any(previous.end >= current.start for previous, current in pairwise(validation_windows)):
            _fail("validation windows cannot overlap or count an observed day more than once")
        # Repeated aliases of identical artifacts/parameters would distort both
        # selection and claimed search diversity; each identity has one name.
        strategies = [
            (artifact, parameters) for artifact, parameters, _family in candidates.values()
        ]
        if len(set(strategies)) != len(strategies):
            _fail("duplicate candidate aliases for an identical artifact/parameter combination")
        if continuous and len(anchors) != 1:
            _fail("continuous catalogue must share one account anchor and data warmup")

    @property
    def request_hash(self):
        return single.execution_contract_hash(self.to_dict())

    def to_dict(self):
        return {
            "schema_version": (
                STRESS_SCHEMA
                if self.stress_plan is not None
                else (
                    CONTINUOUS_SCHEMA
                    if self.items[0].execution.account_replay_window is not None
                    else SCHEMA
                )
            ),
            "batch_id": self.batch_id,
            "items": [item.to_dict() for item in self.items],
            "total_execution_budget": self.total_execution_budget,
            "evaluation_policy": single._plain(self.evaluation_policy),
            "execution_engine_identity_hash": self.execution_engine_identity_hash,
            **(
                {"stress_plan": single._plain(self.stress_plan)}
                if self.stress_plan is not None
                else {}
            ),
        }


def research_batch_execution_request_from_dict(value):
    names = {field.name for field in fields(ResearchBatchExecutionRequest)}
    if value.get("schema_version") != STRESS_SCHEMA:
        names.remove("stress_plan")
    single._exact(
        value,
        {"schema_version", *names},
        "batch request",
    )
    if value["schema_version"] not in {SCHEMA, CONTINUOUS_SCHEMA, STRESS_SCHEMA} or not isinstance(
        value["items"], (list, tuple)
    ):
        _fail("unsupported batch request schema or catalogue")
    result = ResearchBatchExecutionRequest(
        batch_id=value["batch_id"],
        items=tuple(batch_execution_item_from_dict(item) for item in value["items"]),
        total_execution_budget=value["total_execution_budget"],
        evaluation_policy=value["evaluation_policy"],
        execution_engine_identity_hash=value["execution_engine_identity_hash"],
        stress_plan=value.get("stress_plan"),
    )
    if result.to_dict()["schema_version"] != value["schema_version"]:
        _fail("batch schema does not match its explicit account semantics")
    return result


@dataclass(frozen=True, slots=True)
class SignedResearchBatchExecutionRequest:
    request: ResearchBatchExecutionRequest
    key_id: str
    signature: bytes

    def __post_init__(self):
        if type(self.request) is not ResearchBatchExecutionRequest:
            _fail("typed batch execution request required")
        single._identifier(self.key_id, "key_id")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            _fail("Ed25519 signature required")

    def to_dict(self):
        return {
            "schema_version": SIGNED_SCHEMA,
            "request": self.request.to_dict(),
            "request_hash": self.request.request_hash,
            "key_id": self.key_id,
            "algorithm": "Ed25519",
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }


def sign_research_batch_execution_request(request, *, key_id, private_key):
    """Sign one exact finite catalogue using an existing owner key."""
    if type(request) is not ResearchBatchExecutionRequest or not isinstance(
        private_key, Ed25519PrivateKey
    ):
        _fail("explicit typed request and existing Ed25519 private key required")
    return SignedResearchBatchExecutionRequest(
        request, key_id, private_key.sign(single._canonical(request.to_dict()))
    )


def signed_research_batch_execution_request_from_dict(value):
    single._exact(
        value,
        {"schema_version", "request", "request_hash", "key_id", "algorithm", "signature"},
        "signed batch",
    )
    if value["schema_version"] != SIGNED_SCHEMA or value["algorithm"] != "Ed25519":
        _fail("unsupported signed batch schema or algorithm")
    request = research_batch_execution_request_from_dict(value["request"])
    if value["request_hash"] != request.request_hash:
        _fail("batch request hash mismatch")
    try:
        signature = base64.b64decode(value["signature"], validate=True)
    except (ValueError, TypeError) as exc:
        raise RunBlockedError("batch signature must be base64") from exc
    return SignedResearchBatchExecutionRequest(request, value["key_id"], signature)


def signed_research_batch_execution_request_from_json(payload):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                _fail("duplicate batch JSON key")
            result[key] = value
        return result

    def invalid(_value):
        _fail("nonfinite batch JSON number")

    try:
        value = json.loads(payload, object_pairs_hook=unique, parse_constant=invalid)
        single._canonical(value)
    except (TypeError, ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise RunBlockedError("invalid signed batch JSON") from exc
    return signed_research_batch_execution_request_from_dict(value)


@dataclass(frozen=True, slots=True, init=False)
class VerifiedResearchBatchExecutionContract:
    request: ResearchBatchExecutionRequest
    contract_hash: str
    evidence_class: str
    production_eligible: bool
    _body: Mapping
    _signature: str

    def __init__(self, *args, **kwargs):
        raise TypeError("batch contracts can only be issued by verification")

    def to_dict(self):
        assert_verified_research_batch_execution_contract(self)
        return {**single._plain(self._body), "contract_hash": self.contract_hash}


def _issue(cls, *, request, body, **attributes):
    result = object.__new__(cls)
    digest = single.execution_contract_hash(body)
    for name, value in {
        "request": request,
        "contract_hash": digest,
        "_body": single._freeze(body),
        "_signature": hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest(),
        **attributes,
    }.items():
        object.__setattr__(result, name, value)
    return result


def assert_verified_research_batch_execution_contract(contract):
    if type(contract) is not VerifiedResearchBatchExecutionContract:
        _fail("verified batch contract required")
    try:
        digest = single.execution_contract_hash(contract._body)
        valid = (
            contract.contract_hash == digest
            and hmac.compare_digest(
                contract._signature, hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest()
            )
            and contract.request.to_dict()
            == single._plain(contract._body["signed_request"]["request"])
            and contract.evidence_class == contract._body["evidence_class"]
            and contract.production_eligible == (contract.evidence_class == "PRODUCTION")
        )
    except (AttributeError, TypeError, ValueError, KeyError):
        valid = False
    if not valid:
        _fail("batch contract is forged, tampered or from another process")


def verify_signed_research_batch_execution_request(
    signed,
    *,
    approval_trust_policy,
    certificate,
    protocol,
    expected_data_approval_request_hash,
    expected_campaign_identity,
    expected_ledger_head_hash,
    expected_campaign_history_hash,
):
    """Verify the single owner signature and every item's immutable scope."""
    if type(signed) is not SignedResearchBatchExecutionRequest or not isinstance(
        approval_trust_policy, LifecycleTrustPolicy
    ):
        _fail("owner-signed batch and independent trust policy required")
    request = research_batch_execution_request_from_dict(signed.request.to_dict())
    first = request.items[0].execution
    if first.approval_trust_policy_hash != approval_trust_policy.policy_hash:
        _fail("owner trust policy mismatch")
    try:
        key = approval_trust_policy.public_key(signed.key_id, role=ApprovalRole.RESEARCH_OWNER)
        Ed25519PublicKey.from_public_bytes(key).verify(
            signed.signature, single._canonical(request.to_dict())
        )
    except (InvalidSignature, LifecycleError, ValueError) as exc:
        raise RunBlockedError("batch owner signature verification failed") from exc
    if datetime.fromisoformat(first.expires_at) <= datetime.now(UTC):
        _fail("owner batch approval expired")
    single.assert_verified_research_data_certification(certificate)
    for name in (
        "certificate_hash",
        "protocol_hash",
        "snapshot_id",
        "manifest_hash",
        "corporate_action_contract_hash",
        "corporate_action_schedule_hash",
    ):
        if getattr(first, name) != getattr(certificate, name):
            _fail(name + " differs from authenticated data certificate")
    if (
        first.data_approval_request_hash != expected_data_approval_request_hash
        or dict(first.campaign_identity) != dict(expected_campaign_identity)
        or first.expected_ledger_head_hash != expected_ledger_head_hash
        or first.expected_campaign_history_hash != expected_campaign_history_hash
    ):
        _fail("data approval or current campaign head/history identity mismatch")
    single._verify_protocol(first, protocol, certificate)
    cutoffs = certificate.to_dict()["scope"]["session_cutoffs"]
    if first.decision_cutoffs_hash != single.execution_contract_hash(cutoffs):
        _fail("decision cutoffs differ from source evidence")
    train = DateWindow(protocol.locked_oos_window.train_start, protocol.locked_oos_window.train_end)
    validation = DateWindow(train.end + timedelta(days=1), protocol.locked_oos_window.valid_end)
    for item in request.items:
        execution = item.execution
        score = DateWindow(**execution.score_window)
        if not (train if item.stage == "train" else validation).contains(score):
            _fail("stage window crosses its sealed train/validation boundary")
        for window in (
            execution.score_window,
            execution.warmup_window,
            execution.account_replay_window,
        ):
            if window is not None and (
                not certificate.window.contains(DateWindow(**window))
                or window["start"] not in cutoffs
                or window["end"] not in cutoffs
            ):
                _fail("execution window outside exact certified sessions")
        if execution.warmup_window is not None and any(
            execution.warmup_window["end"]
            < day
            < (execution.account_replay_window or execution.score_window)["start"]
            for day in cutoffs
        ):
            _fail("warmup and score omit intervening certified sessions")
    return _issue(
        VerifiedResearchBatchExecutionContract,
        request=request,
        body={
            "schema_version": "quantfactory.verified-research-batch-execution.v1",
            "signed_request": signed.to_dict(),
            "evidence_class": certificate.evidence_class,
            "research_ready": False,
            "executable": False,
        },
        evidence_class=certificate.evidence_class,
        production_eligible=certificate.evidence_class == "PRODUCTION",
    )


@dataclass(frozen=True, slots=True, init=False)
class VerifiedBatchItemExecutionContract:
    request: single.ResearchExecutionRequest
    contract_hash: str
    evidence_class: str
    production_eligible: bool
    _body: Mapping
    _signature: str

    def __init__(self, *args, **kwargs):
        raise TypeError("batch item contracts can only be derived by the closed controller")

    def to_dict(self):
        assert_verified_batch_item_execution_contract(self)
        return {**single._plain(self._body), "contract_hash": self.contract_hash}


def _derive_batch_item_contract(batch, index, *, ledger_head_hash, campaign_history_hash):
    assert_verified_research_batch_execution_contract(batch)
    if type(index) is not int or not 0 <= index < len(batch.request.items):
        _fail("catalogue index outside signed budget")
    item = batch.request.items[index]
    request = replace(
        item.execution,
        expected_ledger_head_hash=ledger_head_hash,
        expected_campaign_history_hash=campaign_history_hash,
    )
    return _issue(
        VerifiedBatchItemExecutionContract,
        request=request,
        body={
            "schema_version": "quantfactory.verified-batch-item-execution.v1",
            "batch_contract_hash": batch.contract_hash,
            "catalogue_index": index,
            "item_hash": item.item_hash,
            "execution_request": request.to_dict(),
            "evidence_class": batch.evidence_class,
            "research_ready": False,
            **(
                {"stress_scenario": item.window_id} if batch.request.stress_plan is not None else {}
            ),
        },
        evidence_class=batch.evidence_class,
        production_eligible=batch.production_eligible,
    )


def assert_verified_batch_item_execution_contract(contract):
    if type(contract) is not VerifiedBatchItemExecutionContract:
        _fail("verified batch item execution contract required")
    try:
        digest = single.execution_contract_hash(contract._body)
        valid = (
            contract.contract_hash == digest
            and hmac.compare_digest(
                contract._signature, hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest()
            )
            and contract.request.to_dict() == single._plain(contract._body["execution_request"])
            and contract.evidence_class == contract._body["evidence_class"]
            and contract.production_eligible == (contract.evidence_class == "PRODUCTION")
        )
    except (AttributeError, TypeError, ValueError, KeyError):
        valid = False
    if not valid:
        _fail("batch item contract is forged or tampered")
