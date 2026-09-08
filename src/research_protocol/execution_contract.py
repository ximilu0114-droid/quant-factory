"""Owner-signed execution contracts; verification alone never grants execution authority."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import re
import secrets
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from decimal import Decimal
from types import MappingProxyType

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from src.backtest.a_share_rules import DEFAULT_PRICE_TICK
from src.backtest.costs import CostConfig
from src.data_access.types import DateWindow
from src.productization.lifecycle import ApprovalRole, LifecycleError, LifecycleTrustPolicy
from src.research_certification import (
    VerifiedResearchDataCertification,
    assert_verified_research_data_certification,
)

from .runtime import RunBlockedError
from .types import ResearchProtocol
from .validation import assert_research_ready

REQUEST_SCHEMA = "quantfactory.research-execution-request.v1"
CONTINUOUS_REQUEST_SCHEMA = "quantfactory.research-execution-request.v2"
SIGNED_REQUEST_SCHEMA = "quantfactory.signed-research-execution-request.v1"
VERIFIED_SCHEMA = "quantfactory.verified-research-execution-contract.v1"
RISK_POLICY_FIELDS = frozenset(
    {
        "gross_exposure_cap",
        "single_name_weight_cap",
        "daily_turnover_cap",
        "annual_turnover_cap",
        "min_avg_daily_amount",
        "max_participation_rate",
    }
)
RUNTIME_POLICY_FIELDS = frozenset(
    {
        "schema_version",
        "wall_seconds",
        "cpu_seconds",
        "memory_bytes",
        "output_bytes",
        "file_bytes",
        "open_files",
        "hash_seed",
    }
)
CAMPAIGN_IDENTITY_FIELDS = frozenset(
    {
        "campaign_id",
        "campaign_hash",
        "revision_hash",
        "authority_hash",
        "analysis_policy_hash",
    }
)
_SECRET = secrets.token_bytes(32)


def _fail(reason: str) -> None:
    raise RunBlockedError(f"research execution contract: {reason}")


def _plain(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            _fail("JSON object keys must be strings")
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    _fail("only finite JSON values are accepted")


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _canonical(value) -> bytes:
    try:
        return json.dumps(
            _plain(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise RunBlockedError("research execution contract requires finite canonical JSON") from exc


def execution_contract_hash(value) -> str:
    """Hash the exact public canonical JSON used by execution contracts."""
    return hashlib.sha256(_canonical(value)).hexdigest()


def _exact(value, names, label):
    if not isinstance(value, Mapping) or set(value) != set(names):
        _fail(f"{label}: unsupported or missing fields")


def _sha(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _fail(f"{label}: SHA-256 required")


def _identifier(value, label):
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value) is None
    ):
        _fail(f"{label}: canonical identifier required")


def _number(value, label, *, positive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        _fail(
            f"{label}: explicit finite {'positive' if positive else 'nonnegative'} number required"
        )


def _window(value, label):
    _exact(value, {"start", "end"}, label)
    try:
        result = DateWindow(**dict(value))
        if result.to_dict() != dict(value):
            _fail(f"{label}: canonical ISO dates required")
        return result
    except (TypeError, ValueError) as exc:
        raise RunBlockedError(f"research execution contract {label}: invalid dates") from exc


def _validated_costs(value):
    _exact(value, {field.name for field in fields(CostConfig)}, "cost_config")
    integer_fields = {"trade_unit", "volume_lookback_sessions"}
    string_fields = {
        "commission_side",
        "stamp_tax_side",
        "transfer_fee_side",
        "volume_reference",
        "stamp_tax_mode",
        "transfer_fee_mode",
    }
    for name, item in value.items():
        if name in integer_fields:
            if type(item) is not int or item <= 0:
                _fail(f"cost_config.{name}: explicit positive integer required")
        elif name == "enforce_board_lot_rules":
            if type(item) is not bool:
                _fail("enforce_board_lot_rules: explicit bool required")
        elif name in string_fields:
            if not isinstance(item, str) or item != item.lower():
                _fail(f"cost_config.{name}: canonical policy required")
        else:
            _number(item, f"cost_config.{name}")
    try:
        return asdict(CostConfig(**dict(value)))
    except (TypeError, ValueError) as exc:
        raise RunBlockedError("research execution contract cost_config is invalid") from exc


@dataclass(frozen=True, slots=True)
class ResearchExecutionRequest:
    """All result-affecting settings are explicit owner inputs, with no numeric defaults."""

    run_id: str
    actor: str
    purpose: str
    family_id: str
    attempt_number: int
    data_approval_request_hash: str
    certificate_hash: str
    protocol_hash: str
    snapshot_id: str
    manifest_hash: str
    campaign_identity: Mapping
    expected_ledger_head_hash: str
    expected_campaign_history_hash: str
    artifact_hash: str
    parameters: Mapping
    cost_config: Mapping
    risk_policy: Mapping
    risk_measurement_contract: Mapping
    init_cash: float
    signal_price: str
    warmup_window: Mapping | None
    score_window: Mapping
    max_stale_mark_sessions: int
    runtime_policy: Mapping
    state_contract: str
    decision_cutoffs_hash: str
    corporate_action_contract_hash: str
    corporate_action_schedule_hash: str
    approval_trust_policy_hash: str
    nonce: str
    expires_at: str
    account_replay_window: Mapping | None = None

    def __post_init__(self):
        for name in ("run_id", "actor", "snapshot_id", "nonce"):
            _identifier(getattr(self, name), name)
        for name in (
            "data_approval_request_hash",
            "certificate_hash",
            "protocol_hash",
            "manifest_hash",
            "expected_ledger_head_hash",
            "expected_campaign_history_hash",
            "artifact_hash",
            "decision_cutoffs_hash",
            "corporate_action_contract_hash",
            "corporate_action_schedule_hash",
            "approval_trust_policy_hash",
            "family_id",
        ):
            _sha(getattr(self, name), name)
        if self.purpose not in ("backtest", "optimize", "anti_overfit"):
            _fail("unsupported execution purpose")
        if type(self.attempt_number) is not int or self.attempt_number < 0:
            _fail("attempt_number must be an explicit nonnegative integer")
        _exact(self.campaign_identity, CAMPAIGN_IDENTITY_FIELDS, "campaign_identity")
        _identifier(self.campaign_identity["campaign_id"], "campaign_id")
        for name in CAMPAIGN_IDENTITY_FIELDS - {"campaign_id"}:
            _sha(self.campaign_identity[name], name)
        if not isinstance(self.parameters, Mapping):
            _fail("parameters must explicitly be a JSON object")
        _canonical(self.parameters)
        costs = _validated_costs(self.cost_config)
        _exact(self.risk_policy, RISK_POLICY_FIELDS, "risk_policy")
        for name, value in self.risk_policy.items():
            _number(value, f"risk_policy.{name}")
            if (
                name in {"gross_exposure_cap", "single_name_weight_cap", "max_participation_rate"}
                and value > 1
            ):
                _fail(f"risk_policy.{name}: must be within [0,1]")
        from src.backtest.research_risk import risk_measurement_contract_from_dict

        try:
            measurement = risk_measurement_contract_from_dict(self.risk_measurement_contract)
        except ValueError as exc:
            raise RunBlockedError(
                "research execution requires an explicit supported risk measurement contract"
            ) from exc
        object.__setattr__(self, "risk_measurement_contract", _freeze(measurement.to_dict()))
        _number(self.init_cash, "init_cash", positive=True)
        if self.signal_price not in ("raw", "adjusted"):
            _fail("signal_price must be raw or adjusted")
        score = _window(self.score_window, "score_window")
        replay = score
        if self.account_replay_window is not None:
            replay = _window(self.account_replay_window, "account_replay_window")
            if not replay.contains(score) or replay.end != score.end:
                _fail("account replay must contain the complete score suffix")
        if self.warmup_window is not None:
            warmup = _window(self.warmup_window, "warmup_window")
            if warmup.end >= replay.start:
                _fail("warmup_window must precede account replay without overlap")
        if type(self.max_stale_mark_sessions) is not int or self.max_stale_mark_sessions < 0:
            _fail("max_stale_mark_sessions must be an explicit nonnegative integer")
        _exact(self.runtime_policy, RUNTIME_POLICY_FIELDS, "runtime_policy")
        if self.runtime_policy["schema_version"] != "quantfactory.strict-runtime-policy.v1":
            _fail("unsupported strict runtime policy schema")
        _number(self.runtime_policy["wall_seconds"], "runtime_policy.wall_seconds", positive=True)
        for name in RUNTIME_POLICY_FIELDS - {"schema_version", "wall_seconds", "hash_seed"}:
            if type(self.runtime_policy[name]) is not int or self.runtime_policy[name] <= 0:
                _fail(f"runtime_policy.{name}: explicit positive integer required")
        seed = self.runtime_policy["hash_seed"]
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            _fail("runtime_policy.hash_seed: explicit uint32 integer required")
        if self.state_contract != "STATELESS_VERIFIED":
            _fail("only STATELESS_VERIFIED is supported; no state is reset or silently migrated")
        try:
            expiry = datetime.fromisoformat(self.expires_at)
            if expiry.tzinfo is None or expiry.utcoffset() is None:
                _fail("expires_at must include timezone")
        except (TypeError, ValueError) as exc:
            raise RunBlockedError("research execution contract expires_at is invalid") from exc
        object.__setattr__(self, "cost_config", _freeze(costs))
        for name in (
            "campaign_identity",
            "parameters",
            "risk_policy",
            "runtime_policy",
            "score_window",
            "warmup_window",
            "account_replay_window",
        ):
            object.__setattr__(self, name, _freeze(_plain(getattr(self, name))))

    def to_dict(self) -> dict:
        return {
            "schema_version": (
                CONTINUOUS_REQUEST_SCHEMA
                if self.account_replay_window is not None
                else REQUEST_SCHEMA
            ),
            **{
                field.name: _plain(getattr(self, field.name))
                for field in fields(self)
                if field.name != "account_replay_window" or self.account_replay_window is not None
            },
        }

    @property
    def request_hash(self) -> str:
        return execution_contract_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class SignedResearchExecutionRequest:
    request: ResearchExecutionRequest
    key_id: str
    signature: bytes

    def __post_init__(self):
        if type(self.request) is not ResearchExecutionRequest:
            _fail("signed request requires ResearchExecutionRequest")
        _identifier(self.key_id, "key_id")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            _fail("Ed25519 signature bytes required")

    def to_dict(self) -> dict:
        return {
            "schema_version": SIGNED_REQUEST_SCHEMA,
            "request": self.request.to_dict(),
            "request_hash": self.request.request_hash,
            "key_id": self.key_id,
            "algorithm": "Ed25519",
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }


def research_execution_request_from_dict(payload: Mapping) -> ResearchExecutionRequest:
    continuous = payload.get("schema_version") == CONTINUOUS_REQUEST_SCHEMA
    names = {field.name for field in fields(ResearchExecutionRequest)}
    if not continuous:
        names.remove("account_replay_window")
    _exact(
        payload,
        {"schema_version", *names},
        "request",
    )
    if payload["schema_version"] not in {REQUEST_SCHEMA, CONTINUOUS_REQUEST_SCHEMA}:
        _fail("unsupported execution request schema")
    if continuous and payload["account_replay_window"] is None:
        _fail("v2 requires an explicit account replay window")
    return ResearchExecutionRequest(**{name: payload[name] for name in names})


def signed_research_execution_request_from_dict(payload: Mapping) -> SignedResearchExecutionRequest:
    _exact(
        payload,
        {"schema_version", "request", "request_hash", "key_id", "algorithm", "signature"},
        "signed_request",
    )
    if payload["schema_version"] != SIGNED_REQUEST_SCHEMA or payload["algorithm"] != "Ed25519":
        _fail("unsupported signed execution request schema or algorithm")
    request = research_execution_request_from_dict(payload["request"])
    if request.request_hash != payload["request_hash"]:
        _fail("execution request_hash differs from content")
    try:
        signature = base64.b64decode(payload["signature"], validate=True)
    except (TypeError, ValueError) as exc:
        raise RunBlockedError("research execution signature must be base64") from exc
    return SignedResearchExecutionRequest(request, payload["key_id"], signature)


def signed_research_execution_request_from_json(
    payload: str | bytes,
) -> SignedResearchExecutionRequest:
    """Reject duplicate keys and nonfinite numbers before constructing a signed request."""

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                _fail("duplicate execution JSON key")
            result[key] = value
        return result

    def invalid(_value):
        _fail("nonfinite execution JSON number")

    try:
        decoded = json.loads(payload, object_pairs_hook=unique, parse_constant=invalid)
        _canonical(decoded)
    except (TypeError, ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise RunBlockedError("invalid signed execution JSON") from exc
    return signed_research_execution_request_from_dict(decoded)


def sign_research_execution_request(
    request: ResearchExecutionRequest, *, key_id: str, private_key: Ed25519PrivateKey
) -> SignedResearchExecutionRequest:
    """Sign an explicitly supplied contract with an existing owner key, never create one."""
    if type(request) is not ResearchExecutionRequest or not isinstance(
        private_key, Ed25519PrivateKey
    ):
        _fail("explicit request and Ed25519 private key required")
    return SignedResearchExecutionRequest(
        request, key_id, private_key.sign(_canonical(request.to_dict()))
    )


def _verify_protocol(request, protocol, certificate):
    if type(protocol) is not ResearchProtocol:
        _fail("sealed ResearchProtocol is required")
    assert_research_ready(protocol)
    if protocol.content_hash != request.protocol_hash:
        _fail("protocol hash differs from owner-approved execution")
    expected_risk = {
        "gross_exposure_cap": protocol.gross_exposure_cap,
        "single_name_weight_cap": protocol.single_name_weight_cap,
        "daily_turnover_cap": protocol.turnover_cap.daily_max,
        "annual_turnover_cap": protocol.turnover_cap.annual_max,
        "min_avg_daily_amount": protocol.liquidity_floor.min_avg_daily_amount,
        "max_participation_rate": protocol.liquidity_floor.max_participation_rate,
    }
    if dict(request.risk_policy) != expected_risk:
        _fail("risk policy differs from sealed protocol")
    costs = request.cost_config
    if costs["price_tick"] != DEFAULT_PRICE_TICK:
        _fail("cost price tick differs from verified A-share market rule")
    for setting, profile in (
        ("commission_rate", "commission_bps"),
        ("stamp_tax_rate", "stamp_tax_bps"),
        ("transfer_fee_rate", "transfer_fee_bps"),
        ("slippage_rate", "slippage_bps"),
    ):
        if Decimal(str(costs[setting])) != Decimal(str(getattr(protocol.cost, profile))) / Decimal(
            10000
        ):
            _fail(f"cost_config.{setting} differs from sealed protocol units")
    if (
        costs["commission_min"] != protocol.cost.commission_min
        or (costs["impact_rate"] > 0) != protocol.cost.impact_enabled
    ):
        _fail("commission minimum or impact setting differs from sealed protocol")
    if costs["volume_participation"] != protocol.liquidity_floor.max_participation_rate:
        _fail("execution participation differs from protocol risk policy")
    if (
        protocol.execution.signal_decision_time != "close"
        or protocol.execution.execution_time != "open_next"
    ):
        _fail("only the verified close-decision and next-open execution contract is supported")
    if (
        certificate.universe_id != protocol.default_universe
        or certificate.benchmark_id != protocol.benchmark.code
    ):
        _fail("certificate universe or benchmark differs from sealed protocol")
    total_return = certificate.benchmark_return_basis in {
        "GROSS_TOTAL_RETURN_INDEX",
        "NET_TOTAL_RETURN_INDEX",
    }
    if total_return != protocol.benchmark.total_return:
        _fail("certificate benchmark return basis differs from protocol")
    dev_window = DateWindow(
        protocol.locked_oos_window.train_start, protocol.locked_oos_window.valid_end
    )
    if not dev_window.contains(certificate.window):
        _fail("physical certificate window is outside protocol DEV dates")


@dataclass(frozen=True, slots=True, init=False)
class VerifiedResearchExecutionContract:
    """Authenticated verification result, not a runner/session capability or research pass."""

    request: ResearchExecutionRequest
    contract_hash: str
    evidence_class: str
    production_eligible: bool
    _body: Mapping
    _signature: str

    def __init__(self, *args, **kwargs):
        raise TypeError("VerifiedResearchExecutionContract can only be issued by verification")

    def to_dict(self):
        assert_verified_research_execution_contract(self)
        return {**_plain(self._body), "contract_hash": self.contract_hash}


def assert_verified_research_execution_contract(contract) -> None:
    if type(contract) is not VerifiedResearchExecutionContract:
        _fail("verified execution contract required")
    try:
        digest = execution_contract_hash(contract._body)
        signature = hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest()
        valid = (
            contract.contract_hash == digest
            and hmac.compare_digest(contract._signature, signature)
            and contract.request.to_dict() == _plain(contract._body["signed_request"]["request"])
            and contract.evidence_class == contract._body["evidence_class"]
            and contract.production_eligible == (contract.evidence_class == "PRODUCTION")
            and contract.production_eligible == contract._body["production_eligible"]
        )
    except (AttributeError, TypeError, ValueError, KeyError):
        valid = False
    if not valid:
        _fail("execution contract was tampered with or was not issued here")


def verify_signed_research_execution_request(
    signed: SignedResearchExecutionRequest,
    *,
    approval_trust_policy: LifecycleTrustPolicy,
    certificate: VerifiedResearchDataCertification,
    protocol: ResearchProtocol,
    expected_data_approval_request_hash: str,
    expected_campaign_identity: Mapping,
    expected_ledger_head_hash: str,
    expected_campaign_history_hash: str,
) -> VerifiedResearchExecutionContract:
    """Verify owner approval and trusted caller bindings; claim and isolate before execution.

    Expected campaign values must come from the configured authority's freshly
    verified ledger, never the submitted request. This function neither reads the
    registry nor consumes a trial. The runner must recheck/claim atomically and
    actually enforce its signed risk, state and OS runtime contract before use.
    """
    if type(signed) is not SignedResearchExecutionRequest or not isinstance(
        approval_trust_policy, LifecycleTrustPolicy
    ):
        _fail("owner-signed execution request and independent trust policy required")
    request = research_execution_request_from_dict(signed.request.to_dict())
    if request.approval_trust_policy_hash != approval_trust_policy.policy_hash:
        _fail("owner trust policy identity mismatch")
    try:
        public_key = approval_trust_policy.public_key(
            signed.key_id, role=ApprovalRole.RESEARCH_OWNER
        )
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            signed.signature, _canonical(request.to_dict())
        )
    except (InvalidSignature, LifecycleError, ValueError) as exc:
        raise RunBlockedError("research execution owner signature verification failed") from exc
    if datetime.fromisoformat(request.expires_at) <= datetime.now(UTC):
        _fail("owner execution approval expired")
    assert_verified_research_data_certification(certificate)
    for name in (
        "certificate_hash",
        "protocol_hash",
        "snapshot_id",
        "manifest_hash",
        "corporate_action_contract_hash",
        "corporate_action_schedule_hash",
    ):
        if getattr(request, name) != getattr(certificate, name):
            _fail(f"{name} differs from authenticated data certificate")
    _sha(expected_data_approval_request_hash, "expected_data_approval_request_hash")
    _sha(expected_ledger_head_hash, "expected_ledger_head_hash")
    _sha(expected_campaign_history_hash, "expected_campaign_history_hash")
    _exact(expected_campaign_identity, CAMPAIGN_IDENTITY_FIELDS, "expected_campaign_identity")
    if request.data_approval_request_hash != expected_data_approval_request_hash:
        _fail("data approval request identity mismatch")
    if (
        dict(request.campaign_identity) != dict(expected_campaign_identity)
        or request.expected_ledger_head_hash != expected_ledger_head_hash
        or request.expected_campaign_history_hash != expected_campaign_history_hash
    ):
        _fail("campaign identity or current ledger head mismatch")
    _verify_protocol(request, protocol, certificate)
    scope = certificate.to_dict()["scope"]
    cutoffs = scope["session_cutoffs"]
    if request.decision_cutoffs_hash != execution_contract_hash(cutoffs):
        _fail("decision cutoffs differ from signed source evidence")
    score = _window(request.score_window, "score_window")
    if (
        not certificate.window.contains(score)
        or score.start.isoformat() not in cutoffs
        or score.end.isoformat() not in cutoffs
    ):
        _fail("score window is outside exact certified sessions")
    replay = _window(request.account_replay_window or request.score_window, "account_replay_window")
    if (
        not certificate.window.contains(replay)
        or replay.start.isoformat() not in cutoffs
        or replay.end.isoformat() not in cutoffs
    ):
        _fail("account replay is outside exact certified sessions")
    if request.warmup_window is not None:
        warmup = _window(request.warmup_window, "warmup_window")
        if (
            not certificate.window.contains(warmup)
            or warmup.start.isoformat() not in cutoffs
            or warmup.end.isoformat() not in cutoffs
        ):
            _fail("warmup window is outside exact certified sessions")
        if any(warmup.end.isoformat() < day < replay.start.isoformat() for day in cutoffs):
            _fail("warmup and score windows omit intervening certified sessions")
    body = {
        "schema_version": VERIFIED_SCHEMA,
        "signed_request": signed.to_dict(),
        "evidence_class": certificate.evidence_class,
        "production_eligible": certificate.evidence_class == "PRODUCTION",
        "research_ready": False,
        "executable": False,
        "status": "OWNER_CONTRACT_VERIFIED_RUNTIME_AND_TRIAL_CLAIM_REQUIRED",
    }
    digest = execution_contract_hash(body)
    result = object.__new__(VerifiedResearchExecutionContract)
    for name, value in {
        "request": request,
        "contract_hash": digest,
        "evidence_class": certificate.evidence_class,
        "production_eligible": body["production_eligible"],
        "_body": _freeze(body),
        "_signature": hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest(),
    }.items():
        object.__setattr__(result, name, value)
    assert_verified_research_execution_contract(result)
    return result
