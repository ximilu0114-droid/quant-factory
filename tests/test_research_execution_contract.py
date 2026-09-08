"""Owner contracts are verified against synthetic evidence without issuing research access."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, fields, replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from src.backtest.costs import CostConfig
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy
from src.research_certification import (
    ResearchDataCertificationError,
    verify_research_data_certification,
)
from src.research_protocol import Benchmark, CostProfile, OOSWindow, RunBlockedError, assign_version
from src.research_protocol.execution_contract import (
    ResearchExecutionRequest,
    SignedResearchExecutionRequest,
    VerifiedResearchExecutionContract,
    assert_verified_research_execution_contract,
    execution_contract_hash,
    research_execution_request_from_dict,
    sign_research_execution_request,
    signed_research_execution_request_from_dict,
    signed_research_execution_request_from_json,
    verify_signed_research_execution_request,
)
from tests.test_research_corporate_action_certification import (
    refresh_v2,
    synthetic_action_certification_fixture,
)
from tests.test_research_protocol_runtime import _decided_protocol


def execution_contract_fixture(tmp_path):
    protocol = assign_version(
        replace(
            _decided_protocol(),
            default_universe="000300.SH",
            benchmark=Benchmark(code="000300.SH", total_return=False, risk_free_code="cash"),
            locked_oos_window=OOSWindow(
                train_start="2024-01-01",
                train_end="2024-01-02",
                valid_end="2024-01-03",
                locked_oos_start="2024-01-04",
                locked_oos_end="2024-01-05",
                min_effective_n=2,
            ),
            cost=CostProfile(
                commission_bps=1.5,
                commission_min=5.0,
                stamp_tax_bps=10.0,
                transfer_fee_bps=0.1,
                slippage_bps=10.0,
                impact_enabled=False,
                stress_multiplier=2.0,
            ),
        ),
        author="synthetic-owner",
    )
    bundle = synthetic_action_certification_fixture(tmp_path)
    bundle["scope"]["protocol_hash"] = protocol.content_hash
    bundle["policy_payload"]["protocol_hash"] = protocol.content_hash
    refresh_v2(bundle)
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    private_key = Ed25519PrivateKey.generate()
    trust = LifecycleTrustPolicy(
        {
            "test-owner": (
                ApprovalRole.RESEARCH_OWNER,
                private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
            )
        }
    )
    campaign_identity = {
        "campaign_id": "synthetic-campaign",
        "campaign_hash": "c" * 64,
        "revision_hash": "d" * 64,
        "authority_hash": "e" * 64,
        "analysis_policy_hash": "f" * 64,
    }
    risk = {
        "gross_exposure_cap": protocol.gross_exposure_cap,
        "single_name_weight_cap": protocol.single_name_weight_cap,
        "daily_turnover_cap": protocol.turnover_cap.daily_max,
        "annual_turnover_cap": protocol.turnover_cap.annual_max,
        "min_avg_daily_amount": protocol.liquidity_floor.min_avg_daily_amount,
        "max_participation_rate": protocol.liquidity_floor.max_participation_rate,
    }
    request = ResearchExecutionRequest(
        run_id="synthetic-execution-1",
        actor="synthetic-owner",
        purpose="backtest",
        family_id="2" * 64,
        attempt_number=0,
        data_approval_request_hash="a" * 64,
        certificate_hash=certificate.certificate_hash,
        protocol_hash=protocol.content_hash,
        snapshot_id=certificate.snapshot_id,
        manifest_hash=certificate.manifest_hash,
        campaign_identity=campaign_identity,
        expected_ledger_head_hash="b" * 64,
        expected_campaign_history_hash="3" * 64,
        artifact_hash="1" * 64,
        parameters={"lookback": 1, "nested": {"test_only": [1, 2]}},
        cost_config=asdict(
            CostConfig(volume_participation=protocol.liquidity_floor.max_participation_rate)
        ),
        risk_policy=risk,
        risk_measurement_contract={
            "schema_version": "quantfactory.research-risk-measurement.v1",
            "target_exposure": "SUBMITTED_LONG_ONLY_TARGET_WEIGHTS",
            "daily_turnover": "TWO_SIDED_TRADED_VALUE_OVER_PRETRADE_NAV",
            "annual_turnover": "CALENDAR_YEAR_SUM_OF_DAILY_TWO_SIDED_RATIOS",
            "nav_basis": "PREVIOUS_SESSION_CLOSE_NAV_OR_INITIAL_CASH",
            "liquidity_average": "FULL_PREVIOUS_N_MARKET_SESSIONS_ARITHMETIC_MEAN",
            "liquidity_amount_unit": "TUSHARE_THOUSAND_CNY",
            "liquidity_scope": "EACH_EXECUTED_SECURITY_DAY",
            "participation": "DAILY_TWO_SIDED_SHARES_OVER_CAUSAL_REFERENCE_VOLUME",
        },
        init_cash=100000.0,
        signal_price="raw",
        warmup_window={"start": "2024-01-02", "end": "2024-01-02"},
        score_window={"start": "2024-01-03", "end": "2024-01-03"},
        max_stale_mark_sessions=0,
        runtime_policy={
            "schema_version": "quantfactory.strict-runtime-policy.v1",
            "wall_seconds": 10.0,
            "cpu_seconds": 3,
            "memory_bytes": 2_000_000_000,
            "output_bytes": 100000,
            "file_bytes": 100000,
            "open_files": 32,
            "hash_seed": 0,
        },
        state_contract="STATELESS_VERIFIED",
        decision_cutoffs_hash=execution_contract_hash(bundle["scope"]["session_cutoffs"]),
        corporate_action_contract_hash=certificate.corporate_action_contract_hash,
        corporate_action_schedule_hash=certificate.corporate_action_schedule_hash,
        approval_trust_policy_hash=trust.policy_hash,
        nonce="synthetic-nonce",
        expires_at="2099-01-01T00:00:00+00:00",
    )
    signed = sign_research_execution_request(request, key_id="test-owner", private_key=private_key)
    kwargs = {
        "approval_trust_policy": trust,
        "certificate": certificate,
        "protocol": protocol,
        "expected_data_approval_request_hash": request.data_approval_request_hash,
        "expected_campaign_identity": campaign_identity,
        "expected_ledger_head_hash": request.expected_ledger_head_hash,
        "expected_campaign_history_hash": request.expected_campaign_history_hash,
    }
    return signed, kwargs, private_key


def test_owner_signed_contract_preserves_synthetic_class_and_never_grants_execution(tmp_path):
    signed, kwargs, _ = execution_contract_fixture(tmp_path)
    verified = verify_signed_research_execution_request(signed, **kwargs)
    assert verified.evidence_class == "SYNTHETIC_TEST_ONLY"
    assert not verified.production_eligible
    assert verified.to_dict()["research_ready"] is False
    assert verified.to_dict()["executable"] is False
    assert verified.request.request_hash == signed.request.request_hash
    parsed = signed_research_execution_request_from_dict(signed.to_dict())
    assert parsed == signed
    assert signed_research_execution_request_from_json(json.dumps(signed.to_dict())) == signed
    assert_verified_research_execution_contract(verified)
    with pytest.raises(TypeError, match="issued"):
        VerifiedResearchExecutionContract()
    with pytest.raises(RunBlockedError, match="required"):
        assert_verified_research_execution_contract(verified.to_dict())


@pytest.mark.parametrize(
    "field",
    [
        field.name
        for field in fields(ResearchExecutionRequest)
        if field.name != "account_replay_window"
    ],
)
def test_every_execution_setting_must_be_explicit(tmp_path, field):
    signed, _, _ = execution_contract_fixture(tmp_path)
    payload = signed.request.to_dict()
    payload.pop(field)
    with pytest.raises(RunBlockedError, match="missing fields"):
        research_execution_request_from_dict(payload)


@pytest.mark.parametrize(
    ("nested", "field"),
    [
        ("cost_config", "impact_rate"),
        ("risk_policy", "annual_turnover_cap"),
        ("runtime_policy", "memory_bytes"),
        ("campaign_identity", "authority_hash"),
    ],
)
def test_nested_contracts_cannot_fill_defaults(tmp_path, nested, field):
    signed, _, _ = execution_contract_fixture(tmp_path)
    payload = signed.request.to_dict()
    payload[nested].pop(field)
    with pytest.raises(RunBlockedError, match="missing fields"):
        research_execution_request_from_dict(payload)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("init_cash", True, "number required"),
        ("init_cash", "100000", "number required"),
        ("max_stale_mark_sessions", False, "integer"),
        ("parameters", {"x": float("inf")}, "finite"),
        ("state_contract", "RESET_STATE_ON_EVERY_DECISION", "STATELESS_VERIFIED"),
        ("score_window", {"start": "2024-01-02", "end": "2024-01-03"}, "overlap"),
    ],
)
def test_ambiguous_values_and_state_resets_are_rejected(tmp_path, field, value, match):
    signed, _, _ = execution_contract_fixture(tmp_path)
    with pytest.raises(RunBlockedError, match=match):
        replace(signed.request, **{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "certificate_hash",
        "corporate_action_contract_hash",
        "corporate_action_schedule_hash",
        "decision_cutoffs_hash",
    ],
)
def test_owner_signature_cannot_override_verified_source_evidence(tmp_path, field):
    signed, kwargs, key = execution_contract_fixture(tmp_path)
    request = replace(signed.request, **{field: "9" * 64})
    changed = sign_research_execution_request(request, key_id="test-owner", private_key=key)
    with pytest.raises(RunBlockedError, match="differs|cutoffs"):
        verify_signed_research_execution_request(changed, **kwargs)


@pytest.mark.parametrize(
    "expected",
    [
        "expected_data_approval_request_hash",
        "expected_ledger_head_hash",
        "expected_campaign_history_hash",
        "expected_campaign_identity",
    ],
)
def test_fresh_independent_approval_and_ledger_bindings_must_match(tmp_path, expected):
    signed, kwargs, _ = execution_contract_fixture(tmp_path)
    kwargs[expected] = (
        {**kwargs[expected], "revision_hash": "8" * 64}
        if expected == "expected_campaign_identity"
        else "8" * 64
    )
    with pytest.raises(RunBlockedError, match="mismatch"):
        verify_signed_research_execution_request(signed, **kwargs)


@pytest.mark.parametrize("section", ["risk_policy", "cost_config"])
def test_signed_execution_cannot_change_sealed_protocol_constraints(tmp_path, section):
    signed, kwargs, key = execution_contract_fixture(tmp_path)
    changed = dict(getattr(signed.request, section))
    changed["single_name_weight_cap" if section == "risk_policy" else "commission_rate"] = 0.5
    request = replace(signed.request, **{section: changed})
    changed_signed = sign_research_execution_request(request, key_id="test-owner", private_key=key)
    with pytest.raises(RunBlockedError, match="differs from sealed protocol"):
        verify_signed_research_execution_request(changed_signed, **kwargs)


def test_request_and_verified_contract_are_deeply_immutable(tmp_path):
    signed, kwargs, _ = execution_contract_fixture(tmp_path)
    with pytest.raises(TypeError):
        signed.request.parameters["nested"]["test_only"][0] = 9
    verified = verify_signed_research_execution_request(signed, **kwargs)
    object.__setattr__(verified, "production_eligible", True)
    with pytest.raises(RunBlockedError, match="tampered"):
        verified.to_dict()


def test_untrusted_or_expired_execution_owner_is_rejected(tmp_path):
    signed, kwargs, key = execution_contract_fixture(tmp_path)
    forged = SignedResearchExecutionRequest(signed.request, signed.key_id, b"\x00" * 64)
    with pytest.raises(RunBlockedError, match="signature verification"):
        verify_signed_research_execution_request(forged, **kwargs)
    expired = sign_research_execution_request(
        replace(signed.request, expires_at="2000-01-01T00:00:00+00:00"),
        key_id=signed.key_id,
        private_key=key,
    )
    with pytest.raises(RunBlockedError, match="expired"):
        verify_signed_research_execution_request(expired, **kwargs)


def test_mutated_source_class_cannot_be_promoted_through_execution_contract(tmp_path):
    signed, kwargs, _ = execution_contract_fixture(tmp_path)
    object.__setattr__(kwargs["certificate"], "evidence_class", "PRODUCTION")
    with pytest.raises(ResearchDataCertificationError, match="tampered"):
        verify_signed_research_execution_request(signed, **kwargs)


def test_strict_signed_json_preserves_hashes_and_rejects_duplicate_keys(tmp_path):
    signed, _, _ = execution_contract_fixture(tmp_path)
    bad = json.dumps(signed.to_dict()).replace(
        '"init_cash": 100000.0', '"init_cash": 100000.0, "init_cash": 900000.0'
    )
    with pytest.raises(RunBlockedError, match="duplicate"):
        signed_research_execution_request_from_json(bad)
    for value in ("NaN", "Infinity", "1e999"):
        bad = json.dumps(signed.to_dict()).replace('"init_cash": 100000.0', f'"init_cash": {value}')
        with pytest.raises(RunBlockedError, match="finite"):
            signed_research_execution_request_from_json(bad)
    payload = copy.deepcopy(signed.to_dict())
    payload["request"]["init_cash"] = 900000.0
    with pytest.raises(RunBlockedError, match="request_hash"):
        signed_research_execution_request_from_dict(payload)
