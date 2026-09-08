"""Runtime authority tests; positive paths substitute a trusted verifier only in pytest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from src.data_access import AccessPurpose, DataAccessDenied
from src.data_access.session import open_sealed_dev_session
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy
from src.research_protocol import (
    OOSWindow,
    ResearchRunRequest,
    RunAuthorization,
    RunBlockedError,
    SignedResearchRunRequest,
    assign_version,
    authorize_research_run,
    research_run_request_from_dict,
    sign_research_run_request,
    signed_research_run_request_from_dict,
    to_yaml,
    verify_research_run_authorization,
    verify_signed_research_run_request,
)
from tests.test_dev_snapshot_store import _context, _sources, _store
from tests.test_research_protocol_runtime import _decided_protocol


def _inputs(tmp_path, monkeypatch):
    """Exercise real signatures/store while explicitly replacing source-fact certification."""
    import src.research_certification as certification

    protocol = assign_version(
        replace(
            _decided_protocol(),
            locked_oos_window=OOSWindow(
                train_start="2026-08-01",
                train_end="2026-08-02",
                valid_end="2026-08-05",
                locked_oos_start="2026-08-06",
                locked_oos_end="2026-08-31",
                min_effective_n=2,
            ),
        ),
        author="test-owner",
    )
    protocol_path = tmp_path / "sealed.yaml"
    to_yaml(protocol, protocol_path)
    store = _store(tmp_path)
    roots, provenance = _sources(tmp_path / "source")
    published = store.publish(context=_context(), source_roots=roots, provenance=provenance)
    certificate = SimpleNamespace(
        certificate_hash="c" * 64,
        protocol_hash=protocol.content_hash,
        snapshot_id=published.manifest.snapshot_id,
        manifest_hash=published.manifest_hash,
        window=published.manifest.coverage,
        securities=("000001.SZ",),
        fields=("close",),
        universe_id=protocol.default_universe,
        benchmark_id=protocol.benchmark.code,
        benchmark_return_basis="GROSS_TOTAL_RETURN_INDEX",
        scope_hash="f" * 64,
        trust_policy_hash="d" * 64,
        snapshot_inventory_hash=hashlib.sha256(
            json.dumps(
                [
                    {"object_key": entry.object_key, "content_hash": entry.content_hash}
                    for entry in published.manifest.entries
                ],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        evidence_class="PRODUCTION",
        verifier_version="pytest-trusted-verifier-substitute",
    )

    def trusted_verifier_substitute(value):
        if value is not certificate:
            raise ValueError("test verifier did not issue this object")

    monkeypatch.setattr(
        certification, "assert_verified_research_data_certification", trusted_verifier_substitute
    )
    key = Ed25519PrivateKey.generate()
    trust = LifecycleTrustPolicy(
        {
            "owner": (
                ApprovalRole.RESEARCH_OWNER,
                key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
            )
        }
    )
    request = ResearchRunRequest(
        run_id="approved-run",
        nonce="owner-nonce",
        purpose="optimize",
        start="2026-08-01",
        end="2026-08-03",
        protocol_hash=protocol.content_hash,
        snapshot_id=certificate.snapshot_id,
        manifest_hash=certificate.manifest_hash,
        certificate_hash=certificate.certificate_hash,
        data_trust_policy_hash=certificate.trust_policy_hash,
        approval_trust_policy_hash=trust.policy_hash,
        actor="pytest-owner",
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    signed = sign_research_run_request(request, key_id="owner", private_key=key)
    kwargs = {
        "signed_request": signed,
        "protocol_path": protocol_path,
        "certificate": certificate,
        "approval_trust_policy": trust,
        "audit": store.audit,
    }
    return kwargs, store, key


def test_signed_certificate_bound_data_grant_opens_only_approved_dev_scope(tmp_path, monkeypatch):
    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    authorization = authorize_research_run(**kwargs)
    identity = verify_research_run_authorization(authorization)
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=identity["snapshot_id"],
        start="2026-08-01",
        end="2026-08-03",
        actor="pytest-owner",
    )

    assert session.context.purpose is AccessPurpose.RESEARCH
    assert session.raw_root().is_dir() and session.qlib_root().is_dir()
    assert session.to_manifest_dict()["research_data_certification"]["certificate_hash"] == "c" * 64
    assert authorization.to_dict()["authorization_scope"] == "DEV_DATA_ONLY"
    assert (
        "campaign_cross_family_trial_budget_not_certified"
        in authorization.to_dict()["promotion_blockers"]
    )
    events = [event for event in store.audit.events() if event.action == "research.run.authorize"]
    assert len(events) == 1 and events[0].decision.value == "allow"
    assert events[0].context.run_id == kwargs["signed_request"].request.run_id


def test_same_signed_request_preserves_run_identity_and_stable_family_data_identity(
    tmp_path, monkeypatch
):
    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    first = authorize_research_run(**kwargs)
    second = authorize_research_run(**kwargs)
    assert first.run_id == second.run_id == "approved-run"
    sessions = [
        open_sealed_dev_session(
            auth,
            snapshot_store=store,
            snapshot_id=kwargs["certificate"].snapshot_id,
            start="2026-08-01",
            end="2026-08-03",
            actor="pytest-owner",
        )
        for auth in (first, second)
    ]
    assert sessions[0].to_manifest_dict() == sessions[1].to_manifest_dict()


def test_narrower_signed_window_cannot_expose_full_physical_snapshot(tmp_path, monkeypatch):
    kwargs, _, key = _inputs(tmp_path, monkeypatch)
    narrower = replace(kwargs["signed_request"].request, start="2026-08-02")
    kwargs["signed_request"] = sign_research_run_request(narrower, key_id="owner", private_key=key)
    with pytest.raises(RunBlockedError, match="物理|完整"):
        authorize_research_run(**kwargs)


def test_session_cannot_label_full_root_as_a_narrower_window(tmp_path, monkeypatch):
    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    authorization = authorize_research_run(**kwargs)
    with pytest.raises(DataAccessDenied, match="物理|完整"):
        open_sealed_dev_session(
            authorization,
            snapshot_store=store,
            snapshot_id=kwargs["certificate"].snapshot_id,
            start="2026-08-02",
            end="2026-08-03",
            actor="pytest-owner",
        )


def test_data_only_grant_cannot_start_optimization_callback(tmp_path, monkeypatch):
    from src.data_access import DateWindow
    from src.experiments import ExperimentRegistry
    from src.optimization import (
        MetricObjective,
        OptimizationBudget,
        OptimizationCandidate,
        OptimizationRunContract,
        run_bounded_optimization,
    )

    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    authorization = authorize_research_run(**kwargs)
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=kwargs["certificate"].snapshot_id,
        start="2026-08-01",
        end="2026-08-03",
        actor="pytest-owner",
    )
    callbacks = []
    registry = ExperimentRegistry(tmp_path / "optimization.sqlite3")
    with pytest.raises(DataAccessDenied, match="DEV_DATA_ONLY"):
        run_bounded_optimization(
            candidates=(OptimizationCandidate("parameters", {"parameters": {"x": 1}}),),
            evaluator=lambda request: callbacks.append(request),
            data_session=session,
            run_contract=OptimizationRunContract(
                train_window=DateWindow("2026-08-01", "2026-08-01"),
                validation_window=DateWindow("2026-08-02", "2026-08-03"),
                cost_config={"commission_bps": 1.5},
                benchmark={"code": "000300.SH", "series_hash": "a" * 64},
                strategy_family={"name": "data-only-rejected"},
                seed=7,
            ),
            objective=MetricObjective("score", "maximize"),
            constraints=(),
            parameter_relations=(),
            budget=OptimizationBudget(1, 1, 60.0, 1, None),
            experiment_registry=registry,
        )
    assert callbacks == []


def test_data_only_grant_cannot_start_llm_iteration(tmp_path, monkeypatch):
    from src.optimization.code_iter import iterate_strategy

    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    authorization = authorize_research_run(**kwargs)
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=kwargs["certificate"].snapshot_id,
        start="2026-08-01",
        end="2026-08-03",
        actor="pytest-owner",
    )
    callbacks = []
    monkeypatch.setattr(
        "src.optimization.code_iter.create_client", lambda *_args: callbacks.append("llm")
    )
    with pytest.raises(DataAccessDenied, match="DEV_DATA_ONLY"):
        iterate_strategy(
            "$close",
            "expr",
            user_request="test data grant must not run a strategy",
            pool=["000001.SZ"],
            start="2026-08-01",
            end="2026-08-03",
            data_session=session,
        )
    assert callbacks == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "different-run"),
        ("protocol_hash", "f" * 64),
        ("locked_oos_start", None),
        ("purpose", "backtest"),
    ],
)
def test_altering_an_issued_authorization_invalidates_capability(
    tmp_path, monkeypatch, field, value
):
    kwargs, _, _ = _inputs(tmp_path, monkeypatch)
    issued = authorize_research_run(**kwargs)
    with pytest.raises(RunBlockedError, match="未签发|替换"):
        verify_research_run_authorization(replace(issued, **{field: value}))


def test_constructed_research_authorization_fails_before_store_load(tmp_path, monkeypatch):
    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(store, "load", lambda **kw: calls.append(kw))
    forged = RunAuthorization(
        "forged", "RESEARCH", "default", "0.0.1", "a" * 64, "optimize", "research", "2026-08-06"
    )
    with pytest.raises(DataAccessDenied, match="未签发"):
        open_sealed_dev_session(
            forged,
            snapshot_store=store,
            snapshot_id=kwargs["certificate"].snapshot_id,
            start="2026-08-01",
            end="2026-08-03",
            actor="pytest-owner",
        )
    assert calls == []


@pytest.mark.parametrize(
    "start,end",
    [
        ("2026-07-31", "2026-08-03"),
        ("2026-08-01", "2026-08-06"),
    ],
)
def test_session_cannot_expand_into_unapproved_warmup_or_locked_dates(
    tmp_path, monkeypatch, start, end
):
    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    authorization = authorize_research_run(**kwargs)
    calls = []
    monkeypatch.setattr(store, "load", lambda **kw: calls.append(kw))
    with pytest.raises(DataAccessDenied, match="扩展"):
        open_sealed_dev_session(
            authorization,
            snapshot_store=store,
            snapshot_id=kwargs["certificate"].snapshot_id,
            start=start,
            end=end,
            actor="pytest-owner",
        )
    assert calls == []


def test_synthetic_certificate_never_grants_production_authority(tmp_path, monkeypatch):
    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    kwargs["certificate"].evidence_class = "SYNTHETIC_TEST_ONLY"
    with pytest.raises(RunBlockedError, match="SYNTHETIC_TEST_ONLY"):
        authorize_research_run(**kwargs)
    assert store.audit.events()[-1].decision.value == "deny"


def test_real_verifier_rejects_caller_constructed_certificate_despite_valid_owner_signature(
    tmp_path, monkeypatch
):
    import src.research_certification as certification
    from src.research_certification.contracts import assert_verified_research_data_certification

    kwargs, _, _ = _inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(
        certification,
        "assert_verified_research_data_certification",
        assert_verified_research_data_certification,
    )
    with pytest.raises(RunBlockedError, match="证书或封存协议校验失败"):
        authorize_research_run(**kwargs)


def test_expired_grant_is_rejected_again_at_data_use(tmp_path, monkeypatch):
    from src.research_protocol import runtime

    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    authorization = authorize_research_run(**kwargs)
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=kwargs["certificate"].snapshot_id,
        start="2026-08-01",
        end="2026-08-03",
        actor="pytest-owner",
    )

    class FutureClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(UTC) + timedelta(days=1)

    monkeypatch.setattr(runtime, "datetime", FutureClock)
    with pytest.raises(DataAccessDenied, match="过期"):
        session.qlib_root()
    with pytest.raises(DataAccessDenied, match="过期"):
        session.raw_resource("daily.parquet")


def test_valid_signature_cannot_authorize_locked_or_unapproved_warmup(tmp_path, monkeypatch):
    kwargs, _, key = _inputs(tmp_path, monkeypatch)
    for start, end in (("2026-07-31", "2026-08-03"), ("2026-08-01", "2026-08-06")):
        altered = replace(kwargs["signed_request"].request, start=start, end=end)
        with pytest.raises(RunBlockedError, match="train/valid"):
            authorize_research_run(
                **{
                    **kwargs,
                    "signed_request": sign_research_run_request(
                        altered, key_id="owner", private_key=key
                    ),
                }
            )


def test_actual_snapshot_must_match_verified_certificate_before_granting_root(
    tmp_path, monkeypatch
):
    kwargs, store, key = _inputs(tmp_path, monkeypatch)
    kwargs["certificate"].manifest_hash = "b" * 64
    kwargs["signed_request"] = sign_research_run_request(
        replace(kwargs["signed_request"].request, manifest_hash="b" * 64),
        key_id="owner",
        private_key=key,
    )
    authorization = authorize_research_run(**kwargs)
    with pytest.raises(DataAccessDenied, match="manifest/物理范围"):
        open_sealed_dev_session(
            authorization,
            snapshot_store=store,
            snapshot_id=kwargs["certificate"].snapshot_id,
            start="2026-08-01",
            end="2026-08-03",
            actor="pytest-owner",
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("certificate_hash", "f" * 64),
        ("trust_policy_hash", "f" * 64),
        ("protocol_hash", "f" * 64),
        ("manifest_hash", "f" * 64),
        ("universe_id", "other-pool"),
        ("benchmark_id", "other-index"),
        ("benchmark_return_basis", "PRICE_INDEX"),
    ],
)
def test_certificate_or_trust_binding_changes_block_authorization(
    tmp_path, monkeypatch, field, value
):
    kwargs, _, _ = _inputs(tmp_path, monkeypatch)
    setattr(kwargs["certificate"], field, value)
    with pytest.raises(RunBlockedError, match="不一致"):
        authorize_research_run(**kwargs)


def test_signature_expiry_role_and_request_parsers_are_strict(tmp_path, monkeypatch):
    kwargs, _, key = _inputs(tmp_path, monkeypatch)
    signed = kwargs["signed_request"]
    trust = kwargs["approval_trust_policy"]
    assert signed_research_run_request_from_dict(signed.to_dict()) == signed
    assert research_run_request_from_dict(signed.request.to_dict()) == signed.request
    assert verify_signed_research_run_request(signed, approval_trust_policy=trust) == signed.request
    with pytest.raises(RunBlockedError, match="签名"):
        verify_signed_research_run_request(
            SignedResearchRunRequest(
                replace(signed.request, nonce="changed"), signed.key_id, signed.signature
            ),
            approval_trust_policy=trust,
        )
    expired = sign_research_run_request(
        replace(signed.request, expires_at="2000-01-01T00:00:00+00:00"),
        key_id="owner",
        private_key=key,
    )
    with pytest.raises(RunBlockedError, match="过期"):
        verify_signed_research_run_request(expired, approval_trust_policy=trust)
    with pytest.raises(RunBlockedError, match="字段集"):
        research_run_request_from_dict({**signed.request.to_dict(), "research_capable": True})
    wrong_role = LifecycleTrustPolicy(
        {"owner": (ApprovalRole.ENGINEERING_REVIEWER, trust.keys["owner"][1])}
    )
    approved_wrong_role = sign_research_run_request(
        replace(signed.request, approval_trust_policy_hash=wrong_role.policy_hash),
        key_id="owner",
        private_key=key,
    )
    with pytest.raises(RunBlockedError, match="角色签名"):
        verify_signed_research_run_request(approved_wrong_role, approval_trust_policy=wrong_role)


def test_invalid_signature_authorization_is_audited_without_loading_protocol(tmp_path, monkeypatch):
    import src.research_protocol.research_authorization as authorization_module

    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    original = kwargs["signed_request"]
    kwargs["signed_request"] = replace(original, signature=bytes(64))
    protocol_loads = []
    monkeypatch.setattr(authorization_module, "from_yaml", lambda path: protocol_loads.append(path))
    with pytest.raises(RunBlockedError, match="角色签名"):
        authorize_research_run(**kwargs)
    assert protocol_loads == []
    event = store.audit.events()[-1]
    assert event.action == "research.run.authorize" and event.decision.value == "deny"
