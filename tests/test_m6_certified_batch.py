"""A fixed M6 catalogue produces reviewable requests without executing or signing."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from cli import research as cli
from src.data_access import DateWindow
from src.optimization.certified_batch import (
    M6BatchWindow,
    build_m6_research_batch_request,
    m6_batch_window_from_dict,
)
from src.optimization.m6 import build_artifact_candidates
from src.research_protocol import RunBlockedError, execution
from src.research_protocol.execution_contract import execution_contract_hash
from tests.test_research_batch_execution_contract import evaluation_policy
from tests.test_research_execution_contract import execution_contract_fixture
from tests.test_strategy_artifact_adapter import _artifact


@pytest.fixture
def inputs(tmp_path):
    signed, bindings, _ = execution_contract_fixture(tmp_path)
    artifacts = tuple(
        _artifact("expr", code, lookback=1, rebalance=1, selection_count=1)
        for code in ("$close", "-$close")
    )
    template = replace(
        signed.request,
        artifact_hash=artifacts[0].artifact_hash,
        parameters={},
        score_window={"start": "2024-01-02", "end": "2024-01-02"},
        warmup_window=None,
    )
    window = M6BatchWindow(
        "window-1",
        DateWindow("2024-01-02", "2024-01-02"),
        None,
        DateWindow("2024-01-03", "2024-01-03"),
        None,
    )
    return {
        "batch_id": "synthetic-m6-catalogue",
        "candidates": artifacts,
        "parameter_sets": {},
        "execution_template": template,
        "windows": (window,),
        "protocol": bindings["protocol"],
        "total_execution_budget": 4,
        "evaluation_policy": evaluation_policy(),
    }


def test_builds_exact_same_candidates_in_each_stage_without_execution(inputs, monkeypatch):
    def forbidden(**kwargs):
        raise AssertionError("planning cannot execute the kernel")

    monkeypatch.setattr(execution, "_execute_verified_kernel", forbidden)
    built = build_m6_research_batch_request(**inputs)
    ids = [v.candidate.candidate_id for v in build_artifact_candidates(inputs["candidates"])]
    assert [v.candidate_id for v in built.items] == [ids[0], ids[0], ids[1], ids[1]]
    assert [v.stage for v in built.items] == ["train", "validation", "train", "validation"]
    assert [v.execution.attempt_number for v in built.items] == [0, 1, 2, 3]
    assert len({v.execution.nonce for v in built.items}) == 4
    assert built.execution_engine_identity_hash == execution_contract_hash(
        execution.execution_engine_identity()
    )
    assert build_m6_research_batch_request(**inputs).request_hash == built.request_hash
    assert all(
        v.execution.cost_config == inputs["execution_template"].cost_config for v in built.items
    )
    assert "signature" not in built.to_dict()


def test_m6_expands_explicit_continuous_template_without_resetting_account(inputs):
    template = inputs["execution_template"]
    request = build_m6_research_batch_request(
        **{
            **inputs,
            "execution_template": replace(template, account_replay_window=template.score_window),
            "evaluation_policy": {
                **inputs["evaluation_policy"],
                "portfolio_initialization": "CONTINUOUS_REPLAY_PREFIX_VERIFIED",
            },
        }
    )
    assert request.to_dict()["schema_version"].endswith(".v2")
    assert all(
        item.execution.account_replay_window["start"] == "2024-01-02" for item in request.items
    )
    assert request.items[1].execution.score_window["start"] == "2024-01-03"


@pytest.mark.parametrize("budget", [2, 3, 5, 4.0, True])
def test_never_drops_candidates_or_silently_changes_budget(inputs, budget):
    with pytest.raises(RunBlockedError, match="budget"):
        build_m6_research_batch_request(**{**inputs, "total_execution_budget": budget})


def test_locked_window_cannot_enter_unsigned_plan(inputs):
    window = replace(
        inputs["windows"][0], validation_score_window=DateWindow("2024-01-04", "2024-01-04")
    )
    with pytest.raises(RunBlockedError, match="Locked"):
        build_m6_research_batch_request(**{**inputs, "windows": (window,)})


def test_template_cannot_discard_bound_artifact_parameters(inputs):
    with pytest.raises(RunBlockedError, match="anchor"):
        build_m6_research_batch_request(
            **{
                **inputs,
                "execution_template": replace(
                    inputs["execution_template"], parameters={"hidden": 1}
                ),
            }
        )


def test_unified_candidate_factories_are_never_called(inputs):
    definitions = build_artifact_candidates(inputs["candidates"])

    def forbidden():
        raise AssertionError("candidate factories cannot execute during planning")

    definitions = tuple(replace(v, strategy_factory=forbidden) for v in definitions)
    assert len(build_m6_research_batch_request(**{**inputs, "candidates": definitions}).items) == 4


def test_missing_warmup_choice_is_not_inferred():
    with pytest.raises(RunBlockedError, match="missing"):
        m6_batch_window_from_dict({"window_id": "one"})


def test_cli_prepares_unsigned_exact_request_without_authorizing_data(
    inputs, tmp_path, monkeypatch
):
    window = inputs["windows"][0]
    plan = {
        k: inputs[k]
        for k in ("batch_id", "parameter_sets", "total_execution_budget", "evaluation_policy")
    }
    plan.update(
        artifacts=[v.to_dict() for v in inputs["candidates"]],
        execution_template=inputs["execution_template"].to_dict(),
        windows=[
            {
                "window_id": window.window_id,
                "train_score_window": window.train_score_window.to_dict(),
                "train_warmup_window": None,
                "validation_score_window": window.validation_score_window.to_dict(),
                "validation_warmup_window": None,
            }
        ],
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    output = tmp_path / "unsigned.json"
    monkeypatch.setattr(cli, "from_yaml", lambda _: inputs["protocol"])
    monkeypatch.setattr(
        cli, "_verify_data", lambda *args, **kwargs: pytest.fail("planning cannot certify data")
    )
    args = SimpleNamespace(plan=path, output=output, protocol="synthetic-protocol")
    report = cli.cmd_prepare_batch(args)
    assert report["execution_count"] == 4
    assert (
        report["data_certified"]
        is report["execution_started"]
        is report["promotion_allowed"]
        is False
    )
    assert json.loads(output.read_text()) == build_m6_research_batch_request(**inputs).to_dict()
    with pytest.raises(ValueError, match="already exists"):
        cli.cmd_prepare_batch(args)
