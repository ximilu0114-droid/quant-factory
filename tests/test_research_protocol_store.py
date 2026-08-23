"""Immutable ResearchProtocol store tests."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from src.research_protocol import (
    Benchmark,
    CostProfile,
    ExecutionTiming,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ProtocolIntegrityError,
    ProtocolValidationError,
    ResearchProtocol,
    TrialBudget,
    TurnoverCap,
    assign_version,
    compute_content_hash,
    from_yaml,
    to_yaml,
    write_draft,
)
from src.research_protocol.store import revise_protocol, seal_draft


def _complete() -> ResearchProtocol:
    return ResearchProtocol(
        backtest_kernel="self_built",
        asset_scope="a_share_common_stock",
        default_universe="point_in_time_hs300",
        benchmark=Benchmark("000300.SH", True, "ZERO"),
        gross_exposure_cap=0.95,
        single_name_weight_cap=0.10,
        turnover_cap=TurnoverCap(0.2, 20.0),
        liquidity_floor=LiquidityFloor(50_000_000.0, 0.05),
        locked_oos_window=OOSWindow(
            "2020-01-02",
            "2022-12-30",
            "2023-12-29",
            "2024-01-02",
            "2025-12-31",
            120,
        ),
        web_deployment_scope="local_only",
        cost=CostProfile(1.5, 5.0, 5.0, 0.1, 10.0, True, 2.0),
        execution=ExecutionTiming("close", "open_next"),
        trial_budget=TrialBudget(200, 3600, 50),
        promotion_gate=PromotionGate(0.6, -0.2, 0.05, 0.4, 60, 0.05, 0.8),
    )


def _seal(tmp_path: Path) -> tuple[Path, Path]:
    draft = tmp_path / "draft.yaml"
    store = tmp_path / "store"
    write_draft(_complete(), draft)
    return seal_draft(draft, author="owner", root=store), store


def _write_raw_protocol(protocol: ResearchProtocol, path: Path) -> None:
    """Write a crafted record without exercising the guarded public writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(protocol.to_dict(), sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )


def test_seal_draft_uses_immutable_canonical_path(tmp_path: Path):
    sealed_path, _ = _seal(tmp_path)
    sealed = from_yaml(sealed_path)

    assert sealed.version == "0.0.1"
    assert len(sealed.content_hash) == 64
    assert sealed_path.name == f"0.0.1_{sealed.content_hash}.yaml"


def test_revision_bumps_version_and_links_parent(tmp_path: Path):
    base_path, store = _seal(tmp_path)
    base = from_yaml(base_path)
    revised_path = revise_protocol(
        base_path,
        {"gross_exposure_cap": 0.90},
        author="owner-2",
        root=store,
    )
    revised = from_yaml(revised_path)

    assert revised.version == "0.0.2"
    assert revised.parent_content_hash == base.content_hash
    assert revised.gross_exposure_cap == 0.90
    assert base_path.exists()


def test_sealed_campaign_cannot_move_its_locked_oos_window(tmp_path: Path):
    base_path, store = _seal(tmp_path)

    with pytest.raises(ProtocolIntegrityError, match="locked_oos_window.*新的协议草案"):
        revise_protocol(
            base_path,
            {"locked_oos_window": {"locked_oos_start": "2024-06-03"}},
            author="owner-2",
            root=store,
        )

    assert not list((store / "default").glob("0.0.2_*.yaml"))


def test_stale_base_and_metadata_patch_are_blocked(tmp_path: Path):
    base_path, store = _seal(tmp_path)
    revise_protocol(base_path, {"gross_exposure_cap": 0.90}, author="owner", root=store)

    with pytest.raises(ProtocolIntegrityError, match="不是当前最新"):
        revise_protocol(base_path, {"gross_exposure_cap": 0.85}, author="owner", root=store)
    with pytest.raises(ProtocolIntegrityError, match="元数据"):
        revise_protocol(
            next((store / "default").glob("0.0.2_*.yaml")),
            {"version": "9.0.0"},
            author="owner",
            root=store,
        )


def test_incomplete_draft_never_creates_version_file(tmp_path: Path):
    draft = tmp_path / "draft.yaml"
    store = tmp_path / "store"
    write_draft(ResearchProtocol(), draft)

    with pytest.raises(ProtocolValidationError, match="TBD-USER"):
        seal_draft(draft, author="owner", root=store)
    assert not list(store.rglob("*.yaml"))


def test_external_same_version_different_hash_cannot_be_revision_base(tmp_path: Path):
    canonical_path, store = _seal(tmp_path)
    external = assign_version(replace(_complete(), gross_exposure_cap=0.90), author="mallory")
    external_path = tmp_path / "external" / f"0.0.1_{external.content_hash}.yaml"
    to_yaml(external, external_path)

    with pytest.raises(ProtocolIntegrityError, match="canonical store"):
        revise_protocol(
            external_path,
            {"gross_exposure_cap": 0.85},
            author="mallory",
            root=store,
        )

    assert canonical_path.exists()
    assert not list((store / "default").glob("0.0.2_*.yaml"))


def test_duplicate_same_version_hash_fork_fails_closed(tmp_path: Path):
    _, store = _seal(tmp_path)
    alternate = assign_version(replace(_complete(), gross_exposure_cap=0.90), author="mallory")
    alternate_path = store / "default" / f"0.0.1_{alternate.content_hash}.yaml"
    to_yaml(alternate, alternate_path)

    with pytest.raises(ProtocolIntegrityError, match="存在多个 hash"):
        revise_protocol(
            alternate_path,
            {"gross_exposure_cap": 0.85},
            author="mallory",
            root=store,
        )
    assert not list((store / "default").glob("0.0.2_*.yaml"))


def test_filename_version_must_match_payload(tmp_path: Path):
    canonical_path, store = _seal(tmp_path)
    renamed = canonical_path.with_name(canonical_path.name.replace("0.0.1_", "9.9.9_"))
    canonical_path.rename(renamed)

    with pytest.raises(ProtocolIntegrityError, match="文件名版本"):
        revise_protocol(renamed, {"gross_exposure_cap": 0.90}, author="owner", root=store)
    assert not list((store / "default").glob("0.0.2_*.yaml"))


def test_filename_hash_must_match_payload(tmp_path: Path):
    canonical_path, store = _seal(tmp_path)
    sealed = from_yaml(canonical_path)
    wrong_hash = "f" * 64 if sealed.content_hash != "f" * 64 else "e" * 64
    renamed = canonical_path.with_name(f"0.0.1_{wrong_hash}.yaml")
    canonical_path.rename(renamed)

    with pytest.raises(ProtocolIntegrityError, match="文件名 hash"):
        revise_protocol(renamed, {"gross_exposure_cap": 0.90}, author="owner", root=store)
    assert not list((store / "default").glob("0.0.2_*.yaml"))


def test_forged_parent_hash_breaks_canonical_chain(tmp_path: Path):
    base_path, store = _seal(tmp_path)
    child_path = revise_protocol(
        base_path,
        {"gross_exposure_cap": 0.90},
        author="owner-2",
        root=store,
    )
    child = from_yaml(child_path)
    fake_parent = "f" * 64 if child.parent_content_hash != "f" * 64 else "e" * 64
    unsigned = replace(child, content_hash="", parent_content_hash=fake_parent)
    forged = replace(unsigned, content_hash=compute_content_hash(unsigned))
    forged_path = child_path.with_name(f"{forged.version}_{forged.content_hash}.yaml")
    child_path.unlink()
    _write_raw_protocol(forged, forged_path)

    with pytest.raises(ProtocolIntegrityError, match="parent_content_hash"):
        revise_protocol(
            forged_path,
            {"gross_exposure_cap": 0.85},
            author="mallory",
            root=store,
        )
    assert not list((store / "default").glob("0.0.3_*.yaml"))
