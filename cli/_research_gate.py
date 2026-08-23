"""Shared CLI adapter for the M0 ResearchProtocol runtime gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.research_protocol import (
    RunAuthorization,
    RunBlockedError,
    RunPurpose,
    authorize_run,
)
from src.utils.paths import DEV_SNAPSHOTS_DIR


def add_run_gate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-mode",
        default="demo",
        choices=["demo", "research"],
        help="默认 demo；research 需显式封存协议且当前会 fail-closed",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="ResearchProtocol YAML 路径；research 必须显式提供",
    )


def add_data_snapshot_args(
    parser: argparse.ArgumentParser,
    *,
    required: bool = False,
) -> None:
    """Add an explicit immutable DEV snapshot selector to a data consumer."""
    parser.add_argument(
        "--data-snapshot",
        default=None,
        required=required,
        help=(
            "读取已发布 DEV snapshot ID"
            if required
            else "读取已发布 DEV snapshot ID；不传则仅使用 legacy DEMO cache"
        ),
    )
    parser.add_argument(
        "--snapshot-store",
        default=str(DEV_SNAPSHOTS_DIR),
        help="不可变 DEV snapshot store（默认 data/snapshots/dev）",
    )
    parser.add_argument(
        "--data-audit-ledger",
        default=None,
        help="显式指定 snapshot 发布时使用的 append-only data audit ledger",
    )


def preflight(
    args: argparse.Namespace,
    purpose: RunPurpose,
    *,
    start: str | None = None,
    end: str | None = None,
    research_capable: bool = False,
) -> RunAuthorization:
    """Authorize before a command performs data, model, or output I/O."""
    run_mode = getattr(args, "run_mode", "demo")
    protocol_path = getattr(args, "protocol", None)
    try:
        authorization = authorize_run(
            mode=run_mode,
            purpose=purpose,
            protocol_path=protocol_path,
            explicit_protocol=protocol_path is not None,
            research_capable=research_capable,
            start=start,
            end=end,
        )
    except RunBlockedError as exc:
        raise SystemExit(str(exc)) from exc
    print(_banner(authorization), flush=True)
    return authorization


def manifest_payload(
    authorization: RunAuthorization,
    *,
    credibility: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = authorization.to_dict()
    if credibility is not None:
        payload["authorization_credibility"] = payload["credibility"]
        payload["credibility"] = credibility
    if extra:
        payload.update(extra)
    return payload


def write_run_manifest(
    output_dir: str | Path,
    authorization: RunAuthorization,
    *,
    credibility: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Create the mandatory manifest for a persisted artifact directory."""
    path = Path(output_dir) / "run_manifest.json"
    payload = manifest_payload(authorization, credibility=credibility, extra=extra)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, default=str)
        stream.write("\n")
    return path


def add_context_to_json(
    path: str | Path,
    authorization: RunAuthorization,
    *,
    credibility: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Attach run context to a JSON object written by a legacy serializer."""
    target = Path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"产物 JSON 根必须是 object: {target}")
    payload["run_context"] = manifest_payload(
        authorization,
        credibility=credibility,
        extra=extra,
    )
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _banner(authorization: RunAuthorization) -> str:
    protocol_hash = authorization.protocol_hash or "UNSEALED-DRAFT"
    return (
        f"[{authorization.label}] purpose={authorization.purpose} "
        f"run_id={authorization.run_id} protocol={authorization.protocol_name} "
        f"v{authorization.protocol_version} hash={protocol_hash}"
    )
