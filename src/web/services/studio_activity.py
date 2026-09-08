"""Small append-only activity log for reloadable Studio stage progress."""

import json
import re
from datetime import UTC, datetime

from src.utils.paths import LOGS_DIR
from src.utils.redaction import redact_secrets

ACTIVITY_DIR = LOGS_DIR / "studio-activity"


def _path(job_id):
    if re.fullmatch(r"[0-9a-f]{64}", job_id) is None:
        raise ValueError("无效任务编号")
    return ACTIVITY_DIR / f"{job_id}.jsonl"


async def emit(job, current: int, total: int, label: str) -> None:
    """Persist a completed-step count before streaming the human-readable stage."""
    payload = {
        "current": current,
        "total": total,
        "label": redact_secrets(label),
        "time": datetime.now(UTC).isoformat(),
    }
    ACTIVITY_DIR.mkdir(parents=True, exist_ok=True)
    with _path(job.job_id).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    await job.send_progress(current, total, label=payload["label"])


def read(job_id: str) -> list[dict]:
    path = _path(job_id)
    if not path.exists():
        return []
    # Writer emits at most a few hundred bounded stage/round records per task.
    lines = path.read_text(encoding="utf-8").splitlines()
    records = []
    for line in lines[-600:]:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A concurrent append may not have reached its final newline yet.
    return records
