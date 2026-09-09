"""Trusted child entrypoint for one Studio plan; it never recovers the Web registry."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

from src.utils.redaction import redact_secrets
from src.web.jobs import Job, JobCancellationConfirmed
from src.web.services.studio import run


class WorkerJob(Job):
    stop_file: Path

    def is_cancelled(self) -> bool:
        return self.stop_file.exists()


def main():
    job_id, directory = sys.argv[1:]
    if not re.fullmatch(r"[0-9a-f]{64}", job_id):
        raise ValueError("invalid job id")
    directory = Path(directory)
    job = WorkerJob(job_id=job_id, name="studio")
    job.stop_file = directory / "stop"
    try:
        result = asyncio.run(run(job, plan=json.load(sys.stdin)))
        payload = {"result": result}
    except JobCancellationConfirmed:
        payload = {"cancelled": True}
    except Exception as exc:  # noqa: BLE001
        payload = {"error": redact_secrets(exc)}
    temporary = directory / "result.tmp"
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    temporary.replace(directory / "result.json")


if __name__ == "__main__":
    main()
