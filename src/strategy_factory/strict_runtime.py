"""Mandatory OS confinement for explicitly requested strict strategy execution.

This is a trusted local operator boundary, not a remote attestation service. A
successful probe is engineering evidence; it does not certify research data or
grant promotion authority. Unsupported hosts and denied sandbox setup fail closed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import sysconfig
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil


class StrictRuntimeError(RuntimeError):
    """The requested isolated execution could not be enforced."""


@dataclass(frozen=True, slots=True)
class StrictRuntimePolicy:
    """Explicit operational limits; none are inferred from research results."""

    wall_seconds: float
    cpu_seconds: int
    memory_bytes: int
    output_bytes: int
    file_bytes: int
    open_files: int
    hash_seed: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.wall_seconds, bool)
            or not isinstance(self.wall_seconds, (float, int))
            or not math.isfinite(self.wall_seconds)
            or self.wall_seconds <= 0
        ):
            raise StrictRuntimeError("wall_seconds must be finite and positive")
        for name in ("cpu_seconds", "memory_bytes", "output_bytes", "file_bytes", "open_files"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise StrictRuntimeError(f"{name} must be an explicit positive integer")
        if type(self.hash_seed) is not int or not 0 <= self.hash_seed <= 2**32 - 1:
            raise StrictRuntimeError("hash_seed must be an explicit uint32 integer")

    def to_dict(self) -> dict:
        return {"schema_version": "quantfactory.strict-runtime-policy.v1", **asdict(self)}

    @property
    def policy_hash(self) -> str:
        return _hash(self.to_dict())


def _hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _runtime_roots() -> tuple[Path, ...]:
    # Never execute site.py/.pth or mount the working tree into the child. The
    # selected environment is an operator-controlled dependency trust root.
    return tuple(dict.fromkeys(Path(p).resolve() for p in (sys.prefix, sys.base_prefix)))


def _profile(temp_dir: Path) -> str:
    paths = [
        *_runtime_roots(),
        Path("/System/Library"),
        Path("/usr/lib"),
        Path("/Library/Apple/System/Library"),
        Path("/private/var/db/dyld"),
        temp_dir.resolve(),
    ]
    reads = "\n".join(f"    (subpath {json.dumps(str(path))})" for path in paths)
    executable = str(Path(sys.executable).resolve())
    return f"""(version 1)
(deny default)
(allow process-exec (literal {json.dumps(executable)}))
(allow sysctl-read)
(allow mach-lookup)
(allow file-read*
{reads}
    (literal "/")
    (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random"))
(allow file-write* (subpath {json.dumps(str(temp_dir.resolve()))}) (literal "/dev/null"))
"""


def _bootstrap(source: str, policy: StrictRuntimePolicy) -> str:
    libraries = list(
        dict.fromkeys(
            str(Path(sysconfig.get_path(name, vars=variables)).resolve())
            for variables in (None, {"base": sys.base_prefix, "platbase": sys.base_prefix})
            for name in ("purelib", "platlib")
        )
    )
    if any(
        not any(Path(path).is_relative_to(root) for root in _runtime_roots()) for path in libraries
    ):
        raise StrictRuntimeError("dependency path falls outside declared runtime trust roots")
    # Limits precede numpy/pandas imports and generated code. A failed limit
    # setup is an error, never a best-effort fallback. macOS does not enforce a
    # configurable RLIMIT_AS; the parent monitors RSS separately and kills the
    # worker on breach. This is not a hard kernel memory-allocation quota.
    limits = {
        "RLIMIT_CPU": policy.cpu_seconds,
        "RLIMIT_FSIZE": policy.file_bytes,
        "RLIMIT_NOFILE": policy.open_files,
    }
    return (
        "import sys, resource\n"
        f"sys.path.extend({libraries!r})\n"
        f"for name, value in {limits!r}.items():\n"
        "    kind = getattr(resource, name)\n"
        "    soft, hard = resource.getrlimit(kind)\n"
        "    limit = value if hard == resource.RLIM_INFINITY else min(value, hard)\n"
        "    resource.setrlimit(kind, (limit, limit))\n" + source
    )


def strict_command(temp_dir: Path, source: str, policy: StrictRuntimePolicy) -> list[str]:
    """Construct the only supported strict backend, with no unconfined fallback."""
    sandbox = Path("/usr/bin/sandbox-exec")
    if sys.platform != "darwin" or not sandbox.is_file():
        raise StrictRuntimeError("strict OS confinement is unavailable on this host")
    for root in _runtime_roots():
        if root == Path("/") or root == Path.home().resolve():
            raise StrictRuntimeError("runtime trust root is too broad")
    return [
        str(sandbox),
        "-p",
        _profile(temp_dir),
        str(Path(sys.executable).resolve()),
        # -I ignores PYTHONHASHSEED. A completely replaced environment together
        # with -P/-s/-S keeps cwd/user/site hooks out while honoring the signed
        # hash seed, so set iteration is repeatable across decision workers.
        "-P",
        "-s",
        "-S",
        "-c",
        _bootstrap(source, policy),
    ]


def _kill(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_strict_child(
    temp_dir: Path,
    source: str,
    *,
    input_bytes: bytes | None,
    policy: StrictRuntimePolicy,
) -> subprocess.CompletedProcess[bytes]:
    """Bound input/output, wall time and the process group, including pipe stalls."""
    if type(policy) is not StrictRuntimePolicy:
        raise StrictRuntimeError("an explicit StrictRuntimePolicy is required")
    command = strict_command(temp_dir, source, policy)
    environment = {
        "PYTHONHASHSEED": str(policy.hash_seed),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    output = {"stdout": bytearray(), "stderr": bytearray()}
    pending = memoryview(input_bytes or b"")
    deadline = time.monotonic() + policy.wall_seconds
    with (
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=temp_dir,
            env=environment,
            start_new_session=True,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        assert (
            process.stdin is not None and process.stdout is not None and process.stderr is not None
        )
        for stream, name in ((process.stdout, "stdout"), (process.stderr, "stderr")):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, name)
        os.set_blocking(process.stdin.fileno(), False)
        if pending:
            selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
        else:
            process.stdin.close()
        try:
            while selector.get_map() or process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise StrictRuntimeError("strict strategy wall-clock limit exceeded")
                try:
                    if psutil.Process(process.pid).memory_info().rss > policy.memory_bytes:
                        raise StrictRuntimeError("strict strategy resident-memory limit exceeded")
                except psutil.NoSuchProcess:
                    pass
                for key, _ in selector.select(min(remaining, 0.05)):
                    if key.data == "stdin":
                        try:
                            written = os.write(key.fd, pending[:65536])
                            pending = pending[written:]
                        except BrokenPipeError:
                            pending = memoryview(b"")
                        if not pending:
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                    else:
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        output[key.data].extend(chunk)
                        if sum(len(part) for part in output.values()) > policy.output_bytes:
                            raise StrictRuntimeError("strict strategy output limit exceeded")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StrictRuntimeError("strict strategy wall-clock limit exceeded")
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise StrictRuntimeError("strict strategy wall-clock limit exceeded") from exc
        except BaseException:
            _kill(process)
            raise
    return subprocess.CompletedProcess(
        command, process.returncode, bytes(output["stdout"]), bytes(output["stderr"])
    )
