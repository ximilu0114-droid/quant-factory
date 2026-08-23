"""Frozen public execution defaults for the local research platform.

Version 1 is deliberately conservative: uncertain ST state blocks execution
and factor-only company actions fail closed.  Callers may opt into explicitly
labeled DEMO approximations, but changing these defaults requires a new schema
version and a new contract hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

CORE_EXECUTION_CONTRACT_VERSION = "quantfactory.core-execution.v1"


@dataclass(frozen=True, slots=True)
class CoreExecutionContract:
    schema_version: str = CORE_EXECUTION_CONTRACT_VERSION
    execution_time: str = "next_open"
    signal_time: str = "close"
    signal_price: str = "adjusted"
    corporate_action_mode: str = "strict"
    unknown_st_policy: str = "block"
    commission_rate: float = 0.00015
    commission_min: float = 5.0
    stamp_tax_mode: str = "historical"
    transfer_fee_mode: str = "historical"
    slippage_rate: float = 0.001
    impact_rate: float = 0.0
    volume_participation: float = 0.10
    volume_reference: str = "previous_day"
    trade_unit: int = 100
    max_stale_mark_sessions: int = 20

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def contract_hash(self) -> str:
        encoded = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


CORE_EXECUTION_CONTRACT = CoreExecutionContract()


__all__ = [
    "CORE_EXECUTION_CONTRACT",
    "CORE_EXECUTION_CONTRACT_VERSION",
    "CoreExecutionContract",
]
