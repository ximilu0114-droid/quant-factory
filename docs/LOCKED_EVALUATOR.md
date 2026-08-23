# Locked-OOS Evaluator Boundary

The locked evaluator is a separate trust domain, not another backtest CLI mode. Its
machine account owns the LOCKED filesystem, audit database, evaluator private key, and
one-time credential state. The research/optimization process must have no OS permission
to those resources.

## One-Time Protocol

1. `LockedVaultAdmin` reserves and seals metadata only. It deliberately has no read or
   evaluate method.
2. The research owner signs a `LockedEvaluationRequest`. It binds candidate, protocol,
   snapshot, exact window, vault manifest, candidate package, decision policy, evaluator
   identity/environment, expiry, and the hash of a random one-time credential.
3. `LockedEvaluatorService.register()` requires the matching sealed reservation, verifies
   the owner signature, checks the complete read-only tree against the manifest, and stores
   the vault path only inside the evaluator-owned database.
4. `evaluate()` atomically consumes the credential before opening a market object. One
   SQLite claim wins under concurrency; adapter failure or data tampering produces a signed
   `FAILED` receipt and permanently prevents retry.
5. A `PASSED` receipt is Ed25519-signed and path-free. Candidate lifecycle promotion derives
   its four evidence hashes from that verified receipt; callers can no longer submit four
   arbitrary hashes through the evidence-binding helper.

## Frozen Strategy Entry

`LockedStrategyPackage` freezes the candidate/freeze identity, `StrategyArtifact`, constructor
parameters, protocol/snapshot/window, warm-up, universe, benchmark, cash, the complete
`CostConfig`, signal/action policies, stale-mark limit, risk-free rate, and annualization basis.
`LockedDecisionPolicy` contains one or more owner-chosen metric comparisons and has no threshold
defaults. The owner request binds both hashes, and the evaluator receipt signs both hashes.

`LockedEvaluatorService.evaluate_frozen_strategy()` is the deployment entry. It requires the
vault to be exactly one read-only sealed snapshot tree, then reuses `FileFeatureExchange` and
`DailyBacktestRunner`. Strategy code receives only its causal history frame. Aggregate metrics
and evidence hashes may leave the evaluator; securities, dates, quotes, orders, and paths do not.
Any unresolved M1, benchmark, universe, suspension, limit, factor, ST, or corporate-action
semantics forces `BLOCKED` even when every numeric rule passes.

## Deployment Rules

- Run under a dedicated OS user or isolated VPS/container with no shared writable mounts.
- Mount the vault privately and read-only: directories `0500`, regular files `0400`, no
  symlinks or hard links. Keep the audit DB and private key outside the vault.
- Disable outbound network access during evaluation. Provision owner/evaluator public keys
  separately; never pass private keys or plaintext credentials on command lines.
- Export only signed request/receipt JSON and raw 32-byte public keys. Verify them on the
  research machine with:

```bash
python -B -m cli.locked_eval verify-chain \
  --signed-request request.json --owner-key-id research-owner \
  --owner-public-key owner.pub --receipt receipt.json \
  --evaluator-public-key evaluator.pub
```

`python -B scripts/locked_evaluator_smoke.py` exercises reservation, signature, wrong-token
deny, successful consumption, signed receipt, and retry denial using synthetic bytes.
`python -B scripts/locked_strategy_evaluator_smoke.py` additionally builds a synthetic sealed
Qlib snapshot, executes a frozen `StrategyArtifact` through the real Runner, and requires a
signed `BLOCKED` receipt plus permanent retry denial.

On 2026-08-17 the latter script also passed on the independent 2-core/3.6-GiB Linux VPS inside
a bubblewrap user/PID/network namespace. The wheel/runtime were read-only, outbound networking
was absent, HOME and `/tmp` were ephemeral, and the VPS/Mac backtest ledger hash was identical
(`de9e24b0…9bc51c5d9`). The temporary runtime was deleted after the check.

## Current Limitation

The access/receipt API and frozen `StrategyArtifact` to `DailyBacktestRunner` adapter are
implemented and have an independent-host deployment smoke. A formal campaign still needs its own
persistent evaluator instance, role-separated key custody, owner-sealed inputs, and accepted data
semantics. Current Tushare snapshot and benchmark semantics retain explicit research blockers.
Therefore no current candidate may claim `LOCKED_OOS_PASS`; the smoke is engineering evidence
only and never market-data or strategy evidence.
