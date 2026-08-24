# Security Policy

## Supported Version

Security fixes are applied to the latest commit on `main`. Older snapshots and
exported research bundles are immutable evidence and are not patched in place.

## Reporting a Vulnerability

Use GitHub's private vulnerability reporting under **Security → Advisories →
Report a vulnerability**. Do not publish exploit details, credentials, local
paths, data samples, or account information in a public issue. If private
reporting is unavailable, open a minimal issue asking the maintainer for a
private contact channel.

Include the affected commit, reproduction steps, impact, and whether the issue
can expose local market data, strategy artifacts, reports, or signing keys.

## Local-Only Boundary

The Web UI must bind only to `127.0.0.1`, `localhost`, or `::1`. QuantFactory
does not connect to a broker or submit live orders. Never commit `.env`, API
tokens, private keys, raw Tushare responses, Qlib stores, reports, or logs.
