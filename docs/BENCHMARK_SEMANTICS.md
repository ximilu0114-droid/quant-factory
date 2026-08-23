# Benchmark Semantics Evidence

`index_daily` proves captured provider levels, not whether a code represents a price,
gross-total-return, or net-total-return index. QuantFactory therefore has no default
benchmark and does not infer dividend treatment from a code.

## Evidence Package

Create a private, owner-controlled directory containing `evidence.json` and exactly
three declared artifacts:

- `methodology`: the issuer's methodology or factsheet;
- `provider_mapping`: evidence mapping the Tushare code to the official index;
- `reference_series`: an independently obtained official level series covering every
  authorized SSE session.

Each file is read without following symlinks and bound by SHA-256. The attestation step
never downloads a `source_uri`; owner approval must still confirm the source and document
meaning. The production capture command below downloads only fixed HTTPS endpoints from
CSI and Tushare, denies redirects, stores the exact CSI JSON response, and publishes the
directory create-only. A manually assembled package may use the following manifest:

```json
{
  "schema_version": "quantfactory.benchmark-semantics-evidence.v1",
  "provider_index_code": "000300.SH",
  "official_index_code": "000300",
  "official_index_name": "沪深300指数",
  "issuer": "中证指数有限公司",
  "return_basis": "PRICE_INDEX",
  "dividend_treatment": "NOT_REINVESTED",
  "artifacts": {
    "methodology": {
      "relative_path": "000300-methodology.pdf",
      "sha256": "<64 lowercase hex characters>",
      "source_uri": "https://official.example/methodology.pdf"
    },
    "provider_mapping": {
      "relative_path": "provider-mapping.html",
      "sha256": "<64 lowercase hex characters>",
      "source_uri": "https://provider.example/index_daily"
    },
    "reference_series": {
      "relative_path": "official-levels.csv",
      "sha256": "<64 lowercase hex characters>",
      "source_uri": "https://official.example/levels.csv"
    }
  }
}
```

Supported pairs are `PRICE_INDEX`/`NOT_REINVESTED`,
`GROSS_TOTAL_RETURN_INDEX`/`GROSS_REINVESTED`, and
`NET_TOTAL_RETURN_INDEX`/`NET_REINVESTED`. A manual CSV uses the exact schema:

```csv
official_index_code,trade_date,close
000300,2024-01-02,3386.35
```

The automated CSI capture instead preserves the issuer's JSON object with exact top-level
`code/msg/data/success` fields and validates each row's `tradeDate/indexCode/close`.
For either format, dates must be unique, strictly increasing, and exactly equal to the
sealed benchmark's SSE sessions. Levels must be finite and positive. The caller must
explicitly choose a maximum point error; there is intentionally no platform default.

## CLI Use and Trust Label

```bash
conda run -n quant_factory python -B -m cli.data capture-benchmark-evidence \
  --data-snapshot dev-csi300-2023-2024 \
  --start 2023-01-02 --end 2024-12-31 \
  --benchmark-index 000300.SH \
  --output .cache/csi300-price-evidence \
  --data-audit-ledger logs/data_access.sqlite3

conda run -n quant_factory python -B -m cli.data verify-benchmark-evidence \
  --data-snapshot dev-csi300-2023-2024 \
  --start 2023-01-02 --end 2024-12-31 \
  --benchmark-index 000300.SH \
  --evidence .cache/csi300-price-evidence \
  --max-absolute-error <owner-selected-point-tolerance> \
  --owner-approval data/protocols/decisions/benchmark-000300-price-v1.json \
  --data-audit-ledger logs/data_access.sqlite3

conda run -n quant_factory python -B -m cli.backtest run \
  --strategy double_ma --start 2024-01-02 --end 2024-12-31 \
  --data-snapshot dev-csi300-2023-2024 --benchmark-index 000300.SH \
  --benchmark-semantics-evidence .cache/csi300-price-evidence \
  --benchmark-max-absolute-error 0.0051 \
  --benchmark-owner-approval data/protocols/decisions/benchmark-000300-price-v1.json \
  --html
```

The fixed automatic mappings are `000300.SH → 000300` as `PRICE_INDEX` and
`H00300.CSI → H00300` as `GROSS_TOTAL_RETURN_INDEX`, based on the
[CSI 300 factsheet](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300factsheet.pdf),
[CSI official level endpoint](https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000300&startDate=20240102&endDate=20240105),
and [Tushare index_daily documentation](https://tushare.pro/document/2?doc_id=95).
The command reports the observed maximum point difference but does not turn that number
into an accepted tolerance. `verify-benchmark-evidence` requires that tolerance explicitly
and emits the evidence-bound diagnostics; its output remains `DEMO` and is not a signed
owner approval unless `--owner-approval` is supplied. That record must bind the exact
attestation/evidence hashes, semantics and tolerance. It is content-hashed and replayable,
but explicitly unauthenticated; it is not a role-separated signature and cannot unlock
`RESEARCH` by itself.

On 2026-08-17 the repository owner approved `000300.SH → 沪深300价格指数`, with no
dividend reinvestment and a maximum absolute point difference of `0.0051`, for semantics
mapping and tolerance only. The bound approval hash is
`0244e8ca36a4301c684caa6d7073808830f83d09ff6ab47e158d2167f8f52031`.
Artifact backtests copy this exact approval object into the execution-recipe benchmark
inventory; full clean strategy replay revalidates it and passes the copied path back to the
benchmark gate. It does not choose the benchmark for every future campaign.
The 2026-08-17 clean-venv checkpoint reproduced the exact execution recipe and result
fingerprint with this approval bound (`report_hash=e97bb96d…6d0cd53`, `status=PASSED`).

M6 `orchestrate` accepts the same two evidence arguments. A successful comparison is
reported as `EVIDENCE_BOUND_SEMANTICS_MATCHED`, or `DEMO_SEMANTICS_OWNER_CONFIRMED`
when the exact decision record is also bound. Neither establishes historical
`available_at`, provider completeness, or a campaign-specific benchmark selection, and
neither can unlock `RESEARCH` by itself.
