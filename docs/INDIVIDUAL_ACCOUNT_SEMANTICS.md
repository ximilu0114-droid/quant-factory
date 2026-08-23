# Mainland Individual A-Share Account Semantics

QuantFactory targets an ordinary mainland individual cash account. The broker app and
linked bank card do not change statutory exchange or dividend-tax rules; the actual
broker commission agreement remains a per-campaign input.

## Confirmed Dividend-Tax Rules

For record dates on or after 2015-09-08, the
[official tax notice](https://www.chinatax.gov.cn/n810341/n810755/c1797427/content.html)
sets the effective personal dividend tax at 20% for holdings of one month or less,
10% for more than one month through one year, and 0% after one year. For holdings of
one year or less, the issuer does not withhold at distribution; tax is calculated when
shares are transferred and collected from the cash account.

The [CSRC/ChinaClear FAQ](https://www.csrc.gov.cn/shenzhen/c105614/c1575308/content.shtml)
also establishes that:

- holding periods use natural months/years and end on the day before transfer;
- multiple acquisitions are disposed of FIFO, using end-of-day net share changes;
- taxable stock dividends use par value as income, while capital-reserve conversions
  are not dividend income;
- deferred tax can exceed the cash dividend and may require additional account cash.

## Tushare Mapping and Limits

The [Tushare `dividend` contract](https://tushare.pro/document/2?doc_id=103) labels
`cash_div_tax` as pre-tax cash per share and `cash_div` as after-tax cash per share;
it separately exposes `stk_bo_rate`, `stk_co_rate`, record/ex/pay dates, and the stock
listing date. The after-tax field is not an investor-specific answer because the
actual rate depends on that account's FIFO lots and future sale date. Tushare also
does not provide the account's historical withholding ledger, an immutable provider
revision stream, or a documented response-completeness cap.

## Current Gate

The runner supports a fully explicit cash/share entitlement schedule and exact T+1
accounting, but it does not yet infer an individual tax schedule from Tushare rows.
The factor-derived receivable mode remains a DEMO approximation. `RESEARCH` must stay
blocked until a manifest-bound event has unambiguous dates and terms, FIFO lots and
deferred tax are replayed, taxable stock-dividend par value is sourced, insufficient
cash is handled explicitly, and gold cases are checked against an actual broker or
ChinaClear statement. A fixed tax percentage is not an acceptable substitute.
