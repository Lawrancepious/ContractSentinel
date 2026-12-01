# CUAD evaluation (2026-11-30T13:52:55+00:00)

Split `test`, 25 contracts, 41 clause types. Models: lite=`gemini-3.5-flash-lite`, standard=`gemini-3.6-flash`.

| Metric | Result |
|---|---|
| Contracts evaluated | 25 |
| Clause extraction F1 (span, micro) | 73.5% (P 83.8%, R 65.4%) |
| Clause extraction F1 (span, macro over types) | 51.5% |
| Clause detection F1 (presence only) | 79.1% |
| Quotes grounded in source text | 99.4% |
| Contracts extracted on Flash-Lite | 72.0% |
| LLM calls served by Flash-Lite | 97.4% |
| Rate-limit fallbacks | 17 |
| Avg. processing time per contract | 33.6 s |
| Failed contracts | 0 |

## Per clause type (span level)

Clause types with no gold spans and no predictions are omitted.

| Clause type | Support | False pos. | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Affiliate License-Licensee | 2 | 0 | 0.0% | 0.0% | 0.0% |
| Affiliate License-Licensor | 2 | 0 | 0.0% | 0.0% | 0.0% |
| Agreement Date | 24 | 0 | 100.0% | 79.2% | 88.4% |
| Anti-Assignment | 16 | 0 | 100.0% | 100.0% | 100.0% |
| Audit Rights | 8 | 3 | 62.5% | 62.5% | 62.5% |
| Cap On Liability | 7 | 2 | 33.3% | 14.3% | 20.0% |
| Change Of Control | 7 | 2 | 50.0% | 28.6% | 36.4% |
| Competitive Restriction Exception | 4 | 1 | 50.0% | 25.0% | 33.3% |
| Covenant Not To Sue | 7 | 0 | 0.0% | 0.0% | 0.0% |
| Document Name | 25 | 1 | 96.0% | 96.0% | 96.0% |
| Effective Date | 16 | 5 | 73.7% | 87.5% | 80.0% |
| Exclusivity | 8 | 2 | 60.0% | 37.5% | 46.2% |
| Expiration Date | 16 | 3 | 76.9% | 62.5% | 69.0% |
| Governing Law | 20 | 1 | 95.2% | 100.0% | 97.6% |
| Insurance | 10 | 1 | 87.5% | 70.0% | 77.8% |
| Ip Ownership Assignment | 6 | 0 | 100.0% | 33.3% | 50.0% |
| Irrevocable Or Perpetual License | 3 | 0 | 100.0% | 33.3% | 50.0% |
| Joint Ip Ownership | 2 | 0 | 100.0% | 100.0% | 100.0% |
| License Grant | 14 | 0 | 100.0% | 64.3% | 78.3% |
| Liquidated Damages | 3 | 0 | 0.0% | 0.0% | 0.0% |
| Minimum Commitment | 7 | 1 | 80.0% | 57.1% | 66.7% |
| Most Favored Nation | 1 | 0 | 0.0% | 0.0% | 0.0% |
| No-Solicit Of Customers | 2 | 0 | 100.0% | 50.0% | 66.7% |
| No-Solicit Of Employees | 2 | 0 | 100.0% | 100.0% | 100.0% |
| Non-Compete | 9 | 1 | 87.5% | 77.8% | 82.4% |
| Non-Disparagement | 5 | 0 | 100.0% | 20.0% | 33.3% |
| Non-Transferable License | 5 | 1 | 66.7% | 40.0% | 50.0% |
| Notice Period To Terminate Renewal | 2 | 4 | 33.3% | 100.0% | 50.0% |
| Parties | 25 | 0 | 100.0% | 100.0% | 100.0% |
| Post-Termination Services | 7 | 2 | 33.3% | 14.3% | 20.0% |
| Renewal Term | 5 | 0 | 100.0% | 100.0% | 100.0% |
| Revenue/Profit Sharing | 8 | 1 | 66.7% | 25.0% | 36.4% |
| Rofr/Rofo/Rofn | 6 | 0 | 100.0% | 66.7% | 80.0% |
| Termination For Convenience | 6 | 3 | 57.1% | 66.7% | 61.5% |
| Third Party Beneficiary | 3 | 4 | 20.0% | 33.3% | 25.0% |
| Uncapped Liability | 1 | 0 | 0.0% | 0.0% | 0.0% |
| Volume Restriction | 6 | 0 | 0.0% | 0.0% | 0.0% |
| Warranty Duration | 1 | 0 | 0.0% | 0.0% | 0.0% |
