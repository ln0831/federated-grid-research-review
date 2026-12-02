# Connected partition A: five final-200 development endpoints

One training seed (689509), same frozen source/runtime/scenes and 200 × 96 budget. This is development screening, not statistical confirmation. Independent holdout remains sealed.

| Candidate | Violation % | Mean magnitude pu | Loss MW | Device ΔQ Mvar/episode | Severe frequency | PF failures |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 1.773897 | 0.00004184 | 0.23384924 | 93.5383 | 0.00000000 | 0.0 |
| S1 | 0.943627 | 0.00001675 | 0.24820783 | 116.9021 | 0.00000000 | 0.0 |
| P1_D0 | 2.841605 | 0.00010618 | 0.23360317 | 247.1574 | 0.00000000 | 0.0 |
| P1_D6 | 2.074142 | 0.00006476 | 0.22509066 | 167.3128 | 0.00000000 | 0.0 |
| P1_D5 | 2.406556 | 0.00008453 | 0.24120460 | 281.7337 | 0.00000000 | 0.0 |

Development recommendation: P1_D6. No candidate has been frozen by this report.
Loss cap relative to D0: 0.24528333 MW. PF failures and severe violation frequency may not worsen.

- P1_D5: eligible. Violation Δ -0.435049 percentage points; loss Δ 3.2540%; device ΔQ Δ 13.9896%.
- P1_D6: eligible. Violation Δ -0.767463 percentage points; loss Δ -3.6440%; device ΔQ Δ -32.3052%.

Accepted production budget: 96,000 transitions total. Intentional engineering fault overhead: 38 discarded transitions and 32 update events, outside accepted budgets. Observed real execution interruption overhead is separately recorded in COMPARISON.json; unflushed operations are unknown. Historical incomplete attempts and failed tails remain preserved. Full optimizer counts, receipts, source/runtime checks, and checkpoint hashes are in COMPARISON.json.
