# Final200 descriptive diagnostic summary

Endpoint: ordinary final200 after prescribed federation, unchanged development10 only. Historical references are clearly labeled; they are not current-source reruns.
Selection is copied from the frozen selector, not rerun or modified. No training scalars, checkpoint bytes, old20, or sealed20 were read. No model/environment was run.

Frozen selector winner: None; no candidate passes: True.

|Cell|Violation %|Magnitude pu|Loss MW|Executed ΔQ|Rate-limit /episode|DSTATCOM12 midday Q Mvar|Action ≥.95 %|
|---|---:|---:|---:|---:|---:|---:|---:|
|new/P1_D6|2.07414216|6.4756912e-05|0.225090661|167.312764|176.8|-0.10911907|0|
|new/P1_D6_AG025|2.35906863|6.99580669e-05|0.228061281|180.109492|232.7|-0.152031075|0|
|new/P1_D6_ALR05|2.19056373|5.77844772e-05|0.231319392|153.756285|187.8|-0.128966464|0|
|new/S1_ALR05|0.902267157|1.58203777e-05|0.24969037|131.998998|212.6|-0.203547835|0|
|historical/S0|1.77389706|4.18413739e-05|0.233849242|93.538316|92.5|-0.219982415|0|
|historical/S1|0.943627451|1.67492463e-05|0.248207828|116.902067|128.2|-0.224648518|0|
|historical/P1_D0|2.84160539|0.000106177267|0.233603167|247.157374|481.6|-0.187479156|0|
|historical/P1_D6|2.07414216|6.4756912e-05|0.225090661|167.312764|176.8|-0.10911907|0|

Interpretation boundaries:
- These are associations. A zero-violation area does not prove its reactive actions are unnecessary; network coupling and losses remain relevant.
- Midday means steps25–72. Negative Q is absorption; positive absorbed-Q statistics count max(−Q,0).
- Area frequency/magnitude denominators use that area’s bus count; contribution columns use all68 buses. Magnitude excludes PF-failed steps and gives its denominator.
- When low and high voltage coexist in a step, area violation directions are not identifiable from aggregate telemetry and remain marked unknown.
- Per-area rate-limit counts are reconstructed only when no clipping/projection/fallback intervenes and the candidate counts match saved telemetry at every step. Otherwise the all-step area count is null and covered subsets are explicit.
- Near-boundary action counts are separate from execution rate-limit activity.
- CSVs include every physical metric, tail-quarter and worst-scene metrics, all four areas, all19 devices, saturation distributions, and four daily time blocks.
- Script diagnostic tolerances apply only to arithmetic consistency checks, never performance selection gates.
