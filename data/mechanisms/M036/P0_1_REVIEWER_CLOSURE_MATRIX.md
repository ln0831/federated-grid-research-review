# P0-1 Reviewer Closure Matrix

| Reviewer concern | Status | Evidence | Scientific consequence |
|---|---|---|---|
| `Jc <= d` was not evaluated | CLOSED | Transition-ordered MC returns, per-seed table, frozen-budget comparison and bootstrap CI | Result: `REALIZED_CONSTRAINT_SUPPORTED`; no formal guarantee |
| Cost Critic was not calibrated | CLOSED | Same-index online executed-action Qc versus H1/H3/MC, pooled and per-seed metrics | Characterization: `GOOD` |
| Safety gain may be a boundary-action artifact | CLOSED | Environment-bound-normalized A/C action occupancy at frozen thresholds | Result: `ACTION_SATURATION_NO_CONCERN` |
