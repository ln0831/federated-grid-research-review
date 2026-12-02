# P0 GNN Factorial Execution Report

## A. Identity

- Protocol SHA256: `eb67e0ae58a2af24c8db836e536991a9d5671ba28d0dd93d4259a7085ac5f155`
- Carrier: `SAFE_RL_FORMAL_R1 baseline A`
- Safety mode: metrics only
- Federation: `personalized_dynamic_topomatch_t200_f070_actor_gate`, Actor `l2/l3` only

## B. Preregistration compliance

All 32 frozen cells completed in the preregistered order. The eight paired training seeds, 20 shared scientific evaluation seeds, primary metric, 100,000-resample paired-block bootstrap, and exact 256-assignment sign-flip calculation were unchanged.

## C. Fairness

Bus OFF/ON both retain 6,752 encoder parameters and a 32-D output. Mixer OFF/ON contain 37,924 and 38,180 parameters respectively; the preregistered 256-parameter (0.671%) residual capacity difference remains.

## D. Matrix completion

`32/32` training complete, evaluation complete, and independently verified; active runtime failures: `0`.

## E. Primary arm results

Lower is better. G0=0.0529316023284, G1=0.0552830116422, G2=0.0524184283088, G3=0.0562241498162.

## F. Bus-GCN main effect

Mean=0.00307856541054, 95% CI=[-0.000266639859069, 0.007275390625], beneficial seeds=3/8, exact p=0.171875. Classification: **NOT_SUPPORTED**.

## G. Topology-Mixer main effect

Mean=0.000213982077206, 95% CI=[-0.00184593051088, 0.00280235140931], beneficial seeds=5/8, exact p=0.890625. Classification: **INCONCLUSIVE**.

## H. Interaction

Mean=0.00145431219363, 95% CI=[-0.00583926930147, 0.00957414215686]. Classification: **INCONCLUSIVE**.

## I. Secondary outcomes

Secondary metric factorial contrasts are preserved per seed in `P0_GNN_FACTORIAL_EFFECTS_BY_SEED.csv`; they are descriptive and do not replace the primary gate.

## J. Graph diagnostics

Training-path internal branch statistics were not available without adding instrumentation to the frozen scientific path and are therefore recorded as `NOT_AVAILABLE`. Physical topology and finite-status identities were captured per cell.

## K. Capacity confound

The Mixer ON arms retain 256 more parameters. Results are not post-hoc corrected for capacity and cannot be attributed to topology alone without this limitation.

## L. Runtime/complexity telemetry

Per-cell training wall time, evaluation CPU latency, online parameter count, and serialized checkpoint size are in `P0_GNN_ARM_RESULTS_BY_SEED.csv`. Peak memory was not available without changing the execution path.

## M. Reviewer closure

See `P0_GNN_REVIEWER_CLOSURE.md`.

## N. Manuscript implication

`DUAL_SCALE_I1 = PARTIAL` under the frozen downgrade logic. Draft V1 was not modified; the future Draft V2 must apply the corresponding preregistered downgrade/upgrade rule.

## O. Scientific boundary

This is paired case69 static-topology attribution evidence. It does not establish universal GNN superiority, state of the art, firstness, guaranteed topology benefit, or exact capacity matching.

## Descriptive pairwise primary contrasts

- G1_minus_G0: 0.00235140931373
- G2_minus_G0: -0.000513174019608
- G3_minus_G0: 0.00329254748775
- G3_minus_G1: 0.00094113817402
- G3_minus_G2: 0.00380572150735
