# GOAL10 56-Cell Factorization

## Frozen construction

The current executable protocol registers seven arms, in this exact order:

`A, B, P, L, C-L, C-M, C-S`

The CASE-B pairing registry supplies eight independent deterministic paired
scenario seeds:

`353982, 495498, 485140, 939400, 189911, 338804, 372834, 747110`

Therefore the registered scientific-cell count is:

`N_registered_arms x N_paired_scenario_seeds = 7 x 8 = 56`

This is not a `4 methods x 3 budgets x 8 scenarios` matrix.  `C-L`, `C-M`,
and `C-S` are three preregistered budget conditions of the same J runtime
method, while A and P have no adaptive budget and B carries a diagnostic-only
medium label.  The budget conditions are attached to arm definitions; they
are not a separate Cartesian multiplier.

All seven arms within one scenario share the same physical/control instance.
The statistical unit remains the complete `paired scenario-seed`, not an
individual evaluation episode.  The 20 evaluation episodes are repeated
measurements inside one trained scenario replicate.

## Factor states

| Arm | Method identity | Scientific meaning | Budget | Type | Frozen status |
| --- | --- | --- | --- | --- | --- |
| `A` | `S_REWARD_ONLY_R2` | reward-oriented matched baseline | none | control | `IMPLEMENTED_NOT_AUTHORIZED` |
| `B` | `B_COST_CRITIC_ONLY_R2` | registered disconnected joint Cost model diagnostic arm | MEDIUM_Q75 = 0.013727650777184621 | control | `IMPLEMENTED_NOT_AUTHORIZED` |
| `P` | `P_FIXED_PENALTY_R1` | fixed penalty without adaptive dual learning | none | control | `IMPLEMENTED_ENGINEERING_VALIDATION_REQUIRED` |
| `L` | `L_LOCAL_COST_LAGRANGIAN_R1` | local Cost Critics plus global adaptive Lagrangian | MEDIUM_Q75 = 0.013727650777184621 | control | `IMPLEMENTED_ENGINEERING_VALIDATION_REQUIRED` |
| `C-L` | `J_JOINT_COST_LAGRANGIAN_R2` | principal joint CostMixer method at loose budget | LOOSE_Q90 = 0.015949705983880465 | constrained | `IMPLEMENTED_R2_SEMANTICS_NOT_AUTHORIZED` |
| `C-M` | `J_JOINT_COST_LAGRANGIAN_R2` | principal joint CostMixer method at medium budget | MEDIUM_Q75 = 0.013727650777184621 | constrained | `IMPLEMENTED_R2_SEMANTICS_NOT_AUTHORIZED` |
| `C-S` | `J_JOINT_COST_LAGRANGIAN_R2` | principal joint CostMixer method at strict budget | STRICT_Q50 = 0.011834185305501338 | constrained | `IMPLEMENTED_R2_SEMANTICS_NOT_AUTHORIZED` |

The four role-level identities required by the Goal10 contract are therefore:

* S: `A -> S_REWARD_ONLY_R2 -> S0_REWARD_ONLY`.
* P: `P -> P_FIXED_PENALTY_R1`, with `eta=0.1`.
* L: `L -> L_LOCAL_COST_LAGRANGIAN_R1`, with
  `ARITHMETIC_MEAN_SYSTEM_RETURN_ESTIMATORS_V1`.
* J: `C-L/C-M/C-S -> J_JOINT_COST_LAGRANGIAN_R2`, with loose, medium, and
  strict episode-start budgets.

## Budget factor

The selected, immutable Goal09 budget values are:

* `STRICT_Q50 = 0.011834185305501338`
* `MEDIUM_Q75 = 0.013727650777184621`
* `LOOSE_Q90 = 0.015949705983880465`

They satisfy `strict < medium < loose` at full stored precision.  No rounding
is used in a cell configuration.  A and P have `budget_label=NONE`; B has
`MEDIUM_Q75` only as `MEDIUM_DIAGNOSTIC_ONLY`; L uses `MEDIUM_Q75`; C-L/C-M/C-S
use `LOOSE_Q90/MEDIUM_Q75/STRICT_Q50` respectively.

## Pairing and training status

Every one of the `8` scenario seeds contributes all seven arms,
so the complete construction has `56` unique cells, zero
missing cells, and zero duplicate cell IDs.  Each cell is marked
`PLANNED_NOT_STARTED`.  No cell has a confirmation authorization, scientific
training step, checkpoint, or result record.

## Identity evidence

* Code commit: `4601b8585c58dbbbb2a43dc9a25312adfbf2f792`
* Source SHA: `b8e4c04faf342ee3d39b5dee793632064456b7f0e6a172c9092094c21a25f6b0`
* Protocol SHA: `2eddadd01f84b6735ffee29b7ca6a0c64977ee623e9b0c7f034a9ced3037ebbf`
* Method matrix SHA: `5b698cc8c66785a60c3d1b1c70c0d34a9535d8ea699cf92babfdc91c38d723b4`
* Budget freeze SHA: `78f43d3fdac2ee480e04d5a1cdc551174be2fccb697ade1756f506bc3c175514`
* Calibration manifest SHA: `6d321decec07142df4d6971691ae79b7315e63c7c45bca8e6907bc5fc9078cd7`
