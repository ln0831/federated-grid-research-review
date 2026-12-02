# Safe RL Goal04E Cost Value Revision Report

## 1. Goal04D Evidence

Goal04D identified `BOOTSTRAP_DOMINATED_TD_TARGET_MISALIGNMENT_WITH_FINITE_HORIZON_MC_RETURN`: Bellman MAE/RMSE were 0.002148/0.005281 while MC Pearson/Spearman were -0.336434/-0.247874. The baseline bootstrap-dominance ratio was 4.092086. Goal04E is development-only and does not convert this evidence into a safety-performance claim.

## 2. Frozen Factorial Design

| Cell | Cost observation | Cost target | n |
|---|---|---|---:|
| R0 | time-blind | 1-step TD | 1 |
| R1 | episode-position tau | 1-step TD | 1 |
| R2 | time-blind | n-step TD | 3 |
| R3 | episode-position tau | n-step TD | 3 |

All cells used development training seed 111, calibration seed 112, 8 epochs x 96 steps, the same calibration transitions, CPU execution, and checkpoints 1/3/5/8. The design was preregistered before results in `SAFE_RL_GOAL_04E_FACTORIAL_DESIGN.md`.

## 3. Time Effect

At epoch 8, R0 to R1 changed Pearson -0.102225558 to 0.315308917, Spearman -0.021486653 to 0.459122291, severe margin 0.000004590 to 0.005053277, and last-10 absolute bias 0.035215114 to 0.015230903. Time context improved ranking and late-horizon bias, but R1 failed the frozen full gate because its epoch-8 predicted/realized mean scale ratio was below 0.01.

## 4. Target Effect

R2 changed Pearson to 0.239629237, Spearman to 0.273170252, severe margin to 0.004041801, MAE/RMSE to 0.010761897/0.012301721, and bootstrap dominance to 1.476312410. It passed every frozen check at epochs 5 and 8 and reduced bootstrap dominance from the Goal04D baseline 4.092086 to 1.476312410.

## 5. Interaction

R3 reached Pearson/Spearman 0.330327267/0.298726026. The factorial interaction at epoch 8 was Pearson -0.326836445, Spearman -0.455053170, and severe margin -0.003590330. R3 did not dominate R2 across all frozen ranking, error, and bias metrics, so the preregistered minimum-complexity rule selected R2.

## 6. Local-Agent Behavior

R2 epoch-8 local Pearson/Spearman values were: Agent 1 0.311784816/0.445743361; Agent 2 0.292090918/0.312154125; Agent 3 0.216816287/-0.008548545; Agent 4 -0.308779726/-0.331760505. Agent 4 remains inverted, so local heterogeneity is a remaining diagnostic limitation.

## 7. Mixer and GAT

R2 GAT/MLP effective standard-deviation ratio was 0.000642885. The joint Pearson 0.239629237 was below the local-sum Pearson 0.309798427, but not by the preregistered degradation margin of 0.10; `mixer_ranking_degradation=false`. GAT contribution remains negligible and was recorded rather than changed.

## 8. Scale and Stability

R2 predicted/realized means were 0.031181007/0.024891905; predicted standard deviation was 0.006683120; negative-Q fraction was 0.000000000. No NaN/Inf was found. The scale gate was usable at both late checkpoints.

## 9. Selected Development Architecture

Selected model: `TIME_BLIND_NSTEP_3` (R2), with unchanged R1 residual-free Cost Critic architecture, Cost GraphMixer, Global Bus-GCN, Safety Cost, reward path, Actor information set, and federation semantics. Only the controlled Cost target horizon is selected for later development.

## 10. Lagrangian Smoke

The one-epoch development smoke loaded the R2 epoch-8 Cost checkpoint. Lambda moved from 0.100000001 to 0.107951365 in the correct direction; the Actor safety gradient was finite and nonzero; actions were finite; saturation fraction was 0.000548246; no policy collapse occurred.

## 11. Remaining Blockers

- Agent 4 local cost ranking remains negative.
- Effective GAT contribution remains negligible.
- The selected n=3 value is development-only and has not received long-horizon or multi-seed formal validation.
- Formal constraint budget d and formal seeds remain unselected.
- No safety improvement or formal safety guarantee has been established.

## 12. Scientific Boundary

Root-cause resolution: `TARGET_HORIZON_DOMINANT`. This Goal establishes engineering recovery of Cost risk direction and Lagrangian-path compatibility only. It does not run E100, select formal d/seeds, update paper claims, validate safety improvement, or provide a formal safety guarantee.
