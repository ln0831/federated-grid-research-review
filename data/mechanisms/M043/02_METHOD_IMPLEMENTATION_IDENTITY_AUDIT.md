# Method implementation identity audit

Authority: frozen execution identity and tensors, then executed source, then reconstruction reports, then V2. Source prefix below is `E:/Codex/case69_three_paper_p0_4_final_evidence_20260904/`. Hashes are in SOURCE_PROTECTION_BEFORE.json. Actual Safe source is `E:/Codex/case69_safe_rl_v1_code_20260821`; its env_69.py hash matches the P0-4 copy. No simulation was instantiated.

| Component | Verified implementation | V2 correction |
|---|---|---|
| Environment | source/env_69.py:278-280 attaches five open ties before partition; :61-152 zoning reads entire line catalog | Fixed energized topology does not imply fixed or energized-contiguous zoning |
| Action | source/q1_vvc_protocol.py:593 onward; normalized Q commands, capability/ramp actuator | Action is not physical MVAr; PV P is exogenous |
| Actor | source/networks.py LocalActor, l1/l2/l3 ReLU, mean/log-std heads; input o plus 32-dimensional z | Keep l1/heads private; three 512-wide hidden layers |
| Reward Critic | LocalCritic returns c_head and e_head, one component and one residual | NOT twin independent Q critics; no clipped-min double-Q claim |
| Reward joint value | source/train_gnn.py:2232 onward, Mixer(c)+sum(e) | Explicit component/residual equation |
| GraphMixer | source/networks_gnn.py:217-275, joint MLP + scalar sigmoid gate times ramped GAT scalar + context MLP | NOT nodewise convex blending; not monotonic QMIX |
| Bus encoder | source/global_bus_gnn_encoder.py:160-285 restores normalized P/Q/V; two graph layers; regional mean pooling | Used by both Actor and Critic; one global encoder |
| Cost model | source/safe_rl_cost_critic.py:167-173,248-258; R1 omits local residual head/sum | Internal GAT residual remains; unconstrained output |
| N-step replay | source/fmasac_utils.py:285-344, contiguous sequence IDs, terminal truncation, unavailable horizon skips cost update | Variable available terminal prefix, not padded three costs |
| Actor risk | source/train_gnn.py:2380-2456; current stochastic actions, fixed Cost parameters, current Actor action derivative | Other agents detached; no shared Cost optimizer |
| Dual | source/lagrangian_constraint.py:190-245; -softplus(rho)*stopgrad(mean(Qc)-d) | Post-Actor update current stochastic joint actions; rho only |
| Federation | dynamic_actor_federation.py; synchronous l2/l3 snapshots | Global encoder and mixers excluded, not per-agent local copies |
| Adam reset | dynamic_actor_optimizer.py:1-54 | Delete state only for changed shared tensors, not all Actor Adam state |
| Checkpoint | source/train_gnn.py:3089-3267,3311-3345 | Best validation-reward weights; completion metadata added after training, not necessarily last weights |

## Runtime identity and read scope

144 canonical successful checkpoint binaries were read on CPU without forward execution. All are reactive_only_vvc. All paired arms match region hash and obs/action dimensions. A/B Actor and global encoder tensor bytes match in all eight S1 pairs. The cost-only computation is detached from the reward/Actor path and uses RNG isolation; this supports an inert-auxiliary control, not an assumption that any auxiliary network is harmless.

## Important semantic limitations

The normalized command stored in replay is the executed policy command, not the post-ramp MVAr setpoint. The environment actuator is part of the transition dynamics. Current observations omit explicit remaining time and actuator history; the implementation is a partially observed time-blind value approximation, not an exact finite-horizon Markov state.

The mathematical constrained optimization statement in the revision is a design abstraction. The executed updates optimize a replay-occupancy predicted surrogate; no proof of convergence or feasible CMDP solution is available.

Scientific code changed: NO. All conflicts are manuscript/summary interpretation errors or disclosed frozen-design limitations, not silently repaired algorithm defects.
