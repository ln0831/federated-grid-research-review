# P0 Federation Decomposition Execution Report

## A. Identity

- Goal: `THREE_PAPER_P0_FEDERATION_DECOMPOSITION_EXECUTION_R1`
- Protocol SHA256: `43bb6c462a9b585ffcd5159f42d1c0ab859c7f6a104ed502653c47e44ffa304d`
- Preregistration manifest SHA256: `c9b602f04b51ae1a2459f2b19e654b9d577e67fccfc8610a7a83d107e2bfb4f3`
- Carrier protocol SHA256: `eb67e0ae58a2af24c8db836e536991a9d5671ba28d0dd93d4259a7085ac5f155`
- Execution source revision SHA256: `0019a4345e1725e6bd58b88064111af760834b580ceca60945ac9c35d58c37b0`
- Scientific carrier: case69, static topology, global weighted Bus-GCN, Topology-GAT GraphMixer
- Safe-RL stage: baseline, metrics only; no Cost Critic, lambda, or constrained Actor

## B. Reactive-only VVC identity

All 32 cells used `reactive_only_vvc`. The Actor output dimensions were `[5,2,9,3]` and mapped only to `Q_PV` and `Q_DSTATCOM`; no active-P action field exists. A same-profile, opposite-action engineering check preserved `P_PV=9.887554045086 MW` while reversing both reactive totals. Thus `P_PV(t)` is exogenous and `legacy_pq_dispatch` was disabled. The source and telemetry identity audits both pass.

## C. Preregistration compliance

The eight frozen seeds, four-arm matrix, primary metric, lower-is-better direction, 100-epoch horizon, 20 x 96 deterministic evaluation, 10-epoch federation interval, FP32 communication definition, self floor `0.70`, and strict-positive cosine rule were unchanged. There was no seed replacement, federation retuning, gate-threshold adjustment, or scientific carrier change. One F0 attempt failed only because the common verifier required a no-op round trace; the preserved infrastructure audit authorized attempt 2 and the execution adapter recorded ten identity-matrix no-op rounds without changing training mathematics.

## D. Matrix completion

All `32/32` cells completed training and evaluation and passed independent verification. There are 32 unique successful identities, zero duplicate successes, zero active failed cells, and zero remaining cells. The single historical failed attempt is preserved and classified `INFRASTRUCTURE`; no training or runner process remained after completion.

## E. F0-F3 definitions

- F0: fully local optimization, no external aggregation.
- F1: uniform partial Actor federation over `l2.weight`, `l2.bias`, `l3.weight`, and `l3.bias` only.
- F2: the same partial tensors with topology/state personalization and self-retention floor, without cosine gating.
- F3: F2 plus the strict-positive update-direction cosine gate.

Actor `l1`, both action heads, Critics, Mixers, Bus-GCN, replay buffers, and optimizer states remained outside federation.

## F. Raw primary results

The frozen primary is bus-time voltage violation rate under `[0.95,1.05]` p.u.; lower is better. Across eight training seeds, means were F0 `0.039752795650`, F1 `0.052818627451`, F2 `0.049630438113`, and F3 `0.049439912684`. All 32 seed-level values are retained in `P0_FED_ARM_RESULTS_BY_SEED.csv`.

## G. Partial-sharing effect

For F1-F0, the mean paired effect was `+0.013065831801`, 95% paired bootstrap CI `[+0.011468864890,+0.014935661765]`, with `0/8` beneficial seeds and exact sign-flip `p=0.0078125`. Uniform l2/l3 sharing was worse than Local in every paired seed: **PARTIAL_SHARING = NOT_SUPPORTED**.

## H. Personalization effect

For F2-F1, the mean paired effect was `-0.003188189338`, 95% CI `[-0.005588426777,-0.000457643995]`, with `6/8` beneficial seeds and exact sign-flip `p=0.0703125`. Under the preregistered classification rule: **PERSONALIZATION = SUPPORTED**. This is an incremental comparison against uniform sharing, not evidence that F2 beats Local.

## I. Cosine-gate effect

For F3-F2, the mean paired effect was `-0.000190525429`, 95% CI `[-0.003419955384,+0.003114468444]`, with `4/8` beneficial seeds and exact sign-flip `p=0.9296875`: **COSINE_GATE = INCONCLUSIVE**.

## J. Full federation effect

For F3-F0, the mean paired effect was `+0.009687117034`, 95% CI `[+0.006779450061,+0.012720205270]`, with `0/8` beneficial seeds and exact sign-flip `p=0.0078125`: **FULL_FEDERATION = NOT_SUPPORTED**. The complete mechanism did not outperform Local under this protocol.

## K. Secondary metrics

Arm means were:

| Metric | F0 | F1 | F2 | F3 |
|---|---:|---:|---:|---:|
| continuous voltage cost | 0.000220807344 | 0.000346824005 | 0.000300811599 | 0.000303704188 |
| CVaR90 | 0.078197382952 | 0.106948340720 | 0.096152446260 | 0.097231534924 |
| active loss | 0.196149863250 | 0.181088180549 | 0.185956622842 | 0.186217006239 |
| control cost | 4.112117011622 | 3.222556851708 | 3.387763783006 | 3.515348251067 |
| reward | -10.544334918434 | -11.722834840044 | -11.265708124629 | -11.316238672149 |
| Vmin | 0.932911840029 | 0.929463019955 | 0.930908192683 | 0.930540010196 |
| Vmax | 1.060813053926 | 1.063187416804 | 1.062160790729 | 1.062100024310 |
| severe violation | 0 | 0 | 0 | 0 |
| PF failure / fallback / NaN-Inf | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Secondary metrics expose trade-offs but do not override the frozen primary classification.

## L. Federation diagnostics

Across eight seeds, every arm recorded 80 scheduled round events. F0 had zero accepted external updates and zero parameter delta. F1 accepted `960/960` directed neighbor operands with mean self/neighbor mass `0.775000/0.225000`. F2 accepted `960/960`, with mean self/neighbor mass `0.910000/0.090000`. F3 accepted `696/960` and rejected `264/960` (`27.5%`), with mean self/neighbor mass `0.930681/0.069319`. Mean weight entropy was F1 `0.780352`, F2 `0.392824`, F3 `0.297198`; mean cosine was respectively `0.022135`, `0.018532`, `0.020390`. Mean shared-parameter delta norm was F1 `1.718974`, F2 `1.705647`, F3 `1.743442`.

## M. Communication accounting

Each agent exposes `525,312` FP32 shared scalars. The four-agent logical source upload is `8,404,992` bytes per federation event. Across eight cells and 80 events, F1 and F2 each had `2,017,198,080` potential and accepted neighbor bytes. F3 had `2,017,198,080` potential bytes, `1,462,468,608` accepted bytes, and `554,729,472` rejected bytes. These are logical in-process payload counts, not measured network traffic or privacy guarantees.

## N. Runtime / complexity

All arms had `4,624,818` trainable online parameters. Mean serialized checkpoint size was approximately `9.400 MB`. Mean valid-cell training wall time was F0 `2788.04 s`, F1 `2788.57 s`, F2 `3278.37 s`, F3 `3217.76 s`; the valid 32-cell total was `96,581.93 s` (`26.83 h`). Mean evaluation CPU latency per 96-step episode was F0 `10.064 s`, F1 `9.897 s`, F2 `9.962 s`, F3 `10.068 s`. Peak memory was not recorded and is `NOT_AVAILABLE`.

## O. Historical E100 relation

Historical Group-I `E100_NO_CANDIDATE` remains unchanged. That experiment is old candidate-selection evidence; this P0-FED matrix is new mechanism-attribution evidence. Neither overwrites the other.

## P. Reviewer closure

The independent reviewer audit closes Q1 negatively, closes Q2 with qualified incremental support, leaves Q3 partially closed because the primary contrast is inconclusive, closes Q4 negatively, confirms that F3 rejects discordant updates, quantifies logical communication, and qualifies rather than rejects the federation terminology.

## Q. Draft V2 implications

Innovation 2 is **PARTIAL**. A future Draft V2 may retain the implemented personalized partial Actor coordination design and the supported F2-F1 personalization evidence. It must remove claims that partial sharing itself improves over Local, that the cosine gate independently improves performance, or that the full mechanism outperforms Local. Draft V1 was not modified in this Goal.

## R. Scientific limitations

The nested F0-F3 chain does not estimate higher-order interactions. Evidence is limited to case69, static topology, this carrier, eight paired seeds, and the frozen reactive-only protocol. The study establishes neither privacy, universal superiority, Safe-RL benefit, dynamic-topology benefit, nor causal effects beyond the four preregistered contrasts. Communication is logically counted rather than measured over a deployed network.
