# P0-4 Final Evidence Consolidation Report

## Identity and scope

This evidence-only Goal consolidates frozen artifacts. No training, rollout, hyperparameter search, model change, feeder addition, or manuscript edit was performed. Scientific action identity is `reactive_only_vvc`: exogenous `P_PV(t)` and Actor-controlled `Q_PV/Q_DSTATCOM`.

## Final innovation status

- I1: **ARCHITECTURE_ONLY**. Bus-GCN=`NOT_SUPPORTED`; case33=`NOT_SUPPORTED`; case69/case141 Topology-GAT evidence=`INCONCLUSIVE`.
- I2: **PARTIAL**. Uniform partial sharing and F3-vs-Local are not supported; personalization mitigates F1 degradation; gate performance is inconclusive.
- I3: **CORE / FROZEN**. Formal R1 C reduced mean violation by 5.39% versus A, frozen CI `[-0.005968520,-0.000381051]`, 6/8 strict wins, sign-flip `p=0.078125`; P0-3R1 supports the mechanism chain.

## Complexity

The case69 training carrier contains `4,624,818` trainable parameters. Four execution-time Actors contain `2,292,774` parameters; each source Actor exposes `525,312` l2/l3 FP32 scalars. The training-only online (non-target) Cost model adds `2,322,471` trainable parameters plus one rho scalar in C; target Cost modules add another `2,322,471` resident parameters during training. Peak memory and FLOPs remain `NOT_AVAILABLE`.

## Communication

Four-source logical upload is `8,404,992` bytes/event. F1/F2 each schedule and accept `2,017,198,080` candidate bytes. F3 accepts `1,462,468,608` and rejects `554,729,472` (`27.5%`). This is logical operand accounting, not measured network traffic.

## Runtime and latency

Frozen tables preserve per-study wall-clock evidence. Comparisons are limited to matching study/hardware scopes. Safe Formal task markers retain end-to-end cell time, not a valid training/evaluation split; Safe evaluation-only latency is therefore `NOT_AVAILABLE`.

## Constraint terminology resolution

P0-1 supports empirical supplementary `Jc<=d` under its evaluated fixed-topology protocol. Formal R1 did not itself retain the realized-return evidence required by its original constraint gate, and neither evidence class proves a formal safety guarantee. Draft V2 must preserve this distinction.

## Manuscript decision

Keep the current title. Reconstruct Draft V2 as one methodological framework with three evidence-ranked components. I3 is the strongest result; I2 is incremental and partial; I1 is architectural. Negative and inconclusive results must remain visible.
