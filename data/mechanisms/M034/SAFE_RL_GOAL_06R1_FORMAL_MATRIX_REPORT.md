# SAFE RL Goal06R1 Formal Matrix Report

## Identity and completion

- Formal revision: `SAFE_RL_FORMAL_R1`
- Scientific SHA: `f672a7f724ed85b50599ff4038216ec87c474e4098973db9c34727b1319fac97`
- Executable SHA: `afc9554329c52c73a57d3c60957fcd42b684b32da5f72e4ce51e44e499062d92`
- Protocol SHA: `e679eaedc3504f9724000ce3c8a3d94b74e2e720a715c610382d43286cb393e1`
- Matrix: 24/24 training complete, 24/24 evaluation complete, 24/24 verified
- Runtime failures: 0
- Frozen verifier: `FORMAL_RESULTS_STRUCTURE_OK`, errors `[]`

## Primary result

The frozen primary outcome was bus-time voltage violation rate and the confirmatory paired comparison was C minus A at the training-seed level (n=8). Mean rates were A=0.055946499694, B=0.055946499694, and C=0.052928730086. The paired C-A mean difference was -0.003017769608, with a deterministic 100,000-resample 95% bootstrap CI [-0.005968520221, -0.000381050858]. C was strictly lower in 6/8 paired seeds. The exact two-sided sign-flip p-value was 0.078125.

The frozen support rule required both an upper bootstrap CI below zero and at least 6/8 strict paired wins. Both gates passed. The exact sign-flip p-value is reported as preregistered but was not an additional frozen support gate. The selected candidate is Cell C.

## Secondary trade-offs

- Active power loss mean: A=0.184900430, B=0.184900430, C=0.186299798.
- Control cost mean: A=3.422722907, B=3.422722907, C=3.533424573.
- Reward mean: A=-12.176467979, B=-12.176467979, C=-11.912282225.
- CVaR90 mean: A=0.108421978, B=0.108421978, C=0.106797965.
- Severe-violation rate, PF failures, fallback, and NaN/Inf were zero for every formal cell.

A and B produced identical formal evaluation summaries for every frozen seed and reported metric, consistent with the frozen B mechanism-control role and isolated RNG semantics. Secondary metrics remain exploratory.

## Constraint and Cost Model boundary

Cell C's final checkpoint lambda values had mean 0.001727260, minimum 0.001599826, and maximum 0.001867180; dual update count was positive in all C cells. The final logged training constraint residual had mean -0.021527590. These are training diagnostics, not substitutes for the frozen realized-return criterion.

Formal constraint satisfaction is `NOT_ESTABLISHED`: the frozen evaluator retained timestep-mean immediate physical safety cost, but did not retain ordered timestep costs or a realized discounted start-state return. Cost Critic calibration is also `NOT_ESTABLISHED` because the frozen evaluator did not compare Qc predictions with formal realized discounted returns. Action-saturation trade-off is `NOT_ESTABLISHED` because the frozen evaluator did not retain saturation fraction. No post hoc evaluator change or additional run was made.

## Scientific boundary

The completed matrix supports the frozen relative primary safety criterion for Cell C under the tested fixed case69 protocol. It does not establish formal constraint satisfaction, Cost Critic calibration on the formal evaluation set, a hard safety guarantee, or transfer beyond this feeder/protocol. The Static Paper was not modified.

## Terminal status

`FORMAL_CANDIDATE_SELECTED`
