# Stored federation before/after diagnostics

Only existing validation_00 traces; one scene (profile seed 178734301). No new rollout or model load. Differences are after minus before. These are not alternative selectable checkpoints.

|Candidate|Epoch|Violation count change|Frequency percentage-point change|Magnitude change pu|Loss change MW|Executed ΔQ change|Rate-limit count change|
|---|---:|---:|---:|---:|---:|---:|---:|
|P1_D6|150|+20|+0.306373|+2.17570321e-05|-0.0177574877|-44.680318|-143|
|P1_D6|180|+20|+0.306373|+2.87318005e-05|-0.0166661076|-37.707234|-116|
|P1_D6|190|-29|-0.444240|+6.71600836e-07|-0.013766689|-71.033543|-227|
|P1_D6|200|-12|-0.183824|+4.59670649e-06|-0.0125161251|-68.540834|-182|
|P1_D6_AG025|150|-59|-0.903799|-2.73793198e-05|-0.0085743264|-87.670595|-139|
|P1_D6_AG025|180|+27|+0.413603|+1.6025893e-05|-0.0135554262|-38.204752|-140|
|P1_D6_AG025|190|+44|+0.674020|+2.85519154e-05|-0.0134903142|-40.433068|-160|
|P1_D6_AG025|200|+17|+0.260417|+1.39047371e-05|-0.0122936364|-32.968637|-97|
|P1_D6_ALR05|150|+27|+0.413603|+2.22088509e-05|-0.0105641613|-40.917053|-79|
|P1_D6_ALR05|180|+35|+0.536152|+2.79181385e-05|-0.0126985617|-29.424756|-72|
|P1_D6_ALR05|190|+21|+0.321691|+1.17915507e-05|-0.0112702436|-37.995178|-72|
|P1_D6_ALR05|200|+17|+0.260417|+6.34079271e-06|-0.0101360959|-32.798767|-68|

All24 stored probes were recomputed exactly against saved episode/summary values; all source paths and hashes are in report.json. Area counts/magnitude/ΔQ and conditional reconstructed rate-limit allocation appear in CSV. This is one recorded validation scene and does not establish causal voltage effects of an individual branch/device or justify choosing a pre-federation epoch.
