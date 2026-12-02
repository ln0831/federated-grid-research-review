# Safety-Aware Graph-Federated Enhancement Notes

This workspace is a copied enhancement branch of `codes-v10模糊模块版`.
The original directory should remain read-only.

## Main Positioning

- Main method line: safety-aware, physics/topology-aware GNN-FMASAC with optional personalized federation.
- Fuzzy module remains a post-hoc heuristic policy explanation and safety audit proxy; it is not a formal safety certificate.
- Rule shield is an ablation switch, not the default paper claim or a proof of constraint satisfaction.

## New CLI Surface

Common safety flags:

```powershell
--safety_mode off|metrics|rule_shield
--shield_low_v 0.94
--shield_high_v 1.06
--shield_min_q_action 0.5
--shield_p_cap_ratio 0.85
```

Robust scenario flags:

```powershell
--obs_noise_std 0.0
--obs_dropout_ratio 0.0
--upstream_voltage_amp 0.0
```

Fuzzy audit band flags:

```powershell
--audit_v_low 0.94
--audit_v_high 1.06
```

GNN/Federation additions:

```powershell
--fed_mode none|fedavg|topo|personalized
--fed_personalized_topo_beta 0.7
--adj_mode sensitivity_proxy
--bus_gnn_weight_mode sensitivity_proxy
```

Recommended first mainline run shape:

```powershell
python .\train_gnn.py --case 141 --bus_gnn_scope global --bus_gnn_use_base_topology --fed_mode personalized --safety_mode metrics
```

Use `--safety_mode rule_shield` only for the shield ablation.

## Verification Used

```powershell
python -m unittest tests.test_package_entrypoints test_fuzzy_explainer test_export_rollout_agent_csv tests.test_fuzzy_training_modes tests.test_topology_metadata tests.test_safety_federation_scenario -v
python -m compileall -q .
```

`pandapower` is not installed in the current Python environment, so full environment-level power-flow tests require installing it first.
