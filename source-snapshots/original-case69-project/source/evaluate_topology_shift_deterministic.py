"""Deterministic topology-shift evaluation for baseline vs GNN checkpoints.

Why this file exists
--------------------
The original evaluate_topology_shift.py evaluates baseline and GNN in separate
random env trajectories. In env_141.reset(), load magnitudes are perturbed by
np.random.uniform(), but that RNG is not seeded inside the environment. As a
result, repeated evaluations of the same checkpoint can produce slightly
changed numbers, and baseline / GNN may see different load perturbations.

This script fixes that without editing the original project code:
- before each episode reset, it seeds python / numpy / torch with a
  deterministic episode seed;
- baseline and GNN therefore see the same load-randomization trajectory for a
  given episode index;
- repeated runs with the same arguments reproduce the same CSV outputs.

It keeps the same checkpoint-loading logic and the same CSV schema as the
original script, so it can be dropped into the current workflow directly.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from q1_vvc_protocol import (
    LEGACY_ACTION_PROTOCOL,
    REACTIVE_ACTION_PROTOCOL,
    CONSTANT_Q_PROTOCOL_IDS,
    profile_load_multiplier_for_case,
    protocol_sha256,
    require_explicit_reactive_protocol_id,
    validate_checkpoint_protocol,
)

from bus_gnn_encoder import build_bus_encoders
from scenario_env import DisturbanceConfig, ScenarioWrapper
from topology_evidence import summarize_topology_rows, topology_step_fields

try:
    from global_bus_gnn_encoder import build_global_bus_encoder, GlobalBusGCNEncoder
except Exception:
    build_global_bus_encoder = None
    GlobalBusGCNEncoder = None


def seed_all(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def resolve_torch_device(device_arg: str, gpu_arg: str) -> torch.device:
    requested = (device_arg or "auto").strip().lower()
    if requested == "auto":
        return torch.device(f"cuda:{gpu_arg}" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        requested = f"cuda:{gpu_arg}"
    if requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device {requested} was requested, but CUDA is not available.")
        device = torch.device(requested)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"--device {requested} was requested, but only {torch.cuda.device_count()} CUDA device(s) are visible."
            )
        return device
    raise ValueError("--device must be one of: auto, cpu, cuda, cuda:<id>.")


def _metric_or_nan(info: Dict, key: str) -> float:
    if key not in info or info.get(key) is None:
        return float("nan")
    try:
        return float(info.get(key))
    except Exception:
        return float("nan")


def _nanmean(values: List[float]) -> float:
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("nan")
    return float(np.mean(arr[finite]))


def default_outage_k(case: str) -> int:
    if case in {"33", "69"}:
        return 3
    if case in {"141", "ober"}:
        return 4
    return 0


def infer_num_agents(case: str) -> int:
    return {"33": 2, "69": 4, "141": 4, "ober": 4, "cartpole": 1}[case]


def _base_env(env):
    return getattr(env, "env", env)


def load_env(
    case: str,
    num_agents: int,
    topology_mode: str,
    outage_k: int,
    topology_seed: int,
    outage_policy: str,
    outage_radius: int,
    avoid_slack_hops: int,
    partition_seed: int = 0,
    safety_mode: str = "metrics",
    shield_low_v: float = 0.94,
    shield_high_v: float = 1.06,
    shield_min_q_action: float = 0.5,
    shield_p_cap_ratio: float = 0.85,
    action_protocol: str = LEGACY_ACTION_PROTOCOL,
    protocol_id: str = "",
    protocol_hash: str = "",
    profile_seed: int = 0,
    profile_scenario: str = "nominal",
    profile_horizon: int = 96,
    profile_load_multiplier: float = 1.0,
):
    env_module = {
        "33": "env_33",
        "69": "env_69",
        "141": "env_141",
        "ober": "env_oberrhein",
        "cartpole": "env_cartpole",
    }[case]
    mod = importlib.import_module(env_module)

    if case == "cartpole":
        return mod.DistNetEnv(num_agents=num_agents)

    kwargs = dict(
        num_agents=num_agents,
        topology_mode=topology_mode,
        outage_k=outage_k,
        topology_seed=topology_seed,
        outage_policy=str(outage_policy).lower(),
        outage_radius=int(outage_radius),
        avoid_slack_hops=int(avoid_slack_hops),
        safety_mode=str(safety_mode).lower(),
        shield_low_v=float(shield_low_v),
        shield_high_v=float(shield_high_v),
        shield_min_q_action=float(shield_min_q_action),
        shield_p_cap_ratio=float(shield_p_cap_ratio),
        action_protocol=str(action_protocol).lower(),
        protocol_id=str(protocol_id),
        protocol_hash=str(protocol_hash),
        profile_seed=int(profile_seed),
        profile_scenario=str(profile_scenario).lower(),
        profile_horizon=int(profile_horizon),
        profile_load_multiplier=float(profile_load_multiplier),
    )
    try:
        return mod.DistNetEnv(**kwargs, contiguous_partition=True, partition_seed=int(partition_seed))
    except TypeError:
        return mod.DistNetEnv(**kwargs)


def _infer_hidden_dim(sd: Dict[str, torch.Tensor]) -> int:
    w = sd.get("l1.weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 2:
        return int(w.shape[0])
    for k, v in sd.items():
        if k.endswith("l1.weight") and isinstance(v, torch.Tensor) and v.dim() == 2:
            return int(v.shape[0])
    return 256


def _refresh_encoder(env, bus_encoder) -> None:
    if bus_encoder is None:
        return
    be = _base_env(env)
    try:
        if GlobalBusGCNEncoder is not None and isinstance(bus_encoder, GlobalBusGCNEncoder):
            net = getattr(be, "net_orig", None) if getattr(bus_encoder, "use_base_topology", True) else getattr(be, "net", None)
            if net is None:
                net = getattr(be, "net", None)
            if net is not None:
                bus_encoder.refresh(net)
        else:
            net_cur = getattr(be, "net", None)
            net_base = getattr(be, "net_orig", net_cur)
            for enc in bus_encoder:
                net = net_base if getattr(enc, "use_base_topology", True) else net_cur
                if net is not None:
                    enc.refresh(net)
    except Exception:
        pass


def load_policy(
    env,
    ckpt_path: str,
    device,
    *,
    expected_protocol_id: str = "",
    expected_protocol_hash: str = "",
    expected_code_hash: str = "",
    expected_action_protocol: str = "",
    expected_profile_load_multiplier: float | None = None,
    require_protocol_match: bool = False,
):
    ckpt = torch.load(ckpt_path, map_location=device)
    validate_checkpoint_protocol(
        ckpt,
        expected_protocol_id=expected_protocol_id,
        expected_protocol_hash=expected_protocol_hash,
        expected_code_hash=expected_code_hash,
        expected_action_protocol=expected_action_protocol,
        expected_profile_load_multiplier=expected_profile_load_multiplier,
        required=require_protocol_match,
    )
    from networks import LocalActor

    act_dims = [sp.shape[0] for sp in env.action_space]
    raw_obs_dims = [sp.shape[0] for sp in env.observation_space]
    hidden_dim = _infer_hidden_dim(ckpt["actors"][0])

    actors = []
    expected_state_dims = []
    for i, sd in enumerate(ckpt["actors"]):
        state_dim = int(sd["l1.weight"].shape[1])
        expected_state_dims.append(state_dim)
        actor = LocalActor(state_dim, act_dims[i], hidden_dim=hidden_dim).to(device)
        actor.load_state_dict(sd, strict=True)
        actor.eval()
        actors.append(actor)

    bus_encoder = None
    bus_blob = ckpt.get("bus_encoders", None)
    if bus_blob is not None:
        bus_cfg = ckpt.get("bus_gnn_cfg", None) or {}
        embed_dim = int(bus_cfg.get("embed_dim", 0))
        hidden_dim_e = int(bus_cfg.get("hidden_dim", 64))
        num_layers = int(bus_cfg.get("num_layers", 2))
        weight_mode = str(bus_cfg.get("weight_mode", "inv_z"))
        default_use_base_topology = not isinstance(bus_blob, list)
        use_base_topology = bool(bus_cfg.get("use_base_topology", default_use_base_topology))

        if embed_dim <= 0:
            embed_dim = max(0, expected_state_dims[0] - raw_obs_dims[0])

        if embed_dim > 0:
            be = _base_env(env)
            if isinstance(bus_blob, dict):
                if build_global_bus_encoder is None:
                    raise RuntimeError(
                        "Checkpoint looks like Scheme-B global bus-GNN, but global_bus_gnn_encoder.py is not available."
                    )
                bus_encoder = build_global_bus_encoder(
                    be,
                    device=device,
                    embed_dim=embed_dim,
                    hidden_dim=hidden_dim_e,
                    num_layers=num_layers,
                    dropout=0.0,
                    weight_mode=weight_mode,
                    use_base_topology=use_base_topology,
                )
                bus_encoder.load_state_dict(bus_blob, strict=False)
                bus_encoder.eval()
            elif isinstance(bus_blob, list):
                net_for_local = getattr(be, "net_orig", be.net) if use_base_topology else be.net
                bus_encoder = build_bus_encoders(
                    net_for_local,
                    be.areas,
                    device=device,
                    embed_dim=embed_dim,
                    hidden_dim=hidden_dim_e,
                    num_layers=num_layers,
                    dropout=0.0,
                    weight_mode=weight_mode,
                    use_base_topology=use_base_topology,
                )
                for enc, sd_e in zip(bus_encoder, bus_blob):
                    enc.load_state_dict(sd_e, strict=False)
                    enc.eval()

    return actors, bus_encoder, expected_state_dims


def _build_actor_inputs(obs_list, bus_encoder, expected_state_dims, device):
    obs_tensors = [torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0) for o in obs_list]

    z_list = None
    if bus_encoder is not None:
        if GlobalBusGCNEncoder is not None and isinstance(bus_encoder, GlobalBusGCNEncoder):
            z_list = bus_encoder(obs_tensors)
        else:
            z_list = [enc(o) for enc, o in zip(bus_encoder, obs_tensors)]

    actor_inputs = []
    for i, o in enumerate(obs_tensors):
        x = o
        if z_list is not None and expected_state_dims[i] > x.shape[1]:
            x = torch.cat([x, z_list[i]], dim=1)
        if expected_state_dims[i] > x.shape[1]:
            pad = torch.zeros((x.shape[0], expected_state_dims[i] - x.shape[1]), dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=1)
        actor_inputs.append(x)
    return actor_inputs


def eval_once(
    env,
    actors,
    bus_encoder,
    expected_state_dims,
    device,
    episodes: int,
    steps: int,
    episode_seed_base: int,
) -> Tuple[List[Dict], Dict[str, float]]:
    rows: List[Dict] = []

    ep_returns = []
    ep_vviol = []
    ep_ploss = []
    ep_ncomp = []
    ep_voltage_cost = []
    ep_violation_rate = []
    ep_severe = []
    ep_projection = []
    ep_bus_time_violation_rate = []
    ep_severe_violation_rate = []
    ep_min_voltage = []
    ep_max_voltage = []
    ep_max_under_voltage = []
    ep_max_over_voltage = []
    ep_violation_duration = []
    ep_recovery_time = []
    ep_worst_step_voltage_cost = []
    ep_cvar90_voltage_cost = []
    ep_power_flow_failure_rate = []
    ep_topology = []

    for ep in range(episodes):
        seed_all(int(episode_seed_base) + int(ep))
        obs_list = env.reset()
        _refresh_encoder(env, bus_encoder)
        ret = 0.0
        vv_sum = 0.0
        pl_sum = 0.0
        nc_sum = 0.0
        vc_vals = []
        vr_vals = []
        severe_vals = []
        proj_vals = []
        bus_time_vals = []
        severe_rate_vals = []
        min_voltage_vals = []
        max_voltage_vals = []
        max_under_vals = []
        max_over_vals = []
        last_info: Dict = {}
        count = 0

        for _t in range(steps):
            actions = []
            with torch.no_grad():
                actor_inputs = _build_actor_inputs(obs_list, bus_encoder, expected_state_dims, device)
                for i in range(len(actors)):
                    mean, _ = actors[i].forward(actor_inputs[i])
                    a = torch.tanh(mean)
                    actions.append(a.cpu().numpy()[0])

            next_obs, rewards, done, info = env.step(actions)
            ret += float(np.sum(rewards))

            vv_sum += float(info.get("v_viol_lin_total", 0.0))
            pl_sum += float(info.get("p_loss", 0.0))
            nc_sum += float(info.get("n_components", 1.0))
            vc_vals.append(_metric_or_nan(info, "voltage_cost"))
            vr_vals.append(_metric_or_nan(info, "violation_rate"))
            severe_vals.append(_metric_or_nan(info, "severe_violation_count"))
            proj_vals.append(_metric_or_nan(info, "safe_projection_count"))
            bus_time_vals.append(
                float(info.get("bus_time_violation_rate", info.get("violation_rate", np.nan)))
            )
            severe_rate_vals.append(_metric_or_nan(info, "severe_violation_rate"))
            min_voltage_vals.append(
                float(info.get("min_voltage", info.get("v_min", np.nan)))
            )
            max_voltage_vals.append(
                float(info.get("max_voltage", info.get("v_max", np.nan)))
            )
            max_under_vals.append(_metric_or_nan(info, "max_under_voltage"))
            max_over_vals.append(_metric_or_nan(info, "max_over_voltage"))
            last_info = dict(info)
            count += 1

            obs_list = next_obs
            if done:
                break

        ep_returns.append(ret)
        ep_vviol.append(vv_sum / max(count, 1))
        ep_ploss.append(pl_sum / max(count, 1))
        ep_ncomp.append(nc_sum / max(count, 1))
        ep_voltage_cost.append(_nanmean(vc_vals))
        ep_violation_rate.append(_nanmean(vr_vals))
        ep_severe.append(_nanmean(severe_vals))
        ep_projection.append(_nanmean(proj_vals))
        ep_bus_time_violation_rate.append(_nanmean(bus_time_vals))
        ep_severe_violation_rate.append(_nanmean(severe_rate_vals))
        finite_min = [x for x in min_voltage_vals if np.isfinite(x)]
        finite_max = [x for x in max_voltage_vals if np.isfinite(x)]
        ep_min_voltage.append(float(np.min(finite_min)) if finite_min else float("nan"))
        ep_max_voltage.append(float(np.max(finite_max)) if finite_max else float("nan"))
        ep_max_under_voltage.append(
            float(np.nanmax(max_under_vals)) if np.any(np.isfinite(max_under_vals)) else float("nan")
        )
        ep_max_over_voltage.append(
            float(np.nanmax(max_over_vals)) if np.any(np.isfinite(max_over_vals)) else float("nan")
        )
        ep_violation_duration.append(float(last_info.get("violation_duration_steps", 0.0)))
        ep_recovery_time.append(float(last_info.get("recovery_time_steps", 0.0)))
        ep_worst_step_voltage_cost.append(float(last_info.get("worst_step_voltage_cost", 0.0)))
        ep_cvar90_voltage_cost.append(float(last_info.get("cvar90_voltage_cost", 0.0)))
        ep_power_flow_failure_rate.append(float(last_info.get("power_flow_failure_rate", 0.0)))
        topology_fields = topology_step_fields(last_info)
        ep_topology.append(topology_fields)

        rows.append(
            {
                "episode": ep,
                "return": ret,
                "v_viol_lin_mean": ep_vviol[-1],
                "p_loss_mean": ep_ploss[-1],
                "n_components_mean": ep_ncomp[-1],
                "voltage_cost_mean": ep_voltage_cost[-1],
                "violation_rate_mean": ep_violation_rate[-1],
                "severe_violation_count_mean": ep_severe[-1],
                "bus_time_violation_rate_mean": ep_bus_time_violation_rate[-1],
                "severe_violation_rate_mean": ep_severe_violation_rate[-1],
                "min_voltage_worst": ep_min_voltage[-1],
                "max_voltage_worst": ep_max_voltage[-1],
                "max_under_voltage": ep_max_under_voltage[-1],
                "max_over_voltage": ep_max_over_voltage[-1],
                "violation_duration_steps": ep_violation_duration[-1],
                "recovery_time_steps": ep_recovery_time[-1],
                "worst_step_voltage_cost": ep_worst_step_voltage_cost[-1],
                "cvar90_voltage_cost": ep_cvar90_voltage_cost[-1],
                "power_flow_failure_rate": ep_power_flow_failure_rate[-1],
                "safe_projection_count_mean": ep_projection[-1],
                "protocol_id": str(last_info.get("protocol_id", "")),
                "protocol_hash": str(last_info.get("protocol_hash", "")),
                "action_protocol": str(last_info.get("action_protocol", "")),
                "action_layout": str(last_info.get("action_layout", "")),
                "device_semantics_id": str(last_info.get("device_semantics_id", "")),
                "compensator_device_table": str(
                    last_info.get("compensator_device_table", "")
                ),
                "compensator_device_count": int(
                    last_info.get("compensator_device_count", 0)
                ),
                "legacy_shunt_compensator_count": int(
                    last_info.get("legacy_shunt_compensator_count", 0)
                ),
                "pv_q_ramp_ratio": float(last_info.get("pv_q_ramp_ratio", np.nan)),
                "compensator_q_ramp_ratio": float(
                    last_info.get("compensator_q_ramp_ratio", np.nan)
                ),
                "compensator_q_limit_mvar": float(
                    last_info.get("compensator_q_limit_mvar", np.nan)
                ),
                "voltage_constraint_min_pu": float(
                    last_info.get("voltage_constraint_min_pu", np.nan)
                ),
                "voltage_constraint_max_pu": float(
                    last_info.get("voltage_constraint_max_pu", np.nan)
                ),
                "severe_voltage_constraint_min_pu": float(
                    last_info.get("severe_voltage_constraint_min_pu", np.nan)
                ),
                "severe_voltage_constraint_max_pu": float(
                    last_info.get("severe_voltage_constraint_max_pu", np.nan)
                ),
                "bus_count": int(last_info.get("bus_count", 0)),
                "profile_seed": int(last_info.get("profile_seed", 0)),
                "profile_base_seed": int(last_info.get("profile_base_seed", 0)),
                "profile_episode_seed": int(
                    last_info.get("profile_episode_seed", last_info.get("profile_seed", 0))
                ),
                "profile_scenario": str(last_info.get("profile_scenario", "")),
                "profile_horizon": int(last_info.get("profile_horizon", steps)),
                "base_load_scale": float(last_info.get("base_load_scale", 1.0)),
                "profile_load_multiplier": float(
                    last_info.get("profile_load_multiplier", 1.0)
                ),
                **topology_fields,
            }
        )

    summary = {
        "return_mean": float(np.mean(ep_returns)),
        "return_std": float(np.std(ep_returns)),
        "v_viol_lin_mean": float(np.mean(ep_vviol)),
        "p_loss_mean": float(np.mean(ep_ploss)),
        "n_components_mean": float(np.mean(ep_ncomp)),
        "voltage_cost_mean": _nanmean(ep_voltage_cost),
        "violation_rate_mean": _nanmean(ep_violation_rate),
        "severe_violation_count_mean": _nanmean(ep_severe),
        "bus_time_violation_rate_mean": _nanmean(ep_bus_time_violation_rate),
        "severe_violation_rate_mean": _nanmean(ep_severe_violation_rate),
        "min_voltage_worst": float(np.nanmin(ep_min_voltage)),
        "max_voltage_worst": float(np.nanmax(ep_max_voltage)),
        "max_under_voltage_mean": _nanmean(ep_max_under_voltage),
        "max_over_voltage_mean": _nanmean(ep_max_over_voltage),
        "violation_duration_steps_mean": _nanmean(ep_violation_duration),
        "recovery_time_steps_mean": _nanmean(ep_recovery_time),
        "worst_step_voltage_cost_mean": _nanmean(ep_worst_step_voltage_cost),
        "cvar90_voltage_cost_mean": _nanmean(ep_cvar90_voltage_cost),
        "power_flow_failure_rate_mean": _nanmean(ep_power_flow_failure_rate),
        "safe_projection_count_mean": _nanmean(ep_projection),
        "action_layout": str(last_info.get("action_layout", "")),
        "device_semantics_id": str(last_info.get("device_semantics_id", "")),
        "compensator_device_table": str(
            last_info.get("compensator_device_table", "")
        ),
        "compensator_device_count": int(
            last_info.get("compensator_device_count", 0)
        ),
        "legacy_shunt_compensator_count": int(
            last_info.get("legacy_shunt_compensator_count", 0)
        ),
        "pv_q_ramp_ratio": float(last_info.get("pv_q_ramp_ratio", np.nan)),
        "compensator_q_ramp_ratio": float(
            last_info.get("compensator_q_ramp_ratio", np.nan)
        ),
        "compensator_q_limit_mvar": float(
            last_info.get("compensator_q_limit_mvar", np.nan)
        ),
        "voltage_constraint_min_pu": float(
            last_info.get("voltage_constraint_min_pu", np.nan)
        ),
        "voltage_constraint_max_pu": float(
            last_info.get("voltage_constraint_max_pu", np.nan)
        ),
        "severe_voltage_constraint_min_pu": float(
            last_info.get("severe_voltage_constraint_min_pu", np.nan)
        ),
        "severe_voltage_constraint_max_pu": float(
            last_info.get("severe_voltage_constraint_max_pu", np.nan)
        ),
        "bus_count": int(last_info.get("bus_count", 0)),
        "applied_change_count_mean": _nanmean(
            [float(row["applied_change_count"]) for row in ep_topology]
        ),
        "topology_hash_change_rate": _nanmean(
            [
                float(row["topology_hash_before"] != row["topology_hash_after"])
                for row in ep_topology
            ]
        ),
        "served_load_ratio_min": float(
            min(float(row["served_load_ratio"]) for row in ep_topology)
        ),
        "topology_radial_rate": _nanmean(
            [float(row["topology_is_radial"]) for row in ep_topology]
        ),
        "unique_topology_hash_after_count": int(
            len({str(row["topology_hash_after"]) for row in ep_topology})
        ),
        "topology_telemetry_available_rate": _nanmean(
            [float(row["topology_telemetry_available"]) for row in ep_topology]
        ),
    }
    summary.update(summarize_topology_rows(ep_topology))
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=str, default="141", choices=["33", "69", "141", "ober", "cartpole"])
    ap.add_argument("--baseline_ckpt", type=str, required=True)
    ap.add_argument("--gnn_ckpt", type=str, required=True)
    ap.add_argument("--baseline_name", type=str, default="baseline")
    ap.add_argument("--gnn_name", type=str, default="gnn")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--topology_seed", type=int, default=0)
    ap.add_argument("--partition_seed", type=int, default=0,
                    help="Contiguous partition seed used by GNN-style environments when supported.")
    ap.add_argument("--outage_k", type=int, default=None)
    ap.add_argument("--outage_policy", type=str, default="local", choices=["global", "local"])
    ap.add_argument("--outage_radius", type=int, default=2)
    ap.add_argument("--avoid_slack_hops", type=int, default=1)
    ap.add_argument("--safety_mode", type=str, default="metrics", choices=["off", "metrics", "rule_shield"])
    ap.add_argument("--shield_low_v", type=float, default=0.94)
    ap.add_argument("--shield_high_v", type=float, default=1.06)
    ap.add_argument("--shield_min_q_action", type=float, default=0.5)
    ap.add_argument("--shield_p_cap_ratio", type=float, default=0.85)
    ap.add_argument(
        "--action_protocol",
        type=str,
        default=LEGACY_ACTION_PROTOCOL,
        choices=[LEGACY_ACTION_PROTOCOL, REACTIVE_ACTION_PROTOCOL],
    )
    ap.add_argument("--protocol_id", type=str, default="")
    ap.add_argument("--protocol_hash", type=str, default="")
    ap.add_argument("--code_hash", type=str, default="")
    ap.add_argument("--profile_seed", type=int, default=None)
    ap.add_argument(
        "--profile_scenario",
        type=str,
        default="nominal",
        choices=["nominal", "high_load_low_pv", "rapid_cloud", "upstream_sag"],
    )
    ap.add_argument("--profile_horizon", type=int, default=96)
    ap.add_argument("--profile_load_multiplier", type=float, default=None)
    ap.add_argument("--require_protocol_match", action="store_true", default=False)
    ap.add_argument("--topology_modes", nargs="+", default=None, choices=["static", "random_reset", "reconfig_reset", "island_reset"])
    ap.add_argument("--disturbance", type=str, default="none", choices=["none", "tidal", "step", "tidal_step"])
    ap.add_argument("--reset_load_mode", type=str, default="keep", choices=["keep", "base"])
    ap.add_argument("--tidal_period", type=int, default=96)
    ap.add_argument("--tidal_load_base", type=float, default=1.0)
    ap.add_argument("--tidal_load_amp", type=float, default=0.2)
    ap.add_argument("--tidal_pv_base", type=float, default=1.0)
    ap.add_argument("--tidal_pv_amp", type=float, default=0.5)
    ap.add_argument("--tidal_phase", type=float, default=0.0)
    ap.add_argument("--step_t", type=int, default=24)
    ap.add_argument("--step_factor", type=float, default=1.2)
    ap.add_argument("--step_target", type=str, default="random_agent", choices=["all", "random_agent", "agent0", "agent1", "agent2", "agent3"])
    ap.add_argument("--dist_seed", type=int, default=0)
    ap.add_argument("--obs_noise_std", type=float, default=0.0)
    ap.add_argument("--obs_dropout_ratio", type=float, default=0.0)
    ap.add_argument("--upstream_voltage_amp", type=float, default=0.0)
    ap.add_argument("--eval_seed_base", type=int, default=12345,
                    help="Base RNG seed used to make per-episode load perturbations reproducible across models.")
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--device", type=str, default="auto",
                    help="Torch device: auto, cpu, cuda, or cuda:<id>. 'cuda' uses --gpu.")
    ap.add_argument("--out_dir", type=str, default="./eval")
    args = ap.parse_args()
    if str(args.action_protocol).lower() == REACTIVE_ACTION_PROTOCOL:
        try:
            args.protocol_id = require_explicit_reactive_protocol_id(
                args.action_protocol,
                args.protocol_id,
                context="evaluate_topology_shift_deterministic",
            )
        except ValueError as exc:
            ap.error(str(exc))
        if args.protocol_id in CONSTANT_Q_PROTOCOL_IDS and not str(args.code_hash).strip():
            ap.error("--code_hash is required for constant-Q pilot protocols")
        args.require_protocol_match = True
        if args.profile_load_multiplier is None:
            args.profile_load_multiplier = profile_load_multiplier_for_case(
                args.case,
                protocol_id=args.protocol_id,
            )
        args.protocol_hash = str(args.protocol_hash).strip() or protocol_sha256(
            protocol_id=args.protocol_id
        )
        if (
            str(args.disturbance).lower() != "none"
            or str(args.reset_load_mode).lower() != "keep"
            or float(args.upstream_voltage_amp) > 0.0
        ):
            ap.error(
                "reactive_only_vvc physical scenarios must use --profile_scenario; "
                "legacy disturbance/reset/upstream flags would double-apply the profile"
            )
    elif args.profile_load_multiplier is None:
        args.profile_load_multiplier = 1.0
    profile_seed = int(args.eval_seed_base if args.profile_seed is None else args.profile_seed)

    seed_all(int(args.eval_seed_base))
    device = resolve_torch_device(args.device, args.gpu)
    num_agents = infer_num_agents(args.case)
    ok = default_outage_k(args.case) if args.outage_k is None else int(args.outage_k)
    steps = 200 if args.case == "cartpole" else 96 if args.steps is None else int(args.steps)

    os.makedirs(args.out_dir, exist_ok=True)
    all_summaries: List[Dict] = []

    topology_modes = args.topology_modes or ["static", "random_reset"]

    def maybe_wrap_scenario(env):
        enabled = (
            str(args.disturbance).lower() != "none"
            or str(args.reset_load_mode).lower() != "keep"
            or float(args.obs_noise_std) > 0.0
            or float(args.obs_dropout_ratio) > 0.0
            or float(args.upstream_voltage_amp) > 0.0
        )
        if not enabled:
            return env
        cfg = DisturbanceConfig(
            mode=str(args.disturbance).lower(),
            tidal_period=int(args.tidal_period),
            tidal_load_base=float(args.tidal_load_base),
            tidal_load_amp=float(args.tidal_load_amp),
            tidal_pv_base=float(args.tidal_pv_base),
            tidal_pv_amp=float(args.tidal_pv_amp),
            tidal_phase=float(args.tidal_phase),
            step_t=int(args.step_t),
            step_factor=float(args.step_factor),
            step_target=str(args.step_target),
            dist_seed=int(args.dist_seed),
            reset_load_mode=str(args.reset_load_mode).lower(),
            obs_noise_std=float(args.obs_noise_std),
            obs_dropout_ratio=float(args.obs_dropout_ratio),
            upstream_voltage_amp=float(args.upstream_voltage_amp),
            recompute_on_reset=True,
        )
        return ScenarioWrapper(env, cfg)

    for topo_mode in topology_modes:
        env_b = load_env(
            case=args.case,
            num_agents=num_agents,
            topology_mode=topo_mode,
            outage_k=ok,
            topology_seed=int(args.topology_seed),
            outage_policy=str(args.outage_policy).lower(),
            outage_radius=int(args.outage_radius),
            avoid_slack_hops=int(args.avoid_slack_hops),
            partition_seed=int(args.partition_seed),
            safety_mode=str(args.safety_mode).lower(),
            shield_low_v=float(args.shield_low_v),
            shield_high_v=float(args.shield_high_v),
            shield_min_q_action=float(args.shield_min_q_action),
            shield_p_cap_ratio=float(args.shield_p_cap_ratio),
            action_protocol=str(args.action_protocol).lower(),
            protocol_id=str(args.protocol_id),
            protocol_hash=str(args.protocol_hash),
            profile_seed=profile_seed,
            profile_scenario=str(args.profile_scenario).lower(),
            profile_horizon=int(args.profile_horizon),
            profile_load_multiplier=float(args.profile_load_multiplier),
        )
        env_g = load_env(
            case=args.case,
            num_agents=num_agents,
            topology_mode=topo_mode,
            outage_k=ok,
            topology_seed=int(args.topology_seed),
            outage_policy=str(args.outage_policy).lower(),
            outage_radius=int(args.outage_radius),
            avoid_slack_hops=int(args.avoid_slack_hops),
            partition_seed=int(args.partition_seed),
            safety_mode=str(args.safety_mode).lower(),
            shield_low_v=float(args.shield_low_v),
            shield_high_v=float(args.shield_high_v),
            shield_min_q_action=float(args.shield_min_q_action),
            shield_p_cap_ratio=float(args.shield_p_cap_ratio),
            action_protocol=str(args.action_protocol).lower(),
            protocol_id=str(args.protocol_id),
            protocol_hash=str(args.protocol_hash),
            profile_seed=profile_seed,
            profile_scenario=str(args.profile_scenario).lower(),
            profile_horizon=int(args.profile_horizon),
            profile_load_multiplier=float(args.profile_load_multiplier),
        )
        env_b = maybe_wrap_scenario(env_b)
        env_g = maybe_wrap_scenario(env_g)

        actors_b, enc_b, dims_b = load_policy(
            env_b,
            args.baseline_ckpt,
            device,
            expected_protocol_id=str(args.protocol_id),
            expected_protocol_hash=str(args.protocol_hash),
            expected_code_hash=str(args.code_hash),
            expected_action_protocol=str(args.action_protocol).lower(),
            expected_profile_load_multiplier=float(args.profile_load_multiplier),
            require_protocol_match=bool(args.require_protocol_match),
        )
        rows_b, sum_b = eval_once(
            env_b, actors_b, enc_b, dims_b, device,
            episodes=args.episodes,
            steps=steps,
            episode_seed_base=int(args.eval_seed_base) + (0 if topo_mode == "static" else 100000),
        )

        actors_g, enc_g, dims_g = load_policy(
            env_g,
            args.gnn_ckpt,
            device,
            expected_protocol_id=str(args.protocol_id),
            expected_protocol_hash=str(args.protocol_hash),
            expected_code_hash=str(args.code_hash),
            expected_action_protocol=str(args.action_protocol).lower(),
            expected_profile_load_multiplier=float(args.profile_load_multiplier),
            require_protocol_match=bool(args.require_protocol_match),
        )
        rows_g, sum_g = eval_once(
            env_g, actors_g, enc_g, dims_g, device,
            episodes=args.episodes,
            steps=steps,
            episode_seed_base=int(args.eval_seed_base) + (0 if topo_mode == "static" else 100000),
        )

        for algo, rows in [(args.baseline_name, rows_b), (args.gnn_name, rows_g)]:
            for row in rows:
                row["case"] = int(args.case)
                row["seed"] = int(args.topology_seed)
                row["topology_seed"] = int(args.topology_seed)
                row["topology_mode"] = str(topo_mode)
                row["code_hash"] = str(args.code_hash)
            p = os.path.join(args.out_dir, f"per_episode_{algo}_{args.case}_{topo_mode}_k{ok}_seed{args.topology_seed}.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        all_summaries.extend(
            [
                {
                    "algo": str(args.baseline_name),
                    "case": args.case,
                    "topology_mode": topo_mode,
                    "requested_topology_mode": topo_mode,
                    "effective_topology_mode": topo_mode,
                    "outage_k": ok,
                    "protocol_id": str(args.protocol_id),
                    "protocol_hash": str(args.protocol_hash),
                    "code_hash": str(args.code_hash),
                    "action_protocol": str(args.action_protocol),
                    "profile_seed": profile_seed,
                    "seed": int(args.topology_seed),
                    "topology_seed": int(args.topology_seed),
                    "profile_base_seed": profile_seed,
                    "profile_scenario": str(args.profile_scenario),
                    "profile_horizon": int(args.profile_horizon),
                    "profile_load_multiplier": float(args.profile_load_multiplier),
                    **sum_b,
                },
                {
                    "algo": str(args.gnn_name),
                    "case": args.case,
                    "topology_mode": topo_mode,
                    "requested_topology_mode": topo_mode,
                    "effective_topology_mode": topo_mode,
                    "outage_k": ok,
                    "protocol_id": str(args.protocol_id),
                    "protocol_hash": str(args.protocol_hash),
                    "code_hash": str(args.code_hash),
                    "action_protocol": str(args.action_protocol),
                    "profile_seed": profile_seed,
                    "seed": int(args.topology_seed),
                    "topology_seed": int(args.topology_seed),
                    "profile_base_seed": profile_seed,
                    "profile_scenario": str(args.profile_scenario),
                    "profile_horizon": int(args.profile_horizon),
                    "profile_load_multiplier": float(args.profile_load_multiplier),
                    **sum_g,
                },
            ]
        )
        print(f"[{topo_mode}] {args.baseline_name} return_mean={sum_b['return_mean']:.3f}, {args.gnn_name} return_mean={sum_g['return_mean']:.3f}")

    summary_path = os.path.join(args.out_dir, f"summary_{args.case}_k{ok}_seed{args.topology_seed}.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
        w.writeheader()
        w.writerows(all_summaries)

    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
