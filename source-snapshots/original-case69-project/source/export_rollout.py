"""Export deterministic rollouts to CSV for plotting.

This script is for *testing/evaluation*.

Supports:
- static topology, random_reset line-outage topology, island_reset outage topology, or case141 reconfig_reset
- disturbance scenarios for A/B/C:
  A) tidal
  B) outage (handled via topology_mode=random_reset or island_reset)
  C) tidal_step (tidal + a localized step change)

Outputs a CSV with per-step metrics (reward, voltage bounds, loss, connectivity)
that you can plot with plot_results.py.
"""

import argparse
import csv
import importlib
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
from q1_vvc_protocol import (
    LEGACY_ACTION_PROTOCOL,
    REACTIVE_ACTION_LAYOUT,
    REACTIVE_ACTION_PROTOCOL,
    CONSTANT_Q_PROTOCOL_IDS,
    agent_device_metadata,
    profile_load_multiplier_for_case,
    protocol_sha256,
    require_explicit_reactive_protocol_id,
    validate_checkpoint_protocol,
)

from scenario_env import DisturbanceConfig, ScenarioWrapper
from bus_gnn_encoder import build_bus_encoders
from topology_evidence import topology_step_fields

try:
    from global_bus_gnn_encoder import build_global_bus_encoder, GlobalBusGCNEncoder
except Exception:
    build_global_bus_encoder = None
    GlobalBusGCNEncoder = None

LEGACY_ACTION_LAYOUT = "legacy_pv_pq_svc_q"
ACTION_METRIC_VERSION = "action_semantics_v2"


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


def _base_env(env):
    return getattr(env, 'env', env)


def _refresh_bus_encoders(env, bus_encoders):
    if bus_encoders is None:
        return
    be = _base_env(env)
    try:
        if GlobalBusGCNEncoder is not None and isinstance(bus_encoders, GlobalBusGCNEncoder):
            # refresh adjacency only when using current topology
            net_cur = getattr(be, 'net', None)
            net_base = getattr(be, 'net_orig', net_cur)
            net_to_use = net_base if getattr(bus_encoders, 'use_base_topology', True) else net_cur
            if net_to_use is not None:
                bus_encoders.refresh(net_to_use)
        else:
            net_cur = getattr(be, 'net', None)
            net_base = getattr(be, 'net_orig', net_cur)
            for e in bus_encoders:
                try:
                    net_to_use = net_base if getattr(e, 'use_base_topology', True) else net_cur
                    if net_to_use is not None:
                        e.refresh(net_to_use)
                except Exception:
                    pass
    except Exception:
        pass


def _agent_meta_from_env(env) -> List[Dict]:
    be = _base_env(env)
    areas = list(getattr(be, 'areas', []))
    net = getattr(be, 'net', None)
    if net is None:
        return []
    meta_rows = agent_device_metadata(net, areas)
    for agent_id, row in enumerate(meta_rows):
        row['agent_id'] = int(agent_id)
    return meta_rows


def _obs_voltage_stats(obs: np.ndarray) -> Dict[str, float]:
    obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs_arr.size == 0 or obs_arr.size % 3 != 0:
        return {'mean_v': float('nan'), 'v_min': float('nan'), 'v_max': float('nan')}
    nbus = int(obs_arr.size // 3)
    v_norm = obs_arr[2 * nbus:3 * nbus]
    v = v_norm / 20.0 + 1.0
    return {
        'mean_v': float(np.mean(v)),
        'v_min': float(np.min(v)),
        'v_max': float(np.max(v)),
    }


def _select_vector(vectors, agent_id: int, fallback):
    try:
        if vectors is not None and agent_id < len(vectors):
            return vectors[agent_id]
    except Exception:
        pass
    return fallback


def _select_scalar(values, agent_id: int, fallback=0.0):
    try:
        if values is not None and agent_id < len(values):
            return values[agent_id]
    except Exception:
        pass
    return fallback


def build_agent_rollout_rows(
    *,
    episode: int,
    t: int,
    obs_list,
    actions,
    rewards,
    info: Dict,
    agent_meta: List[Dict],
) -> List[Dict]:
    rows: List[Dict] = []
    reward_sum = float(np.sum(rewards))
    outage_lines = list(info.get('outage_lines', []))
    raw_action_vectors = info.get('raw_action_vectors', None)
    applied_action_vectors = info.get('applied_action_vectors', None)
    projection_count_by_agent = info.get('safe_projection_count_by_agent', None)
    projection_delta_by_agent = info.get('safe_projection_l1_delta_by_agent', None)
    pre_action_evaluated = bool(info.get('pre_action_pf_evaluated', False))
    topo_fields = topology_step_fields(info)
    for agent_id, obs in enumerate(obs_list):
        actor_act = actions[agent_id] if agent_id < len(actions) else []
        raw_act = _select_vector(raw_action_vectors, agent_id, actor_act)
        applied_act = _select_vector(applied_action_vectors, agent_id, raw_act)
        meta = agent_meta[agent_id] if agent_id < len(agent_meta) else {}
        obs_voltage = _obs_voltage_stats(obs)
        pre_action_v_min = float(info.get('pre_action_v_min', np.nan)) if pre_action_evaluated else float('nan')
        pre_action_v_max = float(info.get('pre_action_v_max', np.nan)) if pre_action_evaluated else float('nan')
        pre_action_voltage_cost = (
            float(info.get('pre_action_voltage_cost', np.nan)) if pre_action_evaluated else float('nan')
        )
        rows.append(
            {
                'case': str(info.get('case', '')),
                'episode': int(episode),
                't': int(t),
                'agent_id': int(agent_id),
                'reward': float(rewards[agent_id]) if agent_id < len(rewards) else float('nan'),
                'reward_sum': reward_sum,
                'obs_vector': json.dumps(np.asarray(obs, dtype=np.float32).reshape(-1).tolist()),
                'action_vector': json.dumps(np.asarray(applied_act, dtype=np.float32).reshape(-1).tolist()),
                'raw_action_vector': json.dumps(np.asarray(raw_act, dtype=np.float32).reshape(-1).tolist()),
                'applied_action_vector': json.dumps(np.asarray(applied_act, dtype=np.float32).reshape(-1).tolist()),
                'pv_count': int(meta.get('pv_count', 0)),
                'svc_count': int(meta.get('svc_count', 0)),
                'area_buses': json.dumps(list(meta.get('area_buses', []))),
                **obs_voltage,
                'obs_mean_v': obs_voltage['mean_v'],
                'obs_v_min': obs_voltage['v_min'],
                'obs_v_max': obs_voltage['v_max'],
                'topology_mode': str(info.get('topology_mode', 'static')),
                'requested_topology_mode': str(info.get('requested_topology_mode', info.get('topology_mode', 'static'))),
                'effective_topology_mode': str(info.get('effective_topology_mode', info.get('topology_mode', 'static'))),
                'num_outages': int(info.get('num_outages', 0)),
                'outage_lines': json.dumps(outage_lines),
                'n_components': int(info.get('n_components', 1)),
                'topology_fallback': int(bool(info.get('topology_fallback', False))),
                'reconfig_fallback': int(bool(info.get('reconfig_fallback', False))),
                'reconfig_candidate_id': str(info.get('reconfig_candidate_id', '')),
                'reconfig_closed_tie': json.dumps(list(info.get('reconfig_closed_tie', []))),
                'reconfig_open_line': int(info.get('reconfig_open_line', -1)),
                'reconfig_tie_line_idx': int(info.get('reconfig_tie_line_idx', -1)),
                'unsupplied_valid_bus_count': int(info.get('unsupplied_valid_bus_count', 0)),
                'unsupplied_valid_bus_ratio': float(info.get('unsupplied_valid_bus_ratio', 0.0)),
                'unsupplied_valid_bus_ids': json.dumps(list(info.get('unsupplied_valid_bus_ids', []))),
                'unsupplied_load_p_mw': float(info.get('unsupplied_load_p_mw', 0.0)),
                'unsupplied_load_q_mvar': float(info.get('unsupplied_load_q_mvar', 0.0)),
                'topology_note': str(info.get('topology_note', '')),
                **topo_fields,
                'protocol_id': str(info.get('protocol_id', '')),
                'protocol_hash': str(info.get('protocol_hash', '')),
                'action_protocol': str(info.get('action_protocol', '')),
                'action_layout': (
                    REACTIVE_ACTION_LAYOUT
                    if str(info.get('action_protocol', '')).strip().lower() == REACTIVE_ACTION_PROTOCOL
                    else LEGACY_ACTION_LAYOUT
                ),
                'device_semantics_id': str(info.get('device_semantics_id', '')),
                'compensator_device_table': str(
                    info.get('compensator_device_table', '')
                ),
                'compensator_device_count': int(
                    info.get('compensator_device_count', 0)
                ),
                'legacy_shunt_compensator_count': int(
                    info.get('legacy_shunt_compensator_count', 0)
                ),
                'pv_q_ramp_ratio': float(info.get('pv_q_ramp_ratio', np.nan)),
                'compensator_q_ramp_ratio': float(
                    info.get('compensator_q_ramp_ratio', np.nan)
                ),
                'compensator_q_limit_mvar': float(
                    info.get('compensator_q_limit_mvar', np.nan)
                ),
                'action_metric_version': ACTION_METRIC_VERSION,
                'profile_seed': int(info.get('profile_seed', 0)),
                'profile_base_seed': int(info.get('profile_base_seed', 0)),
                'profile_episode_seed': int(
                    info.get('profile_episode_seed', info.get('profile_seed', 0))
                ),
                'profile_scenario': str(info.get('profile_scenario', '')),
                'profile_step': int(info.get('profile_step', t)),
                'base_load_scale': float(info.get('base_load_scale', 1.0)),
                'load_scale': float(info.get('load_scale', 1.0)),
                'profile_load_multiplier': float(
                    info.get('profile_load_multiplier', 1.0)
                ),
                'pv_available_ratio': float(info.get('pv_available_ratio', 0.0)),
                'pv_available_mw_total': float(info.get('pv_available_mw_total', 0.0)),
                'pv_q_mvar_total': float(info.get('pv_q_mvar_total', 0.0)),
                'svc_q_support_mvar_total': float(info.get('svc_q_support_mvar_total', 0.0)),
                'reactive_action_l1': float(info.get('reactive_action_l1', 0.0)),
                'reactive_action_delta_l1': float(info.get('reactive_action_delta_l1', 0.0)),
                'reactive_applied_delta_mvar_l1': float(info.get('reactive_applied_delta_mvar_l1', 0.0)),
                'action_rate_limited_count': int(info.get('action_rate_limited_count', 0)),
                'inverter_capability_clip_count': int(info.get('inverter_capability_clip_count', 0)),
                'safety_mode': str(info.get('safety_mode', 'off')),
                'voltage_constraint_min_pu': float(
                    info.get('voltage_constraint_min_pu', np.nan)
                ),
                'voltage_constraint_max_pu': float(
                    info.get('voltage_constraint_max_pu', np.nan)
                ),
                'severe_voltage_constraint_min_pu': float(
                    info.get('severe_voltage_constraint_min_pu', np.nan)
                ),
                'severe_voltage_constraint_max_pu': float(
                    info.get('severe_voltage_constraint_max_pu', np.nan)
                ),
                'bus_count': int(info.get('bus_count', 0)),
                'voltage_cost': float(info.get('voltage_cost', 0.0)),
                'violation_rate': float(info.get('violation_rate', 0.0)),
                'bus_time_violation_rate': float(info.get('bus_time_violation_rate', info.get('violation_rate', 0.0))),
                'severe_violation_count': int(info.get('severe_violation_count', 0)),
                'severe_violation_rate': float(info.get('severe_violation_rate', 0.0)),
                'min_voltage': float(info.get('min_voltage', info.get('v_min', np.nan))),
                'max_voltage': float(info.get('max_voltage', info.get('v_max', np.nan))),
                'max_under_voltage': float(info.get('max_under_voltage', 0.0)),
                'max_over_voltage': float(info.get('max_over_voltage', 0.0)),
                'safe_projection_count': int(info.get('safe_projection_count', 0)),
                'safe_projection_l1_delta': float(info.get('safe_projection_l1_delta', 0.0)),
                'safe_projection_count_agent': int(_select_scalar(projection_count_by_agent, agent_id, 0)),
                'safe_projection_l1_delta_agent': float(_select_scalar(projection_delta_by_agent, agent_id, 0.0)),
                'rule_shield_active': int(bool(info.get('rule_shield_active', False))),
                'power_flow_failed': int(bool(info.get('power_flow_failed', False))),
                'converged': int(bool(info.get('converged', True))),
                'post_action_v_min': float(info.get('v_min', np.nan)),
                'post_action_v_max': float(info.get('v_max', np.nan)),
                'post_action_voltage_cost': float(info.get('voltage_cost', 0.0)),
                'post_action_violation_rate': float(info.get('violation_rate', 0.0)),
                'post_action_bus_time_violation_rate': float(info.get('bus_time_violation_rate', info.get('violation_rate', 0.0))),
                'post_action_severe_violation_count': int(info.get('severe_violation_count', 0)),
                'post_action_severe_violation_rate': float(info.get('severe_violation_rate', 0.0)),
                'post_action_min_voltage': float(info.get('min_voltage', info.get('v_min', np.nan))),
                'post_action_max_voltage': float(info.get('max_voltage', info.get('v_max', np.nan))),
                'post_action_max_under_voltage': float(info.get('max_under_voltage', 0.0)),
                'post_action_max_over_voltage': float(info.get('max_over_voltage', 0.0)),
                'episode_bus_time_violation_rate': float(info.get('episode_bus_time_violation_rate', 0.0)),
                'episode_severe_violation_rate': float(info.get('episode_severe_violation_rate', 0.0)),
                'violation_duration_steps': int(info.get('violation_duration_steps', 0)),
                'current_violation_streak_steps': int(info.get('current_violation_streak_steps', 0)),
                'max_violation_streak_steps': int(info.get('max_violation_streak_steps', 0)),
                'recovery_time_steps': int(info.get('recovery_time_steps', 0)),
                'recovery_event_count': int(info.get('recovery_event_count', 0)),
                'worst_step_voltage_cost': float(info.get('worst_step_voltage_cost', 0.0)),
                'cvar90_voltage_cost': float(info.get('cvar90_voltage_cost', 0.0)),
                'power_flow_failure_rate': float(info.get('power_flow_failure_rate', 0.0)),
                'pre_action_pf_evaluated': int(pre_action_evaluated),
                'pre_action_power_flow_failed': int(bool(info.get('pre_action_power_flow_failed', False))) if pre_action_evaluated else float('nan'),
                'pre_action_converged': int(bool(info.get('pre_action_converged', False))) if pre_action_evaluated else float('nan'),
                'pre_action_v_min': pre_action_v_min,
                'pre_action_v_max': pre_action_v_max,
                'pre_action_voltage_cost': pre_action_voltage_cost,
                'pre_action_violation_rate': float(info.get('pre_action_violation_rate', np.nan)) if pre_action_evaluated else float('nan'),
                'pre_action_severe_violation_count': float(info.get('pre_action_severe_violation_count', np.nan)) if pre_action_evaluated else float('nan'),
                'pre_action_max_under_voltage': float(info.get('pre_action_max_under_voltage', np.nan)) if pre_action_evaluated else float('nan'),
                'pre_action_max_over_voltage': float(info.get('pre_action_max_over_voltage', np.nan)) if pre_action_evaluated else float('nan'),
                'disturbance_mode': info.get('disturbance_mode', 'none'),
                'dist_t': info.get('dist_t', t),
                'load_scale': float(info.get('load_scale', 1.0)),
                'pv_scale': float(info.get('pv_scale', 1.0)),
                'step_active': int(bool(info.get('step_active', False))),
                'step_target': str(info.get('step_target', '')),
                'obs_noise_std': float(info.get('obs_noise_std', 0.0)),
                'obs_dropout_ratio': float(info.get('obs_dropout_ratio', 0.0)),
                'upstream_voltage_amp': float(info.get('upstream_voltage_amp', 0.0)),
                'upstream_voltage_scale': float(info.get('upstream_voltage_scale', 1.0)),
            }
        )
    return rows


def infer_num_agents(case: str) -> int:
    return {'33': 2, '69': 4, '141': 4, 'ober': 4, 'cartpole': 1}[case]


def default_steps(case: str) -> int:
    return 200 if case == 'cartpole' else 96


def load_env(
    case: str,
    num_agents: int,
    topology_mode: str,
    outage_k: int,
    outage_policy: str,
    outage_radius: int,
    avoid_slack_hops: int,
    topology_seed: int,
    contiguous_partition: bool,
    partition_seed: int,
    safety_mode: str = 'metrics',
    shield_low_v: float = 0.94,
    shield_high_v: float = 1.06,
    shield_min_q_action: float = 0.5,
    shield_p_cap_ratio: float = 0.85,
    action_protocol: str = LEGACY_ACTION_PROTOCOL,
    protocol_id: str = '',
    protocol_hash: str = '',
    profile_seed: int = 0,
    profile_scenario: str = 'nominal',
    profile_horizon: int = 96,
    profile_load_multiplier: float = 1.0,
):
    env_module = {
        '33': 'env_33',
        '69': 'env_69',
        '141': 'env_141',
        'ober': 'env_oberrhein',
        'cartpole': 'env_cartpole',
    }[case]
    mod = importlib.import_module(env_module)

    if case == 'cartpole':
        return mod.DistNetEnv(num_agents=num_agents)

    kwargs = dict(
        num_agents=num_agents,
        topology_mode=topology_mode,
        outage_k=outage_k,
        outage_policy=outage_policy,
        outage_radius=outage_radius,
        avoid_slack_hops=avoid_slack_hops,
        topology_seed=topology_seed,
        safety_mode=safety_mode,
        shield_low_v=shield_low_v,
        shield_high_v=shield_high_v,
        shield_min_q_action=shield_min_q_action,
        shield_p_cap_ratio=shield_p_cap_ratio,
        action_protocol=action_protocol,
        protocol_id=protocol_id,
        protocol_hash=protocol_hash,
        profile_seed=profile_seed,
        profile_scenario=profile_scenario,
        profile_horizon=profile_horizon,
        profile_load_multiplier=profile_load_multiplier,
    )
    try:
        return mod.DistNetEnv(**kwargs, contiguous_partition=contiguous_partition, partition_seed=partition_seed)
    except TypeError:
        # Backward compatibility: some env versions do not support partition args
        return mod.DistNetEnv(**kwargs)



def load_actors(
    env,
    ckpt_path: str,
    device,
    *,
    expected_protocol_id: str = '',
    expected_protocol_hash: str = '',
    expected_code_hash: str = '',
    expected_action_protocol: str = '',
    expected_profile_load_multiplier: float | None = None,
    require_protocol_match: bool = False,
):
    """Load actors (and optional bus-level encoders) from a checkpoint.

    Returns:
        actors: list[LocalActor]
        bus_encoders: list[AreaBusGCNEncoder] or None
        expected_state_dims: list[int] input dim expected by each actor
    """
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

    def infer_hidden_dim(sd: Dict[str, torch.Tensor]) -> int:
        w = sd.get('l1.weight', None)
        if isinstance(w, torch.Tensor) and w.dim() == 2:
            return int(w.shape[0])
        return 256

    hidden_dim = infer_hidden_dim(ckpt['actors'][0])

    actors = []
    expected_state_dims = []
    for i, sd in enumerate(ckpt['actors']):
        w = sd['l1.weight']
        state_dim = int(w.shape[1])
        expected_state_dims.append(state_dim)
        actor = LocalActor(state_dim, act_dims[i], hidden_dim=hidden_dim).to(device)
        actor.load_state_dict(sd, strict=True)
        actor.eval()
        actors.append(actor)

    bus_encoders = None
    bus_blob = ckpt.get('bus_encoders', None)
    if bus_blob is not None:
        bus_cfg = ckpt.get('bus_gnn_cfg', None) or {}
        embed_dim = int(bus_cfg.get('embed_dim', 0))
        hidden_dim_e = int(bus_cfg.get('hidden_dim', 64))
        num_layers = int(bus_cfg.get('num_layers', 2))
        weight_mode = str(bus_cfg.get('weight_mode', 'inv_z'))
        default_use_base_topology = not isinstance(bus_blob, list)
        use_base_topology = bool(bus_cfg.get('use_base_topology', default_use_base_topology))

        if embed_dim <= 0:
            # fallback: infer embed_dim = actor_state_dim - raw_obs_dim
            raw_obs_dims = [sp.shape[0] for sp in env.observation_space]
            embed_dim = max(0, expected_state_dims[0] - raw_obs_dims[0])

        if embed_dim > 0:
            be = _base_env(env)
            # Scheme-B: single shared global encoder stored as one state_dict
            if isinstance(bus_blob, dict):
                if build_global_bus_encoder is None:
                    raise RuntimeError(
                        "Checkpoint looks like Scheme-B global bus-GNN, but global_bus_gnn_encoder.py is not available."
                    )
                bus_encoders = build_global_bus_encoder(
                    be,
                    device=device,
                    embed_dim=embed_dim,
                    hidden_dim=hidden_dim_e,
                    num_layers=num_layers,
                    dropout=0.0,
                    weight_mode=weight_mode,
                    use_base_topology=use_base_topology,
                )
                bus_encoders.load_state_dict(bus_blob, strict=False)
                bus_encoders.eval()
            # Original local bus encoder: list of per-agent state_dicts
            elif isinstance(bus_blob, list):
                net_for_local = getattr(be, 'net_orig', be.net) if use_base_topology else be.net
                bus_encoders = build_bus_encoders(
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
                for e, sd_e in zip(bus_encoders, bus_blob):
                    e.load_state_dict(sd_e, strict=False)
                    e.eval()

    return actors, bus_encoders, expected_state_dims


def export_rollout(
    env,
    actors,
    bus_encoders,
    expected_state_dims,
    device,
    episodes: int,
    steps: int,
    return_agent_rows: bool = False,
    episode_seed_base: int = 12345,
):
    rows: List[Dict] = []
    agent_rows: List[Dict] = []
    agent_meta = _agent_meta_from_env(env) if return_agent_rows else []

    for ep in range(episodes):
        seed_all(int(episode_seed_base) + int(ep))
        obs_list = env.reset()
        _refresh_bus_encoders(env, bus_encoders)
        for t in range(steps):
            actions = []
            with torch.no_grad():
                obs_tensors = [torch.FloatTensor(obs_list[i]).unsqueeze(0).to(device) for i in range(len(actors))]
                z_list = None
                if bus_encoders is not None:
                    if GlobalBusGCNEncoder is not None and isinstance(bus_encoders, GlobalBusGCNEncoder):
                        z_list = bus_encoders(obs_tensors)
                    else:
                        z_list = [enc(o) for enc, o in zip(bus_encoders, obs_tensors)]

                for i in range(len(actors)):
                    o_raw = obs_tensors[i]
                    o = o_raw
                    if z_list is not None and expected_state_dims[i] > o_raw.shape[1]:
                        o = torch.cat([o_raw, z_list[i]], dim=1)
                    # fallback padding (if checkpoint expects extra dims but no encoder found)
                    if expected_state_dims[i] > o.shape[1]:
                        pad = torch.zeros((o.shape[0], expected_state_dims[i] - o.shape[1]), device=device)
                        o = torch.cat([o, pad], dim=1)
                    mean, _ = actors[i].forward(o)
                    a = torch.tanh(mean)  # deterministic
                    actions.append(a.cpu().numpy()[0])

            next_obs, rewards, done, info = env.step(actions)
            rsum = float(np.sum(rewards))

            # Collect key metrics (env populates these)
            row = {
                'episode': int(ep),
                't': int(t),
                'reward_sum': rsum,
                'v_min': float(info.get('v_min', np.nan)),
                'v_max': float(info.get('v_max', np.nan)),
                'v_viol_lin_total': float(info.get('v_viol_lin_total', np.nan)),
                'v_viol_sq_total': float(info.get('v_viol_sq_total', np.nan)),
                'p_loss': float(info.get('p_loss', np.nan)),
                'n_components': float(info.get('n_components', np.nan)),
            }
            for key in (
                'protocol_id',
                'protocol_hash',
                'action_protocol',
                'action_layout',
                'device_semantics_id',
                'compensator_device_table',
                'compensator_device_count',
                'legacy_shunt_compensator_count',
                'pv_q_ramp_ratio',
                'compensator_q_ramp_ratio',
                'compensator_q_limit_mvar',
                'profile_seed',
                'profile_base_seed',
                'profile_episode_seed',
                'profile_scenario',
                'profile_step',
                'base_load_scale',
                'profile_load_multiplier',
                'pv_available_ratio',
                'pv_available_mw_total',
                'pv_q_mvar_total',
                'svc_q_support_mvar_total',
                'reactive_action_l1',
                'reactive_action_delta_l1',
                'reactive_applied_delta_mvar_l1',
                'action_rate_limited_count',
                'inverter_capability_clip_count',
                'safety_mode',
                'voltage_constraint_min_pu',
                'voltage_constraint_max_pu',
                'severe_voltage_constraint_min_pu',
                'severe_voltage_constraint_max_pu',
                'bus_count',
                'voltage_cost',
                'violation_rate',
                'bus_time_violation_rate',
                'severe_violation_count',
                'severe_violation_rate',
                'min_voltage',
                'max_voltage',
                'max_under_voltage',
                'max_over_voltage',
                'episode_bus_time_violation_rate',
                'episode_severe_violation_rate',
                'violation_duration_steps',
                'current_violation_streak_steps',
                'max_violation_streak_steps',
                'recovery_time_steps',
                'recovery_event_count',
                'worst_step_voltage_cost',
                'cvar90_voltage_cost',
                'power_flow_failure_rate',
                'safe_projection_count',
                'safe_projection_l1_delta',
                'rule_shield_active',
                'power_flow_failed',
                'pre_action_pf_evaluated',
                'pre_action_power_flow_failed',
            ):
                default = 'off' if key == 'safety_mode' else '' if key in {
                    'protocol_id', 'protocol_hash', 'action_protocol',
                    'action_layout', 'device_semantics_id',
                    'compensator_device_table', 'profile_scenario'
                } else 0.0
                row[key] = info.get(key, default)
            row['rule_shield_active'] = int(bool(row.get('rule_shield_active', False)))
            row['power_flow_failed'] = int(bool(row.get('power_flow_failed', False)))
            row['converged'] = int(bool(info.get('converged', True)))
            pre_action_evaluated = bool(info.get('pre_action_pf_evaluated', False))
            row['pre_action_pf_evaluated'] = int(pre_action_evaluated)
            row['pre_action_power_flow_failed'] = int(bool(info.get('pre_action_power_flow_failed', False))) if pre_action_evaluated else float('nan')
            row['pre_action_converged'] = int(bool(info.get('pre_action_converged', False))) if pre_action_evaluated else float('nan')

            # Disturbance metadata (if ScenarioWrapper is enabled)
            row['disturbance_mode'] = info.get('disturbance_mode', 'none')
            row['dist_t'] = info.get('dist_t', t)
            row['load_scale'] = float(info.get('load_scale', 1.0))
            row['base_load_scale'] = float(info.get('base_load_scale', 1.0))
            row['profile_load_multiplier'] = float(
                info.get('profile_load_multiplier', 1.0)
            )
            row['pv_scale'] = float(info.get('pv_scale', 1.0))
            row['step_active'] = int(bool(info.get('step_active', False)))
            row['step_target'] = str(info.get('step_target', ''))
            row['obs_noise_std'] = float(info.get('obs_noise_std', 0.0))
            row['obs_dropout_ratio'] = float(info.get('obs_dropout_ratio', 0.0))
            row['upstream_voltage_amp'] = float(info.get('upstream_voltage_amp', 0.0))
            row['upstream_voltage_scale'] = float(info.get('upstream_voltage_scale', 1.0))
            row['topology_mode'] = str(info.get('topology_mode', 'static'))
            row['requested_topology_mode'] = str(info.get('requested_topology_mode', row['topology_mode']))
            row['effective_topology_mode'] = str(info.get('effective_topology_mode', row['topology_mode']))
            row['num_outages'] = int(info.get('num_outages', 0))
            row['outage_lines'] = json.dumps(list(info.get('outage_lines', [])))
            row['topology_fallback'] = int(bool(info.get('topology_fallback', False)))
            row['reconfig_fallback'] = int(bool(info.get('reconfig_fallback', False)))
            row['reconfig_candidate_id'] = str(info.get('reconfig_candidate_id', ''))
            row['reconfig_closed_tie'] = json.dumps(list(info.get('reconfig_closed_tie', [])))
            row['reconfig_open_line'] = int(info.get('reconfig_open_line', -1))
            row['reconfig_tie_line_idx'] = int(info.get('reconfig_tie_line_idx', -1))
            row['unsupplied_valid_bus_count'] = int(info.get('unsupplied_valid_bus_count', 0))
            row['unsupplied_valid_bus_ratio'] = float(info.get('unsupplied_valid_bus_ratio', 0.0))
            row['unsupplied_valid_bus_ids'] = json.dumps(list(info.get('unsupplied_valid_bus_ids', [])))
            row['unsupplied_load_p_mw'] = float(info.get('unsupplied_load_p_mw', 0.0))
            row['unsupplied_load_q_mvar'] = float(info.get('unsupplied_load_q_mvar', 0.0))
            row['topology_note'] = str(info.get('topology_note', ''))
            row.update(topology_step_fields(info))

            rows.append(row)
            if return_agent_rows:
                agent_rows.extend(
                    build_agent_rollout_rows(
                        episode=ep,
                        t=t,
                        obs_list=obs_list,
                        actions=actions,
                        rewards=rewards,
                        info=info,
                        agent_meta=agent_meta,
                    )
                )

            obs_list = next_obs
            if done:
                break

    if return_agent_rows:
        return rows, agent_rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', type=str, default='baseline', help='Label used in output file name (e.g., baseline / gnn / gnn_nobus)')
    ap.add_argument('--case', type=str, default='141', choices=['33', '69', '141', 'ober', 'cartpole'])
    ap.add_argument('--ckpt', type=str, required=True)

    # rollout controls
    ap.add_argument('--episodes', type=int, default=10)
    ap.add_argument('--steps', type=int, default=None)

    # topology shift / outages
    ap.add_argument('--topology_mode', type=str, default='static', choices=['static', 'random_reset', 'reconfig_reset', 'island_reset'])
    ap.add_argument('--outage_k', type=int, default=0)
    ap.add_argument('--outage_policy', type=str, default='local', choices=['global', 'local'])
    ap.add_argument('--outage_radius', type=int, default=2)
    ap.add_argument('--avoid_slack_hops', type=int, default=1)
    ap.add_argument('--topology_seed', type=int, default=0)
    ap.add_argument('--safety_mode', type=str, default='metrics', choices=['off', 'metrics', 'rule_shield'])
    ap.add_argument('--shield_low_v', type=float, default=0.94)
    ap.add_argument('--shield_high_v', type=float, default=1.06)
    ap.add_argument('--shield_min_q_action', type=float, default=0.5)
    ap.add_argument('--shield_p_cap_ratio', type=float, default=0.85)
    ap.add_argument(
        '--action_protocol',
        type=str,
        default=LEGACY_ACTION_PROTOCOL,
        choices=[LEGACY_ACTION_PROTOCOL, REACTIVE_ACTION_PROTOCOL],
    )
    ap.add_argument('--protocol_id', type=str, default='')
    ap.add_argument('--protocol_hash', type=str, default='')
    ap.add_argument('--code_hash', type=str, default='')
    ap.add_argument('--profile_seed', type=int, default=None)
    ap.add_argument(
        '--profile_scenario',
        type=str,
        default='nominal',
        choices=['nominal', 'high_load_low_pv', 'rapid_cloud', 'upstream_sag'],
    )
    ap.add_argument('--profile_horizon', type=int, default=96)
    ap.add_argument('--profile_load_multiplier', type=float, default=None)
    ap.add_argument('--require_protocol_match', action='store_true', default=False)

    ap.add_argument('--no_contiguous_partition', action='store_true', default=False)
    ap.add_argument('--partition_seed', type=int, default=0)

    # disturbances (A/B/C)
    ap.add_argument('--disturbance', type=str, default='none', choices=['none', 'tidal', 'step', 'tidal_step'])
    ap.add_argument('--reset_load_mode', type=str, default='keep', choices=['keep', 'base'])
    ap.add_argument('--tidal_period', type=int, default=96)
    ap.add_argument('--tidal_load_base', type=float, default=1.0)
    ap.add_argument('--tidal_load_amp', type=float, default=0.2)
    ap.add_argument('--tidal_pv_base', type=float, default=1.0)
    ap.add_argument('--tidal_pv_amp', type=float, default=0.5)
    ap.add_argument('--tidal_phase', type=float, default=0.0)
    ap.add_argument('--step_t', type=int, default=24)
    ap.add_argument('--step_factor', type=float, default=1.2)
    ap.add_argument('--step_target', type=str, default='random_agent', choices=['all', 'random_agent', 'agent0', 'agent1', 'agent2', 'agent3'])
    ap.add_argument('--dist_seed', type=int, default=0)
    ap.add_argument('--obs_noise_std', type=float, default=0.0)
    ap.add_argument('--obs_dropout_ratio', type=float, default=0.0)
    ap.add_argument('--upstream_voltage_amp', type=float, default=0.0)
    ap.add_argument('--episode_seed_base', type=int, default=12345,
                    help='Base RNG seed used to make per-episode rollouts reproducible.')

    ap.add_argument('--gpu', type=str, default='0')
    ap.add_argument('--device', type=str, default='auto',
                    help="Torch device: auto, cpu, cuda, or cuda:<id>. 'cuda' uses --gpu.")
    ap.add_argument('--out_dir', type=str, default='./rollouts')
    ap.add_argument('--export_agent_csv', action='store_true', default=False,
                    help='Also export a per-agent sidecar CSV with raw obs/action for offline explanation.')
    args = ap.parse_args()
    if str(args.action_protocol).lower() == REACTIVE_ACTION_PROTOCOL:
        try:
            args.protocol_id = require_explicit_reactive_protocol_id(
                args.action_protocol,
                args.protocol_id,
                context="export_rollout",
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
            str(args.disturbance).lower() != 'none'
            or str(args.reset_load_mode).lower() != 'keep'
            or float(args.upstream_voltage_amp) > 0.0
        ):
            ap.error(
                'reactive_only_vvc physical scenarios must use --profile_scenario; '
                'legacy disturbance/reset/upstream flags would double-apply the profile'
            )
    elif args.profile_load_multiplier is None:
        args.profile_load_multiplier = 1.0
    profile_seed = int(args.episode_seed_base if args.profile_seed is None else args.profile_seed)

    device = resolve_torch_device(args.device, args.gpu)
    num_agents = infer_num_agents(args.case)
    steps = int(args.steps) if args.steps is not None else default_steps(args.case)

    os.makedirs(args.out_dir, exist_ok=True)

    env = load_env(
        case=args.case,
        num_agents=num_agents,
        topology_mode=str(args.topology_mode).lower(),
        outage_k=int(args.outage_k),
        outage_policy=str(args.outage_policy).lower(),
        outage_radius=int(args.outage_radius),
        avoid_slack_hops=int(args.avoid_slack_hops),
        topology_seed=int(args.topology_seed),
        contiguous_partition=(not args.no_contiguous_partition),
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

    scenario_enabled = (
        str(args.disturbance).lower() != 'none'
        or str(args.reset_load_mode).lower() != 'keep'
        or float(args.obs_noise_std) > 0.0
        or float(args.obs_dropout_ratio) > 0.0
        or float(args.upstream_voltage_amp) > 0.0
    )
    if scenario_enabled:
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
        env = ScenarioWrapper(env, cfg)

    actors, bus_encoders, expected_state_dims = load_actors(
        env,
        args.ckpt,
        device,
        expected_protocol_id=str(args.protocol_id),
        expected_protocol_hash=str(args.protocol_hash),
        expected_code_hash=str(args.code_hash),
        expected_action_protocol=str(args.action_protocol).lower(),
        expected_profile_load_multiplier=float(args.profile_load_multiplier),
        require_protocol_match=bool(args.require_protocol_match),
    )

    rollout_out = export_rollout(
        env, actors, bus_encoders, expected_state_dims,
        device, episodes=int(args.episodes), steps=steps,
        return_agent_rows=bool(args.export_agent_csv),
        episode_seed_base=int(args.episode_seed_base),
    )
    if args.export_agent_csv:
        rows, agent_rows = rollout_out
    else:
        rows = rollout_out
    for row in rows:
        row['case'] = str(args.case)
        row['seed'] = int(args.topology_seed)
        row['topology_seed'] = int(args.topology_seed)
        row['action_layout'] = (
            REACTIVE_ACTION_LAYOUT
            if str(args.action_protocol).strip().lower() == REACTIVE_ACTION_PROTOCOL
            else LEGACY_ACTION_LAYOUT
        )
        row['action_metric_version'] = ACTION_METRIC_VERSION
        row['code_hash'] = str(args.code_hash)
    if args.export_agent_csv:
        for row in agent_rows:
            row['case'] = str(args.case)
            row['seed'] = int(args.topology_seed)
            row['topology_seed'] = int(args.topology_seed)
            row['action_layout'] = (
                REACTIVE_ACTION_LAYOUT
                if str(args.action_protocol).strip().lower() == REACTIVE_ACTION_PROTOCOL
                else LEGACY_ACTION_LAYOUT
            )
            row['action_metric_version'] = ACTION_METRIC_VERSION
            row['code_hash'] = str(args.code_hash)

    out_csv = os.path.join(
        args.out_dir,
        f"rollout_{args.algo}_{args.case}_{args.topology_mode}_k{args.outage_k}_seed{args.topology_seed}_dist{args.disturbance}.csv",
    )

    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Saved rollout CSV: {out_csv}")
    if args.export_agent_csv:
        out_agent_csv = os.path.join(
            args.out_dir,
            f"rollout_{args.algo}_{args.case}_{args.topology_mode}_k{args.outage_k}_seed{args.topology_seed}_dist{args.disturbance}_agent.csv",
        )
        with open(out_agent_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(agent_rows[0].keys()))
            w.writeheader()
            w.writerows(agent_rows)
        print(f"Saved agent rollout CSV: {out_agent_csv}")


if __name__ == '__main__':
    main()
