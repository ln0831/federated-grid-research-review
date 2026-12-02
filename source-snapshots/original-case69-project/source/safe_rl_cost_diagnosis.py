"""Diagnostic-only helpers for Safe RL Goal04B cost-model analysis."""

from __future__ import annotations

import csv
from contextlib import contextmanager
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from safe_rl_engineering import discounted_safety_returns, evaluating_modules
from safe_rl_cost_critic import (
    R0_COST_VALUE_ARCHITECTURE,
    cost_architecture_from_critics,
    joint_cost_from_components,
)
from safe_rl_finite_horizon import (
    N_STEP_TD,
    ONE_STEP_TD,
    CostValueSpec,
    finite_horizon_td_target,
    normalized_episode_position,
)


GOAL04B_PROTOCOL_ID = "case69_safe_rl_goal04b_cost_model_diagnosis_v1"
GOAL04B_STATUS = "DEVELOPMENT_DIAGNOSTIC_ONLY_NOT_FORMAL_SCIENCE"
GOAL04B_RUN_ROOT = Path(r"E:\Codex\case69_safe_rl_v1_runs_20260821\e2_goal04b")
GOAL04C_R1_RUN_ROOT = Path(r"E:\Codex\case69_safe_rl_v1_runs_20260821\e2_goal04c_r1")
GOAL04C_SMOKE_RUN_ROOT = Path(
    r"E:\Codex\case69_safe_rl_v1_runs_20260821\e2_goal04c_lagrangian_smoke"
)
GOAL04E_RUN_ROOT = Path(
    r"E:\Codex\case69_safe_rl_v1_runs_20260821\e2_goal04e"
)
ALLOWED_DIAGNOSTIC_ROOTS = (
    GOAL04B_RUN_ROOT,
    GOAL04C_R1_RUN_ROOT,
    GOAL04C_SMOKE_RUN_ROOT,
    GOAL04E_RUN_ROOT,
)
CALIBRATION_ACTION_SOURCE = "EXECUTED_ACTION"
BELLMAN_NEXT_ACTION_SOURCE = "CURRENT_POLICY_ACTION"
ACTOR_LOSS_ACTION_SOURCE = "CURRENT_POLICY_ACTION"


def protocol_path() -> Path:
    return Path(__file__).resolve().parents[1] / "protocols" / "safe_rl_goal04b_diagnosis_protocol.json"


def protocol_sha256() -> str:
    return hashlib.sha256(protocol_path().read_bytes()).hexdigest()


def load_protocol() -> dict[str, object]:
    payload = json.loads(protocol_path().read_text(encoding="utf-8"))
    if payload.get("protocol_id") != GOAL04B_PROTOCOL_ID:
        raise ValueError("Goal04B protocol identity mismatch")
    if payload.get("status") != GOAL04B_STATUS:
        raise ValueError("Goal04B must remain development diagnostic only")
    forbidden = (
        "architecture_change_allowed", "safety_cost_change_allowed",
        "reward_change_allowed", "actor_change_allowed",
        "lagrangian_change_allowed", "lambda_change_allowed",
        "federation_change_allowed", "formal_seeds_selected",
        "formal_training_started", "e100_allowed", "confirmation_allowed",
    )
    if any(payload.get(key) is not False for key in forbidden):
        raise ValueError("Goal04B protocol crossed a frozen boundary")
    if payload.get("formal_d_value") is not None:
        raise ValueError("Goal04B selected a formal safety budget")
    return payload


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _within_diagnostic_root(path: Path) -> bool:
    return any(_within(path, _resolved(root)) for root in ALLOWED_DIAGNOSTIC_ROOTS)


def validate_runtime_config(
    *, protocol_id: str, protocol_hash: str, output_root: str,
    case_name: str, topology_mode: str, device: str | torch.device,
    safe_rl_stage: str, seed: int, calibration_seed: int,
    epochs: int, steps_per_epoch: int, batch_size: int, hidden_dim: int,
    action_protocol: str, safety_mode: str,
    actor_lr: float, critic_lr: float, gamma: float, tau: float,
    dynamic_actor_method: str, dynamic_actor_e2_real_backprop: bool,
    dynamic_actor_smoke_override: bool, fed_round_every: int,
    fed_alpha: float, topology_beta: float,
    similarity_temperature: float, self_weight_floor: float,
) -> dict[str, object]:
    requested = any(str(value).strip() for value in (protocol_id, protocol_hash, output_root))
    if not requested:
        return {"enabled": False}
    if not all(str(value).strip() for value in (protocol_id, protocol_hash, output_root)):
        raise ValueError("Goal04B runtime identity is incomplete")
    protocol = load_protocol()
    if str(protocol_id).strip() != GOAL04B_PROTOCOL_ID:
        raise ValueError("Goal04B protocol ID mismatch")
    if str(protocol_hash).strip().lower() != protocol_sha256():
        raise ValueError("Goal04B protocol hash mismatch")
    expected = {
        "case": (str(case_name), str(protocol["case"])),
        "topology": (str(topology_mode), str(protocol["topology_mode"])),
        "device": (str(device), str(protocol["device"])),
        "stage": (str(safe_rl_stage), str(protocol["safe_rl_stage"])),
        "seed": (int(seed), int(protocol["training_seed"])),
        "calibration_seed": (int(calibration_seed), int(protocol["calibration_seed"])),
        "epochs": (int(epochs), int(protocol["epochs"])),
        "steps_per_epoch": (int(steps_per_epoch), int(protocol["steps_per_epoch"])),
        "batch_size": (int(batch_size), int(protocol["batch_size"])),
        "hidden_dim": (int(hidden_dim), int(protocol["hidden_dim"])),
        "action_protocol": (str(action_protocol), "reactive_only_vvc"),
        "safety_mode": (str(safety_mode), "metrics"),
        "method": (
            str(dynamic_actor_method),
            str(protocol["federation"]["method_id"]),
        ),
        "real_backprop": (bool(dynamic_actor_e2_real_backprop), True),
        "smoke_override": (bool(dynamic_actor_smoke_override), True),
        "fed_round_every": (
            int(fed_round_every),
            int(protocol["federation"]["runtime_fed_round_every"]),
        ),
    }
    for label, (observed, locked) in expected.items():
        if observed != locked:
            raise ValueError(f"Goal04B {label} mismatch: {observed!r} != {locked!r}")
    locked_floats = {
        "actor_lr": (actor_lr, protocol["actor_lr"]),
        "critic_lr": (critic_lr, protocol["critic_lr"]),
        "gamma": (gamma, protocol["gamma"]),
        "tau": (tau, protocol["tau"]),
        "fed_alpha": (fed_alpha, protocol["federation"]["fed_alpha"]),
        "topology_beta": (topology_beta, protocol["federation"]["topology_beta"]),
        "similarity_temperature": (
            similarity_temperature,
            protocol["federation"]["similarity_temperature"],
        ),
        "self_weight_floor": (
            self_weight_floor,
            protocol["federation"]["self_weight_floor"],
        ),
    }
    for label, (observed, locked) in locked_floats.items():
        if not np.isclose(float(observed), float(locked), rtol=0.0, atol=1e-12):
            raise ValueError(f"Goal04B {label} mismatch: {observed!r} != {locked!r}")
    selected = _resolved(output_root)
    if selected != _resolved(GOAL04B_RUN_ROOT):
        raise ValueError("Goal04B output root identity mismatch")
    return {
        "enabled": True,
        "protocol_id": GOAL04B_PROTOCOL_ID,
        "protocol_hash": protocol_sha256(),
        "output_root": str(selected),
        "calibration_seed": int(calibration_seed),
        "checkpoint_epochs": [int(value) for value in protocol["checkpoint_epochs"]],
        "calibration_episodes": int(protocol["calibration_episodes"]),
        "alignment_sample_count": int(protocol["alignment_sample_count"]),
        "status": GOAL04B_STATUS,
    }


@contextmanager
def preserve_global_rng_state():
    """Keep calibration collection from changing the training RNG streams."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def array_identity(values: Sequence[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = np.asarray(value, dtype=np.float32)
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def validate_transition_alignment(
    episode_ids: Sequence[int], timesteps: Sequence[int], dones: Sequence[bool],
) -> None:
    if not (len(episode_ids) == len(timesteps) == len(dones)) or not dones:
        raise ValueError("diagnostic transition metadata is empty or misaligned")
    expected_episode = int(episode_ids[0])
    expected_timestep = 0
    for episode, timestep, done in zip(episode_ids, timesteps, dones):
        if int(episode) != expected_episode or int(timestep) != expected_timestep:
            raise ValueError("diagnostic episode/timestep alignment failure")
        if bool(done):
            expected_episode += 1
            expected_timestep = 0
        else:
            expected_timestep += 1
    if not bool(dones[-1]):
        raise ValueError("diagnostic calibration trajectory must end at terminal")


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    x = np.asarray(left, dtype=np.float64).reshape(-1)
    y = np.asarray(right, dtype=np.float64).reshape(-1)
    if x.size < 2 or x.size != y.size or np.std(x) <= 0.0 or np.std(y) <= 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def calibration_metrics(predicted: Sequence[float], realized: Sequence[float]) -> dict[str, object]:
    prediction = np.asarray(predicted, dtype=np.float64).reshape(-1)
    actual = np.asarray(realized, dtype=np.float64).reshape(-1)
    if prediction.size == 0 or prediction.size != actual.size:
        raise ValueError("diagnostic prediction/label count mismatch")
    if not np.isfinite(prediction).all() or not np.isfinite(actual).all():
        raise ValueError("diagnostic prediction/label contains NaN/Inf")
    error = prediction - actual
    threshold = float(np.quantile(actual, 0.90))
    severe = actual >= threshold
    nonsevere = ~severe
    severe_mean = float(np.mean(prediction[severe]))
    nonsevere_mean = float(np.mean(prediction[nonsevere]))
    return {
        "sample_count": int(actual.size),
        "predicted_mean": float(np.mean(prediction)),
        "predicted_std": float(np.std(prediction)),
        "realized_mean": float(np.mean(actual)),
        "realized_std": float(np.std(actual)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "pearson": correlation(prediction, actual),
        "spearman": correlation(_rankdata(prediction), _rankdata(actual)),
        "severe_threshold_q90": threshold,
        "severe_predicted_mean": severe_mean,
        "nonsevere_predicted_mean": nonsevere_mean,
        "severe_ranking_margin": severe_mean - nonsevere_mean,
        "finite": True,
    }


def calibration_joint_cost(
    cost_critics: Sequence[torch.nn.Module], cost_mixer: torch.nn.Module,
    states: Sequence[torch.Tensor], executed_actions: Sequence[torch.Tensor],
    node_features: torch.Tensor | None,
    time_context: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate Qc(s_t,a_t) using only the supplied executed/replay actions."""
    if not (len(cost_critics) == len(states) == len(executed_actions)):
        raise ValueError("calibration critic/state/executed-action count mismatch")
    mix_values, residuals = [], []
    for critic, state, action in zip(cost_critics, states, executed_actions):
        if time_context is None:
            mix_value, residual = critic(state, action)
        else:
            mix_value, residual = critic(state, action, time_context)
        mix_values.append(mix_value)
        residuals.append(residual)
    return cost_mixer(
        torch.cat(mix_values, dim=1), ctx=None, node_feat=node_features
    ) + sum(residuals)


def graph_mixer_components(
    mixer: torch.nn.Module, c_values: torch.Tensor,
    node_features: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Mirror GraphMixer.forward in eval mode and expose its true branches."""
    batch, agents = c_values.shape
    x_mlp = F.relu(mixer.mlp_l1(c_values))
    x_mlp = F.relu(mixer.mlp_l2(x_mlp))
    q_mlp = mixer.head_mlp(x_mlp)
    if not mixer.gat_enabled:
        zeros = torch.zeros_like(q_mlp)
        return {"mlp": q_mlp, "gat": zeros, "gate": zeros, "gat_contribution": zeros, "combined": q_mlp}
    ids = torch.arange(agents, device=c_values.device)
    id_features = mixer.agent_emb(ids).unsqueeze(0).expand(batch, -1, -1)
    if mixer.node_feat_dim > 0:
        if node_features is None:
            node_features = torch.zeros(
                (batch, agents, mixer.node_feat_dim),
                dtype=c_values.dtype, device=c_values.device,
            )
        graph_input = torch.cat([c_values.unsqueeze(-1), id_features, node_features], dim=-1)
    else:
        graph_input = torch.cat([c_values.unsqueeze(-1), id_features], dim=-1)
    h1 = mixer.ln1(mixer.gat1(graph_input, mixer.adj))
    h2 = mixer.gat2(h1, mixer.adj)
    hidden = mixer.ln2(torch.relu(h2 + h1))
    q_gat = mixer.head_gat(hidden.mean(dim=1))
    gate = torch.sigmoid(mixer.gate(c_values))
    contribution = gate * mixer.gat_scale * q_gat
    return {
        "mlp": q_mlp, "gat": q_gat, "gate": gate,
        "gat_contribution": contribution, "combined": q_mlp + contribution,
    }


def parameter_l2_distance(left: Iterable[torch.nn.Module], right: Iterable[torch.nn.Module]) -> float:
    squared = 0.0
    for source, target in zip(left, right):
        for source_parameter, target_parameter in zip(source.parameters(), target.parameters()):
            difference = source_parameter.detach() - target_parameter.detach()
            squared += float(torch.sum(difference * difference).cpu().item())
    return float(math.sqrt(squared))


def write_csv_no_overwrite(path: str | Path, rows: Sequence[dict[str, object]]) -> None:
    target = _resolved(path)
    if target.exists():
        raise FileExistsError(target)
    if not _within_diagnostic_root(target):
        raise ValueError("diagnostic CSV must stay under an isolated run root")
    if not rows:
        raise ValueError("Goal04B CSV rows must not be empty")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def hand_checked_returns(costs: Sequence[float], dones: Sequence[bool], gamma: float) -> np.ndarray:
    return discounted_safety_returns(costs, dones, gamma=gamma)


def collect_calibration_dataset(
    *, env, actors: Sequence[torch.nn.Module], bus_encoders,
    num_agents: int, device: torch.device, episodes: int, steps_per_episode: int,
    compute_embeddings, refresh_bus_encoders,
) -> dict[str, object]:
    """Collect a fixed independent trajectory with deterministic executed actions."""
    observations = [[] for _ in range(num_agents)]
    actions = [[] for _ in range(num_agents)]
    next_observations = [[] for _ in range(num_agents)]
    costs, dones, episode_ids, timesteps = [], [], [], []
    state_ids, action_ids, topology_ids = [], [], []
    modules = [*actors]
    if bus_encoders is not None:
        modules.extend(
            [bus_encoders]
            if isinstance(bus_encoders, torch.nn.Module)
            else list(bus_encoders)
        )
    with evaluating_modules(modules):
        for episode in range(int(episodes)):
            obs = env.reset()
            refresh_bus_encoders(env, bus_encoders)
            for timestep in range(int(steps_per_episode)):
                raw = [
                    torch.as_tensor(value, dtype=torch.float32, device=device).unsqueeze(0)
                    for value in obs
                ]
                with torch.no_grad():
                    embeddings = (
                        compute_embeddings(bus_encoders, raw, detach=True)
                        if bus_encoders is not None else None
                    )
                    selected_actions = []
                    for index in range(num_agents):
                        state = (
                            torch.cat([raw[index], embeddings[index]], dim=1)
                            if embeddings is not None else raw[index]
                        )
                        mean, _ = actors[index].forward(state)
                        selected_actions.append(
                            torch.tanh(mean).cpu().numpy()[0].astype(np.float32)
                        )
                next_obs, _, done, info = env.step(selected_actions)
                if "safety_cost" not in info:
                    raise RuntimeError("Goal04B calibration environment omitted safety_cost")
                state_arrays = [np.asarray(value, dtype=np.float32).copy() for value in obs]
                action_arrays = [np.asarray(value, dtype=np.float32).copy() for value in selected_actions]
                next_arrays = [np.asarray(value, dtype=np.float32).copy() for value in next_obs]
                for index in range(num_agents):
                    observations[index].append(state_arrays[index])
                    actions[index].append(action_arrays[index])
                    next_observations[index].append(next_arrays[index])
                costs.append(float(info["safety_cost"]))
                dones.append(bool(done))
                episode_ids.append(int(episode))
                timesteps.append(int(timestep))
                state_ids.append(array_identity(state_arrays))
                action_ids.append(array_identity(action_arrays))
                topology_ids.append(str(info.get("topology_hash_after", "")))
                obs = next_obs
                if done:
                    break
    validate_transition_alignment(episode_ids, timesteps, dones)
    expected = int(episodes) * int(steps_per_episode)
    if len(costs) != expected:
        raise RuntimeError(f"Goal04B calibration collected {len(costs)} != {expected}")
    return {
        "obs": [np.asarray(value, dtype=np.float32) for value in observations],
        "actions": [np.asarray(value, dtype=np.float32) for value in actions],
        "next_obs": [np.asarray(value, dtype=np.float32) for value in next_observations],
        "costs": np.asarray(costs, dtype=np.float64),
        "dones": np.asarray(dones, dtype=bool),
        "episode_ids": np.asarray(episode_ids, dtype=np.int64),
        "timesteps": np.asarray(timesteps, dtype=np.int64),
        "state_ids": state_ids,
        "action_ids": action_ids,
        "topology_ids": topology_ids,
        "prediction_action_source": CALIBRATION_ACTION_SOURCE,
    }


def save_calibration_dataset(path: str | Path, dataset: dict[str, object]) -> str:
    target = _resolved(path)
    if target.exists():
        raise FileExistsError(target)
    if not _within_diagnostic_root(target):
        raise ValueError("diagnostic dataset must stay under an isolated run root")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "costs": dataset["costs"], "dones": dataset["dones"],
        "episode_ids": dataset["episode_ids"], "timesteps": dataset["timesteps"],
        "state_ids": np.asarray(dataset["state_ids"]),
        "action_ids": np.asarray(dataset["action_ids"]),
        "topology_ids": np.asarray(dataset["topology_ids"]),
    }
    for index, value in enumerate(dataset["obs"]):
        payload[f"obs_{index}"] = value
    for index, value in enumerate(dataset["actions"]):
        payload[f"actions_{index}"] = value
    for index, value in enumerate(dataset["next_obs"]):
        payload[f"next_obs_{index}"] = value
    np.savez_compressed(target, **payload)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def calibration_horizon_components(
    dataset: dict[str, object], *, horizon: int, gamma: float,
) -> dict[str, object]:
    """Build exact same-episode finite-horizon targets for calibration."""

    count = len(dataset["costs"])
    n_step = int(horizon)
    if n_step < 1:
        raise ValueError("calibration Cost horizon must be positive")
    episodes = np.asarray(dataset["episode_ids"], dtype=np.int64)
    costs = np.asarray(dataset["costs"], dtype=np.float64)
    dones = np.asarray(dataset["dones"], dtype=bool)
    empirical = np.zeros(count, dtype=np.float64)
    terminal = np.zeros(count, dtype=np.float64)
    discounts = np.zeros(count, dtype=np.float64)
    end_indices = np.zeros(count, dtype=np.int64)
    steps_used = np.zeros(count, dtype=np.int64)
    for start in range(count):
        episode = int(episodes[start])
        ended = False
        used = 0
        final = start
        for offset in range(n_step):
            index = start + offset
            if index >= count or int(episodes[index]) != episode:
                raise RuntimeError("calibration horizon crossed an episode boundary")
            empirical[start] += float(gamma) ** offset * costs[index]
            final = index
            used += 1
            if dones[index]:
                terminal[start] = 1.0
                ended = True
                break
        if not ended and used != n_step:
            raise RuntimeError("calibration horizon is incomplete")
        end_indices[start] = final
        steps_used[start] = used
        discounts[start] = float(gamma) ** used
    return {
        "empirical_cost_return": empirical,
        "bootstrap_done": terminal,
        "bootstrap_discount": discounts,
        "end_indices": end_indices,
        "steps_used": steps_used,
        "next_obs": [np.asarray(value)[end_indices] for value in dataset["next_obs"]],
        "next_timesteps": np.asarray(dataset["timesteps"])[end_indices] + 1,
    }


def evaluate_calibration_dataset(
    *, dataset: dict[str, object], epoch: int,
    actors: Sequence[torch.nn.Module], bus_encoders, target_bus_encoders,
    cost_critics: Sequence[torch.nn.Module],
    target_cost_critics: Sequence[torch.nn.Module],
    cost_mixer: torch.nn.Module, target_cost_mixer: torch.nn.Module,
    device: torch.device, gamma: float, compute_embeddings, node_feature_builder,
    time_context_enabled: bool = False,
    episode_length: int | None = None,
    cost_target_type: str = ONE_STEP_TD,
    n_step_horizon: int = 1,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    spec = CostValueSpec(
        time_context_enabled=time_context_enabled,
        time_context_definition=(
            "EPISODE_POSITION_TAU" if time_context_enabled else "NONE"
        ),
        cost_target_type=cost_target_type,
        n_step_horizon=n_step_horizon,
    ).validated()
    horizon = calibration_horizon_components(
        dataset,
        horizon=spec.n_step_horizon,
        gamma=gamma,
    )
    raw_states = [torch.as_tensor(value, dtype=torch.float32, device=device) for value in dataset["obs"]]
    next_raw_states = [torch.as_tensor(value, dtype=torch.float32, device=device) for value in horizon["next_obs"]]
    executed_actions = [torch.as_tensor(value, dtype=torch.float32, device=device) for value in dataset["actions"]]
    costs = torch.as_tensor(dataset["costs"], dtype=torch.float32, device=device).reshape(-1, 1)
    dones = torch.as_tensor(dataset["dones"], dtype=torch.float32, device=device).reshape(-1, 1)
    time_context = None
    next_time_context = None
    if time_context_enabled:
        if episode_length is None:
            raise ValueError("time-aware calibration requires episode_length")
        tau = normalized_episode_position(dataset["timesteps"], int(episode_length))
        next_tau = normalized_episode_position(
            np.minimum(np.asarray(horizon["next_timesteps"]), int(episode_length) - 1),
            int(episode_length),
        )
        time_context = torch.as_tensor(tau, dtype=torch.float32, device=device).reshape(-1, 1)
        next_time_context = torch.as_tensor(next_tau, dtype=torch.float32, device=device).reshape(-1, 1)
    modules = [*actors, *cost_critics, *target_cost_critics, cost_mixer, target_cost_mixer]
    for encoders in (bus_encoders, target_bus_encoders):
        if encoders is not None:
            modules.extend([encoders] if isinstance(encoders, torch.nn.Module) else list(encoders))
    with evaluating_modules(modules):
        with torch.no_grad():
            embeddings = compute_embeddings(bus_encoders, raw_states, detach=True)
            next_policy_embeddings = compute_embeddings(bus_encoders, next_raw_states, detach=True)
            next_target_embeddings = compute_embeddings(target_bus_encoders, next_raw_states, detach=True)
            states = [torch.cat([raw, embedding], dim=1) for raw, embedding in zip(raw_states, embeddings)]
            next_policy_states = [torch.cat([raw, embedding], dim=1) for raw, embedding in zip(next_raw_states, next_policy_embeddings)]
            next_target_states = [torch.cat([raw, embedding], dim=1) for raw, embedding in zip(next_raw_states, next_target_embeddings)]
            node_features = node_feature_builder(raw_states)
            next_node_features = node_feature_builder(next_raw_states)
            local_mix, local_residual = [], []
            for critic, state, action in zip(cost_critics, states, executed_actions):
                mixed, residual = critic(state, action, time_context)
                local_mix.append(mixed)
                local_residual.append(residual)
            mix_input = torch.cat(local_mix, dim=1)
            branches = graph_mixer_components(cost_mixer, mix_input, node_features)
            architecture = cost_architecture_from_critics(cost_critics)
            target_architecture = cost_architecture_from_critics(
                target_cost_critics
            )
            if target_architecture != architecture:
                raise ValueError("online/target Cost architecture mismatch")
            prediction = (
                branches["combined"] + sum(local_residual)
                if architecture == R0_COST_VALUE_ARCHITECTURE
                else branches["combined"]
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(44000 + int(epoch))
                next_actions = [
                    actor.sample(state)[0].detach()
                    for actor, state in zip(actors, next_policy_states)
                ]
            target_mix, target_residual = [], []
            for critic, state, action in zip(target_cost_critics, next_target_states, next_actions):
                mixed, residual = critic(state, action, next_time_context)
                target_mix.append(mixed)
                target_residual.append(residual)
            target_next = joint_cost_from_components(
                mixer=target_cost_mixer,
                mix_values=target_mix,
                residuals=target_residual,
                node_features=next_node_features,
                cost_value_architecture=target_architecture,
            )
            empirical_return = torch.as_tensor(
                horizon["empirical_cost_return"], dtype=torch.float32, device=device
            ).reshape(-1, 1)
            bootstrap_done = torch.as_tensor(
                horizon["bootstrap_done"], dtype=torch.float32, device=device
            ).reshape(-1, 1)
            bootstrap_discount = torch.as_tensor(
                horizon["bootstrap_discount"], dtype=torch.float32, device=device
            ).reshape(-1, 1)
            bellman_target = finite_horizon_td_target(
                empirical_return,
                bootstrap_done,
                bootstrap_discount,
                target_next,
            )
    predicted_np = prediction.cpu().numpy().reshape(-1)
    realized = discounted_safety_returns(dataset["costs"], dataset["dones"], gamma=float(gamma))
    summary = calibration_metrics(predicted_np, realized)
    residual = predicted_np - bellman_target.cpu().numpy().reshape(-1)
    empirical_np = empirical_return.cpu().numpy().reshape(-1)
    bootstrap_np = (
        bootstrap_discount * (1.0 - bootstrap_done) * target_next
    ).cpu().numpy().reshape(-1)
    total_magnitude = np.abs(empirical_np) + np.abs(bootstrap_np) + 1e-12
    bootstrap_fraction = np.abs(bootstrap_np) / total_magnitude
    empirical_std = float(np.std(empirical_np))
    bootstrap_std = float(np.std(bootstrap_np))
    summary.update({
        "epoch": int(epoch),
        "bellman_residual_mean": float(np.mean(residual)),
        "bellman_residual_std": float(np.std(residual)),
        "bellman_residual_mae": float(np.mean(np.abs(residual))),
        "bellman_residual_rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "bellman_residual_positive_fraction": float(np.mean(residual > 0.0)),
        "online_target_cost_critic_l2": parameter_l2_distance(cost_critics, target_cost_critics),
        "online_target_cost_mixer_l2": parameter_l2_distance([cost_mixer], [target_cost_mixer]),
        "prediction_action_source": CALIBRATION_ACTION_SOURCE,
        "bellman_next_action_source": BELLMAN_NEXT_ACTION_SOURCE,
        "cost_value_architecture": architecture,
        "direct_residual_used_in_joint": (
            architecture == R0_COST_VALUE_ARCHITECTURE
        ),
        "time_context_enabled": bool(time_context_enabled),
        "time_context_definition": (
            "EPISODE_POSITION_TAU" if time_context_enabled else "NONE"
        ),
        "cost_target_type": spec.cost_target_type,
        "n_step_horizon": spec.n_step_horizon,
        "cost_value_identity": spec.identity,
        "empirical_cost_return_std": empirical_std,
        "bootstrap_std": bootstrap_std,
        "target_std": float(np.std(bellman_target.cpu().numpy())),
        "bootstrap_dominance_ratio": (
            bootstrap_std / empirical_std if empirical_std > 0.0 else float("inf")
        ),
        "bootstrap_fraction_median": float(np.median(bootstrap_fraction)),
        "bootstrap_fraction_q90": float(np.quantile(bootstrap_fraction, 0.9)),
        "immediate_return_fraction_median": float(
            np.median(np.abs(empirical_np) / total_magnitude)
        ),
    })
    arrays = {
        "mixer_mlp": branches["mlp"].cpu().numpy().reshape(-1),
        "mixer_gat": branches["gat"].cpu().numpy().reshape(-1),
        "mixer_gate": branches["gate"].cpu().numpy().reshape(-1),
        "mixer_gat_contribution": branches["gat_contribution"].cpu().numpy().reshape(-1),
        "mixer_combined": branches["combined"].cpu().numpy().reshape(-1),
        "target_next_q": target_next.cpu().numpy().reshape(-1),
        "bellman_target": bellman_target.cpu().numpy().reshape(-1),
    }
    local_mix_arrays = [value.cpu().numpy().reshape(-1) for value in local_mix]
    local_residual_arrays = [
        value.cpu().numpy().reshape(-1) for value in local_residual
    ]
    local_total = [
        (mixed + residual_value).cpu().numpy().reshape(-1)
        for mixed, residual_value in zip(local_mix, local_residual)
    ]
    rows = []
    for index in range(predicted_np.size):
        row = {
            "epoch": int(epoch), "transition_index": int(index),
            "episode_id": int(dataset["episode_ids"][index]),
            "timestep": int(dataset["timesteps"][index]),
            "episode_position_tau": (
                float(time_context[index, 0].cpu().item())
                if time_context is not None else ""
            ),
            "state_identity": dataset["state_ids"][index],
            "executed_action_identity": dataset["action_ids"][index],
            "prediction_action_source": CALIBRATION_ACTION_SOURCE,
            "cost_value_architecture": architecture,
            "cost_value_identity": spec.identity,
            "cost_target_type": spec.cost_target_type,
            "n_step_horizon": spec.n_step_horizon,
            "target_steps_used": int(horizon["steps_used"][index]),
            "empirical_cost_return": float(empirical_np[index]),
            "bootstrap_component": float(bootstrap_np[index]),
            "direct_residual_status": (
                "USED_IN_JOINT_COST_VALUE"
                if architecture == R0_COST_VALUE_ARCHITECTURE
                else "NOT_USED_IN_JOINT_COST_VALUE"
            ),
            "topology_identity": dataset["topology_ids"][index],
            "safety_cost_t": float(dataset["costs"][index]),
            "done": bool(dataset["dones"][index]),
            "predicted_Qc_executed_action": float(predicted_np[index]),
            "realized_Gc": float(realized[index]),
            "prediction_error": float(predicted_np[index] - realized[index]),
            "local_Q1": float(local_total[0][index]),
            "local_Q2": float(local_total[1][index]),
            "local_Q3": float(local_total[2][index]),
            "local_Q4": float(local_total[3][index]),
            "local_mix_Q1": float(local_mix_arrays[0][index]),
            "local_mix_Q2": float(local_mix_arrays[1][index]),
            "local_mix_Q3": float(local_mix_arrays[2][index]),
            "local_mix_Q4": float(local_mix_arrays[3][index]),
            "local_residual_Q1": float(local_residual_arrays[0][index]),
            "local_residual_Q2": float(local_residual_arrays[1][index]),
            "local_residual_Q3": float(local_residual_arrays[2][index]),
            "local_residual_Q4": float(local_residual_arrays[3][index]),
            "mixer_MLP": float(arrays["mixer_mlp"][index]),
            "mixer_GAT": float(arrays["mixer_gat"][index]),
            "mixer_gate": float(arrays["mixer_gate"][index]),
            "mixer_gat_contribution": float(arrays["mixer_gat_contribution"][index]),
            "mixer_combined": float(arrays["mixer_combined"][index]),
            "joint_Qc": float(predicted_np[index]),
            "target_next_Qc": float(arrays["target_next_q"][index]),
            "bellman_target": float(arrays["bellman_target"][index]),
            "bellman_residual": float(residual[index]),
        }
        rows.append(row)
    return summary, rows
