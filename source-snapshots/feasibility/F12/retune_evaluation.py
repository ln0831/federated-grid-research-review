"""Paired deterministic/stochastic development evaluation of September policies.

Derived from the original fixed-scene evaluator. Physics, reward scoring, scene
hashes and full-horizon checks are preserved. Policy sampling is isolated from
training RNG and uses a fixed, per-scene noise seed shared across candidates.
"""

from __future__ import annotations

import csv
import importlib
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from reward_variants import (
    GzipJsonlWriter, RewardConfig, capture_voltage_snapshot, controlled_q_by_agent,
    environment_mapping_identity, flatten_vectors,
)
from sac_rf_metrics import TransitionScorer, isolated_evaluation, physical_step, summarize_episode


def build_environment(opts, scene_seed: int):
    env_class = importlib.import_module(f"env_{opts.case_name}").DistNetEnv
    env = env_class(
        num_agents=opts.num_agents,
        execution_state=bool(getattr(opts, "retune_execution_state", False)),
        action_parameterization=getattr(opts, "retune_action_parameterization", "absolute_q"),
        partition_graph_mode="active_physical_graph",
        contiguous_partition=getattr(opts, "contiguous_partition", True),
        partition_seed=getattr(opts, "partition_seed", 0),
        topology_mode="static", topology_seed=int(scene_seed),
        safety_mode="metrics", safe_rl_enabled=getattr(opts, "safe_rl_enabled", False),
        safe_rl_stage=getattr(opts, "safe_rl_stage", "baseline"),
        action_protocol=opts.action_protocol, protocol_id=opts.protocol_id,
        protocol_hash=opts.protocol_hash, profile_seed=int(scene_seed),
        profile_scenario="nominal", profile_horizon=96,
        profile_load_multiplier=opts.profile_load_multiplier,
    )
    env._sac_rf_pf_timing = True
    return env


def verify_scene_profile(env, scene):
    profile = env._vvc_state.profile
    digest = hashlib.sha256()
    for array in (profile.load_scale, profile.pv_available_ratio, profile.upstream_voltage_pu):
        digest.update(array.astype("<f8").tobytes())
    if profile.seed != scene["profile_seed"] or digest.hexdigest() != scene["profile_arrays_sha256"]:
        raise ValueError("actual scene arrays differ from frozen manifest")


def policy_actions(opts, actors, bus_encoders, obs, evaluation_mode):
    tensors = [torch.as_tensor(x, dtype=torch.float32, device=opts.device).unsqueeze(0) for x in obs]
    embeddings = None
    if bus_encoders is not None:
        from train_gnn import compute_bus_embeddings
        embeddings = compute_bus_embeddings(bus_encoders, tensors, detach=True)
    actions = []
    for i, (actor, tensor) in enumerate(zip(actors, tensors)):
        if embeddings is not None:
            tensor = torch.cat([tensor, embeddings[i]], dim=1)
        if evaluation_mode == "deterministic":
            mean, _ = actor(tensor)
            action = torch.tanh(mean)
        else:
            action, _ = actor.sample(tensor)
        actions.append(action.cpu().numpy()[0])
    return actions


def evaluate_scenes(*, opts, actors, reward_config: RewardConfig, scenes: list[dict],
                    environment_mapping: dict, output_root: Path, completed_epoch: int,
                    bus_encoders=None, evaluation_mode="deterministic") -> tuple[list[dict], dict]:
    if evaluation_mode not in {"deterministic", "stochastic"}:
        raise ValueError("Unknown evaluation policy mode")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    modules = list(actors)
    if bus_encoders is not None:
        modules.extend(list(bus_encoders) if isinstance(bus_encoders, (list, tuple)) else [bus_encoders])
    episodes = []
    with isolated_evaluation(modules):
        for scene in scenes:
            rows = []
            trace = None
            failure_stage = "build_environment"
            try:
                env = build_environment(opts, int(scene["profile_seed"]))
                failure_stage = "environment_mapping"
                actual_mapping = environment_mapping_identity(env)
                if actual_mapping != environment_mapping:
                    raise ValueError("evaluation ownership differs from training")
                if int(env.episode_idx) != 0:
                    raise ValueError("fresh scene environment must start at episode index zero")
                failure_stage = "environment_reset"
                obs = env.reset()
                failure_stage = "scene_profile_verification"
                verify_scene_profile(env, scene)
                policy_noise_seed = (int(scene["profile_seed"]) + 104729) % (2**31 - 1)
                torch.manual_seed(policy_noise_seed)
                if opts.device.type == "cuda":
                    torch.cuda.manual_seed_all(policy_noise_seed)
                previous_action = [0.0 for space in env.action_space for _ in range(space.shape[0])]
                previous_q = flatten_vectors(controlled_q_by_agent(env))
                scorer = TransitionScorer(reward_config)
                trace = GzipJsonlWriter(output_root / f"{scene['scene_id']}.jsonl.gz")
                failure_stage = "scene_steps"
                for step in range(96):
                    state = capture_voltage_snapshot(env)
                    start = time.perf_counter()
                    actions = policy_actions(opts, actors, bus_encoders, obs, evaluation_mode)
                    if opts.device.type == "cuda":
                        torch.cuda.synchronize(opts.device)
                    inference_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    obs, base, done, info = env.step(actions)
                    step_seconds = time.perf_counter() - start
                    _, scores = scorer.score(transition_index=step, base_rewards=base, env=env,
                                             done=done, info=info, state=state)
                    row = physical_step(env=env, actions=actions, previous_actions=previous_action,
                                        previous_q=previous_q, info=info, rewards=scores,
                                        env_step_seconds=step_seconds, inference_seconds=inference_seconds)
                    if int(row["profile_episode_seed"]) != int(scene["profile_seed"]):
                        raise ValueError("evaluation profile advanced to a different frozen scene")
                    row.update(scene_id=scene["scene_id"], completed_epochs=int(completed_epoch),
                               env_steps=int(completed_epoch) * 96, step_in_scene=step + 1)
                    # Same continuous mean-voltage cost for S0 and P0.
                    # PF failure retains the original categorical sentinel 1.0.
                    row["safety_cost_t"] = (1.0 if row["power_flow_failed"]
                        else float(row["violation_l1"]) / int(row["valid_bus_count"]))
                    if "safety_cost" in info and not np.isclose(
                            row["safety_cost_t"], info["safety_cost"], rtol=0, atol=1e-12):
                        raise ValueError("Safety evaluation cost differs from training cost")
                    row["evaluation_mode"] = evaluation_mode
                    row["policy_noise_seed"] = policy_noise_seed
                    trace.append(row)
                    rows.append(row)
                    previous_action, previous_q = row["actions"], row["executed_q_mvar"]
                    if done:
                        break
                episode = {**scene, "completed_epochs": int(completed_epoch),
                           "env_steps": int(completed_epoch) * 96, **summarize_episode(rows)}
                episode.update(
                    evaluation_mode=evaluation_mode,
                    policy_noise_seed=policy_noise_seed,
                    safety_mc_gamma09=float(sum((0.9 ** t) * r["safety_cost_t"] for t, r in enumerate(rows))),
                    safety_total_cost=float(sum(r["safety_cost_t"] for r in rows)),
                )
                budget = getattr(opts, "development_constraint_budget", None)
                episode["safety_mc_to_budget"] = (episode["safety_mc_gamma09"] / float(budget)
                    if budget is not None and float(budget) > 0 else None)
                episodes.append(episode)
            except Exception as exc:
                with (output_root / "FAILURE.json").open("x", encoding="utf-8") as stream:
                    json.dump({"scene": scene, "error": repr(exc), "partial_scene_steps": len(rows),
                               "failure_stage": failure_stage,
                               "completed_episodes": episodes, "status": "FAILED_NOT_COMPLETE"},
                              stream, indent=2, allow_nan=False)
                raise
            finally:
                if trace is not None:
                    trace.close()
    summary = summarize_scenes(episodes)
    summary.update(evaluation_mode=evaluation_mode,
                   policy_noise_seed_rule="(scene_profile_seed + 104729) mod (2**31-1)",
                   training_rng_restored=True)
    with (output_root / "episodes.json").open("x", encoding="utf-8") as stream:
        json.dump(episodes, stream, indent=2, allow_nan=False)
    with (output_root / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    fields = list(dict.fromkeys(key for row in episodes for key in row))
    with (output_root / "episodes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(episodes)
    return episodes, summary


def summarize_scenes(episodes: list[dict]) -> dict:
    if not episodes:
        raise ValueError("no scene episodes")
    result = {"scene_count": len(episodes), "metric_episode_counts": {}, "metrics": {}}
    excluded = {"profile_seed", "policy_noise_seed", "completed_epochs", "env_steps"}
    for key in episodes[0]:
        values = [row.get(key) for row in episodes]
        if key in excluded or not all(value is None or isinstance(value, (int, float)) for value in values):
            continue
        present = [float(v) for v in values if v is not None]
        result["metric_episode_counts"][key] = len(present)
        # A missing episode metric cannot be silently removed from a method mean.
        result["metrics"][key] = float(np.mean(present)) if len(present) == len(episodes) else None
    for key, reducer in (("v_min", min), ("v_max", max)):
        values = [r[key] for r in episodes if r.get(key) is not None]
        result[f"global_worst_{key}"] = reducer(values) if values else None
        result[f"global_worst_{key}_observed_episode_count"] = len(values)
    result["aggregation"] = "episode means within one training seed; missing metric remains null"
    return result
