"""Shared reward and physical scoring for the explicit 200-epoch development profile."""

from __future__ import annotations

from contextlib import contextmanager
import random
from typing import Any, Iterable

import numpy as np
import torch

from reward_variants import (
    RewardConfig, RewardController, controlled_q_by_agent, flatten_vectors,
    vector_l1_delta,
)


class TransitionScorer:
    """One RF evaluation from environment-base rewards, never from Replay rewards."""

    def __init__(self, config: RewardConfig):
        if config.mode not in {"R0", "RF"}:
            raise ValueError("the factorial profile permits only R0 and RF")
        self.mode = config.mode
        self.rf = RewardController(RewardConfig(
            mode="RF", gamma=config.gamma, beta_f=config.beta_f,
            calibration_sha256=config.calibration_sha256,
            manifest_sha256=config.manifest_sha256,
        ))
        self.last_index = -1

    def score(self, *, transition_index: int, base_rewards, env, done, info, state):
        if transition_index <= self.last_index:
            raise ValueError("duplicate or out-of-order reward transformation")
        if "actual_optimized_rewards" in info or "rf_rewards" in info:
            raise ValueError("scorer requires untransformed environment output")
        rf_rewards, diagnostics = self.rf.transform(
            base_rewards=base_rewards, env=env, done=done, info=info, state=state,
        )
        actual = base_rewards if self.mode == "R0" else rf_rewards
        self.last_index = transition_index
        diagnostics.update({
            "reward_mode": self.mode,
            "rf_rewards": [float(x) for x in rf_rewards],
            "rf_reward_sum": float(sum(rf_rewards)),
            "actual_optimized_rewards": [float(x) for x in actual],
            "actual_optimized_reward_sum": float(sum(actual)),
            "training_rewards": [float(x) for x in actual],
            "training_reward_sum": float(sum(actual)),
            "transition_index": int(transition_index),
            "rf_score_role": "shadow_only" if self.mode == "R0" else "optimized",
        })
        return actual, diagnostics


def finite_or_none(value):
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def physical_step(*, env, actions, previous_actions, previous_q, info,
                  rewards: dict, env_step_seconds: float | None = None,
                  inference_seconds: float | None = None) -> dict[str, Any]:
    """Read executed state; missing telemetry remains unavailable, never zero-filled."""
    action = flatten_vectors(actions)
    q = flatten_vectors(controlled_q_by_agent(env))
    failed = bool(rewards["power_flow_failed"])
    buses = int(rewards["valid_bus_count"])
    violation_count = (sum(rewards["area_violation_counts"]) if not failed
                       else info.get("violation_count"))
    l1 = None if failed else sum(rewards["area_l1"])
    l2 = None if failed else sum(rewards["area_l2"])
    return {
        **rewards,
        "actions": action, "executed_q_mvar": q,
        "previous_actions": list(previous_actions), "previous_q_mvar": list(previous_q),
        "action_l1": float(np.abs(action).sum()),
        "action_abs_mean": float(np.abs(action).mean()) if action else 0.0,
        "action_device_delta_l1": vector_l1_delta(action, previous_actions),
        "q_mvar_l1": float(np.abs(q).sum()),
        "q_mvar_device_delta_l1": vector_l1_delta(q, previous_q),
        "valid_bus_count": buses,
        "violation_count": finite_or_none(violation_count),
        "severe_violation_count": finite_or_none(info.get("severe_violation_count")),
        "violation_l1": finite_or_none(l1),
        "voltage_cost": (finite_or_none(info.get("voltage_cost")) if failed
                         else float(l1 + 10.0 * l2)),
        "p_loss_mw": finite_or_none(info.get("p_loss")),
        "v_min": None if failed else finite_or_none(info.get("v_min")),
        "v_max": None if failed else finite_or_none(info.get("v_max")),
        "invalid_action_count": int(not np.isfinite(action).all()),
        "action_rate_limited_count": finite_or_none(info.get("action_rate_limited_count")),
        "inverter_capability_clip_count": finite_or_none(info.get("inverter_capability_clip_count")),
        "safe_projection_count": finite_or_none(info.get("safe_projection_count")),
        "command_clipping_count": finite_or_none(info.get("command_clipping_count")),
        "command_saturation_count": int(np.count_nonzero(np.abs(action) >= 1.0)),
        "fallback_count": (int(bool(str(info["fallback_reason"])))
                           if "fallback_reason" in info else None),
        "profile_episode_seed": info.get("profile_episode_seed"),
        "profile_step": info.get("profile_step"),
        "episode_steps": info.get("episode_steps"),
        "env_step_seconds": finite_or_none(env_step_seconds),
        "environment_pf_seconds": finite_or_none(getattr(env, "_sac_rf_last_pf_seconds", None)),
        "inference_seconds": finite_or_none(inference_seconds),
    }


def _complete_sum(rows, key):
    values = [finite_or_none(row.get(key)) for row in rows]
    return float(sum(values)) if values and all(v is not None for v in values) else None


def summarize_episode(rows: list[dict], *, expected_steps=96) -> dict:
    if not rows:
        raise ValueError("cannot score an empty episode")
    buses = {int(r["valid_bus_count"]) for r in rows}
    if len(buses) != 1:
        raise ValueError("bus count changed during a fixed-topology episode")
    count = len(rows)
    denominator = count * next(iter(buses))
    normal = [r for r in rows if not r["power_flow_failed"]]
    result = {
        "steps": count,
        "completed_horizon": count == expected_steps and bool(rows[-1]["done"]),
        "normal_pf_sample_count": len(normal),
        "pf_failure_count": sum(bool(r["power_flow_failed"]) for r in rows),
        "pf_failure_rate": sum(bool(r["power_flow_failed"]) for r in rows) / count,
        "base_return": _complete_sum(rows, "base_reward_sum"),
        "rf_return": _complete_sum(rows, "rf_reward_sum"),
        "actual_optimized_return": _complete_sum(rows, "actual_optimized_reward_sum"),
        "action_delta_reset_convention": "zero_command_and_actual_reset_q",
        "command_saturation_semantics": "count(abs(command)>=1), not execution clipping",
        "cvar_risk_variable": "per-step sum(e)+10*sum(e^2); original PF sentinel",
        "cvar_sampling_unit": "steps within one episode",
    }
    for output, source in (
        ("bus_time_violation_frequency", "violation_count"),
        ("severe_bus_time_violation_frequency", "severe_violation_count"),
    ):
        value = _complete_sum(rows, source)
        result[output] = None if value is None else value / denominator
    for output, source, divisor in (
        ("mean_violation_magnitude_pu_normal_pf", "violation_l1", len(normal) * next(iter(buses))),
        ("active_loss_mw_mean_normal_pf", "p_loss_mw", len(normal)),
    ):
        value = _complete_sum(normal, source)
        result[output] = None if value is None or not divisor else value / divisor
    for output, source in (
        ("normalized_action_l1_sum", "action_l1"),
        ("normalized_action_device_delta_l1_sum", "action_device_delta_l1"),
        ("executed_q_mvar_abs_sum", "q_mvar_l1"),
        ("executed_q_mvar_device_delta_l1_sum", "q_mvar_device_delta_l1"),
        ("invalid_action_count", "invalid_action_count"),
        ("action_rate_limited_count", "action_rate_limited_count"),
        ("inverter_capability_clip_count", "inverter_capability_clip_count"),
        ("safe_projection_count", "safe_projection_count"),
        ("command_clipping_count", "command_clipping_count"),
        ("command_saturation_count", "command_saturation_count"),
        ("fallback_count", "fallback_count"),
        ("env_step_seconds", "env_step_seconds"),
        ("environment_pf_seconds", "environment_pf_seconds"),
        ("inference_seconds", "inference_seconds"),
    ):
        result[output] = _complete_sum(rows, source)
    amplitude = _complete_sum(rows, "action_abs_mean")
    result["normalized_action_abs_mean_step"] = None if amplitude is None else amplitude / count
    for key, reducer in (("v_min", min), ("v_max", max)):
        values = [finite_or_none(r.get(key)) for r in normal]
        result[key] = reducer(values) if values and all(v is not None for v in values) else None
    costs = [finite_or_none(r.get("voltage_cost")) for r in rows]
    result["cvar90_voltage_cost"] = (
        float(np.mean(sorted(costs, reverse=True)[:int(np.ceil(0.1 * count))]))
        if all(v is not None for v in costs) else None
    )
    result["not_recorded_metrics"] = [k for k, v in result.items() if v is None]
    return result


@contextmanager
def isolated_evaluation(modules: Iterable[torch.nn.Module]):
    """Restore every RNG and each submodule mode, including on evaluation failure."""
    py_state, np_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    unique = {id(child): child for module in modules for child in module.modules()}
    modes = {key: module.training for key, module in unique.items()}
    try:
        for module in unique.values():
            module.training = False
        with torch.no_grad():
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        for key, module in unique.items():
            module.training = modes[key]
