"""Explicit execution-state observations for the September reactive controller.

The original per-agent P/Q/V bus block remains byte-for-byte in front.  The
optional tail uses the same PV-then-compensator ordering as the action vector:
    [executed_q / rating, current_q_cap / rating, ramp / rating,
     sin(current_profile_phase), cos(current_profile_phase), remaining_fraction]

All device values are read from the *current* executed network.  No profile
array, next profile sample, future load, or future voltage is read here.  The
environment retains its delayed-action convention (advance profile, then act).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from q1_vvc_protocol import (
    compensator_q_limit_mvar,
    compensator_sgen_indices,
    pv_sgen_indices,
)


BUS_OBSERVATION_SCHEMA_ID = "pqv_bus_v1"
EXECUTION_STATE_SCHEMA_ID = "pqv_execution_state_v1"
EXECUTION_STATE_TAIL_LAYOUT = (
    "executed_q_over_rating",
    "current_q_cap_over_rating",
    "ramp_over_rating",
    "sin_current_profile_phase",
    "cos_current_profile_phase",
    "remaining_fraction",
)


def execution_state_tail_dim(action_dim: int) -> int:
    """Three device vectors and three clock scalars, including a dummy slot."""
    if int(action_dim) != action_dim or int(action_dim) < 1:
        raise ValueError("action_dim must be a positive integer")
    return 3 * int(action_dim) + 3


def observation_schema(areas, action_dims: Sequence[int], *, enabled: bool) -> dict:
    bus_counts = [len(area) for area in areas]
    if len(bus_counts) != len(action_dims) or not bus_counts:
        raise ValueError("areas and action_dims must describe the same agents")
    if any(count < 1 for count in bus_counts):
        raise ValueError("each observation requires at least one bus")
    tail_dims = [execution_state_tail_dim(dim) if enabled else 0 for dim in action_dims]
    return {
        "id": EXECUTION_STATE_SCHEMA_ID if enabled else BUS_OBSERVATION_SCHEMA_ID,
        "bus_counts": bus_counts,
        "action_dims": [int(dim) for dim in action_dims],
        "tail_dims": tail_dims,
        "obs_dims": [3 * n + tail for n, tail in zip(bus_counts, tail_dims)],
        "tail_layout": list(EXECUTION_STATE_TAIL_LAYOUT) if enabled else [],
        "clock_convention": "current_profile_step_and_remaining_after_executed_steps",
        "no_device_convention": "one_zero_dummy_action_slot",
    }


def execution_state_tails(state: Any, action_dims: Sequence[int]) -> list[np.ndarray]:
    """Read normalized current execution state without changing the environment.

PV rating is its current sn_mva, matching the actuator.  A constant-Q
compensator uses its actual q_limit_mvar as its reactive rating.  A device-less
area keeps the pre-existing dummy action slot and supplies zeros for it.
"""
    if state is None:
        raise ValueError("execution-state observations require reactive_only_vvc")
    if len(action_dims) != len(state.areas):
        raise ValueError("action_dims length must match the number of areas")
    horizon = int(state.horizon_steps)
    if horizon < 1:
        raise ValueError("horizon_steps must be positive")
    phase = 2.0 * np.pi * (int(state.current_step) % horizon) / horizon
    remaining = np.clip((horizon - int(state.steps_taken)) / horizon, 0.0, 1.0)
    clock = np.asarray([np.sin(phase), np.cos(phase), remaining], dtype=np.float64)
    tails = []
    for area, dim in zip(state.areas, action_dims):
        dim = int(dim)
        execution_state_tail_dim(dim)
        area_pv = pv_sgen_indices(state.net, buses=area)
        area_comp = compensator_sgen_indices(state.net, buses=area)
        device_count = len(area_pv) + len(area_comp)
        if dim != max(1, device_count):
            raise ValueError(
                f"action dimension {dim} does not match {device_count} controlled devices"
            )
        q_norm = np.zeros(dim, dtype=np.float64)
        cap_norm = np.zeros(dim, dtype=np.float64)
        ramp_norm = np.zeros(dim, dtype=np.float64)
        for position, idx in enumerate(area_pv):
            rating = float(state.net.sgen.at[idx, "sn_mva"])
            p_now = float(state.net.sgen.at[idx, "p_mw"])
            q_now = float(state.net.sgen.at[idx, "q_mvar"])
            if not np.isfinite([rating, p_now, q_now]).all() or rating <= 0.0:
                raise ValueError(f"PV {idx} has invalid current state or rating")
            cap = np.sqrt(max(0.0, rating * rating - p_now * p_now))
            q_norm[position] = q_now / rating
            cap_norm[position] = cap / rating
            ramp_norm[position] = float(state.pv_q_ramp_ratio)
        for position, idx in enumerate(area_comp, start=len(area_pv)):
            rating = compensator_q_limit_mvar(state.net, idx, state.svc_q_limit_mvar)
            q_now = float(state.net.sgen.at[idx, "q_mvar"])
            if not np.isfinite([rating, q_now]).all() or rating < 0.0:
                raise ValueError(f"compensator {idx} has invalid current state or rating")
            if rating == 0.0:
                if abs(q_now) > 1e-12:
                    raise ValueError(f"zero-rated compensator {idx} has nonzero Q")
                continue
            q_norm[position] = q_now / rating
            cap_norm[position] = 1.0
            ramp_norm[position] = float(state.svc_q_ramp_ratio)
        tail = np.concatenate([q_norm, cap_norm, ramp_norm, clock])
        if not np.isfinite(tail).all():
            raise ValueError("execution-state observation must be finite")
        tails.append(tail.astype(np.float32))
    return tails
