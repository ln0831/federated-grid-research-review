"""Physical voltage safety cost for the cost-model-only research stage."""

from __future__ import annotations

from typing import Any

import numpy as np


SAFETY_COST_DEFINITION_ID = "mean_voltage_violation_095_105_v1"
SAFETY_V_MIN = 0.95
SAFETY_V_MAX = 1.05
PF_FAILURE_SAFETY_COST = 1.0


def compute_voltage_safety_cost(
    voltages,
    *,
    power_flow_failed: bool,
    valid_bus_count: int | None = None,
    v_min: float = SAFETY_V_MIN,
    v_max: float = SAFETY_V_MAX,
) -> float:
    """Return the system mean continuous voltage violation.

    The value 1.0 on power-flow failure is a categorical fail-closed sentinel,
    not a one-per-unit voltage deviation.
    """

    lower_bound = float(v_min)
    upper_bound = float(v_max)
    if not np.isfinite([lower_bound, upper_bound]).all():
        raise ValueError("safety voltage bounds must be finite")
    if lower_bound >= upper_bound:
        raise ValueError("safety voltage lower bound must be below upper bound")

    if bool(power_flow_failed):
        if valid_bus_count is not None and int(valid_bus_count) <= 0:
            raise ValueError("valid_bus_count must be positive on power-flow failure")
        return float(PF_FAILURE_SAFETY_COST)

    values = np.asarray(voltages, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("successful power flow requires at least one valid bus voltage")
    if not np.isfinite(values).all():
        raise ValueError("successful power-flow voltages must be finite")
    if valid_bus_count is not None and int(valid_bus_count) != int(values.size):
        raise ValueError("valid_bus_count does not match the physical voltage array")

    lower = np.maximum(0.0, lower_bound - values)
    upper = np.maximum(0.0, values - upper_bound)
    value = float(np.mean(lower + upper))
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("computed safety cost must be finite and nonnegative")
    return value


def build_voltage_safety_cost_info(
    voltages,
    *,
    power_flow_failed: bool,
    valid_bus_count: int | None = None,
    v_min: float = SAFETY_V_MIN,
    v_max: float = SAFETY_V_MAX,
) -> dict[str, Any]:
    """Build explicit telemetry that distinguishes magnitude from PF sentinel."""

    value = compute_voltage_safety_cost(
        voltages,
        power_flow_failed=power_flow_failed,
        valid_bus_count=valid_bus_count,
        v_min=v_min,
        v_max=v_max,
    )
    return {
        "safety_cost": float(value),
        "realized_safety_cost": float(value),
        "safety_cost_definition_id": SAFETY_COST_DEFINITION_ID,
        "safety_cost_voltage_min_pu": float(v_min),
        "safety_cost_voltage_max_pu": float(v_max),
        "safety_cost_source": (
            "pf_failure_sentinel"
            if bool(power_flow_failed)
            else "voltage_violation_mean"
        ),
        "safety_cost_pf_failure_sentinel": bool(power_flow_failed),
        "safety_cost_pf_failure_sentinel_value": float(PF_FAILURE_SAFETY_COST),
    }
