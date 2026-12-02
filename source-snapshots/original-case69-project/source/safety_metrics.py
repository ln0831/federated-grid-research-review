"""Shared voltage-safety telemetry for distribution-grid environments."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


def compute_voltage_safety_info(
    voltages,
    *,
    v_min: float,
    v_max: float,
    safety_mode: str = "metrics",
    projection_count: int = 0,
    projection_l1_delta: float = 0.0,
    power_flow_failed: bool = False,
    valid_bus_count: Optional[int] = None,
    severe_margin: float = 0.03,
    severe_v_min: Optional[float] = None,
    severe_v_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute post-action voltage telemetry without changing reward or actions."""
    mode = str(safety_mode).lower()
    if mode not in {"off", "metrics", "rule_shield"}:
        raise ValueError("safety_mode must be 'off', 'metrics', or 'rule_shield'")

    info: Dict[str, Any] = {
        "safety_mode": mode,
        "voltage_constraint_min_pu": float(v_min),
        "voltage_constraint_max_pu": float(v_max),
        "severe_voltage_constraint_min_pu": (
            float(v_min) - float(severe_margin)
            if severe_v_min is None
            else float(severe_v_min)
        ),
        "severe_voltage_constraint_max_pu": (
            float(v_max) + float(severe_margin)
            if severe_v_max is None
            else float(severe_v_max)
        ),
        "voltage_cost": 0.0,
        "violation_rate": 0.0,
        "bus_time_violation_rate": 0.0,
        "violation_count": 0,
        "severe_violation_count": 0,
        "severe_violation_rate": 0.0,
        "under_voltage_count": 0,
        "over_voltage_count": 0,
        "max_under_voltage": 0.0,
        "max_over_voltage": 0.0,
        "min_voltage": 1.0,
        "max_voltage": 1.0,
        "bus_count": 0,
        "safe_projection_count": int(projection_count),
        "safe_projection_l1_delta": float(projection_l1_delta),
        "rule_shield_active": bool(mode == "rule_shield" and projection_count > 0),
        "power_flow_failed": bool(power_flow_failed),
    }
    if mode == "off":
        return info

    values = np.asarray(voltages, dtype=float).reshape(-1)
    if power_flow_failed:
        bus_count = int(valid_bus_count) if valid_bus_count is not None else int(values.size)
        bus_count = max(1, bus_count)
        info.update(
            {
                "voltage_cost": float(bus_count),
                "violation_rate": 1.0,
                "bus_time_violation_rate": 1.0,
                "violation_count": bus_count,
                "severe_violation_count": bus_count,
                "severe_violation_rate": 1.0,
                "under_voltage_count": bus_count,
                "max_under_voltage": float(v_min),
                "min_voltage": 0.0,
                "max_voltage": 0.0,
                "bus_count": bus_count,
            }
        )
        return info

    if values.size == 0:
        return info
    if not np.isfinite(values).all():
        raise ValueError("voltages must contain only finite values when power_flow_failed is false")

    lower = np.maximum(0.0, float(v_min) - values)
    upper = np.maximum(0.0, values - float(v_max))
    violation = lower + upper
    severe_lower = float(info["severe_voltage_constraint_min_pu"])
    severe_upper = float(info["severe_voltage_constraint_max_pu"])
    severe = (values < severe_lower) | (values > severe_upper)
    violation_count = int(np.sum(violation > 0.0))
    severe_count = int(np.sum(severe))
    bus_count = int(values.size)
    violation_rate = float(violation_count) / float(bus_count)
    severe_rate = float(severe_count) / float(bus_count)
    info.update(
        {
            "voltage_cost": float(np.sum(violation) + 10.0 * np.sum(violation**2)),
            "violation_rate": violation_rate,
            "bus_time_violation_rate": violation_rate,
            "violation_count": violation_count,
            "severe_violation_count": severe_count,
            "severe_violation_rate": severe_rate,
            "under_voltage_count": int(np.sum(lower > 0.0)),
            "over_voltage_count": int(np.sum(upper > 0.0)),
            "max_under_voltage": float(np.max(lower)),
            "max_over_voltage": float(np.max(upper)),
            "min_voltage": float(np.min(values)),
            "max_voltage": float(np.max(values)),
            "bus_count": bus_count,
        }
    )
    return info


@dataclass
class VoltageEpisodeTracker:
    """Accumulate native episode-level voltage and failure endpoints."""

    cvar_alpha: float = 0.90
    _costs: list[float] = field(default_factory=list, init=False)
    _violation_rates: list[float] = field(default_factory=list, init=False)
    _severe_rates: list[float] = field(default_factory=list, init=False)
    _failure_count: int = field(default=0, init=False)
    _violation_duration_steps: int = field(default=0, init=False)
    _current_violation_streak: int = field(default=0, init=False)
    _max_violation_streak: int = field(default=0, init=False)
    _last_recovery_time: int = field(default=0, init=False)
    _recovery_event_count: int = field(default=0, init=False)

    def reset(self) -> None:
        self._costs = []
        self._violation_rates = []
        self._severe_rates = []
        self._failure_count = 0
        self._violation_duration_steps = 0
        self._current_violation_streak = 0
        self._max_violation_streak = 0
        self._last_recovery_time = 0
        self._recovery_event_count = 0

    def _cvar(self) -> float:
        if not self._costs:
            return 0.0
        values = np.sort(np.asarray(self._costs, dtype=float))
        tail_count = max(1, int(np.ceil((1.0 - float(self.cvar_alpha)) * len(values))))
        return float(np.mean(values[-tail_count:]))

    def update(self, safety_info: Dict[str, Any]) -> Dict[str, Any]:
        cost = float(safety_info.get("voltage_cost", 0.0))
        violation_rate = float(
            safety_info.get(
                "bus_time_violation_rate",
                safety_info.get("violation_rate", 0.0),
            )
        )
        severe_rate = float(safety_info.get("severe_violation_rate", 0.0))
        failed = bool(safety_info.get("power_flow_failed", False))

        self._costs.append(cost)
        self._violation_rates.append(violation_rate)
        self._severe_rates.append(severe_rate)
        if failed:
            self._failure_count += 1

        violating = bool(violation_rate > 0.0 or failed)
        if violating:
            self._violation_duration_steps += 1
            self._current_violation_streak += 1
            self._max_violation_streak = max(
                self._max_violation_streak,
                self._current_violation_streak,
            )
        elif self._current_violation_streak > 0:
            self._last_recovery_time = int(self._current_violation_streak)
            self._recovery_event_count += 1
            self._current_violation_streak = 0

        steps = len(self._costs)
        return {
            "episode_steps": int(steps),
            "episode_voltage_cost_total": float(np.sum(self._costs)),
            "episode_bus_time_violation_rate": float(np.mean(self._violation_rates)),
            "episode_severe_violation_rate": float(np.mean(self._severe_rates)),
            "violation_duration_steps": int(self._violation_duration_steps),
            "current_violation_streak_steps": int(self._current_violation_streak),
            "max_violation_streak_steps": int(self._max_violation_streak),
            "recovery_time_steps": int(self._last_recovery_time),
            "recovery_event_count": int(self._recovery_event_count),
            "worst_step_voltage_cost": float(np.max(self._costs)),
            "cvar90_voltage_cost": self._cvar(),
            "power_flow_failure_count": int(self._failure_count),
            "power_flow_failure_rate": float(self._failure_count) / float(steps),
        }
