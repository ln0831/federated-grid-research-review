"""Reward-only development variants and transition diagnostics.

The environment remains the authority for the base reward and physical step.
This module transforms that reward exactly once immediately before replay insertion.
It performs no power flow, reset, action, or random-number operation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


REWARD_MODES = ("off", "R0", "RF", "RPHI")
REWARD_SCHEMA_VERSION = 1


def _base_env(env: Any) -> Any:
    current = env
    seen: set[int] = set()
    while hasattr(current, "env") and id(current) not in seen:
        seen.add(id(current))
        current = current.env
    return current


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RewardConfig:
    mode: str
    gamma: float
    beta_f: float | None = None
    beta_phi: float | None = None
    s_phi: float | None = None
    calibration_sha256: str = ""
    manifest_sha256: str = ""

    def validated(self) -> "RewardConfig":
        if self.mode not in REWARD_MODES:
            raise ValueError(f"unsupported reward mode: {self.mode}")
        if not np.isfinite(self.gamma) or not 0.0 < self.gamma <= 1.0:
            raise ValueError("reward gamma must be finite and in (0, 1]")
        if self.mode == "RF":
            if self.beta_f is None or not np.isfinite(self.beta_f) or self.beta_f <= 0:
                raise ValueError("RF requires a finite positive beta_f")
        if self.mode == "RPHI":
            for name, value in (("beta_phi", self.beta_phi), ("s_phi", self.s_phi)):
                if value is None or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"RPHI requires a finite positive {name}")
        if self.mode in {"RF", "RPHI"} and len(self.calibration_sha256) != 64:
            raise ValueError(f"{self.mode} requires the frozen calibration SHA256")
        return self

    def identity(self) -> dict[str, Any]:
        payload = {
            "schema_version": REWARD_SCHEMA_VERSION,
            **asdict(self),
        }
        payload["reward_config_sha256"] = canonical_json_sha256(payload)
        return payload


@dataclass(frozen=True)
class VoltageSnapshot:
    bus_ids: tuple[int, ...]
    area_bus_ids: tuple[tuple[int, ...], ...]
    voltages: tuple[float, ...]
    area_violation_counts: tuple[int, ...]
    area_l1: tuple[float, ...]
    area_l2: tuple[float, ...]
    c_mean: float
    v_min_observed: float
    v_max_observed: float

    @property
    def bus_count(self) -> int:
        return len(self.bus_ids)

    @property
    def global_frequency(self) -> float:
        if self.bus_count <= 0:
            raise ValueError("valid bus count must be positive")
        return float(sum(self.area_violation_counts)) / float(self.bus_count)

    @property
    def global_l1(self) -> float:
        return float(sum(self.area_l1))

    @property
    def global_l2(self) -> float:
        return float(sum(self.area_l2))


def capture_voltage_snapshot(env: Any) -> VoltageSnapshot:
    base = _base_env(env)
    if not bool(getattr(base, "success", True)):
        raise RuntimeError("cannot capture a voltage snapshot after power-flow failure")
    bus_ids = tuple(int(value) for value in getattr(base, "valid_buses"))
    areas = tuple(
        tuple(int(value) for value in np.asarray(area, dtype=int).reshape(-1))
        for area in getattr(base, "areas")
    )
    if not bus_ids:
        raise ValueError("environment has no valid non-slack buses")
    flattened = [bus for area in areas for bus in area]
    if len(flattened) != len(set(flattened)):
        raise ValueError("reward areas overlap")
    if set(flattened) != set(bus_ids):
        raise ValueError("reward areas do not partition valid buses")

    net = getattr(base, "net")
    raw = np.asarray(net.res_bus.loc[list(bus_ids), "vm_pu"], dtype=float)
    if hasattr(net, "bus") and "in_service" in net.bus.columns:
        active = net.bus.loc[list(bus_ids), "in_service"].to_numpy(dtype=bool)
        raw = np.where(active, raw, 0.0)
    if not np.isfinite(raw).all():
        raise ValueError("normal power-flow voltage snapshot contains NaN or Inf")
    by_bus = {bus: float(raw[index]) for index, bus in enumerate(bus_ids)}
    v_lower_global = np.maximum(0.0, float(base.v_min) - raw)
    v_upper_global = np.maximum(0.0, raw - float(base.v_max))
    global_error = v_lower_global + v_upper_global

    counts: list[int] = []
    l1_values: list[float] = []
    l2_values: list[float] = []
    for area in areas:
        values = np.asarray([by_bus[bus] for bus in area], dtype=float)
        lower = np.maximum(0.0, float(base.v_min) - values)
        upper = np.maximum(0.0, values - float(base.v_max))
        error = lower + upper
        counts.append(int(np.sum(error > 0.0)))
        l1_values.append(float(np.sum(error)))
        l2_values.append(float(np.sum(error**2)))

    if sum(counts) != int(np.sum(global_error > 0.0)):
        raise RuntimeError("regional violation counts do not sum to the global count")
    return VoltageSnapshot(
        bus_ids=bus_ids,
        area_bus_ids=areas,
        voltages=tuple(float(value) for value in raw),
        area_violation_counts=tuple(counts),
        area_l1=tuple(l1_values),
        area_l2=tuple(l2_values),
        c_mean=float(np.mean(global_error)),
        v_min_observed=float(np.min(raw)),
        v_max_observed=float(np.max(raw)),
    )


def potential(c_value: float, s_phi: float) -> float:
    if not np.isfinite(c_value) or c_value < 0.0:
        raise ValueError("voltage risk c(s) must be finite and nonnegative")
    if not np.isfinite(s_phi) or s_phi <= 0.0:
        raise ValueError("S_phi must be finite and positive")
    return -min(float(c_value) / float(s_phi), 1.0)


def controlled_q_by_agent(env: Any) -> list[list[float]]:
    base = _base_env(env)
    net = getattr(base, "net")
    values: list[list[float]] = []
    for meta in getattr(base, "agent_meta"):
        indices = [
            *[int(index) for index in meta.get("pv_sgen_indices", [])],
            *[int(index) for index in meta.get("compensator_sgen_indices", [])],
        ]
        values.append(
            [float(net.sgen.at[index, "q_mvar"]) for index in indices]
            if indices else []
        )
    return values


def environment_mapping_identity(env: Any) -> dict[str, Any]:
    base = _base_env(env)
    payload = {
        'valid_buses': [int(value) for value in base.valid_buses],
        'areas': [[int(value) for value in area] for area in base.areas],
        'obs_dims': [int(space.shape[0]) for space in base.observation_space],
        'act_dims': [int(space.shape[0]) for space in base.action_space],
        'controlled_devices': [
            {
                key: [int(value) for value in meta.get(key, [])]
                for key in ('pv_sgen_indices', 'compensator_sgen_indices')
            }
            for meta in base.agent_meta
        ],
    }
    return {**payload, 'sha256': canonical_json_sha256(payload)}


class RewardController:
    def __init__(self, config: RewardConfig):
        self.config = config.validated()

    def transform(
        self,
        *,
        base_rewards: Sequence[float],
        env: Any,
        done: bool,
        info: Mapping[str, Any],
        state: VoltageSnapshot,
    ) -> tuple[Sequence[float], dict[str, Any]]:
        base = _base_env(env)
        rewards = list(base_rewards)
        if len(rewards) != len(getattr(base, "areas")):
            raise ValueError("base reward count does not match environment agents")
        if not all(np.isfinite(float(value)) for value in rewards):
            raise ValueError("base rewards contain NaN or Inf")
        pf_failed = bool(
            info.get("power_flow_failed", not bool(info.get("converged", True)))
        )
        next_state = None if pf_failed else capture_voltage_snapshot(env)
        mode = self.config.mode
        transformed: Sequence[float] = (
            base_rewards
            if mode in {"off", "R0"} or (mode == "RF" and pf_failed)
            else rewards
        )
        additions = [0.0 for _ in rewards]
        phi_state = None
        phi_next_physical = None
        phi_next_bellman = None
        d_phi = None

        if mode == "RF" and not pf_failed:
            assert next_state is not None
            beta_f = float(self.config.beta_f)
            additions = [
                -beta_f * float(count) / float(next_state.bus_count)
                for count in next_state.area_violation_counts
            ]
            transformed = [float(value) + additions[i] for i, value in enumerate(rewards)]
            expected = -beta_f * next_state.global_frequency
            if not np.isclose(sum(additions), expected, rtol=0.0, atol=1e-12):
                raise RuntimeError("RF regional contributions do not equal global penalty")
        elif mode == "RPHI":
            beta_phi = float(self.config.beta_phi)
            s_phi = float(self.config.s_phi)
            phi_state = potential(state.c_mean, s_phi)
            phi_next_physical = (
                None if next_state is None else potential(next_state.c_mean, s_phi)
            )
            phi_next_bellman = 0.0 if bool(done) else float(phi_next_physical)
            d_phi = (
                float(self.config.gamma) * phi_next_bellman - phi_state
            )
            per_agent = beta_phi * d_phi / float(len(rewards))
            additions = [per_agent for _ in rewards]
            transformed = [float(value) + per_agent for value in rewards]
            if not np.isclose(sum(additions), beta_phi * d_phi, rtol=0.0, atol=1e-12):
                raise RuntimeError("RPHI regional contributions do not sum to joint shaping")

        if pf_failed and mode == "RF" and transformed is not base_rewards:
            raise RuntimeError("RF must preserve the original PF reward object")
        if len(transformed) != len(rewards):
            raise RuntimeError("reward transformation changed the agent count")
        diagnostics = {
            "reward_schema_version": REWARD_SCHEMA_VERSION,
            "reward_mode": mode,
            "gamma": float(self.config.gamma),
            "base_rewards": [float(value) for value in rewards],
            "training_rewards": [float(value) for value in transformed],
            "reward_additions": [float(value) for value in additions],
            "base_reward_sum": float(sum(rewards)),
            "training_reward_sum": float(sum(transformed)),
            "power_flow_failed": pf_failed,
            "done": bool(done),
            "valid_bus_count": int(state.bus_count),
            "c_state": float(state.c_mean),
            "c_next_physical": None if next_state is None else float(next_state.c_mean),
            "phi_state": phi_state,
            "phi_next_physical": phi_next_physical,
            "phi_next_bellman": phi_next_bellman,
            "d_phi": d_phi,
            "frequency": None if next_state is None else float(next_state.global_frequency),
            "area_violation_counts": (
                None if next_state is None else list(next_state.area_violation_counts)
            ),
            "area_l1": None if next_state is None else list(next_state.area_l1),
            "area_l2": None if next_state is None else list(next_state.area_l2),
            "voltage_penalty_cv": (
                None
                if next_state is None
                else float(0.01 * (200.0 * next_state.global_l1 + 1000.0 * next_state.global_l2))
            ),
            "v_min_observed": None if next_state is None else next_state.v_min_observed,
            "v_max_observed": None if next_state is None else next_state.v_max_observed,
        }
        return transformed, diagnostics


class GzipJsonlWriter:
    """Exclusive, line-oriented audit writer with explicit flush points."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = gzip.open(self.path, mode="xt", encoding="utf-8", newline="\n")

    def append(self, payload: Mapping[str, Any]) -> None:
        self._stream.write(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            + "\n"
        )

    def flush(self) -> None:
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


def flatten_vectors(values: Iterable[Sequence[float]]) -> list[float]:
    return [float(item) for vector in values for item in vector]


def vector_l1_delta(current: Sequence[float], previous: Sequence[float]) -> float:
    left = np.asarray(current, dtype=float).reshape(-1)
    right = np.asarray(previous, dtype=float).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("action or device vector shape changed within an episode")
    return float(np.sum(np.abs(left - right)))


def discounted_shaping_sum(d_phi_values: Sequence[float], gamma: float) -> float:
    return float(
        sum((float(gamma) ** index) * float(value) for index, value in enumerate(d_phi_values))
    )
