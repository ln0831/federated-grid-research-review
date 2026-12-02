"""Frozen physics-aligned Volt/VAR protocol helpers.

The primary protocol keeps PV active power exogenous and exposes PV plus
constant-Q compensator reactive-power commands to the policy. The helpers are
environment-agnostic so case33, case69, and case141 share identical profile,
device, and action-layout semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


PROTOCOL_ID = "q1_physics_aligned_vvc_v2"
V3_3_PROTOCOL_ID = "q1_physics_aligned_vvc_v3_3"
V3_4_PROTOCOL_ID = "q1_physics_aligned_vvc_v3_4"
V3_5_PROTOCOL_ID = "q1_physics_aligned_vvc_v3_5_minimal"
CASE69_PERSONALIZED_DEBUG_STAGE1_PROTOCOL_ID = (
    "q1_physics_aligned_vvc_v3_5_case69_personalized_debug_stage1"
)
CASE69_PERSONALIZED_V2_DEBUG_STAGE2_PROTOCOL_ID = (
    "q1_physics_aligned_vvc_v3_5_case69_personalized_v2_debug_stage2"
)
CASE69_DYNAMIC_ACTOR_V1_PROTOCOL_ID = (
    "q1_physics_aligned_vvc_v3_5_case69_dynamic_actor_v1"
)
CASE69_DYNAMIC_ACTOR_V2_TOPOMATCH_PROTOCOL_ID = (
    "q1_physics_aligned_vvc_v3_5_case69_dynamic_actor_v2_topomatch"
)
CONSTANT_Q_PROTOCOL_IDS = frozenset(
    {
        V3_3_PROTOCOL_ID,
        V3_4_PROTOCOL_ID,
        V3_5_PROTOCOL_ID,
        CASE69_PERSONALIZED_DEBUG_STAGE1_PROTOCOL_ID,
        CASE69_PERSONALIZED_V2_DEBUG_STAGE2_PROTOCOL_ID,
        CASE69_DYNAMIC_ACTOR_V1_PROTOCOL_ID,
        CASE69_DYNAMIC_ACTOR_V2_TOPOMATCH_PROTOCOL_ID,
    }
)
LEGACY_ACTION_PROTOCOL = "legacy_pq_dispatch"
REACTIVE_ACTION_PROTOCOL = "reactive_only_vvc"
ABSOLUTE_Q_PARAMETERIZATION = "absolute_q"
FEASIBLE_INTERVAL_PARAMETERIZATION = "feasible_interval"
REACTIVE_ACTION_PARAMETERIZATIONS = frozenset({
    ABSOLUTE_Q_PARAMETERIZATION, FEASIBLE_INTERVAL_PARAMETERIZATION,
})
PV_DEVICE_ROLE = "pv"
COMPENSATOR_DEVICE_ROLE = "constant_q_compensator"
DEVICE_ROLE_COLUMN = "vvc_device_role"
REACTIVE_ACTION_LAYOUT = "pv_q_then_compensator_q"
DEVICE_SEMANTICS_ID = "constant_q_sgen_v1"
EPISODE_SEED_STRIDE = 1_000_003
DEFAULT_PROTOCOL_PATH = (
    Path(__file__).resolve().parent
    / "analysis_workspace"
    / "protocols"
    / f"{PROTOCOL_ID}.json"
)


def episode_seed(base_seed: int, episode_index: int) -> int:
    """Derive a reproducible episode seed without overlap across nearby bases."""
    return int(base_seed) + int(episode_index) * EPISODE_SEED_STRIDE


def protocol_path_for_id(protocol_id: str) -> Path:
    value = str(protocol_id).strip()
    if not value:
        return DEFAULT_PROTOCOL_PATH
    if not value.startswith("q1_physics_aligned_vvc_"):
        raise ValueError(f"unsupported protocol_id: {value}")
    path = DEFAULT_PROTOCOL_PATH.with_name(f"{value}.json")
    if not path.is_file():
        raise ValueError(f"protocol file does not exist for protocol_id={value}: {path}")
    return path


def require_explicit_reactive_protocol_id(
    action_protocol: str,
    protocol_id: str,
    *,
    context: str,
) -> str:
    """Require callers to select the frozen protocol for reactive-only control."""

    value = str(protocol_id).strip()
    if str(action_protocol).strip().lower() == REACTIVE_ACTION_PROTOCOL and not value:
        raise ValueError(
            f"protocol_id is required for {REACTIVE_ACTION_PROTOCOL} in {context}; "
            f"use {V3_5_PROTOCOL_ID} for the current pilot"
        )
    return value


@dataclass(frozen=True)
class DailyProfile:
    load_scale: np.ndarray
    pv_available_ratio: np.ndarray
    upstream_voltage_pu: np.ndarray
    scenario: str
    seed: int


def load_frozen_protocol(
    path: Path | str | None = None,
    *,
    protocol_id: str = "",
) -> dict[str, Any]:
    selected = protocol_path_for_id(protocol_id) if path is None else Path(path)
    payload = json.loads(selected.read_text(encoding="utf-8"))
    if protocol_id and str(payload.get("protocol_id", "")) != str(protocol_id):
        raise ValueError(
            f"protocol file identity mismatch: expected={protocol_id}, "
            f"observed={payload.get('protocol_id', '')}"
        )
    return payload


def protocol_sha256(
    path: Path | str | None = None,
    *,
    protocol_id: str = "",
) -> str:
    selected = protocol_path_for_id(protocol_id) if path is None else Path(path)
    return hashlib.sha256(selected.read_bytes()).hexdigest()


def profile_load_multiplier_for_case(
    case: int | str,
    path: Path | str | None = None,
    *,
    protocol_id: str = "",
) -> float:
    payload = load_frozen_protocol(path, protocol_id=protocol_id)
    mapping = payload.get("profile", {}).get("case_load_multiplier", {})
    key = str(case).strip().lower().removeprefix("case")
    if key not in mapping:
        raise ValueError(
            f"protocol {payload.get('protocol_id', '')} has no load multiplier for case={case}"
        )
    value = float(mapping[key])
    if value <= 0.0:
        raise ValueError(f"profile load multiplier must be positive for case={case}")
    return value


def device_constraints_for_case(
    case: int | str,
    path: Path | str | None = None,
    *,
    protocol_id: str = "",
) -> dict[str, float]:
    """Return normalized actuator constraints from V2 or constant-Q schemas."""
    payload = load_frozen_protocol(path, protocol_id=protocol_id)
    key = str(case).strip().lower().removeprefix("case")
    semantics = payload.get("device_semantics", {})
    constraints = payload.get("device_constraints", {})
    if semantics:
        q_limits = semantics.get("case_q_limit_mvar", {})
        pv_ramp = semantics.get("pv_q_ramp_ratio")
        compensator_ramp = semantics.get("compensator_q_ramp_ratio")
    else:
        q_limits = constraints.get("svc_q_limit_mvar_by_case", {})
        pv_ramp = constraints.get("pv_q_ramp_ratio_per_step")
        compensator_ramp = constraints.get("svc_q_ramp_ratio_per_step")
    if key not in q_limits or pv_ramp is None or compensator_ramp is None:
        raise ValueError(
            f"protocol {payload.get('protocol_id', '')} has incomplete device "
            f"constraints for case={case}"
        )
    result = {
        "pv_q_ramp_ratio": float(pv_ramp),
        "compensator_q_ramp_ratio": float(compensator_ramp),
        "compensator_q_limit_mvar": float(q_limits[key]),
    }
    if any(value < 0.0 for value in result.values()):
        raise ValueError(f"device constraints must be nonnegative for case={case}")
    return result


def validate_checkpoint_protocol(
    checkpoint: dict[str, Any],
    *,
    expected_protocol_id: str = "",
    expected_protocol_hash: str = "",
    expected_code_hash: str = "",
    expected_action_protocol: str = "",
    expected_profile_load_multiplier: float | None = None,
    required: bool = False,
) -> dict[str, Any]:
    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
    if not isinstance(metadata, dict):
        metadata = {}
    observed = {
        "protocol_id": str(metadata.get("protocol_id", "")),
        "protocol_hash": str(metadata.get("protocol_hash", "")),
        "code_hash": str(metadata.get("code_hash", "")),
        "action_protocol": str(metadata.get("action_protocol", "")),
        "profile_load_multiplier": metadata.get("profile_load_multiplier"),
    }
    expected = {
        "protocol_id": str(expected_protocol_id),
        "protocol_hash": str(expected_protocol_hash),
        "code_hash": str(expected_code_hash),
        "action_protocol": str(expected_action_protocol),
        "profile_load_multiplier": expected_profile_load_multiplier,
    }
    mismatches = {}
    missing = []
    for key, expected_value in expected.items():
        if expected_value is None or expected_value == "":
            continue
        observed_value = observed.get(key)
        if observed_value is None or observed_value == "":
            missing.append(key)
            continue
        if key == "profile_load_multiplier":
            matches = bool(
                np.isclose(
                    float(observed_value),
                    float(expected_value),
                    rtol=0.0,
                    atol=1e-12,
                )
            )
        else:
            matches = observed_value == expected_value
        if not matches:
            mismatches[key] = {
                "expected": expected_value,
                "observed": observed_value,
            }
    protocol_match = not mismatches and not missing
    if required and not protocol_match:
        raise ValueError(
            f"checkpoint protocol mismatch: mismatches={mismatches}, missing={missing}"
        )
    return {
        **observed,
        "protocol_match": bool(protocol_match),
        "protocol_mismatches": mismatches,
        "protocol_missing_fields": missing,
    }


def _smooth_standard_noise(rng: np.random.Generator, length: int, window: int) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=int(length) + int(window) - 1)
    smooth = np.convolve(raw, np.ones(int(window), dtype=float) / float(window), mode="valid")
    scale = float(np.std(smooth))
    if scale <= 1e-12:
        return np.zeros(int(length), dtype=float)
    return smooth / scale


def build_seeded_daily_profile(
    *,
    seed: int,
    horizon_steps: int = 96,
    scenario: str = "nominal",
) -> DailyProfile:
    """Build one seeded 15-minute daily load/PV profile."""
    horizon = int(horizon_steps)
    if horizon <= 0:
        raise ValueError("horizon_steps must be positive")

    scenario_name = str(scenario).strip().lower()
    allowed = {"nominal", "high_load_low_pv", "rapid_cloud", "upstream_sag"}
    if scenario_name not in allowed:
        raise ValueError(f"unknown profile scenario: {scenario_name}; allowed={sorted(allowed)}")

    rng = np.random.default_rng(int(seed))
    hour = np.arange(horizon, dtype=float) * (24.0 / float(horizon))

    morning = np.exp(-0.5 * ((hour - 8.0) / 2.2) ** 2)
    evening = np.exp(-0.5 * ((hour - 19.0) / 2.8) ** 2)
    midday = np.exp(-0.5 * ((hour - 13.0) / 3.5) ** 2)
    load_base = 0.70 + 0.13 * morning + 0.28 * evening + 0.07 * midday
    load_noise = 0.015 * _smooth_standard_noise(rng, horizon, window=7)
    load_scale = np.clip(load_base * (1.0 + load_noise), 0.55, 1.35)

    daylight = np.sin(np.pi * (hour - 6.0) / 12.0)
    daylight = np.where((hour >= 6.0) & (hour <= 18.0), np.maximum(0.0, daylight), 0.0)
    pv_base = daylight**1.6
    cloud_noise = 0.03 * _smooth_standard_noise(rng, horizon, window=5)
    pv_ratio = np.clip(pv_base * (1.0 + cloud_noise), 0.0, 1.0)
    pv_ratio[pv_base <= 0.0] = 0.0
    upstream = np.ones(horizon, dtype=float)

    if scenario_name == "high_load_low_pv":
        load_scale = np.clip(load_scale * 1.15, 0.0, 1.50)
        pv_ratio = np.clip(pv_ratio * 0.55, 0.0, 1.0)
    elif scenario_name == "rapid_cloud":
        cloud_mask = (hour >= 11.0) & (hour < 13.0)
        pv_ratio = pv_ratio.copy()
        pv_ratio[cloud_mask] *= 0.30
        load_scale = np.clip(load_scale * 1.05, 0.0, 1.50)
    elif scenario_name == "upstream_sag":
        sag_mask = (hour >= 17.0) & (hour < 20.0)
        upstream = upstream.copy()
        upstream[sag_mask] = 0.97
        load_scale = np.clip(load_scale * 1.05, 0.0, 1.50)

    return DailyProfile(
        load_scale=np.asarray(load_scale, dtype=float),
        pv_available_ratio=np.asarray(pv_ratio, dtype=float),
        upstream_voltage_pu=np.asarray(upstream, dtype=float),
        scenario=scenario_name,
        seed=int(seed),
    )


def _normalized_sgen_role(row: Any) -> str:
    explicit = str(row.get(DEVICE_ROLE_COLUMN, "") or "").strip().lower()
    if explicit in {PV_DEVICE_ROLE, COMPENSATOR_DEVICE_ROLE}:
        return explicit

    device_type = str(row.get("type", "") or "").strip().lower()
    name = str(row.get("name", "") or "").strip().lower()
    compensator_tokens = {
        "compensator",
        "constant_q_compensator",
        "dstatcom",
        "d-statcom",
        "svc",
    }
    if device_type in compensator_tokens or name.startswith(
        ("dstatcom_", "d-statcom_", "compensator_", "svc_")
    ):
        return COMPENSATOR_DEVICE_ROLE
    return PV_DEVICE_ROLE


def sgen_indices_by_role(
    net: Any,
    role: str,
    *,
    buses: Iterable[int] | None = None,
) -> list[int]:
    """Return stable sgen indices for one VVC device role."""

    if not hasattr(net, "sgen") or net.sgen is None or len(net.sgen) == 0:
        return []
    expected = str(role).strip().lower()
    selected_buses = None if buses is None else {int(bus) for bus in buses}
    indices: list[int] = []
    for idx, row in net.sgen.iterrows():
        if _normalized_sgen_role(row) != expected:
            continue
        if selected_buses is not None and int(row["bus"]) not in selected_buses:
            continue
        indices.append(int(idx))
    return indices


def pv_sgen_indices(
    net: Any,
    *,
    buses: Iterable[int] | None = None,
) -> list[int]:
    return sgen_indices_by_role(net, PV_DEVICE_ROLE, buses=buses)


def compensator_sgen_indices(
    net: Any,
    *,
    buses: Iterable[int] | None = None,
) -> list[int]:
    return sgen_indices_by_role(net, COMPENSATOR_DEVICE_ROLE, buses=buses)


def action_compensator_indices(
    net: Any,
    *,
    buses: Iterable[int] | None = None,
    allow_legacy_shunt_fallback: bool = True,
) -> list[int]:
    """Return compensator action slots, with a legacy shunt-only fallback.

    Constant-Q pilot environments always return tagged compensator sgens. The
    shunt branch exists only so frozen legacy fixtures and old entry points keep
    their historical action dimensions.
    """

    indices = compensator_sgen_indices(net, buses=buses)
    if indices:
        return indices
    if compensator_sgen_indices(net):
        return []
    if not hasattr(net, "shunt") or net.shunt is None or len(net.shunt) == 0:
        return []
    if not allow_legacy_shunt_fallback:
        raise RuntimeError(
            "reactive-only constant-Q pilot protocols require tagged constant-Q "
            "compensator sgen devices; legacy shunt fallback is forbidden"
        )
    selected_buses = None if buses is None else {int(bus) for bus in buses}
    out: list[int] = []
    for idx, row in net.shunt.iterrows():
        if selected_buses is not None and int(row["bus"]) not in selected_buses:
            continue
        out.append(int(idx))
    return out


def compensator_q_limit_mvar(net: Any, idx: int, fallback: float) -> float:
    row = net.sgen.loc[int(idx)]
    for column in ("q_limit_mvar", "max_q_mvar", "sn_mva"):
        if column not in net.sgen.columns:
            continue
        try:
            value = abs(float(row[column]))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0.0:
            return value
    return float(max(0.0, fallback))


def agent_device_metadata(net: Any, areas: Iterable[Sequence[int]]) -> list[dict[str, Any]]:
    metadata: list[dict[str, Any]] = []
    for area in areas:
        area_buses = [int(bus) for bus in area]
        pv_indices = pv_sgen_indices(net, buses=area_buses)
        compensator_indices = compensator_sgen_indices(net, buses=area_buses)
        metadata.append(
            {
                "area_buses": area_buses,
                "pv_count": len(pv_indices),
                "svc_count": len(compensator_indices),
                "compensator_count": len(compensator_indices),
                "pv_sgen_indices": pv_indices,
                "compensator_sgen_indices": compensator_indices,
                "action_layout": REACTIVE_ACTION_LAYOUT,
            }
        )
    return metadata


def reactive_action_dimensions(
    net: Any,
    areas: Iterable[Sequence[int]],
    *,
    allow_legacy_shunt_fallback: bool = True,
) -> list[int]:
    dims: list[int] = []
    for area in areas:
        area_buses = [int(bus) for bus in area]
        n_pv = len(pv_sgen_indices(net, buses=area_buses))
        n_compensator = len(
            action_compensator_indices(
                net,
                buses=area_buses,
                allow_legacy_shunt_fallback=allow_legacy_shunt_fallback,
            )
        )
        dims.append(max(1, int(n_pv) + int(n_compensator)))
    return dims


def map_reactive_action(
    command: float, *, previous_q: float, q_cap: float, ramp: float,
    parameterization: str = ABSOLUTE_Q_PARAMETERIZATION,
) -> tuple[float, bool, bool]:
    """Map one normalized replay command to physically feasible reactive power.

    Replay and policy densities remain in command ``u`` space in both modes.
    The optional affine map removes many-to-one ramp clipping without changing
    any device limit.  Capability projection before an action remains the
    responsibility of apply_profile, as in the September environment.
    """
    if parameterization not in REACTIVE_ACTION_PARAMETERIZATIONS:
        raise ValueError(f"unsupported action parameterization: {parameterization}")
    if not np.isfinite([command, previous_q, q_cap, ramp]).all():
        raise ValueError("reactive action and device state must be finite")
    if q_cap < 0.0 or ramp < 0.0:
        raise ValueError("reactive capability and ramp must be nonnegative")
    u = float(np.clip(command, -1.0, 1.0))
    if parameterization == FEASIBLE_INTERVAL_PARAMETERIZATION:
        low = max(-q_cap, previous_q - ramp)
        high = min(q_cap, previous_q + ramp)
        if low > high:
            raise ValueError("empty feasible interval; project current Q to capability first")
        target = low + 0.5 * (u + 1.0) * (high - low)
    else:
        target = u * q_cap
    ramped = float(np.clip(target, previous_q - ramp, previous_q + ramp))
    applied = float(np.clip(ramped, -q_cap, q_cap))
    return applied, abs(ramped - target) > 1e-9, abs(applied - ramped) > 1e-9


class PhysicsAlignedVVCState:
    """Stateful exogenous profile and reactive actuator mapper."""

    def __init__(
        self,
        *,
        net: Any,
        areas: Iterable[Sequence[int]],
        initial_load_p: np.ndarray,
        initial_load_q: np.ndarray,
        profile_seed: int,
        horizon_steps: int,
        scenario: str,
        pv_p_rated_ratio: float,
        pv_q_ramp_ratio: float,
        svc_q_limit_mvar: float,
        svc_q_ramp_ratio: float,
        profile_load_multiplier: float = 1.0,
        action_parameterization: str = ABSOLUTE_Q_PARAMETERIZATION,
    ) -> None:
        self.net = net
        self.areas = [np.asarray(area, dtype=int) for area in areas]
        self.initial_load_p = np.asarray(initial_load_p, dtype=float).copy()
        self.initial_load_q = np.asarray(initial_load_q, dtype=float).copy()
        self.profile_seed = int(profile_seed)
        self.horizon_steps = int(horizon_steps)
        self.scenario = str(scenario).lower()
        self.profile_load_multiplier = float(max(0.0, profile_load_multiplier))
        self.pv_p_rated_ratio = float(np.clip(pv_p_rated_ratio, 0.0, 1.0))
        self.pv_q_ramp_ratio = float(max(0.0, pv_q_ramp_ratio))
        self.svc_q_limit_mvar = float(max(0.0, svc_q_limit_mvar))
        self.svc_q_ramp_ratio = float(max(0.0, svc_q_ramp_ratio))
        self.action_parameterization = str(action_parameterization).strip().lower()
        if self.action_parameterization not in REACTIVE_ACTION_PARAMETERIZATIONS:
            raise ValueError(f"unsupported action_parameterization: {action_parameterization}")
        self.pv_indices = pv_sgen_indices(self.net)
        self.compensator_indices = compensator_sgen_indices(self.net)
        self._pv_sn = {
            int(idx): float(self.net.sgen.at[idx, "sn_mva"])
            for idx in self.pv_indices
        }
        self.profile = build_seeded_daily_profile(
            seed=self.profile_seed,
            horizon_steps=self.horizon_steps,
            scenario=self.scenario,
        )
        self.current_step = 0
        self.steps_taken = 0
        self._pv_prev_q: dict[int, float] = {}
        self._svc_prev_support_q: dict[int, float] = {}
        self._last_action_l1 = 0.0
        self._action_dims = [
            max(1, len(pv_sgen_indices(self.net, buses=area))
                + len(compensator_sgen_indices(self.net, buses=area)))
            for area in self.areas
        ]
        self._last_action_vector = np.zeros(sum(self._action_dims), dtype=float)
        self._last_executed_q_vector = self._executed_q_vector()
        self._profile_capability_delta_l1 = 0.0
        self._profile_capability_clip_count = 0

    def _executed_q_vector(self) -> np.ndarray:
        indices = [*self.pv_indices, *self.compensator_indices]
        return self.net.sgen.loc[indices, "q_mvar"].to_numpy(dtype=float, copy=True)

    def validate_reactive_actions(self, actions: Sequence[np.ndarray]) -> list[np.ndarray]:
        if len(actions) != len(self._action_dims):
            raise ValueError("actions must contain exactly one vector per agent")
        validated = []
        for agent_idx, (action, dim) in enumerate(zip(actions, self._action_dims)):
            vector = np.asarray(action, dtype=float).reshape(-1)
            if vector.size != dim:
                raise ValueError(f"agent {agent_idx} action dimension {vector.size} != {dim}")
            if not np.isfinite(vector).all():
                raise ValueError(f"agent {agent_idx} action contains nonfinite values")
            validated.append(vector)
        return validated

    def reset(self, *, episode_index: int) -> dict[str, float | int | str]:
        current_episode_seed = episode_seed(self.profile_seed, episode_index)
        self.profile = build_seeded_daily_profile(
            seed=current_episode_seed,
            horizon_steps=self.horizon_steps,
            scenario=self.scenario,
        )
        self.current_step = 0
        self.steps_taken = 0
        self._pv_prev_q = {
            int(idx): 0.0 for idx in self.pv_indices
        }
        self._svc_prev_support_q = {
            int(idx): 0.0 for idx in self.compensator_indices
        }
        self._last_action_l1 = 0.0
        self._last_action_vector = np.zeros(sum(self._action_dims), dtype=float)
        if self.pv_indices or self.compensator_indices:
            controlled = [*self.pv_indices, *self.compensator_indices]
            self.net.sgen.loc[controlled, "q_mvar"] = 0.0
        if self.compensator_indices:
            self.net.sgen.loc[self.compensator_indices, "p_mw"] = 0.0
        self._last_executed_q_vector = self._executed_q_vector()
        return self.apply_profile(step=0)

    def next_profile_step(self) -> dict[str, float | int | str]:
        self.current_step = (int(self.current_step) + 1) % int(self.horizon_steps)
        self.steps_taken += 1
        return self.apply_profile(step=self.current_step)

    @property
    def episode_done(self) -> bool:
        return int(self.steps_taken) >= int(self.horizon_steps)

    def apply_profile(self, *, step: int) -> dict[str, float | int | str]:
        t = int(step) % int(self.horizon_steps)
        self.current_step = t
        base_load_scale = float(self.profile.load_scale[t])
        load_scale = base_load_scale * self.profile_load_multiplier
        pv_ratio = float(self.profile.pv_available_ratio[t])
        upstream_pu = float(self.profile.upstream_voltage_pu[t])
        self._profile_capability_delta_l1 = 0.0
        self._profile_capability_clip_count = 0

        if hasattr(self.net, "load") and len(self.net.load) > 0:
            self.net.load.loc[:, "p_mw"] = self.initial_load_p * load_scale
            self.net.load.loc[:, "q_mvar"] = self.initial_load_q * load_scale

        p_available = np.array([], dtype=float)
        if self.pv_indices:
            pv_sn = np.asarray(
                [self._pv_sn[int(idx)] for idx in self.pv_indices],
                dtype=float,
            )
            p_available = pv_sn * self.pv_p_rated_ratio * pv_ratio
            self.net.sgen.loc[self.pv_indices, "p_available_mw"] = p_available
            self.net.sgen.loc[self.pv_indices, "p_mw"] = p_available
            q_cap = np.sqrt(np.maximum(0.0, pv_sn**2 - p_available**2))
            q_now = np.asarray(
                self.net.sgen.loc[self.pv_indices, "q_mvar"].to_numpy(),
                dtype=float,
            )
            q_projected = np.clip(q_now, -q_cap, q_cap)
            capability_delta = np.abs(q_projected - q_now)
            self._profile_capability_delta_l1 = float(capability_delta.sum())
            self._profile_capability_clip_count = int(np.count_nonzero(capability_delta > 1e-9))
            q_now = q_projected
            self.net.sgen.loc[self.pv_indices, "q_mvar"] = q_now
            for pos, idx in enumerate(self.pv_indices):
                self._pv_prev_q[int(idx)] = float(q_now[pos])
        if self.compensator_indices:
            self.net.sgen.loc[self.compensator_indices, "p_available_mw"] = 0.0
            self.net.sgen.loc[self.compensator_indices, "p_mw"] = 0.0

        if hasattr(self.net, "ext_grid") and len(self.net.ext_grid) > 0 and "vm_pu" in self.net.ext_grid:
            self.net.ext_grid.loc[:, "vm_pu"] = upstream_pu

        return {
            "profile_step": int(t),
            "profile_seed": int(self.profile.seed),
            "profile_base_seed": int(self.profile_seed),
            "profile_episode_seed": int(self.profile.seed),
            "profile_scenario": self.profile.scenario,
            "load_scale": load_scale,
            "base_load_scale": base_load_scale,
            "profile_load_multiplier": self.profile_load_multiplier,
            "pv_available_ratio": pv_ratio,
            "pv_available_mw_total": float(np.sum(p_available)) if p_available.size else 0.0,
            "upstream_voltage_pu": upstream_pu,
        }

    def apply_reactive_actions(self, actions: Sequence[np.ndarray]) -> dict[str, float | int | str]:
        actions = self.validate_reactive_actions(actions)
        rate_limited = 0
        capability_clipped = self._profile_capability_clip_count
        command_vector = np.clip(np.concatenate(actions), -1.0, 1.0)
        normalized_l1 = float(np.abs(command_vector).sum())
        applied_delta_l1 = 0.0

        for agent_idx, area_buses in enumerate(self.areas):
            action = np.asarray(actions[agent_idx], dtype=float).reshape(-1)
            ptr = 0

            area_pv = pv_sgen_indices(self.net, buses=area_buses)
            for idx in area_pv:
                a = float(np.clip(action[ptr], -1.0, 1.0))
                s_max = float(self.net.sgen.at[idx, "sn_mva"])
                p_available = float(self.net.sgen.at[idx, "p_mw"])
                q_cap = float(np.sqrt(max(0.0, s_max**2 - p_available**2)))
                previous_q = float(self._pv_prev_q.get(int(idx), 0.0))
                ramp = self.pv_q_ramp_ratio * s_max
                applied_q, was_rate_limited, was_capability_clipped = map_reactive_action(
                    a, previous_q=previous_q, q_cap=q_cap, ramp=ramp,
                    parameterization=self.action_parameterization,
                )
                rate_limited += int(was_rate_limited)
                capability_clipped += int(was_capability_clipped)
                self.net.sgen.at[idx, "q_mvar"] = applied_q
                self._pv_prev_q[int(idx)] = applied_q
                applied_delta_l1 += abs(applied_q - previous_q)
                ptr += 1

            area_compensators = compensator_sgen_indices(
                self.net,
                buses=area_buses,
            )
            for idx in area_compensators:
                a = float(np.clip(action[ptr], -1.0, 1.0))
                q_limit = compensator_q_limit_mvar(
                    self.net,
                    int(idx),
                    self.svc_q_limit_mvar,
                )
                previous_support_q = float(self._svc_prev_support_q.get(int(idx), 0.0))
                ramp = self.svc_q_ramp_ratio * q_limit
                support_q, was_rate_limited, was_capability_clipped = map_reactive_action(
                    a, previous_q=previous_support_q, q_cap=q_limit, ramp=ramp,
                    parameterization=self.action_parameterization,
                )
                rate_limited += int(was_rate_limited)
                capability_clipped += int(was_capability_clipped)
                self.net.sgen.at[idx, "p_mw"] = 0.0
                self.net.sgen.at[idx, "q_mvar"] = support_q
                self._svc_prev_support_q[int(idx)] = support_q
                applied_delta_l1 += abs(support_q - previous_support_q)
                ptr += 1

        p_available_total = (
            float(np.sum(self.net.sgen.loc[self.pv_indices, "p_mw"].to_numpy(dtype=float)))
            if self.pv_indices
            else 0.0
        )
        pv_q_total = (
            float(np.sum(self.net.sgen.loc[self.pv_indices, "q_mvar"].to_numpy(dtype=float)))
            if self.pv_indices
            else 0.0
        )
        svc_support_total = (
            float(
                np.sum(
                    self.net.sgen.loc[
                        self.compensator_indices,
                        "q_mvar",
                    ].to_numpy(dtype=float)
                )
            )
            if self.compensator_indices
            else 0.0
        )
        action_delta = float(np.abs(command_vector - self._last_action_vector).sum())
        self._last_action_vector = command_vector.copy()
        self._last_action_l1 = float(normalized_l1)
        executed_q = self._executed_q_vector()
        physical_delta_l1 = float(np.abs(executed_q - self._last_executed_q_vector).sum())
        self._last_executed_q_vector = executed_q.copy()
        capability_delta_l1 = self._profile_capability_delta_l1
        self._profile_capability_delta_l1 = 0.0
        self._profile_capability_clip_count = 0
        return {
            "action_protocol": REACTIVE_ACTION_PROTOCOL,
            "action_layout": REACTIVE_ACTION_LAYOUT,
            "action_parameterization": self.action_parameterization,
            "action_replay_semantics": "normalized_command_u",
            "device_semantics_id": DEVICE_SEMANTICS_ID,
            "compensator_device_table": "sgen",
            "legacy_shunt_compensator_count": 0,
            "pv_q_ramp_ratio": self.pv_q_ramp_ratio,
            "compensator_q_ramp_ratio": self.svc_q_ramp_ratio,
            "compensator_q_limit_mvar": self.svc_q_limit_mvar,
            "pv_available_mw_total": p_available_total,
            "pv_q_mvar_total": pv_q_total,
            "svc_q_support_mvar_total": svc_support_total,
            "compensator_q_support_mvar_total": svc_support_total,
            "pv_device_count": len(self.pv_indices),
            "compensator_device_count": len(self.compensator_indices),
            "reactive_action_l1": float(normalized_l1),
            "reactive_action_delta_l1": float(action_delta),
            # The main scoring module already computed this full physical delta
            # correctly.  Repair only this older environment telemetry field.
            "reactive_delta_telemetry_version": "vector_l1_and_full_physical_step_v2",
            "reactive_applied_delta_mvar_l1": physical_delta_l1,
            "reactive_actuator_delta_mvar_l1": float(applied_delta_l1),
            "reactive_capability_forced_delta_mvar_l1": float(capability_delta_l1),
            "action_rate_limited_count": int(rate_limited),
            "inverter_capability_clip_count": int(capability_clipped),
        }
