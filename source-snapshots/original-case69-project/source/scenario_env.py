"""scenario_env.py

Scenario wrapper for DistNetEnv.

This wrapper adds *time-varying disturbances* on top of the existing
pandapower-based distribution network environments.

It supports A/B/C experiments:

- A (tidal/QSTS): periodic load + PV-availability changes.
- B (topology outages): handled by env itself via topology_mode=random_reset.
- C (combined): topology outages + tidal + a localized step load disturbance.

The wrapper works by capturing the baseline injections after env.reset(),
then applying per-step scalings directly to env.net before calling env.step().
This is a delayed-observation stress wrapper: actions at step t are chosen
from the previous returned observation, while the disturbance for t is applied
immediately before env.step(actions). It should not be described as a
foreknowledge/QSTS look-ahead observation model.

Usage pattern (in train/test scripts):

    from scenario_env import DisturbanceConfig, ScenarioWrapper
    cfg = DisturbanceConfig(mode='tidal', tidal_period=96, ...)
    env = ScenarioWrapper(env, cfg)

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from q1_vvc_protocol import pv_sgen_indices
from safety_metrics import compute_voltage_safety_info

try:
    import pandapower as pp
except Exception:  # pragma: no cover
    pp = None  # type: ignore


def _sin_scale(t: int, period: int, base: float, amp: float, phase: float = 0.0) -> float:
    """Sinusoidal scale: base + amp * sin(2π t / period + phase)."""
    if period <= 0:
        return float(base)
    val = float(base) + float(amp) * float(np.sin(2.0 * np.pi * float(t) / float(period) + float(phase)))
    # prevent negative scaling
    return float(max(0.0, val))


@dataclass
class DisturbanceConfig:
    # none | tidal | step | tidal_step
    mode: str = "none"

    # tidal
    tidal_period: int = 96
    tidal_load_base: float = 1.0
    tidal_load_amp: float = 0.2
    tidal_pv_base: float = 1.0
    tidal_pv_amp: float = 0.5
    tidal_phase: float = 0.0

    # step
    step_t: int = 24
    step_factor: float = 1.2
    step_target: str = "random_agent"  # all | random_agent | agent0..agent3

    # misc
    dist_seed: int = 0
    reset_load_mode: str = "keep"  # keep | base  (base will override env.reset random load jitter)
    obs_noise_std: float = 0.0
    obs_dropout_ratio: float = 0.0
    upstream_voltage_amp: float = 0.0
    recompute_on_reset: bool = True


class ScenarioWrapper:
    """Wrap an env to inject disturbances."""

    def __init__(self, env, cfg: DisturbanceConfig):
        self.env = env
        self.cfg = cfg
        self.t = 0
        self._base_load_p: Optional[np.ndarray] = None
        self._base_load_q: Optional[np.ndarray] = None
        self._base_sgen_sn: Optional[np.ndarray] = None
        self._base_ext_grid_vm: Optional[np.ndarray] = None
        self._nominal_sgen_sn: Optional[np.ndarray] = self._read_sgen_sn()
        self._nominal_ext_grid_vm: Optional[np.ndarray] = self._read_ext_grid_vm()
        self._step_load_mask: Optional[np.ndarray] = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _episode_index(self) -> int:
        # env_*.py uses env.episode_idx incremented at end of reset
        if hasattr(self.env, "episode_idx"):
            try:
                return int(getattr(self.env, "episode_idx")) - 1
            except Exception:
                pass
        return 0

    def _read_ext_grid_vm(self) -> Optional[np.ndarray]:
        if hasattr(self.env, "net") and hasattr(self.env.net, "ext_grid") and len(self.env.net.ext_grid) > 0:
            if "vm_pu" in self.env.net.ext_grid.columns:
                try:
                    return np.asarray(self.env.net.ext_grid.vm_pu.values, dtype=float).copy()
                except Exception:
                    return None
        return None

    def _read_sgen_sn(self) -> Optional[np.ndarray]:
        if hasattr(self.env, "net") and hasattr(self.env.net, "sgen") and len(self.env.net.sgen) > 0:
            if "sn_mva" in self.env.net.sgen.columns:
                try:
                    return np.asarray(self.env.net.sgen.sn_mva.values, dtype=float).copy()
                except Exception:
                    return None
        return None

    def _restore_nominal_sgen_sn(self) -> None:
        if self._nominal_sgen_sn is None:
            return
        if hasattr(self.env, "net") and hasattr(self.env.net, "sgen") and len(self.env.net.sgen) > 0:
            try:
                if len(self._nominal_sgen_sn) == len(self.env.net.sgen):
                    self.env.net.sgen.loc[:, "sn_mva"] = self._nominal_sgen_sn
            except Exception:
                pass

    def _restore_nominal_ext_grid(self) -> None:
        if self._nominal_ext_grid_vm is None:
            return
        if hasattr(self.env, "net") and hasattr(self.env.net, "ext_grid") and len(self.env.net.ext_grid) > 0:
            try:
                if len(self._nominal_ext_grid_vm) == len(self.env.net.ext_grid):
                    self.env.net.ext_grid.loc[:, "vm_pu"] = self._nominal_ext_grid_vm
            except Exception:
                pass

    def _refresh_pre_action_power_flow(self) -> Optional[bool]:
        if not hasattr(self.env, "net"):
            return None
        if hasattr(self.env, "_run_power_flow"):
            try:
                return bool(self.env._run_power_flow())
            except Exception:
                if hasattr(self.env, "success"):
                    setattr(self.env, "success", False)
                return False
        if pp is None:
            return None
        try:
            pp.runpp(self.env.net, numba=False)
            if hasattr(self.env, "success"):
                ok = bool(getattr(self.env.net, "converged", False))
                setattr(self.env, "success", ok)
                return ok
        except Exception:
            if hasattr(self.env, "success"):
                setattr(self.env, "success", False)
            return False
        return bool(getattr(self.env.net, "converged", False))

    def _rule_shield_enabled(self) -> bool:
        return str(getattr(self.env, "safety_mode", "off")).lower() == "rule_shield"

    def _pre_action_voltage_info(self, converged: bool) -> dict[str, object]:
        valid_buses = list(getattr(self.env, "valid_buses", []))
        values = np.array([], dtype=float)
        if converged and hasattr(self.env, "net") and hasattr(self.env.net, "res_bus"):
            try:
                if valid_buses:
                    values = np.asarray(
                        self.env.net.res_bus.loc[valid_buses, "vm_pu"].values,
                        dtype=float,
                    ).reshape(-1)
                else:
                    values = np.asarray(self.env.net.res_bus["vm_pu"].values, dtype=float).reshape(-1)
            except Exception:
                values = np.array([], dtype=float)

        finite = bool(values.size > 0 and np.isfinite(values).all())
        expected_count = len(valid_buses)
        telemetry_failed = bool(
            converged
            and (
                not finite
                or (expected_count > 0 and values.size != expected_count)
            )
        )
        power_flow_failed = bool(not converged or telemetry_failed)
        if not finite:
            values = np.array([], dtype=float)
        safety = compute_voltage_safety_info(
            values,
            v_min=float(getattr(self.env, "v_min", 0.90)),
            v_max=float(getattr(self.env, "v_max", 1.10)),
            safety_mode="metrics",
            power_flow_failed=power_flow_failed,
            valid_bus_count=len(valid_buses) if valid_buses else None,
        )
        return {
            "pre_action_converged": bool(converged and not power_flow_failed),
            "pre_action_power_flow_failed": power_flow_failed,
            "pre_action_telemetry_failed": telemetry_failed,
            "pre_action_v_min": float(np.min(values)) if values.size else float("nan"),
            "pre_action_v_max": float(np.max(values)) if values.size else float("nan"),
            "pre_action_voltage_cost": float(safety["voltage_cost"]),
            "pre_action_violation_rate": float(safety["violation_rate"]),
            "pre_action_severe_violation_count": int(safety["severe_violation_count"]),
            "pre_action_max_under_voltage": float(safety["max_under_voltage"]),
            "pre_action_max_over_voltage": float(safety["max_over_voltage"]),
        }

    def _choose_step_mask(self) -> Optional[np.ndarray]:
        if not (hasattr(self.env, "net") and hasattr(self.env.net, "load") and len(self.env.net.load) > 0):
            return None
        mode = str(self.cfg.mode).lower()
        if "step" not in mode:
            return None

        load_buses = self.env.net.load.bus.values
        if str(self.cfg.step_target).lower() == "all":
            return np.ones(len(load_buses), dtype=bool)

        # Map step_target to agent index
        num_agents = int(getattr(self.env, "num_agents", 1))
        ep = self._episode_index()
        rng = np.random.default_rng(int(self.cfg.dist_seed) + int(ep))

        target = str(self.cfg.step_target).lower()
        if target == "random_agent":
            agent_i = int(rng.integers(0, max(1, num_agents)))
        elif target.startswith("agent") and target[5:].isdigit():
            agent_i = int(target[5:])
        else:
            agent_i = 0

        agent_i = int(np.clip(agent_i, 0, max(0, num_agents - 1)))

        if hasattr(self.env, "areas") and self.env.areas is not None:
            try:
                buses = np.array(self.env.areas[agent_i], dtype=int)
                return np.isin(load_buses.astype(int), buses)
            except Exception:
                pass

        # fallback: apply to all loads
        return np.ones(len(load_buses), dtype=bool)

    def _capture_base(self) -> None:
        # capture baseline injections after reset (and optional de-randomization)
        if hasattr(self.env, "net") and hasattr(self.env.net, "load") and len(self.env.net.load) > 0:
            self._base_load_p = self.env.net.load.p_mw.values.copy()
            self._base_load_q = self.env.net.load.q_mvar.values.copy()
        else:
            self._base_load_p = None
            self._base_load_q = None

        if hasattr(self.env, "net") and hasattr(self.env.net, "sgen") and len(self.env.net.sgen) > 0:
            if "sn_mva" in self.env.net.sgen.columns:
                self._base_sgen_sn = self.env.net.sgen.sn_mva.values.copy()
            else:
                self._base_sgen_sn = None
        else:
            self._base_sgen_sn = None

        if hasattr(self.env, "net") and hasattr(self.env.net, "ext_grid") and len(self.env.net.ext_grid) > 0:
            if "vm_pu" in self.env.net.ext_grid.columns:
                self._base_ext_grid_vm = self.env.net.ext_grid.vm_pu.values.copy()
            else:
                self._base_ext_grid_vm = np.ones(len(self.env.net.ext_grid), dtype=float)
        else:
            self._base_ext_grid_vm = None

    def _restore_base_loads(self) -> None:
        # optional: remove reset-time load noise for deterministic scenario runs
        if str(self.cfg.reset_load_mode).lower() != "base":
            return
        if not (hasattr(self.env, "initial_load_p") and hasattr(self.env, "initial_load_q")):
            return
        if hasattr(self.env, "net") and hasattr(self.env.net, "load") and len(self.env.net.load) > 0:
            try:
                p0 = np.asarray(self.env.initial_load_p)
                q0 = np.asarray(self.env.initial_load_q)
                if len(p0) == len(self.env.net.load):
                    self.env.net.load.loc[:, "p_mw"] = p0
                    self.env.net.load.loc[:, "q_mvar"] = q0
            except Exception:
                pass

    def _has_physical_disturbance(self) -> bool:
        return str(self.cfg.mode).lower() != "none" or float(self.cfg.upstream_voltage_amp) > 0.0

    def _obs_rng(self, t: int) -> np.random.Generator:
        ep = self._episode_index()
        seed = int(self.cfg.dist_seed) + int(ep) * 1000003 + int(t) * 9176
        return np.random.default_rng(seed)

    def _transform_obs(self, obs, t: int):
        noise_std = float(self.cfg.obs_noise_std)
        dropout_ratio = float(self.cfg.obs_dropout_ratio)
        if noise_std <= 0.0 and dropout_ratio <= 0.0:
            return obs

        rng = self._obs_rng(t)
        out = []
        p_drop = float(np.clip(dropout_ratio, 0.0, 1.0))
        for arr in obs:
            x = np.asarray(arr, dtype=np.float32).copy()
            if noise_std > 0.0:
                x = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)
            if p_drop > 0.0:
                keep = rng.random(size=x.shape) >= p_drop
                x = x * keep.astype(np.float32)
            out.append(x.astype(np.float32))
        return out

    def _apply_upstream_voltage(self, t: int) -> float:
        amp = float(self.cfg.upstream_voltage_amp)
        if amp <= 0.0:
            return 1.0
        if self._base_ext_grid_vm is None:
            return 1.0
        period = int(self.cfg.tidal_period)
        scale = _sin_scale(t, period, 1.0, amp, self.cfg.tidal_phase)
        try:
            self.env.net.ext_grid.loc[:, "vm_pu"] = self._base_ext_grid_vm * scale
        except Exception:
            pass
        return float(scale)

    def _apply_disturbance(self, t: int) -> Tuple[float, float, bool, float]:
        """Apply disturbance for step t.

        Returns:
            (load_scale, pv_scale, step_active, upstream_voltage_scale)
        """
        mode = str(self.cfg.mode).lower()
        load_scale = 1.0
        pv_scale = 1.0
        step_active = False
        upstream_voltage_scale = self._apply_upstream_voltage(t)

        if "tidal" in mode:
            load_scale = _sin_scale(t, self.cfg.tidal_period, self.cfg.tidal_load_base, self.cfg.tidal_load_amp, self.cfg.tidal_phase)
            pv_scale = _sin_scale(t, self.cfg.tidal_period, self.cfg.tidal_pv_base, self.cfg.tidal_pv_amp, self.cfg.tidal_phase)

        # apply load scaling first
        if self._base_load_p is not None and hasattr(self.env, "net") and hasattr(self.env.net, "load") and len(self.env.net.load) > 0:
            self.env.net.load.loc[:, "p_mw"] = self._base_load_p * load_scale
            self.env.net.load.loc[:, "q_mvar"] = self._base_load_q * load_scale

        # apply step change on top
        if "step" in mode and (self._step_load_mask is not None) and int(t) >= int(self.cfg.step_t):
            step_active = True
            try:
                mask = self._step_load_mask
                self.env.net.load.p_mw.values[mask] *= float(self.cfg.step_factor)
                self.env.net.load.q_mvar.values[mask] *= float(self.cfg.step_factor)
            except Exception:
                pass

        # Legacy PV availability scaling via sn_mva. Constant-Q compensators
        # share the sgen table but their reactive rating is not a PV resource.
        reactive_only = str(getattr(self.env, "action_protocol", "")).lower() == "reactive_only_vvc"
        if (
            not reactive_only
            and self._base_sgen_sn is not None
            and hasattr(self.env, "net")
            and hasattr(self.env.net, "sgen")
            and len(self.env.net.sgen) > 0
        ):
            try:
                pv_indices = pv_sgen_indices(self.env.net)
                for idx in pv_indices:
                    pos = int(self.env.net.sgen.index.get_loc(int(idx)))
                    scaled = float(self._base_sgen_sn[pos]) * pv_scale
                    self.env.net.sgen.at[int(idx), "sn_mva"] = max(1e-6, scaled)
            except Exception:
                pass

        return float(load_scale), float(pv_scale), bool(step_active), float(upstream_voltage_scale)

    def reset(self):
        self._restore_nominal_sgen_sn()
        self._restore_nominal_ext_grid()
        obs = self.env.reset()
        self._restore_nominal_sgen_sn()
        self._restore_nominal_ext_grid()
        self.t = 0

        # optional: deterministic base loads
        self._restore_base_loads()

        # capture baseline after reset (or after de-randomization)
        self._capture_base()

        # choose step target mask per-episode (deterministic via dist_seed + episode)
        self._step_load_mask = self._choose_step_mask()

        # apply disturbances at t=0 and (optionally) recompute PF so obs is consistent
        if self._has_physical_disturbance():
            self._apply_disturbance(0)
            if self.cfg.recompute_on_reset and pp is not None and hasattr(self.env, "net"):
                try:
                    pp.runpp(self.env.net, numba=False)
                    # env uses success flag
                    if hasattr(self.env, "success"):
                        ok = bool(getattr(self.env.net, "converged", False))
                        setattr(self.env, "success", ok)
                except Exception:
                    if hasattr(self.env, "success"):
                        setattr(self.env, "success", False)

            # return fresh obs
            if hasattr(self.env, "_get_obs"):
                return self._transform_obs(self.env._get_obs(), 0)

        return self._transform_obs(obs, 0)

    def step(self, actions):
        pre_action_converged = None
        pre_action_voltage_info: dict[str, object] = {}
        if self._has_physical_disturbance():
            load_scale, pv_scale, step_active, upstream_voltage_scale = self._apply_disturbance(self.t)
            if self._rule_shield_enabled():
                pre_action_converged = self._refresh_pre_action_power_flow()
                if pre_action_converged is not None:
                    pre_action_voltage_info = self._pre_action_voltage_info(bool(pre_action_converged))
        else:
            load_scale, pv_scale, step_active, upstream_voltage_scale = 1.0, 1.0, False, 1.0

        next_obs, rewards, done, info = self.env.step(actions)
        next_obs = self._transform_obs(next_obs, self.t + 1)

        # attach disturbance metadata
        if isinstance(info, dict):
            info.setdefault("disturbance_mode", str(self.cfg.mode).lower())
            info.setdefault("dist_t", int(self.t))
            info.setdefault("load_scale", float(load_scale))
            info.setdefault("pv_scale", float(pv_scale))
            info.setdefault("step_active", bool(step_active))
            info.setdefault("step_target", str(self.cfg.step_target))
            info.setdefault("obs_noise_std", float(self.cfg.obs_noise_std))
            info.setdefault("obs_dropout_ratio", float(self.cfg.obs_dropout_ratio))
            info.setdefault("upstream_voltage_amp", float(self.cfg.upstream_voltage_amp))
            info.setdefault("upstream_voltage_scale", float(upstream_voltage_scale))
            info["pre_action_pf_evaluated"] = bool(pre_action_converged is not None)
            if pre_action_converged is not None:
                info["pre_action_converged"] = bool(pre_action_converged)
                info["pre_action_power_flow_failed"] = bool(not pre_action_converged)
                info.update(pre_action_voltage_info)

        self.t += 1
        return next_obs, rewards, done, info
