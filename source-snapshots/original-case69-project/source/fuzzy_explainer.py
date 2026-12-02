"""Post-hoc fuzzy linguistic explainer for deterministic Volt/Var rollouts.

This module is intentionally conservative:
- it does not change training logic;
- it does not modify actor / critic / GNN structures;
- it reuses the project's deterministic inference path (tanh(mean));
- it only reads observations, actions, and topology metadata to produce
  operator-facing explanations for case studies and appendices.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from q1_vvc_protocol import (
    LEGACY_ACTION_PROTOCOL,
    REACTIVE_ACTION_LAYOUT,
    REACTIVE_ACTION_PROTOCOL,
    agent_device_metadata,
)


DEFAULT_AUDIT_V_LOW = 0.94
DEFAULT_AUDIT_V_HIGH = 1.06
LEGACY_ACTION_LAYOUT = "legacy_pv_pq_svc_q"
ACTION_METRIC_VERSION = "action_semantics_v2"


def parse_obs_vector(
    obs: np.ndarray,
    *,
    audit_v_low: float = DEFAULT_AUDIT_V_LOW,
    audit_v_high: float = DEFAULT_AUDIT_V_HIGH,
) -> Dict[str, Any]:
    """Parse a local observation vector into physically meaningful summaries."""
    obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs_arr.size == 0 or obs_arr.size % 3 != 0:
        raise ValueError(f"Observation length must be a non-zero multiple of 3, got {obs_arr.size}.")

    nbus = int(obs_arr.size // 3)
    p_norm = obs_arr[:nbus].astype(np.float32)
    q_norm = obs_arr[nbus:2 * nbus].astype(np.float32)
    v_norm = obs_arr[2 * nbus:3 * nbus].astype(np.float32)
    v = (v_norm / 20.0 + 1.0).astype(np.float32)

    v_dev = np.abs(v - 1.0)
    nominal_uv = np.maximum(0.0, 1.0 - v)
    nominal_ov = np.maximum(0.0, v - 1.0)
    v_low = float(audit_v_low)
    v_high = float(audit_v_high)
    uv = np.maximum(0.0, v_low - v)
    ov = np.maximum(0.0, v - v_high)
    violation_mask = (uv > 0.0) | (ov > 0.0)

    return {
        "nbus": nbus,
        "p_norm": p_norm,
        "q_norm": q_norm,
        "v_norm": v_norm,
        "v": v,
        "v_min": float(np.min(v)),
        "v_max": float(np.max(v)),
        "mean_v": float(np.mean(v)),
        "mean_abs_dev": float(np.mean(v_dev)),
        "mean_abs_voltage_deviation": float(np.mean(v_dev)),
        "nominal_undervoltage_deviation": float(np.mean(nominal_uv)),
        "nominal_overvoltage_deviation": float(np.mean(nominal_ov)),
        "undervoltage_score": float(np.mean(uv)),
        "overvoltage_score": float(np.mean(ov)),
        "voltage_violation_rate": float(np.mean(violation_mask)),
        "max_under_voltage": float(np.max(uv)) if uv.size else 0.0,
        "max_over_voltage": float(np.max(ov)) if ov.size else 0.0,
        "voltage_violation_auc": float(np.sum(uv + ov)),
        "audit_v_low": float(v_low),
        "audit_v_high": float(v_high),
        "voltage_metric_version": "safety_band_v1",
    }


def split_action_components(
    action: np.ndarray,
    action_dim: int,
    maybe_device_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Split an action according to the protocol-specific actuator layout."""
    action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if action_dim <= 0:
        action_dim = int(action_arr.size)
    if action_arr.size < action_dim:
        padded = np.zeros(action_dim, dtype=np.float32)
        padded[: action_arr.size] = action_arr
        action_arr = padded
    else:
        action_arr = action_arr[:action_dim]

    meta = dict(maybe_device_meta or {})
    pv_count = int(meta.get("pv_count", -1))
    svc_count = int(meta.get("svc_count", -1))
    action_protocol = str(meta.get("action_protocol", "")).strip().lower()
    action_layout = str(meta.get("action_layout", "")).strip().lower()
    reactive_only = (
        action_protocol == REACTIVE_ACTION_PROTOCOL
        or action_layout == REACTIVE_ACTION_LAYOUT
    )

    if pv_count < 0 or svc_count < 0:
        if reactive_only:
            pv_count = action_dim
            svc_count = 0
        elif action_dim <= 1:
            pv_count = 0
            svc_count = action_dim
        else:
            pv_count = action_dim // 2
            svc_count = max(0, action_dim - pv_count * 2)

    if reactive_only:
        pv_stop = min(action_dim, max(0, pv_count))
        pv_p = np.zeros(0, dtype=np.float32)
        pv_q = action_arr[:pv_stop].astype(np.float32)
        svc_start = pv_stop
        resolved_layout = REACTIVE_ACTION_LAYOUT
        active_curtailment_available = 0
    else:
        pv_slots = min(action_dim, max(0, pv_count) * 2)
        pv_p = action_arr[:pv_slots:2].astype(np.float32)
        pv_q = action_arr[1:pv_slots:2].astype(np.float32)
        svc_start = pv_slots
        resolved_layout = LEGACY_ACTION_LAYOUT
        active_curtailment_available = int(pv_p.size > 0)
    svc_stop = min(action_dim, svc_start + max(0, svc_count))
    svc_q = action_arr[svc_start:svc_stop].astype(np.float32)

    reactive_channels = np.concatenate([pv_q, svc_q]).astype(np.float32) if (pv_q.size + svc_q.size) > 0 else np.zeros(0, dtype=np.float32)
    reactive_mean = float(np.mean(reactive_channels)) if reactive_channels.size > 0 else 0.0
    if reactive_mean > 0.10:
        net_direction = "support"
    elif reactive_mean < -0.10:
        net_direction = "absorption"
    else:
        net_direction = "balanced"

    pv_p_frac = (
        np.clip((pv_p + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)
        if pv_p.size > 0
        else np.zeros(0, dtype=np.float32)
    )
    pv_curtailment = (1.0 - pv_p_frac).astype(np.float32) if pv_p_frac.size > 0 else np.zeros(0, dtype=np.float32)

    return {
        "pv_p": pv_p,
        "pv_q": pv_q,
        "svc_q": svc_q,
        "pv_count": int(pv_p.size),
        "svc_count": int(svc_q.size),
        "pv_p_mean_abs": float(np.mean(np.abs(pv_p))) if pv_p.size > 0 else 0.0,
        "pv_q_mean_abs": float(np.mean(np.abs(pv_q))) if pv_q.size > 0 else 0.0,
        "svc_q_mean_abs": float(np.mean(np.abs(svc_q))) if svc_q.size > 0 else 0.0,
        "reactive_action_strength": float(np.mean(np.abs(reactive_channels))) if reactive_channels.size > 0 else 0.0,
        "active_curtailment_strength": float(np.mean(pv_curtailment)) if pv_curtailment.size > 0 else 0.0,
        "net_reactive_direction_available": int(reactive_channels.size > 0),
        "active_curtailment_available": int(active_curtailment_available),
        "net_reactive_support_direction": net_direction,
        "net_reactive_signal_mean": reactive_mean,
        "action_magnitude": float(np.mean(np.abs(action_arr))) if action_arr.size > 0 else 0.0,
        "action_protocol": action_protocol or LEGACY_ACTION_PROTOCOL,
        "action_layout": resolved_layout,
        "action_metric_version": ACTION_METRIC_VERSION,
    }


def tri_mf(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function."""
    x = float(x)
    a = float(a)
    b = float(b)
    c = float(c)
    if a > b or b > c:
        raise ValueError("tri_mf requires a <= b <= c.")
    if x <= a or x >= c:
        return 0.0
    if math.isclose(x, b):
        return 1.0
    if x < b:
        if math.isclose(a, b):
            return 1.0
        return max(0.0, min(1.0, (x - a) / (b - a)))
    if math.isclose(b, c):
        return 1.0
    return max(0.0, min(1.0, (c - x) / (c - b)))


def trap_mf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Trapezoidal membership function."""
    x = float(x)
    a = float(a)
    b = float(b)
    c = float(c)
    d = float(d)
    if a > b or b > c or c > d:
        raise ValueError("trap_mf requires a <= b <= c <= d.")
    if x < a or x > d:
        return 0.0
    if math.isclose(a, b) and x <= b:
        return 1.0
    if math.isclose(c, d) and x >= c:
        return 1.0
    if b <= x <= c:
        return 1.0
    if x < b:
        if math.isclose(a, b):
            return 1.0
        return max(0.0, min(1.0, (x - a) / (b - a)))
    if math.isclose(c, d):
        return 1.0
    return max(0.0, min(1.0, (d - x) / (d - c)))


def _pick_label(scores: Mapping[str, float], ordered_labels: Sequence[str], default_label: str) -> str:
    best_label = default_label
    best_score = -1.0
    for label in ordered_labels:
        score = float(scores.get(label, 0.0))
        if score > best_score + 1e-12:
            best_label = label
            best_score = score
    if best_score <= 0.0 and default_label in scores:
        return default_label
    return best_label


def infer_topology_stress(
    data: Mapping[str, Any],
    *,
    default_topology_mode: str = "static",
    default_outage_k: int = 0,
) -> Dict[str, Any]:
    """Infer a coarse topology-stress score without modifying the environment."""
    raw_topology_mode = str(
        data.get("effective_topology_mode", data.get("topology_mode", default_topology_mode)) or default_topology_mode
    ).lower()
    topology_mode = "static" if raw_topology_mode.startswith("static_fallback") else raw_topology_mode
    n_components = _safe_int(data.get("n_components", 1), default=1)
    num_outages = _safe_int(data.get("num_outages", -1), default=-1)
    outage_lines = _coerce_list(data.get("outage_lines"))
    outage_k = _safe_int(data.get("outage_k", default_outage_k), default=default_outage_k)
    reconfig_open_line = _safe_int(data.get("reconfig_open_line", -1), default=-1)
    reconfig_candidate_id = str(data.get("reconfig_candidate_id", "")).strip()
    unsupplied_count = _safe_int(data.get("unsupplied_valid_bus_count", 0), default=0)
    unsupplied_ratio = _safe_float(data.get("unsupplied_valid_bus_ratio", 0.0), default=0.0)

    if num_outages < 0:
        if outage_lines:
            num_outages = len(outage_lines)
        elif topology_mode == "random_reset":
            num_outages = max(0, outage_k)
        elif topology_mode == "island_reset":
            num_outages = max(0, outage_k)
        elif topology_mode == "reconfig_reset":
            num_outages = 1 if (reconfig_open_line >= 0 or reconfig_candidate_id) else 0
        else:
            num_outages = 0

    if topology_mode == "static" and num_outages <= 0:
        score = 0.0
    else:
        base = 0.25 if topology_mode != "static" else 0.0
        denom = max(1, outage_k if outage_k > 0 else num_outages if num_outages > 0 else 1)
        ratio = float(num_outages) / float(denom)
        score = base + 0.45 * min(1.0, ratio)
        if num_outages >= 4:
            score = max(score, 0.7)
    if topology_mode == "island_reset":
        score = max(score, 0.6)
    if n_components > 1:
        score = max(score, 0.9)
    if unsupplied_count > 0:
        score = max(score, 0.7 + 0.3 * min(1.0, max(unsupplied_ratio, 0.0)))

    score = float(np.clip(score, 0.0, 1.0))
    if score < 0.25:
        coarse = "normal"
    elif score < 0.65:
        coarse = "shifted"
    else:
        coarse = "severe"
    return {
        "topology_mode": topology_mode,
        "effective_topology_mode": raw_topology_mode,
        "num_outages": int(num_outages),
        "outage_k": int(outage_k),
        "outage_lines": outage_lines,
        "n_components": int(n_components),
        "unsupplied_valid_bus_count": int(unsupplied_count),
        "unsupplied_valid_bus_ratio": float(unsupplied_ratio),
        "topology_stress": score,
        "topology_stress_score": score,
        "topology_stress_coarse": coarse,
    }


def compute_fuzzy_memberships(features: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    uv = float(features.get("undervoltage_score", 0.0))
    ov = float(features.get("overvoltage_score", 0.0))
    dev = float(features.get("mean_abs_voltage_deviation", features.get("mean_abs_dev", 0.0)))
    reactive = float(features.get("reactive_action_strength", 0.0))
    curtail = float(features.get("active_curtailment_strength", 0.0))
    topo = float(features.get("topology_stress", features.get("topology_stress_score", 0.0)))
    action_mag = float(features.get("action_magnitude", 0.0))
    direction = str(features.get("net_reactive_support_direction", "balanced")).lower()

    memberships = {
        "undervoltage": {
            "low": trap_mf(uv, 0.0, 0.0, 0.006, 0.016),
            "medium": tri_mf(uv, 0.006, 0.02, 0.04),
            "high": trap_mf(uv, 0.025, 0.04, 0.10, 0.10),
        },
        "overvoltage": {
            "low": trap_mf(ov, 0.0, 0.0, 0.006, 0.016),
            "medium": tri_mf(ov, 0.006, 0.02, 0.04),
            "high": trap_mf(ov, 0.025, 0.04, 0.10, 0.10),
        },
        "voltage_deviation": {
            "small": trap_mf(dev, 0.0, 0.0, 0.008, 0.018),
            "moderate": tri_mf(dev, 0.01, 0.03, 0.055),
            "large": trap_mf(dev, 0.035, 0.055, 0.12, 0.12),
        },
        "reactive_strength": {
            "weak": trap_mf(reactive, 0.0, 0.0, 0.08, 0.22),
            "moderate": tri_mf(reactive, 0.10, 0.35, 0.65),
            "strong": trap_mf(reactive, 0.45, 0.70, 1.0, 1.0),
        },
        "active_curtailment": {
            "none": trap_mf(curtail, 0.0, 0.0, 0.03, 0.10),
            "mild": tri_mf(curtail, 0.05, 0.20, 0.45),
            "strong": trap_mf(curtail, 0.30, 0.55, 1.0, 1.0),
        },
        "topology_stress": {
            "normal": trap_mf(topo, 0.0, 0.0, 0.15, 0.35),
            "shifted": tri_mf(topo, 0.20, 0.50, 0.80),
            "severe": trap_mf(topo, 0.65, 0.85, 1.0, 1.0),
        },
        "action_magnitude": {
            "weak": trap_mf(action_mag, 0.0, 0.0, 0.08, 0.22),
            "moderate": tri_mf(action_mag, 0.12, 0.38, 0.70),
            "strong": trap_mf(action_mag, 0.50, 0.75, 1.0, 1.0),
        },
    }

    support_scale = 1.0 if direction == "support" else 0.0
    absorption_scale = 1.0 if direction == "absorption" else 0.0
    memberships["reactive_support"] = {
        label: score * support_scale for label, score in memberships["reactive_strength"].items()
    }
    memberships["reactive_absorption"] = {
        label: score * absorption_scale for label, score in memberships["reactive_strength"].items()
    }
    return memberships


def evaluate_explanation_rules(
    features: Mapping[str, Any],
    memberships: Mapping[str, Mapping[str, float]],
) -> Dict[str, Any]:
    """Evaluate a compact fuzzy rule base for post-hoc explanation."""
    urgency_scores = {"low": 0.0, "medium": 0.0, "high": 0.0}
    policy_scores = {"efficiency-oriented": 0.0, "corrective": 0.0, "protective": 0.0}

    activated_rules: List[Dict[str, Any]] = []
    emphases: List[str] = []
    flag_under_reaction = False

    def _activate(
        name: str,
        activation: float,
        *,
        urgency: Optional[str] = None,
        policy: Optional[str] = None,
        emphasis: Optional[str] = None,
        under_reaction: bool = False,
    ) -> None:
        nonlocal flag_under_reaction
        activation = float(np.clip(activation, 0.0, 1.0))
        if activation <= 0.0:
            return
        if urgency is not None:
            urgency_scores[urgency] = max(urgency_scores[urgency], activation)
        if policy is not None:
            policy_scores[policy] = max(policy_scores[policy], activation)
        if emphasis:
            emphases.append(emphasis)
        if under_reaction:
            flag_under_reaction = True
        activated_rules.append(
            {
                "name": name,
                "activation": activation,
                "urgency": urgency,
                "policy": policy,
                "emphasis": emphasis,
            }
        )

    uv = memberships["undervoltage"]
    ov = memberships["overvoltage"]
    vd = memberships["voltage_deviation"]
    rs = memberships["reactive_support"]
    ra = memberships["reactive_absorption"]
    reactive = memberships["reactive_strength"]
    curtail = memberships["active_curtailment"]
    topo = memberships["topology_stress"]
    am = memberships["action_magnitude"]

    _activate("urgency_high_undervoltage", uv["high"], urgency="high", policy="corrective")
    _activate("urgency_high_overvoltage", ov["high"], urgency="high", policy="corrective")
    _activate(
        "efficiency_small_deviation_small_action",
        min(vd["small"], am["weak"]),
        urgency="low",
        policy="efficiency-oriented",
        emphasis="near_nominal_efficiency",
    )
    _activate(
        "protective_under_severe_shift",
        min(max(vd["moderate"], vd["large"]), topo["severe"]),
        urgency="high",
        policy="protective",
        emphasis="secure_operation_under_shift",
    )
    _activate(
        "corrective_voltage_recovery",
        min(rs["strong"], max(uv["medium"], uv["high"])),
        urgency="high",
        policy="corrective",
        emphasis="voltage_recovery",
    )
    _activate(
        "corrective_overvoltage_mitigation",
        min(ra["strong"], max(ov["medium"], ov["high"])),
        urgency="high",
        policy="corrective",
        emphasis="overvoltage_mitigation",
    )
    _activate(
        "efficiency_mild_curtailment_near_nominal",
        min(curtail["mild"], vd["small"]),
        urgency="low",
        policy="efficiency-oriented",
        emphasis="efficiency_loss_reduction",
    )
    _activate(
        "under_reaction_large_deviation_weak_action",
        min(vd["large"], am["weak"]),
        urgency="medium",
        emphasis="conservative_under_reaction",
        under_reaction=True,
    )
    _activate(
        "protective_curtailment_under_shift",
        min(curtail["strong"], max(topo["shifted"], topo["severe"])),
        urgency="high",
        policy="protective",
        emphasis="protective_curtailment",
    )
    _activate(
        "corrective_moderate_deviation_response",
        min(vd["moderate"], max(am["moderate"], reactive["moderate"])),
        urgency="medium",
        policy="corrective",
        emphasis="voltage_correction",
    )

    urgency_scores["medium"] = max(urgency_scores["medium"], uv["medium"], ov["medium"], vd["moderate"], topo["shifted"])
    urgency_scores["low"] = max(urgency_scores["low"], vd["small"], topo["normal"])
    policy_scores["efficiency-oriented"] = max(policy_scores["efficiency-oriented"], min(vd["small"], curtail["none"]))
    policy_scores["corrective"] = max(policy_scores["corrective"], max(uv["medium"], ov["medium"]))
    policy_scores["protective"] = max(policy_scores["protective"], min(topo["severe"], am["moderate"]))

    activated_rules.sort(key=lambda item: (-float(item["activation"]), str(item["name"])))

    voltage_side = "undervoltage" if float(features.get("undervoltage_score", 0.0)) >= float(features.get("overvoltage_score", 0.0)) else "overvoltage"
    voltage_primary_label = _pick_label(memberships[voltage_side], ordered_labels=["high", "medium", "low"], default_label="low")

    return {
        "control_urgency_scores": urgency_scores,
        "policy_tendency_scores": policy_scores,
        "control_urgency_label": _pick_label(urgency_scores, ["high", "medium", "low"], "low"),
        "policy_tendency_label": _pick_label(policy_scores, ["corrective", "protective", "efficiency-oriented"], "efficiency-oriented"),
        "undervoltage_label": _pick_label(memberships["undervoltage"], ["high", "medium", "low"], "low"),
        "overvoltage_label": _pick_label(memberships["overvoltage"], ["high", "medium", "low"], "low"),
        "voltage_deviation_label": _pick_label(memberships["voltage_deviation"], ["large", "moderate", "small"], "small"),
        "reactive_strength_label": _pick_label(memberships["reactive_strength"], ["strong", "moderate", "weak"], "weak"),
        "active_curtailment_label": _pick_label(memberships["active_curtailment"], ["strong", "mild", "none"], "none"),
        "topology_stress_label": _pick_label(memberships["topology_stress"], ["severe", "shifted", "normal"], "normal"),
        "voltage_primary_side": voltage_side,
        "voltage_primary_label": voltage_primary_label,
        "top_rule_name": activated_rules[0]["name"] if activated_rules else "no_rule_dominant",
        "top_rule_activation": float(activated_rules[0]["activation"]) if activated_rules else 0.0,
        "activated_rules": activated_rules,
        "activated_rule_names": [str(item["name"]) for item in activated_rules],
        "explanation_emphases": emphases,
        "flag_under_reaction": bool(flag_under_reaction),
    }


def generate_explanation_text(features: Mapping[str, Any], rule_outputs: Mapping[str, Any]) -> str:
    area_text = f"Area {int(_safe_int(features.get('agent_id', 0), default=0)) + 1}"
    topology_label = str(rule_outputs.get("topology_stress_label", "normal"))
    uv_label = str(rule_outputs.get("undervoltage_label", "low"))
    ov_label = str(rule_outputs.get("overvoltage_label", "low"))
    dev_label = str(rule_outputs.get("voltage_deviation_label", "small"))
    reactive_label = str(rule_outputs.get("reactive_strength_label", "weak"))
    curtail_label = str(rule_outputs.get("active_curtailment_label", "none"))
    tendency_label = str(rule_outputs.get("policy_tendency_label", "efficiency-oriented"))
    direction = str(features.get("net_reactive_support_direction", "balanced"))
    direction_available = _safe_bool(
        features.get("net_reactive_direction_available", direction not in {"", "unavailable"})
    )
    curtailment_available = _safe_bool(
        features.get(
            "active_curtailment_available",
            features.get("active_curtailment_strength", None) not in (None, ""),
        )
    )
    emphases = list(rule_outputs.get("explanation_emphases", []))
    under_reaction = bool(rule_outputs.get("flag_under_reaction", False))
    unsupplied_count = int(_safe_int(features.get("unsupplied_valid_bus_count", 0), default=0))

    if uv_label in {"high", "medium"} and float(features.get("undervoltage_score", 0.0)) >= float(features.get("overvoltage_score", 0.0)):
        state_clause = f"{area_text} exhibits {uv_label} undervoltage pressure"
    elif ov_label in {"high", "medium"}:
        state_clause = f"{area_text} exhibits {ov_label} overvoltage pressure"
    elif dev_label in {"large", "moderate"}:
        state_clause = f"{area_text} shows {dev_label} voltage deviation around nominal values"
    else:
        state_clause = f"{area_text} maintains voltages close to nominal values"

    if topology_label == "severe":
        topology_clause = "under severe topology perturbation"
    elif topology_label == "shifted":
        topology_clause = "under shifted topology conditions"
    else:
        topology_clause = "under nominal topology conditions"

    if direction_available and direction == "support" and reactive_label in {"strong", "moderate"}:
        action_clause = f"with {reactive_label} reactive support"
    elif direction_available and direction == "absorption" and reactive_label in {"strong", "moderate"}:
        action_clause = f"with {reactive_label} reactive absorption"
    elif curtailment_available and curtail_label in {"strong", "mild"}:
        action_clause = f"with {curtail_label} active curtailment"
    else:
        action_clause = "with limited control effort"

    if "voltage_recovery" in emphases:
        tendency_clause = "indicating a corrective tendency focused on voltage recovery."
    elif "overvoltage_mitigation" in emphases:
        tendency_clause = "indicating a corrective tendency focused on overvoltage mitigation."
    elif "secure_operation_under_shift" in emphases or "protective_curtailment" in emphases or tendency_label == "protective":
        tendency_clause = "indicating a protective tendency aimed at maintaining secure operation."
    elif "near_nominal_efficiency" in emphases or "efficiency_loss_reduction" in emphases or tendency_label == "efficiency-oriented":
        tendency_clause = "suggesting an efficiency-oriented policy rather than a protective intervention."
    else:
        tendency_clause = "indicating a corrective but measured response."

    sentence = f"{state_clause} {topology_clause}, and the policy responds {action_clause}, {tendency_clause}"
    if unsupplied_count > 0:
        sentence += f" The outage leaves {unsupplied_count} valid buses unsupplied, so the response should be interpreted on the remaining energized subnetwork."
    if under_reaction:
        sentence += " The large deviation relative to the weak action magnitude suggests a conservative response with possible under-reaction."
    return sentence


def compute_rule_consistency_audit(features: Mapping[str, Any], rule_outputs: Mapping[str, Any]) -> Dict[str, Any]:
    """Score whether the action direction matches basic voltage-control intuition."""
    uv = float(features.get("undervoltage_score", 0.0))
    ov = float(features.get("overvoltage_score", 0.0))
    dev = float(features.get("mean_abs_voltage_deviation", 0.0))
    action_mag = float(features.get("action_magnitude", 0.0))
    curtail = float(features.get("active_curtailment_strength", 0.0))
    max_under = float(features.get("max_under_voltage", uv))
    max_over = float(features.get("max_over_voltage", ov))
    voltage_cost = float(features.get("voltage_cost", 0.0))
    audit_v_low = float(features.get("audit_v_low", DEFAULT_AUDIT_V_LOW))
    audit_v_high = float(features.get("audit_v_high", DEFAULT_AUDIT_V_HIGH))
    v_min = float(features.get("v_min", 1.0))
    v_max = float(features.get("v_max", 1.0))
    direction_raw = features.get("net_reactive_support_direction", None)
    direction = str(direction_raw).lower() if direction_raw not in (None, "") else ""
    direction_available = _safe_bool(features.get("net_reactive_direction_available", direction_raw not in (None, "")))
    curtailment_available = _safe_bool(features.get("active_curtailment_available", "active_curtailment_strength" in features and features.get("active_curtailment_strength") not in (None, "")))
    has_direction = direction_available and direction in {"support", "absorption", "balanced"}
    has_curtailment = curtailment_available

    eps = 1e-6
    uv_gate = bool(uv > eps or max_under > eps or v_min < (audit_v_low - eps))
    ov_gate = bool(ov > eps or max_over > eps or v_max > (audit_v_high + eps))
    undervoltage_case = int(uv_gate)
    overvoltage_case = int(ov_gate)
    mixed_voltage_violation_case = int(uv_gate and ov_gate)
    safety_violation_active = bool(undervoltage_case or overvoltage_case or voltage_cost > eps)
    normal_voltage_case = int((not safety_violation_active) and uv <= 0.005 and ov <= 0.005 and dev <= 0.01)
    nominal_large_deviation_case = int(dev >= 0.03 or str(rule_outputs.get("voltage_deviation_label", "small")) == "large")
    large_deviation_case = int(safety_violation_active and nominal_large_deviation_case)

    undervoltage_check_applicable = int(undervoltage_case and not mixed_voltage_violation_case and has_direction)
    overvoltage_check_applicable = int(overvoltage_case and not mixed_voltage_violation_case and (has_direction or has_curtailment))
    undervoltage_support = int(undervoltage_check_applicable and direction == "support")
    overvoltage_mitigation = int(overvoltage_check_applicable and (direction == "absorption" or curtail >= 0.2))
    normal_voltage_weak_action = int(normal_voltage_case and action_mag <= 0.35)
    large_deviation_under_reaction = int(large_deviation_case and action_mag <= 0.35)
    large_deviation_response_consistent = int(large_deviation_case and action_mag > 0.35)

    checks = 0
    score = 0.0
    if undervoltage_check_applicable:
        checks += 1
        score += 1.0 if undervoltage_support else -1.0
    if overvoltage_check_applicable:
        checks += 1
        score += 1.0 if overvoltage_mitigation else -1.0
    if normal_voltage_case:
        checks += 1
        score += 1.0 if normal_voltage_weak_action else -1.0
    if large_deviation_case:
        checks += 1
        score += 1.0 if large_deviation_response_consistent else -1.0

    normalized = score / float(checks) if checks > 0 else float("nan")
    return {
        "rule_consistency_score": float(normalized),
        "rule_consistency_checks": int(checks),
        "rule_consistency_applicable": int(checks > 0),
        "undervoltage_case": undervoltage_case,
        "undervoltage_check_applicable": undervoltage_check_applicable,
        "undervoltage_support_consistent": undervoltage_support,
        "overvoltage_case": overvoltage_case,
        "overvoltage_check_applicable": overvoltage_check_applicable,
        "overvoltage_mitigation_consistent": overvoltage_mitigation,
        "mixed_voltage_violation_case": mixed_voltage_violation_case,
        "normal_voltage_case": normal_voltage_case,
        "normal_voltage_weak_action": normal_voltage_weak_action,
        "nominal_large_deviation_case": nominal_large_deviation_case,
        "large_deviation_case": large_deviation_case,
        "large_deviation_under_reaction": large_deviation_under_reaction,
        "large_deviation_response_consistent": large_deviation_response_consistent,
        "large_deviation_weak_action": large_deviation_under_reaction,
    }


def summarize_episode(step_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not step_rows:
        raise ValueError("summarize_episode requires at least one step row.")

    def _mean(key: str) -> float:
        values = [_safe_float(row.get(key, 0.0), 0.0) for row in step_rows]
        return float(np.mean(values)) if values else 0.0

    def _mean_finite(key: str) -> float:
        values = [_safe_float(row.get(key, float("nan")), float("nan")) for row in step_rows]
        finite = [value for value in values if np.isfinite(value)]
        return float(np.mean(finite)) if finite else float("nan")

    def _sum(key: str) -> float:
        return float(sum(_safe_float(row.get(key, 0.0), 0.0) for row in step_rows))

    def _ratio(numer_key: str, denom_key: str) -> float:
        denom = _sum(denom_key)
        if denom <= 0.0:
            return 0.0
        return float(_sum(numer_key) / denom)

    def _coverage(key: str) -> float:
        if not step_rows:
            return 0.0
        return float(_sum(key) / float(len(step_rows)))

    episode = _safe_int(step_rows[0].get("episode", 0), default=0)
    policy_counts = Counter(str(row.get("policy_tendency_label", "efficiency-oriented")) for row in step_rows)
    urgency_counts = Counter(str(row.get("control_urgency_label", "low")) for row in step_rows)

    all_rule_names: List[str] = []
    for row in step_rows:
        raw = row.get("activated_rule_names", "")
        if isinstance(raw, str):
            parts = [part.strip() for part in raw.split(";") if part.strip()]
            all_rule_names.extend(parts)
        elif isinstance(raw, (list, tuple)):
            all_rule_names.extend(str(part).strip() for part in raw if str(part).strip())

    rule_counts = Counter(all_rule_names)
    dominant_policy = _pick_counter_label(policy_counts, ["efficiency-oriented", "corrective", "protective"], "efficiency-oriented")
    dominant_urgency = _pick_counter_label(urgency_counts, ["low", "medium", "high"], "low")
    rule_count_text = ";".join(f"{name}:{count}" for name, count in sorted(rule_counts.items(), key=lambda item: (-item[1], item[0])))

    return {
        "case": str(step_rows[0].get("case", "")),
        "seed": _safe_int(
            step_rows[0].get(
                "seed",
                step_rows[0].get("topology_seed", step_rows[0].get("profile_seed", 0)),
            ),
            0,
        ),
        "topology_mode": str(step_rows[0].get("topology_mode", "")),
        "protocol_id": str(step_rows[0].get("protocol_id", "")),
        "protocol_hash": str(step_rows[0].get("protocol_hash", "")),
        "code_hash": str(step_rows[0].get("code_hash", "")),
        "action_protocol": str(step_rows[0].get("action_protocol", "")),
        "profile_seed": _safe_int(step_rows[0].get("profile_seed", 0), 0),
        "profile_scenario": str(step_rows[0].get("profile_scenario", "")),
        "profile_load_multiplier": _safe_float(
            step_rows[0].get("profile_load_multiplier", 1.0),
            1.0,
        ),
        "episode": int(episode),
        "num_rows": int(len(step_rows)),
        "mean_voltage_deviation": _mean("mean_abs_voltage_deviation"),
        "total_undervoltage_intensity": _sum("undervoltage_score"),
        "total_overvoltage_intensity": _sum("overvoltage_score"),
        "total_voltage_violation_auc": _sum("voltage_violation_auc"),
        "mean_voltage_violation_rate": _mean("voltage_violation_rate"),
        "mean_action_magnitude": _mean("action_magnitude"),
        "mean_topology_stress": _mean("topology_stress_score"),
        "mean_rule_consistency_score": _mean_finite("rule_consistency_score"),
        "rule_consistency_coverage": _coverage("rule_consistency_applicable"),
        "undervoltage_support_ratio": _ratio("undervoltage_support_consistent", "undervoltage_check_applicable"),
        "overvoltage_mitigation_ratio": _ratio("overvoltage_mitigation_consistent", "overvoltage_check_applicable"),
        "normal_voltage_weak_action_ratio": _ratio("normal_voltage_weak_action", "normal_voltage_case"),
        "large_deviation_under_reaction_ratio": _ratio("large_deviation_under_reaction", "large_deviation_case"),
        "large_deviation_response_consistent_ratio": _ratio("large_deviation_response_consistent", "large_deviation_case"),
        "large_deviation_weak_action_ratio": _ratio("large_deviation_under_reaction", "large_deviation_case"),
        "dominant_policy_tendency": dominant_policy,
        "dominant_control_urgency": dominant_urgency,
        "rule_activation_counts": rule_count_text,
    }


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return int(default)
        return int(float(value))
    except Exception:
        return int(default)


def _safe_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return bool(value)
    if value is None or value == "":
        return bool(default)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _topology_coarse_from_score(score: float) -> str:
    score = float(score)
    if score >= 0.65:
        return "severe"
    if score >= 0.25:
        return "shifted"
    return "normal"


def _coerce_list(raw: Any) -> List[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, tuple):
        return list(raw)
    text = str(raw).strip()
    if not text:
        return []
    try:
        value = json.loads(text)
        if isinstance(value, list):
            return value
    except Exception:
        pass
    try:
        value = ast.literal_eval(text)
        if isinstance(value, (list, tuple)):
            return list(value)
    except Exception:
        pass
    return [part.strip() for part in text.split(";") if part.strip()]


def _pick_counter_label(counter: Counter, ordered_labels: Sequence[str], default_label: str) -> str:
    if not counter:
        return default_label
    best_label = default_label
    best_count = -1
    for label in ordered_labels:
        count = int(counter.get(label, 0))
        if count > best_count:
            best_count = count
            best_label = label
    return best_label


def _lazy_torch():
    import torch

    return torch


def resolve_device(device_arg: str, gpu_arg: str) -> str:
    device_arg = str(device_arg).strip().lower()
    torch = _lazy_torch()
    if device_arg in {"", "auto"}:
        return f"cuda:{gpu_arg}" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and torch.cuda.is_available():
        return f"cuda:{gpu_arg}"
    return device_arg


def _obs_to_tensors(obs_list: Sequence[np.ndarray], device: Any) -> List[Any]:
    torch = _lazy_torch()
    return [torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0) for obs in obs_list]


def _build_actor_inputs(obs_tensors: Sequence[Any], bus_encoders: Any, expected_state_dims: Sequence[int]) -> List[Any]:
    torch = _lazy_torch()
    z_list = None
    if bus_encoders is not None:
        if isinstance(bus_encoders, list):
            z_list = [encoder(obs_tensor) for encoder, obs_tensor in zip(bus_encoders, obs_tensors)]
        else:
            z_list = bus_encoders(obs_tensors)

    actor_inputs = []
    for index, obs_tensor in enumerate(obs_tensors):
        actor_input = obs_tensor
        if z_list is not None and int(expected_state_dims[index]) > int(actor_input.shape[1]):
            actor_input = torch.cat([actor_input, z_list[index]], dim=1)
        if int(expected_state_dims[index]) > int(actor_input.shape[1]):
            pad = torch.zeros(
                (actor_input.shape[0], int(expected_state_dims[index]) - int(actor_input.shape[1])),
                dtype=actor_input.dtype,
                device=actor_input.device,
            )
            actor_input = torch.cat([actor_input, pad], dim=1)
        actor_inputs.append(actor_input)
    return actor_inputs


def _merge_fieldnames(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(str(key))
                seen.add(key)
    return fieldnames


def _stringify_csv_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return int(bool(value))
    return value


def _write_csv(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = _merge_fieldnames(rows)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _stringify_csv_value(row.get(key, "")) for key in fieldnames})


def _parse_vector_cell(raw: Any) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        return raw.astype(np.float32).reshape(-1)
    if isinstance(raw, (list, tuple)):
        return np.asarray(raw, dtype=np.float32).reshape(-1)
    text = str(raw).strip()
    if not text:
        return np.zeros(0, dtype=np.float32)
    if text.startswith("array(") and text.endswith(")"):
        text = text[6:-1].strip()
    try:
        value = json.loads(text)
        if isinstance(value, list):
            return np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        pass
    try:
        value = ast.literal_eval(text)
        if isinstance(value, (list, tuple)):
            return np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        pass
    arr = np.fromstring(text.replace(",", " ").replace(";", " "), sep=" ", dtype=np.float32)
    if arr.size == 0:
        raise ValueError(f"Unable to parse vector cell: {raw}")
    return arr.reshape(-1)


def _has_raw_agent_schema(fieldnames: Sequence[str]) -> bool:
    required = {"episode", "t", "agent_id", "obs_vector", "action_vector"}
    return required.issubset(set(fieldnames))


def _has_feature_schema(fieldnames: Sequence[str]) -> bool:
    required = {
        "episode",
        "t",
        "agent_id",
        "mean_abs_voltage_deviation",
        "undervoltage_score",
        "overvoltage_score",
        "topology_stress_score",
        "action_magnitude",
        "pv_p_mean_abs",
        "pv_q_mean_abs",
        "svc_q_mean_abs",
    }
    return required.issubset(set(fieldnames))


def extract_agent_device_meta(env: Any) -> List[Dict[str, Any]]:
    base_env = getattr(env, "env", env)
    areas = list(getattr(base_env, "areas", []))
    net = getattr(base_env, "net", None)
    if net is None:
        return []
    meta_rows = agent_device_metadata(net, areas)
    for agent_id, row in enumerate(meta_rows):
        row["agent_id"] = int(agent_id)
    return meta_rows


def load_checkpoint_and_env(
    *,
    case: str,
    ckpt_path: str,
    topology_mode: str,
    outage_k: int,
    topology_seed: int,
    outage_policy: str,
    outage_radius: int,
    avoid_slack_hops: int,
    contiguous_partition: bool,
    partition_seed: int,
    device: str,
) -> Dict[str, Any]:
    """Reuse existing project helpers to load env, actors, and bus encoders."""
    from export_rollout import infer_num_agents, load_actors, load_env

    num_agents = infer_num_agents(case)
    env = load_env(
        case=case,
        num_agents=num_agents,
        topology_mode=str(topology_mode).lower(),
        outage_k=int(outage_k),
        outage_policy=str(outage_policy).lower(),
        outage_radius=int(outage_radius),
        avoid_slack_hops=int(avoid_slack_hops),
        topology_seed=int(topology_seed),
        contiguous_partition=bool(contiguous_partition),
        partition_seed=int(partition_seed),
    )

    torch = _lazy_torch()
    torch_device = torch.device(device)
    actors, bus_encoders, expected_state_dims = load_actors(env, ckpt_path, torch_device)
    return {
        "env": env,
        "actors": actors,
        "bus_encoders": bus_encoders,
        "expected_state_dims": expected_state_dims,
        "device": torch_device,
        "num_agents": num_agents,
        "agent_meta": extract_agent_device_meta(env),
    }


def build_episode_summaries(step_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for row in step_rows:
        grouped[_safe_int(row.get("episode", 0), default=0)].append(row)
    return [summarize_episode(grouped[key]) for key in sorted(grouped)]


def build_markdown_report(
    *,
    step_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> str:
    policy_counts = Counter(str(row.get("policy_tendency_label", "efficiency-oriented")) for row in step_rows)
    urgency_counts = Counter(str(row.get("control_urgency_label", "low")) for row in step_rows)
    rule_counts = Counter()
    for row in step_rows:
        for name in str(row.get("activated_rule_names", "")).split(";"):
            if name.strip():
                rule_counts[name.strip()] += 1

    mean_dev = float(np.mean([_safe_float(row.get("mean_abs_voltage_deviation", 0.0), 0.0) for row in step_rows])) if step_rows else 0.0
    mean_action = float(np.mean([_safe_float(row.get("action_magnitude", 0.0), 0.0) for row in step_rows])) if step_rows else 0.0
    total_uv = float(sum(_safe_float(row.get("undervoltage_score", 0.0), 0.0) for row in step_rows))
    total_ov = float(sum(_safe_float(row.get("overvoltage_score", 0.0), 0.0) for row in step_rows))
    total_violation_auc = float(sum(_safe_float(row.get("voltage_violation_auc", 0.0), 0.0) for row in step_rows))
    consistency_values = [_safe_float(row.get("rule_consistency_score", float("nan")), float("nan")) for row in step_rows]
    consistency_values = [value for value in consistency_values if np.isfinite(value)]
    mean_consistency = float(np.mean(consistency_values)) if consistency_values else float("nan")
    mean_consistency_text = f"{mean_consistency:.4f}" if np.isfinite(mean_consistency) else "not applicable"
    consistency_coverage = float(sum(_safe_float(row.get("rule_consistency_applicable", 0.0), 0.0) for row in step_rows) / len(step_rows)) if step_rows else 0.0
    uv_cases = float(sum(_safe_float(row.get("undervoltage_case", 0.0), 0.0) for row in step_rows))
    ov_cases = float(sum(_safe_float(row.get("overvoltage_case", 0.0), 0.0) for row in step_rows))
    uv_applicable = float(sum(_safe_float(row.get("undervoltage_check_applicable", 0.0), 0.0) for row in step_rows))
    ov_applicable = float(sum(_safe_float(row.get("overvoltage_check_applicable", 0.0), 0.0) for row in step_rows))
    normal_cases = float(sum(_safe_float(row.get("normal_voltage_case", 0.0), 0.0) for row in step_rows))
    large_cases = float(sum(_safe_float(row.get("large_deviation_case", 0.0), 0.0) for row in step_rows))
    uv_support_ratio = float(sum(_safe_float(row.get("undervoltage_support_consistent", 0.0), 0.0) for row in step_rows) / uv_applicable) if uv_applicable > 0 else 0.0
    ov_mitigation_ratio = float(sum(_safe_float(row.get("overvoltage_mitigation_consistent", 0.0), 0.0) for row in step_rows) / ov_applicable) if ov_applicable > 0 else 0.0
    normal_weak_ratio = float(sum(_safe_float(row.get("normal_voltage_weak_action", 0.0), 0.0) for row in step_rows) / normal_cases) if normal_cases > 0 else 0.0
    large_under_ratio = float(sum(_safe_float(row.get("large_deviation_under_reaction", row.get("large_deviation_weak_action", 0.0)), 0.0) for row in step_rows) / large_cases) if large_cases > 0 else 0.0
    large_response_ratio = float(sum(_safe_float(row.get("large_deviation_response_consistent", 0.0), 0.0) for row in step_rows) / large_cases) if large_cases > 0 else 0.0
    dominant_policy = _pick_counter_label(policy_counts, ["efficiency-oriented", "corrective", "protective"], "efficiency-oriented")
    dominant_urgency = _pick_counter_label(urgency_counts, ["low", "medium", "high"], "low")
    representative_eps = sorted(
        episode_rows,
        key=lambda row: (-_safe_float(row.get("mean_voltage_deviation", 0.0), 0.0), _safe_int(row.get("episode", 0), 0)),
    )[:3]

    lines: List[str] = ["# Fuzzy Policy Explainer Report", "", "## Run Metadata"]
    for key, value in metadata.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Overall Behavior Summary",
            f"The mean voltage deviation is {mean_dev:.4f} p.u.; cumulative safety-band undervoltage intensity is {total_uv:.4f}, overvoltage intensity is {total_ov:.4f}, and violation AUC is {total_violation_auc:.4f}.",
            f"The mean action magnitude is {mean_action:.4f}, and the dominant policy tendency is {dominant_policy}.",
            f"Control urgency is most frequently classified as {dominant_urgency}.",
            f"The mean rule consistency score is {mean_consistency_text} over {consistency_coverage:.2%} applicable rows; undervoltage support ratio {uv_support_ratio:.4f}, overvoltage mitigation ratio {ov_mitigation_ratio:.4f}, normal-voltage weak-action ratio {normal_weak_ratio:.4f}, large-deviation response-consistent ratio {large_response_ratio:.4f}, and large-deviation under-reaction ratio {large_under_ratio:.4f}.",
            "",
            "## Representative Episodes",
        ]
    )

    if representative_eps:
        for summary in representative_eps:
            episode = _safe_int(summary.get("episode", 0), 0)
            exemplar_rows = [row for row in step_rows if _safe_int(row.get("episode", 0), 0) == episode]
            exemplar_rows.sort(key=lambda row: (-_safe_float(row.get("top_rule_activation", 0.0), 0.0), _safe_int(row.get("t", 0), 0), _safe_int(row.get("agent_id", 0), 0)))
            exemplar = exemplar_rows[0] if exemplar_rows else None
            lines.append(f"### Episode {episode}")
            lines.append(
                f"Mean deviation {float(summary.get('mean_voltage_deviation', 0.0)):.4f}, mean action magnitude {float(summary.get('mean_action_magnitude', 0.0)):.4f}, dominant tendency {summary.get('dominant_policy_tendency', 'efficiency-oriented')}."
            )
            if exemplar is not None:
                lines.append(str(exemplar.get("explanation_text", "")).strip())
            lines.append("")
    else:
        lines.append("No episodes were available for summarization.")
        lines.append("")

    lines.extend(["## Frequent Rule Activations"])
    if rule_counts:
        lines.extend(["| Rule | Count |", "| --- | ---: |"])
        for name, count in rule_counts.most_common(8):
            lines.append(f"| {name} | {count} |")
    else:
        lines.append("No rule activations were recorded.")
    lines.extend(
        [
            "",
            "## Operator-Facing Interpretation",
            "The explanations should be read as a post-hoc heuristic linguistic audit of the learned policy, not as a controller or a formal safety certificate. Strong reactive support under safety-band undervoltage indicates a corrective voltage-recovery tendency, while limited actions near nominal voltages indicate an efficiency-oriented operating mode.",
            "",
        ]
    )
    return "\n".join(lines)


def export_explanations(
    *,
    step_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    out_dir: str,
    export_step_csv: bool,
    export_episode_csv: bool,
    export_md_report: bool,
    stem: str,
    metadata: Mapping[str, Any],
) -> Dict[str, Optional[str]]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Optional[str]] = {"step_csv": None, "episode_csv": None, "markdown_report": None}

    if export_step_csv and step_rows:
        paths["step_csv"] = str(Path(out_dir) / f"{stem}_step.csv")
        _write_csv(paths["step_csv"], step_rows)
    if export_episode_csv and episode_rows:
        paths["episode_csv"] = str(Path(out_dir) / f"{stem}_episode.csv")
        _write_csv(paths["episode_csv"], episode_rows)
    if export_md_report:
        paths["markdown_report"] = str(Path(out_dir) / f"{stem}_report.md")
        report = build_markdown_report(step_rows=step_rows, episode_rows=episode_rows, metadata=metadata)
        with open(paths["markdown_report"], "w", encoding="utf-8") as handle:
            handle.write(report)
    return paths


def _explain_from_raw_agent_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    algo_label: str,
    default_topology_mode: str,
    default_outage_k: int,
    audit_v_low: float = DEFAULT_AUDIT_V_LOW,
    audit_v_high: float = DEFAULT_AUDIT_V_HIGH,
) -> List[Dict[str, Any]]:
    step_rows: List[Dict[str, Any]] = []
    for row in rows:
        obs_vector = _parse_vector_cell(row.get("obs_vector", ""))
        action_vector = _parse_vector_cell(row.get("action_vector", ""))
        obs_features = parse_obs_vector(obs_vector, audit_v_low=audit_v_low, audit_v_high=audit_v_high)
        act_features = split_action_components(
            action_vector,
            action_dim=len(action_vector),
            maybe_device_meta={
                "pv_count": _safe_int(row.get("pv_count", -1), default=-1),
                "svc_count": _safe_int(row.get("svc_count", -1), default=-1),
                "action_protocol": str(row.get("action_protocol", "")),
                "action_layout": str(row.get("action_layout", "")),
            },
        )
        topo_features = infer_topology_stress(row, default_topology_mode=default_topology_mode, default_outage_k=default_outage_k)
        feature_row = {
            **{key: row.get(key) for key in row.keys()},
            "algo_label": algo_label,
            "episode": _safe_int(row.get("episode", 0), 0),
            "t": _safe_int(row.get("t", 0), 0),
            "agent_id": _safe_int(row.get("agent_id", 0), 0),
            **obs_features,
            **act_features,
            **topo_features,
        }
        memberships = compute_fuzzy_memberships(feature_row)
        outputs = evaluate_explanation_rules(feature_row, memberships)
        feature_row.update(
            {
                "control_urgency_label": outputs["control_urgency_label"],
                "policy_tendency_label": outputs["policy_tendency_label"],
                "undervoltage_label": outputs["undervoltage_label"],
                "overvoltage_label": outputs["overvoltage_label"],
                "voltage_deviation_label": outputs["voltage_deviation_label"],
                "reactive_strength_label": outputs["reactive_strength_label"],
                "active_curtailment_label": outputs["active_curtailment_label"],
                "topology_stress_label": outputs["topology_stress_label"],
                "top_rule_name": outputs["top_rule_name"],
                "top_rule_activation": outputs["top_rule_activation"],
                "activated_rule_names": ";".join(outputs["activated_rule_names"]),
                "flag_under_reaction": int(bool(outputs["flag_under_reaction"])),
                **compute_rule_consistency_audit(feature_row, outputs),
                "explanation_text": generate_explanation_text(feature_row, outputs),
            }
        )
        step_rows.append(feature_row)
    return step_rows


def _explain_from_feature_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    algo_label: str,
    default_topology_mode: str,
    default_outage_k: int,
) -> List[Dict[str, Any]]:
    step_rows: List[Dict[str, Any]] = []
    for row in rows:
        action_protocol = str(row.get("action_protocol", "")).strip().lower()
        action_layout = str(row.get("action_layout", "")).strip().lower()
        if (
            action_protocol == REACTIVE_ACTION_PROTOCOL
            and action_layout != REACTIVE_ACTION_LAYOUT
        ):
            raise ValueError(
                "Reactive-only feature CSV rows require "
                f"action_layout='{REACTIVE_ACTION_LAYOUT}'. Regenerate the feature "
                "CSV from raw per-agent rollout data to avoid legacy action decoding."
            )
        inferred_topology = infer_topology_stress(
            row,
            default_topology_mode=default_topology_mode,
            default_outage_k=default_outage_k,
        )
        has_topology_score = row.get("topology_stress_score", None) not in (None, "")
        topology_score = (
            _safe_float(row.get("topology_stress_score", 0.0), 0.0)
            if has_topology_score
            else float(inferred_topology.get("topology_stress_score", 0.0))
        )
        feature_row: Dict[str, Any] = {
            **{key: row.get(key) for key in row.keys()},
            **inferred_topology,
            "algo_label": algo_label,
            "episode": _safe_int(row.get("episode", 0), 0),
            "t": _safe_int(row.get("t", 0), 0),
            "agent_id": _safe_int(row.get("agent_id", 0), 0),
            "mean_abs_voltage_deviation": _safe_float(row.get("mean_abs_voltage_deviation", 0.0), 0.0),
            "undervoltage_score": _safe_float(row.get("undervoltage_score", 0.0), 0.0),
            "overvoltage_score": _safe_float(row.get("overvoltage_score", 0.0), 0.0),
            "voltage_violation_rate": _safe_float(row.get("voltage_violation_rate", 0.0), 0.0),
            "max_under_voltage": _safe_float(row.get("max_under_voltage", row.get("undervoltage_score", 0.0)), 0.0),
            "max_over_voltage": _safe_float(row.get("max_over_voltage", row.get("overvoltage_score", 0.0)), 0.0),
            "voltage_violation_auc": _safe_float(row.get("voltage_violation_auc", 0.0), 0.0),
            "audit_v_low": _safe_float(row.get("audit_v_low", DEFAULT_AUDIT_V_LOW), DEFAULT_AUDIT_V_LOW),
            "audit_v_high": _safe_float(row.get("audit_v_high", DEFAULT_AUDIT_V_HIGH), DEFAULT_AUDIT_V_HIGH),
            "voltage_metric_version": str(row.get("voltage_metric_version", "safety_band_v1")),
            "topology_stress_score": topology_score,
            "topology_stress": topology_score,
            "topology_stress_coarse": _topology_coarse_from_score(topology_score),
            "action_magnitude": _safe_float(row.get("action_magnitude", 0.0), 0.0),
            "pv_p_mean_abs": _safe_float(row.get("pv_p_mean_abs", 0.0), 0.0),
            "pv_q_mean_abs": _safe_float(row.get("pv_q_mean_abs", 0.0), 0.0),
            "svc_q_mean_abs": _safe_float(row.get("svc_q_mean_abs", 0.0), 0.0),
            "active_curtailment_strength": _safe_float(row.get("active_curtailment_strength", 0.0), 0.0),
            "reactive_action_strength": _safe_float(
                row.get(
                    "reactive_action_strength",
                    np.mean([
                        _safe_float(row.get("pv_q_mean_abs", 0.0), 0.0),
                        _safe_float(row.get("svc_q_mean_abs", 0.0), 0.0),
                    ]),
                ),
                0.0,
            ),
            "net_reactive_support_direction": str(row.get("net_reactive_support_direction", "balanced")),
            "net_reactive_direction_available": int(
                _safe_bool(
                    row.get("net_reactive_direction_available", ""),
                    default=row.get("net_reactive_support_direction", None) not in (None, ""),
                )
            ),
            "active_curtailment_available": int(
                _safe_bool(
                    row.get("active_curtailment_available", ""),
                    default=row.get("active_curtailment_strength", None) not in (None, ""),
                )
            ),
            "v_min": _safe_float(row.get("v_min", 1.0), 1.0),
            "v_max": _safe_float(row.get("v_max", 1.0), 1.0),
            "mean_v": _safe_float(row.get("mean_v", 1.0), 1.0),
        }
        memberships = compute_fuzzy_memberships(feature_row)
        outputs = evaluate_explanation_rules(feature_row, memberships)
        feature_row.update(
            {
                "control_urgency_label": outputs["control_urgency_label"],
                "policy_tendency_label": outputs["policy_tendency_label"],
                "undervoltage_label": outputs["undervoltage_label"],
                "overvoltage_label": outputs["overvoltage_label"],
                "voltage_deviation_label": outputs["voltage_deviation_label"],
                "reactive_strength_label": outputs["reactive_strength_label"],
                "active_curtailment_label": outputs["active_curtailment_label"],
                "topology_stress_label": outputs["topology_stress_label"],
                "top_rule_name": outputs["top_rule_name"],
                "top_rule_activation": outputs["top_rule_activation"],
                "activated_rule_names": ";".join(outputs["activated_rule_names"]),
                "flag_under_reaction": int(bool(outputs["flag_under_reaction"])),
                **compute_rule_consistency_audit(feature_row, outputs),
                "explanation_text": generate_explanation_text(feature_row, outputs),
            }
        )
        step_rows.append(feature_row)
    return step_rows


def explain_from_rollout_csv(
    *,
    rollout_csv: str,
    out_dir: str,
    algo_label: str,
    export_step_csv: bool,
    export_episode_csv: bool,
    export_md_report: bool,
    default_topology_mode: str,
    default_outage_k: int,
    default_case: str = "",
    audit_v_low: float = DEFAULT_AUDIT_V_LOW,
    audit_v_high: float = DEFAULT_AUDIT_V_HIGH,
) -> Dict[str, Any]:
    with open(rollout_csv, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    if not rows:
        raise ValueError(f"Rollout CSV has no rows: {rollout_csv}")

    declared_cases = {
        str(row.get("case", "")).strip()
        for row in rows
        if str(row.get("case", "")).strip()
    }
    if len(declared_cases) > 1:
        raise ValueError(f"Rollout CSV mixes multiple case values: {sorted(declared_cases)}")
    resolved_case = next(iter(declared_cases), str(default_case).strip())
    if not resolved_case:
        raise ValueError(
            "Rollout CSV does not contain case metadata. Pass --case explicitly "
            "or regenerate the CSV with the current export_rollout.py."
        )
    if declared_cases and default_case and resolved_case != str(default_case).strip():
        raise ValueError(
            f"Rollout CSV case={resolved_case!r} does not match --case={default_case!r}."
        )
    for row in rows:
        row["case"] = resolved_case

    if _has_raw_agent_schema(fieldnames):
        step_rows = _explain_from_raw_agent_rows(
            rows,
            algo_label=algo_label,
            default_topology_mode=default_topology_mode,
            default_outage_k=default_outage_k,
            audit_v_low=audit_v_low,
            audit_v_high=audit_v_high,
        )
    elif _has_feature_schema(fieldnames):
        if "voltage_metric_version" not in fieldnames:
            raise ValueError(
                "Feature CSVs must include voltage_metric_version='safety_band_v1' (or be regenerated from raw agent CSV) "
                "so undervoltage_score/overvoltage_score are not confused with legacy nominal-deviation metrics."
            )
        bad_versions = sorted(
            {
                str(row.get("voltage_metric_version", "")).strip()
                for row in rows
                if str(row.get("voltage_metric_version", "")).strip() != "safety_band_v1"
            }
        )
        if bad_versions:
            raise ValueError(
                "Unsupported voltage_metric_version values in feature CSV: "
                + ", ".join(repr(value) for value in bad_versions)
                + ". Expected 'safety_band_v1'."
            )
        step_rows = _explain_from_feature_rows(
            rows,
            algo_label=algo_label,
            default_topology_mode=default_topology_mode,
            default_outage_k=default_outage_k,
        )
    else:
        raise ValueError(
            "The provided rollout CSV does not contain enough per-agent information for offline fuzzy explanation. "
            "Current export_rollout.py outputs system-level metrics only. Minimum additional fields are: "
            "episode, t, agent_id, obs_vector, action_vector, pv_count/svc_count (or equivalent action layout metadata), "
            "and topology_mode/num_outages/n_components."
        )

    episode_rows = build_episode_summaries(step_rows)
    stem = f"fuzzy_{algo_label}_{Path(rollout_csv).stem}"
    output_paths = export_explanations(
        step_rows=step_rows,
        episode_rows=episode_rows,
        out_dir=out_dir,
        export_step_csv=export_step_csv,
        export_episode_csv=export_episode_csv,
        export_md_report=export_md_report,
        stem=stem,
        metadata={
            "algo_label": algo_label,
            "rollout_csv": rollout_csv,
            "rows": len(rows),
            "audit_v_low": float(audit_v_low),
            "audit_v_high": float(audit_v_high),
            "protocol_id": str(rows[0].get("protocol_id", "")),
            "protocol_hash": str(rows[0].get("protocol_hash", "")),
            "code_hash": str(rows[0].get("code_hash", "")),
            "action_protocol": str(rows[0].get("action_protocol", "")),
            "action_layout": str(rows[0].get("action_layout", "")),
            "action_metric_version": str(rows[0].get("action_metric_version", "")),
            "case": resolved_case,
            "profile_seed": rows[0].get("profile_seed", ""),
            "profile_scenario": str(rows[0].get("profile_scenario", "")),
            "profile_load_multiplier": rows[0].get(
                "profile_load_multiplier",
                "",
            ),
        },
    )
    return {
        "step_rows": step_rows,
        "episode_rows": episode_rows,
        "output_paths": output_paths,
    }


def run_deterministic_rollout_and_explain(
    *,
    case: str,
    ckpt_path: str,
    topology_mode: str,
    outage_k: int,
    topology_seed: int,
    outage_policy: str,
    outage_radius: int,
    avoid_slack_hops: int,
    contiguous_partition: bool,
    partition_seed: int,
    episodes: int,
    steps: Optional[int],
    device: str,
    algo_label: str,
    out_dir: str,
    export_step_csv: bool,
    export_episode_csv: bool,
    export_md_report: bool,
    episode_seed_base: int,
    audit_v_low: float = DEFAULT_AUDIT_V_LOW,
    audit_v_high: float = DEFAULT_AUDIT_V_HIGH,
) -> Dict[str, Any]:
    from evaluate_topology_shift_deterministic import seed_all
    from export_rollout import _refresh_bus_encoders, default_steps

    bundle = load_checkpoint_and_env(
        case=case,
        ckpt_path=ckpt_path,
        topology_mode=topology_mode,
        outage_k=outage_k,
        topology_seed=topology_seed,
        outage_policy=outage_policy,
        outage_radius=outage_radius,
        avoid_slack_hops=avoid_slack_hops,
        contiguous_partition=contiguous_partition,
        partition_seed=partition_seed,
        device=device,
    )

    env = bundle["env"]
    actors = bundle["actors"]
    bus_encoders = bundle["bus_encoders"]
    expected_state_dims = bundle["expected_state_dims"]
    torch_device = bundle["device"]
    agent_meta = bundle["agent_meta"]

    step_limit = int(steps) if steps is not None else int(default_steps(case))
    step_rows: List[Dict[str, Any]] = []
    torch = _lazy_torch()

    for episode in range(int(episodes)):
        seed_all(int(episode_seed_base) + int(episode))
        obs_list = env.reset()
        _refresh_bus_encoders(env, bus_encoders)

        for t in range(step_limit):
            actions = []
            obs_tensors = _obs_to_tensors(obs_list, torch_device)
            actor_inputs = _build_actor_inputs(obs_tensors, bus_encoders, expected_state_dims)

            with torch.no_grad():
                for agent_idx, actor in enumerate(actors):
                    mean, _ = actor.forward(actor_inputs[agent_idx])
                    action_tensor = torch.tanh(mean)
                    actions.append(action_tensor.detach().cpu().numpy()[0])

            next_obs, rewards, done, info = env.step(actions)

            for agent_idx, obs in enumerate(obs_list):
                obs_features = parse_obs_vector(obs, audit_v_low=audit_v_low, audit_v_high=audit_v_high)
                act_features = split_action_components(actions[agent_idx], action_dim=len(actions[agent_idx]), maybe_device_meta=agent_meta[agent_idx])
                topo_features = infer_topology_stress(
                    {**info, "outage_k": outage_k, "topology_mode": topology_mode},
                    default_topology_mode=topology_mode,
                    default_outage_k=outage_k,
                )

                feature_row: Dict[str, Any] = {
                    "case": case,
                    "algo_label": algo_label,
                    "episode": int(episode),
                    "t": int(t),
                    "agent_id": int(agent_idx),
                    "area_label": f"Area {agent_idx + 1}",
                    "reward": float(rewards[agent_idx]) if agent_idx < len(rewards) else float(np.sum(rewards)),
                    "reward_sum": float(np.sum(rewards)),
                    **obs_features,
                    **act_features,
                    **topo_features,
                    "topology_seed": int(topology_seed),
                    "mean_abs_voltage_deviation": float(obs_features["mean_abs_voltage_deviation"]),
                }

                memberships = compute_fuzzy_memberships(feature_row)
                outputs = evaluate_explanation_rules(feature_row, memberships)
                feature_row.update(
                    {
                        "control_urgency_label": outputs["control_urgency_label"],
                        "policy_tendency_label": outputs["policy_tendency_label"],
                        "undervoltage_label": outputs["undervoltage_label"],
                        "overvoltage_label": outputs["overvoltage_label"],
                        "voltage_deviation_label": outputs["voltage_deviation_label"],
                        "reactive_strength_label": outputs["reactive_strength_label"],
                        "active_curtailment_label": outputs["active_curtailment_label"],
                        "topology_stress_label": outputs["topology_stress_label"],
                        "top_rule_name": outputs["top_rule_name"],
                        "top_rule_activation": outputs["top_rule_activation"],
                        "activated_rule_names": ";".join(outputs["activated_rule_names"]),
                        "flag_under_reaction": int(bool(outputs["flag_under_reaction"])),
                        **compute_rule_consistency_audit(feature_row, outputs),
                        "explanation_text": generate_explanation_text(feature_row, outputs),
                    }
                )
                step_rows.append(feature_row)

            obs_list = next_obs
            if done:
                break

    episode_rows = build_episode_summaries(step_rows)
    output_paths = export_explanations(
        step_rows=step_rows,
        episode_rows=episode_rows,
        out_dir=out_dir,
        export_step_csv=export_step_csv,
        export_episode_csv=export_episode_csv,
        export_md_report=export_md_report,
        stem=f"fuzzy_{algo_label}_{case}_{topology_mode}_k{int(outage_k)}_seed{int(topology_seed)}",
        metadata={
            "case": case,
            "algo_label": algo_label,
            "ckpt_path": ckpt_path,
            "topology_mode": topology_mode,
            "outage_k": int(outage_k),
            "topology_seed": int(topology_seed),
            "episodes": int(episodes),
            "steps": int(step_limit),
            "audit_v_low": float(audit_v_low),
            "audit_v_high": float(audit_v_high),
        },
    )
    return {
        "step_rows": step_rows,
        "episode_rows": episode_rows,
        "output_paths": output_paths,
    }


def add_bool_arg(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str) -> None:
    dest = name.lstrip("-").replace("-", "_")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(name, dest=dest, action="store_true", help=help_text + " (enable)")
    group.add_argument(f"--no_{dest}", dest=dest, action="store_false", help=help_text + " (disable)")
    parser.set_defaults(**{dest: bool(default)})


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Post-hoc Fuzzy Linguistic Interpreter for deterministic MARL Volt/Var policies.")
    parser.add_argument("--case", type=str, default="", choices=["33", "69", "141", "ober", "cartpole"])
    parser.add_argument("--ckpt", type=str, default="", help="Checkpoint path for checkpoint-driven explanation mode.")
    parser.add_argument("--rollout_csv", type=str, default="", help="Existing rollout CSV for csv-driven offline explanation mode.")
    parser.add_argument("--topology_mode", type=str, default="static", choices=["static", "random_reset", "reconfig_reset", "island_reset"])
    parser.add_argument("--outage_k", type=int, default=0)
    parser.add_argument("--topology_seed", type=int, default=0)
    parser.add_argument("--outage_policy", type=str, default="local", choices=["global", "local"])
    parser.add_argument("--outage_radius", type=int, default=2)
    parser.add_argument("--avoid_slack_hops", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", help="cpu / cuda / cuda:0 / auto")
    parser.add_argument("--gpu", type=str, default="0", help="Used when --device=auto and CUDA is available.")
    parser.add_argument("--out_dir", type=str, default="./fuzzy_reports")
    parser.add_argument("--algo_label", type=str, default="", help="Optional label used in output file names and markdown report.")
    parser.add_argument("--episode_seed_base", type=int, default=1234)
    parser.add_argument("--audit_v_low", type=float, default=DEFAULT_AUDIT_V_LOW)
    parser.add_argument("--audit_v_high", type=float, default=DEFAULT_AUDIT_V_HIGH)
    parser.add_argument("--no_contiguous_partition", action="store_true", default=False)
    parser.add_argument("--partition_seed", type=int, default=0)
    add_bool_arg(parser, "--export_step_csv", default=True, help_text="Export step-level explanation CSV")
    add_bool_arg(parser, "--export_episode_csv", default=True, help_text="Export episode-level summary CSV")
    add_bool_arg(parser, "--export_md_report", default=True, help_text="Export markdown report")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    has_ckpt = bool(str(args.ckpt).strip())
    has_rollout = bool(str(args.rollout_csv).strip())
    if has_ckpt == has_rollout:
        parser.error("Provide exactly one of --ckpt or --rollout_csv.")
    if has_ckpt and not str(args.case).strip():
        parser.error("--case is required in checkpoint-driven explanation mode.")
    if not (0.0 < float(args.audit_v_low) < float(args.audit_v_high)):
        parser.error("--audit_v_low and --audit_v_high must satisfy 0 < low < high.")

    device = resolve_device(args.device, args.gpu)
    algo_label = str(args.algo_label).strip()
    if not algo_label:
        algo_label = Path(args.ckpt if has_ckpt else args.rollout_csv).stem

    if has_ckpt:
        result = run_deterministic_rollout_and_explain(
            case=args.case,
            ckpt_path=str(args.ckpt),
            topology_mode=str(args.topology_mode).lower(),
            outage_k=int(args.outage_k),
            topology_seed=int(args.topology_seed),
            outage_policy=str(args.outage_policy).lower(),
            outage_radius=int(args.outage_radius),
            avoid_slack_hops=int(args.avoid_slack_hops),
            contiguous_partition=(not args.no_contiguous_partition),
            partition_seed=int(args.partition_seed),
            episodes=int(args.episodes),
            steps=args.steps,
            device=device,
            algo_label=algo_label,
            out_dir=str(args.out_dir),
            export_step_csv=bool(args.export_step_csv),
            export_episode_csv=bool(args.export_episode_csv),
            export_md_report=bool(args.export_md_report),
            episode_seed_base=int(args.episode_seed_base),
            audit_v_low=float(args.audit_v_low),
            audit_v_high=float(args.audit_v_high),
        )
    else:
        result = explain_from_rollout_csv(
            rollout_csv=str(args.rollout_csv),
            out_dir=str(args.out_dir),
            algo_label=algo_label,
            export_step_csv=bool(args.export_step_csv),
            export_episode_csv=bool(args.export_episode_csv),
            export_md_report=bool(args.export_md_report),
            default_topology_mode=str(args.topology_mode).lower(),
            default_outage_k=int(args.outage_k),
            default_case=str(args.case),
            audit_v_low=float(args.audit_v_low),
            audit_v_high=float(args.audit_v_high),
        )

    print("Fuzzy explanation export complete.")
    for key, value in result["output_paths"].items():
        if value:
            print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
