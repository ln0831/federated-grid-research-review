"""Canonical topology telemetry validation and CSV serialization."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Sequence

import numpy as np


REQUIRED_TOPOLOGY_FIELDS = (
    "requested_change_count",
    "applied_change_count",
    "opened_lines",
    "closed_ties",
    "topology_hash_before",
    "topology_hash_after",
    "connected_components",
    "served_load_ratio",
    "topology_is_connected",
    "topology_is_radial",
    "fallback_reason",
    "topology_episode_seed",
    "reconfiguration_tier",
    "initialization_loss_ratio",
    "open_min_slack_hops",
)


def _as_sequence(value: Any) -> list[Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid topology telemetry sequence: {value!r}") from exc
    if not isinstance(value, (list, tuple)):
        raise RuntimeError(f"topology telemetry sequence expected, observed={type(value).__name__}")
    return list(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes"}:
            return True
        if normalized in {"0", "false", "no", ""}:
            return False
        raise RuntimeError(f"invalid topology boolean value: {value!r}")
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if (
        isinstance(value, (float, np.floating))
        and np.isfinite(float(value))
        and float(value) in (0.0, 1.0)
    ):
        return bool(value)
    raise RuntimeError(f"invalid topology boolean value: {value!r}")


def validate_topology_info(
    info: Mapping[str, Any],
    *,
    expected_mode: str | None = None,
    required: bool | None = None,
) -> bool:
    missing = [field for field in REQUIRED_TOPOLOGY_FIELDS if field not in info]
    must_exist = (
        str(info.get("protocol_id", "")).startswith("q1_physics_aligned_vvc_v3")
        if required is None
        else bool(required)
    )
    if missing:
        if must_exist:
            raise RuntimeError(f"topology telemetry is incomplete: missing={missing}")
        return False

    mode = str(
        expected_mode
        if expected_mode is not None
        else info.get("requested_topology_mode", info.get("topology_mode", "static"))
    )
    requested = int(info["requested_change_count"])
    applied = int(info["applied_change_count"])
    before = str(info["topology_hash_before"])
    after = str(info["topology_hash_after"])
    fallback = str(info["fallback_reason"])
    opened = _as_sequence(info["opened_lines"])
    closed = _as_sequence(info["closed_ties"])
    tier = str(info["reconfiguration_tier"])
    loss_ratio = float(info["initialization_loss_ratio"])
    served_load_ratio = float(info["served_load_ratio"])
    topology_is_connected = _as_bool(info["topology_is_connected"])
    topology_is_radial = _as_bool(info["topology_is_radial"])
    open_hops = int(info["open_min_slack_hops"])
    if not np.isfinite(served_load_ratio):
        raise RuntimeError(f"invalid served load ratio: {served_load_ratio!r}")
    if not np.isfinite(loss_ratio):
        raise RuntimeError(f"invalid initialization loss ratio: {loss_ratio!r}")

    if mode == "reconfig_reset":
        if requested != 1 or applied != 1:
            raise RuntimeError(
                f"strict reconfiguration telemetry mismatch: requested={requested}, applied={applied}"
            )
        if before == after:
            raise RuntimeError("strict reconfiguration telemetry has unchanged topology hash")
        if int(info["connected_components"]) != 1:
            raise RuntimeError("strict reconfiguration telemetry is disconnected")
        if served_load_ratio < 1.0 - 1e-12:
            raise RuntimeError("strict reconfiguration telemetry has unserved load")
        if not topology_is_connected:
            raise RuntimeError("strict reconfiguration telemetry is not connected")
        if not topology_is_radial:
            raise RuntimeError("strict reconfiguration telemetry is non-radial")
        if len(opened) != 1 or len(closed) != 1:
            raise RuntimeError(
                "strict reconfiguration branch exchange must contain exactly "
                f"one opened line and one closed tie: opened={opened}, closed={closed}"
            )
        if tier not in {
            "primary_reconfiguration",
            "stress_reconfiguration",
            "stress_curated",
        }:
            raise RuntimeError(f"invalid reconfiguration reporting tier: {tier!r}")
        if loss_ratio <= 0.0:
            raise RuntimeError(f"invalid initialization loss ratio: {loss_ratio!r}")
        if open_hops < 0:
            raise RuntimeError(f"invalid opened-line slack distance: {open_hops}")
        if fallback:
            raise RuntimeError(f"strict reconfiguration unexpectedly used fallback: {fallback}")
    elif mode == "random_reset":
        if requested <= 0 or applied != requested:
            raise RuntimeError(
                "random_reset must apply every requested outage: "
                f"requested={requested}, applied={applied}"
            )
        if before == after:
            raise RuntimeError("random_reset telemetry has unchanged topology hash")
        if len(opened) != applied or closed:
            raise RuntimeError(
                "random_reset telemetry has invalid branch changes: "
                f"opened={opened}, closed={closed}"
            )
        if fallback:
            raise RuntimeError(f"random_reset unexpectedly used fallback: {fallback}")
    elif mode == "static":
        if requested != 0 or applied != 0 or before != after:
            raise RuntimeError("static topology telemetry reports an unexpected change")
        if opened or closed:
            raise RuntimeError("static topology telemetry contains branch changes")
        if int(info["connected_components"]) != 1 or not topology_is_connected:
            raise RuntimeError("static topology telemetry is disconnected")
        if not topology_is_radial:
            raise RuntimeError("static topology telemetry is non-radial")
        if served_load_ratio < 1.0 - 1e-12:
            raise RuntimeError("static topology telemetry has unserved load")
        if tier != "static" or abs(loss_ratio - 1.0) > 1e-12 or open_hops != -1:
            raise RuntimeError("static topology telemetry has invalid reporting-tier metadata")
    return True


def topology_step_fields(info: Mapping[str, Any]) -> Dict[str, Any]:
    if not validate_topology_info(info):
        mode = str(
            info.get("requested_topology_mode", info.get("topology_mode", "static"))
        )
        opened = list(info.get("outage_lines", []))
        requested = 0 if mode == "static" else int(info.get("num_outages", len(opened)))
        return {
            "requested_topology_mode": mode,
            "effective_topology_mode": str(info.get("effective_topology_mode", mode)),
            "requested_change_count": int(requested),
            "applied_change_count": int(len(opened)),
            "opened_lines": json.dumps(opened, separators=(",", ":")),
            "closed_ties": "[]",
            "topology_hash_before": "legacy_unavailable",
            "topology_hash_after": "legacy_unavailable",
            "connected_components": int(info.get("n_components", 1)),
            "served_load_ratio": float(
                1.0 if int(info.get("n_components", 1)) == 1 else 0.0
            ),
            "fallback_reason": "legacy_telemetry_unavailable",
            "topology_episode_seed": int(info.get("topology_episode_seed", -1)),
            "topology_is_connected": int(int(info.get("n_components", 1)) == 1),
            "topology_is_radial": 0,
            "energized_edge_count": 0,
            "reconfig_candidate_id": str(info.get("reconfig_candidate_id", "")),
            "reconfig_attempt_count": int(info.get("reconfig_attempt_count", 0)),
            "reconfiguration_tier": "legacy_unavailable",
            "initialization_loss_ratio": float("nan"),
            "open_min_slack_hops": -1,
            "topology_telemetry_available": 0,
        }
    return {
        "requested_topology_mode": str(
            info.get("requested_topology_mode", info.get("topology_mode", "static"))
        ),
        "effective_topology_mode": str(
            info.get("effective_topology_mode", info.get("topology_mode", "static"))
        ),
        "requested_change_count": int(info["requested_change_count"]),
        "applied_change_count": int(info["applied_change_count"]),
        "opened_lines": json.dumps(list(info["opened_lines"]), separators=(",", ":")),
        "closed_ties": json.dumps(list(info["closed_ties"]), separators=(",", ":")),
        "topology_hash_before": str(info["topology_hash_before"]),
        "topology_hash_after": str(info["topology_hash_after"]),
        "connected_components": int(info["connected_components"]),
        "served_load_ratio": float(info["served_load_ratio"]),
        "fallback_reason": str(info["fallback_reason"]),
        "topology_episode_seed": int(info["topology_episode_seed"]),
        "topology_is_connected": int(_as_bool(info["topology_is_connected"])),
        "topology_is_radial": int(_as_bool(info["topology_is_radial"])),
        "energized_edge_count": int(info.get("energized_edge_count", 0)),
        "reconfig_candidate_id": str(info.get("reconfig_candidate_id", "")),
        "reconfig_attempt_count": int(info.get("reconfig_attempt_count", 0)),
        "reconfiguration_tier": str(info["reconfiguration_tier"]),
        "initialization_loss_ratio": float(info["initialization_loss_ratio"]),
        "open_min_slack_hops": int(info["open_min_slack_hops"]),
        "topology_telemetry_available": 1,
    }


def summarize_topology_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        raise RuntimeError("cannot summarize empty topology evidence")
    tiers = [str(row.get("reconfiguration_tier", "legacy_unavailable")) for row in rows]
    loss_ratios = [
        float(row.get("initialization_loss_ratio", float("nan"))) for row in rows
    ]
    finite_loss_ratios = [value for value in loss_ratios if np.isfinite(value)]
    slack_hops = [
        int(float(row.get("open_min_slack_hops", -1)))
        for row in rows
        if int(float(row.get("open_min_slack_hops", -1))) >= 0
    ]
    return {
        "applied_change_count_mean": float(
            sum(float(row["applied_change_count"]) for row in rows) / len(rows)
        ),
        "topology_hash_change_rate": float(
            sum(
                str(row["topology_hash_before"]) != str(row["topology_hash_after"])
                for row in rows
            )
            / len(rows)
        ),
        "served_load_ratio_min": float(
            min(float(row["served_load_ratio"]) for row in rows)
        ),
        "topology_radial_rate": float(
            sum(bool(int(row["topology_is_radial"])) for row in rows) / len(rows)
        ),
        "unique_topology_hash_after_count": int(
            len({str(row["topology_hash_after"]) for row in rows})
        ),
        "topology_telemetry_available_rate": float(
            sum(bool(int(row.get("topology_telemetry_available", 0))) for row in rows)
            / len(rows)
        ),
        "primary_reconfiguration_rate": float(
            sum(tier == "primary_reconfiguration" for tier in tiers) / len(rows)
        ),
        "stress_reconfiguration_rate": float(
            sum(tier == "stress_reconfiguration" for tier in tiers) / len(rows)
        ),
        "stress_curated_rate": float(
            sum(tier == "stress_curated" for tier in tiers) / len(rows)
        ),
        "initialization_loss_ratio_mean": float(
            np.mean(finite_loss_ratios) if finite_loss_ratios else float("nan")
        ),
        "initialization_loss_ratio_max": float(
            np.max(finite_loss_ratios) if finite_loss_ratios else float("nan")
        ),
        "open_min_slack_hops_min": int(min(slack_hops) if slack_hops else -1),
    }
