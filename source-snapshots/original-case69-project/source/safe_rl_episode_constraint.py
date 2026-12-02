"""Canonical episode-start constraint semantics for Safe RL R2."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


CONSTRAINT_SEMANTICS_ID = "EPISODE_START_DISCOUNTED_COST_V1"
DUAL_SAMPLING_REPLAY_OCCUPANCY = "REPLAY_OCCUPANCY"
DUAL_SAMPLING_COMPLETE_EPISODE_START = "COMPLETE_EPISODE_START_REPLAY"
ORDERED_RETURN_ID = "ORDERED_EPISODE_DISCOUNTED_RETURN_V1"
BUDGET_RULE_ID = "BASELINE_EPISODE_START_Q50_Q75_Q90_LINEAR_V1"
BUDGET_NAMES = ("strict", "medium", "loose")
BUDGET_QUANTILES = {"strict": 0.50, "medium": 0.75, "loose": 0.90}
R2_PROTOCOL_ID = "case69_safe_rl_episode_constraint_r2_executable_calibration_v1"
R2_EXECUTABLE_STATUS = "FROZEN_EXECUTABLE_BASELINES_CALIBRATION_READY"
R2_CONFIRMATION_BRIDGE_REVISION = "R2_CONFIRMATION_EXECUTION_BRIDGE_V1"


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def r2_protocol_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "protocols"
        / "safe_rl_episode_constraint_r2_protocol.json"
    )


def validate_r2_execution_identity(
    *,
    protocol_id: str,
    protocol_sha256: str,
    authorization_path: str | Path,
    source_sha256: str,
    phase: str,
    arm: str,
) -> dict[str, object]:
    """Validate a phase-scoped external authorization against frozen bytes."""

    path = r2_protocol_path()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(protocol_id) != R2_PROTOCOL_ID or payload.get("protocol_id") != R2_PROTOCOL_ID:
        raise ValueError("R2 protocol ID mismatch")
    if str(protocol_sha256).lower() != sha256_file(path):
        raise ValueError("R2 protocol SHA mismatch")
    if payload.get("status") != R2_EXECUTABLE_STATUS:
        raise ValueError("R2 protocol status mismatch")
    authorization = Path(authorization_path) if str(authorization_path) else None
    if authorization is None or not authorization.is_file():
        raise PermissionError("R2 execution authorization is absent")
    auth = json.loads(authorization.read_text(encoding="utf-8"))
    selected_phase = str(phase).strip()
    expected_status = {
        "engineering_pilot": "R2_ENGINEERING_PILOT_AUTHORIZED",
        "calibration": "R2_CALIBRATION_AUTHORIZED",
        "confirmation": "R2_CONFIRMATION_AUTHORIZED",
    }.get(selected_phase)
    if expected_status is None:
        raise PermissionError(f"R2 phase is prohibited: {selected_phase}")
    if auth.get("status") != expected_status:
        raise PermissionError("R2 phase authorization status mismatch")
    if auth.get("protocol_sha256") != sha256_file(path):
        raise PermissionError("R2 authorization protocol SHA mismatch")
    if auth.get("source_sha256") != str(source_sha256).lower():
        raise PermissionError("R2 authorization source SHA mismatch")
    allowed_phases = set(str(value) for value in auth.get("allowed_phases", []))
    if selected_phase not in allowed_phases:
        raise PermissionError(f"R2 phase is not authorized: {selected_phase}")
    allowed_arms = set(str(value) for value in auth.get("allowed_arms", []))
    if str(arm) not in allowed_arms:
        raise PermissionError(f"R2 arm is not authorized: {arm}")
    if selected_phase == "confirmation":
        if auth.get("bridge_revision") != R2_CONFIRMATION_BRIDGE_REVISION:
            raise PermissionError("R2 confirmation bridge revision is missing or stale")
        if auth.get("confirmation_authorized") is not True:
            raise PermissionError("R2 confirmation authorization is not enabled")
        if auth.get("scientific_execution_authorized") is not True:
            raise PermissionError("R2 scientific confirmation execution is not authorized")
    elif auth.get("confirmation_authorized") is not False:
        raise PermissionError("R2 non-confirmation authorization must prohibit confirmation")
    return auth


def discounted_episode_returns(
    costs: Sequence[float],
    dones: Sequence[bool],
    gamma: float,
    *,
    expected_length: int | None = None,
) -> np.ndarray:
    """Return ordered cost-to-go values without crossing an episode boundary."""

    values = np.asarray(costs, dtype=np.float64).reshape(-1)
    terminal = np.asarray(dones, dtype=bool).reshape(-1)
    if values.size == 0 or values.shape != terminal.shape:
        raise ValueError("costs and dones must be aligned and non-empty")
    discount = float(gamma)
    if not math.isfinite(discount) or not 0.0 <= discount <= 1.0:
        raise ValueError("gamma must be finite and within [0, 1]")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("ordered safety costs must be finite and nonnegative")
    if expected_length is not None and values.size != int(expected_length):
        raise ValueError("ordered episode length mismatch")
    terminal_positions = np.flatnonzero(terminal)
    if terminal_positions.tolist() != [values.size - 1]:
        raise ValueError("ordered episode must terminate exactly at its final row")
    result = np.zeros_like(values)
    accumulator = 0.0
    for index in range(values.size - 1, -1, -1):
        accumulator = float(values[index]) + discount * accumulator
        result[index] = accumulator
    return result


def episode_start_return(
    costs: Sequence[float],
    dones: Sequence[bool],
    gamma: float,
    *,
    expected_length: int | None = None,
) -> float:
    return float(
        discounted_episode_returns(
            costs,
            dones,
            gamma,
            expected_length=expected_length,
        )[0]
    )


def calibrate_budget_values(episode_start_returns: Sequence[float]) -> dict[str, float]:
    """Apply the preregistered linear quantile rule to baseline Gc0 values."""

    values = np.asarray(episode_start_returns, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("baseline episode-start returns must be finite and nonnegative")
    return {
        name: float(np.quantile(values, quantile, method="linear"))
        for name, quantile in BUDGET_QUANTILES.items()
    }


def validate_budget_registry(
    payload: Mapping[str, object],
    *,
    require_selected: bool,
    expected_calibration_manifest_sha256: str | None = None,
) -> dict[str, float] | None:
    if payload.get("budget_rule_id") != BUDGET_RULE_ID:
        raise ValueError("episode-start budget rule identity mismatch")
    if payload.get("constraint_semantics_id") != CONSTRAINT_SEMANTICS_ID:
        raise ValueError("constraint semantics identity mismatch")
    if payload.get("quantile_method") != "linear":
        raise ValueError("budget quantile method mismatch")
    if payload.get("quantiles") != BUDGET_QUANTILES:
        raise ValueError("budget quantiles mismatch")
    selected = bool(payload.get("selected", False))
    if require_selected and not selected:
        raise ValueError("episode-start budgets are not selected")
    if expected_calibration_manifest_sha256 is not None and (
        payload.get("calibration_manifest_sha256")
        != expected_calibration_manifest_sha256
    ):
        raise ValueError("budget registry calibration identity mismatch")
    values = payload.get("values")
    if not selected:
        if values != {name: None for name in BUDGET_NAMES}:
            raise ValueError("unselected budget registry contains numeric values")
        return None
    if not isinstance(values, Mapping) or set(values) != set(BUDGET_NAMES):
        raise ValueError("selected budget registry is incomplete")
    numeric = {name: float(values[name]) for name in BUDGET_NAMES}
    if not all(math.isfinite(value) and value >= 0.0 for value in numeric.values()):
        raise ValueError("selected budget values must be finite and nonnegative")
    if not numeric["strict"] <= numeric["medium"] <= numeric["loose"]:
        raise ValueError("episode-start budgets are not ordered")
    return numeric


def load_budget_registry(
    path: str | Path,
    *,
    require_selected: bool,
    expected_sha256: str | None = None,
    expected_calibration_manifest_sha256: str | None = None,
) -> tuple[dict[str, object], dict[str, float] | None]:
    selected = Path(path)
    if not selected.is_file():
        raise FileNotFoundError(selected)
    observed_sha = sha256_file(selected)
    if expected_sha256 is not None and observed_sha != str(expected_sha256).lower():
        raise ValueError("budget registry SHA mismatch")
    payload = json.loads(selected.read_text(encoding="utf-8"))
    values = validate_budget_registry(
        payload,
        require_selected=require_selected,
        expected_calibration_manifest_sha256=expected_calibration_manifest_sha256,
    )
    return payload, values
