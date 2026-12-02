"""Fail-closed runtime contract for Goal04C Cost architecture R1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from safe_rl_cost_critic import R1_COST_VALUE_ARCHITECTURE


GOAL04C_PROTOCOL_ID = "case69_safe_rl_goal04c_cost_model_r1_v1"
GOAL04C_STATUS = "DEVELOPMENT_ONLY_NOT_FORMAL_SCIENCE"


def protocol_path() -> Path:
    return Path(__file__).resolve().parents[1] / "protocols" / "safe_rl_goal04c_r1_protocol.json"


def protocol_sha256() -> str:
    return hashlib.sha256(protocol_path().read_bytes()).hexdigest()


def load_protocol() -> dict[str, object]:
    payload = json.loads(protocol_path().read_text(encoding="utf-8"))
    if payload.get("protocol_id") != GOAL04C_PROTOCOL_ID:
        raise ValueError("Goal04C protocol identity mismatch")
    if payload.get("status") != GOAL04C_STATUS:
        raise ValueError("Goal04C must remain development-only")
    forbidden = (
        "reward_path_change_allowed", "safety_cost_change_allowed",
        "bus_gcn_change_allowed", "actor_change_allowed",
        "federation_change_allowed", "lagrangian_change_allowed",
        "softplus_allowed", "formal_seeds_selected",
        "formal_training_started", "e100_allowed", "confirmation_allowed",
        "paper_claim_allowed",
    )
    if any(payload.get(key) is not False for key in forbidden):
        raise ValueError("Goal04C protocol crossed a frozen boundary")
    if payload.get("formal_d_value") is not None:
        raise ValueError("Goal04C selected a formal budget")
    if payload.get("r1_architecture") != R1_COST_VALUE_ARCHITECTURE:
        raise ValueError("Goal04C R1 architecture identity mismatch")
    return payload


def validate_runtime_config(
    *, protocol_id: str, protocol_hash: str, output_root: str,
    cost_value_architecture: str, case_name: str, topology_mode: str,
    device: str | torch.device, safe_rl_stage: str, seed: int,
    calibration_seed: int, epochs: int, steps_per_epoch: int,
    batch_size: int, hidden_dim: int, action_protocol: str,
    safety_mode: str, actor_lr: float, critic_lr: float,
    gamma: float, tau: float, development_constraint_budget: float | None,
) -> dict[str, object]:
    values = (protocol_id, protocol_hash, output_root)
    requested = any(str(value).strip() for value in values)
    if not requested:
        return {"enabled": False}
    if not all(str(value).strip() for value in values):
        raise ValueError("Goal04C runtime identity is incomplete")
    protocol = load_protocol()
    if str(protocol_id).strip() != GOAL04C_PROTOCOL_ID:
        raise ValueError("Goal04C protocol ID mismatch")
    if str(protocol_hash).strip().lower() != protocol_sha256():
        raise ValueError("Goal04C protocol hash mismatch")
    if str(cost_value_architecture) != R1_COST_VALUE_ARCHITECTURE:
        raise ValueError("Goal04C may run only R1 residual-free Cost architecture")
    stage = str(safe_rl_stage)
    if stage == "cost_critic_only":
        expected_root = Path(str(protocol["r1_run_root"]))
        expected_epochs = int(protocol["epochs"])
        expected_calibration_seed = int(protocol["calibration_seed"])
        diagnostic_enabled = True
    elif stage == "lagrangian_constrained":
        expected_root = Path(str(protocol["lagrangian_smoke_root"]))
        expected_epochs = int(protocol["lagrangian_smoke"]["epochs"])
        expected_calibration_seed = -1
        diagnostic_enabled = False
        expected_budget = float(
            protocol["lagrangian_smoke"]["development_constraint_budget"]
        )
        if development_constraint_budget is None or not np.isclose(
            float(development_constraint_budget), expected_budget,
            rtol=0.0, atol=1e-15,
        ):
            raise ValueError("Goal04C smoke development budget mismatch")
        decision_path = Path(str(protocol["r1_run_root"])) / "R1_GATE_DECISION.json"
        if not decision_path.is_file():
            raise ValueError("Goal04C smoke requires a successful R1 gate decision")
        decision = json.loads(decision_path.read_text(encoding="ascii"))
        if decision.get("status") != "SAFE_RL_GOAL_04C_COST_MODEL_R1_RECOVERED":
            raise ValueError("Goal04C smoke is forbidden because R1 did not recover")
    else:
        raise ValueError("Goal04C runtime stage is unsupported")
    expected = {
        "case": (str(case_name), str(protocol["case"])),
        "topology": (str(topology_mode), str(protocol["topology_mode"])),
        "device": (str(device), str(protocol["device"])),
        "seed": (int(seed), int(protocol["training_seed"])),
        "calibration_seed": (int(calibration_seed), expected_calibration_seed),
        "epochs": (int(epochs), expected_epochs),
        "steps_per_epoch": (int(steps_per_epoch), int(protocol["steps_per_epoch"])),
        "batch_size": (int(batch_size), int(protocol["batch_size"])),
        "hidden_dim": (int(hidden_dim), int(protocol["hidden_dim"])),
        "action_protocol": (str(action_protocol), "reactive_only_vvc"),
        "safety_mode": (str(safety_mode), "metrics"),
    }
    for label, (observed, locked) in expected.items():
        if observed != locked:
            raise ValueError(f"Goal04C {label} mismatch: {observed!r} != {locked!r}")
    locked_floats = {
        "actor_lr": (actor_lr, protocol["actor_lr"]),
        "critic_lr": (critic_lr, protocol["critic_lr"]),
        "gamma": (gamma, protocol["gamma"]),
        "tau": (tau, protocol["tau"]),
    }
    for label, (observed, locked) in locked_floats.items():
        if not np.isclose(float(observed), float(locked), rtol=0.0, atol=1e-12):
            raise ValueError(f"Goal04C {label} mismatch: {observed!r} != {locked!r}")
    selected_root = Path(output_root).resolve(strict=False)
    if selected_root != expected_root.resolve(strict=False):
        raise ValueError("Goal04C output root identity mismatch")
    return {
        "enabled": True,
        "diagnostic_enabled": diagnostic_enabled,
        "protocol_id": GOAL04C_PROTOCOL_ID,
        "protocol_hash": protocol_sha256(),
        "output_root": str(selected_root),
        "calibration_seed": expected_calibration_seed,
        "checkpoint_epochs": [int(value) for value in protocol["checkpoint_epochs"]],
        "calibration_episodes": int(protocol["calibration_episodes"]),
        "alignment_sample_count": 32,
        "cost_value_architecture": R1_COST_VALUE_ARCHITECTURE,
        "status": GOAL04C_STATUS,
    }
