"""Fail-closed Goal04E factorial runtime contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from safe_rl_cost_critic import R1_COST_VALUE_ARCHITECTURE
from safe_rl_finite_horizon import CostValueSpec


GOAL04E_PROTOCOL_ID = "case69_safe_rl_goal04e_cost_value_factorial_v1"
GOAL04E_STATUS = "DEVELOPMENT_ONLY_NOT_FORMAL_SCIENCE"


def protocol_path() -> Path:
    return Path(__file__).resolve().parents[1] / "protocols" / "safe_rl_goal04e_protocol.json"


def protocol_sha256() -> str:
    return hashlib.sha256(protocol_path().read_bytes()).hexdigest()


def load_protocol() -> dict[str, object]:
    payload = json.loads(protocol_path().read_text(encoding="utf-8"))
    if payload.get("protocol_id") != GOAL04E_PROTOCOL_ID:
        raise ValueError("Goal04E protocol identity mismatch")
    if payload.get("status") != GOAL04E_STATUS:
        raise ValueError("Goal04E must remain development-only")
    forbidden = (
        "reward_path_change_allowed", "safety_cost_change_allowed",
        "bus_gcn_change_allowed", "actor_change_allowed",
        "cost_mixer_change_allowed", "federation_change_allowed",
        "softplus_allowed", "formal_seeds_selected",
        "formal_training_started", "e100_allowed", "confirmation_allowed",
        "paper_claim_allowed",
    )
    if any(payload.get(key) is not False for key in forbidden):
        raise ValueError("Goal04E protocol crossed a frozen boundary")
    if payload.get("formal_d_value") is not None:
        raise ValueError("Goal04E selected a formal safety budget")
    return payload


def validate_runtime_config(
    *, protocol_id: str, protocol_hash: str, output_root: str, cell_id: str,
    cost_value_architecture: str, case_name: str, topology_mode: str,
    device, safe_rl_stage: str, seed: int, calibration_seed: int,
    epochs: int, steps_per_epoch: int, profile_horizon: int,
    batch_size: int, hidden_dim: int, action_protocol: str,
    safety_mode: str, actor_lr: float, critic_lr: float,
    gamma: float, tau: float,
    development_constraint_budget: float | None,
) -> dict[str, object]:
    identity = (protocol_id, protocol_hash, output_root, cell_id)
    requested = any(str(value).strip() for value in identity)
    if not requested:
        return {"enabled": False}
    if not all(str(value).strip() for value in identity):
        raise ValueError("Goal04E runtime identity is incomplete")
    protocol = load_protocol()
    if str(protocol_id) != GOAL04E_PROTOCOL_ID:
        raise ValueError("Goal04E protocol ID mismatch")
    if str(protocol_hash).lower() != protocol_sha256():
        raise ValueError("Goal04E protocol hash mismatch")
    cell_name = str(cell_id).upper()
    cells = protocol["cells"]
    smoke = cell_name == "SMOKE"
    if not smoke and cell_name not in cells:
        raise ValueError("Goal04E cell identity is unsupported")
    if str(cost_value_architecture) != R1_COST_VALUE_ARCHITECTURE:
        raise ValueError("Goal04E holds the residual-free Cost architecture fixed")
    if smoke:
        decision_path = Path(str(protocol["run_root"])) / "SELECTED_DEVELOPMENT_COST_MODEL.json"
        if not decision_path.is_file():
            raise ValueError("Goal04E smoke requires a frozen selected candidate")
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        selected = str(decision.get("selected_cell", ""))
        if not decision.get("recovery_gate_passed") or selected not in cells:
            raise ValueError("Goal04E smoke candidate did not pass recovery")
        spec = CostValueSpec(**cells[selected]).validated()
        expected_stage = "lagrangian_constrained"
        expected_epochs = int(protocol["lagrangian_smoke"]["epochs"])
        expected_calibration_seed = -1
        expected_root = Path(str(protocol["run_root"])) / "lagrangian_smoke"
        expected_budget = float(
            protocol["lagrangian_smoke"]["development_constraint_budget"]
        )
        if development_constraint_budget is None or not np.isclose(
            float(development_constraint_budget), expected_budget,
            rtol=0.0, atol=1e-15,
        ):
            raise ValueError("Goal04E smoke development budget mismatch")
        source_checkpoint = (
            Path(str(protocol["run_root"])) / selected.lower()
            / "checkpoints" / "cost_model_epoch_008.pth"
        )
        if not source_checkpoint.is_file():
            raise ValueError("Goal04E smoke source checkpoint is missing")
    else:
        spec = CostValueSpec(**cells[cell_name]).validated()
        expected_stage = str(protocol["safe_rl_stage"])
        expected_epochs = int(protocol["epochs"])
        expected_calibration_seed = int(protocol["calibration_seed"])
        expected_root = Path(str(protocol["run_root"])) / cell_name.lower()
        source_checkpoint = None
        if development_constraint_budget is not None:
            raise ValueError("Goal04E factorial cells must not supply a budget")
    expected = {
        "case": (str(case_name), str(protocol["case"])),
        "topology": (str(topology_mode), str(protocol["topology_mode"])),
        "device": (str(device), str(protocol["device"])),
        "stage": (str(safe_rl_stage), expected_stage),
        "seed": (int(seed), int(protocol["training_seed"])),
        "calibration_seed": (int(calibration_seed), expected_calibration_seed),
        "epochs": (int(epochs), expected_epochs),
        "steps": (int(steps_per_epoch), int(protocol["steps_per_epoch"])),
        "profile_horizon": (int(profile_horizon), int(protocol["episode_length"])),
        "batch_size": (int(batch_size), int(protocol["batch_size"])),
        "hidden_dim": (int(hidden_dim), int(protocol["hidden_dim"])),
        "action_protocol": (str(action_protocol), "reactive_only_vvc"),
        "safety_mode": (str(safety_mode), "metrics"),
    }
    for label, (observed, locked) in expected.items():
        if observed != locked:
            raise ValueError(f"Goal04E {label} mismatch: {observed!r} != {locked!r}")
    for label, observed in {
        "actor_lr": actor_lr, "critic_lr": critic_lr,
        "gamma": gamma, "tau": tau,
    }.items():
        if not np.isclose(float(observed), float(protocol[label]), rtol=0.0, atol=1e-12):
            raise ValueError(f"Goal04E {label} mismatch")
    selected_root = Path(output_root).resolve(strict=False)
    if selected_root != expected_root.resolve(strict=False):
        raise ValueError("Goal04E output root identity mismatch")
    return {
        "enabled": True,
        "diagnostic_enabled": not smoke,
        "lagrangian_smoke": smoke,
        "protocol_id": GOAL04E_PROTOCOL_ID,
        "protocol_hash": protocol_sha256(),
        "output_root": str(selected_root),
        "cell_id": cell_name,
        "calibration_seed": expected_calibration_seed,
        "checkpoint_epochs": [int(value) for value in protocol["checkpoint_epochs"]],
        "calibration_episodes": int(protocol["calibration_episodes"]),
        "alignment_sample_count": 32,
        "cost_value_architecture": R1_COST_VALUE_ARCHITECTURE,
        "time_context_enabled": spec.time_context_enabled,
        "time_context_definition": spec.time_context_definition,
        "cost_target_type": spec.cost_target_type,
        "n_step_horizon": spec.n_step_horizon,
        "cost_value_identity": spec.identity,
        "episode_length": int(protocol["episode_length"]),
        "cost_data_control_horizon": int(protocol["cost_data_control_horizon"]),
        "status": GOAL04E_STATUS,
        "source_checkpoint": (
            "" if source_checkpoint is None else str(source_checkpoint)
        ),
    }
