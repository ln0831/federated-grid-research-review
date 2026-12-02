"""Development-only engineering telemetry and calibration for Safe RL Goal 04A."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn


GOAL04A_PROTOCOL_ID = "case69_safe_rl_goal04a_engineering_validation_v1"
GOAL04A_STATUS = "ENGINEERING_ONLY_NOT_FORMAL_SCIENCE"
GOAL04A_DEVELOPMENT_SEED = 110
GOAL04A_RUN_ROOT = Path(
    r"E:\Codex\case69_safe_rl_v1_runs_20260821\e2_goal04a"
)
GOAL04A_METHOD_ID = (
    "personalized_dynamic_topomatch_t200_f070_actor_gate"
)
GOAL04A_CHECKPOINT_MODES = {
    "fresh",
    "constrained_resume",
    "cost_to_constrained_transition",
}


def goal04a_protocol_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "protocols"
        / "safe_rl_goal04a_engineering_protocol.json"
    )


def goal04a_protocol_sha256() -> str:
    return hashlib.sha256(goal04a_protocol_path().read_bytes()).hexdigest()


def load_goal04a_protocol() -> dict[str, object]:
    payload = json.loads(goal04a_protocol_path().read_text(encoding="utf-8"))
    if payload.get("protocol_id") != GOAL04A_PROTOCOL_ID:
        raise ValueError("Goal04A protocol identity mismatch")
    if payload.get("status") != GOAL04A_STATUS:
        raise ValueError("Goal04A protocol must remain engineering-only")
    if payload.get("formal_d_value") is not None:
        raise ValueError("Goal04A protocol selected a formal safety budget")
    if payload.get("formal_seeds_selected") is not False:
        raise ValueError("Goal04A protocol selected formal seeds")
    if payload.get("formal_training_started") is not False:
        raise ValueError("Goal04A protocol claims formal training")
    if payload.get("e100_allowed") is not False:
        raise ValueError("Goal04A protocol must forbid E100")
    return payload


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(_resolved(path).read_bytes()).hexdigest()


def write_json_with_sha(path: str | Path, payload: dict[str, object]) -> str:
    """Write a new canonical JSON artifact and its SHA sidecar without overwrite."""

    target = _resolved(path)
    sidecar = target.with_suffix(target.suffix + ".sha256")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or sidecar.exists():
        raise FileExistsError(f"Goal04A artifact already exists: {target}")
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode("ascii")
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        temporary.write_bytes(encoded)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    digest = hashlib.sha256(encoded).hexdigest()
    sidecar.write_text(f"{digest}  {target.name}\n", encoding="ascii", newline="\n")
    return digest


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def validate_goal04a_runtime_config(
    *,
    protocol_id: str,
    protocol_hash: str,
    trace_path: str,
    calibration_path: str,
    checkpoint_mode: str,
    checkpoint_path: str,
    case_name: str,
    topology_mode: str,
    action_protocol: str,
    safety_mode: str,
    device: str | torch.device,
    seed: int,
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    hidden_dim: int,
    dynamic_actor_method: str,
    dynamic_actor_e2_real_backprop: bool,
    dynamic_actor_smoke_override: bool,
    safe_rl_stage: str,
    development_constraint_budget: float | None,
) -> dict[str, object]:
    """Validate the strictly bounded Goal04A runtime identity."""

    values = {
        "protocol_id": str(protocol_id).strip(),
        "protocol_hash": str(protocol_hash).strip(),
        "trace_path": str(trace_path).strip(),
        "calibration_path": str(calibration_path).strip(),
        "checkpoint_mode": str(checkpoint_mode).strip(),
        "checkpoint_path": str(checkpoint_path).strip(),
    }
    requested = any(
        values[key]
        for key in (
            "protocol_id",
            "protocol_hash",
            "trace_path",
            "calibration_path",
            "checkpoint_path",
        )
    ) or values["checkpoint_mode"] not in {"", "fresh"}
    if not requested:
        return {
            "enabled": False,
            "checkpoint_mode": "fresh",
            "checkpoint_path": "",
        }
    if not all(
        values[key]
        for key in ("protocol_id", "protocol_hash", "trace_path", "calibration_path")
    ):
        raise ValueError("Goal04A engineering runtime identity is incomplete")
    if values["protocol_id"] != GOAL04A_PROTOCOL_ID:
        raise ValueError("Goal04A engineering protocol ID mismatch")
    if values["protocol_hash"].lower() != goal04a_protocol_sha256():
        raise ValueError("Goal04A engineering protocol hash mismatch")
    protocol = load_goal04a_protocol()
    mode = values["checkpoint_mode"] or "fresh"
    if mode not in GOAL04A_CHECKPOINT_MODES:
        raise ValueError("unsupported Goal04A checkpoint mode")
    if mode == "fresh" and values["checkpoint_path"]:
        raise ValueError("fresh Goal04A mode forbids a checkpoint path")
    if mode != "fresh" and not values["checkpoint_path"]:
        raise ValueError("Goal04A checkpoint mode requires a checkpoint path")
    if str(case_name) != "69" or str(topology_mode).lower() != "static":
        raise ValueError("Goal04A is restricted to static case69")
    if str(action_protocol).lower() != "reactive_only_vvc":
        raise ValueError("Goal04A requires reactive_only_vvc")
    if str(safety_mode).lower() != "metrics":
        raise ValueError("Goal04A requires safety_mode=metrics")
    if str(device).lower() != "cpu":
        raise ValueError("Goal04A is restricted to CPU")
    if int(seed) != GOAL04A_DEVELOPMENT_SEED:
        raise ValueError("Goal04A requires the frozen development-only seed110")
    schedule = protocol["schedule"]
    if int(epochs) not in {
        int(schedule["bootstrap_epochs"]),
        int(schedule["continuation_epochs"]),
    }:
        raise ValueError("Goal04A epochs must match a frozen short schedule")
    locked = {
        "steps_per_epoch": (steps_per_epoch, schedule["steps_per_epoch"]),
        "batch_size": (batch_size, schedule["batch_size"]),
        "hidden_dim": (hidden_dim, schedule["hidden_dim"]),
    }
    for label, (observed, expected) in locked.items():
        if int(observed) != int(expected):
            raise ValueError(f"Goal04A {label} mismatch")
    if str(dynamic_actor_method) != GOAL04A_METHOD_ID:
        raise ValueError("Goal04A requires the frozen Actor-only federation method")
    if not bool(dynamic_actor_e2_real_backprop):
        raise ValueError("Goal04A requires real E2 backpropagation")
    if not bool(dynamic_actor_smoke_override):
        raise ValueError("Goal04A requires the recorded E2 smoke override")

    stage = str(safe_rl_stage).strip()
    if mode != "fresh" and stage != "lagrangian_constrained":
        raise ValueError("Goal04A checkpoint continuation requires constrained stage")
    if stage == "lagrangian_constrained":
        if development_constraint_budget is None:
            raise ValueError("Goal04A constrained stage requires development budget")
    elif development_constraint_budget is not None:
        raise ValueError("Goal04A non-constrained stage forbids development budget")

    run_root = _resolved(GOAL04A_RUN_ROOT)
    trace = _resolved(values["trace_path"])
    calibration = _resolved(values["calibration_path"])
    if not _within(trace, run_root) or not _within(calibration, run_root):
        raise ValueError("Goal04A artifacts must stay under the isolated run root")
    checkpoint = ""
    if values["checkpoint_path"]:
        selected = _resolved(values["checkpoint_path"])
        if not _within(selected, run_root):
            raise ValueError("Goal04A checkpoint must stay under the isolated run root")
        checkpoint = str(selected)
    return {
        "enabled": True,
        "status": GOAL04A_STATUS,
        "protocol_id": GOAL04A_PROTOCOL_ID,
        "protocol_hash": goal04a_protocol_sha256(),
        "trace_path": str(trace),
        "calibration_path": str(calibration),
        "checkpoint_mode": mode,
        "checkpoint_path": checkpoint,
        "formal_d_selected": False,
        "formal_seeds_selected": False,
        "formal_training_started": False,
    }


class EngineeringTraceWriter:
    def __init__(self, path: str | Path):
        self.path = _resolved(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(f"Goal04A trace already exists: {self.path}")

    def append(self, payload: dict[str, object]) -> None:
        row = {
            "engineering_status": GOAL04A_STATUS,
            "formal_science": False,
            **payload,
        }
        encoded = json.dumps(
            row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        with self.path.open("a", encoding="ascii", newline="\n") as handle:
            handle.write(encoded + "\n")
            handle.flush()


def realized_safety_cost_from_info(info: dict[str, object]) -> tuple[float, str]:
    if "safety_cost" in info:
        value = float(info["safety_cost"])
        source = str(info.get("safety_cost_source", "safe_rl_environment"))
    elif bool(info.get("power_flow_failed", False)):
        value = 1.0
        source = "pf_failure_sentinel_reconstructed"
    else:
        bus_count = int(info.get("bus_count", 0))
        if bus_count <= 0:
            raise ValueError("Goal04A safety-cost reconstruction needs bus_count")
        value = float(info.get("v_viol_lin_total", float("nan"))) / bus_count
        source = "voltage_violation_mean_reconstructed"
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Goal04A realized safety cost is invalid")
    return value, source


def action_statistics(
    actions: Sequence[np.ndarray],
    *,
    saturation_threshold: float = 0.98,
    near_zero_threshold: float = 0.05,
) -> dict[str, float | int | bool]:
    arrays = [np.asarray(action, dtype=np.float64).reshape(-1) for action in actions]
    values = np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)
    if values.size == 0:
        raise ValueError("Goal04A action vector must not be empty")
    finite = bool(np.isfinite(values).all())
    if not finite:
        raise ValueError("Goal04A action vector contains NaN/Inf")
    return {
        "action_count": int(values.size),
        "action_finite": finite,
        "action_min": float(np.min(values)),
        "action_max": float(np.max(values)),
        "action_mean": float(np.mean(values)),
        "action_variance": float(np.var(values)),
        "action_abs_mean": float(np.mean(np.abs(values))),
        "action_l1": float(np.sum(np.abs(values))),
        "engineering_control_cost": float(np.mean(np.square(values))),
        "action_saturation_ratio": float(
            np.mean(np.abs(values) >= float(saturation_threshold))
        ),
        "action_near_zero_ratio": float(
            np.mean(np.abs(values) <= float(near_zero_threshold))
        ),
        "action_within_bounds": bool(np.max(np.abs(values)) <= 1.0 + 1e-6),
    }


def tensor_statistics(value: torch.Tensor | np.ndarray) -> dict[str, float | bool]:
    array = (
        value.detach().cpu().numpy()
        if torch.is_tensor(value)
        else np.asarray(value)
    )
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    finite = bool(array.size > 0 and np.isfinite(array).all())
    if not finite:
        return {
            "finite": False,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "finite": True,
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def modules_parameters_finite(modules: Iterable[nn.Module]) -> bool:
    return all(
        bool(torch.isfinite(parameter.detach()).all())
        for module in modules
        for parameter in module.parameters()
    )


def modules_gradient_norm(modules: Iterable[nn.Module]) -> float:
    squared = 0.0
    for module in modules:
        for parameter in module.parameters():
            if parameter.grad is None:
                continue
            gradient = parameter.grad.detach()
            if not torch.isfinite(gradient).all():
                return float("nan")
            squared += float(torch.sum(gradient * gradient).cpu().item())
    return float(math.sqrt(squared))


def build_engineering_training_state(
    *,
    actors: Sequence[nn.Module],
    critics: Sequence[nn.Module],
    target_critics: Sequence[nn.Module],
    mixer: nn.Module,
    target_mixer: nn.Module,
    bus_encoders: nn.Module | Sequence[nn.Module] | None,
    target_bus_encoders: nn.Module | Sequence[nn.Module] | None,
    actor_optimizers: Sequence[torch.optim.Optimizer],
    critic_optimizers: Sequence[torch.optim.Optimizer],
    mixer_optimizer: torch.optim.Optimizer,
    bus_encoder_optimizers: Sequence[torch.optim.Optimizer],
    total_steps: int,
    actor_update_count: int,
    completed_epochs: int,
) -> dict[str, object]:
    def module_state(value):
        if value is None:
            return None
        if isinstance(value, nn.Module):
            return copy.deepcopy(value.state_dict())
        return [copy.deepcopy(item.state_dict()) for item in value]

    return {
        "schema_version": 1,
        "actors": [copy.deepcopy(item.state_dict()) for item in actors],
        "critics": [copy.deepcopy(item.state_dict()) for item in critics],
        "target_critics": [copy.deepcopy(item.state_dict()) for item in target_critics],
        "mixer": copy.deepcopy(mixer.state_dict()),
        "target_mixer": copy.deepcopy(target_mixer.state_dict()),
        "bus_encoders": module_state(bus_encoders),
        "target_bus_encoders": module_state(target_bus_encoders),
        "actor_optimizers": [copy.deepcopy(item.state_dict()) for item in actor_optimizers],
        "critic_optimizers": [copy.deepcopy(item.state_dict()) for item in critic_optimizers],
        "mixer_optimizer": copy.deepcopy(mixer_optimizer.state_dict()),
        "bus_encoder_optimizers": [
            copy.deepcopy(item.state_dict()) for item in bus_encoder_optimizers
        ],
        "total_steps": int(total_steps),
        "actor_update_count": int(actor_update_count),
        "completed_epochs": int(completed_epochs),
    }


def load_engineering_training_state(
    state: dict[str, object],
    *,
    actors: Sequence[nn.Module],
    critics: Sequence[nn.Module],
    target_critics: Sequence[nn.Module],
    mixer: nn.Module,
    target_mixer: nn.Module,
    bus_encoders: nn.Module | Sequence[nn.Module] | None,
    target_bus_encoders: nn.Module | Sequence[nn.Module] | None,
    actor_optimizers: Sequence[torch.optim.Optimizer],
    critic_optimizers: Sequence[torch.optim.Optimizer],
    mixer_optimizer: torch.optim.Optimizer,
    bus_encoder_optimizers: Sequence[torch.optim.Optimizer],
) -> dict[str, int]:
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError("Goal04A engineering training state is missing or invalid")

    def load_group(key, objects):
        values = state.get(key)
        if not isinstance(values, list) or len(values) != len(objects):
            raise ValueError(f"Goal04A checkpoint {key} count mismatch")
        for obj, value in zip(objects, values):
            obj.load_state_dict(value)

    def load_modules(key, value):
        saved = state.get(key)
        if value is None:
            if saved is not None:
                raise ValueError(f"Goal04A checkpoint unexpected {key}")
        elif isinstance(value, nn.Module):
            if not isinstance(saved, dict):
                raise ValueError(f"Goal04A checkpoint invalid {key}")
            value.load_state_dict(saved)
        else:
            load_group(key, value)

    load_group("actors", actors)
    load_group("critics", critics)
    load_group("target_critics", target_critics)
    mixer.load_state_dict(state["mixer"])
    target_mixer.load_state_dict(state["target_mixer"])
    load_modules("bus_encoders", bus_encoders)
    load_modules("target_bus_encoders", target_bus_encoders)
    load_group("actor_optimizers", actor_optimizers)
    load_group("critic_optimizers", critic_optimizers)
    mixer_optimizer.load_state_dict(state["mixer_optimizer"])
    load_group("bus_encoder_optimizers", bus_encoder_optimizers)
    counters = {
        key: int(state[key])
        for key in ("total_steps", "actor_update_count", "completed_epochs")
    }
    if any(value < 0 for value in counters.values()):
        raise ValueError("Goal04A checkpoint counters must be nonnegative")
    return counters


def discounted_safety_returns(
    safety_costs: Sequence[float],
    dones: Sequence[bool | float],
    *,
    gamma: float,
) -> np.ndarray:
    costs = np.asarray(safety_costs, dtype=np.float64).reshape(-1)
    terminals = np.asarray(dones, dtype=bool).reshape(-1)
    if costs.size == 0 or costs.size != terminals.size:
        raise ValueError("Goal04A cost/done trajectory is empty or misaligned")
    if not np.isfinite(costs).all() or np.any(costs < 0.0):
        raise ValueError("Goal04A trajectory contains invalid safety cost")
    discount = float(gamma)
    if not math.isfinite(discount) or not 0.0 <= discount <= 1.0:
        raise ValueError("Goal04A discount gamma is invalid")
    result = np.zeros_like(costs)
    running = 0.0
    for index in range(costs.size - 1, -1, -1):
        if terminals[index]:
            running = 0.0
        running = float(costs[index]) + discount * running
        result[index] = running
    return result


def calibration_payload(
    *,
    predicted: Sequence[float] | np.ndarray | None,
    safety_costs: Sequence[float],
    dones: Sequence[bool | float],
    gamma: float,
    cell_id: str,
) -> dict[str, object]:
    realized = discounted_safety_returns(safety_costs, dones, gamma=gamma)
    prediction = None
    if predicted is not None:
        prediction = np.asarray(predicted, dtype=np.float64).reshape(-1)
        if prediction.size != realized.size:
            raise ValueError("Goal04A prediction/return count mismatch")
        if not np.isfinite(prediction).all():
            raise ValueError("Goal04A Cost-Q prediction contains NaN/Inf")
    rows = []
    for index, value in enumerate(realized):
        row: dict[str, object] = {
            "transition_index": int(index),
            "realized_safety_cost": float(safety_costs[index]),
            "realized_discounted_cost_return": float(value),
            "done": bool(dones[index]),
        }
        if prediction is not None:
            signed = float(prediction[index] - value)
            row.update(
                {
                    "predicted_joint_cost_return": float(prediction[index]),
                    "signed_prediction_error": signed,
                    "absolute_prediction_error": abs(signed),
                }
            )
        rows.append(row)
    realized_stats = {
        **tensor_statistics(realized),
        "median": float(np.median(realized)),
        "q50": float(np.quantile(realized, 0.50)),
        "q75": float(np.quantile(realized, 0.75)),
        "q90": float(np.quantile(realized, 0.90)),
        "q95": float(np.quantile(realized, 0.95)),
    }
    summary: dict[str, object] = {
        "sample_count": int(realized.size),
        "realized": realized_stats,
        "pf_sentinel_count": int(
            np.sum(np.isclose(np.asarray(safety_costs, dtype=float), 1.0))
        ),
    }
    if prediction is not None:
        errors = prediction - realized
        pred_std = float(np.std(prediction))
        realized_std = float(np.std(realized))
        correlation = (
            float(np.corrcoef(prediction, realized)[0, 1])
            if pred_std > 0.0 and realized_std > 0.0
            else None
        )
        severe_threshold = float(np.quantile(realized, 0.90))
        severe = realized >= severe_threshold
        nonsevere = ~severe
        severe_mean = float(np.mean(prediction[severe])) if np.any(severe) else None
        nonsevere_mean = (
            float(np.mean(prediction[nonsevere])) if np.any(nonsevere) else None
        )
        summary.update(
            {
                "predicted": tensor_statistics(prediction),
                "mae": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(np.square(errors)))),
                "correlation": correlation,
                "severe_threshold_q90": severe_threshold,
                "severe_sample_count": int(np.sum(severe)),
                "severe_predicted_mean": severe_mean,
                "nonsevere_predicted_mean": nonsevere_mean,
                "severe_prediction_margin": (
                    None
                    if severe_mean is None or nonsevere_mean is None
                    else float(severe_mean - nonsevere_mean)
                ),
                "abs_mean_scale_ratio": float(
                    np.mean(np.abs(prediction))
                    / max(float(np.mean(np.abs(realized))), 1e-12)
                ),
            }
        )
    return {
        "schema_version": 1,
        "goal": "SAFE_RL_GOAL_04A_ENGINEERING_VALIDATION",
        "status": GOAL04A_STATUS,
        "cell_id": str(cell_id),
        "gamma": float(gamma),
        "formal_d_value": None,
        "summary": summary,
        "rows": rows,
    }


@contextmanager
def evaluating_modules(modules: Iterable[nn.Module]):
    selected = list(modules)
    original = [module.training for module in selected]
    try:
        for module in selected:
            module.eval()
        yield
    finally:
        for module, training in zip(selected, original):
            module.train(training)
