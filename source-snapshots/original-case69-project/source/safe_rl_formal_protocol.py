"""Fail-closed runtime contract for the frozen Safe RL V1 formal protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from runtime_guard import revision_source_identity
from safe_rl_cost_critic import (
    R0_COST_VALUE_ARCHITECTURE,
    R1_COST_VALUE_ARCHITECTURE,
)
from safe_rl_finite_horizon import N_STEP_TD
from safe_rl_stage_contract import (
    SAFE_RL_STAGE_BASELINE,
    SAFE_RL_STAGE_COST_CRITIC_ONLY as COST_CRITIC_ONLY_STAGE,
    SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED as LAGRANGIAN_CONSTRAINED_STAGE,
    canonical_safe_rl_stage,
    safe_rl_stage_for_cell,
)


FORMAL_PROTOCOL_ID = "case69_safe_rl_v1_formal_goal06r1"
FORMAL_PROTOCOL_STATUS = "FROZEN_FORMAL_R1_NO_RESULTS"
FORMAL_REVISION_ID = "SAFE_RL_FORMAL_R1"
FORMAL_ARCHITECTURE = "SAFE_RL_V1_FORMAL_CANDIDATE"
FORMAL_COST_VALUE_IDENTITY = "TIME_BLIND_NSTEP_3"
FORMAL_CONSTRAINT_STATUS = "FORMAL_D_FROZEN"


def protocol_path() -> Path:
    return Path(
        r"E:\Codex\case69_safe_rl_v1_planning_20260821\FORMAL_SAFE_RL_PROTOCOL_GOAL06R1.json"
    )


def protocol_sha256(path: Path | None = None) -> str:
    selected = protocol_path() if path is None else Path(path)
    return hashlib.sha256(selected.read_bytes()).hexdigest()


def load_protocol(path: Path | None = None) -> dict[str, object]:
    selected = protocol_path() if path is None else Path(path)
    payload = json.loads(selected.read_text(encoding="utf-8"))
    validate_frozen_protocol(payload)
    return payload


def validate_frozen_protocol(payload: dict[str, object]) -> None:
    if payload.get("protocol_id") != FORMAL_PROTOCOL_ID:
        raise ValueError("formal protocol ID mismatch")
    if payload.get("status") != FORMAL_PROTOCOL_STATUS:
        raise ValueError("formal protocol is not frozen before results")
    if payload.get("formal_revision_id") != FORMAL_REVISION_ID:
        raise ValueError("formal recovery revision identity mismatch")
    if payload.get("architecture", {}).get("identity") != FORMAL_ARCHITECTURE:
        raise ValueError("formal architecture identity mismatch")
    cost = payload.get("cost_model", {})
    if (
        cost.get("observation") != "TIME_BLIND"
        or cost.get("target") != N_STEP_TD
        or int(cost.get("n_step_horizon", -1)) != 3
        or cost.get("identity") != FORMAL_COST_VALUE_IDENTITY
    ):
        raise ValueError("formal Cost Value identity mismatch")
    budget = payload.get("formal_safety_budget", {})
    if budget.get("selected") is not True:
        raise ValueError("formal safety budget is not selected")
    if not np.isclose(
        float(budget.get("value", float("nan"))),
        0.02779357001071013,
        rtol=0.0,
        atol=1e-15,
    ):
        raise ValueError("formal safety budget mismatch")
    seeds = payload.get("seeds", {}).get("values", [])
    if len(seeds) != 8 or len(set(int(value) for value in seeds)) != 8:
        raise ValueError("formal paired seed manifest mismatch")
    evaluation = payload.get("seeds", {}).get("evaluation_values", {})
    if set(evaluation) != {str(int(value)) for value in seeds} or len(
        {int(value) for value in evaluation.values()}
    ) != 8:
        raise ValueError("formal evaluation seed manifest mismatch")
    if set(payload.get("cells", {})) != {"A", "B", "C"}:
        raise ValueError("formal method matrix mismatch")
    for cell, definition in payload["cells"].items():
        observed_stage = canonical_safe_rl_stage(definition.get("safe_rl_stage"))
        if observed_stage != safe_rl_stage_for_cell(cell):
            raise ValueError(f"formal safe_rl_stage mismatch for cell {cell}")
    if payload.get("formal_training_started") is not False:
        raise ValueError("formal protocol already records training")
    if payload.get("formal_results_observed") is not False:
        raise ValueError("formal protocol records result peeking")


def _authorization(
    path: Path,
    *,
    expected_protocol_hash: str,
    expected_source_hash: str,
) -> dict[str, object]:
    if not path.is_file():
        raise ValueError("formal execution authorization is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "FORMAL_EXECUTION_AUTHORIZED":
        raise ValueError("formal execution is not authorized")
    if payload.get("protocol_sha256") != expected_protocol_hash:
        raise ValueError("formal authorization protocol SHA mismatch")
    if payload.get("source_sha256") != expected_source_hash:
        raise ValueError("formal authorization source SHA mismatch")
    if payload.get("configuration_change_allowed") is not False:
        raise ValueError("formal authorization permits configuration changes")
    return payload


def _expected_run_root(protocol: dict[str, object], cell: str, seed: int) -> Path:
    cell_directory = str(protocol["cells"][cell]["directory"])
    return Path(str(protocol["run_root"])) / cell_directory / f"seed_{seed}"


def validate_request(
    *,
    protocol: dict[str, object],
    expected_protocol_hash: str,
    observed_protocol_hash: str,
    observed_source_hash: str,
    cell_id: str,
    seed: int,
    evaluation_seed: int,
    output_root: str,
    formal_d: float,
    n_step_horizon: int,
    cost_value_architecture: str,
    case_name: str,
    topology_mode: str,
    device: str,
    epochs: int,
    steps_per_epoch: int,
    profile_horizon: int,
    batch_size: int,
    hidden_dim: int,
    fed_round_every: int,
    val_episodes: int,
    action_protocol: str,
    safety_mode: str,
    actor_lr: float,
    critic_lr: float,
    gamma: float,
    tau: float,
    fed_alpha: float,
    topology_beta: float,
    similarity_temperature: float,
    self_weight_floor: float,
    authorization_path: str = "",
    require_authorization: bool,
    verify_actual_source: bool = True,
) -> dict[str, object]:
    validate_frozen_protocol(protocol)
    expected_protocol_hash = str(expected_protocol_hash).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_protocol_hash):
        raise ValueError("formal protocol SHA is invalid")
    expected_source_hash = str(protocol["source_identity"]["code_sha256"])
    if str(observed_protocol_hash).lower() != expected_protocol_hash:
        raise ValueError("formal protocol SHA mismatch")
    if str(observed_source_hash).lower() != expected_source_hash:
        raise ValueError("formal source SHA mismatch")
    if verify_actual_source:
        actual = revision_source_identity(Path(__file__).resolve().parents[1])
        if actual["code_sha256"] != expected_source_hash:
            raise ValueError("current source does not match formal source freeze")
    cell = str(cell_id).upper()
    if cell not in protocol["cells"]:
        raise ValueError("unknown formal cell")
    selected_seed = int(seed)
    if selected_seed not in [int(value) for value in protocol["seeds"]["values"]]:
        raise ValueError("unknown formal seed")
    expected_evaluation_seed = int(
        protocol["seeds"]["evaluation_values"][str(selected_seed)]
    )
    if int(evaluation_seed) != expected_evaluation_seed:
        raise ValueError("formal evaluation seed mismatch")
    expected_d = float(protocol["formal_safety_budget"]["value"])
    if not np.isclose(float(formal_d), expected_d, rtol=0.0, atol=1e-15):
        raise ValueError("formal d mismatch")
    if int(n_step_horizon) != int(protocol["cost_model"]["n_step_horizon"]):
        raise ValueError("formal n-step mismatch")
    runtime_architecture = str(protocol["cells"][cell]["runtime_cost_architecture"])
    if str(cost_value_architecture) != runtime_architecture:
        raise ValueError("formal Cost architecture mismatch")
    training = protocol["training_budget"]
    observed = {
        "case": str(case_name),
        "topology_mode": str(topology_mode),
        "device": str(device),
        "epochs": int(epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "profile_horizon": int(profile_horizon),
        "batch_size": int(batch_size),
        "hidden_dim": int(hidden_dim),
        "fed_round_every": int(fed_round_every),
        "val_episodes": int(val_episodes),
        "action_protocol": str(action_protocol),
        "safety_mode": str(safety_mode),
    }
    expected = {
        "case": str(protocol["environment"]["case"]),
        "topology_mode": str(protocol["environment"]["topology_mode"]),
        "device": str(protocol["environment"]["device"]),
        "epochs": int(training["epochs"]),
        "steps_per_epoch": int(training["steps_per_epoch"]),
        "profile_horizon": int(training["episode_length"]),
        "batch_size": int(training["batch_size"]),
        "hidden_dim": int(training["hidden_dim"]),
        "fed_round_every": int(training["federation_interval_epochs"]),
        "val_episodes": int(training["final_evaluation_episodes"]),
        "action_protocol": str(protocol["environment"]["action_protocol"]),
        "safety_mode": str(protocol["environment"]["safety_mode"]),
    }
    for key in expected:
        if observed[key] != expected[key]:
            raise ValueError(f"formal {key} mismatch")
    numeric = {
        "actor_lr": (actor_lr, training["actor_lr"]),
        "critic_lr": (critic_lr, training["critic_lr"]),
        "gamma": (gamma, training["gamma"]),
        "tau": (tau, training["tau"]),
        "fed_alpha": (fed_alpha, training["fed_alpha"]),
        "topology_beta": (topology_beta, training["topology_beta"]),
        "similarity_temperature": (
            similarity_temperature,
            training["similarity_temperature"],
        ),
        "self_weight_floor": (self_weight_floor, training["self_weight_floor"]),
    }
    for key, (value, frozen) in numeric.items():
        if not np.isclose(float(value), float(frozen), rtol=0.0, atol=1e-15):
            raise ValueError(f"formal {key} mismatch")
    selected_root = Path(output_root).resolve(strict=False)
    seed_root = _expected_run_root(protocol, cell, selected_seed).resolve(strict=False)
    try:
        relative = selected_root.relative_to(seed_root)
    except ValueError as exc:
        raise ValueError("formal output root identity mismatch") from exc
    if len(relative.parts) != 1 or not re.fullmatch(r"attempt_[1-9][0-9]*", relative.name):
        raise ValueError("formal output root must be a deterministic attempt path")
    completed = list(seed_root.glob("attempt_*/task.ok.json")) if seed_root.exists() else []
    if completed:
        raise FileExistsError("completed formal seed result cannot be overwritten")
    if selected_root.exists() and any(selected_root.iterdir()):
        raise FileExistsError("formal attempt path is not empty")
    if require_authorization:
        expected_auth = Path(str(protocol["execution"]["authorization_path"])).resolve()
        observed_auth = Path(authorization_path).resolve(strict=False)
        if observed_auth != expected_auth:
            raise ValueError("formal authorization path mismatch")
        _authorization(
            observed_auth,
            expected_protocol_hash=expected_protocol_hash,
            expected_source_hash=expected_source_hash,
        )
    return {
        "enabled": True,
        "protocol_id": FORMAL_PROTOCOL_ID,
        "protocol_hash": expected_protocol_hash,
        "source_sha256": expected_source_hash,
        "architecture": FORMAL_ARCHITECTURE,
        "cell_id": cell,
        "cell": protocol["cells"][cell],
        "seed": selected_seed,
        "evaluation_seed": expected_evaluation_seed,
        "output_root": str(selected_root),
        "formal_d": expected_d,
        "formal_d_selected": True,
        "cost_value_architecture": runtime_architecture,
        "time_context_enabled": False,
        "time_context_definition": "NONE",
        "cost_target_type": N_STEP_TD,
        "n_step_horizon": 3,
        "cost_value_identity": FORMAL_COST_VALUE_IDENTITY,
        "cost_data_control_horizon": 3,
        "episode_length": int(training["episode_length"]),
        "diagnostic_enabled": False,
        "lagrangian_smoke": False,
        "formal_training": require_authorization,
        "status": FORMAL_PROTOCOL_STATUS,
    }


def validate_runtime_config(
    *,
    protocol_id: str,
    protocol_hash: str,
    output_root: str,
    cell_id: str,
    authorization_path: str,
    source_sha256: str,
    seed: int,
    evaluation_seed: int,
    formal_d: float | None,
    n_step_horizon: int,
    cost_value_architecture: str,
    case_name: str,
    topology_mode: str,
    device: str,
    epochs: int,
    steps_per_epoch: int,
    profile_horizon: int,
    batch_size: int,
    hidden_dim: int,
    fed_round_every: int,
    val_episodes: int,
    action_protocol: str,
    safety_mode: str,
    actor_lr: float,
    critic_lr: float,
    gamma: float,
    tau: float,
    fed_alpha: float,
    topology_beta: float,
    similarity_temperature: float,
    self_weight_floor: float,
) -> dict[str, object]:
    identity = (protocol_id, protocol_hash, output_root, cell_id, authorization_path)
    requested = any(str(value).strip() for value in identity) or formal_d is not None
    if not requested:
        return {"enabled": False}
    if not all(str(value).strip() for value in identity) or formal_d is None:
        raise ValueError("formal runtime identity is incomplete")
    if str(protocol_id) != FORMAL_PROTOCOL_ID:
        raise ValueError("formal protocol ID mismatch")
    protocol = load_protocol()
    actual_protocol_hash = protocol_sha256()
    if str(protocol_hash).lower() != actual_protocol_hash:
        raise ValueError("formal protocol SHA mismatch")
    return validate_request(
        protocol=protocol,
        expected_protocol_hash=actual_protocol_hash,
        observed_protocol_hash=protocol_hash,
        observed_source_hash=source_sha256,
        cell_id=cell_id,
        seed=seed,
        evaluation_seed=evaluation_seed,
        output_root=output_root,
        formal_d=formal_d,
        n_step_horizon=n_step_horizon,
        cost_value_architecture=cost_value_architecture,
        case_name=case_name,
        topology_mode=topology_mode,
        device=device,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        profile_horizon=profile_horizon,
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        fed_round_every=fed_round_every,
        val_episodes=val_episodes,
        action_protocol=action_protocol,
        safety_mode=safety_mode,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        gamma=gamma,
        tau=tau,
        fed_alpha=fed_alpha,
        topology_beta=topology_beta,
        similarity_temperature=similarity_temperature,
        self_weight_floor=self_weight_floor,
        authorization_path=authorization_path,
        require_authorization=True,
    )


def formal_safe_mode_config(config: dict[str, object]) -> dict[str, object]:
    cell = str(config["cell_id"])
    stage = canonical_safe_rl_stage(config["cell"]["safe_rl_stage"])
    if stage != safe_rl_stage_for_cell(cell):
        raise ValueError("formal cell safe_rl_stage mapping mismatch")
    if cell == "A":
        return {
            "safe_rl_enabled": False,
            "safe_rl_stage": SAFE_RL_STAGE_BASELINE,
            "safe_rl_protocol_id": "",
            "safe_rl_protocol_hash": "",
            "method_identity": str(config["cell"]["method"]),
        }
    result = {
        "safe_rl_enabled": True,
        "safe_rl_stage": stage,
        "safe_rl_protocol_id": FORMAL_PROTOCOL_ID,
        "safe_rl_protocol_hash": str(config["protocol_hash"]),
        "safe_rl_schema_version": 3,
        "method_identity": str(config["cell"]["method"]),
    }
    if cell == "C":
        result.update(
            {
                "development_constraint_budget": float(config["formal_d"]),
                "constraint_budget_status": FORMAL_CONSTRAINT_STATUS,
                "lambda_lr": 0.001,
                "initial_lambda": 0.1,
            }
        )
    return result


def apply_formal_checkpoint_identity(
    payload: dict[str, object], config: dict[str, object]
) -> None:
    stage = canonical_safe_rl_stage(config["cell"]["safe_rl_stage"])
    if stage != safe_rl_stage_for_cell(config["cell_id"]):
        raise ValueError("formal checkpoint stage mapping mismatch")
    formal_identity = {
        "formal_protocol_id": str(config["protocol_id"]),
        "formal_protocol_sha256": str(config["protocol_hash"]),
        "formal_source_sha256": str(config["source_sha256"]),
        "formal_architecture": FORMAL_ARCHITECTURE,
        "formal_cell_id": str(config["cell_id"]),
        "formal_seed": int(config["seed"]),
        "formal_evaluation_seed": int(config["evaluation_seed"]),
        "formal_d_selected": True,
        "formal_d_value": float(config["formal_d"]),
        "formal_training": True,
        "formal_protocol_status": FORMAL_PROTOCOL_STATUS,
        "safe_rl_stage": stage,
    }
    payload.update(
        {
            "safe_rl_protocol_id": str(config["protocol_id"]),
            "safe_rl_protocol_hash": str(config["protocol_hash"]),
            "method_identity": str(config["cell"]["method"]),
            **formal_identity,
        }
    )
    metadata = dict(payload.get("metadata", {}))
    metadata.update(formal_identity)
    metadata["safe_rl_method_identity"] = str(config["cell"]["method"])
    payload["metadata"] = metadata
    if config["cell_id"] == "C":
        metadata.update(
            {
                "constraint_budget_status": FORMAL_CONSTRAINT_STATUS,
                "development_constraint_budget": None,
                "formal_d_selected": True,
                "formal_d_value": float(config["formal_d"]),
                "lambda_lr_status": "FORMAL_FROZEN",
            }
        )
        payload["metadata"] = metadata
        constraint = dict(payload["constraint_config"])
        constraint.update(
            {
                "budget_status": FORMAL_CONSTRAINT_STATUS,
                "development_constraint_budget": None,
                "formal_d_selected": True,
                "formal_d_value": float(config["formal_d"]),
                "lambda_learning_rate_status": "FORMAL_FROZEN",
            }
        )
        encoded = json.dumps(
            constraint,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        payload["constraint_config"] = constraint
        payload["constraint_config_sha256"] = hashlib.sha256(encoded).hexdigest()


__all__ = [
    "FORMAL_ARCHITECTURE",
    "FORMAL_CONSTRAINT_STATUS",
    "FORMAL_COST_VALUE_IDENTITY",
    "FORMAL_PROTOCOL_ID",
    "FORMAL_PROTOCOL_STATUS",
    "FORMAL_REVISION_ID",
    "apply_formal_checkpoint_identity",
    "formal_safe_mode_config",
    "load_protocol",
    "protocol_path",
    "protocol_sha256",
    "validate_frozen_protocol",
    "validate_request",
    "validate_runtime_config",
]
