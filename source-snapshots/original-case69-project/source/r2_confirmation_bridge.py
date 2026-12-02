"""Execution-only bridge for the frozen Safe RL R2 confirmation matrix.

This module owns dispatch and identity checks. It does not define a new learning
algorithm and it never authorizes scientific execution by itself.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from safe_rl_episode_constraint import (
    CONSTRAINT_SEMANTICS_ID,
    R2_CONFIRMATION_BRIDGE_REVISION,
)
from safe_rl_r2_runtime import (
    B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2,
    J_JOINT_COST_LAGRANGIAN_R2,
    L_LOCAL_COST_LAGRANGIAN_R1,
    P_FIXED_PENALTY_R1,
    S0_REWARD_ONLY,
)


ARM_ORDER = ("A", "B", "P", "L", "C-L", "C-M", "C-S")
BRIDGE_REVISION = R2_CONFIRMATION_BRIDGE_REVISION
CONFIRMATION_AUTH_STATUS = "R2_CONFIRMATION_AUTHORIZED"
FROZEN_BUDGETS = {
    "loose": 0.015949705983880465,
    "medium": 0.013727650777184621,
    "strict": 0.011834185305501338,
}


class BridgeValidationError(ValueError):
    """Raised when an execution-only identity is incomplete or stale."""


def canonical_sha(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _config(
    *,
    registered_arm: str,
    method_id: str,
    runtime_method_id: str,
    stage: str,
    policy_coupling: str,
    cost_model: str,
    budget_label: str,
    budget_key: str | None,
    budget_value: float | None,
    control_arm: bool,
    local_cost_only: bool = False,
    eta: float | None = None,
    matrix_method_id: str | None = None,
    scientific_method_identity: str | None = None,
) -> dict[str, Any]:
    return {
        "registered_arm": registered_arm,
        "method_id": method_id,
        "matrix_method_id": matrix_method_id or method_id,
        "scientific_method_identity": scientific_method_identity or method_id,
        "runtime_method_id": runtime_method_id,
        "runtime_stage": stage,
        "policy_coupling": policy_coupling,
        "cost_model": cost_model,
        "budget_label": budget_label,
        "budget_key": budget_key,
        "budget_value": budget_value,
        "control_arm": bool(control_arm),
        "local_cost_only": bool(local_cost_only),
        "fixed_penalty_eta": eta,
        "constraint_semantics_id": CONSTRAINT_SEMANTICS_ID,
        "cost_value_architecture": "R1_RESIDUAL_FREE_COST_VALUE",
        "cost_target_type": "N_STEP_TD",
        "n_step_horizon": 3,
        "federation": "personalized_dynamic_topomatch_t200_f070_actor_gate",
    }


def dispatch_registry() -> dict[str, dict[str, Any]]:
    """Return the single seven-arm registry used by the bridge."""

    return {
        "A": _config(
            registered_arm="A",
            method_id="S_REWARD_ONLY_R2",
            runtime_method_id=S0_REWARD_ONLY,
            stage="baseline",
            policy_coupling="reward_only",
            cost_model="none",
            budget_label="NONE",
            budget_key=None,
            budget_value=None,
            control_arm=True,
        ),
        "B": _config(
            registered_arm="B",
            method_id=B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2,
            matrix_method_id="B_COST_CRITIC_ONLY_R2",
            scientific_method_identity=B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2,
            runtime_method_id=B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2,
            stage="cost_critic_only",
            policy_coupling="disconnected",
            cost_model="joint_residual_free_cost_mixer",
            budget_label="MEDIUM_Q75",
            budget_key="medium",
            budget_value=FROZEN_BUDGETS["medium"],
            control_arm=True,
        ),
        "P": _config(
            registered_arm="P",
            method_id=P_FIXED_PENALTY_R1,
            runtime_method_id=P_FIXED_PENALTY_R1,
            stage="cost_critic_only",
            policy_coupling="fixed_penalty_0.1",
            cost_model="joint_residual_free_cost_mixer",
            budget_label="NONE",
            budget_key=None,
            budget_value=None,
            control_arm=True,
            eta=0.1,
        ),
        "L": _config(
            registered_arm="L",
            method_id=L_LOCAL_COST_LAGRANGIAN_R1,
            runtime_method_id=L_LOCAL_COST_LAGRANGIAN_R1,
            stage="lagrangian_constrained",
            policy_coupling="global_lagrangian",
            cost_model="local_cost_critics_no_cost_mixer",
            budget_label="MEDIUM_Q75",
            budget_key="medium",
            budget_value=FROZEN_BUDGETS["medium"],
            control_arm=True,
            local_cost_only=True,
        ),
        "C-L": _config(
            registered_arm="C-L",
            method_id=J_JOINT_COST_LAGRANGIAN_R2,
            runtime_method_id=J_JOINT_COST_LAGRANGIAN_R2,
            stage="lagrangian_constrained",
            policy_coupling="global_lagrangian",
            cost_model="joint_residual_free_cost_mixer",
            budget_label="LOOSE_Q90",
            budget_key="loose",
            budget_value=FROZEN_BUDGETS["loose"],
            control_arm=False,
        ),
        "C-M": _config(
            registered_arm="C-M",
            method_id=J_JOINT_COST_LAGRANGIAN_R2,
            runtime_method_id=J_JOINT_COST_LAGRANGIAN_R2,
            stage="lagrangian_constrained",
            policy_coupling="global_lagrangian",
            cost_model="joint_residual_free_cost_mixer",
            budget_label="MEDIUM_Q75",
            budget_key="medium",
            budget_value=FROZEN_BUDGETS["medium"],
            control_arm=False,
        ),
        "C-S": _config(
            registered_arm="C-S",
            method_id=J_JOINT_COST_LAGRANGIAN_R2,
            runtime_method_id=J_JOINT_COST_LAGRANGIAN_R2,
            stage="lagrangian_constrained",
            policy_coupling="global_lagrangian",
            cost_model="joint_residual_free_cost_mixer",
            budget_label="STRICT_Q50",
            budget_key="strict",
            budget_value=FROZEN_BUDGETS["strict"],
            control_arm=False,
        ),
    }


def resolve_dispatch(arm: str) -> dict[str, Any]:
    selected = str(arm).strip()
    registry = dispatch_registry()
    if selected not in ARM_ORDER:
        raise BridgeValidationError(f"unknown confirmation arm: {selected!r}")
    if selected not in registry:
        raise BridgeValidationError(f"missing confirmation arm: {selected!r}")
    value = dict(registry[selected])
    value["dispatch_sha256"] = canonical_sha(value)
    return value


def validate_dispatch_registry() -> dict[str, Any]:
    registry = dispatch_registry()
    if tuple(registry) != ARM_ORDER:
        raise BridgeValidationError("confirmation dispatch order or arm set changed")
    for arm in ARM_ORDER:
        config = resolve_dispatch(arm)
        if config["registered_arm"] != arm:
            raise BridgeValidationError(f"arm identity mismatch: {arm}")
        if not config["runtime_method_id"]:
            raise BridgeValidationError(f"runtime method is missing: {arm}")
    c_configs = [resolve_dispatch(arm) for arm in ("C-L", "C-M", "C-S")]
    non_budget = []
    for config in c_configs:
        non_budget.append(
            {
                key: value
                for key, value in config.items()
                if key not in {"registered_arm", "budget_label", "budget_key", "budget_value", "dispatch_sha256"}
            }
        )
    if not (non_budget[0] == non_budget[1] == non_budget[2]):
        raise BridgeValidationError("C budget arms differ outside the budget field")
    return {
        "bridge_revision": BRIDGE_REVISION,
        "arm_order": list(ARM_ORDER),
        "arm_count": len(ARM_ORDER),
        "arms": registry,
        "c_non_budget_identity_sha256": canonical_sha(non_budget[0]),
    }


def _same(value_a: Any, value_b: Any) -> bool:
    return value_a == value_b


def validate_matrix_binding(
    matrix: Mapping[str, Any],
    pairing: Mapping[str, Any],
    *,
    run_root: Path,
) -> dict[str, Any]:
    registry_audit = validate_dispatch_registry()
    rows = list(matrix.get("cells", []))
    if len(rows) != 56:
        raise BridgeValidationError(f"expected 56 cells, received {len(rows)}")
    if list(matrix.get("arm_order", [])) != list(ARM_ORDER):
        raise BridgeValidationError("matrix arm order changed")
    if matrix.get("confirmation_authorized") is not False:
        raise BridgeValidationError("Goal10 matrix is no longer fail-closed")
    if pairing.get("status") != "PASS":
        raise BridgeValidationError("Goal10 pairing registry is not PASS")

    paths: set[str] = set()
    by_seed: dict[int, list[Mapping[str, Any]]] = {}
    bound: list[dict[str, Any]] = []
    for row in rows:
        arm = str(row.get("registered_arm", ""))
        config = resolve_dispatch(arm)
        if row.get("method_id") != config["matrix_method_id"]:
            raise BridgeValidationError(f"method identity mismatch for {row.get('cell_id')}")
        row_runtime = row.get("runtime_method_id")
        if row_runtime not in (None, config["runtime_method_id"]):
            raise BridgeValidationError(f"runtime method mismatch for {row.get('cell_id')}")
        if row.get("budget_label") != config["budget_label"]:
            raise BridgeValidationError(f"budget label mismatch for {row.get('cell_id')}")
        if not _same(row.get("budget_exact"), config["budget_value"]):
            raise BridgeValidationError(f"budget value mismatch for {row.get('cell_id')}")
        output_root = str(row.get("expected_output_root", ""))
        if not output_root or output_root in paths:
            raise BridgeValidationError(f"output identity collision for {row.get('cell_id')}")
        paths.add(output_root)
        if not output_root.startswith(str(run_root)):
            raise BridgeValidationError(f"cell output escapes frozen run root: {output_root}")
        if row.get("status") != "PLANNED_NOT_STARTED":
            raise BridgeValidationError(f"cell is not planned: {row.get('cell_id')}")
        seed = int(row["paired_scenario_seed"])
        by_seed.setdefault(seed, []).append(row)
        bound.append({
            "cell_id": row["cell_id"],
            "registered_arm": arm,
            "method_id": config["method_id"],
            "matrix_method_id": config["matrix_method_id"],
            "scientific_method_identity": config["scientific_method_identity"],
            "runtime_method_id": config["runtime_method_id"],
            "runtime_stage": config["runtime_stage"],
            "budget_label": config["budget_label"],
            "budget_exact": config["budget_value"],
            "paired_scenario_seed": seed,
            "partition_id": row["partition_id"],
            "scenario_id": row["scenario_id"],
            "training_seed": row["training_seed"],
            "evaluation_seed_set": row["evaluation_seed_set"],
            "expected_output_root": output_root,
            "config_sha": canonical_sha(config),
        })
    if sorted(len(items) for items in by_seed.values()) != [7] * 8:
        raise BridgeValidationError("matrix does not contain 7 paired arms for each seed")
    for seed, items in by_seed.items():
        identity_fields = ("scenario_id", "partition_id", "profile_seed", "topology_seed", "dist_seed", "evaluation_seed_set")
        for field in identity_fields:
            if len({json.dumps(item.get(field), sort_keys=True) for item in items}) != 1:
                raise BridgeValidationError(f"paired field mismatch seed={seed} field={field}")
    return {
        "status": "PASS",
        "cell_count": len(bound),
        "resolved_count": len(bound),
        "unique_output_count": len(paths),
        "paired_seed_count": len(by_seed),
        "dispatch_registry_sha256": canonical_sha(registry_audit),
        "cells": bound,
    }


def authorization_contract(
    auth: Mapping[str, Any],
    *,
    source_sha: str,
    protocol_sha: str,
    method_sha: str,
    budget_sha: str,
    pairing_sha: str,
    matrix_sha: str,
    analysis_sha: str,
    parent_commit: str,
) -> dict[str, Any]:
    expected = {
        "bridge_revision": BRIDGE_REVISION,
        "source_sha": source_sha,
        "protocol_sha": protocol_sha,
        "method_matrix_sha": method_sha,
        "budget_registry_sha": budget_sha,
        "pairing_registry_sha": pairing_sha,
        "confirmation_matrix_sha": matrix_sha,
        "analysis_plan_sha": analysis_sha,
        "parent_commit": parent_commit,
    }
    for key, value in expected.items():
        if auth.get(key) != value:
            raise BridgeValidationError(f"confirmation authorization mismatch: {key}")
    if auth.get("status") != CONFIRMATION_AUTH_STATUS:
        raise BridgeValidationError("confirmation authorization status is not active")
    if auth.get("confirmation_authorized") is not True:
        raise BridgeValidationError("confirmation_authorized is not true")
    if auth.get("scientific_execution_authorized") is not True:
        raise BridgeValidationError("scientific_execution_authorized is not true")
    allowed = set(str(value) for value in auth.get("allowed_arms", []))
    if allowed != set(ARM_ORDER):
        raise BridgeValidationError("confirmation authorization arm set mismatch")
    return dict(auth)


__all__ = [
    "ARM_ORDER",
    "BRIDGE_REVISION",
    "BridgeValidationError",
    "FROZEN_BUDGETS",
    "authorization_contract",
    "canonical_sha",
    "dispatch_registry",
    "resolve_dispatch",
    "validate_dispatch_registry",
    "validate_matrix_binding",
]
