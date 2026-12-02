"""Global Lagrangian constraint for the development-only constrained stage."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from execution_device import fork_device_rng, require_compatible_device

from safe_rl_cost_critic import (
    R0_COST_VALUE_ARCHITECTURE,
    build_cost_critic_checkpoint_state,
    cost_architecture_from_critics,
    cost_time_context_from_critics,
    joint_cost_from_components,
    validate_cost_critic_checkpoint,
    validate_cost_critic_mode_config,
)
from safe_rl_finite_horizon import NO_TIME_CONTEXT, ONE_STEP_TD
from safe_rl_stage_contract import (
    SAFE_RL_STAGE_COST_CRITIC_ONLY as COST_CRITIC_ONLY_STAGE,
    SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED as LAGRANGIAN_CONSTRAINED_STAGE,
    canonical_safe_rl_stage,
)


LAGRANGIAN_SCHEMA_VERSION = 2
LAGRANGIAN_CONSTRAINED_METHOD_ID = (
    "BASELINE_PLUS_COST_CRITIC_PLUS_LAGRANGIAN"
)
LAGRANGIAN_PROTOCOL_ID = "case69_safe_rl_lagrangian_v1_development"
CONSTRAINT_BUDGET_STATUS = "DEVELOPMENT_ONLY_NOT_FORMAL"


class MissingSafetyConstraintBudgetError(ValueError):
    """Raised when constrained mode has no explicit development budget."""


def constrained_protocol_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "protocols"
        / "safe_rl_lagrangian_v1_protocol.json"
    )


def constrained_protocol_sha256() -> str:
    return hashlib.sha256(constrained_protocol_path().read_bytes()).hexdigest()


def load_constrained_protocol() -> dict[str, object]:
    payload = json.loads(
        constrained_protocol_path().read_text(encoding="utf-8")
    )
    if payload.get("protocol_id") != LAGRANGIAN_PROTOCOL_ID:
        raise ValueError("Lagrangian protocol identity mismatch")
    return payload


def validate_safe_rl_mode_config(
    *,
    enabled: bool,
    stage: str,
    protocol_id: str,
    protocol_hash: str,
    case_name: str,
    topology_mode: str,
    action_protocol: str,
    safety_mode: str,
    device: str | torch.device,
    development_constraint_budget: float | None,
    portable_device_runtime: bool = False,
) -> dict[str, object]:
    """Validate baseline, Cost-Critic-only, or constrained development mode."""

    stage_value = canonical_safe_rl_stage(stage, allow_legacy_aliases=True)
    if stage_value != LAGRANGIAN_CONSTRAINED_STAGE:
        if development_constraint_budget is not None:
            raise ValueError(
                "development_constraint_budget is only valid for constrained mode"
            )
        return validate_cost_critic_mode_config(
            enabled=enabled,
            stage=stage,
            protocol_id=protocol_id,
            protocol_hash=protocol_hash,
            case_name=case_name,
            topology_mode=topology_mode,
            action_protocol=action_protocol,
            safety_mode=safety_mode,
            device=device,
            portable_device_runtime=portable_device_runtime,
        )

    if not bool(enabled):
        raise ValueError("lagrangian_constrained requires safe_rl_enabled=true")
    if development_constraint_budget is None:
        raise MissingSafetyConstraintBudgetError(
            "lagrangian_constrained requires an explicit "
            "development_constraint_budget"
        )
    budget = float(development_constraint_budget)
    if not np.isfinite(budget) or budget < 0.0:
        raise ValueError(
            "development_constraint_budget must be finite and nonnegative"
        )
    if str(protocol_id).strip() != LAGRANGIAN_PROTOCOL_ID:
        raise ValueError("Lagrangian protocol ID is missing or unsupported")
    if str(protocol_hash).strip().lower() != constrained_protocol_sha256():
        raise ValueError("Lagrangian protocol hash is missing or mismatched")
    if str(case_name) != "69":
        raise ValueError("lagrangian_constrained is restricted to case69")
    if str(topology_mode).lower() != "static":
        raise ValueError("lagrangian_constrained is restricted to static topology")
    if str(action_protocol).lower() != "reactive_only_vvc":
        raise ValueError("lagrangian_constrained requires reactive_only_vvc")
    if str(safety_mode).lower() != "metrics":
        raise ValueError("lagrangian_constrained requires safety_mode=metrics")
    require_compatible_device(device, portable=portable_device_runtime, context="lagrangian_constrained")

    payload = load_constrained_protocol()
    if payload.get("scientific_stage") != "CONSTRAINED_POLICY":
        raise ValueError("Lagrangian scientific stage mismatch")
    if payload.get("constraint_enabled") is not True:
        raise ValueError("Lagrangian protocol must enable the constraint mechanism")
    if payload.get("formal_d_value") is not None:
        raise ValueError("formal safety budget must remain unselected")
    if payload.get("development_constraint_budget_default") is not None:
        raise ValueError("development budget must not have a protocol default")
    if payload.get("formal_seeds_selected") is not False:
        raise ValueError("formal seeds must remain unselected")
    if payload.get("formal_training_started") is not False:
        raise ValueError("formal training must remain disabled")
    lambda_config = payload.get("lambda")
    if not isinstance(lambda_config, dict):
        raise ValueError("Lagrangian protocol lambda configuration is missing")
    learning_rate = float(lambda_config.get("learning_rate", float("nan")))
    initial_lambda = float(lambda_config.get("initial_lambda", float("nan")))
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("development lambda learning rate is invalid")
    if not np.isfinite(initial_lambda) or initial_lambda < 0.0:
        raise ValueError("development initial lambda is invalid")
    if lambda_config.get("learning_rate_status") != "DEVELOPMENT_ONLY":
        raise ValueError("lambda learning rate status must be development-only")

    return {
        "safe_rl_enabled": True,
        "safe_rl_stage": LAGRANGIAN_CONSTRAINED_STAGE,
        "safe_rl_protocol_id": LAGRANGIAN_PROTOCOL_ID,
        "safe_rl_protocol_hash": constrained_protocol_sha256(),
        "safe_rl_schema_version": LAGRANGIAN_SCHEMA_VERSION,
        "method_identity": LAGRANGIAN_CONSTRAINED_METHOD_ID,
        "development_constraint_budget": budget,
        "constraint_budget_status": CONSTRAINT_BUDGET_STATUS,
        "lambda_lr": learning_rate,
        "initial_lambda": initial_lambda,
    }


def _inverse_softplus(value: float) -> float:
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


class GlobalLagrangianConstraint(nn.Module):
    """One nonnegative system multiplier parameterized as softplus(rho)."""

    initial_lambda_epsilon = 1e-8

    def __init__(
        self,
        *,
        initial_lambda: float,
        development_constraint_budget: float,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        requested = float(initial_lambda)
        budget = float(development_constraint_budget)
        if not np.isfinite(requested) or requested < 0.0:
            raise ValueError("initial_lambda must be finite and nonnegative")
        if not np.isfinite(budget) or budget < 0.0:
            raise ValueError("constraint budget must be finite and nonnegative")
        effective = max(requested, self.initial_lambda_epsilon)
        self.requested_initial_lambda = requested
        self.effective_initial_lambda = effective
        self.constraint_budget = budget
        self.constraint_budget_status = CONSTRAINT_BUDGET_STATUS
        self.update_count = 0
        self.rho = nn.Parameter(
            torch.tensor(
                _inverse_softplus(effective),
                dtype=torch.float32,
                device=torch.device(device),
            )
        )

    def lambda_value(self) -> torch.Tensor:
        return F.softplus(self.rho)

    def dual_loss(self, predicted_joint_cost: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(predicted_joint_cost):
            raise TypeError("predicted_joint_cost must be a tensor")
        if predicted_joint_cost.numel() == 0:
            raise ValueError("predicted_joint_cost must not be empty")
        if not torch.isfinite(predicted_joint_cost).all():
            raise ValueError("predicted_joint_cost must be finite")
        residual = (
            predicted_joint_cost.detach().mean()
            - float(self.constraint_budget)
        )
        return -self.lambda_value() * residual

    def dual_step(
        self,
        predicted_joint_cost: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float | int]:
        if lambda_optimizer_parameter_ids(optimizer) != {id(self.rho)}:
            raise ValueError("lambda optimizer must own rho and no other parameter")
        predicted = float(predicted_joint_cost.detach().mean().cpu().item())
        before = float(self.lambda_value().detach().cpu().item())
        optimizer.zero_grad(set_to_none=True)
        loss = self.dual_loss(predicted_joint_cost)
        loss.backward()
        rho_gradient = float(self.rho.grad.detach().cpu().item())
        optimizer.step()
        after = float(self.lambda_value().detach().cpu().item())
        if not np.isfinite(after) or after < 0.0:
            raise RuntimeError("lambda update produced an invalid value")
        self.update_count += 1
        return {
            "lambda_value_before": before,
            "lambda_value": after,
            "lambda_rho": float(self.rho.detach().cpu().item()),
            "predicted_joint_cost_return": predicted,
            "constraint_budget": float(self.constraint_budget),
            "constraint_residual": predicted - float(self.constraint_budget),
            "dual_loss": float(loss.detach().cpu().item()),
            "dual_rho_gradient": rho_gradient,
            "dual_update_count": int(self.update_count),
        }


def build_lambda_optimizer(
    constraint: GlobalLagrangianConstraint,
    *,
    learning_rate: float,
) -> torch.optim.Optimizer:
    value = float(learning_rate)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("lambda learning rate must be finite and positive")
    return torch.optim.Adam([constraint.rho], lr=value)


def lambda_optimizer_parameter_ids(
    optimizer: torch.optim.Optimizer,
) -> set[int]:
    return {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


@contextmanager
def _frozen_parameters(modules: Iterable[nn.Module]):
    parameters = [
        parameter
        for module in modules
        for parameter in module.parameters()
    ]
    original = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(parameters, original):
            parameter.requires_grad_(requires_grad)


def joint_cost_for_actor(
    *,
    cost_critics: Sequence[nn.Module],
    cost_mixer: nn.Module,
    states: Sequence[torch.Tensor],
    current_actions: Sequence[torch.Tensor],
    node_features: torch.Tensor | None,
    time_context: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate online joint Cost Q while preserving only action gradients."""

    if not (len(cost_critics) == len(states) == len(current_actions)):
        raise ValueError("cost critic, state, and current-action counts must match")
    detached_states = [state.detach() for state in states]
    detached_node_features = (
        None if node_features is None else node_features.detach()
    )
    modules = [*cost_critics, cost_mixer]
    with fork_device_rng(states[0].device):
        with _frozen_parameters(modules):
            mix_values = []
            residuals = []
            for critic, state, action in zip(
                cost_critics,
                detached_states,
                current_actions,
            ):
                if time_context is None:
                    mix_value, residual = critic(state, action)
                else:
                    mix_value, residual = critic(state, action, time_context)
                mix_values.append(mix_value)
                residuals.append(residual)
            result = joint_cost_from_components(
                mixer=cost_mixer,
                mix_values=mix_values,
                residuals=residuals,
                node_features=detached_node_features,
                cost_value_architecture=cost_architecture_from_critics(
                    cost_critics
                ),
            )
    return result


def constrained_actor_objective(
    *,
    base_actor_loss: torch.Tensor,
    joint_cost_q: torch.Tensor,
    constraint: GlobalLagrangianConstraint,
) -> dict[str, torch.Tensor]:
    """Add a live action-risk gradient with lambda detached from Actor loss."""

    base = base_actor_loss.mean()
    joint_cost = joint_cost_q.mean()
    multiplier = constraint.lambda_value().detach()
    safety_penalty = multiplier * joint_cost
    total = base + safety_penalty
    return {
        "actor_base_loss": base,
        "actor_safety_penalty": safety_penalty,
        "actor_total_loss": total,
        "lambda_value": multiplier,
        "joint_cost_q_actor": joint_cost,
    }


def _constraint_config(
    constraint: GlobalLagrangianConstraint,
    lambda_optimizer: torch.optim.Optimizer,
) -> dict[str, object]:
    learning_rates = {
        float(group["lr"])
        for group in lambda_optimizer.param_groups
    }
    if len(learning_rates) != 1:
        raise ValueError("lambda optimizer must use one learning rate")
    return {
        "budget_status": CONSTRAINT_BUDGET_STATUS,
        "development_constraint_budget": float(constraint.constraint_budget),
        "formal_d_selected": False,
        "formal_d_value": None,
        "requested_initial_lambda": float(
            constraint.requested_initial_lambda
        ),
        "effective_initial_lambda": float(
            constraint.effective_initial_lambda
        ),
        "initial_lambda_epsilon": float(
            constraint.initial_lambda_epsilon
        ),
        "lambda_learning_rate": learning_rates.pop(),
        "lambda_learning_rate_status": "DEVELOPMENT_ONLY",
    }


def _canonical_sha256(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


_CONSTRAINED_CHECKPOINT_KEYS = (
    "cost_critics",
    "target_cost_critics",
    "cost_mixer",
    "target_cost_mixer",
    "cost_critic_optimizers",
    "cost_mixer_optimizer",
    "cost_update_count",
    "lagrangian_constraint",
    "lambda_optimizer",
    "dual_update_count",
    "constraint_config",
    "constraint_config_sha256",
)


def build_lagrangian_checkpoint_state(
    cost_critics: Sequence[nn.Module],
    target_cost_critics: Sequence[nn.Module],
    cost_mixer: nn.Module,
    target_cost_mixer: nn.Module,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
    *,
    constraint: GlobalLagrangianConstraint,
    lambda_optimizer: torch.optim.Optimizer,
    cost_update_count: int,
    cost_target_type: str = ONE_STEP_TD,
    n_step_horizon: int = 1,
) -> dict[str, object]:
    payload = build_cost_critic_checkpoint_state(
        cost_critics,
        target_cost_critics,
        cost_mixer,
        target_cost_mixer,
        cost_critic_optimizers,
        cost_mixer_optimizer,
        cost_update_count=cost_update_count,
        cost_target_type=cost_target_type,
        n_step_horizon=n_step_horizon,
    )
    config = _constraint_config(constraint, lambda_optimizer)
    payload.update(
        {
            "safe_rl_schema_version": LAGRANGIAN_SCHEMA_VERSION,
            "safe_rl_stage": LAGRANGIAN_CONSTRAINED_STAGE,
            "safe_rl_protocol_id": LAGRANGIAN_PROTOCOL_ID,
            "safe_rl_protocol_hash": constrained_protocol_sha256(),
            "method_identity": LAGRANGIAN_CONSTRAINED_METHOD_ID,
            "lagrangian_constraint": constraint.state_dict(),
            "lambda_optimizer": lambda_optimizer.state_dict(),
            "dual_update_count": int(constraint.update_count),
            "constraint_config": config,
            "constraint_config_sha256": _canonical_sha256(config),
        }
    )
    return payload


def validate_lagrangian_checkpoint(
    payload: dict[str, object],
    *,
    require_resume: bool,
    allow_cost_stage_transition: bool = False,
    expected_architecture: str = R0_COST_VALUE_ARCHITECTURE,
    expected_time_context_enabled: bool = False,
    expected_time_context_definition: str = NO_TIME_CONTEXT,
    expected_cost_target_type: str = ONE_STEP_TD,
    expected_n_step_horizon: int = 1,
) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    if payload.get("safe_rl_stage") == COST_CRITIC_ONLY_STAGE:
        if require_resume:
            raise ValueError(
                "lagrangian_constrained resume cannot use a cost_critic_only checkpoint"
            )
        if not allow_cost_stage_transition:
            raise ValueError("cost_critic_only stage transition was not authorized")
        validate_cost_critic_checkpoint(
            payload,
            require_resume=True,
            expected_architecture=expected_architecture,
            expected_time_context_enabled=expected_time_context_enabled,
            expected_time_context_definition=expected_time_context_definition,
            expected_cost_target_type=expected_cost_target_type,
            expected_n_step_horizon=expected_n_step_horizon,
        )
        return {
            "checkpoint_stage": "cost_critic_only_transition",
            "cost_path_available_and_validated": True,
            "cost_path_loaded": False,
            "rho_initialized_fresh": True,
            "lambda_optimizer_initialized_fresh": True,
        }

    if payload.get("safe_rl_stage") != LAGRANGIAN_CONSTRAINED_STAGE:
        raise ValueError("checkpoint is not lagrangian_constrained")
    if payload.get("safe_rl_schema_version") != LAGRANGIAN_SCHEMA_VERSION:
        raise ValueError("constrained checkpoint schema mismatch")
    if payload.get("safe_rl_protocol_id") != LAGRANGIAN_PROTOCOL_ID:
        raise ValueError("constrained checkpoint protocol identity mismatch")
    if payload.get("safe_rl_protocol_hash") != constrained_protocol_sha256():
        raise ValueError("constrained checkpoint protocol hash mismatch")
    if payload.get("method_identity") != LAGRANGIAN_CONSTRAINED_METHOD_ID:
        raise ValueError("constrained checkpoint method identity mismatch")
    observed_architecture = payload.get(
        "cost_value_architecture", R0_COST_VALUE_ARCHITECTURE
    )
    if observed_architecture != expected_architecture:
        raise ValueError(
            "constrained checkpoint Cost architecture identity mismatch"
        )
    for key in _CONSTRAINED_CHECKPOINT_KEYS:
        if key not in payload:
            raise ValueError(f"constrained checkpoint is missing {key}")
    lagrangian_state = payload["lagrangian_constraint"]
    if not isinstance(lagrangian_state, dict) or "rho" not in lagrangian_state:
        raise ValueError("constrained checkpoint is missing rho")
    optimizer_state = payload["lambda_optimizer"]
    if not isinstance(optimizer_state, dict) or "param_groups" not in optimizer_state:
        raise ValueError("constrained checkpoint lambda_optimizer is invalid")
    config = payload["constraint_config"]
    if not isinstance(config, dict):
        raise ValueError("constraint_config must be a dictionary")
    if payload["constraint_config_sha256"] != _canonical_sha256(config):
        raise ValueError("constraint_config_sha256 mismatch")
    if config.get("budget_status") != CONSTRAINT_BUDGET_STATUS:
        raise ValueError("constraint budget status is not development-only")
    if config.get("formal_d_selected") is not False:
        raise ValueError("constrained checkpoint selected a formal budget")
    if config.get("formal_d_value") is not None:
        raise ValueError("constrained checkpoint contains a formal budget")
    budget = float(config.get("development_constraint_budget", float("nan")))
    if not np.isfinite(budget) or budget < 0.0:
        raise ValueError("constrained checkpoint development budget is invalid")
    return {
        "checkpoint_stage": LAGRANGIAN_CONSTRAINED_STAGE,
        "cost_path_available_and_validated": True,
        "rho_initialized_fresh": False,
        "lambda_optimizer_initialized_fresh": False,
    }


def _load_cost_components(
    payload: dict[str, object],
    cost_critics: Sequence[nn.Module],
    target_cost_critics: Sequence[nn.Module],
    cost_mixer: nn.Module,
    target_cost_mixer: nn.Module,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
) -> int:
    groups = (
        ("cost_critics", cost_critics),
        ("target_cost_critics", target_cost_critics),
        ("cost_critic_optimizers", cost_critic_optimizers),
    )
    for key, objects in groups:
        states = payload[key]
        if not isinstance(states, list) or len(states) != len(objects):
            raise ValueError(f"checkpoint {key} count mismatch")
        for obj, state in zip(objects, states):
            obj.load_state_dict(state)
    cost_mixer.load_state_dict(payload["cost_mixer"])
    target_cost_mixer.load_state_dict(payload["target_cost_mixer"])
    observed_mixer_optimizer = payload["cost_mixer_optimizer"]
    if cost_mixer_optimizer is None:
        if observed_mixer_optimizer is not None:
            raise ValueError("checkpoint unexpectedly contains a CostMixer optimizer")
    else:
        if observed_mixer_optimizer is None:
            raise ValueError("checkpoint is missing the CostMixer optimizer")
        cost_mixer_optimizer.load_state_dict(observed_mixer_optimizer)
    return int(payload["cost_update_count"])


def load_cost_checkpoint_for_lagrangian_transition(
    payload: dict[str, object],
    cost_critics: Sequence[nn.Module],
    target_cost_critics: Sequence[nn.Module],
    cost_mixer: nn.Module,
    target_cost_mixer: nn.Module,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
    *,
    expected_cost_target_type: str = ONE_STEP_TD,
    expected_n_step_horizon: int = 1,
) -> dict[str, object]:
    """Load Goal 02 cost state while leaving rho/optimizer freshly initialized."""

    expected_architecture = cost_architecture_from_critics(cost_critics)
    if cost_architecture_from_critics(target_cost_critics) != expected_architecture:
        raise ValueError("online/target Cost architecture identity mismatch")
    time_enabled, time_definition = cost_time_context_from_critics(cost_critics)
    if cost_time_context_from_critics(target_cost_critics) != (
        time_enabled,
        time_definition,
    ):
        raise ValueError("online/target Cost time-context identity mismatch")
    validate_lagrangian_checkpoint(
        payload,
        require_resume=False,
        allow_cost_stage_transition=True,
        expected_architecture=expected_architecture,
        expected_time_context_enabled=time_enabled,
        expected_time_context_definition=time_definition,
        expected_cost_target_type=expected_cost_target_type,
        expected_n_step_horizon=expected_n_step_horizon,
    )
    cost_update_count = _load_cost_components(
        payload,
        cost_critics,
        target_cost_critics,
        cost_mixer,
        target_cost_mixer,
        cost_critic_optimizers,
        cost_mixer_optimizer,
    )
    return {
        "checkpoint_stage": "cost_critic_only_transition",
        "cost_path_loaded": True,
        "cost_update_count": cost_update_count,
        "rho_initialized_fresh": True,
        "lambda_optimizer_initialized_fresh": True,
    }


def load_lagrangian_checkpoint_state(
    payload: dict[str, object],
    cost_critics: Sequence[nn.Module],
    target_cost_critics: Sequence[nn.Module],
    cost_mixer: nn.Module,
    target_cost_mixer: nn.Module,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
    *,
    constraint: GlobalLagrangianConstraint,
    lambda_optimizer: torch.optim.Optimizer,
) -> tuple[int, int]:
    expected_architecture = cost_architecture_from_critics(cost_critics)
    if cost_architecture_from_critics(target_cost_critics) != expected_architecture:
        raise ValueError("online/target Cost architecture identity mismatch")
    validate_lagrangian_checkpoint(
        payload,
        require_resume=True,
        expected_architecture=expected_architecture,
    )
    runtime_config = _constraint_config(constraint, lambda_optimizer)
    if _canonical_sha256(runtime_config) != payload["constraint_config_sha256"]:
        raise ValueError(
            "resume constraint config identity does not match runtime config"
        )
    cost_update_count = _load_cost_components(
        payload,
        cost_critics,
        target_cost_critics,
        cost_mixer,
        target_cost_mixer,
        cost_critic_optimizers,
        cost_mixer_optimizer,
    )
    constraint.load_state_dict(payload["lagrangian_constraint"])
    lambda_optimizer.load_state_dict(payload["lambda_optimizer"])
    constraint.update_count = int(payload["dual_update_count"])
    return cost_update_count, int(payload["dual_update_count"])
