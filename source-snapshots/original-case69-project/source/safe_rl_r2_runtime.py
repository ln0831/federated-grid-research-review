"""Executable runtime contracts for the preregistered Safe RL R2 arms."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from execution_device import fork_device_rng

from safe_rl_cost_critic import (
    R1_COST_VALUE_ARCHITECTURE,
    cost_architecture_from_critics,
)
from safe_rl_episode_constraint import (
    CONSTRAINT_SEMANTICS_ID,
    R2_PROTOCOL_ID,
    sha256_file,
    validate_r2_execution_identity,
)
from safe_rl_finite_horizon import N_STEP_TD, finite_horizon_td_target
from safe_rl_stage_contract import (
    SAFE_RL_STAGE_BASELINE,
    SAFE_RL_STAGE_COST_CRITIC_ONLY,
    SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED,
)


S0_REWARD_ONLY = "S0_REWARD_ONLY"
B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2 = "B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2"
P_FIXED_PENALTY_R1 = "P_FIXED_PENALTY_R1"
L_LOCAL_COST_LAGRANGIAN_R1 = "L_LOCAL_COST_LAGRANGIAN_R1"
J_JOINT_COST_LAGRANGIAN_R2 = "J_JOINT_COST_LAGRANGIAN_R2"
R2_RUNTIME_ARMS = frozenset(
    {
        S0_REWARD_ONLY,
        B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2,
        P_FIXED_PENALTY_R1,
        L_LOCAL_COST_LAGRANGIAN_R1,
        J_JOINT_COST_LAGRANGIAN_R2,
    }
)
FIXED_PENALTY_ETA = 0.1
LOCAL_COST_AGGREGATION = "ARITHMETIC_MEAN_SYSTEM_RETURN_ESTIMATORS_V1"


class LocalMeanCostAggregator(nn.Module):
    """Parameter-free mean of local system-cost return estimators."""

    aggregation_identity = LOCAL_COST_AGGREGATION

    def __init__(self, num_agents: int):
        super().__init__()
        if int(num_agents) <= 0:
            raise ValueError("num_agents must be positive")
        self.num_agents = int(num_agents)

    def forward(self, values, ctx=None, node_feat=None):
        del ctx, node_feat
        if values.ndim != 2 or values.shape[1] != self.num_agents:
            raise ValueError("local Cost values must have shape [B, N_agents]")
        return values.mean(dim=1, keepdim=True)

    def set_adjacency(self, adjacency):
        if tuple(adjacency.shape) != (self.num_agents, self.num_agents):
            raise ValueError("local Cost adjacency identity has the wrong shape")

    def set_gat_scale(self, value):
        del value


def fixed_penalty_actor_objective(
    *, base_actor_loss: torch.Tensor, joint_cost_q: torch.Tensor, eta: float
) -> dict[str, torch.Tensor]:
    coefficient = float(eta)
    if not math.isfinite(coefficient) or coefficient < 0.0:
        raise ValueError("fixed penalty eta must be finite and nonnegative")
    base = base_actor_loss.mean()
    risk = joint_cost_q.mean()
    penalty = risk * coefficient
    return {
        "actor_base_loss": base,
        "actor_safety_penalty": penalty,
        "actor_total_loss": base + penalty,
        "lambda_value": torch.as_tensor(
            coefficient, dtype=base.dtype, device=base.device
        ),
        "joint_cost_q_actor": risk,
    }


def local_cost_value_update(
    *,
    cost_critics: Sequence[nn.Module],
    target_cost_critics: Sequence[nn.Module],
    current_states: Sequence[torch.Tensor],
    next_target_states: Sequence[torch.Tensor],
    actions: Sequence[torch.Tensor],
    next_actions: Sequence[torch.Tensor],
    safety_cost: torch.Tensor,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    empirical_cost_return: torch.Tensor,
    bootstrap_done: torch.Tensor,
    bootstrap_discount: torch.Tensor,
    current_time_context: torch.Tensor | None = None,
    next_time_context: torch.Tensor | None = None,
    grad_clip: float = 0.0,
) -> dict[str, object]:
    """Train local estimators against one system-level target, without a mixer."""

    counts = {
        len(cost_critics), len(target_cost_critics), len(current_states),
        len(next_target_states), len(actions), len(next_actions),
        len(cost_critic_optimizers),
    }
    if len(counts) != 1 or not cost_critics:
        raise ValueError("local Cost collections must be non-empty and aligned")
    if cost_architecture_from_critics(cost_critics) != R1_COST_VALUE_ARCHITECTURE:
        raise ValueError("local-only R2 requires residual-free Cost Critics")
    if safety_cost.ndim != 2 or safety_cost.shape[1] != 1:
        raise ValueError("safety_cost must have shape [B, 1]")

    states = [value.detach() for value in current_states]
    targets = [value.detach() for value in next_target_states]
    replay_actions = [value.detach() for value in actions]
    policy_actions = [value.detach() for value in next_actions]
    with fork_device_rng(states[0].device):
        with torch.no_grad():
            next_values = [
                critic(state, action, next_time_context)[0]
                for critic, state, action in zip(
                    target_cost_critics, targets, policy_actions
                )
            ]
            next_joint = torch.cat(next_values, dim=1).mean(dim=1, keepdim=True)
            target = finite_horizon_td_target(
                empirical_cost_return,
                bootstrap_done,
                bootstrap_discount,
                next_joint,
            )
        predictions = [
            critic(state, action, current_time_context)[0]
            for critic, state, action in zip(
                cost_critics, states, replay_actions
            )
        ]
        prediction = torch.cat(predictions, dim=1).mean(dim=1, keepdim=True)
        loss = F.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("local Cost Critic loss is nonfinite")
        for optimizer in cost_critic_optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if float(grad_clip) > 0.0:
            for critic in cost_critics:
                torch.nn.utils.clip_grad_norm_(critic.parameters(), float(grad_clip))
        for optimizer in cost_critic_optimizers:
            optimizer.step()
    return {
        "loss": float(loss.detach().cpu().item()),
        "joint_cost_q_pred": prediction.detach(),
        "joint_cost_q_target": target.detach(),
        "mean_predicted_cost_return": float(prediction.detach().mean().cpu()),
        "mean_target_cost_return": float(target.detach().mean().cpu()),
        "cost_value_identity": "TIME_BLIND_NSTEP_3_LOCAL_MEAN",
        "empirical_cost_return": empirical_cost_return.detach(),
        "bootstrap_done": bootstrap_done.detach(),
        "bootstrap_discount": bootstrap_discount.detach(),
        "bootstrap_component": (
            bootstrap_discount.detach()
            * (1.0 - bootstrap_done.detach())
            * next_joint.detach()
        ),
    }


def validate_r2_runtime_config(
    *,
    arm: str,
    phase: str,
    protocol_id: str,
    protocol_sha256: str,
    authorization_path: str | Path,
    source_sha256: str,
    budget_name: str,
    budget_value: float | None,
    fixed_penalty_eta: float,
) -> dict[str, object]:
    selected = str(arm).strip()
    if not selected:
        return {"enabled": False}
    if selected not in R2_RUNTIME_ARMS:
        raise ValueError(f"unknown R2 runtime arm: {selected!r}")
    identity = validate_r2_execution_identity(
        protocol_id=protocol_id,
        protocol_sha256=protocol_sha256,
        authorization_path=authorization_path,
        source_sha256=source_sha256,
        phase=phase,
        arm=selected,
    )
    stage = {
        S0_REWARD_ONLY: SAFE_RL_STAGE_BASELINE,
        B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2: SAFE_RL_STAGE_COST_CRITIC_ONLY,
        P_FIXED_PENALTY_R1: SAFE_RL_STAGE_COST_CRITIC_ONLY,
        L_LOCAL_COST_LAGRANGIAN_R1: SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED,
        J_JOINT_COST_LAGRANGIAN_R2: SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED,
    }[selected]
    policy = {
        S0_REWARD_ONLY: "reward_only",
        B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2: "disconnected",
        P_FIXED_PENALTY_R1: "fixed_penalty",
        L_LOCAL_COST_LAGRANGIAN_R1: "global_lagrangian",
        J_JOINT_COST_LAGRANGIAN_R2: "global_lagrangian",
    }[selected]
    local_only = selected == L_LOCAL_COST_LAGRANGIAN_R1
    eta = float(fixed_penalty_eta)
    if selected == P_FIXED_PENALTY_R1 and not math.isclose(
        eta, FIXED_PENALTY_ETA, rel_tol=0.0, abs_tol=1e-15
    ):
        raise ValueError("P fixed penalty eta differs from preregistration")
    needs_budget = selected in {
        L_LOCAL_COST_LAGRANGIAN_R1, J_JOINT_COST_LAGRANGIAN_R2
    }
    diagnostic_budget = selected == B_COST_ESTIMATOR_NO_POLICY_COUPLING_R2
    if needs_budget:
        if budget_value is None or not math.isfinite(float(budget_value)):
            raise ValueError("Lagrangian R2 arm requires an explicit budget")
        if float(budget_value) < 0.0:
            raise ValueError("R2 budget must be nonnegative")
    elif diagnostic_budget:
        if str(budget_name) != "medium_diagnostic_only":
            raise ValueError("B requires the registered medium diagnostic budget label")
        if budget_value is None or not math.isfinite(float(budget_value)):
            raise ValueError("B requires the frozen medium diagnostic budget value")
    elif budget_value is not None or str(budget_name).strip():
        raise ValueError("non-Lagrangian R2 arm cannot carry a budget")
    return {
        "enabled": True,
        "phase": str(phase),
        "authorization": identity,
        "safe_rl_enabled": selected != S0_REWARD_ONLY,
        "safe_rl_stage": stage,
        "safe_rl_protocol_id": R2_PROTOCOL_ID,
        "safe_rl_protocol_hash": str(protocol_sha256).lower(),
        "safe_rl_schema_version": 2,
        "method_identity": selected,
        "policy_coupling": policy,
        "local_cost_only": local_only,
        "fixed_penalty_eta": eta if selected == P_FIXED_PENALTY_R1 else None,
        "development_constraint_budget": (
            None if not needs_budget else float(budget_value)
        ),
        "constraint_budget_status": (
            "ENGINEERING_PILOT_ONLY" if str(phase) == "engineering_pilot"
            else "MEDIUM_DIAGNOSTIC_ONLY" if diagnostic_budget
            else str(budget_name)
        ),
        "diagnostic_budget_value": (
            float(budget_value) if diagnostic_budget else None
        ),
        "lambda_lr": 0.001 if needs_budget else None,
        "initial_lambda": 0.1 if needs_budget else None,
        "cost_value_architecture": R1_COST_VALUE_ARCHITECTURE,
        "time_context_enabled": False,
        "time_context_definition": "NONE",
        "cost_target_type": N_STEP_TD,
        "n_step_horizon": 3,
        "cost_data_control_horizon": 3,
        "constraint_semantics_id": CONSTRAINT_SEMANTICS_ID,
    }
