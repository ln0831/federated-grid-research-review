"""Independent cost-value path for the COST_MODEL_ONLY development stage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks import weights_init_
from execution_device import fork_device_rng, require_compatible_device
from safe_rl_finite_horizon import (
    EPISODE_POSITION_TAU,
    NO_TIME_CONTEXT,
    ONE_STEP_TD,
    CostValueSpec,
    N_STEP_TD,
    finite_horizon_td_target,
    validate_time_context_tensor,
)
from safe_rl_stage_contract import (
    SAFE_RL_STAGE_BASELINE,
    SAFE_RL_STAGE_COST_CRITIC_ONLY as COST_CRITIC_ONLY_STAGE,
    canonical_safe_rl_stage,
)


SAFE_RL_SCHEMA_VERSION = 1
COST_CRITIC_ONLY_METHOD_ID = "BASELINE_PLUS_COST_CRITIC"
SAFE_RL_COST_PROTOCOL_ID = "case69_safe_rl_cost_critic_v1_development"
R0_COST_VALUE_ARCHITECTURE = "R0_CURRENT_RESIDUAL"
R1_COST_VALUE_ARCHITECTURE = "R1_RESIDUAL_FREE_COST_VALUE"
SUPPORTED_COST_VALUE_ARCHITECTURES = (
    R0_COST_VALUE_ARCHITECTURE,
    R1_COST_VALUE_ARCHITECTURE,
)


def validate_cost_value_architecture(value: str) -> str:
    architecture = str(value).strip()
    if architecture not in SUPPORTED_COST_VALUE_ARCHITECTURES:
        raise ValueError(f"unsupported Cost value architecture: {architecture!r}")
    return architecture


def safe_rl_protocol_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "protocols"
        / "safe_rl_cost_critic_v1_protocol.json"
    )


def safe_rl_protocol_sha256() -> str:
    return hashlib.sha256(safe_rl_protocol_path().read_bytes()).hexdigest()


def load_safe_rl_protocol() -> dict[str, object]:
    payload = json.loads(safe_rl_protocol_path().read_text(encoding="utf-8"))
    if payload.get("protocol_id") != SAFE_RL_COST_PROTOCOL_ID:
        raise ValueError("Safe RL protocol identity mismatch")
    return payload


def validate_cost_critic_mode_config(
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
    portable_device_runtime: bool = False,
) -> dict[str, object]:
    """Validate the development-only cost-model stage without implicit fallback."""

    stage_value = canonical_safe_rl_stage(stage, allow_legacy_aliases=True)
    protocol_value = str(protocol_id).strip()
    hash_value = str(protocol_hash).strip().lower()
    if not bool(enabled):
        if stage_value != SAFE_RL_STAGE_BASELINE or protocol_value or hash_value:
            raise ValueError("Safe RL is disabled but safety-specific identity was supplied")
        return {
            "safe_rl_enabled": False,
            "safe_rl_stage": SAFE_RL_STAGE_BASELINE,
            "safe_rl_protocol_id": "",
            "safe_rl_protocol_hash": "",
        }

    if stage_value != COST_CRITIC_ONLY_STAGE:
        raise ValueError(
            f"safe_rl_stage must be {COST_CRITIC_ONLY_STAGE!r} when enabled"
        )
    if protocol_value != SAFE_RL_COST_PROTOCOL_ID:
        raise ValueError("safe_rl_protocol_id is missing or unsupported")
    expected_hash = safe_rl_protocol_sha256()
    if hash_value != expected_hash:
        raise ValueError("safe_rl_protocol_hash is missing or does not match")
    if str(case_name) != "69":
        raise ValueError("cost_critic_only is restricted to case69")
    if str(topology_mode).lower() != "static":
        raise ValueError("cost_critic_only V1 is restricted to static topology")
    if str(action_protocol).lower() != "reactive_only_vvc":
        raise ValueError("cost_critic_only requires reactive_only_vvc")
    if str(safety_mode).lower() != "metrics":
        raise ValueError("cost_critic_only requires safety_mode=metrics")
    require_compatible_device(device, portable=portable_device_runtime, context="cost_critic_only")

    payload = load_safe_rl_protocol()
    if payload.get("scientific_stage") != "COST_MODEL_ONLY":
        raise ValueError("safe protocol scientific stage mismatch")
    if payload.get("constraint_enabled") is not False:
        raise ValueError("cost-model-only protocol must not enable a constraint")
    if payload.get("formal_d_value") is not None:
        raise ValueError("formal safety budget must remain unselected")
    if payload.get("formal_seeds_selected") is not False:
        raise ValueError("formal seeds must remain unselected")
    if payload.get("formal_training_started") is not False:
        raise ValueError("formal training must remain disabled")
    return {
        "safe_rl_enabled": True,
        "safe_rl_stage": COST_CRITIC_ONLY_STAGE,
        "safe_rl_protocol_id": protocol_value,
        "safe_rl_protocol_hash": hash_value,
        "safe_rl_schema_version": SAFE_RL_SCHEMA_VERSION,
        "method_identity": COST_CRITIC_ONLY_METHOD_ID,
    }


class LocalCostCritic(nn.Module):
    """Local cost-value component with no parameters shared with reward critics."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        *,
        cost_value_architecture: str = R0_COST_VALUE_ARCHITECTURE,
        time_context_enabled: bool = False,
        time_context_definition: str = NO_TIME_CONTEXT,
    ):
        super().__init__()
        self.cost_value_architecture = validate_cost_value_architecture(
            cost_value_architecture
        )
        self.time_context_enabled = bool(time_context_enabled)
        self.time_context_definition = str(time_context_definition)
        CostValueSpec(
            time_context_enabled=self.time_context_enabled,
            time_context_definition=self.time_context_definition,
        ).validated()
        context_dim = 1 if self.time_context_enabled else 0
        self.l1 = nn.Linear(
            int(state_dim) + int(action_dim) + context_dim,
            int(hidden_dim),
        )
        self.l2 = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.l3 = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.mix_component = nn.Linear(int(hidden_dim), 1)
        self.local_residual = nn.Linear(int(hidden_dim), 1)
        self.apply(weights_init_)
        if self.cost_value_architecture == R1_COST_VALUE_ARCHITECTURE:
            # Consume the same initialization stream as R0, then unregister the
            # prohibited head so shared R1 parameters remain directly comparable.
            self.local_residual = None

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        time_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = validate_time_context_tensor(
            time_context,
            enabled=self.time_context_enabled,
            batch_size=state.shape[0],
        )
        values = [state, action]
        if context is not None:
            values.append(context.to(dtype=state.dtype, device=state.device))
        value = torch.cat(values, dim=1)
        value = F.relu(self.l1(value))
        value = F.relu(self.l2(value))
        value = F.relu(self.l3(value))
        mix_value = self.mix_component(value)
        residual = (
            self.local_residual(value)
            if self.local_residual is not None
            else torch.zeros_like(mix_value)
        )
        return mix_value, residual


def cost_architecture_from_critics(
    critics: Sequence[nn.Module],
) -> str:
    if not critics:
        raise ValueError("Cost Critic collection must not be empty")
    identities = {
        validate_cost_value_architecture(
            getattr(critic, "cost_value_architecture", R0_COST_VALUE_ARCHITECTURE)
        )
        for critic in critics
    }
    if len(identities) != 1:
        raise ValueError("Cost Critics have mixed architecture identities")
    return next(iter(identities))


def cost_time_context_from_critics(
    critics: Sequence[nn.Module],
) -> tuple[bool, str]:
    if not critics:
        raise ValueError("Cost Critic collection must not be empty")
    identities = {
        (
            bool(getattr(critic, "time_context_enabled", False)),
            str(getattr(critic, "time_context_definition", NO_TIME_CONTEXT)),
        )
        for critic in critics
    }
    if len(identities) != 1:
        raise ValueError("Cost Critics have mixed time-context identities")
    enabled, definition = next(iter(identities))
    CostValueSpec(
        time_context_enabled=enabled,
        time_context_definition=definition,
    ).validated()
    return enabled, definition


def joint_cost_from_components(
    *,
    mixer: nn.Module,
    mix_values: Sequence[torch.Tensor],
    residuals: Sequence[torch.Tensor],
    node_features: torch.Tensor | None,
    cost_value_architecture: str,
) -> torch.Tensor:
    architecture = validate_cost_value_architecture(cost_value_architecture)
    if not mix_values or len(mix_values) != len(residuals):
        raise ValueError("Cost mix/residual components are empty or misaligned")
    mixed = mixer(
        torch.cat(list(mix_values), dim=1),
        ctx=None,
        node_feat=node_features,
    )
    if architecture == R0_COST_VALUE_ARCHITECTURE:
        return mixed + sum(residuals)
    return mixed


def cost_bellman_target(
    safety_cost: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    next_joint_cost: torch.Tensor,
) -> torch.Tensor:
    """Build a pure physical-cost target with no entropy contribution."""

    if safety_cost.ndim != 2 or safety_cost.shape[1] != 1:
        raise ValueError("safety_cost must have shape [B, 1]")
    if done.shape != safety_cost.shape or next_joint_cost.shape != safety_cost.shape:
        raise ValueError("done and next_joint_cost must match safety_cost shape")
    discount = float(gamma)
    if not np.isfinite(discount) or not 0.0 <= discount <= 1.0:
        raise ValueError("gamma must be finite and within [0, 1]")
    if not torch.isfinite(safety_cost).all() or torch.any(safety_cost < 0.0):
        raise ValueError("safety_cost must be finite and nonnegative")
    if not torch.isfinite(done).all() or not torch.isfinite(next_joint_cost).all():
        raise ValueError("cost target inputs must be finite")
    return (
        safety_cost.detach()
        + discount * (1.0 - done.detach()) * next_joint_cost.detach()
    )


def _joint_cost_value(
    critics: Sequence[LocalCostCritic],
    mixer: nn.Module,
    states: Sequence[torch.Tensor],
    actions: Sequence[torch.Tensor],
    node_features: torch.Tensor | None,
    time_context: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (len(critics) == len(states) == len(actions)):
        raise ValueError("cost critic, state, and action counts must match")
    mix_values = []
    residuals = []
    for critic, state, action in zip(critics, states, actions):
        mix_value, residual = critic(state, action, time_context)
        mix_values.append(mix_value)
        residuals.append(residual)
    return joint_cost_from_components(
        mixer=mixer,
        mix_values=mix_values,
        residuals=residuals,
        node_features=node_features,
        cost_value_architecture=cost_architecture_from_critics(critics),
    )


def cost_value_update(
    *,
    cost_critics: Sequence[LocalCostCritic],
    target_cost_critics: Sequence[LocalCostCritic],
    cost_mixer: nn.Module,
    target_cost_mixer: nn.Module,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
    current_states: Sequence[torch.Tensor],
    next_target_states: Sequence[torch.Tensor],
    actions: Sequence[torch.Tensor],
    next_actions: Sequence[torch.Tensor],
    safety_cost: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    node_features: torch.Tensor | None,
    next_node_features: torch.Tensor | None,
    current_time_context: torch.Tensor | None = None,
    next_time_context: torch.Tensor | None = None,
    cost_target_type: str = ONE_STEP_TD,
    n_step_horizon: int = 1,
    empirical_cost_return: torch.Tensor | None = None,
    bootstrap_done: torch.Tensor | None = None,
    bootstrap_discount: torch.Tensor | None = None,
    grad_clip: float = 0.0,
) -> dict[str, object]:
    """Run one isolated Cost Critic update.

    Inputs are detached at this boundary, so upstream Bus-GCN and Actor graphs
    cannot receive cost gradients. RNG state is restored after the update so
    cost-only dropout cannot perturb the baseline Actor sampling stream.
    """

    if len(cost_critics) != len(cost_critic_optimizers):
        raise ValueError("each local Cost Critic requires one optimizer")
    states = [item.detach() for item in current_states]
    target_states = [item.detach() for item in next_target_states]
    replay_actions = [item.detach() for item in actions]
    policy_actions = [item.detach() for item in next_actions]
    node_current = None if node_features is None else node_features.detach()
    node_next = None if next_node_features is None else next_node_features.detach()
    value_spec = CostValueSpec(
        time_context_enabled=cost_time_context_from_critics(cost_critics)[0],
        time_context_definition=cost_time_context_from_critics(cost_critics)[1],
        cost_target_type=cost_target_type,
        n_step_horizon=n_step_horizon,
    ).validated()

    with fork_device_rng(states[0].device):
        with torch.no_grad():
            next_joint = _joint_cost_value(
                target_cost_critics,
                target_cost_mixer,
                target_states,
                policy_actions,
                node_next,
                next_time_context,
            )
            if value_spec.cost_target_type == ONE_STEP_TD:
                target = cost_bellman_target(
                    safety_cost,
                    done,
                    gamma,
                    next_joint,
                )
                empirical_component = safety_cost.detach()
                bootstrap_mask = done.detach()
                discount_component = torch.full_like(safety_cost, float(gamma))
            elif value_spec.cost_target_type == N_STEP_TD:
                if empirical_cost_return is None or bootstrap_done is None or bootstrap_discount is None:
                    raise ValueError("n-step Cost update requires complete target components")
                target = finite_horizon_td_target(
                    empirical_cost_return,
                    bootstrap_done,
                    bootstrap_discount,
                    next_joint,
                )
                empirical_component = empirical_cost_return.detach()
                bootstrap_mask = bootstrap_done.detach()
                discount_component = bootstrap_discount.detach()
            else:  # validated above
                raise AssertionError(value_spec.cost_target_type)

        prediction = _joint_cost_value(
            cost_critics,
            cost_mixer,
            states,
            replay_actions,
            node_current,
            current_time_context,
        )
        loss = F.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Cost Critic loss is nonfinite")

        if cost_mixer_optimizer is not None:
            cost_mixer_optimizer.zero_grad(set_to_none=True)
        for optimizer in cost_critic_optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip = float(grad_clip)
        if clip > 0.0:
            torch.nn.utils.clip_grad_norm_(cost_mixer.parameters(), clip)
            for critic in cost_critics:
                torch.nn.utils.clip_grad_norm_(critic.parameters(), clip)
        if cost_mixer_optimizer is not None:
            cost_mixer_optimizer.step()
        for optimizer in cost_critic_optimizers:
            optimizer.step()

    return {
        "loss": float(loss.detach().cpu().item()),
        "joint_cost_q_pred": prediction.detach(),
        "joint_cost_q_target": target.detach(),
        "mean_predicted_cost_return": float(prediction.detach().mean().cpu().item()),
        "mean_target_cost_return": float(target.detach().mean().cpu().item()),
        "cost_value_identity": value_spec.identity,
        "empirical_cost_return": empirical_component.detach(),
        "bootstrap_done": bootstrap_mask.detach(),
        "bootstrap_discount": discount_component.detach(),
        "bootstrap_component": (
            discount_component.detach()
            * (1.0 - bootstrap_mask.detach())
            * next_joint.detach()
        ),
    }


def cost_optimizer_parameter_ids(
    cost_critic_optimizers: Iterable[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
) -> set[int]:
    result: set[int] = set()
    for optimizer in [*cost_critic_optimizers, cost_mixer_optimizer]:
        if optimizer is None:
            continue
        for group in optimizer.param_groups:
            result.update(id(parameter) for parameter in group["params"])
    return result


_COST_CHECKPOINT_KEYS = (
    "safe_rl_protocol_id",
    "safe_rl_protocol_hash",
    "method_identity",
    "cost_critics",
    "target_cost_critics",
    "cost_mixer",
    "target_cost_mixer",
    "cost_critic_optimizers",
    "cost_mixer_optimizer",
)


def build_cost_critic_checkpoint_state(
    cost_critics: Sequence[LocalCostCritic],
    target_cost_critics: Sequence[LocalCostCritic],
    cost_mixer: nn.Module,
    target_cost_mixer: nn.Module,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
    *,
    cost_update_count: int,
    cost_target_type: str = ONE_STEP_TD,
    n_step_horizon: int = 1,
) -> dict[str, object]:
    architecture = cost_architecture_from_critics(cost_critics)
    target_architecture = cost_architecture_from_critics(target_cost_critics)
    if target_architecture != architecture:
        raise ValueError("online/target Cost architecture identity mismatch")
    time_enabled, time_definition = cost_time_context_from_critics(cost_critics)
    if cost_time_context_from_critics(target_cost_critics) != (
        time_enabled,
        time_definition,
    ):
        raise ValueError("online/target Cost time-context identity mismatch")
    value_spec = CostValueSpec(
        time_context_enabled=time_enabled,
        time_context_definition=time_definition,
        cost_target_type=cost_target_type,
        n_step_horizon=n_step_horizon,
    ).validated()
    return {
        "safe_rl_schema_version": SAFE_RL_SCHEMA_VERSION,
        "safe_rl_enabled": True,
        "safe_rl_stage": COST_CRITIC_ONLY_STAGE,
        "safe_rl_protocol_id": SAFE_RL_COST_PROTOCOL_ID,
        "safe_rl_protocol_hash": safe_rl_protocol_sha256(),
        "method_identity": COST_CRITIC_ONLY_METHOD_ID,
        "cost_value_architecture": architecture,
        "cost_value_identity": value_spec.identity,
        "time_context_enabled": time_enabled,
        "time_context_definition": time_definition,
        "cost_target_type": value_spec.cost_target_type,
        "n_step_horizon": value_spec.n_step_horizon,
        "cost_critics": [item.state_dict() for item in cost_critics],
        "target_cost_critics": [item.state_dict() for item in target_cost_critics],
        "cost_mixer": cost_mixer.state_dict(),
        "target_cost_mixer": target_cost_mixer.state_dict(),
        "cost_critic_optimizers": [
            item.state_dict() for item in cost_critic_optimizers
        ],
        "cost_mixer_optimizer": (
            None if cost_mixer_optimizer is None
            else cost_mixer_optimizer.state_dict()
        ),
        "cost_update_count": int(cost_update_count),
    }


def validate_cost_critic_checkpoint(
    payload: dict[str, object],
    *,
    require_resume: bool,
    expected_architecture: str = R0_COST_VALUE_ARCHITECTURE,
    expected_time_context_enabled: bool = False,
    expected_time_context_definition: str = NO_TIME_CONTEXT,
    expected_cost_target_type: str = ONE_STEP_TD,
    expected_n_step_horizon: int = 1,
) -> dict[str, object]:
    expected = validate_cost_value_architecture(expected_architecture)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    if not bool(payload.get("safe_rl_enabled", False)):
        if require_resume:
            raise ValueError("cost_critic_only resume requires a complete safe checkpoint")
        return {
            "checkpoint_stage": "baseline",
            "fresh_cost_path_required": True,
        }
    if payload.get("safe_rl_stage") != COST_CRITIC_ONLY_STAGE:
        raise ValueError("safe checkpoint stage is not cost_critic_only")
    if payload.get("safe_rl_schema_version") != SAFE_RL_SCHEMA_VERSION:
        raise ValueError("safe_rl_schema_version mismatch")
    for key in _COST_CHECKPOINT_KEYS:
        if key not in payload:
            raise ValueError(f"safe checkpoint is missing {key}")
    if "cost_update_count" not in payload:
        raise ValueError("safe checkpoint is missing cost_update_count")
    if payload.get("safe_rl_protocol_id") != SAFE_RL_COST_PROTOCOL_ID:
        raise ValueError("safe checkpoint protocol identity mismatch")
    if payload.get("safe_rl_protocol_hash") != safe_rl_protocol_sha256():
        raise ValueError("safe checkpoint protocol hash mismatch")
    if payload.get("method_identity") != COST_CRITIC_ONLY_METHOD_ID:
        raise ValueError("safe checkpoint method identity mismatch")
    observed = payload.get(
        "cost_value_architecture", R0_COST_VALUE_ARCHITECTURE
    )
    observed = validate_cost_value_architecture(observed)
    if observed != expected:
        raise ValueError(
            f"Cost architecture checkpoint mismatch: {observed} != {expected}"
        )
    expected_spec = CostValueSpec(
        time_context_enabled=expected_time_context_enabled,
        time_context_definition=expected_time_context_definition,
        cost_target_type=expected_cost_target_type,
        n_step_horizon=expected_n_step_horizon,
    ).validated()
    observed_spec = CostValueSpec(
        time_context_enabled=bool(payload.get("time_context_enabled", False)),
        time_context_definition=str(
            payload.get("time_context_definition", NO_TIME_CONTEXT)
        ),
        cost_target_type=str(payload.get("cost_target_type", ONE_STEP_TD)),
        n_step_horizon=int(payload.get("n_step_horizon", 1)),
    ).validated()
    if observed_spec != expected_spec:
        raise ValueError(
            f"Cost value checkpoint mismatch: {observed_spec.identity} != "
            f"{expected_spec.identity}"
        )
    return {
        "checkpoint_stage": COST_CRITIC_ONLY_STAGE,
        "fresh_cost_path_required": False,
        "cost_value_architecture": observed,
        "cost_value_identity": observed_spec.identity,
        "time_context_enabled": observed_spec.time_context_enabled,
        "time_context_definition": observed_spec.time_context_definition,
        "cost_target_type": observed_spec.cost_target_type,
        "n_step_horizon": observed_spec.n_step_horizon,
        "legacy_r0_identity_inferred": "cost_value_architecture" not in payload,
    }


def load_cost_critic_checkpoint_state(
    payload: dict[str, object],
    cost_critics: Sequence[LocalCostCritic],
    target_cost_critics: Sequence[LocalCostCritic],
    cost_mixer: nn.Module,
    target_cost_mixer: nn.Module,
    cost_critic_optimizers: Sequence[torch.optim.Optimizer],
    cost_mixer_optimizer: torch.optim.Optimizer | None,
) -> int:
    expected_architecture = cost_architecture_from_critics(cost_critics)
    if cost_architecture_from_critics(target_cost_critics) != expected_architecture:
        raise ValueError("online/target Cost architecture identity mismatch")
    time_enabled, time_definition = cost_time_context_from_critics(cost_critics)
    validate_cost_critic_checkpoint(
        payload,
        require_resume=True,
        expected_architecture=expected_architecture,
        expected_time_context_enabled=time_enabled,
        expected_time_context_definition=time_definition,
        expected_cost_target_type=str(payload.get("cost_target_type", ONE_STEP_TD)),
        expected_n_step_horizon=int(payload.get("n_step_horizon", 1)),
    )
    groups = (
        ("cost_critics", cost_critics),
        ("target_cost_critics", target_cost_critics),
        ("cost_critic_optimizers", cost_critic_optimizers),
    )
    for key, objects in groups:
        states = payload[key]
        if not isinstance(states, list) or len(states) != len(objects):
            raise ValueError(f"safe checkpoint {key} count mismatch")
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
