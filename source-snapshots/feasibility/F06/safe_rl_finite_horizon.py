"""Identity and time-context primitives for Goal04E Cost values."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


NO_TIME_CONTEXT = "NONE"
EPISODE_POSITION_TAU = "EPISODE_POSITION_TAU"
ONE_STEP_TD = "1STEP_TD"
N_STEP_TD = "NSTEP_TD"


def finite_horizon_td_target(
    empirical_cost_return: torch.Tensor,
    bootstrap_done: torch.Tensor,
    bootstrap_discount: torch.Tensor,
    bootstrap_cost_value: torch.Tensor,
) -> torch.Tensor:
    """Combine an empirical finite-horizon prefix with its bootstrap value."""

    shape = empirical_cost_return.shape
    if empirical_cost_return.ndim != 2 or shape[1] != 1:
        raise ValueError("empirical_cost_return must have shape [B, 1]")
    for name, value in (
        ("bootstrap_done", bootstrap_done),
        ("bootstrap_discount", bootstrap_discount),
        ("bootstrap_cost_value", bootstrap_cost_value),
    ):
        if value.shape != shape:
            raise ValueError(f"{name} must match empirical return shape")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite")
    if not torch.isfinite(empirical_cost_return).all() or torch.any(empirical_cost_return < 0.0):
        raise ValueError("empirical Cost return must be finite and nonnegative")
    if torch.any(bootstrap_discount < 0.0) or torch.any(bootstrap_discount > 1.0):
        raise ValueError("bootstrap discount must be within [0, 1]")
    return (
        empirical_cost_return.detach()
        + bootstrap_discount.detach()
        * (1.0 - bootstrap_done.detach())
        * bootstrap_cost_value.detach()
    )


def normalized_episode_position(
    timestep: int | np.ndarray | torch.Tensor,
    episode_length: int,
):
    """Return tau=t/(T-1) without exposing future profile values."""

    length = int(episode_length)
    if length < 2:
        raise ValueError("episode_length must be at least 2")
    if torch.is_tensor(timestep):
        value = timestep.to(dtype=torch.float32)
        if torch.any(value < 0) or torch.any(value > length - 1):
            raise ValueError("timestep is outside the episode")
        return value / float(length - 1)
    value = np.asarray(timestep)
    if np.any(value < 0) or np.any(value > length - 1):
        raise ValueError("timestep is outside the episode")
    result = value.astype(np.float32) / np.float32(length - 1)
    return float(result) if result.ndim == 0 else result


@dataclass(frozen=True)
class CostValueSpec:
    time_context_enabled: bool = False
    time_context_definition: str = NO_TIME_CONTEXT
    cost_target_type: str = ONE_STEP_TD
    n_step_horizon: int = 1

    def validated(self) -> "CostValueSpec":
        enabled = bool(self.time_context_enabled)
        definition = str(self.time_context_definition)
        if enabled and definition != EPISODE_POSITION_TAU:
            raise ValueError("enabled Cost time context must be EPISODE_POSITION_TAU")
        if not enabled and definition != NO_TIME_CONTEXT:
            raise ValueError("disabled Cost time context must use NONE identity")
        target = str(self.cost_target_type)
        horizon = int(self.n_step_horizon)
        if target == ONE_STEP_TD and horizon != 1:
            raise ValueError("1-step Cost target requires n_step_horizon=1")
        if target == N_STEP_TD and horizon <= 1:
            raise ValueError("n-step Cost target requires n_step_horizon>1")
        if target not in (ONE_STEP_TD, N_STEP_TD):
            raise ValueError(f"unsupported Cost target type: {target!r}")
        return self

    @property
    def identity(self) -> str:
        self.validated()
        observation = "TIME_AWARE" if self.time_context_enabled else "TIME_BLIND"
        target = "1STEP" if self.cost_target_type == ONE_STEP_TD else f"NSTEP_{self.n_step_horizon}"
        return f"{observation}_{target}"


def validate_time_context_tensor(
    context: torch.Tensor | None,
    *,
    enabled: bool,
    batch_size: int,
) -> torch.Tensor | None:
    if not enabled:
        if context is not None:
            raise ValueError("time context was supplied to a time-blind Cost Critic")
        return None
    if context is None:
        raise ValueError("time-aware Cost Critic requires episode-position context")
    if context.ndim == 1:
        context = context.reshape(-1, 1)
    if context.shape != (int(batch_size), 1):
        raise ValueError("Cost time context must have shape [B, 1]")
    if not torch.isfinite(context).all() or torch.any(context < 0.0) or torch.any(context > 1.0):
        raise ValueError("Cost time context must be finite and within [0, 1]")
    return context
