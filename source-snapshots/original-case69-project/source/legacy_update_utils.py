"""Small update-order and diagnostic helpers for the September SAC architecture.

These helpers do not change the c/e value decomposition, actor networks, or
federation rule.  Diagnostics differentiate the actual minimized Actor loss;
they neither populate ``Parameter.grad`` nor draw additional random samples.
"""

from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch
from torch import nn


LEGACY_ALPHA_MIN = math.exp(-3.0)


def _module_list(modules):
    if modules is None:
        return []
    if isinstance(modules, nn.Module):
        return [modules]
    return [module for module in modules if module is not None]


@contextmanager
def deterministic_modules(modules):
    """Temporarily evaluate the full graph, preserving all child mode flags."""
    roots = _module_list(modules)
    children = dict.fromkeys(child for root in roots for child in root.modules())
    original_modes = [(child, child.training) for child in children]
    try:
        for root in roots:
            root.eval()
        yield
    finally:
        # Calling root.train(flag) here would overwrite deliberately mixed
        # train/eval states in its children. Restore each saved flag exactly.
        for child, was_training in original_modes:
            child.training = was_training


@contextmanager
def frozen_evaluating_modules(modules):
    """Keep action gradients while freezing value parameters and DropEdge."""
    roots = _module_list(modules)
    parameters = list(dict.fromkeys(
        parameter for module in roots for parameter in module.parameters()
    ))
    original_requires_grad = [parameter.requires_grad for parameter in parameters]
    with deterministic_modules(roots):
        try:
            for parameter in parameters:
                parameter.requires_grad_(False)
            yield
        finally:
            for parameter, required in zip(parameters, original_requires_grad):
                parameter.requires_grad_(required)


def prepare_target_modules(modules):
    """Targets use the full graph and are updated only by hard/Polyak copies."""
    for module in _module_list(modules):
        module.eval()
        module.requires_grad_(False)
        for parameter in module.parameters():
            parameter.grad = None


def refresh_actor_observations(obs_list, bus_encoders, compute_embeddings):
    """Re-encode the batch after the reward Critic/Encoder optimizer steps."""
    if bus_encoders is None:
        return [observation.detach() for observation in obs_list]
    with deterministic_modules(bus_encoders), torch.no_grad():
        embeddings = compute_embeddings(bus_encoders, obs_list, detach=True)
        if len(embeddings) != len(obs_list):
            raise ValueError("encoder embedding and observation counts must match")
        return [
            torch.cat([observation.detach(), embedding.detach()], dim=1)
            for observation, embedding in zip(obs_list, embeddings)
        ]


def replay_critic_reference(critics, states, actions):
    """Fresh post-update c components, retaining the replay-other-action rule."""
    if not (len(critics) == len(states) == len(actions)):
        raise ValueError("critic, state, and replay-action counts must match")
    with deterministic_modules(critics), torch.no_grad():
        return [
            critic(state, action)[0].detach()
            for critic, state, action in zip(critics, states, actions)
        ]


def detached_temperature(alpha, reference_tensor):
    """Give the auto- and fixed-temperature paths the same Tensor interface."""
    value = torch.as_tensor(
        alpha, dtype=reference_tensor.dtype, device=reference_tensor.device
    ).detach()
    if value.numel() != 1:
        raise ValueError("SAC temperature must be scalar")
    return value


def clamp_log_alpha_(log_alpha, minimum=LEGACY_ALPHA_MIN):
    """Apply a configurable floor; zero explicitly disables the lower bound."""
    minimum = float(minimum)
    if not math.isfinite(minimum) or minimum < 0.0:
        raise ValueError("alpha minimum must be finite and nonnegative")
    if minimum > 0.0:
        with torch.no_grad():
            log_alpha.clamp_(min=math.log(minimum))


def cosine_lr_floor(base_lr, floor_ratio=None):
    """Preserve each legacy eta_min when no independent floor is requested."""
    base_lr = float(base_lr)
    ratio = 0.01 if floor_ratio is None else float(floor_ratio)
    if not math.isfinite(base_lr) or base_lr < 0.0:
        raise ValueError("base learning rate must be finite and nonnegative")
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError("learning-rate floor ratio must be between zero and one")
    return base_lr * ratio


class _CosineFloorMultiplier:
    """Serializable LambdaLR callable shared by all parameter groups."""

    def __init__(self, epochs, floor_ratio):
        self.epochs = int(epochs)
        self.floor_ratio = float(floor_ratio)

    def __call__(self, epoch):
        return self.floor_ratio + (1.0 - self.floor_ratio) * (
            1.0 + math.cos(math.pi * float(epoch) / self.epochs)
        ) / 2.0


def build_cosine_scheduler(optimizer, *, epochs, legacy_eta_min, floor_ratio=None):
    """Keep the legacy absolute floor, or explicitly opt into group-wise floors.

    With ``floor_ratio=None`` this returns the unchanged CosineAnnealingLR.
    An explicit ratio multiplies each group's own initial LR, so slower GAT/gate
    groups cannot be raised above their initial LR by a common absolute floor.
    The callable's configuration is included in LambdaLR's state_dict.
    """
    if int(epochs) != epochs or int(epochs) <= 0:
        raise ValueError("cosine schedule epochs must be a positive integer")
    if floor_ratio is None:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(epochs), eta_min=float(legacy_eta_min)
        )
    ratio = cosine_lr_floor(1.0, floor_ratio)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_CosineFloorMultiplier(epochs, ratio)
    )


def actor_gradient_statistics(
    actor, *, reward_q_loss, entropy_loss, safety_loss=None, actions
):
    """Sample pre-clip component gradients without changing backward/Adam state.

    ``reward_q_loss`` is -Q, ``entropy_loss`` is alpha*log_pi, and
    ``safety_loss`` includes its current lambda/eta multiplier. A negative cosine
    therefore denotes opposing contributions to the minimized Actor objective.
    """
    parameters = tuple(parameter for parameter in actor.parameters() if parameter.requires_grad)
    losses = {
        "reward_q": reward_q_loss,
        "entropy": entropy_loss,
        "safety": safety_loss,
    }
    gradients = {}
    norms = {}
    result = {}
    for name, loss in losses.items():
        if loss is None or not loss.requires_grad or not parameters:
            values = (None,) * len(parameters)
        else:
            values = torch.autograd.grad(
                loss.mean(), parameters, retain_graph=True, allow_unused=True
            )
        gradients[name] = tuple(None if value is None else value.detach() for value in values)
        squared = sum(float(value.square().sum().cpu().item()) for value in values if value is not None)
        norms[name] = math.sqrt(max(0.0, squared))
        result[f"{name}_gradient_norm"] = norms[name]
        result[f"{name}_loss"] = 0.0 if loss is None else float(loss.detach().mean().cpu().item())

    for left, right in (("reward_q", "entropy"), ("reward_q", "safety"), ("entropy", "safety")):
        denominator = norms[left] * norms[right]
        if denominator == 0.0:
            cosine = None
        else:
            dot = sum(
                float((left_grad * right_grad).sum().cpu().item())
                for left_grad, right_grad in zip(gradients[left], gradients[right])
                if left_grad is not None and right_grad is not None
            )
            cosine = max(-1.0, min(1.0, dot / denominator))
        result[f"{left}_{right}_cosine"] = cosine

    total_squared = 0.0
    for values in zip(*gradients.values()):
        present = [value for value in values if value is not None]
        if present:
            total_squared += float(sum(present).square().sum().cpu().item())
    result["total_gradient_norm"] = math.sqrt(max(0.0, total_squared))
    result["safety_to_reward_gradient_ratio"] = (
        norms["safety"] / norms["reward_q"] if norms["reward_q"] > 0.0 else None
    )
    detached_actions = actions.detach()
    result["action_saturation_fraction"] = (
        float((detached_actions.abs() >= 0.98).float().mean().cpu().item())
        if detached_actions.numel() else 0.0
    )
    result["action_mean_abs"] = (
        float(detached_actions.abs().mean().cpu().item()) if detached_actions.numel() else 0.0
    )
    return result


def parameter_update_norm(before, parameters):
    """L2 norm of the actual optimizer update, sampled only with diagnostics."""
    parameters = tuple(parameters)
    if len(before) != len(parameters):
        raise ValueError("parameter snapshot count changed during Actor update")
    squared = sum(
        float((parameter.detach() - old).square().sum().cpu().item())
        for old, parameter in zip(before, parameters)
    )
    return math.sqrt(max(0.0, squared))


def append_actor_gradient_record(path, record, tb_logger=None):
    """Append one compact record per Actor on the sampled optimization step."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    if tb_logger is not None:
        prefix = f"actor_gradients/agent_{int(record['actor'])}"
        for key, value in record["statistics"].items():
            if value is not None:
                tb_logger.add_scalar(f"{prefix}/{key}", value, int(record["global_step"]))
