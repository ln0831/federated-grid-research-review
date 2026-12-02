"""Round 3 learning mechanisms over the September CI/EI training loop.

All functions operate on the real Torch modules.  The experiment profile owns
the public configuration; this module owns the corresponding numerical work.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

from dynamic_actor_federation import SHARED_ACTOR_KEYS, capture_shared_actor_state
from dynamic_actor_runtime import DynamicActorFederationController
from execution_device import fork_device_rng
from safe_rl_cost_critic import LocalCostCritic


def validated_config(value):
    config = dict(value or {})
    defaults = {
        "federation_mode": "none", "federation_step": 0.1,
        "proximal_mu": 0.001, "graph_mode": "original",
        "safety_mode": "off", "fixed_lambda": 10.0,
        "entropy_mode": "shared", "cost_encoder_hidden_dim": 64,
    }
    unknown = set(config) - set(defaults)
    if unknown:
        raise ValueError("Unknown Round3 mechanism options: " + repr(sorted(unknown)))
    config = {**defaults, **config}
    allowed = {
        "federation_mode": {"none", "original", "small_step", "proximal"},
        "graph_mode": {"original", "fixed_electrical", "boundary_mlp", "boundary_gat"},
        "safety_mode": {"off", "lagrangian", "fixed", "independent_encoder"},
        "entropy_mode": {"shared", "per_region"},
    }
    for key, options in allowed.items():
        if config[key] not in options:
            raise ValueError(f"Unsupported {key}: {config[key]!r}")
    for key in ("federation_step", "proximal_mu", "fixed_lambda"):
        if isinstance(config[key], bool) or not math.isfinite(float(config[key])):
            raise ValueError(f"{key} must be a finite number")
        config[key] = float(config[key])
    if not 0.0 < config["federation_step"] <= 1.0:
        raise ValueError("federation_step must be in (0,1]")
    if config["proximal_mu"] <= 0.0 or config["fixed_lambda"] < 0.0:
        raise ValueError("proximal_mu must be positive and fixed_lambda nonnegative")
    if type(config["cost_encoder_hidden_dim"]) is not int or config["cost_encoder_hidden_dim"] <= 0:
        raise ValueError("cost_encoder_hidden_dim must be a positive integer")
    return config


def apply_round3_options(opts):
    """Resolve new mechanisms after the legacy recipe has been parsed.

    Idempotent, so the profile can apply this before emitting effective options
    and the entrypoint can assert it again before constructing any modules.
    """
    config = validated_config(getattr(opts, "r3_config", None))
    opts.r3_config = config
    safety = config["safety_mode"]
    if safety != "off" and not bool(getattr(opts, "safe_rl_enabled", False)):
        raise ValueError("Round3 safety requires the matched Cost-on base recipe")
    if safety == "fixed":
        opts.lagrangian_constrained = False
        opts.r2_fixed_penalty = True
        opts.r2_actor_safety_enabled = True
        opts.retune_actor_safety_enabled = True
        opts.safe_rl_stage = "cost_critic_only"
        opts.safe_rl_r2 = dict(opts.safe_rl_r2)
        opts.safe_rl_r2.update(policy_coupling="fixed_penalty", fixed_penalty_eta=config["fixed_lambda"],
                              safe_rl_stage="cost_critic_only", method_identity="ROUND3_FIXED_COST_PENALTY",
                              initial_lambda=None, lambda_lr=None, development_constraint_budget=None)
        opts.initial_lambda = None
        opts.lambda_lr = None
        opts.development_constraint_budget = None
        opts.safe_rl_method_identity = "ROUND3_FIXED_COST_PENALTY"
    elif safety in {"lagrangian", "independent_encoder"}:
        if not bool(getattr(opts, "lagrangian_constrained", False)):
            raise ValueError("Round3 Lagrangian variants require an active legacy S recipe")
        opts.r2_fixed_penalty = False
    elif bool(getattr(opts, "r2_actor_safety_enabled", False)):
        raise ValueError("safety_mode=off conflicts with an active Actor safety branch")
    if config["entropy_mode"] == "per_region" and not bool(opts.auto_alpha):
        raise ValueError("per_region entropy requires auto_alpha")
    if config["federation_mode"] in {"small_step", "proximal", "original"}:
        if not str(getattr(opts, "dynamic_actor_method", "")).strip() or opts.dynamic_actor_method == "control_none_local":
            raise ValueError("Round3 federation variant requires the registered F recipe")
    elif str(getattr(opts, "dynamic_actor_method", "")) not in {"", "control_none_local"}:
        raise ValueError("federation_mode=none conflicts with an active F recipe")
    return config


class IndependentCostCritic(nn.Module):
    """A local safety encoder trained only through the existing Cost TD loss.

    The incoming state retains the legacy [raw observation, reward embedding]
    shape.  Only the raw prefix is used here.  The reward embedding is ignored,
    and a private MLP produces a same-width safety embedding.  Therefore the
    Cost target, Actor safety gradient, and dual all use the same representation
    without adding any inference input or silently attaching gradients to Bus.
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256, *, raw_state_dim,
                 encoder_hidden_dim=64, **kwargs):
        super().__init__()
        self.raw_state_dim = int(raw_state_dim)
        self.embedding_dim = int(state_dim) - self.raw_state_dim
        if self.embedding_dim <= 0 or self.raw_state_dim <= 0:
            raise ValueError("Independent safety representation needs a raw prefix and Bus-width suffix")
        # Preserve the inner Cost initialization before adding encoder capacity.
        self.critic = LocalCostCritic(state_dim, action_dim, hidden_dim, **kwargs)
        # Additional representation capacity must not advance the initialization
        # stream for the next region's shared Cost-critic parameters.
        with fork_device_rng(torch.device("cpu")):
            self.encoder = nn.Sequential(
                nn.Linear(self.raw_state_dim, int(encoder_hidden_dim)), nn.ReLU(),
                nn.Linear(int(encoder_hidden_dim), self.embedding_dim), nn.Tanh(),
            )
        self.cost_value_architecture = self.critic.cost_value_architecture
        self.time_context_enabled = self.critic.time_context_enabled
        self.time_context_definition = self.critic.time_context_definition

    def forward(self, state, action, time_context=None):
        if state.ndim != 2 or state.shape[1] != self.raw_state_dim + self.embedding_dim:
            raise ValueError("Independent Cost observation shape changed")
        raw = state[:, :self.raw_state_dim]
        augmented = torch.cat((raw, self.encoder(raw)), dim=1)
        return self.critic(augmented, action, time_context=time_context)


def build_cost_critic(state_dim, action_dim, hidden_dim, *, raw_state_dim, config, **kwargs):
    if config["safety_mode"] == "independent_encoder":
        return IndependentCostCritic(
            state_dim, action_dim, hidden_dim, raw_state_dim=raw_state_dim,
            encoder_hidden_dim=config["cost_encoder_hidden_dim"], **kwargs)
    return LocalCostCritic(state_dim, action_dim, hidden_dim, **kwargs)


def entropy_targets(act_dims, ratio, *, per_region, device):
    dims = torch.as_tensor(act_dims, dtype=torch.float32, device=device)
    if dims.ndim != 1 or dims.numel() == 0 or torch.any(dims <= 0):
        raise ValueError("Positive action dimensions are required")
    targets = -dims * float(ratio)
    return targets if per_region else targets.mean().reshape(1)


def alpha_for_region(alpha, index):
    flat = alpha.reshape(-1)
    return flat[0] if flat.numel() == 1 else flat[int(index)]


def weighted_entropy(alpha, log_probabilities):
    """Joint target entropy, keeping the exact legacy shared-alpha ordering."""
    flat = alpha.reshape(-1)
    if flat.numel() == 1:
        return flat[0] * sum(log_probabilities)
    if flat.numel() != len(log_probabilities):
        raise ValueError("Temperature vector and agent count differ")
    return sum(flat[i] * value for i, value in enumerate(log_probabilities))


def temperature_loss(log_alpha, log_probability_means, targets):
    means = torch.stack(log_probability_means)
    flat = log_alpha.reshape(-1)
    if flat.numel() == 1:
        average = sum(log_probability_means) / len(log_probability_means)
        return -(flat * (average.detach() + targets.reshape(-1)[0])).mean()
    if means.shape != flat.shape or targets.shape != flat.shape:
        raise ValueError("Per-region entropy update shapes differ")
    # Sum, not mean: each scalar receives the same learning-rate convention as
    # an independent scalar optimizer.  Adam moments remain elementwise.
    return -(flat * (means.detach() + targets)).sum()


def proximal_shared_penalty(actor, reference, coefficient):
    parameters = dict(actor.named_parameters())
    if set(reference) != set(SHARED_ACTOR_KEYS):
        raise ValueError("Incomplete shared Actor reference")
    # A complete-state file loads on CPU. Move each restored/new reference once,
    # rather than transferring the shared matrices on every CUDA Actor update.
    for key in SHARED_ACTOR_KEYS:
        parameter = parameters[key]
        if reference[key].device != parameter.device or reference[key].dtype != parameter.dtype:
            reference[key] = reference[key].to(device=parameter.device, dtype=parameter.dtype)
    return 0.5 * float(coefficient) * sum(
        (parameters[key] - reference[key]).square().sum()
        for key in SHARED_ACTOR_KEYS
    )


class Round3FederationController(DynamicActorFederationController):
    """Preserve original weighting while changing how local actors absorb it.

    Additional attributes are tensors/scalars/dicts only, hence the inherited
    complete-state snapshot records them along with the original window.
    """
    def __init__(self, *, r3_config, **kwargs):
        config = validated_config(r3_config)
        original_alpha = float(kwargs["fed_alpha"])
        if config["federation_mode"] == "small_step":
            kwargs["fed_alpha"] = original_alpha * config["federation_step"]
        super().__init__(**kwargs)
        self.r3_mode = config["federation_mode"]
        self.r3_base_fed_alpha = original_alpha
        self.r3_step = config["federation_step"]
        self.r3_proximal_mu = config["proximal_mu"]
        self.r3_reference_shared = capture_shared_actor_state(self.actors)
        self.r3_reference_updates = 0
        self.r3_proximal_loss_calls = 0

    def reset_round3_reference(self):
        """Bind references after the common fresh-role initialization mapping."""
        if self.r3_reference_updates or self.r3_proximal_loss_calls:
            raise RuntimeError("Cannot reset an already used proximal reference")
        self.r3_reference_shared = capture_shared_actor_state(self.actors)
        self.window_start = capture_shared_actor_state(self.actors)

    def actor_penalty(self, index):
        if self.r3_mode != "proximal":
            return next(self.actors[int(index)].parameters()).new_zeros(())
        self.r3_proximal_loss_calls += 1
        return proximal_shared_penalty(
            self.actors[int(index)], self.r3_reference_shared[int(index)], self.r3_proximal_mu)

    def aggregate(self, *, epoch, trace_context):
        if self.r3_mode != "proximal":
            trace = super().aggregate(epoch=epoch, trace_context=trace_context)
            if trace is not None:
                trace.update(r3_federation_mode=self.r3_mode,
                             r3_base_fed_alpha=self.r3_base_fed_alpha,
                             r3_effective_fed_alpha=self.fed_alpha,
                             actor_parameters_applied=bool(trace["federation_applied"]))
            return trace
        if not self.enabled or int(epoch) % self.fed_round_every:
            return None
        # Compute a synchronized reference on shadow actors.  Real actor
        # parameters and optimizer moments are never overwritten, even briefly.
        real_actors, real_optimizers = self.actors, self.actor_optimizers
        current_shared = capture_shared_actor_state(real_actors)
        self.actors = copy.deepcopy(real_actors)
        self.actor_optimizers = [torch.optim.Adam(actor.parameters(), lr=0.0) for actor in self.actors]
        try:
            proposal_trace = super().aggregate(epoch=epoch, trace_context=trace_context)
            proposed_reference = capture_shared_actor_state(self.actors)
        finally:
            self.actors, self.actor_optimizers = real_actors, real_optimizers
            self.window_start = current_shared
        if proposal_trace["federation_applied"]:
            self.r3_reference_shared = proposed_reference
            self.r3_reference_updates += 1
        return {
            "schema_version": 3, "epoch": int(epoch),
            "r3_federation_mode": "proximal",
            "method_id": self.method_id,
            "federation_applied": False,
            "reference_updated": bool(proposal_trace["federation_applied"]),
            "actor_parameters_applied": False,
            "actor_optimizer_state_preserved": True,
            "actor_parameter_drift_l2": 0.0,
            "proximal_mu": self.r3_proximal_mu,
            "reference_updates": self.r3_reference_updates,
            "shared_actor_manifest": list(SHARED_ACTOR_KEYS),
            "reference_proposal": proposal_trace,
            **trace_context,
        }


def mechanism_state(opts, actors, cost_critics, controller, log_alpha):
    """Small human-readable evidence; weights live in the complete checkpoint."""
    return {
        "config": dict(opts.r3_config),
        "alpha_by_region": log_alpha.detach().exp().cpu().reshape(-1).tolist(),
        "actor_parameter_counts": [sum(p.numel() for p in a.parameters()) for a in actors],
        "cost_parameter_counts": [sum(p.numel() for p in c.parameters()) for c in cost_critics],
        "independent_safety_encoder_parameter_counts": [
            sum(p.numel() for p in c.encoder.parameters()) if isinstance(c, IndependentCostCritic) else 0
            for c in cost_critics],
        "proximal_reference_updates": int(getattr(controller, "r3_reference_updates", 0)),
        "proximal_loss_calls": int(getattr(controller, "r3_proximal_loss_calls", 0)),
    }
