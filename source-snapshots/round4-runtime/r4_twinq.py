"""Complete CI/EI reward-value clipping for the isolated Round-4 runtime.

The two branches each represent ``Mixer_j(CI_j) + sum_i EI_ji``.  Clipping
individual CI/EI terms does not implement clipped double Q.  Other regions'
EI values are constants for one actor's gradient, but are essential when
selecting the smaller complete branch.  They therefore remain inside min.

The Bus encoder remains shared.  The mean of the two TD losses keeps its
gradient scale comparable with the legacy single-critic path.  Consequently
each independent head receives half of its unaveraged MSE gradient; its Adam
optimizer and gradient clipping are otherwise unchanged.  This is an
explicit design choice, not a claim of numerically identical head updates.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F


REWARD_CRITIC_MODES = ("single", "twin")
SECONDARY_CRITIC_SEED_OFFSET = 1_000_003
TWIN_CHECKPOINT_SCHEMA = "R4_COMPLETE_CI_EI_TWIN_Q_V1"


def reward_critic_mode(value="single"):
    if value not in REWARD_CRITIC_MODES:
        raise ValueError(f"Unknown Round-4 reward critic mode: {value!r}")
    return value


def secondary_critic_seed(seed):
    return (int(seed) + SECONDARY_CRITIC_SEED_OFFSET) % (2**63 - 1)


@contextmanager
def independent_critic_rng(seed, device="cpu"):
    """Initialize branch 2 independently without advancing common RNG streams.

    Constructors in this project initialize on CPU then move to the selected
    device.  Preserve and seed the selected CUDA stream as well in case a
    constructor allocates directly there.  No other CUDA device is seeded.
    """
    device = torch.device(device)
    devices = []
    if device.type == "cuda":
        devices = [torch.cuda.current_device() if device.index is None else device.index]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(int(seed))
        yield


def complete_reward_value(mixer, c_values, e_values, *, ctx=None, node_feat=None):
    """Return one full joint reward Q, preserving the legacy summation order."""
    if not c_values or len(c_values) != len(e_values):
        raise ValueError("CI and EI require the same nonzero number of regions")
    return mixer(torch.cat(c_values, dim=1), ctx=ctx, node_feat=node_feat) + sum(e_values)


def clipped_complete_reward(q1, q2):
    """Elementwise clipping only after both complete joint values exist."""
    if q1.shape != q2.shape or q1.ndim != 2 or q1.shape[1] != 1:
        raise ValueError("Twin reward values must share shape [batch, 1]")
    return torch.minimum(q1, q2)


def mean_twin_td_loss(q1, q2, target):
    if q1.shape != q2.shape or q1.shape != target.shape:
        raise ValueError("Twin TD values and shared target must have identical shapes")
    loss1, loss2 = F.mse_loss(q1, target), F.mse_loss(q2, target)
    return 0.5 * (loss1 + loss2), loss1, loss2


@torch.no_grad()
def replay_reward_components(critics, states, actions):
    """Cache detached post-TD CI and EI at the same replay joint action.

    Saving every child training flag preserves mixed eval/train modules.  The
    actor's fresh action replaces only its region, as in the legacy protocol.
    """
    if not critics or len(critics) != len(states) or len(states) != len(actions):
        raise ValueError("Critic/state/action region counts differ")
    modules = {id(module): module for critic in critics for module in critic.modules()}
    flags = [(module, module.training) for module in modules.values()]
    try:
        for critic in critics:
            critic.eval()
        pairs = [critic(state, action) for critic, state, action in zip(critics, states, actions)]
        return ([pair[0].detach() for pair in pairs], [pair[1].detach() for pair in pairs])
    finally:
        for module, training in flags:
            module.training = training


def actor_complete_reward_value(mixer, c_reference, e_reference, region, c_new, e_new,
                               *, ctx=None, node_feat=None):
    """Substitute this actor's sample, retaining each branch's other-region EI."""
    if not 0 <= int(region) < len(c_reference):
        raise ValueError("Actor region index is out of range")
    c_inputs, e_inputs = list(c_reference), list(e_reference)
    if len(c_inputs) != len(e_inputs):
        raise ValueError("Actor CI and EI references differ in length")
    c_inputs[int(region)], e_inputs[int(region)] = c_new, e_new
    return complete_reward_value(mixer, c_inputs, e_inputs, ctx=ctx, node_feat=node_feat)


@torch.no_grad()
def twin_value_diagnostics(q1, q2, *, prefix=""):
    if q1.shape != q2.shape:
        raise ValueError("Diagnostic twin value shapes differ")
    result = {
        "q1_mean": q1.mean().item(), "q2_mean": q2.mean().item(),
        "absolute_disagreement_mean": (q1 - q2).abs().mean().item(),
        "head1_strict_min_fraction": (q1 < q2).float().mean().item(),
        "equal_fraction": (q1 == q2).float().mean().item(),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("Non-finite complete reward critic diagnostic")
    return {prefix + key: float(value) for key, value in result.items()}


def build_secondary_checkpoint_state(*, critics2, target_critics2, mixer2,
                                     target_mixer2, critic_optims2, mixer_optim2,
                                     critic_schedulers2, mixer_scheduler2):
    return {
        "schema": TWIN_CHECKPOINT_SCHEMA,
        "critics2": [module.state_dict() for module in critics2],
        "target_critics2": [module.state_dict() for module in target_critics2],
        "mixer2": mixer2.state_dict(), "target_mixer2": target_mixer2.state_dict(),
        "critic_optims2": [optimizer.state_dict() for optimizer in critic_optims2],
        "mixer_optim2": mixer_optim2.state_dict(),
        "critic_schedulers2": [scheduler.state_dict() for scheduler in critic_schedulers2],
        "mixer_scheduler2": mixer_scheduler2.state_dict(),
    }


def load_secondary_checkpoint_state(state, *, critics2, target_critics2, mixer2,
                                    target_mixer2, critic_optims2, mixer_optim2,
                                    critic_schedulers2, mixer_scheduler2):
    """Reject partial legacy resumes rather than silently restarting branch 2."""
    if not isinstance(state, dict) or state.get("schema") != TWIN_CHECKPOINT_SCHEMA:
        raise ValueError("Twin-Q resume requires a complete R4 secondary critic checkpoint")
    required = {"critics2", "target_critics2", "mixer2", "target_mixer2",
                "critic_optims2", "mixer_optim2", "critic_schedulers2", "mixer_scheduler2"}
    if required - state.keys():
        raise ValueError("Twin-Q resume lacks " + repr(sorted(required - state.keys())))
    lists = {"critics2": critics2, "target_critics2": target_critics2,
             "critic_optims2": critic_optims2, "critic_schedulers2": critic_schedulers2}
    for key, objects in lists.items():
        if len(state.get(key, ())) != len(objects):
            raise ValueError(f"Twin-Q resume has incomplete {key}")
    for key, objects in lists.items():
        for obj, payload in zip(objects, state[key]):
            obj.load_state_dict(payload)
    for key, obj in (("mixer2", mixer2), ("target_mixer2", target_mixer2),
                     ("mixer_optim2", mixer_optim2), ("mixer_scheduler2", mixer_scheduler2)):
        if key not in state:
            raise ValueError(f"Twin-Q resume lacks {key}")
        obj.load_state_dict(state[key])
