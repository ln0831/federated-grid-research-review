"""Context feature utilities.

In the outage-management GRL paper, the policy/critic uses a combination of
(1) graph embedding and (2) context embedding (global scalar features).

For this project, each agent observation is a concatenation:
  [p_norm (n_bus), q_norm (n_bus), v_norm (n_bus), optional execution tail]
where v_norm = (v_pu - 1.0) * 20.

We expose a batched torch implementation to compute global voltage context
from a list of per-agent observation tensors.

Returned context (dim=4):
  [mean_linear_violation, mean_squared_violation, global_v_min, global_v_max]

`mean_*` are averaged over all buses across all agents to make the feature
scale insensitive to network size.
"""

from __future__ import annotations

from typing import List, Sequence

import torch


def context_from_obs_list(
    obs_list: List[torch.Tensor],
    v_min: float = 0.95,
    v_max: float = 1.05,
    eps: float = 1e-8,
    *,
    bus_counts: Sequence[int] | None = None,
    tail_dims: Sequence[int] | None = None,
) -> torch.Tensor:
    """Compute global voltage context from a list of per-agent observation tensors.

    Args:
        obs_list: list of tensors, each [B, obs_dim_i] or [obs_dim_i]
        v_min, v_max: voltage bounds in pu
        bus_counts: explicit P/Q/V prefix sizes, required for extended observations
        tail_dims: optional exact tail sizes for strict schema validation

    Returns:
        ctx: torch.Tensor [B, 4]
    """
    if not obs_list:
        raise ValueError("obs_list must contain at least one agent")
    if not v_min < v_max or eps < 0:
        raise ValueError("context requires v_min < v_max and eps >= 0")
    if bus_counts is not None and len(bus_counts) != len(obs_list):
        raise ValueError("bus_counts must contain one count per agent")
    if tail_dims is not None and (bus_counts is None or len(tail_dims) != len(obs_list)):
        raise ValueError("tail_dims requires matching explicit bus_counts")
    # Infer sizes only for the legacy P/Q/V-only schema.  An execution tail can
    # also be divisible by three, so extended callers MUST pass bus_counts.
    v_all = []
    device = obs_list[0].device
    batch_size = None
    dtype = obs_list[0].dtype
    for index, obs in enumerate(obs_list):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        if obs.dim() != 2:
            raise ValueError(f"obs[{index}] must have shape [D] or [B,D]")
        B, D = obs.shape
        if batch_size is None:
            batch_size = B
        if B != batch_size or obs.device != device or obs.dtype != dtype:
            raise ValueError("all agent observations must share batch size, device and dtype")
        if bus_counts is None:
            if D % 3:
                raise ValueError("P/Q/V observation size must be divisible by three; pass bus_counts for tails")
            n = D // 3
        else:
            n = int(bus_counts[index])
            if n != bus_counts[index]:
                raise ValueError("bus_counts must be integers")
        if n < 1 or D < 3 * n:
            raise ValueError(f"obs[{index}] has invalid P/Q/V prefix for {n} buses")
        if tail_dims is not None:
            tail = int(tail_dims[index])
            if tail != tail_dims[index] or tail < 0 or D != 3 * n + tail:
                raise ValueError(f"obs[{index}] does not match its declared tail dimension")
        v_norm = obs[:, 2 * n : 3 * n]
        v = v_norm / 20.0 + 1.0
        v_all.append(v)

    v_cat = torch.cat(v_all, dim=1)  # [B, total_buses]
    total = v_cat.shape[1]

    v_lower = torch.relu(v_cat.new_tensor(v_min) - v_cat)
    v_upper = torch.relu(v_cat - v_cat.new_tensor(v_max))
    lin = v_lower + v_upper
    sq = v_lower * v_lower + v_upper * v_upper

    lin_mean = lin.sum(dim=1, keepdim=True) / (float(total) + eps)
    sq_mean = sq.sum(dim=1, keepdim=True) / (float(total) + eps)

    vmin = v_cat.min(dim=1, keepdim=True).values
    vmax = v_cat.max(dim=1, keepdim=True).values

    ctx = torch.cat([lin_mean, sq_mean, vmin, vmax], dim=1)
    return ctx
