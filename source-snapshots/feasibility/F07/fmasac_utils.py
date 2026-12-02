import os
from pathlib import Path
import uuid

import numpy as np
import torch

from q1_vvc_protocol import (
    action_compensator_indices,
    pv_sgen_indices,
)


CHECKPOINT_SCHEMA_VERSION = 1


class CostHorizonUnavailable(RuntimeError):
    """Requested contiguous Cost horizon is not yet present in replay."""


class CompleteEpisodeStartUnavailable(RuntimeError):
    """No complete episode-start transition is available for dual sampling."""


def _fsync_parent_dir(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_torch_save(payload, path) -> None:
    """Write a torch checkpoint via a same-directory temp file and atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with tmp.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp, target)
        _fsync_parent_dir(target.parent)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        finally:
            raise


def load_torch_checkpoint(path, *, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def checkpoint_output_paths(save_dir, exp_tag: str, case_name: str, *, gnn: bool):
    save_root = Path(save_dir)
    legacy_name = f"best_model_gnn_{case_name}.pth" if gnn else f"best_model_{case_name}.pth"
    legacy_path = save_root / legacy_name
    if exp_tag:
        exp_path = save_root / f"best_{exp_tag}.pth"
        return [exp_path] if exp_path == legacy_path else [exp_path, legacy_path]
    return [legacy_path]


def complete_checkpoint_metadata(payload, *, completed_epochs: int):
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload is not a dictionary")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata is missing or invalid")
    updated = dict(metadata)
    updated["checkpoint_schema_version"] = int(
        updated.get("checkpoint_schema_version", CHECKPOINT_SCHEMA_VERSION)
    )
    updated["training_complete"] = True
    updated["completed_epochs"] = int(completed_epochs)
    updated["epochs_requested"] = int(
        updated.get("epochs_requested", completed_epochs)
    )
    payload = dict(payload)
    payload["checkpoint_schema_version"] = int(
        payload.get("checkpoint_schema_version", CHECKPOINT_SCHEMA_VERSION)
    )
    payload["metadata"] = updated
    return payload


class MultiAgentReplayBuffer:
    """Multi-agent replay buffer with optional global context storage.

    Args:
        max_size: maximum transitions
        num_agents: number of agents
        obs_dims: list of per-agent observation dims
        act_dims: list of per-agent action dims
        ctx_dim: optional global context dim (0 disables)
    """

    def __init__(
        self,
        max_size,
        num_agents,
        obs_dims,
        act_dims,
        ctx_dim: int = 0,
        seed=None,
        store_safety_cost: bool = False,
        store_cost_temporal: bool = False,
    ):
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0
        self.num_agents = int(num_agents)
        self.ctx_dim = int(ctx_dim)
        self.store_safety_cost = bool(store_safety_cost)
        self.store_cost_temporal = bool(store_cost_temporal)
        if self.store_cost_temporal and not self.store_safety_cost:
            raise ValueError("Cost temporal replay requires safety-cost storage")
        self.rng = np.random.default_rng(int(seed)) if seed is not None else None
        self.episode_start_rng = (
            np.random.default_rng(int(seed) ^ 0x45504953)
            if seed is not None
            else None
        )

        self.obs = [np.zeros((self.max_size, int(d)), dtype=np.float32) for d in obs_dims]
        self.acts = [np.zeros((self.max_size, int(d)), dtype=np.float32) for d in act_dims]
        self.next_obs = [np.zeros((self.max_size, int(d)), dtype=np.float32) for d in obs_dims]
        self.rews = np.zeros((self.max_size, self.num_agents), dtype=np.float32)
        self.dones = np.zeros((self.max_size, 1), dtype=np.float32)
        self.safety_costs = (
            np.zeros((self.max_size, 1), dtype=np.float32)
            if self.store_safety_cost
            else None
        )
        self.cost_sequence_ids = (
            np.full(self.max_size, -1, dtype=np.int64)
            if self.store_cost_temporal else None
        )
        self.cost_episode_ids = (
            np.full(self.max_size, -1, dtype=np.int64)
            if self.store_cost_temporal else None
        )
        self.cost_timesteps = (
            np.full(self.max_size, -1, dtype=np.int64)
            if self.store_cost_temporal else None
        )
        self.cost_episode_lengths = (
            np.zeros(self.max_size, dtype=np.int64)
            if self.store_cost_temporal else None
        )
        self._cost_sequence_counter = 0

        if self.ctx_dim > 0:
            self.ctx = np.zeros((self.max_size, self.ctx_dim), dtype=np.float32)
            self.next_ctx = np.zeros((self.max_size, self.ctx_dim), dtype=np.float32)
        else:
            self.ctx = None
            self.next_ctx = None

    def add(
        self,
        obs_list,
        act_list,
        rew_list,
        next_obs_list,
        done,
        ctx=None,
        next_ctx=None,
        safety_cost=None,
        cost_episode_id=None,
        cost_timestep=None,
        cost_episode_length=None,
    ):
        for i in range(self.num_agents):
            self.obs[i][self.ptr] = obs_list[i]
            self.acts[i][self.ptr] = act_list[i]
            self.next_obs[i][self.ptr] = next_obs_list[i]

        self.rews[self.ptr] = np.array(rew_list, dtype=np.float32)
        self.dones[self.ptr] = float(done)
        if self.store_safety_cost:
            if safety_cost is None:
                raise ValueError("safety_cost is required when safe replay is enabled")
            value = np.asarray(safety_cost, dtype=np.float32)
            if value.size != 1:
                raise ValueError("safety_cost must be a scalar")
            scalar = float(value.reshape(-1)[0])
            if not np.isfinite(scalar) or scalar < 0.0:
                raise ValueError("safety_cost must be finite and nonnegative")
            self.safety_costs[self.ptr, 0] = scalar
        if self.store_cost_temporal:
            if cost_episode_id is None or cost_timestep is None or cost_episode_length is None:
                raise ValueError("Cost temporal replay identity is required")
            episode_id = int(cost_episode_id)
            timestep = int(cost_timestep)
            episode_length = int(cost_episode_length)
            if episode_id < 0 or episode_length < 2:
                raise ValueError("invalid Cost episode identity")
            if timestep < 0 or timestep >= episode_length:
                raise ValueError("invalid Cost episode timestep")
            self.cost_sequence_ids[self.ptr] = self._cost_sequence_counter
            self.cost_episode_ids[self.ptr] = episode_id
            self.cost_timesteps[self.ptr] = timestep
            self.cost_episode_lengths[self.ptr] = episode_length
            self._cost_sequence_counter += 1

        if self.ctx_dim > 0:
            if ctx is None:
                ctx = np.zeros((self.ctx_dim,), dtype=np.float32)
            if next_ctx is None:
                next_ctx = np.zeros((self.ctx_dim,), dtype=np.float32)
            self.ctx[self.ptr] = np.asarray(ctx, dtype=np.float32)
            self.next_ctx[self.ptr] = np.asarray(next_ctx, dtype=np.float32)

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def _batch_from_indices(self, indices, *, return_indices: bool = False):
        ind = np.asarray(indices, dtype=np.int64).reshape(-1)
        if ind.size == 0:
            raise ValueError("replay sample indices must not be empty")
        if np.any(ind < 0) or np.any(ind >= self.max_size):
            raise IndexError("replay sample index is outside storage")
        obs_batch = [torch.FloatTensor(self.obs[i][ind]) for i in range(self.num_agents)]
        act_batch = [torch.FloatTensor(self.acts[i][ind]) for i in range(self.num_agents)]
        rew_batch = torch.FloatTensor(self.rews[ind])
        next_obs_batch = [torch.FloatTensor(self.next_obs[i][ind]) for i in range(self.num_agents)]
        done_batch = torch.FloatTensor(self.dones[ind])

        if self.ctx_dim > 0:
            ctx_batch = torch.FloatTensor(self.ctx[ind])
            next_ctx_batch = torch.FloatTensor(self.next_ctx[ind])
            result = (
                obs_batch,
                act_batch,
                rew_batch,
                next_obs_batch,
                done_batch,
                ctx_batch,
                next_ctx_batch,
            )
            if self.store_safety_cost:
                result = (*result, torch.FloatTensor(self.safety_costs[ind]))
            if return_indices:
                return (*result, torch.as_tensor(ind, dtype=torch.long))
            return result

        result = (obs_batch, act_batch, rew_batch, next_obs_batch, done_batch)
        if self.store_safety_cost:
            result = (*result, torch.FloatTensor(self.safety_costs[ind]))
        if return_indices:
            return (*result, torch.as_tensor(ind, dtype=torch.long))
        return result

    def sample(self, batch_size, *, return_indices: bool = False):
        if self.size <= 0:
            raise ValueError("cannot sample an empty replay buffer")
        if self.rng is None:
            ind = np.random.randint(0, self.size, size=int(batch_size))
        else:
            ind = self.rng.integers(0, self.size, size=int(batch_size))
        return self._batch_from_indices(ind, return_indices=return_indices)

    def complete_episode_start_indices(self):
        """Return starts whose complete ordered episode remains in the ring buffer."""

        if not self.store_cost_temporal:
            raise RuntimeError("Cost temporal replay is disabled")
        if self.size <= 0:
            return np.empty(0, dtype=np.int64)
        valid = np.arange(
            self.max_size if self.size == self.max_size else self.size,
            dtype=np.int64,
        )
        candidates = valid[self.cost_timesteps[valid] == 0]
        complete = []
        for start_value in candidates:
            start = int(start_value)
            episode_id = int(self.cost_episode_ids[start])
            episode_length = int(self.cost_episode_lengths[start])
            start_sequence = int(self.cost_sequence_ids[start])
            if episode_id < 0 or episode_length < 2 or start_sequence < 0:
                continue
            indices = (start + np.arange(episode_length, dtype=np.int64)) % self.max_size
            expected_sequence = start_sequence + np.arange(
                episode_length, dtype=np.int64
            )
            if not np.array_equal(self.cost_sequence_ids[indices], expected_sequence):
                continue
            if not np.all(self.cost_episode_ids[indices] == episode_id):
                continue
            if not np.array_equal(
                self.cost_timesteps[indices],
                np.arange(episode_length, dtype=np.int64),
            ):
                continue
            if not np.all(self.cost_episode_lengths[indices] == episode_length):
                continue
            done_values = self.dones[indices, 0].astype(bool)
            if np.any(done_values[:-1]) or not bool(done_values[-1]):
                continue
            complete.append(start)
        return np.asarray(complete, dtype=np.int64)

    def sample_complete_episode_starts(
        self,
        batch_size,
        *,
        return_indices: bool = True,
    ):
        """Sample only t=0 states from complete episodes, with replacement."""

        count = int(batch_size)
        if count <= 0:
            raise ValueError("episode-start batch size must be positive")
        starts = self.complete_episode_start_indices()
        if starts.size == 0:
            raise CompleteEpisodeStartUnavailable(
                "no complete episode start is available for dual sampling"
            )
        if self.episode_start_rng is None:
            selected = np.random.choice(starts, size=count, replace=True)
        else:
            selected = self.episode_start_rng.choice(starts, size=count, replace=True)
        return self._batch_from_indices(
            selected,
            return_indices=return_indices,
        )

    def cost_time_context(self, indices):
        """Return current/one-step-next tau for Safe RL Cost samples."""

        if not self.store_cost_temporal:
            raise RuntimeError("Cost temporal replay is disabled")
        selected = np.asarray(indices, dtype=np.int64).reshape(-1)
        if np.any(selected < 0) or np.any(selected >= self.max_size):
            raise IndexError("Cost replay index is outside storage")
        lengths = self.cost_episode_lengths[selected]
        timesteps = self.cost_timesteps[selected]
        if np.any(lengths < 2) or np.any(timesteps < 0):
            raise RuntimeError("Cost temporal replay identity is incomplete")
        current = timesteps.astype(np.float32) / (lengths - 1).astype(np.float32)
        next_steps = np.minimum(timesteps + 1, lengths - 1)
        following = next_steps.astype(np.float32) / (lengths - 1).astype(np.float32)
        return (
            torch.from_numpy(current.reshape(-1, 1)),
            torch.from_numpy(following.reshape(-1, 1)),
        )

    def cost_horizon_batch(self, indices, *, horizon: int, gamma: float):
        """Build same-episode contiguous empirical Cost prefixes, fail closed."""

        if not self.store_cost_temporal:
            raise RuntimeError("Cost temporal replay is disabled")
        n_step = int(horizon)
        discount = float(gamma)
        if n_step < 1:
            raise ValueError("Cost horizon must be positive")
        if not np.isfinite(discount) or not 0.0 <= discount <= 1.0:
            raise ValueError("gamma must be finite and within [0, 1]")
        selected = np.asarray(indices, dtype=np.int64).reshape(-1)
        empirical = np.zeros((selected.size, 1), dtype=np.float32)
        terminal = np.zeros((selected.size, 1), dtype=np.float32)
        bootstrap_discount = np.zeros((selected.size, 1), dtype=np.float32)
        steps_used = np.zeros((selected.size, 1), dtype=np.int64)
        bootstrap_indices = np.zeros(selected.size, dtype=np.int64)
        next_tau = np.zeros((selected.size, 1), dtype=np.float32)
        for row, start in enumerate(selected):
            if start < 0 or start >= self.max_size:
                raise IndexError("Cost replay index is outside storage")
            start_sequence = int(self.cost_sequence_ids[start])
            episode_id = int(self.cost_episode_ids[start])
            if start_sequence < 0 or episode_id < 0:
                raise CostHorizonUnavailable("Cost horizon start identity is missing")
            used = 0
            final_index = int(start)
            ended = False
            for offset in range(n_step):
                index = int((start + offset) % self.max_size)
                if int(self.cost_sequence_ids[index]) != start_sequence + offset:
                    raise CostHorizonUnavailable(
                        "Cost horizon future transition is unavailable"
                    )
                if int(self.cost_episode_ids[index]) != episode_id:
                    raise RuntimeError("Cost horizon attempted cross-episode leakage")
                empirical[row, 0] += (discount ** offset) * float(
                    self.safety_costs[index, 0]
                )
                used += 1
                final_index = index
                if bool(self.dones[index, 0]):
                    terminal[row, 0] = 1.0
                    ended = True
                    break
            if not ended and used != n_step:
                raise CostHorizonUnavailable("Cost horizon is incomplete")
            steps_used[row, 0] = used
            bootstrap_indices[row] = final_index
            bootstrap_discount[row, 0] = discount ** used
            length = int(self.cost_episode_lengths[final_index])
            next_step = min(int(self.cost_timesteps[final_index]) + 1, length - 1)
            next_tau[row, 0] = next_step / float(length - 1)
        return {
            "empirical_cost_return": torch.from_numpy(empirical),
            "bootstrap_done": torch.from_numpy(terminal),
            "bootstrap_discount": torch.from_numpy(bootstrap_discount),
            "steps_used": torch.from_numpy(steps_used),
            "bootstrap_indices": torch.from_numpy(bootstrap_indices),
            "next_obs": [
                torch.FloatTensor(values[bootstrap_indices])
                for values in self.next_obs
            ],
            "next_time_context": torch.from_numpy(next_tau),
        }


def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)


def hard_update(target, source):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)


def _state_key_excluded(key, exclude_prefixes=(), exclude_keys=()):
    if any(key.startswith(prefix) for prefix in exclude_prefixes):
        return True
    return key in set(exclude_keys)


def capture_floating_state(modules, exclude_prefixes=(), exclude_keys=()):
    """Capture selected floating module state for aggregation-drift evidence."""

    snapshots = []
    for module in modules:
        selected = {}
        for key, value in module.state_dict().items():
            if _state_key_excluded(key, exclude_prefixes, exclude_keys):
                continue
            if not torch.is_tensor(value) or not torch.is_floating_point(value):
                continue
            selected[key] = value.detach().cpu().clone()
        snapshots.append(selected)
    return snapshots


def measure_parameter_drift(
    before,
    modules,
    exclude_prefixes=(),
    exclude_keys=(),
):
    """Measure L2 parameter jumps relative to a captured selected state."""

    if len(before) != len(modules):
        raise ValueError("snapshot/module count mismatch")
    rows = []
    for agent_index, (snapshot, module) in enumerate(zip(before, modules)):
        current = {}
        for key, value in module.state_dict().items():
            if _state_key_excluded(key, exclude_prefixes, exclude_keys):
                continue
            if not torch.is_tensor(value) or not torch.is_floating_point(value):
                continue
            current[key] = value.detach().cpu()
        if set(current) != set(snapshot):
            raise ValueError("snapshot/current state keys differ")

        delta_sq = 0.0
        before_sq = 0.0
        element_count = 0
        for key in sorted(snapshot):
            old = snapshot[key]
            new = current[key]
            if tuple(old.shape) != tuple(new.shape):
                raise ValueError(f"state shape changed for key={key}")
            delta_sq += float(torch.sum((new.double() - old.double()) ** 2).item())
            before_sq += float(torch.sum(old.double() ** 2).item())
            element_count += int(old.numel())
        l2_delta = float(np.sqrt(delta_sq))
        l2_before = float(np.sqrt(before_sq))
        rows.append(
            {
                "agent_index": int(agent_index),
                "tensor_count": len(snapshot),
                "element_count": int(element_count),
                "l2_before": l2_before,
                "l2_delta": l2_delta,
                "relative_l2_delta": l2_delta / max(l2_before, 1e-12),
            }
        )
    return rows


def _row_normalize_weights(w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Row-normalize a nonnegative weight matrix."""
    w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = torch.clamp(w, min=0.0)
    s = w.sum(dim=1, keepdim=True)
    return w / (s + eps)


def build_area_profiles_v2(net, areas, eps: float = 1e-12):
    """Build six dimensionless, physically interpretable area features."""

    area_buses = [np.asarray(area, dtype=int).reshape(-1) for area in areas]
    if len(area_buses) <= 1 or any(len(buses) == 0 for buses in area_buses):
        raise ValueError("areas must contain at least two nonempty regions")
    total_bus_count = float(len(np.unique(np.concatenate(area_buses))))
    if total_bus_count <= 0:
        raise ValueError("total area bus count must be positive")

    raw_rows = []
    for buses in area_buses:
        load_p = 0.0
        load_q = 0.0
        if hasattr(net, "load") and len(net.load) > 0:
            load_rows = net.load[net.load.bus.isin(buses)]
            if len(load_rows) > 0:
                for column in ("p_mw", "q_mvar"):
                    if column in load_rows.columns and not np.isfinite(
                        load_rows[column].to_numpy(dtype=np.float64)
                    ).all():
                        raise ValueError(
                            f"area profile physics contains nonfinite {column}"
                        )
                load_p = (
                    float(load_rows["p_mw"].sum())
                    if "p_mw" in load_rows.columns
                    else 0.0
                )
                load_q = (
                    float(load_rows["q_mvar"].sum())
                    if "q_mvar" in load_rows.columns
                    else 0.0
                )

        pv_indices = (
            pv_sgen_indices(net, buses=buses)
            if hasattr(net, "sgen") and len(net.sgen) > 0
            else []
        )
        pv_rows = net.sgen.loc[pv_indices] if pv_indices else net.sgen.iloc[0:0]
        if (
            len(pv_rows) > 0
            and "sn_mva" in pv_rows.columns
            and not np.isfinite(
                pv_rows["sn_mva"].to_numpy(dtype=np.float64)
            ).all()
        ):
            raise ValueError(
                "area profile physics contains nonfinite pv_capacity"
            )
        pv_capacity = (
            float(pv_rows["sn_mva"].sum())
            if len(pv_rows) > 0 and "sn_mva" in pv_rows.columns
            else 0.0
        )
        compensator_count = float(
            len(action_compensator_indices(net, buses=buses))
        )
        raw_rows.append(
            {
                "bus_count": float(len(buses)),
                "load_p": load_p,
                "load_q": load_q,
                "pv_count": float(len(pv_rows)),
                "pv_capacity": pv_capacity,
                "compensator_count": compensator_count,
            }
        )

    raw_values = np.asarray(
        [
            [
                row["bus_count"],
                row["load_p"],
                row["load_q"],
                row["pv_count"],
                row["pv_capacity"],
                row["compensator_count"],
            ]
            for row in raw_rows
        ],
        dtype=np.float64,
    )
    if not np.isfinite(raw_values).all():
        raise ValueError("area profile physics contains nonfinite values")

    total_load_p = float(sum(row["load_p"] for row in raw_rows))
    system_load_per_bus = total_load_p / total_bus_count

    def safe_ratio(numerator: float, denominator: float) -> float:
        if abs(denominator) <= eps:
            if abs(numerator) <= eps:
                return 0.0
            raise ValueError("area profile denominator is zero with nonzero numerator")
        return float(numerator / denominator)

    values = []
    for row in raw_rows:
        bus_count = row["bus_count"]
        area_load_per_bus = safe_ratio(row["load_p"], bus_count)
        values.append(
            [
                safe_ratio(bus_count, total_bus_count),
                safe_ratio(area_load_per_bus, system_load_per_bus),
                safe_ratio(row["load_q"], row["load_p"]),
                safe_ratio(row["pv_capacity"], row["load_p"]),
                safe_ratio(row["pv_count"], bus_count),
                safe_ratio(row["compensator_count"], bus_count),
            ]
        )

    profile_values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(profile_values).all():
        raise ValueError("area profile contains nonfinite dimensionless features")
    return {
        "feature_names": [
            "area_bus_fraction",
            "relative_load_p_per_bus",
            "load_q_over_p",
            "pv_capacity_over_load_p",
            "pv_count_per_bus",
            "compensator_count_per_bus",
        ],
        "values": profile_values.tolist(),
    }


def build_profile_similarity_weights_v2(
    profile_values,
    similarity_temperature: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Convert dimensionless profile distances into row-stochastic weights."""

    profiles = np.asarray(list(profile_values), dtype=np.float64)
    if profiles.ndim != 2 or profiles.shape[0] <= 1:
        raise ValueError("profile_values must contain at least two rows")
    if not np.isfinite(profiles).all():
        raise ValueError("profile_values must be finite")
    temperature = float(similarity_temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("similarity_temperature must be finite and positive")
    difference = profiles[:, None, :] - profiles[None, :, :]
    distance = np.mean(np.abs(difference), axis=2)
    similarity = np.exp(-distance / temperature).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    return _row_normalize_weights(
        torch.tensor(similarity, dtype=torch.float32),
        eps=eps,
    )


def project_self_weight_floor(
    weight_matrix,
    self_weight_floor: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project each row onto a requested diagonal floor without changing neighbor ratios."""

    floor = float(self_weight_floor)
    if not np.isfinite(floor) or not 0.0 <= floor <= 1.0:
        raise ValueError("self_weight_floor must be finite and within [0, 1]")
    weights = torch.as_tensor(weight_matrix, dtype=torch.float32).clone()
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("weight_matrix must be square")
    if not torch.isfinite(weights).all() or torch.any(weights < 0):
        raise ValueError("weight_matrix must be finite and nonnegative")
    weights = _row_normalize_weights(weights, eps=eps)

    result = weights.clone()
    for index in range(result.shape[0]):
        diagonal = float(result[index, index].item())
        if diagonal >= floor - eps:
            continue
        off_diagonal = result[index].clone()
        off_diagonal[index] = 0.0
        off_mass = float(off_diagonal.sum().item())
        result[index].zero_()
        result[index, index] = floor
        if off_mass <= eps:
            if floor < 1.0 - eps:
                raise ValueError("cannot allocate requested off-diagonal mass")
            continue
        result[index] += off_diagonal * ((1.0 - floor) / off_mass)
        result[index, index] = floor
    return _row_normalize_weights(result, eps=eps)


def build_personalized_fed_weights_v2(
    net,
    areas,
    topology_weights,
    topo_beta: float = 0.35,
    similarity_temperature: float = 1.0,
    self_weight_floor: float = 0.55,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Build Stage-2 topology/profile weights with temperature and self retention."""

    if isinstance(topology_weights, torch.Tensor):
        topology = topology_weights.detach().float().clone()
        device = topology.device
    else:
        topology = torch.tensor(topology_weights, dtype=torch.float32)
        device = topology.device
    if topology.ndim != 2 or topology.shape[0] != topology.shape[1]:
        raise ValueError("topology_weights must be square")
    if not torch.isfinite(topology).all() or torch.any(topology < 0):
        raise ValueError("topology_weights must be finite and nonnegative")
    if torch.any(topology.sum(dim=1) <= 0):
        raise ValueError("topology_weights rows must have positive mass")
    topology = _row_normalize_weights(topology, eps=eps)
    profile = build_area_profiles_v2(net, areas)
    similarity = build_profile_similarity_weights_v2(
        profile["values"],
        similarity_temperature=similarity_temperature,
        eps=eps,
    ).to(device=device)
    beta = float(topo_beta)
    if not np.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("topo_beta must be finite and within [0, 1]")
    blended = _row_normalize_weights(
        beta * topology + (1.0 - beta) * similarity,
        eps=eps,
    )
    return project_self_weight_floor(
        blended,
        self_weight_floor=self_weight_floor,
        eps=eps,
    )


def build_personalized_fed_weights(
    net,
    areas,
    topology_weights,
    topo_beta: float = 0.7,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Blend topology weights with simple area-profile similarity weights.

    The profile is intentionally lightweight and reproducible: bus count, load
    P/Q totals, PV capacity/count, and compensator count. It is a
    personalization signal, not a privacy mechanism.
    """
    if isinstance(topology_weights, torch.Tensor):
        topo = topology_weights.detach().float().clone()
        device = topo.device
    else:
        topo = torch.tensor(topology_weights, dtype=torch.float32)
        device = topo.device
    topo = _row_normalize_weights(topo, eps=eps)

    profiles = []
    for area in areas:
        buses = np.asarray(area, dtype=int).reshape(-1)
        bus_count = float(len(buses))
        load_p = 0.0
        load_q = 0.0
        pv_count = 0.0
        pv_cap = 0.0
        compensator_count = 0.0
        if hasattr(net, "load") and len(net.load) > 0:
            rows = net.load[net.load.bus.isin(buses)]
            if len(rows) > 0:
                load_p = float(rows.get("p_mw", 0.0).sum())
                load_q = float(rows.get("q_mvar", 0.0).sum()) if "q_mvar" in rows.columns else 0.0
        if hasattr(net, "sgen") and len(net.sgen) > 0:
            pv_indices = pv_sgen_indices(net, buses=buses)
            rows = net.sgen.loc[pv_indices] if pv_indices else net.sgen.iloc[0:0]
            pv_count = float(len(rows))
            pv_cap = (
                float(rows["sn_mva"].sum())
                if len(rows) > 0 and "sn_mva" in rows.columns
                else 0.0
            )
        compensator_count = float(len(action_compensator_indices(net, buses=buses)))
        profiles.append(
            [bus_count, load_p, load_q, pv_count, pv_cap, compensator_count]
        )

    prof = np.asarray(profiles, dtype=np.float32)
    if prof.ndim != 2 or prof.shape[0] <= 1:
        return topo
    scale = np.maximum(np.std(prof, axis=0), 1e-6)
    prof = (prof - np.mean(prof, axis=0, keepdims=True)) / scale
    diff = prof[:, None, :] - prof[None, :, :]
    dist = np.mean(np.abs(diff), axis=2)
    sim = np.exp(-dist).astype(np.float32)
    np.fill_diagonal(sim, 1.0)
    sim_t = _row_normalize_weights(torch.tensor(sim, dtype=torch.float32, device=device), eps=eps)

    beta = float(np.clip(topo_beta, 0.0, 1.0))
    return _row_normalize_weights(beta * topo + (1.0 - beta) * sim_t, eps=eps)


def apply_fed_mix_scope(
    actors,
    critics,
    weight_matrix,
    *,
    alpha: float,
    fed_mix_scope: str,
    actor_exclude_prefixes=(),
    critic_exclude_prefixes=(),
) -> None:
    """Apply the Stage-2 actor/critic sharing scope."""

    scope = str(fed_mix_scope).strip().lower()
    if scope not in {"shared_actor_only", "shared_actor_and_critic"}:
        raise ValueError(f"unsupported fed_mix_scope: {fed_mix_scope}")
    topology_weighted_mix(
        actors,
        weight_matrix,
        alpha=alpha,
        exclude_prefixes=actor_exclude_prefixes,
    )
    if scope == "shared_actor_and_critic":
        topology_weighted_mix(
            critics,
            weight_matrix,
            alpha=alpha,
            exclude_prefixes=critic_exclude_prefixes,
        )


def topology_weighted_mix(
    modules,
    weight_matrix,
    alpha: float = 1.0,
    exclude_prefixes=(),
    exclude_keys=(),
    strict: bool = False,
):
    """Mix parameters of per-agent modules using a (row-normalized) topology weight matrix.

    This is a simple Graph-FL / topology-weighted FedAvg operator:

        theta_i <- (1-alpha)*theta_i + alpha*sum_j W_ij * theta_j

    Notes:
    - Only mixes *floating* tensors.
    - Skips keys whose tensor shapes differ across agents.
    - You can exclude keys by prefix or exact match.
    """
    if modules is None or len(modules) <= 1:
        return

    device = None
    # build W
    if isinstance(weight_matrix, torch.Tensor):
        W = weight_matrix.detach().float().clone()
    else:
        W = torch.tensor(weight_matrix, dtype=torch.float32)

    W = _row_normalize_weights(W)
    n = len(modules)
    if W.shape != (n, n):
        raise ValueError(f"weight_matrix shape {tuple(W.shape)} != ({n},{n})")

    # snapshot state dicts
    sds = [m.state_dict() for m in modules]
    keys = list(sds[0].keys())
    new_sds = [{k: v.clone() if torch.is_tensor(v) else v for k, v in sd.items()} for sd in sds]

    def _excluded(k: str) -> bool:
        for p in exclude_prefixes:
            if k.startswith(p):
                return True
        return k in set(exclude_keys)

    for k in keys:
        if _excluded(k):
            continue
        # all tensors? same shape?
        if not all(torch.is_tensor(sd[k]) for sd in sds):
            continue
        shapes = [tuple(sd[k].shape) for sd in sds]
        if not all(s == shapes[0] for s in shapes):
            continue
        if not torch.is_floating_point(sds[0][k]):
            continue

        stacked = torch.stack([sd[k].float() for sd in sds], dim=0)  # [N, ...]
        W_key = W.to(device=stacked.device, dtype=stacked.dtype)
        mixed = torch.einsum('ij,j...->i...', W_key, stacked)
        for i in range(n):
            src = sds[i][k]
            tgt = mixed[i].to(dtype=src.dtype)
            if float(alpha) != 1.0:
                new_sds[i][k] = (1.0 - float(alpha)) * src + float(alpha) * tgt
            else:
                new_sds[i][k] = tgt

    for i, m in enumerate(modules):
        m.load_state_dict(new_sds[i], strict=bool(strict))


def reset_optimizers_state(optims):
    """Clear Adam/RMSprop momentum states after an aggregation step."""
    if optims is None:
        return
    for opt in optims:
        try:
            opt.state.clear()
        except Exception:
            pass
