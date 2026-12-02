from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch


SHARED_ACTOR_KEYS = (
    "l2.weight",
    "l2.bias",
    "l3.weight",
    "l3.bias",
)

METHOD_IDS = (
    "control_none_local",
    "control_topo_actor_localcritic",
    "control_fedavg_actor_localcritic",
    "personalized_profile_t200_f070_actor",
    "personalized_dynamic_t200_f070_actor",
    "personalized_dynamic_t200_f070_actor_gate",
    "personalized_dynamic_topomatch_t200_f070_actor",
    "personalized_dynamic_topomatch_t200_f070_actor_gate",
)

PERSONALIZED_METHOD_IDS = frozenset(
    {
        "personalized_profile_t200_f070_actor",
        "personalized_dynamic_t200_f070_actor",
        "personalized_dynamic_t200_f070_actor_gate",
        "personalized_dynamic_topomatch_t200_f070_actor",
        "personalized_dynamic_topomatch_t200_f070_actor_gate",
    }
)


def _square_nonnegative(matrix, *, name: str) -> torch.Tensor:
    value = torch.as_tensor(matrix, dtype=torch.float32).detach().clone()
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(f"{name} must be square")
    if not torch.isfinite(value).all() or torch.any(value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _row_normalize(matrix: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    totals = matrix.sum(dim=1, keepdim=True)
    if torch.any(totals <= eps):
        raise ValueError("weight matrix rows must have positive mass")
    return matrix / totals


def _project_self_floor(
    matrix: torch.Tensor,
    *,
    self_weight_floor: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    floor = float(self_weight_floor)
    if not np.isfinite(floor) or not 0.0 <= floor <= 1.0:
        raise ValueError("self_weight_floor must be within [0, 1]")
    result = _row_normalize(matrix).clone()
    for index in range(result.shape[0]):
        current = float(result[index, index].item())
        if current >= floor - eps:
            continue
        off = result[index].clone()
        off[index] = 0.0
        off_mass = float(off.sum().item())
        if off_mass <= eps and floor < 1.0 - eps:
            raise ValueError("cannot allocate self-weight floor")
        result[index].zero_()
        result[index, index] = floor
        if off_mass > eps:
            result[index] += off * ((1.0 - floor) / off_mass)
            result[index, index] = floor
    return _row_normalize(result)


def build_similarity_matrix(
    features,
    *,
    temperature: float = 2.0,
) -> torch.Tensor:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] <= 1:
        raise ValueError("features must contain at least two agents")
    if not np.isfinite(values).all():
        raise ValueError("features must be finite")
    temperature_value = float(temperature)
    if not np.isfinite(temperature_value) or temperature_value <= 0:
        raise ValueError("temperature must be finite and positive")
    distance = np.mean(
        np.abs(values[:, None, :] - values[None, :, :]),
        axis=2,
    )
    similarity = np.exp(-distance / temperature_value)
    np.fill_diagonal(similarity, 1.0)
    return torch.tensor(similarity, dtype=torch.float32)


def capture_shared_actor_state(actors) -> list[dict[str, torch.Tensor]]:
    snapshots = []
    for actor in actors:
        state = actor.state_dict()
        if any(key not in state for key in SHARED_ACTOR_KEYS):
            raise ValueError("actor does not match the shared parameter manifest")
        snapshots.append(
            {
                key: state[key].detach().cpu().clone()
                for key in SHARED_ACTOR_KEYS
            }
        )
    return snapshots


def compute_actor_deltas(
    start: Sequence[Mapping[str, torch.Tensor]],
    end: Sequence[Mapping[str, torch.Tensor]],
) -> list[torch.Tensor]:
    if len(start) != len(end):
        raise ValueError("start/end actor counts differ")
    deltas = []
    for old, new in zip(start, end):
        if tuple(old.keys()) != SHARED_ACTOR_KEYS:
            raise ValueError("start snapshot manifest mismatch")
        if tuple(new.keys()) != SHARED_ACTOR_KEYS:
            raise ValueError("end snapshot manifest mismatch")
        pieces = []
        for key in SHARED_ACTOR_KEYS:
            if old[key].shape != new[key].shape:
                raise ValueError(f"shared parameter shape changed: {key}")
            pieces.append(
                (new[key].double() - old[key].double()).reshape(-1)
            )
        deltas.append(torch.cat(pieces))
    return deltas


def build_cosine_gate(
    deltas: Sequence[torch.Tensor],
    *,
    zero_epsilon: float = 0.0,
) -> dict[str, torch.Tensor | list[float]]:
    if len(deltas) <= 1:
        raise ValueError("at least two actor deltas are required")
    vectors = [torch.as_tensor(delta, dtype=torch.float64).reshape(-1) for delta in deltas]
    if len({int(vector.numel()) for vector in vectors}) != 1:
        raise ValueError("actor delta lengths differ")
    if any(not torch.isfinite(vector).all() for vector in vectors):
        raise ValueError("actor deltas must be finite")

    norms = torch.tensor(
        [float(torch.linalg.vector_norm(vector).item()) for vector in vectors],
        dtype=torch.float64,
    )
    count = len(vectors)
    cosine = torch.zeros((count, count), dtype=torch.float64)
    gate = torch.eye(count, dtype=torch.float32)
    for left in range(count):
        cosine[left, left] = 1.0 if norms[left] > zero_epsilon else 0.0
        for right in range(left + 1, count):
            if norms[left] <= zero_epsilon or norms[right] <= zero_epsilon:
                value = 0.0
            else:
                value = float(
                    torch.dot(vectors[left], vectors[right]).item()
                    / (float(norms[left]) * float(norms[right]))
                )
            cosine[left, right] = value
            cosine[right, left] = value
            if value > 0.0:
                gate[left, right] = 1.0
                gate[right, left] = 1.0
    return {
        "gate": gate,
        "cosine": cosine,
        "delta_norms": norms.tolist(),
    }


def build_method_weight_pipeline(
    *,
    method_id: str,
    base_adjacency,
    window_adjacency,
    profile_similarity,
    dynamic_similarity,
    gate,
    topology_beta: float,
    self_weight_floor: float,
    fed_alpha: float,
) -> dict[str, object]:
    method = str(method_id)
    if method not in METHOD_IDS:
        raise ValueError(f"unsupported method_id: {method}")
    base = _square_nonnegative(base_adjacency, name="base_adjacency")
    agent_count = base.shape[0]
    identity = torch.eye(agent_count, dtype=torch.float32)

    if method == "control_none_local":
        raw = identity.clone()
    elif method == "control_topo_actor_localcritic":
        raw = base
    elif method == "control_fedavg_actor_localcritic":
        raw = torch.ones_like(base)
    elif method == "personalized_profile_t200_f070_actor":
        similarity = _square_nonnegative(
            profile_similarity,
            name="profile_similarity",
        )
        raw = float(topology_beta) * base + (
            1.0 - float(topology_beta)
        ) * similarity
    else:
        window = _square_nonnegative(
            window_adjacency,
            name="window_adjacency",
        )
        similarity = _square_nonnegative(
            dynamic_similarity,
            name="dynamic_similarity",
        )
        raw = float(topology_beta) * window + (
            1.0 - float(topology_beta)
        ) * similarity

    gated = raw.clone()
    gate_applied = method.endswith("_gate")
    if gate_applied:
        gate_value = _square_nonnegative(gate, name="gate")
        if not torch.equal(gate_value, gate_value.T):
            raise ValueError("gate must be symmetric")
        if not torch.equal(torch.diagonal(gate_value), torch.ones(agent_count)):
            raise ValueError("gate diagonal must be one")
        gated *= gate_value

    normalized = _row_normalize(gated)
    self_floor_applied = method in PERSONALIZED_METHOD_IDS
    if self_floor_applied:
        pre_alpha = _project_self_floor(
            normalized,
            self_weight_floor=self_weight_floor,
        )
    else:
        pre_alpha = normalized

    alpha = float(fed_alpha)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("fed_alpha must be within [0, 1]")
    final = (1.0 - alpha) * identity + alpha * pre_alpha
    final = _row_normalize(final)
    effective_self = torch.diagonal(final)
    neighbor_mass = 1.0 - effective_self
    if self_floor_applied:
        if torch.any(effective_self < 0.91 - 1e-6):
            raise ValueError("personalized effective_self is below 0.91")
        if torch.any(neighbor_mass > 0.09 + 1e-6):
            raise ValueError("personalized neighbor_mass exceeds 0.09")

    return {
        "method_id": method,
        "raw_weights": raw,
        "gated_weights": gated,
        "normalized_weights": normalized,
        "pre_alpha_weights": pre_alpha,
        "final_coefficients": final,
        "gate_applied": gate_applied,
        "self_floor_applied": self_floor_applied,
        "effective_self": effective_self.tolist(),
        "neighbor_mass": neighbor_mass.tolist(),
    }


def synchronous_mix_shared_actor(
    actors,
    final_coefficients,
) -> list[dict[str, object]]:
    coefficients = _square_nonnegative(
        final_coefficients,
        name="final_coefficients",
    )
    if coefficients.shape != (len(actors), len(actors)):
        raise ValueError("final_coefficients shape does not match actors")
    coefficients = _row_normalize(coefficients)
    snapshots = capture_shared_actor_state(actors)
    mixed_by_agent = [
        {key: snapshots[index][key].clone() for key in SHARED_ACTOR_KEYS}
        for index in range(len(actors))
    ]
    for key in SHARED_ACTOR_KEYS:
        stacked = torch.stack(
            [snapshot[key].float() for snapshot in snapshots],
            dim=0,
        )
        key_coefficients = coefficients.to(
            device=stacked.device,
            dtype=stacked.dtype,
        )
        mixed = torch.einsum("ij,j...->i...", key_coefficients, stacked)
        for index in range(len(actors)):
            mixed_by_agent[index][key] = mixed[index].to(
                dtype=snapshots[index][key].dtype
            )

    results = []
    for index, actor in enumerate(actors):
        named_parameters = dict(actor.named_parameters())
        changed_keys = []
        l2_delta_sq = 0.0
        with torch.no_grad():
            for key in SHARED_ACTOR_KEYS:
                if key not in named_parameters:
                    raise ValueError(f"actor parameter missing: {key}")
                target = mixed_by_agent[index][key].to(
                    device=named_parameters[key].device,
                    dtype=named_parameters[key].dtype,
                )
                old = named_parameters[key].detach().clone()
                if not torch.equal(old, target):
                    changed_keys.append(key)
                    l2_delta_sq += float(
                        torch.sum((target.double() - old.double()) ** 2).item()
                    )
                    named_parameters[key].copy_(target)
        results.append(
            {
                "agent_index": index,
                "changed_keys": changed_keys,
                "l2_delta": float(np.sqrt(l2_delta_sq)),
            }
        )
    return results
