from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import torch

from dynamic_actor_federation import (
    METHOD_IDS,
    SHARED_ACTOR_KEYS,
    build_cosine_gate,
    build_method_weight_pipeline,
    build_similarity_matrix,
    capture_shared_actor_state,
    compute_actor_deltas,
    synchronous_mix_shared_actor,
)
from dynamic_actor_optimizer import selective_reset_actor_adam_state
from dynamic_actor_window import DynamicActorWindow
from fmasac_utils import build_area_profiles_v2
from gnn_utils import get_agent_adjacency


DYNAMIC_METHOD_IDS = frozenset(
    {
        "personalized_dynamic_t200_f070_actor",
        "personalized_dynamic_t200_f070_actor_gate",
        "personalized_dynamic_topomatch_t200_f070_actor",
        "personalized_dynamic_topomatch_t200_f070_actor_gate",
    }
)
TOPOLOGY_MATCHED_METHOD_IDS = frozenset(
    {
        "personalized_dynamic_topomatch_t200_f070_actor",
        "personalized_dynamic_topomatch_t200_f070_actor_gate",
    }
)
MIN_MATCHED_TRANSITIONS = 96


def _json_sha256(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _tensor_rows(value: torch.Tensor) -> list[list[float]]:
    return value.detach().cpu().double().tolist()


def _tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().double().contiguous().numpy()
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _update_structured_hash(digest, value) -> None:
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes(order="C"))
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"ndarray\0")
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
        return
    if isinstance(value, dict):
        digest.update(b"dict\0")
        for key in sorted(value, key=lambda item: str(item)):
            digest.update(str(key).encode("utf-8"))
            digest.update(b"\0")
            _update_structured_hash(digest, value[key])
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"sequence\0")
        for item in value:
            _update_structured_hash(digest, item)
        return
    digest.update(type(value).__name__.encode("ascii"))
    digest.update(b"\0")
    digest.update(repr(value).encode("utf-8"))
    digest.update(b"\0")


def _structured_sha256(value) -> str:
    digest = hashlib.sha256()
    _update_structured_hash(digest, value)
    return digest.hexdigest()


def _flatten_named_objects(groups) -> list[tuple[str, object]]:
    rows = []
    for group_name, value in (groups or {}).items():
        if value is None:
            continue
        selected = list(value) if isinstance(value, (list, tuple)) else [value]
        for index, item in enumerate(selected):
            if item is None:
                continue
            rows.append((f"{group_name}[{index}]", item))
    return rows


def _capture_protected_modules(groups) -> dict[str, str]:
    return {
        name: _structured_sha256(module.state_dict())
        for name, module in _flatten_named_objects(groups)
    }


def _capture_protected_optimizers(groups) -> dict[str, str]:
    return {
        name: _structured_sha256(optimizer.state_dict())
        for name, optimizer in _flatten_named_objects(groups)
    }


def _assert_hashes_unchanged(
    *,
    before: dict[str, str],
    after: dict[str, str],
    label: str,
) -> list[dict[str, object]]:
    if set(before) != set(after):
        raise RuntimeError(f"{label} identity changed during Actor federation")
    rows = []
    for name in sorted(before):
        zero_drift = before[name] == after[name]
        if not zero_drift:
            raise RuntimeError(f"{label} drifted during Actor federation: {name}")
        rows.append(
            {
                "name": name,
                "before_sha256": before[name],
                "after_sha256": after[name],
                "zero_drift": True,
            }
        )
    return rows


def _shared_parameter_evidence(before, after) -> list[dict[str, object]]:
    rows = []
    for agent_index, (old, new) in enumerate(zip(before, after)):
        for key in SHARED_ACTOR_KEYS:
            delta = new[key].double() - old[key].double()
            rows.append(
                {
                    "agent_index": agent_index,
                    "key": key,
                    "before_sha256": _tensor_sha256(old[key]),
                    "after_sha256": _tensor_sha256(new[key]),
                    "l2_drift": float(
                        torch.linalg.vector_norm(delta.reshape(-1)).item()
                    ),
                    "changed": not torch.equal(old[key], new[key]),
                }
            )
    return rows


def _snapshot_local_actor_state(actors) -> list[dict[str, torch.Tensor]]:
    snapshots = []
    for actor in actors:
        snapshots.append(
            {
                key: value.detach().cpu().clone()
                for key, value in actor.state_dict().items()
                if key not in SHARED_ACTOR_KEYS
            }
        )
    return snapshots


def _assert_local_actor_unchanged(before, actors) -> list[dict[str, object]]:
    rows = []
    for index, (snapshot, actor) in enumerate(zip(before, actors)):
        current = {
            key: value.detach().cpu()
            for key, value in actor.state_dict().items()
            if key not in SHARED_ACTOR_KEYS
        }
        if set(snapshot) != set(current):
            raise RuntimeError("local actor state keys changed during federation")
        changed = [
            key
            for key in sorted(snapshot)
            if not torch.equal(snapshot[key], current[key])
        ]
        if changed:
            raise RuntimeError(
                f"local actor parameters drifted during federation: {changed}"
            )
        rows.append(
            {
                "agent_index": index,
                "changed_keys": changed,
                "zero_drift": True,
            }
        )
    return rows


class DynamicActorFederationController:
    def __init__(
        self,
        *,
        method_id: str,
        base_env,
        actors,
        actor_optimizers,
        adjacency_mode: str,
        fed_round_every: int,
        formal_fed_round_every: int,
        fed_alpha: float,
        topology_beta: float,
        similarity_temperature: float,
        self_weight_floor: float,
        protected_modules=None,
        protected_optimizers=None,
    ) -> None:
        self.method_id = str(method_id)
        if self.method_id not in METHOD_IDS:
            raise ValueError(f"unsupported dynamic actor method: {method_id}")
        self.base_env = base_env
        self.actors = list(actors)
        self.actor_optimizers = list(actor_optimizers)
        self.adjacency_mode = str(adjacency_mode)
        self.fed_round_every = int(fed_round_every)
        self.formal_fed_round_every = int(formal_fed_round_every)
        self.fed_alpha = float(fed_alpha)
        self.topology_beta = float(topology_beta)
        self.similarity_temperature = float(similarity_temperature)
        self.self_weight_floor = float(self_weight_floor)
        self.protected_modules = dict(protected_modules or {})
        self.protected_optimizers = dict(protected_optimizers or {})

        static_profile = build_area_profiles_v2(
            self.base_env.net_orig,
            self.base_env.areas,
        )
        self.static_feature_names = list(static_profile["feature_names"])
        self.static_profile = np.asarray(
            static_profile["values"],
            dtype=np.float64,
        )
        self.profile_similarity = build_similarity_matrix(
            self.static_profile,
            temperature=self.similarity_temperature,
        )
        self.base_adjacency = get_agent_adjacency(
            self.base_env.net_orig,
            self.base_env.areas,
            device="cpu",
            mode=self.adjacency_mode,
            normalize=True,
            verbose=False,
        ).detach().cpu()
        self.window = (
            DynamicActorWindow(
                num_agents=len(self.actors),
                fed_round_every=self.fed_round_every,
            )
            if self.method_id in DYNAMIC_METHOD_IDS
            else None
        )
        self.window_start = capture_shared_actor_state(self.actors)

    @property
    def enabled(self) -> bool:
        return self.method_id != "control_none_local"

    @property
    def uses_dynamic_window(self) -> bool:
        return self.window is not None

    def record_pre_action(self, *, epoch: int) -> None:
        if self.window is None:
            return
        snapshot = self.base_env.capture_pre_action_federation_state(
            self.adjacency_mode
        )
        self.window.record(
            epoch=int(epoch),
            state_values=snapshot["state_values"],
            agent_adjacency=snapshot["agent_adjacency"],
            topology_sha256=snapshot["topology_sha256"],
            sample_phase=snapshot["sample_phase"],
        )

    def mark_epoch_complete(self, *, epoch: int) -> None:
        if self.window is not None:
            self.window.mark_epoch_complete(int(epoch))

    def aggregate(
        self,
        *,
        epoch: int,
        trace_context: dict[str, object],
    ) -> dict[str, object] | None:
        epoch_value = int(epoch)
        if not self.enabled:
            return None
        if epoch_value % self.fed_round_every != 0:
            return None

        topology_matched = self.method_id in TOPOLOGY_MATCHED_METHOD_IDS
        current_snapshot = (
            self.base_env.capture_pre_action_federation_state(
                self.adjacency_mode
            )
            if topology_matched
            else None
        )
        current_topology_sha256 = (
            str(current_snapshot["topology_sha256"])
            if current_snapshot is not None
            else None
        )
        end_state = capture_shared_actor_state(self.actors)
        deltas = compute_actor_deltas(self.window_start, end_state)
        cosine_result = build_cosine_gate(deltas)

        window_summary = None
        window_adjacency = None
        dynamic_features = None
        dynamic_similarity = None
        topology_counts: Counter[str] = Counter()
        if self.window is not None:
            window_summary = self.window.summarize(
                end_epoch=epoch_value,
                current_topology_sha256=(
                    current_topology_sha256 if topology_matched else None
                ),
            )
            topology_counts.update(
                {
                    str(key): int(value)
                    for key, value in window_summary[
                        "topology_sha256_counts"
                    ].items()
                }
            )
        matched_transition_count = (
            int(window_summary["transition_count"])
            if window_summary is not None
            else 0
        )
        total_window_transition_count = (
            int(window_summary["total_transition_count"])
            if window_summary is not None
            else 0
        )
        skip_reason = ""
        federation_applied = True
        if (
            topology_matched
            and matched_transition_count < MIN_MATCHED_TRANSITIONS
        ):
            federation_applied = False
            skip_reason = "insufficient_current_topology_transitions"

        if self.window is not None and federation_applied:
            if (
                window_summary["mean_state"] is None
                or window_summary["mean_adjacency"] is None
            ):
                raise RuntimeError("federation window summary is empty")
            window_adjacency = torch.tensor(
                window_summary["mean_adjacency"],
                dtype=torch.float32,
            )
            dynamic_features = np.concatenate(
                [
                    self.static_profile,
                    np.asarray(
                        window_summary["mean_state"],
                        dtype=np.float64,
                    ),
                ],
                axis=1,
            )
            dynamic_similarity = build_similarity_matrix(
                dynamic_features,
                temperature=self.similarity_temperature,
            )

        gate = (
            cosine_result["gate"]
            if self.method_id.endswith("_gate")
            else None
        )
        local_before = _snapshot_local_actor_state(self.actors)
        protected_modules_before = _capture_protected_modules(
            self.protected_modules
        )
        protected_optimizers_before = _capture_protected_optimizers(
            self.protected_optimizers
        )
        actor_optimizer_before = [
            _structured_sha256(optimizer.state_dict())
            for optimizer in self.actor_optimizers
        ]

        if federation_applied:
            pipeline = build_method_weight_pipeline(
                method_id=self.method_id,
                base_adjacency=self.base_adjacency,
                window_adjacency=window_adjacency,
                profile_similarity=self.profile_similarity,
                dynamic_similarity=dynamic_similarity,
                gate=gate,
                topology_beta=self.topology_beta,
                self_weight_floor=self.self_weight_floor,
                fed_alpha=self.fed_alpha,
            )
            changes = synchronous_mix_shared_actor(
                self.actors,
                pipeline["final_coefficients"],
            )
            optimizer_events = selective_reset_actor_adam_state(
                actors=self.actors,
                actor_optimizers=self.actor_optimizers,
                changed_keys_by_agent=[
                    row["changed_keys"] for row in changes
                ],
            )
        else:
            identity = torch.eye(len(self.actors), dtype=torch.float32)
            pipeline = {
                "raw_weights": identity,
                "normalized_weights": identity,
                "pre_alpha_weights": identity,
                "final_coefficients": identity,
                "gate_applied": False,
                "self_floor_applied": False,
                "effective_self": [1.0] * len(self.actors),
                "neighbor_mass": [0.0] * len(self.actors),
            }
            changes = [
                {
                    "agent_index": index,
                    "changed_keys": [],
                    "l2_delta": 0.0,
                }
                for index in range(len(self.actors))
            ]
            optimizer_events = [
                {
                    "agent_index": index,
                    "local_optimizer_state_preserved": True,
                    "preserved_shared_keys": list(SHARED_ACTOR_KEYS),
                    "reset_keys": [],
                    "federation_skipped": True,
                }
                for index in range(len(self.actors))
            ]

        local_drift = _assert_local_actor_unchanged(local_before, self.actors)
        after_state = capture_shared_actor_state(self.actors)
        protected_module_drift = _assert_hashes_unchanged(
            before=protected_modules_before,
            after=_capture_protected_modules(self.protected_modules),
            label="protected module",
        )
        protected_optimizer_drift = _assert_hashes_unchanged(
            before=protected_optimizers_before,
            after=_capture_protected_optimizers(self.protected_optimizers),
            label="protected optimizer",
        )
        actor_optimizer_after = [
            _structured_sha256(optimizer.state_dict())
            for optimizer in self.actor_optimizers
        ]
        actor_optimizer_state_evidence = [
            {
                "agent_index": index,
                "before_sha256": before,
                "after_sha256": after,
                "zero_drift": before == after,
            }
            for index, (before, after) in enumerate(
                zip(actor_optimizer_before, actor_optimizer_after)
            )
        ]
        if not federation_applied and any(
            not row["zero_drift"]
            for row in actor_optimizer_state_evidence
        ):
            raise RuntimeError("Actor optimizer drifted during skipped federation")

        trace = {
            "schema_version": 2,
            "epoch": epoch_value,
            "window_epoch_start": (
                int(window_summary["epoch_start"])
                if window_summary is not None
                else epoch_value - self.fed_round_every + 1
            ),
            "window_epoch_end": epoch_value,
            "valid_transition_count": (
                matched_transition_count
                if window_summary is not None
                else 0
            ),
            "total_window_transition_count": total_window_transition_count,
            "matched_transition_count": matched_transition_count,
            "min_matched_transitions": MIN_MATCHED_TRANSITIONS,
            "current_topology_sha256": current_topology_sha256,
            "current_topology_stats": (
                dict(current_snapshot["topology_stats"])
                if current_snapshot is not None
                else None
            ),
            "topology_match_required": topology_matched,
            "federation_applied": federation_applied,
            "skip_reason": skip_reason,
            "window_closed_after_round": True,
            "window_delta_baseline_advanced": True,
            "formal_fed_round_every": self.formal_fed_round_every,
            "runtime_fed_round_every": self.fed_round_every,
            "smoke_override": (
                self.fed_round_every != self.formal_fed_round_every
            ),
            "method_id": self.method_id,
            "shared_actor_manifest": list(SHARED_ACTOR_KEYS),
            "static_feature_names": self.static_feature_names,
            "dynamic_state_feature_names": [
                "area_p_load_over_base_area_p_load",
                "area_q_load_over_base_area_p_load",
                "area_available_pv_over_base_area_p_load",
                "upstream_voltage_pu",
            ],
            "base_area_p_loads": np.asarray(
                self.base_env.dynamic_actor_base_area_p_loads,
                dtype=float,
            ).tolist(),
            "upstream_buses": [
                int(bus)
                for bus in self.base_env.dynamic_actor_upstream_buses
            ],
            "static_profile": self.static_profile.tolist(),
            "window_state": (
                np.asarray(window_summary["mean_state"], dtype=float).tolist()
                if (
                    window_summary is not None
                    and window_summary["mean_state"] is not None
                )
                else None
            ),
            "dynamic_features": (
                dynamic_features.tolist()
                if dynamic_features is not None
                else None
            ),
            "base_adjacency": _tensor_rows(self.base_adjacency),
            "base_adjacency_sha256": _json_sha256(
                _tensor_rows(self.base_adjacency)
            ),
            "window_adjacency": (
                _tensor_rows(window_adjacency)
                if window_adjacency is not None
                else None
            ),
            "window_adjacency_sha256": (
                _json_sha256(_tensor_rows(window_adjacency))
                if window_adjacency is not None
                else None
            ),
            "window_topology_sha256_counts": dict(
                sorted(topology_counts.items())
            ),
            "window_sample_phase": (
                str(window_summary["sample_phase"])
                if window_summary is not None
                else None
            ),
            "profile_similarity": _tensor_rows(self.profile_similarity),
            "dynamic_similarity": (
                _tensor_rows(dynamic_similarity)
                if dynamic_similarity is not None
                else None
            ),
            "raw_weights": _tensor_rows(pipeline["raw_weights"]),
            "gate_matrix": _tensor_rows(cosine_result["gate"]),
            "gate_applied": bool(pipeline["gate_applied"]),
            "cosine_matrix": _tensor_rows(cosine_result["cosine"]),
            "delta_norms": cosine_result["delta_norms"],
            "delta_sha256": [_tensor_sha256(delta) for delta in deltas],
            "normalized_weights": _tensor_rows(
                pipeline["normalized_weights"]
            ),
            "pre_alpha_weights": _tensor_rows(
                pipeline["pre_alpha_weights"]
            ),
            "final_coefficients": _tensor_rows(
                pipeline["final_coefficients"]
            ),
            "self_floor_applied": bool(pipeline["self_floor_applied"]),
            "effective_self": pipeline["effective_self"],
            "neighbor_mass": pipeline["neighbor_mass"],
            "actor_changes": changes,
            "shared_parameter_drift": _shared_parameter_evidence(
                end_state,
                after_state,
            ),
            "local_actor_drift": local_drift,
            "protected_module_drift": protected_module_drift,
            "protected_optimizer_drift": protected_optimizer_drift,
            "optimizer_events": optimizer_events,
            "actor_optimizer_state_evidence": (
                actor_optimizer_state_evidence
            ),
            "shared_state_before_sha256": _json_sha256(
                [
                    {
                        key: value.double().tolist()
                        for key, value in snapshot.items()
                    }
                    for snapshot in end_state
                ]
            ),
            "shared_state_after_sha256": _json_sha256(
                [
                    {
                        key: value.double().tolist()
                        for key, value in snapshot.items()
                    }
                    for snapshot in after_state
                ]
            ),
            "critic_federation": "forbidden_not_invoked",
            "bus_encoder_federation": "forbidden_not_invoked",
            **trace_context,
        }

        self.window_start = after_state
        if self.window is not None:
            start_epoch = int(window_summary["epoch_start"])
            self.window.advance_after_round(end_epoch=epoch_value)
            if start_epoch <= 0:
                raise RuntimeError("invalid dynamic window start")
        return trace
