from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from gnn_utils import get_agent_adjacency
from q1_vvc_protocol import pv_sgen_indices
from topology_utils import topology_hash, topology_validation_stats


DYNAMIC_STATE_FEATURE_NAMES = (
    "area_p_load_over_base_area_p_load",
    "area_q_load_over_base_area_p_load",
    "area_available_pv_over_base_area_p_load",
    "upstream_voltage_pu",
)


def _active_mask(table) -> np.ndarray:
    if "in_service" not in table.columns:
        return np.ones(len(table), dtype=bool)
    return table["in_service"].astype(bool).to_numpy()


def _active_bus_adjacency(net) -> dict[int, set[int]]:
    buses = {int(bus): set() for bus in net.bus.index.tolist()}

    if hasattr(net, "line") and net.line is not None:
        for row in net.line.itertuples(index=False):
            if not bool(getattr(row, "in_service", True)):
                continue
            source = int(getattr(row, "from_bus"))
            target = int(getattr(row, "to_bus"))
            buses.setdefault(source, set()).add(target)
            buses.setdefault(target, set()).add(source)

    if hasattr(net, "trafo") and net.trafo is not None:
        for row in net.trafo.itertuples(index=False):
            if not bool(getattr(row, "in_service", True)):
                continue
            source = int(getattr(row, "hv_bus"))
            target = int(getattr(row, "lv_bus"))
            buses.setdefault(source, set()).add(target)
            buses.setdefault(target, set()).add(source)
    return buses


def select_frozen_upstream_buses(
    base_net,
    areas: Iterable[Sequence[int]],
    *,
    slack_bus: int,
) -> list[int]:
    adjacency = _active_bus_adjacency(base_net)
    slack = int(slack_bus)
    distances = {slack: 0}
    queue: deque[int] = deque([slack])
    while queue:
        current = queue.popleft()
        for neighbor in sorted(adjacency.get(current, ())):
            if neighbor in distances:
                continue
            distances[neighbor] = distances[current] + 1
            queue.append(neighbor)

    upstream = []
    for area in areas:
        candidates = sorted(int(bus) for bus in area)
        if not candidates:
            raise ValueError("areas must be nonempty")
        unreachable = [bus for bus in candidates if bus not in distances]
        if unreachable:
            raise ValueError(
                f"area contains buses unreachable from slack: {unreachable}"
            )
        upstream.append(min(candidates, key=lambda bus: (distances[bus], bus)))
    return upstream


def compute_base_area_p_loads(
    net,
    areas: Iterable[Sequence[int]],
    initial_load_p,
) -> np.ndarray:
    loads = net.load
    initial = np.asarray(initial_load_p, dtype=np.float64).reshape(-1)
    if len(loads) != len(initial):
        raise ValueError("initial_load_p length must match net.load")
    if not np.isfinite(initial).all():
        raise ValueError("initial_load_p must be finite")
    active = _active_mask(loads)
    buses = loads["bus"].to_numpy(dtype=int)

    result = []
    for area in areas:
        area_set = {int(bus) for bus in area}
        mask = active & np.asarray([bus in area_set for bus in buses])
        base = float(initial[mask].sum())
        if not np.isfinite(base) or base <= 0.0:
            raise ValueError("base_area_p_load must be finite and positive")
        result.append(base)
    return np.asarray(result, dtype=np.float64)


def capture_pre_action_federation_state(
    *,
    net,
    areas: Iterable[Sequence[int]],
    base_area_p_loads,
    upstream_buses: Sequence[int],
    adjacency_mode: str,
) -> dict[str, object]:
    area_values = [np.asarray(area, dtype=int).reshape(-1) for area in areas]
    base_loads = np.asarray(base_area_p_loads, dtype=np.float64).reshape(-1)
    if len(area_values) != len(base_loads):
        raise ValueError("base_area_p_loads length must match areas")
    if len(upstream_buses) != len(area_values):
        raise ValueError("upstream_buses length must match areas")
    if not np.isfinite(base_loads).all() or np.any(base_loads <= 0):
        raise ValueError("base_area_p_loads must be finite and positive")

    slack_values = net.ext_grid["bus"].to_numpy(dtype=int)
    if slack_values.size != 1:
        raise ValueError("exactly one slack/ext_grid bus is required")
    required_buses = sorted(
        {int(bus) for area in area_values for bus in area.tolist()}
    )
    topology_stats = topology_validation_stats(
        net,
        slack_bus=int(slack_values[0]),
        required_buses=required_buses,
    )
    if (
        not bool(topology_stats["topology_is_connected"])
        or not bool(topology_stats["topology_is_radial"])
        or float(topology_stats["served_load_ratio"]) < 1.0 - 1e-12
    ):
        raise ValueError("current in-service topology is invalid")

    load_active = _active_mask(net.load)
    load_buses = net.load["bus"].to_numpy(dtype=int)
    load_p = net.load["p_mw"].to_numpy(dtype=np.float64)
    load_q = net.load["q_mvar"].to_numpy(dtype=np.float64)
    if not np.isfinite(load_p[load_active]).all():
        raise ValueError("current load p_mw must be finite")
    if not np.isfinite(load_q[load_active]).all():
        raise ValueError("current load q_mvar must be finite")

    state_rows = []
    for index, (area, base, upstream_bus) in enumerate(
        zip(area_values, base_loads, upstream_buses)
    ):
        area_set = {int(bus) for bus in area.tolist()}
        area_load_mask = load_active & np.asarray(
            [bus in area_set for bus in load_buses]
        )
        area_p = float(load_p[area_load_mask].sum())
        area_q = float(load_q[area_load_mask].sum())

        available_pv = 0.0
        if hasattr(net, "sgen") and net.sgen is not None and len(net.sgen) > 0:
            indices = pv_sgen_indices(net, buses=area)
            if indices:
                rows = net.sgen.loc[indices]
                if "in_service" in rows.columns:
                    rows = rows[rows["in_service"].astype(bool)]
                if "p_available_mw" not in rows.columns:
                    raise ValueError("PV rows must expose p_available_mw")
                values = rows["p_available_mw"].to_numpy(dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("p_available_mw must be finite")
                available_pv = float(values.sum())

        if int(upstream_bus) not in net.res_bus.index:
            raise ValueError(f"upstream bus has no power-flow result: {upstream_bus}")
        upstream_voltage = float(net.res_bus.at[int(upstream_bus), "vm_pu"])
        row = np.asarray(
            [
                area_p / base,
                area_q / base,
                available_pv / base,
                upstream_voltage,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(row).all():
            raise ValueError(f"pre-action state must be finite for agent {index}")
        state_rows.append(row)

    adjacency = get_agent_adjacency(
        net,
        area_values,
        device="cpu",
        mode=str(adjacency_mode),
        normalize=True,
        verbose=False,
    ).detach().cpu()
    if not np.isfinite(adjacency.numpy()).all():
        raise ValueError("agent adjacency must be finite")

    return {
        "schema_version": 1,
        "sample_phase": "pre_action",
        "feature_names": list(DYNAMIC_STATE_FEATURE_NAMES),
        "state_values": np.asarray(state_rows, dtype=np.float64).tolist(),
        "base_area_p_loads": base_loads.tolist(),
        "upstream_buses": [int(bus) for bus in upstream_buses],
        "agent_adjacency": adjacency.tolist(),
        "topology_sha256": topology_hash(net),
        "topology_stats": topology_stats,
    }


@dataclass
class _TransitionSample:
    topology_sha256: str
    sample_phase: str
    state_values: np.ndarray
    agent_adjacency: np.ndarray


@dataclass
class _EpochAccumulator:
    samples: list[_TransitionSample] = field(default_factory=list)
    complete: bool = False


@dataclass
class DynamicActorWindow:
    num_agents: int
    fed_round_every: int
    _epochs: dict[int, _EpochAccumulator] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.num_agents = int(self.num_agents)
        self.fed_round_every = int(self.fed_round_every)
        if self.num_agents <= 1:
            raise ValueError("num_agents must be greater than one")
        if self.fed_round_every <= 0:
            raise ValueError("fed_round_every must be positive")

    def record(
        self,
        *,
        epoch: int,
        state_values,
        agent_adjacency,
        topology_sha256: str = "legacy_unavailable",
        sample_phase: str = "pre_action",
    ) -> None:
        epoch_value = int(epoch)
        state = np.asarray(state_values, dtype=np.float64)
        adjacency = np.asarray(agent_adjacency, dtype=np.float64)
        topology = str(topology_sha256).strip().lower()
        phase = str(sample_phase).strip()
        if state.shape != (self.num_agents, 4):
            raise ValueError(
                f"state_values shape must be ({self.num_agents}, 4)"
            )
        if adjacency.shape != (self.num_agents, self.num_agents):
            raise ValueError("agent_adjacency shape mismatch")
        if not np.isfinite(state).all() or not np.isfinite(adjacency).all():
            raise ValueError("window samples must be finite")
        if np.any(adjacency < 0):
            raise ValueError("agent_adjacency must be nonnegative")
        if phase != "pre_action":
            raise ValueError("only pre_action training samples are valid")
        if topology != "legacy_unavailable" and (
            len(topology) != 64
            or any(character not in "0123456789abcdef" for character in topology)
        ):
            raise ValueError("topology_sha256 must be a lowercase SHA256")

        accumulator = self._epochs.get(epoch_value)
        if accumulator is None:
            accumulator = _EpochAccumulator()
            self._epochs[epoch_value] = accumulator
        if accumulator.complete:
            raise RuntimeError("cannot record into a completed epoch")
        accumulator.samples.append(
            _TransitionSample(
                topology_sha256=topology,
                sample_phase=phase,
                state_values=state.copy(),
                agent_adjacency=adjacency.copy(),
            )
        )

    def mark_epoch_complete(self, epoch: int) -> None:
        epoch_value = int(epoch)
        accumulator = self._epochs.get(epoch_value)
        if accumulator is None or not accumulator.samples:
            raise RuntimeError("cannot complete an epoch without valid transitions")
        accumulator.complete = True

    def summarize(
        self,
        *,
        end_epoch: int,
        current_topology_sha256: str | None = None,
    ) -> dict[str, object]:
        end_value = int(end_epoch)
        start_value = end_value - self.fed_round_every + 1
        expected = list(range(start_value, end_value + 1))
        if start_value < 1 or any(
            epoch not in self._epochs or not self._epochs[epoch].complete
            for epoch in expected
        ):
            raise RuntimeError(
                "window does not contain the required complete epochs"
            )

        samples = [
            sample
            for epoch in expected
            for sample in self._epochs[epoch].samples
        ]
        total_transition_count = len(samples)
        if total_transition_count <= 0:
            raise RuntimeError("window has no valid transitions")
        topology_counts = Counter(
            sample.topology_sha256 for sample in samples
        )
        selected_topology = (
            None
            if current_topology_sha256 is None
            else str(current_topology_sha256).strip().lower()
        )
        selected = (
            samples
            if selected_topology is None
            else [
                sample
                for sample in samples
                if sample.topology_sha256 == selected_topology
            ]
        )
        transition_count = len(selected)
        if transition_count:
            state_sum = sum(
                (sample.state_values for sample in selected),
                np.zeros((self.num_agents, 4), dtype=np.float64),
            )
            adjacency_sum = sum(
                (sample.agent_adjacency for sample in selected),
                np.zeros(
                    (self.num_agents, self.num_agents),
                    dtype=np.float64,
                ),
            )
            mean_state = state_sum / float(transition_count)
            mean_adjacency = adjacency_sum / float(transition_count)
        else:
            mean_state = None
            mean_adjacency = None
        return {
            "schema_version": 2,
            "epoch_start": start_value,
            "epoch_end": end_value,
            "epoch_count": self.fed_round_every,
            "transition_count": int(transition_count),
            "total_transition_count": int(total_transition_count),
            "selected_topology_sha256": selected_topology,
            "topology_sha256_counts": dict(sorted(topology_counts.items())),
            "sample_phase": "pre_action",
            "mean_state": mean_state,
            "mean_adjacency": mean_adjacency,
        }

    def advance_after_round(self, *, end_epoch: int) -> None:
        end_value = int(end_epoch)
        self._epochs = {
            epoch: accumulator
            for epoch, accumulator in self._epochs.items()
            if epoch > end_value
        }
