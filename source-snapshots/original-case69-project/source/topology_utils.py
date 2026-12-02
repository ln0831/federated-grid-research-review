"""Topology utilities for pandapower-based distribution network environments.

Key features:
- Snapshot/restore topology using `in_service` flags for buses and network elements.
- Random line outage sampling and application.
- Connectivity statistics (number of connected components) from current topology.

Design notes:
- We do NOT import pandapower here; callers pass in a `net` object.
- We consider only `in_service` edges when building connectivity.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TopologySnapshot:
    bus_in_service: Optional[np.ndarray] = None
    line_in_service: Optional[np.ndarray] = None
    trafo_in_service: Optional[np.ndarray] = None
    load_in_service: Optional[np.ndarray] = None
    sgen_in_service: Optional[np.ndarray] = None
    shunt_in_service: Optional[np.ndarray] = None


def _capture_in_service(table) -> Optional[np.ndarray]:
    if table is None or len(table) == 0:
        return None
    if "in_service" not in table.columns:
        return np.ones(len(table), dtype=bool)
    return table["in_service"].values.astype(bool).copy()


def _restore_in_service(table, values: Optional[np.ndarray]) -> None:
    if values is None or table is None or len(table) == 0:
        return
    if "in_service" not in table.columns:
        table["in_service"] = True
    table.loc[:, "in_service"] = values


def snapshot_topology(net) -> TopologySnapshot:
    """Capture current `in_service` flags of buses and network elements."""
    snap = TopologySnapshot()
    snap.bus_in_service = _capture_in_service(getattr(net, "bus", None))
    snap.line_in_service = _capture_in_service(getattr(net, "line", None))
    snap.trafo_in_service = _capture_in_service(getattr(net, "trafo", None))
    snap.load_in_service = _capture_in_service(getattr(net, "load", None))
    snap.sgen_in_service = _capture_in_service(getattr(net, "sgen", None))
    snap.shunt_in_service = _capture_in_service(getattr(net, "shunt", None))
    return snap


def restore_topology(net, snap: TopologySnapshot) -> None:
    """Restore `in_service` flags from a snapshot."""
    _restore_in_service(getattr(net, "bus", None), snap.bus_in_service)
    _restore_in_service(getattr(net, "line", None), snap.line_in_service)
    _restore_in_service(getattr(net, "trafo", None), snap.trafo_in_service)
    _restore_in_service(getattr(net, "load", None), snap.load_in_service)
    _restore_in_service(getattr(net, "sgen", None), snap.sgen_in_service)
    _restore_in_service(getattr(net, "shunt", None), snap.shunt_in_service)


def topology_hash(net) -> str:
    """Return a deterministic hash of the energized network structure."""
    payload: Dict[str, object] = {"bus": [], "line": [], "trafo": []}
    if hasattr(net, "bus") and net.bus is not None:
        has_status = "in_service" in net.bus.columns
        payload["bus"] = [
            [int(idx), bool(row["in_service"]) if has_status else True]
            for idx, row in net.bus.sort_index().iterrows()
        ]
    if hasattr(net, "line") and net.line is not None:
        has_status = "in_service" in net.line.columns
        payload["line"] = [
            [
                int(idx),
                int(row["from_bus"]),
                int(row["to_bus"]),
                bool(row["in_service"]) if has_status else True,
            ]
            for idx, row in net.line.sort_index().iterrows()
        ]
    if hasattr(net, "trafo") and net.trafo is not None:
        has_status = "in_service" in net.trafo.columns
        payload["trafo"] = [
            [
                int(idx),
                int(row["hv_bus"]),
                int(row["lv_bus"]),
                bool(row["in_service"]) if has_status else True,
            ]
            for idx, row in net.trafo.sort_index().iterrows()
        ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _line_adjacency_with_ids(net) -> Dict[int, List[Tuple[int, int]]]:
    buses = [int(idx) for idx in getattr(net, "bus", []).index]
    adjacency: Dict[int, List[Tuple[int, int]]] = {bus: [] for bus in buses}
    if not (hasattr(net, "line") and net.line is not None):
        return adjacency
    has_status = "in_service" in net.line.columns
    for idx, row in net.line.iterrows():
        if has_status and not bool(row["in_service"]):
            continue
        u = int(row["from_bus"])
        v = int(row["to_bus"])
        adjacency.setdefault(u, []).append((v, int(idx)))
        adjacency.setdefault(v, []).append((u, int(idx)))
    return adjacency


def in_service_path_line_indices(net, start_bus: int, end_bus: int) -> List[int]:
    """Return the unique energized line path between two buses in a radial base grid."""
    start = int(start_bus)
    target = int(end_bus)
    adjacency = _line_adjacency_with_ids(net)
    queue = [start]
    parent: Dict[int, Tuple[int, int]] = {}
    seen = {start}
    while queue:
        bus = queue.pop(0)
        if bus == target:
            break
        for neighbor, line_idx in adjacency.get(bus, []):
            if neighbor in seen:
                continue
            seen.add(neighbor)
            parent[int(neighbor)] = (int(bus), int(line_idx))
            queue.append(int(neighbor))
    if target not in seen:
        return []
    path: List[int] = []
    cursor = target
    while cursor != start:
        previous, line_idx = parent[cursor]
        path.append(int(line_idx))
        cursor = int(previous)
    path.reverse()
    return path


def bus_hop_distances(net, start_bus: int) -> Dict[int, int]:
    adjacency = _line_adjacency_with_ids(net)
    start = int(start_bus)
    distances = {start: 0}
    queue = [start]
    while queue:
        bus = queue.pop(0)
        for neighbor, _ in adjacency.get(bus, []):
            neighbor = int(neighbor)
            if neighbor in distances:
                continue
            distances[neighbor] = distances[bus] + 1
            queue.append(neighbor)
    return distances


def active_line_loss_mw(net) -> float:
    if not (hasattr(net, "res_line") and net.res_line is not None):
        raise RuntimeError("power-flow line results are unavailable")
    if "pl_mw" not in net.res_line.columns:
        raise RuntimeError("power-flow line loss column pl_mw is unavailable")
    value = float(np.nansum(net.res_line["pl_mw"].to_numpy(dtype=float)))
    if not np.isfinite(value) or value < 0.0:
        raise RuntimeError(f"invalid active line loss: {value!r}")
    return value


def build_branch_exchange_candidates(
    net,
    tie_line_indices: Sequence[int],
    *,
    case_label: str,
    source_id: str,
) -> List[Dict[str, object]]:
    """Expand normally-open ties into close-one/open-one branch-exchange cells."""
    candidates: List[Dict[str, object]] = []
    if not (hasattr(net, "line") and net.line is not None):
        return candidates
    for tie_idx in sorted(int(value) for value in tie_line_indices):
        if tie_idx not in net.line.index:
            raise ValueError(f"unknown tie line index: {tie_idx}")
        tie = net.line.loc[tie_idx]
        if "in_service" in net.line.columns and bool(tie["in_service"]):
            raise ValueError(f"tie line {tie_idx} must be normally open")
        tie_from = int(tie["from_bus"])
        tie_to = int(tie["to_bus"])
        path = in_service_path_line_indices(net, tie_from, tie_to)
        if not path:
            raise ValueError(
                f"normally-open tie {tie_idx} does not connect two buses in the energized base grid"
            )
        for open_idx in path:
            opened = net.line.loc[int(open_idx)]
            candidates.append(
                {
                    "candidate_id": (
                        f"{case_label}_tie{tie_idx}_open{int(open_idx)}"
                    ),
                    "source_id": str(source_id),
                    "tie_line_idx": int(tie_idx),
                    "tie_from_bus": tie_from,
                    "tie_to_bus": tie_to,
                    "open_line_idx": int(open_idx),
                    "open_from_bus": int(opened["from_bus"]),
                    "open_to_bus": int(opened["to_bus"]),
                    "cycle_line_indices": [*map(int, path), int(tie_idx)],
                }
            )
    return candidates


def validate_branch_exchange_candidate(net, candidate: Dict[str, object]) -> Tuple[int, int]:
    """Validate one physical close-tie/open-line branch-exchange command."""
    if not (hasattr(net, "line") and net.line is not None):
        raise ValueError("branch exchange requires a line table")
    for key in ("tie_line_idx", "open_line_idx"):
        if key not in candidate:
            raise ValueError(f"branch exchange candidate is missing {key}")
    try:
        tie_idx = int(candidate["tie_line_idx"])
        open_idx = int(candidate["open_line_idx"])
    except (TypeError, ValueError) as exc:
        raise ValueError("branch exchange line indices must be integers") from exc
    if tie_idx == open_idx:
        raise ValueError("branch exchange tie and open line must be distinct")
    if tie_idx not in net.line.index:
        raise ValueError(f"unknown tie line index: {tie_idx}")
    if open_idx not in net.line.index:
        raise ValueError(f"unknown open line index: {open_idx}")

    if "in_service" in net.line.columns:
        if bool(net.line.at[tie_idx, "in_service"]):
            raise ValueError(f"tie line {tie_idx} must be normally open")
        if not bool(net.line.at[open_idx, "in_service"]):
            raise ValueError(f"open line {open_idx} must be energized before exchange")

    for line_idx, role in ((tie_idx, "tie"), (open_idx, "open")):
        row = net.line.loc[line_idx]
        from_bus = int(row["from_bus"])
        to_bus = int(row["to_bus"])
        if from_bus == to_bus:
            raise ValueError(f"{role} line {line_idx} has identical endpoint buses")
        if hasattr(net, "bus") and net.bus is not None:
            if from_bus not in net.bus.index or to_bus not in net.bus.index:
                raise ValueError(f"{role} line {line_idx} references an unknown bus")
        for field in ("length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka"):
            if field not in net.line.columns:
                raise ValueError(f"line parameter {field} is missing")
            try:
                value = float(row[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"line parameter {field} is invalid for {role} line {line_idx}"
                ) from exc
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"line parameter {field} must be finite and positive for "
                    f"{role} line {line_idx}"
                )

    endpoint_fields = (
        ("tie_from_bus", tie_idx, "from_bus"),
        ("tie_to_bus", tie_idx, "to_bus"),
        ("open_from_bus", open_idx, "from_bus"),
        ("open_to_bus", open_idx, "to_bus"),
    )
    for field, line_idx, column in endpoint_fields:
        if field in candidate and int(candidate[field]) != int(net.line.at[line_idx, column]):
            raise ValueError(
                f"branch exchange candidate {field} does not match line {line_idx}"
            )
    return tie_idx, open_idx


def apply_branch_exchange(net, candidate: Dict[str, object]) -> None:
    """Close the candidate tie and open one sectionalizing line."""
    tie_idx, open_idx = validate_branch_exchange_candidate(net, candidate)
    if "in_service" not in net.line.columns:
        net.line["in_service"] = True
    net.line.at[tie_idx, "in_service"] = True
    net.line.at[open_idx, "in_service"] = False


def reachable_buses_from_slack(net, slack_bus: int) -> set[int]:
    adjacency = _build_bus_adjacency_from_net(net)
    slack = int(slack_bus)
    if slack not in adjacency:
        return set()
    reached = {slack}
    queue = [slack]
    while queue:
        bus = queue.pop(0)
        for neighbor in adjacency.get(bus, []):
            neighbor = int(neighbor)
            if neighbor not in reached:
                reached.add(neighbor)
                queue.append(neighbor)
    return reached


def served_load_ratio(net, slack_bus: int) -> float:
    """Compute the share of active load attached to buses reachable from slack."""
    if not (hasattr(net, "load") and net.load is not None and len(net.load) > 0):
        return 1.0
    reached = reachable_buses_from_slack(net, int(slack_bus))
    loads = net.load
    active = (
        loads["in_service"].astype(bool)
        if "in_service" in loads.columns
        else np.ones(len(loads), dtype=bool)
    )
    demand = np.maximum(0.0, loads["p_mw"].to_numpy(dtype=float))
    total = float(np.sum(demand[np.asarray(active, dtype=bool)]))
    if total <= 1e-12:
        return 1.0
    served_mask = np.asarray(
        [
            bool(is_active) and int(bus) in reached
            for is_active, bus in zip(active, loads["bus"].tolist())
        ],
        dtype=bool,
    )
    return float(np.sum(demand[served_mask]) / total)


def topology_validation_stats(
    net,
    *,
    slack_bus: int,
    required_buses: Sequence[int],
) -> Dict[str, object]:
    """Validate connected radial operation over the required energized buses."""
    nodes = {int(slack_bus), *[int(bus) for bus in required_buses]}
    reached = reachable_buses_from_slack(net, int(slack_bus))
    connected = nodes.issubset(reached)
    component_count, component_sizes = connectivity_stats(net, buses_subset=nodes)

    edge_count = 0
    if hasattr(net, "line") and net.line is not None:
        has_status = "in_service" in net.line.columns
        for _, row in net.line.iterrows():
            if has_status and not bool(row["in_service"]):
                continue
            if int(row["from_bus"]) in nodes and int(row["to_bus"]) in nodes:
                edge_count += 1
    if hasattr(net, "trafo") and net.trafo is not None:
        has_status = "in_service" in net.trafo.columns
        for _, row in net.trafo.iterrows():
            if has_status and not bool(row["in_service"]):
                continue
            if int(row["hv_bus"]) in nodes and int(row["lv_bus"]) in nodes:
                edge_count += 1

    radial = bool(connected and int(component_count) == 1 and edge_count == len(nodes) - 1)
    return {
        "connected_components": int(component_count),
        "component_sizes": list(component_sizes),
        "required_bus_count": int(len(nodes)),
        "reachable_required_bus_count": int(len(nodes.intersection(reached))),
        "energized_edge_count": int(edge_count),
        "topology_is_connected": bool(connected),
        "topology_is_radial": bool(radial),
        "served_load_ratio": float(served_load_ratio(net, int(slack_bus))),
    }


def static_topology_telemetry(
    net,
    *,
    slack_bus: int,
    required_buses: Sequence[int],
) -> Dict[str, object]:
    fingerprint = topology_hash(net)
    stats = topology_validation_stats(
        net,
        slack_bus=int(slack_bus),
        required_buses=required_buses,
    )
    return {
        "requested_change_count": 0,
        "applied_change_count": 0,
        "opened_lines": [],
        "closed_ties": [],
        "topology_hash_before": fingerprint,
        "topology_hash_after": fingerprint,
        "fallback_reason": "",
        "reconfig_candidate_id": "",
        "reconfig_attempt_count": 0,
        "reconfiguration_tier": "static",
        "initialization_loss_ratio": 1.0,
        "open_min_slack_hops": -1,
        **stats,
    }


def apply_strict_branch_exchange(
    net,
    *,
    base_snapshot: TopologySnapshot,
    candidates: Sequence[Dict[str, object]],
    seed: int,
    slack_bus: int,
    required_buses: Sequence[int],
    run_power_flow,
    case_label: str,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Apply a seeded connected radial branch exchange or raise immediately."""
    restore_topology(net, base_snapshot)
    before = topology_hash(net)
    if not candidates:
        raise RuntimeError(
            f"{case_label} reconfiguration failed: candidate catalog is empty"
        )
    try:
        if not bool(run_power_flow()):
            raise RuntimeError("base topology power flow returned false")
        base_loss_mw = active_line_loss_mw(net)
    except Exception as exc:
        raise RuntimeError(
            f"{case_label} reconfiguration failed: base initialization power flow "
            f"or loss extraction failed: {type(exc).__name__}:{exc}"
        ) from exc
    slack_hops = bus_hop_distances(net, int(slack_bus))

    rng = np.random.default_rng(int(seed))
    order = [int(value) for value in rng.permutation(len(candidates)).tolist()]
    reasons: List[str] = []
    for attempt_count, candidate_idx in enumerate(order, start=1):
        restore_topology(net, base_snapshot)
        candidate = dict(candidates[candidate_idx])
        apply_branch_exchange(net, candidate)
        after = topology_hash(net)
        stats = topology_validation_stats(
            net,
            slack_bus=int(slack_bus),
            required_buses=required_buses,
        )
        reason = ""
        if after == before:
            reason = "topology_hash_unchanged"
        elif not bool(stats["topology_is_connected"]):
            reason = "required_bus_disconnected"
        elif float(stats["served_load_ratio"]) < 1.0 - 1e-12:
            reason = "served_load_ratio_below_one"
        elif not bool(stats["topology_is_radial"]):
            reason = "energized_network_not_radial"
        else:
            try:
                if not bool(run_power_flow()):
                    reason = "power_flow_initialization_failure"
            except Exception as exc:
                reason = f"power_flow_initialization_exception:{type(exc).__name__}"
        if reason:
            reasons.append(f"{candidate.get('candidate_id', candidate_idx)}:{reason}")
            continue

        candidate_loss_mw = active_line_loss_mw(net)
        loss_denominator = max(base_loss_mw, 1e-12)
        loss_ratio = float(candidate_loss_mw / loss_denominator)
        opened_line = net.line.loc[int(candidate["open_line_idx"])]
        open_from_bus = int(candidate.get("open_from_bus", opened_line["from_bus"]))
        open_to_bus = int(candidate.get("open_to_bus", opened_line["to_bus"]))
        open_hops = min(
            int(slack_hops.get(open_from_bus, 10**9)),
            int(slack_hops.get(open_to_bus, 10**9)),
        )
        if open_hops >= 10**9:
            raise RuntimeError(
                f"{case_label} reconfiguration failed: opened line is unreachable from slack"
            )
        if str(case_label) == "case141":
            reconfiguration_tier = "stress_curated"
        elif loss_ratio <= 2.0 and open_hops > 2:
            reconfiguration_tier = "primary_reconfiguration"
        else:
            reconfiguration_tier = "stress_reconfiguration"

        telemetry = {
            "requested_change_count": 1,
            "applied_change_count": 1,
            "opened_lines": [int(candidate["open_line_idx"])],
            "closed_ties": [
                [
                    int(candidate["tie_from_bus"]),
                    int(candidate["tie_to_bus"]),
                ]
            ],
            "topology_hash_before": before,
            "topology_hash_after": after,
            "fallback_reason": "",
            "reconfig_candidate_id": str(candidate["candidate_id"]),
            "reconfig_attempt_count": int(attempt_count),
            "reconfiguration_tier": reconfiguration_tier,
            "initialization_loss_ratio": loss_ratio,
            "open_min_slack_hops": int(open_hops),
            **stats,
        }
        return candidate, telemetry

    restore_topology(net, base_snapshot)
    preview = "; ".join(reasons[:8])
    raise RuntimeError(
        f"{case_label} reconfiguration failed: no candidate passed strict "
        f"connectivity/radiality/served-load/power-flow gates; {preview}"
    )


def _eligible_line_indices(net) -> List[int]:
    if not (hasattr(net, "line") and net.line is not None and len(net.line) > 0):
        return []
    if "in_service" not in net.line.columns:
        # assume all in service
        return list(map(int, net.line.index.tolist()))
    return [int(i) for i, row in net.line["in_service"].items() if bool(row)]


def _slack_bus_from_net(net) -> Optional[int]:
    """Best-effort slack/ext_grid bus inference."""
    try:
        if hasattr(net, "ext_grid") and net.ext_grid is not None and len(net.ext_grid) > 0:
            return int(net.ext_grid.bus.values[0])
    except Exception:
        pass
    try:
        if hasattr(net, "bus") and net.bus is not None and len(net.bus) > 0:
            return int(net.bus.index.tolist()[0])
    except Exception:
        pass
    return None


def _is_connected_from_slack(net, slack_bus: int, buses_subset: Optional[Iterable[int]] = None) -> bool:
    """Check if all buses in subset are reachable from slack using in-service edges."""
    adj = _build_bus_adjacency_from_net(net)
    if slack_bus not in adj:
        return False

    if buses_subset is None:
        targets = set(adj.keys())
    else:
        targets = set(int(x) for x in buses_subset)
        targets.add(int(slack_bus))

    # BFS
    seen = {int(slack_bus)}
    stack = [int(slack_bus)]
    while stack:
        u = stack.pop()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                stack.append(v)

    # all targets must be reachable
    return targets.issubset(seen)


def feasible_connected_single_line_outages(
    net,
    *,
    slack_bus: Optional[int] = None,
    buses_subset: Optional[Iterable[int]] = None,
    eligible_lines: Optional[Sequence[int]] = None,
) -> List[int]:
    """Enumerate single-line outages that preserve slack connectivity.

    This is mainly intended for diagnostics and capability checks. When the
    returned list is empty, any connected random-reset policy will silently
    degenerate to the base topology for radial networks.
    """
    if eligible_lines is None:
        eligible = _eligible_line_indices(net)
    else:
        eligible = [int(x) for x in eligible_lines]

    slack = int(slack_bus) if slack_bus is not None else _slack_bus_from_net(net)
    if slack is None:
        return eligible

    snap = snapshot_topology(net)
    feasible: List[int] = []
    for idx in eligible:
        apply_line_outages(net, [int(idx)])
        ok = _is_connected_from_slack(net, int(slack), buses_subset=buses_subset)
        restore_topology(net, snap)
        if ok:
            feasible.append(int(idx))
    return feasible


def deactivate_unsupplied_islands(net) -> None:
    """Set unsupplied islands out of service before running power flow."""
    import pandapower.toolbox as tb

    tb.set_isolated_areas_out_of_service(net)


def unsupplied_valid_bus_stats(net, valid_buses: Iterable[int]) -> Dict[str, object]:
    """Return de-energized valid-bus ids and disconnected load totals."""
    valid = [int(x) for x in valid_buses]
    valid_set = set(valid)

    unsup: List[int] = []
    if hasattr(net, "bus") and net.bus is not None and len(net.bus) > 0 and "in_service" in net.bus.columns:
        unsup = sorted(int(b) for b in valid if not bool(net.bus.at[int(b), "in_service"]))
    else:
        try:
            from pandapower.topology import unsupplied_buses

            unsup = sorted(int(b) for b in unsupplied_buses(net) if int(b) in valid_set)
        except Exception:
            unsup = []

    unsup_set = set(unsup)
    load_p = 0.0
    load_q = 0.0
    if hasattr(net, "load") and net.load is not None and len(net.load) > 0:
        load_rows = net.load[net.load.bus.isin(unsup_set)]
        if len(load_rows) > 0:
            load_p = float(load_rows["p_mw"].sum())
            if "q_mvar" in load_rows.columns:
                load_q = float(load_rows["q_mvar"].sum())

    return {
        "unsupplied_valid_bus_ids": unsup,
        "unsupplied_valid_bus_count": int(len(unsup)),
        "unsupplied_load_p_mw": float(load_p),
        "unsupplied_load_q_mvar": float(load_q),
    }


def sample_line_outages(
    net,
    k: int,
    seed: int = 0,
    *,
    ensure_connected: bool = False,
    slack_bus: Optional[int] = None,
    buses_subset: Optional[Iterable[int]] = None,
    outage_policy: str = "global",
    outage_radius: int = 2,
    center_bus: Optional[int] = None,
    avoid_slack_hops: int = 1,
    max_tries: int = 200,
) -> List[int]:
    """Sample k distinct in-service line indices for outages.

    Compared to the earlier naive implementation, this version is *paper-style robust*:
    - For outage_policy=local, if the r-hop neighborhood has insufficient candidates,
      we automatically expand the neighborhood radius (r -> r+1 -> ...), and finally
      fall back to global sampling if still insufficient.
    - Under ensure_connected=True, we clamp the requested k to the feasible candidate
      set size at every stage to avoid ValueError from numpy.choice.

    Args:
        ensure_connected: if True, try to ensure that all buses in `buses_subset` remain
            reachable from `slack_bus` after outages. If `buses_subset` is None, we require
            the whole network to remain connected to the slack.
        slack_bus: slack/ext_grid bus index; if None and ensure_connected=True, infer from net.
        buses_subset: buses to keep connected to slack.
        outage_policy: 'global' or 'local'. 'local' samples faults inside an r-hop neighborhood.
        outage_radius: initial neighborhood radius for 'local'.
        avoid_slack_hops: avoid faulting lines within <= this hop distance from the slack bus.
        max_tries: random-rejection attempts before falling back to greedy selection.

    Returns:
        List[int]: chosen line indices (may be < k in extreme cases when constraints are tight).
    """
    eligible_all = _eligible_line_indices(net)
    if k <= 0 or len(eligible_all) == 0:
        return []

    k_req = int(k)
    rng = np.random.default_rng(int(seed))

    outage_policy = str(outage_policy).lower()
    if outage_policy not in {"global", "local"}:
        outage_policy = "global"

    eligible = list(eligible_all)

    # -------- Local (paper-style) sampling with automatic radius expansion --------
    if outage_policy == "local":
        slack = int(slack_bus) if slack_bus is not None else _slack_bus_from_net(net)
        subset = list(int(x) for x in buses_subset) if buses_subset is not None else None
        center_pool = subset if subset is not None and len(subset) > 0 else None

        adj = _build_bus_adjacency_from_net(net)

        if center_pool is None and slack is not None:
            center_pool = [int(n) for n in adj.keys() if int(n) != int(slack)]
        if center_pool is None:
            center_pool = [int(n) for n in adj.keys()]

        def bfs_neighborhood(center: int, r: int) -> set:
            seen = {int(center)}
            frontier = [int(center)]
            for _ in range(int(r)):
                nxt = []
                for u in frontier:
                    for v in adj.get(int(u), []):
                        if int(v) not in seen:
                            seen.add(int(v))
                            nxt.append(int(v))
                frontier = nxt
                if not frontier:
                    break
            return seen

        def candidate_lines(nodes: set) -> List[int]:
            cand: List[int] = []
            if hasattr(net, "line") and net.line is not None and len(net.line) > 0:
                has_is = "in_service" in net.line.columns
                for idx, row in net.line.iterrows():
                    if has_is and (not bool(row["in_service"])):
                        continue
                    u = int(row["from_bus"])
                    v = int(row["to_bus"])
                    if u in nodes and v in nodes:
                        cand.append(int(idx))
            return cand

        # Choose outage center (deterministic if center_bus is provided)
        if center_bus is not None and int(center_bus) in adj:
            center = int(center_bus)
        else:
            center = int(rng.choice(center_pool))

        r0 = max(1, int(outage_radius))
        r_max = max(r0, 6)  # hard cap; matches paper-style small radii

        cand = []
        for r in range(r0, r_max + 1):
            nodes = bfs_neighborhood(center, r)
            cand = candidate_lines(nodes)
            # Aim for k_req candidates; if not possible, get as many as we can.
            if len(cand) >= min(k_req, len(eligible_all)):
                break

        if len(cand) >= 1:
            eligible = cand

        # If still too few candidates, fall back to global eligible set
        if len(eligible) < min(k_req, len(eligible_all)):
            eligible = list(eligible_all)

    # -------- No connectivity constraint: choose directly (safe clamp) --------
    if not ensure_connected:
        k_eff = min(int(k_req), len(eligible))
        if k_eff <= 0:
            return []
        chosen = rng.choice(eligible, size=k_eff, replace=False)
        return [int(x) for x in np.asarray(chosen).tolist()]

    # -------- Connectivity constrained sampling --------
    slack = int(slack_bus) if slack_bus is not None else _slack_bus_from_net(net)
    if slack is None:
        k_eff = min(int(k_req), len(eligible))
        if k_eff <= 0:
            return []
        chosen = rng.choice(eligible, size=k_eff, replace=False)
        return [int(x) for x in np.asarray(chosen).tolist()]

    # Optional: avoid cutting lines too close to slack
    if avoid_slack_hops is not None and int(avoid_slack_hops) >= 0:
        try:
            hops = int(avoid_slack_hops)
            if hops >= 0:
                adj0 = _build_bus_adjacency_from_net(net)
                dist = {int(slack): 0}
                q = [int(slack)]
                while q:
                    u = q.pop(0)
                    du = dist[u]
                    if du >= hops:
                        continue
                    for v in adj0.get(u, []):
                        if int(v) not in dist:
                            dist[int(v)] = du + 1
                            q.append(int(v))

                safe_eligible: List[int] = []
                if hasattr(net, "line") and net.line is not None and len(net.line) > 0:
                    for idx in eligible:
                        row = net.line.loc[int(idx)]
                        u = int(row["from_bus"])
                        v = int(row["to_bus"])
                        if (u in dist) or (v in dist):
                            continue
                        safe_eligible.append(int(idx))

                # Only apply the filter if it doesn't make k infeasible
                if len(safe_eligible) >= max(1, min(int(k_req), len(eligible))):
                    eligible = safe_eligible
        except Exception:
            pass

    # clamp k to feasible candidate size
    k_eff = min(int(k_req), len(eligible))
    if k_eff <= 0:
        return []

    snap = snapshot_topology(net)
    for _ in range(int(max_tries)):
        chosen = rng.choice(eligible, size=k_eff, replace=False)
        apply_line_outages(net, chosen)
        ok = _is_connected_from_slack(net, int(slack), buses_subset=buses_subset)
        restore_topology(net, snap)
        if ok:
            return [int(x) for x in np.asarray(chosen).tolist()]

    # Fallback: greedy build a connected outage set (may return fewer than k_eff)
    chosen_list: List[int] = []
    perm = eligible.copy()
    rng.shuffle(perm)
    for idx in perm:
        trial = chosen_list + [int(idx)]
        apply_line_outages(net, trial)
        ok = _is_connected_from_slack(net, int(slack), buses_subset=buses_subset)
        restore_topology(net, snap)
        if ok:
            chosen_list.append(int(idx))
        if len(chosen_list) >= k_eff:
            break

    return chosen_list



def apply_line_outages(net, line_indices: Sequence[int]) -> None:
    """Apply outages by setting net.line.in_service=False for selected indices."""
    if not (hasattr(net, "line") and net.line is not None and len(net.line) > 0):
        return
    if "in_service" not in net.line.columns:
        net.line["in_service"] = True
    if len(line_indices) == 0:
        return
    net.line.loc[list(line_indices), "in_service"] = False


def _build_bus_adjacency_from_net(net) -> Dict[int, List[int]]:
    """Build undirected bus adjacency list using only in-service lines/trafos."""
    buses = []
    if hasattr(net, "bus") and net.bus is not None:
        buses = [int(b) for b in net.bus.index.tolist()]
    adj: Dict[int, List[int]] = {b: [] for b in buses}

    # lines
    if hasattr(net, "line") and net.line is not None and len(net.line) > 0:
        cols = net.line.columns
        has_in_service = "in_service" in cols
        for idx, row in net.line.iterrows():
            if has_in_service and (not bool(row["in_service"])):
                continue
            u = int(row["from_bus"])
            v = int(row["to_bus"])
            if u not in adj:
                adj[u] = []
            if v not in adj:
                adj[v] = []
            adj[u].append(v)
            adj[v].append(u)

    # trafos
    if hasattr(net, "trafo") and net.trafo is not None and len(net.trafo) > 0:
        cols = net.trafo.columns
        has_in_service = "in_service" in cols
        for idx, row in net.trafo.iterrows():
            if has_in_service and (not bool(row["in_service"])):
                continue
            u = int(row["hv_bus"])
            v = int(row["lv_bus"])
            if u not in adj:
                adj[u] = []
            if v not in adj:
                adj[v] = []
            adj[u].append(v)
            adj[v].append(u)

    return adj


def connectivity_stats(net, buses_subset: Optional[Iterable[int]] = None) -> Tuple[int, List[int]]:
    """Compute number of connected components and their sizes.

    Args:
        net: pandapower net
        buses_subset: optional iterable of bus indices; if provided, compute connectivity only among these buses.

    Returns:
        (n_components, sizes_sorted_desc)
    """
    adj = _build_bus_adjacency_from_net(net)

    if buses_subset is None:
        nodes = set(adj.keys())
    else:
        nodes = set(int(x) for x in buses_subset)
        # ensure nodes appear in adj
        for n in list(nodes):
            adj.setdefault(n, [])

    visited = set()
    sizes: List[int] = []

    for n in nodes:
        if n in visited:
            continue
        # BFS
        q = [n]
        visited.add(n)
        size = 0
        while q:
            u = q.pop()
            size += 1
            for v in adj.get(u, []):
                if v not in nodes:
                    continue
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        sizes.append(size)

    sizes.sort(reverse=True)
    return (len(sizes), sizes)
