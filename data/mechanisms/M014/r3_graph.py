"""Round-3 regional mixer candidates over the September CI/EI implementation.

The boundary feature map is a *static observation-index map*.  Values always
come from the observations in the same replay sample, never the live network.
It exposes P/Q/V at inter-area line endpoints, with a mask and a fixed slot for
each neighbour.  These are bus injections, not branch power flows or inverter
headroom.  Actors and their execution observations are unchanged.

``original`` is an exact pass-through to the original GraphMixer.  The fixed
electrical variant removes learned attention scores, retaining its feature
transforms.  The two boundary variants share an identical feature MLP; only
``boundary_gat`` adds the existing regional GAT branch.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from networks_gnn import GraphMixer as OriginalGraphMixer
from networks_gnn import weights_init_


GRAPH_MODES = ("original", "fixed_electrical", "boundary_mlp", "boundary_gat")
BOUNDARY_SCHEMA = "R3_BOUNDARY_PQV_PORTS_V1"
SUMMARY_NAMES = ("mean_p", "mean_q", "mean_abs_v", "v_min", "v_max")
PORT_NAMES = ("boundary_p", "boundary_q", "boundary_v", "present")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _table(net, name):
    table = getattr(net, name, None)
    return table if table is not None and len(table) else None


def _active_edges(net):
    """Read topology only; respect inactive elements/buses and open switches."""
    bus_table = _table(net, "bus")
    inactive_buses = set()
    if bus_table is not None and "in_service" in bus_table.columns:
        inactive_buses = {int(i) for i, row in bus_table.iterrows()
                          if not bool(row["in_service"])}
    open_elements = set()
    switch_table = _table(net, "switch")
    if switch_table is not None:
        for _, row in switch_table.iterrows():
            if not bool(row.get("closed", True)):
                open_elements.add((str(row["et"]), int(row["element"])))
    edges = []
    for name, code, u_name, v_name in (("line", "l", "from_bus", "to_bus"),
                                       ("trafo", "t", "hv_bus", "lv_bus")):
        table = _table(net, name)
        if table is None:
            continue
        for element, row in table.iterrows():
            if not bool(row.get("in_service", True)) or (code, int(element)) in open_elements:
                continue
            u, v = int(row[u_name]), int(row[v_name])
            if u in inactive_buses or v in inactive_buses:
                continue
            edges.append((name, int(element), u, v))
    if switch_table is not None:
        for element, row in switch_table.iterrows():
            if str(row["et"]) != "b" or not bool(row.get("closed", True)):
                continue
            u, v = int(row["bus"]), int(row["element"])
            if u not in inactive_buses and v not in inactive_buses:
                edges.append(("bus_switch", int(element), u, v))
    return sorted(edges)


def build_boundary_schema(net, areas) -> dict:
    """Build a JSON-only map without inspecting any measured network values.

    Each node has ``num_agents * max_ports_per_neighbour`` slots.  Neighbour ID
    is encoded by slot position; each valid port contributes local P/Q/V and a
    one mask.  Padded ports are all zero.  Slack buses outside ``areas`` are not
    promoted to training agents.
    """
    area_buses = [[int(bus) for bus in area] for area in areas]
    if not area_buses or any(not area for area in area_buses):
        raise ValueError("Boundary features require nonempty control areas")
    owner, local_index = {}, {}
    for agent, buses in enumerate(area_buses):
        for index, bus in enumerate(buses):
            if bus in owner:
                raise ValueError("Boundary feature areas overlap")
            owner[bus], local_index[bus] = agent, index
    count = len(area_buses)
    by_neighbour = [[[] for _ in range(count)] for _ in range(count)]
    cross_edges = []
    for kind, element, u, v in _active_edges(net):
        if u not in owner or v not in owner or owner[u] == owner[v]:
            continue
        ai, aj = owner[u], owner[v]
        cross_edges.append({"kind": kind, "element": element,
                            "from_bus": u, "to_bus": v})
        for actor, neighbour, own, peer in ((ai, aj, u, v), (aj, ai, v, u)):
            by_neighbour[actor][neighbour].append({
                "neighbour": neighbour, "local_bus": own,
                "local_index": local_index[own], "peer_bus": peer,
                "kind": kind, "element": element,
            })
    max_ports = max(1, max(len(ports) for row in by_neighbour for ports in row))
    slots = []
    for row in by_neighbour:
        actor_slots = []
        for ports in row:
            ports.sort(key=lambda item: (item["local_bus"], item["peer_bus"],
                                         item["kind"], item["element"]))
            actor_slots.extend(ports + [None] * (max_ports - len(ports)))
        slots.append(actor_slots)
    payload = {
        "schema": BOUNDARY_SCHEMA, "num_agents": count,
        "area_buses": area_buses, "bus_counts": [len(area) for area in area_buses],
        "max_ports_per_neighbour": max_ports, "slots": slots,
        "cross_edges": cross_edges, "summary_names": list(SUMMARY_NAMES),
        "port_names": list(PORT_NAMES), "node_feat_dim": 5 + 4 * count * max_ports,
        "value_source": "same_replay_observation_PQV_prefix",
        "excluded_features": ["live_environment_values", "branch_Q_flow", "device_Q_headroom"],
    }
    payload["sha256"] = _digest(payload)
    return payload


def validate_boundary_schema(schema: dict, *, bus_counts=None) -> dict:
    if not isinstance(schema, dict) or schema.get("schema") != BOUNDARY_SCHEMA:
        raise ValueError("Unsupported Round-3 boundary feature schema")
    unsigned = {key: value for key, value in schema.items() if key != "sha256"}
    if schema.get("sha256") != _digest(unsigned):
        raise ValueError("Boundary feature schema digest mismatch")
    n = int(schema["num_agents"])
    counts = list(schema["bus_counts"])
    slots_per_actor = n * int(schema["max_ports_per_neighbour"])
    if len(counts) != n or len(schema["area_buses"]) != n or len(schema["slots"]) != n:
        raise ValueError("Boundary schema agent dimensions disagree")
    if int(schema["node_feat_dim"]) != 5 + 4 * slots_per_actor:
        raise ValueError("Boundary schema feature dimension is invalid")
    if bus_counts is not None and [int(x) for x in bus_counts] != counts:
        raise ValueError("Replay observation bus counts differ from the boundary schema")
    all_buses = []
    for agent, (buses, slots, count) in enumerate(zip(schema["area_buses"], schema["slots"], counts)):
        if len(buses) != count or count <= 0 or len(slots) != slots_per_actor:
            raise ValueError("Boundary schema contains malformed area slots")
        all_buses.extend(buses)
        for slot_index, port in enumerate(slots):
            if port is None:
                continue
            position = int(port["local_index"])
            neighbour = int(port["neighbour"])
            if not 0 <= position < count or buses[position] != port["local_bus"]:
                raise ValueError("Boundary port does not map to its recorded local bus")
            if neighbour != slot_index // int(schema["max_ports_per_neighbour"]) or neighbour == agent:
                raise ValueError("Boundary neighbour slot is invalid")
            if port["peer_bus"] not in schema["area_buses"][neighbour]:
                raise ValueError("Boundary peer bus does not belong to its recorded neighbour")
    if len(set(all_buses)) != len(all_buses):
        raise ValueError("Boundary schema areas overlap")
    return schema


def configure_graph(opts, env) -> dict:
    """Record static feature metadata on Opts before creating all four mixers."""
    config = getattr(opts, "r3_config", {}) or {}
    mode = str(config.get("graph_mode", "original"))
    if mode not in GRAPH_MODES:
        raise ValueError("Unknown Round-3 graph mode: " + mode)
    while hasattr(env, "env") and not hasattr(env, "areas"):
        env = env.env
    schema = None
    if mode.startswith("boundary_"):
        net = getattr(env, "net_orig", None) if getattr(opts, "mixer_use_base_topology", True) else None
        if net is None:
            net = env.net
        schema = build_boundary_schema(net, env.areas)
        validate_boundary_schema(schema, bus_counts=getattr(opts, "retune_bus_counts", None))
        opts.mixer_node_feat = True
    if mode != "original":
        expected_gat = mode in ("fixed_electrical", "boundary_gat")
        if bool(getattr(opts, "mixer_disable_gat", False)) == expected_gat:
            raise ValueError("Round-3 graph mode disagrees with mixer_disable_gat; set it before adjacency construction")
    opts.r3_boundary_schema = schema
    opts.r3_node_feat_dim = (int(schema["node_feat_dim"]) if schema is not None
                             else (5 if getattr(opts, "mixer_node_feat", False) else 0))
    metadata = {"graph_mode": mode, "node_feat_dim": opts.r3_node_feat_dim,
                "boundary_schema_sha256": schema["sha256"] if schema else None}
    opts.r3_graph_metadata = metadata
    return metadata


def node_features(obs_list, clip_val: float = 5.0, *, bus_counts=None,
                  boundary_schema: dict | None = None):
    """Extract summary and optional boundary features from one replay batch."""
    if not obs_list:
        raise ValueError("Node features require observations")
    if bus_counts is not None and len(bus_counts) != len(obs_list):
        raise ValueError("Bus count and agent observation counts differ")
    if boundary_schema is not None:
        validate_boundary_schema(boundary_schema, bus_counts=bus_counts)
        if len(obs_list) != int(boundary_schema["num_agents"]):
            raise ValueError("Replay agent count differs from the boundary schema")
        bus_counts = boundary_schema["bus_counts"]
    result = []
    batch = obs_list[0].shape[0]
    reference_device, reference_dtype = obs_list[0].device, obs_list[0].dtype
    for agent, obs in enumerate(obs_list):
        if obs.ndim != 2 or obs.shape[0] != batch:
            raise ValueError("Observations must have a common [batch, features] shape")
        if obs.device != reference_device or obs.dtype != reference_dtype:
            raise ValueError("Agent observations must share device and dtype")
        if bus_counts is None:
            if obs.shape[1] % 3:
                raise ValueError("Extended observations require explicit bus_counts")
            count = obs.shape[1] // 3
        else:
            count = int(bus_counts[agent])
        if count <= 0 or obs.shape[1] < 3 * count:
            raise ValueError("Observation is missing its P/Q/V prefix")
        p, q, v = obs[:, :count], obs[:, count:2 * count], obs[:, 2 * count:3 * count]
        summary = torch.stack((p.mean(dim=1), q.mean(dim=1), v.abs().mean(dim=1),
                               v.min(dim=1).values, v.max(dim=1).values), dim=1)
        if clip_val is not None and clip_val > 0:
            summary = torch.clamp(summary, -clip_val, clip_val)
        if boundary_schema is not None:
            ports = []
            for port in boundary_schema["slots"][agent]:
                if port is None:
                    ports.append(obs.new_zeros((batch, 4)))
                else:
                    index = int(port["local_index"])
                    values = torch.stack((p[:, index], q[:, index], v[:, index]), dim=1)
                    if clip_val is not None and clip_val > 0:
                        values = torch.clamp(values, -clip_val, clip_val)
                    # Masks stay exactly 0/1 even if a caller uses clip_val < 1.
                    ports.append(torch.cat((values, obs.new_ones((batch, 1))), dim=1))
            summary = torch.cat((summary, *ports), dim=1)
        result.append(summary)
    return torch.stack(result, dim=1)


class FixedElectricalLayer(nn.Module):
    """Learn feature transforms, but use only normalized electrical edge weights."""

    def __init__(self, in_features, out_features, *, concat=True, dropout=0.0, initial_weight=None):
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.concat, self.dropout = bool(concat), float(dropout)
        if initial_weight is None:
            initial_weight = torch.empty(self.in_features, self.out_features)
            nn.init.xavier_uniform_(initial_weight, gain=1.414)
        self.W = nn.Parameter(initial_weight.detach().clone())

    @classmethod
    def from_attention(cls, layer):
        # Reuse initialized W without consuming another RNG draw.  The original
        # attention parameters were initialized in the same order then removed.
        return cls(layer.in_features, layer.out_features, concat=layer.concat,
                   dropout=layer.dropout, initial_weight=layer.W)

    def forward(self, h, adj):
        if h.ndim != 3 or h.shape[-1] != self.in_features:
            raise ValueError("Fixed propagation expects [batch, agents, input_features]")
        adj = adj.to(device=h.device, dtype=h.dtype)
        if adj.ndim == 2:
            if tuple(adj.shape) != (h.shape[1], h.shape[1]):
                raise ValueError("Fixed propagation adjacency shape mismatch")
            adj = adj.unsqueeze(0)
        elif adj.ndim != 3 or tuple(adj.shape) != (h.shape[0], h.shape[1], h.shape[1]):
            raise ValueError("Fixed propagation batched adjacency shape mismatch")
        weights = adj / adj.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(h.dtype).eps)
        if self.dropout > 0:
            weights = F.dropout(weights, self.dropout, training=self.training)
        value = torch.matmul(weights, torch.matmul(h, self.W))
        return F.elu(value) if self.concat else value


class Round3GraphMixer(OriginalGraphMixer):
    """Drop-in mixer; original mode preserves initialization, keys and forward."""

    def __init__(self, *args, graph_mode="original", boundary_schema=None, **kwargs):
        if graph_mode not in GRAPH_MODES:
            raise ValueError("Unknown Round-3 graph mode: " + str(graph_mode))
        # Do not allocate parameters or draw RNG before this call: original mode
        # must have exactly the archived initialization sequence and state keys.
        super().__init__(*args, **kwargs)
        self.graph_mode = str(graph_mode)
        self.boundary_schema = None
        if graph_mode == "original":
            if boundary_schema is not None:
                raise ValueError("Original mixer cannot silently consume boundary features")
            return
        self.register_buffer("_r3_mode_code", torch.tensor(GRAPH_MODES.index(graph_mode), dtype=torch.int64))
        if graph_mode == "fixed_electrical":
            if not self.gat_enabled or boundary_schema is not None:
                raise ValueError("Fixed electrical propagation needs the graph branch and original inputs")
            self.gat1 = FixedElectricalLayer.from_attention(self.gat1)
            self.gat2 = FixedElectricalLayer.from_attention(self.gat2)
        else:
            schema = validate_boundary_schema(boundary_schema)
            if self.num_agents != schema["num_agents"] or self.node_feat_dim != schema["node_feat_dim"]:
                raise ValueError("Boundary mixer dimensions differ from its observation map")
            if self.gat_enabled != (graph_mode == "boundary_gat"):
                raise ValueError("Boundary candidate graph switch is inconsistent")
            self.boundary_schema = copy.deepcopy(schema)
            self.register_buffer("_r3_boundary_digest", torch.tensor(
                list(bytes.fromhex(schema["sha256"])), dtype=torch.uint8))
            hidden_dim = self.mlp_l1.out_features
            self.boundary_mlp = nn.Sequential(nn.Linear(self.num_agents * self.node_feat_dim, hidden_dim),
                                               nn.ReLU(), nn.Linear(hidden_dim, 1))
            self.boundary_mlp.apply(weights_init_)
            # Same warm start in both variants; this is not a new gate claim.
            nn.init.zeros_(self.boundary_mlp[-1].weight)
            nn.init.zeros_(self.boundary_mlp[-1].bias)

    def forward(self, c_values, ctx=None, node_feat=None):
        if self.graph_mode.startswith("boundary_"):
            expected = (c_values.shape[0], self.num_agents, self.node_feat_dim)
            if node_feat is None or tuple(node_feat.shape) != expected:
                raise ValueError("Boundary candidates require their complete matching node features")
            if node_feat.device != c_values.device or node_feat.dtype != c_values.dtype:
                raise ValueError("Boundary node features must match critic device and dtype")
            return (super().forward(c_values, ctx=ctx, node_feat=node_feat)
                    + self.boundary_mlp(node_feat.reshape(c_values.shape[0], -1)))
        return super().forward(c_values, ctx=ctx, node_feat=node_feat)

    def param_groups(self, base_lr, gnn_lr_scale=0.3, gate_lr_scale=0.3, weight_decay=0.0):
        groups = super().param_groups(base_lr, gnn_lr_scale, gate_lr_scale, weight_decay)
        if self.graph_mode.startswith("boundary_"):
            groups.append({"params": list(self.boundary_mlp.parameters()),
                           "lr": float(base_lr), "weight_decay": 0.0})
        return groups

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Equal tensor shapes are not enough: a different port map changes the
        # meaning of input columns.  Reject such a restore rather than relabel it.
        for name in ("_r3_mode_code", "_r3_boundary_digest"):
            expected = getattr(self, name, None)
            observed = state_dict.get(prefix + name)
            if expected is not None and observed is not None:
                if expected.shape != observed.shape or not torch.equal(expected.cpu(), observed.cpu()):
                    error_msgs.append("Round-3 mixer identity mismatch: " + prefix + name)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


# The shorter alias is convenient for code that rebuilds classes by module/name.
GraphMixer = Round3GraphMixer
