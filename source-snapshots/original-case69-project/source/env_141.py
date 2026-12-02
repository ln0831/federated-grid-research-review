import gymnasium as gym
import numpy as np
import time
import pandapower as pp
from gymnasium import spaces
import copy
import warnings
from typing import Dict, Any, List, Tuple

# 导入自定义 loader
from case141_loader import create_case141
from case141_reconfig import build_case141_reconfig_candidates

warnings.filterwarnings("ignore")

from collections import deque

# Topology outage utilities
from topology_utils import (
    snapshot_topology,
    restore_topology,
    sample_line_outages,
    apply_line_outages,
    connectivity_stats,
    deactivate_unsupplied_islands,
    feasible_connected_single_line_outages,
    unsupplied_valid_bus_stats,
    apply_strict_branch_exchange,
    static_topology_telemetry,
    topology_hash,
    topology_validation_stats,
)
from safety_metrics import VoltageEpisodeTracker, compute_voltage_safety_info
from q1_vvc_protocol import (
    COMPENSATOR_DEVICE_ROLE,
    LEGACY_ACTION_PROTOCOL,
    PV_DEVICE_ROLE,
    REACTIVE_ACTION_PROTOCOL,
    CONSTANT_Q_PROTOCOL_IDS,
    PhysicsAlignedVVCState,
    agent_device_metadata,
    compensator_sgen_indices,
    device_constraints_for_case,
    episode_seed,
    profile_load_multiplier_for_case,
    protocol_sha256,
    pv_sgen_indices,
    reactive_action_dimensions,
    require_explicit_reactive_protocol_id,
)



def _build_bus_graph(net, respect_in_service: bool = True):
    """Build undirected bus adjacency list from pandapower net (lines + trafos)."""
    adj = {int(b): set() for b in net.bus.index.tolist()}

    # lines
    if hasattr(net, 'line') and net.line is not None and len(net.line) > 0:
        cols = net.line.columns
        has_in_service = ('in_service' in cols)
        for row in net.line[['from_bus', 'to_bus'] + (['in_service'] if has_in_service else [])].itertuples(index=False):
            if has_in_service and respect_in_service:
                ok = bool(row[2])
                if not ok:
                    continue
                u, v = int(row[0]), int(row[1])
            else:
                u, v = int(row[0]), int(row[1])
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    # trafos
    if hasattr(net, 'trafo') and (net.trafo is not None) and len(net.trafo) > 0:
        cols = net.trafo.columns
        has_in_service = ('in_service' in cols)
        use_cols = ['hv_bus', 'lv_bus'] + (['in_service'] if has_in_service else [])
        for row in net.trafo[use_cols].itertuples(index=False):
            if has_in_service and respect_in_service:
                ok = bool(row[2])
                if not ok:
                    continue
                u, v = int(row[0]), int(row[1])
            else:
                u, v = int(row[0]), int(row[1])
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    return adj


def _multi_source_dist(adj, sources, nodes_set):
    """Shortest hop distance from any source to all nodes (BFS). Unreachable => inf."""
    INF = 10 ** 9
    dist = {n: INF for n in nodes_set}
    q = deque()
    for s in sources:
        if s in nodes_set:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        du = dist[u]
        for v in adj.get(u, ()):  # type: ignore
            if v not in nodes_set:
                continue
            if dist[v] > du + 1:
                dist[v] = du + 1
                q.append(v)
    return dist


def _select_seeds(adj, nodes, k, seed=0):
    """Farthest-point seeding using hop distance (deterministic)."""
    nodes_sorted = sorted(int(x) for x in nodes)
    if k <= 1:
        return [nodes_sorted[0]]
    rng = np.random.default_rng(int(seed))
    first = int(rng.choice(nodes_sorted))
    seeds = [first]
    nodes_set = set(nodes_sorted)
    for _ in range(1, k):
        dist = _multi_source_dist(adj, seeds, nodes_set)
        cand = sorted(((d, n) for n, d in dist.items() if n not in seeds), key=lambda x: (-x[0], x[1]))
        if not cand:
            break
        far_d, far_n = cand[0]
        if far_d >= 10 ** 9:
            far_n = min(n for n in nodes_sorted if n not in seeds)
        seeds.append(int(far_n))
    while len(seeds) < k:
        seeds.append(min(n for n in nodes_sorted if n not in seeds))
    return seeds


def partition_buses_contiguous(net, valid_buses, num_agents, partition_seed=0):
    """Topology-contiguous partition via farthest-point seeds + multi-source BFS assignment."""
    valid = [int(b) for b in valid_buses]
    if num_agents <= 1:
        return [np.array(valid, dtype=int)]
    # use base graph (all in-service edges)
    adj = _build_bus_graph(net, respect_in_service=True)
    nodes_set = set(valid)
    seeds = _select_seeds(adj, valid, num_agents, seed=partition_seed)

    owner = {n: None for n in nodes_set}
    q = deque()
    for i, s in enumerate(seeds):
        if s in nodes_set:
            owner[s] = i
            q.append(s)

    while q:
        u = q.popleft()
        ou = owner[u]
        for v in adj.get(u, ()):  # type: ignore
            if v not in nodes_set:
                continue
            if owner[v] is None:
                owner[v] = ou
                q.append(v)

    for n in nodes_set:
        if owner[n] is None:
            owner[n] = 0

    areas: List[List[int]] = [[] for _ in range(num_agents)]
    for n in sorted(nodes_set):
        areas[int(owner[n])].append(int(n))

    # avoid empty partition
    for i in range(num_agents):
        if len(areas[i]) == 0:
            largest = max(range(num_agents), key=lambda j: len(areas[j]))
            areas[i].append(areas[largest].pop())

    return [np.array(a, dtype=int) for a in areas]


class DistNetEnv(gym.Env):
    def __init__(
        self,
        num_agents: int = 4,
        contiguous_partition: bool = True,
        partition_seed: int = 0,
        topology_mode: str = 'static',
        outage_k: int = 0,
        topology_seed: int = 0,
        outage_policy: str = 'local',
        outage_radius: int = 2,
        avoid_slack_hops: int = 1,
        outage_center_bus: int = None,
        safety_mode: str = 'metrics',
        shield_low_v: float = 0.94,
        shield_high_v: float = 1.06,
        shield_min_q_action: float = 0.5,
        shield_p_cap_ratio: float = 0.85,
        action_protocol: str = LEGACY_ACTION_PROTOCOL,
        protocol_id: str = '',
        protocol_hash: str = '',
        profile_seed: int = 0,
        profile_scenario: str = 'nominal',
        profile_horizon: int = 96,
        profile_load_multiplier: float = None,
        pv_p_rated_ratio: float = 0.85,
        pv_q_ramp_ratio: float = None,
        svc_q_limit_mvar: float = None,
        svc_q_ramp_ratio: float = None,
        **kwargs,
    ):
        super(DistNetEnv, self).__init__()

        self.num_agents = int(num_agents)
        self.action_protocol = str(action_protocol).strip().lower()
        if self.action_protocol not in {LEGACY_ACTION_PROTOCOL, REACTIVE_ACTION_PROTOCOL}:
            raise ValueError(
                f"action_protocol must be '{LEGACY_ACTION_PROTOCOL}' or '{REACTIVE_ACTION_PROTOCOL}'"
            )
        self.protocol_id = require_explicit_reactive_protocol_id(
            self.action_protocol,
            protocol_id,
            context="env_141.DistNetEnv",
        )
        supplied_protocol_hash = str(protocol_hash).strip()
        if self.action_protocol == REACTIVE_ACTION_PROTOCOL:
            expected_protocol_hash = protocol_sha256(protocol_id=self.protocol_id)
            if supplied_protocol_hash and supplied_protocol_hash != expected_protocol_hash:
                raise ValueError("protocol_hash does not match the selected protocol_id")
            self.protocol_hash = expected_protocol_hash
        else:
            self.protocol_hash = supplied_protocol_hash
        self.profile_seed = int(profile_seed)
        self.profile_scenario = str(profile_scenario).strip().lower()
        self.profile_horizon = int(profile_horizon)
        self.profile_load_multiplier = float(
            profile_load_multiplier_for_case(141, protocol_id=self.protocol_id)
            if profile_load_multiplier is None
            and self.action_protocol == REACTIVE_ACTION_PROTOCOL
            else 1.0 if profile_load_multiplier is None else profile_load_multiplier
        )
        self.pv_p_rated_ratio = float(pv_p_rated_ratio)
        protocol_constraints = (
            device_constraints_for_case(141, protocol_id=self.protocol_id)
            if self.action_protocol == REACTIVE_ACTION_PROTOCOL
            else {}
        )
        self.pv_q_ramp_ratio = float(
            protocol_constraints.get("pv_q_ramp_ratio", 0.20)
            if pv_q_ramp_ratio is None
            else pv_q_ramp_ratio
        )
        self.svc_q_limit_mvar = float(
            protocol_constraints.get("compensator_q_limit_mvar", 2.0)
            if svc_q_limit_mvar is None
            else svc_q_limit_mvar
        )
        self.svc_q_ramp_ratio = float(
            protocol_constraints.get("compensator_q_ramp_ratio", 0.25)
            if svc_q_ramp_ratio is None
            else svc_q_ramp_ratio
        )
        self.v_min = 0.95 if self.action_protocol == REACTIVE_ACTION_PROTOCOL else 0.90
        self.v_max = 1.05 if self.action_protocol == REACTIVE_ACTION_PROTOCOL else 1.10
        self.severe_v_min = 0.90
        self.severe_v_max = 1.10
        self.safety_mode = str(safety_mode).lower()
        if self.safety_mode not in {'off', 'metrics', 'rule_shield'}:
            raise ValueError("safety_mode must be 'off', 'metrics', or 'rule_shield'")
        self.shield_low_v = float(shield_low_v)
        self.shield_high_v = float(shield_high_v)
        self.shield_min_q_action = float(np.clip(shield_min_q_action, 0.0, 1.0))
        self.shield_p_cap_ratio = float(np.clip(shield_p_cap_ratio, 0.0, 1.0))

        self.topology_mode = str(topology_mode).lower()
        if self.topology_mode not in {'static', 'random_reset', 'reconfig_reset', 'island_reset'}:
            raise ValueError("topology_mode must be 'static', 'random_reset', 'reconfig_reset', or 'island_reset'")
        self.outage_k = int(outage_k)
        if self.topology_mode == 'random_reset' and self.outage_k <= 0:
            raise ValueError("random_reset requires outage_k > 0; use static for no topology change")
        self.topology_seed = int(topology_seed)
        self.outage_policy = str(outage_policy).lower()
        self.outage_radius = int(outage_radius)
        self.avoid_slack_hops = int(avoid_slack_hops)
        self.outage_center_bus = outage_center_bus
        self.episode_idx = 0

        # 1. 构建网络
        print("[Env] 正在通过 Python Loader 构建 case141 网络...")
        self.net_orig = create_case141()
        self.slack_bus = int(self.net_orig.ext_grid.bus.values[0]) if len(self.net_orig.ext_grid) > 0 else None

        # 2. 添加设备
        self._init_modifications()
        self.reconfig_candidates: List[Dict[str, Any]] = []
        self._init_case141_reconfig_catalog()

        # 3. 创建工作对象
        self.net = copy.deepcopy(self.net_orig)

        # Snapshot base topology for restore on every reset
        self._topo_snapshot = snapshot_topology(self.net)

        # [加速缓存]
        self.initial_load_p = self.net.load.p_mw.values.copy() if hasattr(self.net, 'load') and len(self.net.load) > 0 else np.array([])
        self.initial_load_q = self.net.load.q_mvar.values.copy() if hasattr(self.net, 'load') and len(self.net.load) > 0 else np.array([])

        print("[Env] Case 141 网络构建及缓存完成。")

        # 4. 区域划分
        all_buses = self.net.bus.index.tolist()
        if len(self.net.ext_grid) > 0:
            ext_grid_bus = self.net.ext_grid.bus.values
            self.slack_bus = int(ext_grid_bus[0])
            valid_buses = [b for b in all_buses if b not in ext_grid_bus]
        else:
            self.slack_bus = None
            valid_buses = all_buses

        # --- 健壮性：剔除与主电源不连通的母线（基于基准拓扑）---
        try:
            if len(self.net.ext_grid) > 0:
                slack = int(self.net.ext_grid.bus.values[0])
                adj = _build_bus_graph(self.net, respect_in_service=True)
                seen = {slack}
                stack = [slack]
                while stack:
                    u = stack.pop()
                    for v in adj.get(u, ()):  # type: ignore
                        if v not in seen:
                            seen.add(v)
                            stack.append(v)
                valid_buses = [b for b in valid_buses if int(b) in seen]
        except Exception:
            pass

        self.valid_buses = [int(b) for b in valid_buses]

        if contiguous_partition:
            self.areas = partition_buses_contiguous(self.net, valid_buses, self.num_agents, partition_seed=partition_seed)
        else:
            self.areas = np.array_split(valid_buses, self.num_agents)

        # 5. 定义空间
        self.action_space = []
        self.observation_space = []

        reactive_dims = reactive_action_dimensions(
            self.net,
            self.areas,
            allow_legacy_shunt_fallback=self.protocol_id not in CONSTANT_Q_PROTOCOL_IDS,
        )
        for area_idx, area_buses in enumerate(self.areas):
            n_pv = len(pv_sgen_indices(self.net, buses=area_buses))
            n_svc = len(compensator_sgen_indices(self.net, buses=area_buses))
            act_dim = (
                reactive_dims[area_idx]
                if self.action_protocol == REACTIVE_ACTION_PROTOCOL
                else max(1, n_pv * 2 + n_svc)
            )
            self.action_space.append(spaces.Box(low=-1, high=1, shape=(act_dim,), dtype=np.float32))

            obs_dim = len(area_buses) * 3
            self.observation_space.append(spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32))
        self.agent_meta = agent_device_metadata(self.net, self.areas)

        self.success = True
        self.outage_lines: List[int] = []
        self.topology_fallback = False
        self.outage_sampling_fallback = False
        self.reconfig_fallback = False
        self.requested_topology_mode = self.topology_mode
        self.effective_topology_mode = self.topology_mode
        self.topology_note = ""
        self.feasible_connected_single_outages: List[int] = []
        self.reconfig_candidate_id = ""
        self.reconfig_closed_tie: List[int] = []
        self.reconfig_open_line = -1
        self.reconfig_tie_line_idx = -1
        self.reconfig_attempt_count = 0
        self.unsupplied_valid_bus_ids: List[int] = []
        self.unsupplied_valid_bus_count = 0
        self.unsupplied_valid_bus_ratio = 0.0
        self.unsupplied_load_p_mw = 0.0
        self.unsupplied_load_q_mvar = 0.0
        self._warned_no_feasible_connected_outages = False
        self._warned_reconfig_fallback = False
        self._vvc_state = (
            PhysicsAlignedVVCState(
                net=self.net,
                areas=self.areas,
                initial_load_p=self.initial_load_p,
                initial_load_q=self.initial_load_q,
                profile_seed=self.profile_seed,
                horizon_steps=self.profile_horizon,
                scenario=self.profile_scenario,
                profile_load_multiplier=self.profile_load_multiplier,
                pv_p_rated_ratio=self.pv_p_rated_ratio,
                pv_q_ramp_ratio=self.pv_q_ramp_ratio,
                svc_q_limit_mvar=self.svc_q_limit_mvar,
                svc_q_ramp_ratio=self.svc_q_ramp_ratio,
            )
            if self.action_protocol == REACTIVE_ACTION_PROTOCOL
            else None
        )
        self._last_profile_info: Dict[str, Any] = {}
        self._last_action_info: Dict[str, Any] = {}
        self._voltage_tracker = VoltageEpisodeTracker(cvar_alpha=0.90)
        self.topology_episode_seed = int(self.topology_seed)
        self._topology_telemetry = static_topology_telemetry(
            self.net,
            slack_bus=self.slack_bus,
            required_buses=self.valid_buses,
        )

        if self.topology_mode == 'random_reset' and self.outage_k > 0:
            try:
                self.feasible_connected_single_outages = feasible_connected_single_line_outages(
                    self.net,
                    slack_bus=self.slack_bus,
                    buses_subset=self.valid_buses,
                )
            except Exception:
                self.feasible_connected_single_outages = []

    def _init_modifications(self):
        """确保网络中有足够的可控设备"""
        buses = self.net_orig.bus.index.tolist()
        ext_bus = -1
        if len(self.net_orig.ext_grid) > 0:
            ext_bus = self.net_orig.ext_grid.bus.values[0]

        # PV: 每10个节点放一个 (2.0 MVA)
        cnt_pv = 0
        for bus in buses:
            if bus == ext_bus:
                continue
            if int(bus) % 10 == 0:
                pp.create_sgen(
                    self.net_orig,
                    bus,
                    p_mw=0.0,
                    q_mvar=0.0,
                    sn_mva=2.0,
                    name=f"PV_{bus}",
                    type="PV",
                    vvc_device_role=PV_DEVICE_ROLE,
                )
                cnt_pv += 1

        # Add ideal constant-Q D-STATCOM devices at the former SVC locations.
        cnt_svc = 0
        for bus in buses:
            if bus == ext_bus:
                continue
            if int(bus) % 25 == 0:
                pp.create_sgen(
                    self.net_orig,
                    bus,
                    p_mw=0.0,
                    q_mvar=0.0,
                    sn_mva=self.svc_q_limit_mvar,
                    name=f"DSTATCOM_{bus}",
                    type="DSTATCOM",
                    controllable=False,
                    min_p_mw=0.0,
                    max_p_mw=0.0,
                    min_q_mvar=-self.svc_q_limit_mvar,
                    max_q_mvar=self.svc_q_limit_mvar,
                    q_limit_mvar=self.svc_q_limit_mvar,
                    vvc_device_role=COMPENSATOR_DEVICE_ROLE,
                )
                cnt_svc += 1

        print(f"[Env] 已添加 {cnt_pv} 个 PV (2.0 MVA) 和 {cnt_svc} 个 SVC。")

    def _init_case141_reconfig_catalog(self):
        """Attach normally-open virtual tie-lines for curated branch-exchange candidates."""
        for row in build_case141_reconfig_candidates():
            tie_idx = pp.create_line_from_parameters(
                self.net_orig,
                from_bus=int(row['tie_from_bus']),
                to_bus=int(row['tie_to_bus']),
                length_km=1.0,
                r_ohm_per_km=float(row['r_ohm_per_km']),
                x_ohm_per_km=float(row['x_ohm_per_km']),
                c_nf_per_km=0.0,
                max_i_ka=1.0,
                name=f"RECONFIG_TIE_{row['candidate_id']}",
            )
            self.net_orig.line.at[int(tie_idx), 'in_service'] = False
            self.reconfig_candidates.append(
                {
                    **row,
                    'tie_line_idx': int(tie_idx),
                }
            )

    def _clear_reconfig_state(self):
        self.reconfig_candidate_id = ""
        self.reconfig_closed_tie = []
        self.reconfig_open_line = -1
        self.reconfig_tie_line_idx = -1
        self.reconfig_attempt_count = 0

    def _clear_unsupplied_state(self):
        self.unsupplied_valid_bus_ids = []
        self.unsupplied_valid_bus_count = 0
        self.unsupplied_valid_bus_ratio = 0.0
        self.unsupplied_load_p_mw = 0.0
        self.unsupplied_load_q_mvar = 0.0

    def _reset_loads_and_devices(self):
        if self._vvc_state is not None:
            if len(self.initial_load_p) > 0:
                self.net.load.loc[:, 'p_mw'] = self.initial_load_p
                self.net.load.loc[:, 'q_mvar'] = self.initial_load_q
            if hasattr(self.net, 'sgen') and len(self.net.sgen) > 0:
                self.net.sgen.loc[:, 'p_mw'] = 0.0
                self.net.sgen.loc[:, 'q_mvar'] = 0.0
            return
        if len(self.initial_load_p) > 0:
            self.net.load.loc[:, 'p_mw'] = self.initial_load_p
            self.net.load.loc[:, 'q_mvar'] = self.initial_load_q

            scale = np.random.uniform(0.90, 1.10, size=len(self.net.load))
            self.net.load.loc[:, 'p_mw'] = self.net.load['p_mw'].to_numpy() * scale
            self.net.load.loc[:, 'q_mvar'] = self.net.load['q_mvar'].to_numpy() * scale

        if hasattr(self.net, 'sgen') and len(self.net.sgen) > 0:
            self.net.sgen.loc[:, 'p_mw'] = 0.0
            self.net.sgen.loc[:, 'q_mvar'] = 0.0

    def _refresh_unsupplied_metadata(self):
        stats = unsupplied_valid_bus_stats(self.net, self.valid_buses)
        self.unsupplied_valid_bus_ids = list(stats["unsupplied_valid_bus_ids"])
        self.unsupplied_valid_bus_count = int(stats["unsupplied_valid_bus_count"])
        denom = max(1, len(self.valid_buses))
        self.unsupplied_valid_bus_ratio = float(self.unsupplied_valid_bus_count) / float(denom)
        self.unsupplied_load_p_mw = float(stats["unsupplied_load_p_mw"])
        self.unsupplied_load_q_mvar = float(stats["unsupplied_load_q_mvar"])

    def _active_valid_buses(self) -> List[int]:
        if not (hasattr(self.net, 'bus') and self.net.bus is not None and len(self.net.bus) > 0):
            return list(self.valid_buses)
        if 'in_service' not in self.net.bus.columns:
            return list(self.valid_buses)
        return [int(b) for b in self.valid_buses if bool(self.net.bus.at[int(b), 'in_service'])]

    def _run_power_flow(self) -> bool:
        try:
            pp.runpp(self.net, numba=False)
            self.success = bool(getattr(self.net, 'converged', False))
            if self.success:
                active_valid = self._active_valid_buses()
                vm = self.net.res_bus.loc[active_valid, 'vm_pu'].values if len(active_valid) > 0 else np.array([1.0], dtype=float)
                if not np.isfinite(vm).all():
                    self.success = False
        except Exception:
            self.success = False
        return bool(self.success)

    def _topology_info_fields(self) -> Dict[str, Any]:
        return {
            "topology_mode": self.topology_mode,
            "requested_topology_mode": self.requested_topology_mode,
            "effective_topology_mode": self.effective_topology_mode,
            "requested_outage_k": int(self.outage_k),
            "topology_fallback": bool(self.topology_fallback),
            "outage_sampling_fallback": bool(self.outage_sampling_fallback),
            "reconfig_fallback": bool(self.reconfig_fallback),
            "topology_note": self.topology_note,
            "feasible_connected_single_outage_count": int(len(self.feasible_connected_single_outages)),
            "reconfig_candidate_id": self.reconfig_candidate_id,
            "reconfig_closed_tie": list(self.reconfig_closed_tie),
            "reconfig_open_line": int(self.reconfig_open_line),
            "reconfig_tie_line_idx": int(self.reconfig_tie_line_idx),
            "reconfig_attempt_count": int(self.reconfig_attempt_count),
            "unsupplied_valid_bus_count": int(self.unsupplied_valid_bus_count),
            "unsupplied_valid_bus_ratio": float(self.unsupplied_valid_bus_ratio),
            "unsupplied_valid_bus_ids": list(self.unsupplied_valid_bus_ids),
            "unsupplied_load_p_mw": float(self.unsupplied_load_p_mw),
            "unsupplied_load_q_mvar": float(self.unsupplied_load_q_mvar),
            "topology_episode_seed": int(self.topology_episode_seed),
            **self._topology_telemetry,
        }

    def _select_reconfig_order(self, seed: int) -> List[int]:
        if not self.reconfig_candidates:
            return []
        rng = np.random.default_rng(int(seed))
        return [int(x) for x in rng.permutation(len(self.reconfig_candidates)).tolist()]

    def _apply_reconfig_candidate(self, candidate: Dict[str, Any]) -> None:
        restore_topology(self.net, self._topo_snapshot)
        tie_line_idx = int(candidate['tie_line_idx'])
        open_line_idx = int(candidate['open_line_idx'])
        self.net.line.at[tie_line_idx, 'in_service'] = True
        self.net.line.at[open_line_idx, 'in_service'] = False

        self.outage_lines = [open_line_idx]
        self.reconfig_candidate_id = str(candidate['candidate_id'])
        self.reconfig_closed_tie = [int(candidate['tie_from_bus']), int(candidate['tie_to_bus'])]
        self.reconfig_open_line = open_line_idx
        self.reconfig_tie_line_idx = tie_line_idx
        self.reconfig_attempt_count += 1
        self.effective_topology_mode = 'reconfig_reset'
        self.topology_note = "Applied a connected branch exchange using a curated virtual tie-line."

    def reset(self):
        self._voltage_tracker.reset()
        # Restore base topology
        restore_topology(self.net, self._topo_snapshot)

        episode_index = int(self.episode_idx)
        seed = episode_seed(self.topology_seed, episode_index)
        self.topology_episode_seed = int(seed)
        self.episode_idx += 1

        self.outage_lines = []
        self.topology_fallback = False
        self.outage_sampling_fallback = False
        self.reconfig_fallback = False
        self.requested_topology_mode = self.topology_mode
        self.effective_topology_mode = self.topology_mode
        self.topology_note = ""
        self._clear_reconfig_state()
        self._clear_unsupplied_state()

        self._reset_loads_and_devices()
        if self._vvc_state is not None:
            self._last_profile_info = self._vvc_state.reset(episode_index=episode_index)
            self._last_action_info = {}

        if self.topology_mode == 'random_reset' and self.outage_k > 0:
            before = topology_hash(self.net)
            self.outage_lines = sample_line_outages(
                self.net,
                self.outage_k,
                seed=seed,
                ensure_connected=True,
                slack_bus=self.slack_bus,
                buses_subset=self.valid_buses,
                outage_policy=self.outage_policy,
                outage_radius=self.outage_radius,
                center_bus=self.outage_center_bus,
                avoid_slack_hops=self.avoid_slack_hops,
            )
            if len(self.outage_lines) != int(self.outage_k):
                raise RuntimeError(
                    "case141 random_reset failed: requested connected outages "
                    f"{self.outage_k}, applied {len(self.outage_lines)}"
                )
            apply_line_outages(self.net, self.outage_lines)
            if not self._run_power_flow():
                raise RuntimeError("case141 random_reset failed: power-flow initialization")
            self._refresh_unsupplied_metadata()
            stats = topology_validation_stats(
                self.net,
                slack_bus=self.slack_bus,
                required_buses=self.valid_buses,
            )
            after = topology_hash(self.net)
            if after == before:
                raise RuntimeError("case141 random_reset failed: topology hash unchanged")
            self._topology_telemetry = {
                "requested_change_count": int(self.outage_k),
                "applied_change_count": int(len(self.outage_lines)),
                "opened_lines": list(self.outage_lines),
                "closed_ties": [],
                "topology_hash_before": before,
                "topology_hash_after": after,
                "fallback_reason": "",
                "reconfig_candidate_id": "",
                "reconfig_attempt_count": 0,
                **stats,
            }
        elif self.topology_mode == 'island_reset' and self.outage_k > 0:
            before = topology_hash(self.net)
            self.outage_lines = sample_line_outages(
                self.net,
                self.outage_k,
                seed=seed,
                ensure_connected=False,
                outage_policy=self.outage_policy,
                outage_radius=self.outage_radius,
                center_bus=self.outage_center_bus,
                avoid_slack_hops=self.avoid_slack_hops,
            )
            apply_line_outages(self.net, self.outage_lines)
            deactivate_unsupplied_islands(self.net)
            self.effective_topology_mode = 'island_reset'
            self.topology_note = (
                "Applied line outages with islanding allowed; unsupplied areas were set out of service."
            )
            self._run_power_flow()
            self._refresh_unsupplied_metadata()
            stats = topology_validation_stats(
                self.net,
                slack_bus=self.slack_bus,
                required_buses=self.valid_buses,
            )
            self._topology_telemetry = {
                "requested_change_count": int(self.outage_k),
                "applied_change_count": int(len(self.outage_lines)),
                "opened_lines": list(self.outage_lines),
                "closed_ties": [],
                "topology_hash_before": before,
                "topology_hash_after": topology_hash(self.net),
                "fallback_reason": "",
                "reconfig_candidate_id": "",
                "reconfig_attempt_count": 0,
                **stats,
            }
        elif self.topology_mode == 'reconfig_reset':
            candidate, telemetry = apply_strict_branch_exchange(
                self.net,
                base_snapshot=self._topo_snapshot,
                candidates=self.reconfig_candidates,
                seed=seed,
                slack_bus=self.slack_bus,
                required_buses=self.valid_buses,
                run_power_flow=self._run_power_flow,
                case_label="case141",
            )
            self._topology_telemetry = telemetry
            self.outage_lines = list(telemetry["opened_lines"])
            self.reconfig_candidate_id = str(candidate["candidate_id"])
            self.reconfig_closed_tie = [
                int(candidate["tie_from_bus"]),
                int(candidate["tie_to_bus"]),
            ]
            self.reconfig_open_line = int(candidate["open_line_idx"])
            self.reconfig_tie_line_idx = int(candidate["tie_line_idx"])
            self.reconfig_attempt_count = int(telemetry["reconfig_attempt_count"])
            self.effective_topology_mode = 'reconfig_reset'
            self.topology_note = "Applied a strict connected radial branch exchange."
            self._refresh_unsupplied_metadata()
        else:
            if not self._run_power_flow():
                raise RuntimeError("case141 static initialization power flow failed")
            self._refresh_unsupplied_metadata()
            self._topology_telemetry = static_topology_telemetry(
                self.net,
                slack_bus=self.slack_bus,
                required_buses=self.valid_buses,
            )

        return self._get_obs()

    def _safety_info_from_voltage_array(
        self,
        v_all: np.ndarray,
        *,
        projection_count: int = 0,
        projection_l1_delta: float = 0.0,
        power_flow_failed: bool = False,
    ) -> Dict[str, Any]:
        return compute_voltage_safety_info(
            v_all,
            v_min=self.v_min,
            v_max=self.v_max,
            safety_mode=self.safety_mode,
            projection_count=projection_count,
            projection_l1_delta=projection_l1_delta,
            power_flow_failed=power_flow_failed,
            valid_bus_count=len(self.valid_buses),
            severe_v_min=self.severe_v_min,
            severe_v_max=self.severe_v_max,
        )

    def _area_voltage_bounds(self, area_buses) -> Tuple[float, float]:
        if not (self.success and hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0):
            return 1.0, 1.0
        try:
            raw_v = np.nan_to_num(
                self.net.res_bus.loc[area_buses, 'vm_pu'].values,
                nan=1.0,
                posinf=1.0,
                neginf=1.0,
            )
            if hasattr(self.net, 'bus') and len(self.net.bus) > 0 and 'in_service' in self.net.bus.columns:
                active = self.net.bus.loc[area_buses, 'in_service'].to_numpy(dtype=bool)
                raw_v = raw_v[active] if np.any(active) else raw_v
            if len(raw_v) == 0:
                return 1.0, 1.0
            return float(np.min(raw_v)), float(np.max(raw_v))
        except Exception:
            return 1.0, 1.0

    def _apply_rule_shield(self, actions) -> Tuple[List[np.ndarray], int, float, List[int], List[float]]:
        shielded: List[np.ndarray] = []
        projection_count = 0
        projection_l1_delta = 0.0
        projection_count_by_agent: List[int] = []
        projection_l1_delta_by_agent: List[float] = []
        min_q = float(self.shield_min_q_action)
        p_cap_action = float(2.0 * self.shield_p_cap_ratio - 1.0)

        for i, area_buses in enumerate(self.areas):
            act = np.asarray(actions[i], dtype=np.float32).copy()
            before = act.copy()
            v_min_area, v_max_area = self._area_voltage_bounds(area_buses)
            under_margin = max(0.0, self.shield_low_v - v_min_area)
            over_margin = max(0.0, v_max_area - self.shield_high_v)
            if under_margin <= 0.0 and over_margin <= 0.0:
                shielded.append(act)
                projection_count_by_agent.append(0)
                projection_l1_delta_by_agent.append(0.0)
                continue
            overvoltage = over_margin >= under_margin and over_margin > 0.0
            undervoltage = under_margin > over_margin and under_margin > 0.0

            ptr = 0
            area_pv = pv_sgen_indices(self.net, buses=area_buses)
            for _idx in area_pv:
                if self.action_protocol == REACTIVE_ACTION_PROTOCOL:
                    if ptr >= len(act):
                        break
                    if overvoltage:
                        act[ptr] = min(float(act[ptr]), -min_q)
                    elif undervoltage:
                        act[ptr] = max(float(act[ptr]), min_q)
                    ptr += 1
                else:
                    if ptr + 1 >= len(act):
                        break
                    if overvoltage:
                        act[ptr] = min(float(act[ptr]), p_cap_action)
                        act[ptr + 1] = min(float(act[ptr + 1]), -min_q)
                    elif undervoltage:
                        act[ptr + 1] = max(float(act[ptr + 1]), min_q)
                    ptr += 2

            area_svc = compensator_sgen_indices(self.net, buses=area_buses)
            for _idx in area_svc:
                if ptr >= len(act):
                    break
                if overvoltage:
                    act[ptr] = min(float(act[ptr]), -min_q)
                elif undervoltage:
                    act[ptr] = max(float(act[ptr]), min_q)
                ptr += 1

            changed = np.abs(act - before) > 1e-6
            agent_projection_count = int(np.sum(changed))
            agent_projection_l1_delta = float(np.sum(np.abs(act - before)))
            projection_count += agent_projection_count
            projection_l1_delta += agent_projection_l1_delta
            projection_count_by_agent.append(agent_projection_count)
            projection_l1_delta_by_agent.append(agent_projection_l1_delta)
            shielded.append(act)

        return shielded, projection_count, projection_l1_delta, projection_count_by_agent, projection_l1_delta_by_agent

    def _serializable_action_vectors(self, actions) -> List[List[float]]:
        out: List[List[float]] = []
        for act in actions:
            try:
                arr = np.asarray(act, dtype=np.float32).reshape(-1)
                out.append([float(x) for x in arr.tolist()])
            except Exception:
                out.append([])
        return out

    def step(self, actions):
        if self._vvc_state is not None:
            self._last_profile_info = self._vvc_state.next_profile_step()
        projection_count = 0
        projection_l1_delta = 0.0
        projection_count_by_agent = [0 for _ in range(len(actions))]
        projection_l1_delta_by_agent = [0.0 for _ in range(len(actions))]
        actions_for_pf = actions
        raw_action_vectors = self._serializable_action_vectors(actions)
        if self.safety_mode == 'rule_shield':
            (
                actions_for_pf,
                projection_count,
                projection_l1_delta,
                projection_count_by_agent,
                projection_l1_delta_by_agent,
            ) = self._apply_rule_shield(actions)
        applied_action_vectors = self._serializable_action_vectors(actions_for_pf)
        action_info_fields = {
            "raw_action_vectors": raw_action_vectors,
            "applied_action_vectors": applied_action_vectors,
            "safe_projection_count_by_agent": list(projection_count_by_agent),
            "safe_projection_l1_delta_by_agent": [float(x) for x in projection_l1_delta_by_agent],
        }

        # Apply agent actions
        if self._vvc_state is not None:
            self._last_action_info = self._vvc_state.apply_reactive_actions(actions_for_pf)
        else:
            for i, area_buses in enumerate(self.areas):
                act = np.asarray(actions_for_pf[i], dtype=np.float32)
                ptr = 0

                area_pv = pv_sgen_indices(self.net, buses=area_buses)
                for idx in area_pv:
                    if ptr + 1 >= len(act):
                        break
                    s_max = float(self.net.sgen.at[idx, 'sn_mva'])
                    p_val = float((act[ptr] + 1) / 2 * s_max)
                    q_lim = float(np.sqrt(max(0.0, s_max ** 2 - p_val ** 2)))
                    q_val = float(act[ptr + 1] * q_lim)

                    self.net.sgen.at[idx, 'p_mw'] = p_val
                    self.net.sgen.at[idx, 'q_mvar'] = q_val
                    ptr += 2

                area_svc = compensator_sgen_indices(self.net, buses=area_buses)
                for idx in area_svc:
                    if ptr >= len(act):
                        break
                    self.net.sgen.at[idx, 'p_mw'] = 0.0
                    self.net.sgen.at[idx, 'q_mvar'] = float(
                        act[ptr] * self.svc_q_limit_mvar
                    )
                    ptr += 1

        # Power flow
        pf_started = time.perf_counter() if getattr(self, "_sac_rf_pf_timing", False) else None
        self._run_power_flow()
        if pf_started is not None:
            self._sac_rf_last_pf_seconds = time.perf_counter() - pf_started
        self._refresh_unsupplied_metadata()

        rewards: List[float] = []
        done = bool(self._vvc_state.episode_done) if self._vvc_state is not None else False

        if not self.success:
            rewards = [-5.0] * self.num_agents
            done = True
            safety_info = self._safety_info_from_voltage_array(
                np.array([], dtype=float),
                projection_count=projection_count,
                projection_l1_delta=projection_l1_delta,
                power_flow_failed=True,
            )
            episode_safety_info = self._voltage_tracker.update(safety_info)
            info: Dict[str, Any] = {
                "p_loss": 0.0,
                "converged": False,
                "v_viol_lin_total": 0.0,
                "v_viol_sq_total": 0.0,
                "v_min": 0.0,
                "v_max": 0.0,
                "num_outages": int(len(self.outage_lines)),
                "outage_lines": list(self.outage_lines),
                "n_components": 0,
                "component_sizes": [],
                **self._topology_info_fields(),
                **safety_info,
                **episode_safety_info,
                "protocol_id": self.protocol_id,
                "protocol_hash": self.protocol_hash,
                "action_protocol": self.action_protocol,
                **self._last_profile_info,
                **self._last_action_info,
                **action_info_fields,
            }
            return self._get_obs(), rewards, done, info

        # Line loss (ignore NaNs)
        p_loss_val = 0.0
        try:
            if hasattr(self.net, 'res_line') and len(self.net.res_line) > 0:
                if 'in_service' in self.net.line.columns:
                    mask = self.net.line.in_service.values
                    p_loss_val = float(self.net.res_line.pl_mw[mask].fillna(0.0).sum())
                else:
                    p_loss_val = float(self.net.res_line.pl_mw.fillna(0.0).sum())
        except Exception:
            p_loss_val = 0.0

        # Per-area reward: out-of-service buses are treated as zero-voltage service-loss events.
        for _, area_buses in enumerate(self.areas):
            raw_v = np.nan_to_num(
                self.net.res_bus.loc[area_buses, 'vm_pu'].values,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if hasattr(self.net, 'bus') and len(self.net.bus) > 0 and 'in_service' in self.net.bus.columns:
                active_mask = self.net.bus.loc[area_buses, 'in_service'].to_numpy(dtype=bool)
            else:
                active_mask = np.ones(len(area_buses), dtype=bool)
            v_vals = np.where(active_mask, raw_v, 0.0)

            v_lower = np.maximum(0.0, self.v_min - v_vals)
            v_upper = np.maximum(0.0, v_vals - self.v_max)

            linear_viol = float(np.sum(v_lower + v_upper))
            squared_viol = float(np.sum(v_lower ** 2 + v_upper ** 2))

            raw_reward = - (p_loss_val * 10.0) - (200.0 * linear_viol) - (1000.0 * squared_viol)
            rewards.append(float(raw_reward) * 0.01)

        # ---- Global stats for logging / visualization ----
        if len(self.valid_buses) > 0:
            raw_v_all = np.nan_to_num(
                self.net.res_bus.loc[self.valid_buses, 'vm_pu'].values,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if hasattr(self.net, 'bus') and len(self.net.bus) > 0 and 'in_service' in self.net.bus.columns:
                active_valid_mask = self.net.bus.loc[self.valid_buses, 'in_service'].to_numpy(dtype=bool)
            else:
                active_valid_mask = np.ones(len(self.valid_buses), dtype=bool)
            v_all = np.where(active_valid_mask, raw_v_all, 0.0)
        else:
            v_all = np.array([1.0])
        v_lower_all = np.maximum(0.0, self.v_min - v_all)
        v_upper_all = np.maximum(0.0, v_all - self.v_max)
        v_viol_lin_total = float(np.sum(v_lower_all + v_upper_all))
        v_viol_sq_total = float(np.sum(v_lower_all ** 2 + v_upper_all ** 2))
        v_min_global = float(np.min(v_all)) if len(v_all) > 0 else 0.0
        v_max_global = float(np.max(v_all)) if len(v_all) > 0 else 0.0

        n_comp, comp_sizes = connectivity_stats(self.net, buses_subset=self.valid_buses)
        safety_info = self._safety_info_from_voltage_array(
            v_all,
            projection_count=projection_count,
            projection_l1_delta=projection_l1_delta,
            power_flow_failed=False,
        )
        episode_safety_info = self._voltage_tracker.update(safety_info)

        info = {
            "p_loss": float(p_loss_val),
            "converged": True,
            "v_viol_lin_total": v_viol_lin_total,
            "v_viol_sq_total": v_viol_sq_total,
            "v_min": v_min_global,
            "v_max": v_max_global,
            "num_outages": int(len(self.outage_lines)),
            "outage_lines": list(self.outage_lines),
            "n_components": int(n_comp),
            "component_sizes": list(comp_sizes),
            **self._topology_info_fields(),
            **safety_info,
            **episode_safety_info,
            "protocol_id": self.protocol_id,
            "protocol_hash": self.protocol_hash,
            "action_protocol": self.action_protocol,
            **self._last_profile_info,
            **self._last_action_info,
            **action_info_fields,
        }

        return self._get_obs(), rewards, done, info

    def _get_obs(self):
        obs_list = []
        for area_buses in self.areas:
            if self.success and hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0:
                p_raw = np.nan_to_num(self.net.res_bus.loc[area_buses, 'p_mw'].values, nan=0.0, posinf=0.0, neginf=0.0)
                q_raw = np.nan_to_num(self.net.res_bus.loc[area_buses, 'q_mvar'].values, nan=0.0, posinf=0.0, neginf=0.0)
                v_raw = np.nan_to_num(self.net.res_bus.loc[area_buses, 'vm_pu'].values, nan=0.0, posinf=0.0, neginf=0.0)
                if hasattr(self.net, 'bus') and len(self.net.bus) > 0 and 'in_service' in self.net.bus.columns:
                    active_mask = self.net.bus.loc[area_buses, 'in_service'].to_numpy(dtype=bool)
                else:
                    active_mask = np.ones(len(area_buses), dtype=bool)
                p = np.zeros(len(area_buses), dtype=np.float32)
                q = np.zeros(len(area_buses), dtype=np.float32)
                v = np.zeros(len(area_buses), dtype=np.float32)
                p[active_mask] = p_raw[active_mask]
                q[active_mask] = q_raw[active_mask]
                v[active_mask] = v_raw[active_mask]
            else:
                p = np.zeros(len(area_buses), dtype=np.float32)
                q = np.zeros(len(area_buses), dtype=np.float32)
                v = np.ones(len(area_buses), dtype=np.float32)

            p_norm = p / 5.0
            q_norm = q / 5.0
            v_norm = (v - 1.0) * 20.0

            state = np.concatenate([p_norm, q_norm, v_norm])
            state = np.nan_to_num(state, nan=0.0, posinf=5.0, neginf=-5.0)
            obs_list.append(state.astype(np.float32))

        return obs_list
