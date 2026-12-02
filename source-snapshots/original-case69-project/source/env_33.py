import gymnasium as gym
import numpy as np
import pandapower as pp
import pandapower.networks as pn
from gymnasium import spaces
import copy
import time
import warnings

# 忽略警告
warnings.filterwarnings("ignore")

from collections import deque

# Topology outage utilities
from topology_utils import (
    apply_line_outages,
    apply_strict_branch_exchange,
    connectivity_stats,
    restore_topology,
    sample_line_outages,
    snapshot_topology,
    static_topology_telemetry,
    topology_hash,
    topology_validation_stats,
)
from case33_reconfig import build_case33_reconfig_candidates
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

def _build_bus_graph(net):
    """Build undirected bus adjacency list from pandapower net (lines + trafos)."""
    adj = {int(b): set() for b in net.bus.index.tolist()}
    if hasattr(net, 'line') and len(net.line) > 0:
        for row in net.line[['from_bus','to_bus']].itertuples(index=False):
            u, v = int(row[0]), int(row[1])
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    if hasattr(net, 'trafo') and (net.trafo is not None) and len(net.trafo) > 0:
        for row in net.trafo[['hv_bus','lv_bus']].itertuples(index=False):
            u, v = int(row[0]), int(row[1])
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    return adj

def _multi_source_dist(adj, sources, nodes_set):
    """Shortest hop distance from any source to all nodes (BFS). Unreachable => inf."""
    INF = 10**9
    dist = {n: INF for n in nodes_set}
    q = deque()
    for s in sources:
        if s in nodes_set:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        du = dist[u]
        for v in adj.get(u, ()):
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
        # pick farthest; tie-break by smallest bus id
        cand = sorted(((d, n) for n, d in dist.items() if n not in seeds), key=lambda x: (-x[0], x[1]))
        if not cand:
            break
        far_d, far_n = cand[0]
        if far_d >= 10**9:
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
    adj = _build_bus_graph(net)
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
        for v in adj.get(u, ()):
            if v not in nodes_set:
                continue
            if owner[v] is None:
                owner[v] = ou
                q.append(v)
    for n in nodes_set:
        if owner[n] is None:
            owner[n] = 0
    areas = [[] for _ in range(num_agents)]
    for n in sorted(nodes_set):
        areas[owner[n]].append(n)
    for i in range(num_agents):
        if len(areas[i]) == 0:
            largest = max(range(num_agents), key=lambda j: len(areas[j]))
            areas[i].append(areas[largest].pop())
    return [np.array(a, dtype=int) for a in areas]


class DistNetEnv(gym.Env):
    def __init__(
        self,
        num_agents=2,
        contiguous_partition=True,
        partition_seed=0,
        topology_mode: str = 'static',
        outage_k: int = 0,
        topology_seed: int = 0,
        outage_policy: str = 'local',
        outage_radius: int = 2,
        avoid_slack_hops: int = 1,
        outage_center_bus: int = None,
        safety_mode: str = 'metrics',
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
        
        self.num_agents = num_agents
        self.action_protocol = str(action_protocol).strip().lower()
        if self.action_protocol not in {LEGACY_ACTION_PROTOCOL, REACTIVE_ACTION_PROTOCOL}:
            raise ValueError(
                f"action_protocol must be '{LEGACY_ACTION_PROTOCOL}' or '{REACTIVE_ACTION_PROTOCOL}'"
            )
        self.protocol_id = require_explicit_reactive_protocol_id(
            self.action_protocol,
            protocol_id,
            context="env_33.DistNetEnv",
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
            profile_load_multiplier_for_case(33, protocol_id=self.protocol_id)
            if profile_load_multiplier is None
            and self.action_protocol == REACTIVE_ACTION_PROTOCOL
            else 1.0 if profile_load_multiplier is None else profile_load_multiplier
        )
        self.pv_p_rated_ratio = float(pv_p_rated_ratio)
        protocol_constraints = (
            device_constraints_for_case(33, protocol_id=self.protocol_id)
            if self.action_protocol == REACTIVE_ACTION_PROTOCOL
            else {}
        )
        self.pv_q_ramp_ratio = float(
            protocol_constraints.get("pv_q_ramp_ratio", 0.20)
            if pv_q_ramp_ratio is None
            else pv_q_ramp_ratio
        )
        self.svc_q_limit_mvar = float(
            protocol_constraints.get("compensator_q_limit_mvar", 1.0)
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
        self.c_v = 100.0 
        self.safety_mode = str(safety_mode).lower()
        if self.safety_mode == 'rule_shield':
            raise ValueError("rule_shield is not implemented for case33; use safety_mode='off' or 'metrics'")
        if self.safety_mode not in {'off', 'metrics'}:
            raise ValueError("safety_mode must be 'off' or 'metrics' for case33")

        self.topology_mode = str(topology_mode).lower()
        if self.topology_mode not in {'static', 'random_reset', 'reconfig_reset'}:
            raise ValueError(
                "topology_mode must be 'static', 'random_reset', or 'reconfig_reset'"
            )
        self.outage_k = int(outage_k)
        if self.topology_mode == 'random_reset' and self.outage_k <= 0:
            raise ValueError("random_reset requires outage_k > 0; use static for no topology change")
        self.topology_seed = int(topology_seed)
        self.outage_policy = str(outage_policy).lower()
        self.outage_radius = int(outage_radius)
        self.avoid_slack_hops = int(avoid_slack_hops)
        self.outage_center_bus = outage_center_bus
        self.episode_idx = 0
        
        # 1. 加载 IEEE 33 节点标准模型
        print("[Env] 正在加载 IEEE 33 节点系统 (pandapower内置)...")
        self.net_orig = pn.case33bw()
        
        # 2. 添加设备
        self._init_modifications()
        self.reconfig_candidates = build_case33_reconfig_candidates(self.net_orig)
        
        # 3. 创建工作对象 (唯一一次深拷贝)
        self.net = copy.deepcopy(self.net_orig)

        # Snapshot of the base topology (used for restoring at every reset)
        self._topo_snapshot = snapshot_topology(self.net)
        
        # [加速缓存] 备份初始负荷 (用于 reset)
        self.initial_load_p = self.net.load.p_mw.values.copy()
        self.initial_load_q = self.net.load.q_mvar.values.copy()
        
        # 4. 区域划分
        all_buses = self.net.bus.index.tolist()
        if len(self.net.ext_grid) > 0:
            ext_grid_bus = self.net.ext_grid.bus.values
            self.slack_bus = int(ext_grid_bus[0])
            valid_buses = [b for b in all_buses if b not in ext_grid_bus]
        else:
            self.slack_bus = None
            valid_buses = all_buses

        self.valid_buses = [int(b) for b in valid_buses]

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
        for i, area_buses in enumerate(self.areas):
            n_pv = len(pv_sgen_indices(self.net, buses=area_buses))
            n_svc = len(compensator_sgen_indices(self.net, buses=area_buses))
            act_dim = (
                reactive_dims[i]
                if self.action_protocol == REACTIVE_ACTION_PROTOCOL
                else max(1, n_pv * 2 + n_svc)
            )
            
            # 动作空间: [-1, 1]
            self.action_space.append(spaces.Box(low=-1, high=1, shape=(act_dim,), dtype=np.float32))
            
            # 观测空间: P, Q, V (归一化后)
            obs_dim = len(area_buses) * 3
            self.observation_space.append(spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32))
        self.agent_meta = agent_device_metadata(self.net, self.areas)
            
        self.success = True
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
        self._last_profile_info = {}
        self._last_action_info = {}
        self._voltage_tracker = VoltageEpisodeTracker(cvar_alpha=0.90)
        self.outage_lines = []
        self.requested_topology_mode = self.topology_mode
        self.effective_topology_mode = self.topology_mode
        self.reconfig_candidate_id = ""
        self.reconfig_closed_tie = []
        self.reconfig_open_line = -1
        self.reconfig_tie_line_idx = -1
        self.reconfig_attempt_count = 0
        self.topology_episode_seed = int(self.topology_seed)
        self._topology_telemetry = static_topology_telemetry(
            self.net,
            slack_bus=self.slack_bus,
            required_buses=self.valid_buses,
        )

    def _init_modifications(self):
        """为 IEEE 33 系统添加 PV 和 SVC"""
        buses = self.net_orig.bus.index.tolist()
        ext_bus = -1
        if len(self.net_orig.ext_grid) > 0:
            ext_bus = self.net_orig.ext_grid.bus.values[0]
        
        valid_buses = [b for b in buses if b != ext_bus]
        
        # 添加 PV: 每隔 3 个节点放一个 (约 10 个 PV)
        # 容量设为 0.8 MVA，保证有能力调节电压
        cnt_pv = 0
        for bus in valid_buses[::3]: 
            pp.create_sgen(
                self.net_orig,
                bus,
                p_mw=0.0,
                q_mvar=0.0,
                sn_mva=0.8,
                name=f"PV_{bus}",
                type="PV",
                vvc_device_role=PV_DEVICE_ROLE,
            )
            cnt_pv += 1
        
        # Add ideal constant-Q D-STATCOM devices at the former SVC locations.
        cnt_svc = 0
        for bus in valid_buses[::5]:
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
                
        print(f"[Env] IEEE 33: 已添加 {cnt_pv} 个 PV 和 {cnt_svc} 个 SVC。")

    def _run_power_flow(self):
        try:
            pp.runpp(self.net, numba=False)
            self.success = bool(getattr(self.net, 'converged', False))
            if self.success:
                vm = (
                    self.net.res_bus.loc[self.valid_buses, 'vm_pu'].values
                    if len(self.valid_buses) > 0
                    else np.array([1.0], dtype=float)
                )
                if not np.isfinite(vm).all():
                    self.success = False
        except Exception:
            self.success = False
        return bool(self.success)

    def _topology_info_fields(self):
        return {
            "topology_mode": self.topology_mode,
            "requested_topology_mode": self.requested_topology_mode,
            "effective_topology_mode": self.effective_topology_mode,
            "requested_outage_k": int(self.outage_k),
            "topology_fallback": False,
            "outage_sampling_fallback": False,
            "reconfig_fallback": False,
            "topology_note": "",
            "reconfig_candidate_id": self.reconfig_candidate_id,
            "reconfig_closed_tie": list(self.reconfig_closed_tie),
            "reconfig_open_line": int(self.reconfig_open_line),
            "reconfig_tie_line_idx": int(self.reconfig_tie_line_idx),
            "reconfig_attempt_count": int(self.reconfig_attempt_count),
            "topology_episode_seed": int(self.topology_episode_seed),
            **self._topology_telemetry,
        }

    def reset(self):
        self._voltage_tracker.reset()
        restore_topology(self.net, self._topo_snapshot)

        episode_index = int(self.episode_idx)
        topology_seed = episode_seed(self.topology_seed, episode_index)
        self.topology_episode_seed = int(topology_seed)
        self.episode_idx += 1
        self.outage_lines = []
        self.requested_topology_mode = self.topology_mode
        self.effective_topology_mode = self.topology_mode
        self.reconfig_candidate_id = ""
        self.reconfig_closed_tie = []
        self.reconfig_open_line = -1
        self.reconfig_tie_line_idx = -1
        self.reconfig_attempt_count = 0

        if self._vvc_state is not None:
            self._last_profile_info = self._vvc_state.reset(episode_index=episode_index)
            self._last_action_info = {}
        else:
            # 1. 恢复负荷
            self.net.load.p_mw[:] = self.initial_load_p
            self.net.load.q_mvar[:] = self.initial_load_q
            
            # 2. 随机波动 (±10%)
            # 增加一点难度，让智能体学会应对不同工况
            if len(self.net.load) > 0:
                scale = np.random.uniform(0.90, 1.10, size=len(self.net.load))
                self.net.load.p_mw *= scale
                self.net.load.q_mvar *= scale
            
            # 3. 清零可控设备
            self.net.sgen.p_mw[:] = 0.0
            self.net.sgen.q_mvar[:] = 0.0

        if self.topology_mode == 'reconfig_reset':
            candidate, telemetry = apply_strict_branch_exchange(
                self.net,
                base_snapshot=self._topo_snapshot,
                candidates=self.reconfig_candidates,
                seed=topology_seed,
                slack_bus=self.slack_bus,
                required_buses=self.valid_buses,
                run_power_flow=self._run_power_flow,
                case_label="case33",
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
        elif self.topology_mode == 'random_reset' and self.outage_k > 0:
            before = topology_hash(self.net)
            self.outage_lines = sample_line_outages(
                self.net,
                self.outage_k,
                seed=topology_seed,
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
                    "case33 random_reset failed: requested connected outages "
                    f"{self.outage_k}, applied {len(self.outage_lines)}"
                )
            apply_line_outages(self.net, self.outage_lines)
            if not self._run_power_flow():
                raise RuntimeError("case33 random_reset failed: power-flow initialization")
            stats = topology_validation_stats(
                self.net,
                slack_bus=self.slack_bus,
                required_buses=self.valid_buses,
            )
            after = topology_hash(self.net)
            if after == before:
                raise RuntimeError("case33 random_reset failed: topology hash unchanged")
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
        else:
            if not self._run_power_flow():
                raise RuntimeError("case33 static initialization power flow failed")
            self._topology_telemetry = static_topology_telemetry(
                self.net,
                slack_bus=self.slack_bus,
                required_buses=self.valid_buses,
            )

        return self._get_obs()

    def step(self, actions):
        if self._vvc_state is not None:
            self._last_profile_info = self._vvc_state.next_profile_step()
            self._last_action_info = self._vvc_state.apply_reactive_actions(actions)
        else:
            for i, area_buses in enumerate(self.areas):
                act = actions[i]
                ptr = 0
                
                # PV Control
                area_pv = pv_sgen_indices(self.net, buses=area_buses)
                for idx in area_pv:
                    if ptr + 1 >= len(act): break
                    s_max = self.net.sgen.at[idx, 'sn_mva']
                    
                    # Action [-1, 1] -> P [0, s_max]
                    p_val = (act[ptr] + 1) / 2 * s_max 
                    
                    # Q Limit: S^2 = P^2 + Q^2
                    q_lim = np.sqrt(max(0, s_max**2 - p_val**2))
                    q_val = act[ptr+1] * q_lim
                    
                    self.net.sgen.at[idx, 'p_mw'] = p_val
                    self.net.sgen.at[idx, 'q_mvar'] = q_val
                    ptr += 2
                    
                # Constant-Q compensator control.
                area_svc = compensator_sgen_indices(self.net, buses=area_buses)
                for idx in area_svc:
                    if ptr >= len(act): break
                    self.net.sgen.at[idx, 'p_mw'] = 0.0
                    self.net.sgen.at[idx, 'q_mvar'] = act[ptr] * self.svc_q_limit_mvar
                    ptr += 1

        pf_started = time.perf_counter() if getattr(self, "_sac_rf_pf_timing", False) else None
        try:
            pp.runpp(self.net, numba=False)
            self.success = bool(getattr(self.net, 'converged', False))
            if self.success:
                vm = self.net.res_bus.loc[self.valid_buses, 'vm_pu'].values if len(self.valid_buses) > 0 else None
                if vm is None or (not np.isfinite(vm).all()):
                    self.success = False
        except Exception:
            self.success = False
            
        if pf_started is not None:
            self._sac_rf_last_pf_seconds = time.perf_counter() - pf_started
        rewards = []
        done = bool(self._vvc_state.episode_done) if self._vvc_state is not None else False
        p_loss_val = 0.0
        
        if self.success:
            p_loss_val = self.net.res_line.pl_mw.sum()
            for i, area_buses in enumerate(self.areas):
                v_vals = self.net.res_bus.loc[area_buses, 'vm_pu'].values
                
                # [核心逻辑] 平滑奖励函数
                # 计算越限值
                v_lower = np.maximum(0, self.v_min - v_vals)
                v_upper = np.maximum(0, v_vals - self.v_max)
                
                # 1. 线性部分：引导智能体向安全区移动
                linear_viol = np.sum(v_lower + v_upper)
                
                # 2. 平方部分：对严重越限进行重罚
                squared_viol = np.sum(v_lower**2 + v_upper**2)
                
                # 组合奖励
                # 系数设计逻辑：
                # Loss ~ 0.1 MW -> * 10 = 1.0
                # Linear Viol ~ 0.01 p.u. -> * 200 = 2.0 (权重高于 Loss)
                # Squared Viol (严重) -> * 1000 (极高权重，强制安全)
                raw_reward = - (p_loss_val * 10.0) - (200.0 * linear_viol) - (1000.0 * squared_viol)
                
                # 缩放到 -1 ~ 0 之间，方便 Critic 拟合
                rewards.append(raw_reward * 0.01)
        else:
            # 潮流计算发散惩罚
            rewards = [-5.0] * self.num_agents
            done = True 

        # ---- Global stats for logging / visualization ----
        if self.success and hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0:
            v_all = self.net.res_bus.loc[self.valid_buses, 'vm_pu'].values
            v_all = np.nan_to_num(v_all, nan=1.0)
            v_lower = np.maximum(0, self.v_min - v_all)
            v_upper = np.maximum(0, v_all - self.v_max)
            v_viol_lin_total = float(np.sum(v_lower + v_upper))
            v_viol_sq_total = float(np.sum(v_lower**2 + v_upper**2))
            v_min_global = float(np.min(v_all)) if len(v_all) > 0 else 1.0
            v_max_global = float(np.max(v_all)) if len(v_all) > 0 else 1.0
        else:
            v_viol_lin_total = 0.0
            v_viol_sq_total = 0.0
            v_min_global = 0.0
            v_max_global = 0.0
            v_all = np.array([], dtype=float)

        n_comp, comp_sizes = connectivity_stats(self.net, buses_subset=self.valid_buses)
        safety_info = compute_voltage_safety_info(
            v_all,
            v_min=self.v_min,
            v_max=self.v_max,
            safety_mode=self.safety_mode,
            power_flow_failed=not self.success,
            valid_bus_count=len(self.valid_buses),
            severe_v_min=self.severe_v_min,
            severe_v_max=self.severe_v_max,
        )
        episode_safety_info = self._voltage_tracker.update(safety_info)

        info = {
            "p_loss": float(p_loss_val),
            "converged": bool(self.success),
            "v_viol_lin_total": v_viol_lin_total,
            "v_viol_sq_total": v_viol_sq_total,
            "v_min": v_min_global,
            "v_max": v_max_global,
            "num_outages": int(len(getattr(self, 'outage_lines', []))),
            "outage_lines": list(getattr(self, 'outage_lines', [])),
            "n_components": int(n_comp),
            "component_sizes": list(comp_sizes),
            **self._topology_info_fields(),
            "protocol_id": self.protocol_id,
            "protocol_hash": self.protocol_hash,
            "action_protocol": self.action_protocol,
            **self._last_profile_info,
            **self._last_action_info,
            **safety_info,
            **episode_safety_info,
        }

        return self._get_obs(), rewards, done, info

    def _get_obs(self):
        # [核心逻辑] 静态手动归一化
        # 替代 RunningMeanStd，避免输入分布漂移
        obs_list = []
        for area_buses in self.areas:
            if self.success:
                p = self.net.res_bus.loc[area_buses, 'p_mw'].values
                q = self.net.res_bus.loc[area_buses, 'q_mvar'].values
                v = self.net.res_bus.loc[area_buses, 'vm_pu'].values
            else:
                p = np.zeros(len(area_buses))
                q = np.zeros(len(area_buses))
                v = np.ones(len(area_buses))
            
            # 归一化策略:
            # P/Q: 通常在 0~5 MW 之间，除以 5 归一化到 0~1
            p_norm = p / 5.0
            q_norm = q / 5.0
            
            # V: 在 0.9~1.1 之间。
            # (V - 1.0) * 20 -> 映射 0.95 到 -1.0，1.05 到 1.0
            # 这样放大电压的微小变化，让神经网络更容易感知
            v_norm = (v - 1.0) * 20.0
            
            state = np.concatenate([p_norm, q_norm, v_norm])
            
            # 裁剪异常值
            state = np.nan_to_num(state, nan=0.0, posinf=5.0, neginf=-5.0)
            obs_list.append(state.astype(np.float32))
        return obs_list
