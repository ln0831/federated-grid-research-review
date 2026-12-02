"""Physical and schema regressions for the September execution-state patch."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1] / "source"
sys.path.insert(0, str(SOURCE.parent))
sys.path.insert(0, str(SOURCE))

from bus_gnn_encoder import build_bus_encoders  # noqa: E402
from context_utils import context_from_obs_list  # noqa: E402
from env_69 import DistNetEnv, _build_bus_graph, partition_buses_contiguous  # noqa: E402
from global_bus_gnn_encoder import build_global_bus_encoder  # noqa: E402
from legacy_execution_state import execution_state_tails, observation_schema  # noqa: E402
from networks import LocalActor, LocalCritic  # noqa: E402
from q1_vvc_protocol import (  # noqa: E402
    CASE69_DYNAMIC_ACTOR_V2_TOPOMATCH_PROTOCOL_ID,
    COMPENSATOR_DEVICE_ROLE,
    PV_DEVICE_ROLE,
    REACTIVE_ACTION_PROTOCOL,
    PhysicsAlignedVVCState,
    map_reactive_action,
)
from topology_utils import topology_hash  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workload():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old_threads)


def make_env(**kwargs):
    return DistNetEnv(
        action_protocol=REACTIVE_ACTION_PROTOCOL,
        protocol_id=CASE69_DYNAMIC_ACTOR_V2_TOPOMATCH_PROTOCOL_ID,
        profile_seed=23,
        **kwargs,
    )


@pytest.fixture(scope="module")
def case69():
    env = make_env(execution_state=True)
    env.reset()
    return env


def make_state(**kwargs):
    # Non-sorted indices and collocated PV/compensator make ordering observable.
    net = SimpleNamespace(
        sgen=pd.DataFrame(
            [
                dict(bus=1, p_mw=0.0, q_mvar=0.0, sn_mva=2.0,
                     vvc_device_role=PV_DEVICE_ROLE, q_limit_mvar=np.nan),
                dict(bus=1, p_mw=0.0, q_mvar=0.0, sn_mva=1.0,
                     vvc_device_role=COMPENSATOR_DEVICE_ROLE, q_limit_mvar=1.0),
                dict(bus=2, p_mw=0.0, q_mvar=0.0, sn_mva=1.0,
                     vvc_device_role=PV_DEVICE_ROLE, q_limit_mvar=np.nan),
            ], index=[8, 2, 6],
        ),
        load=pd.DataFrame(columns=["p_mw", "q_mvar"]),
        ext_grid=pd.DataFrame(columns=["vm_pu"]),
    )
    config = dict(
        net=net, areas=[[1], [2]], initial_load_p=np.zeros(0),
        initial_load_q=np.zeros(0), profile_seed=23, horizon_steps=96,
        scenario="nominal", pv_p_rated_ratio=0.85, pv_q_ramp_ratio=0.2,
        svc_q_limit_mvar=1.0, svc_q_ramp_ratio=0.25,
    )
    config.update(kwargs)
    state = PhysicsAlignedVVCState(**config)
    state.reset(episode_index=0)
    return state


def component_count(graph, buses):
    unseen = set(int(bus) for bus in buses)
    count = 0
    while unseen:
        count += 1
        stack = [unseen.pop()]
        while stack:
            for neighbor in graph.get(stack.pop(), ()):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
    return count


def test_active_partition_is_connected_and_ignores_open_ties(case69):
    before = topology_hash(case69.net)
    graph = _build_bus_graph(case69.net)
    assert [component_count(graph, area) for area in case69.areas] == [1, 1, 1, 1]
    flat = np.concatenate(case69.areas).tolist()
    assert sorted(flat) == sorted(case69.valid_buses)
    assert len(flat) == len(set(flat)) and case69.slack_bus not in flat

    no_ties = copy.deepcopy(case69.net)
    no_ties.line = no_ties.line.loc[no_ties.line.in_service].copy()
    without_open = partition_buses_contiguous(no_ties, case69.valid_buses, 4)
    for expected, observed in zip(case69.areas, without_open):
        np.testing.assert_array_equal(expected, observed)
    assert topology_hash(case69.net) == before

    archived = partition_buses_contiguous(
        case69.net, case69.valid_buses, 4, respect_in_service=False,
    )
    assert [len(area) for area in archived] == [27, 19, 7, 15]
    assert [component_count(graph, area) for area in archived] == [2, 2, 1, 2]

    # Every actual controller belongs to exactly one action vector.
    devices = [idx for meta in case69.agent_meta for key in
               ("pv_sgen_indices", "compensator_sgen_indices") for idx in meta[key]]
    assert len(devices) == len(set(devices)) == len(case69.net.sgen)


def test_graph_filters_inactive_buses_lines_and_transformers():
    net = SimpleNamespace(
        bus=pd.DataFrame({"in_service": [True, True, False, True]}, index=[0, 1, 2, 3]),
        line=pd.DataFrame({"from_bus": [0, 1, 1], "to_bus": [1, 2, 3],
                           "in_service": [True, True, False]}),
        trafo=pd.DataFrame({"hv_bus": [0], "lv_bus": [3], "in_service": [False]}),
    )
    assert _build_bus_graph(net) == {0: {1}, 1: {0}, 2: set(), 3: set()}
    assert _build_bus_graph(net, respect_in_service=False)[0] == {1, 3}


def test_execution_tail_order_scaling_and_clock():
    state = make_state()
    state.net.sgen.loc[8, ["p_mw", "q_mvar"]] = [1.2, 0.4]
    state.net.sgen.loc[2, "q_mvar"] = -0.3
    state.net.sgen.loc[6, ["p_mw", "q_mvar"]] = [0.6, 0.1]
    # The observation must use the actual executed network, not a stale cache.
    state._pv_prev_q[8] = -99.0
    tails = execution_state_tails(state, [2, 1])
    np.testing.assert_allclose(tails[0], [.2, -.3, .8, 1., .2, .25, 0., 1., 1.], atol=1e-7)
    np.testing.assert_allclose(tails[1], [.1, .8, .2, 0., 1., 1.], atol=1e-7)
    assert all(tail.dtype == np.float32 for tail in tails)
    state.current_step = 24
    state.steps_taken = 24
    np.testing.assert_allclose(execution_state_tails(state, [2, 1])[0][-3:], [1, 0, .75], atol=1e-7)
    state.current_step = 0
    state.steps_taken = 96
    np.testing.assert_allclose(execution_state_tails(state, [2, 1])[0][-3:], [0, 1, 0], atol=1e-7)


def test_no_future_profile_access_in_observation(case69):
    class ForbiddenProfile:
        def __getattribute__(self, name):
            raise AssertionError(f"observation read future profile: {name}")

    before = [obs.copy() for obs in case69._get_obs()]
    old_profile = case69._vvc_state.profile
    case69._vvc_state.profile = ForbiddenProfile()
    try:
        after = case69._get_obs()
    finally:
        case69._vvc_state.profile = old_profile
    for expected, observed in zip(before, after):
        np.testing.assert_array_equal(expected, observed)


def test_state_features_do_not_change_physical_steps_or_original_prefix():
    baseline = make_env(execution_state=False)
    augmented = make_env(execution_state=True)
    observations = [baseline.reset(), augmented.reset()]
    initial_topology = topology_hash(baseline.net)
    ratings = baseline.net.sgen[["sn_mva", "q_limit_mvar"]].copy()
    for step in range(4):
        for bus_count, plain, extended, space in zip(
            baseline.observation_bus_counts, observations[0], observations[1], augmented.observation_space,
        ):
            np.testing.assert_array_equal(plain, extended[:3 * bus_count])
            assert extended.shape == space.shape
        actions = [np.linspace(-.6, .7, space.shape[0]) * (-1) ** step for space in baseline.action_space]
        left = baseline.step(actions)
        right = augmented.step(actions)
        observations = [left[0], right[0]]
        np.testing.assert_allclose(left[1], right[1], rtol=0, atol=1e-12)
        assert left[2] == right[2]
        assert left[3]["converged"] and right[3]["converged"]
        assert right[3]["profile_step"] == step + 1
        np.testing.assert_array_equal(baseline.net.sgen.q_mvar, augmented.net.sgen.q_mvar)
        np.testing.assert_array_equal(baseline.net.load.p_mw, augmented.net.load.p_mw)
        assert topology_hash(augmented.net) == initial_topology
        pd.testing.assert_frame_equal(augmented.net.sgen[["sn_mva", "q_limit_mvar"]], ratings)


def test_context_uses_real_bus_prefix_and_operating_voltage_limits():
    observations = [
        torch.tensor([[0., 0., 0., 0., -1.2, 0.] + [90.] * 9], dtype=torch.float64),
        torch.tensor([[0., 0., 1.2] + [-90.] * 6], dtype=torch.float64),
    ]
    context = context_from_obs_list(observations, bus_counts=[2, 1], tail_dims=[9, 6], eps=0)
    torch.testing.assert_close(context, torch.tensor([[.02 / 3, .0002 / 3, .94, 1.06]], dtype=torch.float64))
    legacy = [obs[:, :3 * n] for obs, n in zip(observations, [2, 1])]
    torch.testing.assert_close(context, context_from_obs_list(legacy, eps=0))
    with pytest.raises(ValueError, match="declared tail"):
        context_from_obs_list(observations, bus_counts=[2, 1], tail_dims=[6, 6])
    with pytest.raises(ValueError, match="divisible"):
        context_from_obs_list([torch.zeros(1, 7)])
    with pytest.raises(ValueError, match="batch size"):
        context_from_obs_list([torch.zeros(1, 6), torch.zeros(2, 3)])


def test_both_encoder_schemas_ignore_tail_and_actor_critic_retain_it(case69):
    raw = [torch.from_numpy(obs).unsqueeze(0) for obs in case69._get_obs()]
    changed = [obs.clone() for obs in raw]
    for obs, n in zip(changed, case69.observation_bus_counts):
        obs[:, 3 * n:] += 17.0
    local = build_bus_encoders(
        case69.net_orig, case69.areas, torch.device("cpu"), embed_dim=8, hidden_dim=16,
        observation_tail_dims=case69.observation_tail_dims,
    )
    global_encoder = build_global_bus_encoder(case69, torch.device("cpu"), embed_dim=8, hidden_dim=16)
    with torch.no_grad():
        for encoder, plain, altered in zip(local, raw, changed):
            torch.testing.assert_close(encoder(plain), encoder(altered), rtol=0, atol=0)
        original_embedding = global_encoder(raw)
        changed_embedding = global_encoder(changed)
        for first, second in zip(original_embedding, changed_embedding):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
    with pytest.raises(ValueError, match="schema"):
        local[0](raw[0][:, :-1])
    with pytest.raises(ValueError, match="schema"):
        global_encoder([raw[0][:, :-1], *raw[1:]])
    with pytest.raises(ValueError, match="batch size"):
        global_encoder([raw[0].repeat(2, 1), *raw[1:]])

    # This is the existing training concatenation, not a new network backbone.
    torch.manual_seed(3)
    actor_input = torch.cat([raw[0], original_embedding[0]], dim=-1).detach().requires_grad_(True)
    action_dim = case69.action_space[0].shape[0]
    actor = LocalActor(actor_input.shape[1], action_dim, hidden_dim=32)
    critic = LocalCritic(actor_input.shape[1], action_dim, hidden_dim=32)
    actor(actor_input)[0].sum().backward()
    start = 3 * case69.observation_bus_counts[0]
    end = raw[0].shape[1]
    assert actor_input.grad[:, start:end].abs().sum() > 0
    actor_input.grad.zero_()
    c, e = critic(actor_input, torch.zeros(1, action_dim))
    (c + e).sum().backward()
    assert actor_input.grad[:, start:end].abs().sum() > 0


def test_fixed_schema_handles_an_area_without_devices():
    state = make_state(areas=[[1, 2], [3]])
    schema = observation_schema(state.areas, [3, 1], enabled=True)
    assert schema["tail_dims"] == [12, 6]
    np.testing.assert_array_equal(execution_state_tails(state, [3, 1])[1], [0, 0, 0, 0, 1, 1])


def test_command_delta_detects_sign_reversal():
    state = make_state()
    state.apply_reactive_actions([np.array([1., -1.]), np.array([0.])])
    info = state.apply_reactive_actions([np.array([-1., 1.]), np.array([0.])])
    assert info["reactive_action_delta_l1"] == pytest.approx(4.0)
    assert info["reactive_applied_delta_mvar_l1"] == pytest.approx(.65)


def test_full_physical_delta_includes_profile_capability_projection():
    state = make_state(pv_q_ramp_ratio=1.0)
    state.apply_reactive_actions([np.array([1., 0.]), np.array([0.])])
    previous_q = state._executed_q_vector()
    state.profile.pv_available_ratio[1] = 1.0
    state.next_profile_step()
    info = state.apply_reactive_actions([np.array([1., 0.]), np.array([0.])])
    actual_delta = np.abs(state._executed_q_vector() - previous_q).sum()
    assert actual_delta > .9
    assert info["reactive_applied_delta_mvar_l1"] == pytest.approx(actual_delta)
    assert info["reactive_capability_forced_delta_mvar_l1"] == pytest.approx(actual_delta)
    assert info["reactive_actuator_delta_mvar_l1"] == pytest.approx(0.)
    assert info["inverter_capability_clip_count"] == 1


@pytest.mark.parametrize("previous_q,q_cap,ramp", [
    (0., 1., .2), (.9, 1., .2), (-.9, 1., .2), (.3, 1., 0.), (0., 0., 0.),
])
def test_feasible_interval_is_monotone_and_respects_existing_limits(previous_q, q_cap, ramp):
    commands = np.linspace(-1., 1., 41)
    values = [map_reactive_action(u, previous_q=previous_q, q_cap=q_cap, ramp=ramp,
                                  parameterization="feasible_interval") for u in commands]
    actual = np.asarray([row[0] for row in values])
    low, high = max(-q_cap, previous_q - ramp), min(q_cap, previous_q + ramp)
    np.testing.assert_allclose(actual, low + .5 * (commands + 1) * (high - low), atol=1e-12)
    assert actual[0] == pytest.approx(low) and actual[-1] == pytest.approx(high)
    assert np.all(np.diff(actual) >= -1e-14)
    assert np.all(np.abs(actual) <= q_cap + 1e-12)
    assert np.all(np.abs(actual - previous_q) <= ramp + 1e-12)
    assert not any(rate or capability for _, rate, capability in values)


def test_default_absolute_mapper_matches_archived_physical_formula():
    rng = np.random.default_rng(3)
    for _ in range(100):
        cap = rng.uniform(.01, 2.)
        previous = rng.uniform(-cap, cap)
        ramp = rng.uniform(0., cap)
        command = rng.uniform(-1.5, 1.5)
        expected = np.clip(np.clip(np.clip(command, -1., 1.) * cap,
                                   previous - ramp, previous + ramp), -cap, cap)
        actual, _, _ = map_reactive_action(command, previous_q=previous, q_cap=cap, ramp=ramp)
        assert actual == expected


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_invalid_actions_cannot_advance_physical_profile(case69, bad_value):
    previous = case69._vvc_state.steps_taken
    old_load = case69.net.load.p_mw.to_numpy(copy=True)
    actions = [np.zeros(space.shape) for space in case69.action_space]
    actions[0][0] = bad_value
    with pytest.raises(ValueError, match="nonfinite"):
        case69.step(actions)
    assert case69._vvc_state.steps_taken == previous
    np.testing.assert_array_equal(case69.net.load.p_mw, old_load)


def test_optional_feasible_actions_run_in_actual_case69():
    env = make_env(execution_state=True, action_parameterization="feasible_interval")
    env.reset()
    original_ratings = env.net.sgen[["sn_mva", "q_limit_mvar"]].copy()
    topology = topology_hash(env.net)
    for command in (-1., 1., 0.):
        _, _, _, info = env.step([np.full(space.shape, command) for space in env.action_space])
        assert info["converged"]
        assert info["action_replay_semantics"] == "normalized_command_u"
        assert info["action_parameterization"] == "feasible_interval"
        assert info["action_rate_limited_count"] == 0
        tails = execution_state_tails(env._vvc_state, [space.shape[0] for space in env.action_space])
        for tail, space in zip(tails, env.action_space):
            dim = space.shape[0]
            assert np.all(np.abs(tail[:dim]) <= tail[dim:2 * dim] + 1e-6)
    assert topology_hash(env.net) == topology
    pd.testing.assert_frame_equal(env.net.sgen[["sn_mva", "q_limit_mvar"]], original_ratings)
