"""Focused regression tests for the September learner's update repairs.

These tests need only the small PyTorch models, not a power-flow environment or
training data.  They exercise the numerical and gradient failures that can be
hidden by a successful training smoke run.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn


SOURCE = Path(__file__).resolve().parents[1] / "source"
sys.path.insert(0, str(SOURCE))

from networks import GlobalMixer, LocalActor, LocalCritic  # noqa: E402
from networks_gnn import GraphMixer  # noqa: E402
from legacy_update_utils import (  # noqa: E402
    actor_gradient_statistics,
    build_cosine_scheduler,
    clamp_log_alpha_,
    cosine_lr_floor,
    detached_temperature,
    deterministic_modules,
    frozen_evaluating_modules,
    prepare_target_modules,
    refresh_actor_observations,
    replay_critic_reference,
)


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_models():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.fixture(autouse=True)
def _isolated_random_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


def _constant_actor(means, log_stds):
    actor = LocalActor(3, len(means), hidden_dim=8)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.mean_layer.bias.copy_(torch.tensor(means, dtype=torch.float32))
        actor.log_std_layer.bias.copy_(torch.tensor(log_stds, dtype=torch.float32))
    return actor


def test_saturated_tanh_entropy_keeps_a_restoring_mean_gradient():
    """An epsilon after tanh used to erase this gradient at |mean| = 20."""
    actor = _constant_actor([20.0, -20.0], [-3.0, -3.0])
    action, log_prob = actor.sample(torch.zeros(32, 3))

    assert torch.equal(action[:, 0], torch.ones(32))
    assert torch.equal(action[:, 1], -torch.ones(32))
    assert torch.isfinite(log_prob).all()
    log_prob.mean().backward()

    gradient = actor.mean_layer.bias.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    # Gradient descent on alpha * log(pi) must move both means toward zero.
    assert gradient[0] > 1.9
    assert gradient[1] < -1.9
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in actor.parameters()
    )


@pytest.mark.parametrize("action_dim", [1, 2, 5])
def test_log_probability_matches_change_of_variables_and_sums_action_dims(action_dim):
    means = torch.linspace(-0.3, 0.4, action_dim).tolist()
    log_stds = torch.full((action_dim,), -1.5).tolist()
    actor = _constant_actor(means, log_stds)
    observations = torch.zeros(16, 3)

    torch.manual_seed(201)
    action, log_prob = actor.sample(observations)
    torch.manual_seed(201)
    mean, log_std = actor(observations)
    normal = torch.distributions.Normal(mean, log_std.exp())
    pre_tanh = normal.rsample()
    reference_per_dimension = normal.log_prob(pre_tanh) - torch.log1p(
        -torch.tanh(pre_tanh).square()
    )

    assert log_prob.shape == (16, 1)
    torch.testing.assert_close(action, torch.tanh(pre_tanh))
    torch.testing.assert_close(
        log_prob,
        reference_per_dimension.sum(dim=1, keepdim=True),
        rtol=2e-6,
        atol=2e-6,
    )


def _active_graph_mixer():
    """Avoid a false pass from the original zero GAT head / zero ramp."""
    mixer = GraphMixer(
        num_agents=4,
        adj_matrix=torch.ones(4, 4),
        hidden_dim=8,
        id_dim=2,
        edge_drop=0.5,
        gate_init_bias=2.0,
        gat_scale_init=1.0,
    )
    with torch.no_grad():
        mixer.head_gat.weight.copy_(torch.linspace(-0.4, 0.7, 8).reshape(1, -1))
        mixer.head_gat.bias.fill_(0.1)
    return mixer


def _graph_values():
    return torch.tensor([[0.2, -0.1, 0.4, 0.7], [1.0, -0.5, 0.3, -0.2]])


class _SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.7))
        self.dropout = nn.Dropout(0.0)

    def forward(self, observations):
        return [self.dropout(self.scale * observation) for observation in observations]


class _ToyCritic(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(weight))

    def forward(self, state, action):
        c = self.weight * (state.sum(dim=1, keepdim=True) + action)
        # A deliberately different residual catches accidentally treating c/e
        # as interchangeable estimates of a twin-Q model.
        return c, -3.0 * c - 1.0


class _ProductMixer(nn.Module):
    def forward(self, values):
        return (values[:, 0] * values[:, 1]).unsqueeze(1)


def _embeddings(encoders, observations, *, detach):
    embeddings = encoders(observations)
    return [value.detach() for value in embeddings] if detach else embeddings


def test_post_critic_refresh_uses_new_encoder_and_all_new_replay_components():
    encoder = _SharedEncoder()
    critics = [_ToyCritic(1.1), _ToyCritic(1.3)]
    raw_states = [torch.tensor([[0.2], [0.4]]), torch.tensor([[0.6], [0.8]])]
    replay_actions = [torch.full((2, 1), 0.1), torch.full((2, 1), -0.2)]
    optimizer = torch.optim.SGD(
        [*encoder.parameters(), *(p for critic in critics for p in critic.parameters())],
        lr=0.01,
    )

    initial_embeddings = encoder(raw_states)
    old_states = [torch.cat([raw, z], dim=1) for raw, z in zip(raw_states, initial_embeddings)]
    old_components = [
        critic(state, action)[0]
        for critic, state, action in zip(critics, old_states, replay_actions)
    ]
    old_values = [value.detach().clone() for value in old_components]
    old_encoder_scale = encoder.scale.detach().clone()
    sum(value.square().mean() for value in old_components).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    states = refresh_actor_observations(raw_states, encoder, _embeddings)
    references = replay_critic_reference(critics, states, replay_actions)

    assert not torch.equal(encoder.scale.detach(), old_encoder_scale)
    for i, (state, reference) in enumerate(zip(states, references)):
        expected_state = torch.cat([raw_states[i], raw_states[i] * encoder.scale.detach()], dim=1)
        expected_c = critics[i].weight.detach() * (
            expected_state.sum(dim=1, keepdim=True) + replay_actions[i]
        )
        torch.testing.assert_close(state, expected_state)
        torch.testing.assert_close(reference, expected_c)
        assert not state.requires_grad and not reference.requires_grad
        assert not torch.allclose(reference, old_values[i])

    action = torch.full((2, 1), 0.25, requires_grad=True)
    mixer = _ProductMixer()
    with frozen_evaluating_modules([*critics, mixer]):
        current_c, _ = critics[0](states[0], action)
        joint_q = mixer(torch.cat([current_c, references[1]], dim=1))
    gradient = torch.autograd.grad(joint_q.sum(), action)[0]
    torch.testing.assert_close(gradient, critics[0].weight.detach() * references[1])
    assert not torch.allclose(gradient, critics[0].weight.detach() * old_values[1])
    assert encoder.scale.grad is None
    assert all(parameter.grad is None for critic in critics for parameter in critic.parameters())


def test_encoder_refresh_is_deterministic_and_restores_training_modes():
    encoder = _SharedEncoder()
    encoder.dropout.p = 0.75
    encoder.train()
    raw_states = [torch.ones(8, 1), torch.full((8, 1), 2.0)]
    observations_seen = []

    def checked_embeddings(module, states, *, detach):
        observations_seen.append((module.training, module.dropout.training, torch.is_grad_enabled(), detach))
        return _embeddings(module, states, detach=detach)

    first = refresh_actor_observations(raw_states, encoder, checked_embeddings)
    second = refresh_actor_observations(raw_states, encoder, checked_embeddings)
    assert observations_seen == [(False, False, False, True)] * 2
    assert encoder.training and encoder.dropout.training
    for original, left, right in zip(raw_states, first, second):
        torch.testing.assert_close(left[:, :1], original)
        torch.testing.assert_close(left[:, 1:], original * encoder.scale.detach())
        assert torch.equal(left, right)


def test_refresh_without_encoder_preserves_the_unaugmented_observations():
    raw_states = [torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0]])]

    def forbidden_callback(*args, **kwargs):
        pytest.fail("the absent encoder must not be called")

    states = refresh_actor_observations(raw_states, None, forbidden_callback)
    assert len(states) == len(raw_states)
    for result, original in zip(states, raw_states):
        torch.testing.assert_close(result, original)


def _module_modes(modules):
    return {
        id(module): module.training
        for root in modules
        for module in root.modules()
    }


def test_frozen_eval_preserves_action_gradient_and_restores_mixed_modes():
    actor = nn.Linear(2, 1)
    critic = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.7), nn.Linear(4, 1))
    critic.train()
    critic[1].eval()
    critic[0].bias.requires_grad_(False)
    with torch.no_grad():
        critic[0].weight.fill_(0.3)
        critic[2].weight.fill_(0.4)
    expected_modes = _module_modes([critic])
    expected_flags = [parameter.requires_grad for parameter in critic.parameters()]
    observations = torch.tensor([[0.2, 0.4], [0.3, -0.1]])
    action = actor(observations)

    # Include a repeated descendant to verify shared parameters are restored
    # once rather than to the value observed after an earlier freeze.
    with frozen_evaluating_modules([critic, critic[0]]):
        assert not any(module.training for module in critic.modules())
        assert not any(parameter.requires_grad for parameter in critic.parameters())
        loss = critic(torch.cat([observations, action], dim=1)).mean()
    loss.backward()

    assert actor.weight.grad is not None and actor.weight.grad.norm() > 0
    assert all(parameter.grad is None for parameter in critic.parameters())
    assert _module_modes([critic]) == expected_modes
    assert [parameter.requires_grad for parameter in critic.parameters()] == expected_flags


def test_eval_context_restores_all_submodule_modes_after_an_exception():
    model = nn.Sequential(nn.Linear(2, 3), nn.Sequential(nn.Dropout(0.5), nn.Linear(3, 1)))
    model.train()
    model[1][0].eval()
    flags = [parameter.requires_grad for parameter in model.parameters()]
    modes = _module_modes([model])

    with pytest.raises(RuntimeError, match="intentional"):
        with deterministic_modules([model, model[1]]):
            assert not any(module.training for module in model.modules())
            assert [parameter.requires_grad for parameter in model.parameters()] == flags
            raise RuntimeError("intentional")
    assert _module_modes([model]) == modes


def test_frozen_context_restores_parameter_flags_after_an_exception():
    model = nn.Sequential(nn.Linear(2, 3), nn.Dropout(0.5), nn.Linear(3, 1))
    model[0].bias.requires_grad_(False)
    modes = _module_modes([model])
    flags = [parameter.requires_grad for parameter in model.parameters()]
    with pytest.raises(RuntimeError, match="intentional"):
        with frozen_evaluating_modules([model]):
            raise RuntimeError("intentional")
    assert _module_modes([model]) == modes
    assert [parameter.requires_grad for parameter in model.parameters()] == flags


def test_prepared_graph_target_is_deterministic_with_a_live_gat_branch():
    target = _active_graph_mixer()
    values = _graph_values()
    target.train()
    with torch.no_grad():
        stochastic = [target(values) for _ in range(8)]
    assert any(not torch.equal(stochastic[0], value) for value in stochastic[1:])

    prepare_target_modules([target])
    assert not any(module.training for module in target.modules())
    assert not any(parameter.requires_grad for parameter in target.parameters())
    rng_before = torch.get_rng_state().clone()
    expected = target(values)
    for _ in range(4):
        assert torch.equal(target(values), expected)
    assert torch.equal(torch.get_rng_state(), rng_before)


@pytest.mark.parametrize("initial_alpha", [0.2, torch.tensor(0.2, requires_grad=True)])
def test_fixed_or_adaptive_temperature_is_a_detached_compatible_tensor(initial_alpha):
    reference = torch.ones(2, 1, dtype=torch.float64)
    alpha = detached_temperature(initial_alpha, reference)
    assert torch.is_tensor(alpha)
    assert alpha.dtype == reference.dtype and alpha.device == reference.device
    assert not alpha.requires_grad
    assert alpha.item() == pytest.approx(0.2)
    # This is the same operation that failed for a Python float in Actor loss.
    actor = nn.Linear(1, 1).double()
    optimizer = torch.optim.SGD(actor.parameters(), lr=0.01)
    initial = actor.weight.detach().clone()
    loss = (alpha.detach() * actor(reference)).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert not torch.equal(actor.weight.detach(), initial)


def test_temperature_floor_preserves_default_and_can_be_reduced_or_disabled():
    default = torch.tensor([-10.0], requires_grad=True)
    clamp_log_alpha_(default)
    assert default.item() == pytest.approx(-3.0)
    tuned = torch.tensor([-10.0], requires_grad=True)
    clamp_log_alpha_(tuned, minimum=0.005)
    assert tuned.item() == pytest.approx(math.log(0.005))
    disabled = torch.tensor([-10.0], requires_grad=True)
    clamp_log_alpha_(disabled, minimum=0.0)
    assert disabled.item() == -10.0


def test_learning_rate_floor_retains_default_and_allows_separate_ratios():
    assert cosine_lr_floor(3e-4) == pytest.approx(3e-6)
    assert cosine_lr_floor(3e-4, None) == pytest.approx(3e-6)
    actor_floor = cosine_lr_floor(3e-4, 0.2)
    critic_floor = cosine_lr_floor(3e-4, 0.05)
    assert actor_floor == pytest.approx(6e-5)
    assert critic_floor == pytest.approx(1.5e-5)


def test_component_gradient_diagnostics_measure_conflict_without_changing_training_state():
    actor = _constant_actor([3.0, 0.0], [-3.0, -3.0])
    actions, log_prob = actor.sample(torch.zeros(16, 3))
    reward_q_loss = -actions.mean()
    entropy_loss = 0.2 * log_prob.mean()
    safety_loss = -2.0 * reward_q_loss
    saved_gradients = []
    for parameter in actor.parameters():
        parameter.grad = torch.full_like(parameter, 0.07)
        saved_gradients.append(parameter.grad.clone())
    rng_before = torch.get_rng_state().clone()

    stats = actor_gradient_statistics(
        actor,
        reward_q_loss=reward_q_loss,
        entropy_loss=entropy_loss,
        safety_loss=safety_loss,
        actions=actions,
    )

    assert torch.equal(torch.get_rng_state(), rng_before)
    for parameter, previous_gradient in zip(actor.parameters(), saved_gradients):
        assert torch.equal(parameter.grad, previous_gradient)
    assert stats["reward_q_gradient_norm"] > 0
    assert stats["entropy_gradient_norm"] > 0
    assert stats["safety_gradient_norm"] == pytest.approx(2.0 * stats["reward_q_gradient_norm"])
    assert stats["reward_q_safety_cosine"] == pytest.approx(-1.0, abs=1e-6)
    assert stats["safety_to_reward_gradient_ratio"] == pytest.approx(2.0)
    assert stats["action_saturation_fraction"] == 0.5

    total = reward_q_loss + entropy_loss + safety_loss
    for parameter in actor.parameters():
        parameter.grad = None
    # The diagnostic's retained graphs must still support the real update.
    total.backward()
    actual_norm = math.sqrt(sum(
        float(parameter.grad.square().sum())
        for parameter in actor.parameters()
        if parameter.grad is not None
    ))
    assert stats["total_gradient_norm"] == pytest.approx(actual_norm, rel=1e-5)


def test_absent_safety_component_is_reported_without_a_spurious_cosine():
    actor = _constant_actor([0.2], [-1.0])
    actions, log_prob = actor.sample(torch.zeros(4, 3))
    stats = actor_gradient_statistics(
        actor,
        reward_q_loss=-actions.mean(),
        entropy_loss=0.2 * log_prob.mean(),
        actions=actions,
    )
    assert stats["safety_gradient_norm"] == 0.0
    assert stats["reward_q_safety_cosine"] is None
    assert stats["entropy_safety_cosine"] is None
    assert all(parameter.grad is None for parameter in actor.parameters())


def test_two_complete_updates_with_fixed_float_alpha_and_real_legacy_networks():
    """Exercise graph lifetime and parameter ownership across real updates."""
    observation_dims, action_dims = [3, 4], [1, 2]
    actors = [LocalActor(o, a, hidden_dim=8) for o, a in zip(observation_dims, action_dims)]
    critics = [LocalCritic(o, a, hidden_dim=8) for o, a in zip(observation_dims, action_dims)]
    mixer = GlobalMixer(2, hidden_dim=8)
    targets, target_mixer = copy.deepcopy(critics), copy.deepcopy(mixer)
    prepare_target_modules([*targets, target_mixer])
    value_parameters = [p for module in [*critics, mixer] for p in module.parameters()]
    value_optimizer = torch.optim.Adam(value_parameters, lr=1e-3)
    actor_optimizers = [torch.optim.Adam(actor.parameters(), lr=1e-3) for actor in actors]
    states = [torch.randn(12, dimension) for dimension in observation_dims]
    next_states = [torch.randn(12, dimension) for dimension in observation_dims]
    replay_actions = [torch.tanh(torch.randn(12, dimension)) for dimension in action_dims]
    reward = torch.randn(12, 1)

    for _ in range(2):
        alpha = detached_temperature(0.2, states[0])
        with torch.no_grad():
            next_actions_and_log_probs = [actor.sample(state) for actor, state in zip(actors, next_states)]
            next_components = [
                target(state, action_and_log_prob[0])
                for target, state, action_and_log_prob in zip(targets, next_states, next_actions_and_log_probs)
            ]
            next_q = target_mixer(torch.cat([component[0] for component in next_components], dim=1))
            next_q = next_q + sum(component[1] for component in next_components)
            next_q = next_q - alpha * sum(pair[1] for pair in next_actions_and_log_probs)
            bellman_target = reward + 0.9 * next_q
        components = [critic(state, action) for critic, state, action in zip(critics, states, replay_actions)]
        predicted_q = mixer(torch.cat([component[0] for component in components], dim=1))
        predicted_q = predicted_q + sum(component[1] for component in components)
        value_optimizer.zero_grad(set_to_none=True)
        (predicted_q - bellman_target).square().mean().backward()
        value_optimizer.step()
        value_optimizer.zero_grad(set_to_none=True)

        actor_states = refresh_actor_observations(states, None, _embeddings)
        references = replay_critic_reference(critics, actor_states, replay_actions)
        value_before = [parameter.detach().clone() for parameter in value_parameters]
        actor_before = [[parameter.detach().clone() for parameter in actor.parameters()] for actor in actors]
        with frozen_evaluating_modules([*critics, mixer]):
            for index, (actor, critic, state, optimizer) in enumerate(zip(actors, critics, actor_states, actor_optimizers)):
                action, log_prob = actor.sample(state)
                c_current, e_current = critic(state, action)
                values = list(references)
                values[index] = c_current
                policy_q = mixer(torch.cat(values, dim=1)) + e_current
                loss = (alpha.detach() * log_prob - policy_q).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        assert all(torch.equal(parameter.detach(), before) for parameter, before in zip(value_parameters, value_before))
        assert all(parameter.grad is None for parameter in value_parameters)
        for actor, previous in zip(actors, actor_before):
            assert any(not torch.equal(parameter.detach(), before) for parameter, before in zip(actor.parameters(), previous))
            assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in actor.parameters())
        for target, source in zip([*targets, target_mixer], [*critics, mixer]):
            assert not target.training
            assert all(parameter.grad is None and not parameter.requires_grad for parameter in target.parameters())
            with torch.no_grad():
                for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
                    target_parameter.lerp_(source_parameter, 0.1)


def _two_group_optimizer(values=None):
    if values is None:
        values = [torch.tensor([0.4]), torch.tensor([-0.2])]
    parameters = [nn.Parameter(value.detach().clone()) for value in values]
    optimizer = torch.optim.Adam([
        {"params": [parameters[0]], "lr": 3e-4},
        {"params": [parameters[1]], "lr": 3e-5},
    ])
    return optimizer, parameters


def _optimizer_schedule_step(optimizer, scheduler, parameters):
    optimizer.zero_grad(set_to_none=True)
    loss = sum((parameter - 0.1 * (index + 1)).square().sum()
               for index, parameter in enumerate(parameters))
    loss.backward()
    optimizer.step()
    scheduler.step()


def _group_learning_rates(optimizer):
    return [group["lr"] for group in optimizer.param_groups]


def test_default_scheduler_matches_legacy_absolute_floor_at_every_step():
    optimizer, parameters = _two_group_optimizer()
    reference_optimizer, reference_parameters = _two_group_optimizer()
    scheduler = build_cosine_scheduler(
        optimizer, epochs=12, legacy_eta_min=3e-6, floor_ratio=None,
    )
    reference = torch.optim.lr_scheduler.CosineAnnealingLR(
        reference_optimizer, T_max=12, eta_min=3e-6,
    )
    assert _group_learning_rates(optimizer) == [3e-4, 3e-5]
    for _ in range(12):
        _optimizer_schedule_step(optimizer, scheduler, parameters)
        _optimizer_schedule_step(reference_optimizer, reference, reference_parameters)
        assert _group_learning_rates(optimizer) == _group_learning_rates(reference_optimizer)
    # Keeping the default means keeping the old shared absolute eta_min.
    assert _group_learning_rates(optimizer) == [3e-6, 3e-6]


def test_explicit_scheduler_ratio_scales_each_group_without_raising_the_slow_group():
    optimizer, parameters = _two_group_optimizer()
    initial_rates = _group_learning_rates(optimizer)
    scheduler = build_cosine_scheduler(
        optimizer, epochs=12, legacy_eta_min=3e-6, floor_ratio=0.2,
    )
    for step in range(13):
        rates = _group_learning_rates(optimizer)
        assert rates[0] / rates[1] == pytest.approx(10.0, rel=1e-12)
        assert all(0.0 < current <= initial for current, initial in zip(rates, initial_rates))
        if step < 12:
            _optimizer_schedule_step(optimizer, scheduler, parameters)
    assert _group_learning_rates(optimizer) == pytest.approx([6e-5, 6e-6])


@pytest.mark.parametrize("floor_ratio", [None, 0.2])
def test_scheduler_and_optimizer_restore_the_remaining_schedule(floor_ratio):
    optimizer, parameters = _two_group_optimizer()
    scheduler = build_cosine_scheduler(
        optimizer, epochs=10, legacy_eta_min=3e-6, floor_ratio=floor_ratio,
    )
    for _ in range(4):
        _optimizer_schedule_step(optimizer, scheduler, parameters)
    optimizer_checkpoint = copy.deepcopy(optimizer.state_dict())
    scheduler_checkpoint = copy.deepcopy(scheduler.state_dict())
    resumed_optimizer, resumed_parameters = _two_group_optimizer(parameters)

    # Deliberately use different constructor values. The checkpoint must own
    # the schedule, including the serializable per-group multiplier settings.
    resumed_scheduler = build_cosine_scheduler(
        resumed_optimizer,
        epochs=17,
        legacy_eta_min=1e-7,
        floor_ratio=None if floor_ratio is None else 0.7,
    )
    resumed_optimizer.load_state_dict(optimizer_checkpoint)
    resumed_scheduler.load_state_dict(scheduler_checkpoint)
    assert _group_learning_rates(resumed_optimizer) == _group_learning_rates(optimizer)
    for _ in range(6):
        _optimizer_schedule_step(optimizer, scheduler, parameters)
        _optimizer_schedule_step(resumed_optimizer, resumed_scheduler, resumed_parameters)
        assert _group_learning_rates(resumed_optimizer) == _group_learning_rates(optimizer)
        for resumed, uninterrupted in zip(resumed_parameters, parameters):
            torch.testing.assert_close(resumed, uninterrupted, rtol=0, atol=0)
