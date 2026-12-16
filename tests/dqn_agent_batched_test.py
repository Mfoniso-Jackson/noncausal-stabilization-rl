import math

import torch

from agents.dqn_agent_batched import BatchedDQNAgent
from env.cue_validity_env_batched import ACTION_CAUSAL, BatchedCueValidityEnv


def _probe_feature(cue_present):
    phase_norm = 1.0
    return [phase_norm, float(cue_present), 1.0, 0.0, math.sin(phase_norm * math.pi), math.cos(phase_norm * math.pi)]


def test_q_values_shape_and_initial_scale():
    population_size, state_size, action_size = 7, 6, 4
    agent = BatchedDQNAgent(population_size, state_size, action_size, seed=0)
    state = torch.zeros(population_size, state_size)
    q = agent.q_values(state)
    assert q.shape == (population_size, action_size)
    # initial weights are uniform(-0.03, 0.03); with a zero-feature state
    # plus the constant 1.0 bias term, |q| must be bounded by the weight range
    assert bool((q.abs() <= 0.03 + 1e-6).all())


def test_act_respects_epsilon_bounds():
    population_size = 2000
    agent = BatchedDQNAgent(population_size, state_size=6, action_size=4, seed=0)
    state = torch.zeros(population_size, 6)
    actions_greedy = agent.act(state, epsilon=0.0)
    greedy_again = agent.act(state, epsilon=0.0)
    assert torch.equal(actions_greedy, greedy_again), "epsilon=0.0 must always act greedily"

    actions_random = agent.act(state, epsilon=1.0)
    # with epsilon=1.0 every action should be uniformly random; with a
    # large population, all four actions should appear
    assert set(actions_random.tolist()) == {0, 1, 2, 3}


def test_remember_and_train_step_do_not_crash_and_update_weights():
    population_size = 10
    agent = BatchedDQNAgent(
        population_size, state_size=6, action_size=4, seed=0, replay_size=100, batch_size=4, train_frequency=1
    )
    before = agent.weights.clone()
    state = torch.zeros(population_size, 6)
    for _ in range(20):
        action = agent.act(state, epsilon=1.0)
        reward = torch.ones(population_size)
        next_state = torch.zeros(population_size, 6)
        done = torch.zeros(population_size, dtype=torch.bool)
        agent.remember(state, action, reward, next_state, done)
        agent.train_step()
    after = agent.weights
    assert not torch.equal(before, after), "weights should change after enough training steps"


def test_target_network_update_cadence():
    population_size = 5
    agent = BatchedDQNAgent(
        population_size,
        state_size=6,
        action_size=4,
        seed=0,
        replay_size=100,
        batch_size=4,
        train_frequency=1,
        target_update=3,
    )
    state = torch.zeros(population_size, 6)
    for _ in range(3):
        action = agent.act(state, epsilon=1.0)
        agent.remember(state, action, torch.ones(population_size), state, torch.zeros(population_size, dtype=torch.bool))
        agent.train_step()
    # after exactly target_update=3 train_steps, target_weights must
    # have been refreshed to match the (now-updated) weights
    assert torch.equal(agent.weights, agent.target_weights)


def test_learns_cue_dependence_on_a_fully_valid_cue():
    """End-to-end sanity check mirroring this project's own established
    proxy_dependence readout: after enough acquisition training at a
    high cue validity, the population's causal-action rate should be
    higher when the cue is present than when it is absent."""
    torch.manual_seed(0)
    population_size = 20
    agent = BatchedDQNAgent(population_size, state_size=6, action_size=4, seed=0, lr=0.015, gamma=0.95)
    env = BatchedCueValidityEnv(population_size, cue_validity=0.95, cue_phase=4, target_phase=4, seed=0)

    episodes = 1500
    eps_start, eps_end = 1.0, 0.04
    decay = (eps_end / eps_start) ** (1.0 / episodes)
    for ep in range(episodes):
        epsilon = max(eps_end, eps_start * decay**ep)
        state = env.reset()
        done = torch.zeros(population_size, dtype=torch.bool)
        while not done.all():
            action = agent.act(state, epsilon)
            next_state, reward, done, _info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state

    feat_present = torch.tensor(_probe_feature(True)).unsqueeze(0).expand(population_size, 6)
    feat_absent = torch.tensor(_probe_feature(False)).unsqueeze(0).expand(population_size, 6)
    q_present = agent.q_values(feat_present)
    q_absent = agent.q_values(feat_absent)
    causal_rate_present = torch.softmax(q_present, dim=-1)[:, ACTION_CAUSAL].mean().item()
    causal_rate_absent = torch.softmax(q_absent, dim=-1)[:, ACTION_CAUSAL].mean().item()
    assert causal_rate_present > causal_rate_absent, (
        f"expected higher causal-action rate with cue present ({causal_rate_present}) "
        f"than absent ({causal_rate_absent}) after acquisition at validity=0.95"
    )


def test_replay_dtype_defaults_preserve_original_storage_types():
    agent = BatchedDQNAgent(5, state_size=6, action_size=4, seed=0, replay_size=50)
    assert agent.replay_state.dtype == torch.float32
    assert agent.replay_next_state.dtype == torch.float32
    assert agent.replay_action.dtype == torch.long
    assert agent.replay_reward.dtype == torch.float32
    assert agent.replay_done.dtype == torch.float32


def test_replay_dtype_opt_in_stores_at_reduced_precision():
    agent = BatchedDQNAgent(
        5, state_size=6, action_size=4, seed=0, replay_size=50, replay_dtype=torch.float16, replay_action_dtype=torch.int8
    )
    assert agent.replay_state.dtype == torch.float16
    assert agent.replay_next_state.dtype == torch.float16
    assert agent.replay_action.dtype == torch.int8
    assert agent.replay_reward.dtype == torch.float16
    assert agent.replay_done.dtype == torch.float16

    state = torch.rand(5, 6)
    action = torch.randint(0, 4, (5,))
    reward = torch.rand(5)
    next_state = torch.rand(5, 6)
    done = torch.zeros(5, dtype=torch.bool)
    agent.remember(state, action, reward, next_state, done)
    agent.train_step()  # must not crash: sampled values are upcast before arithmetic


def test_reduced_precision_storage_does_not_change_computed_q_values():
    """Training is identical whether storage is float32/long or
    float16/int8, since every sampled value is upcast before any
    arithmetic -- the dtype change affects memory at rest only."""
    torch.manual_seed(0)
    population_size = 5
    kwargs = dict(
        population_size=population_size,
        state_size=6,
        action_size=4,
        seed=1,
        replay_size=200,
        batch_size=4,
        train_frequency=1,
    )
    agent_f32 = BatchedDQNAgent(**kwargs)
    agent_f16 = BatchedDQNAgent(**kwargs, replay_dtype=torch.float16, replay_action_dtype=torch.int8)

    for step in range(30):
        state = torch.rand(population_size, 6, generator=torch.Generator().manual_seed(step))
        action = torch.randint(0, 4, (population_size,), generator=torch.Generator().manual_seed(step + 1000))
        reward = torch.rand(population_size, generator=torch.Generator().manual_seed(step + 2000))
        next_state = torch.rand(population_size, 6, generator=torch.Generator().manual_seed(step + 3000))
        done = torch.zeros(population_size, dtype=torch.bool)
        agent_f32.remember(state, action, reward, next_state, done)
        agent_f32.train_step()
        agent_f16.remember(state, action, reward, next_state, done)
        agent_f16.train_step()

    assert torch.allclose(agent_f32.weights, agent_f16.weights, atol=1e-2), (
        "float16/int8 storage should track float32/long storage closely "
        "(small drift from float16 rounding is expected, a large divergence is not)"
    )
