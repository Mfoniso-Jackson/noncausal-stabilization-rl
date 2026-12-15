import torch

from env.multi_symbol_cue_validity_env_batched import ACTION_CAUSAL, BatchedMultiSymbolCueValidityEnv


def test_cue_tracks_hidden_state_before_decorrelation():
    torch.manual_seed(0)
    env = BatchedMultiSymbolCueValidityEnv(2000, [1.0, 1.0], cue_phase=4, target_phase=4, seed=1)
    for i in range(2):
        agreement = (env.cue_present[:, i] == env.hidden_state).float().mean().item()
        assert agreement > 0.85


def test_decorrelate_one_symbol_leaves_the_other_valid():
    torch.manual_seed(0)
    env = BatchedMultiSymbolCueValidityEnv(3000, [1.0, 1.0], cue_phase=4, target_phase=4, seed=2)
    env.decorrelate(symbol_id=0)
    env.reset()
    agr0 = (env.cue_present[:, 0] == env.hidden_state).float().mean().item()
    agr1 = (env.cue_present[:, 1] == env.hidden_state).float().mean().item()
    assert 0.4 < agr0 < 0.6
    assert agr1 > 0.85
    assert env.is_decorrelated(0) is True
    assert env.is_decorrelated(1) is False


def test_reverse_one_symbol_flips_only_that_symbol():
    torch.manual_seed(0)
    env = BatchedMultiSymbolCueValidityEnv(3000, [1.0, 1.0], cue_phase=4, target_phase=4, seed=3)
    env.reverse(symbol_id=1)
    env.reset()
    agr0 = (env.cue_present[:, 0] == env.hidden_state).float().mean().item()
    agr1 = (env.cue_present[:, 1] == env.hidden_state).float().mean().item()
    assert agr0 > 0.85
    assert agr1 < 0.15
    assert env.is_reversed(1) is True
    assert env.is_reversed(0) is False


def test_decorrelate_none_affects_every_symbol():
    torch.manual_seed(0)
    env = BatchedMultiSymbolCueValidityEnv(3000, [1.0, 1.0, 1.0], cue_phase=4, target_phase=4, seed=4)
    env.decorrelate()
    env.reset()
    for i in range(3):
        agreement = (env.cue_present[:, i] == env.hidden_state).float().mean().item()
        assert 0.4 < agreement < 0.6


def test_cue_and_cue_actions_never_affect_reward():
    torch.manual_seed(0)
    env = BatchedMultiSymbolCueValidityEnv(200, [1.0, 1.0], cue_phase=4, target_phase=4, seed=5)
    done = env.done
    for step_idx in range(5):
        action = torch.full((200,), env.cue_action(0), dtype=torch.long)
        obs, reward, done, info = env.step(action)
    assert bool(done.all())
    assert not bool(info["reward_obtained"].any())


def test_available_actions_and_action_count_scale_with_symbols():
    env = BatchedMultiSymbolCueValidityEnv(10, [0.9, 0.9, 0.9], cue_phase=4, target_phase=4, seed=6)
    assert env.action_count == 1 + 3 + 2
    assert env.available_actions() == (0, 1, 2, 3, 4, 5)
    assert env.cue_action(0) == 1
    assert env.cue_action(2) == 3
    assert env.neutral_actions == (4, 5)


def test_observation_vector_shape_and_cue_bits_only_at_cue_phase():
    env = BatchedMultiSymbolCueValidityEnv(50, [0.9, 0.9], cue_phase=4, target_phase=4, seed=7)
    obs = env.reset()
    assert obs.shape == (50, env.feature_dim)
    assert env.feature_dim == 2 + 5
    # before cue_phase, cue bits (columns 1 and 2) must be zero
    action = torch.zeros(50, dtype=torch.long)
    env.step(action)
    obs = env.observation_vector()
    assert torch.all(obs[:, 1] == 0.0)
    assert torch.all(obs[:, 2] == 0.0)


def test_requires_cue_phase_equals_target_phase():
    import pytest

    with pytest.raises(ValueError):
        BatchedMultiSymbolCueValidityEnv(10, [0.9, 0.9], cue_phase=3, target_phase=4, seed=8)


def test_requires_at_least_one_symbol():
    import pytest

    with pytest.raises(ValueError):
        BatchedMultiSymbolCueValidityEnv(10, [], cue_phase=4, target_phase=4, seed=9)


def test_episode_length_matches_scalar_env_exactly():
    env = BatchedMultiSymbolCueValidityEnv(30, [0.9, 0.9], cue_phase=4, target_phase=4, seed=10)
    steps = 0
    done = env.done
    while not bool(done.all()):
        action = torch.full((30,), ACTION_CAUSAL, dtype=torch.long)
        obs, reward, done, info = env.step(action)
        steps += 1
        assert bool(done.all()) or bool((~done).all())
    assert steps == 5
