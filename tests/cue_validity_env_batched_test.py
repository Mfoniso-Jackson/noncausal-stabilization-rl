import torch

from env.cue_validity_env_batched import ACTION_CAUSAL, ACTION_CUE, BatchedCueValidityEnv


def test_cue_tracks_hidden_state_before_decorrelation():
    env = BatchedCueValidityEnv(population_size=4000, cue_validity=1.0, cue_phase=4, target_phase=4, seed=0)
    agreements = (env.cue_present == env.hidden_state).float().mean().item()
    assert agreements > 0.85, f"expected strong cue/state agreement at validity=1.0, got {agreements}"


def test_decorrelate_removes_cue_state_relationship():
    env = BatchedCueValidityEnv(population_size=4000, cue_validity=1.0, cue_phase=4, target_phase=4, seed=0)
    env.decorrelate()
    assert env.is_decorrelated
    env.reset()
    rate = (env.cue_present == env.hidden_state).float().mean().item()
    assert 0.45 < rate < 0.55, f"expected ~50% agreement after decorrelation, got {rate}"


def test_reverse_flips_cue_state_correlation():
    env = BatchedCueValidityEnv(population_size=4000, cue_validity=1.0, cue_phase=4, target_phase=4, seed=0)
    env.reverse()
    assert env.is_reversed
    env.reset()
    rate = (env.cue_present == env.hidden_state).float().mean().item()
    assert rate < 0.15, f"expected strong anti-correlation after reverse(), got agreement rate {rate}"


def test_cue_and_cue_action_never_affect_reward():
    """Reward must depend only on hidden_state and the causal action at
    target_phase, regardless of cue_validity, cue_present, or which
    action is chosen at non-target phases -- this must hold both before
    and after decorrelate(), and for the whole population at once."""
    population_size = 500
    for validity in (0.0, 0.5, 1.0):
        for decorrelated in (False, True):
            env = BatchedCueValidityEnv(population_size, cue_validity=validity, cue_phase=4, target_phase=4, seed=1)
            if decorrelated:
                env.decorrelate()
                env.reset()
            done = torch.zeros(population_size, dtype=torch.bool)
            info = None
            while not done.all():
                action = torch.full((population_size,), ACTION_CUE, dtype=torch.long)
                if env.phase == env.target_phase:
                    action = torch.full((population_size,), ACTION_CAUSAL, dtype=torch.long)
                _, _reward, done, info = env.step(action)
            expected_goal = env.hidden_state == 1
            assert bool((info["reward_obtained"] == expected_goal).all())


def test_available_actions_and_action_space_fixed_across_conditions():
    for validity in (0.0, 0.5, 1.0):
        env = BatchedCueValidityEnv(population_size=10, cue_validity=validity, cue_phase=4, target_phase=4, seed=0)
        assert env.available_actions() == (0, 1, 2, 3)


def test_observation_vector_shape_and_cue_bit_only_at_cue_phase():
    population_size = 50
    env = BatchedCueValidityEnv(population_size, cue_validity=1.0, cue_phase=4, target_phase=4, seed=0)
    vector = env.reset()
    assert vector.shape == (population_size, 6)
    assert bool((vector[:, 1] == 0.0).all())  # phase 0, not cue_phase
    done = torch.zeros(population_size, dtype=torch.bool)
    while not done.all():
        action = torch.full((population_size,), 2, dtype=torch.long)
        vector, _reward, done, _info = env.step(action)
    # final observation is at target_phase == cue_phase, so cue_bit should
    # vary with env.cue_present rather than being uniformly zero
    assert bool((vector[:, 1] == env.cue_present.float()).all())


def test_requires_cue_phase_equals_target_phase():
    import pytest

    with pytest.raises(ValueError):
        BatchedCueValidityEnv(population_size=5, cue_validity=0.5, cue_phase=3, target_phase=4, seed=0)


def test_reverse_and_decorrelate_never_both_true_by_default():
    env = BatchedCueValidityEnv(population_size=5, cue_validity=0.5, cue_phase=4, target_phase=4, seed=0)
    assert not env.is_decorrelated
    assert not env.is_reversed


def test_episode_length_matches_scalar_env_exactly():
    """Every population-pilot script that uses this environment sets
    cue_phase == target_phase, which makes every agent's episode exactly
    target_phase + 1 steps, synchronized across the whole population --
    the assumption the orchestration code (and the scalar
    CueValidityEnv this class mirrors) relies on."""
    population_size = 20
    env = BatchedCueValidityEnv(population_size, cue_validity=0.5, cue_phase=4, target_phase=4, seed=0)
    env.reset()
    steps = 0
    done = torch.zeros(population_size, dtype=torch.bool)
    while not done.all():
        action = torch.zeros(population_size, dtype=torch.long)
        _, _reward, done, _info = env.step(action)
        steps += 1
        assert bool(done.all()) or bool((~done).all()), "episodes must stay synchronized across the population"
    assert steps == 5
