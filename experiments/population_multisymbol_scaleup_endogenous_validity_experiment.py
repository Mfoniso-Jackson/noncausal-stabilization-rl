"""Population-Scale Multi-Symbol Endogenous Validity, 5x Population-Size
Scale-Up (P5 support module).

Pre-registered design: docs/symbolic_stabilization_population_scaleup_equilibrium_validity_dose_response.md.

No new environment or mechanism: reuses env/multi_symbol_cue_validity_env.py
via experiments/symbolic_stabilization_identity_experiment.py's make_env,
MultiSymbolLinearAgentWrapper, and read_metrics_for_symbol -- the identical
population-feedback machinery as experiments/population_multisymbol_endogenous_validity_experiment.py
(P2), with POPULATION_SIZE changed from 20 to 100. Written as a standalone
module, mirroring experiments/population_scaleup_endogenous_validity_experiment.py's
(P4) own convention, rather than modifying P2's closed, already-published
script. Exposes only the acquisition-round building blocks P3's own
orchestration pattern needs (make_population, train_round,
population_mean_proxy_dependence, epsilon_for_episode, and the round/
validity-feedback constants) -- P2's own run()/statistics code is not
reused and is not duplicated here.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.symbolic_stabilization_identity_experiment import (
    EPSILON_END,
    EPSILON_START,
    MultiSymbolLinearAgentWrapper,
    make_env,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

POPULATION_SIZE = 100  # P2's 20 x 5 -- the one variable this pilot changes
BLOCK_SIZE = 50
ACQUISITION_ROUNDS = 60
V_FLOOR = 0.1
V_CEIL = 0.95
K_GAIN = 5.0
INTERVENTION_EPSILON = EPSILON_END

TARGET_SYMBOL = 0
COMPANION_SYMBOL = 1


def epsilon_for_episode(episode_index, total_acquisition_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_acquisition_episodes)
    return max(EPSILON_END, EPSILON_START * (decay ** episode_index))


def make_population(seed_base, companion_validity, n=POPULATION_SIZE):
    envs = [make_env([V_FLOOR, companion_validity], seed_base + j) for j in range(n)]
    agents = [MultiSymbolLinearAgentWrapper(seed_base + j, envs[j].feature_dim, envs[j].action_count) for j in range(n)]
    return envs, agents


def train_round(envs, agents, epsilons):
    for env, agent in zip(envs, agents):
        for epsilon in epsilons:
            agent.train_episode(env, epsilon)


def population_mean_proxy_dependence(agents, envs):
    deps = [read_metrics_for_symbol(agent, env, TARGET_SYMBOL)[1] for agent, env in zip(agents, envs)]
    return sum(deps) / len(deps)
