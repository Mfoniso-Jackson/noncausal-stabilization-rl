"""Population-Scale Single-Cue Endogenous Validity, 25x Population-Size
Scale-Up (P6 support module, single-cue half).

Pre-registered design: docs/symbolic_stabilization_population_scaleup500_equilibrium_validity_dose_response.md.

No new environment or mechanism: reuses env/cue_validity_env.py::CueValidityEnv
via experiments/cue_validity_proxy_dependence_experiment.py's LinearAgentWrapper
and read_metrics -- the identical population-feedback machinery as
experiments/population_scaleup_endogenous_validity_experiment.py (P4,
100 agents), with POPULATION_SIZE changed from 100 to 500. Written as a
standalone module, mirroring P4's own convention, rather than modifying
P1's or P4's closed, already-published scripts. Exposes only the
acquisition-round building blocks P3/P5's own orchestration pattern
needs (make_population, train_round, population_mean_proxy_dependence,
epsilon_for_episode, and the round/validity-feedback constants) -- P1's
and P4's own run()/statistics code is not reused and is not duplicated
here.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.cue_validity_proxy_dependence_experiment import (
    EPSILON_END,
    EPSILON_START,
    TARGET_PHASE,
    LinearAgentWrapper,
    mean,
    read_metrics,
)
from env.cue_validity_env import CueValidityEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

AGENT_TYPE = "linear_raw"
POPULATION_SIZE = 500  # P4's 100 x 5, P1's 20 x 25 -- the one variable this pilot changes
BLOCK_SIZE = 50
ACQUISITION_ROUNDS = 60
V_FLOOR = 0.1
V_CEIL = 0.95
K_GAIN = 5.0
INTERVENTION_EPSILON = EPSILON_END


def epsilon_for_episode(episode_index, total_acquisition_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_acquisition_episodes)
    return max(EPSILON_END, EPSILON_START * (decay ** episode_index))


def make_population(seed_base, validity, n=POPULATION_SIZE):
    envs = [CueValidityEnv(validity, cue_phase=TARGET_PHASE, target_phase=TARGET_PHASE, seed=seed_base + j) for j in range(n)]
    agents = [LinearAgentWrapper(seed_base + j, orthogonal=False) for j in range(n)]
    return envs, agents


def train_round(envs, agents, epsilons):
    for env, agent in zip(envs, agents):
        for epsilon in epsilons:
            agent.train_episode(env, epsilon)


def population_mean_proxy_dependence(agents, validity):
    deps = [read_metrics(AGENT_TYPE, agent, validity)[1] for agent in agents]
    return mean(deps)
