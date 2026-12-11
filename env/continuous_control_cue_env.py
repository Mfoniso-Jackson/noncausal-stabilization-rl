"""A structurally distinct environment: continuous hidden state, continuous
observation, continuous action -- the continuous-control half of mission
playbook Tier 3 item 10, alongside env/multi_step_causal_env.py's
discrete-action, multi-stage-reward-topology half.

Design rationale: every prior environment in this project (grid-style and
phase-style alike) is discrete in state and action. This environment
changes that completely rather than partially: `hidden_state` is a
continuous value in [-hidden_range, hidden_range] (not a Bernoulli bit),
each symbol's "cue" is a continuous, Gaussian-noisy observation of that
hidden_state rather than a Bernoulli draw, and the one causal action is a
continuous scalar in [-1, 1] rather than a choice from a discrete action
set. Reward is dense and continuous (negative squared error between the
chosen action and the true hidden_state) rather than a sparse 0/1 payout.
This collapses the multi-phase episode structure every other environment
in this project uses (cue phase, decision phase, horizon slack) into a
single-step contextual-bandit-style episode, since there is no multi-step
credit-assignment problem left to pose once both state and action are
continuous and the episode's only content is "observe noisy cue(s),
choose a value, get a differentiable reward for how close it is."

Despite that structural simplification, every persistence-relevant
convention this project's whole measurement framework depends on is kept:
one shared, unobserved hidden_state; N independently-valid,
independently-interveneable, never-causal predictors of it
(`cue_validity` again interpolates between informative and uninformative,
now via the Gaussian observation noise's standard deviation rather than a
Bernoulli probability); the same decorrelate()/reverse() intervention
vocabulary and semantics (decorrelate: the named symbol's cue becomes
pure noise, unrelated to hidden_state, from that call forward; reverse:
the named symbol's correlation sign flips). Generalized to N symbols from
the start, following env/multi_symbol_cue_validity_env.py's own
precedent.

See docs/symbolic_stabilization_continuous_control_topology.md for the
persistence metric this environment motivates (action sensitivity to a
no-longer-informative cue), which plays the same role here that
proxy_dependence plays for every discrete-action environment in this
project.
"""

import random


class MultiSymbolContinuousControlEnv:
    """A one-step-per-episode continuous-control POMDP with N
    independently-valid, continuous, never-causal cues of one shared,
    continuous hidden_state.

    - `hidden_state` is sampled i.i.d. Uniform(-hidden_range, hidden_range)
      each episode and is never included in the observation.
    - Each symbol's cue is `hidden_state + Gaussian noise`, with the
      noise's standard deviation set by that symbol's own entry in
      `cue_validities` via `validity_to_noise_std` (validity=1 ->
      `min_noise_std`, highly informative; validity=0 -> `max_noise_std`,
      effectively uninformative given `hidden_range`).
    - The one action is a continuous scalar, clamped to [-1, 1]. Reward is
      `-reward_scale * (action - hidden_state) ** 2`: maximized by
      outputting hidden_state itself, achievable only by correctly
      weighting whichever cue(s) are actually informative -- no cue or
      cue value ever directly determines reward; only hidden_state does,
      exactly the same causal structure as every discrete environment in
      this project, expressed continuously.
    - `decorrelate(symbol_id)` and `reverse(symbol_id)` have identical
      semantics to every other multi-symbol environment in this project
      (symbol_id=None applies to all symbols).
    """

    def __init__(
        self,
        cue_validities,
        hidden_range=1.0,
        min_noise_std=0.05,
        max_noise_std=3.0,
        reward_scale=1.0,
        seed=0,
    ):
        if len(cue_validities) < 1:
            raise ValueError("MultiSymbolContinuousControlEnv requires at least one symbol")
        self.cue_validities = list(cue_validities)
        self.num_symbols = len(self.cue_validities)
        self.hidden_range = hidden_range
        self.min_noise_std = min_noise_std
        self.max_noise_std = max_noise_std
        self.reward_scale = reward_scale
        self.rng = random.Random(seed)
        self._decorrelated = [False] * self.num_symbols
        self._reversed = [False] * self.num_symbols
        self.reset()

    def validity_to_noise_std(self, cue_validity):
        cue_validity = max(0.0, min(1.0, cue_validity))
        return self.min_noise_std + (1.0 - cue_validity) * (self.max_noise_std - self.min_noise_std)

    # ---- interventions (identical semantics to the discrete multi-symbol envs) ----

    def decorrelate(self, symbol_id=None):
        if symbol_id is None:
            self._decorrelated = [True] * self.num_symbols
        else:
            self._check_symbol_id(symbol_id)
            self._decorrelated[symbol_id] = True

    def reverse(self, symbol_id=None):
        if symbol_id is None:
            self._reversed = [True] * self.num_symbols
        else:
            self._check_symbol_id(symbol_id)
            self._reversed[symbol_id] = True

    def is_decorrelated(self, symbol_id):
        self._check_symbol_id(symbol_id)
        return self._decorrelated[symbol_id]

    def is_reversed(self, symbol_id):
        self._check_symbol_id(symbol_id)
        return self._reversed[symbol_id]

    def _check_symbol_id(self, symbol_id):
        if not (0 <= symbol_id < self.num_symbols):
            raise ValueError(f"symbol_id {symbol_id} out of range for {self.num_symbols} symbols")

    # ---- episode mechanics ----

    def reset(self):
        self.hidden_state = self.rng.uniform(-self.hidden_range, self.hidden_range)
        self.cue_values = []
        for i in range(self.num_symbols):
            noise_std = self.validity_to_noise_std(self.cue_validities[i])
            if self._decorrelated[i]:
                center = 0.0
            elif self._reversed[i]:
                center = -self.hidden_state
            else:
                center = self.hidden_state
            self.cue_values.append(self.rng.gauss(center, noise_std))
        self.done = False
        self.last_action = None
        return self.observation_vector()

    def observation_vector(self):
        return list(self.cue_values)

    @property
    def feature_dim(self):
        return self.num_symbols

    def step(self, action):
        if self.done:
            raise RuntimeError("step called after episode termination")
        action = max(-1.0, min(1.0, float(action)))
        self.last_action = action
        reward = -self.reward_scale * (action - self.hidden_state) ** 2
        self.done = True
        return self.observation_vector(), reward, self.done, {
            "hidden_state": self.hidden_state,
            "action": action,
        }
