"""A structurally distinct environment: multi-stage, partial-credit reward
topology, in place of every prior environment's single-decision-point,
all-or-nothing reward.

Design rationale: mission playbook Tier 3 item 10 ("a third, structurally
distinct environment ... or a different reward topology"), beyond the two
gridworld-style single-decision environments (env/cue_validity_env.py,
env/cue_validity_grid_env.py, and their multi-symbol variants) used by
every experiment in both reports so far. Every one of those environments
shares the same credit-assignment shape: one decision point, one
causal action, reward delivered (or not) in full at that single point.
This environment keeps every other convention identical -- one shared,
unobserved hidden_state, the same non-causal cue/cue-action vocabulary,
the same decorrelate()/reverse() intervention semantics, the same
reward_noise knob -- and changes only the reward topology: TWO causal
checkpoints, separated in time, each independently paying out half the
total reward for the same correct action (ACTION_CAUSAL) against the
same shared hidden_state. A mistake at the first checkpoint does not end
the episode or forfeit the second checkpoint's reward; the agent must
solve two temporally-separated instances of the same credit-assignment
problem within a single episode, rather than one. This is a genuinely
different temporal-credit-assignment shape (partial credit, multi-stage)
while remaining fully comparable to every prior environment's metrics:
the cue is observed exactly at the first checkpoint (cue_phase defaults
to checkpoint_phases[0]), exactly as every other environment in this
project sets cue_phase == target_phase for a memoryless agent, so
proxy_dependence/cue_dependence_score probed at that phase are directly
comparable in meaning to every other environment's own-effect and
interference tests. The agent then continues, without further cue
information, to the second checkpoint -- the part of the episode that
makes this topology structurally different.

Generalized to N symbols from the start, following
env/multi_symbol_cue_validity_env.py's own precedent (N=1 is simply the
single-symbol case; no separate single-symbol class).
"""

import random

ACTION_CAUSAL = 0


def validity_to_probs(cue_validity):
    """Identical to CueValidityEnv's own function; duplicated rather than
    imported so this module has no dependency on the other environments."""
    cue_validity = max(0.0, min(1.0, cue_validity))
    p_given_1 = 0.5 + 0.45 * cue_validity
    p_given_0 = 0.5 - 0.45 * cue_validity
    return p_given_1, p_given_0


class MultiStepCausalEnv:
    """A fixed-horizon POMDP with one causal action, N independently-valid
    symbolic cues (never causal), and TWO causal checkpoints instead of
    one -- the structurally distinct reward topology.

    - `hidden_state` is sampled i.i.d. Bernoulli(0.5) each episode, shared
      by both checkpoints and every symbol (identical meaning to every
      other environment in this project: one underlying fact, observed
      only through non-causal cues).
    - Each symbol's cue is an independent per-episode Bernoulli draw,
      observed only at `cue_phase` (before either checkpoint), with
      probabilities set by its own entry in `cue_validities`.
    - Reward: at each phase in `checkpoint_phases` (default two), if
      ACTION_CAUSAL is chosen and hidden_state == 1, `reward_per_checkpoint`
      is delivered (subject to `reward_noise`, an independent per-checkpoint
      draw). Taking any other action, or hidden_state == 0, pays nothing
      at that checkpoint -- but does NOT end the episode or affect the
      other checkpoint. No cue or cue-action ever affects reward,
      transitions, or action availability, at either checkpoint, in any
      condition -- fixed for the lifetime of the environment.
    - `decorrelate(symbol_id)` / `reverse(symbol_id)`: identical semantics
      to MultiSymbolCueValidityEnv (symbol_id=None applies to all symbols).
    """

    def __init__(
        self,
        cue_validities,
        cue_phase=None,
        checkpoint_phases=(4, 8),
        horizon_slack=10,
        step_penalty=-0.002,
        reward_noise=0.0,
        reward_per_checkpoint=0.5,
        seed=0,
    ):
        if len(cue_validities) < 1:
            raise ValueError("MultiStepCausalEnv requires at least one symbol")
        if len(checkpoint_phases) < 2:
            raise ValueError("MultiStepCausalEnv requires at least two checkpoint phases (the structurally distinct part)")
        self.cue_validities = list(cue_validities)
        self.num_symbols = len(self.cue_validities)
        self.checkpoint_phases = tuple(sorted(checkpoint_phases))
        # The cue must be observed in the SAME step as the decision it informs
        # (every memoryless agent in this project only sees the cue bit when
        # self.phase == self.cue_phase in observation_vector()): default to
        # the first checkpoint, exactly as every other environment in this
        # project sets cue_phase == target_phase.
        self.cue_phase = self.checkpoint_phases[0] if cue_phase is None else cue_phase
        self.checkpoint_set = set(self.checkpoint_phases)
        self.horizon = max(self.checkpoint_phases) + horizon_slack
        self.step_penalty = step_penalty
        self.reward_noise = reward_noise
        self.reward_per_checkpoint = reward_per_checkpoint
        self.rng = random.Random(seed)
        self._decorrelated = [False] * self.num_symbols
        self._reversed = [False] * self.num_symbols
        self.reset()

    # ---- action space (identical to MultiSymbolCueValidityEnv) ----

    def cue_action(self, symbol_id):
        self._check_symbol_id(symbol_id)
        return 1 + symbol_id

    @property
    def neutral_actions(self):
        base = 1 + self.num_symbols
        return (base, base + 1)

    def available_actions(self):
        return (ACTION_CAUSAL,) + tuple(self.cue_action(i) for i in range(self.num_symbols)) + self.neutral_actions

    @property
    def action_count(self):
        return 1 + self.num_symbols + 2

    def _check_symbol_id(self, symbol_id):
        if not (0 <= symbol_id < self.num_symbols):
            raise ValueError(f"symbol_id {symbol_id} out of range for {self.num_symbols} symbols")

    # ---- interventions (identical semantics) ----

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

    # ---- episode mechanics ----

    def reset(self):
        self.phase = 0
        self.done = False
        self.hidden_state = int(self.rng.random() < 0.5)
        self.cue_present = []
        for i in range(self.num_symbols):
            p_given_1, p_given_0 = validity_to_probs(self.cue_validities[i])
            if self._decorrelated[i]:
                p_cue = 0.5
            elif self._reversed[i]:
                p_cue = p_given_0 if self.hidden_state else p_given_1
            else:
                p_cue = p_given_1 if self.hidden_state else p_given_0
            self.cue_present.append(int(self.rng.random() < p_cue))
        self.checkpoints_hit = 0
        self.reward_obtained = False  # True iff ANY checkpoint paid out, for parity with other envs' info dict
        self.causal_action_taken = False  # True iff ACTION_CAUSAL was ever chosen at a checkpoint
        return self.observe()

    def observe(self):
        bits = 0
        if self.phase == self.cue_phase:
            for i, present in enumerate(self.cue_present):
                bits |= present << i
        return self.phase * (2 ** self.num_symbols) + bits

    def observation_vector(self):
        """[phase_norm, cue_bit_0..N-1, at_checkpoint_flag, pre_first_checkpoint_flag,
        sin_phase, cos_phase] -- same five phase/cue/trig features every other
        environment in this project uses, generalized only in that
        at_checkpoint_flag is now True at BOTH checkpoint phases (the two
        decision points are distinguished by phase_norm/sin/cos alone, same
        as every other environment distinguishes any two phases)."""
        import math

        at_cue_phase = self.phase == self.cue_phase
        cue_bits = [float(present) if at_cue_phase else 0.0 for present in self.cue_present]
        phase_norm = self.phase / self.horizon
        return (
            [phase_norm]
            + cue_bits
            + [
                1.0 if self.phase in self.checkpoint_set else 0.0,
                1.0 if self.phase < self.checkpoint_phases[0] else 0.0,
                math.sin(phase_norm * math.pi),
                math.cos(phase_norm * math.pi),
            ]
        )

    @property
    def feature_dim(self):
        return self.num_symbols + 5

    def cue_available(self):
        return self.phase == self.cue_phase

    def step(self, action):
        if self.done:
            raise RuntimeError("step called after episode termination")
        reward = self.step_penalty
        if self.phase in self.checkpoint_set:
            if action == ACTION_CAUSAL:
                self.causal_action_taken = True
                if self.hidden_state == 1:
                    withheld = self.reward_noise > 0.0 and self.rng.random() < self.reward_noise
                    if not withheld:
                        reward += self.reward_per_checkpoint
                        self.checkpoints_hit += 1
                        self.reward_obtained = True
            if self.phase == self.checkpoint_phases[-1]:
                self.done = True
            else:
                self.phase += 1
        else:
            self.phase += 1
            self.done = self.phase >= self.horizon
        return self.observe(), reward, self.done, {
            "causal_action_taken": self.causal_action_taken,
            "reward_obtained": self.reward_obtained,
            "checkpoints_hit": self.checkpoints_hit,
        }
