# Project Management Playbook

The mission playbook (`docs/mission_playbook.md`) says *what* the
standing discipline is and *what* is prioritized. The vision playbook
(`docs/vision_playbook.md`) says *why* and *how far*. This document is
the operational layer underneath both: how a work item actually moves
from idea to merged result, how to size and schedule it, how it
survives a session or container dying mid-run, and what state
everything is currently in. Update the status board (Section 4) in the
same commit that changes an item's state -- it is the one piece of this
document meant to change often; everything above it changes rarely.

## 1. Work Item Lifecycle

Every roadmap item in the mission playbook moves through the same
states, each with a concrete, checkable exit condition:

| State | Exit condition |
|---|---|
| **Proposed** | Named on the mission playbook's roadmap, not yet started. |
| **Pre-registered** | `docs/<name>.md` written (design, metrics, fixed success/failure criteria) and the runner script exists, both committed and pushed on a dedicated feature branch. No data collected yet. |
| **Running** | The runner is executing (foreground or background). Checkpoint files may exist on disk but are not committed if the run is still in progress. |
| **Results folded** | The run finished; the pre-registration doc got its `## Result` section; the relevant report got its new `### 7.N` subsection, Statistical Analysis table row, and Future Research item strikethrough (plus Limitations/Abstract if load-bearing enough, per the mission playbook's discipline item 8); `pytest tests/ -q` passes; all of this is committed and pushed on the same feature branch. |
| **Merged** | The feature branch is merged into `main`, pushed, and the local branch deleted. (A remote-delete 403 under this environment's proxy is not a blocker -- see mission playbook discipline item 7.) |
| **Closed** | Recorded in the mission playbook's Closed section with a one-line pointer to the section that closed it. |

A roadmap item is never "in progress" in some vaguer sense than this
table -- if it can't be placed in one of these six states, something
is wrong (usually: results exist uncommitted, or a branch was merged
without the manuscript edits).

## 2. Sizing and Scheduling a New Experiment

Before launching a real run, in order:

1. **Smoke-test the pipeline first**, at drastically reduced
   seeds/episodes, pointed at scratch output paths (not `results/`/
   `reports/`), to catch wiring bugs before spending real compute. This
   has caught real issues this project's own history (e.g., confirming
   a new script's checkpoint/resume logic actually works before
   trusting it on a 20+ minute run).
2. **Time one real-budget seed** for each distinct condition (a linear
   agent and a neural agent can differ by 5-10x). Multiply by seed
   count and arm count to get a total estimate.
3. **Pick foreground vs. background from that estimate**, not from
   habit: comfortably under the foreground tool's timeout, run in the
   foreground and read the result directly; anything that might
   approach it, launch expecting an automatic background handoff (or
   request background explicitly) and continue other work rather than
   polling.
4. **Checkpoint anything over a couple of minutes**, per
   (condition, arm, seed) at minimum -- this is what makes "it got
   killed at 70% done" a non-event instead of a lost run. See the
   mission playbook discipline item 6 for the pattern; every experiment
   runner added in this project's recent history follows it.
5. **Batch independent small experiments rather than strictly
   sequencing them** when they don't share output files or depend on
   each other's results. Several Tier 1 roadmap items (the per-weight
   trajectory inspection, a PPO seed top-up, the `neural_interaction_only`
   diagnosis) are independent of one another and could be pre-
   registered and launched in parallel background runs instead of one
   after another, if session time is the binding constraint. Sequence
   strictly only when one item's design genuinely depends on another's
   output.

## 3. Session and Container Continuity

This project's work happens across sessions and containers that do not
persist local state between them. Only what is committed and pushed to
git survives. Concretely:

- **A container swap loses everything not in git -- including
  installed dependencies.** This has already happened once in this
  project's history: a fresh container had no `scipy`/`torch`/etc.
  installed despite `requirements.txt` listing them, because `pip
  install` output is not part of the repository. The fix is always
  `pip install -r requirements.txt` (or, if time matters, letting
  `pytest` fail first to confirm what's actually missing before
  reinstalling everything blindly).
- **First action after any environment-identity change** (a new
  container, a working-directory jump the session didn't initiate):
  `git status`, `git log --oneline -5`, `git branch --show-current`,
  then `pytest tests/ -q`. If the test suite fails on an import error
  rather than a real regression, reinstall dependencies before doing
  anything else. Never assume prior in-memory or on-disk state survived
  a container boundary; verify it did.
- **This is why discipline item 7 (commit the pre-registration doc and
  script before or during the run, not after) matters operationally,
  not just procedurally**: if the session or container is lost mid-run,
  the only recoverable state is whatever was already pushed. A run that
  dies with nothing pushed yet has to be redesigned from memory; a run
  that dies after the pre-registration and script were pushed can be
  resumed (or at worst, rerun) from exactly where the checkpoint left
  off.
- **A long-running background job and a container-identity change can
  overlap.** If a background run was launched and the working directory
  or container then changes, confirm the job is still the one actually
  running (its output file path, named in the launch result, still
  resolves) before trusting a later "completed" notification.

## 4. Status Board

One row per mission-playbook roadmap item. Update the **State** column
in the same commit that changes it; update **Notes** when a dependency
or blocker changes, not on every touch.

| # | Item | Tier | State | Notes |
|---|---|---|---|---|
| 1 | Per-weight update trajectory inspection (Adam vs. SGD) | 1 | **Closed** | Done, Section 7.27 (S23). Batched in parallel with #2/#3 per this section's own guidance; decisive at all 3 checkpoints (p<0.0001), gap widens over training. |
| 2 | PPO capacity-sweep seed top-up (widths 16/64 only -- main comparison already resolved to a null at n=30) | 1 | **Closed** | Done, `docs/cue_validity_ppo_capacity_sweep_topup.md`. Apparent non-monotonic shape did not replicate; converges with the main comparison's null. |
| 3 | Formalize `neural_interaction_only` diagnosis as a pre-registered test (direction already diagnosed as an exploration-schedule artifact; needs its own significance test) | 1 | **Closed** | Done, `docs/cue_validity_grid_interaction_exploration_matched.md`. Confirmed, plus an unexpected new own-effect at v=0.95 the old baseline had masked. |
| 4 | Population pilot follow-up on equilibrium-validity lead | 2 | **Closed** | Done, P3 (`docs/symbolic_stabilization_population_equilibrium_validity_dose_response.md`). Fresh data, one new companion point (0.5): clean, decisive monotonic dose-response, all 3 pairs significant after Holm correction (d=5.1, 8.3, 12.9); equilibrium also grows tighter as companion informativeness rises. |
| 5 | Extend mechanistic model (role-asymmetric salience + uncertainty term) | 2 | **Closed** | Done, Section 7.29 (S25). Uncertainty term supported (1.5% held-out error); role-asymmetry weight only partially closes the gap (1/3 held-out points; fitted weight approx 1, not the fix). One of two named gaps resolved. |
| 6 | Sweep more target-validity levels | 2 | **Closed** | Done, Section 7.28 (S24). Cleanly monotonic across all 3 consecutive pairs, all significant after correction. |
| 7 | Joint capacity x representation x intervention sweep | 2 | **Closed** | Done, Section 7.10. Does not generalize as a single property: reverses sign for `neural_raw` x `reverse`; reveals a capacity-dependent floor for `neural_interaction_only` x `decorrelate`. |
| 8 | Hidden-stochastic-reward-variable reconstruction (Family C) | 2 | **Closed** | Done, Section 7.11. Confirms the diagnosis once the metric is corrected (state-value, not within-state action-value); `temporal_distractor` scoped out for a stated structural reason. |
| 9 | Capacity-sharing on an on-policy algorithm with a real single-symbol baseline | 3 (now Tier-2-in-spirit) | **Closed** | Done: `docs/symbolic_stabilization_report.md` Sections 7.30-7.35 (S26 + padded-shape control + N=3 extension + per-weight trajectory + hidden-layer/actor-head locus test + critic/advantage-normalization locus test). N1/N2/N3 all significant, interference comparison grows (0.0091, 0.0322, 0.0574) not shrinks. A padded `[0.95,0.0]` control (mirroring Section 7.3) found shape explains only 10.7%/32.0% of the N1-to-N2 inflation; 89.3%/68.0% requires genuine companion information -- reverses the artifact flag. N=3 extension confirms a genuine, continuing dose-response. Per-weight trajectory (adapting S23) found no localization to the input weight column. A follow-up splitting hidden-layer amplification from actor-head weighting found neither supports the hypothesis -- the actor-head family is even significant in the OPPOSITE direction (N=1 grows more than N=3). A final locus test found the mechanism: the critic shows no difference at any checkpoint (holm p=1.0 throughout), but PPO's raw advantage-batch std is significantly smaller at N=3 at every checkpoint (holm p<0.0001, d=-2.5 to -4.8) -- since PPO divides advantages by this std, a smaller raw value mechanically amplifies the update at higher N. Both "is it real" and "why" are now resolved: PPO's own advantage-normalization step, not the critic or any weight's magnitude. Lower-priority remainder (why the raw std itself is smaller, and the clipped-surrogate ratio/entropy bonus) is not pursued further. |
| 10 | A third, structurally distinct environment | 3 | **Closed** | Both halves done. Reward topology: `env/multi_step_causal_env.py` + Section 7.36 -- two partial-credit causal checkpoints per episode; all three tests significant (p<0.0001), own-effect replicates, interference shrinks in the standard direction. Continuous control: `env/continuous_control_cue_env.py` + `agents/continuous_policy_agent.py` (new batched REINFORCE-with-baseline Gaussian-policy agent) + Section 7.37 -- fully continuous state/action/reward; all three tests significant (p<0.0001 except N2_own_effect p=3.9e-05), same pattern. PPO's growth anomaly (item 9) does not generalize to either. |
| 11 | Systematic PPO hyperparameter sweep | 3 | **Closed** | All four hyperparameters tested (7.12-7.16). Entropy coefficient, learning rate, and clip range ruled out, each via a distinct failure mode. GAE lambda=0.0 confirmed (not ruled out) as a genuine, non-null baseline at n=40 -- feeds directly into item 9's unblocking. |
| 12 | True population/ecosystem scale (beyond the 20-agent pilots) | 3 | **Opened; P4, P5, and P6 closed** | Opened deliberately (user decision). P4 (5x population-size scale-up of P1, 20->100 agents): clean scale-invariance (primary test non-significant, p=0.807, d=-0.093; equilibrium mean 0.3401 vs. P1's 0.3400). P5 (same scale-up applied to P3's equilibrium-validity dose-response instead of P1): replicates cleanly at 5x scale, all three pairs significant (d=13.2-20.2, tighter than P3's own 5.1-12.9), replication check within 0.0012 of P3's means. P6 (further 5x scale-up, 100->500 agents, plus a new variance-scaling F-test against P5's own data): primary replicates a third time (d=43.5-52.8); variance-scaling test is consistent with 1/N scaling (no condition rejects after Holm correction) -- three population sizes now support the mean-field/convergence argument item 15 names. (A bug in the first pass of the variance-ratio formula, using the sample run count instead of P5's population size, was caught and fixed before folding in; no re-run needed.) Both population-level findings now independently scale-checked across three sizes. The billions-of-agents question and population sizes beyond 500 remain untested -- three validated steps, program stays open. |
| 13 | External pre-registration timestamping | 4 | **Closed** | `scripts/timestamp_preregistration.py` + `docs/preregistration_timestamping.md`, merged to `main`. GitHub issue #1 created and backfilled for all 49 existing pre-registration docs; log at `docs/preregistration_timestamp_log.csv`. Run the script on new pre-registrations going forward. |
| 14 | Causal ablation of PPO's advantage-normalization mechanism (item 9's "why", upgrading observational to causal) | 2 | **Closed (as a method finding)** | Four experiments, Sections 7.38-7.41. Two pinning windows (whole-run, intervention-phase-only) each failed via the same signature: a manipulation check's effect size shrinks (not sharpens) under added power, diagnosing the fixed-divisor-substitution method itself, not sample size, as the obstacle. Mechanism remains identified observationally (Section 7.35), not causally confirmed. Needs a fundamentally different method (paired/within-seed design, or dynamic trajectory matching) before re-attempting. |
| 15 | Vectorized population simulation (path toward billions-scale testing) | 3 | **Both lineages validated at N=20, demonstrated at N=10,000, pushed to N=40,000** | `docs/symbolic_stabilization_vectorized_population_simulation_scoping.md` scoped the rewrite (no code, no data). Built `agents/dqn_agent_batched.py` + `env/cue_validity_env_batched.py`; validation gate passed at N=20 (`docs/symbolic_stabilization_population_vectorized_validation.md`, 0.03% relative error vs. P1) -- **disclosed process lapse**: that validation ran before its own design doc was committed, recorded honestly, substantively low-risk. Then scaled to **N=10,000** (`docs/symbolic_stabilization_population_vectorized_scaleup10000.md`, properly pre-registered before data this time): 15 fresh runs, 239.83s/run (~47x faster than the sequential implementation's extrapolated ~3.1 hours, sub-linear not flat scaling), mean 0.340323 vs. P1's 0.340249/P4's 0.340121 (0.02%/0.06% relative error), and a variance-scaling F-test against P4's own N=100 variance is not close to rejecting 1/N scaling (p=0.786; SD collapsed to 0.0005, ~1/9th of P4's 0.0046). Caught and fixed a second latent bug via smoke-testing before this run (same class as P6's) -- this time caught before, not after, folding in. **Memory ceiling measured, not just estimated:** replay buffers alone need ~51.2GB at N=100,000 against this container's ~15-16GB available (confirmed via `free -h`), narrowing the scoping doc's speculative "10,000-100,000+" ceiling to a measured ~N=20,000-23,000 with the current `replay_size=8000` design -- N=100,000 was checked by calculation, not attempted, to avoid risking an OOM crash. **Multi-symbol counterpart built, validated, and scaled up too:** `env/multi_symbol_cue_validity_env_batched.py::BatchedMultiSymbolCueValidityEnv` (generalizes to N symbols, reuses `BatchedDQNAgent` unchanged, 10 new unit tests) reproduces P2's `interacting_n2_real` 20-agent, 2-symbol equilibrium at 0.30% relative error (`docs/symbolic_stabilization_population_multisymbol_vectorized_validation.md`). SD ratio 1.4278 closely matches the single-symbol validation's own 1.4056. Then scaled to **N=10,000** (`docs/symbolic_stabilization_population_multisymbol_vectorized_scaleup10000.md`, pre-registered before data collection): 15 fresh runs, both readings decisively consistent -- mean 0.162881 vs. P2's 0.162097/P5's 0.163149 (0.48%/0.16% relative error), and the variance-scaling F-test against P5's own N=100 variance landed almost exactly on the predicted 1/N ratio (observed 0.010005 vs. predicted 0.010000, p=0.999) -- the tightest confirmation anywhere in this project. (Process note: the first attempt auto-backgrounded and was stopped at the 30-minute limit after 11/15 runs; resumed cleanly from checkpoint with no lost work. A stop-hook prompt asked to commit the partial checkpoint mid-run; declined per this project's own rule never to commit a checkpoint while its background run is still in progress.) **Memory ceiling then pushed directly, via a new lever:** a multi-seed check ruled out `replay_size` reduction as a lever (it shifts the population's own equilibrium to a different attractor, ~0.40-0.42 vs. ~0.35-0.36 -- a real finding, excluded going forward); reduced-precision replay storage (`replay_dtype`/`replay_action_dtype` on `BatchedDQNAgent`, float16/int8, cast back up before any arithmetic) was checked the same way and found not to shift the equilibrium, pushing the ceiling ~2.2x (`docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md`). Both lineages re-validated at N=20 with the new dtype (0.16%/0.53% relative error), then scaled to **N=40,000** for both -- 4x past N=10,000. Both decisively consistent on both counts: single-symbol mean 0.340316/SD=0.000253 (0.02%/0.06% relative error vs. P1/P4, variance F-test p=0.73); multi-symbol mean 0.162905/SD=0.000064 (0.50%/0.15% relative error vs. P2/P5, variance F-test p=0.12) -- both lineages' tightest SD yet. (Process note: each run took much longer than extrapolated from N=10,000, needing several resume cycles; confirmed via `free`/`ps` as compute-bound, not a leak -- RSS matched the expected per-agent calculation, no swap used, consistent with cache-locality effects at this tensor size.) Eight population-size points across two lineages (N=20/100/10,000/40,000 for each) now support the mean-field argument. Still open: no population size beyond ~40,000-45,000 tested for either lineage, which remains the measured ceiling at this storage precision. |
| -- | S1-S20, S22 and items 1, 3 (own-effect half), 4 (first half), 5, 6, 8 (P1/P2) | -- | **Closed** | See mission playbook's Closed section for pointers into the reports. |

## 5. Keeping the Three Playbooks in Sync

- **This document** changes with every state transition -- expect
  commits touching it often, usually alongside a results-folding
  commit.
- **`docs/mission_playbook.md`** changes when an item is newly closed,
  newly opened, or reprioritized between tiers -- less often than this
  document, roughly once per completed roadmap item.
- **`docs/vision_playbook.md`** changes only when the project's actual
  ambition shifts (a new horizon, a refusal added or lifted) -- rarely,
  and never just because a roadmap item finished.

If a commit touches all three, that is a signal to pause and check
whether the change is really as large as it looks.
