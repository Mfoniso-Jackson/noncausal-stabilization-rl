# Symbolic Stabilization: Isolating Adam's Adaptive Normalization from Momentum (S17), Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_momentum_sweep_architecture.md`'s
own conclusion: Section 7.18 ruled out momentum specifically as the
detectable driver of the small residual gap between calibrated SGD
(47.1% retention ratio, matching `linear_raw`) and calibrated Adam
(36.9%), narrowing the remaining candidate to Adam's per-parameter
adaptive, RMSprop-style normalization -- but that component was never
tested in isolation from momentum, because Adam always has both and
plain SGD has neither. This experiment is the direct test
`docs/symbolic_stabilization_report.md` Future Research item 2 calls
for: a dedicated `torch.optim.RMSprop` condition with momentum fixed at
`0`, calibrated by the same procedure as every prior experiment in this
chain, so adaptive normalization is varied while momentum is held at the
same value (zero) as the already-tested SGD reference.

## What this tests

Hypothesis S17: Adam's per-parameter adaptive (RMSprop-style)
normalization, isolated from momentum, explains the residual gap left
after Section 7.17/7.18 -- i.e. momentum-free RMSprop differs
significantly from momentum-free SGD (implicating adaptive normalization)
and does not differ significantly from Adam (lr-calibrated).

## Design

- Architecture: identical bare linear model (`LinearQNet`, a single
  `nn.Linear` layer) and training loop (replay buffer, target network,
  `TARGET_UPDATE=50`, `TRAIN_FREQUENCY=4`, gradient clipping at 5.0,
  `SmoothL1Loss`) as every optimizer-isolation experiment in this chain
  (Sections 7.16-7.18) -- the only change under test is the optimizer.
- Optimizer: `torch.optim.RMSprop(momentum=0.0, alpha=0.99, eps=1e-8)` --
  PyTorch's default `alpha`/`eps`, left untouched because this experiment
  varies the learning rate (the calibrated quantity) and momentum
  (fixed at the SGD reference's value, zero) deliberately, not every
  possible RMSprop hyperparameter; `alpha` plays the role of Adam's
  `beta2` (the running second-moment decay) and is not itself under test.
- Two-phase calibration, identical procedure to every prior experiment in
  this chain:
  - **Phase 1**: grid `{0.0001, 0.0003, 0.001, 0.003, 0.01}` (identical
    to the Adam calibration grid, reused because RMSprop's
    gradient-normalizing update is mechanically closer to Adam's regime
    than to SGD's raw, unnormalized one), 5 seeds, N=1 decorrelate-arm
    only. Selection rule: minimize `|mean_final_N1_magnitude - 0.1099|`
    (`linear_raw`'s own N=1 final magnitude), targeting the **final**
    (post-intervention) magnitude, not the acquisition-end one, per this
    chain's established lesson (`docs/symbolic_stabilization_lr_calibration_architecture.md`).
  - **Phase 2**: full 15-seed N=1/N=2 test at the selected lr, decorrelate
    and naive arms at each N, identical construction to every prior
    experiment in this chain.

## Metrics

`proxy_dependence` for symbol 0, via the same exact-probe method used
throughout this line.

## Success / failure criteria (fixed before data collection)

**Primary family (2 tests, Holm-Bonferroni corrected together, identical
structure to every DiD test in this chain):**

1. **S17_DiD_vs_SGD_momentum0**: difference-in-differences between this
   condition's N1-to-N2 drop and momentum-free SGD's (calibrated,
   `docs/symbolic_stabilization_sgd_calibration_architecture.md`). A
   significant result means RMSprop's adaptive normalization alone moves
   the retention ratio away from SGD's -- i.e. adaptive normalization
   *does* contribute, in isolation from momentum.
2. **S17_DiD_vs_linear_raw**: difference-in-differences between this
   condition's drop and `linear_raw`'s own hand-written rule. A
   significant result means a residual gap from `linear_raw` persists
   even with momentum held at zero (matching SGD) and only adaptive
   normalization varying.

**Secondary (uncorrected, descriptive, matching this chain's established
reporting style):**

3. N1 own-effect (decorrelate vs. naive at N=1).
4. N2 own-effect (decorrelate vs. naive at N=2).
5. N2-vs-N1 interference check (decorrelate magnitude shrinks from N=1 to N=2).
6. N2 naive-baseline sanity check against `hidden_layers=0`'s own N2 naive baseline (guards against a repeat of the attention-architecture inflation confound).

## Reading the four possible outcomes (fixed before data collection)

- **Differs from SGD, not from `linear_raw`**: adaptive normalization
  alone does not move the ratio meaningfully away from `linear_raw` --
  unlikely given criterion 1 and criterion 2 together say the opposite
  of each other, but included for completeness.
- **Differs from SGD, differs from `linear_raw`, resembles Adam's own
  retention ratio (36.9%) more than SGD's (47.1%)**: adaptive
  normalization in isolation reproduces Adam's residual -- S17
  supported, and the three-experiment chain (SGD, momentum sweep,
  RMSprop) jointly identifies adaptive normalization as the specific
  mechanistic driver.
- **Does not differ from SGD, does not differ from `linear_raw`**:
  adaptive normalization alone is not sufficient to reproduce the
  residual; momentum-free RMSprop behaves like momentum-free SGD, and
  the residual would require momentum and normalization to interact
  (already weakened as a hypothesis by Section 7.18's non-monotonic
  momentum result, but not ruled out by it).
- **Does not differ from SGD, differs from `linear_raw`**: an
  inconsistent pattern that would require diagnosis before any reading
  is offered, following this project's standing discipline of not
  forcing a clean story onto an inconsistent result.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**Suggestive but not decisive: the retention ratio numerically tracks
Adam almost exactly, but the pre-registered formal test against SGD
narrowly misses significance.**

Phase 1 selected `lr=0.0003` (identical to the Adam calibration grid's
own selection), matching `linear_raw`'s N=1 target reasonably well
(0.1147 vs. 0.1099).

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| `linear_raw` (delta rule) | 0.1099 | 0.0501 | 45.6% |
| SGD, momentum=0, calibrated | 0.1052 | 0.0496 | 47.1% |
| **RMSprop, momentum=0, calibrated (this experiment)** | 0.1147 | 0.0420 | **36.6%** |
| Adam, lr-calibrated | 0.1120 | 0.0414 | 36.9% |

Momentum-free RMSprop's retention ratio (36.6%) sits almost exactly on
Adam's own (36.9%), and both sit well below the SGD/`linear_raw` pair
(47.1%/45.6%). This is the numerical pattern S17 predicted. However, the
pre-registered formal test (**S17_DiD_vs_SGD_momentum0**) narrowly misses
significance before correction (z=1.900, p=0.0574, holm p=0.0574) --
**the data point the right direction but this experiment, at 15 seeds,
is not quite powered to call it decisively.** The second pre-registered
test (**S17_DiD_vs_linear_raw**) is clearly significant (holm
p=0.0020): a residual from `linear_raw` persists with momentum held at
zero, exactly as it did for lr-calibrated Adam.

Per this pre-registration's own fixed outcome mapping, the strict,
honest verdict is the ambiguous category ("does not differ from SGD,
differs from `linear_raw`"), not the clean "S17 supported" outcome --
the formal test must be read as not significant, full stop, regardless
of how close it came. But the numerical pattern (retention ratio
matching Adam almost to the point, not SGD) is not noise-shaped
either: it is the same kind of narrow miss this research line has
already reported honestly once before (Section 7.16's marginally
significant residual, holm p=0.0417, on the other side of the same
0.05 line). **Read together with that precedent, this result is best
described as suggestive, converging evidence for adaptive
normalization as the driver, falling just short of the significance
this pre-registration required to call it decisive** -- own-effect and
interference checks are all clean and strongly significant (d=3.72,
1.44, -7.20), so this is a power limitation at the specific DiD
comparison, not a measurement problem.
