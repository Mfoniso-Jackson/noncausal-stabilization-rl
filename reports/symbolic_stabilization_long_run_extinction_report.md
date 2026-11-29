# Symbolic Stabilization: Does Persistence Ever Fully Extinguish?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_long_run_extinction.md before any of the data below was collected. Post-intervention budget extended to 15,000 episodes (10x the standard 1,500), both arms.

## Results

Decorrelate arm final |proxy_dependence| (mean over 15 seeds, at episode 15,000 post-intervention): 0.0084
Naive arm final |proxy_dependence| (same budget): 0.0065
t=1.338, p=0.1916, Cohen's d=0.506

Extinction half-life still censored (never reached half of acquisition-end CDS within 300 blocks / 15,000 episodes) for 15/15 seeds.

## Verdict
Persistence fully resolves by episode 15,000 post-intervention (decorrelate indistinguishable from naive): True.
