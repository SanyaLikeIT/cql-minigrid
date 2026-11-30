# Ten-seed measured results

Training seeds 0–9 are the independent experimental units. All intervals
are unadjusted 95% Student t intervals across models, conditional on the
fixed data and environment sets; they are not episode-level intervals.

| Dataset | Method | Historical 3-seed success % | Ten-seed mean % | Sample SD % | 95% t CI % |
|---|---|---:|---:|---:|---|
| strong | DQN | 0.00 | 0.00 | 0.00 | [0.00, 0.00] |
| strong | CQL | 61.67 | 63.80 | 5.67 | [59.74, 67.86] |
| strong | BC | 58.33 | 63.40 | 6.29 | [58.90, 67.90] |
| mixed | DQN | 15.67 | 5.30 | 14.35 | [-4.97, 15.57] |
| mixed | CQL | 60.67 | 62.30 | 6.62 | [57.57, 67.03] |
| mixed | BC | 55.00 | 58.90 | 5.30 | [55.11, 62.69] |

## Paired effects

| Dataset | Contrast | Mean success difference (pp) | Sample SD (pp) | 95% t CI (pp) |
|---|---|---:|---:|---|
| strong | cql - dqn | +63.80 | 5.67 | [+59.74, +67.86] |
| strong | cql - bc | +0.40 | 5.17 | [-3.30, +4.10] |
| mixed | cql - dqn | +57.00 | 18.32 | [+43.89, +70.11] |
| mixed | cql - bc | +3.40 | 5.46 | [-0.51, +7.31] |

strong cql - dqn: the interval is above zero.
strong cql - bc: the interval includes zero.
mixed cql - dqn: the interval is above zero.
mixed cql - bc: the interval includes zero.

These exploratory comparisons do not establish universal superiority.

## Alpha and data-composition sensitivity

On transition-balanced data, DQN (alpha=0) has 58.90% mean success, versus 14.20% for CQL alpha=1. This condition favors DQN, despite its larger training-seed variability.
All alpha values were declared before the study. These test results do not select a new baseline alpha.

| Configuration | Mean success % | Sample SD % | 95% t CI % | Median % | Min–max % |
|---|---:|---:|---|---:|---|
| strong / cql / 0.0 | 0.00 | 0.00 | [0.00, 0.00] | 0.00 | 0.0–0.0 |
| strong / cql / 0.1 | 67.80 | 8.16 | [61.96, 73.64] | 66.00 | 53.0–79.0 |
| strong / cql / 1.0 | 63.80 | 5.67 | [59.74, 67.86] | 63.00 | 57.0–77.0 |
| strong / cql / 5.0 | 61.70 | 4.24 | [58.66, 64.74] | 62.00 | 55.0–68.0 |
| mixed_episode / cql / 0.0 | 5.30 | 14.35 | [-4.97, 15.57] | 0.50 | 0.0–46.0 |
| mixed_episode / cql / 0.1 | 51.10 | 17.82 | [38.35, 63.85] | 59.00 | 8.0–66.0 |
| mixed_episode / cql / 1.0 | 62.30 | 6.62 | [57.57, 67.03] | 62.00 | 53.0–75.0 |
| mixed_episode / cql / 5.0 | 59.20 | 8.00 | [53.48, 64.92] | 61.50 | 41.0–70.0 |
| mixed_balanced / cql / 0.0 | 58.90 | 39.04 | [30.97, 86.83] | 74.00 | 2.0–99.0 |
| mixed_balanced / cql / 0.1 | 47.30 | 18.24 | [34.25, 60.35] | 52.00 | 19.0–69.0 |
| mixed_balanced / cql / 1.0 | 14.20 | 8.72 | [7.97, 20.43] | 16.50 | 0.0–24.0 |
| mixed_balanced / cql / 5.0 | 1.70 | 2.54 | [-0.12, 3.52] | 0.00 | 0.0–7.0 |
| mixed_balanced / bc / None | 0.60 | 1.26 | [-0.30, 1.50] | 0.00 | 0.0–3.0 |

## Fresh navigation test

| Policy | Success mean ± sample SD % | 95% t CI % | Collision % | Timeout % | Stall % | Successful actions |
|---|---:|---|---:|---:|---:|---:|
| baseline | 47.20 ± 6.88 | [42.28, 52.12] | 23.95 | 28.85 | 79.05 | 65.38 |
| geometry-penalty-0 | 100.00 ± 0.00 | [100.00, 100.00] | 0.00 | 0.00 | 0.30 | 17.48 |

All ten original and ten improved models use common fresh seeds 40000–40199.
Historical navigation test results on 30000–30199 are preserved separately.
The validation-locked configuration is `geometry-penalty-0`.

## Execution

Unique checkpoints used: 242; reused: 81; newly trained: 161.
Baseline: 6000 episodes; alpha study: 13000 logical episodes; navigation validation: 5760; fresh navigation test: 4000.
Measured runner time including resume verification: 3187.21 seconds.
Alpha 0/1 conditions reuse equivalent baseline models for new seeds; logical
episode counts include their appearances in both comparisons. Historical
three-seed checkpoints and all four frozen NPZ files retain their hashes.

Full distributions, conditional valid-model counts, paired effects, CSVs
and per-model plots are in `reports/reliability/`. The alpha study contains
120 CQL conditions and ten balanced-data BC runs, without test-driven tuning.

![Baseline](../reports/reliability/baseline/metrics.png)
![Alpha](../reports/reliability/ablation/alpha_metrics.png)
![Navigation](../reports/reliability/navigation/metrics.png)
