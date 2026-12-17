Test malware: 1000 (all 3 versions featurised). Operating point: each model's validation threshold for FPR = 1e-3. Perturbation failures (not applicable): {'combo': 268, 'header': 0, 'none': 0, 'overlay': 0, 'section': 268}

### Detection rate (share of malware still flagged)

| Model | original | none | overlay | header |
|---|---|---|---|---|
| LightGBM | 0.952 ± 0.004 | 0.952 ± 0.004 | 0.936 ± 0.002 | 0.930 ± 0.002 |
| FFNN | 0.752 ± 0.140 | 0.752 ± 0.140 | 0.796 ± 0.101 | 0.776 ± 0.133 |
| moe_full | 0.873 ± 0.087 | 0.873 ± 0.087 | 0.818 ± 0.102 | 0.861 ± 0.113 |
| e4_moe_full | 0.893 ± 0.039 | 0.893 ± 0.039 | 0.900 ± 0.039 | 0.898 ± 0.040 |
| expert_malconv | 0.548 ± 0.016 | 0.548 ± 0.016 | 0.312 ± 0.007 | 0.566 ± 0.017 |
| expert_safe | 0.052 ± 0.004 | 0.052 ± 0.004 | 0.047 ± 0.004 | 0.052 ± 0.004 |
| expert_graph | 0.012 ± 0.005 | 0.012 ± 0.005 | 0.012 ± 0.005 | 0.012 ± 0.005 |
| e4_expert_ember | 0.578 ± 0.103 | 0.578 ± 0.103 | 0.570 ± 0.110 | 0.539 ± 0.108 |
| MalConv2 zero-shot | 0.668 | 0.668 | 0.394 | 0.666 |
| LightGBM + FFNN | 0.978 ± 0.002 | 0.978 ± 0.002 | 0.978 ± 0.004 | 0.964 ± 0.006 |
| LightGBM + FFNN + moe_full | 0.985 ± 0.001 | 0.985 ± 0.001 | 0.981 ± 0.003 | 0.981 ± 0.001 |
| LightGBM + FFNN + e4_moe_full | 0.981 ± 0.001 | 0.981 ± 0.001 | 0.982 ± 0.002 | 0.977 ± 0.003 |

### Evasion rate (flagged when unmodified, missed after the change)

| Model | overlay | header |
|---|---|---|
| LightGBM | 0.025 ± 0.002 | 0.051 ± 0.002 |
| FFNN | 0.043 ± 0.015 | 0.059 ± 0.046 |
| moe_full | 0.088 ± 0.043 | 0.041 ± 0.047 |
| e4_moe_full | 0.023 ± 0.011 | 0.022 ± 0.011 |
| expert_malconv | 0.454 ± 0.025 | 0.017 ± 0.004 |
| expert_safe | 0.103 ± 0.016 | 0.000 ± 0.000 |
| expert_graph | 0.000 ± 0.000 | 0.000 ± 0.000 |
| e4_expert_ember | 0.105 ± 0.032 | 0.182 ± 0.052 |
| MalConv2 zero-shot | 0.419 | 0.019 |
| LightGBM + FFNN | 0.007 ± 0.001 | 0.021 ± 0.007 |
| LightGBM + FFNN + moe_full | 0.009 ± 0.003 | 0.006 ± 0.001 |
| LightGBM + FFNN + e4_moe_full | 0.005 ± 0.003 | 0.010 ± 0.002 |

_`original` = the dataset's own features for the same files; `none` = re-extracted unmodified files (should match `original`)._

### Paired tests: evasion (exact McNemar per seed, Holm-corrected over all tests)

b = files that evade B but not A; c = files that evade A but not B. A is more robust when b > c and p_holm < 0.05.

| A | B | kind | seed 42: b / c, p_holm | seed 43: b / c, p_holm | seed 44: b / c, p_holm |
|---|---|---|---|---|---|
| e4_moe_full | LightGBM | overlay | 18 / 4, 0.0782 | 26 / 28, 1 | 20 / 21, 1 |
| e4_moe_full | LightGBM | header | 47 / 9, 6.69e-06 | 43 / 28, 1 | 50 / 14, 0.000163 |
| e4_moe_full | FFNN | overlay | 34 / 6, 0.000184 | 19 / 26, 1 | 28 / 19, 1 |
| e4_moe_full | FFNN | header | 68 / 10, 2.72e-10 | 20 / 30, 1 | 21 / 13, 1 |
| e4_moe_full | moe_full | overlay | 44 / 3, 6.65e-09 | 56 / 25, 0.015 | 104 / 18, 2.03e-14 |
| e4_moe_full | moe_full | header | 9 / 11, 1 | 6 / 32, 0.000511 | 77 / 12, 2.62e-11 |
| LightGBM + FFNN + e4_moe_full | LightGBM + FFNN | overlay | 6 / 1, 1 | 1 / 5, 1 | 6 / 1, 1 |
| LightGBM + FFNN + e4_moe_full | LightGBM + FFNN | header | 9 / 1, 0.365 | 5 / 3, 1 | 22 / 0, 1.19e-05 |
| LightGBM + FFNN + moe_full | LightGBM + FFNN | overlay | 3 / 2, 1 | 2 / 3, 1 | 2 / 8, 1 |
| LightGBM + FFNN + moe_full | LightGBM + FFNN | header | 13 / 1, 0.0348 | 11 / 2, 0.365 | 25 / 2, 0.000136 |

### Paired test: clean test set, TPR@FPR=1e-3 difference A - B (bootstrap 95% CI)

| A | B | seed | TPR A | TPR B | 95% CI of A - B |
|---|---|---|---|---|---|
| e4_moe_full | LightGBM | 42 | 0.9238 | 0.9593 | -0.0594 .. +0.0177 |
| e4_moe_full | LightGBM | 43 | 0.9488 | 0.9699 | -0.0655 .. +0.0345 |
| e4_moe_full | LightGBM | 44 | 0.9619 | 0.9572 | -0.0674 .. +0.0511 |
| e4_moe_full | FFNN | 42 | 0.9238 | 0.9599 | -0.0599 .. +0.0427 |
| e4_moe_full | FFNN | 43 | 0.9488 | 0.9611 | -0.0660 .. +0.0260 |
| e4_moe_full | FFNN | 44 | 0.9619 | 0.9485 | -0.0645 .. +0.0324 |
| e4_moe_full | moe_full | 42 | 0.9238 | 0.9553 | -0.0538 .. +0.0726 |
| e4_moe_full | moe_full | 43 | 0.9488 | 0.9445 | -0.0416 .. +0.0971 |
| e4_moe_full | moe_full | 44 | 0.9619 | 0.8612 | +0.0002 .. +0.2450 |
| LightGBM + FFNN + e4_moe_full | LightGBM + FFNN | 42 | 0.9853 | 0.9823 | +0.0004 .. +0.0153 |
| LightGBM + FFNN + e4_moe_full | LightGBM + FFNN | 43 | 0.9820 | 0.9836 | -0.0105 .. +0.0040 |
| LightGBM + FFNN + e4_moe_full | LightGBM + FFNN | 44 | 0.9848 | 0.9735 | +0.0009 .. +0.0353 |
| LightGBM + FFNN + moe_full | LightGBM + FFNN | 42 | 0.9856 | 0.9823 | -0.0015 .. +0.0183 |
| LightGBM + FFNN + moe_full | LightGBM + FFNN | 43 | 0.9873 | 0.9836 | -0.0044 .. +0.0107 |
| LightGBM + FFNN + moe_full | LightGBM + FFNN | 44 | 0.9844 | 0.9735 | +0.0043 .. +0.0345 |

_All models here are re-trained copies with saved weights (results/evasion_models), so their clean numbers can differ slightly from the main tables._
