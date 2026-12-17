## 1. Operating point and FPR uncertainty (main runs, test set)

Test benign files: 10248; FPR target 0.001 = 10.2 expected false positives.

| Model | seed | TPR@1e-3 test ROC [95% CI] | TPR @ val threshold [95% CI] | FP at val thr | test FPR at val thr [95% CI] |
|---|---|---|---|---|---|
| LightGBM | 42 | 0.9593 [0.8922, 0.9711] | 0.9499 [0.9444, 0.9548] | 9 | 0.00088 [0.00040, 0.00167] |
| LightGBM | 43 | 0.9699 [0.9102, 0.9768] | 0.9573 [0.9527, 0.9617] | 9 | 0.00088 [0.00040, 0.00167] |
| LightGBM | 44 | 0.9572 [0.8964, 0.9721] | 0.9564 [0.9517, 0.9611] | 9 | 0.00088 [0.00040, 0.00167] |
| FFNN | 42 | 0.9440 [0.9130, 0.9559] | 0.7458 [0.7363, 0.7554] | 1 | 0.00010 [0.00000, 0.00054] |
| FFNN | 43 | 0.9487 [0.9360, 0.9629] | 0.8881 [0.8810, 0.8949] | 2 | 0.00020 [0.00002, 0.00070] |
| FFNN | 44 | 0.9736 [0.9667, 0.9803] | 0.8921 [0.8852, 0.8992] | 0 | 0.00000 [0.00000, 0.00036] |
| MoE three experts fused | 42 | 0.9060 [0.8441, 0.9467] | 0.9057 [0.8989, 0.9118] | 9 | 0.00088 [0.00040, 0.00167] |
| MoE three experts fused | 43 | 0.9640 [0.9545, 0.9701] | 0.9471 [0.9420, 0.9521] | 6 | 0.00059 [0.00021, 0.00127] |
| MoE three experts fused | 44 | 0.8653 [0.8199, 0.9428] | 0.9013 [0.8942, 0.9076] | 11 | 0.00107 [0.00054, 0.00192] |
| MoE+EMBER head | 42 | 0.9165 [0.8281, 0.9616] | 0.9181 [0.9114, 0.9242] | 11 | 0.00107 [0.00054, 0.00192] |
| MoE+EMBER head | 43 | 0.9344 [0.9078, 0.9599] | 0.9369 [0.9313, 0.9424] | 11 | 0.00107 [0.00054, 0.00192] |
| MoE+EMBER head | 44 | 0.9527 [0.9401, 0.9715] | 0.8773 [0.8698, 0.8848] | 1 | 0.00010 [0.00000, 0.00054] |
| MoE+EMBER fused | 42 | 0.9516 [0.8521, 0.9780] | 0.9465 [0.9413, 0.9519] | 8 | 0.00078 [0.00034, 0.00154] |
| MoE+EMBER fused | 43 | 0.9467 [0.9252, 0.9783] | 0.9353 [0.9298, 0.9407] | 8 | 0.00078 [0.00034, 0.00154] |
| MoE+EMBER fused | 44 | 0.9708 [0.9645, 0.9777] | 0.8860 [0.8793, 0.8930] | 1 | 0.00010 [0.00000, 0.00054] |

## 2. Paired bootstrap on the clean test set (main runs): 95% CI of TPR(A) - TPR(B)

| A | B | seed | TPR A (ROC) | TPR B (ROC) | CI, ROC definition | TPR A (val thr) | TPR B (val thr) | CI, val-threshold definition |
|---|---|---|---|---|---|---|---|---|
| MoE+EMBER fused | LightGBM | 42 | 0.9516 | 0.9593 | -0.0954 .. +0.0543 | 0.9465 | 0.9499 | -0.0097 .. +0.0028 |
| MoE+EMBER fused | LightGBM | 43 | 0.9467 | 0.9699 | -0.0421 .. +0.0327 | 0.9353 | 0.9573 | -0.0288 .. -0.0159 |
| MoE+EMBER fused | LightGBM | 44 | 0.9708 | 0.9572 | -0.0007 .. +0.0734 | 0.8860 | 0.9564 | -0.0779 .. -0.0628 |
| MoE+EMBER fused | FFNN | 42 | 0.9516 | 0.9440 | -0.0903 .. +0.0397 | 0.9465 | 0.7458 | +0.1906 .. +0.2105 |
| MoE+EMBER fused | FFNN | 43 | 0.9467 | 0.9487 | -0.0213 .. +0.0264 | 0.9353 | 0.8881 | +0.0407 .. +0.0543 |
| MoE+EMBER fused | FFNN | 44 | 0.9708 | 0.9736 | -0.0095 .. +0.0056 | 0.8860 | 0.8921 | -0.0136 .. +0.0007 |
| MoE+EMBER head | LightGBM | 42 | 0.9165 | 0.9593 | -0.1276 .. +0.0152 | 0.9181 | 0.9499 | -0.0391 .. -0.0245 |
| MoE+EMBER head | LightGBM | 43 | 0.9344 | 0.9699 | -0.0588 .. +0.0248 | 0.9369 | 0.9573 | -0.0272 .. -0.0144 |
| MoE+EMBER head | LightGBM | 44 | 0.9527 | 0.9572 | -0.0204 .. +0.0535 | 0.8773 | 0.9564 | -0.0874 .. -0.0715 |
| MoE+EMBER head | FFNN | 42 | 0.9165 | 0.9440 | -0.1163 .. +0.0173 | 0.9181 | 0.7458 | +0.1622 .. +0.1823 |
| MoE+EMBER head | FFNN | 43 | 0.9344 | 0.9487 | -0.0375 .. +0.0125 | 0.9369 | 0.8881 | +0.0417 .. +0.0556 |
| MoE+EMBER head | FFNN | 44 | 0.9527 | 0.9736 | -0.0311 .. -0.0012 | 0.8773 | 0.8921 | -0.0227 .. -0.0075 |

## 3. Benign false-positive rate by source and by 32/64-bit; malware TPR by 32/64-bit (validation threshold, mean over seeds)

Composition (all splits): malware 32-bit 48463, malware 64-bit 621, benign 32-bit 32697, benign 64-bit 37250

| Group | n | LightGBM | FFNN | MoE three experts fused | MoE+EMBER head | MoE+EMBER fused |
|---|---|---|---|---|---|---|
| source=assemblage | 3564 | 0.0000 | 0.0000 | 0.0006 | 0.0003 | 0.0002 |
| source=legacy | 818 | 0.0000 | 0.0000 | 0.0000 | 0.0004 | 0.0004 |
| source=windows | 5096 | 0.0000 | 0.0000 | 0.0000 | 0.0003 | 0.0002 |
| source=winget | 770 | 0.0117 | 0.0013 | 0.0087 | 0.0065 | 0.0048 |
| benign 32-bit | 4905 | 0.0018 | 0.0002 | 0.0016 | 0.0014 | 0.0010 |
| benign 64-bit | 5335 | 0.0000 | 0.0000 | 0.0001 | 0.0002 | 0.0001 |
| malware 32-bit | 7317 | 0.9583 | 0.8483 | 0.9251 | 0.9139 | 0.9254 |
| malware 64-bit | 85 | 0.5804 | 0.5373 | 0.5725 | 0.5843 | 0.6353 |

_Benign rows are false-positive rates (lower is better); malware rows are detection rates._

## 4. Retrieval: MoE+EMBER embedding vs FFNN embedding, tagged test malware

| seed | n queries | P@1 MoE | P@1 FFNN | McNemar b / c, p | 95% CI of P@1 diff | P@10 MoE | P@10 FFNN | 95% CI of P@10 diff |
|---|---|---|---|---|---|---|---|---|
| 42 | 7257 | 0.9531 | 0.9452 | 237 / 179, 0.00513 | +0.0023 .. +0.0138 | 0.9279 | 0.9368 | -0.0127 .. -0.0052 |
| 43 | 7257 | 0.9479 | 0.9427 | 242 / 204, 0.0797 | -0.0007 .. +0.0113 | 0.9244 | 0.9309 | -0.0100 .. -0.0029 |
| 44 | 7257 | 0.9519 | 0.9479 | 213 / 184, 0.16 | -0.0015 .. +0.0095 | 0.9268 | 0.9342 | -0.0113 .. -0.0031 |

_b = queries where only MoE+EMBER's nearest neighbour shares a tag; c = only FFNN's._

## 5. Evasion sample: kept (all five versions, n = 732) vs excluded (n = 268)

| Property | kept | excluded | test |
|---|---|---|---|
| detected unchanged: LightGBM (all 3 seeds) | 0.937 | 0.970 | Fisher p = 0.0406 |
| detected unchanged: FFNN (all 3 seeds) | 0.732 | 0.713 | Fisher p = 0.575 |
| detected unchanged: MoE three experts fused (all 3 seeds) | 0.854 | 0.899 | Fisher p = 0.0743 |
| detected unchanged: MoE+EMBER head (all 3 seeds) | 0.843 | 0.896 | Fisher p = 0.041 |
| detected unchanged: MoE+EMBER fused (all 3 seeds) | 0.854 | 0.903 | Fisher p = 0.0457 |
| 64-bit | 0.015 | 0.000 | Fisher p = 0.0426 |
| tag adware | 0.212 | 0.101 | Fisher p = 2.94e-05 |
| tag flooder | 0.049 | 0.015 | Fisher p = 0.0164 |
| tag ransomware | 0.143 | 0.347 | Fisher p = 7.49e-12 |
| tag dropper | 0.327 | 0.265 | Fisher p = 0.0643 |
| tag spyware | 0.307 | 0.340 | Fisher p = 0.357 |
| tag packed | 0.436 | 0.444 | Fisher p = 0.829 |
| tag crypto_miner | 0.066 | 0.011 | Fisher p = 0.000152 |
| tag file_infector | 0.346 | 0.437 | Fisher p = 0.00961 |
| tag installer | 0.100 | 0.052 | Fisher p = 0.0219 |
| tag worm | 0.336 | 0.317 | Fisher p = 0.596 |
| tag downloader | 0.268 | 0.179 | Fisher p = 0.00361 |
| functions found (median) | 80 | 10 | Mann-Whitney p = 1e-14 |

## 6. Evasion on files that BOTH models detect unchanged (re-trained copies)

| A | B | kind | seed | n both detected | evasion A | evasion B | b / c | exact p |
|---|---|---|---|---|---|---|---|---|
| e4_moe_full | LightGBM | overlay | 42 | 655 | 0.003 | 0.015 | 9 / 1 | 0.0215 |
| e4_moe_full | LightGBM | section | 42 | 655 | 0.020 | 0.023 | 14 / 12 | 0.845 |
| e4_moe_full | LightGBM | header | 42 | 655 | 0.011 | 0.055 | 35 / 6 | 4.87e-06 |
| e4_moe_full | LightGBM | combo | 42 | 655 | 0.000 | 0.076 | 50 / 0 | 1.78e-15 |
| e4_moe_full | LightGBM | overlay | 43 | 603 | 0.015 | 0.022 | 12 / 8 | 0.503 |
| e4_moe_full | LightGBM | section | 43 | 603 | 0.058 | 0.033 | 16 / 31 | 0.04 |
| e4_moe_full | LightGBM | header | 43 | 603 | 0.043 | 0.053 | 28 / 22 | 0.48 |
| e4_moe_full | LightGBM | combo | 43 | 603 | 0.041 | 0.081 | 47 / 23 | 0.00558 |
| e4_moe_full | LightGBM | overlay | 44 | 647 | 0.023 | 0.020 | 10 / 12 | 0.832 |
| e4_moe_full | LightGBM | section | 44 | 647 | 0.062 | 0.031 | 12 / 32 | 0.00366 |
| e4_moe_full | LightGBM | header | 44 | 647 | 0.015 | 0.053 | 33 / 9 | 0.000272 |
| e4_moe_full | LightGBM | combo | 44 | 647 | 0.031 | 0.082 | 48 / 15 | 3.76e-05 |
| e4_moe_full | FFNN | overlay | 42 | 424 | 0.000 | 0.050 | 21 / 0 | 9.54e-07 |
| e4_moe_full | FFNN | section | 42 | 424 | 0.012 | 0.120 | 49 / 3 | 1.04e-11 |
| e4_moe_full | FFNN | header | 42 | 424 | 0.002 | 0.158 | 66 / 0 | 2.71e-20 |
| e4_moe_full | FFNN | combo | 42 | 424 | 0.000 | 0.090 | 38 / 0 | 7.28e-12 |
| e4_moe_full | FFNN | overlay | 43 | 561 | 0.014 | 0.016 | 9 / 8 | 1 |
| e4_moe_full | FFNN | section | 43 | 561 | 0.050 | 0.016 | 8 / 27 | 0.00188 |
| e4_moe_full | FFNN | header | 43 | 561 | 0.021 | 0.032 | 16 / 10 | 0.327 |
| e4_moe_full | FFNN | combo | 43 | 561 | 0.032 | 0.025 | 12 / 16 | 0.572 |
| e4_moe_full | FFNN | overlay | 44 | 610 | 0.028 | 0.036 | 17 / 12 | 0.458 |
| e4_moe_full | FFNN | section | 44 | 610 | 0.061 | 0.034 | 12 / 28 | 0.0166 |
| e4_moe_full | FFNN | header | 44 | 610 | 0.008 | 0.025 | 14 / 4 | 0.0309 |
| e4_moe_full | FFNN | combo | 44 | 610 | 0.026 | 0.026 | 15 / 15 | 1 |

_p is uncorrected; compare with the Holm threshold used in the paper._

## 7. Logged extraction time per file (all views, 32 processes per instance): mean 19.1 s, median 6.5 s, 90th percentile 57.3 s (n = 119789)
