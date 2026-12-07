
## ext:ucd (3 dataset-months)
no review 17.52 | byte-weighted accuracy 0.777, mean confidence 0.506, ECE 0.278
| K | TOP | UNC | TEAM | CAL |
|---|---:|---:|---:|---:|
| 50 (3) | 15.94 | 15.01 | **11.87** | 11.92 |
| 100 (3) | 15.21 | 13.61 | **10.27** | 10.32 |
| 250 (2) | 17.94 | 16.73 | 13.95 | **13.24** |
| 500 (2) | 15.98 | 14.58 | 10.27 | **10.19** |
| 1000 (1) | 26.59 | 19.35 | **7.47** | 7.75 |
| 2000 (1) | 8.30 | 5.19 | 6.69 | **2.83** |

## ext:tls (4 dataset-months)
no review 31.98 | byte-weighted accuracy 0.592, mean confidence 0.559, ECE 0.137
| K | TOP | UNC | TEAM | CAL |
|---|---:|---:|---:|---:|
| 50 (4) | 7.35 | 6.02 | 7.24 | **6.01** |
| 100 (4) | 5.76 | 4.51 | 5.43 | **4.46** |
| 250 (4) | 3.20 | **2.45** | 3.01 | 2.56 |
| 500 (4) | 1.87 | **1.42** | 1.78 | 1.46 |
| 1000 (4) | 0.99 | **0.81** | 0.96 | 0.82 |
| 2000 (4) | 0.46 | **0.37** | 0.52 | 0.38 |

## fresh (12 dataset-months)
no review 3.55 | byte-weighted accuracy 0.952, mean confidence 0.965, ECE 0.024
| K | TOP | UNC | TEAM | CAL |
|---|---:|---:|---:|---:|
| 50 (12) | 0.84 | **0.51** | 0.81 | 0.52 |
| 100 (12) | 0.79 | **0.42** | 0.74 | 0.44 |
| 250 (12) | 0.67 | **0.30** | 0.60 | 0.32 |
| 500 (12) | 0.53 | **0.24** | 0.50 | 0.25 |
| 1000 (12) | 0.38 | **0.17** | 0.40 | 0.18 |
| 2000 (12) | 0.24 | **0.10** | 0.32 | 0.11 |

## stale (9 dataset-months)
no review 5.01 | byte-weighted accuracy 0.918, mean confidence 0.947, ECE 0.030
| K | TOP | UNC | TEAM | CAL |
|---|---:|---:|---:|---:|
| 50 (9) | 3.85 | **3.45** | 3.69 | 3.51 |
| 100 (9) | 3.51 | **3.09** | 3.22 | 3.11 |
| 250 (9) | 3.16 | 2.63 | **2.59** | 2.62 |
| 500 (9) | 2.81 | 2.37 | **2.17** | 2.26 |
| 1000 (9) | 2.44 | 2.08 | 1.94 | **1.90** |
| 2000 (9) | 2.25 | 1.67 | 1.70 | **1.48** |

## Hypotheses at K=500
H1 fresh UNC < TOP: 0.24 vs 0.53 -> holds
H2 stale UNC >= TEAM: 2.37 vs 2.17 -> holds
H3a fresh: CAL 0.25 vs best existing 0.24 (x1.05) -> fails
H3a stale: CAL 2.26 vs best existing 2.17 (x1.05) -> ok
H3a external: CAL 4.37 vs best existing 4.61 (x0.95) -> ok
H3b CAL vs TOP: 27 wins / 0 losses of 27 dataset-months (sign test p=1.49e-08)
H3b CAL vs UNC: 15 wins / 12 losses of 27 dataset-months (sign test p=0.701)
H3b CAL vs TEAM: 21 wins / 6 losses of 27 dataset-months (sign test p=0.00592)
H3 overall: fails
