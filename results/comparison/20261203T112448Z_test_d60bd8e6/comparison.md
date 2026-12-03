# Confronto Approccio A (DeepProbLog) vs Approccio B (baseline)

Split valutato: **test**. Valori: media ± deviazione standard campionaria (n−1) sui seed.

## Qualità

| % train | Approccio | Seed | Accuracy | Macro-F1 | Macro-precision | Macro-recall |
|---|---|---|---|---|---|---|
| 20% | A (DeepProbLog) | 0, 1, 2 | 0.8607 ± 0.0083 | 0.8607 ± 0.0082 | 0.8609 ± 0.0081 | 0.8607 ± 0.0083 |
| 20% | B (baseline) | 0, 1, 2 | 0.6959 ± 0.0697 | 0.6956 ± 0.0696 | 0.6976 ± 0.0715 | 0.6959 ± 0.0697 |
| 50% | A (DeepProbLog) | 0, 1, 2 | 0.8741 ± 0.0069 | 0.8741 ± 0.0069 | 0.8743 ± 0.0070 | 0.8741 ± 0.0069 |
| 50% | B (baseline) | 0, 1, 2 | 0.8539 ± 0.0337 | 0.8538 ± 0.0337 | 0.8553 ± 0.0321 | 0.8539 ± 0.0337 |
| 100% | A (DeepProbLog) | 0, 1, 2 | 0.8728 ± 0.0175 | 0.8728 ± 0.0174 | 0.8730 ± 0.0173 | 0.8728 ± 0.0175 |
| 100% | B (baseline) | 0, 1, 2 | 0.8790 ± 0.0186 | 0.8790 ± 0.0186 | 0.8792 ± 0.0186 | 0.8790 ± 0.0186 |

## Costo computazionale

| % train | Approccio | Tempo training (s) | ms/coppia train | ms/coppia inferenza | Best epoch | Cache (s) | Parametri |
|---|---|---|---|---|---|---|---|
| 20% | A (DeepProbLog) | 1933.2 ± 19.2 | 10.74 ± 0.11 | 7.43 ± 0.07 | 20.7 ± 4.2 | 11.7 ± 2.8 | 44131 |
| 20% | B (baseline) | 175.7 ± 9.3 | 0.98 ± 0.05 | 0.46 ± 0.02 | 28.0 ± 1.0 | 15.0 ± 0.0 | 74851 |
| 50% | A (DeepProbLog) | 5240.6 ± 520.1 | 11.65 ± 1.16 | 8.89 ± 2.58 | 21.7 ± 1.5 | 14.6 ± 4.4 | 44131 |
| 50% | B (baseline) | 454.8 ± 4.9 | 1.01 ± 0.01 | 0.48 ± 0.02 | 22.7 ± 4.7 | 10.8 ± 0.0 | 74851 |
| 100% | A (DeepProbLog) | 9939.7 ± 79.8 | 11.04 ± 0.09 | 7.67 ± 0.61 | 27.0 ± 3.6 | 18.6 ± 5.3 | 44131 |
| 100% | B (baseline) | 909.7 ± 16.7 | 1.01 ± 0.02 | 0.49 ± 0.00 | 25.0 ± 3.0 | 10.4 ± 0.0 | 74851 |

## Differenze A − B (sulle medie)

| % train | Δ Accuracy | Δ Macro-F1 | Tempo training A/B | Inferenza A/B |
|---|---|---|---|---|
| 20% | +0.1648 | +0.1650 | 11.00× | 15.98× |
| 50% | +0.0202 | +0.0203 | 11.52× | 18.69× |
| 100% | -0.0062 | -0.0062 | 10.93× | 15.56× |

## Diagnostica dei semi (solo A, SuitNet)

| % train | Accuracy diretta | Accuracy a meno della rotazione |
|---|---|---|
| 20% | 0.0359 ± 0.0051 | 0.9282 ± 0.0051 |
| 50% | 0.3316 ± 0.5256 | 0.9333 ± 0.0051 |
| 100% | 0.0359 ± 0.0136 | 0.9333 ± 0.0103 |

## Avvisi

- Several runs for B_neural_baseline 20% seed 0; using the most recent (20261128T115545Z_p20_47bfac81_seed0). Candidates: results/runs/baseline/20261126T174413Z_p20_bbdab007/seed_0/summary.json, results/runs/baseline/20261128T115545Z_p20_47bfac81/seed_0/summary.json
- Several runs for B_neural_baseline 20% seed 1; using the most recent (20261128T115545Z_p20_47bfac81_seed1). Candidates: results/runs/baseline/20261126T174413Z_p20_bbdab007/seed_1/summary.json, results/runs/baseline/20261128T115545Z_p20_47bfac81/seed_1/summary.json
- Several runs for B_neural_baseline 20% seed 2; using the most recent (20261128T115545Z_p20_47bfac81_seed2). Candidates: results/runs/baseline/20261126T174413Z_p20_bbdab007/seed_2/summary.json, results/runs/baseline/20261128T115545Z_p20_47bfac81/seed_2/summary.json
- Several runs for B_neural_baseline 50% seed 0; using the most recent (20261128T120700Z_p50_6a3a6851_seed0). Candidates: results/runs/baseline/20261126T175925Z_p50_8c17efb8/seed_0/summary.json, results/runs/baseline/20261128T120700Z_p50_6a3a6851/seed_0/summary.json
- Several runs for B_neural_baseline 50% seed 1; using the most recent (20261128T120700Z_p50_6a3a6851_seed1). Candidates: results/runs/baseline/20261126T175925Z_p50_8c17efb8/seed_1/summary.json, results/runs/baseline/20261128T120700Z_p50_6a3a6851/seed_1/summary.json
- Several runs for B_neural_baseline 50% seed 2; using the most recent (20261128T120700Z_p50_6a3a6851_seed2). Candidates: results/runs/baseline/20261126T175925Z_p50_8c17efb8/seed_2/summary.json, results/runs/baseline/20261128T120700Z_p50_6a3a6851/seed_2/summary.json
- Several runs for B_neural_baseline 100% seed 0; using the most recent (20261128T123217Z_p100_4e775754_seed0). Candidates: results/runs/baseline/20261126T183111Z_p100_0c82ba8c/seed_0/summary.json, results/runs/baseline/20261128T123217Z_p100_4e775754/seed_0/summary.json
- Several runs for B_neural_baseline 100% seed 1; using the most recent (20261128T123217Z_p100_4e775754_seed1). Candidates: results/runs/baseline/20261126T183111Z_p100_0c82ba8c/seed_1/summary.json, results/runs/baseline/20261128T123217Z_p100_4e775754/seed_1/summary.json
- Several runs for B_neural_baseline 100% seed 2; using the most recent (20261128T123217Z_p100_4e775754_seed2). Candidates: results/runs/baseline/20261126T183111Z_p100_0c82ba8c/seed_2/summary.json, results/runs/baseline/20261128T123217Z_p100_4e775754/seed_2/summary.json
- results/runs/deepproblog/20261127T031905Z_p100_74296a66/summary.json was resumed from a checkpoint: cache_seconds and hardware refer to the last session only.

## Run utilizzati

- A (DeepProbLog) 20% seed 0: `20261126T200616Z_p20_77510d01`
- A (DeepProbLog) 20% seed 1: `20261126T205044Z_p20_570b1d5c`
- A (DeepProbLog) 20% seed 2: `20261126T213439Z_p20_663f2d35`
- A (DeepProbLog) 50% seed 0: `20261126T221826Z_p50_20a35e98`
- A (DeepProbLog) 50% seed 1: `20261127T001002Z_p50_43fe8afa`
- A (DeepProbLog) 50% seed 2: `20261127T014552Z_p50_af8700b1`
- A (DeepProbLog) 100% seed 0: `20261127T031905Z_p100_74296a66`
- A (DeepProbLog) 100% seed 1: `20261127T105559Z_p100_c3552a57`
- A (DeepProbLog) 100% seed 2: `20261127T135521Z_p100_4d9d1a07`
- B (baseline) 20% seed 0: `20261128T115545Z_p20_47bfac81_seed0`
- B (baseline) 20% seed 1: `20261128T115545Z_p20_47bfac81_seed1`
- B (baseline) 20% seed 2: `20261128T115545Z_p20_47bfac81_seed2`
- B (baseline) 50% seed 0: `20261128T120700Z_p50_6a3a6851_seed0`
- B (baseline) 50% seed 1: `20261128T120700Z_p50_6a3a6851_seed1`
- B (baseline) 50% seed 2: `20261128T120700Z_p50_6a3a6851_seed2`
- B (baseline) 100% seed 0: `20261128T123217Z_p100_4e775754_seed0`
- B (baseline) 100% seed 1: `20261128T123217Z_p100_4e775754_seed1`
- B (baseline) 100% seed 2: `20261128T123217Z_p100_4e775754_seed2`
