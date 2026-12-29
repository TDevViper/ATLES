# ATLAS Tier 1–2 Final Results (`test_v2`, `protocol-final-3` / `679c675`)

## Summary

Imitation learning beats both random acting and scratch reinforcement learning by wide margins on the held-out `test_v2` maps. With the hand-coded inference wrapper turned on, behavior cloning roughly matches the hand-coded rule agent (`85.6%` vs `87.3%`; exploratory paired difference `-1.75` percentage points, `95% CI [-4.4, +0.9]`). Most of behavior cloning's strong score comes from that hand-coded wrapper, which masks invalid moves and prevents immediate reversals (`H1: +16.7` points over raw `68.9%`). Adding reinforcement-learning fine-tuning on top of behavior cloning produced no measurable gain (`H2`). Training reinforcement learning from scratch stayed far behind even with more environment steps (`H3: 160k` steps vs `100k` for warm-start). The uncertainty abstention rule flags unreliable runs (`H4`), but it does not produce a stronger policy—it only chooses which runs to accept. Moving hazards remains the main weak spot, where wrapped behavior cloning succeeds on `69.5%` of maps compared with `71.25%` for the hazard-blind planner. Per training seed, wrapped BC ranges from 82.2% to 88.1% and warm-start from 82.2% to 87.5%; the rule agent (87.3%) lies inside both ranges.

> [!IMPORTANT]
> **`test_v2` is SPENT.** These numbers come strictly from the single committed one-shot `final_eval.py` run (`reports/final_eval_test_v2/`, tag `protocol-final-3`, commit `679c675`, locked by `final_eval.lock`). No model or setting may be evaluated on `test_v2` again.
>
> **Key framing disclosures:**
> - **Raw vs wrapped:** `argmax` is the learned-policy score. The `argmax+mask+no_loop` wrapper is **hand-coded observation-only inference logic** (masks walls/closed doors and suppresses immediate 1-step reversals), always reported separately.
> - **RL step budgets:** `warmstart_keyaware` trained for **`100,000` env steps** (plus `15,000` frozen-actor critic warmup); `curriculum_scratch` trained for **`160,000` env steps** (**scratch had more env steps than warm-start**).
> - **Ensemble scope:** `bc_n1500_ens5` averages probabilities of 5 independent `bc_n1500` seeds (**`5×` parameters**). Its raw success rate vs single-seed BC is **exploratory**. Only primary comparison **H4** uses this ensemble's `ent_first10` and argmax rollouts as pre-registered.
> - **Archetypes nested in difficulty:** `keys_doors` consists **exclusively** of `locked_room` (`n=80`). Do **not** treat any difficulty tier as intrinsically easier or harder.

---

## 1. Pre-Registered Primary & Exploratory Comparisons (`paired_comparisons.csv`)

All CIs are paired map-level bootstrap 95% intervals (`2,000` cluster resamples over `320` maps, `5` seeds `0..4`).

| ID | Comparison | A Mean | B Mean | Diff (A − B) | 95% CI | Excludes 0 |
|---|---|---:|---:|---:|---:|:---:|
| `H1_primary` | wrapped BC − raw BC | `0.855625` | `0.68875` | `+0.166875` | `[+0.141875, +0.191875]` | **True** |
| `H2_primary_raw` | warmstart PPO (100k) − raw BC | `0.67125` | `0.68875` | `-0.0175` | `[-0.039375, +0.004375]` | False *(no clear difference)* |
| `H2_primary_wrapped` | warmstart PPO (100k) − wrapped BC | `0.84875` | `0.855625` | `-0.006875` | `[-0.0225, +0.008125]` | False *(no clear difference)* |
| `H3_primary_raw` | curriculum scratch PPO (160k) − raw BC | `0.29875` | `0.68875` | `-0.39` | `[-0.430640625, -0.349375]` | **True** |
| `H3_primary_wrapped` | curriculum scratch PPO (160k) − wrapped BC | `0.52625` | `0.855625` | `-0.329375` | `[-0.37, -0.28875]` | **True** |
| `exploratory_ensemble` | 5-seed ensemble *(exploratory, 5× params)* − raw BC | `0.75625` | `0.68875` | `+0.0675` | `[+0.041875, +0.094375]` | **True** |
| `H4_primary` | selective prediction (`ent_first10` accepted − full coverage) | `0.957831` | `0.75625` | `+0.201581` | `[+0.158145, +0.248720]` | **True** |

**H4 selective-prediction details (`selective_prediction.json`):** `ent_first10 <= 0.2782882208004594` (chosen in-sample on `val_b` at exact `80/160 = 50.0%` coverage). On `test_v2`: **`166/320` accepted (`51.875%` realized coverage)**, accepted ensemble success **`95.78%`**, full-coverage ensemble success **`75.625%`**. **Important:** H4's `95.8%` vs `75.6%` compares the 5-member ensemble policy **against itself** (accepted subset vs full coverage), and selective prediction is **not** overall accuracy. For context:
- **(a) Wrapped single-seed BC without abstention:** **`85.56%`** (`bc_n1500::argmax+mask+no_loop`, full `320` maps, no runs skipped).
- **(b) Wrapped single-seed BC accepted vs rejected by the ensemble `ent_first10` rule (post hoc, Section 5b):** **`96.14%`** on accepted (`166` maps) vs **`74.16%`** on rejected (`154` maps).

**Intervals & seed-to-seed variance note:** All confidence intervals in Sections 1–4 are map-level cluster bootstrap intervals over `320` maps (`80`/difficulty) with seeds pooled per map; seed-to-seed variance is not shown inside those intervals. The per-seed overall success rates (computed from `reports/final_eval_test_v2/all_episodes.csv`, `320` maps per seed) are:

| Agent | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | Min–Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw BC` (`bc_n1500::argmax`) | 68.75% | 66.25% | 67.81% | 70.31% | 71.25% | 68.88% | 66.25%–71.25% |
| `wrapped BC` (`bc_n1500::argmax+mask+no_loop`) | 82.19% | 85.62% | 85.31% | 88.12% | 86.56% | 85.56% | 82.19%–88.12% |
| `warm-start (wrapped, 100k)` | 85.00% | 82.19% | 87.50% | 84.69% | 85.00% | 84.87% | 82.19%–87.50% |
| `scratch (wrapped, 160k)` | 48.75% | 46.25% | 58.75% | 57.50% | 51.88% | 52.62% | 46.25%–58.75% |

---

## 2. Overall Summary (`overall_summary.csv`)

| Agent | `n_maps` | Success Mean | 95% Boot CI | Timeout | Trap | Hazard | Path Ratio (succ.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `astar` | 320 | `100.00%` | `[100.0, 100.0]` | `0.00%` | `0.00%` | `0.00%` | `1.000` |
| `static_astar` | 320 | `92.81%` | `[90.0, 95.6]` | `0.00%` | `0.00%` | `7.19%` | `1.000` |
| `rule` | 320 | `87.31%` | `[84.0, 90.5]` | `6.00%` | `0.00%` | `6.69%` | `1.576` |
| `bc_n1500::argmax+mask+no_loop` *(hand-coded wrapper)* | 320 | `85.56%` | `[82.3, 88.6]` | `7.19%` | `2.44%` | `4.81%` | `1.070` |
| `warmstart_keyaware::argmax+mask+no_loop` *(100k, wrapped)* | 320 | `84.88%` | `[81.6, 88.0]` | `8.00%` | `2.56%` | `4.56%` | `1.084` |
| `bc_n1500_ens5` *(exploratory, 5× params)* | 320 | `75.63%` | `[70.6, 80.3]` | `20.00%` | `1.25%` | `3.13%` | `1.018` |
| `bc_n1500::argmax` *(raw learned policy)* | 320 | `68.88%` | `[64.8, 72.8]` | `26.13%` | `1.13%` | `3.88%` | `1.023` |
| `warmstart_keyaware::argmax` *(100k, raw)* | 320 | `67.13%` | `[63.1, 71.0]` | `29.25%` | `0.56%` | `3.06%` | `1.028` |
| `curriculum_scratch::argmax+mask+no_loop` *(160k, wrapped)* | 320 | `52.63%` | `[48.5, 56.7]` | `34.44%` | `5.38%` | `7.56%` | `1.171` |
| `curriculum_scratch::argmax` *(160k, raw)* | 320 | `29.88%` | `[26.2, 33.6]` | `64.50%` | `1.19%` | `4.44%` | `1.069` |
| `random` | 320 | `5.81%` | `[4.4, 7.3]` | `51.50%` | `29.44%` | `13.25%` | `7.232` |

---

## 3. Per-Difficulty Success (`n=80` maps/difficulty, 5 seeds)

| Agent | `static_maze` | `traps` | `keys_doors` *(= `locked_room` only)* | `moving_hazards` |
|---|---:|---:|---:|---:|
| `random` | 18.50% [14.2, 23.0] | 2.00% [0.8, 3.5] | 0.50% [0.0, 1.2] | 2.25% [0.8, 4.0] |
| `rule` | 98.00% [95.2, 99.8] | 93.00% [88.2, 97.0] | 96.75% [92.5, 99.5] | 61.50% [52.2, 70.0] |
| `static_astar` | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 71.25% [61.3, 81.2] |
| `astar` | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] |
| `raw BC` | 84.75% [78.8, 90.0] | 58.00% [49.3, 67.0] | 77.25% [69.8, 83.8] | 55.50% [46.0, 64.5] |
| `wrapped BC` | 97.50% [94.3, 99.8] | 82.25% [75.8, 88.5] | 93.00% [88.2, 96.8] | 69.50% [60.2, 78.0] |
| `warm-start (wrapped, 100k)` | 94.25% [90.0, 97.8] | 84.25% [78.0, 90.3] | 93.50% [89.2, 96.8] | 67.50% [59.2, 76.2] |
| `scratch (wrapped, 160k)` | 84.50% [78.5, 89.8] | 62.50% [55.2, 69.8] | 18.25% [13.5, 23.0] | 45.25% [37.2, 53.5] |
| `ensemble (exploratory, 5x)` | 90.00% [82.5, 96.2] | 61.25% [51.2, 72.5] | 87.50% [78.8, 95.0] | 63.75% [52.5, 73.8] |

---

## 4. Per-Archetype Success (`per_archetype_summary.csv`, 5 seeds)

| Agent | `corridor_h` (`n=48`) | `corridor_v` (`n=44`) | `locked_room` *(= `keys_doors`, `n=80`)* | `pillars` (`n=56`) | `random_obstacles` (`n=44`) | `rooms_2x2` (`n=48`) |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 9.58% [4.6, 15.0] | 4.09% [0.9, 7.7] | 0.50% [0.0, 1.2] | 11.07% [7.1, 15.4] | 8.64% [4.1, 14.5] | 3.75% [1.3, 6.7] |
| `rule` | 84.58% [75.4, 92.5] | 70.45% [57.7, 82.3] | 96.75% [92.5, 99.5] | 96.07% [91.1, 99.6] | 87.73% [78.6, 95.5] | 79.17% [69.6, 87.9] |
| `static_astar` | 91.67% [83.3, 97.9] | 84.09% [72.7, 93.2] | 100.00% [100.0, 100.0] | 98.21% [94.6, 100.0] | 86.36% [75.0, 95.5] | 89.58% [81.2, 97.9] |
| `astar` | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] | 100.00% [100.0, 100.0] |
| `raw BC` | 70.83% [60.4, 80.4] | 51.36% [37.7, 65.0] | 77.25% [69.8, 83.8] | 83.57% [75.4, 90.4] | 64.09% [53.6, 74.1] | 56.25% [45.0, 67.5] |
| `wrapped BC` | 86.25% [77.5, 93.8] | 71.36% [60.0, 82.7] | 93.00% [88.2, 96.8] | 95.36% [89.3, 100.0] | 83.18% [74.5, 91.4] | 76.25% [66.3, 85.4] |
| `warm-start (wrapped, 100k)` | 85.00% [75.8, 92.5] | 69.55% [58.2, 80.5] | 93.50% [89.2, 96.8] | 94.29% [88.2, 98.6] | 83.18% [73.6, 91.4] | 75.00% [65.0, 84.2] |
| `scratch (wrapped, 160k)` | 64.58% [55.0, 74.2] | 49.09% [37.7, 60.5] | 18.25% [13.5, 23.0] | 85.71% [79.3, 91.4] | 67.73% [58.2, 77.3] | 48.75% [39.2, 58.3] |
| `ensemble (exploratory, 5x)` | 81.25% [68.8, 91.7] | 54.55% [38.6, 70.5] | 87.50% [78.8, 95.0] | 87.50% [78.6, 96.4] | 70.45% [56.8, 84.1] | 60.42% [45.8, 75.0] |

### Where `rule` ≥ `wrapped BC` (point estimates)
Per training seed, wrapped BC ranges from 82.2% to 88.1% and warm-start from 82.2% to 87.5%; the rule agent (87.3%) lies inside both ranges.

- **Overall:** `rule = 87.31%` vs `wrapped BC = 85.56%` (`rule` higher overall; paired CI crosses zero — see exploratory section below).
- **By difficulty:** `rule >= wrapped BC` on **`static_maze`** (`98.00%` vs `97.50%`), **`traps`** (`93.00%` vs `82.25%`), and **`keys_doors`** (`96.75%` vs `93.00%`). `wrapped BC` is higher only on **`moving_hazards`** (`69.50%` vs `61.50%`).
- **By archetype:** `rule >= wrapped BC` on **`locked_room`** (`96.75%` vs `93.00%`), **`pillars`** (`96.07%` vs `95.36%`), **`random_obstacles`** (`87.73%` vs `83.18%`), and **`rooms_2x2`** (`79.17%` vs `76.25%`). `wrapped BC` is higher on **`corridor_h`** (`86.25%` vs `84.58%`) and **`corridor_v`** (`71.36%` vs `70.45%`).

### Moving Hazards Breakdown
On `moving_hazards` (`n=80` maps, `400` episodes per agent), **wrapped BC succeeds on `69.50%`** of episodes versus **`71.25%` for `static_astar`** (which ignores moving hazards). Wrapped BC has lower hazard collisions than `static_astar` (**`19.25%`** vs **`28.75%`**; see Section 5d), while wrapped BC's remaining failures come from **traps (`3.25%`)** and **timeouts (`8.00%`)** (`static_astar`: `0.00%` traps, `0.00%` timeouts).

---

## 5. EXPLORATORY, Post-Hoc Analyses (Committed Episode CSVs Only)

> **Warning:** Every number in this section is **exploratory and post hoc** (not pre-registered in `PROTOCOL.md`), computed strictly from `reports/final_eval_test_v2/{all_episodes,ensemble_episodes}.csv` (`reports/tier1_2_posthoc.json`).

### (a) Paired map-level bootstrap: `wrapped BC − rule` (`2,000` resamples, 5 uncorrected comparisons)
Five comparisons (`overall` plus 4 difficulties) were run **without multiple-comparison correction**. Overall, the interval includes zero (`no clear difference`). On individual difficulties, **`rule` is better on `keys_doors` and `traps`**, while **`wrapped BC` is better on `moving_hazards`**.
| Scope | `n_maps` | `wrapped BC` | `rule` | Diff | 95% CI | Excludes 0 |
|---|---:|---:|---:|---:|---:|:---:|
| Overall | 320 | `0.8556` | `0.8731` | `-0.0175` | `[-0.0444, +0.0094]` | False *(no clear difference)* |
| `keys_doors` | 80 | `0.9300` | `0.9675` | `-0.0375` | `[-0.0725, -0.0100]` | **True** (`rule` higher) |
| `moving_hazards` | 80 | `0.6950` | `0.6150` | `+0.0800` | `[+0.0125, +0.1550]` | **True** (`wrapped BC` higher) |
| `static_maze` | 80 | `0.9750` | `0.9800` | `-0.0050` | `[-0.0450, +0.0301]` | False *(no clear difference)* |
| `traps` | 80 | `0.8225` | `0.9300` | `-0.1075` | `[-0.1700, -0.0475]` | **True** (`rule` higher) |

### (b) `wrapped BC` success on maps accepted vs rejected by frozen `ent_first10` ensemble rule
*(Selection made by the 5-member ensemble; success evaluated on single-seed `bc_n1500::argmax+mask+no_loop`, 5 seeds pooled per map.)*
- **Accepted (`166` maps, `830` episodes):** **`96.14%`** [`93.25%`, `98.43%`]
- **Rejected (`154` maps, `770` episodes):** **`74.16%`** [`68.57%`, `80.00%`]
- **Difference (`accepted − rejected`):** **`+21.99 pp`** [`+15.72 pp`, `+28.03 pp`] *(excludes zero)*

### (c) Headline numbers excluding the 29 near-duplicate test maps (`dist <= 0.05`, exploratory / post hoc)
Exported read-only by allowlisted `scripts/near_duplicates.py` (exception: `test_v2` already spent, `final_eval.lock` exists, output is IDs and distances only) to `reports/test_v2_near_duplicate_ids.csv`. Verified exact match against `test_v2_distance_to_train.csv`: **`29/320`** maps with distance `<= 0.05` (`min=0.02`, `median=0.10`, `max=0.19`). Most excluded maps are `static_maze` (`22` `static_maze`, `4` `moving_hazards`, `2` `keys_doors`, `1` `traps`).

| Agent | All `320` Maps | Excl. `29` Near-Dup (`291` Maps) | Diff (`291 − 320`) |
|---|---:|---:|---:|
| `astar` | 100.00% | 100.00% | +0.00 pp |
| `static_astar` | 92.81% | 92.10% | -0.72 pp |
| `rule` | 87.31% | 86.74% | -0.58 pp |
| `wrapped BC` | 85.56% | 84.33% | -1.23 pp |
| `warm-start (wrapped, 100k)` | 84.88% | 84.12% | -0.75 pp |
| `ensemble (exploratory, 5x)` | 75.62% | 74.23% | -1.40 pp |
| `raw BC` | 68.88% | 66.94% | -1.93 pp |
| `warm-start (raw, 100k)` | 67.12% | 65.43% | -1.70 pp |
| `scratch (wrapped, 160k)` | 52.62% | 50.79% | -1.83 pp |
| `scratch (raw, 160k)` | 29.88% | 27.49% | -2.38 pp |
| `random` | 5.81% | 4.81% | -1.00 pp |

Every method drops slightly (`-0.58` to `-2.38` pp, reflecting the concentration of excluded maps in `static_maze`), and no headline ranking changes.

### (d) Hazard-collision rate on `moving_hazards`: `wrapped BC − static_astar`
- `wrapped BC` (`bc_n1500::argmax+mask+no_loop`): **`19.25%`**
- `static_astar` (ignores moving hazards): **`28.75%`**
- **Paired diff (`wrapped BC − static_astar`):** **`-9.50 pp`** [`-17.00 pp`, `-2.75 pp`] *(excludes zero — `wrapped BC` hits fewer moving hazards than hazard-blind `static_astar`)*

---

## 6. Online Abstention Signal Comparison (`online_abstention_auroc*.csv`, exploratory)

- `ent_first10` overall failure AUROC: `0.9250` [`0.8881, 0.9577`], `AURC=0.0555`.
- `bumps_backtracks_first10`: `0.8886` [`0.8365, 0.9342`], `AURC=0.0510`. Diff `ent_first10 − bumps_backtracks_first10`: `+0.0364` [`-0.0094, +0.0832`] *(no clear difference)*.
- `revisits_first10`: `0.8698` [`0.8121, 0.9183`], `AURC=0.0595`. Diff `ent_first10 − revisits_first10`: `+0.0552` [`+0.0096, +0.1058`] *(excludes zero overall; all per-difficulty diffs cross zero)*.

---

## 7. Deviations and Limits

1. **`IMITATION_PLAN` decision rule bypassed:** Raw BC (`68.88%`) and wrapped BC (`85.56%`) are both below the rule baseline (`87.31%`), and the project proceeded to RL/Tier 3 stages anyway.
2. **E2 (human demonstrations) excluded:** Excluded from `test_v2`; no human-demonstration BC result exists on `test_v2`.
3. **`protocol-final` tag moved once before any `test_v2` access:** `9468f47 -> cdf37b5` prior to any `test_v2` evaluation; subsequent freezes used new tags (`protocol-final-2` at `04fb3bf`, `protocol-final-3` at `679c675`).
4. **`final_eval.started` was committed:** Both `final_eval.started` and `final_eval.lock` were committed unchanged inside `reports/final_eval_test_v2/` (commit `4182823`, manifest `reports/final_eval_test_v2_manifest.json`).
5. **"Unseen" scope:** Unseen maps are new placements/configurations on **familiar wall archetypes** (not unseen wall archetypes).
6. **Near-duplicate test maps:** `29/320` (`9.0625%`) of `test_v2` maps are within `0.05` full-grid cell-diff distance of a `train` map (`min=0.02`, `median=0.10`, `max=0.19`; `22` `static_maze`, `4` `moving_hazards`, `2` `keys_doors`, `1` `traps`). See Section 5c for the exploratory exclusion sensitivity table.
7. **Archetype/difficulty confounding:** `keys_doors` is composed exclusively of `locked_room` (`80/80`); there is no separate archetype hold-out test for `keys_doors`.
8. **In-sample threshold selection:** Both the `ent_first10` signal and the `0.2782882208004594` threshold were selected in-sample on `val_b` (`80/160 = 50.0%` coverage).
9. **Unequal RL budgets & hand-coded wrapper:** `curriculum_scratch` received `160k` env steps vs `100k` (+ `15k` critic warmup) for `warmstart_keyaware`. The `argmax+mask+no_loop` wrapper is hand-coded inference logic.
10. **No saved stdout log:** `reports/final_eval_test_v2/` contains all CSV/JSON/lock files but no saved raw stdout log.
