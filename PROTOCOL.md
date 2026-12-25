# ATLAS Frozen Evaluation Protocol (`protocol-final-2`)

Frozen **before** running the single one-shot `final_eval.py` evaluation on `test_v2.json`.

> **Tag hygiene log**: `protocol-final` was moved once (`9468f47 -> cdf37b5`) strictly before any `test_v2` access, to include the Row `A'` ablation and the online `ent_first10` abstention rule. `protocol-final` will **not** be moved again. `final_eval.py` now defaults to the new tag **`protocol-final-2`**.

## 1. Splits, Locks & Access Control
- **`train`**: `1,600` maps, `320` families (`80`/difficulty; 3 base + 2 alt-start variants/family).
- **`val`**: `96` maps, `32` families (frozen from `splits_v1/val.json`). Used for tuning, ablations, and failure analysis.
- **`val_b`**: `160` maps, `40` new families (`master_seed=314159`, SHA-256 `0d15b02c0b217e65cfab5e791e949c404a7196a8c3ddb88a24b9d39d926c0e58`). Fresh selection confirmation set guarded by `tests/test_stratification_and_guards.py`.
- **`dev_test`**: `120` maps, `40` families (renamed from `splits_v1/test.json`; excluded from final claims).
- **`test_v2`**: `320` maps, `80` new families (`master_seed=90909`, SHA-256 `55b15021141c9e51b79b72e902f02ee324edc3c2838153709bd449727a056ad2`). Locked: only `experiments/final_eval.py` may load it, and only when the working tree is clean, tag `protocol-final-2` matches `HEAD`, SHA-256 matches, all checkpoints exist, no completion lock file (`final_eval.lock`) exists, and `--confirm-final-eval` is passed.

## 2. Config, Step Budgets & Exact Method List (ALL 5 SEEDS `0..4` per Method)
- **Primary config**: `configs/imitation_v2.yaml` (`AgentReadoutVIN`, 11-channel obs with hazard phase, `max_steps=100`, `fixed_grad_steps=600`).
- **RL step budgets**: `warmstart_keyaware` trained for **`100,000` env steps** (plus `15,000` frozen-actor critic warmup); `curriculum_scratch` trained for **`160,000` env steps** (scratch had **more** env steps than warm-start).
- **Methods evaluated on `test_v2` (5 seeds each)**:
  1. `random` (baseline floor)
  2. `rule` (local greedy heuristic baseline)
  3. `static_astar` (ignores moving hazards)
  4. `astar` (space-time A\* oracle)
  5. `bc_n1500::argmax` (**raw learned policy**, `checkpoints/imitation_v2/bc_v2_n1500_seed{0..4}.zip`)
  6. `bc_n1500::argmax+mask+no_loop` (**hand-coded obs-only inference wrapper**, reported separately)
  7. `warmstart_keyaware::argmax` & `warmstart_keyaware::argmax+mask+no_loop` (`100k` steps, `checkpoints/ppo_warmup_v2/warmstart_keyaware_seed{0..4}.zip`)
  8. `curriculum_scratch::argmax` & `curriculum_scratch::argmax+mask+no_loop` (`160k` steps, `checkpoints/task1_curriculum_scratch/curriculum_scratch_seed{0..4}.zip`)
  9. `bc_n1500_ens5::ensemble_mean_argmax (exploratory, 5x params)` (raw 5-seed ensemble mean-prob argmax — **exploratory, `5×` parameters** of a single policy)
  10. `human_bc` *(optional, pending user decision to record or exclude E2)*

## 3. Pre-registered Comparisons
Committed **before** running `final_eval.py` on `test_v2`:

- **Primary comparisons** (paired map-level bootstrap 95% CIs, 5 seeds):
  - **H1**: Wrapped BC (`bc_n1500::argmax+mask+no_loop`) > raw BC (`bc_n1500::argmax`).
  - **H2**: Warm-start PPO (`warmstart_keyaware`, `100k` steps) vs BC (`bc_n1500`, raw and wrapped; expected: **no clear difference**).
  - **H3**: Curriculum scratch PPO (`curriculum_scratch`, `160k` steps — scratch had more env steps) < BC (`bc_n1500`, raw and wrapped).
  - **H4**: Selective prediction at the frozen `ent_first10 <= 0.2782882208004594` threshold: accepted-set success > full-coverage success (bootstrap 95% CI), with realized coverage on `test_v2` reported.
- **Exploratory** (all other analyses): 5-seed ensemble (`bc_n1500_ens5`, `5×` parameters), per-archetype breakdown, human-demo BC (if recorded), and all alternative/trivial uncertainty signals (`revisits_first10`, `bumps_backtracks_first10`, etc.).
- **No-retuning rule**: No retuning, re-thresholding, or checkpoint selection after running `final_eval.py`. **Report all results verbatim, including any result worse than `val`.**

## 4. Frozen Selective-Prediction (Abstention) Threshold (Online Rule, Chosen In-Sample on `val_b`)
- **Why redefined**: Full-episode `ent_mean` was confounded with episode length and state revisits (`ep_len=1.000`, `revisits=1.000` on `keys_doors`, `static_maze`, and `traps` on `val_b`).
- **Online signal**: **`ent_first10`** (mean step predictive entropy of `bc_n1500_ens5` mean action distribution over **only the first 10 executed steps**; unit = 1 greedy episode per map). **This rule abstains after executing 10 steps.**
- **Threshold**: **`ent_first10 <= 0.2782882208004594`** (both the **signal and threshold were chosen in-sample on `val_b`**, set at **exact `80/160` maps = `50.0%` coverage**, `95.0%` accepted success, `AURC=0.059918`).
- **Reporting disclosure**: All `val_b` abstention numbers are **in-sample**. `final_eval.py` prints `realized_coverage_test_v2`, accepted-set success, full-coverage success, and AUROCs for `ent_first10`, `revisits_first10`, and `bumps_backtracks_first10`. Reported strictly as **selective prediction**, never as overall accuracy.

## 5. Reporting Rules & Disclosures
- **Statistics**: Paired map-level bootstrap 95% CIs (`2,000` cluster resamples over unique `map_id`s). Call a difference real **only if the CI excludes zero**; otherwise write `"no clear difference"`.
- **Raw vs wrapped**: Raw `argmax` is the learned-policy number. `mask`/`no_loop` are hand-coded inference logic, always reported in separate rows.
- **Exploratory ensemble**: `bc_n1500_ens5` combines 5 independent policies (`5×` parameters) and is treated as **exploratory**, not directly parameter-matched to single-seed policies.
- **"Unseen" scope**: New placements/configurations on familiar wall archetypes; `final_eval.py` logs the count/fraction of `test_v2` maps within `0.05` full-grid cell-diff distance of any `train` map.
- **Archetypes nested in difficulty**: Wall archetypes are nested inside difficulty (`keys_doors` consists **exclusively** of `locked_room`; there is no separate archetype hold-out test for `keys_doors`). Do **not** claim any difficulty is intrinsically easier or harder.
- **Known OOD limit (prior `"3.4x OOD detection"` claim retracted)**: On `val` vs OOD, `AUROC(val vs ood_size_12x12)` is `0.727` (`ent_mean`) / `0.665` (`mi_mean`) / `0.683` (`vote_mean`), while `AUROC(val vs ood_combined_10x10)` is `0.369` (`ent_mean`) / `0.464` (`mi_mean`) / `0.469` (`vote_mean`) — uncertainty does **not** separate `combined_10x10` from `val`.

## 6. Final One-Shot Command (Do NOT Run Until Explicitly Instructed)
```bash
.venv/bin/python experiments/final_eval.py \
  --config configs/imitation_v2.yaml \
  --split-dir data/generated/splits_v2 \
  --val-b-dir data/generated/val_b \
  --required-tag protocol-final-2 \
  --frozen-wrapper argmax+mask+no_loop \
  --abstention-ent-first10-threshold 0.2782882208004594 \
  --output-dir reports/final_eval_test_v2 \
  --confirm-final-eval
```
*(Add `--human-ckpt-dir <path>` only if E2 human demos are recorded and trained.)*
