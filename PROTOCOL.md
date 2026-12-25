# ATLAS Frozen Evaluation Protocol (`protocol-final`)

Frozen **before** running the single one-shot `final_eval.py` evaluation on `test_v2.json`.

## 1. Splits, Locks & Access Control
- **`train`**: `1,600` maps, `320` families (`80`/difficulty; 3 base + 2 alt-start variants/family).
- **`val`**: `96` maps, `32` families (frozen from `splits_v1/val.json`). Used for tuning, ablations, and failure analysis.
- **`val_b`**: `160` maps, `40` new families (`master_seed=314159`, SHA-256 `0d15b02c0b217e65cfab5e791e949c404a7196a8c3ddb88a24b9d39d926c0e58`). Fresh selection confirmation set guarded by `tests/test_stratification_and_guards.py`.
- **`dev_test`**: `120` maps, `40` families (renamed from `splits_v1/test.json`; excluded from final claims).
- **`test_v2`**: `320` maps, `80` new families (`master_seed=90909`, SHA-256 `55b15021141c9e51b79b72e902f02ee324edc3c2838153709bd449727a056ad2`). Locked: only `experiments/final_eval.py` may load it, and only when the working tree is clean, tag `protocol-final` matches `HEAD`, SHA-256 matches, all checkpoints exist, and `--confirm-final-eval` is passed.

## 2. Config & Exact Method List (ALL 5 SEEDS `0..4` per Method)
- **Primary config**: `configs/imitation_v2.yaml` (`AgentReadoutVIN`, 11-channel obs with hazard phase, `max_steps=100`, `fixed_grad_steps=600`).
- **Methods evaluated on `test_v2` (5 seeds each)**:
  1. `random` (baseline floor)
  2. `rule` (local greedy heuristic baseline)
  3. `static_astar` (ignores moving hazards)
  4. `astar` (space-time A\* oracle)
  5. `bc_n1500::argmax` (**raw learned policy**, `checkpoints/imitation_v2/bc_v2_n1500_seed{0..4}.zip`)
  6. `bc_n1500::argmax+mask+no_loop` (**hand-coded obs-only inference wrapper**, reported separately)
  7. `warmstart_keyaware::argmax` & `warmstart_keyaware::argmax+mask+no_loop` (best warm-start PPO config from Task 3, `checkpoints/ppo_warmup_v2/warmstart_keyaware_seed{0..4}.zip`)
  8. `curriculum_scratch::argmax` & `curriculum_scratch::argmax+mask+no_loop` (`160k`-step curriculum scratch PPO, `checkpoints/task1_curriculum_scratch/curriculum_scratch_seed{0..4}.zip`)
  9. `bc_n1500_ens5::ensemble_mean_argmax` (raw 5-seed ensemble mean-prob argmax — **exploratory, `5×` parameters** of a single policy)
  10. `human_bc` *(optional, included via `--human-ckpt-dir` if E2 human demos are recorded and trained)*

## 3. Frozen Selective-Prediction (Abstention) Threshold (Online Rule, Chosen In-Sample on `val_b`)
- **Why redefined**: Full-episode `ent_mean` was confounded with episode length and state revisits (`ep_len=1.000`, `revisits=1.000` on `keys_doors`, `static_maze`, and `traps` on `val_b`).
- **Online signal**: **`ent_first10`** (mean step predictive entropy of `bc_n1500_ens5` mean action distribution over **only the first 10 steps** of the greedy episode; unit = 1 episode per map, no future/full-episode info).
- **Threshold**: **`ent_first10 <= 0.2782882208004594`** (chosen **in-sample on `val_b`** targeting `>= 95%` accepted success at maximum coverage: `50.0%` coverage = `80/160` maps, `95.0%` success on accepted, `AURC=0.0599`).
- **Reporting disclosure**: All `val_b` abstention numbers are **in-sample**. `final_eval.py` prints realized coverage (`realized_coverage_test_v2`) and accepted success on `test_v2`. Reported strictly as **selective prediction (coverage vs success on accepted episodes)**, never as overall accuracy.

## 4. Reporting Rules & Disclosures
- **Statistics**: Paired map-level bootstrap 95% CIs (`2,000` cluster resamples over unique `map_id`s). Call a difference real **only if the CI excludes zero**; otherwise write `"no clear difference"`.
- **Raw vs wrapped**: Raw `argmax` is the learned-policy number. `mask`/`no_loop` are hand-coded inference logic, always reported in separate rows.
- **Exploratory ensemble**: `bc_n1500_ens5` combines 5 independent policies (`5×` parameters) and is treated as **exploratory**, not directly parameter-matched to single-seed policies.
- **"Unseen" scope**: New placements/configurations on familiar wall archetypes; `final_eval.py` logs the count/fraction of `test_v2` maps within `0.05` full-grid cell-diff distance of any `train` map.
- **Archetype confounding**: `locked_room == keys_doors` (`400` train, `80` `test_v2`), so there is no separate archetype hold-out test for `keys_doors`.
- **Known OOD limit (prior `"3.4x OOD detection"` claim retracted)**: On `val_b`/`val` vs OOD, `AUROC(val vs ood_size_12x12)` is `0.727` (`ent_mean`) / `0.665` (`mi_mean`) / `0.683` (`vote_mean`), while `AUROC(val vs ood_combined_10x10)` is `0.369` (`ent_mean`) / `0.464` (`mi_mean`) / `0.469` (`vote_mean`) — uncertainty does **not** separate `combined_10x10` from `val`.

## 5. Final One-Shot Command (Do NOT Run Until Explicitly Instructed)
```bash
.venv/bin/python experiments/final_eval.py \
  --config configs/imitation_v2.yaml \
  --split-dir data/generated/splits_v2 \
  --val-b-dir data/generated/val_b \
  --required-tag protocol-final \
  --frozen-wrapper argmax+mask+no_loop \
  --abstention-ent-first10-threshold 0.2782882208004594 \
  --output-dir reports/final_eval_test_v2 \
  --confirm-final-eval
```
*(Add `--human-ckpt-dir <path>` only if E2 human demos have been recorded and trained.)*
