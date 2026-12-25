# ATLAS Frozen Evaluation Protocol (`protocol-final-3`)

Frozen **before** running the single one-shot `final_eval.py` evaluation on `test_v2.json`.

> **Tag hygiene log**: `protocol-final` was moved once (`9468f47 -> cdf37b5`) strictly before any `test_v2` access, and `protocol-final-2` sits at `04fb3bf`. Neither earlier tag will be moved again. `final_eval.py` now defaults to the new tag **`protocol-final-3`**.

## 1. Splits, Locks & Access Control
- **`train`**: `1,600` maps, `320` families (`80`/difficulty; 3 base + 2 alt-start variants/family).
- **`val`**: `96` maps, `32` families (frozen from `splits_v1/val.json`). Used for tuning, ablations, and failure analysis.
- **`val_b`**: `160` maps, `40` new families (`master_seed=314159`, SHA-256 `0d15b02c0b217e65cfab5e791e949c404a7196a8c3ddb88a24b9d39d926c0e58`). Fresh selection confirmation set guarded by `tests/test_stratification_and_guards.py`.
- **`dev_test`**: `120` maps, `40` families (renamed from `splits_v1/test.json`; excluded from final claims).
- **`test_v2`**: `320` maps, `80` new families (`master_seed=90909`, SHA-256 `55b15021141c9e51b79b72e902f02ee324edc3c2838153709bd449727a056ad2`). Locked: only `experiments/final_eval.py` may load it, and only when the working tree is clean, tag `protocol-final-3` matches `HEAD`, `test_v2.json` SHA-256 matches, all 15 checkpoints + 5 ensemble members match `data/generated/checkpoint_manifest.json`, neither `final_eval.started` nor `final_eval.lock` exists (unless `--override-reason "<text>"` is given and recorded), and `--confirm-final-eval` is passed.
- **Failed `val_b`/`test_v2` overlap rule**: Because `_check_val_b_overlap` executes strictly before `final_eval.started` and before any rollout, if overlap is detected no rollout has happened. Regenerate `val_b` (or `test_v2` if not yet evaluated) under a new seed, document the event, re-tag, and never evaluate first.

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
  9. `bc_n1500_ens5::ensemble_mean_argmax (exploratory, 5x params)` (raw 5-seed ensemble mean-prob argmax — raw success rate is **exploratory, `5×` parameters** of a single policy; this ensemble's `ent_first10` and argmax rollouts also define primary comparison **H4** below)
- **E2 (Human demos) — EXCLUDED from `test_v2`**: Human demonstrations are excluded from the locked `test_v2` run. If recorded later, E2 will run strictly on `val` and `val_b`, labelled **exploratory**, with no `test_v2` numbers.

## 3. Pre-registered Comparisons
Committed **before** running `final_eval.py` on `test_v2`:

- **Primary comparisons** (paired map-level bootstrap 95% CIs, 5 seeds):
  - **H1**: Wrapped BC (`bc_n1500::argmax+mask+no_loop`) > raw BC (`bc_n1500::argmax`).
  - **H2**: Warm-start PPO (`warmstart_keyaware`, `100k` steps) vs BC (`bc_n1500`, raw and wrapped; expected: **no clear difference**).
  - **H3**: Curriculum scratch PPO (`curriculum_scratch`, `160k` steps — scratch had more env steps) < BC (`bc_n1500`, raw and wrapped).
  - **H4**: Selective prediction at the frozen `ent_first10 <= 0.2782882208004594` threshold using the **5-member ensemble's predictive entropy (`ent_first10`) and the ensemble's argmax policy**: accepted-set success > full-coverage success (bootstrap 95% CI), with realized coverage on `test_v2` reported. *(Only the ensemble's raw success rate vs single-seed BC is exploratory.)*
- **Exploratory** (all other analyses): 5-seed ensemble's raw success rate (`bc_n1500_ens5`, `5×` parameters), per-archetype breakdown, human-demo BC (later on `val`/`val_b` only, no `test_v2` numbers), and **signal comparisons vs trivial baselines** (including paired map-bootstrap `AUROC(ent_first10) - AUROC(revisits_first10)` and `AUROC(ent_first10) - AUROC(bumps_backtracks_first10)`, overall and per difficulty).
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

## 6. Checkpoint Manifest (`data/generated/checkpoint_manifest.json`)

All 15 checkpoints (plus the 5 `bc_n1500` ensemble members) verified by SHA-256 before any `test_v2` rollout:

| Group | Checkpoint Path | SHA-256 | Size (bytes) |
| --- | --- | --- | ---: |
| `bc_n1500` *(+ens)* | `checkpoints/imitation_v2/bc_v2_n1500_seed0.zip` | `315484f039e96cd2c877f858bf9ea721e86b13e5446c675f5389b06cb964ee62` | `297187` |
| `bc_n1500` *(+ens)* | `checkpoints/imitation_v2/bc_v2_n1500_seed1.zip` | `a6d39218645a55c8d8d6825a1a8c2f16d33aee726533ce5bab98ac6019b44798` | `297187` |
| `bc_n1500` *(+ens)* | `checkpoints/imitation_v2/bc_v2_n1500_seed2.zip` | `10fe1c4d71cd3e2041999988e1b598b6c955445e0035286a7e701c26b62896c0` | `297187` |
| `bc_n1500` *(+ens)* | `checkpoints/imitation_v2/bc_v2_n1500_seed3.zip` | `ad52e322ff9365fa61fc91fa16604479f8d7b859117a663cff772e9b28c5f9d0` | `297187` |
| `bc_n1500` *(+ens)* | `checkpoints/imitation_v2/bc_v2_n1500_seed4.zip` | `807a0f7aeed2edd0c1b20a342d96cbfeb0b2e4a9da296b4938fbe230c8b5fd0d` | `297187` |
| `warmstart_keyaware` | `checkpoints/ppo_warmup_v2/warmstart_keyaware_seed0.zip` | `f262d2022e1c264b9a12205e085b6a45efef830fc15a2048b1702eb44670db51` | `823849` |
| `warmstart_keyaware` | `checkpoints/ppo_warmup_v2/warmstart_keyaware_seed1.zip` | `8b8238844c02aed1664ac0ded25b5084eecb5519861fc2a2a752a44587394893` | `823853` |
| `warmstart_keyaware` | `checkpoints/ppo_warmup_v2/warmstart_keyaware_seed2.zip` | `b5cd201e8f5a64be6ab4c81adc6573fc11366447de0cd7bf7a26b44cf9a0623e` | `823849` |
| `warmstart_keyaware` | `checkpoints/ppo_warmup_v2/warmstart_keyaware_seed3.zip` | `01965d9daeb8e4865a5997d565156c3b3aaa0f9d408046c16c14d4f496c80fc1` | `823853` |
| `warmstart_keyaware` | `checkpoints/ppo_warmup_v2/warmstart_keyaware_seed4.zip` | `e1c51a5142d329fdc9f44357b8a61173e1e246f8247b3f1e1023230884eefa66` | `823849` |
| `curriculum_scratch` | `checkpoints/task1_curriculum_scratch/curriculum_scratch_seed0.zip` | `66ce9a78ca194fb567ef11203de113b7bfc3319eb038e33b190f67d0910d103e` | `822823` |
| `curriculum_scratch` | `checkpoints/task1_curriculum_scratch/curriculum_scratch_seed1.zip` | `7351316002dd2598c06e88a81b71295538d3d55f0bc0fb1b95e4ae44167c2ac1` | `822823` |
| `curriculum_scratch` | `checkpoints/task1_curriculum_scratch/curriculum_scratch_seed2.zip` | `5eb9b1185a92e19c9b1cd185e7d3fb366621043ba6326e201820bb716a83d579` | `822823` |
| `curriculum_scratch` | `checkpoints/task1_curriculum_scratch/curriculum_scratch_seed3.zip` | `d3625a162dd883aa242aa41dc2ffbad435ce0084ed9947382731893480154e6b` | `822823` |
| `curriculum_scratch` | `checkpoints/task1_curriculum_scratch/curriculum_scratch_seed4.zip` | `380b3e409a8fbb42eefbec179e55c7cf28e1df85f062fff9765bf03cdba739d2` | `822823` |

## 7. Final One-Shot Command (Do NOT Run Until Explicitly Instructed)
```bash
.venv/bin/python experiments/final_eval.py \
  --config configs/imitation_v2.yaml \
  --split-dir data/generated/splits_v2 \
  --val-b-dir data/generated/val_b \
  --checkpoint-manifest data/generated/checkpoint_manifest.json \
  --required-tag protocol-final-3 \
  --frozen-wrapper argmax+mask+no_loop \
  --abstention-ent-first10-threshold 0.2782882208004594 \
  --output-dir reports/final_eval_test_v2 \
  --confirm-final-eval
```
