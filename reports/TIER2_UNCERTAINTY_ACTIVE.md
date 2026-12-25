# ATLAS Tier 2 Report: Uncertainty (6a) & Active Learning (6b)

All evaluations executed strictly on `splits_v2/train`, frozen `val`, and disjoint synthetic OOD sets (`master_seed=77777/77778`). The locked final test split remains untouched.

## 1. Module 6a — Ensemble Uncertainty, Calibration & OOD Shift (`reports/uncertainty_v2/`)

- **Ensembling alone** (`bc_n1500_ens5`, raw mean-prob `argmax`, zero wrapper) jumped unseen `val` from `67.7%` (single seed) to **`75.0%`** (`+7.3 pts`).
- **Peak RSS memory**: **`0.487 GB`**.

### OOD Shift Detection (`bc_n1500_ens5`, Exploratory — 5× Parameters)
*(Retracted prior `"3.4x OOD detection"` phrasing: raw mean entropy/MI ratio is NOT OOD detection performance. Per-shift AUROC measured on `val` vs each OOD set below is the honest metric.)*

| Eval Set | Maps | Success Rate | Mean MI (nats) | Mean Entropy | `AUROC(val vs OOD)` (`mi_mean` / `ent_mean` / `vote_mean`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `seen_train_bal` (10×10) | `96` | `93.8%` | `0.041` | `0.211` | — |
| `unseen_val` (10×10) | `96` | `75.0%` | `0.089` | `0.363` | — |
| `ood_combined_10x10` *(all mechanics combined)* | `48` | `64.6%` | `0.085` | `0.298` | **`0.464` / `0.369` / `0.469`** *(does NOT detect shift)* |
| `ood_size_12x12` *(zero-shot size transfer)* | `48` | `52.1%` *(58.3% BC+PPO)* | `0.138` | `0.579` | **`0.665` / `0.727` / `0.683`** *(moderate detection)* |

*(Note: `bc_n1500_ens5` uses 5 independent policies — **`5×` the parameters** of a single model — and is reported as **exploratory**.)*

### Failure Prediction AUROC & Calibration (`unseen_val`, 96 maps)
| Ensemble | `mi_mean` AUROC `[95% CI]` | `ent_mean` AUROC `[95% CI]` | `vote_mean` AUROC | Best AURC | ECE (10-bin) / Brier |
| --- | --- | --- | ---: | ---: | ---: |
| `bc_n1500_ens5` | **`0.940`** `[0.846, 0.993]` | **`0.946`** `[0.862, 0.993]` | `0.886` | `0.055` | `0.159` / `0.126` |
| `bc_ppo_warmup_ens5` | **`0.930`** `[0.859, 0.981]` | **`0.976`** `[0.929, 1.000]` | `0.883` | **`0.049`** | `0.211` / `0.119` |

- **Selective prediction (coverage vs success) — in-sample `val` / `val_b` notes**:
  - Full-episode `ent_mean` on `val` (`~62/96` maps accepted, `98.4%` accepted success) was **confounded with episode length and state revisits** (`ep_len=1.000`, `revisits=1.000` on `keys_doors`, `static_maze`, and `traps` on `val_b`).
  - Redefined as an **online rule over only the first 10 executed steps (`ent_first10`) — abstains after executing 10 steps**: on `val_b` (both signal and threshold chosen **in-sample**, `n=160`), `ent_first10` achieves AUROC **`0.917 [0.861, 0.966]`** overall (`AURC=0.0599`) and **`0.911 [0.808, 0.978]`** on `moving_hazards` (where `ep_len=0.574`, `revisits=0.735`). Frozen threshold: **`ent_first10 <= 0.2782882208004594`**, set at **exact `80/160` maps (`50.0%` coverage)** with `95.0%` accepted success (**in-sample on `val_b`**); `final_eval.py` prints realized coverage on `test_v2`. This is selective prediction, **not** overall accuracy.
- **Honest note**: Simpler policy entropy (`ent_mean`) slightly edged ensemble disagreement (`mi_mean`) on failure AUROC (`0.976` vs `0.930` for BC+PPO), though both exceed `0.92` even across all 288 pooled seen+unseen+OOD episodes.

## 2. Module 6b — Active Learning (`reports/active_learning_v2/`)

Setup: `init=80` stratified demos, `batch_size=80`, `3` rounds (`80 → 160 → 240 → 320`), `3`-member BC ensemble (`AgentReadoutVIN`, `fixed_grad_steps=200`, `batch_size=128`), `5` seeds (`0..4`). Peak RSS: **`1.833 GB`**.

| Strategy | `80` demos | `160` demos | `240` demos | `320` demos `[95% boot CI]` | Avg Families @320 | Reached `50%`? |
| --- | ---: | ---: | ---: | --- | ---: | :---: |
| `diversity` (k-center) | `19.8%` | `39.6%` | `41.3%` | `45.2% ± 5.6%` `[37.5%, 53.3%]` | `202.0` | No (`45.2%`) |
| `random` | `19.8%` | `42.1%` | **`48.3%`** | `49.8% ± 3.2%` `[42.3%, 57.5%]` | `217.4` | No (`49.8%`) |
| `hybrid` | `19.8%` | `39.2%` | `44.0%` | `50.0% ± 3.1%` `[42.5%, 57.9%]` | `211.2` | Yes (`320`) |
| **`uncertainty` (ensemble MI)** | `19.8%` | **`44.4%`** | `45.6%` | **`53.8% ± 5.2%` `[45.8%, 61.7%]`** | `211.4` | **Yes (`320`)** |

### Paired Map-Bootstrap Diffs vs `random` at `320` Demos
- `uncertainty − random`: **`+4.0% [+0.0%, +7.7%]`** — **suggestive, not significant** (lower CI bound sits at `0.0%`; do **not** claim fewer demonstrations needed until confirmed on larger budgets/sets).
- `hybrid − random`: `+0.2% [-4.0%, +4.6%]` — **no clear difference**.
- `diversity − random`: `-4.6% [-9.6%, +0.4%]` — **no clear difference** (k-center in structural space may over-select extreme outlier layouts).
- **Seed provenance & script hash verified**: All 5 seeds (`seed_0..seed_4`) executed sequentially in one single run (`09:08–09:39` local time, commit `129681c` with the per-seed-resumable edit committed immediately after in `5ee5539`, zero stale cached seeds). SHA-256 of `experiments/run_active_learning.py` at `5ee5539` (and on disk): **`c1a0387f8e508f3b7063546225377be35e81e4f83126c3eff82913a42d000043`**. Settings confirmed identical (`init_demos=80`, `batch_size=80`, `rounds=3` → `80/160/240/320`, `members=3`, `grad_steps=200`, `train_batch_size=128`, `score_subsample=180`).
- **Scope reminder**: "Unseen" means new placements on familiar wall archetypes; the count of `test_v2` maps within `0.05` cell-diff distance of any `train` map is computed and saved inside `final_eval.py` without evaluating or viewing `test_v2` beforehand.

Plot: `reports/active_learning_v2/active_learning_curves.png`.
