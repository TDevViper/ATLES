# ATLAS Tier 2 Report: Uncertainty (6a) & Active Learning (6b)

All evaluations executed strictly on `splits_v2/train`, frozen `val`, and disjoint synthetic OOD sets (`master_seed=77777/77778`). The locked final test split remains untouched.

## 1. Module 6a — Ensemble Uncertainty, Calibration & OOD Shift (`reports/uncertainty_v2/`)

- **Ensembling alone** (`bc_n1500_ens5`, raw mean-prob `argmax`, zero wrapper) jumped unseen `val` from `67.7%` (single seed) to **`75.0%`** (`+7.3 pts`).
- **Peak RSS memory**: **`0.487 GB`**.

### OOD Shift Detection (`bc_n1500_ens5`)
| Eval Set | Maps | Success Rate | Mean Mutual Info (nats) | Mean Entropy | Vote Disagree |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seen_train_bal` (10×10) | `96` | `93.8%` | `0.041` | `0.211` | `0.039` |
| `unseen_val` (10×10) | `96` | `75.0%` | `0.089` (**2.2×**) | `0.363` | `0.096` |
| `ood_combined_10x10` *(all mechanics combined)* | `48` | `64.6%` | `0.085` (**2.1×**) | `0.298` | `0.089` |
| `ood_size_12x12` *(zero-shot size transfer)* | `48` | `52.1%` *(58.3% BC+PPO)* | **`0.138` (3.4×)** | **`0.579`** | **`0.169`** |

### Failure Prediction AUROC & Calibration (`unseen_val`, 96 maps)
| Ensemble | `mi_mean` AUROC `[95% CI]` | `ent_mean` AUROC `[95% CI]` | `vote_mean` AUROC | Best AURC | ECE (10-bin) / Brier |
| --- | --- | --- | ---: | ---: | ---: |
| `bc_n1500_ens5` | **`0.940`** `[0.846, 0.993]` | **`0.946`** `[0.862, 0.993]` | `0.886` | `0.055` | `0.159` / `0.126` |
| `bc_ppo_warmup_ens5` | **`0.930`** `[0.859, 0.981]` | **`0.976`** `[0.929, 1.000]` | `0.883` | **`0.049`** | `0.211` / `0.119` |

- **Selective prediction (coverage vs success)** (`bc_n1500_ens5` on `val`): keeping the 65% lowest-uncertainty episodes (**`~62` of `96` maps**, abstaining on the other `~34`) gives **`98.4%`** success on the accepted subset (`coverage_success_curve.png`). This is selective prediction, **not** `98.4%` overall accuracy; the final threshold is re-selected on `val_b` (Task 4).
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
- **Seed provenance verified**: All 5 seeds (`seed_0..seed_4`) executed sequentially in one single run (`09:08–09:39` local time, commit `129681c` with the per-seed-resumable edit committed immediately after in `5ee5539`, zero stale cached seeds).
- **Scope reminder**: "Unseen" means new placements on familiar wall archetypes; the count of `test_v2` maps within `0.05` cell-diff distance of any `train` map is computed and saved inside `final_eval.py` without evaluating or viewing `test_v2` beforehand.

Plot: `reports/active_learning_v2/active_learning_curves.png`.
