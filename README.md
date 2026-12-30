# ATLAS

ATLAS is a local, end-to-end research prototype that lets a user sketch or edit a small grid-world maze, describe a task in plain English, and watch a trained agent attempt the task with built-in uncertainty pausing and plain-English explanations. It connects a sketch-to-grid CNN, a natural-language parser, behavior cloning and reinforcement-learning policies (`AgentReadoutVIN`), an ensemble uncertainty gate, a deterministic fact-grounded explainer, and a local web demo—built to run on an Apple M4 MacBook within a 4–10 GB RAM budget.

## Architecture

```mermaid
flowchart LR
  S["Canvas / Grid Sketch"] --> V["Vision CNN (vision-freeze-1)\nsynthetic only, real-photo pending"]
  T["Plain-English Command"] --> N["NLU Parser (demo: v1 char TF-IDF)\nprototype, synthetic templates"]
  V --> C["User Correction + Explicit Confirm\n(required by /solve, HTTP 400)"]
  N --> C
  C --> E["Gymnasium GridWorld + Space-Time A*"]
  E --> P["Frozen bc_n1500 Policy\n+ argmax+mask+no_loop wrapper"]
  P --> U["5-Member Ensemble ent_first10\n(> 0.278 pauses for confirmation)"]
  U --> X["Module 7 Explainer\n(deterministic, fact-grounded, no LLM)"]
  X --> UI["Local Web Demo (127.0.0.1 only)\n+ /collect anonymous data tool"]
```

## Setup & Run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,vision,api]"
pip install -r requirements-demo.txt
# Optional (only for NLU v2 transformer benchmark):
pip install -r requirements-nlu.txt

# Lint, tests, and all SHA-256 manifest checks
bash scripts/verify_all.sh
# Or individually:
.venv/bin/ruff check src experiments tests scripts
.venv/bin/pytest

# Local web demo (STRICTLY 127.0.0.1 only — do NOT deploy publicly)
.venv/bin/uvicorn atlas.api.app:create_app --factory --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/        (interactive demo)
# Open http://127.0.0.1:8000/collect (local anonymous data collection)

# Delete all locally collected commands, sketches, parse logs, and overrides
.venv/bin/python scripts/delete_collected_data.py
```

The demo binds to **`127.0.0.1` only**, serves only `train`-split maps plus one fresh demo-generated map (never `val`, `dev_test`, `val_b`, or `test_v2`), verifies SHA-256 hashes of all 7 loaded artifacts against `reports/demo_model_manifest.json` before loading them, and enforces `task_confirmed=true` server-side on `/solve`.

## Results Summary (`test_v2`, `protocol-final-3` / `679c675` — copied from `reports/TIER1_2_RESULTS.md`)

Imitation learning beats both random acting and scratch reinforcement learning by wide margins on the held-out `test_v2` maps. With the hand-coded inference wrapper turned on, behavior cloning roughly matches the hand-coded rule agent (`85.6%` vs `87.3%`; exploratory paired difference `-1.75` percentage points, `95% CI [-4.4, +0.9]`). Most of behavior cloning's strong score comes from that hand-coded wrapper, which masks invalid moves and prevents immediate reversals (`H1: +16.7` points over raw `68.9%`). Adding reinforcement-learning fine-tuning on top of behavior cloning produced no measurable gain (`H2`). Training reinforcement learning from scratch stayed far behind even with more environment steps (`H3: 160k` steps vs `100k` for warm-start). The uncertainty abstention rule flags unreliable runs (`H4`), but it does not produce a stronger policy—it only chooses which runs to accept. Moving hazards remains the main weak spot, where wrapped behavior cloning succeeds on `69.5%` of maps compared with `71.25%` for the hazard-blind planner. Per training seed, wrapped BC ranges from 82.2% to 88.1% and warm-start from 82.2% to 87.5%; the rule agent (87.3%) lies inside both ranges.

> **`test_v2` is SPENT.** These numbers come strictly from the single committed one-shot `final_eval.py` run (`reports/final_eval_test_v2/`, tag `protocol-final-3`, commit `679c675`, locked by `final_eval.lock`). No model or setting may be evaluated on `test_v2` again.
>
> - `argmax` is the learned-policy score; `argmax+mask+no_loop` is **hand-coded observation-only inference logic**.
> - RL step budgets: `warmstart_keyaware` trained for **`100,000` env steps** (plus `15,000` frozen-actor critic warmup); `curriculum_scratch` trained for **`160,000` env steps**.
> - `bc_n1500_ens5` uses `5×` parameters and is **exploratory** except where pre-registered for H4's `ent_first10` rollouts.

### Pre-Registered Primary Comparisons & Rule-Agent Comparison

| ID | Comparison | A Mean | B Mean | Diff (A − B) | 95% CI | Excludes 0 |
|---|---|---:|---:|---:|---:|:---:|
| `H1_primary` | wrapped BC − raw BC | `0.855625` | `0.68875` | `+0.166875` | `[+0.141875, +0.191875]` | **True** |
| `H2_primary_raw` | warmstart PPO (100k) − raw BC | `0.67125` | `0.68875` | `-0.0175` | `[-0.039375, +0.004375]` | False *(no clear difference)* |
| `H2_primary_wrapped` | warmstart PPO (100k) − wrapped BC | `0.84875` | `0.855625` | `-0.006875` | `[-0.0225, +0.008125]` | False *(no clear difference)* |
| `H3_primary_raw` | curriculum scratch PPO (160k) − raw BC | `0.29875` | `0.68875` | `-0.39` | `[-0.430640625, -0.349375]` | **True** |
| `H3_primary_wrapped` | curriculum scratch PPO (160k) − wrapped BC | `0.52625` | `0.855625` | `-0.329375` | `[-0.37, -0.28875]` | **True** |
| `exploratory_ensemble` | 5-seed ensemble *(exploratory, 5× params)* − raw BC | `0.75625` | `0.68875` | `+0.0675` | `[+0.041875, +0.094375]` | **True** |
| `H4_primary` | selective prediction (`ent_first10` accepted − full coverage) | `0.957831` | `0.75625` | `+0.201581` | `[+0.158145, +0.248720]` | **True** |
| *exploratory post hoc* | `wrapped BC` − `rule` (overall, 320 maps) | `0.8556` | `0.8731` | `-0.0175` | `[-0.0444, +0.0094]` | False *(no clear difference)* |

Per training seed, `wrapped BC` ranges from `82.19%` to `88.12%` and `warm-start` from `82.19%` to `87.50%`; the `rule` agent (`87.31%`) lies inside both ranges. H4 accepts `166/320` (`51.875%` coverage) of `test_v2` maps at threshold `0.2782882208004594` (chosen on `val_b`); it compares the ensemble against itself and is selective prediction, not overall accuracy. Overall `test_v2` success highlights (`overall_summary.csv`): `astar` `100.00%`, `static_astar` `92.81%`, `rule` `87.31%`, `wrapped BC` `85.56%`, `warm-start (wrapped, 100k)` `84.88%`, `ensemble (exploratory)` `75.63%`, `raw BC` `68.88%`, `warm-start (raw, 100k)` `67.13%`, `scratch (wrapped, 160k)` `52.63%`, `scratch (raw, 160k)` `29.88%`, `random` `5.81%`.

Full provenance mapping for every claim in this README: [`docs/RESULTS_INDEX.md`](docs/RESULTS_INDEX.md).

## Module Status

| Module | Status | Notes |
|---|---|---|
| GridWorld, Generator & A\* (`src/atlas/env/`) | Complete (`splits-v2`) | Stratified splits with family-disjoint leakage checks; `keys_doors` = `locked_room` only. |
| Imitation, PPO & Uncertainty (`src/atlas/imitation/`, `rl/`, `uncertainty/`) | Frozen (`protocol-final-3`, `test_v2` spent) | 5-seed `bc_n1500`, `warmstart_keyaware`, `curriculum_scratch`, `bc_n1500_ens5`. |
| Module 1: Vision (`src/atlas/vision/`) | **Synthetic only; real-photo test pending** | Frozen at `vision-freeze-1` (`cnn_seed0`); no real photographed drawings processed yet (`VISION_PROTOCOL.md`). |
| Module 2: NLU (`src/atlas/nlu/`) | **Synthetic templates, same author** | `0` human commands from `0` writers; NLU v2 family-cluster CIs (`G=7`) find no distinguishable test difference (`reports/nlu_v2/README.md`). Demo keeps v1 char TF-IDF. |
| Module 7: Explainer (`src/atlas/explain/`) | Complete (deterministic, no LLM) | `0/480` Faithfulness v2 mismatches on `splits_v2/val` (`386/480` successes; `reports/explain_v1/summary.json`). |
| Module 3: Web Demo (`src/atlas/api/`) | **Local (`127.0.0.1` only)** | Mandatory `/solve` `task_confirmed=true`, `0.90` warning threshold, near-domain OOS warning, SHA-256 startup gate. |

### Vision Baseline (`vision-freeze-1`, `synthetic, same renderer, real-photo test pending`)

Across the 3 frozen primary models (`cnn_seed0`–`cnn_seed2`, `crop_jitter=True`, `stray_mark_aug=True`, checkpoints selected on the 48-map calibration set; `checkpoints_colab/vision_r3/full_r3_report.json`), **labelled `synthetic, same renderer, real-photo test pending`**: on `val 10×10` (`n=96`), whole-board exact match averages **`85.76%` raw** (range `75.00%–91.67%`) and **`87.85%` after constrained decoding** (range `76.04%–94.79%`), with a **silent-wrong-board rate of `11.81%`** (`95% CI [7.64%, 16.67%]`, seed range `5.21%–22.92%`). On `val 12×12` (`n=64`), whole-board exact match averages **`78.13%` raw** (range `65.63%–89.06%`) and **`79.17%` constrained** (range `65.63%–89.06%`), with a **silent-wrong-board rate of `20.31%`** (`95% CI [13.54%, 27.60%]`, seed range `10.94%–32.81%`). These figures do not measure real photographed handwriting accuracy.

## Limits and Deviations

- **`IMITATION_PLAN` decision rule bypassed:** Raw BC (`68.88%`) and wrapped BC (`85.56%`) remained below `rule` (`87.31%`), and the project proceeded to RL/Tier 3 anyway.
- **Moving hazards weak spot:** moving hazards is the weak spot (wrapped BC `69.5%` vs hazard-blind static A\* `71.25%`).
- **Vision hazard direction:** vision does not predict hazard direction (taken from the target file).
- **Human demos (E2) excluded from `test_v2`:** No human-demonstration BC result exists on `test_v2`.
- **`test_v2` structure:** `29/320` (`9.06%`) `test_v2` maps are within `0.05` cell-diff distance of a `train` map (excluding them drops `wrapped BC` `85.56% -> 84.33%`, exploratory post hoc). `keys_doors` is exclusively `locked_room`, and "unseen" means new placements on familiar wall archetypes.
- **In-sample abstention threshold & unequal RL budgets:** `ent_first10 <= 0.2782882208004594` was chosen in-sample on `val_b`; `curriculum_scratch` received `160k` steps vs `100k` (+ `15k` critic warmup) for `warmstart_keyaware`.
- **Vision & NLU are synthetic-only:** Do not claim real-handwriting or real-language performance until real photographed sheets (`VISION_PROTOCOL.md`) and `>= 150` human-written commands from `>= 6` writers exist.
- **Demo parser:** Keeps v1 char TF-IDF (`demo_tfidf_char_logreg.joblib`) at warning threshold `0.90` (most commands trigger the warning; measured coverage `0.0%` on `v1_val`, `2.9%` on `v2_test`, `6.2%` on `v2_val`).
- **Tag history:** `protocol-final` moved once (`9468f47 -> cdf37b5`) before any `test_v2` access; subsequent freezes created new tags (`protocol-final-2` at `04fb3bf`, `protocol-final-3` at `679c675`). `final_eval.started` and `final_eval.lock` were committed inside `reports/final_eval_test_v2/`.

## Reproducibility

- **Frozen tags (never move):**
  - `splits-v2`: `d003be4a7eef11d1f155802064feafeee944a75c`
  - `protocol-final`: `cdf37b5220c415f14d5e19e5672086c531adf54a` (historical, moved once prior to `test_v2` access)
  - `protocol-final-2`: `04fb3bfd1e1dbb0642b95864f29655712803690f`
  - `protocol-final-3`: `679c675ffd14f2de7cd368fde90d5994f0cd1e17` (produced `reports/final_eval_test_v2/`)
  - `vision-freeze-1`: `8612c33e6b5b036c5e03d7f4b6ad2de208c84f64` (vision trained at `6d82dc486c1f168a259cbb64bd74f698e16a32f0`)
- **Seeds:** Policy/RL/NLU v2 fine-tuning use 5 seeds `0..4`; vision uses 3 seeds `0..2`; bootstraps use `2,000` resamples.
- **Manifests:** Verified by `bash scripts/verify_all.sh`, covering `data/generated/checkpoint_manifest.json`, `reports/final_eval_test_v2_manifest.json`, `reports/TIER1_2_RESULTS_manifest.json`, `reports/demo_model_manifest.json`, `reports/explain_v1/manifest.json`, `reports/nlu_v1/manifest.json`, `reports/nlu_v2/manifest.json`, and `checkpoints_colab/*/manifest.json`.
- **Protocols:** `PROTOCOL.md` (Tier 1–2 final evaluation) and `VISION_PROTOCOL.md` (real-photo evaluation).
- **Backup & Restore:** Gitignored checkpoints and generated splits are archived outside the repo at `~/atlas_backup/atlas_artifacts_20261230.tar.gz` (`182.62 MB`, `269` files, SHA-256 `bf44d014a5a158a14a5a0b2b245314c88f1d05d3a098d8a90e5bece6e3fe3074`; `data/collected/` excluded). See [`docs/BACKUP_AND_RESTORE.md`](docs/BACKUP_AND_RESTORE.md).

## Data and Privacy Notes

- All data collected via `/collect`, `/parse`, `"Confirm & Continue"` overrides, or `scripts/import_commands.py` stays **strictly local** under `data/collected/` (gitignored).
- `/collect` requires an explicit `"I agree"` consent checkbox and stores only an anonymous random `writer_id`, scenario ID, and text/sketch (`"digital, <writer_id>"`).
- `/parse` logs metadata (`confidence`, warnings, whether dropdowns were edited) to `data/collected/parse_logs.jsonl`; **raw command text is NOT stored unless the user checks the optional consent box**.
- `scripts/import_commands.py` requires `--consent-confirmed` and runs **regex-based PII filtering** (emails, phone numbers, URLs); regex filtering **cannot detect human names**.
- Run `.venv/bin/python scripts/delete_collected_data.py` to delete all local collected files.

## Licence

`TBD — Licence placeholder (add a LICENSE file before any public distribution).`
