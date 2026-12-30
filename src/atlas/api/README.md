# ATLAS Local Web Demo (Module 3)

**Binding restriction:** Strictly binds to **`127.0.0.1` only**. Do **not** deploy publicly.

## Install & Run

```bash
.venv/bin/pip install -r requirements-demo.txt
.venv/bin/uvicorn atlas.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Then open:
- Main demo: `http://127.0.0.1:8000/`
- Local data collection: `http://127.0.0.1:8000/collect`

Delete all locally collected data at any time:
```bash
.venv/bin/python scripts/delete_collected_data.py
```

> **Privacy note:** PII filtering in `scripts/import_commands.py` is **regex-based** (emails, phone numbers, URLs) and **cannot detect names**. Do not include names or personal details in submissions.
>
> **Override & parse logging:**
> - Every `"Confirm & Continue"` click on an abstained run is appended to `data/collected/overrides.jsonl` (`timestamp_utc`, `map_source`, `map_id`, `ent_first10`, `ent_steps_used`, `threshold`).
> - Every `/parse` call appends metadata (`parse_id`, `timestamp_utc`, `confidence`, `predicted_intent_raw`, warning flags, `consent`) to `data/collected/parse_logs.jsonl` — **raw command text is NOT stored unless `consent=true`**. When `/solve` runs, a companion `confirm_run` entry records `edited` (`true` if the user changed any task dropdown after parsing).
> - Both files live under `data/collected/` and are deleted by `scripts/delete_collected_data.py`.
>
> **Verified model manifest:** Startup verifies SHA-256 of all `7` demo-loaded artifacts (`5` BC policy/ensemble members, `1` vision recognizer, `1` NLU parser) against `reports/demo_model_manifest.json` and refuses to start on any mismatch.

## Endpoints

- `GET /` — main interactive grid canvas & demo UI.
- `GET /health` — runtime status, RSS (`< 4 GB`), verified SHA-256 checkpoint manifest list, model labels.
- `GET /sample_maps` — serves **only** `train`-split maps (`2`/difficulty) plus `1` fresh demo-generated map (`demo_generated_static_001`). Never serves `val`, `dev_test`, `val_b`, or `test_v2`.
- `POST /parse` — parses plain-language command text into structured `TaskConfig` + confidence + abstention flag (`requires_confirmation: true`). Uses `NLU_ABSTAIN_CONF_THRESHOLD = 0.40` (hard abstain -> `task_config: null`) and **`NLU_CONFIRM_WARN_THRESHOLD = 0.90`** (low-confidence warning `"Low-confidence parse: please check the task before running"`). Also returns `"This may not be a grid command"` when the top intent is `out_of_scope` or the text matches near-domain UI/query/edit keywords (`pause`, `undo`, `restart`, `map size`, etc.).
- **Demo parser threshold & coverage:** At `0.90` on the shipped v1 char TF-IDF model (`checkpoints_colab/nlu_v1/demo_tfidf_char_logreg.joblib`), measured coverage is **`0.0%` (`0/350`) on `v1_val`**, **`3.8%` (`4/105`) on `v1_ood`**, **`6.2%` (`13/210`, `92.3%` exact) on `v2_val`**, **`2.9%` (`6/210`, `100.0%` exact) on `v2_test`**, and **`0.0%` (`0/20`) on `near_domain_oos`**. **Most commands will trigger the warning**, and `/solve` strictly requires `task_confirmed=true` (HTTP `400` otherwise).
- `POST /recognize` — runs frozen `vision-freeze-1` `CellSketchCNN` (`cnn_seed0/best_model.pt`, `t1=0.32015979`, constrained decoding) on a base64 PNG/JPEG grid image, returns flagged-unknown cells and A\* solvability.
- `POST /solve` — requires `task_confirmed=true` server-side (returns HTTP `400` otherwise); runs frozen `bc_n1500` seed0 + `argmax+mask+no_loop` wrapper; computes `ent_first10` online on the first `<=10` visited states using the frozen 5-member `bc_n1500` ensemble. If `ent_first10 > 0.2782882208004594` (and `allow_abstained_continue=false`), **pauses** and asks for confirmation or a demonstration instead of silently continuing.
- `POST /explain` — runs deterministic Module 7 explainer on a supplied episode log.
- `GET /collect`, `GET /collect/scenarios`, `POST /collect/command`, `POST /collect/sketch` — local anonymous command & digital-sketch collector requiring explicit consent (`"I agree"`).

## UI Screenshots (Text Description)

1. **Main Demo (`/`)**: Dark-slate two-column layout. Left panel shows the `10×10` grid editor with toolbar buttons (`. Empty`, `# Wall`, `S Start`, `G Goal`, `K Key`, `D Door`, `T Trap`, `H Hazard`), hazard arrow direction selector, `TRAIN` sample map dropdown, and `Recognize Canvas (CNN)` button. Flagged-unknown cells render with red dashed borders and translucent red tint for click-to-correct editing. Right panel holds the command text box, `Parse Command`, structured `TaskConfig` dropdowns, explicit `Confirm Task` button (unlocks `Run Frozen Policy (/solve)`), status/metrics bar (`steps`, `astar`, `elapsed_ms`), ensemble `ent_first10` progress bar with white threshold tick at `0.278`, amber abstention-pause banner (`Confirm & Continue`, `Provide Demonstration (/collect)`, `Stop Run`), and Module 7 explanation box.
2. **Data Collection (`/collect`)**: Top local-storage privacy banner with anonymous random `writer_id` and mandatory `I agree` checkbox. Tab 1 steps through 20 situation prompts (no intent names) and appends anonymous entries to `data/collected/commands.jsonl`. Tab 2 provides a `360×360` black-ink sketch pad saved as `digital_<writer_id>_<ts>.png` labelled `"digital, <writer_id>"`.

## What Is Synthetic vs Real

| Component | Status | Notes |
|---|---|---|
| Vision CNN (`vision-freeze-1` `cnn_seed0`) | **trained on synthetic sketches, not real handwriting** | Trained on macOS synthetic fonts; no real photographed sheets processed yet. |
| NLU (`demo_tfidf_char_logreg.joblib`) | **prototype parser, trained on synthetic commands** | Keeps the v1 char TF-IDF model (small `42 KB` offline artifact, low RSS `< 0.5 GB`, zero transformer download, and no pairwise NLU v2 test difference is distinguishable at `G=7` families). Replacing it requires a writer-disjoint test set of **`>= 150` human-written commands from `>= 6` writers** demonstrating a clear improvement. |
| Policy (`bc_n1500` seed0 + `argmax+mask+no_loop` + `ens5`) | **Frozen checkpoints (SHA-256 verified at startup)** | Trained on `splits_v2/train` A\* demos; evaluated on locked `test_v2` at `protocol-final-3`. |
| Explainer (Module 7) | **Deterministic, fact-grounded (no LLM)** | `0/480` Faithfulness v2 mismatches on `splits_v2/val`. |
| `/collect` submissions | **Real human inputs (local only)** | Anonymous `writer_id`, consent required, deletable via `scripts/delete_collected_data.py`. |
