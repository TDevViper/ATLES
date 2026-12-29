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
> **Override logging:** Every `"Confirm & Continue"` click on an abstained run is appended to `data/collected/overrides.jsonl` (`timestamp_utc`, `map_source`, `map_id`, `ent_first10`, `ent_steps_used`, `threshold`).
>
> **Verified model manifest:** Startup verifies SHA-256 of all `7` demo-loaded artifacts (`5` BC policy/ensemble members, `1` vision recognizer, `1` NLU parser) against `reports/demo_model_manifest.json` and refuses to start on any mismatch.

## Endpoints

- `GET /` — main interactive grid canvas & demo UI.
- `GET /health` — runtime status, RSS (`< 4 GB`), verified SHA-256 checkpoint manifest list, model labels.
- `GET /sample_maps` — serves **only** `train`-split maps (`2`/difficulty) plus `1` fresh demo-generated map (`demo_generated_static_001`). Never serves `val`, `dev_test`, `val_b`, or `test_v2`.
- `POST /parse` — parses plain-language command text into structured `TaskConfig` + confidence + abstention flag (`requires_confirmation: true`).
- `POST /recognize` — runs frozen `vision-freeze-1` `CellSketchCNN` (`cnn_seed0/best_model.pt`, `t1=0.32015979`, constrained decoding) on a base64 PNG/JPEG grid image, returns flagged-unknown cells and A\* solvability.
- `POST /solve` — requires `task_confirmed=true`; runs frozen `bc_n1500` seed0 + `argmax+mask+no_loop` wrapper; computes `ent_first10` online on the first `<=10` visited states using the frozen 5-member `bc_n1500` ensemble. If `ent_first10 > 0.2782882208004594` (and `allow_abstained_continue=false`), **pauses** and asks for confirmation or a demonstration instead of silently continuing.
- `POST /explain` — runs deterministic Module 7 explainer on a supplied episode log.
- `GET /collect`, `GET /collect/scenarios`, `POST /collect/command`, `POST /collect/sketch` — local anonymous command & digital-sketch collector requiring explicit consent (`"I agree"`).

## UI Screenshots (Text Description)

1. **Main Demo (`/`)**: Dark-slate two-column layout. Left panel shows the `10×10` grid editor with toolbar buttons (`. Empty`, `# Wall`, `S Start`, `G Goal`, `K Key`, `D Door`, `T Trap`, `H Hazard`), hazard arrow direction selector, `TRAIN` sample map dropdown, and `Recognize Canvas (CNN)` button. Flagged-unknown cells render with red dashed borders and translucent red tint for click-to-correct editing. Right panel holds the command text box, `Parse Command`, structured `TaskConfig` dropdowns, explicit `Confirm Task` button (unlocks `Run Frozen Policy (/solve)`), status/metrics bar (`steps`, `astar`, `elapsed_ms`), ensemble `ent_first10` progress bar with white threshold tick at `0.278`, amber abstention-pause banner (`Confirm & Continue`, `Provide Demonstration (/collect)`, `Stop Run`), and Module 7 explanation box.
2. **Data Collection (`/collect`)**: Top local-storage privacy banner with anonymous random `writer_id` and mandatory `I agree` checkbox. Tab 1 steps through 20 situation prompts (no intent names) and appends anonymous entries to `data/collected/commands.jsonl`. Tab 2 provides a `360×360` black-ink sketch pad saved as `digital_<writer_id>_<ts>.png` labelled `"digital, <writer_id>"`.

## What Is Synthetic vs Real

| Component | Status | Notes |
|---|---|---|
| Vision CNN (`vision-freeze-1` `cnn_seed0`) | **trained on synthetic sketches, not real handwriting** | Trained on macOS synthetic fonts; no real photographed sheets processed yet. |
| NLU (`demo_tfidf_char_logreg.joblib`) | **prototype parser, trained on synthetic commands** | Pretrained small transformer is NOT yet evaluated. |
| Policy (`bc_n1500` seed0 + `argmax+mask+no_loop` + `ens5`) | **Frozen checkpoints (SHA-256 verified at startup)** | Trained on `splits_v2/train` A\* demos; evaluated on locked `test_v2` at `protocol-final-3`. |
| Explainer (Module 7) | **Deterministic, fact-grounded (no LLM)** | `0/480` Faithfulness v2 mismatches on `splits_v2/val`. |
| `/collect` submissions | **Real human inputs (local only)** | Anonymous `writer_id`, consent required, deletable via `scripts/delete_collected_data.py`. |
