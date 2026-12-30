# NLU v2 Benchmark Report — `synthetic templates, same author`

> **Disclosure:** ALL numbers in this directory are **`"synthetic templates, same author"`**.
> `data/collected/commands.jsonl` currently has **0 commands from 0 writers** (below the
> `>= 150` commands from `>= 6` writers threshold required for a writer-disjoint human test).
> **Do not draw any conclusions about real-world NLU quality from these results.**

## Setup & Provenance

- Git commit: `9ad5aedc40a094e10bcda1e34c94cc5f01cc57e6` (`git_dirty: false`, `0` dirty paths)
- Device: `mps` (Apple M4), peak RSS: `0.9373 GB` (limit `10.0 GB`), wall time: `124.171 s`
- Backbone: `sentence-transformers/all-MiniLM-L6-v2` (cached locally)
- Pinned versions (`requirements-nlu.txt`): `transformers==5.27.1`, `sentence-transformers==6.3.0`,
  `tokenizers==0.23.3`, `huggingface-hub==2.8.0`, `safetensors==0.8.0`
- Other versions: `python 3.11.18`, `torch 2.16.0`, `sklearn 1.9.1`, `macOS-15.8.1-arm64-arm-64bit`
- Dataset (`src/atlas/nlu/dataset_v2.py`): 7 intents × (30 train templates in 5 families, 6 val
  templates in 1 held-out family, 6 test templates in 1 held-out family) = 294 unique templates,
  shared slot vocabulary across all splits, zero family/template/text overlap.
  Rendered split sizes: `train=1050`, `val=210`, `test=210`, `negation=66`.
- Target (`src/atlas/nlu/structured.py`): 5 independent `TaskConfig` heads
  (`in_scope`, `ordered_goals`, `avoid_traps`, `terminate_on_trap`, `pace`).
- Selection discipline: `C` (`{0.3, 1.0, 3.0, 10.0}`), `lr` (`{2e-5, 5e-5}` on seed 0), early
  stopping (`patience=4`, `max_epochs=12`), and confirm-before-run `min_conf` threshold
  (lowest threshold achieving `>= 0.95` exact match on `val`) were all chosen on `val` only.
  `test` was evaluated once per final model. Seed 0 of fine-tuning was reused from the `lr=2e-5`
  pilot (`reused_from_lr_pilot=true`, so its per-loop `train_time_s` is logged as `0.0`); seeds
  1–4 took `19.3–19.5 s` each on MPS.
- Bootstrap: `2,000` item-level resamples for 95% CIs and paired differences. For
  `finetuned_minilm_mps_mean5`, `summary.csv` reports the 5-seed min/max range in
  `exact_low`/`exact_high`; item-level 95% CIs are in `results.json` (`mean5_summary`).
- Ensemble note: `finetuned_minilm_mps_ens5_exploratory` uses `5×` the parameters and is exploratory.

## Exact Match Summary (`synthetic templates, same author`)

| Model | Val (n=210) | Test (n=210) | Negation (n=66) | Tuned HP |
|---|---:|---:|---:|---|
| `tfidf_word_logreg` | 0.5810 [0.5143, 0.6476] | 0.6952 [0.6333, 0.7524] | 0.6818 [0.5606, 0.7879] | `C=10.0` |
| `tfidf_char_logreg` | 0.7048 [0.6381, 0.7667] | 0.7333 [0.6762, 0.7905] | 0.6818 [0.5606, 0.7879] | `C=10.0` |
| `minilm_emb_logreg` | 0.8429 [0.7952, 0.8905] | 0.8762 [0.8286, 0.9190] | 0.7576 [0.6515, 0.8636] | `C=3.0` |
| `finetuned_minilm_mps_mean5` | 0.8467 (seed range 0.8286–0.8667; item CI [0.8076, 0.8848]) | 0.8324 (seed range 0.7714–0.8857; item CI [0.7886, 0.8743]) | 0.7121 (seed range 0.6364–0.7727; item CI [0.6091, 0.8061]) | `lr=2e-5` |
| `finetuned_minilm_mps_ens5_exploratory` | 0.8429 [0.7905, 0.8905] | 0.8381 [0.7857, 0.8857] | 0.6970 [0.5909, 0.8030] | `lr=2e-5, 5x params` |

Per-field accuracies on `test` (`n=210`, `synthetic templates, same author`):
- `in_scope`: 0.9762 (`tfidf_word`), 0.9857 (`tfidf_char`), 1.0000 (`minilm_emb`, `ft_mean5`, `ens5`)
- `ordered_goals`: 0.9190 (`tfidf_word`), 0.9524 (`tfidf_char`), 0.9905 (`minilm_emb`), 0.9829 (`ft_mean5`), 0.9857 (`ens5`)
- `avoid_traps`: 0.9429 (`tfidf_word`), 0.9286 (`tfidf_char`), 0.9476 (`minilm_emb`), 0.9438 (`ft_mean5`), 0.9524 (`ens5`)
- `terminate_on_trap`: 0.9429 (`tfidf_word`), 0.9286 (`tfidf_char`), 0.9476 (`minilm_emb`), 0.9429 (`ft_mean5`), 0.9524 (`ens5`)
- `pace`: 0.8143 (`tfidf_word`), 0.8429 (`tfidf_char`), 0.9381 (`minilm_emb`), 0.9095 (`ft_mean5`), 0.9000 (`ens5`)

## Paired Item-Level Bootstrap Differences (`synthetic templates, same author`)

- **Test exact match (`n=210`):**
  - `finetuned_minilm_mean5 - minilm_emb`: `-0.0438 [-0.0971, +0.0067]` (`excl_zero: false`, no clear difference)
  - `finetuned_minilm_mean5 - tfidf_char`: `+0.0990 [+0.0410, +0.1600]` (`excl_zero: true`)
  - `finetuned_minilm_mean5 - tfidf_word`: `+0.1371 [+0.0714, +0.2105]` (`excl_zero: true`)
  - `minilm_emb - tfidf_char`: `+0.1429 [+0.0810, +0.2095]` (`excl_zero: true`)
  - `tfidf_char - tfidf_word`: `+0.0381 [0.0000, +0.0762]` (`excl_zero: false`, no clear difference)
- **Negation exact match (`n=66`):**
  - All five paired 95% CIs include zero (`excl_zero: false`, no clear difference on any pair).

## Typo Stress on Test (`5` draws per level, `synthetic templates, same author`)

| Model | 0 typos | 1 typo (min–max) | 2 typos (min–max) |
|---|---:|---:|---:|
| `tfidf_word_logreg` | 0.6952 | 0.6657 (0.5714–0.7333) | 0.6638 (0.5571–0.7429) |
| `tfidf_char_logreg` | 0.7333 | 0.7371 (0.7000–0.7762) | 0.7238 (0.6381–0.7524) |
| `minilm_emb_logreg` | 0.8762 | 0.8029 (0.7095–0.8905) | 0.7714 (0.6143–0.8857) |
| `finetuned_minilm_mps_mean5` | 0.8324 (0.7714–0.8857) | 0.8051 (0.7695–0.8352) | 0.7971 (0.7305–0.8314) |

## Confirm-Before-Run Selective Prediction (`thr` chosen on `val >= 0.95`, `synthetic templates, same author`)

| Model | Val thr | Test cov | Test accepted exact | Test rejected exact | Neg cov | Neg accepted exact |
|---|---:|---:|---:|---:|---:|---:|
| `tfidf_word_logreg` | 0.90 | 0.2667 (56/210) | 0.8393 | 0.6429 | 0.1970 (13/66) | 0.8462 |
| `tfidf_char_logreg` | 0.95 | 0.1476 (31/210) | 1.0000 | 0.6872 | 0.1061 (7/66) | 0.7143 |
| `minilm_emb_logreg` | 0.75 | 0.6000 (126/210) | 0.9762 | 0.7262 | 0.6364 (42/66) | 0.8810 |
| `finetuned_minilm_mps_mean5` | 0.88 (mean) | 0.5295 | 0.9808 | — | 0.4242 | 0.8177 |
| `finetuned_minilm_mps_ens5_exploratory` | 0.80 | 0.7048 (148/210) | 0.9865 | 0.4839 | 0.5909 (39/66) | 0.8205 |

Note: On `negation`, accepted exact match drops substantially below `0.95` for every model,
reinforcing that confirm-before-run thresholds fit on template `val` do not guarantee `0.95`
precision on shifted phrasings.

## Files

- `summary.csv` — exact match, per-field accuracy, and confirm-threshold metrics.
- `typo_stress.csv` — 0/1/2-typo stress test summary across 5 draws.
- `results.json` — full provenance, CIs, per-seed logs, val confirm curves, paired diffs.
- `manifest.json` — SHA-256 hashes of all files in `reports/nlu_v2/`.
