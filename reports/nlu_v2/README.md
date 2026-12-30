# NLU v2 Benchmark Report — `synthetic templates, same author`

> **Disclosure:** ALL numbers in this directory are **`"synthetic templates, same author"`**.
> `data/collected/commands.jsonl` currently has **0 commands from 0 writers** (below the
> `>= 150` commands from `>= 6` writers threshold required for a writer-disjoint human test).
> **Do not draw any conclusions about real-world NLU quality from these results.**

## Headline Takeaways (`synthetic templates, same author`)

- **Headline intervals are family-cluster (`G=7`) and template-cluster (`G=42`/`66`) 95%
  bootstraps (`2,000` resamples):** `val` and `test` contain only **`G=7` held-out template
  families** (`1` per intent). **`negation` has only `1` `family_id` (`negation_heldout`)**, so
  whole-family resampling on `negation` is degenerate (`G=1`, `[mean, mean]`); `intent`-clustered
  (`G=6`) and unique-item (`G=66`) intervals are shown instead.
- **No pairwise difference on `test` is distinguishable:** Under whole-family cluster bootstrap
  (`G=7`), all five paired 95% CIs on `test` include zero.
- **Near-domain OOS (`n=20`) fails on raw `in_scope`; the confirm step is the real protection:**
  All models falsely mark `60%–85%` of near-domain UI/query/edit commands as `in_scope=true`.
  Gating behind the `val`-tuned confirm threshold catches `100%` for TF-IDF models (`0/20`
  auto-accepted, at low coverage) and `95%` for MiniLM models (`1/20` auto-accepted).
- **Redundant field:** `terminate_on_trap` is 100% tied to `avoid_traps` in every split, so the
  table below reports both 5-field exact match and 4-field exact match (excluding the redundant
  head) side by side.
- **Best point estimate & demo mismatch:** Frozen `minilm_emb_logreg` has the highest point
  estimate (`0.8762` test, `0.7576` negation); fine-tuning MiniLM on MPS (`0.8324` test, `0.7121`
  negation) is not clearly better. The local demo still runs the older v1 char TF-IDF parser.

## Setup & Provenance

- Original benchmark commit: `9ad5aedc40a094e10bcda1e34c94cc5f01cc57e6` (`git_dirty: false`),
  results committed at `624fae3`.
- Follow-up audit commit: `07f8822903f90458c50884abf4219c22912d2c1a` (`git_dirty: false`,
  `repro_delta_vs_624fae3 = 0.0` for all 4 model families on MPS; `peak_rss_gb = 0.967`,
  `elapsed_s = 92.48`).
- Device: `mps` (Apple M4), original run peak RSS: `0.9373 GB` (limit `10.0 GB`), wall time:
  `124.171 s`.
- Backbone: `sentence-transformers/all-MiniLM-L6-v2` (cached locally).
- Pinned versions (`requirements-nlu.txt`): `transformers==5.27.1`, `sentence-transformers==6.3.0`,
  `tokenizers==0.23.3`, `huggingface-hub==2.8.0`, `safetensors==0.8.0`.
- Other versions: `python 3.11.18`, `torch 2.16.0`, `sklearn 1.9.1`, `macOS-15.8.1-arm64-arm-64bit`.
- Dataset (`src/atlas/nlu/dataset_v2.py`): 7 intents × (30 train templates in 5 families, 6 val
  templates in 1 held-out family, 6 test templates in 1 held-out family) = 294 unique templates,
  shared slot vocabulary across all splits. Rendered split sizes: `train=1050` (`35` families,
  `210` templates, `1007` unique normalized texts), `val=210` (`7` families, `42` templates, `202`
  unique normalized texts), `test=210` (`7` families, `42` templates, `207` unique normalized
  texts), `negation=66` (`1` family id `negation_heldout`, `66` unique items, `6` intents),
  `near_domain_oos=20` (`1` family id `near_domain_oos_heldout`, `20` unique items).
- Target (`src/atlas/nlu/structured.py`): 5 independent `TaskConfig` heads
  (`in_scope`, `ordered_goals`, `avoid_traps`, `terminate_on_trap`, `pace`).

## Audit Confirmations (Follow-Up)

- **Seed-0 lr pilot (no test/negation leakage):** In `experiments/run_nlu_v2_benchmark.py`
  lines 498–515, `_train_ft_minilm(train_s, val_s, tok, seed=0, lr=lr, device=device)` never
  received `test_s` or `neg_s`, and printed/saved zero test or negation metrics before `best_lr`
  (`2e-5`) was chosen from `lr_pilot_log` (`best_val_exact` / `best_val_loss`). No rerun was
  required for leakage; the follow-up script re-ran seeds `0–4` at fixed `lr=2e-5` and reproduced
  `624fae3` to `0.0000` on all 4 model families.
- **`key_reward` fix timing:** No test-split metric was computed before the `key_reward` fix.
  `tests/test_nlu_v2.py` caught `key_reward: 0.3 != 0.25` prior to the first benchmark execution;
  `src/atlas/nlu/structured.py` was fixed and committed in `9ad5aed` before `run_nlu_v2_benchmark.py`
  ever ran.
- **Negation family counts & overlap:** `negation` has `n=66` unique hand-written items (`66`
  `template_id`s `neg_01`..`neg_66`, `6` intents, `1` `family_id="negation_heldout"`). Overlap
  with `train`, `val`, and `test` is `0` on `family_id`, `0` on `template_id`, and `0` on normalized
  text. Because all 66 items share one `family_id`, whole-`family_id` bootstrap has `G=1`
  (degenerate `[mean, mean]`); `intent`-clustered (`G=6`) and item-level (`G=66`) intervals are
  reported alongside it.

## Exact Match — Family- and Template-Cluster Headlines (`synthetic templates, same author`)

> **Headline CIs:** Whole-family cluster bootstrap (`G=7` on `val`/`test`; degenerate `G=1` on
> `negation`, where `intent` `G=6` is shown) and template-cluster bootstrap (`G=42` on
> `val`/`test`, `G=66` unique items on `negation`), `2,000` resamples. Naive `210`-row CIs from
> `results.json` (which treat 5 slot renders per template as independent) are retained only in
> `results.json` as non-headline reference values.

| Model | Split | Exact (5) | Family CI (headline: `G=7` / `G=1` deg.) | Template CI (`G=42` / `G=66`) | Exact (4, `terminate_on_trap` tied to `avoid_traps`) |
|---|---|---:|---:|---:|---:|
| `tfidf_word_logreg` | val | 0.5810 | [0.3524, 0.7905] | [0.4381, 0.7238] | 0.5810 |
| `tfidf_word_logreg` | test | 0.6952 | [0.5048, 0.8619] | [0.5667, 0.8238] | 0.6952 |
| `tfidf_word_logreg` | negation | 0.6818 | deg (`G=1`); intent (`G=6`) [0.5147, 0.8529] | [0.5758, 0.7879] | 0.6818 |
| `tfidf_char_logreg` | val | 0.7048 | [0.4714, 0.8954] | [0.5762, 0.8286] | 0.7048 |
| `tfidf_char_logreg` | test | 0.7333 | [0.5476, 0.8905] | [0.6046, 0.8477] | 0.7333 |
| `tfidf_char_logreg` | negation | 0.6818 | deg (`G=1`); intent (`G=6`) [0.4844, 0.8750] | [0.5606, 0.7879] | 0.6818 |
| `minilm_emb_logreg` | val | 0.8429 | [0.6667, 0.9810] | [0.7381, 0.9286] | 0.8429 |
| `minilm_emb_logreg` | test | 0.8762 | [0.7999, 0.9619] | [0.7856, 0.9571] | 0.8762 |
| `minilm_emb_logreg` | negation | 0.7576 | deg (`G=1`); intent (`G=6`) [0.5303, 0.9413] | [0.6515, 0.8636] | 0.7576 |
| `finetuned_minilm_mps_mean5` | val | 0.8467 | [0.6990, 0.9552] | [0.7524, 0.9276] | 0.8524 |
| `finetuned_minilm_mps_mean5` | test | 0.8324 | [0.6952, 0.9505] | [0.7286, 0.9181] | 0.8362 |
| `finetuned_minilm_mps_mean5` | negation | 0.7121 | deg (`G=1`); intent (`G=6`) [0.4467, 0.9556] | [0.6091, 0.8030] | 0.7121 |
| `finetuned_minilm_mps_ens5_exploratory` | val | 0.8429 | [0.6476, 0.9762] | [0.7286, 0.9286] | 0.8476 |
| `finetuned_minilm_mps_ens5_exploratory` | test | 0.8381 | [0.6667, 0.9714] | [0.7286, 0.9381] | 0.8381 |
| `finetuned_minilm_mps_ens5_exploratory` | negation | 0.6970 | deg (`G=1`); intent (`G=6`) [0.3939, 0.9706] | [0.5758, 0.8030] | 0.6970 |

5-seed min/max ranges (`finetuned_minilm_mps`): `val` `0.8286–0.8667`, `test` `0.7714–0.8857`,
`negation` `0.6364–0.7727`.

### `terminate_on_trap` Redundancy

`terminate_on_trap` is **100% deterministically identical** to `avoid_traps` in every split
(zero off-diagonal entries):
- `train` (`1050`): `('false', 'false'): 150`, `('none', 'none'): 150`, `('true', 'true'): 750`
- `val` (`210`): `('false', 'false'): 30`, `('none', 'none'): 30`, `('true', 'true'): 150`
- `test` (`210`): `('false', 'false'): 30`, `('none', 'none'): 30`, `('true', 'true'): 150`
- `negation` (`66`): `('false', 'false'): 14`, `('true', 'true'): 52`
- `near_domain_oos` (`20`): `('none', 'none'): 20`

Dropping `terminate_on_trap` rescues `0` items for all three linear models on every split, `1` val
item for `ens5`, and `0–3` items per seed for `finetuned_minilm_mps` (`val` `0.8467 -> 0.8524`,
`test` `0.8324 -> 0.8362`, `negation` `0.7121 -> 0.7121`).

## Paired Differences — Family-Cluster Headline (`test`, `G=7`, `synthetic templates, same author`)

| Pair | Diff | Family CI (headline, `G=7`) | Template CI (`G=42`) | Distinguishable (`G=7`)? |
|---|---:|---:|---:|---|
| `finetuned_minilm_mean5 - minilm_emb` | -0.0438 | [-0.1324, +0.0152] | [-0.1381, +0.0495] | No |
| `finetuned_minilm_mean5 - tfidf_char` | +0.0990 | [-0.1467, +0.3057] | [-0.0305, +0.2267] | No |
| `finetuned_minilm_mean5 - tfidf_word` | +0.1371 | [-0.1352, +0.3819] | [-0.0067, +0.2743] | No |
| `minilm_emb - tfidf_char` | +0.1429 | [-0.0190, +0.2952] | [+0.0286, +0.2714] * | No |
| `tfidf_char - tfidf_word` | +0.0381 | [-0.0429, +0.1095] | [-0.0381, +0.1143] | No |

`*` marks template-cluster CI excluding zero (only `minilm_emb - tfidf_char` at `G=42`).
**No pairwise difference on `test` is distinguishable under whole-family cluster bootstrap
(`G=7`).** On `val` (`G=7`), only `finetuned_minilm_mean5 - tfidf_word` (`[+0.0647, +0.4819]`)
and `tfidf_char - tfidf_word` (`[+0.0619, +0.1952]`) exclude zero. On `negation`, all `item`
(`G=66`) CIs include zero; under `intent` (`G=6`), only `minilm_emb - tfidf_char`
(`[+0.0156, +0.1389]`) excludes zero (with `family_id` degenerate at `G=1`). Naive `210`-row
paired CIs remain in `results.json` for audit traceability only.

## Out-of-Scope Detection: Far-Domain (`n=30`) vs Near-Domain (`n=20`, `synthetic templates, same author`)

Standard test OOS items (`30` rendered rows, `29` unique texts from only `6` base templates:
laptop restart, bank balance, sourdough bread, workout plan, dark blue wallpaper, "just pick
whatever you feel like") are far-domain. The `20` added near-domain OOS items (`NEAR_DOMAIN_OOS_V2`:
pause, resume, undo, redo, `"what is the map size"`, restart episode, reset board, trap count,
save/load, wall edit, add key, move goal, animation speed, manual control, zoom door, explain
spike, steps remaining, resize grid) expose severe over-acceptance on the raw `in_scope` head —
**the confirm step (explicit confirmation + `val`-tuned confidence gate) is the real protection**
against near-domain out-of-scope inputs:

| Model | Std OOS `in_scope` reject (`n=30`) | Std false auto-acc | Near-domain `in_scope` reject (`n=20`) | Near-domain false accept (`in_scope=true`) | Near-domain false auto-acc (past `val_thr`) |
|---|---:|---:|---:|---:|---:|
| `tfidf_word_logreg` | 0.8333 (25/30) | 0.0000 (0/30) | 0.1500 (3/20) | 0.8500 (17/20) | 0.0000 (0/20, thr=0.90) |
| `tfidf_char_logreg` | 0.9000 (27/30) | 0.0000 (0/30) | 0.2500 (5/20) | 0.7500 (15/20) | 0.0000 (0/20, thr=0.95) |
| `minilm_emb_logreg` | 1.0000 (30/30) | 0.0000 (0/30) | 0.3000 (6/20) | 0.7000 (14/20) | 0.0500 (1/20, thr=0.75) |
| `finetuned_minilm_mps_mean5` | 1.0000 (1.00–1.00) | 0.0000 (0.00–0.00) | 0.3800 (0.30–0.55) | 0.6200 (0.45–0.70) | 0.0500 (0.00–0.15) |
| `finetuned_minilm_mps_ens5_exploratory` | 1.0000 (30/30) | 0.0000 (0/30) | 0.4000 (8/20) | 0.6000 (12/20) | 0.0500 (1/20, thr=0.80) |

## Confirm-Before-Run Selective Prediction (`thr` chosen on `val >= 0.95`, `synthetic templates, same author`)

`wrong_auto_acc` = fraction of WRONG parses that slipped through auto-accepted (`n_wrong_accepted / n_wrong`).

| Model | Val thr | Test cov | Test `wrong_auto_acc` | Test accepted err | Neg cov | Neg `wrong_auto_acc` | Neg accepted err |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tfidf_word_logreg` | 0.90 | 0.2667 (56/210) | 0.1406 (9/64) | 0.1607 | 0.1970 (13/66) | 0.0952 (2/21) | 0.1538 |
| `tfidf_char_logreg` | 0.95 | 0.1476 (31/210) | 0.0000 (0/56) | 0.0000 | 0.1061 (7/66) | 0.0952 (2/21) | 0.2857 |
| `minilm_emb_logreg` | 0.75 | 0.6000 (126/210) | 0.1154 (3/26) | 0.0238 | 0.6364 (42/66) | 0.3125 (5/16) | 0.1190 |
| `finetuned_minilm_mps_ens5_exploratory` | 0.80 | 0.7048 (148/210) | 0.0588 (2/34) | 0.0135 | 0.5909 (39/66) | 0.3500 (7/20) | 0.1795 |
| `finetuned_minilm_mps_mean5` | 0.88 (0.85–0.95) | 0.5295 (0.2857–0.7000) | 0.0708 (0.0000–0.2292) | 0.0192 (0.0000–0.0748) | 0.4242 (0.1818–0.5909) | 0.2704 (0.0833–0.4000) | 0.1823 (0.1538–0.2667) |

Per-seed `finetuned_minilm_mps` test coverage spans `28.6%` (`seed=0`, `thr=0.85`) to `70.0%`
(`seed=3`, `thr=0.85`), and negation coverage spans `18.2%` (`seed=4`, `thr=0.95`) to `59.1%`
(`seed=1`, `thr=0.85`).

## Limits

- **Synthetic templates, same author, no human writers:** Every split (`train`, `val`, `test`,
  `negation`, `near_domain_oos`) was written by the same author (`0` human-written commands from
  `0` writers). Do not treat these metrics as evidence of real-world NLU performance until a
  writer-disjoint test of `>= 150` commands from `>= 6` writers exists.
- **MiniLM-embedding LR is best; fine-tuning is not clearly better:** Frozen
  `all-MiniLM-L6-v2` embeddings + logistic regression (`0.8762` test, `0.7576` negation, `0.6000`
  coverage at `0.9762` accepted exact) is the strongest point estimate across splits, while
  fine-tuning MiniLM on MPS (`0.8324` test, `0.7121` negation) is not clearly better
  (`-0.0438`, CI includes zero under row, template, and family bootstraps).
- **Small number of held-out template families:** `val` and `test` have only `7` families (`1` per
  intent), and under family-cluster bootstrap (`G=7`) zero paired differences on `test` exclude
  zero. `negation` uses one `family_id` (`G=1`, degenerate) and only `6` intents.
- **Near-domain out-of-scope rejection is weak:** All models falsely mark `60%–85%` of near-domain
  UI/query/edit commands as `in_scope=true`; the confirm gate catches most of them only by
  abstaining broadly, and still auto-accepts `5%` for MiniLM-based models.
- **`terminate_on_trap` is redundant:** It is 100% identical to `avoid_traps` in the dataset.
- **Demo parser mismatch:** The local web demo (`src/atlas/api/app.py`,
  `reports/demo_model_manifest.json`) still loads the older v1 char TF-IDF model
  (`checkpoints_colab/nlu_v1/demo_tfidf_char_logreg.joblib`), **not** `minilm_emb_logreg` or any
  NLU v2 model, unless explicitly swapped in a future change.

## Files

- `summary.csv`, `typo_stress.csv`, `results.json` — unchanged original `624fae3` benchmark outputs.
- `followup.json`, `followup_summary.csv` — family-cluster bootstrap, split/redundancy audit,
  near-domain OOS detection, per-seed confirm coverage and wrong-auto-accepted metrics.
- `manifest.json` — SHA-256 hashes of all files in `reports/nlu_v2/`.
