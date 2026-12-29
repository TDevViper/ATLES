# Module 2: NLU Benchmark Report (v1)

> [!IMPORTANT]
> **Data & Model Disclosures**
> - `val` (`n=350`) is **template-disjoint** from `train` (`n=1,260`), so `val` is OOD-like (not IID).
> - `test_ood` (`n=105`, including `19` negation/hard items and `15` `out_of_scope`) was **written by the same author as the templates**.
> - **No human-written commands exist yet.**
> - `tiny_scratch_transformer` (`79,175` params, `vocab=158`) is a small Transformer trained **from scratch on CPU**. **The blueprint's pretrained small transformer is NOT yet evaluated.**
> - `keyword_rule` is **author-written rules, vocabulary overlaps eval, not a fair baseline**, and is **excluded from headline comparisons**.
> - *(Vision status note for cross-module honesty: Module 1 vision results at `vision-freeze-1` are labelled `"synthetic, same renderer; real-photo test pending"`.)*

## Headline Comparisons (ML models only)

Source: `reports/nlu_v1/summary.csv` and `reports/nlu_v1/results.json` (regenerated after Block 1 rename; benchmark commit recorded in `results.json`).

| Model | Split | Accuracy | 95% CI / 5-seed range | Macro-F1 | Hard (`n=19`) | OOS AUROC | OOS FAR |
|---|---|---:|---:|---:|---:|---:|---:|
| `tfidf_word_logreg` | `val` | `0.5200` | `[0.4657, 0.5743]` | `0.4981` | — | `0.9787` | `0.1200` |
| `tfidf_char_logreg` | `val` | `0.4514` | `[0.3943, 0.5029]` | `0.4056` | — | `0.9333` | `0.0000` |
| `tiny_scratch_transformer_mean5` | `val` | `0.4389` | `[0.3743–0.4829]` *(5-seed range)* | `0.3903` | — | `0.9791` | `0.2520` |
| `tfidf_word_logreg` | `test_ood` | `0.5048` | `[0.4095, 0.6000]` | `0.5052` | `0.4211` | `0.8770` | `0.2667` |
| `tfidf_char_logreg` | `test_ood` | `0.5524` | `[0.4571, 0.6476]` | `0.5451` | `0.3684` | `0.9778` | `0.0667` |
| `tiny_scratch_transformer_mean5` | `test_ood` | `0.4133` | `[0.3714–0.4476]` *(5-seed range)* | `0.3659` | `0.4211` | `0.9332` | `0.3867` |

Exploratory (not headline, 5× parameters): `tiny_scratch_transformer_ens5_exploratory` reached `0.6143` on `val` and `0.5333` on `test_ood`.

## Non-Headline Diagnostic (Excluded from Headline Comparisons)

- `keyword_rule` *(author-written rules, vocabulary overlaps eval, not a fair baseline)*: `val=0.7600`, `test_ood=0.6762`, `hard=0.4737`, `reach_goal_ignore_traps=0.1333`. Recorded in `results.json` under `non_headline_baselines` and flagged `is_headline=false` in `summary.csv`.
