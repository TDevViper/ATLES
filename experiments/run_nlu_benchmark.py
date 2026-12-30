"""Benchmark Module 2 (NLU) on strictly template-disjoint splits + OOD paraphrases.

Honesty disclosures baked into outputs:
  - `val` is template-disjoint from `train` (so `val` is OOD-like, not IID).
  - `test_ood` was written by the same author as the templates; no human-written commands exist yet.
  - `tiny_scratch_transformer` (~79K params at vocab=158) is trained FROM SCRATCH on CPU.
    The blueprint's pretrained small transformer is NOT yet evaluated.
  - `keyword_rule`: author-written rules, vocabulary overlaps eval, not a fair baseline;
    excluded from headline comparisons.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import sklearn
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from atlas.nlu import (
    INTENT_NAMES,
    INTENT_TO_ID,
    NUM_INTENTS,
    KeywordRuleBaseline,
    NLUSample,
    TfidfLogRegBaseline,
    build_nlu_splits,
    inject_char_typos,
    intent_to_task_config,
    predict_scratch_transformer_proba,
    train_tiny_scratch_transformer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "reports" / "nlu_v1"
CKPT_DIR = REPO_ROOT / "checkpoints_colab" / "nlu_v1"
MAX_RSS_GB = 10.0
N_BOOTSTRAP = 2000
SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 25
BATCH_SIZE = 64
LR = 2e-3
TYPO_LEVELS = (0, 1, 2)
TYPO_DRAWS = 5


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance() -> dict[str, Any]:
    """Return live HEAD commit SHA and working-tree dirty state at run time."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    try:
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        ).splitlines()
        dirty = len(porcelain) > 0
        dirty_paths = porcelain[:50]
    except Exception:
        dirty = None
        dirty_paths = []
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_dirty_count": len(porcelain) if dirty is not None else None,
        "git_dirty_paths": dirty_paths,
    }


def _check_mem(label: str) -> float:
    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    if rss_gb > MAX_RSS_GB:
        raise MemoryError(f"RSS {rss_gb:.2f} GB exceeded {MAX_RSS_GB:.1f} GB at {label}")
    return rss_gb


def _bootstrap_ci_acc_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 2026,
) -> dict[str, tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc = float((y_true == y_pred).mean())
    mf1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_INTENTS)), average="macro"))
    accs = np.empty(n_bootstrap, dtype=np.float64)
    f1s = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        accs[i] = (yt == yp).mean()
        f1s[i] = f1_score(yt, yp, labels=list(range(NUM_INTENTS)), average="macro", zero_division=0)
    return {
        "accuracy": (acc, float(np.quantile(accs, 0.025)), float(np.quantile(accs, 0.975))),
        "macro_f1": (mf1, float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))),
    }


def _paired_bootstrap_diff(
    score_a: np.ndarray,
    score_b: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diff_vec = score_a.astype(np.float64) - score_b.astype(np.float64)
    mean_diff = float(diff_vec.mean())
    n = len(diff_vec)
    boots = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boots[i] = diff_vec[idx].mean()
    return {
        "diff": mean_diff,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def _task_config_exact_match(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matches = [
        intent_to_task_config(INTENT_NAMES[int(pt)]) == intent_to_task_config(INTENT_NAMES[int(gt)])
        for gt, pt in zip(y_true, y_pred, strict=True)
    ]
    return float(np.mean(matches))


def _evaluate_split(
    samples: list[NLUSample],
    probs: np.ndarray,
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    y_true = np.array([s.label for s in samples], dtype=np.int64)
    y_pred = probs.argmax(axis=1).astype(np.int64)
    cis = _bootstrap_ci_acc_f1(y_true, y_pred, seed=seed)

    oos_id = INTENT_TO_ID["out_of_scope"]
    is_oos = (y_true == oos_id).astype(np.int64)
    oos_prob = probs[:, oos_id]
    oos_auroc = float(roc_auc_score(is_oos, oos_prob))
    oos_mask = is_oos == 1
    in_mask = is_oos == 0
    oos_far = float((y_pred[oos_mask] != oos_id).mean())
    in_frr = float((y_pred[in_mask] == oos_id).mean())

    hard_idx = np.array([i for i, s in enumerate(samples) if s.is_hard], dtype=np.int64)
    hard_acc = float((y_true[hard_idx] == y_pred[hard_idx]).mean()) if len(hard_idx) else None

    per_intent_acc: dict[str, float] = {}
    for idx, name in enumerate(INTENT_NAMES):
        m = y_true == idx
        per_intent_acc[name] = float((y_pred[m] == idx).mean())

    errors = [
        {
            "template_id": samples[i].template_id,
            "text": samples[i].text,
            "gold": samples[i].intent,
            "pred": INTENT_NAMES[int(y_pred[i])],
            "pred_conf": round(float(probs[i, y_pred[i]]), 4),
            "gold_prob": round(float(probs[i, y_true[i]]), 4),
            "is_hard": samples[i].is_hard,
        }
        for i in range(len(samples))
        if y_pred[i] != y_true[i]
    ]

    return {
        "n": len(samples),
        "accuracy": cis["accuracy"][0],
        "accuracy_ci": [cis["accuracy"][1], cis["accuracy"][2]],
        "macro_f1": cis["macro_f1"][0],
        "macro_f1_ci": [cis["macro_f1"][1], cis["macro_f1"][2]],
        "task_config_exact_match": _task_config_exact_match(y_true, y_pred),
        "n_hard": int(len(hard_idx)),
        "hard_subset_accuracy": hard_acc,
        "n_oos": int(oos_mask.sum()),
        "oos_auroc": oos_auroc,
        "oos_false_accept_rate": oos_far,
        "in_scope_false_reject_rate": in_frr,
        "per_intent_accuracy": per_intent_acc,
        "n_errors": len(errors),
        "errors": errors,
        "correct_vec": (y_pred == y_true).astype(np.float64),
        "y_pred": y_pred,
    }


def _write_confusion_csv(path: Path, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_INTENTS)))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gold\\pred", *INTENT_NAMES])
        for i, name in enumerate(INTENT_NAMES):
            w.writerow([name, *cm[i].tolist()])


def _strip_private(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("correct_vec", "y_pred", "errors")}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    train, val, test_ood = build_nlu_splits(seed=42)
    tr_x = [s.text for s in train]
    tr_y = np.array([s.label for s in train], dtype=np.int64)
    va_x = [s.text for s in val]
    va_y = np.array([s.label for s in val], dtype=np.int64)
    oo_x = [s.text for s in test_ood]
    oo_y = np.array([s.label for s in test_ood], dtype=np.int64)

    peak_rss_gb = _check_mem("after_dataset_build")

    # 1. Keyword rule baseline
    rule = KeywordRuleBaseline()
    rule_va_p = rule.predict_proba(va_x)
    rule_oo_p = rule.predict_proba(oo_x)

    # 2. TF-IDF word (1-2) + LogReg
    tfidf_word = TfidfLogRegBaseline(analyzer="word", ngram_range=(1, 2), C=3.0, seed=0).fit(
        tr_x, tr_y
    )
    tw_va_p = tfidf_word.predict_proba(va_x)
    tw_oo_p = tfidf_word.predict_proba(oo_x)

    # 3. TF-IDF char_wb (3-5) + LogReg
    tfidf_char = TfidfLogRegBaseline(analyzer="char_wb", ngram_range=(3, 5), C=3.0, seed=0).fit(
        tr_x, tr_y
    )
    tc_va_p = tfidf_char.predict_proba(va_x)
    tc_oo_p = tfidf_char.predict_proba(oo_x)

    peak_rss_gb = max(peak_rss_gb, _check_mem("after_baselines"))

    # 4. tiny_scratch_transformer (from scratch, 5 seeds on CPU; NOT pretrained transformer)
    tx_models = []
    tx_va_probs: list[np.ndarray] = []
    tx_oo_probs: list[np.ndarray] = []
    tx_train_infos: list[dict[str, Any]] = []
    ckpt_paths: list[Path] = []
    for seed in SEEDS:
        ts = time.perf_counter()
        model, vocab, info = train_tiny_scratch_transformer(
            tr_x,
            tr_y,
            va_x,
            va_y,
            seed=seed,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LR,
            device="cpu",
        )
        info["train_time_s"] = round(time.perf_counter() - ts, 3)
        ckpt_path = CKPT_DIR / f"tiny_scratch_transformer_seed{seed}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "vocab_stoi": vocab.stoi,
                "max_len": vocab.max_len,
                "config": {
                    "model_name": "tiny_scratch_transformer",
                    "seed": seed,
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "d_model": 64,
                    "nhead": 4,
                    "num_layers": 2,
                    "dim_ff": 128,
                    "dropout": 0.2,
                },
                "train_info": info,
            },
            ckpt_path,
        )
        ckpt_paths.append(ckpt_path)
        tx_models.append((model, vocab))
        tx_va_probs.append(predict_scratch_transformer_proba(model, vocab, va_x, device="cpu"))
        tx_oo_probs.append(predict_scratch_transformer_proba(model, vocab, oo_x, device="cpu"))
        tx_train_infos.append(info)
        peak_rss_gb = max(peak_rss_gb, _check_mem(f"after_tx_seed{seed}"))

    # Evaluate val & test_ood
    evals: dict[str, dict[str, Any]] = {
        "keyword_rule": {
            "val": _evaluate_split(val, rule_va_p, seed=2026),
            "test_ood": _evaluate_split(test_ood, rule_oo_p, seed=2027),
        },
        "tfidf_word_logreg": {
            "val": _evaluate_split(val, tw_va_p, seed=2026),
            "test_ood": _evaluate_split(test_ood, tw_oo_p, seed=2027),
        },
        "tfidf_char_logreg": {
            "val": _evaluate_split(val, tc_va_p, seed=2026),
            "test_ood": _evaluate_split(test_ood, tc_oo_p, seed=2027),
        },
    }

    tx_seed_evals: list[dict[str, Any]] = []
    for s_idx, seed in enumerate(SEEDS):
        tx_seed_evals.append(
            {
                "seed": seed,
                "train_info": tx_train_infos[s_idx],
                "val": _evaluate_split(val, tx_va_probs[s_idx], seed=2026),
                "test_ood": _evaluate_split(test_ood, tx_oo_probs[s_idx], seed=2027),
            }
        )

    # Also compute mean-seed probability ensemble (exploratory, 5x params)
    tx_ens_va_p = np.mean(np.stack(tx_va_probs, axis=0), axis=0)
    tx_ens_oo_p = np.mean(np.stack(tx_oo_probs, axis=0), axis=0)
    tx_ens_eval = {
        "val": _evaluate_split(val, tx_ens_va_p, seed=2026),
        "test_ood": _evaluate_split(test_ood, tx_ens_oo_p, seed=2027),
    }

    # Per-sample mean correctness across the 5 individual Transformer seeds
    tx_va_mean_correct = np.mean(
        np.stack([se["val"]["correct_vec"] for se in tx_seed_evals], axis=0), axis=0
    )
    tx_oo_mean_correct = np.mean(
        np.stack([se["test_ood"]["correct_vec"] for se in tx_seed_evals], axis=0), axis=0
    )

    paired_diffs = {
        "val": {
            "tfidf_char_minus_tfidf_word": _paired_bootstrap_diff(
                evals["tfidf_char_logreg"]["val"]["correct_vec"],
                evals["tfidf_word_logreg"]["val"]["correct_vec"],
                seed=3001,
            ),
            "tiny_scratch_transformer_mean5_minus_tfidf_word": _paired_bootstrap_diff(
                tx_va_mean_correct,
                evals["tfidf_word_logreg"]["val"]["correct_vec"],
                seed=3002,
            ),
            "tiny_scratch_transformer_mean5_minus_tfidf_char": _paired_bootstrap_diff(
                tx_va_mean_correct,
                evals["tfidf_char_logreg"]["val"]["correct_vec"],
                seed=3003,
            ),
            "tiny_scratch_transformer_s0_minus_tfidf_word": _paired_bootstrap_diff(
                tx_seed_evals[0]["val"]["correct_vec"],
                evals["tfidf_word_logreg"]["val"]["correct_vec"],
                seed=3004,
            ),
        },
        "test_ood": {
            "tfidf_char_minus_tfidf_word": _paired_bootstrap_diff(
                evals["tfidf_char_logreg"]["test_ood"]["correct_vec"],
                evals["tfidf_word_logreg"]["test_ood"]["correct_vec"],
                seed=3011,
            ),
            "tiny_scratch_transformer_mean5_minus_tfidf_word": _paired_bootstrap_diff(
                tx_oo_mean_correct,
                evals["tfidf_word_logreg"]["test_ood"]["correct_vec"],
                seed=3012,
            ),
            "tiny_scratch_transformer_mean5_minus_tfidf_char": _paired_bootstrap_diff(
                tx_oo_mean_correct,
                evals["tfidf_char_logreg"]["test_ood"]["correct_vec"],
                seed=3013,
            ),
            "tiny_scratch_transformer_s0_minus_tfidf_word": _paired_bootstrap_diff(
                tx_seed_evals[0]["test_ood"]["correct_vec"],
                evals["tfidf_word_logreg"]["test_ood"]["correct_vec"],
                seed=3014,
            ),
        },
    }

    # Typo robustness stress test on test_ood (0, 1, 2 char typos x 5 draws)
    typo_rows: list[dict[str, Any]] = []
    for n_typos in TYPO_LEVELS:
        draw_texts = []
        for draw in range(TYPO_DRAWS):
            rng = np.random.default_rng(1000 + n_typos * 100 + draw)
            draw_texts.append([inject_char_typos(t, n_typos, rng) for t in oo_x])

        def _score_draws(
            fn: Any,
            texts_by_draw: list[list[str]] = draw_texts,
        ) -> tuple[float, float, float, float]:
            accs, f1s = [], []
            for dt in texts_by_draw:
                preds = fn(dt)
                accs.append(float((preds == oo_y).mean()))
                f1s.append(
                    float(
                        f1_score(
                            oo_y,
                            preds,
                            labels=list(range(NUM_INTENTS)),
                            average="macro",
                            zero_division=0,
                        )
                    )
                )
            return (
                float(np.mean(accs)),
                float(np.min(accs)),
                float(np.max(accs)),
                float(np.mean(f1s)),
            )

        for name, is_headline, fn in (
            ("tfidf_word_logreg", True, tfidf_word.predict),
            ("tfidf_char_logreg", True, tfidf_char.predict),
            ("keyword_rule", False, rule.predict),
        ):
            acc_m, acc_lo, acc_hi, f1_m = _score_draws(fn)
            typo_rows.append(
                {
                    "model": name,
                    "is_headline": str(is_headline).lower(),
                    "n_typos": n_typos,
                    "n_draws": TYPO_DRAWS,
                    "acc_mean": round(acc_m, 4),
                    "acc_min": round(acc_lo, 4),
                    "acc_max": round(acc_hi, 4),
                    "macro_f1_mean": round(f1_m, 4),
                }
            )

        tx_accs, tx_f1s = [], []
        for model, vocab in tx_models:
            acc_m, _, _, f1_m = _score_draws(
                lambda dt, m=model, v=vocab: predict_scratch_transformer_proba(
                    m, v, dt, device="cpu"
                ).argmax(axis=1)
            )
            tx_accs.append(acc_m)
            tx_f1s.append(f1_m)
        typo_rows.append(
            {
                "model": "tiny_scratch_transformer_mean5",
                "is_headline": "true",
                "n_typos": n_typos,
                "n_draws": TYPO_DRAWS,
                "acc_mean": round(float(np.mean(tx_accs)), 4),
                "acc_min": round(float(np.min(tx_accs)), 4),
                "acc_max": round(float(np.max(tx_accs)), 4),
                "macro_f1_mean": round(float(np.mean(tx_f1s)), 4),
            }
        )

    # Save confusion matrices
    _write_confusion_csv(
        OUT_DIR / "test_ood_confusion_tiny_scratch_transformer_s0.csv",
        oo_y,
        tx_seed_evals[0]["test_ood"]["y_pred"],
    )
    _write_confusion_csv(
        OUT_DIR / "test_ood_confusion_tfidf_char.csv",
        oo_y,
        evals["tfidf_char_logreg"]["test_ood"]["y_pred"],
    )

    # Save summary.csv
    summary_path = OUT_DIR / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "model",
            "is_headline",
            "split",
            "n",
            "accuracy",
            "acc_ci_low",
            "acc_ci_high",
            "macro_f1",
            "f1_ci_low",
            "f1_ci_high",
            "task_config_exact",
            "hard_acc",
            "n_hard",
            "oos_auroc",
            "oos_far",
            "in_scope_frr",
            "notes",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for mname, is_headline, note in (
            ("tfidf_word_logreg", True, "TF-IDF word (1-2) + LogReg C=3.0"),
            ("tfidf_char_logreg", True, "TF-IDF char_wb (3-5) + LogReg C=3.0"),
            (
                "keyword_rule",
                False,
                "author-written rules, vocabulary overlaps eval, not a fair baseline",
            ),
        ):
            for sp in ("val", "test_ood"):
                r = evals[mname][sp]
                w.writerow(
                    {
                        "model": mname,
                        "is_headline": str(is_headline).lower(),
                        "split": sp,
                        "n": r["n"],
                        "accuracy": f"{r['accuracy']:.4f}",
                        "acc_ci_low": f"{r['accuracy_ci'][0]:.4f}",
                        "acc_ci_high": f"{r['accuracy_ci'][1]:.4f}",
                        "macro_f1": f"{r['macro_f1']:.4f}",
                        "f1_ci_low": f"{r['macro_f1_ci'][0]:.4f}",
                        "f1_ci_high": f"{r['macro_f1_ci'][1]:.4f}",
                        "task_config_exact": f"{r['task_config_exact_match']:.4f}",
                        "hard_acc": ""
                        if r["hard_subset_accuracy"] is None
                        else f"{r['hard_subset_accuracy']:.4f}",
                        "n_hard": r["n_hard"],
                        "oos_auroc": f"{r['oos_auroc']:.4f}",
                        "oos_far": f"{r['oos_false_accept_rate']:.4f}",
                        "in_scope_frr": f"{r['in_scope_false_reject_rate']:.4f}",
                        "notes": note,
                    }
                )
        for sp in ("val", "test_ood"):
            accs = [se[sp]["accuracy"] for se in tx_seed_evals]
            f1s = [se[sp]["macro_f1"] for se in tx_seed_evals]
            tces = [se[sp]["task_config_exact_match"] for se in tx_seed_evals]
            aurocs = [se[sp]["oos_auroc"] for se in tx_seed_evals]
            fars = [se[sp]["oos_false_accept_rate"] for se in tx_seed_evals]
            frrs = [se[sp]["in_scope_false_reject_rate"] for se in tx_seed_evals]
            hards = [se[sp]["hard_subset_accuracy"] for se in tx_seed_evals]
            w.writerow(
                {
                    "model": "tiny_scratch_transformer_mean5",
                    "is_headline": "true",
                    "split": sp,
                    "n": tx_seed_evals[0][sp]["n"],
                    "accuracy": f"{np.mean(accs):.4f}",
                    "acc_ci_low": f"{np.min(accs):.4f}",
                    "acc_ci_high": f"{np.max(accs):.4f}",
                    "macro_f1": f"{np.mean(f1s):.4f}",
                    "f1_ci_low": f"{np.min(f1s):.4f}",
                    "f1_ci_high": f"{np.max(f1s):.4f}",
                    "task_config_exact": f"{np.mean(tces):.4f}",
                    "hard_acc": ""
                    if hards[0] is None
                    else f"{np.mean([h for h in hards if h is not None]):.4f}",
                    "n_hard": tx_seed_evals[0][sp]["n_hard"],
                    "oos_auroc": f"{np.mean(aurocs):.4f}",
                    "oos_far": f"{np.mean(fars):.4f}",
                    "in_scope_frr": f"{np.mean(frrs):.4f}",
                    "notes": (
                        "from-scratch ~79K-param encoder (blueprint pretrained small transformer "
                        "NOT yet evaluated); low/high cols = 5-seed min/max"
                    ),
                }
            )
            r = tx_ens_eval[sp]
            w.writerow(
                {
                    "model": "tiny_scratch_transformer_ens5_exploratory",
                    "is_headline": "false",
                    "split": sp,
                    "n": r["n"],
                    "accuracy": f"{r['accuracy']:.4f}",
                    "acc_ci_low": f"{r['accuracy_ci'][0]:.4f}",
                    "acc_ci_high": f"{r['accuracy_ci'][1]:.4f}",
                    "macro_f1": f"{r['macro_f1']:.4f}",
                    "f1_ci_low": f"{r['macro_f1_ci'][0]:.4f}",
                    "f1_ci_high": f"{r['macro_f1_ci'][1]:.4f}",
                    "task_config_exact": f"{r['task_config_exact_match']:.4f}",
                    "hard_acc": ""
                    if r["hard_subset_accuracy"] is None
                    else f"{r['hard_subset_accuracy']:.4f}",
                    "n_hard": r["n_hard"],
                    "oos_auroc": f"{r['oos_auroc']:.4f}",
                    "oos_far": f"{r['oos_false_accept_rate']:.4f}",
                    "in_scope_frr": f"{r['in_scope_false_reject_rate']:.4f}",
                    "notes": (
                        "exploratory 5-seed prob avg of tiny_scratch_transformer (5x params); "
                        "CI = 2000-resample bootstrap"
                    ),
                }
            )

    # Save typo_stress.csv
    typo_path = OUT_DIR / "typo_stress.csv"
    with typo_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "is_headline",
                "n_typos",
                "n_draws",
                "acc_mean",
                "acc_min",
                "acc_max",
                "macro_f1_mean",
            ],
        )
        w.writeheader()
        w.writerows(typo_rows)

    # Save test_ood_errors.json
    errors_payload = {
        "label": (
            "val is template-disjoint (OOD-like); test_ood was written by the same author as "
            "the templates; no human-written commands exist yet"
        ),
        "non_headline_keyword_rule": evals["keyword_rule"]["test_ood"]["errors"],
        "tfidf_word_logreg": evals["tfidf_word_logreg"]["test_ood"]["errors"],
        "tfidf_char_logreg": evals["tfidf_char_logreg"]["test_ood"]["errors"],
        "tiny_scratch_transformer_seed0": tx_seed_evals[0]["test_ood"]["errors"],
        "tiny_scratch_transformer_ens5_exploratory": tx_ens_eval["test_ood"]["errors"],
    }
    (OUT_DIR / "test_ood_errors.json").write_text(
        json.dumps(errors_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Build results.json
    peak_rss_gb = max(peak_rss_gb, _check_mem("before_write"))
    git_prov = _git_provenance()
    results = {
        "data_label": (
            "val is template-disjoint (OOD-like); test_ood was written by the same author as "
            "the templates; no human-written commands exist yet"
        ),
        "model_disclosure": (
            "tiny_scratch_transformer is trained FROM SCRATCH on CPU "
            f"({tx_train_infos[0]['n_params']} params). The blueprint's pretrained small "
            "transformer is NOT yet evaluated (`transformers` is not installed offline in "
            "`.venv/`). keyword_rule: author-written rules, vocabulary overlaps eval, not a "
            "fair baseline (excluded from headline comparisons)."
        ),
        "provenance": {
            "git_commit": git_prov["git_commit"],
            "git_dirty": git_prov["git_dirty"],
            "git_dirty_count": git_prov["git_dirty_count"],
            "git_dirty_paths": git_prov["git_dirty_paths"],
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "device": "cpu",
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "n_bootstrap": N_BOOTSTRAP,
            "split_sizes": {"train": len(train), "val": len(val), "test_ood": len(test_ood)},
            "peak_rss_gb": round(peak_rss_gb, 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        "headline_baselines": {
            mname: {sp: _strip_private(evals[mname][sp]) for sp in ("val", "test_ood")}
            for mname in ("tfidf_word_logreg", "tfidf_char_logreg")
        },
        "non_headline_baselines": {
            "keyword_rule": {
                "disclosure": (
                    "author-written rules, vocabulary overlaps eval, not a fair baseline"
                ),
                "val": _strip_private(evals["keyword_rule"]["val"]),
                "test_ood": _strip_private(evals["keyword_rule"]["test_ood"]),
            }
        },
        "tiny_scratch_transformer": {
            "n_params_seed0": tx_train_infos[0]["n_params"],
            "vocab_size": tx_train_infos[0]["vocab_size"],
            "per_seed": [
                {
                    "seed": se["seed"],
                    "train_info": se["train_info"],
                    "val": _strip_private(se["val"]),
                    "test_ood": _strip_private(se["test_ood"]),
                }
                for se in tx_seed_evals
            ],
            "mean5_summary": {
                sp: {
                    "accuracy_mean": float(np.mean([se[sp]["accuracy"] for se in tx_seed_evals])),
                    "accuracy_min": float(np.min([se[sp]["accuracy"] for se in tx_seed_evals])),
                    "accuracy_max": float(np.max([se[sp]["accuracy"] for se in tx_seed_evals])),
                    "macro_f1_mean": float(np.mean([se[sp]["macro_f1"] for se in tx_seed_evals])),
                    "macro_f1_min": float(np.min([se[sp]["macro_f1"] for se in tx_seed_evals])),
                    "macro_f1_max": float(np.max([se[sp]["macro_f1"] for se in tx_seed_evals])),
                    "hard_acc_mean": None
                    if tx_seed_evals[0][sp]["hard_subset_accuracy"] is None
                    else float(np.mean([se[sp]["hard_subset_accuracy"] for se in tx_seed_evals])),
                    "oos_auroc_mean": float(np.mean([se[sp]["oos_auroc"] for se in tx_seed_evals])),
                    "oos_far_mean": float(
                        np.mean([se[sp]["oos_false_accept_rate"] for se in tx_seed_evals])
                    ),
                    "in_scope_frr_mean": float(
                        np.mean([se[sp]["in_scope_false_reject_rate"] for se in tx_seed_evals])
                    ),
                }
                for sp in ("val", "test_ood")
            },
            "ens5_exploratory": {sp: _strip_private(tx_ens_eval[sp]) for sp in ("val", "test_ood")},
        },
        "paired_bootstrap_diffs_accuracy": paired_diffs,
        "typo_stress": typo_rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Write SHA-256 manifest covering all outputs and saved checkpoints
    manifest: dict[str, dict[str, Any]] = {}
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(REPO_ROOT).as_posix()
            manifest[rel] = {"sha256": _sha256_file(p), "bytes": p.stat().st_size}
    for p in sorted(ckpt_paths):
        rel = p.relative_to(REPO_ROOT).as_posix()
        manifest[rel] = {"sha256": _sha256_file(p), "bytes": p.stat().st_size}
    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"files": manifest}, indent=2) + "\n", encoding="utf-8"
    )

    # Print concise raw table summary to stdout
    print(f"DATA_LABEL: {results['data_label']}")
    print(
        f"PROVENANCE: commit={results['provenance']['git_commit'][:7]} "
        f"dirty={results['provenance']['git_dirty']} "
        f"(count={results['provenance']['git_dirty_count']}) "
        f"torch={torch.__version__} sklearn={sklearn.__version__} "
        f"params={tx_train_infos[0]['n_params']} vocab={tx_train_infos[0]['vocab_size']} "
        f"rss={peak_rss_gb:.3f}GB elapsed={results['provenance']['elapsed_s']}s"
    )
    print("\n--- SUMMARY CSV ---")
    print(summary_path.read_text(encoding="utf-8").strip())
    print("\n--- PAIRED BOOTSTRAP DIFFS (test_ood accuracy) ---")
    print(json.dumps(paired_diffs["test_ood"], indent=2))
    print("\n--- TYPO STRESS CSV ---")
    print(typo_path.read_text(encoding="utf-8").strip())
    print(f"\nMANIFEST: {len(manifest)} files hashed -> reports/nlu_v1/manifest.json")


if __name__ == "__main__":
    main()
