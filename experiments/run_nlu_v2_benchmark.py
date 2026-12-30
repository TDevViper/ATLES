"""Module 2 Block 4: NLU v2 multi-head structured TaskConfig benchmark on M4 MPS.

Honesty label baked into every output:
  ALL numbers are "synthetic templates, same author".
  Do not draw conclusions about real NLU quality until >= 150 human-written commands
  from >= 6 writers exist (writer-disjoint test, never trained on).
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import sentence_transformers
import sklearn
import tokenizers
import torch
import torch.nn as nn
import transformers
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from atlas.nlu.dataset import inject_char_typos
from atlas.nlu.dataset_v2 import (
    NLUV2Sample,
    build_nlu_v2_splits,
    check_human_eval_readiness,
)
from atlas.nlu.structured import (
    FIELD_ID_TO_LABEL,
    FIELD_NAMES,
    FIELD_NUM_CLASSES,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "reports" / "nlu_v2"
HUMAN_JSONL = REPO_ROOT / "data" / "collected" / "commands.jsonl"
DATA_LABEL = "synthetic templates, same author"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_RSS_GB = 10.0
N_BOOTSTRAP = 2000
SEEDS = (0, 1, 2, 3, 4)
LINEAR_CS = (0.3, 1.0, 3.0, 10.0)
FT_LRS = (2e-5, 5e-5)
FT_MAX_EPOCHS = 12
FT_PATIENCE = 4
FT_BATCH_SIZE = 32
FT_MAX_LEN = 48
TYPO_LEVELS = (0, 1, 2)
TYPO_DRAWS = 5
CONF_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))  # 0.30..0.95


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance() -> dict[str, Any]:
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
        dirty_count = len(porcelain)
        dirty_paths = porcelain[:50]
    except Exception:
        dirty = None
        dirty_count = None
        dirty_paths = []
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_dirty_count": dirty_count,
        "git_dirty_paths": dirty_paths,
    }


def _check_mem(label: str) -> float:
    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    if rss_gb > MAX_RSS_GB:
        raise MemoryError(f"RSS {rss_gb:.2f} GB exceeded {MAX_RSS_GB:.1f} GB at {label}")
    return rss_gb


def _bootstrap_mean_ci(
    vec: np.ndarray, *, n_bootstrap: int = N_BOOTSTRAP, seed: int = 2026
) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return [float(arr.mean()), float(lo), float(hi)]


def _paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, *, n_bootstrap: int = N_BOOTSTRAP, seed: int = 2026
) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "excl_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _evaluate_field_probs(
    samples: list[NLUV2Sample],
    field_probs: dict[str, np.ndarray],
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    n = len(samples)
    per_field: dict[str, dict[str, Any]] = {}
    exact_vec = np.ones(n, dtype=bool)
    max_probs = np.empty((len(FIELD_NAMES), n), dtype=np.float64)
    joint_conf = np.ones(n, dtype=np.float64)

    for fi, fname in enumerate(FIELD_NAMES):
        gold = np.array([s.field_ids[fname] for s in samples], dtype=np.int64)
        probs = field_probs[fname]
        pred = probs.argmax(axis=1).astype(np.int64)
        correct = pred == gold
        exact_vec &= correct
        pm = probs.max(axis=1)
        max_probs[fi] = pm
        joint_conf *= probs[np.arange(n), pred]
        ci = _bootstrap_mean_ci(correct.astype(np.float64), seed=seed + fi)
        per_field[fname] = {
            "accuracy": ci[0],
            "ci_low": ci[1],
            "ci_high": ci[2],
        }

    min_conf = max_probs.min(axis=0)
    exact_ci = _bootstrap_mean_ci(exact_vec.astype(np.float64), seed=seed + 99)
    return {
        "n": n,
        "exact_match": exact_ci[0],
        "exact_ci_low": exact_ci[1],
        "exact_ci_high": exact_ci[2],
        "per_field": per_field,
        "exact_vec": exact_vec.astype(np.float64),
        "min_conf": min_conf,
        "joint_conf": joint_conf,
    }


def _strip_eval(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("exact_vec", "min_conf", "joint_conf")}


def _select_confirm_threshold(
    val_eval: dict[str, Any], target_acc: float = 0.95
) -> tuple[float, list[dict[str, Any]]]:
    """Choose lowest min_conf threshold on VAL reaching >= target_acc exact match."""
    conf = val_eval["min_conf"]
    exact = val_eval["exact_vec"]
    curve: list[dict[str, Any]] = []
    chosen: float | None = None
    best_acc = -1.0
    best_thr = CONF_GRID[-1]
    for thr in CONF_GRID:
        mask = conf >= thr
        cov = float(mask.mean())
        acc = float(exact[mask].mean()) if mask.any() else None
        curve.append(
            {
                "threshold": thr,
                "n_accepted": int(mask.sum()),
                "coverage": round(cov, 4),
                "exact_match": None if acc is None else round(acc, 4),
            }
        )
        if acc is not None and acc >= target_acc and chosen is None and cov > 0.0:
            chosen = thr
        if acc is not None and (acc > best_acc):
            best_acc = acc
            best_thr = thr
    return (chosen if chosen is not None else best_thr), curve


def _apply_confirm_threshold(ev: dict[str, Any], thr: float) -> dict[str, Any]:
    mask = ev["min_conf"] >= thr
    cov = float(mask.mean())
    acc = float(ev["exact_vec"][mask].mean()) if mask.any() else None
    rej_acc = float(ev["exact_vec"][~mask].mean()) if (~mask).any() else None
    return {
        "threshold": thr,
        "n_accepted": int(mask.sum()),
        "n_total": int(len(mask)),
        "coverage": cov,
        "accepted_exact_match": acc,
        "rejected_exact_match": rej_acc,
        "full_coverage_exact_match": float(ev["exact_vec"].mean()),
    }


def _fit_linear_heads_from_features(
    X_tr: Any,
    tr_samples: list[NLUV2Sample],
    C: float,
    seed: int = 0,
) -> dict[str, LogisticRegression]:
    heads: dict[str, LogisticRegression] = {}
    for fname in FIELD_NAMES:
        y = np.array([s.field_ids[fname] for s in tr_samples], dtype=np.int64)
        clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)
        clf.fit(X_tr, y)
        heads[fname] = clf
    return heads


def _predict_linear_heads(heads: dict[str, LogisticRegression], X: Any) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for fname, clf in heads.items():
        probs = clf.predict_proba(X)
        full = np.zeros((X.shape[0], FIELD_NUM_CLASSES[fname]), dtype=np.float32)
        for col, cid in enumerate(clf.classes_):
            full[:, int(cid)] = probs[:, col].astype(np.float32)
        out[fname] = full
    return out


class MultiHeadMiniLM(nn.Module):
    """Pretrained MiniLM backbone with mean pooling and 5 independent TaskConfig heads."""

    def __init__(self, model_name: str = MODEL_ID, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        hid = int(self.encoder.config.hidden_size)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({f: nn.Linear(hid, FIELD_NUM_CLASSES[f]) for f in FIELD_NAMES})

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        tok = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        h = self.drop(pooled)
        return {f: head(h) for f, head in self.heads.items()}


def _tokenize_batch(
    tokenizer: Any, texts: list[str], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=FT_MAX_LEN,
        return_tensors="pt",
    )
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def _predict_ft_probs(
    model: MultiHeadMiniLM,
    tokenizer: Any,
    texts: list[str],
    device: str,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    model.eval()
    buf: dict[str, list[np.ndarray]] = {f: [] for f in FIELD_NAMES}
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            ids, mask = _tokenize_batch(tokenizer, texts[i : i + batch_size], device)
            logits_d = model(ids, mask)
            for f in FIELD_NAMES:
                buf[f].append(torch.softmax(logits_d[f], dim=-1).cpu().numpy())
    return {f: np.concatenate(buf[f], axis=0) for f in FIELD_NAMES}


def _train_ft_minilm(
    train_samples: list[NLUV2Sample],
    val_samples: list[NLUV2Sample],
    tokenizer: Any,
    *,
    seed: int,
    lr: float,
    device: str,
) -> tuple[MultiHeadMiniLM, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_texts = [s.text for s in train_samples]
    va_texts = [s.text for s in val_samples]
    tr_y = {
        f: np.array([s.field_ids[f] for s in train_samples], dtype=np.int64) for f in FIELD_NAMES
    }
    va_y = {f: np.array([s.field_ids[f] for s in val_samples], dtype=np.int64) for f in FIELD_NAMES}

    model = MultiHeadMiniLM(MODEL_ID).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    total_steps = max(1, ((len(tr_texts) + FT_BATCH_SIZE - 1) // FT_BATCH_SIZE) * FT_MAX_EPOCHS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    best_exact = -1.0
    best_vloss = float("inf")
    best_ep = 0
    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    no_imp = 0

    for ep in range(1, FT_MAX_EPOCHS + 1):
        model.train()
        perm = rng.permutation(len(tr_texts))
        for i in range(0, len(tr_texts), FT_BATCH_SIZE):
            idx = perm[i : i + FT_BATCH_SIZE]
            bt = [tr_texts[int(j)] for j in idx]
            ids, mask = _tokenize_batch(tokenizer, bt, device)
            logits_d = model(ids, mask)
            loss = sum(
                crit(logits_d[f], torch.as_tensor(tr_y[f][idx], dtype=torch.long, device=device))
                for f in FIELD_NAMES
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        # Early stopping strictly on VAL exact match (tie-break: val loss).
        va_probs = _predict_ft_probs(model, tokenizer, va_texts, device)
        va_exact = np.ones(len(va_texts), dtype=bool)
        vloss = 0.0
        for f in FIELD_NAMES:
            pred = va_probs[f].argmax(axis=1)
            va_exact &= pred == va_y[f]
            p_gold = np.clip(va_probs[f][np.arange(len(va_texts)), va_y[f]], 1e-12, 1.0)
            vloss += float(-np.log(p_gold).mean())
        em = float(va_exact.mean())
        if (em > best_exact + 1e-12) or (abs(em - best_exact) <= 1e-12 and vloss < best_vloss):
            best_exact = em
            best_vloss = vloss
            best_ep = ep
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= FT_PATIENCE:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {
        "seed": seed,
        "lr": lr,
        "best_epoch": best_ep,
        "best_val_exact": best_exact,
        "best_val_loss": best_vloss,
    }


def main() -> None:
    t0 = time.perf_counter()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    git_prov = _git_provenance()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    human_status = check_human_eval_readiness(HUMAN_JSONL)
    train_s, val_s, test_s, neg_s = build_nlu_v2_splits(seed=42)
    tr_x = [s.text for s in train_s]
    va_x = [s.text for s in val_s]
    te_x = [s.text for s in test_s]
    ng_x = [s.text for s in neg_s]
    peak_rss_gb = _check_mem("after_splits")

    # Pre-build typo stress draws on TEST once (fixed seeds).
    typo_draws: dict[int, list[list[str]]] = {}
    for nt in TYPO_LEVELS:
        typo_draws[nt] = [
            [inject_char_typos(t, nt, np.random.default_rng(2000 + nt * 100 + d)) for t in te_x]
            for d in range(TYPO_DRAWS)
        ]

    # --- 1. TF-IDF word (1-2) + LogReg per field (tune C on VAL only!) ---
    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True)
    Xw_tr = vec_w.fit_transform(tr_x)
    Xw_va = vec_w.transform(va_x)
    best_cw, best_w_em = LINEAR_CS[0], -1.0
    for c in LINEAR_CS:
        hs = _fit_linear_heads_from_features(Xw_tr, train_s, C=c, seed=0)
        ev = _evaluate_field_probs(val_s, _predict_linear_heads(hs, Xw_va))
        if ev["exact_match"] > best_w_em:
            best_w_em, best_cw = ev["exact_match"], c
    hw = _fit_linear_heads_from_features(Xw_tr, train_s, C=best_cw, seed=0)
    w_val = _evaluate_field_probs(val_s, _predict_linear_heads(hw, Xw_va), seed=101)
    w_test = _evaluate_field_probs(
        test_s, _predict_linear_heads(hw, vec_w.transform(te_x)), seed=102
    )
    w_neg = _evaluate_field_probs(neg_s, _predict_linear_heads(hw, vec_w.transform(ng_x)), seed=103)
    w_thr, w_curve = _select_confirm_threshold(w_val)

    # --- 2. TF-IDF char_wb (3-5) + LogReg per field (tune C on VAL only!) ---
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    Xc_tr = vec_c.fit_transform(tr_x)
    Xc_va = vec_c.transform(va_x)
    best_cc, best_c_em = LINEAR_CS[0], -1.0
    for c in LINEAR_CS:
        hs = _fit_linear_heads_from_features(Xc_tr, train_s, C=c, seed=0)
        ev = _evaluate_field_probs(val_s, _predict_linear_heads(hs, Xc_va))
        if ev["exact_match"] > best_c_em:
            best_c_em, best_cc = ev["exact_match"], c
    hc = _fit_linear_heads_from_features(Xc_tr, train_s, C=best_cc, seed=0)
    c_val = _evaluate_field_probs(val_s, _predict_linear_heads(hc, Xc_va), seed=201)
    c_test = _evaluate_field_probs(
        test_s, _predict_linear_heads(hc, vec_c.transform(te_x)), seed=202
    )
    c_neg = _evaluate_field_probs(neg_s, _predict_linear_heads(hc, vec_c.transform(ng_x)), seed=203)
    c_thr, c_curve = _select_confirm_threshold(c_val)

    # --- 3. Frozen all-MiniLM-L6-v2 embeddings + LogReg per field (tune C on VAL only!) ---
    st_enc = SentenceTransformer(MODEL_ID, device=device, local_files_only=True)
    emb_tr = st_enc.encode(tr_x, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    emb_va = st_enc.encode(va_x, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    emb_te = st_enc.encode(te_x, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    emb_ng = st_enc.encode(ng_x, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    best_ce, best_e_em = LINEAR_CS[0], -1.0
    for c in LINEAR_CS:
        hs = _fit_linear_heads_from_features(emb_tr, train_s, C=c, seed=0)
        ev = _evaluate_field_probs(val_s, _predict_linear_heads(hs, emb_va))
        if ev["exact_match"] > best_e_em:
            best_e_em, best_ce = ev["exact_match"], c
    he = _fit_linear_heads_from_features(emb_tr, train_s, C=best_ce, seed=0)
    e_val = _evaluate_field_probs(val_s, _predict_linear_heads(he, emb_va), seed=301)
    e_test = _evaluate_field_probs(test_s, _predict_linear_heads(he, emb_te), seed=302)
    e_neg = _evaluate_field_probs(neg_s, _predict_linear_heads(he, emb_ng), seed=303)
    e_thr, e_curve = _select_confirm_threshold(e_val)
    peak_rss_gb = max(peak_rss_gb, _check_mem("after_emb_logreg"))

    def _encode_emb_heads(
        dts: list[str], _enc: SentenceTransformer = st_enc
    ) -> dict[str, np.ndarray]:
        embs = _enc.encode(dts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        return _predict_linear_heads(he, embs)

    # Pre-encode typo draws for linear + embedding baselines (never touches test label tuning).
    typo_rows: list[dict[str, Any]] = []
    for name, fn in (
        ("tfidf_word_logreg", lambda dts: _predict_linear_heads(hw, vec_w.transform(dts))),
        ("tfidf_char_logreg", lambda dts: _predict_linear_heads(hc, vec_c.transform(dts))),
        ("minilm_emb_logreg", _encode_emb_heads),
    ):
        for nt in TYPO_LEVELS:
            ems = [
                _evaluate_field_probs(test_s, fn(dt), seed=400 + nt)["exact_match"]
                for dt in typo_draws[nt]
            ]
            typo_rows.append(
                {
                    "model": name,
                    "n_typos": nt,
                    "n_draws": TYPO_DRAWS,
                    "exact_mean": round(float(np.mean(ems)), 4),
                    "exact_min": round(float(np.min(ems)), 4),
                    "exact_max": round(float(np.max(ems)), 4),
                }
            )
    del st_enc
    if device == "mps":
        torch.mps.empty_cache()

    # --- 4. Fine-tuned all-MiniLM-L6-v2 on MPS (select lr on seed0 VAL only, then 5 seeds) ---
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    best_lr, best_lr_em = FT_LRS[0], -1.0
    lr_pilot_log: list[dict[str, Any]] = []
    seed0_model: MultiHeadMiniLM | None = None
    seed0_info: dict[str, Any] | None = None
    for lr in FT_LRS:
        m_p, info_p = _train_ft_minilm(train_s, val_s, tok, seed=0, lr=lr, device=device)
        lr_pilot_log.append(info_p)
        if info_p["best_val_exact"] > best_lr_em:
            best_lr_em = info_p["best_val_exact"]
            best_lr = lr
            seed0_model = m_p
            seed0_info = info_p
        else:
            del m_p
        if device == "mps":
            torch.mps.empty_cache()

    ft_seed_evals: list[dict[str, Any]] = []
    ft_va_probs_list: list[dict[str, np.ndarray]] = []
    ft_te_probs_list: list[dict[str, np.ndarray]] = []
    ft_ng_probs_list: list[dict[str, np.ndarray]] = []
    ft_typo_ems: dict[int, list[float]] = {nt: [] for nt in TYPO_LEVELS}

    for seed in SEEDS:
        ts = time.perf_counter()
        if seed == 0 and seed0_model is not None and seed0_info is not None:
            model, info = seed0_model, dict(seed0_info)
            info["reused_from_lr_pilot"] = True
        else:
            model, info = _train_ft_minilm(
                train_s, val_s, tok, seed=seed, lr=best_lr, device=device
            )
        info["train_time_s"] = round(time.perf_counter() - ts, 3)

        vp = _predict_ft_probs(model, tok, va_x, device)
        tp = _predict_ft_probs(model, tok, te_x, device)
        np_ = _predict_ft_probs(model, tok, ng_x, device)
        ft_va_probs_list.append(vp)
        ft_te_probs_list.append(tp)
        ft_ng_probs_list.append(np_)

        ev_va = _evaluate_field_probs(val_s, vp, seed=501 + seed)
        ev_te = _evaluate_field_probs(test_s, tp, seed=521 + seed)
        ev_ng = _evaluate_field_probs(neg_s, np_, seed=541 + seed)
        thr_s, _ = _select_confirm_threshold(ev_va)
        ft_seed_evals.append(
            {
                "seed": seed,
                "train_info": info,
                "val": ev_va,
                "test": ev_te,
                "negation": ev_ng,
                "confirm_val": _apply_confirm_threshold(ev_va, thr_s),
                "confirm_test": _apply_confirm_threshold(ev_te, thr_s),
                "confirm_negation": _apply_confirm_threshold(ev_ng, thr_s),
            }
        )

        for nt in TYPO_LEVELS:
            draw_ems = [
                _evaluate_field_probs(
                    test_s, _predict_ft_probs(model, tok, dt, device), seed=600 + nt
                )["exact_match"]
                for dt in typo_draws[nt]
            ]
            ft_typo_ems[nt].append(float(np.mean(draw_ems)))

        del model
        if device == "mps":
            torch.mps.empty_cache()
        peak_rss_gb = max(peak_rss_gb, _check_mem(f"after_ft_seed{seed}"))

    for nt in TYPO_LEVELS:
        typo_rows.append(
            {
                "model": "finetuned_minilm_mps_mean5",
                "n_typos": nt,
                "n_draws": TYPO_DRAWS,
                "exact_mean": round(float(np.mean(ft_typo_ems[nt])), 4),
                "exact_min": round(float(np.min(ft_typo_ems[nt])), 4),
                "exact_max": round(float(np.max(ft_typo_ems[nt])), 4),
            }
        )

    # Exploratory 5-seed ensemble prob avg (5x params)
    ens_va_p = {f: np.mean([p[f] for p in ft_va_probs_list], axis=0) for f in FIELD_NAMES}
    ens_te_p = {f: np.mean([p[f] for p in ft_te_probs_list], axis=0) for f in FIELD_NAMES}
    ens_ng_p = {f: np.mean([p[f] for p in ft_ng_probs_list], axis=0) for f in FIELD_NAMES}
    ens_va = _evaluate_field_probs(val_s, ens_va_p, seed=701)
    ens_te = _evaluate_field_probs(test_s, ens_te_p, seed=702)
    ens_ng = _evaluate_field_probs(neg_s, ens_ng_p, seed=703)
    ens_thr, ens_curve = _select_confirm_threshold(ens_va)

    # Paired item-level bootstrap differences (test & negation exact match)
    ft_te_mean_vec = np.mean([se["test"]["exact_vec"] for se in ft_seed_evals], axis=0)
    ft_ng_mean_vec = np.mean([se["negation"]["exact_vec"] for se in ft_seed_evals], axis=0)
    paired = {
        "test_exact_match": {
            "finetuned_minilm_mean5_minus_minilm_emb": _paired_bootstrap_diff(
                ft_te_mean_vec, e_test["exact_vec"], seed=801
            ),
            "finetuned_minilm_mean5_minus_tfidf_char": _paired_bootstrap_diff(
                ft_te_mean_vec, c_test["exact_vec"], seed=802
            ),
            "finetuned_minilm_mean5_minus_tfidf_word": _paired_bootstrap_diff(
                ft_te_mean_vec, w_test["exact_vec"], seed=805
            ),
            "minilm_emb_minus_tfidf_char": _paired_bootstrap_diff(
                e_test["exact_vec"], c_test["exact_vec"], seed=803
            ),
            "tfidf_char_minus_tfidf_word": _paired_bootstrap_diff(
                c_test["exact_vec"], w_test["exact_vec"], seed=804
            ),
        },
        "negation_exact_match": {
            "finetuned_minilm_mean5_minus_minilm_emb": _paired_bootstrap_diff(
                ft_ng_mean_vec, e_neg["exact_vec"], seed=811
            ),
            "finetuned_minilm_mean5_minus_tfidf_char": _paired_bootstrap_diff(
                ft_ng_mean_vec, c_neg["exact_vec"], seed=812
            ),
            "finetuned_minilm_mean5_minus_tfidf_word": _paired_bootstrap_diff(
                ft_ng_mean_vec, w_neg["exact_vec"], seed=815
            ),
            "minilm_emb_minus_tfidf_char": _paired_bootstrap_diff(
                e_neg["exact_vec"], c_neg["exact_vec"], seed=813
            ),
            "tfidf_char_minus_tfidf_word": _paired_bootstrap_diff(
                c_neg["exact_vec"], w_neg["exact_vec"], seed=814
            ),
        },
    }

    # Write summary CSV
    summary_csv = OUT_DIR / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        fields_out = [
            "model",
            "data_label",
            "split",
            "n",
            "exact_match",
            "exact_low",
            "exact_high",
            *[f"acc_{fn}" for fn in FIELD_NAMES],
            "tuned_hp",
            "confirm_thr_val",
            "confirm_coverage",
            "confirm_accepted_exact",
        ]
        w = csv.DictWriter(f, fieldnames=fields_out)
        w.writeheader()
        for mname, hp, thr, evs in (
            (
                "tfidf_word_logreg",
                f"C={best_cw}",
                w_thr,
                {"val": w_val, "test": w_test, "negation": w_neg},
            ),
            (
                "tfidf_char_logreg",
                f"C={best_cc}",
                c_thr,
                {"val": c_val, "test": c_test, "negation": c_neg},
            ),
            (
                "minilm_emb_logreg",
                f"C={best_ce}",
                e_thr,
                {"val": e_val, "test": e_test, "negation": e_neg},
            ),
            (
                "finetuned_minilm_mps_ens5_exploratory",
                f"lr={best_lr},5x_params",
                ens_thr,
                {"val": ens_va, "test": ens_te, "negation": ens_ng},
            ),
        ):
            for sp, ev in evs.items():
                cf = _apply_confirm_threshold(ev, thr)
                w.writerow(
                    {
                        "model": mname,
                        "data_label": DATA_LABEL,
                        "split": sp,
                        "n": ev["n"],
                        "exact_match": f"{ev['exact_match']:.4f}",
                        "exact_low": f"{ev['exact_ci_low']:.4f}",
                        "exact_high": f"{ev['exact_ci_high']:.4f}",
                        **{
                            f"acc_{fn}": f"{ev['per_field'][fn]['accuracy']:.4f}"
                            for fn in FIELD_NAMES
                        },
                        "tuned_hp": hp,
                        "confirm_thr_val": f"{thr:.2f}",
                        "confirm_coverage": f"{cf['coverage']:.4f}",
                        "confirm_accepted_exact": ""
                        if cf["accepted_exact_match"] is None
                        else f"{cf['accepted_exact_match']:.4f}",
                    }
                )
        for sp in ("val", "test", "negation"):
            ems = [se[sp]["exact_match"] for se in ft_seed_evals]
            ck = f"confirm_{sp}"
            covs = [se[ck]["coverage"] for se in ft_seed_evals]
            acc_exs = [
                se[ck]["accepted_exact_match"]
                for se in ft_seed_evals
                if se[ck]["accepted_exact_match"] is not None
            ]
            per_field_means = {
                f"acc_{fn}": (
                    f"{np.mean([se[sp]['per_field'][fn]['accuracy'] for se in ft_seed_evals]):.4f}"
                )
                for fn in FIELD_NAMES
            }
            thr_mean = float(np.mean([se["confirm_val"]["threshold"] for se in ft_seed_evals]))
            w.writerow(
                {
                    "model": "finetuned_minilm_mps_mean5",
                    "data_label": DATA_LABEL,
                    "split": sp,
                    "n": ft_seed_evals[0][sp]["n"],
                    "exact_match": f"{np.mean(ems):.4f}",
                    "exact_low": f"{np.min(ems):.4f}",
                    "exact_high": f"{np.max(ems):.4f}",
                    **per_field_means,
                    "tuned_hp": f"lr={best_lr},low/high=5-seed_range",
                    "confirm_thr_val": f"{thr_mean:.2f}",
                    "confirm_coverage": f"{np.mean(covs):.4f}",
                    "confirm_accepted_exact": "" if not acc_exs else f"{np.mean(acc_exs):.4f}",
                }
            )

    typo_csv = OUT_DIR / "typo_stress.csv"
    with typo_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["model", "n_typos", "n_draws", "exact_mean", "exact_min", "exact_max"]
        )
        w.writeheader()
        w.writerows(typo_rows)

    results = {
        "data_label": DATA_LABEL,
        "human_eval_status": human_status,
        "field_vocabs": {f: FIELD_ID_TO_LABEL[f] for f in FIELD_NAMES},
        "provenance": {
            **git_prov,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "sentence_transformers_version": sentence_transformers.__version__,
            "tokenizers_version": tokenizers.__version__,
            "sklearn_version": sklearn.__version__,
            "backbone_model_id": MODEL_ID,
            "device": device,
            "seeds": list(SEEDS),
            "n_bootstrap": N_BOOTSTRAP,
            "split_sizes": {
                "train": len(train_s),
                "val": len(val_s),
                "test": len(test_s),
                "negation": len(neg_s),
            },
            "peak_rss_gb": round(peak_rss_gb, 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        "models": {
            "tfidf_word_logreg": {
                "best_C": best_cw,
                "val": _strip_eval(w_val),
                "test": _strip_eval(w_test),
                "negation": _strip_eval(w_neg),
                "confirm_val_curve": w_curve,
                "confirm_val": _apply_confirm_threshold(w_val, w_thr),
                "confirm_test": _apply_confirm_threshold(w_test, w_thr),
                "confirm_negation": _apply_confirm_threshold(w_neg, w_thr),
            },
            "tfidf_char_logreg": {
                "best_C": best_cc,
                "val": _strip_eval(c_val),
                "test": _strip_eval(c_test),
                "negation": _strip_eval(c_neg),
                "confirm_val_curve": c_curve,
                "confirm_val": _apply_confirm_threshold(c_val, c_thr),
                "confirm_test": _apply_confirm_threshold(c_test, c_thr),
                "confirm_negation": _apply_confirm_threshold(c_neg, c_thr),
            },
            "minilm_emb_logreg": {
                "best_C": best_ce,
                "val": _strip_eval(e_val),
                "test": _strip_eval(e_test),
                "negation": _strip_eval(e_neg),
                "confirm_val_curve": e_curve,
                "confirm_val": _apply_confirm_threshold(e_val, e_thr),
                "confirm_test": _apply_confirm_threshold(e_test, e_thr),
                "confirm_negation": _apply_confirm_threshold(e_neg, e_thr),
            },
            "finetuned_minilm_mps": {
                "lr_pilot_seed0_val": lr_pilot_log,
                "best_lr": best_lr,
                "per_seed": [
                    {
                        "seed": se["seed"],
                        "train_info": se["train_info"],
                        "val": _strip_eval(se["val"]),
                        "test": _strip_eval(se["test"]),
                        "negation": _strip_eval(se["negation"]),
                        "confirm_val": se["confirm_val"],
                        "confirm_test": se["confirm_test"],
                        "confirm_negation": se["confirm_negation"],
                    }
                    for se in ft_seed_evals
                ],
                "mean5_summary": {
                    sp: {
                        "exact_mean": float(
                            np.mean([se[sp]["exact_match"] for se in ft_seed_evals])
                        ),
                        "exact_min": float(np.min([se[sp]["exact_match"] for se in ft_seed_evals])),
                        "exact_max": float(np.max([se[sp]["exact_match"] for se in ft_seed_evals])),
                        "item_ci_95": _bootstrap_mean_ci(
                            np.mean([se[sp]["exact_vec"] for se in ft_seed_evals], axis=0),
                            seed=901,
                        ),
                        "per_field_mean": {
                            fn: float(
                                np.mean(
                                    [se[sp]["per_field"][fn]["accuracy"] for se in ft_seed_evals]
                                )
                            )
                            for fn in FIELD_NAMES
                        },
                    }
                    for sp in ("val", "test", "negation")
                },
                "ens5_exploratory": {
                    "val": _strip_eval(ens_va),
                    "test": _strip_eval(ens_te),
                    "negation": _strip_eval(ens_ng),
                    "confirm_val_curve": ens_curve,
                    "confirm_val": _apply_confirm_threshold(ens_va, ens_thr),
                    "confirm_test": _apply_confirm_threshold(ens_te, ens_thr),
                    "confirm_negation": _apply_confirm_threshold(ens_ng, ens_thr),
                },
            },
        },
        "paired_bootstrap_diffs": paired,
        "typo_stress": typo_rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    manifest = {
        p.relative_to(REPO_ROOT).as_posix(): {
            "sha256": _sha256_file(p),
            "bytes": p.stat().st_size,
        }
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"files": manifest}, indent=2) + "\n", encoding="utf-8"
    )

    print(f"DATA_LABEL: {DATA_LABEL}")
    print(f"HUMAN_STATUS: {human_status['status']}")
    print("PROVENANCE:")
    print(json.dumps(results["provenance"], indent=2))
    print("\n--- SUMMARY CSV ---")
    print(summary_csv.read_text(encoding="utf-8").strip())
    print("\n--- PAIRED BOOTSTRAP DIFFS ---")
    print(json.dumps(paired, indent=2))
    print("\n--- TYPO STRESS CSV ---")
    print(typo_csv.read_text(encoding="utf-8").strip())
    print("\n--- CONFIRM THRESHOLD (TEST, chosen on VAL >= 0.95 exact) ---")
    print(
        json.dumps(
            {
                "tfidf_word_logreg": results["models"]["tfidf_word_logreg"]["confirm_test"],
                "tfidf_char_logreg": results["models"]["tfidf_char_logreg"]["confirm_test"],
                "minilm_emb_logreg": results["models"]["minilm_emb_logreg"]["confirm_test"],
                "finetuned_minilm_ens5_exploratory": results["models"]["finetuned_minilm_mps"][
                    "ens5_exploratory"
                ]["confirm_test"],
                "finetuned_minilm_seed0": ft_seed_evals[0]["confirm_test"],
            },
            indent=2,
        )
    )
    print(f"\nMANIFEST: {len(manifest)} files hashed -> reports/nlu_v2/manifest.json")


if __name__ == "__main__":
    main()
