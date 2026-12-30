"""Follow-up audit for NLU v2 (Block 4): family cluster bootstrap, redundancy, OOS, confirm gate.

Does NOT modify reports/nlu_v2/{results.json,summary.csv,typo_stress.csv}.
Writes reports/nlu_v2/{followup.json,followup_summary.csv}.

Honesty label baked into every output:
  ALL numbers are "synthetic templates, same author".
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from atlas.nlu.dataset_v2 import (
    NLUV2Sample,
    build_near_domain_oos_v2,
    build_nlu_v2_splits,
)
from atlas.nlu.structured import FIELD_LABEL_TO_ID, FIELD_NAMES

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "reports" / "nlu_v2"
DATA_LABEL = "synthetic templates, same author"
N_BOOTSTRAP = 2000
FIXED_LR = 2e-5  # Chosen solely on seed-0 VAL in commit 624fae3 (no test/negation seen).


def _load_bench_module() -> Any:
    path = REPO_ROOT / "experiments" / "run_nlu_v2_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_nlu_v2_benchmark", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cluster_bootstrap_mean_ci(
    vec: np.ndarray,
    groups: list[str],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 2026,
) -> dict[str, Any]:
    arr = np.asarray(vec, dtype=np.float64)
    uniq = sorted(set(groups))
    g_map = {g: i for i, g in enumerate(uniq)}
    n_g = len(uniq)
    sums = np.zeros(n_g, dtype=np.float64)
    cnts = np.zeros(n_g, dtype=np.float64)
    for val, g in zip(arr, groups, strict=True):
        gi = g_map[g]
        sums[gi] += val
        cnts[gi] += 1.0
    if n_g == 1:
        m = float(arr.mean())
        return {
            "mean": m,
            "ci_low": m,
            "ci_high": m,
            "n_groups": 1,
            "degenerate": True,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_bootstrap, n_g))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_groups": n_g,
        "degenerate": False,
    }


def _paired_cluster_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    groups: list[str],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 2026,
) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    ci = _cluster_bootstrap_mean_ci(diff, groups, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "diff": ci["mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "n_groups": ci["n_groups"],
        "degenerate": ci["degenerate"],
        "excl_zero": bool((not ci["degenerate"]) and (ci["ci_low"] > 0.0 or ci["ci_high"] < 0.0)),
    }


def _exact_vec(
    samples: list[NLUV2Sample],
    field_probs: dict[str, np.ndarray],
    *,
    fields: tuple[str, ...] = FIELD_NAMES,
) -> np.ndarray:
    exact = np.ones(len(samples), dtype=bool)
    for fn in fields:
        gold = np.array([s.field_ids[fn] for s in samples], dtype=np.int64)
        pred = field_probs[fn].argmax(axis=1).astype(np.int64)
        exact &= pred == gold
    return exact.astype(np.float64)


def _min_conf(field_probs: dict[str, np.ndarray]) -> np.ndarray:
    return np.min([field_probs[fn].max(axis=1) for fn in FIELD_NAMES], axis=0)


def _confirm_metrics(
    exact_vec: np.ndarray, min_conf: np.ndarray, threshold: float
) -> dict[str, Any]:
    accepted = min_conf >= threshold
    wrong = exact_vec < 0.5
    n_total = int(len(exact_vec))
    n_acc = int(accepted.sum())
    n_wrong = int(wrong.sum())
    n_wrong_acc = int((wrong & accepted).sum())
    return {
        "threshold": float(threshold),
        "n_total": n_total,
        "n_accepted": n_acc,
        "coverage": float(n_acc / n_total),
        "n_wrong": n_wrong,
        "n_wrong_accepted": n_wrong_acc,
        "wrong_auto_accepted_frac": None if n_wrong == 0 else float(n_wrong_acc / n_wrong),
        "accepted_exact_match": None if n_acc == 0 else float(exact_vec[accepted].mean()),
        "accepted_error_rate": None if n_acc == 0 else float(n_wrong_acc / n_acc),
        "full_coverage_exact_match": float(exact_vec.mean()),
    }


def _oos_metrics(
    samples: list[NLUV2Sample],
    field_probs: dict[str, np.ndarray],
    threshold: float,
) -> dict[str, Any]:
    false_id = FIELD_LABEL_TO_ID["in_scope"]["false"]
    true_id = FIELD_LABEL_TO_ID["in_scope"]["true"]
    pred_in = field_probs["in_scope"].argmax(axis=1)
    mc = _min_conf(field_probs)
    n = len(samples)
    rej_mask = pred_in == false_id
    fa_mask = pred_in == true_id
    auto_fa_mask = fa_mask & (mc >= threshold)
    return {
        "n": int(n),
        "n_rejected_in_scope": int(rej_mask.sum()),
        "in_scope_reject_rate": float(rej_mask.mean()),
        "n_false_accept_in_scope": int(fa_mask.sum()),
        "in_scope_false_accept_rate": float(fa_mask.mean()),
        "n_false_auto_accepted": int(auto_fa_mask.sum()),
        "false_auto_accept_rate": float(auto_fa_mask.mean()),
        "val_threshold_used": float(threshold),
    }


def _split_audit(
    train_s: list[NLUV2Sample],
    val_s: list[NLUV2Sample],
    test_s: list[NLUV2Sample],
    neg_s: list[NLUV2Sample],
    nd_oos_s: list[NLUV2Sample],
) -> dict[str, Any]:
    splits = {
        "train": train_s,
        "val": val_s,
        "test": test_s,
        "negation": neg_s,
        "near_domain_oos": nd_oos_s,
    }
    counts: dict[str, Any] = {}
    joint: dict[str, dict[str, int]] = {}
    for name, sp in splits.items():
        fams = sorted({s.family_id for s in sp})
        tpls = sorted({s.template_id for s in sp})
        norm_texts = {s.text.lower().strip(" .!") for s in sp}
        counts[name] = {
            "n_items": len(sp),
            "n_unique_normalized_texts": len(norm_texts),
            "n_families": len(fams),
            "n_templates": len(tpls),
            "n_intents": len({s.intent for s in sp}),
            "families": fams,
        }
        jd = Counter((s.fields["avoid_traps"], s.fields["terminate_on_trap"]) for s in sp)
        joint[name] = {f"({a}, {b})": c for (a, b), c in sorted(jd.items())}

    overlaps: dict[str, dict[str, int]] = {}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            a, b = splits[na], splits[nb]
            overlaps[f"{na}_vs_{nb}"] = {
                "family_id": len({s.family_id for s in a} & {s.family_id for s in b}),
                "template_id": len({s.template_id for s in a} & {s.template_id for s in b}),
                "normalized_text": len(
                    {s.text.lower().strip(" .!") for s in a}
                    & {s.text.lower().strip(" .!") for s in b}
                ),
            }
    oos_test = [s for s in test_s if s.intent == "out_of_scope"]
    return {
        "counts": counts,
        "overlaps": overlaps,
        "avoid_traps_vs_terminate_on_trap_joint": joint,
        "oos_test_examples_10": [
            {"family_id": s.family_id, "template_id": s.template_id, "text": s.text}
            for s in oos_test[:10]
        ],
        "oos_test_total": len(oos_test),
        "oos_test_unique_texts": len({s.text for s in oos_test}),
        "oos_test_unique_base_templates": len({s.template_id for s in oos_test}),
        "near_domain_oos_items": [{"template_id": s.template_id, "text": s.text} for s in nd_oos_s],
    }


def _evaluate_model_probs(
    name: str,
    samples_by_split: dict[str, list[NLUV2Sample]],
    probs_by_split: dict[str, dict[str, np.ndarray]],
    thr: float,
    *,
    seed_offset: int,
) -> dict[str, Any]:
    fields_no_term = tuple(f for f in FIELD_NAMES if f != "terminate_on_trap")
    out: dict[str, Any] = {"name": name, "val_threshold": float(thr), "splits": {}}
    for si, sp in enumerate(("val", "test", "negation")):
        samps = samples_by_split[sp]
        pr = probs_by_split[sp]
        ev5 = _exact_vec(samps, pr, fields=FIELD_NAMES)
        ev4 = _exact_vec(samps, pr, fields=fields_no_term)
        mc = _min_conf(pr)
        fams = [s.family_id for s in samps]
        items = [s.template_id for s in samps]
        intents = [s.intent for s in samps]
        sp_res: dict[str, Any] = {
            "exact_5_fields_item_ci": _cluster_bootstrap_mean_ci(
                ev5, items, seed=seed_offset + si * 10 + 1
            ),
            "exact_5_fields_family_ci": _cluster_bootstrap_mean_ci(
                ev5, fams, seed=seed_offset + si * 10 + 2
            ),
            "exact_4_fields_no_terminate_item_ci": _cluster_bootstrap_mean_ci(
                ev4, items, seed=seed_offset + si * 10 + 3
            ),
            "exact_4_fields_no_terminate_family_ci": _cluster_bootstrap_mean_ci(
                ev4, fams, seed=seed_offset + si * 10 + 4
            ),
            "n_rescued_without_terminate_on_trap": int(((ev4 > 0.5) & (ev5 < 0.5)).sum()),
            "confirm": _confirm_metrics(ev5, mc, thr),
        }
        if sp == "negation":
            sp_res["exact_5_fields_intent_ci"] = _cluster_bootstrap_mean_ci(
                ev5, intents, seed=seed_offset + si * 10 + 5
            )
        out["splits"][sp] = sp_res

    oos_test_s = [s for s in samples_by_split["test"] if s.intent == "out_of_scope"]
    oos_test_idx = [i for i, s in enumerate(samples_by_split["test"]) if s.intent == "out_of_scope"]
    oos_test_pr = {f: probs_by_split["test"][f][oos_test_idx] for f in FIELD_NAMES}
    out["oos_test_std"] = _oos_metrics(oos_test_s, oos_test_pr, thr)
    out["near_domain_oos"] = _oos_metrics(
        samples_by_split["near_domain_oos"], probs_by_split["near_domain_oos"], thr
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    bench = _load_bench_module()
    git_prov = bench._git_provenance()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    ref_results = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    train_s, val_s, test_s, neg_s = build_nlu_v2_splits(seed=42)
    nd_oos_s = build_near_domain_oos_v2()
    audit = _split_audit(train_s, val_s, test_s, neg_s, nd_oos_s)

    samples_by_split = {
        "val": val_s,
        "test": test_s,
        "negation": neg_s,
        "near_domain_oos": nd_oos_s,
    }
    tr_x = [s.text for s in train_s]
    texts_by_split = {k: [s.text for s in v] for k, v in samples_by_split.items()}
    peak_rss_gb = bench._check_mem("after_splits")

    # 1. TF-IDF word + LogReg (same C from val in results.json)
    cw = float(ref_results["models"]["tfidf_word_logreg"]["best_C"])
    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True)
    hw = bench._fit_linear_heads_from_features(vec_w.fit_transform(tr_x), train_s, C=cw, seed=0)
    w_probs = {
        sp: bench._predict_linear_heads(hw, vec_w.transform(tx))
        for sp, tx in texts_by_split.items()
    }
    w_ev_va = bench._evaluate_field_probs(val_s, w_probs["val"], seed=101)
    w_thr, _ = bench._select_confirm_threshold(w_ev_va)

    # 2. TF-IDF char_wb + LogReg
    cc = float(ref_results["models"]["tfidf_char_logreg"]["best_C"])
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    hc = bench._fit_linear_heads_from_features(vec_c.fit_transform(tr_x), train_s, C=cc, seed=0)
    c_probs = {
        sp: bench._predict_linear_heads(hc, vec_c.transform(tx))
        for sp, tx in texts_by_split.items()
    }
    c_ev_va = bench._evaluate_field_probs(val_s, c_probs["val"], seed=201)
    c_thr, _ = bench._select_confirm_threshold(c_ev_va)

    # 3. Frozen all-MiniLM-L6-v2 embeddings + LogReg
    ce = float(ref_results["models"]["minilm_emb_logreg"]["best_C"])
    st_enc = SentenceTransformer(bench.MODEL_ID, device=device, local_files_only=True)
    emb_tr = st_enc.encode(tr_x, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    he = bench._fit_linear_heads_from_features(emb_tr, train_s, C=ce, seed=0)
    e_probs = {
        sp: bench._predict_linear_heads(
            he, st_enc.encode(tx, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        )
        for sp, tx in texts_by_split.items()
    }
    e_ev_va = bench._evaluate_field_probs(val_s, e_probs["val"], seed=301)
    e_thr, _ = bench._select_confirm_threshold(e_ev_va)
    del st_enc
    if device == "mps":
        torch.mps.empty_cache()
    peak_rss_gb = max(peak_rss_gb, bench._check_mem("after_emb"))

    # 4. Fine-tuned all-MiniLM-L6-v2 on MPS (5 seeds, fixed lr=2e-5)
    tok = AutoTokenizer.from_pretrained(bench.MODEL_ID, local_files_only=True)
    ft_probs_seeds: list[dict[str, dict[str, np.ndarray]]] = []
    ft_seed_evals: list[dict[str, Any]] = []
    ft_seed_thrs: list[float] = []
    for seed in bench.SEEDS:
        model, info = bench._train_ft_minilm(
            train_s, val_s, tok, seed=seed, lr=FIXED_LR, device=device
        )
        pr = {
            sp: bench._predict_ft_probs(model, tok, tx, device) for sp, tx in texts_by_split.items()
        }
        ev_va = bench._evaluate_field_probs(val_s, pr["val"], seed=501 + seed)
        thr_s, _ = bench._select_confirm_threshold(ev_va)
        ft_probs_seeds.append(pr)
        ft_seed_thrs.append(thr_s)
        ev_s = _evaluate_model_probs(
            f"finetuned_minilm_mps_seed{seed}",
            samples_by_split,
            pr,
            thr_s,
            seed_offset=1000 + seed * 100,
        )
        ev_s["train_info"] = info
        ft_seed_evals.append(ev_s)
        del model
        if device == "mps":
            torch.mps.empty_cache()
        peak_rss_gb = max(peak_rss_gb, bench._check_mem(f"after_ft_seed{seed}"))

    ens_probs = {
        sp: {f: np.mean([p[sp][f] for p in ft_probs_seeds], axis=0) for f in FIELD_NAMES}
        for sp in samples_by_split
    }
    ens_ev_va = bench._evaluate_field_probs(val_s, ens_probs["val"], seed=701)
    ens_thr, _ = bench._select_confirm_threshold(ens_ev_va)

    model_evals = {
        "tfidf_word_logreg": _evaluate_model_probs(
            "tfidf_word_logreg", samples_by_split, w_probs, w_thr, seed_offset=100
        ),
        "tfidf_char_logreg": _evaluate_model_probs(
            "tfidf_char_logreg", samples_by_split, c_probs, c_thr, seed_offset=200
        ),
        "minilm_emb_logreg": _evaluate_model_probs(
            "minilm_emb_logreg", samples_by_split, e_probs, e_thr, seed_offset=300
        ),
        "finetuned_minilm_mps_ens5_exploratory": _evaluate_model_probs(
            "finetuned_minilm_mps_ens5_exploratory",
            samples_by_split,
            ens_probs,
            ens_thr,
            seed_offset=400,
        ),
    }

    # Aggregate 5-seed mean/range for fine-tuned MiniLM
    ft_mean_exact = {
        sp: np.mean([_exact_vec(samples_by_split[sp], p[sp]) for p in ft_probs_seeds], axis=0)
        for sp in ("val", "test", "negation")
    }
    ft_mean_exact_no_term = {
        sp: np.mean(
            [
                _exact_vec(
                    samples_by_split[sp],
                    p[sp],
                    fields=tuple(f for f in FIELD_NAMES if f != "terminate_on_trap"),
                )
                for p in ft_probs_seeds
            ],
            axis=0,
        )
        for sp in ("val", "test", "negation")
    }
    ft_mean5_summary: dict[str, Any] = {"splits": {}}
    for si, sp in enumerate(("val", "test", "negation")):
        samps = samples_by_split[sp]
        covs = [se["splits"][sp]["confirm"]["coverage"] for se in ft_seed_evals]
        waas = [
            se["splits"][sp]["confirm"]["wrong_auto_accepted_frac"]
            for se in ft_seed_evals
            if se["splits"][sp]["confirm"]["wrong_auto_accepted_frac"] is not None
        ]
        accs = [
            se["splits"][sp]["confirm"]["accepted_exact_match"]
            for se in ft_seed_evals
            if se["splits"][sp]["confirm"]["accepted_exact_match"] is not None
        ]
        s_entry: dict[str, Any] = {
            "exact_5_fields_seed_mean_range": {
                "mean": float(ft_mean_exact[sp].mean()),
                "min": float(
                    np.min(
                        [se["splits"][sp]["exact_5_fields_item_ci"]["mean"] for se in ft_seed_evals]
                    )
                ),
                "max": float(
                    np.max(
                        [se["splits"][sp]["exact_5_fields_item_ci"]["mean"] for se in ft_seed_evals]
                    )
                ),
            },
            "exact_5_fields_item_ci": _cluster_bootstrap_mean_ci(
                ft_mean_exact[sp], [s.template_id for s in samps], seed=2100 + si * 10
            ),
            "exact_5_fields_family_ci": _cluster_bootstrap_mean_ci(
                ft_mean_exact[sp], [s.family_id for s in samps], seed=2101 + si * 10
            ),
            "exact_4_fields_no_terminate_item_ci": _cluster_bootstrap_mean_ci(
                ft_mean_exact_no_term[sp], [s.template_id for s in samps], seed=2102 + si * 10
            ),
            "exact_4_fields_no_terminate_family_ci": _cluster_bootstrap_mean_ci(
                ft_mean_exact_no_term[sp], [s.family_id for s in samps], seed=2103 + si * 10
            ),
            "confirm_coverage_mean_range": {
                "mean": float(np.mean(covs)),
                "min": float(np.min(covs)),
                "max": float(np.max(covs)),
            },
            "confirm_wrong_auto_accepted_frac_mean_range": {
                "mean": float(np.mean(waas)),
                "min": float(np.min(waas)),
                "max": float(np.max(waas)),
            },
            "confirm_accepted_exact_mean_range": {
                "mean": float(np.mean(accs)),
                "min": float(np.min(accs)),
                "max": float(np.max(accs)),
            },
            "confirm_threshold_mean_range": {
                "mean": float(np.mean(ft_seed_thrs)),
                "min": float(np.min(ft_seed_thrs)),
                "max": float(np.max(ft_seed_thrs)),
            },
        }
        if sp == "negation":
            s_entry["exact_5_fields_intent_ci"] = _cluster_bootstrap_mean_ci(
                ft_mean_exact[sp], [s.intent for s in samps], seed=2104 + si * 10
            )
        ft_mean5_summary["splits"][sp] = s_entry

    for oos_key in ("oos_test_std", "near_domain_oos"):
        rejs = [se[oos_key]["in_scope_reject_rate"] for se in ft_seed_evals]
        fas = [se[oos_key]["in_scope_false_accept_rate"] for se in ft_seed_evals]
        afa = [se[oos_key]["false_auto_accept_rate"] for se in ft_seed_evals]
        ft_mean5_summary[oos_key] = {
            "n": ft_seed_evals[0][oos_key]["n"],
            "in_scope_reject_rate_mean_range": [
                float(np.mean(rejs)),
                float(np.min(rejs)),
                float(np.max(rejs)),
            ],
            "in_scope_false_accept_rate_mean_range": [
                float(np.mean(fas)),
                float(np.min(fas)),
                float(np.max(fas)),
            ],
            "false_auto_accept_rate_mean_range": [
                float(np.mean(afa)),
                float(np.min(afa)),
                float(np.max(afa)),
            ],
        }

    # Paired differences: item-level vs template-family cluster bootstrap (plus intent on negation)
    paired: dict[str, dict[str, Any]] = {}
    for sp in ("val", "test", "negation"):
        samps = samples_by_split[sp]
        fams = [s.family_id for s in samps]
        items = [s.template_id for s in samps]
        vecs = {
            "tfidf_word": _exact_vec(samps, w_probs[sp]),
            "tfidf_char": _exact_vec(samps, c_probs[sp]),
            "minilm_emb": _exact_vec(samps, e_probs[sp]),
            "finetuned_minilm_mean5": ft_mean_exact[sp],
        }
        pairs = (
            ("finetuned_minilm_mean5", "minilm_emb"),
            ("finetuned_minilm_mean5", "tfidf_char"),
            ("finetuned_minilm_mean5", "tfidf_word"),
            ("minilm_emb", "tfidf_char"),
            ("tfidf_char", "tfidf_word"),
        )
        sp_p: dict[str, Any] = {}
        for pi, (ka, kb) in enumerate(pairs):
            d_entry: dict[str, Any] = {
                "item_level": _paired_cluster_bootstrap_diff(
                    vecs[ka], vecs[kb], items, seed=3000 + pi
                ),
                "family_cluster": _paired_cluster_bootstrap_diff(
                    vecs[ka], vecs[kb], fams, seed=3100 + pi
                ),
            }
            if sp == "negation":
                d_entry["intent_cluster"] = _paired_cluster_bootstrap_diff(
                    vecs[ka], vecs[kb], [s.intent for s in samps], seed=3200 + pi
                )
            sp_p[f"{ka}_minus_{kb}"] = d_entry
        paired[sp] = sp_p

    # Per-item predictions on near-domain OOS for minilm_emb and tfidf_char
    nd_item_audit = []
    false_id = FIELD_LABEL_TO_ID["in_scope"]["false"]
    for i, s in enumerate(nd_oos_s):
        nd_item_audit.append(
            {
                "id": s.template_id,
                "text": s.text,
                "tfidf_char_pred_in_scope": bool(
                    c_probs["near_domain_oos"]["in_scope"][i].argmax() != false_id
                ),
                "tfidf_char_min_conf": round(float(_min_conf(c_probs["near_domain_oos"])[i]), 4),
                "minilm_emb_pred_in_scope": bool(
                    e_probs["near_domain_oos"]["in_scope"][i].argmax() != false_id
                ),
                "minilm_emb_min_conf": round(float(_min_conf(e_probs["near_domain_oos"])[i]), 4),
                "ft_ens5_pred_in_scope": bool(
                    ens_probs["near_domain_oos"]["in_scope"][i].argmax() != false_id
                ),
                "ft_ens5_min_conf": round(float(_min_conf(ens_probs["near_domain_oos"])[i]), 4),
            }
        )

    # Reproduction check against committed reports/nlu_v2/results.json (624fae3)
    repro_check = {
        "tfidf_word_test_exact_delta": float(
            model_evals["tfidf_word_logreg"]["splits"]["test"]["exact_5_fields_item_ci"]["mean"]
            - ref_results["models"]["tfidf_word_logreg"]["test"]["exact_match"]
        ),
        "tfidf_char_test_exact_delta": float(
            model_evals["tfidf_char_logreg"]["splits"]["test"]["exact_5_fields_item_ci"]["mean"]
            - ref_results["models"]["tfidf_char_logreg"]["test"]["exact_match"]
        ),
        "minilm_emb_test_exact_delta": float(
            model_evals["minilm_emb_logreg"]["splits"]["test"]["exact_5_fields_item_ci"]["mean"]
            - ref_results["models"]["minilm_emb_logreg"]["test"]["exact_match"]
        ),
        "finetuned_minilm_mean5_test_exact_delta": float(
            ft_mean5_summary["splits"]["test"]["exact_5_fields_item_ci"]["mean"]
            - ref_results["models"]["finetuned_minilm_mps"]["mean5_summary"]["test"]["exact_mean"]
        ),
    }

    payload = {
        "data_label": DATA_LABEL,
        "provenance": {
            **git_prov,
            "device": device,
            "fixed_lr_from_val_pilot": FIXED_LR,
            "seeds": list(bench.SEEDS),
            "n_bootstrap": N_BOOTSTRAP,
            "reference_results_commit": "624fae3",
            "peak_rss_gb": round(peak_rss_gb, 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        "repro_delta_vs_624fae3": repro_check,
        "split_audit": audit,
        "models": model_evals,
        "finetuned_minilm_mps_per_seed": ft_seed_evals,
        "finetuned_minilm_mps_mean5": ft_mean5_summary,
        "paired_diffs": paired,
        "near_domain_oos_item_predictions": nd_item_audit,
    }
    (OUT_DIR / "followup.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Compact CSV summary
    csv_path = OUT_DIR / "followup_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "split",
                "data_label",
                "exact_5",
                "item_ci_low",
                "item_ci_high",
                "fam_n_groups",
                "fam_ci_low",
                "fam_ci_high",
                "exact_4_no_term",
                "confirm_thr",
                "confirm_cov",
                "wrong_auto_acc_frac",
                "acc_error_rate",
            ],
        )
        w.writeheader()
        for mname, me in model_evals.items():
            for sp in ("val", "test", "negation"):
                sr = me["splits"][sp]
                cf = sr["confirm"]
                w.writerow(
                    {
                        "model": mname,
                        "split": sp,
                        "data_label": DATA_LABEL,
                        "exact_5": f"{sr['exact_5_fields_item_ci']['mean']:.4f}",
                        "item_ci_low": f"{sr['exact_5_fields_item_ci']['ci_low']:.4f}",
                        "item_ci_high": f"{sr['exact_5_fields_item_ci']['ci_high']:.4f}",
                        "fam_n_groups": sr["exact_5_fields_family_ci"]["n_groups"],
                        "fam_ci_low": f"{sr['exact_5_fields_family_ci']['ci_low']:.4f}",
                        "fam_ci_high": f"{sr['exact_5_fields_family_ci']['ci_high']:.4f}",
                        "exact_4_no_term": (
                            f"{sr['exact_4_fields_no_terminate_item_ci']['mean']:.4f}"
                        ),
                        "confirm_thr": f"{cf['threshold']:.2f}",
                        "confirm_cov": f"{cf['coverage']:.4f}",
                        "wrong_auto_acc_frac": ""
                        if cf["wrong_auto_accepted_frac"] is None
                        else f"{cf['wrong_auto_accepted_frac']:.4f}",
                        "acc_error_rate": ""
                        if cf["accepted_error_rate"] is None
                        else f"{cf['accepted_error_rate']:.4f}",
                    }
                )
        for sp in ("val", "test", "negation"):
            sr = ft_mean5_summary["splits"][sp]
            w.writerow(
                {
                    "model": "finetuned_minilm_mps_mean5",
                    "split": sp,
                    "data_label": DATA_LABEL,
                    "exact_5": f"{sr['exact_5_fields_item_ci']['mean']:.4f}",
                    "item_ci_low": f"{sr['exact_5_fields_item_ci']['ci_low']:.4f}",
                    "item_ci_high": f"{sr['exact_5_fields_item_ci']['ci_high']:.4f}",
                    "fam_n_groups": sr["exact_5_fields_family_ci"]["n_groups"],
                    "fam_ci_low": f"{sr['exact_5_fields_family_ci']['ci_low']:.4f}",
                    "fam_ci_high": f"{sr['exact_5_fields_family_ci']['ci_high']:.4f}",
                    "exact_4_no_term": f"{sr['exact_4_fields_no_terminate_item_ci']['mean']:.4f}",
                    "confirm_thr": f"{sr['confirm_threshold_mean_range']['mean']:.2f}",
                    "confirm_cov": f"{sr['confirm_coverage_mean_range']['mean']:.4f}",
                    "wrong_auto_acc_frac": (
                        f"{sr['confirm_wrong_auto_accepted_frac_mean_range']['mean']:.4f}"
                    ),
                    "acc_error_rate": (
                        f"{1.0 - sr['confirm_accepted_exact_mean_range']['mean']:.4f}"
                    ),
                }
            )

    print(f"DATA_LABEL: {DATA_LABEL}")
    print("PROVENANCE:", json.dumps(payload["provenance"], indent=2))
    print("REPRO_DELTA_VS_624FAE3:", json.dumps(repro_check, indent=2))
    print("\n--- FOLLOWUP SUMMARY CSV ---")
    print(csv_path.read_text(encoding="utf-8").strip())
    print("\n--- PAIRED DIFFS (TEST) ---")
    print(json.dumps(paired["test"], indent=2))
    print("\n--- PAIRED DIFFS (VAL) ---")
    print(json.dumps(paired["val"], indent=2))
    print("\n--- PAIRED DIFFS (NEGATION) ---")
    print(json.dumps(paired["negation"], indent=2))
    print("\n--- OOS DETECTION (STD TEST n=30 vs NEAR-DOMAIN n=20) ---")
    for mname, me in model_evals.items():
        print(mname, "STD:", me["oos_test_std"], "NEAR:", me["near_domain_oos"])
    print("finetuned_minilm_mps_mean5 STD:", ft_mean5_summary["oos_test_std"])
    print("finetuned_minilm_mps_mean5 NEAR:", ft_mean5_summary["near_domain_oos"])
    print("\n--- FT PER-SEED CONFIRM COVERAGE & WRONG AUTO-ACCEPTED ---")
    for se in ft_seed_evals:
        print(
            se["name"],
            {
                sp: {
                    "thr": se["splits"][sp]["confirm"]["threshold"],
                    "cov": round(se["splits"][sp]["confirm"]["coverage"], 4),
                    "n_wrong": se["splits"][sp]["confirm"]["n_wrong"],
                    "n_wrong_acc": se["splits"][sp]["confirm"]["n_wrong_accepted"],
                    "wrong_auto_acc": round(
                        se["splits"][sp]["confirm"]["wrong_auto_accepted_frac"] or 0.0, 4
                    ),
                    "acc_exact": se["splits"][sp]["confirm"]["accepted_exact_match"],
                }
                for sp in ("val", "test", "negation")
            },
        )
    print("\n--- FT MEAN5 CONFIRM RANGE ---")
    for sp in ("val", "test", "negation"):
        sr = ft_mean5_summary["splits"][sp]
        print(
            sp,
            "cov:",
            sr["confirm_coverage_mean_range"],
            "wrong_auto_acc:",
            sr["confirm_wrong_auto_accepted_frac_mean_range"],
            "acc_exact:",
            sr["confirm_accepted_exact_mean_range"],
        )


if __name__ == "__main__":
    main()
