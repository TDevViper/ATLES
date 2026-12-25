"""Map-level bootstrap metrics, rejection AUROC, and end-to-end A* solvability check."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from atlas.env.astar import solve_expert
from atlas.env.types import MapSpec
from atlas.vision.schema import (
    CLASS_NAMES,
    NUM_CLASSES,
    REJECTION_SUBTYPES,
    SketchClass,
    cells_to_map_spec,
)


def _map_bootstrap_ci(
    values: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap mean and 95% CI over per-MAP values (NOT individual cells)."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(arr.mean())
    if len(arr) == 1 or np.all(arr == arr[0]):
        return (point, point, point)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_bootstrap, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (point, float(lo), float(hi))


def _map_bootstrap_auroc(
    y_true_list: Sequence[np.ndarray],
    score_list: Sequence[np.ndarray],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster-bootstrap AUROC by resampling maps (not cells)."""
    yt_all = np.concatenate(y_true_list)
    sc_all = np.concatenate(score_list)
    if len(np.unique(yt_all)) < 2:
        return (float("nan"), float("nan"), float("nan"))
    point = float(roc_auc_score(yt_all, sc_all))
    rng = np.random.default_rng(seed)
    m = len(y_true_list)
    boots: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, m, size=m)
        yb = np.concatenate([y_true_list[int(i)] for i in idx])
        if len(np.unique(yb)) < 2:
            continue
        sb = np.concatenate([score_list[int(i)] for i in idx])
        boots.append(float(roc_auc_score(yb, sb)))
    if not boots:
        return (point, point, point)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (point, float(lo), float(hi))


def evaluate_board_predictions(
    true_label_grids: Sequence[np.ndarray],
    pred_probs_grids: Sequence[np.ndarray],
    reference_maps: Sequence[MapSpec] | None = None,
    *,
    unknown_subtype_grids: Sequence[np.ndarray] | None = None,
    run_astar_check: bool = True,
    max_steps: int = 100,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute map-bootstrapped vision metrics and end-to-end A* solvability impact."""
    per_map_acc = []
    per_map_exact = []
    y_true_all = []
    y_pred_all = []
    rej_y_list = []
    rej_p_unk_list = []
    rej_inv_max_known_list = []

    for yt_grid, probs_grid in zip(true_label_grids, pred_probs_grids, strict=True):
        yt = yt_grid.reshape(-1)
        yp = probs_grid.reshape(-1, NUM_CLASSES).argmax(axis=1)
        probs = probs_grid.reshape(-1, NUM_CLASSES)
        per_map_acc.append(float((yt == yp).mean()))
        per_map_exact.append(float(np.all(yt == yp)))
        y_true_all.append(yt)
        y_pred_all.append(yp)

        is_unk = (yt == SketchClass.UNKNOWN).astype(int)
        rej_y_list.append(is_unk)
        rej_p_unk_list.append(probs[:, SketchClass.UNKNOWN])
        rej_inv_max_known_list.append(1.0 - probs[:, : SketchClass.UNKNOWN].max(axis=1))

    acc_pt, acc_lo, acc_hi = _map_bootstrap_ci(
        np.asarray(per_map_acc), n_bootstrap=n_bootstrap, seed=seed
    )
    ex_pt, ex_lo, ex_hi = _map_bootstrap_ci(
        np.asarray(per_map_exact), n_bootstrap=n_bootstrap, seed=seed
    )

    yt_cat = np.concatenate(y_true_all)
    yp_cat = np.concatenate(y_pred_all)
    cm = confusion_matrix(yt_cat, yp_cat, labels=list(range(NUM_CLASSES)))
    f1s = f1_score(yt_cat, yp_cat, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    per_class_f1 = {CLASS_NAMES[i]: float(f1s[i]) for i in range(NUM_CLASSES)}

    # Overall unknown precision/recall
    is_unk_all = yt_cat == SketchClass.UNKNOWN
    pred_unk_all = yp_cat == SketchClass.UNKNOWN
    unk_tp = int((is_unk_all & pred_unk_all).sum())
    unk_fp = int((~is_unk_all & pred_unk_all).sum())
    unk_fn = int((is_unk_all & ~pred_unk_all).sum())
    unk_prec = float(unk_tp / max(1, unk_tp + unk_fp)) if (unk_tp + unk_fp) > 0 else 0.0
    unk_rec = float(unk_tp / max(1, unk_tp + unk_fn)) if (unk_tp + unk_fn) > 0 else 0.0

    auroc_p_unk, p_lo, p_hi = _map_bootstrap_auroc(
        rej_y_list, rej_p_unk_list, n_bootstrap=min(1000, n_bootstrap), seed=seed
    )
    auroc_inv_max, im_lo, im_hi = _map_bootstrap_auroc(
        rej_y_list, rej_inv_max_known_list, n_bootstrap=min(1000, n_bootstrap), seed=seed
    )

    out: dict[str, Any] = {
        "n_maps": len(true_label_grids),
        "n_cells": int(len(yt_cat)),
        "cell_acc": {"mean": acc_pt, "ci_low": acc_lo, "ci_high": acc_hi},
        "whole_map_exact_match": {"mean": ex_pt, "ci_low": ex_lo, "ci_high": ex_hi},
        "per_class_f1": per_class_f1,
        "rejection_overall": {
            "tp": unk_tp,
            "fp": unk_fp,
            "fn": unk_fn,
            "precision": unk_prec,
            "recall": unk_rec,
            "f1": per_class_f1["unknown"],
        },
        "rejection_auroc_p_unknown": {"mean": auroc_p_unk, "ci_low": p_lo, "ci_high": p_hi},
        "rejection_auroc_1_minus_max_known": {
            "mean": auroc_inv_max,
            "ci_low": im_lo,
            "ci_high": im_hi,
        },
        "confusion_matrix": cm.tolist(),
    }

    if unknown_subtype_grids is not None:
        sub_cat = np.concatenate([sg.reshape(-1) for sg in unknown_subtype_grids])
        p_unk_cat = np.concatenate(rej_p_unk_list)
        inv_mk_cat = np.concatenate(rej_inv_max_known_list)
        is_known = yt_cat != SketchClass.UNKNOWN
        per_sub: dict[str, dict[str, Any]] = {}
        for sub_idx, sub_name in enumerate(REJECTION_SUBTYPES):
            is_sub = sub_cat == sub_idx
            n_pos = int(is_sub.sum())
            n_neg = int(is_known.sum())
            if n_pos == 0:
                continue
            tp = int((pred_unk_all & is_sub).sum())
            fn = int((~pred_unk_all & is_sub).sum())
            fp = int((pred_unk_all & is_known).sum())
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1_s = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            bin_mask = is_sub | is_known
            yb = is_sub[bin_mask].astype(int)
            au_p = float(roc_auc_score(yb, p_unk_cat[bin_mask])) if len(np.unique(yb)) > 1 else 0.0
            au_m = float(roc_auc_score(yb, inv_mk_cat[bin_mask])) if len(np.unique(yb)) > 1 else 0.0
            per_sub[sub_name] = {
                "n_pos": n_pos,
                "n_neg_known": n_neg,
                "tp": tp,
                "fp_known": fp,
                "fn": fn,
                "precision_vs_known": prec,
                "recall": rec,
                "f1_vs_known": f1_s,
                "auroc_p_unknown": au_p,
                "auroc_1_minus_max_known": au_m,
            }
        out["rejection_per_subtype"] = per_sub

    if run_astar_check and reference_maps is not None:
        n_invalid = 0
        n_changed = 0
        n_false_unsolvable = 0
        n_false_solvable = 0
        n_both_solvable = 0
        path_deltas: list[int] = []
        changed_flags: list[float] = []
        invalid_reasons: dict[str, int] = {}

        for ref_map, probs_grid in zip(reference_maps, pred_probs_grids, strict=True):
            yp_grid = probs_grid.argmax(axis=-1)
            true_res = solve_expert(ref_map, avoid_traps=True, max_time_steps=max_steps)
            true_solv = bool(true_res.solvable)
            pred_spec, reason = cells_to_map_spec(yp_grid, ref_map)
            if pred_spec is None:
                n_invalid += 1
                invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
                pred_solv = False
                pred_len = None
            else:
                pred_res = solve_expert(pred_spec, avoid_traps=True, max_time_steps=max_steps)
                pred_solv = bool(pred_res.solvable)
                pred_len = len(pred_res.actions) if pred_solv else None

            changed = true_solv != pred_solv
            changed_flags.append(float(changed))
            if changed:
                n_changed += 1
                if true_solv and not pred_solv:
                    n_false_unsolvable += 1
                elif not true_solv and pred_solv:
                    n_false_solvable += 1
            elif true_solv and pred_solv and pred_len is not None:
                n_both_solvable += 1
                path_deltas.append(int(pred_len - len(true_res.actions)))

        chg_pt, chg_lo, chg_hi = _map_bootstrap_ci(
            np.asarray(changed_flags), n_bootstrap=n_bootstrap, seed=seed
        )
        out["astar_solvability_check"] = {
            "n_maps": len(reference_maps),
            "invalid_parse_rate": float(n_invalid / max(1, len(reference_maps))),
            "invalid_reasons": invalid_reasons,
            "solvability_changed_rate": {"mean": chg_pt, "ci_low": chg_lo, "ci_high": chg_hi},
            "false_unsolvable_count": n_false_unsolvable,
            "false_solvable_count": n_false_solvable,
            "both_solvable_count": n_both_solvable,
            "mean_abs_path_len_delta": (
                float(np.mean(np.abs(path_deltas))) if path_deltas else None
            ),
            "note": (
                "Static sketch cannot reveal moving-hazard patrol vectors; matched hazard "
                "starts inherit reference patrol specs and extra hazards are stationary."
            ),
        }

    return out
