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
    KNOWN_CLASS_IDS,
    NUM_CLASSES,
    REJECTION_SUBTYPES,
    SketchClass,
    cells_to_map_spec,
)

OTHER_KNOWN_CLASS_IDS: tuple[int, ...] = tuple(
    c for c in KNOWN_CLASS_IDS if c not in (SketchClass.START, SketchClass.GOAL)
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


def _macro_f1_from_cm(cm: np.ndarray, class_ids: Sequence[int]) -> float:
    f1s: list[float] = []
    for c in class_ids:
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append(float(2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _map_bootstrap_macro_f1(
    per_map_cms: np.ndarray,
    class_ids: Sequence[int],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Fast map-level cluster bootstrap of macro-F1 over `class_ids` via summed map CMs."""
    total_cm = per_map_cms.sum(axis=0)
    point = _macro_f1_from_cm(total_cm, class_ids)
    m = len(per_map_cms)
    if m <= 1:
        return (point, point, point)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_bootstrap, m))
    boots = [_macro_f1_from_cm(per_map_cms[row].sum(axis=0), class_ids) for row in idx]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (point, float(lo), float(hi))


def decode_board_constrained(probs_grid: np.ndarray) -> np.ndarray:
    """Decode (H, W, 9) probs with exactly one START and one GOAL; UNKNOWN cells stay flagged.

    - Selects the distinct pair (s, g) maximizing probs[s, START] + probs[g, GOAL] among
      cells NOT predicted UNKNOWN (falls back to all cells if fewer than 2 non-flagged exist).
    - Cells predicted UNKNOWN stay SketchClass.UNKNOWN (flagged for review).
    - Any duplicate non-selected START/GOAL predictions fall back to argmax over the other
      6 known classes {empty, wall, key, door, trap, hazard}.
    """
    h, w, _ = probs_grid.shape
    probs = probs_grid.reshape(-1, NUM_CLASSES)
    raw = probs.argmax(axis=1).astype(np.int64)
    flagged = raw == SketchClass.UNKNOWN
    cands = np.flatnonzero(~flagged)
    if len(cands) < 2:
        cands = np.arange(len(raw))

    p_s = probs[cands, SketchClass.START]
    p_g = probs[cands, SketchClass.GOAL]
    # Pick top-2 candidates for each class to find exact best distinct pair in O(N)
    s_order = np.argsort(-p_s)[:2]
    g_order = np.argsort(-p_g)[:2]
    best_score = -1.0
    best_s = int(cands[s_order[0]])
    best_g = int(cands[g_order[0]])
    for si in s_order:
        for gi in g_order:
            cs = int(cands[si])
            cg = int(cands[gi])
            if cs == cg:
                continue
            sc = float(p_s[si] + p_g[gi])
            if sc > best_score:
                best_score = sc
                best_s, best_g = cs, cg

    out = raw.copy()
    other_ids = np.asarray(OTHER_KNOWN_CLASS_IDS, dtype=np.int64)
    for i in range(len(out)):
        if i == best_s or i == best_g:
            continue
        if flagged[i]:
            out[i] = SketchClass.UNKNOWN
        elif out[i] in (SketchClass.START, SketchClass.GOAL):
            out[i] = int(other_ids[int(probs[i, other_ids].argmax())])
    out[best_s] = SketchClass.START
    out[best_g] = SketchClass.GOAL
    return out.reshape(h, w)


def calibrate_rejection_thresholds(
    known_scores: np.ndarray,
    fpr_targets: Sequence[float] = (0.01, 0.05),
) -> dict[str, dict[str, float]]:
    """Pick smallest threshold t on known calibration scores so P(score > t) <= fpr_target."""
    arr = np.asarray(known_scores, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for fpr in fpr_targets:
        q = float(1.0 - fpr)
        t = float(np.quantile(arr, q, method="higher"))
        realized = float((arr > t).mean())
        # Safety nudge in case floating ties exceed target slightly
        if realized > fpr:
            uniq = np.sort(np.unique(arr))
            for cand in uniq[uniq >= t]:
                if float((arr > cand).mean()) <= fpr:
                    t = float(cand)
                    realized = float((arr > t).mean())
                    break
        key = f"fpr_{int(round(fpr * 100))}pct"
        out[key] = {"target_fpr": float(fpr), "threshold": t, "cal_realized_fpr": realized}
    return out


def evaluate_threshold_rejection_per_subtype(
    true_label_grids: Sequence[np.ndarray],
    pred_probs_grids: Sequence[np.ndarray],
    unknown_subtype_grids: Sequence[np.ndarray],
    thresholds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compare argmax-unknown vs fixed thresholds on (1 - max_p(known)) per defect subtype."""
    yt = np.concatenate([g.reshape(-1) for g in true_label_grids])
    probs = np.concatenate([p.reshape(-1, NUM_CLASSES) for p in pred_probs_grids], axis=0)
    sub = np.concatenate([s.reshape(-1) for s in unknown_subtype_grids])
    yp = probs.argmax(axis=1)
    scores = 1.0 - probs[:, : SketchClass.UNKNOWN].max(axis=1)
    is_known = yt != SketchClass.UNKNOWN

    t1 = thresholds["fpr_1pct"]["threshold"]
    t5 = thresholds["fpr_5pct"]["threshold"]
    rules = {
        "argmax_unknown": yp == SketchClass.UNKNOWN,
        "thresh_1pct": scores > t1,
        "thresh_5pct": scores > t5,
    }
    eval_fprs = {k: float(mask[is_known].mean()) for k, mask in rules.items()}

    per_sub: dict[str, dict[str, Any]] = {}
    for sub_idx, sub_name in enumerate(REJECTION_SUBTYPES):
        is_sub = sub == sub_idx
        n_pos = int(is_sub.sum())
        if n_pos == 0:
            continue
        entry: dict[str, Any] = {
            "n_pos": n_pos,
            "n_neg_known": int(is_known.sum()),
        }
        for rname, rej_mask in rules.items():
            tp = int((rej_mask & is_sub).sum())
            fn = int((~rej_mask & is_sub).sum())
            fp = int((rej_mask & is_known).sum())
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            f1_v = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            entry[rname] = {
                "tp": tp,
                "fp_known": fp,
                "fn": fn,
                "recall": rec,
                "precision_vs_known": prec,
                "f1_vs_known": f1_v,
                "eval_fpr_known": eval_fprs[rname],
            }
        per_sub[sub_name] = entry

    overall: dict[str, Any] = {}
    is_unk = ~is_known
    for rname, rej_mask in rules.items():
        tp = int((rej_mask & is_unk).sum())
        fn = int((~rej_mask & is_unk).sum())
        fp = int((rej_mask & is_known).sum())
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f_per_map = rej_mask.reshape(len(true_label_grids), -1).sum(axis=1)
        overall[rname] = {
            "tp": tp,
            "fp_known": fp,
            "fn": fn,
            "recall": rec,
            "precision_vs_known": prec,
            "eval_fpr_known": eval_fprs[rname],
            "mean_flagged_cells_per_board": float(f_per_map.mean()),
            "frac_boards_with_any_flag": float((f_per_map > 0).mean()),
        }

    return {
        "thresholds": thresholds,
        "eval_fpr_known": eval_fprs,
        "overall": overall,
        "per_subtype": per_sub,
    }


def _evaluate_pred_grids_astar(
    pred_label_grids: Sequence[np.ndarray],
    reference_maps: Sequence[MapSpec],
    *,
    max_steps: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    n_invalid = 0
    n_changed = 0
    n_false_unsolvable = 0
    n_false_solvable = 0
    n_both_solvable = 0
    path_deltas: list[int] = []
    changed_flags: list[float] = []
    invalid_reasons: dict[str, int] = {}

    for ref_map, yp_grid in zip(reference_maps, pred_label_grids, strict=True):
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
    return {
        "n_maps": len(reference_maps),
        "invalid_parse_rate": float(n_invalid / max(1, len(reference_maps))),
        "invalid_reasons": invalid_reasons,
        "solvability_changed_rate": {"mean": chg_pt, "ci_low": chg_lo, "ci_high": chg_hi},
        "false_unsolvable_count": n_false_unsolvable,
        "false_solvable_count": n_false_solvable,
        "both_solvable_count": n_both_solvable,
        "mean_abs_path_len_delta": (float(np.mean(np.abs(path_deltas))) if path_deltas else None),
        "note": (
            "Static sketch cannot reveal moving-hazard patrol vectors; matched hazard "
            "starts inherit reference patrol specs and extra hazards are stationary."
        ),
    }


def evaluate_decoding_comparison(
    true_label_grids: Sequence[np.ndarray],
    pred_probs_grids: Sequence[np.ndarray],
    reference_maps: Sequence[MapSpec],
    *,
    max_steps: int = 100,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare raw argmax vs constrained decoding (1 start, 1 goal, unknowns stay flagged)."""
    raw_grids = [p.argmax(axis=-1).astype(np.int64) for p in pred_probs_grids]
    con_grids = [decode_board_constrained(p) for p in pred_probs_grids]

    out: dict[str, Any] = {}
    for mode, pgrids in (("raw_argmax", raw_grids), ("constrained", con_grids)):
        exact_flags = np.asarray(
            [float(np.all(yt == yp)) for yt, yp in zip(true_label_grids, pgrids, strict=True)]
        )
        flagged_counts = np.asarray([float((yp == SketchClass.UNKNOWN).sum()) for yp in pgrids])
        oracle_exact = np.asarray(
            [
                float(np.all(yt == np.where(yp == SketchClass.UNKNOWN, yt, yp)))
                for yt, yp in zip(true_label_grids, pgrids, strict=True)
            ]
        )
        silent_wrong_flags = np.asarray(
            [
                float(np.any((yp != yt) & (yp != SketchClass.UNKNOWN)))
                for yt, yp in zip(true_label_grids, pgrids, strict=True)
            ]
        )
        ex_pt, ex_lo, ex_hi = _map_bootstrap_ci(exact_flags, n_bootstrap=n_bootstrap, seed=seed)
        fl_pt, fl_lo, fl_hi = _map_bootstrap_ci(flagged_counts, n_bootstrap=n_bootstrap, seed=seed)
        or_pt, or_lo, or_hi = _map_bootstrap_ci(oracle_exact, n_bootstrap=n_bootstrap, seed=seed)
        sw_pt, sw_lo, sw_hi = _map_bootstrap_ci(
            silent_wrong_flags, n_bootstrap=n_bootstrap, seed=seed
        )
        astar = _evaluate_pred_grids_astar(
            pgrids, reference_maps, max_steps=max_steps, n_bootstrap=n_bootstrap, seed=seed
        )
        # A* solvability change specifically on boards with >=1 wrong non-flagged cell
        silent_indices = [i for i, f in enumerate(silent_wrong_flags) if f > 0.5]
        if silent_indices:
            sub_p = [pgrids[i] for i in silent_indices]
            sub_r = [reference_maps[i] for i in silent_indices]
            silent_astar = _evaluate_pred_grids_astar(
                sub_p, sub_r, max_steps=max_steps, n_bootstrap=n_bootstrap, seed=seed
            )
            n_silent_chg = int(
                silent_astar["false_unsolvable_count"] + silent_astar["false_solvable_count"]
            )
            n_silent_flagged = int(sum(1 for i in silent_indices if flagged_counts[i] > 0))
            silent_astar_summary = {
                "n_silent_boards": len(silent_indices),
                "n_silent_also_flagged": n_silent_flagged,
                "n_astar_changed_on_silent": n_silent_chg,
                "astar_changed_rate_given_silent": float(n_silent_chg / len(silent_indices)),
                "astar_changed_rate_unconditional": float(n_silent_chg / len(reference_maps)),
                "false_unsolvable_on_silent": int(silent_astar["false_unsolvable_count"]),
                "false_solvable_on_silent": int(silent_astar["false_solvable_count"]),
                "invalid_parse_rate_on_silent": float(silent_astar["invalid_parse_rate"]),
            }
        else:
            silent_astar_summary = {
                "n_silent_boards": 0,
                "n_silent_also_flagged": 0,
                "n_astar_changed_on_silent": 0,
                "astar_changed_rate_given_silent": 0.0,
                "astar_changed_rate_unconditional": 0.0,
                "false_unsolvable_on_silent": 0,
                "false_solvable_on_silent": 0,
                "invalid_parse_rate_on_silent": 0.0,
            }
        out[mode] = {
            "n_maps": len(reference_maps),
            "whole_map_exact_match": {"mean": ex_pt, "ci_low": ex_lo, "ci_high": ex_hi},
            "needs_review_mean_flagged_cells": {
                "mean": fl_pt,
                "ci_low": fl_lo,
                "ci_high": fl_hi,
            },
            "frac_boards_with_any_flag": float((flagged_counts > 0).mean()),
            "exact_match_after_oracle_review": {
                "mean": or_pt,
                "ci_low": or_lo,
                "ci_high": or_hi,
            },
            "silent_wrong_board_rate": {"mean": sw_pt, "ci_low": sw_lo, "ci_high": sw_hi},
            "silent_wrong_per_board": [int(x) for x in silent_wrong_flags],
            "silent_wrong_astar": silent_astar_summary,
            "astar_solvability_check": astar,
        }
    return out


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
    per_map_non_empty_acc = []
    per_map_cms = []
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
        ne_mask = yt != SketchClass.EMPTY
        if ne_mask.any():
            per_map_non_empty_acc.append(float((yt[ne_mask] == yp[ne_mask]).mean()))
        per_map_cms.append(confusion_matrix(yt, yp, labels=list(range(NUM_CLASSES))))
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
    ne_pt, ne_lo, ne_hi = _map_bootstrap_ci(
        np.asarray(per_map_non_empty_acc), n_bootstrap=n_bootstrap, seed=seed
    )

    yt_cat = np.concatenate(y_true_all)
    yp_cat = np.concatenate(y_pred_all)
    cm_stack = np.stack(per_map_cms, axis=0)
    cm = cm_stack.sum(axis=0)
    f1s = f1_score(yt_cat, yp_cat, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    per_class_f1 = {CLASS_NAMES[i]: float(f1s[i]) for i in range(NUM_CLASSES)}
    class_support = {CLASS_NAMES[i]: int((yt_cat == i).sum()) for i in range(NUM_CLASSES)}
    mf1_pt, mf1_lo, mf1_hi = _map_bootstrap_macro_f1(
        cm_stack, KNOWN_CLASS_IDS, n_bootstrap=n_bootstrap, seed=seed
    )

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
        "non_empty_n_cells": int((yt_cat != SketchClass.EMPTY).sum()),
        "cell_acc": {"mean": acc_pt, "ci_low": acc_lo, "ci_high": acc_hi},
        "non_empty_cell_acc": {"mean": ne_pt, "ci_low": ne_lo, "ci_high": ne_hi},
        "whole_map_exact_match": {"mean": ex_pt, "ci_low": ex_lo, "ci_high": ex_hi},
        "macro_f1_known8": {"mean": mf1_pt, "ci_low": mf1_lo, "ci_high": mf1_hi},
        "class_support": class_support,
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
        pred_label_grids = [p.argmax(axis=-1).astype(np.int64) for p in pred_probs_grids]
        out["astar_solvability_check"] = _evaluate_pred_grids_astar(
            pred_label_grids,
            reference_maps,
            max_steps=max_steps,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    return out
