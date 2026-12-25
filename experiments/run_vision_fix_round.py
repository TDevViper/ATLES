"""Module 1 Fix Round runner (branch colab-train only).

- Strictly uses splits_v2 TRAIN (training), VAL (96 maps, all 4 diffs),
  fresh synthetic 12x12 eval maps (64 maps), and a fresh disjoint synthetic
  calibration set (48 maps, master_seed=91919) for threshold selection.
- Never reads any held-out/selection/final split or real-drawing templates.
- Labels all reported metrics "synthetic, same renderer".
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from atlas.env import Difficulty, MapSpec, generate_splits, load_split
from atlas.utils import load_yaml_config, set_global_seed
from atlas.vision import (
    CLASS_NAMES,
    NUM_CLASSES,
    REJECTION_SUBTYPES,
    CellSketchCNN,
    GlyphMaskCache,
    OnTheFlySketchCellDataset,
    SketchClass,
    apply_stress_degradation,
    calibrate_rejection_thresholds,
    evaluate_board_predictions,
    evaluate_decoding_comparison,
    evaluate_threshold_rejection_per_subtype,
    hazard_directions_from_map,
    inject_unknown_cells_with_subtypes,
    map_spec_to_label_grid,
    rectify_and_crop_cells,
    render_sketch_board,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _layout_hash(spec: MapSpec) -> str:
    payload = f"{spec.height}x{spec.width}|{spec.grid.tobytes().hex()}|{spec.start}|{spec.goal}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _render_boards(
    maps: list[MapSpec],
    *,
    cell_px: int,
    seed: int,
    fonts: tuple[str, ...],
    cache: GlyphMaskCache,
    split: str,
    unknown_prob: float = 0.0,
    only_unknown_subtype: str | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    cells_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    subtypes_list: list[np.ndarray] = []
    for idx, spec in enumerate(maps):
        rng = np.random.default_rng(seed + idx * 1009)
        lg = map_spec_to_label_grid(spec)
        if unknown_prob > 0.0:
            lg, sub_grid = inject_unknown_cells_with_subtypes(
                lg, rng, prob=unknown_prob, only_subtype=only_unknown_subtype
            )
        else:
            sub_grid = np.full(lg.shape, -1, dtype=np.int64)
        hdirs = hazard_directions_from_map(spec)
        img, corners = render_sketch_board(
            lg,
            cell_px=cell_px,
            rng=rng,
            apply_perspective=True,
            apply_aug=True,
            fonts=fonts,
            cache=cache,
            split=split,
            hazard_dirs=hdirs,
            only_unknown_subtype=only_unknown_subtype,
            unknown_subtype_grid=sub_grid if unknown_prob > 0.0 else None,
        )
        cells = rectify_and_crop_cells(img, corners, spec.height, spec.width, cell_px=cell_px)
        cells_list.append(cells)
        labels_list.append(lg)
        subtypes_list.append(sub_grid)
    return cells_list, labels_list, subtypes_list


def _predict_probs(
    model: nn.Module, cells: np.ndarray, device: str, batch_size: int = 512
) -> np.ndarray:
    model.eval()
    probs_out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(cells), batch_size):
            xb = torch.as_tensor(cells[i : i + batch_size], dtype=torch.float32, device=device)
            probs_out.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
    return np.concatenate(probs_out, axis=0)


def _predict_grids(
    model: nn.Module, cells_list: list[np.ndarray], labels_list: list[np.ndarray], device: str
) -> list[np.ndarray]:
    return [
        _predict_probs(model, c, device=device).reshape(lg.shape[0], lg.shape[1], NUM_CLASSES)
        for c, lg in zip(cells_list, labels_list, strict=True)
    ]


def _load_best_model(ckpt_path: Path, device: str) -> CellSketchCNN:
    model = CellSketchCNN(num_classes=NUM_CLASSES, dropout=0.2).to(device)
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck["best_state_dict"]
    model.load_state_dict(sd)
    model.eval()
    return model


def _stress_test_error_split(
    model: nn.Module,
    val_cells_clean: list[np.ndarray],
    val_labels_clean: list[np.ndarray],
    val_maps: list[MapSpec],
    stress_cfg: dict,
    *,
    device: str,
) -> dict[str, list[dict]]:
    """Run 6x4 stress tests splitting errors into safe (pred=unknown) vs unsafe (wrong symbol)."""
    cat_cells = np.concatenate(val_cells_clean, axis=0)
    cat_labels = np.concatenate([lg.reshape(-1) for lg in val_labels_clean], axis=0)
    n_cells_per_map = val_maps[0].height * val_maps[0].width
    n_total = len(cat_labels)
    out: dict[str, list[dict]] = {}
    for kind, levels in stress_cfg.items():
        rows = []
        for lvl in levels:
            srng = np.random.default_rng(12345)
            deg = apply_stress_degradation(cat_cells, kind, float(lvl), srng)
            preds = _predict_probs(model, deg, device=device).argmax(axis=1)
            correct = preds == cat_labels
            safe_unk = (~correct) & (preds == SketchClass.UNKNOWN)
            unsafe_wrong = (~correct) & (preds != SketchClass.UNKNOWN)
            per_map_exact = [
                float(
                    np.all(
                        preds[i * n_cells_per_map : (i + 1) * n_cells_per_map]
                        == cat_labels[i * n_cells_per_map : (i + 1) * n_cells_per_map]
                    )
                )
                for i in range(len(val_maps))
            ]
            rows.append(
                {
                    "kind": kind,
                    "level": float(lvl),
                    "n_cells": int(n_total),
                    "n_correct": int(correct.sum()),
                    "n_safe_unknown": int(safe_unk.sum()),
                    "n_unsafe_wrong_symbol": int(unsafe_wrong.sum()),
                    "cell_acc": float(correct.mean()),
                    "safe_err_unknown_rate": float(safe_unk.mean()),
                    "unsafe_err_wrong_sym_rate": float(unsafe_wrong.mean()),
                    "whole_map_exact": float(np.mean(per_map_exact)),
                }
            )
        out[kind] = rows
    return out


def _evaluate_model_bundle(
    *,
    model: nn.Module,
    val_cells_clean: list[np.ndarray],
    val_labels_clean: list[np.ndarray],
    val_maps: list[MapSpec],
    val_cells_unk: list[np.ndarray],
    val_labels_unk: list[np.ndarray],
    val_subtypes_unk: list[np.ndarray],
    val12_cells: list[np.ndarray],
    val12_labels: list[np.ndarray],
    val12_maps: list[MapSpec],
    cal_cells_clean: list[np.ndarray],
    cal_labels_clean: list[np.ndarray],
    device: str,
    max_steps: int,
) -> dict:
    p10_clean = _predict_grids(model, val_cells_clean, val_labels_clean, device)
    p10_unk = _predict_grids(model, val_cells_unk, val_labels_unk, device)
    p12_clean = _predict_grids(model, val12_cells, val12_labels, device)

    # Calibrate 1% / 5% FPR thresholds strictly on disjoint synthetic calibration set
    cal_probs = np.concatenate(
        [_predict_probs(model, c, device=device) for c in cal_cells_clean], axis=0
    )
    cal_scores = 1.0 - cal_probs[:, : SketchClass.UNKNOWN].max(axis=1)
    thresholds = calibrate_rejection_thresholds(cal_scores, fpr_targets=(0.01, 0.05))

    return {
        "data_label": "synthetic, same renderer",
        "metrics_10x10_clean": evaluate_board_predictions(
            val_labels_clean,
            p10_clean,
            val_maps,
            run_astar_check=True,
            max_steps=max_steps,
            n_bootstrap=2000,
            seed=42,
        ),
        "metrics_10x10_with_unknown": evaluate_board_predictions(
            val_labels_unk,
            p10_unk,
            None,
            unknown_subtype_grids=val_subtypes_unk,
            run_astar_check=False,
            max_steps=max_steps,
            n_bootstrap=2000,
            seed=42,
        ),
        "metrics_12x12_clean": evaluate_board_predictions(
            val12_labels,
            p12_clean,
            val12_maps,
            run_astar_check=True,
            max_steps=120,
            n_bootstrap=2000,
            seed=42,
        ),
        "decoding_10x10_clean": evaluate_decoding_comparison(
            val_labels_clean, p10_clean, val_maps, max_steps=max_steps, n_bootstrap=2000, seed=42
        ),
        "decoding_12x12_clean": evaluate_decoding_comparison(
            val12_labels, p12_clean, val12_maps, max_steps=120, n_bootstrap=2000, seed=42
        ),
        "threshold_rejection_in_dist": evaluate_threshold_rejection_per_subtype(
            val_labels_unk, p10_unk, val_subtypes_unk, thresholds
        ),
        "calibration_n_cells": int(len(cal_scores)),
        "calibration_n_maps": int(len(cal_labels_clean)),
    }


def _evaluate_loo_threshold_rejection(
    *,
    v1_dir: Path,
    val_maps: list[MapSpec],
    val_fonts: tuple[str, ...],
    cal_cells_clean: list[np.ndarray],
    cache: GlyphMaskCache,
    cell_px: int,
    device: str,
) -> dict:
    out: dict = {}
    for idx_sub, held_out in enumerate(REJECTION_SUBTYPES):
        ckpt = v1_dir / f"loo_exclude_{held_out}" / "best_model.pt"
        model = _load_best_model(ckpt, device=device)
        held_cells, held_labels, held_subtypes = _render_boards(
            val_maps,
            cell_px=cell_px,
            seed=80_000 + idx_sub * 10_000,
            fonts=val_fonts,
            cache=cache,
            split="val",
            unknown_prob=0.05,
            only_unknown_subtype=held_out,
        )
        cal_probs = np.concatenate(
            [_predict_probs(model, c, device=device) for c in cal_cells_clean], axis=0
        )
        cal_scores = 1.0 - cal_probs[:, : SketchClass.UNKNOWN].max(axis=1)
        thresholds = calibrate_rejection_thresholds(cal_scores, fpr_targets=(0.01, 0.05))
        held_probs = _predict_grids(model, held_cells, held_labels, device)
        rej = evaluate_threshold_rejection_per_subtype(
            held_labels, held_probs, held_subtypes, thresholds
        )
        out[held_out] = {
            "data_label": "synthetic, same renderer",
            "checkpoint_source": str(ckpt),
            "note": (
                "Existing v1_local LOO checkpoint "
                "(commit b72b2c0, early-stopped, no stray-mark aug)."
            ),
            **rej,
        }
    return out


def _train_fixed_30ep_run(
    *,
    run_name: str,
    run_dir: Path,
    train_maps: list[MapSpec],
    val_cells_clean: list[np.ndarray],
    val_labels_clean: list[np.ndarray],
    val_cells_unk: list[np.ndarray],
    val_labels_unk: list[np.ndarray],
    train_fonts: tuple[str, ...],
    cache: GlyphMaskCache,
    cfg: dict,
    seed: int,
    device: str,
    config_sha256: str,
    git_commit: str,
    crop_jitter: bool,
    stray_mark_aug: bool,
    max_rss_gb: float,
) -> tuple[CellSketchCNN, dict]:
    """Train exactly 30 epochs with cosine decay (NO early stopping).

    Checkpoint selected per seed by:
      1) val 10x10 clean whole-board exact match (highest)
      2) tie-break by unknown-class recall on val 10x10 with_unknown (highest)
    """
    set_global_seed(seed)
    use_mps = device == "mps"
    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    t_cfg = cfg["train"]
    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    cell_px = int(d_cfg["cell_px"])
    batch_size = int(t_cfg["batch_size"])
    epochs = int(t_cfg["epochs"])
    samples_per_epoch = int(d_cfg["samples_per_epoch"])
    num_workers = int(t_cfg.get("num_workers", 0))

    train_ds = OnTheFlySketchCellDataset(
        train_maps,
        samples_per_epoch=samples_per_epoch,
        cell_px=cell_px,
        seed=seed,
        balanced=True,
        unknown_prob=float(d_cfg.get("unknown_prob", 1.0 / 9.0)),
        apply_aug=True,
        crop_jitter=crop_jitter,
        stray_mark_aug=stray_mark_aug,
        fonts=train_fonts,
        cache=cache,
        split="train",
    )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )

    model = CellSketchCNN(
        num_classes=int(m_cfg.get("num_classes", NUM_CLASSES)),
        dropout=float(m_cfg.get("dropout", 0.2)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(t_cfg["lr"]), weight_decay=float(t_cfg["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss()

    run_dir.mkdir(parents=True, exist_ok=True)
    latest_path = run_dir / "latest.pt"
    start_epoch = 0
    best_exact = -1.0
    best_unk_rec = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict] = []
    epoch_times: list[float] = []
    gpu_peak_mb = 0.0

    if latest_path.exists():
        ck = torch.load(str(latest_path), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        best_state = ck["best_state_dict"]
        best_exact = float(ck["best_exact"])
        best_unk_rec = float(ck["best_unk_rec"])
        best_epoch = int(ck["best_epoch"])
        start_epoch = int(ck["epoch"])
        history = list(ck["history"])
        epoch_times = list(ck["epoch_times"])
        gpu_peak_mb = float(ck.get("gpu_peak_mb", 0.0))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"].cpu())
        if ck.get("np_rng_state") is not None:
            np.random.set_state(ck["np_rng_state"])
        if ck.get("py_rng_state") is not None:
            random.setstate(ck["py_rng_state"])
        print(
            f"[{run_name}] resumed from epoch={start_epoch}, "
            f"best_exact={best_exact:.4f} best_unk_rec={best_unk_rec:.4f}@{best_epoch}",
            flush=True,
        )

    cat_clean = np.concatenate(val_cells_clean, axis=0)
    lbl_clean = np.stack(val_labels_clean, axis=0)
    n_maps = lbl_clean.shape[0]
    n_cells_map = lbl_clean.shape[1] * lbl_clean.shape[2]
    flat_clean = lbl_clean.reshape(n_maps, n_cells_map)

    cat_unk = np.concatenate(val_cells_unk, axis=0)
    flat_unk = np.concatenate([lg.reshape(-1) for lg in val_labels_unk], axis=0)
    unk_mask = flat_unk == SketchClass.UNKNOWN
    emp_mask = flat_unk == SketchClass.EMPTY
    sym_mask = (flat_unk >= SketchClass.START) & (flat_unk <= SketchClass.HAZARD)

    rss_peak_gb = psutil.Process().memory_info().rss / (1024**3)
    for epoch in range(start_epoch + 1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        corr = 0
        tot = 0
        for xb, yb in loader:
            xb = xb.to(device, dtype=torch.float32, non_blocking=use_cuda)
            yb = yb.to(device, dtype=torch.long, non_blocking=use_cuda)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu().item()) * len(yb)
            corr += int((logits.argmax(dim=-1) == yb).sum().cpu().item())
            tot += int(len(yb))

        # Evaluate both clean 10x10 exact match (selection) and unknown recall (tie-breaker)
        pc = _predict_probs(model, cat_clean, device=device).argmax(axis=1).reshape(n_maps, -1)
        val_clean_exact = float(np.all(pc == flat_clean, axis=1).mean())
        val_clean_acc = float((pc == flat_clean).mean())

        pu = _predict_probs(model, cat_unk, device=device).argmax(axis=1)
        val_unk_acc = float((pu == flat_unk).mean())
        emp_acc = float((pu[emp_mask] == SketchClass.EMPTY).mean()) if emp_mask.any() else 0.0
        sym_acc = float((pu[sym_mask] == flat_unk[sym_mask]).mean()) if sym_mask.any() else 0.0
        unk_rec = float((pu[unk_mask] == SketchClass.UNKNOWN).mean()) if unk_mask.any() else 0.0

        scheduler.step()
        if use_mps:
            torch.mps.synchronize()
        ep_sec = time.perf_counter() - t0
        epoch_times.append(ep_sec)
        if use_mps and hasattr(torch.mps, "current_allocated_memory"):
            gpu_peak_mb = max(gpu_peak_mb, float(torch.mps.current_allocated_memory() / (1024**2)))
        rss_gb = psutil.Process().memory_info().rss / (1024**3)
        rss_peak_gb = max(rss_peak_gb, rss_gb)
        if rss_gb > max_rss_gb:
            raise RuntimeError(f"Memory guard tripped: rss_gb={rss_gb:.2f} > {max_rss_gb:.2f}")

        # Checkpoint selection: exact match primary, unknown recall tie-break
        better = (val_clean_exact > best_exact + 1e-12) or (
            abs(val_clean_exact - best_exact) <= 1e-12 and unk_rec > best_unk_rec + 1e-12
        )
        if better:
            best_exact = val_clean_exact
            best_unk_rec = unk_rec
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        mean_loss = loss_sum / max(1, tot)
        tr_acc = corr / max(1, tot)
        lr_now = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": mean_loss,
                "train_acc": tr_acc,
                "val_clean_cell_acc": val_clean_acc,
                "val_clean_exact": val_clean_exact,
                "val_unk_cell_acc": val_unk_acc,
                "val_empty_acc": emp_acc,
                "val_sym_acc": sym_acc,
                "val_unk_recall": unk_rec,
                "lr": lr_now,
                "time_sec": ep_sec,
                "rss_gb": rss_gb,
            }
        )
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_state_dict": best_state,
            "best_exact": best_exact,
            "best_unk_rec": best_unk_rec,
            "best_epoch": best_epoch,
            "history": history,
            "epoch_times": epoch_times,
            "gpu_peak_mb": gpu_peak_mb,
            "torch_rng_state": torch.get_rng_state(),
            "np_rng_state": np.random.get_state(),
            "py_rng_state": random.getstate(),
        }
        _atomic_torch_save(payload, latest_path)
        print(
            f"[{run_name} | ep {epoch:02d}/{epochs}] loss={mean_loss:.4f} tr_acc={tr_acc:.4f} "
            f"cl_exact={val_clean_exact:.4f} cl_acc={val_clean_acc:.4f} "
            f"unk_rec={unk_rec:.3f} (emp={emp_acc:.3f} sym={sym_acc:.3f}) "
            f"best={best_exact:.4f}/{best_unk_rec:.3f}@{best_epoch} "
            f"lr={lr_now:.2e} time={ep_sec:.2f}s rss_gb={rss_peak_gb:.2f}",
            flush=True,
        )

    model.load_state_dict(best_state)
    model.eval()
    _atomic_torch_save(
        {
            "best_epoch": best_epoch,
            "best_clean_exact": best_exact,
            "best_unk_recall": best_unk_rec,
            "state_dict": best_state,
        },
        run_dir / "best_model.pt",
    )
    meta = {
        "run_name": run_name,
        "seed": seed,
        "device": device,
        "torch_version": torch.__version__,
        "config_sha256": config_sha256,
        "git_commit": git_commit,
        "crop_jitter": crop_jitter,
        "stray_mark_aug": stray_mark_aug,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_10x10_clean_exact": best_exact,
        "best_val_unk_recall": best_unk_rec,
        "mean_epoch_sec": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "gpu_peak_mem_mb": gpu_peak_mb,
        "peak_rss_gb": rss_peak_gb,
        "unknown_recall_curve": [float(h["val_unk_recall"]) for h in history],
        "history": history,
    }
    return model, meta


def _mean_range(vals: list[float]) -> dict[str, float | list[float]]:
    return {
        "mean": float(np.mean(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "values": [float(v) for v in vals],
    }


def _summarize_group(bundles: dict[str, dict], names: list[str]) -> dict:
    return {
        "data_label": "synthetic, same renderer",
        "runs": names,
        "val_10x10_clean_cell_acc": _mean_range(
            [bundles[n]["metrics_10x10_clean"]["cell_acc"]["mean"] for n in names]
        ),
        "val_10x10_clean_non_empty_acc": _mean_range(
            [bundles[n]["metrics_10x10_clean"]["non_empty_cell_acc"]["mean"] for n in names]
        ),
        "val_10x10_clean_macro_f1_known8": _mean_range(
            [bundles[n]["metrics_10x10_clean"]["macro_f1_known8"]["mean"] for n in names]
        ),
        "val_10x10_clean_exact_raw": _mean_range(
            [
                bundles[n]["decoding_10x10_clean"]["raw_argmax"]["whole_map_exact_match"]["mean"]
                for n in names
            ]
        ),
        "val_10x10_clean_exact_constrained": _mean_range(
            [
                bundles[n]["decoding_10x10_clean"]["constrained"]["whole_map_exact_match"]["mean"]
                for n in names
            ]
        ),
        "val_10x10_clean_exact_after_review": _mean_range(
            [
                bundles[n]["decoding_10x10_clean"]["constrained"][
                    "exact_match_after_oracle_review"
                ]["mean"]
                for n in names
            ]
        ),
        "val_10x10_clean_needs_review_cells": _mean_range(
            [
                bundles[n]["decoding_10x10_clean"]["constrained"][
                    "needs_review_mean_flagged_cells"
                ]["mean"]
                for n in names
            ]
        ),
        "val_10x10_clean_invalid_raw": _mean_range(
            [
                bundles[n]["decoding_10x10_clean"]["raw_argmax"]["astar_solvability_check"][
                    "invalid_parse_rate"
                ]
                for n in names
            ]
        ),
        "val_10x10_clean_invalid_constrained": _mean_range(
            [
                bundles[n]["decoding_10x10_clean"]["constrained"]["astar_solvability_check"][
                    "invalid_parse_rate"
                ]
                for n in names
            ]
        ),
        "val_12x12_clean_cell_acc": _mean_range(
            [bundles[n]["metrics_12x12_clean"]["cell_acc"]["mean"] for n in names]
        ),
        "val_12x12_clean_non_empty_acc": _mean_range(
            [bundles[n]["metrics_12x12_clean"]["non_empty_cell_acc"]["mean"] for n in names]
        ),
        "val_12x12_clean_macro_f1_known8": _mean_range(
            [bundles[n]["metrics_12x12_clean"]["macro_f1_known8"]["mean"] for n in names]
        ),
        "val_12x12_clean_exact_raw": _mean_range(
            [
                bundles[n]["decoding_12x12_clean"]["raw_argmax"]["whole_map_exact_match"]["mean"]
                for n in names
            ]
        ),
        "val_12x12_clean_exact_constrained": _mean_range(
            [
                bundles[n]["decoding_12x12_clean"]["constrained"]["whole_map_exact_match"]["mean"]
                for n in names
            ]
        ),
    }


def _aggregate_stress_suites(stress_by_run: dict[str, dict]) -> dict[str, list[dict]]:
    names = list(stress_by_run.keys())
    kinds = list(stress_by_run[names[0]].keys())
    out: dict[str, list[dict]] = {}
    for kind in kinds:
        n_lvls = len(stress_by_run[names[0]][kind])
        rows = []
        for li in range(n_lvls):
            lvl = stress_by_run[names[0]][kind][li]["level"]
            items = [stress_by_run[n][kind][li] for n in names]
            rows.append(
                {
                    "kind": kind,
                    "level": lvl,
                    "cell_acc": _mean_range([x["cell_acc"] for x in items]),
                    "safe_err_unknown_rate": _mean_range(
                        [x["safe_err_unknown_rate"] for x in items]
                    ),
                    "unsafe_err_wrong_sym_rate": _mean_range(
                        [x["unsafe_err_wrong_sym_rate"] for x in items]
                    ),
                    "whole_map_exact": _mean_range([x["whole_map_exact"] for x in items]),
                }
            )
        out[kind] = rows
    return out


def _save_confusion_csv(cm: list[list[int]], path: Path) -> None:
    df = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    )
    df.to_csv(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 1 Fix Round (branch colab-train).")
    parser.add_argument("--config", type=Path, default=Path("configs/vision_v1_fix.yaml"))
    parser.add_argument("--v1-dir", type=Path, default=Path("checkpoints_colab/vision_v1_local"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints_colab/vision_v1_fix"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--git-commit", type=str, default=None)
    parser.add_argument("--posthoc-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    t_cfg = cfg["train"]
    d_cfg = cfg["data"]
    device = args.device or str(t_cfg.get("device", "mps"))
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("ERROR: MPS requested but not available.")
    git_commit = args.git_commit or _git_commit()
    config_sha256 = _sha256(args.config)
    max_rss_gb = float(t_cfg.get("max_rss_gb", 10.0))
    cell_px = int(d_cfg["cell_px"])
    max_steps = int(cfg.get("max_steps", 100))

    train_maps = load_split(Path(cfg["split_dir"]), "train")
    val_maps = load_split(Path(cfg["split_dir"]), "val")  # ALL 96 maps
    val_12_maps = generate_splits(
        difficulties=[
            Difficulty.STATIC_MAZE,
            Difficulty.KEYS_DOORS,
            Difficulty.TRAPS,
            Difficulty.MOVING_HAZARDS,
        ],
        families_per_difficulty={"val12": int(d_cfg.get("val_12x12_families", 8))},
        variants_per_family=int(d_cfg.get("val_12x12_variants", 2)),
        size=12,
        master_seed=int(d_cfg.get("val_12x12_seed", 88881)),
    )["val12"]

    # Disjoint synthetic calibration maps (NEVER any eval val map or train map!)
    cal_maps = generate_splits(
        difficulties=[
            Difficulty.STATIC_MAZE,
            Difficulty.KEYS_DOORS,
            Difficulty.TRAPS,
            Difficulty.MOVING_HAZARDS,
        ],
        families_per_difficulty={"cal": int(d_cfg.get("cal_families_per_diff", 12))},
        variants_per_family=int(d_cfg.get("cal_variants_per_family", 1)),
        size=10,
        master_seed=int(d_cfg.get("cal_seed", 91919)),
    )["cal"]
    val_hashes = {_layout_hash(m) for m in val_maps}
    cal_hashes = {_layout_hash(m) for m in cal_maps}
    train_hashes = {_layout_hash(m) for m in train_maps}
    assert not (cal_hashes & val_hashes), "Calibration maps overlap val eval maps!"
    assert not (cal_hashes & train_hashes), "Calibration maps overlap train maps!"

    train_fonts = tuple(str(f) for f in d_cfg["train_fonts"])
    val_fonts = tuple(str(f) for f in d_cfg["val_fonts"])
    cache = GlyphMaskCache(train_fonts, val_fonts, cell_px=cell_px, enabled=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()

    val_cells_clean, val_labels_clean, _ = _render_boards(
        val_maps, cell_px=cell_px, seed=50_000, fonts=val_fonts, cache=cache, split="val"
    )
    val_cells_unk, val_labels_unk, val_subtypes_unk = _render_boards(
        val_maps,
        cell_px=cell_px,
        seed=60_000,
        fonts=val_fonts,
        cache=cache,
        split="val",
        unknown_prob=float(d_cfg.get("val_eval_unknown_prob", 0.04)),
    )
    val12_cells, val12_labels, _ = _render_boards(
        val_12_maps, cell_px=cell_px, seed=70_000, fonts=val_fonts, cache=cache, split="val"
    )
    cal_cells_clean, cal_labels_clean, _ = _render_boards(
        cal_maps, cell_px=cell_px, seed=91_919, fonts=val_fonts, cache=cache, split="val"
    )

    print(
        f"FIX ROUND device={device} | torch={torch.__version__} | commit={git_commit[:7]} | "
        f"val_10={len(val_maps)} | val_12={len(val_12_maps)} | cal_10={len(cal_maps)} "
        f"(0 hash overlap vs train/val)",
        flush=True,
    )

    # Phase A: Post-hoc evaluation on existing v1_local checkpoints (NO retraining)
    v1_dir = Path(args.v1_dir)
    v1_bundles: dict[str, dict] = {}
    for s in (0, 1, 2):
        rname = f"cnn_seed{s}"
        m = _load_best_model(v1_dir / rname / "best_model.pt", device=device)
        v1_bundles[rname] = _evaluate_model_bundle(
            model=m,
            val_cells_clean=val_cells_clean,
            val_labels_clean=val_labels_clean,
            val_maps=val_maps,
            val_cells_unk=val_cells_unk,
            val_labels_unk=val_labels_unk,
            val_subtypes_unk=val_subtypes_unk,
            val12_cells=val12_cells,
            val12_labels=val12_labels,
            val12_maps=val_12_maps,
            cal_cells_clean=cal_cells_clean,
            cal_labels_clean=cal_labels_clean,
            device=device,
            max_steps=max_steps,
        )
    v1_loo_thresh = _evaluate_loo_threshold_rejection(
        v1_dir=v1_dir,
        val_maps=val_maps,
        val_fonts=val_fonts,
        cal_cells_clean=cal_cells_clean,
        cache=cache,
        cell_px=cell_px,
        device=device,
    )
    posthoc_report = {
        "data_label": "synthetic, same renderer",
        "source_dir": str(v1_dir),
        "calibration_set": {
            "master_seed": int(d_cfg.get("cal_seed", 91919)),
            "n_maps": len(cal_maps),
            "n_cells": int(len(cal_maps) * 100),
            "overlap_vs_val_hashes": 0,
            "overlap_vs_train_hashes": 0,
        },
        "v1_3seed_summary": _summarize_group(v1_bundles, ["cnn_seed0", "cnn_seed1", "cnn_seed2"]),
        "v1_per_seed": v1_bundles,
        "v1_loo_threshold_rejection": v1_loo_thresh,
    }
    (out_dir / "posthoc_v1_report.json").write_text(
        json.dumps(posthoc_report, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== PHASE A POST-HOC (v1_local, NO RETRAINING) SAVED ===", flush=True)
    if args.posthoc_only:
        return

    # Phase B: 30-epoch retraining (NO early stopping), stray_mark_aug=True (0..2)
    # Selection rule: val 10x10 clean exact match, ties by unknown recall
    crop_jitter = bool(d_cfg.get("crop_jitter", True))
    stray_mark_aug = bool(d_cfg.get("stray_mark_aug", True))
    seeds = [int(s) for s in t_cfg["seeds"]]
    nj_seeds = [int(s) for s in t_cfg["nojitter_seeds"]]
    stress_cfg = cfg["stress_tests"]

    jitter_bundles: dict[str, dict] = {}
    jitter_metas: dict[str, dict] = {}
    jitter_stress: dict[str, dict] = {}
    for s in seeds:
        rname = f"cnn_seed{s}"
        model, meta = _train_fixed_30ep_run(
            run_name=rname,
            run_dir=out_dir / rname,
            train_maps=train_maps,
            val_cells_clean=val_cells_clean,
            val_labels_clean=val_labels_clean,
            val_cells_unk=val_cells_unk,
            val_labels_unk=val_labels_unk,
            train_fonts=train_fonts,
            cache=cache,
            cfg=cfg,
            seed=s,
            device=device,
            config_sha256=config_sha256,
            git_commit=git_commit,
            crop_jitter=crop_jitter,
            stray_mark_aug=stray_mark_aug,
            max_rss_gb=max_rss_gb,
        )
        bun = _evaluate_model_bundle(
            model=model,
            val_cells_clean=val_cells_clean,
            val_labels_clean=val_labels_clean,
            val_maps=val_maps,
            val_cells_unk=val_cells_unk,
            val_labels_unk=val_labels_unk,
            val_subtypes_unk=val_subtypes_unk,
            val12_cells=val12_cells,
            val12_labels=val12_labels,
            val12_maps=val_12_maps,
            cal_cells_clean=cal_cells_clean,
            cal_labels_clean=cal_labels_clean,
            device=device,
            max_steps=max_steps,
        )
        _save_confusion_csv(
            bun["metrics_10x10_with_unknown"]["confusion_matrix"],
            out_dir / rname / "confusion_matrix_10x10_unk.csv",
        )
        jitter_bundles[rname] = bun
        jitter_metas[rname] = meta
        jitter_stress[rname] = _stress_test_error_split(
            model, val_cells_clean, val_labels_clean, val_maps, stress_cfg, device=device
        )

    nj_bundles: dict[str, dict] = {}
    nj_metas: dict[str, dict] = {}
    nj_stress: dict[str, dict] = {}
    for s in nj_seeds:
        rname = f"cnn_seed{s}_nojitter"
        model, meta = _train_fixed_30ep_run(
            run_name=rname,
            run_dir=out_dir / rname,
            train_maps=train_maps,
            val_cells_clean=val_cells_clean,
            val_labels_clean=val_labels_clean,
            val_cells_unk=val_cells_unk,
            val_labels_unk=val_labels_unk,
            train_fonts=train_fonts,
            cache=cache,
            cfg=cfg,
            seed=s,
            device=device,
            config_sha256=config_sha256,
            git_commit=git_commit,
            crop_jitter=False,
            stray_mark_aug=stray_mark_aug,
            max_rss_gb=max_rss_gb,
        )
        bun = _evaluate_model_bundle(
            model=model,
            val_cells_clean=val_cells_clean,
            val_labels_clean=val_labels_clean,
            val_maps=val_maps,
            val_cells_unk=val_cells_unk,
            val_labels_unk=val_labels_unk,
            val_subtypes_unk=val_subtypes_unk,
            val12_cells=val12_cells,
            val12_labels=val12_labels,
            val12_maps=val_12_maps,
            cal_cells_clean=cal_cells_clean,
            cal_labels_clean=cal_labels_clean,
            device=device,
            max_steps=max_steps,
        )
        _save_confusion_csv(
            bun["metrics_10x10_with_unknown"]["confusion_matrix"],
            out_dir / rname / "confusion_matrix_10x10_unk.csv",
        )
        nj_bundles[rname] = bun
        nj_metas[rname] = meta
        nj_stress[rname] = _stress_test_error_split(
            model, val_cells_clean, val_labels_clean, val_maps, stress_cfg, device=device
        )

    # Save CSVs & JSON report
    thresh_rows = []
    for grp_name, bdict in [("fix_jitter_on", jitter_bundles), ("v1_local", v1_bundles)]:
        for rname, bun in bdict.items():
            tr = bun["threshold_rejection_in_dist"]
            t1 = tr["thresholds"]["fpr_1pct"]["threshold"]
            t5 = tr["thresholds"]["fpr_5pct"]["threshold"]
            for sub, sdata in tr["per_subtype"].items():
                for mode in ("argmax_unknown", "thresh_1pct", "thresh_5pct"):
                    thresh_rows.append(
                        {
                            "group": grp_name,
                            "run": rname,
                            "subtype": sub,
                            "method": mode,
                            "t_1pct": t1,
                            "t_5pct": t5,
                            "n_pos": sdata["n_pos"],
                            "n_neg_known": sdata["n_neg_known"],
                            **sdata[mode],
                        }
                    )
    for sub, lv in v1_loo_thresh.items():
        t1 = lv["thresholds"]["fpr_1pct"]["threshold"]
        t5 = lv["thresholds"]["fpr_5pct"]["threshold"]
        sdata = lv["per_subtype"][sub]
        for mode in ("argmax_unknown", "thresh_1pct", "thresh_5pct"):
            thresh_rows.append(
                {
                    "group": "v1_local_loo_heldout",
                    "run": f"loo_exclude_{sub}",
                    "subtype": sub,
                    "method": mode,
                    "t_1pct": t1,
                    "t_5pct": t5,
                    "n_pos": sdata["n_pos"],
                    "n_neg_known": sdata["n_neg_known"],
                    **sdata[mode],
                }
            )
    pd.DataFrame(thresh_rows).to_csv(out_dir / "threshold_rejection_table.csv", index=False)

    stress_rows = []
    for grp_name, sdict in [("jitter_on", jitter_stress), ("jitter_off", nj_stress)]:
        for rname, sd in sdict.items():
            for _k, rows in sd.items():
                for r in rows:
                    stress_rows.append({"group": grp_name, "run": rname, **r})
    pd.DataFrame(stress_rows).to_csv(out_dir / "stress_tests_error_split.csv", index=False)

    curve_rows = []
    for mdict in (jitter_metas, nj_metas):
        for rname, meta in mdict.items():
            for h in meta["history"]:
                curve_rows.append({"run": rname, **h})
    pd.DataFrame(curve_rows).to_csv(out_dir / "training_curves_30ep.csv", index=False)

    full_report = {
        "data_label": "synthetic, same renderer",
        "stray_mark_ground_truth": "original cell class (NOT unknown)",
        "checkpoint_selection_rule": "max val_10x10_clean_exact, ties by val_unk_recall",
        "calibration_set": posthoc_report["calibration_set"],
        "fix_jitter_on_summary": _summarize_group(jitter_bundles, list(jitter_bundles.keys())),
        "fix_jitter_off_summary": _summarize_group(nj_bundles, list(nj_bundles.keys())),
        "fix_jitter_on_per_seed": jitter_bundles,
        "fix_jitter_off_per_seed": nj_bundles,
        "fix_jitter_on_meta": jitter_metas,
        "fix_jitter_off_meta": nj_metas,
        "stress_jitter_on_summary": _aggregate_stress_suites(jitter_stress),
        "stress_jitter_off_summary": _aggregate_stress_suites(nj_stress),
        "stress_jitter_on_per_seed": jitter_stress,
        "stress_jitter_off_per_seed": nj_stress,
        "v1_posthoc_reference": posthoc_report,
    }
    (out_dir / "full_fix_report.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )

    peak_rss_gb = float(
        max(
            [m["peak_rss_gb"] for m in jitter_metas.values()]
            + [m["peak_rss_gb"] for m in nj_metas.values()]
            + [psutil.Process().memory_info().rss / (1024**3)]
        )
    )
    run_meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "config_path": str(args.config),
        "config_sha256": config_sha256,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "device": device,
        "torch_version": torch.__version__,
        "epochs": int(t_cfg["epochs"]),
        "early_stopping": False,
        "checkpoint_select": str(t_cfg["checkpoint_select"]),
        "crop_jitter": crop_jitter,
        "stray_mark_aug": stray_mark_aug,
        "max_rss_gb": max_rss_gb,
        "peak_rss_gb": peak_rss_gb,
        "total_wall_sec": float(time.perf_counter() - t0_all),
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(run_meta, indent=2) + "\n", encoding="utf-8"
    )

    # SHA-256 manifest of every file under out_dir
    manifest: dict[str, dict[str, str | int]] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(out_dir).as_posix()
            manifest[rel] = {"size_bytes": int(p.stat().st_size), "sha256": _sha256(p)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== FIX ROUND 30-EP SUMMARY (synthetic, same renderer) ===", flush=True)
    print(json.dumps(full_report["fix_jitter_on_summary"], indent=2), flush=True)
    print("\n=== JITTER-OFF ABLATION 30-EP SUMMARY (synthetic, same renderer) ===", flush=True)
    print(json.dumps(full_report["fix_jitter_off_summary"], indent=2), flush=True)
    print(
        f"\nDONE total_wall_sec={run_meta['total_wall_sec']:.1f}s peak_rss_gb={peak_rss_gb:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
