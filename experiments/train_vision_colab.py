"""Module 1 full synthetic benchmark trainer (branch colab-train only).

Executes strictly on splits_v2 TRAIN (training) and VAL (all 96 maps, all 4 difficulties).
Never touches dev_test, selection holdout, or locked final split.
Never touches real-drawing target sheets.
All reported numbers are explicitly labelled "synthetic, same renderer".
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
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
    DEFAULT_FALLBACK_FONT,
    NUM_CLASSES,
    REJECTION_SUBTYPES,
    CellSketchCNN,
    ClassicalPixelBaseline,
    GlyphMaskCache,
    OnTheFlySketchCellDataset,
    apply_stress_degradation,
    evaluate_board_predictions,
    hazard_directions_from_map,
    inject_unknown_cells,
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


def _resolve_fonts(font_list: list[str]) -> tuple[str, ...]:
    existing = [f for f in font_list if Path(f).exists()]
    if not existing:
        return (DEFAULT_FALLBACK_FONT,)
    return tuple(existing)


def _predict_cnn_probs(
    model: nn.Module, cells: np.ndarray, device: str, batch_size: int = 512
) -> np.ndarray:
    model.eval()
    probs_out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(cells), batch_size):
            xb = torch.as_tensor(cells[i : i + batch_size], dtype=torch.float32, device=device)
            probs_out.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
    return np.concatenate(probs_out, axis=0)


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
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    cells_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for idx, spec in enumerate(maps):
        rng = np.random.default_rng(seed + idx * 1009)
        lg = map_spec_to_label_grid(spec)
        if unknown_prob > 0.0:
            lg = inject_unknown_cells(lg, rng, prob=unknown_prob)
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
        )
        cells = rectify_and_crop_cells(img, corners, spec.height, spec.width, cell_px=cell_px)
        cells_list.append(cells)
        labels_list.append(lg)
    return cells_list, labels_list


def _score_boards(
    predictor_fn,
    cells_list: list[np.ndarray],
    labels_list: list[np.ndarray],
    maps: list[MapSpec] | None,
    *,
    run_astar_check: bool,
    max_steps: int,
    n_bootstrap: int = 2000,
) -> dict:
    probs_grids = [
        predictor_fn(c).reshape(lg.shape[0], lg.shape[1], NUM_CLASSES)
        for c, lg in zip(cells_list, labels_list, strict=True)
    ]
    res = evaluate_board_predictions(
        labels_list,
        probs_grids,
        reference_maps=maps,
        run_astar_check=run_astar_check,
        max_steps=max_steps,
        n_bootstrap=n_bootstrap,
        seed=42,
    )
    res["data_label"] = "synthetic, same renderer"
    return res


def _save_confusion_csv(cm: list[list[int]], path: Path) -> None:
    df = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    )
    df.to_csv(path)


def _benchmark_cache_vs_uncached(
    train_maps: list[MapSpec],
    train_fonts: tuple[str, ...],
    val_fonts: tuple[str, ...],
    *,
    cell_px: int,
    batch_n: int = 1200,
) -> dict:
    """Compare rendering speed and pixel distribution (mean/std) cached vs uncached."""
    cache_on = GlyphMaskCache(train_fonts, val_fonts, cell_px=cell_px, enabled=True)
    cache_off = GlyphMaskCache(train_fonts, val_fonts, cell_px=cell_px, enabled=False)

    ds_on = OnTheFlySketchCellDataset(
        train_maps,
        samples_per_epoch=batch_n,
        cell_px=cell_px,
        seed=123,
        fonts=train_fonts,
        cache=cache_on,
        split="train",
    )
    ds_off = OnTheFlySketchCellDataset(
        train_maps,
        samples_per_epoch=batch_n,
        cell_px=cell_px,
        seed=123,
        fonts=train_fonts,
        cache=cache_off,
        split="train",
    )

    t0 = time.perf_counter()
    xs_off = np.stack([ds_off[i][0] for i in range(batch_n)], axis=0)
    t_off = time.perf_counter() - t0

    # Warm-up cache lightly vs measure steady-state cached timing
    t1 = time.perf_counter()
    xs_on = np.stack([ds_on[i][0] for i in range(batch_n)], axis=0)
    t_on = time.perf_counter() - t1

    est_epoch_uncached = t_off * (60_000 / batch_n)
    est_epoch_cached = t_on * (60_000 / batch_n)
    max_diff = float(np.abs(xs_on - xs_off).max())
    return {
        "n_cells_bench": batch_n,
        "uncached_sec": t_off,
        "cached_sec": t_on,
        "est_60k_epoch_uncached_sec": est_epoch_uncached,
        "est_60k_epoch_cached_sec": est_epoch_cached,
        "speedup_ratio": float(t_off / max(1e-9, t_on)),
        "uncached_pixel_mean": float(xs_off.mean()),
        "uncached_pixel_std": float(xs_off.std()),
        "cached_pixel_mean": float(xs_on.mean()),
        "cached_pixel_std": float(xs_on.std()),
        "max_abs_diff_same_seed": max_diff,
        "cache_ram_mb": float(cache_on.size_bytes() / (1024**2)),
    }


def _train_one_cnn_run(
    *,
    run_name: str,
    run_dir: Path,
    train_maps: list[MapSpec],
    val_cells_es: list[np.ndarray],
    val_labels_es: list[np.ndarray],
    train_fonts: tuple[str, ...],
    cache: GlyphMaskCache,
    cfg: dict,
    seed: int,
    device: str,
    exclude_subtype: str | None = None,
    epochs_override: int | None = None,
    samples_override: int | None = None,
) -> tuple[CellSketchCNN, dict]:
    set_global_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    t_cfg = cfg["train"]
    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    use_cuda = device.startswith("cuda")
    cell_px = int(d_cfg["cell_px"])
    batch_size = int(t_cfg["batch_size"])
    epochs = int(epochs_override if epochs_override is not None else t_cfg["epochs"])
    patience = int(t_cfg.get("early_stop_patience", 5))
    samples_per_epoch = int(
        samples_override if samples_override is not None else d_cfg["samples_per_epoch"]
    )
    num_workers = int(t_cfg.get("num_workers", 2)) if use_cuda else 0

    train_ds = OnTheFlySketchCellDataset(
        train_maps,
        samples_per_epoch=samples_per_epoch,
        cell_px=cell_px,
        seed=seed,
        balanced=True,
        unknown_prob=float(d_cfg.get("unknown_prob", 1.0 / 9.0)),
        apply_aug=True,
        fonts=train_fonts,
        cache=cache,
        split="train",
        exclude_subtype=exclude_subtype,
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
    best_val_acc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict] = []
    epoch_times: list[float] = []
    gpu_peak_mb = 0.0
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    # Resume if latest.pt exists
    if latest_path.exists():
        ck = torch.load(str(latest_path), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        best_state = ck["best_state_dict"]
        best_val_acc = float(ck["best_val_acc"])
        best_epoch = int(ck["best_epoch"])
        no_improve = int(ck["no_improve"])
        start_epoch = int(ck["epoch"])
        history = list(ck["history"])
        epoch_times = list(ck["epoch_times"])
        gpu_peak_mb = float(ck.get("gpu_peak_mb", 0.0))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"].cpu())
        if use_cuda and ck.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng_state"]])
        if ck.get("np_rng_state") is not None:
            np.random.set_state(ck["np_rng_state"])
        if ck.get("py_rng_state") is not None:
            random.setstate(ck["py_rng_state"])
        print(
            f"[{run_name}] resumed from epoch={start_epoch}, best_val_acc={best_val_acc:.4f}",
            flush=True,
        )

    val_cat_cells = np.concatenate(val_cells_es, axis=0)
    val_cat_labels = np.concatenate([lg.reshape(-1) for lg in val_labels_es], axis=0)

    rss_peak_gb = psutil.Process().memory_info().rss / (1024**3)
    for epoch in range(start_epoch + 1, epochs + 1):
        if no_improve >= patience:
            print(f"[{run_name}] already reached early-stop patience={patience}", flush=True)
            break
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

        val_probs = _predict_cnn_probs(model, val_cat_cells, device=device)
        val_preds = val_probs.argmax(axis=1)
        val_acc = float((val_preds == val_cat_labels).mean())
        emp_mask = val_cat_labels == 0
        sym_mask = (val_cat_labels >= 2) & (val_cat_labels <= 7)
        unk_mask = val_cat_labels == 8
        emp_acc = float((val_preds[emp_mask] == 0).mean()) if emp_mask.any() else 0.0
        sym_acc = (
            float((val_preds[sym_mask] == val_cat_labels[sym_mask]).mean())
            if sym_mask.any()
            else 0.0
        )
        unk_acc = float((val_preds[unk_mask] == 8).mean()) if unk_mask.any() else 0.0
        scheduler.step()
        ep_sec = time.perf_counter() - t0
        epoch_times.append(ep_sec)
        if use_cuda:
            gpu_peak_mb = max(gpu_peak_mb, float(torch.cuda.max_memory_allocated() / (1024**2)))
        rss_peak_gb = max(rss_peak_gb, psutil.Process().memory_info().rss / (1024**3))

        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        mean_loss = loss_sum / max(1, tot)
        tr_acc = corr / max(1, tot)
        history.append(
            {
                "epoch": epoch,
                "train_loss": mean_loss,
                "train_acc": tr_acc,
                "val_cell_acc": val_acc,
                "val_empty_acc": emp_acc,
                "val_sym_acc": sym_acc,
                "val_unk_acc": unk_acc,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "time_sec": ep_sec,
                "gpu_peak_mem_mb": gpu_peak_mb,
                "no_improve": no_improve,
            }
        )
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_state_dict": best_state,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "no_improve": no_improve,
            "history": history,
            "epoch_times": epoch_times,
            "gpu_peak_mb": gpu_peak_mb,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if use_cuda else None,
            "np_rng_state": np.random.get_state(),
            "py_rng_state": random.getstate(),
        }
        _atomic_torch_save(payload, latest_path)
        print(
            f"[{run_name} | ep {epoch:02d}/{epochs}] loss={mean_loss:.4f} tr_acc={tr_acc:.4f} "
            f"val_acc={val_acc:.4f} (emp={emp_acc:.3f} sym={sym_acc:.3f} unk={unk_acc:.3f}) "
            f"best={best_val_acc:.4f}@{best_epoch} "
            f"time={ep_sec:.2f}s gpu_mb={gpu_peak_mb:.1f} rss_gb={rss_peak_gb:.2f} "
            f"pat={no_improve}/{patience}",
            flush=True,
        )
        if no_improve >= patience:
            print(f"[{run_name}] early stopped at epoch {epoch} (best={best_epoch})", flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()
    _atomic_torch_save(
        {"best_epoch": best_epoch, "best_val_acc": best_val_acc, "state_dict": best_state},
        run_dir / "best_model.pt",
    )
    meta = {
        "run_name": run_name,
        "seed": seed,
        "exclude_subtype": exclude_subtype,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_cell_acc": best_val_acc,
        "mean_epoch_sec": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "gpu_peak_mem_mb": gpu_peak_mb,
        "peak_rss_gb": rss_peak_gb,
        "history": history,
    }
    return model, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 1 full synthetic vision suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/vision_v1.yaml"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--git-commit", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    t_cfg = cfg["train"]
    d_cfg = cfg["data"]
    device = args.device or (
        "cuda" if torch.cuda.is_available() else str(t_cfg.get("device", "cpu"))
    )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA requested but not available.")

    out_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_px = int(d_cfg["cell_px"])
    max_steps = int(cfg.get("max_steps", 100))

    train_maps = load_split(Path(cfg["split_dir"]), "train")
    val_maps = load_split(Path(cfg["split_dir"]), "val")  # ALL 96 maps, ALL 4 diffs!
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

    train_fonts = _resolve_fonts(list(d_cfg["train_fonts"]))
    val_fonts = _resolve_fonts(list(d_cfg["val_fonts"]))
    cache = GlyphMaskCache(train_fonts, val_fonts, cell_px=cell_px, enabled=True)

    print(
        f"train_fonts={len(train_fonts)} | val_fonts={len(val_fonts)} | "
        f"train_maps={len(train_maps)} | val_maps={len(val_maps)} | val_12={len(val_12_maps)}",
        flush=True,
    )

    t_suite0 = time.perf_counter()

    # 1. Cache vs uncached benchmark & statistical match (Rule 2)
    cache_bench = _benchmark_cache_vs_uncached(
        train_maps, train_fonts, val_fonts, cell_px=cell_px, batch_n=1200
    )
    print("\n=== CACHE BENCHMARK (1200 cells) ===", flush=True)
    print(json.dumps(cache_bench, indent=2), flush=True)

    # Render fixed synthetic validation boards ONCE using the 4 disjoint val_fonts
    val_cells_clean, val_labels_clean = _render_boards(
        val_maps, cell_px=cell_px, seed=50_000, fonts=val_fonts, cache=cache, split="val"
    )
    val_cells_unk, val_labels_unk = _render_boards(
        val_maps,
        cell_px=cell_px,
        seed=60_000,
        fonts=val_fonts,
        cache=cache,
        split="val",
        unknown_prob=float(d_cfg.get("val_eval_unknown_prob", 0.04)),
    )
    val12_cells, val12_labels = _render_boards(
        val_12_maps, cell_px=cell_px, seed=70_000, fonts=val_fonts, cache=cache, split="val"
    )

    # 2. Main 3-seed CNN training (60k/ep, up to 30 ep, patience 5, batch 256, seeds 0,1,2)
    seeds = [int(s) for s in t_cfg["seeds"]]
    seed_results: dict[str, dict] = {}
    seed_metas: dict[str, dict] = {}
    best_seed_model: CellSketchCNN | None = None
    best_seed_acc = -1.0

    for s in seeds:
        rname = f"cnn_seed{s}"
        model, meta = _train_one_cnn_run(
            run_name=rname,
            run_dir=out_dir / rname,
            train_maps=train_maps,
            val_cells_es=val_cells_unk,
            val_labels_es=val_labels_unk,
            train_fonts=train_fonts,
            cache=cache,
            cfg=cfg,
            seed=s,
            device=device,
        )
        fn = lambda c, m=model: _predict_cnn_probs(m, c, device=device)  # noqa: E731
        r_10_clean = _score_boards(
            fn,
            val_cells_clean,
            val_labels_clean,
            val_maps,
            run_astar_check=True,
            max_steps=max_steps,
        )
        r_10_unk = _score_boards(
            fn,
            val_cells_unk,
            val_labels_unk,
            None,
            run_astar_check=False,
            max_steps=max_steps,
        )
        r_12_clean = _score_boards(
            fn,
            val12_cells,
            val12_labels,
            val_12_maps,
            run_astar_check=True,
            max_steps=120,
        )
        _save_confusion_csv(
            r_10_unk["confusion_matrix"], out_dir / rname / "confusion_matrix_10x10_unk.csv"
        )
        seed_results[rname] = {
            "val_10x10_clean_astar": r_10_clean,
            "val_10x10_with_unknown": r_10_unk,
            "val_12x12_clean_astar": r_12_clean,
        }
        seed_metas[rname] = meta
        if r_10_unk["cell_acc"]["mean"] > best_seed_acc:
            best_seed_acc = r_10_unk["cell_acc"]["mean"]
            best_seed_model = model

    # Mean and range across the 3 seeds
    def _mean_range(vals: list[float]) -> dict[str, float]:
        return {
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "values": [float(v) for v in vals],
        }

    cnn_summary = {
        "data_label": "synthetic, same renderer",
        "val_10x10_clean_cell_acc": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_10x10_clean_astar"]["cell_acc"]["mean"]
                for s in seeds
            ]
        ),
        "val_10x10_clean_exact": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_10x10_clean_astar"]["whole_map_exact_match"][
                    "mean"
                ]
                for s in seeds
            ]
        ),
        "val_10x10_clean_astar_changed": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_10x10_clean_astar"]["astar_solvability_check"][
                    "solvability_changed_rate"
                ]["mean"]
                for s in seeds
            ]
        ),
        "val_10x10_unk_cell_acc": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_10x10_with_unknown"]["cell_acc"]["mean"]
                for s in seeds
            ]
        ),
        "val_10x10_unk_exact": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_10x10_with_unknown"]["whole_map_exact_match"][
                    "mean"
                ]
                for s in seeds
            ]
        ),
        "val_10x10_unk_rej_auroc_punk": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_10x10_with_unknown"]["rejection_auroc_p_unknown"][
                    "mean"
                ]
                for s in seeds
            ]
        ),
        "val_10x10_unk_rej_auroc_inv_max_known": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_10x10_with_unknown"][
                    "rejection_auroc_1_minus_max_known"
                ]["mean"]
                for s in seeds
            ]
        ),
        "val_12x12_clean_cell_acc": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_12x12_clean_astar"]["cell_acc"]["mean"]
                for s in seeds
            ]
        ),
        "val_12x12_clean_exact": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_12x12_clean_astar"]["whole_map_exact_match"][
                    "mean"
                ]
                for s in seeds
            ]
        ),
        "val_12x12_clean_astar_changed": _mean_range(
            [
                seed_results[f"cnn_seed{s}"]["val_12x12_clean_astar"]["astar_solvability_check"][
                    "solvability_changed_rate"
                ]["mean"]
                for s in seeds
            ]
        ),
    }

    # 3. Classical baseline (1 seed, same eval on all 96 val 10x10 + 12x12)
    fit_n = int(t_cfg.get("classical_fit_samples", 9000))
    cl_seed = int(t_cfg.get("classical_seed", 0))
    cl_ds = OnTheFlySketchCellDataset(
        train_maps,
        samples_per_epoch=fit_n,
        cell_px=cell_px,
        seed=cl_seed + 90_000,
        balanced=True,
        fonts=train_fonts,
        cache=cache,
        split="train",
    )
    cl_cells = np.stack([cl_ds[i][0] for i in range(fit_n)], axis=0)
    cl_labels = np.asarray([cl_ds[i][1] for i in range(fit_n)], dtype=np.int64)
    clf = ClassicalPixelBaseline(max_iter=300, seed=cl_seed).fit(cl_cells, cl_labels)
    classical_res = {
        "val_10x10_clean_astar": _score_boards(
            clf.predict_proba,
            val_cells_clean,
            val_labels_clean,
            val_maps,
            run_astar_check=True,
            max_steps=max_steps,
        ),
        "val_10x10_with_unknown": _score_boards(
            clf.predict_proba,
            val_cells_unk,
            val_labels_unk,
            None,
            run_astar_check=False,
            max_steps=max_steps,
        ),
        "val_12x12_clean_astar": _score_boards(
            clf.predict_proba,
            val12_cells,
            val12_labels,
            val_12_maps,
            run_astar_check=True,
            max_steps=120,
        ),
    }

    # 4. Five leave-one-subtype-out rejection experiments (1 seed each, eval held-out 5th)
    loo_seed = int(t_cfg.get("loo_seed", 0))
    loo_results: dict[str, dict] = {}
    for idx_sub, held_out in enumerate(REJECTION_SUBTYPES):
        rname = f"loo_exclude_{held_out}"
        held_cells, held_labels = _render_boards(
            val_maps,
            cell_px=cell_px,
            seed=80_000 + idx_sub * 10_000,
            fonts=val_fonts,
            cache=cache,
            split="val",
            unknown_prob=0.05,
            only_unknown_subtype=held_out,
        )
        m_loo, meta_loo = _train_one_cnn_run(
            run_name=rname,
            run_dir=out_dir / rname,
            train_maps=train_maps,
            val_cells_es=val_cells_unk,
            val_labels_es=val_labels_unk,
            train_fonts=train_fonts,
            cache=cache,
            cfg=cfg,
            seed=loo_seed,
            device=device,
            exclude_subtype=held_out,
        )
        fn_loo = lambda c, m=m_loo: _predict_cnn_probs(m, c, device=device)  # noqa: E731
        eval_loo = _score_boards(
            fn_loo, held_cells, held_labels, None, run_astar_check=False, max_steps=max_steps
        )
        loo_results[held_out] = {
            "data_label": "synthetic, same renderer",
            "held_out_subtype": held_out,
            "best_epoch": meta_loo["best_epoch"],
            "mean_epoch_sec": meta_loo["mean_epoch_sec"],
            "gpu_peak_mem_mb": meta_loo["gpu_peak_mem_mb"],
            "rejection_auroc_p_unknown": eval_loo["rejection_auroc_p_unknown"],
            "rejection_auroc_1_minus_max_known": eval_loo["rejection_auroc_1_minus_max_known"],
            "unknown_f1": eval_loo["per_class_f1"]["unknown"],
            "cell_acc": eval_loo["cell_acc"],
        }

    # 5. Stress tests (4 levels each, on best seed CNN over all 96 val 10x10 clean boards)
    assert best_seed_model is not None
    stress_cfg = cfg["stress_tests"]
    cat_cells = np.concatenate(val_cells_clean, axis=0)
    cat_labels = np.concatenate([lg.reshape(-1) for lg in val_labels_clean], axis=0)
    n_cells_per_map = val_maps[0].height * val_maps[0].width
    stress_results: dict[str, list[dict]] = {}
    for kind, levels in stress_cfg.items():
        rows = []
        for lvl in levels:
            srng = np.random.default_rng(12345)
            deg = apply_stress_degradation(cat_cells, kind, float(lvl), srng)
            probs = _predict_cnn_probs(best_seed_model, deg, device=device)
            preds = probs.argmax(axis=1)
            per_map_acc = [
                float(
                    (
                        preds[i * n_cells_per_map : (i + 1) * n_cells_per_map]
                        == cat_labels[i * n_cells_per_map : (i + 1) * n_cells_per_map]
                    ).mean()
                )
                for i in range(len(val_maps))
            ]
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
                    "cell_acc": float(np.mean(per_map_acc)),
                    "whole_map_exact": float(np.mean(per_map_exact)),
                }
            )
        stress_results[kind] = rows

    # Assemble & write final outputs
    full_report = {
        "data_label": "synthetic, same renderer",
        "cache_benchmark": cache_bench,
        "cnn_3seed_summary": cnn_summary,
        "cnn_per_seed": seed_results,
        "cnn_per_seed_meta": seed_metas,
        "classical_baseline": classical_res,
        "leave_one_subtype_out": loo_results,
        "stress_tests": stress_results,
    }
    (out_dir / "full_metrics.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )

    peak_rss_gb = float(
        max(
            [m["peak_rss_gb"] for m in seed_metas.values()]
            + [psutil.Process().memory_info().rss / (1024**3)]
        )
    )
    run_meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": args.git_commit or _git_commit(),
        "config_path": str(args.config),
        "config_sha256": _sha256(args.config),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "n_train_fonts": len(train_fonts),
        "n_val_fonts": len(val_fonts),
        "train_fonts": list(train_fonts),
        "val_fonts": list(val_fonts),
        "cache_ram_mb": float(cache.size_bytes() / (1024**2)),
        "peak_rss_gb": peak_rss_gb,
        "total_wall_sec": float(time.perf_counter() - t_suite0),
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(run_meta, indent=2) + "\n", encoding="utf-8"
    )

    # SHA-256 manifest of every file under out_dir (recursive)
    manifest: dict[str, dict[str, str | int]] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(out_dir).as_posix()
            manifest[rel] = {"size_bytes": int(p.stat().st_size), "sha256": _sha256(p)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== CNN 3-SEED SUMMARY (synthetic, same renderer) ===", flush=True)
    print(json.dumps(cnn_summary, indent=2), flush=True)
    print("\n=== CLASSICAL BASELINE (synthetic, same renderer) ===", flush=True)
    for k, v in classical_res.items():
        print(
            f"  {k}: acc={v['cell_acc']['mean']:.4f} "
            f"exact={v['whole_map_exact_match']['mean']:.4f} "
            f"rej={v['rejection_auroc_p_unknown']['mean']:.4f}",
            flush=True,
        )
    print("\n=== LEAVE-ONE-SUBTYPE-OUT REJECTION (synthetic, same renderer) ===", flush=True)
    for sub, v in loo_results.items():
        print(
            f"  exclude={sub:16s} p_unk_auroc={v['rejection_auroc_p_unknown']['mean']:.4f} "
            f"inv_max_known={v['rejection_auroc_1_minus_max_known']['mean']:.4f} "
            f"unk_f1={v['unknown_f1']:.4f}",
            flush=True,
        )
    print("\n=== STRESS TESTS (synthetic, same renderer) ===", flush=True)
    for kind, rows in stress_results.items():
        s_str = " | ".join(
            f"lvl={r['level']}: acc={r['cell_acc']:.4f} exact={r['whole_map_exact']:.4f}"
            for r in rows
        )
        print(f"  {kind:18s}: {s_str}", flush=True)
    print(
        f"\nDONE total_wall_sec={run_meta['total_wall_sec']:.1f}s peak_rss_gb={peak_rss_gb:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
