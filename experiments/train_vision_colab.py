"""Module 1 Colab/GPU trainer for CellSketchCNN + classical baseline + A* check.

Strictly loads splits_v2 train (training) and val (validation) ONLY.
Never reads dev_test, selection holdout, or the locked final evaluation split.
Real drawings in data/real_drawings/ remain strictly frozen (person-split: finetune vs test).
"""

from __future__ import annotations

import argparse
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from atlas.env import Difficulty, MapSpec, generate_splits, load_split
from atlas.utils import load_yaml_config, set_global_seed
from atlas.vision import (
    CLASS_NAMES,
    NUM_CLASSES,
    SYMBOL_LEGEND_DESCRIPTION,
    CellSketchCNN,
    ClassicalPixelBaseline,
    OnTheFlySketchCellDataset,
    evaluate_board_predictions,
    inject_unknown_cells,
    load_real_drawings,
    load_real_drawings_for_finetuning,
    map_spec_to_label_grid,
    real_drawing_to_cells,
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


def _predict_cnn_probs(
    model: nn.Module, cells: np.ndarray, device: str, batch_size: int = 256
) -> np.ndarray:
    model.eval()
    probs_out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(cells), batch_size):
            xb = torch.as_tensor(cells[i : i + batch_size], dtype=torch.float32, device=device)
            p = torch.softmax(model(xb), dim=-1).cpu().numpy()
            probs_out.append(p)
    return np.concatenate(probs_out, axis=0)


def _render_boards(
    maps: list[MapSpec],
    *,
    cell_px: int,
    seed: int,
    unknown_prob: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Render full boards on the fly and rectify back to (H*W, 1, cell_px, cell_px) cells."""
    cells_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for idx, spec in enumerate(maps):
        rng = np.random.default_rng(seed + idx * 1009)
        lg = map_spec_to_label_grid(spec)
        if unknown_prob > 0.0:
            lg = inject_unknown_cells(lg, rng, prob=unknown_prob)
        img, corners = render_sketch_board(
            lg, cell_px=cell_px, rng=rng, apply_perspective=True, apply_aug=True
        )
        cells = rectify_and_crop_cells(img, corners, spec.height, spec.width, cell_px=cell_px)
        cells_list.append(cells)
        labels_list.append(lg)
    return cells_list, labels_list


def _eval_predictor_on_boards(
    predictor_fn,
    cells_list: list[np.ndarray],
    labels_list: list[np.ndarray],
    maps: list[MapSpec] | None,
    *,
    run_astar_check: bool,
    max_steps: int,
) -> dict:
    probs_grids = [
        predictor_fn(c).reshape(lg.shape[0], lg.shape[1], NUM_CLASSES)
        for c, lg in zip(cells_list, labels_list, strict=True)
    ]
    return evaluate_board_predictions(
        labels_list,
        probs_grids,
        reference_maps=maps,
        run_astar_check=run_astar_check,
        max_steps=max_steps,
        n_bootstrap=1000,
        seed=42,
    )


def _save_confusion_csv(cm: list[list[int]], path: Path) -> None:
    df = pd.DataFrame(
        cm, index=[f"true_{c}" for c in CLASS_NAMES], columns=[f"pred_{c}" for c in CLASS_NAMES]
    )
    df.to_csv(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 1 sketch-to-world CNN trainer.")
    parser.add_argument("--config", type=Path, default=Path("configs/vision_v1.yaml"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None, help="Optional cap for smoke runs.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--git-commit", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument(
        "--finetune-real", action="store_true", help="Fine-tune on 'finetune' drawers only."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 0))
    set_global_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    t_cfg = cfg["train"]
    d_cfg = cfg["data"]
    m_cfg = cfg["model"]

    device = args.device or (
        "cuda" if torch.cuda.is_available() else str(t_cfg.get("device", "cpu"))
    )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA requested but torch.cuda.is_available() is False.")
    use_cuda = device.startswith("cuda")

    epochs = int(args.epochs if args.epochs is not None else t_cfg["epochs"])
    samples_per_epoch = int(
        args.samples_per_epoch if args.samples_per_epoch is not None else d_cfg["samples_per_epoch"]
    )
    cell_px = int(d_cfg["cell_px"])
    batch_size = int(t_cfg["batch_size"])
    max_steps = int(cfg.get("max_steps", 100))

    # Strictly train and val from splits_v2 (never dev_test, holdout, or locked final split)
    split_dir = Path(cfg["split_dir"])
    train_maps = load_split(split_dir, "train")
    val_maps = load_split(split_dir, "val")
    if args.val_limit is not None:
        val_maps = val_maps[: args.val_limit]

    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"
    total_vram_mb = (
        float(torch.cuda.get_device_properties(0).total_memory / (1024**2)) if use_cuda else 0.0
    )
    cfg_sha256 = _sha256(args.config)
    commit_hash = args.git_commit or _git_commit()

    print(
        f"config={args.config} (sha256={cfg_sha256[:12]}...) | git_commit={commit_hash} | "
        f"device={device} | gpu={gpu_name} | torch={torch.__version__} | cuda={torch.version.cuda}",
        flush=True,
    )
    print(
        f"train_maps={len(train_maps)} | val_maps={len(val_maps)} | "
        f"samples_per_epoch={samples_per_epoch} | epochs={epochs} | cell_px={cell_px}",
        flush=True,
    )

    train_ds = OnTheFlySketchCellDataset(
        train_maps,
        samples_per_epoch=samples_per_epoch,
        cell_px=cell_px,
        seed=seed,
        balanced=True,
        unknown_prob=float(d_cfg.get("unknown_prob", 1.0 / 9.0)),
        apply_aug=True,
    )
    num_workers = int(t_cfg.get("num_workers", 0)) if use_cuda else 0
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
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    history: list[dict] = []
    epoch_times_sec: list[float] = []
    gpu_peak_mem_mb = 0.0
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    if args.resume_from is not None:
        ck = torch.load(str(args.resume_from), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck["epoch"])
        history = list(ck.get("history", []))
        epoch_times_sec = list(ck.get("epoch_times_sec", []))
        gpu_peak_mem_mb = float(ck.get("gpu_peak_mem_mb", 0.0))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"].cpu())
        if use_cuda and ck.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng_state"]])
        if ck.get("np_rng_state") is not None:
            np.random.set_state(ck["np_rng_state"])
        if ck.get("py_rng_state") is not None:
            random.setstate(ck["py_rng_state"])
        print(f"Resumed from {args.resume_from} at epoch={start_epoch}", flush=True)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()

    for epoch in range(start_epoch + 1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        ep_t0 = time.perf_counter()
        ep_loss_sum = 0.0
        ep_correct = 0
        ep_total = 0

        for xb, yb in loader:
            xb = xb.to(device, dtype=torch.float32, non_blocking=use_cuda)
            yb = yb.to(device, dtype=torch.long, non_blocking=use_cuda)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ep_loss_sum += float(loss.detach().cpu().item()) * len(yb)
            ep_correct += int((logits.argmax(dim=-1) == yb).sum().cpu().item())
            ep_total += int(len(yb))

        ep_sec = time.perf_counter() - ep_t0
        epoch_times_sec.append(ep_sec)
        mean_loss = ep_loss_sum / max(1, ep_total)
        train_acc = ep_correct / max(1, ep_total)
        if use_cuda:
            gpu_peak_mem_mb = max(
                gpu_peak_mem_mb, float(torch.cuda.max_memory_allocated() / (1024**2))
            )

        rec = {
            "epoch": epoch,
            "train_loss": mean_loss,
            "train_acc": train_acc,
            "time_sec": ep_sec,
            "gpu_peak_mem_mb": gpu_peak_mem_mb,
        }
        history.append(rec)
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "epoch_times_sec": epoch_times_sec,
            "gpu_peak_mem_mb": gpu_peak_mem_mb,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if use_cuda else None,
            "np_rng_state": np.random.get_state(),
            "py_rng_state": random.getstate(),
        }
        _atomic_torch_save(payload, ckpt_dir / "latest.pt")
        _atomic_torch_save(payload, ckpt_dir / f"epoch_{epoch:04d}.pt")
        print(
            f"[epoch {epoch}/{epochs}] loss={mean_loss:.6f} | train_acc={train_acc:.4f} | "
            f"time={ep_sec:.3f}s | gpu_peak_mb={gpu_peak_mem_mb:.2f}",
            flush=True,
        )

    # Render synthetic validation boards (10x10 clean + 10x10 w/ injected unknown + 12x12)
    val_cells_clean, val_labels_clean = _render_boards(
        val_maps, cell_px=cell_px, seed=seed + 50_000, unknown_prob=0.0
    )
    val_cells_unk, val_labels_unk = _render_boards(
        val_maps,
        cell_px=cell_px,
        seed=seed + 60_000,
        unknown_prob=float(d_cfg.get("val_eval_unknown_prob", 0.04)),
    )
    val_12_maps = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE, Difficulty.TRAPS, Difficulty.MOVING_HAZARDS],
        families_per_difficulty={"val12": int(d_cfg.get("val_12x12_families", 6))},
        variants_per_family=int(d_cfg.get("val_12x12_variants", 2)),
        size=12,
        master_seed=int(d_cfg.get("val_12x12_seed", 88881)),
    )["val12"]
    if args.val_limit is not None:
        val_12_maps = val_12_maps[: args.val_limit]
    val12_cells, val12_labels = _render_boards(
        val_12_maps, cell_px=cell_px, seed=seed + 70_000, unknown_prob=0.0
    )

    cnn_fn = lambda c: _predict_cnn_probs(model, c, device=device)  # noqa: E731
    eval_results: dict[str, dict] = {
        "cnn_val_10x10_clean_astar": _eval_predictor_on_boards(
            cnn_fn,
            val_cells_clean,
            val_labels_clean,
            val_maps,
            run_astar_check=True,
            max_steps=max_steps,
        ),
        "cnn_val_10x10_with_unknown": _eval_predictor_on_boards(
            cnn_fn, val_cells_unk, val_labels_unk, None, run_astar_check=False, max_steps=max_steps
        ),
        "cnn_val_12x12_clean_astar": _eval_predictor_on_boards(
            cnn_fn, val12_cells, val12_labels, val_12_maps, run_astar_check=True, max_steps=120
        ),
    }
    _save_confusion_csv(
        eval_results["cnn_val_10x10_with_unknown"]["confusion_matrix"],
        ckpt_dir / "confusion_matrix_cnn_val_with_unknown.csv",
    )

    # Baseline (1): Classical sklearn LogisticRegression on pixel & projection features
    if not args.skip_classical:
        fit_n = int(t_cfg.get("classical_fit_samples", 3600))
        if args.val_limit is not None:
            fit_n = min(fit_n, 1800)
        fit_ds = OnTheFlySketchCellDataset(
            train_maps, samples_per_epoch=fit_n, cell_px=cell_px, seed=seed + 90_000, balanced=True
        )
        fit_cells = np.stack([fit_ds[i][0] for i in range(fit_n)], axis=0)
        fit_labels = np.asarray([fit_ds[i][1] for i in range(fit_n)], dtype=np.int64)
        clf = ClassicalPixelBaseline(max_iter=200, seed=seed).fit(fit_cells, fit_labels)
        eval_results["classical_val_10x10_with_unknown"] = _eval_predictor_on_boards(
            clf.predict_proba,
            val_cells_unk,
            val_labels_unk,
            None,
            run_astar_check=False,
            max_steps=max_steps,
        )
        eval_results["classical_val_12x12_clean"] = _eval_predictor_on_boards(
            clf.predict_proba, val12_cells, val12_labels, None, run_astar_check=False, max_steps=120
        )

    # Check frozen real drawings (person-split: finetune vs test strictly enforced)
    real_dir = Path(cfg.get("real_drawings_dir", "data/real_drawings"))
    ft_real = load_real_drawings_for_finetuning(real_dir)
    te_real = load_real_drawings(real_dir, split="test")
    real_status = {
        "n_finetune_drawings": len(ft_real),
        "n_test_drawings": len(te_real),
        "finetuned": False,
    }
    if te_real:
        rc = [real_drawing_to_cells(s, cell_px=cell_px)[0] for s in te_real]
        rl = [s.labels for s in te_real]
        eval_results["cnn_real_test"] = _eval_predictor_on_boards(
            cnn_fn, rc, rl, None, run_astar_check=False, max_steps=max_steps
        )
        syn_acc = eval_results["cnn_val_10x10_with_unknown"]["cell_acc"]["mean"]
        real_acc = eval_results["cnn_real_test"]["cell_acc"]["mean"]
        real_status["synthetic_to_real_cell_acc_drop"] = float(syn_acc - real_acc)

    total_sec = time.perf_counter() - t_total0
    metrics_path = ckpt_dir / "metrics.json"
    metrics_path.write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")

    # Build SHA-256 artifact manifest
    files_manifest: dict[str, dict[str, str | int]] = {}
    for p in sorted(ckpt_dir.iterdir()):
        if p.is_file() and p.name not in ("run_metadata.json", "manifest.json"):
            files_manifest[p.name] = {"size_bytes": int(p.stat().st_size), "sha256": _sha256(p)}

    run_meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit_hash,
        "config_path": str(args.config),
        "config_sha256": cfg_sha256,
        "device": device,
        "gpu_name": gpu_name,
        "total_vram_mb": total_vram_mb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "seed": seed,
        "symbol_legend": SYMBOL_LEGEND_DESCRIPTION,
        "epochs": epochs,
        "samples_per_epoch": samples_per_epoch,
        "epoch_times_sec": epoch_times_sec,
        "total_wall_sec": total_sec,
        "gpu_peak_mem_mb": gpu_peak_mem_mb,
        "history": history,
        "real_drawings_status": real_status,
    }
    meta_path = ckpt_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    files_manifest["run_metadata.json"] = {
        "size_bytes": int(meta_path.stat().st_size),
        "sha256": _sha256(meta_path),
    }
    manifest_path = ckpt_dir / "manifest.json"
    manifest_path.write_text(json.dumps(files_manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== RUN METADATA ===", flush=True)
    print(
        json.dumps({k: v for k, v in run_meta.items() if k != "symbol_legend"}, indent=2),
        flush=True,
    )
    print("\n=== METRICS SUMMARY ===", flush=True)
    for k, v in eval_results.items():
        astar_chg = (
            v.get("astar_solvability_check", {})
            .get("solvability_changed_rate", {})
            .get("mean")
        )
        print(
            f"{k}: cell_acc={v['cell_acc']['mean']:.4f} "
            f"[{v['cell_acc']['ci_low']:.4f}, {v['cell_acc']['ci_high']:.4f}] | "
            f"exact={v['whole_map_exact_match']['mean']:.4f} | "
            f"rej_auroc_punk={v['rejection_auroc_p_unknown']['mean']:.4f} | "
            f"astar={astar_chg}",
            flush=True,
        )
    print("\n=== ARTIFACT MANIFEST ===", flush=True)
    print(json.dumps(files_manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
