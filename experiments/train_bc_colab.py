"""Colab/GPU-friendly BC trainer with determinism, metadata, and checkpoint/resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from atlas.env import TaskConfig, load_split
from atlas.imitation import (
    build_nested_subsets,
    flatten_episodes,
    load_demos,
    train_bc,
    verify_demo_leakage,
)
from atlas.utils import configure_runtime, load_yaml_config


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train v2 BC with checkpoint/resume support.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation_v2.yaml"))
    parser.add_argument("--device", type=str, default=None, help="Override device (e.g. cuda).")
    parser.add_argument("--n-demos", type=int, default=None, help="Demo subset size.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1, help="Target total epochs to run.")
    parser.add_argument("--fixed-grad-steps", type=int, default=None)
    parser.add_argument("--git-commit", type=str, default=None, help="Commit hash if no .git.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--save-model-path", type=Path, default=None)
    parser.add_argument("--run-val-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))

    # Enforce deterministic cuDNN behavior (Rule 4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    bc_cfg = cfg["bc"]
    device = args.device or (
        "cuda" if torch.cuda.is_available() else str(bc_cfg.get("device", "cpu"))
    )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA requested but torch.cuda.is_available() is False.")

    split_dir = Path(cfg["split_dir"])
    demo_dir = Path(cfg["demo_dir"])
    include_phase = bool(cfg.get("include_hazard_phase", True))
    task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))

    # Strictly load train and val only (never reads dev_test or the locked final split)
    train_maps = load_split(split_dir, "train")
    val_maps = load_split(split_dir, "val")
    episodes, meta = load_demos(demo_dir)
    verify_demo_leakage(episodes, val_maps, [])

    counts = [int(c) for c in bc_cfg["demo_counts"]]
    n_demos = args.n_demos if args.n_demos is not None else max(counts)
    sub_eps = build_nested_subsets(episodes, [n_demos], seed=args.seed)[n_demos]
    obs, act = flatten_episodes(sub_eps)

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    total_vram_mb = (
        float(torch.cuda.get_device_properties(0).total_memory / (1024**2))
        if device.startswith("cuda")
        else 0.0
    )
    cfg_sha256 = _sha256(args.config)
    commit_hash = args.git_commit or _git_commit()

    print(
        f"config={args.config} (sha256={cfg_sha256[:12]}...) | git_commit={commit_hash} | "
        f"device={device} | gpu={gpu_name} | torch={torch.__version__} | "
        f"cuda={torch.version.cuda} | cudnn_det={torch.backends.cudnn.deterministic} | "
        f"cudnn_bench={torch.backends.cudnn.benchmark}",
        flush=True,
    )
    print(
        f"n_demos={n_demos} | transitions={len(act)} | obs_shape={tuple(obs.shape)} | "
        f"seed={args.seed} | epochs={args.epochs} | fixed_grad_steps={args.fixed_grad_steps} | "
        f"phase={meta.get('include_hazard_phase')} | diff_counts={meta.get('difficulty_counts')}",
        flush=True,
    )

    save_model_path = args.save_model_path or (
        args.checkpoint_dir / f"bc_v2_n{n_demos}_seed{args.seed}_model.zip"
    )

    t0 = time.perf_counter()
    res = train_bc(
        obs=obs,
        actions=act,
        env_template_maps=train_maps,
        val_maps=val_maps if args.run_val_eval else (),
        task=task,
        include_hazard_phase=include_phase,
        seed=args.seed,
        arch=str(bc_cfg.get("arch", "agent_vin")),
        channels=int(bc_cfg.get("channels", 32)),
        n_layers=int(bc_cfg.get("n_layers", 6)),
        features_dim=int(bc_cfg.get("features_dim", 64)),
        lr=float(bc_cfg.get("lr", 1e-3)),
        weight_decay=float(bc_cfg.get("weight_decay", 1e-5)),
        entropy_coef=float(bc_cfg.get("entropy_coef", 0.001)),
        batch_size=int(bc_cfg.get("batch_size", 256)),
        max_epochs=args.epochs,
        fixed_grad_steps=args.fixed_grad_steps,
        eval_every_steps=10**9,
        use_class_weights=bool(bc_cfg.get("use_class_weights", True)),
        device=device,
        save_path=save_model_path,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        save_every_epoch=True,
        verbose=True,
    )
    total_sec = time.perf_counter() - t0

    # Collect SHA-256 manifest of all artifacts in checkpoint_dir
    files_manifest: dict[str, dict[str, str | int]] = {}
    for p in sorted(args.checkpoint_dir.iterdir()):
        if p.is_file() and p.name not in ("run_metadata.json", "manifest.json"):
            files_manifest[p.name] = {
                "size_bytes": int(p.stat().st_size),
                "sha256": _sha256(p),
            }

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
        "seed": int(args.seed),
        "n_demos": int(n_demos),
        "n_transitions": int(len(act)),
        "epochs": int(args.epochs),
        "fixed_grad_steps": args.fixed_grad_steps,
        "last_epoch": int(res.last_epoch),
        "last_grad_step": int(res.last_grad_step),
        "epoch_times_sec": [float(x) for x in res.epoch_times_sec],
        "total_wall_sec": float(total_sec),
        "final_train_loss": float(res.final_train_loss),
        "final_train_acc": float(res.final_train_acc),
        "gpu_peak_mem_mb": float(res.gpu_peak_mem_mb),
        "peak_rss_gb": float(res.peak_rss_gb),
    }
    meta_path = args.checkpoint_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    files_manifest["run_metadata.json"] = {
        "size_bytes": int(meta_path.stat().st_size),
        "sha256": _sha256(meta_path),
    }
    manifest_path = args.checkpoint_dir / "manifest.json"
    manifest_path.write_text(json.dumps(files_manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(run_meta, indent=2), flush=True)
    print("\n=== ARTIFACT MANIFEST ===", flush=True)
    print(json.dumps(files_manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
