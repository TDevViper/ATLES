"""Locked final evaluation script — the ONLY script allowed to load test_v2.json.

Guards executed BEFORE parsing test_v2.json:
  1. Working tree must be completely clean (no staged, unstaged, or untracked changes).
  2. SHA-256 of test_v2.json must match data/generated/splits_v2/test_v2.sha256 exactly.
  3. Caller must pass --confirm-final-eval explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from atlas.baselines import AStarAgent, RandomAgent, RuleAgent
from atlas.env import TaskConfig, load_split
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import (
    evaluate_agents,
    format_summary_markdown,
    map_level_bootstrap_ci,
    paired_map_bootstrap_diff_ci,
)


def _check_clean_working_tree() -> None:
    out = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if out:
        print(
            "ERROR: Refusing to run final_eval.py on a dirty working tree.\n"
            "Commit or remove all changes before touching test_v2:\n"
            f"{out}",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _verify_sha256_before_load(split_dir: Path, filename: str = "test_v2.json") -> None:
    target = split_dir / filename
    sha_file = split_dir / "test_v2.sha256"
    if not sha_file.exists():
        print(f"ERROR: Missing SHA-256 lock file: {sha_file}", file=sys.stderr)
        raise SystemExit(3)
    if not target.exists():
        print(f"ERROR: Missing split file: {target}", file=sys.stderr)
        raise SystemExit(3)

    expected = sha_file.read_text(encoding="utf-8").strip().split()[0]
    h = hashlib.sha256()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        print(
            f"ERROR: SHA-256 mismatch for {target}!\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}\n"
            "Aborting before reading test_v2 contents.",
            file=sys.stderr,
        )
        raise SystemExit(4)


def _distance_within_threshold(train_maps: list, test_maps: list, thresh: float = 0.05) -> dict:
    tr_grids = np.stack([m.grid for m in train_maps])
    dists = [float((tr_grids != m.grid[None, :, :]).mean(axis=(1, 2)).min()) for m in test_maps]
    arr = np.asarray(dists, dtype=float)
    n_close = int((arr <= thresh).sum())
    return {
        "n_test_maps": len(test_maps),
        "threshold": thresh,
        "n_within_threshold": n_close,
        "frac_within_threshold": float(n_close / max(1, len(test_maps))),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locked final evaluation on test_v2.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation_v2.yaml"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/generated/splits_v2"))
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    parser.add_argument("--checkpoint-groups", nargs="*", default=[])
    parser.add_argument("--frozen-wrapper", type=str, default="argmax+mask+no_loop")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/final_eval_test_v2"))
    parser.add_argument("--confirm-final-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Guard 1: Clean working tree
    _check_clean_working_tree()

    # Guard 2: SHA-256 integrity BEFORE loading test_v2.json
    _verify_sha256_before_load(args.split_dir, "test_v2.json")

    # Guard 3: Explicit opt-in flag
    if not args.confirm_final_eval:
        print(
            "ERROR: Pass --confirm-final-eval to execute the one-shot test_v2 evaluation.",
            file=sys.stderr,
        )
        raise SystemExit(5)

    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        train_maps = load_split(args.split_dir, "train")
        maps = load_split(args.split_dir, "test_v2")
        task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))
        include_phase = bool(cfg.get("include_hazard_phase", True))

        dist_stats = _distance_within_threshold(train_maps, maps, thresh=0.05)

        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([dist_stats]).to_csv(out / "test_v2_distance_to_train.csv", index=False)

        # Baselines (5 seeds)
        base_agents = {
            "random": lambda s: RandomAgent(seed=s),
            "rule": lambda s: RuleAgent(seed=s),
            "static_astar": lambda s: AStarAgent(avoid_traps=True, use_spacetime=False),
            "astar": lambda s: AStarAgent(avoid_traps=True, use_spacetime=True),
        }
        ep_chunks: list[pd.DataFrame] = []
        base_ep, _, base_sum = evaluate_agents(
            agents=base_agents,
            maps=maps,
            seeds=[0, 1, 2, 3, 4],
            task=task,
            include_hazard_phase=include_phase,
            output_dir=out / "baselines",
        )
        ep_chunks.append(base_ep)

        # Model checkpoints: each evaluated separately as RAW (argmax) and FROZEN WRAPPER
        eval_modes = ("argmax", args.frozen_wrapper)
        for ckpt in args.checkpoints:
            name = ckpt.stem
            model = PPO.load(str(ckpt), device="cpu")
            model_agents = {
                f"{name}::{md}": (
                    lambda s, m=model, mode=md, lbl=f"{name}::{md}": WrappedPolicyAgent(
                        m, mode=mode, name=lbl, seed=s
                    )
                )
                for md in eval_modes
            }
            m_ep, _, _ = evaluate_agents(
                agents=model_agents,
                maps=maps,
                seeds=[0],
                task=task,
                include_hazard_phase=include_phase,
            )
            ep_chunks.append(m_ep)

        all_ep = pd.concat(ep_chunks, ignore_index=True)
        all_ep.to_csv(out / "all_episodes.csv", index=False)

        # Overall macro summary + paired wrapper-vs-raw check per checkpoint
        rows = []
        for agent_name, grp in all_ep.groupby("agent"):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            pr = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            rows.append(
                {
                    "agent": agent_name,
                    "success_mean": float(grp["success"].mean()),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "timeout_rate": float((grp["termination_reason"] == "timeout").mean()),
                    "trap_rate": float(grp["hit_trap"].mean()),
                    "hazard_rate": float(grp["hit_hazard"].mean()),
                    "path_ratio_succ": float(pr.mean()) if len(pr) > 0 else np.nan,
                }
            )
        summary_df = pd.DataFrame(rows).sort_values("success_mean", ascending=False)
        summary_df.to_csv(out / "overall_summary.csv", index=False)

        # Paired wrapper vs raw diffs
        paired_rows = []
        for ckpt in args.checkpoints:
            name = ckpt.stem
            raw_df = all_ep[all_ep["agent"] == f"{name}::argmax"]
            wrp_df = all_ep[all_ep["agent"] == f"{name}::{args.frozen_wrapper}"]
            d, lo, hi = paired_map_bootstrap_diff_ci(wrp_df, raw_df, "success", seed=42)
            paired_rows.append(
                {
                    "checkpoint": name,
                    "wrapper": args.frozen_wrapper,
                    "diff_vs_raw": d,
                    "ci_low": lo,
                    "ci_high": hi,
                    "excludes_zero": bool(lo > 0.0 or hi < 0.0),
                }
            )
        if paired_rows:
            pd.DataFrame(paired_rows).to_csv(out / "paired_wrapper_vs_raw.csv", index=False)

        print("=== test_v2 Distance to train (<= 0.05 threshold) ===")
        print(dist_stats)
        print("\n=== Baseline Breakdown ===")
        print(format_summary_markdown(base_sum))
        print("\n=== Overall Summary (Raw and Wrapped Separated) ===")
        print(summary_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
