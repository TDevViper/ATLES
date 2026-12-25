"""Locked final evaluation script — the ONLY script allowed to load test_v2.json.

Guards executed BEFORE opening test_v2.json:
  1. Working tree must be clean (git status --porcelain is empty).
  2. Required git tag (default: protocol-final) must exist and point to HEAD.
  3. SHA-256 of test_v2.json must match data/generated/splits_v2/test_v2.sha256.
  4. Every listed checkpoint file must exist on disk.
  5. Caller must pass --confirm-final-eval explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from atlas.baselines import AStarAgent, RandomAgent, RuleAgent
from atlas.env import GridWorldEnv, TaskConfig, load_split
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.uncertainty import PolicyEnsemble
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import (
    evaluate_agents,
    format_summary_markdown,
    map_level_bootstrap_ci,
    paired_map_bootstrap_diff_ci,
)
from atlas.utils.provenance import write_provenance

SEEDS = [0, 1, 2, 3, 4]
# Online first-10-step threshold chosen in-sample on val_b (50.0% coverage, 95.0% accepted succ)
VAL_B_ENT_FIRST10_THRESHOLD = 0.2782882208004594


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


def _check_tag_on_head(required_tag: str) -> None:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        tag_commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{required_tag}^{{commit}}"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        print(
            f"ERROR: Required git tag '{required_tag}' does not exist. "
            "Aborting before reading test_v2.",
            file=sys.stderr,
        )
        raise SystemExit(6) from None
    if tag_commit != head:
        print(
            f"ERROR: Required git tag '{required_tag}' ({tag_commit[:7]}) does not point "
            f"to HEAD ({head[:7]}). Aborting before reading test_v2.",
            file=sys.stderr,
        )
        raise SystemExit(6)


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


def _verify_checkpoints_exist(ckpt_groups: dict[str, list[Path]]) -> None:
    missing: list[str] = []
    for name, paths in ckpt_groups.items():
        for p in paths:
            if not p.exists():
                missing.append(f"{name}: {p}")
    if missing:
        print(
            "ERROR: Missing required checkpoints. Aborting before reading test_v2:\n"
            + "\n".join(missing),
            file=sys.stderr,
        )
        raise SystemExit(7)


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


def _check_val_b_overlap(val_b_dir: Path, test_maps: list) -> dict:
    vb_path = val_b_dir / "val_b.json"
    if not vb_path.exists():
        print(
            f"ERROR: Missing val_b split at {vb_path}. Aborting before any rollout.",
            file=sys.stderr,
        )
        raise SystemExit(8)
    raw = json.loads(vb_path.read_text(encoding="utf-8"))
    vb_fams = {item["family_id"] for item in raw}
    from atlas.env.types import MapSpec

    vb_hashes = {MapSpec.from_dict(item).layout_hash() for item in raw}
    tv_fams = {m.family_id for m in test_maps}
    tv_hashes = {m.layout_hash() for m in test_maps}
    shared_fams = len(vb_fams & tv_fams)
    shared_hashes = len(vb_hashes & tv_hashes)
    if shared_fams > 0 or shared_hashes > 0:
        print(
            f"ERROR: Leakage detected between val_b and test_v2! "
            f"shared_families={shared_fams}, shared_layout_hashes={shared_hashes}. "
            "Aborting before any rollout.",
            file=sys.stderr,
        )
        raise SystemExit(8)
    return {
        "checked": True,
        "shared_families": shared_fams,
        "shared_layout_hashes": shared_hashes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locked one-shot final evaluation on test_v2.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation_v2.yaml"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/generated/splits_v2"))
    parser.add_argument("--val-b-dir", type=Path, default=Path("data/generated/val_b"))
    parser.add_argument("--required-tag", type=str, default="protocol-final")
    parser.add_argument("--frozen-wrapper", type=str, default="argmax+mask+no_loop")
    parser.add_argument(
        "--abstention-ent-first10-threshold", type=float, default=VAL_B_ENT_FIRST10_THRESHOLD
    )
    parser.add_argument("--human-ckpt-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/final_eval_test_v2"))
    parser.add_argument("--confirm-final-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Guard 1: Clean working tree
    _check_clean_working_tree()
    # Guard 2: Required git tag exists and points to HEAD
    _check_tag_on_head(args.required_tag)
    # Guard 3: SHA-256 integrity BEFORE opening test_v2.json
    _verify_sha256_before_load(args.split_dir, "test_v2.json")

    # Guard 4: Every listed checkpoint exists (all 5 seeds per learned method)
    ckpt_groups: dict[str, list[Path]] = {
        "bc_n1500": [Path(f"checkpoints/imitation_v2/bc_v2_n1500_seed{s}.zip") for s in SEEDS],
        "warmstart_keyaware": [
            Path(f"checkpoints/ppo_warmup_v2/warmstart_keyaware_seed{s}.zip") for s in SEEDS
        ],
        "curriculum_scratch": [
            Path(f"checkpoints/task1_curriculum_scratch/curriculum_scratch_seed{s}.zip")
            for s in SEEDS
        ],
    }
    if args.human_ckpt_dir is not None:
        ckpt_groups["human_bc"] = [args.human_ckpt_dir / f"human_seed{s}.zip" for s in SEEDS]
    _verify_checkpoints_exist(ckpt_groups)

    # Guard 5: Explicit confirmation flag (prints dry-run pass before exiting)
    if not args.confirm_final_eval:
        print(
            "DRY RUN PASS: Guards 1-4 passed (clean tree, tag on HEAD, SHA-256 verified, "
            f"all {sum(len(v) for v in ckpt_groups.values())} checkpoints present). "
            "Pass --confirm-final-eval to execute test_v2 evaluation.",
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
        vb_overlap = _check_val_b_overlap(args.val_b_dir, maps)

        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([dist_stats]).to_csv(out / "test_v2_distance_to_train.csv", index=False)
        (out / "val_b_vs_test_v2_overlap.json").write_text(
            json.dumps(vb_overlap, indent=2), encoding="utf-8"
        )

        # Baselines (all 5 seeds)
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
            seeds=SEEDS,
            task=task,
            include_hazard_phase=include_phase,
            output_dir=out / "baselines",
        )
        ep_chunks.append(base_ep)

        # All 5 seeds per learned method: raw argmax AND frozen wrapper reported separately
        eval_modes = ("argmax", args.frozen_wrapper)
        for group_name, paths in ckpt_groups.items():
            for s, ckpt in zip(SEEDS, paths, strict=True):
                model = PPO.load(str(ckpt), device="cpu")
                model_agents = {
                    f"{group_name}::{md}": (
                        lambda sd, m=model, mode=md, lbl=f"{group_name}::{md}": WrappedPolicyAgent(
                            m, mode=mode, name=lbl, seed=sd
                        )
                    )
                    for md in eval_modes
                }
                m_ep, _, _ = evaluate_agents(
                    agents=model_agents,
                    maps=maps,
                    seeds=[s],
                    task=task,
                    include_hazard_phase=include_phase,
                )
                ep_chunks.append(m_ep)

        # 5-seed BC ensemble (exploratory: 5x parameters) + online first-10-step abstention rule
        ens = PolicyEnsemble.from_checkpoints(
            ckpt_groups["bc_n1500"], name="bc_n1500_ens5", device="cpu"
        )
        env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=include_phase)
        ens_rows = []
        for idx, spec in enumerate(maps):
            obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
            ent_trace = []
            done = False
            info = {}
            while not done:
                est = ens.estimate(obs)
                ent_trace.append(est.predictive_entropy)
                obs, _, term, trunc, info = env.step(est.action)
                done = term or trunc
            ent_first10 = float(np.mean(ent_trace[:10]))
            ens_rows.append(
                {
                    "agent": "bc_n1500_ens5::ensemble_mean_argmax",
                    "seed": 0,
                    "map_id": spec.map_id,
                    "family_id": spec.family_id,
                    "difficulty": spec.difficulty.value,
                    "split": "test_v2",
                    "success": int(info["success"]),
                    "steps": int(info["steps"]),
                    "astar_steps": spec.astar_steps,
                    "path_ratio": (
                        float(info["steps"]) / float(spec.astar_steps)
                        if info["success"] and spec.astar_steps
                        else np.nan
                    ),
                    "total_reward": float(info["total_reward"]),
                    "termination_reason": info["termination_reason"],
                    "hit_trap": int(info["hit_trap"]),
                    "hit_hazard": int(info["hit_hazard"]),
                    "collected_key": int(info["collected_key"]),
                    "opened_door": int(info["opened_door"]),
                    "ent_first10": ent_first10,
                    "accepted": int(ent_first10 <= args.abstention_ent_first10_threshold),
                }
            )
        ens_df = pd.DataFrame(ens_rows)
        ens_df.to_csv(out / "ensemble_episodes.csv", index=False)
        ep_chunks.append(ens_df.drop(columns=["ent_first10", "accepted"]))

        all_ep = pd.concat(ep_chunks, ignore_index=True)
        all_ep.to_csv(out / "all_episodes.csv", index=False)

        bc_raw = all_ep[all_ep["agent"] == "bc_n1500::argmax"]
        rows = []
        for agent_name, grp in all_ep.groupby("agent"):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            d, d_lo, d_hi = paired_map_bootstrap_diff_ci(grp, bc_raw, "success", seed=42)
            pr = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            rows.append(
                {
                    "agent": agent_name,
                    "success_mean": float(grp["success"].mean()),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "vs_bc_raw": d,
                    "vs_bc_raw_lo": d_lo,
                    "vs_bc_raw_hi": d_hi,
                    "excl_zero": bool(d_lo > 0.0 or d_hi < 0.0),
                    "timeout_rate": float((grp["termination_reason"] == "timeout").mean()),
                    "trap_rate": float(grp["hit_trap"].mean()),
                    "hazard_rate": float(grp["hit_hazard"].mean()),
                    "path_ratio_succ": float(pr.mean()) if len(pr) > 0 else np.nan,
                }
            )
        summary_df = pd.DataFrame(rows).sort_values("success_mean", ascending=False)
        summary_df.to_csv(out / "overall_summary.csv", index=False)

        acc = ens_df[ens_df["accepted"] == 1]
        sel_pred = {
            "rule": "online_first_10_steps_ent_mean",
            "threshold_ent_first10": args.abstention_ent_first10_threshold,
            "n_accepted": int(len(acc)),
            "n_total": int(len(ens_df)),
            "realized_coverage_test_v2": float(len(acc) / max(1, len(ens_df))),
            "success_on_accepted": float(acc["success"].mean()) if len(acc) else float("nan"),
            "full_coverage_success": float(ens_df["success"].mean()),
            "note": (
                "Ensemble is exploratory (5x parameters); "
                "selective prediction is not overall accuracy."
            ),
        }
        (out / "selective_prediction.json").write_text(
            json.dumps(sel_pred, indent=2), encoding="utf-8"
        )

        write_provenance(
            out,
            config_path=str(args.config),
            seeds=SEEDS,
            extra={
                "required_tag": args.required_tag,
                "distance_to_train": dist_stats,
                "val_b_vs_test_v2_overlap": vb_overlap,
                "selective_prediction": sel_pred,
            },
        )
        print("=== test_v2 Distance to train (<= 0.05) ===")
        print(dist_stats)
        print("\n=== val_b vs test_v2 Overlap ===")
        print(vb_overlap)
        print("\n=== Selective Prediction (frozen val_b online ent_first10 threshold) ===")
        print(json.dumps(sel_pred, indent=2))
        print("\n=== Baseline Breakdown ===")
        print(format_summary_markdown(base_sum))
        print("\n=== Overall Summary (5 seeds, raw & wrapped separated) ===")
        print(summary_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
