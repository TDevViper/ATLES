"""Locked final evaluation script — the ONLY script allowed to load test_v2.json.

Guards executed BEFORE opening test_v2.json:
  1. Working tree must be clean (git status --porcelain is empty).
  2. Required git tag (default: protocol-final-3) must exist and point to HEAD.
  3. SHA-256 of test_v2.json must match data/generated/splits_v2/test_v2.sha256.
  4. Every listed checkpoint and all 5 ensemble members must exist and match
     SHA-256 hashes in data/generated/checkpoint_manifest.json.
  5. Neither final_eval.started nor final_eval.lock may exist (exit 9),
     unless --override-reason "<text>" is explicitly provided and recorded.
  6. Caller must pass --confirm-final-eval explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from atlas.baselines import AStarAgent, RandomAgent, RuleAgent
from atlas.env import GridWorldEnv, TaskConfig, load_split
from atlas.env.gridworld import CH_AGENT
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.uncertainty import (
    PolicyEnsemble,
    compute_first_k_signals,
    evaluate_online_abstention_signals,
    evaluate_paired_auroc_diffs,
)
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


LOCK_FILENAME = "final_eval.lock"
STARTED_FILENAME = "final_eval.started"
DEFAULT_MANIFEST_PATH = Path("data/generated/checkpoint_manifest.json")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_checkpoint_manifest(
    manifest_path: Path, ckpt_groups: dict[str, list[Path]]
) -> dict[str, str]:
    """Verify every listed checkpoint and ensemble member against SHA-256 manifest."""
    if not manifest_path.exists():
        print(
            f"ERROR: Missing checkpoint manifest at {manifest_path}. "
            "Aborting before reading test_v2.",
            file=sys.stderr,
        )
        raise SystemExit(10)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpts_section = manifest.get("checkpoints", {})
    ens_section = manifest.get("ensemble_members", {})

    verified: dict[str, str] = {}
    errors: list[str] = []
    for group_name, paths in ckpt_groups.items():
        group_manifest = ckpts_section.get(group_name, {})
        for p in paths:
            key = p.as_posix()
            entry = group_manifest.get(key)
            if entry is None:
                errors.append(f"MISSING_FROM_MANIFEST: {group_name}: {key}")
                continue
            expected = str(entry["sha256"])
            actual = _file_sha256(p)
            if actual != expected:
                errors.append(
                    f"SHA256_MISMATCH: {key} expected={expected} actual={actual}"
                )
            else:
                verified[key] = actual

    if len(ens_section) != 5:
        errors.append(f"ENSEMBLE_MANIFEST_COUNT: expected 5 members, got {len(ens_section)}")
    for key, entry in ens_section.items():
        p = Path(key)
        expected = str(entry["sha256"])
        if not p.exists():
            errors.append(f"MISSING_ENSEMBLE_MEMBER: {key}")
            continue
        actual = _file_sha256(p)
        if actual != expected:
            errors.append(
                f"ENSEMBLE_SHA256_MISMATCH: {key} expected={expected} actual={actual}"
            )

    if errors:
        print(
            "ERROR: Checkpoint manifest verification failed! "
            "Aborting before reading test_v2:\n" + "\n".join(errors),
            file=sys.stderr,
        )
        raise SystemExit(10)
    return verified


def _agent_pos_from_obs(obs: np.ndarray) -> tuple[int, int]:
    idx = np.argwhere(obs[CH_AGENT] > 0.5)
    return (int(idx[0, 0]), int(idx[0, 1]))


def _check_not_already_run(
    output_dir: Path, *, override_reason: str | None = None
) -> tuple[Path, Path]:
    started_path = output_dir / STARTED_FILENAME
    lock_path = output_dir / LOCK_FILENAME
    existing = [str(p) for p in (started_path, lock_path) if p.exists()]
    if existing:
        if override_reason and override_reason.strip():
            print(
                f"WARNING: Existing marker(s) {existing} overridden with reason: "
                f"{override_reason.strip()}",
                file=sys.stderr,
            )
            return started_path, lock_path
        print(
            f"ERROR: Existing final_eval marker(s) found: {existing}.\n"
            "Refusing to run final_eval.py again on test_v2. "
            'Pass --override-reason "<text>" only if intentionally overriding.',
            file=sys.stderr,
        )
        raise SystemExit(9)
    return started_path, lock_path


def _selective_prediction_diff_ci(
    success: np.ndarray,
    accepted: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI for (accepted-set success - full-coverage success)."""
    succ = np.asarray(success, dtype=float)
    acc = np.asarray(accepted, dtype=bool)
    if acc.sum() == 0 or len(succ) == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(succ[acc].mean() - succ.mean())
    rng = np.random.default_rng(seed)
    n = len(succ)
    boots: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        ab = acc[idx]
        if ab.sum() == 0:
            continue
        sb = succ[idx]
        boots.append(float(sb[ab].mean() - sb.mean()))
    if not boots:
        return (point, point, point)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (point, float(lo), float(hi))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locked one-shot final evaluation on test_v2.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation_v2.yaml"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/generated/splits_v2"))
    parser.add_argument("--val-b-dir", type=Path, default=Path("data/generated/val_b"))
    parser.add_argument("--checkpoint-manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--required-tag", type=str, default="protocol-final-3")
    parser.add_argument("--frozen-wrapper", type=str, default="argmax+mask+no_loop")
    parser.add_argument(
        "--abstention-ent-first10-threshold", type=float, default=VAL_B_ENT_FIRST10_THRESHOLD
    )
    parser.add_argument("--override-reason", type=str, default=None)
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

    # Guard 4: Every listed checkpoint exists AND matches checkpoint_manifest.json SHA-256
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
    _verify_checkpoints_exist(ckpt_groups)
    verified_hashes = _verify_checkpoint_manifest(Path(args.checkpoint_manifest), ckpt_groups)

    # Guard 5: Refuse to run again if final_eval.started or final_eval.lock exists
    started_path, lock_path = _check_not_already_run(
        Path(args.output_dir), override_reason=args.override_reason
    )

    # Guard 6: Explicit confirmation flag (prints dry-run pass before exiting)
    if not args.confirm_final_eval:
        print(
            f"DRY RUN PASS: Guards 1-5 passed (clean tree, tag '{args.required_tag}' on HEAD, "
            f"test_v2 SHA-256 verified, all {len(verified_hashes)} checkpoints + 5 ensemble "
            "members verified against manifest, no started/lock marker). "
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

        # Write final_eval.started strictly BEFORE the first rollout
        override_text = args.override_reason.strip() if args.override_reason else None
        started_payload = {
            "started_at_utc": datetime.now(UTC).isoformat(),
            "required_tag": args.required_tag,
            "checkpoint_manifest": str(args.checkpoint_manifest),
            "override_reason": override_text,
        }
        started_path.write_text(json.dumps(started_payload, indent=2), encoding="utf-8")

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

        # 5-seed BC ensemble (exploratory: 5x parameters) + online first-10-step signals
        ens = PolicyEnsemble.from_checkpoints(
            ckpt_groups["bc_n1500"], name="bc_n1500_ens5", device="cpu"
        )
        env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=include_phase)
        ens_rows = []
        for idx, spec in enumerate(maps):
            obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
            positions = [_agent_pos_from_obs(obs)]
            actions: list[int] = []
            ent_trace: list[float] = []
            done = False
            info = {}
            while not done:
                est = ens.estimate(obs)
                ent_trace.append(est.predictive_entropy)
                actions.append(int(est.action))
                obs, _, term, trunc, info = env.step(est.action)
                positions.append(_agent_pos_from_obs(obs))
                done = term or trunc
            sigs = compute_first_k_signals(positions, actions, ent_trace, k=10)
            ent_first10 = float(sigs["ent_first10"])
            ens_rows.append(
                {
                    "agent": "bc_n1500_ens5::ensemble_mean_argmax (exploratory, 5x params)",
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
                    **sigs,
                    "accepted": int(ent_first10 <= args.abstention_ent_first10_threshold),
                }
            )
        ens_df = pd.DataFrame(ens_rows)
        ens_df.to_csv(out / "ensemble_episodes.csv", index=False)
        sig_cols = [
            "steps_observed",
            "revisits_first10",
            "bumps_first10",
            "backtracks_first10",
            "bumps_backtracks_first10",
            "ent_first10",
            "accepted",
        ]
        ep_chunks.append(ens_df.drop(columns=sig_cols))

        # Online abstention AUROCs + paired diff vs trivial first-10 baselines (exploratory)
        online_auc_df, online_curves = evaluate_online_abstention_signals(
            ens_df, seed=42, n_bootstrap=2000
        )
        online_auc_df.to_csv(out / "online_abstention_auroc.csv", index=False)
        for sig, (cdf, _) in online_curves.items():
            cdf.to_csv(out / f"online_abstention_curve_{sig}.csv", index=False)
        online_auc_diff_df = evaluate_paired_auroc_diffs(
            ens_df,
            primary="ent_first10",
            baselines=("revisits_first10", "bumps_backtracks_first10"),
            seed=42,
            n_bootstrap=2000,
        )
        online_auc_diff_df.to_csv(out / "online_abstention_auroc_diffs.csv", index=False)

        arch_by_map = {m.map_id: m.archetype for m in maps}
        all_ep = pd.concat(ep_chunks, ignore_index=True)
        all_ep["archetype"] = all_ep["map_id"].map(arch_by_map)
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
                    "n_maps": int(grp["map_id"].nunique()),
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

        # Per-difficulty table with map counts
        diff_rows = []
        for (agent_name, diff), grp in all_ep.groupby(["agent", "difficulty"]):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            pr = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            diff_rows.append(
                {
                    "agent": agent_name,
                    "difficulty": diff,
                    "n_maps": int(grp["map_id"].nunique()),
                    "success_mean": float(grp["success"].mean()),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "timeout_rate": float((grp["termination_reason"] == "timeout").mean()),
                    "trap_rate": float(grp["hit_trap"].mean()),
                    "hazard_rate": float(grp["hit_hazard"].mean()),
                    "path_ratio_succ": float(pr.mean()) if len(pr) > 0 else np.nan,
                    "note": "keys_doors == locked_room only" if diff == "keys_doors" else "",
                }
            )
        per_diff_df = pd.DataFrame(diff_rows)
        per_diff_df.to_csv(out / "per_difficulty_summary.csv", index=False)

        # Per-archetype table with map counts
        arch_rows = []
        for (agent_name, arch), grp in all_ep.groupby(["agent", "archetype"]):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            pr = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            arch_rows.append(
                {
                    "agent": agent_name,
                    "archetype": arch,
                    "n_maps": int(grp["map_id"].nunique()),
                    "success_mean": float(grp["success"].mean()),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "timeout_rate": float((grp["termination_reason"] == "timeout").mean()),
                    "trap_rate": float(grp["hit_trap"].mean()),
                    "hazard_rate": float(grp["hit_hazard"].mean()),
                    "path_ratio_succ": float(pr.mean()) if len(pr) > 0 else np.nan,
                    "note": "locked_room == keys_doors only" if arch == "locked_room" else "",
                }
            )
        per_arch_df = pd.DataFrame(arch_rows)
        per_arch_df.to_csv(out / "per_archetype_summary.csv", index=False)

        # Pre-registered & exploratory paired comparisons
        wrap = args.frozen_wrapper
        contrast_specs = [
            ("H1_primary", f"bc_n1500::{wrap}", "bc_n1500::argmax", "wrapped BC - raw BC"),
            (
                "H2_primary_raw",
                "warmstart_keyaware::argmax",
                "bc_n1500::argmax",
                "warmstart PPO (100k) - raw BC",
            ),
            (
                "H2_primary_wrapped",
                f"warmstart_keyaware::{wrap}",
                f"bc_n1500::{wrap}",
                "warmstart PPO (100k) - wrapped BC",
            ),
            (
                "H3_primary_raw",
                "curriculum_scratch::argmax",
                "bc_n1500::argmax",
                "curriculum scratch PPO (160k) - raw BC",
            ),
            (
                "H3_primary_wrapped",
                f"curriculum_scratch::{wrap}",
                f"bc_n1500::{wrap}",
                "curriculum scratch PPO (160k) - wrapped BC",
            ),
            (
                "exploratory_ensemble",
                "bc_n1500_ens5::ensemble_mean_argmax (exploratory, 5x params)",
                "bc_n1500::argmax",
                "5-seed ensemble (exploratory, 5x params) - raw BC",
            ),
        ]
        pair_rows = []
        for cid, a_name, b_name, desc in contrast_specs:
            ga = all_ep[all_ep["agent"] == a_name]
            gb = all_ep[all_ep["agent"] == b_name]
            d, d_lo, d_hi = paired_map_bootstrap_diff_ci(ga, gb, "success", seed=42)
            pair_rows.append(
                {
                    "id": cid,
                    "comparison": desc,
                    "a_mean": float(ga["success"].mean()),
                    "b_mean": float(gb["success"].mean()),
                    "diff_a_minus_b": d,
                    "ci_low": d_lo,
                    "ci_high": d_hi,
                    "excl_zero": bool(d_lo > 0.0 or d_hi < 0.0),
                }
            )
        acc = ens_df[ens_df["accepted"] == 1]
        h4_d, h4_lo, h4_hi = _selective_prediction_diff_ci(
            ens_df["success"].to_numpy(), ens_df["accepted"].to_numpy(), seed=42
        )
        pair_rows.append(
            {
                "id": "H4_primary",
                "comparison": "selective prediction (ent_first10 accepted - full coverage)",
                "a_mean": float(acc["success"].mean()) if len(acc) else float("nan"),
                "b_mean": float(ens_df["success"].mean()),
                "diff_a_minus_b": h4_d,
                "ci_low": h4_lo,
                "ci_high": h4_hi,
                "excl_zero": bool(h4_lo > 0.0 or h4_hi < 0.0),
            }
        )
        paired_df = pd.DataFrame(pair_rows)
        paired_df.to_csv(out / "paired_comparisons.csv", index=False)

        sel_pred = {
            "rule": "online_first_10_steps_ent_mean",
            "abstention_after_steps": 10,
            "threshold_ent_first10": args.abstention_ent_first10_threshold,
            "threshold_chosen_on": "val_b (in-sample, exact 80/160 maps = 50.0% coverage)",
            "n_accepted": int(len(acc)),
            "n_total": int(len(ens_df)),
            "realized_coverage_test_v2": float(len(acc) / max(1, len(ens_df))),
            "success_on_accepted": float(acc["success"].mean()) if len(acc) else float("nan"),
            "full_coverage_success": float(ens_df["success"].mean()),
            "accepted_minus_full": h4_d,
            "accepted_minus_full_ci": [h4_lo, h4_hi],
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
                "checkpoint_manifest": str(args.checkpoint_manifest),
                "verified_checkpoint_sha256": verified_hashes,
                "override_reason": override_text,
                "step_budgets": {
                    "warmstart_keyaware": 100_000,
                    "curriculum_scratch": 160_000,
                },
                "distance_to_train": dist_stats,
                "val_b_vs_test_v2_overlap": vb_overlap,
                "selective_prediction": sel_pred,
            },
        )
        # Write one-shot completion lock file ONLY after all outputs succeed
        lock_payload = {
            "completed": True,
            "required_tag": args.required_tag,
            "n_test_maps": len(maps),
            "seeds": SEEDS,
            "override_reason": override_text,
        }
        lock_path.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")

        print("=== test_v2 Distance to train (<= 0.05) ===")
        print(dist_stats)
        print("\n=== val_b vs test_v2 Overlap ===")
        print(vb_overlap)
        print("\n=== Selective Prediction (frozen val_b online ent_first10 threshold) ===")
        print(json.dumps(sel_pred, indent=2))
        print("\n=== Online Abstention AUROCs (ent_first10 & trivial first-10 baselines) ===")
        print(online_auc_df.to_string(index=False))
        print("\n=== Paired AUROC Diffs: ent_first10 - trivial baselines (exploratory) ===")
        print(online_auc_diff_df.to_string(index=False))
        print("\n=== Pre-registered & Exploratory Paired Comparisons ===")
        print(paired_df.to_string(index=False))
        print("\n=== Baseline Breakdown ===")
        print(format_summary_markdown(base_sum))
        print("\n=== Overall Summary (5 seeds, raw & wrapped separated) ===")
        print(summary_df.to_string(index=False))
        print("\n=== Per-Difficulty Summary ===")
        print(per_diff_df.to_string(index=False))
        print("\n=== Per-Archetype Summary ===")
        print(per_arch_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
