"""Task 4: Confirm frozen model choices and re-pick abstention threshold on val_b ONCE."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from stable_baselines3 import PPO

from atlas.env import Difficulty, GridWorldEnv, MapSpec, TaskConfig, generate_splits, load_split
from atlas.env.gridworld import CH_AGENT
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.uncertainty import (
    PolicyEnsemble,
    compute_auroc_with_bootstrap,
    compute_first_k_signals,
    coverage_success_curve,
    evaluate_online_abstention_signals,
)
from atlas.utils import configure_runtime, start_memory_guard
from atlas.utils.eval import (
    evaluate_agents,
    map_level_bootstrap_ci,
    paired_map_bootstrap_diff_ci,
)
from atlas.utils.provenance import write_provenance

MODES = ("argmax", "sample", "argmax+mask+no_loop")


def _load_val_b(val_b_dir: Path) -> list[MapSpec]:
    target = val_b_dir / "val_b.json"
    sha_file = val_b_dir / "val_b.sha256"
    expected = sha_file.read_text(encoding="utf-8").strip().split()[0]
    h = hashlib.sha256()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise SystemExit(f"ERROR: val_b SHA-256 mismatch! expected={expected} actual={actual}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [MapSpec.from_dict(item) for item in raw]


def _rollout_ensemble_with_uncertainty(
    ensemble: PolicyEnsemble,
    maps: list[MapSpec],
    task: TaskConfig,
    eval_set: str,
) -> pd.DataFrame:
    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=True)
    rows = []
    for idx, spec in enumerate(maps):
        obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
        mi_t, ent_t, vote_t, maxp_t = [], [], [], []
        terminated = False
        truncated = False
        info = {}
        while not (terminated or truncated):
            est = ensemble.estimate(obs)
            mi_t.append(est.mutual_info)
            ent_t.append(est.predictive_entropy)
            vote_t.append(est.vote_disagreement)
            maxp_t.append(est.max_prob)
            obs, _, terminated, truncated, info = env.step(est.action)
        rows.append(
            {
                "eval_set": eval_set,
                "map_id": spec.map_id,
                "difficulty": spec.difficulty.value,
                "success": int(info["success"]),
                "failure": int(not info["success"]),
                "mi_mean": float(np.mean(mi_t)),
                "ent_mean": float(np.mean(ent_t)),
                "vote_mean": float(np.mean(vote_t)),
                "maxp_mean": float(np.mean(maxp_t)),
            }
        )
    return pd.DataFrame(rows)


def _agent_pos_from_obs(obs: np.ndarray) -> tuple[int, int]:
    idx = np.argwhere(obs[CH_AGENT] > 0.5)
    return (int(idx[0, 0]), int(idx[0, 1]))


def _run_online_baselines_on_val_b(out_dir: Path) -> None:
    val_b = _load_val_b(Path("data/generated/val_b"))
    task = TaskConfig(max_steps=100)
    seeds = [0, 1, 2, 3, 4]
    ens_paths = [f"checkpoints/imitation_v2/bc_v2_n1500_seed{s}.zip" for s in seeds]
    ens = PolicyEnsemble.from_checkpoints(ens_paths, name="bc_n1500_ens5", device="cpu")
    env = GridWorldEnv(maps=val_b, task=task, include_hazard_phase=True)
    rows = []
    for idx, spec in enumerate(val_b):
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
        rows.append(
            {
                "map_id": spec.map_id,
                "difficulty": spec.difficulty.value,
                "success": int(info["success"]),
                "failure": int(not info["success"]),
                "ep_len": int(info["steps"]),
                **sigs,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "online_baselines_val_b_episodes.csv", index=False)
    auc_df, curves = evaluate_online_abstention_signals(df, seed=42, n_bootstrap=2000)
    auc_df.to_csv(out_dir / "online_baselines_val_b_auroc.csv", index=False)
    print("\n=== ITEM 1: ONLINE ABSTENTION BASELINES AUROC ON val_b (2000 boot) ===")
    print(auc_df.to_string(index=False))
    for sig, (cdf, aurc) in curves.items():
        cdf.to_csv(out_dir / f"online_baselines_val_b_curve_{sig}.csv", index=False)
        print(f"\n=== COVERAGE VS SUCCESS: {sig} (AURC={aurc:.6f}) ===")
        print(cdf.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 4: val_b confirmation & online baselines.")
    parser.add_argument("--online-baselines-only", action="store_true")
    args = parser.parse_args()

    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)
    out_dir = Path("reports/task4_val_b")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.online_baselines_only:
        try:
            _run_online_baselines_on_val_b(out_dir)
        finally:
            stop_guard.set()
        return

    try:
        val_b = _load_val_b(Path("data/generated/val_b"))
        val_maps = load_split("data/generated/splits_v2", "val")
        task = TaskConfig(max_steps=100)
        seeds = [0, 1, 2, 3, 4]

        # 1. Confirm frozen choices on val_b (raw BC, wrapped BC, warmstart PPO, curriculum scratch)
        ep_chunks: list[pd.DataFrame] = []
        for s in seeds:
            model_defs = [
                ("bc_n1500", f"checkpoints/imitation_v2/bc_v2_n1500_seed{s}.zip"),
                ("warmstart_keyaware", f"checkpoints/ppo_warmup_v2/warmstart_keyaware_seed{s}.zip"),
                (
                    "curriculum_scratch",
                    f"checkpoints/task1_curriculum_scratch/curriculum_scratch_seed{s}.zip",
                ),
            ]
            for name, path in model_defs:
                if not Path(path).exists():
                    print(f"WARN: missing checkpoint {path}, skipping", flush=True)
                    continue
                m = PPO.load(path, device="cpu")
                agents = {
                    f"{name}::{md}": (
                        lambda sd, mod=m, mode=md, lbl=f"{name}::{md}": WrappedPolicyAgent(
                            mod, mode=mode, name=lbl, seed=sd
                        )
                    )
                    for md in MODES
                }
                df, _, _ = evaluate_agents(
                    agents=agents, maps=val_b, seeds=[s], task=task, include_hazard_phase=True
                )
                df["method"] = name
                df["inference_mode"] = df["agent"].str.split("::").str[1]
                df["train_seed"] = s
                ep_chunks.append(df)

        # 2. 5-seed BC ensemble on val_b, val, and OOD shifts (combined 10x10 & 12x12)
        ens_paths = [f"checkpoints/imitation_v2/bc_v2_n1500_seed{s}.zip" for s in seeds]
        ens = PolicyEnsemble.from_checkpoints(ens_paths, name="bc_n1500_ens5", device="cpu")

        ood_combined = generate_splits(
            difficulties=[Difficulty.COMBINED],
            families_per_difficulty={"ood": 24},
            variants_per_family=2,
            size=10,
            master_seed=77777,
        )["ood"]
        ood_12x12 = generate_splits(
            difficulties=[Difficulty.STATIC_MAZE, Difficulty.TRAPS, Difficulty.MOVING_HAZARDS],
            families_per_difficulty={"ood12": 8},
            variants_per_family=2,
            size=12,
            master_seed=77778,
        )["ood12"]

        vb_ens_df = _rollout_ensemble_with_uncertainty(ens, val_b, task, "val_b")
        val_ens_df = _rollout_ensemble_with_uncertainty(ens, val_maps, task, "val")
        ood10_df = _rollout_ensemble_with_uncertainty(
            ens, ood_combined, TaskConfig(max_steps=120), "ood_combined_10x10"
        )
        ood12_df = _rollout_ensemble_with_uncertainty(
            ens, ood_12x12, TaskConfig(max_steps=120), "ood_size_12x12"
        )

        # Abstention curve & threshold selected on val_b ONLY (target >= 90% success at max cov)
        cov_df, aurc = coverage_success_curve(
            vb_ens_df["success"].to_numpy(), vb_ens_df["ent_mean"].to_numpy()
        )
        cov_df.to_csv(out_dir / "val_b_coverage_curve_ent.csv", index=False)
        hits_95 = cov_df[cov_df["success_rate"] >= 0.95]
        hits_90 = cov_df[cov_df["success_rate"] >= 0.90]
        chosen_row = (
            hits_95.sort_values("coverage", ascending=False).iloc[0]
            if not hits_95.empty
            else (
                hits_90.sort_values("coverage", ascending=False).iloc[0]
                if not hits_90.empty
                else cov_df.iloc[-1]
            )
        )
        threshold_info = {
            "signal": "ent_mean",
            "threshold": float(chosen_row["threshold"]),
            "val_b_coverage": float(chosen_row["coverage"]),
            "val_b_n_accepted": int(chosen_row["n_accepted"]),
            "val_b_n_total": int(len(vb_ens_df)),
            "val_b_success_on_accepted": float(chosen_row["success_rate"]),
            "val_b_full_coverage_success": float(vb_ens_df["success"].mean()),
            "val_b_aurc": aurc,
        }
        (out_dir / "abstention_threshold_val_b.json").write_text(
            json.dumps(threshold_info, indent=2), encoding="utf-8"
        )

        # Per-difficulty AUROC of uncertainty predicting failure on val_b
        diff_auc_rows = []
        for diff in sorted(vb_ens_df["difficulty"].unique()):
            sub = vb_ens_df[vb_ens_df["difficulty"] == diff]
            for sig in ("mi_mean", "ent_mean", "vote_mean"):
                auc, lo, hi = compute_auroc_with_bootstrap(
                    sub["failure"].to_numpy(), sub[sig].to_numpy(), seed=42
                )
                diff_auc_rows.append(
                    {
                        "difficulty": diff,
                        "signal": sig,
                        "n_maps": len(sub),
                        "success_rate": float(sub["success"].mean()),
                        "auroc_failure": auc,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
        diff_auc_df = pd.DataFrame(diff_auc_rows)
        diff_auc_df.to_csv(out_dir / "val_b_auroc_by_difficulty.csv", index=False)

        # AUROC of "val vs OOD" for EACH OOD shift separately!
        ood_auc_rows = []
        for ood_name, odf in [
            ("ood_combined_10x10", ood10_df),
            ("ood_size_12x12", ood12_df),
        ]:
            pooled = pd.concat([val_ens_df, odf], ignore_index=True)
            y_ood = (pooled["eval_set"] == ood_name).astype(int).to_numpy()
            for sig in ("mi_mean", "ent_mean", "vote_mean"):
                auc = float(roc_auc_score(y_ood, pooled[sig].to_numpy()))
                ood_auc_rows.append(
                    {
                        "ood_shift": ood_name,
                        "signal": sig,
                        "n_val": len(val_ens_df),
                        "n_ood": len(odf),
                        "auroc_val_vs_ood": auc,
                    }
                )
        ood_auc_df = pd.DataFrame(ood_auc_rows)
        ood_auc_df.to_csv(out_dir / "auroc_val_vs_each_ood.csv", index=False)

        # Summary of single-model choices on val_b + paired diff vs raw bc_n1500
        all_ep = pd.concat(ep_chunks, ignore_index=True)
        all_ep.to_csv(out_dir / "val_b_episodes.csv", index=False)
        bc_raw = all_ep[(all_ep["method"] == "bc_n1500") & (all_ep["inference_mode"] == "argmax")]
        sum_rows = []
        for (method, md), grp in all_ep.groupby(["method", "inference_mode"]):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            d, d_lo, d_hi = paired_map_bootstrap_diff_ci(grp, bc_raw, "success", seed=42)
            pr = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            sum_rows.append(
                {
                    "method": method,
                    "inference_mode": md,
                    "val_b_success": float(grp["success"].mean()),
                    "ci_low": lo,
                    "ci_high": hi,
                    "vs_bc_raw": d,
                    "vs_bc_raw_lo": d_lo,
                    "vs_bc_raw_hi": d_hi,
                    "excl_zero": bool(d_lo > 0.0 or d_hi < 0.0),
                    "path_ratio_succ": float(pr.mean()) if len(pr) > 0 else np.nan,
                }
            )
        # Append 5-seed ensemble row
        e_lo, e_hi = map_level_bootstrap_ci(vb_ens_df, "success", seed=42)
        ed, ed_lo, ed_hi = paired_map_bootstrap_diff_ci(vb_ens_df, bc_raw, "success", seed=42)
        sum_rows.append(
            {
                "method": "bc_n1500_ens5",
                "inference_mode": "ensemble_mean_argmax",
                "val_b_success": float(vb_ens_df["success"].mean()),
                "ci_low": e_lo,
                "ci_high": e_hi,
                "vs_bc_raw": ed,
                "vs_bc_raw_lo": ed_lo,
                "vs_bc_raw_hi": ed_hi,
                "excl_zero": bool(ed_lo > 0.0 or ed_hi < 0.0),
                "path_ratio_succ": np.nan,
            }
        )
        sum_df = pd.DataFrame(sum_rows)
        sum_df.to_csv(out_dir / "val_b_confirmation_summary.csv", index=False)

        write_provenance(
            out_dir,
            config_path="configs/imitation_v2.yaml + val_b",
            seeds=seeds,
            extra={"abstention_threshold_val_b": threshold_info},
        )
        print("\n=== TASK 4: val_b CONFIRMATION SUMMARY ===")
        print(sum_df.to_string(index=False))
        print("\n=== TASK 4: ABSTENTION THRESHOLD CHOSEN ON val_b ===")
        print(json.dumps(threshold_info, indent=2))
        print("\n=== TASK 4: PER-DIFFICULTY FAILURE AUROC ON val_b ===")
        print(diff_auc_df.to_string(index=False))
        print("\n=== TASK 4: AUROC VAL vs EACH OOD SHIFT ===")
        print(ood_auc_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
