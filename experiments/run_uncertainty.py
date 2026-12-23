"""Module 6a: Ensemble uncertainty, abstention, calibration, and OOD shift evaluation.

Runs strictly on train-seen, frozen val, and fresh synthetic OOD sets (combined 10x10 and 12x12).
Does not touch the locked final test split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atlas.env import Difficulty, GridWorldEnv, MapSpec, TaskConfig, generate_splits, load_split
from atlas.uncertainty import (
    PolicyEnsemble,
    brier_score,
    compute_auroc_with_bootstrap,
    coverage_success_curve,
    expected_calibration_error,
)
from atlas.utils import PeakMemoryTracker, configure_runtime, start_memory_guard


def _rollout_ensemble(
    ensemble: PolicyEnsemble,
    maps: list[MapSpec],
    *,
    task: TaskConfig,
    split_label: str,
    ensemble_label: str,
) -> pd.DataFrame:
    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=True)
    rows = []
    for idx, spec in enumerate(maps):
        obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
        mi_trace: list[float] = []
        ent_trace: list[float] = []
        vote_trace: list[float] = []
        maxp_trace: list[float] = []
        terminated = False
        truncated = False
        info = {}
        while not (terminated or truncated):
            est = ensemble.estimate(obs)
            mi_trace.append(est.mutual_info)
            ent_trace.append(est.predictive_entropy)
            vote_trace.append(est.vote_disagreement)
            maxp_trace.append(est.max_prob)
            obs, _, terminated, truncated, info = env.step(est.action)

        rows.append(
            {
                "ensemble": ensemble_label,
                "eval_set": split_label,
                "map_id": spec.map_id,
                "family_id": spec.family_id,
                "difficulty": spec.difficulty.value,
                "grid_size": spec.height,
                "success": int(info["success"]),
                "failure": int(not info["success"]),
                "termination_reason": info["termination_reason"],
                "steps": int(info["steps"]),
                "mi_mean": float(np.mean(mi_trace)),
                "mi_max": float(np.max(mi_trace)),
                "ent_mean": float(np.mean(ent_trace)),
                "ent_max": float(np.max(ent_trace)),
                "vote_mean": float(np.mean(vote_trace)),
                "vote_max": float(np.max(vote_trace)),
                "maxp_mean": float(np.mean(maxp_trace)),
                "maxp_min": float(np.min(maxp_trace)),
                "inv_maxp_mean": float(1.0 - np.mean(maxp_trace)),
            }
        )
    return pd.DataFrame(rows)


def _plot_coverage_success(df_val: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    signals = [
        ("mi_mean", "#2563eb", "Ensemble Mutual Info (mean)"),
        ("mi_max", "#1d4ed8", "Ensemble Mutual Info (max)"),
        ("vote_mean", "#7c3aed", "Vote Disagreement (mean)"),
        ("ent_mean", "#ea580c", "Predictive Entropy (mean)"),
        ("inv_maxp_mean", "#64748b", "1 − Max Prob (mean)"),
    ]
    for col, color, lbl in signals:
        cdf, aurc = coverage_success_curve(df_val["success"].to_numpy(), df_val[col].to_numpy())
        ls = "--" if col == "ent_mean" or col == "inv_maxp_mean" else "-"
        ax.plot(
            cdf["coverage"] * 100.0,
            cdf["success_rate"] * 100.0,
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{lbl} (AURC={aurc:.3f})",
        )
    base_sr = float(df_val["success"].mean()) * 100.0
    ax.axhline(base_sr, color="#94a3b8", linestyle=":", label=f"Full coverage ({base_sr:.1f}%)")
    ax.set_xlabel("Coverage (% of Episodes Accepted Without Abstaining)")
    ax.set_ylabel("Success Rate on Accepted Episodes (%)")
    ax.set_xlim(10, 100)
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_ood_shift(ep_df: pd.DataFrame, out_path: Path, ensemble_label: str) -> None:
    sub = ep_df[ep_df["ensemble"] == ensemble_label]
    order = ["seen_train_bal", "unseen_val", "ood_combined_10x10", "ood_size_12x12"]
    order = [o for o in order if o in sub["eval_set"].values]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    colors = ["#16a34a", "#2563eb", "#f59e0b", "#dc2626"][: len(order)]

    mi_means = [float(sub.loc[sub["eval_set"] == o, "mi_mean"].mean()) for o in order]
    mi_se = [
        float(
            sub.loc[sub["eval_set"] == o, "mi_mean"].std(ddof=1)
            / np.sqrt(max(1, (sub["eval_set"] == o).sum()))
        )
        for o in order
    ]
    sr_means = [float(sub.loc[sub["eval_set"] == o, "success"].mean()) * 100.0 for o in order]

    axes[0].bar(range(len(order)), mi_means, yerr=mi_se, capsize=4, color=colors)
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels(order, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Mean Ensemble Mutual Info (nats)")
    axes[0].set_title("Uncertainty Rises Under Layout & OOD Shift")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    axes[1].bar(range(len(order)), sr_means, color=colors)
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels(order, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Ensemble Success Rate (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Success Rate Drop Under Shift")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(f"ATLAS Module 6a: OOD Shift Check ({ensemble_label})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_calibration(
    df_val: pd.DataFrame,
    out_path: Path,
    ece: float,
    brier: float,
    title: str,
) -> None:
    _, rel_df = expected_calibration_error(
        df_val["success"].to_numpy(),
        df_val["maxp_mean"].to_numpy(),
        n_bins=10,
    )
    valid = rel_df.dropna(subset=["mean_conf", "empirical_acc"])
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")
    ax.plot(
        valid["mean_conf"],
        valid["empirical_acc"],
        marker="o",
        linewidth=2.0,
        color="#2563eb",
        label=f"Mean max-prob (ECE={ece:.3f}, Brier={brier:.3f})",
    )
    ax.set_xlabel("Mean Step Max-Softmax Confidence")
    ax.set_ylabel("Empirical Episode Success Rate")
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Module 6a ensemble uncertainty evaluation.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/uncertainty_v2"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        train_maps = load_split("data/generated/splits_v2", "train")
        val_maps = load_split("data/generated/splits_v2", "val")

        # Balanced seen train slice (24/difficulty = 96 maps, matching val size!)
        seen_bal: list[MapSpec] = []
        for d in (
            Difficulty.STATIC_MAZE,
            Difficulty.KEYS_DOORS,
            Difficulty.TRAPS,
            Difficulty.MOVING_HAZARDS,
        ):
            seen_bal.extend([m for m in train_maps if m.difficulty == d][:24])

        # Fresh synthetic OOD sets (disjoint master seed 77777, final test split untouched)
        ood_combined = generate_splits(
            difficulties=[Difficulty.COMBINED],
            families_per_difficulty={"ood": 24},
            variants_per_family=2,
            size=10,
            master_seed=77777,
        )["ood"]
        ood_12x12_dict = generate_splits(
            difficulties=[Difficulty.STATIC_MAZE, Difficulty.TRAPS, Difficulty.MOVING_HAZARDS],
            families_per_difficulty={"ood12": 8},
            variants_per_family=2,
            size=12,
            master_seed=77778,
        )
        ood_12x12 = ood_12x12_dict["ood12"]

        eval_sets = [
            ("seen_train_bal", seen_bal, TaskConfig(max_steps=100)),
            ("unseen_val", val_maps, TaskConfig(max_steps=100)),
            ("ood_combined_10x10", ood_combined, TaskConfig(max_steps=120)),
            ("ood_size_12x12", ood_12x12, TaskConfig(max_steps=120)),
        ]

        ensembles = {
            "bc_n1500_ens5": [
                f"checkpoints/imitation_v2/bc_v2_n1500_seed{s}.zip" for s in range(5)
            ],
            "bc_ppo_warmup_ens5": [
                f"checkpoints/ppo_warmup_v2/warmstart_keyaware_seed{s}.zip" for s in range(5)
            ],
        }

        chunks: list[pd.DataFrame] = []
        with PeakMemoryTracker() as mem:
            for ens_name, paths in ensembles.items():
                ens = PolicyEnsemble.from_checkpoints(paths, name=ens_name, device="cpu")
                for set_name, maps, task in eval_sets:
                    print(f"[{ens_name}] evaluating on {set_name} ({len(maps)} maps)...")
                    df = _rollout_ensemble(
                        ens, maps, task=task, split_label=set_name, ensemble_label=ens_name
                    )
                    chunks.append(df)

        all_df = pd.concat(chunks, ignore_index=True)
        all_df.to_csv(args.output_dir / "episodes.csv", index=False)

        # AUROC, AURC, ECE, Brier summary on unseen_val AND pooled (seen+val+ood)
        metric_rows = []
        for ens_name in ensembles:
            for scope_name, sdf in [
                (
                    "unseen_val",
                    all_df[
                        (all_df["ensemble"] == ens_name) & (all_df["eval_set"] == "unseen_val")
                    ],
                ),
                ("all_shifted", all_df[all_df["ensemble"] == ens_name]),
            ]:
                for sig in ("mi_mean", "mi_max", "vote_mean", "ent_mean", "inv_maxp_mean"):
                    auc, lo, hi = compute_auroc_with_bootstrap(
                        sdf["failure"].to_numpy(), sdf[sig].to_numpy(), seed=42
                    )
                    _, aurc = coverage_success_curve(
                        sdf["success"].to_numpy(), sdf[sig].to_numpy()
                    )
                    metric_rows.append(
                        {
                            "ensemble": ens_name,
                            "scope": scope_name,
                            "signal": sig,
                            "n_episodes": len(sdf),
                            "success_rate": float(sdf["success"].mean()),
                            "auroc_failure": auc,
                            "auroc_ci_low": lo,
                            "auroc_ci_high": hi,
                            "aurc": aurc,
                            "peak_rss_gb": round(mem.peak_gb, 3),
                        }
                    )
        metrics_df = pd.DataFrame(metric_rows)
        metrics_df.to_csv(args.output_dir / "uncertainty_metrics.csv", index=False)

        # Shift summary per eval set
        shift_df = (
            all_df.groupby(["ensemble", "eval_set"], as_index=False)
            .agg(
                n_maps=("success", "count"),
                success_rate=("success", "mean"),
                mi_mean=("mi_mean", "mean"),
                ent_mean=("ent_mean", "mean"),
                vote_mean=("vote_mean", "mean"),
                maxp_mean=("maxp_mean", "mean"),
            )
        )
        shift_df.to_csv(args.output_dir / "ood_shift_summary.csv", index=False)

        # Calibration summary on unseen_val
        cal_rows = []
        for ens_name in ensembles:
            vdf = all_df[(all_df["ensemble"] == ens_name) & (all_df["eval_set"] == "unseen_val")]
            ece, _ = expected_calibration_error(
                vdf["success"].to_numpy(), vdf["maxp_mean"].to_numpy()
            )
            br = brier_score(vdf["success"].to_numpy(), vdf["maxp_mean"].to_numpy())
            cal_rows.append({"ensemble": ens_name, "ece_10bin": ece, "brier": br})
            if ens_name == "bc_n1500_ens5":
                _plot_coverage_success(
                    vdf,
                    args.output_dir / "coverage_success_curve.png",
                    "ATLAS Module 6a: Coverage vs Success (BC 5-member ensemble, val)",
                )
                _plot_calibration(
                    vdf,
                    args.output_dir / "calibration_reliability.png",
                    ece,
                    br,
                    "Calibration Reliability (BC 5-member ensemble, val)",
                )
                _plot_ood_shift(
                    all_df,
                    args.output_dir / "uncertainty_seen_vs_unseen_vs_ood.png",
                    ens_name,
                )
        pd.DataFrame(cal_rows).to_csv(args.output_dir / "calibration_summary.csv", index=False)

        print("\n=== OOD Shift Summary ===")
        print(shift_df.to_string(index=False))
        print("\n=== Failure-Prediction AUROC & AURC (unseen_val & pooled) ===")
        print(metrics_df.to_string(index=False))
        print("\n=== Calibration (unseen_val) ===")
        print(pd.DataFrame(cal_rows).to_string(index=False))
        print(f"Peak RSS memory: {mem.peak_gb:.3f} GB")
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
