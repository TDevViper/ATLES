"""Experiment E2: Equal-k human vs A* demo comparison on val with paired map-bootstrap CIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.env import TaskConfig, load_split
from atlas.imitation import (
    check_observation_consistency,
    flatten_episodes,
    load_demos,
    make_bc_agent,
    train_bc,
    verify_demo_leakage,
)
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import (
    evaluate_agents,
    map_level_bootstrap_ci,
    paired_map_bootstrap_diff_ci,
)
from atlas.utils.provenance import write_provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E2: Equal-k human vs A* demos on val.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation_v2.yaml"))
    parser.add_argument("--human-dir", type=Path, default=Path("data/generated/demos_human_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/e2_human_vs_astar"))
    parser.add_argument("--keep-failed", action="store_true", help="Include failed human demos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        if not (args.human_dir / "index.json").exists():
            print(
                f"No human demos found at {args.human_dir}.\n"
                "Record first with:\n"
                "  .venv/bin/python experiments/record_human_demos.py "
                "--split-dir data/generated/splits_v2 --episodes 60"
            )
            return

        split_dir = Path(cfg["split_dir"])
        train_maps = load_split(split_dir, "train")
        val_maps = load_split(split_dir, "val")
        dev_test_maps = load_split(split_dir, "dev_test")
        task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))

        human_all, h_meta = load_demos(args.human_dir)
        human_eps = human_all if args.keep_failed else [ep for ep in human_all if ep.success]
        astar_eps, _ = load_demos(Path(cfg["demo_dir"]))
        verify_demo_leakage(human_eps, val_maps, dev_test_maps)

        human_map_ids = {ep.map_id for ep in human_eps}
        matched_astar = [ep for ep in astar_eps if ep.map_id in human_map_ids]
        print(
            f"Matched equal-k maps: human={len(human_eps)} (raw={len(human_all)}), "
            f"astar={len(matched_astar)}"
        )

        h_ok, h_conf, _ = check_observation_consistency(human_eps)
        a_ok, a_conf, _ = check_observation_consistency(matched_astar)
        h_ratio = float(np.mean([ep.length / max(1, ep.astar_steps or 1) for ep in human_eps]))
        print(f"Human avg path ratio vs oracle: {h_ratio:.2f}x | conflicts={h_conf} (ok={h_ok})")
        print(f"A*    avg path ratio vs oracle: 1.00x | conflicts={a_conf} (ok={a_ok})")

        bc_cfg = cfg["bc"]
        seeds = [int(s) for s in bc_cfg["seeds"]]
        ep_chunks: list[pd.DataFrame] = []
        run_rows: list[dict] = []

        for source, eps in [("astar_matched", matched_astar), ("human", human_eps)]:
            obs, act = flatten_episodes(eps)
            for seed in seeds:
                res = train_bc(
                    obs=obs,
                    actions=act,
                    env_template_maps=train_maps,
                    val_maps=(),
                    task=task,
                    include_hazard_phase=bool(cfg.get("include_hazard_phase", True)),
                    seed=seed,
                    arch=str(bc_cfg.get("arch", "agent_vin")),
                    channels=int(bc_cfg.get("channels", 32)),
                    n_layers=int(bc_cfg.get("n_layers", 6)),
                    features_dim=int(bc_cfg.get("features_dim", 64)),
                    lr=float(bc_cfg.get("lr", 1e-3)),
                    fixed_grad_steps=int(bc_cfg.get("fixed_grad_steps", 600)),
                    eval_every_steps=int(bc_cfg.get("fixed_grad_steps", 600)),
                )
                ep_df, _, _ = evaluate_agents(
                    agents={
                        source: lambda _, m=res.model, n=source: make_bc_agent(
                            m, name=n, deterministic=True
                        )
                    },
                    maps=val_maps,
                    seeds=[seed],
                    task=task,
                    include_hazard_phase=bool(cfg.get("include_hazard_phase", True)),
                )
                ep_df["source"] = source
                ep_chunks.append(ep_df)
                run_rows.append(
                    {
                        "source": source,
                        "seed": seed,
                        "n_episodes": len(eps),
                        "n_transitions": len(act),
                        "val_success": float(ep_df["success"].mean()),
                        "peak_rss_gb": round(res.peak_rss_gb, 3),
                    }
                )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        all_ep_df = pd.concat(ep_chunks, ignore_index=True)
        runs_df = pd.DataFrame(run_rows)
        all_ep_df.to_csv(args.output_dir / "episodes.csv", index=False)
        runs_df.to_csv(args.output_dir / "runs.csv", index=False)

        h_ep = all_ep_df[all_ep_df["source"] == "human"]
        a_ep = all_ep_df[all_ep_df["source"] == "astar_matched"]
        diff, d_lo, d_hi = paired_map_bootstrap_diff_ci(h_ep, a_ep, "success", seed=42)

        summary_rows = []
        for source, grp in all_ep_df.groupby("source"):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            pr = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            summary_rows.append(
                {
                    "source": source,
                    "val_success_mean": float(grp["success"].mean()),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "path_ratio_succ_mean": float(pr.mean()) if len(pr) > 0 else np.nan,
                }
            )
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(args.output_dir / "summary.csv", index=False)
        write_provenance(
            args.output_dir,
            config_path=str(args.config),
            seeds=seeds,
            extra={
                "human_dir": str(args.human_dir),
                "human_meta": h_meta.get("extra_metadata", {}),
                "paired_human_minus_astar": {"diff": diff, "ci_low": d_lo, "ci_high": d_hi},
            },
        )
        print("\n=== E2 Equal-k Human vs A* (val, 5 seeds, raw argmax) ===")
        print(summary_df.to_string(index=False))
        print(
            f"Paired (human - astar) 95% CI: {diff*100:+.1f}% [{d_lo*100:+.1f}%, {d_hi*100:+.1f}%]"
        )
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
