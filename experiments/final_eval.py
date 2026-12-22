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

from stable_baselines3 import PPO

from atlas.baselines import AStarAgent, RandomAgent, RuleAgent
from atlas.env import TaskConfig, load_split
from atlas.rl import PolicyAgent
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import evaluate_agents, format_summary_markdown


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locked final evaluation on test_v2.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation.yaml"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/generated/splits_v2"))
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("reports/final_eval_test_v2"))
    parser.add_argument("--confirm-final-eval", action="store_true")
    parser.add_argument(
        "--skip-clean-check",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Guard 1: Clean working tree
    if not args.skip_clean_check:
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
        maps = load_split(args.split_dir, "test_v2")
        task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))
        include_phase = bool(cfg.get("include_hazard_phase", True))

        agents = {
            "random": lambda s: RandomAgent(seed=s),
            "rule": lambda s: RuleAgent(seed=s),
            "static_astar": lambda s: AStarAgent(avoid_traps=True, use_spacetime=False),
            "astar": lambda s: AStarAgent(avoid_traps=True, use_spacetime=True),
        }
        for ckpt in args.checkpoints:
            name = ckpt.stem
            model = PPO.load(str(ckpt), device="cpu")
            agents[name] = lambda _, m=model, n=name: PolicyAgent(m, name=n, deterministic=True)

        _, _, summary_df = evaluate_agents(
            agents=agents,
            maps=maps,
            seeds=[0, 1, 2, 3, 4],
            task=task,
            include_hazard_phase=include_phase,
            output_dir=args.output_dir,
        )
        peak_gb = float(summary_df["peak_rss_gb"].max())
        print(format_summary_markdown(summary_df, peak_rss_gb=peak_gb))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
