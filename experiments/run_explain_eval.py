"""Evaluate Module 7 explainer on splits_v2/val with frozen bc_n1500 + wrapper + ent_first10."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from stable_baselines3 import PPO

from atlas.env import load_split
from atlas.env.astar import solve_expert
from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import CellType, MapSpec, TaskConfig
from atlas.explain import (
    FROZEN_ENT_FIRST10_THRESHOLD,
    EpisodeLog,
    Explanation,
    explain_episode,
    verify_explanation_faithfulness,
)
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.uncertainty import PolicyEnsemble

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = REPO_ROOT / "data" / "generated" / "splits_v2"
CKPT_MANIFEST = REPO_ROOT / "data" / "generated" / "checkpoint_manifest.json"
OUT_DIR = REPO_ROOT / "reports" / "explain_v1"
FROZEN_WRAPPER = "argmax+mask+no_loop"
MAX_RSS_GB = 4.0
FAITHFULNESS_SAMPLE_N = 50


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    try:
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        ).splitlines()
        dirty = len(porcelain) > 0
        dirty_count = len(porcelain)
        dirty_paths = porcelain[:50]
    except Exception:
        dirty = None
        dirty_count = None
        dirty_paths = []
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_dirty_count": dirty_count,
        "git_dirty_paths": dirty_paths,
    }


def _check_mem(label: str) -> float:
    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    if rss_gb > MAX_RSS_GB:
        raise MemoryError(f"RSS {rss_gb:.2f} GB exceeded {MAX_RSS_GB:.1f} GB at {label}")
    return rss_gb


def _verify_bc_checkpoints() -> list[Path]:
    manifest = json.loads(CKPT_MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["checkpoints"]["bc_n1500"]
    paths: list[Path] = []
    for rel_path, meta in sorted(entries.items()):
        p = REPO_ROOT / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen checkpoint: {p}")
        actual = _sha256_file(p)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {rel_path}: {actual} != {meta['sha256']}")
        paths.append(p)
    return paths


def _map_doors(spec: MapSpec) -> tuple[tuple[int, int], ...]:
    coords = np.argwhere(spec.grid == int(CellType.DOOR))
    return tuple((int(r), int(c)) for r, c in coords)


def _compute_ensemble_ent_first10(
    ensemble: PolicyEnsemble,
    val_maps: list[MapSpec],
    task: TaskConfig,
) -> dict[str, float]:
    """Compute frozen ent_first10 per val map from 1 greedy ensemble rollout (first 10 steps)."""
    env = GridWorldEnv(maps=val_maps, task=task, include_hazard_phase=True)
    out: dict[str, float] = {}
    for idx, spec in enumerate(val_maps):
        obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
        ents: list[float] = []
        done = False
        while not done:
            est = ensemble.estimate(obs)
            if len(ents) < 10:
                ents.append(float(est.predictive_entropy))
            obs, _, terminated, truncated, _ = env.step(int(est.action))
            done = terminated or truncated
        out[spec.map_id] = float(np.mean(ents)) if ents else 0.0
    return out


def _rollout_episode_log(
    env: GridWorldEnv,
    agent: WrappedPolicyAgent,
    spec: MapSpec,
    map_idx: int,
    seed: int,
) -> EpisodeLog:
    obs, info = env.reset(seed=seed, options={"map_index": map_idx})
    agent.reset(env, obs, info, seed=seed)
    positions: list[tuple[int, int]] = [tuple(int(x) for x in info["agent_pos"])]
    actions: list[int] = []
    invalid_count = 0
    done = False
    while not done:
        prev_pos = positions[-1]
        act = int(agent.act(obs, env))
        obs, _, terminated, truncated, info = env.step(act)
        cur_pos = tuple(int(x) for x in info["agent_pos"])
        actions.append(act)
        positions.append(cur_pos)
        if act in (0, 1, 2, 3) and cur_pos == prev_pos:
            invalid_count += 1
        elif act == 4 and not info["opened_door"] and not spec.hazards:
            invalid_count += 1
        done = terminated or truncated

    return EpisodeLog(
        map_id=spec.map_id,
        difficulty=spec.difficulty.value,
        termination_reason=str(info["termination_reason"]),
        positions=tuple(positions),
        actions=tuple(actions),
        steps=int(info["steps"]),
        collected_key=bool(info["collected_key"]),
        opened_door=bool(info["opened_door"]),
        hit_trap=bool(info["hit_trap"]),
        hit_hazard=bool(info["hit_hazard"]),
        map_has_key=bool(np.any(spec.grid == int(CellType.KEY))),
        map_has_door=bool(np.any(spec.grid == int(CellType.DOOR))),
        door_positions=_map_doors(spec),
        invalid_action_count=int(invalid_count),
        abstained=False,
        seed=seed,
        metadata={"archetype": spec.archetype},
    )


def _pick_examples(
    records: list[tuple[EpisodeLog, Explanation, bool, int | None, float]],
) -> list[dict[str, Any]]:
    """Select 2 success examples and 4 failure examples covering distinct failure categories."""
    selected: list[tuple[EpisodeLog, Explanation, bool, int | None, float]] = []
    used_maps: set[str] = set()

    # 2 successes (prefer 1 key/door + 1 static/other)
    for pref in ("keys_doors", "static_maze", "traps", "moving_hazards"):
        if len(selected) >= 2:
            break
        for rec in records:
            if (
                rec[1].failure_category == "success"
                and rec[0].difficulty == pref
                and rec[0].map_id not in used_maps
            ):
                selected.append(rec)
                used_maps.add(rec[0].map_id)
                break

    # 4 failures (distinct categories first, then fill)
    fail_recs = [r for r in records if r[1].failure_category != "success"]
    seen_cats: set[str] = set()
    for rec in fail_recs:
        if len(selected) >= 6:
            break
        if rec[1].failure_category not in seen_cats and rec[0].map_id not in used_maps:
            selected.append(rec)
            seen_cats.add(rec[1].failure_category)
            used_maps.add(rec[0].map_id)
    for rec in fail_recs:
        if len(selected) >= 6:
            break
        if rec[0].map_id not in used_maps:
            selected.append(rec)
            used_maps.add(rec[0].map_id)

    return [
        {
            "map_id": log.map_id,
            "seed": log.seed,
            "difficulty": log.difficulty,
            "archetype": log.metadata.get("archetype"),
            "failure_category": exp.failure_category,
            "cause_known": exp.cause_known,
            "would_abstain_by_ent_first10": bool(ent > FROZEN_ENT_FIRST10_THRESHOLD),
            "explanation": exp.to_dict(),
        }
        for log, exp, _solv, _ast, ent in selected
    ]


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_paths = _verify_bc_checkpoints()
    val_maps = load_split(SPLIT_DIR, "val")
    task = TaskConfig(max_steps=100)
    peak_rss_gb = _check_mem("after_load_val")

    # Precompute space-time A* plans on val (avoid_traps=True matches bc_n1500 task).
    astar_cache: dict[str, tuple[bool, int | None]] = {}
    for spec in val_maps:
        plan = solve_expert(spec, avoid_traps=True, max_time_steps=task.max_steps)
        astar_cache[spec.map_id] = (bool(plan.solvable), plan.cost if plan.solvable else None)

    models = [PPO.load(str(p), device="cpu") for p in ckpt_paths]
    ensemble = PolicyEnsemble(models, name="bc_n1500_ens5")
    ent_by_map = _compute_ensemble_ent_first10(ensemble, val_maps, task)
    peak_rss_gb = max(peak_rss_gb, _check_mem("after_ensemble_ent"))

    env = GridWorldEnv(maps=val_maps, task=task, include_hazard_phase=True)
    records: list[tuple[EpisodeLog, Explanation, bool, int | None, float]] = []
    for seed_idx, model in enumerate(models):
        agent = WrappedPolicyAgent(model, mode=FROZEN_WRAPPER, seed=seed_idx)
        for map_idx, spec in enumerate(val_maps):
            log = _rollout_episode_log(env, agent, spec, map_idx, seed_idx)
            solv, ast_steps = astar_cache[spec.map_id]
            ent10 = ent_by_map[spec.map_id]
            exp = explain_episode(
                log,
                astar_solvable=solv,
                astar_steps=ast_steps,
                ent_first10=ent10,
                ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
                task_config=task,
            )
            records.append((log, exp, solv, ast_steps, ent10))
    peak_rss_gb = max(peak_rss_gb, _check_mem("after_rollouts"))

    # Faithfulness check on 50 random episodes
    rng = np.random.default_rng(42)
    sample_idxs = rng.choice(
        len(records), size=min(FAITHFULNESS_SAMPLE_N, len(records)), replace=False
    )
    mismatch_episodes = 0
    mismatch_details: list[dict[str, Any]] = []
    for i in sample_idxs:
        log, exp, solv, ast_steps, ent10 = records[int(i)]
        errs = verify_explanation_faithfulness(
            log,
            exp,
            astar_solvable=solv,
            astar_steps=ast_steps,
            ent_first10=ent10,
            ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
            task_config=task,
        )
        if errs:
            mismatch_episodes += 1
            mismatch_details.append({"map_id": log.map_id, "seed": log.seed, "errors": errs})

    # Aggregate statistics
    cat_counts = Counter(r[1].failure_category for r in records)
    diff_cat_counts = Counter((r[0].difficulty, r[1].failure_category) for r in records)
    n_failures = sum(1 for r in records if r[1].failure_category != "success")
    n_unknown_cause = sum(
        1 for r in records if r[1].failure_category != "success" and not r[1].cause_known
    )
    n_maps_above_thr = sum(1 for v in ent_by_map.values() if v > FROZEN_ENT_FIRST10_THRESHOLD)
    sent_lens = [len(r[1].sentences) for r in records]
    word_lens = [len(r[1].text.split()) for r in records]
    char_lens = [len(r[1].text) for r in records]

    # Write CSV breakdown
    csv_path = OUT_DIR / "category_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["failure_category", "count", "fraction"])
        w.writeheader()
        for cat, cnt in sorted(cat_counts.items()):
            w.writerow(
                {
                    "failure_category": cat,
                    "count": cnt,
                    "fraction": f"{cnt / len(records):.4f}",
                }
            )

    examples = _pick_examples(records)
    (OUT_DIR / "examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")

    git_prov = _git_provenance()
    summary = {
        "split": "splits_v2/val (96 maps x 5 frozen bc_n1500 seeds = 480 episodes)",
        "wrapper": FROZEN_WRAPPER,
        "ent_first10_threshold": FROZEN_ENT_FIRST10_THRESHOLD,
        "val_maps_above_ent_first10_threshold": int(n_maps_above_thr),
        "val_maps_total": len(val_maps),
        "n_episodes": len(records),
        "n_success": int(cat_counts.get("success", 0)),
        "n_failures": int(n_failures),
        "unknown_cause_failures": int(n_unknown_cause),
        "category_counts": dict(sorted(cat_counts.items())),
        "by_difficulty_category": {
            f"{d}::{c}": cnt for (d, c), cnt in sorted(diff_cat_counts.items())
        },
        "faithfulness_check": {
            "n_sampled": int(len(sample_idxs)),
            "mismatch_episodes": int(mismatch_episodes),
            "mismatch_rate": float(mismatch_episodes / max(1, len(sample_idxs))),
            "details": mismatch_details,
        },
        "length_stats": {
            "sentences": {
                "min": int(np.min(sent_lens)),
                "median": float(np.median(sent_lens)),
                "max": int(np.max(sent_lens)),
            },
            "words": {
                "min": int(np.min(word_lens)),
                "median": float(np.median(word_lens)),
                "max": int(np.max(word_lens)),
            },
            "chars": {
                "min": int(np.min(char_lens)),
                "median": float(np.median(char_lens)),
                "max": int(np.max(char_lens)),
            },
        },
        "provenance": {
            **git_prov,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": "cpu",
            "peak_rss_gb": round(peak_rss_gb, 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "checkpoints_verified": len(ckpt_paths),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write SHA-256 manifest for outputs
    manifest: dict[str, dict[str, Any]] = {}
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(REPO_ROOT).as_posix()
            manifest[rel] = {"sha256": _sha256_file(p), "bytes": p.stat().st_size}
    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"files": manifest}, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"PROVENANCE: commit={git_prov['git_commit'][:7]} dirty={git_prov['git_dirty']} "
        f"(count={git_prov['git_dirty_count']}) ckpts_ok={len(ckpt_paths)}/5 "
        f"rss={peak_rss_gb:.3f}GB elapsed={summary['provenance']['elapsed_s']}s"
    )
    print("\n--- CATEGORY COUNTS ---")
    print(csv_path.read_text(encoding="utf-8").strip())
    print(
        f"\nUNKNOWN_CAUSE_FAILURES: {n_unknown_cause}/{n_failures} "
        f"| VAL_MAPS_ABOVE_ENT_THRESHOLD: {n_maps_above_thr}/{len(val_maps)}"
    )
    print("\n--- LENGTH STATS ---")
    print(json.dumps(summary["length_stats"], indent=2))
    print("\n--- FAITHFULNESS CHECK ---")
    print(json.dumps(summary["faithfulness_check"], indent=2))
    print("\n--- 6 EXAMPLES (2 SUCCESS, 4 FAILURE) ---")
    for idx, ex in enumerate(examples, start=1):
        facts_compact = {
            k: ex["explanation"]["facts"][k]
            for k in sorted({fk for s in ex["explanation"]["sentences"] for fk in s["fact_keys"]})
        }
        print(
            f"\n[{idx}] map={ex['map_id']} seed={ex['seed']} diff={ex['difficulty']} "
            f"cat={ex['failure_category']} cause_known={ex['cause_known']} "
            f"ent_above_thr={ex['would_abstain_by_ent_first10']}"
        )
        print(f"TEXT: {ex['explanation']['text']}")
        print(f"FACTS_USED: {json.dumps(facts_compact)}")
    print(f"\nMANIFEST: {len(manifest)} files hashed -> reports/explain_v1/manifest.json")


if __name__ == "__main__":
    main()
