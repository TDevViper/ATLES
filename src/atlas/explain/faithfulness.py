"""Independent Faithfulness v2 verifier (does not share fact-extraction helpers)."""

from __future__ import annotations

from typing import Any

from atlas.env.types import ACTION_DELTAS
from atlas.explain.explainer import Explanation, format_fact_number
from atlas.explain.facts import EpisodeLog

CHECKED_RAW_KEYS: tuple[str, ...] = (
    "revisit_count",
    "backtrack_count",
    "bump_count",
    "most_visited_cell",
    "max_cell_visits",
    "steps",
    "outcome",
    "collected_key",
    "opened_door",
    "hit_trap",
    "hit_hazard",
)


def rederive_facts_independently(
    log: EpisodeLog,
    *,
    astar_solvable: bool | None = None,
    astar_steps: int | None = None,
    ent_first10: float | None = None,
    ent_first10_threshold: float | None = None,
    ent_steps_used: int | None = None,
) -> dict[str, Any]:
    """Re-derive core episode facts directly from raw log tuples without sharing helpers."""
    seen: dict[tuple[int, int], int] = {}
    revisits = 0
    for pos in log.positions:
        prev = seen.get(pos, 0)
        if prev >= 1:
            revisits += 1
        seen[pos] = prev + 1

    most_cell: tuple[int, int] | None = None
    max_visits = 0
    for pos in log.positions:
        cnt = seen[pos]
        if cnt > max_visits:
            max_visits = cnt
            most_cell = pos

    bumps = 0
    backtracks = 0
    limit = len(log.actions)
    if len(log.positions) - 1 < limit:
        limit = max(0, len(log.positions) - 1)
    idx = 0
    while idx < limit:
        p_cur = log.positions[idx]
        p_nxt = log.positions[idx + 1]
        a_val = int(log.actions[idx])
        if a_val in ACTION_DELTAS and p_nxt == p_cur:
            bumps += 1
        elif idx > 0 and p_nxt == log.positions[idx - 1] and p_nxt != p_cur:
            backtracks += 1
        idx += 1

    steps = int(log.steps) if (log.steps > 0 or len(log.actions) == 0) else len(log.actions)
    if log.termination_reason == "invalid_parse" or len(log.flagged_cells) > 0:
        outcome = "invalid_parse"
    elif log.termination_reason == "unsolvable" or astar_solvable is False:
        outcome = "unsolvable"
    elif log.abstained:
        outcome = "abstained"
    else:
        outcome = log.termination_reason

    if log.step_events:
        collected_key = "key" in log.step_events
        opened_door = "door" in log.step_events
        hit_trap = "trap" in log.step_events
        hit_hazard = "hazard" in log.step_events
    else:
        collected_key = bool(log.collected_key)
        opened_door = bool(log.opened_door)
        hit_trap = bool(log.hit_trap)
        hit_hazard = bool(log.hit_hazard)

    path_ratio: float | None = None
    if outcome == "goal" and astar_steps is not None and astar_steps > 0 and steps > 0:
        path_ratio = float(steps) / float(astar_steps)

    eff_ent_steps = (
        int(ent_steps_used)
        if ent_steps_used is not None
        else (int(log.ent_steps_used) if log.ent_steps_used > 0 else min(10, steps))
    )
    if ent_first10 is None:
        eff_ent_steps = 0

    return {
        "revisit_count": revisits,
        "backtrack_count": backtracks,
        "bump_count": bumps,
        "most_visited_cell": most_cell,
        "max_cell_visits": max_visits,
        "steps": steps,
        "outcome": outcome,
        "collected_key": collected_key,
        "opened_door": opened_door,
        "hit_trap": hit_trap,
        "hit_hazard": hit_hazard,
        "final_pos": log.positions[-1] if log.positions else None,
        "astar_steps": int(astar_steps) if astar_steps is not None else None,
        "path_length_ratio": path_ratio,
        "flagged_cells_count": len(log.flagged_cells),
        "ent_first10": float(ent_first10) if ent_first10 is not None else None,
        "ent_steps_used": eff_ent_steps,
        "ent_first10_threshold": (
            float(ent_first10_threshold) if ent_first10_threshold is not None else None
        ),
    }


def verify_faithfulness_v2(
    log: EpisodeLog,
    explanation: Explanation,
    *,
    astar_solvable: bool | None = None,
    astar_steps: int | None = None,
    ent_first10: float | None = None,
    ent_first10_threshold: float | None = None,
    ent_steps_used: int | None = None,
) -> list[str]:
    """Compare independently re-derived raw facts against `explanation.facts` and sentences."""
    indep = rederive_facts_independently(
        log,
        astar_solvable=astar_solvable,
        astar_steps=astar_steps,
        ent_first10=ent_first10,
        ent_first10_threshold=ent_first10_threshold,
        ent_steps_used=ent_steps_used,
    )
    mismatches: list[str] = []
    for key in CHECKED_RAW_KEYS:
        exp_val = explanation.facts.get(key)
        ind_val = indep[key]
        if exp_val != ind_val:
            mismatches.append(f"fact '{key}': stored={exp_val!r} != rederived={ind_val!r}")

    for i, sent in enumerate(explanation.sentences):
        if not sent.fact_keys:
            mismatches.append(f"sentence_{i}: empty fact_keys")
        for key in sent.fact_keys:
            if key not in explanation.facts:
                mismatches.append(f"sentence_{i}: unknown fact key '{key}'")
        for key, stated in sent.stated_numbers.items():
            if key not in indep:
                # Non-raw metadata (e.g. max_steps, cycle_distinct_cells, near_door_backtracks)
                expected = format_fact_number(key, explanation.facts.get(key))
            else:
                expected = format_fact_number(key, indep[key])
            if stated != expected:
                mismatches.append(
                    f"sentence_{i}: key '{key}' stated={stated} != rederived={expected}"
                )
            if stated not in sent.text:
                mismatches.append(f"sentence_{i}: stated value '{stated}' missing from text")
    return mismatches
