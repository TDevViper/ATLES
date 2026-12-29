"""Deterministic, template-based, fact-grounded explainer for Module 7 (no LLM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from atlas.env.types import TaskConfig
from atlas.explain.facts import EpisodeLog, extract_episode_facts


def _plural(value: int, singular: str, plural: str) -> str:
    return singular if int(value) == 1 else plural


def format_fact_number(key: str, value: Any) -> str:
    """Single shared rounding and formatting helper for all numeric values in text."""
    if value is None:
        return "n/a"
    if key == "path_length_ratio":
        return f"{float(value):.2f}"
    if key in ("ent_first10", "ent_first10_threshold"):
        return f"{float(value):.3f}"
    if isinstance(value, tuple) and len(value) == 2:
        return f"({int(value[0])}, {int(value[1])})"
    if isinstance(value, float):
        return f"{value:.2f}"
    return f"{int(value)}"


@dataclass(frozen=True)
class ExplainedSentence:
    """One plain-English sentence tied to explicit named fact keys and stated values."""

    text: str
    fact_keys: tuple[str, ...]
    stated_numbers: dict[str, str]


@dataclass(frozen=True)
class Explanation:
    """Structured Module 7 explanation (2-5 plain sentence-case sentences, no LLM)."""

    text: str
    sentences: tuple[ExplainedSentence, ...]
    outcome: str
    failure_category: str
    cause_known: bool
    suggestion: str
    facts: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "outcome": self.outcome,
            "failure_category": self.failure_category,
            "cause_known": self.cause_known,
            "suggestion": self.suggestion,
            "sentences": [
                {
                    "text": s.text,
                    "fact_keys": list(s.fact_keys),
                    "stated_numbers": dict(s.stated_numbers),
                }
                for s in self.sentences
            ],
            "facts": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.facts.items()},
        }


def _outcome_sentence(facts: dict[str, Any]) -> ExplainedSentence:
    outcome = facts["outcome"]
    steps_s = format_fact_number("steps", facts["steps"])

    if outcome == "invalid_parse":
        cnt_s = format_fact_number("flagged_cells_count", facts["flagged_cells_count"])
        noun = "cell was" if facts["flagged_cells_count"] == 1 else "cells were"
        return ExplainedSentence(
            text=f"Board parsing stopped because {cnt_s} {noun} flagged as unknown.",
            fact_keys=("outcome", "flagged_cells_count"),
            stated_numbers={"flagged_cells_count": cnt_s},
        )

    if outcome == "unsolvable":
        return ExplainedSentence(
            text="The A* planner found no valid path to the goal on this board.",
            fact_keys=("outcome", "astar_solvable"),
            stated_numbers={},
        )

    if outcome == "abstained":
        ent_s = format_fact_number("ent_first10", facts["ent_first10"])
        thr_s = format_fact_number("ent_first10_threshold", facts["ent_first10_threshold"])
        ent_n = int(facts["ent_steps_used"])
        ent_n_s = format_fact_number("ent_steps_used", ent_n)
        fkeys: tuple[str, ...] = (
            "outcome",
            "abstained",
            "steps",
            "ent_steps_used",
            "ent_first10",
            "ent_first10_threshold",
        )
        stated = {
            "steps": steps_s,
            "ent_steps_used": ent_n_s,
            "ent_first10": ent_s,
            "ent_first10_threshold": thr_s,
        }
        if ent_n < 10:
            txt = (
                f"The policy abstained after {steps_s} steps because ensemble entropy over "
                f"{ent_n_s} visited states (fewer than 10 steps) was {ent_s}, above the "
                f"threshold {thr_s}."
            )
        else:
            txt = (
                f"The policy abstained after {steps_s} steps because ensemble entropy over "
                f"the first {ent_n_s} visited states was {ent_s}, above the threshold {thr_s}."
            )
        return ExplainedSentence(text=txt, fact_keys=fkeys, stated_numbers=stated)

    if outcome == "goal":
        fkeys_list: list[str] = ["outcome", "steps"]
        if facts["map_has_key"] and facts["map_has_door"]:
            fkeys_list.extend(["collected_key", "opened_door"])
            if facts["collected_key"] and facts["opened_door"]:
                txt = (
                    f"The agent collected the key, opened the door, and reached the goal "
                    f"in {steps_s} steps."
                )
            elif facts["collected_key"]:
                txt = (
                    f"The agent collected the key and reached the goal in {steps_s} steps "
                    "without opening the door."
                )
            else:
                txt = (
                    f"The agent reached the goal in {steps_s} steps without collecting the key "
                    "or opening the door."
                )
        elif facts["map_has_key"]:
            fkeys_list.append("collected_key")
            clause = "collected the key and " if facts["collected_key"] else ""
            txt = f"The agent {clause}reached the goal in {steps_s} steps."
        else:
            txt = f"The agent reached the goal in {steps_s} steps."
        return ExplainedSentence(
            text=txt, fact_keys=tuple(fkeys_list), stated_numbers={"steps": steps_s}
        )

    if outcome == "trap":
        pos_s = format_fact_number("final_pos", facts["final_pos"])
        return ExplainedSentence(
            text=f"The agent stepped on a trap at {pos_s} after {steps_s} steps.",
            fact_keys=("outcome", "steps", "final_pos"),
            stated_numbers={"steps": steps_s, "final_pos": pos_s},
        )

    if outcome == "hazard":
        pos_s = format_fact_number("final_pos", facts["final_pos"])
        return ExplainedSentence(
            text=f"The agent collided with a moving hazard at {pos_s} after {steps_s} steps.",
            fact_keys=("outcome", "steps", "final_pos"),
            stated_numbers={"steps": steps_s, "final_pos": pos_s},
        )

    if outcome == "timeout":
        fkeys_list = ["outcome", "steps"]
        stated = {"steps": steps_s}
        if facts["max_steps"] is not None:
            max_s = format_fact_number("max_steps", facts["max_steps"])
            fkeys_list.append("max_steps")
            stated["max_steps"] = max_s
            base = (
                f"The episode ended at the step limit of {max_s} steps without reaching the goal."
            )
        else:
            base = f"The episode ended at {steps_s} steps without reaching the goal."
        if facts["map_has_key"] and facts["map_has_door"]:
            fkeys_list.extend(["collected_key", "opened_door"])
            if not facts["collected_key"]:
                base = base[:-1] + ", with the key not collected."
            elif not facts["opened_door"]:
                base = base[:-1] + ", after collecting the key with the door still closed."
            else:
                base = base[:-1] + ", after collecting the key and opening the door."
        elif facts["map_has_key"]:
            fkeys_list.append("collected_key")
            key_txt = (
                "with the key collected."
                if facts["collected_key"]
                else "with the key not collected."
            )
            base = base[:-1] + f", {key_txt}"
        return ExplainedSentence(text=base, fact_keys=tuple(fkeys_list), stated_numbers=stated)

    return ExplainedSentence(
        text=f"The episode ended with status {outcome} after {steps_s} steps.",
        fact_keys=("outcome", "steps"),
        stated_numbers={"steps": steps_s},
    )


def _motion_sentence(facts: dict[str, Any]) -> ExplainedSentence | None:
    outcome = facts["outcome"]
    if outcome in ("invalid_parse", "unsolvable"):
        steps_s = format_fact_number("steps", facts["steps"])
        return ExplainedSentence(
            text=f"Policy execution ran {steps_s} steps on this board.",
            fact_keys=("outcome", "steps"),
            stated_numbers={"steps": steps_s},
        )

    revisits = facts["revisit_count"]
    backtracks = facts["backtrack_count"]
    bumps = facts["bump_count"]
    max_visits = facts["max_cell_visits"]
    near_door = facts["near_door_backtracks"]
    cycle_n = facts["cycle_distinct_cells"]

    rev_s = format_fact_number("revisit_count", revisits)
    bt_s = format_fact_number("backtrack_count", backtracks)
    bmp_s = format_fact_number("bump_count", bumps)
    rev_w = _plural(revisits, "revisit", "revisits")
    bt_w = _plural(backtracks, "immediate reversal", "immediate reversals")
    bmp_w = _plural(bumps, "blocked move", "blocked moves")

    if facts["map_has_door"] and not facts["opened_door"] and near_door >= 2:
        nd_s = format_fact_number("near_door_backtracks", near_door)
        return ExplainedSentence(
            text=(
                f"The agent made {nd_s} immediate reversals next to a closed door and "
                f"recorded {rev_s} cell {rev_w}."
            ),
            fact_keys=("map_has_door", "opened_door", "near_door_backtracks", "revisit_count"),
            stated_numbers={"near_door_backtracks": nd_s, "revisit_count": rev_s},
        )

    if outcome == "timeout" and max_visits >= 3 and facts["most_visited_cell"] is not None:
        mv_s = format_fact_number("max_cell_visits", max_visits)
        cell_s = format_fact_number("most_visited_cell", facts["most_visited_cell"])
        cyc_s = format_fact_number("cycle_distinct_cells", cycle_n)
        cyc_w = _plural(cycle_n, "distinct cell", "distinct cells")
        return ExplainedSentence(
            text=(
                f"The agent visited cell {cell_s} {mv_s} times, cycled through {cyc_s} {cyc_w}, "
                f"and recorded {bt_s} {bt_w} and {bmp_s} {bmp_w}."
            ),
            fact_keys=(
                "max_cell_visits",
                "most_visited_cell",
                "cycle_distinct_cells",
                "backtrack_count",
                "bump_count",
            ),
            stated_numbers={
                "max_cell_visits": mv_s,
                "most_visited_cell": cell_s,
                "cycle_distinct_cells": cyc_s,
                "backtrack_count": bt_s,
                "bump_count": bmp_s,
            },
        )

    if max_visits >= 3 and facts["most_visited_cell"] is not None:
        mv_s = format_fact_number("max_cell_visits", max_visits)
        cell_s = format_fact_number("most_visited_cell", facts["most_visited_cell"])
        return ExplainedSentence(
            text=(
                f"The agent visited cell {cell_s} {mv_s} times, with {bt_s} {bt_w} "
                f"and {bmp_s} {bmp_w}."
            ),
            fact_keys=("max_cell_visits", "most_visited_cell", "backtrack_count", "bump_count"),
            stated_numbers={
                "max_cell_visits": mv_s,
                "most_visited_cell": cell_s,
                "backtrack_count": bt_s,
                "bump_count": bmp_s,
            },
        )

    if outcome == "timeout" and not facts["cause_known"]:
        return ExplainedSentence(
            text=(
                f"The log shows {rev_s} {rev_w}, {bt_s} {bt_w}, and {bmp_s} {bmp_w}, "
                "so the cause of the timeout is unknown from these counters."
            ),
            fact_keys=(
                "outcome",
                "cause_known",
                "revisit_count",
                "backtrack_count",
                "bump_count",
            ),
            stated_numbers={
                "revisit_count": rev_s,
                "backtrack_count": bt_s,
                "bump_count": bmp_s,
            },
        )

    if outcome != "abstained":
        return ExplainedSentence(
            text=(f"The step log records {rev_s} {rev_w}, {bt_s} {bt_w}, and {bmp_s} {bmp_w}."),
            fact_keys=("revisit_count", "backtrack_count", "bump_count"),
            stated_numbers={
                "revisit_count": rev_s,
                "backtrack_count": bt_s,
                "bump_count": bmp_s,
            },
        )
    return None


def _astar_sentence(facts: dict[str, Any]) -> ExplainedSentence | None:
    if facts["outcome"] in ("invalid_parse", "unsolvable"):
        return None
    if facts["astar_steps"] is None:
        return None
    astar_s = format_fact_number("astar_steps", facts["astar_steps"])
    if facts["outcome"] == "goal" and facts["path_length_ratio"] is not None:
        ratio_s = format_fact_number("path_length_ratio", facts["path_length_ratio"])
        return ExplainedSentence(
            text=f"The A* plan length is {astar_s} steps, giving a length ratio of {ratio_s}x.",
            fact_keys=("outcome", "astar_steps", "path_length_ratio"),
            stated_numbers={"astar_steps": astar_s, "path_length_ratio": ratio_s},
        )
    # Non-success episodes state steps taken and A* plan length separately (no ratio!).
    steps_s = format_fact_number("steps", facts["steps"])
    return ExplainedSentence(
        text=f"The run took {steps_s} steps, and the A* plan length is {astar_s} steps.",
        fact_keys=("steps", "astar_steps"),
        stated_numbers={"steps": steps_s, "astar_steps": astar_s},
    )


def _uncertainty_sentence(facts: dict[str, Any]) -> ExplainedSentence | None:
    if facts["outcome"] in ("invalid_parse", "unsolvable", "abstained"):
        return None
    if facts["ent_first10"] is None:
        return None
    ent_s = format_fact_number("ent_first10", facts["ent_first10"])
    ent_n = int(facts["ent_steps_used"])
    ent_n_s = format_fact_number("ent_steps_used", ent_n)
    scope = (
        f"{ent_n_s} visited states (fewer than 10 steps)"
        if ent_n < 10
        else f"the first {ent_n_s} visited states"
    )
    if facts["ent_first10_threshold"] is not None:
        thr_s = format_fact_number("ent_first10_threshold", facts["ent_first10_threshold"])
        above = facts["ent_first10"] > facts["ent_first10_threshold"]
        if facts["outcome"] == "goal" and above:
            txt = (
                f"Ensemble entropy over {scope} was {ent_s}, above the threshold {thr_s}; "
                "the uncertainty rule would have flagged this run for abstention although it "
                "succeeded."
            )
            fkeys = ("outcome", "ent_steps_used", "ent_first10", "ent_first10_threshold")
        else:
            relation = "above" if above else "at or below"
            txt = (
                f"Ensemble entropy over {scope} was {ent_s}, which is {relation} "
                f"the threshold {thr_s}."
            )
            fkeys = ("ent_steps_used", "ent_first10", "ent_first10_threshold")
        return ExplainedSentence(
            text=txt,
            fact_keys=fkeys,
            stated_numbers={
                "ent_steps_used": ent_n_s,
                "ent_first10": ent_s,
                "ent_first10_threshold": thr_s,
            },
        )
    return ExplainedSentence(
        text=f"Ensemble entropy over {scope} was {ent_s}.",
        fact_keys=("ent_steps_used", "ent_first10"),
        stated_numbers={"ent_steps_used": ent_n_s, "ent_first10": ent_s},
    )


def _suggestion_sentence(facts: dict[str, Any]) -> ExplainedSentence:
    cat = facts["failure_category"]
    if cat == "success":
        ratio = facts["path_length_ratio"]
        if ratio is not None and ratio > 1.25:
            ratio_s = format_fact_number("path_length_ratio", ratio)
            return ExplainedSentence(
                text=(
                    f"One option is to review the detours that raised the path ratio to {ratio_s}x."
                ),
                fact_keys=("failure_category", "path_length_ratio"),
                stated_numbers={"path_length_ratio": ratio_s},
            )
        return ExplainedSentence(
            text="One option is to leave this configuration unchanged for this episode.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "invalid_parse":
        cnt_s = format_fact_number("flagged_cells_count", facts["flagged_cells_count"])
        return ExplainedSentence(
            text=(
                f"One option is to correct the {cnt_s} flagged cells before running "
                "planning or control."
            ),
            fact_keys=("failure_category", "flagged_cells_count"),
            stated_numbers={"flagged_cells_count": cnt_s},
        )
    if cat == "unsolvable":
        return ExplainedSentence(
            text="One option is to check wall, key, and door placement for a valid path.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "abstained":
        return ExplainedSentence(
            text=(
                "One option is to collect an expert demonstration on this board instead of "
                "running the policy."
            ),
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "trap_hit":
        return ExplainedSentence(
            text=(
                "One option is to add demonstrations on similar layouts that route around "
                "trap cells."
            ),
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "hazard_hit":
        return ExplainedSentence(
            text=(
                "One option is to add demonstrations showing waiting or routing around moving "
                "hazard steps."
            ),
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "timeout_stuck_near_door":
        return ExplainedSentence(
            text=(
                "One option is to check the key-collection and door-unlock sequence in training "
                "demonstrations."
            ),
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "timeout_loop":
        return ExplainedSentence(
            text="One option is to collect a demonstration starting from the repeated cell.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "timeout_wall_or_invalid":
        return ExplainedSentence(
            text=(
                "One option is to apply the observation-only valid-action mask to block "
                "invalid moves."
            ),
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    return ExplainedSentence(
        text=(
            "One option is to inspect the full step replay because these counters do not "
            "isolate one cause."
        ),
        fact_keys=("failure_category", "cause_known"),
        stated_numbers={},
    )


def explain_episode(
    log: EpisodeLog,
    *,
    astar_solvable: bool | None = None,
    astar_steps: int | None = None,
    ent_first10: float | None = None,
    ent_first10_threshold: float | None = None,
    ent_steps_used: int | None = None,
    task_config: TaskConfig | None = None,
) -> Explanation:
    """Build a deterministic 2-5 sentence explanation grounded strictly in `log` facts."""
    facts = extract_episode_facts(
        log,
        astar_solvable=astar_solvable,
        astar_steps=astar_steps,
        ent_first10=ent_first10,
        ent_first10_threshold=ent_first10_threshold,
        ent_steps_used=ent_steps_used,
        task_config=task_config,
    )
    parts: list[ExplainedSentence] = [_outcome_sentence(facts)]
    motion_sent = _motion_sentence(facts)
    if motion_sent is not None:
        parts.append(motion_sent)
    astar_sent = _astar_sentence(facts)
    if astar_sent is not None:
        parts.append(astar_sent)
    unc_sent = _uncertainty_sentence(facts)
    if unc_sent is not None:
        parts.append(unc_sent)
    sugg_sent = _suggestion_sentence(facts)
    parts.append(sugg_sent)

    if len(parts) > 5:
        parts = [*parts[:4], parts[-1]]

    text = " ".join(p.text for p in parts)
    return Explanation(
        text=text,
        sentences=tuple(parts),
        outcome=facts["outcome"],
        failure_category=facts["failure_category"],
        cause_known=bool(facts["cause_known"]),
        suggestion=sugg_sent.text,
        facts=facts,
    )


def verify_explanation_faithfulness(
    log: EpisodeLog,
    explanation: Explanation,
    *,
    astar_solvable: bool | None = None,
    astar_steps: int | None = None,
    ent_first10: float | None = None,
    ent_first10_threshold: float | None = None,
    ent_steps_used: int | None = None,
    task_config: TaskConfig | None = None,
) -> list[str]:
    """Verify sentence fact_keys and stated numbers using the independent v2 checker."""
    from atlas.explain.faithfulness import verify_faithfulness_v2

    return verify_faithfulness_v2(
        log,
        explanation,
        astar_solvable=astar_solvable,
        astar_steps=astar_steps,
        ent_first10=ent_first10,
        ent_first10_threshold=ent_first10_threshold,
        ent_steps_used=ent_steps_used,
    )
