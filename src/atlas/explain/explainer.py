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
        return ExplainedSentence(
            text=(
                f"The policy abstained after {steps_s} steps because early ensemble entropy "
                f"{ent_s} exceeded the threshold {thr_s}."
            ),
            fact_keys=("outcome", "abstained", "steps", "ent_first10", "ent_first10_threshold"),
            stated_numbers={
                "steps": steps_s,
                "ent_first10": ent_s,
                "ent_first10_threshold": thr_s,
            },
        )

    if outcome == "goal":
        fkeys: list[str] = ["outcome", "steps"]
        if facts["map_has_key"] and facts["map_has_door"]:
            fkeys.extend(["collected_key", "opened_door"])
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
            fkeys.append("collected_key")
            clause = "collected the key and " if facts["collected_key"] else ""
            txt = f"The agent {clause}reached the goal in {steps_s} steps."
        else:
            txt = f"The agent reached the goal in {steps_s} steps."
        return ExplainedSentence(
            text=txt, fact_keys=tuple(fkeys), stated_numbers={"steps": steps_s}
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
        fkeys = ["outcome", "steps"]
        stated = {"steps": steps_s}
        if facts["max_steps"] is not None:
            max_s = format_fact_number("max_steps", facts["max_steps"])
            fkeys.append("max_steps")
            stated["max_steps"] = max_s
            base = (
                f"The episode ended at the step limit of {max_s} steps without reaching the goal."
            )
        else:
            base = f"The episode ended at {steps_s} steps without reaching the goal."
        if facts["map_has_key"] and facts["map_has_door"]:
            fkeys.extend(["collected_key", "opened_door"])
            if not facts["collected_key"]:
                base = base[:-1] + ", with the key not collected."
            elif not facts["opened_door"]:
                base = base[:-1] + ", after collecting the key with the door still closed."
            else:
                base = base[:-1] + ", after collecting the key and opening the door."
        elif facts["map_has_key"]:
            fkeys.append("collected_key")
            key_txt = (
                "with the key collected."
                if facts["collected_key"]
                else "with the key not collected."
            )
            base = base[:-1] + f", {key_txt}"
        return ExplainedSentence(text=base, fact_keys=tuple(fkeys), stated_numbers=stated)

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

    rev_s = format_fact_number("revisit_count", revisits)
    bt_s = format_fact_number("backtrack_count", backtracks)
    bmp_s = format_fact_number("bump_count", bumps)

    if facts["map_has_door"] and not facts["opened_door"] and near_door >= 2:
        nd_s = format_fact_number("near_door_backtracks", near_door)
        rev_w = _plural(revisits, "revisit", "revisits")
        return ExplainedSentence(
            text=(
                f"The agent backtracked {nd_s} times next to a closed door and recorded "
                f"{rev_s} cell {rev_w}."
            ),
            fact_keys=("map_has_door", "opened_door", "near_door_backtracks", "revisit_count"),
            stated_numbers={"near_door_backtracks": nd_s, "revisit_count": rev_s},
        )

    if max_visits >= 3 and facts["most_visited_cell"] is not None:
        mv_s = format_fact_number("max_cell_visits", max_visits)
        cell_s = format_fact_number("most_visited_cell", facts["most_visited_cell"])
        bt_w = _plural(backtracks, "time", "times")
        bmp_w = _plural(bumps, "blocked move", "blocked moves")
        return ExplainedSentence(
            text=(
                f"The agent visited cell {cell_s} {mv_s} times and backtracked {bt_s} {bt_w} "
                f"with {bmp_s} {bmp_w}."
            ),
            fact_keys=("max_cell_visits", "most_visited_cell", "backtrack_count", "bump_count"),
            stated_numbers={
                "max_cell_visits": mv_s,
                "most_visited_cell": cell_s,
                "backtrack_count": bt_s,
                "bump_count": bmp_s,
            },
        )

    rev_w = _plural(revisits, "revisit", "revisits")
    bt_w = _plural(backtracks, "backtrack", "backtracks")
    bmp_w = _plural(bumps, "blocked move", "blocked moves")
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

    if revisits > 0 or backtracks > 0 or bumps > 0:
        return ExplainedSentence(
            text=(f"The step log records {rev_s} {rev_w}, {bt_s} {bt_w}, and {bmp_s} {bmp_w}."),
            fact_keys=("revisit_count", "backtrack_count", "bump_count"),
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
    if facts["astar_steps"] is None or facts["path_length_ratio"] is None:
        return None
    astar_s = format_fact_number("astar_steps", facts["astar_steps"])
    ratio_s = format_fact_number("path_length_ratio", facts["path_length_ratio"])
    return ExplainedSentence(
        text=f"The A* plan length is {astar_s} steps, giving a length ratio of {ratio_s}x.",
        fact_keys=("astar_steps", "path_length_ratio"),
        stated_numbers={"astar_steps": astar_s, "path_length_ratio": ratio_s},
    )


def _uncertainty_sentence(facts: dict[str, Any]) -> ExplainedSentence | None:
    if facts["outcome"] in ("invalid_parse", "unsolvable", "abstained"):
        return None
    if facts["ent_first10"] is None:
        return None
    ent_s = format_fact_number("ent_first10", facts["ent_first10"])
    if facts["ent_first10_threshold"] is not None:
        thr_s = format_fact_number("ent_first10_threshold", facts["ent_first10_threshold"])
        relation = (
            "at or below" if facts["ent_first10"] <= facts["ent_first10_threshold"] else "above"
        )
        return ExplainedSentence(
            text=(
                f"Ensemble entropy over the first 10 steps was {ent_s}, which is {relation} "
                f"the threshold {thr_s}."
            ),
            fact_keys=("ent_first10", "ent_first10_threshold"),
            stated_numbers={"ent_first10": ent_s, "ent_first10_threshold": thr_s},
        )
    return ExplainedSentence(
        text=f"Ensemble entropy over the first 10 steps was {ent_s}.",
        fact_keys=("ent_first10",),
        stated_numbers={"ent_first10": ent_s},
    )


def _suggestion_sentence(facts: dict[str, Any]) -> ExplainedSentence:
    cat = facts["failure_category"]
    if cat == "success":
        ratio = facts["path_length_ratio"]
        if ratio is not None and ratio > 1.25:
            ratio_s = format_fact_number("path_length_ratio", ratio)
            return ExplainedSentence(
                text=f"Inspect the detours that raised the path ratio to {ratio_s}x.",
                fact_keys=("failure_category", "path_length_ratio"),
                stated_numbers={"path_length_ratio": ratio_s},
            )
        return ExplainedSentence(
            text="No follow-up action is needed for this episode.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "invalid_parse":
        cnt_s = format_fact_number("flagged_cells_count", facts["flagged_cells_count"])
        return ExplainedSentence(
            text=f"Correct the {cnt_s} flagged cells before running planning or control.",
            fact_keys=("failure_category", "flagged_cells_count"),
            stated_numbers={"flagged_cells_count": cnt_s},
        )
    if cat == "unsolvable":
        return ExplainedSentence(
            text="Check wall, key, and door placement so a valid path exists.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "abstained":
        return ExplainedSentence(
            text="Collect an expert demonstration on this board instead of running the policy.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "trap_hit":
        return ExplainedSentence(
            text="Add demonstrations on similar layouts that route around trap cells.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "hazard_hit":
        return ExplainedSentence(
            text="Add demonstrations showing waiting or routing around moving hazard steps.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "timeout_stuck_near_door":
        return ExplainedSentence(
            text="Check the key-collection and door-unlock sequence in training demonstrations.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "timeout_loop":
        return ExplainedSentence(
            text="Collect a demonstration from the repeated cell to cover this state.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    if cat == "timeout_wall_or_invalid":
        return ExplainedSentence(
            text="Apply the observation-only valid-action mask to block invalid moves.",
            fact_keys=("failure_category",),
            stated_numbers={},
        )
    return ExplainedSentence(
        text="Inspect the full step replay because these counters do not identify one cause.",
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
    task_config: TaskConfig | None = None,
) -> Explanation:
    """Build a deterministic 2-5 sentence explanation grounded strictly in `log` facts."""
    facts = extract_episode_facts(
        log,
        astar_solvable=astar_solvable,
        astar_steps=astar_steps,
        ent_first10=ent_first10,
        ent_first10_threshold=ent_first10_threshold,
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

    # Guarantee 2..5 sentences by keeping outcome + suggestion + up to 3 middle sentences.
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
    task_config: TaskConfig | None = None,
) -> list[str]:
    """Independently re-derive every stated number from the raw log and return mismatches."""
    fresh = extract_episode_facts(
        log,
        astar_solvable=astar_solvable,
        astar_steps=astar_steps,
        ent_first10=ent_first10,
        ent_first10_threshold=ent_first10_threshold,
        task_config=task_config,
    )
    mismatches: list[str] = []
    for i, sent in enumerate(explanation.sentences):
        if not sent.fact_keys:
            mismatches.append(f"sentence_{i}: empty fact_keys")
        for key in sent.fact_keys:
            if key not in fresh:
                mismatches.append(f"sentence_{i}: unknown fact key '{key}'")
        for key, stated in sent.stated_numbers.items():
            if key not in fresh:
                mismatches.append(f"sentence_{i}: stated unknown key '{key}'")
                continue
            expected = format_fact_number(key, fresh[key])
            if stated != expected:
                mismatches.append(
                    f"sentence_{i}: key '{key}' stated={stated} != derived={expected}"
                )
            if stated not in sent.text:
                mismatches.append(f"sentence_{i}: stated value '{stated}' missing from text")
    return mismatches
