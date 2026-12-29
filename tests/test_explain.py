"""Unit tests, perturbation checks, wording guards, and golden snapshots for Module 7."""

from __future__ import annotations

import re

from atlas.env.types import Action, TaskConfig
from atlas.explain import (
    FROZEN_ENT_FIRST10_THRESHOLD,
    EpisodeLog,
    ExplainedSentence,
    Explanation,
    explain_episode,
    verify_explanation_faithfulness,
)

FORBIDDEN_WORDS = (
    r"\bI\b",
    r"\bI'm\b",
    r"\bconfused\b",
    r"\bforgot\b",
    r"\bwanted\b",
    r"\bthought\b",
    r"\btried\b",
    r"\bstupid\b",
    r"\bbad policy\b",
)


def _assert_contract(log: EpisodeLog, exp: Explanation, **kwargs: object) -> None:
    assert 2 <= len(exp.sentences) <= 5, f"Expected 2..5 sentences, got {len(exp.sentences)}"
    for s in exp.sentences:
        assert s.fact_keys, f"Sentence missing fact_keys: {s.text}"
        for k in s.fact_keys:
            assert k in exp.facts, f"Fact key '{k}' not in facts"
        assert s.text[0].isupper(), f"Not sentence case: {s.text}"
        assert s.text.endswith("."), f"Missing trailing period: {s.text}"
        for pat in FORBIDDEN_WORDS:
            assert not re.search(pat, s.text, flags=re.IGNORECASE if pat != r"\bI\b" else 0), (
                f"Forbidden wording ({pat}) in: {s.text}"
            )
    mismatches = verify_explanation_faithfulness(log, exp, **kwargs)  # type: ignore[arg-type]
    assert mismatches == [], f"Faithfulness mismatches: {mismatches}"


def test_success_optimal_golden_snapshot() -> None:
    log = EpisodeLog(
        map_id="m_ok",
        difficulty="static_maze",
        termination_reason="goal",
        positions=((0, 0), (0, 1), (0, 2), (1, 2)),
        actions=(Action.RIGHT, Action.RIGHT, Action.DOWN),
        steps=3,
    )
    exp = explain_episode(
        log,
        astar_solvable=True,
        astar_steps=3,
        ent_first10=0.1234,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        task_config=TaskConfig(max_steps=100),
    )
    _assert_contract(
        log,
        exp,
        astar_solvable=True,
        astar_steps=3,
        ent_first10=0.1234,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        task_config=TaskConfig(max_steps=100),
    )
    assert exp.failure_category == "success"
    assert exp.text == (
        "The agent reached the goal in 3 steps. "
        "The step log records 0 revisits, 0 backtracks, and 0 blocked moves. "
        "The A* plan length is 3 steps, giving a length ratio of 1.00x. "
        "Ensemble entropy over the first 10 steps was 0.123, which is at or below "
        "the threshold 0.278. "
        "No follow-up action is needed for this episode."
    )


def test_success_key_door_suboptimal_ratio() -> None:
    log = EpisodeLog(
        map_id="m_kd",
        difficulty="keys_doors",
        termination_reason="goal",
        positions=((0, 0), (0, 1), (0, 2), (0, 1), (1, 1), (2, 1)),
        actions=(Action.RIGHT, Action.RIGHT, Action.LEFT, Action.DOWN, Action.DOWN),
        steps=5,
        map_has_key=True,
        map_has_door=True,
        collected_key=True,
        opened_door=True,
    )
    exp = explain_episode(log, astar_solvable=True, astar_steps=3)
    _assert_contract(log, exp, astar_solvable=True, astar_steps=3)
    assert "collected the key, opened the door, and reached the goal in 5 steps." in exp.text
    assert "1.67x" in exp.text


def test_timeout_loop_golden_snapshot() -> None:
    positions = ((1, 1), (1, 2), (1, 1), (1, 2), (1, 1), (1, 2), (1, 1))
    actions = (
        Action.RIGHT,
        Action.LEFT,
        Action.RIGHT,
        Action.LEFT,
        Action.RIGHT,
        Action.LEFT,
    )
    log = EpisodeLog(
        map_id="m_loop",
        difficulty="static_maze",
        termination_reason="timeout",
        positions=positions,
        actions=actions,
        steps=6,
    )
    exp = explain_episode(
        log,
        astar_solvable=True,
        astar_steps=4,
        task_config=TaskConfig(max_steps=6),
    )
    _assert_contract(
        log, exp, astar_solvable=True, astar_steps=4, task_config=TaskConfig(max_steps=6)
    )
    assert exp.failure_category == "timeout_loop"
    assert exp.cause_known is True
    assert exp.text == (
        "The episode ended at the step limit of 6 steps without reaching the goal. "
        "The agent visited cell (1, 1) 4 times and backtracked 5 times with 0 blocked moves. "
        "The A* plan length is 4 steps, giving a length ratio of 1.50x. "
        "Collect a demonstration from the repeated cell to cover this state."
    )


def test_timeout_stuck_near_door() -> None:
    log = EpisodeLog(
        map_id="m_door",
        difficulty="keys_doors",
        termination_reason="timeout",
        positions=((2, 2), (2, 1), (2, 2), (2, 1), (2, 2)),
        actions=(Action.LEFT, Action.RIGHT, Action.LEFT, Action.RIGHT),
        steps=4,
        map_has_key=True,
        map_has_door=True,
        door_positions=((2, 3),),
        collected_key=True,
        opened_door=False,
    )
    exp = explain_episode(
        log, astar_solvable=True, astar_steps=6, task_config=TaskConfig(max_steps=4)
    )
    _assert_contract(
        log, exp, astar_solvable=True, astar_steps=6, task_config=TaskConfig(max_steps=4)
    )
    assert exp.failure_category == "timeout_stuck_near_door"
    assert "backtracked 3 times next to a closed door" in exp.text
    assert "door still closed" in exp.text


def test_timeout_wall_or_invalid() -> None:
    log = EpisodeLog(
        map_id="m_wall",
        difficulty="static_maze",
        termination_reason="timeout",
        positions=((1, 1), (1, 1), (1, 1), (1, 1)),
        actions=(Action.UP, Action.UP, Action.UP),
        steps=3,
        invalid_action_count=3,
    )
    exp = explain_episode(log, astar_solvable=True, astar_steps=5)
    _assert_contract(log, exp, astar_solvable=True, astar_steps=5)
    assert exp.failure_category == "timeout_wall_or_invalid"
    assert "valid-action mask" in exp.text


def test_timeout_unknown_cause() -> None:
    log = EpisodeLog(
        map_id="m_unk",
        difficulty="static_maze",
        termination_reason="timeout",
        positions=((0, 0), (0, 1), (0, 2), (1, 2), (2, 2)),
        actions=(Action.RIGHT, Action.RIGHT, Action.DOWN, Action.DOWN),
        steps=4,
    )
    exp = explain_episode(
        log, astar_solvable=True, astar_steps=8, task_config=TaskConfig(max_steps=4)
    )
    _assert_contract(
        log, exp, astar_solvable=True, astar_steps=8, task_config=TaskConfig(max_steps=4)
    )
    assert exp.failure_category == "timeout_unknown"
    assert exp.cause_known is False
    assert "cause of the timeout is unknown" in exp.text


def test_trap_hit() -> None:
    log = EpisodeLog(
        map_id="m_trap",
        difficulty="traps",
        termination_reason="trap",
        positions=((0, 0), (0, 1), (1, 1)),
        actions=(Action.RIGHT, Action.DOWN),
        steps=2,
        hit_trap=True,
    )
    exp = explain_episode(log, astar_solvable=True, astar_steps=7)
    _assert_contract(log, exp, astar_solvable=True, astar_steps=7)
    assert exp.failure_category == "trap_hit"
    assert "stepped on a trap at (1, 1) after 2 steps" in exp.text


def test_hazard_hit() -> None:
    log = EpisodeLog(
        map_id="m_haz",
        difficulty="moving_hazards",
        termination_reason="hazard",
        positions=((0, 0), (0, 1), (0, 2)),
        actions=(Action.RIGHT, Action.RIGHT),
        steps=2,
        hit_hazard=True,
    )
    exp = explain_episode(log, astar_solvable=True, astar_steps=10)
    _assert_contract(log, exp, astar_solvable=True, astar_steps=10)
    assert exp.failure_category == "hazard_hit"
    assert "collided with a moving hazard at (0, 2) after 2 steps" in exp.text


def test_abstained_golden_snapshot() -> None:
    log = EpisodeLog(
        map_id="m_abs",
        difficulty="traps",
        termination_reason="abstained",
        positions=((0, 0), (0, 1)),
        actions=(Action.RIGHT,),
        steps=10,
        abstained=True,
    )
    exp = explain_episode(
        log,
        astar_solvable=True,
        astar_steps=20,
        ent_first10=0.6123,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
    )
    _assert_contract(
        log,
        exp,
        astar_solvable=True,
        astar_steps=20,
        ent_first10=0.6123,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
    )
    assert exp.failure_category == "abstained"
    assert exp.text == (
        "The policy abstained after 10 steps because early ensemble entropy 0.612 "
        "exceeded the threshold 0.278. "
        "The A* plan length is 20 steps, giving a length ratio of 0.50x. "
        "Collect an expert demonstration on this board instead of running the policy."
    )


def test_invalid_parse_flagged_cells() -> None:
    log = EpisodeLog(
        map_id="m_bad",
        difficulty="static_maze",
        termination_reason="invalid_parse",
        flagged_cells=((1, 2), (4, 5), (6, 7)),
    )
    exp = explain_episode(log)
    _assert_contract(log, exp)
    assert exp.failure_category == "invalid_parse"
    assert "3 cells were flagged as unknown." in exp.text
    assert "Correct the 3 flagged cells" in exp.text


def test_unsolvable_board() -> None:
    log = EpisodeLog(
        map_id="m_uns",
        difficulty="static_maze",
        termination_reason="unsolvable",
    )
    exp = explain_episode(log, astar_solvable=False, astar_steps=None)
    _assert_contract(log, exp, astar_solvable=False, astar_steps=None)
    assert exp.failure_category == "unsolvable"
    assert "no valid path" in exp.text


def test_perturbation_changes_corresponding_sentence() -> None:
    base_log = EpisodeLog(
        map_id="m_p",
        difficulty="static_maze",
        termination_reason="goal",
        positions=((0, 0), (0, 1), (0, 2)),
        actions=(Action.RIGHT, Action.RIGHT),
        steps=2,
    )
    e0 = explain_episode(
        base_log,
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.10,
        ent_first10_threshold=0.278,
    )
    # Perturb steps
    e_steps = explain_episode(
        EpisodeLog(**{**base_log.__dict__, "steps": 5}),
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.10,
        ent_first10_threshold=0.278,
    )
    assert e_steps.sentences[0].text != e0.sentences[0].text
    assert e_steps.sentences[2].text != e0.sentences[2].text

    # Perturb astar_steps
    e_astar = explain_episode(
        base_log,
        astar_solvable=True,
        astar_steps=4,
        ent_first10=0.10,
        ent_first10_threshold=0.278,
    )
    assert e_astar.sentences[2].text != e0.sentences[2].text

    # Perturb entropy across threshold
    e_ent = explain_episode(
        base_log,
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.45,
        ent_first10_threshold=0.278,
    )
    assert e_ent.sentences[3].text != e0.sentences[3].text

    # Perturb flagged cells
    f1 = explain_episode(
        EpisodeLog(
            map_id="f",
            difficulty="static_maze",
            termination_reason="invalid_parse",
            flagged_cells=((0, 0),),
        )
    )
    f2 = explain_episode(
        EpisodeLog(
            map_id="f",
            difficulty="static_maze",
            termination_reason="invalid_parse",
            flagged_cells=((0, 0), (1, 1)),
        )
    )
    assert f1.sentences[0].text != f2.sentences[0].text


def test_sentence_without_fact_keys_and_tampered_number_fail() -> None:
    log = EpisodeLog(
        map_id="m_t",
        difficulty="static_maze",
        termination_reason="goal",
        positions=((0, 0), (0, 1)),
        actions=(Action.RIGHT,),
        steps=1,
    )
    exp = explain_episode(log, astar_solvable=True, astar_steps=1)

    # Empty fact_keys caught
    bad_empty = Explanation(
        text="Bad sentence.",
        sentences=(ExplainedSentence(text="Bad sentence.", fact_keys=(), stated_numbers={}),),
        outcome=exp.outcome,
        failure_category=exp.failure_category,
        cause_known=exp.cause_known,
        suggestion=exp.suggestion,
        facts=exp.facts,
    )
    errs1 = verify_explanation_faithfulness(log, bad_empty, astar_solvable=True, astar_steps=1)
    assert any("empty fact_keys" in e for e in errs1)

    # Tampered numeric value caught
    bad_num = Explanation(
        text="The agent reached the goal in 99 steps.",
        sentences=(
            ExplainedSentence(
                text="The agent reached the goal in 99 steps.",
                fact_keys=("outcome", "steps"),
                stated_numbers={"steps": "99"},
            ),
        ),
        outcome=exp.outcome,
        failure_category=exp.failure_category,
        cause_known=exp.cause_known,
        suggestion=exp.suggestion,
        facts=exp.facts,
    )
    errs2 = verify_explanation_faithfulness(log, bad_num, astar_solvable=True, astar_steps=1)
    assert any("stated=99 != derived=1" in e for e in errs2)
