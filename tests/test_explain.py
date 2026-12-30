"""Unit tests, perturbation checks, Faithfulness v2, wording guards, and golden snapshots."""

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
    verify_faithfulness_v2,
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
    r"\bbacktracked 0 times\b",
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
    assert exp.suggestion.startswith("One option is to ") or (
        exp.suggestion == "No follow-up is suggested for this run."
    ), f"Unexpected suggestion phrasing: {exp.suggestion}"
    mismatches = verify_faithfulness_v2(log, exp, **kwargs)  # type: ignore[arg-type]
    assert mismatches == [], f"Faithfulness mismatches: {mismatches}"


def test_success_optimal_golden_snapshot() -> None:
    log = EpisodeLog(
        map_id="m_ok",
        difficulty="static_maze",
        termination_reason="goal",
        positions=((0, 0), (0, 1), (0, 2), (1, 2)),
        actions=(Action.RIGHT, Action.RIGHT, Action.DOWN),
        steps=3,
        ent_steps_used=3,
    )
    exp = explain_episode(
        log,
        astar_solvable=True,
        astar_steps=3,
        ent_first10=0.1234,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=3,
        task_config=TaskConfig(max_steps=100),
    )
    _assert_contract(
        log,
        exp,
        astar_solvable=True,
        astar_steps=3,
        ent_first10=0.1234,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=3,
    )
    assert exp.failure_category == "success"
    assert exp.text == (
        "The agent reached the goal in 3 steps. "
        "The step log records 0 revisits, 0 immediate reversals, and 0 blocked moves. "
        "The A* plan length is 3 steps, giving a length ratio of 1.00x. "
        "Ensemble entropy over 3 visited states (fewer than 10 steps) was 0.123, "
        "which is at or below the threshold 0.278. "
        "No follow-up is suggested for this run."
    )


def test_success_above_threshold_notes_abstention_flag() -> None:
    log = EpisodeLog(
        map_id="m_ok_hi",
        difficulty="keys_doors",
        termination_reason="goal",
        positions=((0, 0), (0, 1), (0, 2)),
        actions=(Action.RIGHT, Action.RIGHT),
        step_events=("key", "door", "goal"),
        steps=2,
        collected_key=True,
        opened_door=True,
        map_has_key=True,
        map_has_door=True,
        ent_steps_used=2,
    )
    exp = explain_episode(
        log,
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.35,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=2,
    )
    _assert_contract(
        log,
        exp,
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.35,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=2,
    )
    assert "would have flagged this run for abstention although it succeeded" in exp.text


def test_success_key_door_suboptimal_ratio() -> None:
    log = EpisodeLog(
        map_id="m_kd",
        difficulty="keys_doors",
        termination_reason="goal",
        positions=((0, 0), (0, 1), (0, 2), (0, 1), (1, 1), (2, 1)),
        actions=(Action.RIGHT, Action.RIGHT, Action.LEFT, Action.DOWN, Action.DOWN),
        step_events=("key", "door", "goal"),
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


def test_timeout_loop_golden_snapshot_no_ratio() -> None:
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
    _assert_contract(log, exp, astar_solvable=True, astar_steps=4)
    assert exp.failure_category == "timeout_loop"
    assert exp.cause_known is True
    assert exp.facts["path_length_ratio"] is None
    assert "length ratio" not in exp.text
    assert exp.facts["cycle_distinct_cells"] == 2
    assert exp.text == (
        "The episode ended at the step limit of 6 steps without reaching the goal. "
        "The agent visited cell (1, 1) 4 times, cycled through 2 distinct cells, "
        "and recorded 5 immediate reversals and 0 blocked moves. "
        "The run took 6 steps, and the A* plan length is 4 steps. "
        "One option is to collect a demonstration starting from the repeated cell."
    )


def test_timeout_four_step_cycle_distinct_cells() -> None:
    cycle = ((1, 1), (1, 2), (2, 2), (2, 1))
    positions = cycle * 3 + ((1, 1),)
    actions = (Action.RIGHT, Action.DOWN, Action.LEFT, Action.UP) * 3
    log = EpisodeLog(
        map_id="m_cyc4",
        difficulty="static_maze",
        termination_reason="timeout",
        positions=positions,
        actions=actions,
        steps=12,
    )
    exp = explain_episode(log, astar_solvable=True, astar_steps=5)
    _assert_contract(log, exp, astar_solvable=True, astar_steps=5)
    assert exp.facts["cycle_distinct_cells"] == 4
    assert "cycled through 4 distinct cells" in exp.text
    assert "0 immediate reversals" in exp.text


def test_timeout_stuck_near_door() -> None:
    log = EpisodeLog(
        map_id="m_door",
        difficulty="keys_doors",
        termination_reason="timeout",
        positions=((2, 2), (2, 1), (2, 2), (2, 1), (2, 2)),
        actions=(Action.LEFT, Action.RIGHT, Action.LEFT, Action.RIGHT),
        step_events=("key",),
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
    _assert_contract(log, exp, astar_solvable=True, astar_steps=6)
    assert exp.failure_category == "timeout_stuck_near_door"
    assert "3 immediate reversals next to a closed door" in exp.text
    assert "door still closed" in exp.text
    assert "length ratio" not in exp.text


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
    _assert_contract(log, exp, astar_solvable=True, astar_steps=8)
    assert exp.failure_category == "timeout_unknown"
    assert exp.cause_known is False
    assert "cause of the timeout is unknown" in exp.text


def test_trap_and_hazard_no_ratio() -> None:
    trap_log = EpisodeLog(
        map_id="m_trap",
        difficulty="traps",
        termination_reason="trap",
        positions=((0, 0), (0, 1), (1, 1)),
        actions=(Action.RIGHT, Action.DOWN),
        step_events=("trap",),
        steps=2,
        hit_trap=True,
    )
    t_exp = explain_episode(trap_log, astar_solvable=True, astar_steps=7)
    _assert_contract(trap_log, t_exp, astar_solvable=True, astar_steps=7)
    assert t_exp.failure_category == "trap_hit"
    assert "length ratio" not in t_exp.text
    assert "The run took 2 steps, and the A* plan length is 7 steps." in t_exp.text

    haz_log = EpisodeLog(
        map_id="m_haz",
        difficulty="moving_hazards",
        termination_reason="hazard",
        positions=((0, 0), (0, 1), (0, 2)),
        actions=(Action.RIGHT, Action.RIGHT),
        step_events=("hazard",),
        steps=2,
        hit_hazard=True,
        ent_steps_used=2,
    )
    h_exp = explain_episode(
        haz_log,
        astar_solvable=True,
        astar_steps=10,
        ent_first10=0.636,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=2,
    )
    _assert_contract(
        haz_log,
        h_exp,
        astar_solvable=True,
        astar_steps=10,
        ent_first10=0.636,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=2,
    )
    assert h_exp.failure_category == "hazard_hit"
    assert "length ratio" not in h_exp.text
    assert "2 visited states (fewer than 10 steps)" in h_exp.text


def test_abstained_golden_snapshot() -> None:
    log = EpisodeLog(
        map_id="m_abs",
        difficulty="traps",
        termination_reason="abstained",
        positions=((0, 0), (0, 1)),
        actions=(Action.RIGHT,),
        steps=10,
        abstained=True,
        ent_steps_used=10,
    )
    exp = explain_episode(
        log,
        astar_solvable=True,
        astar_steps=20,
        ent_first10=0.6123,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=10,
    )
    _assert_contract(
        log,
        exp,
        astar_solvable=True,
        astar_steps=20,
        ent_first10=0.6123,
        ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
        ent_steps_used=10,
    )
    assert exp.failure_category == "abstained"
    assert exp.text == (
        "The policy abstained after 10 steps because ensemble entropy over the first 10 "
        "visited states was 0.612, above the threshold 0.278. "
        "The run took 10 steps, and the A* plan length is 20 steps. "
        "One option is to collect an expert demonstration on this board instead of running "
        "the policy."
    )


def test_invalid_parse_and_unsolvable() -> None:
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

    uns = EpisodeLog(map_id="m_uns", difficulty="static_maze", termination_reason="unsolvable")
    u_exp = explain_episode(uns, astar_solvable=False, astar_steps=None)
    _assert_contract(uns, u_exp, astar_solvable=False, astar_steps=None)
    assert u_exp.failure_category == "unsolvable"


def test_perturbation_changes_corresponding_sentence() -> None:
    base_log = EpisodeLog(
        map_id="m_p",
        difficulty="static_maze",
        termination_reason="goal",
        positions=((0, 0), (0, 1), (0, 2)),
        actions=(Action.RIGHT, Action.RIGHT),
        steps=2,
        ent_steps_used=2,
    )
    e0 = explain_episode(
        base_log,
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.10,
        ent_first10_threshold=0.278,
        ent_steps_used=2,
    )
    e_steps = explain_episode(
        EpisodeLog(**{**base_log.__dict__, "steps": 5}),
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.10,
        ent_first10_threshold=0.278,
        ent_steps_used=2,
    )
    assert e_steps.sentences[0].text != e0.sentences[0].text
    assert e_steps.sentences[2].text != e0.sentences[2].text

    e_ent = explain_episode(
        base_log,
        astar_solvable=True,
        astar_steps=2,
        ent_first10=0.45,
        ent_first10_threshold=0.278,
        ent_steps_used=2,
    )
    assert e_ent.sentences[3].text != e0.sentences[3].text


def test_shuffled_position_fails_faithfulness_v2() -> None:
    log = EpisodeLog(
        map_id="m_shuf",
        difficulty="static_maze",
        termination_reason="timeout",
        positions=((0, 0), (0, 1), (0, 0), (0, 1), (0, 2)),
        actions=(Action.RIGHT, Action.LEFT, Action.RIGHT, Action.RIGHT),
        steps=4,
    )
    exp = explain_episode(log, astar_solvable=True, astar_steps=5)
    assert verify_faithfulness_v2(log, exp, astar_solvable=True, astar_steps=5) == []

    # Shuffle positions so backtrack_count and bump_count no longer match exp.facts.
    shuffled = EpisodeLog(**{**log.__dict__, "positions": ((0, 0), (0, 0), (0, 2), (0, 1), (0, 1))})
    errs = verify_faithfulness_v2(shuffled, exp, astar_solvable=True, astar_steps=5)
    assert len(errs) > 0
    assert any("backtrack_count" in e or "bump_count" in e for e in errs)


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
    assert any("stated=99 != rederived=1" in e for e in errs2)
