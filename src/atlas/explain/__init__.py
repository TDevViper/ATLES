"""Module 7: Deterministic, fact-grounded episode explanations (no LLM)."""

from atlas.explain.explainer import (
    ExplainedSentence,
    Explanation,
    explain_episode,
    format_fact_number,
    verify_explanation_faithfulness,
)
from atlas.explain.facts import (
    FROZEN_ENT_FIRST10_THRESHOLD,
    EpisodeLog,
    classify_failure,
    count_motion_events,
    extract_episode_facts,
)

__all__ = [
    "FROZEN_ENT_FIRST10_THRESHOLD",
    "EpisodeLog",
    "ExplainedSentence",
    "Explanation",
    "classify_failure",
    "count_motion_events",
    "explain_episode",
    "extract_episode_facts",
    "format_fact_number",
    "verify_explanation_faithfulness",
]
