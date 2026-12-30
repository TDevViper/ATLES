"""Structured per-field TaskConfig targets and heads for NLU v2 (Block 4)."""

from __future__ import annotations

from dataclasses import dataclass

from atlas.env.types import TaskConfig

FIELD_NAMES: tuple[str, ...] = (
    "in_scope",
    "ordered_goals",
    "avoid_traps",
    "terminate_on_trap",
    "pace",
)

FIELD_VOCABS: dict[str, tuple[str, ...]] = {
    "in_scope": ("false", "true"),
    "ordered_goals": (
        "none",
        "reach_goal",
        "get_key,reach_goal",
        "get_key,open_door,reach_goal",
    ),
    "avoid_traps": ("none", "false", "true"),
    "terminate_on_trap": ("none", "false", "true"),
    "pace": ("none", "normal", "fast"),
}

FIELD_LABEL_TO_ID: dict[str, dict[str, int]] = {
    f: {v: i for i, v in enumerate(vals)} for f, vals in FIELD_VOCABS.items()
}
FIELD_ID_TO_LABEL: dict[str, dict[int, str]] = {
    f: {i: v for i, v in enumerate(vals)} for f, vals in FIELD_VOCABS.items()
}
FIELD_NUM_CLASSES: dict[str, int] = {f: len(vals) for f, vals in FIELD_VOCABS.items()}


def intent_to_fields(intent: str) -> dict[str, str]:
    """Map an intent name to the 5 discrete TaskConfig field values."""
    mapping: dict[str, dict[str, str]] = {
        "out_of_scope": {
            "in_scope": "false",
            "ordered_goals": "none",
            "avoid_traps": "none",
            "terminate_on_trap": "none",
            "pace": "none",
        },
        "reach_goal_safe": {
            "in_scope": "true",
            "ordered_goals": "reach_goal",
            "avoid_traps": "true",
            "terminate_on_trap": "true",
            "pace": "normal",
        },
        "reach_goal_fast": {
            "in_scope": "true",
            "ordered_goals": "reach_goal",
            "avoid_traps": "true",
            "terminate_on_trap": "true",
            "pace": "fast",
        },
        "reach_goal_ignore_traps": {
            "in_scope": "true",
            "ordered_goals": "reach_goal",
            "avoid_traps": "false",
            "terminate_on_trap": "false",
            "pace": "normal",
        },
        "key_then_goal_safe": {
            "in_scope": "true",
            "ordered_goals": "get_key,reach_goal",
            "avoid_traps": "true",
            "terminate_on_trap": "true",
            "pace": "normal",
        },
        "key_door_goal_safe": {
            "in_scope": "true",
            "ordered_goals": "get_key,open_door,reach_goal",
            "avoid_traps": "true",
            "terminate_on_trap": "true",
            "pace": "normal",
        },
        "key_then_goal_fast": {
            "in_scope": "true",
            "ordered_goals": "get_key,reach_goal",
            "avoid_traps": "true",
            "terminate_on_trap": "true",
            "pace": "fast",
        },
    }
    if intent not in mapping:
        raise ValueError(f"Unknown intent: {intent}")
    return dict(mapping[intent])


def fields_to_task_config(fields: dict[str, str], *, max_steps: int = 100) -> TaskConfig | None:
    """Reconstruct immutable TaskConfig from predicted per-field labels (None if out-of-scope)."""
    if fields.get("in_scope") != "true" or fields.get("ordered_goals") == "none":
        return None
    goals = tuple(fields["ordered_goals"].split(","))
    avoid = fields["avoid_traps"] == "true"
    term_trap = fields["terminate_on_trap"] == "true"
    pace = fields["pace"]
    if not avoid:
        step_pen, trap_pen = -0.02, -0.05
    elif pace == "fast":
        step_pen, trap_pen = -0.03, -1.0
    elif "open_door" in goals:
        step_pen, trap_pen = -0.01, -1.0
    else:
        step_pen, trap_pen = -0.005, -1.5

    return TaskConfig(
        ordered_goals=goals,
        avoid_traps=avoid,
        terminate_on_trap=term_trap,
        terminate_on_hazard=True,
        step_penalty=step_pen,
        key_reward=0.30
        if (goals == ("get_key", "reach_goal") and avoid and pace == "normal")
        else 0.25,
        door_reward=0.25,
        trap_penalty=trap_pen,
        hazard_penalty=-1.5 if (avoid and pace == "normal" and "open_door" not in goals) else -1.0,
        max_steps=max_steps,
    )


@dataclass(frozen=True)
class StructuredPrediction:
    """Per-field predicted labels and confidence scores."""

    fields: dict[str, str]
    field_confidences: dict[str, float]
    min_confidence: float
    joint_confidence: float
    task_config: TaskConfig | None
