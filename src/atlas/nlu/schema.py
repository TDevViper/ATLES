"""Structured NLU task schema mapping plain-language commands to ATLAS TaskConfig."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from atlas.env.types import TaskConfig

# 7 mutually exclusive top-level task intents (6 valid ATLAS task specs + out_of_scope).
INTENT_NAMES: tuple[str, ...] = (
    "reach_goal_safe",  # reach goal, avoid traps & hazards (default)
    "reach_goal_fast",  # reach goal quickly / fewest steps, avoid traps & hazards
    "reach_goal_ignore_traps",  # shortest/direct path ignoring traps (terminate_on_trap=False)
    "key_then_goal_safe",  # get key, then reach goal, avoid traps & hazards
    "key_door_goal_safe",  # get key, unlock door, reach goal, avoid traps & hazards
    "key_then_goal_fast",  # get key and rush to goal quickly (higher step penalty)
    "out_of_scope",  # non-ATLAS or ambiguous command -> abstain!
)
NUM_INTENTS = len(INTENT_NAMES)
INTENT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(INTENT_NAMES)}
ID_TO_INTENT: dict[int, str] = {i: name for i, name in enumerate(INTENT_NAMES)}


def intent_to_task_config(intent: str, *, max_steps: int = 100) -> TaskConfig | None:
    """Convert a predicted intent name into an immutable TaskConfig (None = abstain)."""
    if intent == "out_of_scope":
        return None
    if intent == "reach_goal_safe":
        return TaskConfig(
            ordered_goals=("reach_goal",),
            avoid_traps=True,
            terminate_on_trap=True,
            terminate_on_hazard=True,
            step_penalty=-0.005,
            trap_penalty=-1.5,
            hazard_penalty=-1.5,
            max_steps=max_steps,
        )
    if intent == "reach_goal_fast":
        return TaskConfig(
            ordered_goals=("reach_goal",),
            avoid_traps=True,
            terminate_on_trap=True,
            terminate_on_hazard=True,
            step_penalty=-0.03,
            trap_penalty=-1.0,
            hazard_penalty=-1.0,
            max_steps=max_steps,
        )
    if intent == "reach_goal_ignore_traps":
        return TaskConfig(
            ordered_goals=("reach_goal",),
            avoid_traps=False,
            terminate_on_trap=False,
            terminate_on_hazard=True,
            step_penalty=-0.02,
            trap_penalty=-0.05,
            hazard_penalty=-1.0,
            max_steps=max_steps,
        )
    if intent == "key_then_goal_safe":
        return TaskConfig(
            ordered_goals=("get_key", "reach_goal"),
            avoid_traps=True,
            terminate_on_trap=True,
            terminate_on_hazard=True,
            step_penalty=-0.005,
            key_reward=0.30,
            trap_penalty=-1.5,
            hazard_penalty=-1.5,
            max_steps=max_steps,
        )
    if intent == "key_door_goal_safe":
        return TaskConfig(
            ordered_goals=("get_key", "open_door", "reach_goal"),
            avoid_traps=True,
            terminate_on_trap=True,
            terminate_on_hazard=True,
            step_penalty=-0.01,
            key_reward=0.25,
            door_reward=0.25,
            trap_penalty=-1.0,
            hazard_penalty=-1.0,
            max_steps=max_steps,
        )
    if intent == "key_then_goal_fast":
        return TaskConfig(
            ordered_goals=("get_key", "reach_goal"),
            avoid_traps=True,
            terminate_on_trap=True,
            terminate_on_hazard=True,
            step_penalty=-0.03,
            key_reward=0.25,
            trap_penalty=-1.0,
            hazard_penalty=-1.0,
            max_steps=max_steps,
        )
    raise ValueError(f"Unknown intent: {intent}")


@dataclass(frozen=True)
class ParsedCommand:
    """Structured NLU output passed to the GridWorld/API layer (never free text)."""

    text: str
    intent: str
    confidence: float
    abstained: bool
    task_config: TaskConfig | None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["task_config"] = self.task_config.to_dict() if self.task_config is not None else None
        return d


def build_parsed_command(
    text: str,
    intent: str,
    confidence: float,
    *,
    confidence_threshold: float = 0.0,
    max_steps: int = 100,
) -> ParsedCommand:
    """Wrap predicted intent and confidence into a validated ParsedCommand."""
    abstain = intent == "out_of_scope" or confidence < confidence_threshold
    cfg = None if abstain else intent_to_task_config(intent, max_steps=max_steps)
    return ParsedCommand(
        text=text,
        intent="out_of_scope" if abstain and intent != "out_of_scope" else intent,
        confidence=float(confidence),
        abstained=abstain,
        task_config=cfg,
    )
