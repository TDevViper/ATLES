"""Module 2: Command understanding (NLU) mapping text commands to ATLAS TaskConfig."""

from atlas.nlu.dataset import NLUSample, build_nlu_splits, inject_char_typos
from atlas.nlu.models import (
    KeywordRuleBaseline,
    SimpleVocab,
    TfidfLogRegBaseline,
    TinyScratchTransformer,
    predict_scratch_transformer_proba,
    train_tiny_scratch_transformer,
)
from atlas.nlu.schema import (
    ID_TO_INTENT,
    INTENT_NAMES,
    INTENT_TO_ID,
    NUM_INTENTS,
    ParsedCommand,
    build_parsed_command,
    intent_to_task_config,
)

__all__ = [
    "ID_TO_INTENT",
    "INTENT_NAMES",
    "INTENT_TO_ID",
    "NUM_INTENTS",
    "KeywordRuleBaseline",
    "NLUSample",
    "ParsedCommand",
    "SimpleVocab",
    "TfidfLogRegBaseline",
    "TinyScratchTransformer",
    "build_nlu_splits",
    "build_parsed_command",
    "inject_char_typos",
    "intent_to_task_config",
    "predict_scratch_transformer_proba",
    "train_tiny_scratch_transformer",
]
