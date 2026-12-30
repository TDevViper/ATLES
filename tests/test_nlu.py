"""Unit tests for Module 2 (NLU) schema, disjoint dataset, models, and typo stress helper."""

from __future__ import annotations

import numpy as np
import pytest

from atlas.env.types import TaskConfig
from atlas.nlu import (
    ID_TO_INTENT,
    INTENT_NAMES,
    INTENT_TO_ID,
    NUM_INTENTS,
    KeywordRuleBaseline,
    TfidfLogRegBaseline,
    build_nlu_splits,
    build_parsed_command,
    inject_char_typos,
    intent_to_task_config,
    predict_scratch_transformer_proba,
    train_tiny_scratch_transformer,
)


def test_nlu_splits_strictly_disjoint() -> None:
    train, val, test_ood = build_nlu_splits(seed=42)
    assert len(train) == NUM_INTENTS * 180
    assert len(val) == NUM_INTENTS * 50
    assert len(test_ood) == NUM_INTENTS * 15

    # Strictly disjoint template IDs across all three splits.
    t_ids = {s.template_id for s in train}
    v_ids = {s.template_id for s in val}
    o_ids = {s.template_id for s in test_ood}
    assert not (t_ids & v_ids)
    assert not (t_ids & o_ids)
    assert not (v_ids & o_ids)

    # Strictly disjoint normalized texts across all three splits.
    def _norm(txt: str) -> str:
        return txt.lower().strip(" .!")

    t_txt = {_norm(s.text) for s in train}
    v_txt = {_norm(s.text) for s in val}
    o_txt = {_norm(s.text) for s in test_ood}
    assert not (t_txt & v_txt)
    assert not (t_txt & o_txt)
    assert not (v_txt & o_txt)

    # Every intent appears in every split, and hard subset is non-empty.
    for split in (train, val, test_ood):
        assert {s.intent for s in split} == set(INTENT_NAMES)
    assert sum(1 for s in test_ood if s.is_hard) >= 15


def test_schema_maps_to_immutable_task_config() -> None:
    assert len(INTENT_NAMES) == NUM_INTENTS
    for idx, name in enumerate(INTENT_NAMES):
        assert INTENT_TO_ID[name] == idx
        assert ID_TO_INTENT[idx] == name
        cfg = intent_to_task_config(name, max_steps=80)
        if name == "out_of_scope":
            assert cfg is None
            parsed = build_parsed_command("play music", name, 0.99)
            assert parsed.abstained is True
            assert parsed.task_config is None
            assert parsed.to_dict()["task_config"] is None
        else:
            assert isinstance(cfg, TaskConfig)
            assert cfg.max_steps == 80
            parsed = build_parsed_command(
                "reach the goal", name, 0.9, confidence_threshold=0.5, max_steps=80
            )
            assert parsed.abstained is False
            assert parsed.task_config == cfg
            assert parsed.to_dict()["task_config"] == cfg.to_dict()

            low_conf = build_parsed_command("reach the goal", name, 0.2, confidence_threshold=0.5)
            assert low_conf.abstained is True
            assert low_conf.intent == "out_of_scope"
            assert low_conf.task_config is None

    with pytest.raises(ValueError, match="Unknown intent"):
        intent_to_task_config("nonexistent_intent")


def test_nlu_models_smoke_shapes_and_probs() -> None:
    train, val, _ = build_nlu_splits(seed=42)
    tr_x = [s.text for s in train]
    tr_y = np.array([s.label for s in train], dtype=np.int64)
    va_x = [s.text for s in val[:21]]
    va_y = np.array([s.label for s in val[:21]], dtype=np.int64)

    # Keyword rule baseline
    rule = KeywordRuleBaseline()
    rp = rule.predict_proba(va_x)
    assert rp.shape == (len(va_x), NUM_INTENTS)
    assert np.allclose(rp.sum(axis=1), 1.0)
    assert rule.predict(va_x).shape == (len(va_x),)

    # TF-IDF word and char baselines
    for analyzer, ngr in (("word", (1, 2)), ("char_wb", (3, 5))):
        clf = TfidfLogRegBaseline(analyzer=analyzer, ngram_range=ngr, seed=0).fit(tr_x, tr_y)
        pp = clf.predict_proba(va_x)
        assert pp.shape == (len(va_x), NUM_INTENTS)
        assert np.allclose(pp.sum(axis=1), 1.0, atol=1e-5)
        assert clf.predict(va_x).shape == (len(va_x),)

    # 2-epoch tiny_scratch_transformer smoke run
    model, vocab, info = train_tiny_scratch_transformer(
        tr_x[:140],
        tr_y[:140],
        va_x,
        va_y,
        seed=0,
        epochs=2,
        batch_size=32,
        device="cpu",
    )
    tp = predict_scratch_transformer_proba(model, vocab, va_x, device="cpu")
    assert tp.shape == (len(va_x), NUM_INTENTS)
    assert np.allclose(tp.sum(axis=1), 1.0, atol=1e-5)
    assert info["n_params"] > 0
    assert info["vocab_size"] == len(vocab.stoi)


def test_inject_char_typos_deterministic_and_identity() -> None:
    sample = "reach the goal quickly"
    assert inject_char_typos(sample, 0, np.random.default_rng(0)) == sample
    assert inject_char_typos("hi", 2, np.random.default_rng(0)) == "hi"

    out_a = inject_char_typos(sample, 2, np.random.default_rng(123))
    out_b = inject_char_typos(sample, 2, np.random.default_rng(123))
    assert out_a == out_b
    assert out_a != sample
