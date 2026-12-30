"""Unit tests for NLU v2 family-disjoint splits, slots, negation set, and TaskConfig heads."""

from __future__ import annotations

from pathlib import Path

from atlas.nlu.dataset_v2 import (
    TEMPLATES_V2,
    build_near_domain_oos_v2,
    build_nlu_v2_splits,
    check_human_eval_readiness,
)
from atlas.nlu.schema import INTENT_NAMES, intent_to_task_config
from atlas.nlu.structured import FIELD_NAMES, fields_to_task_config, intent_to_fields


def test_nlu_v2_template_counts_and_disjoint_families() -> None:
    for intent in INTENT_NAMES:
        assert len(TEMPLATES_V2[intent]["train"]) >= 30
        assert len(TEMPLATES_V2[intent]["val"]) >= 6
        assert len(TEMPLATES_V2[intent]["test"]) >= 6

    train, val, test, neg = build_nlu_v2_splits(seed=42)
    assert len(train) == 7 * 30 * 5
    assert len(val) == 7 * 6 * 5
    assert len(test) == 7 * 6 * 5
    assert len(neg) >= 60

    splits = [train, val, test, neg]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            assert not ({s.family_id for s in splits[i]} & {s.family_id for s in splits[j]})
            assert not ({s.template_id for s in splits[i]} & {s.template_id for s in splits[j]})
            ta = {s.text.lower().strip(" .!") for s in splits[i]}
            tb = {s.text.lower().strip(" .!") for s in splits[j]}
            assert not (ta & tb)


def test_structured_fields_roundtrip_all_intents() -> None:
    seen_tuples = set()
    for intent in INTENT_NAMES:
        fields = intent_to_fields(intent)
        assert set(fields.keys()) == set(FIELD_NAMES)
        key = tuple(fields[f] for f in FIELD_NAMES)
        assert key not in seen_tuples, f"Non-unique field encoding for {intent}"
        seen_tuples.add(key)
        cfg = fields_to_task_config(fields, max_steps=100)
        ref = intent_to_task_config(intent, max_steps=100)
        assert cfg == ref


def test_human_eval_readiness_not_ready(tmp_path: Path) -> None:
    res = check_human_eval_readiness(tmp_path / "missing.jsonl")
    assert res["ready"] is False
    assert "synthetic templates, same author" in str(res["status"])


def test_near_domain_oos_v2_disjoint() -> None:
    train_s, val_s, test_s, neg_s = build_nlu_v2_splits(seed=42)
    nd = build_near_domain_oos_v2()
    assert len(nd) == 20
    assert all(s.intent == "out_of_scope" for s in nd)
    assert all(s.fields["in_scope"] == "false" for s in nd)
    nd_texts = {s.text.lower().strip(" .!") for s in nd}
    assert len(nd_texts) == 20
    for split in (train_s, val_s, test_s, neg_s):
        assert not ({s.family_id for s in nd} & {s.family_id for s in split})
        assert not ({s.template_id for s in nd} & {s.template_id for s in split})
        assert not (nd_texts & {s.text.lower().strip(" .!") for s in split})
