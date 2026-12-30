"""Tests for Module 3 local FastAPI demo (endpoints, guards, consent, hash refusal, overrides)."""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from atlas.api import create_app, verify_frozen_checkpoints
from atlas.env import load_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from delete_collected_data import delete_collected_data  # noqa: E402


def _make_blank_png_b64(size: int = 200) -> str:
    img = Image.new("L", (size, size), color=255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _tamper_manifest_key(tmp_path: Path, key_substr: str) -> Path:
    manifest = json.loads((REPO_ROOT / "reports" / "demo_model_manifest.json").read_text("utf-8"))
    target = next(k for k in manifest["models"] if key_substr in k)
    manifest["models"][target]["sha256"] = "0" * 64
    bad_path = tmp_path / f"bad_{key_substr.replace('/', '_')}.json"
    bad_path.write_text(json.dumps(manifest), encoding="utf-8")
    return bad_path


@pytest.mark.parametrize(
    "key_substr",
    ["bc_v2_n1500_seed0", "vision_r3/cnn_seed0", "demo_tfidf_char_logreg"],
)
def test_checkpoint_hash_refusal(tmp_path: Path, key_substr: str) -> None:
    bad_path = _tamper_manifest_key(tmp_path, key_substr)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_frozen_checkpoints(demo_manifest_path=bad_path)

    bad_app = create_app(demo_manifest_path=bad_path, collected_dir=tmp_path / "col")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        with TestClient(bad_app):
            pass


def test_tampered_joblib_rejected_without_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    import joblib

    from atlas.api.app import load_demo_state

    manifest = json.loads((REPO_ROOT / "reports" / "demo_model_manifest.json").read_text("utf-8"))
    # Copy all 7 artifacts into tmp repo_root, then flip 1 byte in the .joblib file.
    for rel in manifest["models"]:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    nlu_dst = tmp_path / "checkpoints_colab/nlu_v1/demo_tfidf_char_logreg.joblib"
    nlu_dst.write_bytes(nlu_dst.read_bytes() + b"\x00")

    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(manifest), encoding="utf-8")

    called = {"joblib_load": False}

    def _forbidden_load(*_args: object, **_kwargs: object) -> None:
        called["joblib_load"] = True
        raise AssertionError("joblib.load must NOT be called on a tampered .joblib artifact!")

    monkeypatch.setattr(joblib, "load", _forbidden_load)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_demo_state(
            repo_root=tmp_path,
            demo_manifest_path=man_path,
            collected_dir=tmp_path / "col",
        )
    assert called["joblib_load"] is False


def test_no_heldout_maps_served(tmp_path: Path) -> None:
    app = create_app(collected_dir=tmp_path / "collected")
    with TestClient(app) as client:
        maps = client.get("/sample_maps").json()["maps"]
        assert len(maps) >= 5
        train_list = load_split(REPO_ROOT / "data/generated/splits_v2", "train")
        train_by_id = {m.map_id: m for m in train_list}
        val_ids = {m.map_id for m in load_split(REPO_ROOT / "data/generated/splits_v2", "val")}
        all_hashes = json.loads(
            (REPO_ROOT / "data/generated/layout_hashes_all_splits.json").read_text(encoding="utf-8")
        )["records"]
        heldout_fams = {row["family_id"] for row in all_hashes if row["split"] != "train"}
        heldout_hashes = {row["layout_hash"] for row in all_hashes if row["split"] != "train"}
        for m in maps:
            assert m["source_split"] in ("train", "demo_generated")
            assert m["map_id"] not in val_ids
            if m["source_split"] == "train":
                spec = train_by_id[m["map_id"]]
                assert spec.family_id not in heldout_fams
                assert spec.layout_hash() not in heldout_hashes
            assert m["map_id"] not in heldout_fams


def test_collect_requires_consent(tmp_path: Path) -> None:
    collected_dir = tmp_path / "collected"
    app = create_app(collected_dir=collected_dir)
    with TestClient(app) as client:
        bad_cmd = client.post(
            "/collect/command",
            json={
                "writer_id": "w_test123",
                "scenario_id": "sc_01",
                "text": "go safely to goal",
                "consent": False,
            },
        )
        assert bad_cmd.status_code == 400
        assert not (collected_dir / "commands.jsonl").exists()

        ok_cmd = client.post(
            "/collect/command",
            json={
                "writer_id": "w_test123",
                "scenario_id": "sc_01",
                "text": "go safely to goal",
                "consent": True,
            },
        )
        assert ok_cmd.status_code == 200
        line = json.loads((collected_dir / "commands.jsonl").read_text(encoding="utf-8").strip())
        assert line["writer_id"] == "w_test123"
        assert line["consent"] is True

        bad_sk = client.post(
            "/collect/sketch",
            json={
                "writer_id": "w_test123",
                "image_base64": _make_blank_png_b64(100),
                "consent": False,
            },
        )
        assert bad_sk.status_code == 400

        ok_sk = client.post(
            "/collect/sketch",
            json={
                "writer_id": "w_test123",
                "image_base64": _make_blank_png_b64(100),
                "consent": True,
            },
        )
        assert ok_sk.status_code == 200
        assert ok_sk.json()["label"] == "digital, w_test123"

        stats = delete_collected_data(collected_dir)
        assert stats["files_deleted"] == 3
        assert not collected_dir.exists()


def test_endpoints_smoke(tmp_path: Path) -> None:
    collected_dir = tmp_path / "collected"
    app = create_app(collected_dir=collected_dir)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/collect").status_code == 200
        sc_res = client.get("/collect/scenarios")
        assert sc_res.status_code == 200
        assert len(sc_res.json()["scenarios"]) == 20

        hj = client.get("/health").json()
        assert hj["bind_host"] == "127.0.0.1"
        assert hj["rss_gb"] < 4.0
        assert hj["checkpoints_verified"] == 7  # 5 BC + 1 vision + 1 NLU
        assert hj["nlu_label"] == "prototype parser, trained on synthetic commands"
        assert hj["vision_label"] == "trained on synthetic sketches, not real handwriting"

        pr = client.post("/parse", json={"text": "get the key, open the door, and reach the goal"})
        assert pr.status_code == 200
        pj = pr.json()
        assert pj["requires_confirmation"] is True
        assert pj["model_info"] == "prototype parser, trained on synthetic commands"

        rr = client.post(
            "/recognize", json={"image_base64": _make_blank_png_b64(), "grid_size": 10}
        )
        assert rr.status_code == 200
        rj = rr.json()
        assert len(rj["labels"]) == 10
        assert rj["vision_label"] == "trained on synthetic sketches, not real handwriting"

        maps = client.get("/sample_maps").json()["maps"]
        m0 = maps[0]
        r_unconf = client.post(
            "/solve",
            json={
                "map_id": m0["map_id"],
                "grid": m0["grid"],
                "start": m0["start"],
                "goal": m0["goal"],
                "hazards": m0["hazards"],
                "task_confirmed": False,
            },
        )
        assert r_unconf.status_code == 400

        t0 = time.perf_counter()
        r_ok = client.post(
            "/solve",
            json={
                "map_id": m0["map_id"],
                "source_split": m0["source_split"],
                "grid": m0["grid"],
                "start": m0["start"],
                "goal": m0["goal"],
                "hazards": m0["hazards"],
                "task_confirmed": True,
                "allow_abstained_continue": False,
            },
        )
        ms = (time.perf_counter() - t0) * 1000.0
        assert r_ok.status_code == 200
        assert r_ok.json()["explanation"]["text"]
        assert np.isfinite(ms) and ms < 5000.0

        # Abstention pause + override logging to overrides.jsonl
        train_list = load_split(REPO_ROOT / "data/generated/splits_v2", "train")
        candidate_maps = list(maps) + [
            {
                "map_id": s.map_id,
                "source_split": "train",
                "grid": s.grid.tolist(),
                "start": list(s.start),
                "goal": list(s.goal),
                "hazards": [
                    {
                        "r": int(hz.path[hz.start_index][0]),
                        "c": int(hz.path[hz.start_index][1]),
                        "path": [[int(r), int(c)] for r, c in hz.path],
                        "start_index": int(hz.start_index),
                        "direction": int(hz.direction),
                    }
                    for hz in s.hazards
                ],
            }
            for s in train_list[:40]
        ]
        paused_hit = False
        for m in candidate_maps:
            rm = client.post(
                "/solve",
                json={
                    "map_id": m["map_id"],
                    "source_split": m.get("source_split", "train"),
                    "grid": m["grid"],
                    "start": m["start"],
                    "goal": m["goal"],
                    "hazards": m["hazards"],
                    "task_confirmed": True,
                    "allow_abstained_continue": False,
                },
            ).json()
            if rm["abstained"]:
                paused_hit = True
                assert rm["requires_confirmation"] is True
                assert rm["steps"] <= 10
                rc = client.post(
                    "/solve",
                    json={
                        "map_id": m["map_id"],
                        "source_split": m.get("source_split", "train"),
                        "grid": m["grid"],
                        "start": m["start"],
                        "goal": m["goal"],
                        "hazards": m["hazards"],
                        "task_confirmed": True,
                        "allow_abstained_continue": True,
                    },
                ).json()
                assert rc["abstained"] is False
                ov_path = collected_dir / "overrides.jsonl"
                assert ov_path.exists()
                ov_rec = json.loads(ov_path.read_text(encoding="utf-8").strip())
                assert ov_rec["map_source"] == m.get("source_split", "train")
                assert ov_rec["ent_first10"] > ov_rec["threshold"]
                break
        assert paused_hit is True

        er = client.post(
            "/explain",
            json={
                "map_id": "unit",
                "difficulty": "static_maze",
                "termination_reason": "goal",
                "positions": [[0, 0], [0, 1]],
                "actions": [3],
                "steps": 1,
                "astar_solvable": True,
                "astar_steps": 1,
            },
        )
        assert er.status_code == 200
        assert "length ratio of 1.00x" in er.json()["text"]


def test_parse_warnings_and_no_raw_text_without_consent(tmp_path: Path) -> None:
    collected_dir = tmp_path / "collected"
    app = create_app(collected_dir=collected_dir)
    with TestClient(app) as client:
        # Near-domain OOS without consent -> warning shown, raw text NOT written.
        secret_cmd = "pause the agent and show me the map size"
        r1 = client.post("/parse", json={"text": secret_cmd, "consent": False})
        assert r1.status_code == 200
        j1 = r1.json()
        assert j1["confirm_warn_threshold"] == 0.90
        assert j1["low_confidence_warning"] is True
        assert j1["low_confidence_message"] == (
            "Low-confidence parse: please check the task before running"
        )
        assert j1["near_domain_warning"] is True
        assert j1["near_domain_message"] == "This may not be a grid command"
        assert j1["requires_confirmation"] is True

        # Opt-in consent -> raw text stored; /solve records edited=True and refuses unconfirmed.
        r2 = client.post("/parse", json={"text": "get the key and reach the goal", "consent": True})
        assert r2.status_code == 200
        pid = r2.json()["parse_id"]

        m0 = client.get("/sample_maps").json()["maps"][0]
        r_refuse = client.post(
            "/solve",
            json={
                "map_id": m0["map_id"],
                "grid": m0["grid"],
                "start": m0["start"],
                "goal": m0["goal"],
                "hazards": m0["hazards"],
                "task_confirmed": False,
                "parse_id": pid,
                "user_edited_task": True,
            },
        )
        assert r_refuse.status_code == 400

        r_ok = client.post(
            "/solve",
            json={
                "map_id": m0["map_id"],
                "grid": m0["grid"],
                "start": m0["start"],
                "goal": m0["goal"],
                "hazards": m0["hazards"],
                "task_confirmed": True,
                "parse_id": pid,
                "user_edited_task": True,
            },
        )
        assert r_ok.status_code == 200

        log_lines = [
            json.loads(ln)
            for ln in (collected_dir / "parse_logs.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(log_lines) == 3
        assert "text" not in log_lines[0]
        assert secret_cmd not in (collected_dir / "parse_logs.jsonl").read_text(encoding="utf-8")
        assert log_lines[1]["text"] == "get the key and reach the goal"
        assert log_lines[2]["event"] == "confirm_run"
        assert log_lines[2]["parse_id"] == pid
        assert log_lines[2]["edited"] is True
