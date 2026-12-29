"""Tests for Module 3 local FastAPI demo (endpoints, guards, consent, hash refusal, latency)."""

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


def test_checkpoint_hash_refusal(tmp_path: Path) -> None:
    real_manifest = json.loads(
        (REPO_ROOT / "data" / "generated" / "checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    first_key = sorted(real_manifest["checkpoints"]["bc_n1500"])[0]
    real_manifest["checkpoints"]["bc_n1500"][first_key]["sha256"] = "0" * 64
    bad_path = tmp_path / "bad_manifest.json"
    bad_path.write_text(json.dumps(real_manifest), encoding="utf-8")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_frozen_checkpoints(ckpt_manifest_path=bad_path)

    bad_app = create_app(ckpt_manifest_path=bad_path, collected_dir=tmp_path / "col")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        with TestClient(bad_app):
            pass


def test_api_all_endpoints_guards_and_consent(tmp_path: Path) -> None:
    collected_dir = tmp_path / "collected"
    app = create_app(collected_dir=collected_dir)

    with TestClient(app) as client:
        # 1. HTML pages & health
        assert client.get("/").status_code == 200
        assert client.get("/collect").status_code == 200
        sc_res = client.get("/collect/scenarios")
        assert sc_res.status_code == 200
        assert len(sc_res.json()["scenarios"]) == 20

        health = client.get("/health")
        assert health.status_code == 200
        hj = health.json()
        assert hj["bind_host"] == "127.0.0.1"
        assert hj["rss_gb"] < 4.0
        assert hj["checkpoints_verified"] == 6  # 5 BC members + 1 vision seed0

        # 2. No-val / no-heldout maps check on /sample_maps
        maps = client.get("/sample_maps").json()["maps"]
        assert len(maps) >= 5
        train_list = load_split(REPO_ROOT / "data/generated/splits_v2", "train")
        train_by_id = {m.map_id: m for m in train_list}
        val_ids = {m.map_id for m in load_split(REPO_ROOT / "data/generated/splits_v2", "val")}
        all_hashes = json.loads(
            (REPO_ROOT / "data/generated/layout_hashes_all_splits.json").read_text(encoding="utf-8")
        )["records"]
        # Opaque list holds {split, family_id, layout_hash} across all 5 splits.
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

        # 3. /parse endpoint
        pr = client.post("/parse", json={"text": "get the key, open the door, and reach the goal"})
        assert pr.status_code == 200
        pj = pr.json()
        assert pj["requires_confirmation"] is True
        assert "confidence" in pj
        assert "task_config" in pj

        # 4. /recognize endpoint (blank canvas -> invalid_start_or_goal or flagged, no crash)
        rr = client.post(
            "/recognize", json={"image_base64": _make_blank_png_b64(), "grid_size": 10}
        )
        assert rr.status_code == 200
        rj = rr.json()
        assert len(rj["labels"]) == 10
        assert rj["vision_label"] == "synthetic, same renderer; real-photo test pending"

        # 5. /solve requires explicit task_confirmed=true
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

        # 6. /solve confirmed + latency smoke
        t0 = time.perf_counter()
        r_ok = client.post(
            "/solve",
            json={
                "map_id": m0["map_id"],
                "grid": m0["grid"],
                "start": m0["start"],
                "goal": m0["goal"],
                "hazards": m0["hazards"],
                "task_confirmed": True,
                "allow_abstained_continue": False,
            },
        )
        ms = (time.perf_counter() - t0) * 1000.0
        assert r_ok.status_code == 200, r_ok.text
        sj = r_ok.json()
        assert sj["explanation"]["text"]
        assert ms < 5000.0

        # Verify abstention pauses on a high-entropy train map and continues only with flag
        paused_hit = False
        candidate_maps = list(maps) + [
            {
                "map_id": s.map_id,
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
        for m in candidate_maps:
            rm = client.post(
                "/solve",
                json={
                    "map_id": m["map_id"],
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
                assert "confirm_continue" in rm["options"]
                rc = client.post(
                    "/solve",
                    json={
                        "map_id": m["map_id"],
                        "grid": m["grid"],
                        "start": m["start"],
                        "goal": m["goal"],
                        "hazards": m["hazards"],
                        "task_confirmed": True,
                        "allow_abstained_continue": True,
                    },
                ).json()
                assert rc["abstained"] is False
                break
        assert paused_hit is True, "Expected at least one train map to trigger abstention pause"

        # 7. /explain standalone endpoint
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

        # 8. /collect consent enforcement + JSONL + sketch + delete script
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

        # Delete script removes all collected files cleanly
        stats = delete_collected_data(collected_dir)
        assert stats["files_deleted"] == 3  # 1 jsonl + 1 png + 1 json
        assert not collected_dir.exists()
        assert np.isfinite(ms)
