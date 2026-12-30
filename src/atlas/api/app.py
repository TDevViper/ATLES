"""Module 3: Local FastAPI web demo (127.0.0.1 only) connecting Vision, NLU, Policy, Explainer."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import time
import uuid
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import psutil
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field
from stable_baselines3 import PPO

from atlas.api.scenarios import COLLECT_SCENARIOS
from atlas.env import load_split
from atlas.env.astar import solve_expert
from atlas.env.generator import generate_splits
from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import (
    ACTION_NAMES,
    CellType,
    Difficulty,
    HazardSpec,
    MapSpec,
    TaskConfig,
)
from atlas.explain import FROZEN_ENT_FIRST10_THRESHOLD, EpisodeLog, explain_episode
from atlas.nlu import (
    ID_TO_INTENT,
    TfidfLogRegBaseline,
    build_parsed_command,
)
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.uncertainty import PolicyEnsemble
from atlas.vision import (
    CLASS_NAMES,
    CellSketchCNN,
    SketchClass,
    decode_board_constrained,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DEMO_MANIFEST = REPO_ROOT / "reports" / "demo_model_manifest.json"
DEFAULT_VISION_T1 = 0.32015979  # Frozen t1 from VISION_PROTOCOL.md (cnn_seed0)
DEFAULT_TRAIN_SPLIT_DIR = REPO_ROOT / "data" / "generated" / "splits_v2"
DEFAULT_COLLECTED_DIR = REPO_ROOT / "data" / "collected"
PARSER_LABEL = "prototype parser, trained on synthetic commands"
RECOGNIZER_LABEL = "trained on synthetic sketches, not real handwriting"
FROZEN_WRAPPER = "argmax+mask+no_loop"
MAX_RUNTIME_RSS_GB = 4.0
NLU_ABSTAIN_CONF_THRESHOLD = 0.40
NLU_CONFIRM_WARN_THRESHOLD = 0.90
NEAR_DOMAIN_OOS_RE = re.compile(
    r"\b("
    r"pause|resume|undo|redo|restart|reset|reload|save|load|delete|remove|edit|"
    r"zoom|resize|animation|manual|keyboard|explain|why did|how many|"
    r"map size|grid size|board size|steps remain|remaining steps|timeout|"
    r"show me|what is|10x10|12x12|add another|move the goal"
    r")\b",
    re.IGNORECASE,
)
LOW_CONF_MSG = "Low-confidence parse: please check the task before running"
NEAR_DOMAIN_MSG = "This may not be a grid command"
WRITER_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,40}$")
DIR_DELTAS: dict[str, tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_checkpoints(
    *,
    repo_root: Path = REPO_ROOT,
    demo_manifest_path: Path = DEFAULT_DEMO_MANIFEST,
) -> dict[str, Any]:
    """Verify SHA-256 of every BC, vision, and NLU artifact in demo_model_manifest.json."""
    if not demo_manifest_path.exists():
        raise RuntimeError(f"Missing demo model manifest: {demo_manifest_path}")

    manifest = json.loads(demo_manifest_path.read_text(encoding="utf-8"))
    models_map: dict[str, dict[str, Any]] = manifest.get("models", {})
    if not models_map:
        raise RuntimeError(f"Empty models list in {demo_manifest_path}")

    bc_paths: list[Path] = []
    vis_path: Path | None = None
    nlu_path: Path | None = None
    verified: dict[str, str] = {}

    for rel_path, meta in sorted(models_map.items()):
        full = repo_root / rel_path
        if not full.exists():
            raise RuntimeError(f"Demo model artifact missing: {rel_path}")
        actual = _sha256_file(full)
        if actual != meta["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {rel_path}: got {actual}, expected {meta['sha256']}"
            )
        verified[rel_path] = actual
        role = meta.get("role")
        if role == "policy_bc_ensemble":
            bc_paths.append(full)
        elif role == "vision_recognizer":
            vis_path = full
        elif role == "nlu_parser":
            nlu_path = full

    if len(bc_paths) != 5 or vis_path is None or nlu_path is None:
        raise RuntimeError(
            "demo_model_manifest.json must define 5 policy_bc_ensemble, 1 vision_recognizer, "
            "and 1 nlu_parser artifact."
        )
    return {
        "bc_paths": bc_paths,
        "vision_path": vis_path,
        "nlu_path": nlu_path,
        "verified_sha256": verified,
    }


def _hazard_dir_label(hz: HazardSpec) -> str:
    if len(hz.path) <= 1:
        return "right"
    cur = hz.path[hz.start_index]
    nxt_idx = hz.start_index + hz.direction
    if nxt_idx < 0 or nxt_idx >= len(hz.path):
        nxt_idx = hz.start_index - hz.direction
    nxt = hz.path[nxt_idx]
    dr, dc = nxt[0] - cur[0], nxt[1] - cur[1]
    for label, d in DIR_DELTAS.items():
        if d == (dr, dc):
            return label
    return "right"


def _serialize_map(spec: MapSpec, source_split: str) -> dict[str, Any]:
    hazards = [
        {
            "r": int(hz.path[hz.start_index][0]),
            "c": int(hz.path[hz.start_index][1]),
            "dir": _hazard_dir_label(hz),
            "path": [[int(r), int(c)] for r, c in hz.path],
            "start_index": int(hz.start_index),
            "direction": int(hz.direction),
        }
        for hz in spec.hazards
    ]
    return {
        "map_id": spec.map_id,
        "difficulty": spec.difficulty.value,
        "archetype": spec.archetype,
        "source_split": source_split,
        "height": int(spec.height),
        "width": int(spec.width),
        "grid": [[int(v) for v in row] for row in spec.grid.tolist()],
        "start": [int(spec.start[0]), int(spec.start[1])],
        "goal": [int(spec.goal[0]), int(spec.goal[1])],
        "hazards": hazards,
    }


def _load_sample_maps_train_only(train_split_dir: Path) -> list[dict[str, Any]]:
    """Serve ONLY maps from the TRAIN split or fresh demo-generated seeds."""
    samples: list[dict[str, Any]] = []
    train_path = train_split_dir / "train.json"
    if train_path.exists():
        train_maps = load_split(train_split_dir, "train")
        for diff in (
            Difficulty.STATIC_MAZE,
            Difficulty.TRAPS,
            Difficulty.KEYS_DOORS,
            Difficulty.MOVING_HAZARDS,
        ):
            picked = [m for m in train_maps if m.difficulty == diff][:2]
            for m in picked:
                samples.append(_serialize_map(m, "train"))

    # Add 1 freshly generated demo map from a dedicated demo seed (not from any frozen split).
    demo_split = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE],
        families_per_difficulty={"train": 1},
        variants_per_family=1,
        size=10,
        master_seed=424242,
    )["train"][0]
    demo_dict = _serialize_map(demo_split, "demo_generated")
    demo_dict["map_id"] = "demo_generated_static_001"
    samples.append(demo_dict)
    return samples


def _decode_base64_image(data_b64: str) -> Image.Image:
    payload = data_b64.split(",", 1)[1] if "," in data_b64 else data_b64
    raw = base64.b64decode(payload)
    return Image.open(io.BytesIO(raw)).convert("L")


def _crop_image_to_cells(img: Image.Image, grid_size: int, cell_px: int = 48) -> np.ndarray:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    sq = img.crop((left, top, left + side, top + side)).resize(
        (grid_size * cell_px, grid_size * cell_px), Image.Resampling.BILINEAR
    )
    arr = np.asarray(sq, dtype=np.float32) / 255.0
    cells = np.empty((grid_size * grid_size, 1, cell_px, cell_px), dtype=np.float32)
    idx = 0
    for r in range(grid_size):
        for c in range(grid_size):
            cells[idx, 0] = arr[r * cell_px : (r + 1) * cell_px, c * cell_px : (c + 1) * cell_px]
            idx += 1
    return cells


def _build_hazard_spec(item: dict[str, Any], grid: np.ndarray) -> HazardSpec:
    h, w = grid.shape
    if "path" in item and item["path"]:
        path = tuple((int(p[0]), int(p[1])) for p in item["path"])
        return HazardSpec(
            path=path,
            start_index=int(item.get("start_index", 0)),
            direction=int(item.get("direction", 1)),
        )
    r, c = int(item["r"]), int(item["c"])
    dr, dc = DIR_DELTAS.get(str(item.get("dir", "right")), (0, 1))
    coords: list[tuple[int, int]] = [(r, c)]
    cr, cc = r, c
    for _ in range(4):
        nr, nc = cr + dr, cc + dc
        if 0 <= nr < h and 0 <= nc < w and int(grid[nr, nc]) != int(CellType.WALL):
            coords.append((nr, nc))
            cr, cc = nr, nc
        else:
            break
    return HazardSpec(path=tuple(coords), start_index=0, direction=1)


def _request_to_map_spec(req: SolveRequest) -> MapSpec:
    grid_arr = np.asarray(req.grid, dtype=np.uint8)
    if grid_arr.ndim != 2 or grid_arr.shape[0] < 4 or grid_arr.shape[1] < 4:
        raise HTTPException(status_code=400, detail="Grid must be a 2D array (>= 4x4).")
    h, w = grid_arr.shape
    if len(req.start) != 2 or len(req.goal) != 2:
        raise HTTPException(status_code=400, detail="start and goal must be [row, col] pairs.")
    sr, sc = int(req.start[0]), int(req.start[1])
    gr, gc = int(req.goal[0]), int(req.goal[1])
    if not (0 <= sr < h and 0 <= sc < w and 0 <= gr < h and 0 <= gc < w):
        raise HTTPException(status_code=400, detail="start or goal out of grid bounds.")
    if (sr, sc) == (gr, gc):
        raise HTTPException(status_code=400, detail="start and goal must be distinct cells.")
    if np.any(grid_arr == 8):
        raise HTTPException(
            status_code=400, detail="Grid still contains flagged-unknown cells (8)."
        )

    grid_clean = grid_arr.copy()
    grid_clean[grid_clean == int(CellType.HAZARD)] = int(CellType.EMPTY)
    grid_clean[gr, gc] = int(CellType.GOAL)
    hazards = tuple(_build_hazard_spec(hz, grid_clean) for hz in req.hazards)
    return MapSpec(
        map_id=req.map_id or "demo_custom",
        family_id="demo_custom",
        archetype="custom",
        difficulty=Difficulty.MOVING_HAZARDS if hazards else Difficulty.STATIC_MAZE,
        grid=grid_clean,
        start=(sr, sc),
        goal=(gr, gc),
        hazards=hazards,
        split="demo",
        seed=0,
        astar_steps=None,
    )


@dataclass
class DemoState:
    bc_model: PPO
    ensemble: PolicyEnsemble
    vision_model: CellSketchCNN
    nlu_model: TfidfLogRegBaseline
    sample_maps: list[dict[str, Any]]
    verified_sha256: dict[str, str]
    collected_dir: Path
    vision_threshold_t1: float = DEFAULT_VISION_T1


def load_demo_state(
    *,
    repo_root: Path = REPO_ROOT,
    demo_manifest_path: Path = DEFAULT_DEMO_MANIFEST,
    train_split_dir: Path = DEFAULT_TRAIN_SPLIT_DIR,
    collected_dir: Path = DEFAULT_COLLECTED_DIR,
) -> DemoState:
    """Verify frozen demo manifest and load every model strictly once."""
    ver = verify_frozen_checkpoints(
        repo_root=repo_root,
        demo_manifest_path=demo_manifest_path,
    )
    bc_models = [PPO.load(str(p), device="cpu") for p in ver["bc_paths"]]
    ensemble = PolicyEnsemble(bc_models, name="bc_n1500_ens5")

    vis_model = CellSketchCNN()
    ck = torch.load(str(ver["vision_path"]), map_location="cpu", weights_only=False)
    vis_model.load_state_dict(ck["state_dict"])
    vis_model.eval()

    nlu_model = joblib.load(ver["nlu_path"])

    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    if rss_gb > MAX_RUNTIME_RSS_GB:
        raise RuntimeError(f"Startup RSS {rss_gb:.2f} GB exceeded {MAX_RUNTIME_RSS_GB:.1f} GB")

    return DemoState(
        bc_model=bc_models[0],
        ensemble=ensemble,
        vision_model=vis_model,
        nlu_model=nlu_model,
        sample_maps=_load_sample_maps_train_only(train_split_dir),
        verified_sha256=ver["verified_sha256"],
        collected_dir=collected_dir,
    )


class ParseRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    consent: bool = False


class RecognizeRequest(BaseModel):
    image_base64: str = Field(min_length=10)
    grid_size: int = Field(default=10, ge=4, le=16)


class SolveRequest(BaseModel):
    map_id: str | None = None
    source_split: str = "custom"
    grid: list[list[int]]
    start: list[int]
    goal: list[int]
    hazards: list[dict[str, Any]] = Field(default_factory=list)
    task_config: dict[str, Any] = Field(default_factory=dict)
    task_confirmed: bool = False
    allow_abstained_continue: bool = False
    parse_id: str | None = None
    user_edited_task: bool = False


class ExplainRequest(BaseModel):
    map_id: str = "demo_custom"
    difficulty: str = "static_maze"
    termination_reason: str
    positions: list[list[int]] = Field(default_factory=list)
    actions: list[int] = Field(default_factory=list)
    step_events: list[str] = Field(default_factory=list)
    steps: int = 0
    collected_key: bool = False
    opened_door: bool = False
    hit_trap: bool = False
    hit_hazard: bool = False
    map_has_key: bool = False
    map_has_door: bool = False
    door_positions: list[list[int]] = Field(default_factory=list)
    flagged_cells: list[list[int]] = Field(default_factory=list)
    invalid_action_count: int = 0
    abstained: bool = False
    astar_solvable: bool | None = None
    astar_steps: int | None = None
    ent_first10: float | None = None
    ent_first10_threshold: float | None = FROZEN_ENT_FIRST10_THRESHOLD
    ent_steps_used: int | None = None
    task_config: dict[str, Any] | None = None


class CollectCommandRequest(BaseModel):
    writer_id: str = Field(min_length=3, max_length=40)
    scenario_id: str = Field(min_length=2, max_length=32)
    text: str = Field(min_length=2, max_length=500)
    consent: bool = False


class CollectSketchRequest(BaseModel):
    writer_id: str = Field(min_length=3, max_length=40)
    image_base64: str = Field(min_length=10)
    labels: list[list[int]] = Field(default_factory=list)
    consent: bool = False


def create_app(
    *,
    repo_root: Path = REPO_ROOT,
    demo_manifest_path: Path = DEFAULT_DEMO_MANIFEST,
    train_split_dir: Path = DEFAULT_TRAIN_SPLIT_DIR,
    collected_dir: Path = DEFAULT_COLLECTED_DIR,
) -> FastAPI:
    """Create the local FastAPI app (verify hashes & load frozen models once on startup)."""
    state_holder: dict[str, DemoState] = {}

    def _get_state() -> DemoState:
        if "state" not in state_holder:
            state_holder["state"] = load_demo_state(
                repo_root=repo_root,
                demo_manifest_path=demo_manifest_path,
                train_split_dir=train_split_dir,
                collected_dir=collected_dir,
            )
        return state_holder["state"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _get_state()
        yield

    app = FastAPI(title="ATLAS Local Demo", version="1.0.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/collect", response_class=HTMLResponse)
    def collect_page() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "collect.html").read_text(encoding="utf-8"))

    @app.get("/collect/scenarios")
    def collect_scenarios() -> dict[str, Any]:
        return {"scenarios": list(COLLECT_SCENARIOS)}

    @app.get("/health")
    def health() -> dict[str, Any]:
        st = _get_state()
        rss_gb = psutil.Process().memory_info().rss / (1024**3)
        return {
            "status": "ok",
            "bind_host": "127.0.0.1",
            "rss_gb": round(rss_gb, 4),
            "memory_limit_gb": MAX_RUNTIME_RSS_GB,
            "checkpoints_verified": len(st.verified_sha256),
            "verified_sha256": st.verified_sha256,
            "vision_label": RECOGNIZER_LABEL,
            "nlu_label": PARSER_LABEL,
            "policy_label": f"frozen bc_n1500 seed0 + {FROZEN_WRAPPER}",
            "ent_first10_threshold": FROZEN_ENT_FIRST10_THRESHOLD,
        }

    @app.get("/sample_maps")
    def sample_maps() -> dict[str, Any]:
        st = _get_state()
        return {"maps": st.sample_maps}

    @app.post("/parse")
    def parse_command(req: ParseRequest) -> dict[str, Any]:
        st = _get_state()
        probs = st.nlu_model.predict_proba([req.text])[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        intent = ID_TO_INTENT[idx]
        parsed = build_parsed_command(
            req.text,
            intent,
            conf,
            confidence_threshold=NLU_ABSTAIN_CONF_THRESHOLD,
        )
        low_conf_warn = conf < NLU_CONFIRM_WARN_THRESHOLD
        near_domain_warn = intent == "out_of_scope" or bool(NEAR_DOMAIN_OOS_RE.search(req.text))
        parse_id = uuid.uuid4().hex[:16]

        st.collected_dir.mkdir(parents=True, exist_ok=True)
        log_rec: dict[str, Any] = {
            "event": "parse",
            "parse_id": parse_id,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "confidence": round(conf, 6),
            "predicted_intent_raw": intent,
            "abstained": bool(parsed.abstained),
            "low_confidence_warning": low_conf_warn,
            "near_domain_warning": near_domain_warn,
            "edited": None,
            "consent": bool(req.consent),
        }
        if req.consent:
            log_rec["text"] = req.text
        with (st.collected_dir / "parse_logs.jsonl").open("a", encoding="utf-8") as pf:
            pf.write(json.dumps(log_rec) + "\n")

        return {
            **parsed.to_dict(),
            "parse_id": parse_id,
            "predicted_intent_raw": intent,
            "confidence_threshold": NLU_ABSTAIN_CONF_THRESHOLD,
            "confirm_warn_threshold": NLU_CONFIRM_WARN_THRESHOLD,
            "low_confidence_warning": low_conf_warn,
            "low_confidence_message": LOW_CONF_MSG if low_conf_warn else None,
            "near_domain_warning": near_domain_warn,
            "near_domain_message": NEAR_DOMAIN_MSG if near_domain_warn else None,
            "requires_confirmation": True,
            "model_info": PARSER_LABEL,
        }

    @app.post("/recognize")
    def recognize_sketch(req: RecognizeRequest) -> dict[str, Any]:
        st = _get_state()
        try:
            img = _decode_base64_image(req.image_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

        cells = _crop_image_to_cells(img, req.grid_size, cell_px=48)
        with torch.no_grad():
            logits = st.vision_model(torch.as_tensor(cells, dtype=torch.float32))
            probs = torch.softmax(logits, dim=-1).numpy()
        probs_grid = probs.reshape(req.grid_size, req.grid_size, len(CLASS_NAMES))
        decoded = decode_board_constrained(probs_grid)
        max_known = probs_grid[:, :, :8].max(axis=-1)

        flagged: list[list[int]] = []
        for r in range(req.grid_size):
            for c in range(req.grid_size):
                if (
                    int(decoded[r, c]) == int(SketchClass.UNKNOWN)
                    or float(1.0 - max_known[r, c]) > st.vision_threshold_t1
                ):
                    flagged.append([r, c])
                    decoded[r, c] = int(SketchClass.UNKNOWN)

        starts = np.argwhere(decoded == int(SketchClass.START))
        goals = np.argwhere(decoded == int(SketchClass.GOAL))
        solvable: bool | None = None
        astar_steps: int | None = None
        parse_status = "ok"
        grid_out = np.zeros((req.grid_size, req.grid_size), dtype=np.uint8)
        hz_out: list[dict[str, Any]] = []
        start_pt: list[int] | None = None
        goal_pt: list[int] | None = None

        if flagged:
            parse_status = "contains_unknown"
        elif len(starts) != 1 or len(goals) != 1:
            parse_status = "invalid_start_or_goal"
        else:
            for r in range(req.grid_size):
                for c in range(req.grid_size):
                    cls_id = int(decoded[r, c])
                    if cls_id == int(SketchClass.WALL):
                        grid_out[r, c] = int(CellType.WALL)
                    elif cls_id == int(SketchClass.GOAL):
                        grid_out[r, c] = int(CellType.GOAL)
                        goal_pt = [r, c]
                    elif cls_id == int(SketchClass.KEY):
                        grid_out[r, c] = int(CellType.KEY)
                    elif cls_id == int(SketchClass.DOOR):
                        grid_out[r, c] = int(CellType.DOOR)
                    elif cls_id == int(SketchClass.TRAP):
                        grid_out[r, c] = int(CellType.TRAP)
                    elif cls_id == int(SketchClass.HAZARD):
                        grid_out[r, c] = int(CellType.EMPTY)
                        hz_out.append({"r": r, "c": c, "dir": "right"})
                    elif cls_id == int(SketchClass.START):
                        start_pt = [r, c]

            if start_pt is not None and goal_pt is not None:
                spec = MapSpec(
                    map_id="demo_recognized",
                    family_id="demo_recognized",
                    archetype="recognized",
                    difficulty=Difficulty.MOVING_HAZARDS if hz_out else Difficulty.STATIC_MAZE,
                    grid=grid_out,
                    start=(start_pt[0], start_pt[1]),
                    goal=(goal_pt[0], goal_pt[1]),
                    hazards=tuple(_build_hazard_spec(h, grid_out) for h in hz_out),
                    split="demo",
                    seed=0,
                )
                plan = solve_expert(spec, avoid_traps=True, max_time_steps=100)
                solvable = bool(plan.solvable)
                astar_steps = int(plan.cost) if plan.solvable else None

        exp = explain_episode(
            EpisodeLog(
                map_id="demo_recognized",
                difficulty="static_maze",
                termination_reason=(
                    "invalid_parse" if flagged else ("unsolvable" if solvable is False else "goal")
                ),
                flagged_cells=tuple((p[0], p[1]) for p in flagged),
            ),
            astar_solvable=solvable,
            astar_steps=astar_steps,
        )
        return {
            "grid_size": req.grid_size,
            "labels": [[int(v) for v in row] for row in decoded.tolist()],
            "label_names": [[CLASS_NAMES[int(v)] for v in row] for row in decoded.tolist()],
            "grid": [[int(v) for v in row] for row in grid_out.tolist()],
            "start": start_pt,
            "goal": goal_pt,
            "hazards": hz_out,
            "flagged_cells": flagged,
            "max_known_probs": [[round(float(v), 4) for v in row] for row in max_known.tolist()],
            "threshold_t1": st.vision_threshold_t1,
            "parse_status": parse_status,
            "solvable": solvable,
            "astar_steps": astar_steps,
            "explanation": exp.to_dict() if (flagged or solvable is False) else None,
            "vision_label": RECOGNIZER_LABEL,
        }

    @app.post("/solve")
    def solve_board(req: SolveRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not req.task_confirmed:
            raise HTTPException(
                status_code=400,
                detail="Task must be explicitly confirmed before running /solve.",
            )
        st = _get_state()
        if req.parse_id:
            st.collected_dir.mkdir(parents=True, exist_ok=True)
            edit_rec = {
                "event": "confirm_run",
                "parse_id": req.parse_id,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "edited": bool(req.user_edited_task),
            }
            with (st.collected_dir / "parse_logs.jsonl").open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(edit_rec) + "\n")
        spec = _request_to_map_spec(req)
        task = TaskConfig.from_dict(req.task_config) if req.task_config else TaskConfig()
        plan = solve_expert(spec, avoid_traps=task.avoid_traps, max_time_steps=task.max_steps)
        astar_solv = bool(plan.solvable)
        astar_steps = int(plan.cost) if plan.solvable else None

        if not astar_solv:
            exp = explain_episode(
                EpisodeLog(
                    map_id=spec.map_id,
                    difficulty=spec.difficulty.value,
                    termination_reason="unsolvable",
                ),
                astar_solvable=False,
                astar_steps=None,
                task_config=task,
            )
            return {
                "map_id": spec.map_id,
                "termination_reason": "unsolvable",
                "steps": 0,
                "frames": [],
                "astar_solvable": False,
                "astar_steps": None,
                "ent_first10": None,
                "ent_steps_used": 0,
                "threshold": FROZEN_ENT_FIRST10_THRESHOLD,
                "abstained": False,
                "requires_confirmation": False,
                "options": [],
                "explanation": exp.to_dict(),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        env = GridWorldEnv(maps=[spec], task=task, include_hazard_phase=True)
        obs, info = env.reset(seed=0, options={"map_index": 0})
        agent = WrappedPolicyAgent(st.bc_model, mode=FROZEN_WRAPPER, seed=0)
        agent.reset(env, obs, info, seed=0)

        frames: list[dict[str, Any]] = [
            {
                "step": 0,
                "action": "START",
                "agent": [int(info["agent_pos"][0]), int(info["agent_pos"][1])],
                "hazards": [[int(r), int(c)] for r, c in info["hazard_positions"]],
                "has_key": bool(info["has_key"]),
                "open_doors_mask": int(info["open_doors_mask"]),
            }
        ]
        positions: list[tuple[int, int]] = [tuple(int(x) for x in info["agent_pos"])]
        actions: list[int] = []
        step_events: list[str] = []
        first_obs: list[np.ndarray] = []
        invalid_count = 0
        paused_abstained = False
        ent_first10: float | None = None
        ent_steps_used = 0
        done = False

        while not done:
            if len(first_obs) < 10:
                first_obs.append(obs.copy())
            prev_pos = positions[-1]
            prev_key = bool(info["collected_key"])
            prev_door = bool(info["opened_door"])
            prev_trap = bool(info["hit_trap"])
            prev_haz = bool(info["hit_hazard"])

            act = int(agent.act(obs, env))
            obs, _, terminated, truncated, info = env.step(act)
            cur_pos = tuple(int(x) for x in info["agent_pos"])
            actions.append(act)
            positions.append(cur_pos)

            if bool(info["collected_key"]) and not prev_key:
                step_events.append("key")
            if bool(info["opened_door"]) and not prev_door:
                step_events.append("door")
            if bool(info["hit_trap"]) and not prev_trap:
                step_events.append("trap")
            if bool(info["hit_hazard"]) and not prev_haz:
                step_events.append("hazard")
            if str(info["termination_reason"]) == "goal":
                step_events.append("goal")
            if act in (0, 1, 2, 3) and cur_pos == prev_pos:
                invalid_count += 1

            frames.append(
                {
                    "step": int(info["steps"]),
                    "action": ACTION_NAMES[act],
                    "agent": [int(cur_pos[0]), int(cur_pos[1])],
                    "hazards": [[int(r), int(c)] for r, c in info["hazard_positions"]],
                    "has_key": bool(info["has_key"]),
                    "open_doors_mask": int(info["open_doors_mask"]),
                }
            )
            done = terminated or truncated

            # Online abstention gate right at step 10 (or earlier if episode ended!).
            if (len(first_obs) == 10 or done) and ent_first10 is None:
                est = st.ensemble.estimate_batch(np.stack(first_obs, axis=0))
                ent_first10 = float(np.mean(est["predictive_entropy"]))
                ent_steps_used = len(first_obs)
                if ent_first10 > FROZEN_ENT_FIRST10_THRESHOLD and not done:
                    if not req.allow_abstained_continue:
                        paused_abstained = True
                        break
                    # Log every "Confirm & Continue" override on an abstained run.
                    st.collected_dir.mkdir(parents=True, exist_ok=True)
                    ov_record = {
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                        "map_source": req.source_split,
                        "map_id": spec.map_id,
                        "ent_first10": ent_first10,
                        "ent_steps_used": ent_steps_used,
                        "threshold": FROZEN_ENT_FIRST10_THRESHOLD,
                    }
                    with (st.collected_dir / "overrides.jsonl").open("a", encoding="utf-8") as ovf:
                        ovf.write(json.dumps(ov_record) + "\n")

        term_reason = "abstained" if paused_abstained else str(info["termination_reason"])
        log = EpisodeLog(
            map_id=spec.map_id,
            difficulty=spec.difficulty.value,
            termination_reason=term_reason,
            positions=tuple(positions),
            actions=tuple(actions),
            step_events=tuple(step_events),
            steps=int(info["steps"]),
            collected_key=bool(info["collected_key"]),
            opened_door=bool(info["opened_door"]),
            hit_trap=bool(info["hit_trap"]),
            hit_hazard=bool(info["hit_hazard"]),
            map_has_key=bool(np.any(spec.grid == int(CellType.KEY))),
            map_has_door=bool(np.any(spec.grid == int(CellType.DOOR))),
            door_positions=tuple(
                (int(r), int(c)) for r, c in np.argwhere(spec.grid == int(CellType.DOOR))
            ),
            invalid_action_count=int(invalid_count),
            abstained=paused_abstained,
            ent_steps_used=ent_steps_used,
        )
        exp = explain_episode(
            log,
            astar_solvable=astar_solv,
            astar_steps=astar_steps,
            ent_first10=ent_first10,
            ent_first10_threshold=FROZEN_ENT_FIRST10_THRESHOLD,
            ent_steps_used=ent_steps_used,
            task_config=task,
        )
        return {
            "map_id": spec.map_id,
            "termination_reason": term_reason,
            "steps": int(info["steps"]),
            "frames": frames,
            "astar_solvable": astar_solv,
            "astar_steps": astar_steps,
            "ent_first10": ent_first10,
            "ent_steps_used": ent_steps_used,
            "threshold": FROZEN_ENT_FIRST10_THRESHOLD,
            "abstained": paused_abstained,
            "requires_confirmation": paused_abstained,
            "options": (
                ["confirm_continue", "provide_demonstration", "stop"] if paused_abstained else []
            ),
            "wrapper": FROZEN_WRAPPER,
            "explanation": exp.to_dict(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    @app.post("/explain")
    def explain_endpoint(req: ExplainRequest) -> dict[str, Any]:
        log = EpisodeLog(
            map_id=req.map_id,
            difficulty=req.difficulty,
            termination_reason=req.termination_reason,
            positions=tuple((int(p[0]), int(p[1])) for p in req.positions),
            actions=tuple(int(a) for a in req.actions),
            step_events=tuple(req.step_events),
            steps=int(req.steps),
            collected_key=req.collected_key,
            opened_door=req.opened_door,
            hit_trap=req.hit_trap,
            hit_hazard=req.hit_hazard,
            map_has_key=req.map_has_key,
            map_has_door=req.map_has_door,
            door_positions=tuple((int(p[0]), int(p[1])) for p in req.door_positions),
            flagged_cells=tuple((int(p[0]), int(p[1])) for p in req.flagged_cells),
            invalid_action_count=int(req.invalid_action_count),
            abstained=req.abstained,
            ent_steps_used=int(req.ent_steps_used or 0),
        )
        task = TaskConfig.from_dict(req.task_config) if req.task_config else None
        exp = explain_episode(
            log,
            astar_solvable=req.astar_solvable,
            astar_steps=req.astar_steps,
            ent_first10=req.ent_first10,
            ent_first10_threshold=req.ent_first10_threshold,
            ent_steps_used=req.ent_steps_used,
            task_config=task,
        )
        return exp.to_dict()

    @app.post("/collect/command")
    def collect_command(req: CollectCommandRequest) -> dict[str, Any]:
        if not req.consent:
            raise HTTPException(
                status_code=400, detail="Consent checkbox ('I agree') must be checked."
            )
        if not WRITER_ID_RE.match(req.writer_id):
            raise HTTPException(
                status_code=400,
                detail="writer_id must be an anonymous 3-40 char alphanumeric/dash/underscore id.",
            )
        valid_ids = {s["id"] for s in COLLECT_SCENARIOS}
        if req.scenario_id not in valid_ids:
            raise HTTPException(status_code=400, detail=f"Unknown scenario_id: {req.scenario_id}")
        st = _get_state()
        st.collected_dir.mkdir(parents=True, exist_ok=True)
        out_file = st.collected_dir / "commands.jsonl"
        record = {
            "writer_id": req.writer_id,
            "scenario_id": req.scenario_id,
            "text": req.text.strip(),
            "consent": True,
            "source": "human_local_collect",
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }
        with out_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return {"saved": True, "path": "commands.jsonl", "writer_id": req.writer_id}

    @app.post("/collect/sketch")
    def collect_sketch(req: CollectSketchRequest) -> dict[str, Any]:
        if not req.consent:
            raise HTTPException(
                status_code=400, detail="Consent checkbox ('I agree') must be checked."
            )
        if not WRITER_ID_RE.match(req.writer_id):
            raise HTTPException(
                status_code=400,
                detail="writer_id must be an anonymous 3-40 char alphanumeric/dash/underscore id.",
            )
        try:
            img = _decode_base64_image(req.image_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid sketch image: {exc}") from exc
        st = _get_state()
        sk_dir = st.collected_dir / "sketches"
        sk_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        stem = f"digital_{req.writer_id}_{ts}"
        img.save(sk_dir / f"{stem}.png")
        meta = {
            "label": f"digital, {req.writer_id}",
            "writer_id": req.writer_id,
            "consent": True,
            "labels": req.labels,
            "image_file": f"{stem}.png",
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }
        (sk_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return {"saved": True, "label": meta["label"], "file": f"{stem}.png"}

    return app


def main(args: Sequence[str] | None = None) -> None:
    import uvicorn

    del args
    # Strictly bind to 127.0.0.1 only (no public deployment).
    uvicorn.run(
        "atlas.api.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
