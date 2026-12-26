"""Tests for Module 1 sketch-to-world renderer, CNN, real-drawing person split, and A* check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from atlas.env import Difficulty, generate_splits
from atlas.vision import (
    NUM_CLASSES,
    REJECTION_SUBTYPES,
    CellSketchCNN,
    ClassicalPixelBaseline,
    OnTheFlySketchCellDataset,
    SketchClass,
    evaluate_board_predictions,
    inject_unknown_cells,
    load_real_drawings,
    load_real_drawings_for_finetuning,
    map_spec_to_label_grid,
    real_drawing_to_cells,
    rectify_and_crop_cells,
    render_single_cell,
    render_sketch_board,
)


def test_synthetic_render_10x10_12x12_and_cnn_shapes() -> None:
    model = CellSketchCNN(num_classes=NUM_CLASSES)
    model.eval()
    rng = np.random.default_rng(7)

    for size in (10, 12):
        maps = generate_splits(
            difficulties=[Difficulty.STATIC_MAZE, Difficulty.KEYS_DOORS, Difficulty.MOVING_HAZARDS],
            families_per_difficulty={"s": 1},
            variants_per_family=1,
            size=size,
            master_seed=50 + size,
        )["s"]
        spec = maps[0]
        lg = map_spec_to_label_grid(spec)
        assert lg.shape == (size, size)
        lg_unk = inject_unknown_cells(lg, rng, prob=0.1)
        img, corners = render_sketch_board(
            lg_unk, cell_px=48, rng=rng, apply_perspective=True, apply_aug=True
        )
        cells = rectify_and_crop_cells(img, corners, size, size, cell_px=48)
        assert cells.shape == (size * size, 1, 48, 48)
        assert cells.min() >= -1.0 and cells.max() <= 1.0
        with torch.no_grad():
            logits = model(torch.as_tensor(cells))
        assert logits.shape == (size * size, NUM_CLASSES)

    # Guard against BatchNorm running-stat drift on unbalanced boards
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())


def test_all_rejection_subtypes_and_streaming_dataset() -> None:
    from atlas.vision import (
        DEFAULT_FALLBACK_FONT,
        GlyphMaskCache,
        apply_stress_degradation,
    )
    from atlas.vision.synthetic import _draw_unknown_mask

    rng = np.random.default_rng(11)
    for subtype in REJECTION_SUBTYPES:
        mask = _draw_unknown_mask(
            48, rng, DEFAULT_FALLBACK_FONT, "pen", None, "train", only_subtype=subtype
        )
        assert mask.shape == (48, 48)

    maps = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE, Difficulty.KEYS_DOORS, Difficulty.TRAPS],
        families_per_difficulty={"t": 2},
        variants_per_family=1,
        size=10,
        master_seed=99,
    )["t"]
    cache = GlyphMaskCache(["font_a"], ["font_b"], cell_px=48, enabled=True)
    # Disjointness enforced
    with pytest.raises(ValueError, match="disjoint"):
        GlyphMaskCache(["font_a", "font_x"], ["font_b", "font_x"])
    # Unauthorized split font access blocked
    with pytest.raises(ValueError, match="not authorized"):
        cache.get("font_b", "char_S", "pen", split="train")
    with pytest.raises(ValueError, match="not authorized"):
        cache.get("font_a", "char_S", "pen", split="val")

    ds1 = OnTheFlySketchCellDataset(
        maps, samples_per_epoch=16, cell_px=48, seed=7, fonts=["font_a"], cache=cache, split="train"
    )
    ds2 = OnTheFlySketchCellDataset(
        maps, samples_per_epoch=16, cell_px=48, seed=7, fonts=["font_a"], cache=cache, split="train"
    )
    # Determinism: same seed -> identical batch
    for i in range(4):
        x1, y1 = ds1[i]
        x2, y2 = ds2[i]
        assert y1 == y2
        np.testing.assert_array_equal(x1, x2)

    # Cached vs uncached statistical match (identical with same seed!)
    cache_off = GlyphMaskCache(["font_a"], ["font_b"], cell_px=48, enabled=False)
    ds_off = OnTheFlySketchCellDataset(
        maps,
        samples_per_epoch=8,
        cell_px=48,
        seed=7,
        fonts=["font_a"],
        cache=cache_off,
        split="train",
    )
    b_on = np.stack([ds1[i][0] for i in range(8)])
    b_off = np.stack([ds_off[i][0] for i in range(8)])
    assert abs(float(b_on.mean()) - float(b_off.mean())) < 1e-6
    assert abs(float(b_on.std()) - float(b_off.std())) < 1e-6

    # Stress tests all 6 kinds (including misalignment)
    for kind, lvl in [
        ("blur", 1.0),
        ("rotation", 10.0),
        ("lighting_gradient", 0.3),
        ("contrast_drop", 0.5),
        ("stray_marks", 2.0),
        ("misalignment", 4.0),
    ]:
        out = apply_stress_degradation(b_on[:2], kind, lvl, rng)
        assert out.shape == (2, 1, 48, 48)
    id_out = apply_stress_degradation(b_on[:2], "misalignment", 0.0, rng)
    np.testing.assert_array_equal(id_out, b_on[:2])

    # Crop jitter enabled deterministically
    j1 = render_single_cell(
        int(SketchClass.KEY), cell_px=48, rng=np.random.default_rng(42), crop_jitter=True
    )
    j2 = render_single_cell(
        int(SketchClass.KEY), cell_px=48, rng=np.random.default_rng(42), crop_jitter=True
    )
    np.testing.assert_array_equal(j1, j2)
    assert j1.shape == (1, 48, 48)

    cell = render_single_cell(int(SketchClass.UNKNOWN), cell_px=48, rng=rng, apply_aug=True)
    assert cell.shape == (1, 48, 48)


def test_real_sheet_templates_never_loaded_by_training_or_eval() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    offenders: list[str] = []
    targets = ("real_drawings_templates", "assigned_40_targets")
    for folder in (repo_root / "src", repo_root / "experiments"):
        for path in folder.rglob("*.py"):
            if path.name == "build_real_drawing_sheets.py":
                continue
            txt = path.read_text(encoding="utf-8")
            if any(t in txt for t in targets):
                offenders.append(str(path.relative_to(repo_root)))
    assert not offenders, f"Real-sheet maps referenced in training/eval code: {offenders}"


def test_real_drawing_loader_empty_and_person_split(tmp_path: Path) -> None:
    # Empty directory handled cleanly
    assert load_real_drawings_for_finetuning(tmp_path) == []
    assert load_real_drawings(tmp_path, split="test") == []

    # Build two synthetic real-drawing images for two distinct drawers
    for name in ("alice_01.png", "bob_01.png"):
        Image.new("L", (200, 200), color=235).save(tmp_path / name)
    labels = [[0] * 10 for _ in range(10)]
    labels[0][0] = int(SketchClass.START)
    labels[9][9] = int(SketchClass.GOAL)

    good_manifest = {
        "drawings": [
            {
                "image_path": "alice_01.png",
                "drawer_id": "alice",
                "split": "finetune",
                "grid_height": 10,
                "grid_width": 10,
                "labels": labels,
                "corners_px": [[10, 10], [190, 10], [190, 190], [10, 190]],
            },
            {
                "image_path": "bob_01.png",
                "drawer_id": "bob",
                "split": "test",
                "grid_height": 10,
                "grid_width": 10,
                "labels": labels,
            },
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(good_manifest), encoding="utf-8")

    ft = load_real_drawings_for_finetuning(tmp_path)
    te = load_real_drawings(tmp_path, split="test")
    assert [s.drawer_id for s in ft] == ["alice"]
    assert [s.drawer_id for s in te] == ["bob"]

    cells, flat_lbl = real_drawing_to_cells(ft[0], cell_px=48)
    assert cells.shape == (100, 1, 48, 48)
    assert flat_lbl.shape == (100,)

    # Leakage: same drawer_id in BOTH finetune and test MUST raise ValueError
    leaky_manifest = json.loads(json.dumps(good_manifest))
    leaky_manifest["drawings"][1]["drawer_id"] = "alice"
    (tmp_path / "manifest.json").write_text(json.dumps(leaky_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Person-split leakage"):
        load_real_drawings_for_finetuning(tmp_path)
    with pytest.raises(ValueError, match="Person-split leakage"):
        load_real_drawings(tmp_path, split="test")

    # Missing drawer_id MUST raise ValueError
    bad_manifest = json.loads(json.dumps(good_manifest))
    bad_manifest["drawings"][0]["drawer_id"] = ""
    (tmp_path / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="drawer_id"):
        load_real_drawings_for_finetuning(tmp_path)


def test_metrics_classical_baseline_and_astar_solvability() -> None:
    maps = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE],
        families_per_difficulty={"m": 2},
        variants_per_family=1,
        size=10,
        master_seed=123,
    )["m"]
    lg0 = map_spec_to_label_grid(maps[0])
    # Perfect prediction -> exact match 1.0, solvability_changed 0.0
    probs_perfect = np.eye(NUM_CLASSES, dtype=np.float32)[lg0]
    res_ok = evaluate_board_predictions([lg0], [probs_perfect], [maps[0]], run_astar_check=True)
    assert res_ok["whole_map_exact_match"]["mean"] == 1.0
    assert res_ok["astar_solvability_check"]["solvability_changed_rate"]["mean"] == 0.0

    # Corrupt start cell into UNKNOWN -> invalid parse -> solvability changed 1.0
    bad_grid = lg0.copy()
    bad_grid[maps[0].start[0], maps[0].start[1]] = SketchClass.UNKNOWN
    sub_grid = np.full(lg0.shape, -1, dtype=np.int64)
    sub_grid[maps[0].start[0], maps[0].start[1]] = 0  # smudge
    probs_bad = np.eye(NUM_CLASSES, dtype=np.float32)[bad_grid]
    res_bad = evaluate_board_predictions(
        [bad_grid], [probs_bad], [maps[0]], unknown_subtype_grids=[sub_grid], run_astar_check=True
    )
    assert res_bad["astar_solvability_check"]["invalid_parse_rate"] == 1.0
    assert res_bad["astar_solvability_check"]["solvability_changed_rate"]["mean"] == 1.0
    assert res_bad["rejection_per_subtype"]["smudge"]["recall"] == 1.0
    assert res_bad["rejection_per_subtype"]["smudge"]["precision_vs_known"] == 1.0
    assert "macro_f1_known8" in res_bad
    assert "non_empty_cell_acc" in res_bad
    assert res_bad["class_support"]["unknown"] == 1

    # Constrained decoding: duplicate starts/goals resolved, UNKNOWN stays flagged
    from atlas.vision import (
        calibrate_rejection_thresholds,
        decode_board_constrained,
        evaluate_decoding_comparison,
        evaluate_threshold_rejection_per_subtype,
    )

    pg = np.zeros((4, 4, NUM_CLASSES), dtype=np.float32)
    pg[:, :, SketchClass.EMPTY] = 0.8
    pg[0, 0, :] = 0.0
    pg[0, 0, SketchClass.START] = 0.9
    pg[0, 1, :] = 0.0
    pg[0, 1, SketchClass.START] = 0.7  # duplicate start
    pg[0, 1, SketchClass.EMPTY] = 0.25
    pg[3, 3, :] = 0.0
    pg[3, 3, SketchClass.GOAL] = 0.95
    pg[2, 2, :] = 0.0
    pg[2, 2, SketchClass.UNKNOWN] = 0.99  # flagged unknown must stay UNKNOWN
    dec = decode_board_constrained(pg)
    assert int((dec == SketchClass.START).sum()) == 1
    assert int((dec == SketchClass.GOAL).sum()) == 1
    assert dec[0, 0] == SketchClass.START
    assert dec[3, 3] == SketchClass.GOAL
    assert dec[0, 1] == SketchClass.EMPTY
    assert dec[2, 2] == SketchClass.UNKNOWN

    # Calibration enforces FPR <= target
    cal_scores = np.linspace(0.0, 0.5, 1000)
    th = calibrate_rejection_thresholds(cal_scores, fpr_targets=(0.01, 0.05))
    assert float((cal_scores > th["fpr_1pct"]["threshold"]).mean()) <= 0.01
    assert float((cal_scores > th["fpr_5pct"]["threshold"]).mean()) <= 0.05

    # Threshold rejection per subtype smoke
    lg_t = np.zeros((4, 4), dtype=np.int64)
    lg_t[0, 0] = SketchClass.START
    lg_t[3, 3] = SketchClass.GOAL
    lg_t[2, 2] = SketchClass.UNKNOWN
    sg_t = np.full((4, 4), -1, dtype=np.int64)
    sg_t[2, 2] = 0
    tr = evaluate_threshold_rejection_per_subtype([lg_t], [pg], [sg_t], th)
    assert tr["per_subtype"]["smudge"]["argmax_unknown"]["recall"] == 1.0
    dc = evaluate_decoding_comparison(
        [lg0], [probs_perfect], [maps[0]], max_steps=100, n_bootstrap=50
    )
    assert dc["constrained"]["whole_map_exact_match"]["mean"] == 1.0

    # Stray mark aug deterministic and keeps valid shape
    sm1 = render_single_cell(
        int(SketchClass.EMPTY), cell_px=48, rng=np.random.default_rng(7), stray_mark_aug=True
    )
    sm2 = render_single_cell(
        int(SketchClass.EMPTY), cell_px=48, rng=np.random.default_rng(7), stray_mark_aug=True
    )
    np.testing.assert_array_equal(sm1, sm2)
    assert sm1.shape == (1, 48, 48)

    # Round 3: 5 arrow styles x 4 directions hazard variants render non-empty masks
    from atlas.vision import (
        ARROW_STYLES,
        HAZARD_DIRS,
        TEST_DRAWER_IDS,
        apply_stress_degradation,
        detect_corner_markers_and_rectify,
        guard_no_test_drawers_in_training,
        render_synthetic_a4_sheet_photo,
    )
    from atlas.vision.synthetic import _render_base_symbol_mask

    for d in HAZARD_DIRS:
        for st in ARROW_STYLES:
            mask = _render_base_symbol_mask(f"hazard_{d}_{st}", "BUILTIN_VECTOR", 48, "pen")
            assert mask.shape == (48, 48) and mask.max() > 0.5

    # OOD stray marks stress test works at all 4 levels
    for lvl in (1.0, 2.0, 4.0, 6.0):
        ood = apply_stress_degradation(
            np.stack([sm1]), "stray_marks_ood", lvl, np.random.default_rng(9)
        )
        assert ood.shape == (1, 1, 48, 48)
        assert ood.min() >= -1.0 and ood.max() <= 1.0

    # Silent-error tracking present in decoding comparison
    assert "silent_wrong_board_rate" in dc["constrained"]
    assert "silent_wrong_astar" in dc["constrained"]
    assert "mean_flagged_cells_per_board" in tr["overall"]["thresh_1pct"]
    assert "frac_boards_with_any_flag" in tr["overall"]["thresh_1pct"]

    # Hard guard refuses test drawers (d05..d10) even if mislabeled split='finetune'
    from atlas.vision.real_loader import RealDrawingSample

    fake_bad = RealDrawingSample(
        image_path=Path("d05_static_maze_normal.jpg"),
        drawer_id=TEST_DRAWER_IDS[0],
        split="finetune",
        grid_height=10,
        grid_width=10,
        labels=np.zeros((10, 10), dtype=np.int64),
        corners_px=((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)),
    )
    with pytest.raises(ValueError, match="test-drawer"):
        guard_no_test_drawers_in_training([fake_bad])

    # Static guard: no training/tuning script may call load_real_drawings(..., split='test')
    repo_root = Path(__file__).resolve().parent.parent
    bad_scripts = []
    for folder in (repo_root / "src", repo_root / "experiments"):
        for p in folder.rglob("*.py"):
            if p.name in ("real_loader.py", "eval_real_drawings.py"):
                continue
            txt = p.read_text(encoding="utf-8")
            if 'split="test"' in txt or "split='test'" in txt:
                bad_scripts.append(str(p.relative_to(repo_root)))
    assert not bad_scripts, f"Training/tuning scripts referencing test-drawer split: {bad_scripts}"

    # Synthetic A4 corner-marker detection & rectification (dim + rotated + perspective)
    img_a4, true_corners = render_synthetic_a4_sheet_photo(
        rng=np.random.default_rng(123),
        rotation_deg=8.0,
        perspective_frac=0.025,
        brightness=0.45,
        gradient=0.2,
    )
    cells_a4, _markers, pred_corners = detect_corner_markers_and_rectify(
        img_a4, grid_height=10, grid_width=10, cell_px=48
    )
    assert cells_a4.shape == (100, 1, 48, 48)
    max_err = max(
        float(np.hypot(px - tx, py - ty))
        for (px, py), (tx, ty) in zip(pred_corners, true_corners, strict=True)
    )
    assert max_err < 6.0, f"Corner alignment error too large: {max_err:.2f} px"

    # Classical baseline smoke
    rng = np.random.default_rng(5)
    cells = np.stack([render_single_cell(c % 9, cell_px=48, rng=rng) for c in range(27)])
    labels = np.asarray([c % 9 for c in range(27)], dtype=np.int64)
    clf = ClassicalPixelBaseline(max_iter=50, seed=0).fit(cells, labels)
    probs = clf.predict_proba(cells)
    assert probs.shape == (27, NUM_CLASSES)


def test_vision_checkpoint_save_and_resume_equivalence() -> None:
    import copy

    torch.manual_seed(0)
    m_full = CellSketchCNN(num_classes=NUM_CLASSES, dropout=0.0)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    x = torch.randn(16, 1, 48, 48)
    y = torch.randint(0, NUM_CLASSES, (16,))
    crit = torch.nn.CrossEntropyLoss()

    # Step 1
    loss1 = crit(m_full(x), y)
    opt_full.zero_grad()
    loss1.backward()
    opt_full.step()
    ckpt = {
        "model": copy.deepcopy(m_full.state_dict()),
        "opt": copy.deepcopy(opt_full.state_dict()),
    }

    # Step 2 (uninterrupted)
    loss2 = crit(m_full(x), y)
    opt_full.zero_grad()
    loss2.backward()
    opt_full.step()

    # Resume into fresh model & optimizer from step 1
    m_res = CellSketchCNN(num_classes=NUM_CLASSES, dropout=0.0)
    opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
    m_res.load_state_dict(ckpt["model"])
    opt_res.load_state_dict(ckpt["opt"])
    loss2_r = crit(m_res(x), y)
    opt_res.zero_grad()
    loss2_r.backward()
    opt_res.step()

    for (k1, v1), (k2, v2) in zip(
        m_full.state_dict().items(), m_res.state_dict().items(), strict=True
    ):
        assert k1 == k2
        torch.testing.assert_close(v1, v2, atol=1e-6, rtol=1e-5)
