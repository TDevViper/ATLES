"""Generate 40 real-drawing assignment sheets (10 drawers x 4 difficulties), PDF, and target JSON.

Fixed spec:
- 10 drawers d01..d10: d01-d04 = 'finetune' (16 sheets, 1 photo each = 16 photos),
  d05-d10 = 'test' (24 sheets, 2 photos each [normal, dim] = 48 photos).
- Each drawer receives exactly 1 solvable 10x10 map of each difficulty:
  static_maze, traps, keys_doors, moving_hazards.
- Generated from master_seed=777001 (fallback 777002 if any collision vs all 5 splits).
- Checks 0 shared family_ids and 0 shared layout_hashes using ONLY opaque hashes in
  data/generated/layout_hashes_all_splits.json.
- Computes nearest-neighbor cell diff vs train (min/median/max).
- Outputs:
    reports/vision_v1/real_drawing_sheets_40.pdf   (printable legend + 40 blank grids)
    data/real_drawings_templates/assigned_40_targets.json
    reports/vision_v1/real_drawing_sheets_report.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from atlas.env import Difficulty, generate_splits, load_split
from atlas.env.astar import solve_expert
from atlas.env.types import MapSpec
from atlas.vision.schema import map_spec_to_label_grid

DIFFS = [
    Difficulty.STATIC_MAZE,
    Difficulty.TRAPS,
    Difficulty.KEYS_DOORS,
    Difficulty.MOVING_HAZARDS,
]


def _hazard_direction(spec: MapSpec) -> dict[str, str]:
    """Return initial arrow direction (up/down/left/right) for each hazard."""
    out: dict[str, str] = {}
    for idx, hz in enumerate(spec.hazards):
        r0, c0 = hz.path[hz.start_index]
        if len(hz.path) < 2:
            out[f"hz_{idx}@({r0},{c0})"] = "stationary"
            continue
        r1, c1 = hz.position_and_state_after(1)[0]
        dr, dc = r1 - r0, c1 - c0
        arrow = {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right"}.get(
            (dr, dc), "stationary"
        )
        out[f"hz_{idx}@({r0},{c0})"] = arrow
    return out


def _generate_40_solvable_maps(master_seed: int) -> list[MapSpec]:
    # Generate slightly more families per diff to guarantee 10 solvable maps per diff
    splits = generate_splits(
        difficulties=DIFFS,
        families_per_difficulty={"sheets": 14},
        variants_per_family=1,
        size=10,
        master_seed=master_seed,
    )["sheets"]
    chosen: list[MapSpec] = []
    for diff in DIFFS:
        cands = [m for m in splits if m.difficulty == diff]
        picked: list[MapSpec] = []
        for m in cands:
            res = solve_expert(m, avoid_traps=True, max_time_steps=100)
            if res.solvable:
                picked.append(m)
            if len(picked) == 10:
                break
        if len(picked) != 10:
            raise RuntimeError(f"Could not find 10 solvable maps for {diff.value} at {master_seed}")
        chosen.extend(picked)
    return chosen


def _check_collisions(maps: list[MapSpec], hash_records: list[dict[str, str]]) -> dict[str, int]:
    all_fams = {r["family_id"] for r in hash_records}
    all_hashes = {r["layout_hash"] for r in hash_records}
    shared_fams = sum(1 for m in maps if m.family_id in all_fams)
    shared_hashes = sum(1 for m in maps if m.layout_hash() in all_hashes)
    return {"shared_families": shared_fams, "shared_layout_hashes": shared_hashes}


def _nn_distance_to_train(maps: list[MapSpec], train_maps: list[MapSpec]) -> dict[str, float]:
    tr_grids = np.stack([m.grid for m in train_maps])
    dists = [float((tr_grids != m.grid[None, :, :]).mean(axis=(1, 2)).min()) for m in maps]
    arr = np.asarray(dists, dtype=float)
    return {
        "n_maps": len(maps),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "n_within_0_05": int((arr <= 0.05).sum()),
    }


def _render_printable_pdf(assignments: list[dict], pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(pdf_path)) as pdf:
        # Page 1: Symbol Legend & Photo Protocol
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle(
            "ATLAS Module 1 — Hand-Drawn Grid Legend & Capture Protocol", fontsize=16, y=0.95
        )
        ax = fig.add_axes([0.08, 0.08, 0.84, 0.82])
        ax.axis("off")
        lines = [
            "PERSON SPLIT (FIXED BEFORE DRAWING — 10 drawers x 4 maps = 40 sheets):",
            "  • finetune drawers: d01, d02, d03, d04  (16 sheets, 1 photo each = 16 photos)",
            "  • test drawers:     d05, d06, d07, d08, d09, d10"
            "  (24 sheets, 2 photos each = 48 photos)",
            "      - Photo 1: normal indoor lighting",
            "      - Photo 2: dim lighting (no flash)",
            "  Each drawer completes exactly 1 map per difficulty:",
            "      static_maze, traps, keys_doors, moving_hazards (all 10x10).",
            "",
            "SYMBOL LEGEND (draw inside each cell, dark pen/pencil/marker):",
            "  empty   : Leave blank (no marks).",
            "  wall    : Solid filled dark block, dense cross-hatching, OR heavy scribbled square.",
            "  start   : Letter 'S'",
            "  goal    : Letter 'G'  OR  5-point star",
            "  key     : Key icon (ring + stem + teeth)  OR  letter 'K'",
            "  door    : Framed rectangle with knob/bar  OR  letter 'D'",
            "  trap    : Spike triangle ('^' / triangle)  OR  letter 'T'",
            "  hazard  : Letter 'H' PLUS one arrow showing initial direction:",
            "              H↑ (up),  H↓ (down),  H← (left),  H→ (right)",
            "  unknown : (Do not use on clean targets — reserved for smudges, partial/overlapping",
            "             symbols, or out-of-legend marks rejected by the CNN.)",
            "",
            "ALIGNMENT & FRAMING RULES:",
            "  • Keep all 4 solid black corner alignment squares fully visible in every photo.",
            "  • Hold the phone roughly parallel to the sheet (slight tilt is OK).",
            "  • Write sheet ID / drawer ID cleanly in the top header; do not mark inside markers.",
            "  • Use the matching sheet's printed reference guide"
            " on a separate screen while drawing.",
        ]
        y = 0.96
        for line in lines:
            weight = (
                "bold"
                if line.startswith(("PERSON SPLIT", "SYMBOL LEGEND", "ALIGNMENT"))
                else "normal"
            )
            ax.text(0.0, y, line, fontsize=10.5, family="monospace", fontweight=weight, va="top")
            y -= 0.036

        # Draw small visual hazard arrow guide boxes at the bottom of page 1
        arrow_specs = [
            ("H ↑ (up)", 0, 0.25),
            ("H ↓ (down)", 0, -0.25),
            ("H ← (left)", -0.25, 0),
            ("H → (right)", 0.25, 0),
        ]
        for i, (lbl, dx, dy) in enumerate(arrow_specs):
            bx = 0.05 + i * 0.23
            rect = patches.Rectangle(
                (bx, 0.03), 0.17, 0.13, linewidth=1.6, edgecolor="black", facecolor="#f8fafc"
            )
            ax.add_patch(rect)
            ax.text(bx + 0.06, 0.095, "H", fontsize=18, fontweight="bold", ha="center", va="center")
            ax.annotate(
                "",
                xy=(bx + 0.125 + dx * 0.08, 0.095 + dy * 0.09),
                xytext=(bx + 0.125 - dx * 0.06, 0.095 - dy * 0.07),
                arrowprops={"arrowstyle": "->", "lw": 2.2, "color": "black"},
            )
            ax.text(bx + 0.085, 0.008, lbl, fontsize=9, ha="center", va="top")

        pdf.savefig(fig)
        plt.close(fig)

        # Pages 2..41: 40 blank 10x10 sheets with 4 solid corner alignment markers & sheet ID
        for rec in assignments:
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")

            header = (
                f"SHEET: {rec['sheet_id']}   |   DRAWER: {rec['drawer_id']} "
                f"({rec['split'].upper()})   |   DIFF: {rec['difficulty']}"
            )
            ax.text(
                0.5,
                0.935,
                header,
                fontsize=11.5,
                fontweight="bold",
                family="monospace",
                ha="center",
            )
            photos_note = (
                "Take 2 photos: [ ] normal light   [ ] dim light"
                if rec["split"] == "test"
                else "Take 1 photo:  [ ] normal light"
            )
            ax.text(0.5, 0.905, photos_note, fontsize=10, family="monospace", ha="center")

            # Centered square 10x10 grid with 4 solid corner alignment markers
            gx0, gy0 = 0.15, 0.22
            gw, gh = 0.70, 0.50  # matches A4 aspect (~0.707) -> exact square cells!
            mk = 0.032
            for mx, my in [
                (gx0 - mk - 0.015, gy0 + gh + 0.015),
                (gx0 + gw + 0.015, gy0 + gh + 0.015),
                (gx0 + gw + 0.015, gy0 - mk - 0.015),
                (gx0 - mk - 0.015, gy0 - mk - 0.015),
            ]:
                ax.add_patch(
                    patches.Rectangle((mx, my), mk, mk, facecolor="black", edgecolor="black")
                )

            for r in range(11):
                y = gy0 + r * (gh / 10.0)
                lw = 2.0 if r in (0, 10) else 0.9
                ax.plot([gx0, gx0 + gw], [y, y], color="black", linewidth=lw)
            for c in range(11):
                x = gx0 + c * (gw / 10.0)
                lw = 2.0 if c in (0, 10) else 0.9
                ax.plot([x, x], [gy0, gy0 + gh], color="black", linewidth=lw)

            # Small coordinate labels outside grid borders (do not overlap cells)
            for idx in range(10):
                ax.text(
                    gx0 + (idx + 0.5) * (gw / 10.0),
                    gy0 + gh + 0.008,
                    str(idx),
                    fontsize=7.5,
                    color="#64748b",
                    ha="center",
                    va="bottom",
                )
                ax.text(
                    gx0 - 0.008,
                    gy0 + gh - (idx + 0.5) * (gh / 10.0),
                    str(idx),
                    fontsize=7.5,
                    color="#64748b",
                    ha="right",
                    va="center",
                )

            ax.text(
                0.5,
                0.13,
                "Moving hazards: draw H + arrow (↑ ↓ ← →).  Do NOT draw inside corner squares.",
                fontsize=9.5,
                ha="center",
                color="#334155",
            )
            ax.text(
                0.5,
                0.095,
                f"map_id={rec['map_id']}   family={rec['family_id']}   seed={rec['master_seed']}",
                fontsize=8,
                family="monospace",
                ha="center",
                color="#64748b",
            )
            pdf.savefig(fig)
            plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    hash_file = repo_root / "data" / "generated" / "layout_hashes_all_splits.json"
    hash_records = json.loads(hash_file.read_text(encoding="utf-8"))["records"]
    train_maps = load_split(repo_root / "data" / "generated" / "splits_v2", "train")

    used_seed = 777001
    maps = _generate_40_solvable_maps(used_seed)
    collisions = _check_collisions(maps, hash_records)
    fallback_triggered = False
    if collisions["shared_families"] > 0 or collisions["shared_layout_hashes"] > 0:
        fallback_triggered = True
        used_seed = 777002
        maps = _generate_40_solvable_maps(used_seed)
        collisions = _check_collisions(maps, hash_records)
        if collisions["shared_families"] > 0 or collisions["shared_layout_hashes"] > 0:
            raise RuntimeError(f"Collisions remain even at seed {used_seed}: {collisions}")

    nn_stats = _nn_distance_to_train(maps, train_maps)

    # Assign 10 drawers d01..d10: d01-d04 finetune, d05-d10 test; 1 map per diff each
    by_diff = {d: [m for m in maps if m.difficulty == d] for d in DIFFS}
    assignments: list[dict] = []
    for i in range(10):
        drawer_id = f"d{i + 1:02d}"
        split = "finetune" if i < 4 else "test"
        for d in DIFFS:
            m = by_diff[d][i]
            sheet_id = f"{drawer_id}_{d.value}"
            lg = map_spec_to_label_grid(m)
            assignments.append(
                {
                    "sheet_id": sheet_id,
                    "drawer_id": drawer_id,
                    "split": split,
                    "difficulty": d.value,
                    "n_photos_expected": 2 if split == "test" else 1,
                    "master_seed": used_seed,
                    "map_id": m.map_id,
                    "family_id": m.family_id,
                    "layout_hash": m.layout_hash(),
                    "grid_height": m.height,
                    "grid_width": m.width,
                    "labels": lg.tolist(),
                    "hazard_directions": _hazard_direction(m),
                }
            )

    tpl_dir = repo_root / "data" / "real_drawings_templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    targets_path = tpl_dir / "assigned_40_targets.json"
    targets_payload = {
        "master_seed": used_seed,
        "fallback_triggered": fallback_triggered,
        "n_drawers": 10,
        "n_sheets": len(assignments),
        "n_finetune_sheets": sum(1 for a in assignments if a["split"] == "finetune"),
        "n_test_sheets": sum(1 for a in assignments if a["split"] == "test"),
        "n_expected_photos_finetune": sum(
            a["n_photos_expected"] for a in assignments if a["split"] == "finetune"
        ),
        "n_expected_photos_test": sum(
            a["n_photos_expected"] for a in assignments if a["split"] == "test"
        ),
        "assignments": assignments,
    }
    targets_path.write_text(json.dumps(targets_payload, indent=2) + "\n", encoding="utf-8")

    rep_dir = repo_root / "reports" / "vision_v1"
    rep_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = rep_dir / "real_drawing_sheets_40.pdf"
    _render_printable_pdf(assignments, pdf_path)

    report = {
        "master_seed_used": used_seed,
        "fallback_triggered": fallback_triggered,
        "collision_check_vs_all_5_splits": collisions,
        "nn_cell_diff_vs_train": nn_stats,
        "n_sheets": len(assignments),
        "n_finetune_sheets": targets_payload["n_finetune_sheets"],
        "n_test_sheets": targets_payload["n_test_sheets"],
        "n_expected_photos_finetune": targets_payload["n_expected_photos_finetune"],
        "n_expected_photos_test": targets_payload["n_expected_photos_test"],
        "pdf_path": str(pdf_path.relative_to(repo_root)),
        "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "targets_path": str(targets_path.relative_to(repo_root)),
        "targets_sha256": hashlib.sha256(targets_path.read_bytes()).hexdigest(),
    }
    (rep_dir / "real_drawing_sheets_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
