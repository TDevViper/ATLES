"""Module 1: Sketch-to-world per-cell CNN, synthetic generator, and real-drawing loader."""

from atlas.vision.metrics import evaluate_board_predictions
from atlas.vision.model import CellSketchCNN, ClassicalPixelBaseline, extract_classical_features
from atlas.vision.real_loader import (
    RealDrawingSample,
    load_real_drawings,
    load_real_drawings_for_finetuning,
    real_drawing_to_cells,
    verify_drawer_split_disjoint,
)
from atlas.vision.schema import (
    CLASS_NAMES,
    KNOWN_CLASS_IDS,
    NUM_CLASSES,
    REJECTION_SUBTYPES,
    SYMBOL_LEGEND_DESCRIPTION,
    SketchClass,
    cells_to_map_spec,
    map_spec_to_label_grid,
)
from atlas.vision.synthetic import (
    OnTheFlySketchCellDataset,
    inject_unknown_cells,
    rectify_and_crop_cells,
    render_single_cell,
    render_sketch_board,
)

__all__ = [
    "CLASS_NAMES",
    "KNOWN_CLASS_IDS",
    "NUM_CLASSES",
    "REJECTION_SUBTYPES",
    "SYMBOL_LEGEND_DESCRIPTION",
    "CellSketchCNN",
    "ClassicalPixelBaseline",
    "OnTheFlySketchCellDataset",
    "RealDrawingSample",
    "SketchClass",
    "cells_to_map_spec",
    "evaluate_board_predictions",
    "extract_classical_features",
    "inject_unknown_cells",
    "load_real_drawings",
    "load_real_drawings_for_finetuning",
    "map_spec_to_label_grid",
    "real_drawing_to_cells",
    "rectify_and_crop_cells",
    "render_single_cell",
    "render_sketch_board",
    "verify_drawer_split_disjoint",
]
