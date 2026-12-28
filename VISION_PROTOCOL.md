# Module 1 Real-Photo Evaluation Protocol (`vision-freeze-1`)

**Branch:** `colab-train`  
**Tag:** `vision-freeze-1`  
**Config:** `configs/vision_r3.yaml` (`sha256: ed84ebbbc2521164f61fe21da52a6e763c6d7f9e99039ed0f4d26bb9f00d33f8`)  
**Training commit:** `6d82dc486c1f168a259cbb64bd74f698e16a32f0`  
**Status:** Frozen BEFORE any real hand-drawn photo is processed. Do **not** alter thresholds, decoder rules, fine-tuning settings, or checkpoints after inspecting `d05–d10`.

> All pre-freeze synthetic numbers are strictly labelled **`"synthetic, same renderer"`**. They do not measure real-photo accuracy.

---

## 1. Frozen Checkpoints (`checkpoints_colab/vision_r3/`)

Full SHA-256 manifest of all 34 artifacts: `checkpoints_colab/vision_r3/manifest.json`.  
Selection rule during training: **30 epochs, cosine LR decay (`1e-3 → 1e-5`), NO early stopping**; checkpoint chosen per seed strictly by whole-board exact match on the **48-map calibration set** (`master_seed=91919`, `0` layout-hash overlap vs `train` and `val`), ties broken by calibration cell accuracy. The `96` `val 10×10` maps and `64` `val 12×12` maps were untouched until post-selection reporting.

### Primary 3-seed synthetic models (`crop_jitter=True`, `stray_mark_aug=True`, 20 hazard+arrow variants)

| Run | Selected Epoch | Calibration Exact / Acc | SHA-256 (`best_model.pt`) |
|---|---:|---|---|
| `checkpoints_colab/vision_r3/cnn_seed0/best_model.pt` | `9 / 30` | `0.8750 / 0.9981` | `6dfc376780b98c29a57dff1f32da4451c797e4a70196a1469eaf0e298ef26881` |
| `checkpoints_colab/vision_r3/cnn_seed1/best_model.pt` | `16 / 30` | `0.9167 / 0.9992` | `c464ec563a3f21cd6c4411d2c3f19f3357dcbd3d51a6018739201c72f55ec453` |
| `checkpoints_colab/vision_r3/cnn_seed2/best_model.pt` | `13 / 30` | `0.8958 / 0.9990` | `538aba735567b41878f27bcb612b05967e659507e20059a3b83fed80218eaa2d` |

### Ablation & LOO checkpoints (reference only)

| Run | Selected Epoch | SHA-256 (`best_model.pt`) |
|---|---:|---|
| `checkpoints_colab/vision_r3/cnn_seed0_nojitter/best_model.pt` | `23 / 30` | `a82a34c95846a96cb51c41c97ea967e9d62e7c91a88f24294deddf55b56ee100` |
| `checkpoints_colab/vision_r3/cnn_seed1_nojitter/best_model.pt` | `23 / 30` | `ae687c9413122544595ad8b5b91992452d76ba3db9eb06207f14592554aebff1` |
| `checkpoints_colab/vision_r3/cnn_seed2_nojitter/best_model.pt` | `13 / 30` | `c847d8672f97599ac9ae9c57d792f1841f798ed8c38ee0fafc20fd5f9dae940f` |
| `checkpoints_colab/vision_r3/loo_exclude_smudge/best_model.pt` | `13 / 30` | `01036b8b268ea34405522be725c9ab1c63efb8e707f25d9329862531f467b2a3` |
| `checkpoints_colab/vision_r3/loo_exclude_partial_symbol/best_model.pt` | `13 / 30` | `2d1852af8bfe246ac1c030a90571aead30e64624f8ae6d4077ef129f95e1ad38` |
| `checkpoints_colab/vision_r3/loo_exclude_double_drawn/best_model.pt` | `9 / 30` | `be99323aa40018213bfd84336c47bae3e940371ce040a311a9b0bb216b565606` |
| `checkpoints_colab/vision_r3/loo_exclude_out_of_legend/best_model.pt` | `13 / 30` | `3b968931133965011e1919fe7729478f877777132e0e5fe5d828881d190d1e48` |
| `checkpoints_colab/vision_r3/loo_exclude_heavy_blotch/best_model.pt` | `13 / 30` | `a384f8e03aaba161bc2652ce7eb3a55a5b32e8de106feb205f588996570f730b` |

---

## 2. Frozen Decoder & Rejection Thresholds

- **Decoder:** `decode_board_constrained(probs_grid)` in `src/atlas/vision/metrics.py`:
  1. Cells predicted `UNKNOWN` (`argmax == 8`) remain flagged (`UNKNOWN`).
  2. Choose the distinct non-flagged cell pair `(s, g)` maximizing `p(START) + p(GOAL)`.
  3. Any duplicate non-selected `START` or `GOAL` cell is reassigned to `argmax` over `{empty, wall, key, door, trap, hazard}`.
- **Rejection score:** `score = 1 - max_p(known)` over classes `0..7` (excluding `UNKNOWN=8`). Flag cell if `score > t`.
- **Frozen thresholds** calibrated on the 48-map (`4,800`-cell) calibration set (`master_seed=91919`; same calibration set used for epoch selection):
  - **Primary threshold `t1` (`cal_fpr <= 0.01`):**
    - `cnn_seed0`: `t1 = 0.32015979` (`cal_realized_fpr = 0.0098`)
    - `cnn_seed1`: `t1 = 0.32537669` (`cal_realized_fpr = 0.0098`)
    - `cnn_seed2`: `t1 = 0.25160271` (`cal_realized_fpr = 0.0098`)
  - **Secondary threshold `t5` (`cal_fpr <= 0.05`):**
    - `cnn_seed0`: `t5 = 0.07922876` (`cal_realized_fpr = 0.0498`)
    - `cnn_seed1`: `t5 = 0.06638199` (`cal_realized_fpr = 0.0498`)
    - `cnn_seed2`: `t5 = 0.05525118` (`cal_realized_fpr = 0.0498`)

---

## 3. Real-Photo Evaluation Protocol (`d05–d10`, frozen test set)

- **Completeness gate:** Run `python experiments/check_real_photos.py --dir data/real_drawings` to verify all `64` expected JPEGs exist (`16` finetune `d01–d04` `normal`; `48` test `d05–d10` `normal` + `dim`).
- **Rectification:** `detect_corner_markers_and_rectify` (`src/atlas/vision/photo_pipeline.py`) maps the 4 solid black corner alignment squares to exact printed grid outer corners (`0.75–0.77 px` mean corner error on synthetic A4 sheet photos across normal/dim/heavy-tilt).
- **Reporting splits:** Report **per difficulty** (`static_maze`, `traps`, `keys_doors`, `moving_hazards`) and **per drawer** (`d05..d10`), separately for **`normal`** and **`dim`** lighting photos, for both synthetic-only models and fine-tuned models (reporting the synthetic-to-real drop explicitly).
- **Required metrics:**
  1. Per-cell accuracy
  2. Non-empty cell accuracy
  3. Whole-board exact match (raw argmax)
  4. Whole-board exact match after constrained decoding
  5. Silent-wrong board rate (fraction of boards containing `>= 1` wrong, non-flagged cell after constrained decoding)
  6. A\* solvability-change rate (overall and conditional on silent-error boards)
  7. Flagged cells per board (`needs_review`, plus fraction of boards with `>= 1` flag) at `argmax`, `t1`, and `t5`
- **Confidence intervals:** Cluster-bootstrap **over DRAWERS** (`n = 6` test drawers `d05–d10`, `2,000` resamples). **With only `6` test drawers, confidence intervals will be wide and must be interpreted conservatively.**

---

## 4. Fine-Tuning Rules (`d01–d04` ONLY)

- **Allowed drawers:** `d01, d02, d03, d04` (`split == "finetune"`, `16` normal-light photos only).
- **Hard guard:** `load_real_drawings_for_finetuning` calls `guard_no_test_drawers_in_training`, raising `ValueError` on any image from `d05–d10` or `split == "test"`. Static unit test in `tests/test_vision.py` blocks training/tuning scripts from loading `split="test"`.
- **Fixed architecture & budget:**
  - Freeze `model.features` (`requires_grad=False`, verified with `torch.equal` before/after fine-tuning).
  - Train **last layer (`model.classifier`) ONLY**.
  - **At most `3` epochs** (exact fixed schedule: `3` epochs, NO early stopping, NO tuning on `d05–d10`).
  - Optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)`, `batch_size=64`, `seed=0`, `CrossEntropyLoss()`.
- **No tuning on `d05–d10`:** Do not pick epochs, thresholds, augmentations, or hyperparameters using test drawers.

---

## 5. Known Limitations (disclose in every report)

1. **Hazard direction is NOT predicted:** Training/val renderers include `4` directions × `5` hand-drawn arrow styles (`straight`, `open_v`, `filled`, `curved`, `below`), all mapped to the single class `hazard` (`7`). Moving-hazard patrol directions are read from the target specification during A\* solvability evaluation and are NOT predicted by the CNN.
2. **OOD stray marks remain a failure mode:** Training adds `0..2` short straight stray ticks (keeping the cell's original class label, NOT `unknown`). On the out-of-distribution `stray_marks_ood` stress test (curved multi-segment feathered scribbles + speckles not seen in training), Round 3 jitter-ON 3-seed mean accuracy drops to `0.6324` (`lvl=1`, `0%` exact) and `0.4798` (`lvl=6`, `0%` exact), with substantial unsafe wrong-symbol errors (`0.148–0.272`).
3. **Rare class support:** In `val 10×10`, `key` support is `n=24` (clean) / `n=23` (with unknown); in `val 12×12`, `key` support is `n=16`.
4. **Calibration set reuse:** `cal_maps` (`master_seed=91919`, `48` maps, `0` hash overlap vs `train` and `val`) is used for both checkpoint epoch selection and `t1`/`t5` threshold calibration.
