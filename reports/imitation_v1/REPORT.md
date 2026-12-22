# ATLAS Imitation Learning Report (`imitation_v1`)

## 1. Method

- **Environment & Splits**: Frozen `10×10` procedural grid worlds (`data/generated/splits_v1`) with strict **map-family isolation** (`verify_no_family_leakage` passed): `600` train maps (`200` families), `96` val maps (`32` families), `120` test maps (`40` families), balanced across `static_maze`, `keys_doors`, `traps`, and `moving_hazards`.
- **Expert Oracle**: Deterministic exact state-space A\* with fixed action expansion order `(UP, RIGHT, DOWN, LEFT, INTERACT)` — `solve_spacetime_astar` on moving-hazard maps and `solve_static_astar` elsewhere (`600/600` train maps solved, `0` dropped, `6,830` transitions, **`0` observation conflicts**).
- **Observation**: `11`-channel `(11, 10, 10)` `float32` tensor containing cell types, agent position, `has_key`, and two next-step hazard motion direction/phase channels (`CH_HAZARD_DR`, `CH_HAZARD_DC`).
- **Policy Architecture**: Shared SB3 `PPO("MlpPolicy")` object using **`AgentReadoutVIN`** (6-layer residual 3×3 CNN, `32` channels, agent-cell readout + global max, `features_dim=64`, `pi=[64], vf=[64]`, `ReLU` activations). Trained directly on the PPO policy so checkpoints load straight into PPO with identical predictions (verified by unit test).
- **Training Protocol**: Adam (`lr=1e-3`, `weight_decay=1e-5`, `entropy_coef=0.001`), `batch_size=256`, mild inverse-sqrt class weighting (for rare `INTERACT`), **fixed `600` gradient steps** across all demonstration counts for fair comparison, early stopping by rollout success rate on `val_maps` every `150` steps. All runs executed on CPU within a `9.0 GB` software memory guard.
- **Statistics**: 5 training seeds (`0..4`), strictly nested family-stratified episode subsets, **map-level bootstrap 95% CIs** (`2,000` resamples over unique maps). Path ratios are reported on **successful episodes only**.

## 2. Architecture Discovery (Val-Only, `n_demos=500`, seed 0)

| Policy Extractor | Activation | Params | Val Action Acc | Unseen Val Success |
| --- | --- | ---: | ---: | ---: |
| `GridCNN` (`Flatten → Linear`) | `Tanh` (SB3 default) | ~850k | — | Saturated at `70.6%` *train* acc |
| `GridCNN` (`Flatten → Linear`) | `ReLU` | ~850k | `71.1%` | `14.6%` (`80.0%` seen train) |
| **`AgentReadoutVIN`** (6-layer residual conv, agent-cell readout) | `ReLU` | **123k** | **`89.9%`** | **`66.7%`** |

Removing `Tanh` saturation unblocked tiny-dataset overfitting (`100%` train acc), and replacing `Flatten → Linear` with a translation-equivariant residual conv + agent-cell readout cut parameters **7×** and boosted unseen val rollout success by **`+52.1` percentage points**.

## 3. Baseline Reference Table (`baselines_v1`, Test Split, 5 Seeds)

| Agent | `static_maze` | `keys_doors` | `traps` | `moving_hazards` | Macro Avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| `astar` (space-time oracle) | `100.0%` (`1.00x`) | `100.0%` (`1.00x`) | `100.0%` (`1.00x`) | `100.0%` (`1.00x`) | **`100.0%`** |
| `static_astar` | `100.0%` (`1.00x`) | `100.0%` (`1.00x`) | `100.0%` (`1.00x`) | `93.3%` (`1.00x`) | `98.3%` |
| `rule` (local greedy) | `93.3%` (`1.51x`) | `98.7%` (`1.41x`) | `89.3%` (`1.64x`) | `78.7%` (`1.71x`) | `90.0%` |
| `random` | `24.0%` | `0.7%` | `3.3%` | `2.7%` | `7.7%` |
| `ppo_scratch` (200k steps, sparse reward) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |

*(Full map-level bootstrap CIs, trap rates, and hazard rates in `reports/baselines_v1/summary.md` and `reports/ppo_scratch_v1/eval_test/summary.md`.)*

## 4. E1 & E3: Demonstration-Count Sweep (5 Seeds, Nested Subsets)

| Demos | Seen `train` (`static_maze` only*) | Unseen `val` | **Unseen `test` (mean ± std, map-boot 95% CI)** | Path Ratio (succ only) |
| ---: | ---: | ---: | --- | ---: |
| 5 | `5.0%` | `1.5%` | **`2.5% ± 2.0%`** `[1.3%, 3.8%]` | `1.21x` |
| 10 | `5.8%` | `2.3%` | **`3.2% ± 1.4%`** `[1.7%, 4.8%]` | `1.10x` |
| 25 | `12.3%` | `7.1%` | **`5.3% ± 4.3%`** `[3.5%, 7.3%]` | `1.27x` |
| 50 | `26.0%` | `8.5%` | **`11.0% ± 4.1%`** `[8.3%, 14.0%]` | `1.15x` |
| 100 | `50.8%` | `28.1%` | **`31.0% ± 9.1%`** `[25.5%, 36.7%]` | `1.06x` |
| 250 | `75.8%` | `52.3%` | **`55.0% ± 2.9%`** `[48.2%, 61.8%]` | `1.03x` |
| 500 | `82.2%` | `65.4%` | **`62.7% ± 3.6%`** `[56.2%, 68.8%]` | **`1.03x`** |

\* *Honest note: `train_maps[:120]` in `run_bc_sweep.py` sampled the first 120 maps in difficulty-sorted order, so the `train` reference curve measures `static_maze` only (`82.2%` seen vs `80.7%` unseen test `static_maze`).*

- Peak RSS memory across the entire 35-run sweep: **`2.185 GB`** (well inside the 4–10 GB budget).
- Plots: `e1_sweep/e1_demo_curve.png` and `e1_sweep/e5_per_difficulty.png`.
- **Decision rule check**: At 500 demos, BC beats `random` (`+55.0` pts) and `ppo_scratch` (`+62.7` pts) with near-optimal **`1.03x`** path efficiency, **but remains below `rule` (`90.0%` macro avg)**.

## 5. E5: Per-Difficulty Test Breakdown at `n_demos=500`

| Difficulty | Success (5 seeds, map-boot 95% CI) | Path Ratio (succ only) |
| --- | --- | ---: |
| `static_maze` | **`80.7%`** `[69.3%, 90.7%]` | `1.02x` |
| `keys_doors` | **`61.3%`** `[48.7%, 73.3%]` | `1.01x` |
| `moving_hazards` | **`58.0%`** `[44.7%, 72.0%]` | `1.09x` |
| `traps` | **`50.7%`** `[38.0%, 64.0%]` | `1.01x` |

## 6. E6: Observation Ablation (`moving_hazards`, 150 demos, 5 seeds)

| Variant | Obs Conflicts | Train Acc | Test Success (mean ± std, map-boot 95% CI) | Hazard Hits |
| --- | ---: | ---: | --- | ---: |
| `no_phase_9ch` | `1` (`False`) | `99.9%` | `38.7% ± 9.3%` `[27.3%, 50.7%]` | `10.7%` |
| `with_phase_11ch` | **`0` (`True`)** | `99.9%` | **`41.3% ± 1.8%`** `[28.7%, 54.7%]` | `16.7%` |

Adding the 2 hazard-phase channels eliminated exact observation conflicts (`1 → 0`) and reduced seed-to-seed variance **5×** (`9.3% → 1.8%` std). The `+2.7` pt mean difference falls inside overlapping 95% map-bootstrap CIs and is reported honestly as a variance/consistency win rather than a statistically decisive mean gain.

## 7. E4: Naive DAgger vs Plain BC (Matched ~2,350 Expert Labels, 5 Seeds)

| Method | Avg Expert Labels | Test Success (mean ± std, map-boot 95% CI) |
| --- | ---: | --- |
| `bc_matched_labels` | `2356.4` | **`49.3% ± 12.0%`** `[43.2%, 55.5%]` |
| `dagger` (naive, init=50, 3×600 step cap) | `2350.0` | `9.8% ± 2.2%` `[7.0%, 12.7%]` |

**Failure diagnosis**: Naive DAgger performed **much worse** than matched BC (`-39.5` pts). Starting from a weak 50-demo policy (`~11%` val success), nearly every rollout stalled in 100-step loops. Because each round capped collection at `600` *steps* (not deduplicated states or capped steps/episode), each round consumed its entire budget on roughly **6 maps filled with duplicate loop frames**, destroying layout diversity compared to ~210 distinct maps in `bc_matched_labels`. Future DAgger runs should deduplicate visited states, cap labels per episode, and/or initialize from a stronger policy (`>=250` demos).

## 8. Failure Analysis (`bc_n500_seed0.zip` on `test`)

Across 120 test maps: `goal: 81 (67.5%)`, **`timeout: 34 (28.3%)`**, `trap: 3 (2.5%)`, `hazard: 2 (1.7%)`.

**89.7% of all failures are timeouts caused by deterministic limit cycles or wall-bumping** (see `failure_analysis/failure_examples.md`):
- **2-step limit cycles** (`f0059_v00`, `f0059_v02`, `f0060_v02`): `['UP', 'DOWN', 'UP', 'DOWN', ...]` with revisit ratios `0.92–0.96`.
- **Wall-bumping** (`f0059_v01`): `['LEFT', 'LEFT', 'LEFT', ...]` repeatedly hitting a wall directly toward `G` (revisit ratio `0.96`), because the deterministic argmax policy never saw wall-bump recovery states in optimal A\* demos.

## 9. Pending: E2 (Human vs A\* Demonstrations)

Human demonstrations are intentionally **not fabricated**. To complete E2:
```bash
.venv/bin/python experiments/record_human_demos.py --episodes 60
.venv/bin/python experiments/compare_human_vs_astar.py --config configs/imitation.yaml
```

## 10. Limitations & Reproducibility

- Simulated `10×10` grids with deterministic oscillating hazards and a single optimal A\* expert.
- `ppo_scratch` used 200k timesteps on sparse multi-task rewards without curriculum learning.
- **Peak memory**: `0.318 GB` (baselines), `0.614 GB` (PPO scratch), `2.185 GB` (E1/E3/E5 sweep).
- **Library versions**: Python `3.11.18`, PyTorch `2.16.0`, Gymnasium `1.4.0`, Stable-Baselines3 `2.9.2`, NumPy `2.4.6`, pandas `3.1.2`.
- **Entry gate commit/tag**: `4addfd6` (`baselines-v1`).
- **Tests**: `19/19` passing (`pytest`), `ruff check` passing cleanly.
