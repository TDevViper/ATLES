# ATLAS Imitation Learning & PPO Sanity Report (`splits-v2`, pre-`test_v2`)

All tuning, sweeps, wrapper comparisons, DAgger, and PPO sanity checks in this report were run strictly on **`train` and `val`**. `test_v2.json` remains **locked by SHA-256** (`55b15021141c9e51b79b72e902f02ee324edc3c2838153709bd449727a056ad2`) and untouched by any model evaluation.

## 1. Disclosures & Protocol Compliance (`PROTOCOL.md`)
- **Unseen scope**: Nearest-neighbor full-grid distance from `train` (`1,600` maps, `320` families) has `min=0.020, median=0.100` on `val`, `dev_test`, and `test_v2`. "Unseen" means **new placements/configurations on familiar wall structures**, not novel wall families never represented in training.
- **Archetype confounding**: Wall archetypes are **nested in difficulty** (`keys_doors` consists exclusively of `locked_room`: `400` train, `80` `test_v2`), so there is no separate archetype hold-out test for `keys_doors`, and difficulty must not be interpreted as intrinsically easier or harder. Archetype hold-out remains possible for the other 5 archetypes (`corridor_h`, `corridor_v`, `pillars`, `random_obstacles`, `rooms_2x2`).
- **Task 2 `seen_success` precision**: In `reports/task2_archetypes/by_archetype.csv`, `seen_success` is exact `n_succ / 100` (`20` seen maps/seed × `5` seeds = `100` episodes per archetype per mode), **not** rounded to `0.01`. The column has been updated to report true unique seen maps (`n_seen_unique_maps`: `88, 83, 89, 87, 87, 77`) and `n_seen_episodes=100`, with CIs bootstrapped over unique maps (`map_level_bootstrap_ci`).
- **No double-dipping**: Every BC/DAgger run used a single frozen training step count (`fixed_grad_steps=600`), taking the final step checkpoint (never per-seed best-on-`val`).
- **Raw vs wrapped separation**: Raw `argmax` and obs-only inference wrappers are reported as separate rows everywhere.
- **Prior v1 notes**: v1 `test` is renamed `dev_test`. Naive v1 DAgger (`9.8%` vs `49.3%`) is retracted as an implementation bug (step cap consumed by ~6 looping maps). E6 (`38.7% ± 9.3%` 9ch with `1` obs conflict vs `41.3% ± 1.8%` 11ch with `0` conflicts) is **inconclusive on success rate** (variance/conflict reduction only).

## 2. E1 & E3: Stratified BC Sweep (`5..1500`, 5 Seeds, `val` Only, Raw `argmax`)

| Demos | Balanced Seen Subset | **Unseen `val` (mean ± std, map-boot 95% CI)** | Seen − Unseen Gap | Timeout | Trap | Hazard | Path Ratio (succ only) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | `100.0%` | `1.3% ± 0.9%` `[0.4%, 2.3%]` | `+98.8 pts` | `84.4%` | `10.2%` | `4.2%` | `1.52x` |
| 10 | `100.0%` | `0.6% ± 0.9%` `[0.0%, 1.5%]` | `+99.4 pts` | `88.3%` | `5.8%` | `5.2%` | `1.73x` |
| 25 | `88.0%` | `2.9% ± 2.0%` `[1.3%, 4.8%]` | `+85.1 pts` | `83.1%` | `5.6%` | `8.3%` | `1.24x` |
| 50 | `99.6%` | `11.7% ± 5.8%` `[8.3%, 15.6%]` | `+87.9 pts` | `76.9%` | `4.2%` | `7.3%` | `1.06x` |
| 100 | `100.0%` | `23.1% ± 4.4%` `[18.1%, 28.3%]` | `+76.9 pts` | `66.0%` | `2.7%` | `8.1%` | `1.05x` |
| 250 | `100.0%` | `53.3% ± 4.5%` `[45.6%, 60.2%]` | `+46.7 pts` | `40.0%` | `0.0%` | `6.7%` | `1.03x` |
| 500 | `92.5%` | `61.0% ± 4.1%` `[53.8%, 68.5%]` | `+31.5 pts` | `33.8%` | `0.2%` | `5.0%` | `1.03x` |
| 1000 | `85.7%` | `62.9% ± 4.3%` `[55.4%, 70.4%]` | `+22.8 pts` | `31.5%` | `0.0%` | `5.6%` | `1.02x` |
| 1500 | `83.0%` | **`67.7% ± 4.8%`** `[59.8%, 75.2%]` | **`+15.3 pts`** | `26.5%` | `0.0%` | `5.8%` | **`1.04x`** |

- Peak RSS: **`3.164 GB`** (within the 4–10 GB budget).
- Curve plot: `reports/imitation_v2/e1_sweep/e1_demo_curve_v2.png`.
- Note on fixed steps: at `k=1500` (~15.6k states), `600` steps × batch `256` equals ~9.8 epochs vs ~60 epochs at `k=250`, explaining why `seen_subset` moves from `100%` to `83.0%` while unseen `val` keeps climbing.

### E3 & E5 Per-Difficulty Gap at `k=1500` (Raw `argmax`)

| Difficulty | Seen Subset | Unseen `val` `[95% boot CI]` | Gap (Seen − Unseen) |
| --- | ---: | --- | ---: |
| `keys_doors` *(== `locked_room`)* | `92.0%` | **`85.0%`** `[73.3%, 94.2%]` | `+7.0 pts` |
| `traps` | `85.3%` | **`71.7%`** `[55.8%, 85.8%]` | `+13.7 pts` |
| `static_maze` | `88.7%` | **`65.0%`** `[47.5%, 80.8%]` | `+23.7 pts` |
| `moving_hazards` | `66.0%` | **`49.2%`** `[31.7%, 65.8%]` | `+16.8 pts` |

## 3. Inference Wrapper Comparison on `val` (`k=1500`, 5 Seeds, Obs-Only)

| Mode | Raw? | Val Success (mean ± std) | Paired Δ vs `argmax` `[95% CI]` | Excl. 0? | Timeout | Trap Δ | Path Ratio (succ) |
| --- | :---: | ---: | --- | :---: | ---: | ---: | ---: |
| `argmax` | Yes | `67.7% ± 4.8%` | — | — | `26.5%` | `0.0%` | **`1.036x`** |
| `argmax+mask` | No | `67.9% ± 4.4%` | `+0.2% [0.0%, +0.6%]` | No | `26.3%` | `0.0%` | `1.036x` |
| `sample+mask` | No | `79.6% ± 2.7%` | `+11.9% [+7.7%, +16.5%]` | Yes | `12.9%` | `+1.7%` | `1.318x` |
| `sample` | No | `80.4% ± 0.9%` | `+12.7% [+8.3%, +17.3%]` | Yes | `13.3%` | `+0.8%` | `1.431x` |
| **`argmax+mask+no_loop`** | **No** | **`80.4% ± 2.4%`** | **`+12.7% [+9.0%, +16.5%]`** | **Yes** | **`11.3%`** | **`+0.6%`** | **`1.085x`** |

- **Frozen wrapper winner** (per `PROTOCOL.md` rule): **`argmax+mask+no_loop`** (ties `sample` at `80.4%`, paired CI excludes zero, trap Δ `+0.6% <= +2.0%`, wins tie-break on lower timeout `11.3%` vs `13.3%` and lower path ratio `1.085x` vs `1.431x`).
- **Reporting rule**: Raw `argmax` (`67.7%`) is the **learned-policy** number. The wrappers (`mask`, `no_loop`) are **hand-coded inference logic**, always reported as separate rows.

## 4. Fixed DAgger v2 vs Labeled-State-Matched BC (`val`, 5 Seeds)

Settings: `init=250` demos, `5` rounds, `100` balanced train maps/round, sampled learner rollouts (no loop breaker), expert mixing `0.5 → 0.0`, fresh oracle horizon (`max_time_steps=100`), `(map_id, obs)` dedup, `15/ep` and `30/map` caps prioritizing disagreements, `fixed_grad_steps=600`.

| Method | Avg Labeled States | Avg Distinct Maps | Val Success (mean ± std) | Map-Boot 95% CI |
| --- | ---: | ---: | ---: | --- |
| `bc_matched_states` | `5998.2` | `578.8` | `62.3% ± 4.5%` | `[54.6%, 69.6%]` |
| `dagger_v2` | `5992.8` | `617.6` | `61.0% ± 1.2%` | `[52.9%, 68.1%]` |

- **Paired `(DAgger - BC)` 95% CI**: **`-1.2% [-5.8%, +3.3%]`** — **no clear difference** in mean success (5 seeds is too few for variance claims; recovered from the retracted buggy `9.8%` to `61.0%`).
- Learner-expert agreement across final round rollouts: **`83.9%–87.1%`**, timeout rate: **`12.0%–20.0%`**.

## 5. PPO Sanity Ladder (`AgentReadoutVIN`, Sampled Evaluation)

| Step | Setup | Timesteps | Sampled Success |
| --- | --- | ---: | ---: |
| 1 | 1 static `10×10` map, shaped reward (`coef=0.1`) | `50k` | **`100.0%`** (pass `>= 95%`) |
| 2 | 10 static maps, shaped reward (`coef=0.1`) | `100k` | **`100.0%`** |
| 3 | 10 static maps, **sparse** reward | `100k` | **`30.0%`** |
| 4a | Curriculum stage 1 (`static_maze`) | `40k` | `67.5%` (on balanced all-4-diff eval) |
| 4b | Curriculum stage 2 (`+traps`) | `80k` | `70.0%` |
| 4c | Curriculum stage 3 (`+keys_doors`) | `120k` | `75.0%` |
| 4d | Curriculum stage 4 (`all_balanced`) | `160k` | **`82.5%`** |

Plot: `reports/ppo_ladder_v2/ppo_curriculum_curve.png`.

- **Ladder Step 4 disclosure**: Steps `4a–4d` in `run_ppo_ladder.py` were evaluated on 40 **seen training maps** (`20 static_maze + 20 traps`, `0 keys_doors`, `0 moving_hazards`), and Stages 2–3 accidentally sliced `static_maze` only. Task 1 (`run_task1_curriculum_scratch.py`) fixes all three issues on unseen `val`.
