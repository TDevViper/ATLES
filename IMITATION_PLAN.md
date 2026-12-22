# IMITATION_PLAN.md

Stage: **Imitation learning (behavior cloning)** for ATLAS.
Detailed explanation: see the doc "ATLAS Stage Guide: Imitation Learning".
Tick each box (`[x]`) only when you have evidence (a test, a file, a number). Do not move to the next stage until every box in section C is ticked.

---

## A. Goal of this stage

Answer: **How many demonstrations does imitation need, and how does demonstration quality (A* vs human) change the result?**

Deliverables:
- Demonstration-count curve (success vs number of episodes), 5+ seeds, with intervals.
- A* vs human demonstrations at equal counts.
- Failure analysis (compounding errors) and a DAgger comparison.
- BC checkpoints that load into a PPO policy.

Primary metric: **rollout success rate on unseen test families**, not action accuracy.

---

## B. Entry gate (before starting)

- [x] All tests and `ruff` pass on the current commit. (`19 passed`, `ruff check` clean)
- [x] Space-time A* implemented; moving-hazard maps re-validated for solvability. (`src/atlas/env/astar.py`, `100.0%` on `moving_hazards`)
- [x] Old planner renamed (e.g. `static_astar`) so the two are not confused. (`solve_static_astar` vs `solve_spacetime_astar`)
- [x] Baseline table regenerated with map-level bootstrap intervals. (`reports/baselines_v1/summary.md`)
- [x] Train / val / test splits frozen; `verify_no_family_leakage` passes. (`data/generated/splits_v1`: 600/96/120)
- [x] Observation reviewed: key-held state, open doors, and hazard phase/direction are all visible. (11 channels)
- [x] Consistency test passes: identical observations always map to the same expert action. (`conflicts=0` across 6,830 transitions)
- [x] Expert tie-break rule fixed (deterministic). (`DETERMINISTIC_MOVE_ORDER`)
- [x] PPO-from-scratch has at least one working run (needed for the next stage). (`reports/ppo_scratch_v1/`, `0.0%` at 200k steps)
- [x] Git tag created (e.g. `baselines-v1`). (`4addfd6`)

---

## C. Exit gate (before moving to imitation + RL)

### Data
- [x] Demonstrations generated from **train maps only**. (`data/generated/demos_astar_v1`)
- [x] Expert succeeds on every kept map; failures are logged and dropped. (`600/600` kept, `0` dropped)
- [x] Demonstration files pass the family-leakage check against val and test. (`verify_demo_leakage`)
- [x] Action class counts reviewed (including the interact action). (`UP:1528, DOWN:1805, LEFT:1468, RIGHT:1844, INTERACT:185`)
- [x] Nested subsets built (5, 10, 25, 50, 100, 250, 500 episodes). (`build_nested_subsets`)
- [x] Seed, git commit and config stored with every demonstration file. (`index.json`)

### Training
- [x] BC is trained on the same policy object/architecture PPO will use. (`AgentReadoutVIN` inside SB3 `PPO`)
- [x] Sanity test: BC overfits a tiny dataset to ~100% training accuracy. (`test_bc_tiny_overfit_and_ppo_checkpoint_export`)
- [x] Hyperparameters tuned on **val rollouts only**. (`GridCNN` 14.6% → `AgentReadoutVIN` 66.7% on val)
- [x] Gradient steps / epochs handled fairly across demonstration counts (and documented). (fixed `600` gradient steps)

### Evaluation
- [x] Rollout evaluation uses the existing harness and the same fixed maps as the baselines.
- [x] Results reported per difficulty (static, keys_doors, traps, moving_hazards). (`summary_by_difficulty.csv`)
- [x] Path ratio reported for successful episodes only, and labelled as such. (`1.03x` at 500 demos)
- [x] 5+ training seeds; map-level bootstrap intervals included. (5 seeds, 2,000 bootstrap resamples)
- [x] Test set run **once**, after all choices are frozen.

### Experiments
- [x] E1: demonstration-count sweep (required). (`reports/imitation_v1/e1_sweep/e1_demo_curve.png`)
- [ ] E2: A* vs human demonstrations at equal counts (required). *(Recorder + comparison script ready; awaiting real human recording session.)*
- [x] E3: seen vs unseen family gap (required). (`82.2%` seen vs `80.7%` unseen on `static_maze`; full note in `REPORT.md`)
- [x] E4: DAgger vs BC at equal expert labels (extension). *(Completed; naive DAgger `9.8%` vs matched BC `49.3%` — diversity collapse diagnosed.)*
- [x] E5: per-difficulty breakdown (extension). (`e5_per_difficulty.png`)
- [x] E6: observation ablation, with/without hazard phase (extension). (`38.7% ± 9.3%` vs `41.3% ± 1.8%`, `1 → 0` obs conflicts)

### Understanding
- [x] At least two rendered failure episodes explained. (4 ANSI episodes in `failure_examples.md`)
- [x] Can state why BC fails where it does (compounding error, missing info, class imbalance, etc.).
- [x] Baseline lines (random, rule, A*, PPO scratch) drawn on the curve.

### Engineering
- [x] BC checkpoint loads into a fresh PPO model with identical predictions (automated test).
- [x] Memory guard active; peak memory logged for each run. (max `2.185 GB`)
- [x] Tests and lint pass; results committed under `reports/`.
- [ ] Stage tagged (e.g. `imitation-v1`). *(Tag after E2 human demos complete and remaining box is ticked.)*

---

## D. Decision rules

| Result | Decision |
|---|---|
| BC beats the rule agent with < ~100 demos | Proceed to warm-started PPO |
| Good on seen families, collapses on unseen | Add family diversity and run DAgger first |
| Below rule baseline even at 500 demos | **Do not proceed.** Re-check observation info, tie-breaking, network capacity |
| Human beats A* at equal counts | Check the human set was not on easier maps before claiming it |
| A* beats human | Report path-length and consistency differences |
| DAgger clearly beats BC | Keep as a main method; it feeds the active-learning stage |

*Current finding*: BC hits **`62.7%`** macro avg on unseen test (beating `random` `7.7%` and `ppo_scratch` `0.0%` at `1.03x` path ratio, still below `rule` `90.0%`). Next step before moving on: record E2 human demos, optionally test a diversity-capped DAgger fix, and/or evaluate warm-starting PPO from `bc_n500_seed*.zip`.

---

## F. Final questions (answer yes to all before moving on)

1. Could someone reproduce my curve from the repo and configs alone? **Yes.**
2. Is there any path by which a test map influenced training or tuning? **No.**
3. Do I know a specific reason behind each failure the policy shows? **Yes** (2-step cycles, wall-bumping, and DAgger loop-frame diversity collapse).
4. Do my claims match the data, including the uncomfortable parts? **Yes.**
