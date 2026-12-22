# ATLAS Evaluation Protocol (`splits-v2`)

Frozen **before** running the stratified BC sweep, wrapper comparison, fixed DAgger, or PPO sanity ladder.

## 1. Splits & Access Control
- **`train`**: `1,600` maps across `320` unique families (`80` per difficulty; 3 base variants + 2 alternate-start variants per family).
- **`val`**: `96` maps across `32` unique families (frozen unchanged from `splits_v1/val.json`). Used for all tuning, early stopping, failure analysis, and wrapper selection.
- **`dev_test`**: `120` maps across `40` unique families (renamed from `splits_v1/test.json`). Already viewed during v1; never used for final claims.
- **`test_v2`**: `320` maps across `80` new families (`20` per difficulty, `4` maps each, `master_seed=90909`). Locked by SHA-256 (`data/generated/splits_v2/test_v2.sha256`). Only `experiments/final_eval.py` may load `test_v2.json`, enforced by `tests/test_stratification_and_guards.py`.

## 2. Primary & Secondary Metrics
- **Primary metric**: Rollout **success rate** on unseen families (mean ± std across 5 seeds, plus **95% map-level bootstrap CI** with 2,000 cluster resamples over unique `map_id`s).
- **Secondary metrics**:
  - Path ratio vs space-time A\* oracle (**successful episodes only**, explicitly labeled).
  - Trap hit rate, moving-hazard hit rate, and timeout rate per difficulty.
  - Peak RSS memory (GB) per run (hard budget: 4–10 GB).
- **Raw vs wrapped reporting**: Raw learned policy (`argmax`) and any inference wrapper (`sample`, `mask`, `no_loop`) MUST always be reported as separate rows. Never label a wrapped score as the raw learned policy.

## 3. BC Sweep (E1 / E3 / E5)
- Demo pool: `data/generated/demos_astar_v2` (`1,600` episodes, 11-channel obs with hazard phase, deterministic tie-break `UP, RIGHT, DOWN, LEFT, INTERACT`).
- Subsets: strictly nested, shuffled per seed, difficulty-interleaved round-robin (`max` difficulty count spread `<= 1`).
- Sweep points: `k ∈ {5, 10, 25, 50, 100, 250, 500, 1000, 1500}`, 5 training seeds (`0..4`).
- E3 seen-vs-unseen comparison: "seen" = exact subset of maps used for training, sampled evenly across all 4 difficulties (30/difficulty where available); "unseen" = `val`. Gap reported per difficulty.
- Evaluation split during sweep: **`val` only**.

## 4. Inference Wrapper Candidates (Selected on `val`)
Evaluated on the exact same `val` maps across 5 seeds using **paired map-level bootstrap 95% CIs** for the difference vs raw `argmax`:
1. `argmax` (raw learned policy)
2. `sample` (stochastic policy sampling)
3. `argmax+mask` (mask invalid moves into walls/locked doors/OOB; allow `INTERACT` only when unlocking or on hazard maps)
4. `sample+mask`
5. `argmax+mask+no_loop` (mask invalid moves + downweight immediate 1-step backtrack when an alternative has `>= 1%` probability)

**Winner selection rule**: Select the wrapper maximizing `val` success rate subject to trap hit rate not exceeding `argmax` trap rate by more than `+2.0` percentage points (ties broken by lower timeout rate, then lower path ratio). Freeze the winner before touching `test_v2`.

## 5. Fixed DAgger Settings (Evaluated on `val`)
- Initial policy: BC trained on `100` or `250` stratified demos (exact choice fixed before running).
- Rounds: `5` rounds.
- Per round:
  - Sample `100` train maps evenly by difficulty (`25`/difficulty).
  - Roll out learner with sampled actions and loop breaker disabled; expert-mixing probability decays linearly from `0.5 → 0.0`.
  - Cap each episode at `2×` oracle path length; early-stop if any state is revisited `> 3` times.
  - Label visited states with `solve_expert` using exact `(pos, has_key, open_doors_mask, tick)`; skip and count any unlabelable state.
  - Deduplicate on `(map_id, obs_bytes)`. Cap at `15` labels/episode and `30` labels/map/round, prioritizing learner-expert disagreements.
  - Aggregate with all previous labels and retrain with the exact same hyperparameters & gradient steps as plain BC.
- Fairness unit: **labeled states** (not episodes). Plain BC comparison adds full A\* episodes until labeled-state count matches DAgger. Report distinct maps covered per method.

## 6. PPO Sanity Ladder (`AgentReadoutVIN`, Sampled Eval)
1. One static `10×10` map, shaped distance reward, `50k` steps → pass: **`>= 95%`** success on that map.
2. `10` static maps, shaped reward → pass: clearly above random.
3. `10` static maps, sparse reward → compare vs step 2.
4. Easy-to-hard curriculum across all 4 difficulties → pass: rising learning curve.
Only proceed to BC warm-starting after step 1 passes. Scratch and warm-start PPO must share identical architecture, reward, and step budget.

## 7. Final One-Shot Evaluation Command
Run **once** only after all settings, checkpoints, and E2 human demos are frozen and committed with a clean working tree:

```bash
.venv/bin/python experiments/final_eval.py \
  --config configs/imitation.yaml \
  --split-dir data/generated/splits_v2 \
  --checkpoints <frozen_checkpoint_paths> \
  --output-dir reports/final_eval_test_v2 \
  --confirm-final-eval
```
