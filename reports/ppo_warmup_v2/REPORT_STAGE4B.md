# ATLAS Stage 4b Report: Critic-Warmed Key-Aware BC + PPO (`val`, 5 Seeds)

All runs executed strictly on **`splits_v2/train` and `val`** (peak RSS **`0.62 GB`**). `test_v2.json` remains **locked by SHA-256** and untouched.

## 1. Ablation Ladder (Seed 0 Pilot → 5-Seed Comparison)

### Seed 0 Pilot (`100k`–`115k` steps, `val`)
| Variant | Raw `argmax` | `sample` | Wrapped `argmax+mask+no_loop` |
| --- | ---: | ---: | ---: |
| BC init (`step=0`) | `70.8%` | `81.2%` | `81.2%` |
| Naive BC + PPO (`lr=3e-4, ent=0.01`, no warmup) | `52.1%` | `72.9%` | `79.2%` |
| Critic warmup only (`lr=3e-4, ent=0.01`) | `36.5%` | `70.8%` | `72.9%` |
| Critic warmup + gentle (`lr=1e-4, ent=0.002`) | `61.5%` | `80.2%` | `81.2%` |
| Critic warmup + key-aware + gentle (`lr=3e-5, ent=0.0005, clip=0.1, n_epochs=5`) | `62.5%` | `82.3%` (`84.4%` @90k) | `81.2%` |

*(Actor/shared-CNN parameters were verified bit-for-bit frozen via `torch.equal` during the `15k`-step critic-only warmup.)*

## 2. Final 5-Seed Matched Comparison (`100k` Steps, `val`, Map-Level Bootstrap 95% CIs)

Shared setup: `AgentReadoutVIN`, `KeyAwareShapingWrapper(coef=0.05)`, `n_steps=512`, `batch_size=64`, `n_epochs=5`, `gamma=0.99`, `gae_lambda=0.95`, `device="cpu"`, seeds `0..4`.

| Inference Mode | BC Init (`0k`) | `warmstart_keyaware` (`100k`) | `scratch_keyaware` (`100k`) | `(WS − Scratch)` `[95% CI]` | `(WS − BC Init)` `[95% CI]` | WS Path Ratio (succ) |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| **Raw `argmax`** | **`67.7%`** | `62.5%` `[54.4%, 69.8%]` | `7.3%` | **`+55.2% [+47.7%, +62.1%]`** | `-5.2% [-9.0%, -1.9%]` | **`1.040x`** |
| `sample` | `80.4%` | **`82.3%`** `[75.4%, 88.5%]` | `23.1%` | **`+59.2% [+51.3%, +66.7%]`** | `+1.9% [-0.6%, +4.6%]` | `1.692x` |
| Wrapped `argmax+mask+no_loop` | `80.4%` | **`80.8%`** `[74.0%, 86.9%]` | `21.9%` | **`+59.0% [+51.0%, +66.0%]`** | `+0.4% [-2.9%, +4.0%]` | **`1.092x`** |

Plot: `reports/ppo_warmup_v2/warmup_keyaware_curves.png`.

## 3. Honest Findings
- **Large gain vs PPO-from-scratch**: **`+55.2` to `+59.2 pts`** across all 3 evaluation modes at identical `100k`-step budgets (all paired 95% CIs exclude zero). Note that raw `argmax` is the learned-policy number; `mask`/`no_loop` is hand-coded inference logic.
- **Eliminated most of the warm-start collapse**: Recovered **`+16.0 pts` raw** (`46.5% → 62.5%`), **`+11.0 pts` sampled** (`71.3% → 82.3%`), and **`+11.8 pts` wrapped** (`69.0% → 80.8%`) compared to naive BC + PPO.
- **Comparison vs BC alone is honest and nuanced**:
  - Under `sample`, mean rose `+1.9 pts` (`80.4% → 82.3%`, 3/5 seeds hit `84.4%–86.5%`), **but** the paired 95% CI `[-0.6%, +4.6%]` slightly crosses zero, AND path ratio degraded (`1.43x → 1.69x`).
  - Under wrapped `argmax+mask+no_loop`, it essentially matched BC (`80.8%` vs `80.4%`, `1.09x` path ratio).
  - Under raw `argmax`, it remained `-5.2 pts` below BC (`62.5%` vs `67.7%`, CI `[-9.0%, -1.9%]`), showing that PPO slightly softens the sharp argmax mode while improving robustness under sampling.
- **Bottom line for Research Question 1**: At `100k` steps on `10×10` grids, **BC + critic-warmed PPO (`100k` steps, plus `15k` frozen-actor critic warmup) substantially outperforms non-curriculum PPO from scratch (`100k` steps)** by `+55–59 pts` and shows **no clear difference** vs BC alone under stochastic sampling (`+1.9% [-0.6%, +4.6%]`) or wrapped eval (`+0.4% [-2.9%, +4.0%]`), while trailing BC on raw `argmax` (`-5.2% [-9.0%, -1.9%]`). Note on Task 1 comparison: the **curriculum scratch PPO baseline** (`reports/task1_curriculum_scratch/`) ran **`160k` env steps** (more env steps than warm-start PPO's `100k`).

## 4. Unconfounded Warm-Start Ablation (`Row A'`, `val`, 5 Seeds, `100k` Steps)

Row `A'` matches `B–E` on `n_epochs=5, ent_coef=0.0005, clip=0.1` with `DistanceShapingWrapper(coef=0.1)`, `lr=3e-4`, and **no** critic warmup (unconfounding `A`, which used `n_epochs=10, ent_coef=0.01, clip=0.2`).

| Mode | `A'` (`lr3e4, nowarm, ep5`) | `A' − A` (gentle hparams) | `B − A'` (`lr 3e-4 → 3e-5`) | `C − A'` (warmup @ `3e-4`) | `D − B` (warmup @ `3e-5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw `argmax` | `47.1%` `[40.0%, 54.4%]` | `+0.6% [-4.4%, +5.4%]` (n.s.) | **`+13.1% [+7.9%, +17.9%]`** | **`+6.7% [+2.3%, +11.2%]`** | `+0.6% [-3.8%, +5.2%]` (n.s.) |
| `sample` | `74.0%` `[67.1%, 80.4%]` | `+2.7% [-1.0%, +6.5%]` (n.s.) | **`+5.6% [+1.5%, +9.6%]`** | `+1.9% [-1.7%, +5.6%]` (n.s.) | `+1.7% [-2.1%, +5.4%]` (n.s.) |
| `argmax+mask+no_loop` | `78.3%` `[72.1%, 83.8%]` | **`+9.4% [+5.0%, +14.2%]`** | `+1.7% [-2.1%, +5.4%]` (n.s.) | `+0.4% [-2.9%, +3.3%]` (n.s.) | `+1.2% [-2.3%, +4.8%]` (n.s.) |

- **What `A'` resolves**:
  - On **raw `argmax`** (the learned policy) and `sample`, lowering `lr` from `3e-4` to `3e-5` (`B − A'`) is supported as the **largest single driver** (`+13.1%` raw, `+5.6%` sample, both CIs exclude zero).
  - Under the hand-coded `argmax+mask+no_loop` wrapper, gentle PPO hparams (`A' − A`: `+9.4% [+5.0%, +14.2%]`) drove the jump, and `B − A'` shows **no clear difference** (`+1.7% [-2.1%, +5.4%]`).
  - At `lr=3e-5`, critic warmup (`D − B`) shows **no clear difference** in any mode (`+0.6%`, `+1.7%`, `+1.2%`, all CIs include zero). At `lr=3e-4`, critic warmup (`C − A'`) helps raw `argmax` (`+6.7% [+2.3%, +11.2%]`) but shows no clear difference on `sample` or wrapped eval.
