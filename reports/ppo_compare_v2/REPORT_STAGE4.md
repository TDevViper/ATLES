# ATLAS Stage 4 Report: Matched BC + PPO vs PPO from Scratch (`val`, 5 Seeds)

All runs executed strictly on **`splits_v2/train` and `val`** (`1,000,000` total PPO environment timesteps, peak RSS **`0.64 GB`**). `test_v2.json` remains **locked by SHA-256** and untouched.

## 1. Experimental Setup
- **Shared architecture**: `AgentReadoutVIN(channels=32, n_layers=6, features_dim=64, hidden_dim=64, ReLU)`.
- **Matched reward**: `DistanceShapingWrapper(coef=0.1)` across all `1,600` `splits_v2/train` maps.
- **Matched PPO hyperparameters**: `lr=3e-4`, `n_steps=512`, `batch_size=64`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `ent_coef=0.01`, `total_timesteps=100,000`, `device="cpu"`, seeds `0..4`.
- **Warm start**: Loaded directly from `checkpoints/imitation_v2/bc_v2_n1500_seed{s}.zip` (no critic warmup, no KL anchor — baseline naive warm start).
- **Evaluation**: `val` (`96` unseen maps, `32` families) every `25k` steps, reporting **raw `argmax`**, **`sample`**, and **frozen obs-only wrapper (`argmax+mask+no_loop`)** as separate rows.

## 2. Final Paired Comparison at `100k` Steps (5 Seeds, Map-Level Bootstrap 95% CIs)

| Inference Mode | BC Init (`0k`) | `ppo_warmstart` (`100k`) | `ppo_scratch` (`100k`) | `(WS − Scratch)` `[95% CI]` | `(WS − BC Init)` `[95% CI]` |
| --- | ---: | ---: | ---: | --- | --- |
| **Raw `argmax`** | **`67.7%`** | `46.5%` | `7.5%` | **`+39.0% [+32.7%, +45.2%]`** | **`-21.3% [-27.3%, -15.8%]`** |
| `sample` | **`80.4%`** | `71.3%` | `26.5%` | **`+44.8% [+38.1%, +51.5%]`** | **`-9.2% [-13.8%, -4.6%]`** |
| Wrapped `argmax+mask+no_loop` | **`80.4%`** | `69.0%` | `27.3%` | **`+41.7% [+34.4%, +48.8%]`** | **`-11.5% [-15.6%, -7.1%]`** |

Plot: `reports/ppo_compare_v2/ppo_warmstart_vs_scratch.png`.

## 3. Honest Answer to Research Question 1 (*Does BC + PPO beat either one alone?*)
- **BC + PPO beats PPO-from-scratch decisively** at `100k` steps across every evaluation mode (**`+39.0` to `+44.8 pts`**, all paired 95% CIs well above zero).
- **Naive BC + PPO does *not* beat BC alone at `100k` steps** (`-21.3 pts` raw, `-9.2 pts` sampled, `-11.5 pts` wrapped — all paired 95% CIs below zero).
- **Diagnosed mechanism (visible on all 5/5 seeds)**: At `0k → 25k` steps, raw `argmax` **dropped sharply from `67.7%` to `31.9%` (`-35.8 pts`)** before steadily recovering (`31.9% → 46.5%` by `100k`). Because BC only supervises the actor (`pi`) and shared CNN trunk, the value head (`vf`) starts untrained; early noisy advantage estimates `(R - V_random)` perturb the pretrained policy weights (classic warm-start shock / catastrophic forgetting).
- **Natural follow-up (if iterating on Stage 4)**: freeze the actor/extractor for a short **critic warmup** (`10–20k` steps training `vf` only) and/or add a KL penalty toward the BC policy, plus longer PPO horizon (`200k–400k` steps).

## 4. Checkpoints & Reproducibility
- Checkpoints saved under `checkpoints/ppo_compare_v2/{ppo_warmstart,ppo_scratch}_seed{0..4}.zip`.
- Full logs & CSVs: `learning_curves.csv`, `paired_final_comparison.csv`, `final_by_difficulty.csv`, `episodes.csv`, `runs.csv`.
- Peak RSS memory: **`0.64 GB`** (budget: `4–10 GB`).
