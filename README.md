# ATLAS

An end-to-end learning system that converts a map sketch, a natural-language task command, and optional demonstrations into a simulated Gymnasium grid world, learns with imitation learning and PPO, estimates uncertainty to abstain when unsure, actively selects informative demonstrations, and explains its behavior.

Designed to run on an Apple M4 MacBook (16 GB unified memory) within a 4–10 GB RAM budget.

## Project Structure

```text
ATLAS/
├── configs/           # YAML experiment configs
├── data/
│   ├── raw/           # Untouched external downloads
│   ├── generated/     # Fixed procedural map splits & demonstrations
│   └── real_drawings/ # Held-out real drawing test set
├── src/atlas/
│   ├── env/           # GridWorld (Gymnasium), procedural generator, A* planner
│   ├── baselines/     # Random, heuristic rule, and A* agents
│   ├── imitation/     # Behavior cloning (upcoming)
│   ├── rl/            # PPO training & evaluation (upcoming)
│   ├── uncertainty/   # Ensembles, calibration, abstention (upcoming)
│   ├── active/        # Active demonstration selection (upcoming)
│   ├── vision/        # Sketch-to-world CNN (upcoming)
│   ├── nlu/           # Command understanding (upcoming)
│   ├── explain/       # Episode logging & report generation (upcoming)
│   ├── api/           # FastAPI service (upcoming)
│   └── utils/         # Seeding, memory guard, config, evaluation harness
├── experiments/       # Reproducible experiment scripts
├── tests/             # Unit & integration tests
├── reports/           # Figures, baseline tables, and technical write-up
└── docker/            # Container setup (later tier)
```

## Quick Start (Tier 1, Week 1)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
pytest

# Generate fixed map splits and run baseline evaluation table
python experiments/run_baselines.py --config configs/baselines.yaml
```
