"""Tests for demo storage, leakage, consistency, BC overfitting, and PPO checkpoint export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from atlas.env import Difficulty, TaskConfig, generate_splits
from atlas.imitation import (
    build_nested_subsets,
    check_observation_consistency,
    flatten_episodes,
    generate_expert_demos,
    load_demos,
    save_demos,
    train_bc,
    verify_demo_leakage,
)


def test_demo_generation_nested_subsets_and_leakage(tmp_path: Path) -> None:
    splits = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE, Difficulty.KEYS_DOORS, Difficulty.MOVING_HAZARDS],
        families_per_difficulty={"train": 4, "val": 1, "test": 1},
        variants_per_family=2,
        size=10,
        master_seed=101,
    )
    demos, dropped = generate_expert_demos(splits["train"], include_hazard_phase=True)
    assert len(dropped) == 0
    assert len(demos) == len(splits["train"])

    verify_demo_leakage(demos, splits["val"], splits["test"])

    # Roundtrip save & load
    save_demos(demos, tmp_path / "demos", seed=0, include_hazard_phase=True)
    loaded, index = load_demos(tmp_path / "demos")
    assert len(loaded) == len(demos)
    assert index["n_episodes"] == len(demos)
    assert index["action_counts"]["INTERACT"] > 0  # keys_doors maps must use INTERACT!

    # Strict nested subsets property
    subsets = build_nested_subsets(loaded, [4, 8, 16], seed=7)
    ids4 = {e.map_id for e in subsets[4]}
    ids8 = {e.map_id for e in subsets[8]}
    ids16 = {e.map_id for e in subsets[16]}
    assert ids4.issubset(ids8)
    assert ids8.issubset(ids16)

    # Leakage detector must catch a val/test map placed in demos
    bad_demos, _ = generate_expert_demos(splits["val"], include_hazard_phase=True)
    with pytest.raises(ValueError, match="leakage"):
        verify_demo_leakage(bad_demos, splits["val"], splits["test"])


def test_bc_tiny_overfit_and_ppo_checkpoint_export(tmp_path: Path) -> None:
    splits = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE],
        families_per_difficulty={"train": 2},
        variants_per_family=1,
        size=10,
        master_seed=202,
    )
    demos, dropped = generate_expert_demos(splits["train"], include_hazard_phase=True)
    assert len(dropped) == 0

    consistent, n_conflicts, _ = check_observation_consistency(demos)
    assert consistent is True, f"Unexpected observation conflicts: {n_conflicts}"

    obs, act = flatten_episodes(demos)
    ckpt = tmp_path / "bc_tiny.zip"

    # Tiny-dataset overfit sanity test (Section 10 exit gate)
    res = train_bc(
        obs=obs,
        actions=act,
        env_template_maps=splits["train"],
        val_maps=(),
        task=TaskConfig(max_steps=100),
        include_hazard_phase=True,
        seed=0,
        lr=3e-3,
        batch_size=len(act),
        fixed_grad_steps=250,
        eval_every_steps=50,
        use_class_weights=False,
        device="cpu",
        save_path=ckpt,
    )
    assert res.final_train_acc == pytest.approx(1.0, abs=0.02)

    # Reload BC checkpoint into a fresh PPO model and verify IDENTICAL predictions!
    reloaded = PPO.load(str(ckpt), device="cpu")
    res.model.policy.eval()
    reloaded.policy.eval()

    obs_t = torch.as_tensor(obs, dtype=torch.float32)
    with torch.no_grad():
        probs_orig = res.model.policy.get_distribution(obs_t).distribution.probs.numpy()
        probs_reloaded = reloaded.policy.get_distribution(obs_t).distribution.probs.numpy()
    np.testing.assert_allclose(probs_orig, probs_reloaded, atol=1e-6)

    for i in range(len(obs)):
        a1, _ = res.model.predict(obs[i], deterministic=True)
        a2, _ = reloaded.predict(obs[i], deterministic=True)
        assert int(a1) == int(a2)


def test_bc_checkpoint_save_and_resume(tmp_path: Path) -> None:
    """Verify train_bc saves epoch checkpoints and resumes seamlessly to target epoch."""
    splits = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE],
        families_per_difficulty={"train": 2},
        variants_per_family=1,
        size=10,
        master_seed=303,
    )
    demos, _ = generate_expert_demos(splits["train"], include_hazard_phase=True)
    obs, act = flatten_episodes(demos)
    ckpt_dir = tmp_path / "ckpts"

    r1 = train_bc(
        obs=obs,
        actions=act,
        env_template_maps=splits["train"],
        val_maps=(),
        seed=0,
        batch_size=8,
        max_epochs=1,
        eval_every_steps=10**9,
        checkpoint_dir=ckpt_dir,
        save_every_epoch=True,
    )
    assert r1.last_epoch == 1
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "epoch_0001.pt").exists()

    r2 = train_bc(
        obs=obs,
        actions=act,
        env_template_maps=splits["train"],
        val_maps=(),
        seed=0,
        batch_size=8,
        max_epochs=2,
        eval_every_steps=10**9,
        checkpoint_dir=ckpt_dir,
        resume_from=ckpt_dir / "latest.pt",
        save_every_epoch=True,
    )
    assert r2.last_epoch == 2
    assert r2.last_grad_step == 2 * r1.last_grad_step
    assert (ckpt_dir / "epoch_0002.pt").exists()
    assert len(r2.epoch_times_sec) == 2

    # Verify resumed 2-epoch run matches uninterrupted 2-epoch run closely
    r_full = train_bc(
        obs=obs,
        actions=act,
        env_template_maps=splits["train"],
        val_maps=(),
        seed=0,
        batch_size=8,
        max_epochs=2,
        eval_every_steps=10**9,
    )
    assert r2.last_grad_step == r_full.last_grad_step
    for (k1, v1), (k2, v2) in zip(
        r2.model.policy.state_dict().items(),
        r_full.model.policy.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2
        torch.testing.assert_close(v1, v2, atol=1e-6, rtol=1e-5)
