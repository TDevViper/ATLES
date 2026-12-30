"""Behavior cloning trainer operating directly on the shared SB3 PPO policy."""

from __future__ import annotations

import copy
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.data import DataLoader, TensorDataset

from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import Action, MapSpec, TaskConfig
from atlas.rl.agent import PolicyAgent
from atlas.rl.policy import build_ppo_model
from atlas.utils.memory import PeakMemoryTracker
from atlas.utils.seeding import set_global_seed


@dataclass
class BCTrainResult:
    """Artifacts and diagnostics returned by `train_bc`."""

    model: PPO
    best_val_success: float
    best_step: int
    final_train_loss: float
    final_train_acc: float
    peak_rss_gb: float
    history: list[dict[str, float]] = field(default_factory=list)
    epoch_times_sec: list[float] = field(default_factory=list)
    gpu_peak_mem_mb: float = 0.0
    checkpoint_paths: list[str] = field(default_factory=list)
    last_epoch: int = 0
    last_grad_step: int = 0


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, path)


def _quick_rollout_success(
    model: PPO,
    maps: Sequence[MapSpec],
    *,
    task: TaskConfig,
    include_hazard_phase: bool,
    deterministic: bool = True,
) -> float:
    if not maps:
        return 0.0
    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=include_hazard_phase)
    successes = 0
    for idx, spec in enumerate(maps):
        obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
        if info["success"]:
            successes += 1
    return successes / float(len(maps))


def _compute_class_weights(actions: np.ndarray, n_classes: int = len(Action)) -> torch.Tensor:
    counts = np.bincount(actions, minlength=n_classes).astype(np.float32)
    weights = np.ones(n_classes, dtype=np.float32)
    nonzero = counts > 0
    if np.any(nonzero):
        total = counts[nonzero].sum()
        k = float(nonzero.sum())
        weights[nonzero] = total / (k * counts[nonzero])
        # Mildly dampen extreme weights so rare INTERACT improves without destabilizing moves.
        weights = np.sqrt(weights)
        weights[nonzero] /= weights[nonzero].mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_bc(
    *,
    obs: np.ndarray,
    actions: np.ndarray,
    env_template_maps: Sequence[MapSpec],
    val_maps: Sequence[MapSpec] = (),
    task: TaskConfig | None = None,
    include_hazard_phase: bool = True,
    seed: int = 0,
    arch: str = "agent_vin",
    channels: int = 32,
    n_layers: int = 6,
    features_dim: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    entropy_coef: float = 0.001,
    batch_size: int = 256,
    max_epochs: int = 60,
    fixed_grad_steps: int | None = None,
    eval_every_steps: int = 100,
    use_class_weights: bool = True,
    device: str = "cpu",
    save_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    save_every_epoch: bool = False,
    verbose: bool = False,
) -> BCTrainResult:
    """Train BC directly on a fresh SB3 PPO policy object.

    If `fixed_grad_steps` is set, every run takes the exact same number of optimizer updates
    (ensuring fair comparisons across demonstration counts).
    Early stopping selects the checkpoint with highest rollout success rate on `val_maps`.
    If `checkpoint_dir` is set, atomic epoch checkpoints (`latest.pt` and optionally
    `epoch_XXXX.pt`) are written so training can resume cleanly via `resume_from`.
    """
    set_global_seed(seed)
    env_task = task if task is not None else TaskConfig()
    dummy_env = GridWorldEnv(
        maps=[env_template_maps[0]],
        task=env_task,
        include_hazard_phase=include_hazard_phase,
    )
    model = build_ppo_model(
        dummy_env,
        arch=arch,
        channels=channels,
        n_layers=n_layers,
        features_dim=features_dim,
        seed=seed,
        device=device,
    )
    policy = model.policy
    policy.train()

    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
    act_tensor = torch.as_tensor(actions, dtype=torch.long, device=device)

    eff_batch = min(batch_size, len(actions))
    dataset = TensorDataset(obs_tensor, act_tensor)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=eff_batch, shuffle=True, generator=generator)

    class_weights = (
        _compute_class_weights(actions).to(device) if use_class_weights else None
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = copy.deepcopy(policy.state_dict())
    best_val_success = -1.0
    best_step = 0
    history: list[dict[str, float]] = []
    epoch_times_sec: list[float] = []
    checkpoint_paths: list[str] = []
    gpu_peak_mem_mb = 0.0

    epoch = 0
    grad_step = 0
    final_loss = float("nan")
    final_acc = float("nan")
    target_steps = fixed_grad_steps if fixed_grad_steps is not None else max_epochs * len(loader)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    if resume_from is not None:
        rpath = Path(resume_from)
        if not rpath.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {rpath}")
        ckpt = torch.load(str(rpath), map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        best_state = ckpt["best_state_dict"]
        best_val_success = float(ckpt["best_val_success"])
        best_step = int(ckpt["best_step"])
        epoch = int(ckpt["epoch"])
        grad_step = int(ckpt["grad_step"])
        final_loss = float(ckpt["final_loss"])
        final_acc = float(ckpt["final_acc"])
        history = list(ckpt.get("history", []))
        epoch_times_sec = list(ckpt.get("epoch_times_sec", []))
        gpu_peak_mem_mb = float(ckpt.get("gpu_peak_mem_mb", 0.0))
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if use_cuda and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
        if ckpt.get("np_rng_state") is not None:
            np.random.set_state(ckpt["np_rng_state"])
        if ckpt.get("py_rng_state") is not None:
            random.setstate(ckpt["py_rng_state"])
        if ckpt.get("loader_gen_state") is not None:
            generator.set_state(ckpt["loader_gen_state"].cpu())
        if verbose:
            print(
                f"Resumed from {rpath} at epoch={epoch}, grad_step={grad_step}, "
                f"loss={final_loss:.6f}",
                flush=True,
            )

    ckpt_dir_path = Path(checkpoint_dir) if checkpoint_dir is not None else None

    with PeakMemoryTracker() as mem_tracker:
        while grad_step < target_steps and (fixed_grad_steps is not None or epoch < max_epochs):
            epoch += 1
            ep_t0 = time.perf_counter()
            ep_losses: list[float] = []
            for obs_b, act_b in loader:
                if grad_step >= target_steps:
                    break
                policy.train()
                _, log_prob, entropy = policy.evaluate_actions(obs_b, act_b)
                if class_weights is not None:
                    sample_w = class_weights[act_b]
                    nll = -(log_prob * sample_w).sum() / sample_w.sum()
                else:
                    nll = -log_prob.mean()
                ent = entropy.mean() if entropy is not None else torch.tensor(0.0, device=device)
                loss = nll - entropy_coef * ent

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                grad_step += 1

                final_loss = float(loss.detach().cpu().item())
                ep_losses.append(final_loss)

                should_eval = (
                    (grad_step % eval_every_steps == 0)
                    or (grad_step == target_steps)
                )
                if should_eval:
                    policy.eval()
                    with torch.no_grad():
                        dist = policy.get_distribution(obs_tensor)
                        preds = dist.distribution.probs.argmax(dim=-1)
                        final_acc = float((preds == act_tensor).float().mean().cpu().item())
                    record: dict[str, float] = {
                        "step": float(grad_step),
                        "epoch": float(epoch),
                        "train_loss": final_loss,
                        "train_acc": final_acc,
                    }
                    if val_maps:
                        val_sr = _quick_rollout_success(
                            model,
                            val_maps,
                            task=env_task,
                            include_hazard_phase=include_hazard_phase,
                            deterministic=True,
                        )
                        record["val_success"] = val_sr
                        if val_sr >= best_val_success:
                            best_val_success = val_sr
                            best_step = grad_step
                            best_state = copy.deepcopy(policy.state_dict())
                    else:
                        best_step = grad_step
                        best_state = copy.deepcopy(policy.state_dict())
                    history.append(record)

            ep_sec = time.perf_counter() - ep_t0
            epoch_times_sec.append(ep_sec)
            if use_cuda:
                gpu_peak_mem_mb = max(
                    gpu_peak_mem_mb, float(torch.cuda.max_memory_allocated() / (1024**2))
                )
            if ckpt_dir_path is not None:
                if ep_losses and np.isnan(final_acc):
                    policy.eval()
                    with torch.no_grad():
                        dist = policy.get_distribution(obs_tensor)
                        preds = dist.distribution.probs.argmax(dim=-1)
                        final_acc = float((preds == act_tensor).float().mean().cpu().item())
                payload = {
                    "epoch": epoch,
                    "grad_step": grad_step,
                    "policy_state_dict": policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_state_dict": best_state,
                    "best_val_success": best_val_success,
                    "best_step": best_step,
                    "final_loss": final_loss,
                    "final_acc": final_acc,
                    "history": history,
                    "epoch_times_sec": epoch_times_sec,
                    "gpu_peak_mem_mb": gpu_peak_mem_mb,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all() if use_cuda else None,
                    "np_rng_state": np.random.get_state(),
                    "py_rng_state": random.getstate(),
                    "loader_gen_state": generator.get_state(),
                }
                latest_path = ckpt_dir_path / "latest.pt"
                _atomic_torch_save(payload, latest_path)
                checkpoint_paths.append(str(latest_path))
                if save_every_epoch:
                    ep_path = ckpt_dir_path / f"epoch_{epoch:04d}.pt"
                    _atomic_torch_save(payload, ep_path)
                    checkpoint_paths.append(str(ep_path))
            if verbose:
                mean_ep_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
                print(
                    f"[epoch {epoch}] grad_step={grad_step}/{target_steps} | "
                    f"mean_loss={mean_ep_loss:.6f} | last_loss={final_loss:.6f} | "
                    f"train_acc={final_acc:.4f} | time={ep_sec:.3f}s | "
                    f"gpu_peak_mb={gpu_peak_mem_mb:.2f}",
                    flush=True,
                )

    policy.load_state_dict(best_state)
    policy.eval()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(out_path))

    return BCTrainResult(
        model=model,
        best_val_success=best_val_success if val_maps else float("nan"),
        best_step=best_step,
        final_train_loss=final_loss,
        final_train_acc=final_acc,
        peak_rss_gb=mem_tracker.peak_gb,
        history=history,
        epoch_times_sec=epoch_times_sec,
        gpu_peak_mem_mb=gpu_peak_mem_mb,
        checkpoint_paths=list(dict.fromkeys(checkpoint_paths)),
        last_epoch=epoch,
        last_grad_step=grad_step,
    )


def make_bc_agent(model: PPO, *, name: str = "bc", deterministic: bool = True) -> PolicyAgent:
    """Wrap a trained BC PPO model for the evaluation harness."""
    return PolicyAgent(model, name=name, deterministic=deterministic)
