"""Shared policy architecture (GridCNN) used identically by BC, DAgger, and PPO."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class GridCNN(BaseFeaturesExtractor):
    """Compact CNN feature extractor tailored to 10x10-16x16 multi-channel grids."""

    def __init__(
        self,
        observation_space: gym.Space[Any],
        features_dim: int = 128,
    ) -> None:
        super().__init__(observation_space, features_dim)
        shape = observation_space.shape
        if shape is None or len(shape) != 3:
            raise ValueError(f"GridCNN expects (C, H, W) observation space, got {shape}")
        c, h, w = shape
        self.net = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = int(self.net(torch.zeros(1, c, h, w)).shape[1])
        self.linear = nn.Sequential(
            nn.Linear(n_flat, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.net(observations))


def default_policy_kwargs(features_dim: int = 128, hidden_dim: int = 64) -> dict[str, Any]:
    """Return SB3 policy_kwargs matching the shared GridCNN architecture."""
    return {
        "features_extractor_class": GridCNN,
        "features_extractor_kwargs": {"features_dim": features_dim},
        "net_arch": {"pi": [hidden_dim], "vf": [hidden_dim]},
        "activation_fn": nn.ReLU,
    }


def build_ppo_model(
    env: gym.Env[Any, Any],
    *,
    seed: int = 0,
    features_dim: int = 128,
    hidden_dim: int = 64,
    learning_rate: float = 3e-4,
    n_steps: int = 512,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    ent_coef: float = 0.01,
    device: str = "cpu",
    verbose: int = 0,
) -> PPO:
    """Instantiate an SB3 PPO model using the shared GridCNN policy architecture."""
    return PPO(
        "MlpPolicy",
        env,
        policy_kwargs=default_policy_kwargs(features_dim=features_dim, hidden_dim=hidden_dim),
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=ent_coef,
        seed=seed,
        device=device,
        verbose=verbose,
    )
