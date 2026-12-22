"""Shared policy architectures used identically by BC, DAgger, and PPO."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from atlas.env.gridworld import CH_AGENT


class GridCNN(BaseFeaturesExtractor):
    """Baseline 2-layer CNN + Flatten extractor (kept for ablations and comparison)."""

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


class AgentReadoutVIN(BaseFeaturesExtractor):
    """Translation-equivariant residual CNN reading out features at the agent's cell.

    Inspired by Value Iteration Networks: residual 3x3 convolutions propagate goal,
    key, door, trap, and hazard information across the grid without memorizing absolute
    (row, col) wall positions, and transfer directly across grid sizes (10x10-16x16).
    """

    def __init__(
        self,
        observation_space: gym.Space[Any],
        features_dim: int = 64,
        channels: int = 32,
        n_layers: int = 6,
    ) -> None:
        super().__init__(observation_space, features_dim)
        shape = observation_space.shape
        if shape is None or len(shape) != 3:
            raise ValueError(f"AgentReadoutVIN expects (C, H, W) observation space, got {shape}")
        c = shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(c, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                )
                for _ in range(n_layers - 1)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 2, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        h = self.stem(observations)
        for blk in self.blocks:
            h = h + blk(h)
        agent_mask = observations[:, CH_AGENT : CH_AGENT + 1, :, :]
        agent_feat = (h * agent_mask).sum(dim=(2, 3))
        global_max = h.amax(dim=(2, 3))
        return self.head(torch.cat([agent_feat, global_max], dim=1))


EXTRACTOR_REGISTRY: dict[str, type[BaseFeaturesExtractor]] = {
    "flatten_cnn": GridCNN,
    "agent_vin": AgentReadoutVIN,
}


def default_policy_kwargs(
    arch: str = "agent_vin",
    features_dim: int = 64,
    hidden_dim: int = 64,
    channels: int = 32,
    n_layers: int = 6,
) -> dict[str, Any]:
    """Return SB3 policy_kwargs for the requested shared extractor architecture."""
    if arch not in EXTRACTOR_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'; choose from {sorted(EXTRACTOR_REGISTRY)}")
    ext_kwargs: dict[str, Any] = {"features_dim": features_dim}
    if arch == "agent_vin":
        ext_kwargs["channels"] = channels
        ext_kwargs["n_layers"] = n_layers
    return {
        "features_extractor_class": EXTRACTOR_REGISTRY[arch],
        "features_extractor_kwargs": ext_kwargs,
        "net_arch": {"pi": [hidden_dim], "vf": [hidden_dim]},
        "activation_fn": nn.ReLU,
    }


def build_ppo_model(
    env: gym.Env[Any, Any],
    *,
    arch: str = "agent_vin",
    seed: int = 0,
    features_dim: int = 64,
    hidden_dim: int = 64,
    channels: int = 32,
    n_layers: int = 6,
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
    """Instantiate an SB3 PPO model using the shared policy architecture."""
    return PPO(
        "MlpPolicy",
        env,
        policy_kwargs=default_policy_kwargs(
            arch=arch,
            features_dim=features_dim,
            hidden_dim=hidden_dim,
            channels=channels,
            n_layers=n_layers,
        ),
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
