"""Ensemble policy wrapper computing predictive uncertainty and abstention signals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from atlas.env.types import Action


@dataclass(frozen=True)
class UncertaintyEstimate:
    """Action distribution and uncertainty statistics for a single observation."""

    mean_probs: np.ndarray  # shape (A,)
    action: int
    max_prob: float
    predictive_entropy: float  # H[mean_p]
    expected_entropy: float  # mean_m H[p_m]
    mutual_info: float  # JS disagreement = H[mean_p] - mean_m H[p_m]
    vote_disagreement: float  # fraction of members NOT voting for majority argmax


def _entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0)
    return -np.sum(probs * np.log(clipped), axis=-1)


class PolicyEnsemble:
    """Loads M SB3 PPO policies and computes ensemble disagreement & entropy."""

    def __init__(self, models: Sequence[PPO], *, name: str = "ensemble") -> None:
        if len(models) < 2:
            raise ValueError("PolicyEnsemble requires at least 2 member policies.")
        self.models = list(models)
        self.name = name
        for m in self.models:
            m.policy.eval()

    @classmethod
    def from_checkpoints(
        cls,
        paths: Sequence[str | Path],
        *,
        name: str = "ensemble",
        device: str = "cpu",
    ) -> PolicyEnsemble:
        models = [PPO.load(str(p), device=device) for p in paths]
        return cls(models, name=name)

    def predict_probs_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        """Return member probabilities of shape (M, B, A)."""
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32)
        member_probs: list[np.ndarray] = []
        with torch.no_grad():
            for m in self.models:
                p = m.policy.get_distribution(obs_t).distribution.probs.cpu().numpy()
                member_probs.append(p)
        return np.stack(member_probs, axis=0)

    def estimate(self, obs: np.ndarray) -> UncertaintyEstimate:
        """Compute full uncertainty breakdown for a single (C, H, W) observation."""
        member_p = self.predict_probs_batch(obs[None, ...])[:, 0, :]  # (M, A)
        mean_p = member_p.mean(axis=0)
        act = int(np.argmax(mean_p))
        max_p = float(mean_p[act])
        pred_ent = float(_entropy(mean_p))
        exp_ent = float(_entropy(member_p).mean())
        mi = max(0.0, pred_ent - exp_ent)

        votes = np.argmax(member_p, axis=-1)
        majority = int(np.bincount(votes, minlength=len(Action)).argmax())
        vote_dis = float((votes != majority).mean())

        return UncertaintyEstimate(
            mean_probs=mean_p,
            action=act,
            max_prob=max_p,
            predictive_entropy=pred_ent,
            expected_entropy=exp_ent,
            mutual_info=mi,
            vote_disagreement=vote_dis,
        )

    def estimate_batch(self, obs_batch: np.ndarray) -> dict[str, np.ndarray]:
        """Vectorized uncertainty estimates over a batch (B, C, H, W)."""
        member_p = self.predict_probs_batch(obs_batch)  # (M, B, A)
        mean_p = member_p.mean(axis=0)  # (B, A)
        pred_ent = _entropy(mean_p)
        exp_ent = _entropy(member_p).mean(axis=0)
        mi = np.maximum(0.0, pred_ent - exp_ent)
        max_p = mean_p.max(axis=-1)
        actions = mean_p.argmax(axis=-1)

        votes = member_p.argmax(axis=-1)  # (M, B)
        agree_frac = (votes == actions[None, :]).mean(axis=0)
        return {
            "actions": actions,
            "max_prob": max_p,
            "predictive_entropy": pred_ent,
            "mutual_info": mi,
            "vote_disagreement": 1.0 - agree_frac,
        }
