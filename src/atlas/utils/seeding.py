"""Deterministic seeding helpers across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int, seed_torch: bool = True) -> np.random.Generator:
    """Seed Python random, NumPy (legacy + Generator), and optionally PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if seed_torch:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            if torch.backends.mps.is_available():
                torch.mps.manual_seed(seed)
        except Exception:
            pass

    return np.random.default_rng(seed)


def derive_seed(base_seed: int, *tags: int | str) -> int:
    """Deterministically derive a 32-bit unsigned seed from a base seed and tags."""
    import hashlib

    payload = ":".join([str(base_seed), *(str(t) for t in tags)]).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)
