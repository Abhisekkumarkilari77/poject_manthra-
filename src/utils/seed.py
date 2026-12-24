"""Global deterministic seeding utilities."""

import random
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional until torch is installed
    torch = None


def set_seed(seed: int = 42) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
