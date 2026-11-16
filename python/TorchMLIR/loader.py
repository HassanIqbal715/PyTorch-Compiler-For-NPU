"""Utilities for loading a PyTorch model and example inputs from a .py file."""

from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def load_model_from_file(
    model_path: Path,
    *,
    model_class: Optional[str] = None,
    input_shapes: Optional[Sequence[Tuple[int, ...]]] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[nn.Module, Tuple[Any, ...]]:
    """Load an eval-mode ``nn.Module`` and example inputs from ``model_path``."""
    raise NotImplementedError("load_model_from_file is not implemented yet.")
