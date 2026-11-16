"""Torch-MLIR export wrapper around ``torch_mlir.fx``."""

from typing import Any, List, Optional, Tuple

import torch.nn as nn


def export_to_torch_mlir(
    model: nn.Module,
    example_inputs: Tuple[Any, ...],
    *,
    output_type: str = "torch",
    backend_legal_ops: Optional[List[str]] = None,
    enable_graph_printing: bool = False,
) -> str:
    """Export ``model`` to MLIR and return its textual representation."""
    raise NotImplementedError("export_to_torch_mlir is not implemented yet.")
