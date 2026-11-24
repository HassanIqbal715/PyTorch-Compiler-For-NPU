"""Torch-MLIR export wrapper around ``torch_mlir.fx``."""

from typing import Any, Iterable, List, Optional, Tuple

import torch.nn as nn
from torch_mlir import fx

from .legal_ops import get_backend_legal_ops

SUPPORTED_OUTPUT_TYPES = ("torch", "raw")


def export_to_torch_mlir(
    model: nn.Module,
    example_inputs: Tuple[Any, ...],
    *,
    output_type: str = "torch",
    backend_legal_ops: Optional[List[str]] = None,
    extra_legal_ops: Optional[Iterable[str]] = None,
    func_name: str = "main",
    enable_graph_printing: bool = False,
) -> str:
    """Export ``model`` to Torch-MLIR and return its textual IR.

    Args:
        model: Evaluated ``nn.Module`` to trace and import.
        example_inputs: Positional tensor inputs matching ``model.forward``.
        output_type: Torch-MLIR output level (``"torch"`` or ``"raw"``).
        backend_legal_ops: Explicit list of ops to preserve un-decomposed.
            Defaults to the registry in ``legal_ops.py`` (plus ``extra_legal_ops``).
        extra_legal_ops: Additional op names appended when using the default
            registry.
        func_name: Name of the emitted MLIR ``func.func`` symbol.
        enable_graph_printing: If True, prints the intermediate PyTorch FX graph.
    """
    normalized_type = output_type.strip().lower()
    if normalized_type not in SUPPORTED_OUTPUT_TYPES:
        supported = ", ".join(SUPPORTED_OUTPUT_TYPES)
        raise ValueError(
            f"Unsupported output_type '{output_type}'. Choose from: {supported}"
        )

    if not example_inputs:
        raise ValueError("example_inputs must contain at least one input tensor.")

    if backend_legal_ops is None:
        legal_ops = get_backend_legal_ops(extra_ops=extra_legal_ops)
    else:
        legal_ops = list(backend_legal_ops)

    mlir_module = fx.export_and_import(
        model,
        *example_inputs,
        output_type=normalized_type,
        backend_legal_ops=legal_ops or None,
        func_name=func_name,
        enable_graph_printing=enable_graph_printing,
    )
    return str(mlir_module)