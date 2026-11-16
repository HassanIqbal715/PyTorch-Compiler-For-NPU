"""Registry of Torch operations preserved without decomposition.

Operations listed here are passed to Torch-MLIR's ``backend_legal_ops`` so
they remain as ``torch.aten.*`` ops in the emitted MLIR instead of being
decomposed into lower-level primitives.
"""

from typing import List

# Add operation names in "<namespace>.<op>" format (without the "torch." prefix),
# e.g., "aten.leaky_relu".
BACKEND_LEGAL_OPS: List[str] = []


def get_backend_legal_ops(extra_ops: List[str] | None = None) -> List[str]:
    """Return the list of ops to keep un-decomposed during Torch-MLIR export."""
    raise NotImplementedError("get_backend_legal_ops is not implemented yet.")
