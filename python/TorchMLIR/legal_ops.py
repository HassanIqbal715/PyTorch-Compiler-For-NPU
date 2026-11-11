"""Registry of Torch operations preserved without decomposition.

Operations listed here are passed to Torch-MLIR's ``backend_legal_ops`` so
they remain as single ``torch.aten.*`` ops (e.g., ``torch.aten.leaky_relu``)
instead of being decomposed into lower-level primitives.
"""

from typing import Iterable, List, Optional

# Add operation names in "<namespace>.<op>" (or "<namespace>.<op>.<overload>")
# format without the "torch." prefix.
#
# Example:
#   "aten.leaky_relu" -> preserves torch.aten.leaky_relu instead of
#                        decomposing it into maximum/minimum/mul/add.
BACKEND_LEGAL_OPS: List[str] = [
    "aten.leaky_relu",
]


def _normalize_op_name(op_name: str) -> str:
    """Strip whitespace and any leading 'torch.' prefix expected to be omitted."""
    cleaned = op_name.strip()
    if cleaned.startswith("torch."):
        cleaned = cleaned[len("torch.") :]
    return cleaned


def get_backend_legal_ops(extra_ops: Optional[Iterable[str]] = None) -> List[str]:
    """Return the deduplicated list of ops to keep un-decomposed during export."""
    seen: set[str] = set()
    ops: List[str] = []

    for source in (BACKEND_LEGAL_OPS, extra_ops or ()):
        for raw_op in source:
            op = _normalize_op_name(raw_op)
            if op and op not in seen:
                seen.add(op)
                ops.append(op)

    return ops