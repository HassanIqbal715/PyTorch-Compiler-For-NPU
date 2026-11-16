"""CLI entrypoint for exporting a PyTorch model file to Torch-MLIR."""

import sys
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments, export the model, and print Torch-MLIR to stdout."""
    raise NotImplementedError("CLI main is not implemented yet.")


if __name__ == "__main__":
    sys.exit(main())
