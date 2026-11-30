#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

uv run iree-compile \
  --compile-to=input \
  mlir/model_torch.mlir \
  -o mlir/model_linalg.mlir
