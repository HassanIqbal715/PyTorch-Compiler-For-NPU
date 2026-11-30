#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

uv run iree-run-module \
  --device=local-sync \
  --module=mlir/model_cpu.vmfb \
  --function=main \
  --input=@data/A.npy \
  --input=@data/B.npy \
  --expected_output=@data/expected.npy \
  --expected_f32_threshold=1e-5
