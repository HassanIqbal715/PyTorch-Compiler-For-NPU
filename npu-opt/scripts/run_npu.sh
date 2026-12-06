#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

IREE_EMUNPU_TRACE=1 IREE_EMUNPU_VIZ=/tmp/emunpu.events uv run iree-run-module \
  --device=local-sync \
  --module=mlir/model_npu.vmfb \
  --function=main \
  --input=@data/A.npy \
  --input=@data/B.npy \
  --expected_output=@data/expected.npy \
  --expected_f32_threshold=1e-5 \
  --executable_plugin=plugin/build/libemunpu_plugin.so
