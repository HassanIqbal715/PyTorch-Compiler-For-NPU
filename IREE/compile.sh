#!/usr/bin/env bash
set -euo pipefail
uv run iree-compile simple_mlp.mlir -o model_cuda.vmfb \
  --iree-input-type=torch \
  --iree-hal-target-device=cuda \
  --iree-cuda-target=sm_86