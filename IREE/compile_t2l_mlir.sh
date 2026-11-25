uv run iree-compile simple_mlp.mlir \
  --iree-input-type=torch \
  --compile-to=input \
  -o simple_mlp_linalg.mlir