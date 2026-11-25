uv run iree-run-module \
  --module=model_cuda.vmfb \
  --device=cuda \
  --function=main \
  --input="4x10xf32=1"