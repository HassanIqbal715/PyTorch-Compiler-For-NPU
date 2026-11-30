import torch
from pathlib import Path 
import numpy as np
import iree.turbine.aot as aot

class MatmulAdd(torch.nn.Module):
    def forward(self, a, b):
        return (a @ b) + 1.0

torch.manual_seed(0)

A = torch.randn(64, 128, dtype=torch.float32)
B = torch.randn(128, 32, dtype=torch.float32)

model = MatmulAdd()

with torch.no_grad():
    y = model(A, B)

print(f"The output shape is {y.shape} with dtype {y.dtype}")

ROOT = Path(__file__).resolve().parent.parent # npu-opt/
Path(ROOT/"data").mkdir(exist_ok=True)
Path(ROOT/"mlir").mkdir(exist_ok=True)

np.save("data/A.npy", A.numpy())
np.save("data/B.npy", B.numpy())
np.save("data/expected.npy", y.numpy())

exported = aot.export(model, args=(A, B))
exported.save_mlir("mlir/model_torch.mlir")

print("Saved input and expected tensors to data/ and the exported model to mlir/")