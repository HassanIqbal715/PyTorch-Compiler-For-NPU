"""Compare PyTorch (CPU) and IREE-compiled (llvm-cpu) outputs on identical MLP weights."""

from pathlib import Path
import tempfile

import iree.runtime as ireert
import iree.turbine.aot as aot
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    # 1. Seed weights and build the same MLP architecture as simple_mlp.py
    torch.manual_seed(0)
    model = MLP(input_dim=10, hidden_dim=32, output_dim=3).eval()

    # Fixed CPU input (matches the 4x10xf32=1 input used in run.sh)
    x = torch.ones(4, 10, dtype=torch.float32)

    # 2. Run PyTorch (CPython CPU) reference forward pass
    with torch.no_grad():
        torch_out = model(x)

    # 3. Export with iree-turbine, compile for llvm-cpu, and run on local-task
    export_output = aot.export(model, x)
    with tempfile.TemporaryDirectory() as tmpdir:
        vmfb_path = Path(tmpdir) / "compare_cpu.vmfb"
        export_output.compile(save_to=vmfb_path, target_backends="llvm-cpu")

        vm_module = ireert.load_vm_flatbuffer_file(str(vmfb_path), driver="local-task")
        iree_result = vm_module.main(x.numpy())
        iree_out = torch.from_numpy(iree_result.to_host().copy())

    # 4. Compare outputs
    max_abs_diff = (torch_out - iree_out).abs().max().item()
    matches = torch.allclose(torch_out, iree_out, atol=1e-5, rtol=1e-5)

    print("PyTorch (CPU) output:")
    print(torch_out)
    print("\nIREE (llvm-cpu / local-task) output:")
    print(iree_out)
    print(f"\nMax absolute difference: {max_abs_diff:.3e}")
    print(f"Outputs match (atol=1e-5): {matches}")


if __name__ == "__main__":
    main()
