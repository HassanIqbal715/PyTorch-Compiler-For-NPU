import torch
import torch.nn as nn
import iree.turbine.aot as aot

# 1. Define the MLP architecture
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


# 2. Initialize model and dummy input
model = MLP(input_dim=10, hidden_dim=32, output_dim=3)
model.eval()

sample_input = torch.randn(4, 10)  # Batch of 4 samples, 10 features each

iree_export = aot.export(model, sample_input)
iree_export.print_readable()
iree_export.save_mlir("simple_mlp.mlir")

# if want to use pytorch export specific stuff
# texport = torch.export.export(model, (sample_input, ))
# aot.export(texport)
