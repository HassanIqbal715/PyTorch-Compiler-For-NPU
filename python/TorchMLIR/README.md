# TorchMLIR Frontend (`python/TorchMLIR`)

PyTorch-to-Torch-MLIR frontend exporter for **PyTorch-Compiler-For-NPU**.  
It dynamically loads a PyTorch `.py` model file, traces it with `torch_mlir.fx`, preserves configured ops without decomposition, and prints valid Torch-dialect MLIR (`!torch.vtensor<...>`, `torch.aten.*`) to `stdout` (or writes it to a `.mlir` file) for downstream middleend lowering.

---

## Prerequisites

- Python environment with **PyTorch** and **Torch-MLIR** (`torch_mlir.fx`) installed (for example, `~/mlir_env/bin/python` in WSL).

---

## Directory Structure

```text
python/TorchMLIR/
├── __init__.py     # Re-exports public API symbols
├── legal_ops.py    # Expandable registry of ops kept un-decomposed (BACKEND_LEGAL_OPS)
├── loader.py       # Dynamic .py model loader and example-input builder/extractor
├── exporter.py     # Wrapper around torch_mlir.fx.export_and_import
├── torch.py        # CLI entrypoint (prints Torch-MLIR to stdout or -o file)
└── README.md       # This documentation
```

---

## Features

- **Flexible `.py` Model Discovery (`loader.py`)**
  Automatically locates an `nn.Module` (and switches it to `.eval()`) using the following priority order:
  1. Explicit `--model-class <Name>` (supports either a class or an already-instantiated `nn.Module` variable)
  2. A `get_model()` factory function returning an `nn.Module`
  3. A module-level `model` variable
  4. The first `nn.Module` instance found in the file
  5. The first `nn.Module` subclass defined in the file (instantiated with no arguments)
  - Temporarily adds the model file's parent directory to `sys.path` during import so sibling helper modules import cleanly.

- **Two Ways to Supply Tracing Inputs (`loader.py`)**
  `torch.export` / `torch_mlir.fx` requires example tensor shapes and dtypes to trace `forward()` into ranked `!torch.vtensor` IR:
  - **Via CLI flags:** `--input-shape` (repeatable for multi-input models) and `--dtype` (generates `torch.randn` for floating/complex types, `torch.zeros` for integer/bool types).
  - **In the `.py` file:** `get_example_inputs()`, `get_example_input()`, `example_inputs`, or `example_input`.

- **Expandable Un-decomposed Op Registry (`legal_ops.py`)**
  Ops in `BACKEND_LEGAL_OPS` are forwarded to `torch_mlir.fx.export_and_import(..., backend_legal_ops=...)`, preventing both PyTorch FX decompositions and Torch-MLIR's backend pipeline from breaking them down into primitive ops.
  - Preconfigured with `"aten.leaky_relu"` so `nn.LeakyReLU` emits `torch.aten.leaky_relu` instead of `maximum`/`minimum`/`mul`/`add`.
  - Supports ad-hoc additions via `--extra-legal-op` (automatically strips any accidental `"torch."` prefix and deduplicates).

- **Torch & Raw Export Modes (`exporter.py`)**
  - `torch` *(default)*: Emits Torch Backend IR (`!torch.vtensor<...>`) expected by the C++ middleend passes.
  - `raw`: Emits pre-pipeline FX import IR for debugging.

- **Clean CLI & Anti-Shadowing Bootstrap (`torch.py`)**
  - Prints only MLIR to `stdout` (and errors to `stderr` with exit code `1`).
  - Safe to run directly as `python python/TorchMLIR/torch.py ...` without `torch.py` shadowing PyTorch's own `torch` package, or as a module via `python -m TorchMLIR.torch ...`.

---

## CLI Reference

```bash
~/mlir_env/bin/python python/TorchMLIR/torch.py <model_path> [options]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `model_path` | *(required)* | Path to the `.py` file defining the PyTorch model. |
| `--model-class <NAME>` | `None` | Name of the `nn.Module` class or instance inside `model_path`. |
| `--input-shape <DIMS>` | `None` | Comma-separated shape for a dummy input tensor (e.g., `1,3,224,224`). Repeat for multiple inputs. Optional if the file defines example inputs. |
| `--dtype <DTYPE>` | `float32` | Element dtype for `--input-shape` tensors. Supported: `float32`/`f32`, `float16`/`f16`, `bfloat16`/`bf16`, `float64`/`f64`, `int64`/`i64`, `int32`/`i32`, `int8`/`i8`, `uint8`/`ui8`, `bool`. |
| `--output-type <TYPE>` | `torch` | Export level: `torch` or `raw`. |
| `--extra-legal-op <OP>` | `None` | Additional op to preserve un-decomposed (e.g., `aten.gelu`). Repeatable. |
| `--func-name <NAME>` | `main` | Name of the emitted MLIR `func.func` symbol. |
| `--print-graph` | `False` | Print the intermediate PyTorch FX graph before MLIR lowering. |
| `-o, --output <PATH>` | `None` | Write the emitted MLIR to `<PATH>` instead of `stdout`. |

---

## Usage Examples

### 1. Bare `nn.Module` file (provide `--input-shape`)

Given `my_model.py`:
```python
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.act(self.fc(x))
```

Export and print Torch-MLIR to the terminal:
```bash
~/mlir_env/bin/python python/TorchMLIR/torch.py my_model.py --input-shape 1,4
```

### 2. Model file with built-in example inputs

Given `cnn_model.py` defining `get_model()` and `get_example_inputs()` (or `model` and `example_input`):
```bash
~/mlir_env/bin/python python/TorchMLIR/torch.py cnn_model.py
```

### 3. Multi-input model via CLI shapes

```bash
~/mlir_env/bin/python python/TorchMLIR/torch.py two_input_model.py \
  --input-shape 1,4 \
  --input-shape 1,4
```

### 4. Selecting a specific class, custom function name, and saving to `.mlir`

```bash
~/mlir_env/bin/python python/TorchMLIR/torch.py models.py \
  --model-class NetB \
  --input-shape 2,6 \
  --func-name forward_pass \
  -o net_b.mlir
```

### 5. Integer-input model (e.g., `nn.Embedding`)

```bash
~/mlir_env/bin/python python/TorchMLIR/torch.py embed_model.py \
  --input-shape 2,3 \
  --dtype i64
```

### 6. Testing extra un-decomposed ops or inspecting raw IR

```bash
# Preserve aten.gelu for this run without editing legal_ops.py
~/mlir_env/bin/python python/TorchMLIR/torch.py gelu_model.py \
  --input-shape 1,4 \
  --extra-legal-op aten.gelu

# Inspect pre-pipeline FX IR
~/mlir_env/bin/python python/TorchMLIR/torch.py my_model.py \
  --input-shape 1,4 \
  --output-type raw
```

### 7. Running as a Python module

```bash
PYTHONPATH=python ~/mlir_env/bin/python -m TorchMLIR.torch my_model.py --input-shape 1,4
```

---

## Extending `BACKEND_LEGAL_OPS`

To permanently keep additional operations un-decomposed, add them to `BACKEND_LEGAL_OPS` in `legal_ops.py` using `<namespace>.<op>` format (without the `torch.` prefix):

```python
BACKEND_LEGAL_OPS: List[str] = [
    "aten.leaky_relu",
    "aten.gelu",
]
```

*(If a PyTorch op decomposes via a specific overload, include the overload suffix if needed, e.g., `aten.<op>.<overload>`.)*

---

## Python API Usage

You can also import the package directly from Python (with `python/` on `PYTHONPATH`):

```python
from pathlib import Path
from TorchMLIR import export_to_torch_mlir, load_model_from_file

model, example_inputs = load_model_from_file(
    Path("my_model.py"),
    input_shapes=[(1, 4)],
)
mlir_text = export_to_torch_mlir(model, example_inputs)
print(mlir_text)
```
