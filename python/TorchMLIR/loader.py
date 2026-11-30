"""Utilities for loading a PyTorch model and example inputs from a .py file."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "f32": torch.float32,
    "float16": torch.float16,
    "f16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
    "f64": torch.float64,
    "int64": torch.int64,
    "i64": torch.int64,
    "int32": torch.int32,
    "i32": torch.int32,
    "int8": torch.int8,
    "i8": torch.int8,
    "uint8": torch.uint8,
    "ui8": torch.uint8,
    "bool": torch.bool,
}


def parse_dtype(dtype_str: str) -> torch.dtype:
    """Convert a string dtype name (e.g. 'float32' or 'f32') to a ``torch.dtype``."""
    key = dtype_str.strip().lower()
    if key not in _DTYPE_MAP:
        supported = ", ".join(sorted(_DTYPE_MAP))
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Supported: {supported}")
    return _DTYPE_MAP[key]


def parse_shape(shape_str: str) -> Tuple[int, ...]:
    """Parse a comma-separated shape string like '1,3,224,224' into a tuple."""
    parts = [p.strip() for p in shape_str.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid empty shape specification: '{shape_str}'")
    dims = tuple(int(p) for p in parts)
    if any(d <= 0 for d in dims):
        raise ValueError(f"All shape dimensions must be positive, got: {dims}")
    return dims


def _import_python_file(model_path: Path) -> ModuleType:
    """Dynamically import a Python file from ``model_path``."""
    resolved = model_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Model file not found: {resolved}")
    if resolved.suffix != ".py":
        raise ValueError(f"Expected a .py model file, got: {resolved}")

    module_name = f"_torch_mlir_user_model_{resolved.stem}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for: {resolved}")

    module = importlib.util.module_from_spec(spec)
    parent_dir = str(resolved.parent)
    added_to_path = parent_dir not in sys.path
    if added_to_path:
        sys.path.insert(0, parent_dir)

    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if added_to_path and parent_dir in sys.path:
            sys.path.remove(parent_dir)

    return module


def _extract_model(module: ModuleType, model_class: Optional[str]) -> nn.Module:
    """Locate or instantiate the target ``nn.Module`` in ``module``."""
    if model_class is not None:
        if not hasattr(module, model_class):
            raise ValueError(f"'{model_class}' not found in {module.__file__}")
        target = getattr(module, model_class)
        if isinstance(target, nn.Module):
            return target.eval()
        if isinstance(target, type) and issubclass(target, nn.Module):
            return target().eval()
        raise TypeError(f"'{model_class}' is not an nn.Module class or instance.")

    get_model_fn = getattr(module, "get_model", None)
    if callable(get_model_fn):
        model = get_model_fn()
        if not isinstance(model, nn.Module):
            raise TypeError("get_model() must return an nn.Module instance.")
        return model.eval()

    named_model = getattr(module, "model", None)
    if isinstance(named_model, nn.Module):
        return named_model.eval()

    for attr in vars(module).values():
        if isinstance(attr, nn.Module):
            return attr.eval()

    for attr in vars(module).values():
        if (
            isinstance(attr, type)
            and issubclass(attr, nn.Module)
            and attr is not nn.Module
            and attr.__module__ == module.__name__
        ):
            return attr().eval()

    raise ValueError(
        f"No nn.Module found in {module.__file__}. Define a get_model() function, "
        "a 'model' variable, or an nn.Module subclass."
    )


def _normalize_inputs(raw_inputs: Any) -> Tuple[Any, ...]:
    """Normalize a single tensor or sequence of inputs into a tuple."""
    if isinstance(raw_inputs, tuple):
        return raw_inputs
    if isinstance(raw_inputs, list):
        return tuple(raw_inputs)
    return (raw_inputs,)


def _make_dummy_tensor(shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Create a dummy tensor suitable for tracing ``shape`` and ``dtype``."""
    if dtype.is_floating_point or dtype.is_complex:
        return torch.randn(shape, dtype=dtype)
    return torch.zeros(shape, dtype=dtype)


def _extract_example_inputs(
    module: ModuleType,
    input_shapes: Optional[Sequence[Tuple[int, ...]]],
    dtype: torch.dtype,
) -> Tuple[Any, ...]:
    """Build example inputs from CLI shapes or look them up in ``module``."""
    if input_shapes:
        return tuple(_make_dummy_tensor(shape, dtype) for shape in input_shapes)

    for fn_name in ("get_example_inputs", "get_example_input"):
        fn = getattr(module, fn_name, None)
        if callable(fn):
            return _normalize_inputs(fn())

    for var_name in ("example_inputs", "example_input"):
        val = getattr(module, var_name, None)
        if val is not None:
            return _normalize_inputs(val)

    raise ValueError(
        f"No example inputs found in {module.__file__}. Either define "
        "get_example_inputs() / example_input in the file or pass --input-shape."
    )


def load_model_from_file(
    model_path: Path,
    *,
    model_class: Optional[str] = None,
    input_shapes: Optional[Sequence[Tuple[int, ...]]] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[nn.Module, Tuple[Any, ...]]:
    """Load an eval-mode ``nn.Module`` and example inputs from ``model_path``."""
    module = _import_python_file(model_path)
    model = _extract_model(module, model_class)
    example_inputs = _extract_example_inputs(module, input_shapes, dtype)
    return model, example_inputs