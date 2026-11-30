"""CLI entrypoint for exporting a PyTorch model file to Torch-MLIR."""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    _this_dir = Path(__file__).resolve().parent
    _python_root = _this_dir.parent
    # Prevent python/TorchMLIR/torch.py from shadowing PyTorch's `torch` package.
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != _this_dir]
    if str(_python_root) not in sys.path:
        sys.path.insert(0, str(_python_root))
    __package__ = "TorchMLIR"

from .exporter import SUPPORTED_OUTPUT_TYPES, export_to_torch_mlir
from .loader import load_model_from_file, parse_dtype, parse_shape


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Export a PyTorch .py model file to Torch-MLIR and print it."
    )
    parser.add_argument(
        "model_path",
        type=Path,
        help="Path to the .py file defining the PyTorch model.",
    )
    parser.add_argument(
        "--model-class",
        default=None,
        help="Name of the nn.Module class or instance inside model_path.",
    )
    parser.add_argument(
        "--input-shape",
        action="append",
        dest="input_shapes",
        default=None,
        help=(
            "Comma-separated tensor shape for tracing (e.g. 1,3,224,224). "
            "Repeat for models with multiple inputs. Optional if the model "
            "file defines example_input / get_example_inputs()."
        ),
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        help="Element dtype for --input-shape dummy tensors (default: float32).",
    )
    parser.add_argument(
        "--output-type",
        choices=SUPPORTED_OUTPUT_TYPES,
        default="torch",
        help="Torch-MLIR output level (default: torch).",
    )
    parser.add_argument(
        "--extra-legal-op",
        action="append",
        dest="extra_legal_ops",
        default=None,
        help=(
            "Additional op name (e.g. aten.gelu) to preserve un-decomposed. "
            "Repeat to specify multiple ops."
        ),
    )
    parser.add_argument(
        "--func-name",
        default="main",
        help="Name of the emitted MLIR func.func symbol (default: main).",
    )
    parser.add_argument(
        "--print-graph",
        action="store_true",
        help="Print the intermediate PyTorch FX graph before MLIR lowering.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write the generated MLIR to this file instead of stdout.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments, export the model, and print Torch-MLIR to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        parsed_shapes = (
            [parse_shape(s) for s in args.input_shapes]
            if args.input_shapes
            else None
        )
        dtype = parse_dtype(args.dtype)

        model, example_inputs = load_model_from_file(
            args.model_path,
            model_class=args.model_class,
            input_shapes=parsed_shapes,
            dtype=dtype,
        )
        mlir_text = export_to_torch_mlir(
            model,
            example_inputs,
            output_type=args.output_type,
            extra_legal_ops=args.extra_legal_ops,
            func_name=args.func_name,
            enable_graph_printing=args.print_graph,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.output is not None:
        args.output.write_text(mlir_text, encoding="utf-8")
        print(f"Wrote Torch-MLIR to {args.output}", file=sys.stderr)
    else:
        print(mlir_text, end="" if mlir_text.endswith("\n") else "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())