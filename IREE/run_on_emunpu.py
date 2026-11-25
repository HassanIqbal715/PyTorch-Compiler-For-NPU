# ctypes bindings for libemunpu.so
import ctypes
from ctypes import c_char_p, c_int, c_uint32, c_uint64, c_void_p, POINTER
from dataclasses import dataclass
import re
import numpy as np

EMUNPU_OK = 0
EMUNPU_DT_FP32 = 0

lib = ctypes.CDLL("/home/michael/Repos/emunpu-sim/build/libemunpu.so")

lib.emunpu_device_create.argtypes = [c_uint64, POINTER(c_void_p)]
lib.emunpu_device_create.restype = c_int

lib.emunpu_device_destroy.argtypes = [c_void_p]
lib.emunpu_device_destroy.restype = None

lib.emunpu_device_num_cores.argtypes = [c_void_p]
lib.emunpu_device_num_cores.restype = c_uint32

lib.emunpu_device_alloc.argtypes = [
    c_void_p, c_int, c_uint32, POINTER(c_uint32), c_char_p, POINTER(c_uint32)
]
lib.emunpu_device_alloc.restype = c_int

lib.emunpu_device_free.argtypes = [c_void_p, c_uint32]
lib.emunpu_device_free.restype = c_int

lib.emunpu_device_upload.argtypes = [c_void_p, c_uint32, c_void_p, c_uint64]
lib.emunpu_device_upload.restype = c_int

lib.emunpu_device_download.argtypes = [c_void_p, c_uint32, c_void_p, c_uint64]
lib.emunpu_device_download.restype = c_int

lib.emunpu_gemm.argtypes = [
    c_void_p, c_void_p,                          # dev, stream
    c_uint32, c_uint32, c_uint32, c_uint32,      # c, a, b, bias
    c_uint32, c_uint32, c_uint32,                # M, N, K
    c_int, c_int,                                # transpose_b, fuse_relu
]
lib.emunpu_gemm.restype = c_int


def check(status: int, msg: str = "") -> None:
    if status != EMUNPU_OK:
        raise RuntimeError(f"emunpu error {status}: {msg}")
    
# weight parser
def parse_weights(mlir_text: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Returns:
      - resources: {resource_name: 1D float32 numpy array}
      - ssa_to_res: {"%cst_4": "torch_tensor_32_10_torch.float32", ...}
    """
    resources: dict[str, np.ndarray] = {}
    for name, hex_data in re.findall(r'([\w.]+):\s*"0x([0-9A-Fa-f]+)"', mlir_text):
        # First 8 hex chars (4 bytes) are MLIR's alignment header (0x04000000)
        raw_bytes = bytes.fromhex(hex_data[8:])
        resources[name] = np.frombuffer(raw_bytes, dtype=np.float32).copy()

    ssa_to_res: dict[str, str] = {}
    for ssa, res_name, shape_str in re.findall(
        r'(%cst(?:_\d+)?)\s*=\s*arith\.constant\s+dense_resource<([^>]+)>\s*:\s*tensor<([0-9x]+)xf32>',
        mlir_text,
    ):
        shape = tuple(int(d) for d in shape_str.split("x"))
        resources[res_name] = resources[res_name].reshape(shape)
        ssa_to_res[ssa] = res_name

    return resources, ssa_to_res

# linalg IR parser
@dataclass
class Layer:
    weight_name: str
    bias_name: str
    M: int
    N: int
    K: int
    fuse_relu: bool = False
def parse_layers(mlir_text: str, ssa_to_res: dict[str, str]) -> list[Layer]:
    # 1. Track linalg.transpose: %transposed* -> original weight SSA (%cst_*)
    transposed_from: dict[str, str] = {}
    for out_ssa, in_ssa in re.findall(
        r'(%[\w]+)\s*=\s*linalg\.transpose\s+ins\((%[\w]+)\s*:', mlir_text
    ):
        transposed_from[out_ssa] = in_ssa
    # 2. Find every linalg.matmul and record its output SSA -> Layer
    layers: list[Layer] = []
    ssa_to_layer: dict[str, Layer] = {}
    for out_ssa, lhs_ssa, rhs_ssa, m, k, n in re.findall(
        r'(%[\w]+)\s*=\s*linalg\.matmul\s+ins\((%[\w]+),\s*(%[\w]+)\s*:\s*tensor<(\d+)x(\d+)xf32>,\s*tensor<\d+x(\d+)xf32>\)',
        mlir_text,
    ):
        orig_w_ssa = transposed_from[rhs_ssa]
        layer = Layer(
            weight_name=ssa_to_res[orig_w_ssa],
            bias_name="",
            M=int(m), N=int(n), K=int(k),
        )
        layers.append(layer)
        ssa_to_layer[out_ssa] = layer
    # 3. Match bias add and ReLU linalg.generic blocks
    for out_ssa, ins_str, body in re.findall(
        r'(%[\w]+)\s*=\s*linalg\.generic\b[^\n]*ins\(([^)]+)\)[^\n]*\{(.*?)\}\s*->\s*tensor',
        mlir_text,
        flags=re.DOTALL,
    ):
        in_ssas = re.findall(r'%[\w]+', ins_str)
        if "arith.addf" in body and len(in_ssas) == 2 and in_ssas[0] in ssa_to_layer:
            layer = ssa_to_layer[in_ssas[0]]
            layer.bias_name = ssa_to_res[in_ssas[1]]
            ssa_to_layer[out_ssa] = layer
        elif "arith.cmpf ugt" in body and "arith.select" in body and in_ssas[0] in ssa_to_layer:
            layer = ssa_to_layer[in_ssas[0]]
            layer.fuse_relu = True
            ssa_to_layer[out_ssa] = layer
    return layers

# NPU Runner
def alloc_tensor(dev: c_void_p, shape: tuple[int, ...], name: str) -> int:
    c_shape = (c_uint32 * len(shape))(*shape)
    tid = c_uint32()
    check(
        lib.emunpu_device_alloc(
            dev, EMUNPU_DT_FP32, len(shape), c_shape, name.encode(), ctypes.byref(tid)
        ),
        f"alloc {name}",
    )
    return tid.value


def upload_tensor(dev: c_void_p, arr: np.ndarray, name: str) -> int:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    tid = alloc_tensor(dev, arr.shape, name)
    check(
        lib.emunpu_device_upload(dev, tid, arr.ctypes.data, arr.nbytes),
        f"upload {name}",
    )
    return tid


def download_tensor(dev: c_void_p, tid: int, shape: tuple[int, ...]) -> np.ndarray:
    out = np.empty(shape, dtype=np.float32)
    check(
        lib.emunpu_device_download(dev, tid, out.ctypes.data, out.nbytes),
        f"download tid={tid}",
    )
    return out


def main() -> None:
    with open("simple_mlp_linalg.mlir", "r") as f:
        mlir_text = f.read()

    resources, ssa_to_res = parse_weights(mlir_text)
    layers = parse_layers(mlir_text, ssa_to_res)
    print(f"Parsed {len(layers)} layers:")
    for i, layer in enumerate(layers):
        print(f"  Layer {i}: ({layer.M}x{layer.K}) @ ({layer.N}x{layer.K})^T + bias({layer.N}) relu={layer.fuse_relu}")

    dev = c_void_p()
    check(lib.emunpu_device_create(0, ctypes.byref(dev)), "device_create")
    allocated_ids: list[int] = []
    try:
        print(f"Booted emunpu device with {lib.emunpu_device_num_cores(dev)} cores")

        # Same 4x10 ones input as run.sh (--input="4x10xf32=1")
        x = np.ones((layers[0].M, layers[0].K), dtype=np.float32)
        cur_id = upload_tensor(dev, x, "input")
        allocated_ids.append(cur_id)

        for i, layer in enumerate(layers):
            w_id = upload_tensor(dev, resources[layer.weight_name], f"W{i}")
            b_id = upload_tensor(dev, resources[layer.bias_name], f"b{i}") if layer.bias_name else 0
            out_id = alloc_tensor(dev, (layer.M, layer.N), f"out{i}")
            allocated_ids.extend([tid for tid in (w_id, b_id, out_id) if tid])

            check(
                lib.emunpu_gemm(
                    dev,
                    None,
                    out_id,
                    cur_id,
                    w_id,
                    b_id,
                    layer.M,
                    layer.N,
                    layer.K,
                    1,                    # transpose_b=1 (PyTorch [N, K] layout)
                    int(layer.fuse_relu), # fuse_relu
                ),
                f"gemm layer {i}",
            )
            cur_id = out_id

        final_shape = (layers[-1].M, layers[-1].N)
        result = download_tensor(dev, cur_id, final_shape)
        print("\nemunpu output:")
        print(result)
    finally:
        for tid in allocated_ids:
            lib.emunpu_device_free(dev, tid)
        lib.emunpu_device_destroy(dev)


if __name__ == "__main__":
    main()