#ifndef NPUOPT_NPU_OPS
#define NPUOPT_NPU_OPS

include "NPUDialect.td"

def MatmulOp : NPU_Op<"matmul", [
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "matmul function";

  let description = [{
    Maps onto NPU's built-in Matrix Multiplication instruction.

    ********************
    Params: %matrix_A : NPU_AnyType, %matrix_B : NPU_AnyType, %output : NPU_AnyType
    Results: %result_tensor : NPU_Tensor

    ********************
    Example
    ``` mlir
      %result_tensor = "npu.matmul"(%matrix_A, %matrix_B, %output) : (tensor<16x32xf32>, tensor<32x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    ```

    After Bufferization
    ``` mlir
      "npu.matmul"(%matrix_A, %matrix_B, %output) : (memref<16x32xf32>, memref<32x16xf32>, memref<16x16xf32>) -> ()
    ```
  }];

  let arguments = (ins NPU_AnyType:$matrix_A, NPU_AnyType:$matrix_B, NPU_AnyType:$output);
  let results = (outs Variadic<NPU_Tensor>:$result_tensor);

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return ::mlir::MutableOperandRange(
        getOperation(), 2, 1);
    }
  }];

  let hasVerifier = 1;
}

#endif // NPUOPT_NPU_OPS
