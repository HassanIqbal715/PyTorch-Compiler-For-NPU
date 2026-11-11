#ifndef MIDDLEEND_DIALECTS_NPU_OPS
#define MIDDLEEND_DIALECTS_NPU_OPS

include "Middleend/Dialects/NPUDialect.td"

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
      %result_tensor = "npu.matmul"(%matrix_A : tensor<16x32xf32>, %matrix_B : tensor<32x16xf32>, %output : tensor<16x16xf32>) -> tensor<16x16xf32>
    ```

    After Bufferization
    ``` mlir
      "npu.matmul"(%matrix_A : memref<16x32xf32>, %matrix_B : memref<32x16xf32>, %output : memref<16x16xf32>) -> ()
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

  // TODO: Add verifier
  // let hasVerifier = 1;
}

def ReluOp : NPU_Op<"relu", [Pure]> {
  let summary = "RELU activation function";
  let description = [{
    Maps onto NPU's built-in RELU instruction.

    ********************
    Params: %input : NPU_Tensor
    Results: %result : NPU_Tensor

    ********************
    Example
    ``` mlir
      %result = npu.relu(%input : tensor<16x32xf32>) -> tensor<16x32xf32>
    ```
  }];

  // Takes an input tensor of type NPU_Tensor
  let arguments = (ins NPU_Tensor:$input);
  let results = (outs NPU_Tensor:$result);

  // TODO: Add verifier
  // let hasVerifier = 1;
}

def TransposeOp : NPU_Op<"transpose", [
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Transpose transformation function";

  let description = [{
    Maps onto NPU's built-in transpose instruction.

    ********************
    Params: %input : NPU_AnyType, %output : NPU_AnyType
    Results: %result : NPU_Tensor

    ********************
    Example
    ```mlir
      %result = "npu.transpose"(%input : tensor<16x32xf32>, %output : tensor<32x16xf32>) -> tensor<32x16xf32>
    ```

    After bufferization
    ```mlir
      %result = "npu.transpose"(%input : memref<16x32xf32>, %output : memref<32x16xf32>) -> ()
    ```
  }];

  let arguments = (ins NPU_AnyType:$input, NPU_AnyType:$output);
  let results = (outs Variadic<NPU_Tensor>:$result);

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return ::mlir::MutableOperandRange(
        getOperation(), 1, 1);
    }
  }];

  // TODO: Add verifier
  // let hasVerifier = 1;
}

#endif // MIDDLEEND_DIALECTS_NPU_OPS
