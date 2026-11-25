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

  // TODO: Add verifier
  // let hasVerifier = 1;
}

def ActOp : NPU_Op<"act", [
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Activation function";
  let description = [{
    Maps onto NPU's built-in Activation instruction.

    ********************
    Params: %input : NPU_AnyType, %output : NPU_AnyType
    Attributes: %act_type : StrAttr
    Results: %result : NPU_Tensor

    ********************
    Example
    ``` mlir
      %result = "npu.act"(%input, %output) <{act_type = "relu"}> : (tensor<16x32xf32>, tensor<16x32xf32>) -> tensor<16x32xf32>
    ```

    After Bufferization
    ``` mlir
      "npu.act"(%input, %output) <{act_type = "relu"}> : (memref<16x32xf32>, memref<16x32xf32>) -> ()
    ```
  }];

  // Takes an input tensor of type NPU_Tensor
  let arguments = (ins 
    NPU_AnyType:$input, 
    NPU_AnyType:$output, 
    StrAttr:$act_type,
    OptionalAttr<F32Attr>:$alpha,
    OptionalAttr<F32Attr>:$beta
  );

  let results = (outs Variadic<NPU_Tensor>:$result);

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return ::mlir::MutableOperandRange(
        getOperation(), 1, 1);
    }
  }];

  let builders = [
    OpBuilder<(ins
      "::mlir::TypeRange":$resultTypes,
      "::mlir::Value":$input,
      "::mlir::Value":$output,
      "::llvm::StringRef":$actType
    ), [{
      $_state.addTypes(resultTypes);
      $_state.addOperands({input, output});

      $_state.addAttribute(
          "act_type",
          $_builder.getStringAttr(actType)
      );
    }]>,

    OpBuilder<(ins
      "::mlir::TypeRange":$resultTypes,
      "::mlir::Value":$input,
      "::mlir::Value":$output,
      "::llvm::StringRef":$actType,
      "::mlir::FloatAttr":$alpha
    ), [{
      $_state.addTypes(resultTypes);
      $_state.addOperands({input, output});

      $_state.addAttribute(
          "act_type",
          $_builder.getStringAttr(actType)
      );

      $_state.addAttribute("alpha", alpha);
    }]>,

    OpBuilder<(ins
      "::mlir::TypeRange":$resultTypes,
      "::mlir::Value":$input,
      "::mlir::Value":$output,
      "::llvm::StringRef":$actType,
      "::mlir::FloatAttr":$alpha,
      "::mlir::FloatAttr":$beta
    ), [{
      $_state.addTypes(resultTypes);
      $_state.addOperands({input, output});

      $_state.addAttribute(
          "act_type",
          $_builder.getStringAttr(actType)
      );

      $_state.addAttribute("alpha", alpha);
      $_state.addAttribute("beta", beta);
    }]>
  ];

  let skipDefaultBuilders = 1;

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
      %result = "npu.transpose"(%input, %output) : (tensor<16x32xf32>, tensor<32x16xf32>) -> tensor<32x16xf32>
    ```

    After bufferization
    ```mlir
      "npu.transpose"(%input, %output) : (memref<16x32xf32>, memref<32x16xf32>) -> ()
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
