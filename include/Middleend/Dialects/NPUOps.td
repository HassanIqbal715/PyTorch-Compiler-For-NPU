#ifndef MIDDLEEND_DIALECTS_NPU_OPS
#define MIDDLEEND_DIALECTS_NPU_OPS

include "Middleend/Dialects/NPUDialect.td"

def ReluOp : NPU_Op<"relu", [Pure]> {
  let summary = "RELU activation function";
  let description = [{
    Maps onto NPU's built-in RELU instruction.

    ********************
    Params: %input : NPU_Tensor
    Results: 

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

#endif // MIDDLEEND_DIALECTS_NPU_OPS
