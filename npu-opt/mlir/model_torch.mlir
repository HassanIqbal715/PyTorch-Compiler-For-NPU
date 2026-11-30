module @module {
  func.func @main(%arg0: !torch.vtensor<[64,128],f32>, %arg1: !torch.vtensor<[128,32],f32>) -> !torch.vtensor<[64,32],f32> attributes {torch.assume_strict_symbolic_shapes} {
    %0 = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[64,128],f32>, !torch.vtensor<[128,32],f32> -> !torch.vtensor<[64,32],f32>
    %float1.000000e00 = torch.constant.float 1.000000e+00
    %int1 = torch.constant.int 1
    %1 = torch.aten.add.Scalar %0, %float1.000000e00, %int1 : !torch.vtensor<[64,32],f32>, !torch.float, !torch.int -> !torch.vtensor<[64,32],f32>
    return %1 : !torch.vtensor<[64,32],f32>
  }
}
