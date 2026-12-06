#map = affine_map<(d0, d1) -> (d0, d1)>
module @module {
  stream.executable private @emunpu_exec {
    stream.executable.export public @emunpu_matmul_f32 workgroups() -> (index, index, index) {
      %c1 = arith.constant 1 : index
      stream.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func private @emunpu_matmul_f32_call(memref<f32>, index, memref<f32>, index, memref<f32>, index, index, index, index) attributes {llvm.bareptr = true}
      func.func @emunpu_matmul_f32(%arg0: !stream.binding, %arg1: !stream.binding, %arg2: !stream.binding, %arg3: index, %arg4: index, %arg5: index) {
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> memref<?x?xf32>{%arg3, %arg5}
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> memref<?x?xf32>{%arg5, %arg4}
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> memref<?x?xf32>{%arg3, %arg4}
        %base_buffer, %offset, %sizes:2, %strides:2 = iree_codegen.extract_strided_metadata %0 : memref<?x?xf32> -> memref<f32>, index, index, index, index, index
        %base_buffer_0, %offset_1, %sizes_2:2, %strides_3:2 = iree_codegen.extract_strided_metadata %1 : memref<?x?xf32> -> memref<f32>, index, index, index, index, index
        %base_buffer_4, %offset_5, %sizes_6:2, %strides_7:2 = iree_codegen.extract_strided_metadata %2 : memref<?x?xf32> -> memref<f32>, index, index, index, index, index
        call @emunpu_matmul_f32_call(%base_buffer, %offset, %base_buffer_0, %offset_1, %base_buffer_4, %offset_5, %arg3, %arg4, %arg5) : (memref<f32>, index, memref<f32>, index, memref<f32>, index, index, index, index) -> ()
        return
      }
    }
  }
  util.func public @main$async(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.fence, %arg3: !hal.fence) -> !hal.buffer_view attributes {inlining_policy = #util.inline.never, iree.abi.model = "coarse-fences", iree.abi.stub} {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %0 = hal.tensor.import wait(%arg2) => %arg0 : !hal.buffer_view -> tensor<64x128xf32>
    %1 = hal.tensor.import wait(%arg2) => %arg1 : !hal.buffer_view -> tensor<128x32xf32>
    %2 = tensor.empty() : tensor<64x32xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<64x32xf32>) -> tensor<64x32xf32>
    %c64 = arith.constant 64 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %4 = flow.dispatch @emunpu_exec::@emunpu_matmul_f32(%0, %1, %3, %c64, %c32, %c128)
    : (tensor<64x128xf32>, tensor<128x32xf32>, tensor<64x32xf32>, index, index, index) -> %3
    %5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<64x32xf32>) outs(%2 : tensor<64x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %8 = arith.addf %in, %cst_0 : f32
      linalg.yield %8 : f32
    } -> tensor<64x32xf32>
    %6 = hal.tensor.barrier join(%5 : tensor<64x32xf32>) => %arg3 : !hal.fence
    %7 = hal.tensor.export %6 : tensor<64x32xf32> -> !hal.buffer_view
    util.return %7 : !hal.buffer_view
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub} {
    %0 = util.null : !hal.fence
    %c-1_i32 = arith.constant -1 : i32
    %c0 = arith.constant 0 : index
    %device_0 = hal.devices.get %c0 : !hal.device
    %fence = hal.fence.create device(%device_0 : !hal.device) flags("None") : !hal.fence
    %1 = util.call @main$async(%arg0, %arg1, %0, %fence) : (!hal.buffer_view, !hal.buffer_view, !hal.fence, !hal.fence) -> !hal.buffer_view
    %status = hal.fence.await until([%fence]) timeout_millis(%c-1_i32) flags("None") : i32
    util.return %1 : !hal.buffer_view
  }
}
