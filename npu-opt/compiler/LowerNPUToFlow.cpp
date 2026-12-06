#include "Kernels.h"
#include "NPUDialect.h"
#include "NPUOps.h"
#include "Passes.h"

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgDialect.h"
#include "mlir/Dialect/Tensor/IR/TensorDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Casting.h"

#include <iree/compiler/Dialect/Flow/IR/FlowDialect.h>
#include <iree/compiler/Dialect/Util/IR/UtilOps.h>
#include <llvm/Support/LogicalResult.h>
#include <math.h>
#include <memory>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypeInterfaces.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Value.h>
#include <utility>

using namespace mlir;

/* ==== Conversion Patterns ==== */
namespace {
struct MatmulOpLowering : OpConversionPattern<npu::MatmulOp> {
  using OpConversionPattern<npu::MatmulOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(npu::MatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto A = adaptor.getMatrix_A();
    auto B = adaptor.getMatrix_B();
    auto C = adaptor.getOutput();

    auto executableOp = compiler::insertEmuNpuExec(op, rewriter);
    if (!executableOp) {
      return op->emitError("Could not insert emunpu_exec");
    }
    if (!compiler::insertEmuNpuMatmulF32(executableOp, rewriter)) {
      return op->emitError("Could not insert emunpu_matmul_f32");
    }

    auto M = llvm::cast<RankedTensorType>(A.getType()).getShape()[0];
    auto N = llvm::cast<RankedTensorType>(B.getType()).getShape()[1];
    auto K = llvm::cast<RankedTensorType>(A.getType()).getShape()[1];

    auto cstM = arith::ConstantIndexOp::create(rewriter, op.getLoc(), M);
    auto cstN = arith::ConstantIndexOp::create(rewriter, op.getLoc(), N);
    auto cstK = arith::ConstantIndexOp::create(rewriter, op.getLoc(), K);

    auto entryPointAttr = SymbolRefAttr::get(
        getContext(), "emunpu_exec",
        {FlatSymbolRefAttr::get(getContext(), "emunpu_matmul_f32")});

    ArrayAttr tiedOperands = rewriter.getIndexArrayAttr({2});

    rewriter.replaceOpWithNewOp<iree_compiler::IREE::Flow::DispatchOp>(
        op, entryPointAttr, ValueRange{}, TypeRange{C.getType()}, ValueRange{},
        ValueRange{A, B, C, cstM, cstN, cstK}, ValueRange{}, tiedOperands);
    return success();
  }
};
} // namespace

/* ==== Lowering Pass Definition ==== */
namespace compiler {
// Lowers selective torch-mlir operations to npu dialect's operations.
struct NPUToFlowLoweringPass
    : public PassWrapper<NPUToFlowLoweringPass, OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NPUToFlowLoweringPass);
  StringRef getArgument() const override { return "npu-to-flow"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<npu::NPUDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<func::FuncDialect>();
    registry.insert<iree_compiler::IREE::Flow::FlowDialect>();
    registry.insert<iree_compiler::IREE::Stream::StreamDialect>();
    registry.insert<iree_compiler::IREE::Codegen::IREECodegenDialect>();
    registry.insert<tensor::TensorDialect>();
  }

  void runOnOperation() final;
};
} // namespace compiler

void compiler::NPUToFlowLoweringPass::runOnOperation() {
  MLIRContext *context = &getContext();
  ConversionTarget target(*context);
  // Operations are safe to exist in this dialect after the conversion.
  target.addLegalDialect<npu::NPUDialect, tensor::TensorDialect, BuiltinDialect,
                         func::FuncDialect, linalg::LinalgDialect,
                         arith::ArithDialect,
                         iree_compiler::IREE::Util::UtilDialect,
                         iree_compiler::IREE::HAL::HALDialect,
                         iree_compiler::IREE::Stream::StreamDialect,
                         iree_compiler::IREE::Flow::FlowDialect,
                         iree_compiler::IREE::Codegen::IREECodegenDialect>();

  // Selective npu operations that will be converted to flow dialect
  // by this pass.
  target.addIllegalOp<npu::MatmulOp>();

  RewritePatternSet patterns(context);
  patterns.add<MatmulOpLowering>(context);

  if (failed(
          applyPartialConversion(getOperation(), target, std::move(patterns))))
    signalPassFailure();
}

std::unique_ptr<Pass> compiler::createLowerNPUToFlowPass() {
  return std::make_unique<compiler::NPUToFlowLoweringPass>();
}
