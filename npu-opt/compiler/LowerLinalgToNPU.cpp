#include "NPUDialect.h"
#include "NPUOps.h"
#include "Passes.h"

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
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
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
struct MatmulOpLowering : OpConversionPattern<linalg::MatmulOp> {
  using OpConversionPattern<linalg::MatmulOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::MatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto rankedResult =
        llvm::dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!rankedResult) {
      return op.emitOpError("Result type not RankedTensorType\n");
    }

    rewriter.replaceOpWithNewOp<npu::MatmulOp>(op, TypeRange{rankedResult},
                                               adaptor.getOperands());
    return success();
  }
};
} // namespace

/* ==== Lowering Pass Definition ==== */
namespace compiler {
// Lowers selective torch-mlir operations to npu dialect's operations.
struct LinalgToNpuLoweringPass
    : public PassWrapper<LinalgToNpuLoweringPass,
                         OperationPass<iree_compiler::IREE::Util::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToNpuLoweringPass);
  StringRef getArgument() const override { return "linalg-to-npu"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<npu::NPUDialect>();
    registry.insert<linalg::LinalgDialect>();
    registry.insert<tensor::TensorDialect>();
  }

  void runOnOperation() final;
};
} // namespace compiler

void compiler::LinalgToNpuLoweringPass::runOnOperation() {
  MLIRContext *context = &getContext();
  ConversionTarget target(*context);
  // Operations are safe to exist in this dialect after the conversion.
  target.addLegalDialect<npu::NPUDialect, tensor::TensorDialect, BuiltinDialect,
                         func::FuncDialect, linalg::LinalgDialect,
                         arith::ArithDialect,
                         iree_compiler::IREE::Util::UtilDialect,
                         iree_compiler::IREE::HAL::HALDialect,
                         iree_compiler::IREE::Stream::StreamDialect,
                         iree_compiler::IREE::Flow::FlowDialect>();

  // Selective linalg operations that will be converted to NPU dialect
  // by this pass.
  target.addIllegalOp<linalg::MatmulOp>();

  RewritePatternSet patterns(context);
  patterns.add<MatmulOpLowering>(context);

  if (failed(
          applyPartialConversion(getOperation(), target, std::move(patterns))))
    signalPassFailure();
}

std::unique_ptr<Pass> compiler::createLowerLinalgToNPUPass() {
  return std::make_unique<compiler::LinalgToNpuLoweringPass>();
}
