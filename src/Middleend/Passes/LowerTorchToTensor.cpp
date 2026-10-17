#include "Middleend/Dialects/NPUDialect.h"
#include "Middleend/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Linalg/IR/LinalgDialect.h"
#include "mlir/Dialect/Tensor/IR/TensorDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionDialect.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"
#include "llvm/Support/Casting.h"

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
struct RemoveRedundantBuiltinTensorOp
    : OpRewritePattern<torch::TorchConversion::ToBuiltinTensorOp> {
  using OpRewritePattern<
      torch::TorchConversion::ToBuiltinTensorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(torch::TorchConversion::ToBuiltinTensorOp op,
                                PatternRewriter &rewriter) const final {
    auto fromOp =
        op->getOperand(0)
            .getDefiningOp<torch::TorchConversion::FromBuiltinTensorOp>();

    // Does not come from a FromBuiltinTensorOp, so don't replace it.
    if (!fromOp) {
      return failure();
    }

    // Source operand that fromOp receives and whereever toOp writes have
    // different types, so toOp's result cannot be replaced.
    if (op->getResult(0).getType() != fromOp->getOperand(0).getType()) {
      return failure();
    }

    rewriter.replaceOp(op, fromOp->getOperand(0));

    if (fromOp->getResult(0).use_empty()) {
      rewriter.eraseOp(fromOp);
    }

    return success();
  }
};

/* ==== Lowering Pass Definition ==== */
namespace compiler {
// Lowers selective torch-mlir operations to tensor dialect's operations.
struct TorchToTensorLoweringPass
    : public PassWrapper<TorchToTensorLoweringPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TorchToTensorLoweringPass);
  StringRef getArgument() const override { return "torch-to-tensor"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<torch::Torch::TorchDialect>();
    registry.insert<torch::TorchConversion::TorchConversionDialect>();
    registry.insert<tensor::TensorDialect>();
  }

  void runOnOperation() final;
};
} // namespace compiler

void compiler::TorchToTensorLoweringPass::runOnOperation() {
  MLIRContext *context = &getContext();

  RewritePatternSet patterns(context);
  patterns.add<RemoveRedundantBuiltinTensorOp>(context);

  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
    signalPassFailure();
}

std::unique_ptr<Pass> compiler::createLowerTorchToTensorPass() {
  return std::make_unique<compiler::TorchToTensorLoweringPass>();
}