#include "Middleend/Dialects/NPUDialect.h"
#include "Middleend/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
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
#include "torch-mlir/Dialect/TorchConversion/Transforms/BackendTypeConversion.h"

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

    if (fromOp) {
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

    return failure();
  }
};

/* ==== Lowering Pass Definition ==== */
namespace compiler {
// Lowers selective torch-mlir operations to tensor dialect's operations.
// Pass executes on func::FuncOp
struct TorchToTensorLoweringPass
    : public PassWrapper<TorchToTensorLoweringPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TorchToTensorLoweringPass);
  StringRef getArgument() const override { return "torch-to-tensor"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<torch::TorchConversion::TorchConversionDialect>();
    registry.insert<tensor::TensorDialect>();
  }

  void runOnOperation() final;
};
} // namespace compiler

void compiler::TorchToTensorLoweringPass::runOnOperation() {
  MLIRContext *context = &getContext();

  ConversionTarget target(*context);

  // These might need to be changed
  target.addLegalDialect<tensor::TensorDialect, arith::ArithDialect,
                         func::FuncDialect, linalg::LinalgDialect,
                         npu::NPUDialect, BuiltinDialect,
                         torch::Torch::TorchDialect,
                         torch::TorchConversion::TorchConversionDialect>();

  TypeConverter typeConverter;
  typeConverter.addConversion([](Type type) { return type; });
  torch::TorchConversion::setupBackendTypeConversion(target, typeConverter);

  // Check whether illegal. Only executes if the operation is illegal
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
    return typeConverter.isSignatureLegal(op.getFunctionType()) &&
           typeConverter.isLegal(&op.getBody());
  });

  target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
    for (auto operand : op.getOperands()) {
      if (!typeConverter.isLegal(operand.getType())) {
        // illegal
        return false;
      }
    }
    // legal
    return true;
  });

  // Conversion Patterns
  RewritePatternSet conversionPatterns(context);
  // Perform type conversion on func::FuncOp and func::ReturnOp
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
      conversionPatterns, typeConverter);
  populateReturnOpTypeConversionPattern(conversionPatterns, typeConverter);

  // Rewrite Patterns
  RewritePatternSet rewritePatterns(context);
  rewritePatterns.add<RemoveRedundantBuiltinTensorOp>(context);

  // First apply conversion and then rewrite
  if (failed(applyPartialConversion(getOperation(), target,
                                    std::move(conversionPatterns))) ||
      failed(applyPatternsGreedily(getOperation(), std::move(rewritePatterns))))
    signalPassFailure();
}

std::unique_ptr<Pass> compiler::createLowerTorchToTensorPass() {
  return std::make_unique<compiler::TorchToTensorLoweringPass>();
}