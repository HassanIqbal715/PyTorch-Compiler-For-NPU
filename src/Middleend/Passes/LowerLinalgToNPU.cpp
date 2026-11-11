#include "Middleend/Dialects/NPUDialect.h"
#include "Middleend/Dialects/NPUOps.h"
#include "Middleend/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/TensorDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/Linalg/IR/LinalgDialect.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include <cstdint>
#include <iostream>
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

struct TransposeOpLowering : OpConversionPattern<linalg::TransposeOp> {
  using OpConversionPattern<linalg::TransposeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType)
      return failure();

    auto input = llvm::dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    if (!input) {
      return op.emitOpError("Cast Error: Input type ") 
        << adaptor.getInput().getType() 
        << "could not be converted to RankedTensorType.";
    }

    if (input.getRank() != 2) {
      return op.emitOpError("Rank Error: Expect input rank 2 ") 
        << "but received"
        << input.getRank();
    }

    SmallVector<Value, 4> dynamicSizes;

    if (resultType.isDynamicDim(0)) {
      dynamicSizes.push_back(
        tensor::DimOp::create(rewriter, op.getLoc(), adaptor.getInput(), 1)
      );
    }
    if (resultType.isDynamicDim(1)) {
      dynamicSizes.push_back(
        tensor::DimOp::create(rewriter, op.getLoc(), adaptor.getInput(), 0)
      );
    }

    auto init = tensor::EmptyOp::create(rewriter, op->getLoc(), resultType, 
                                                 dynamicSizes);

    rewriter.replaceOpWithNewOp<npu::TransposeOp>(op, TypeRange{resultType},
                                            adaptor.getInput(), init);

    return success();
  }
};

/* ==== Lowering Pass Definition ==== */
namespace compiler {
// Lowers selective linalg operations to NPU dialect's operations.
// Pass executes on func::FuncOp
struct LinalgToNPULoweringPass
    : public PassWrapper<LinalgToNPULoweringPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToNPULoweringPass);
  StringRef getArgument() const override { return "torch-to-tensor"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect>();
    registry.insert<tensor::TensorDialect>();
  }

  void runOnOperation() final;
};
} // namespace compiler

void compiler::LinalgToNPULoweringPass::runOnOperation() {
  MLIRContext *context = &getContext();
  ConversionTarget target(*context);
  // Operations are safe to exist in this dialect after the conversion.
  target.addLegalDialect<npu::NPUDialect, tensor::TensorDialect, BuiltinDialect,
                         func::FuncDialect, linalg::LinalgDialect,
                         arith::ArithDialect>();

  // Selective linalg operations that will be converted to NPU dialect
  // by this pass.
  target.addIllegalOp<linalg::TransposeOp>();

  RewritePatternSet patterns(context);
  patterns.add<TransposeOpLowering>(context);

  if (failed(
          applyPartialConversion(getOperation(), target, std::move(patterns))))
    signalPassFailure();
}

std::unique_ptr<Pass> compiler::createLowerLinalgToNPUPass() {
  return std::make_unique<compiler::LinalgToNPULoweringPass>();
}
