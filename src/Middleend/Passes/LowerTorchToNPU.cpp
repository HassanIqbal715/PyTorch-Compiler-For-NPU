#include "Middleend/Dialects/NPUDialect.h"
#include "Middleend/Dialects/NPUOps.h"
#include "Middleend/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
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
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionDialect.h"
#include "torch-mlir/Dialect/TorchConversion/Transforms/BackendTypeConversion.h"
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

/* ==== Conversion Patterns ==== */
struct AtenMmOpLowering : OpConversionPattern<torch::Torch::AtenMmOp> {
  using OpConversionPattern<torch::Torch::AtenMmOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(torch::Torch::AtenMmOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto resultType =
        dyn_cast<RankedTensorType>(
            getTypeConverter()->convertType(op.getType()));

    if (!resultType)
      return failure();

    Value A = adaptor.getSelf();
    Value B = adaptor.getMat2();

    // Get the output dimensions M and N.
    SmallVector<Value> dynamicSizes;

    if (resultType.isDynamicDim(0))
      dynamicSizes.push_back(
        tensor::DimOp::create(rewriter, op.getLoc(), A, 0));

    if (resultType.isDynamicDim(1))
      dynamicSizes.push_back(
        tensor::DimOp::create(rewriter, op.getLoc(), B, 1));

    // Create an empty output tensor.
    Value init = tensor::EmptyOp::create(rewriter,
      op.getLoc(), resultType, dynamicSizes);

    rewriter.replaceOpWithNewOp<npu::MatmulOp>(
      op, TypeRange{resultType}, A, B, init);

    return success();
  }
};

// Activation Functions Lowering

// Creates an empty tensor for activation op
static Value createEmptyTensorActivation(ConversionPatternRewriter &rewriter,
                                         Location loc, Value &input,
                                         RankedTensorType &resultType) {
  SmallVector<Value> dynamicSizes;

  for (int i = 0; i < resultType.getRank(); i++) {
      if (resultType.isDynamicDim(i)) {
        dynamicSizes.push_back(
          tensor::DimOp::create(rewriter, loc, input, i)
      );
    }
  }

  // Create an empty output tensor.
  return tensor::EmptyOp::create(rewriter, loc, resultType, dynamicSizes);
}

struct AtenReluOpLowering : OpConversionPattern<torch::Torch::AtenReluOp> {
  using OpConversionPattern<torch::Torch::AtenReluOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(torch::Torch::AtenReluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto resultType =
        dyn_cast<RankedTensorType>(
            getTypeConverter()->convertType(op.getType()));

    if (!resultType) {
      return op.emitOpError();
    }

    Value input = adaptor.getSelf();

    Value init = createEmptyTensorActivation(rewriter, op->getLoc(), input, 
                                             resultType);

    rewriter.replaceOpWithNewOp<npu::ActOp>(op, resultType, input, init, "relu");

    return success();
  }
};

template <typename OpTy>
struct AtenLeakyReluOpLowering : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto resultType =
        dyn_cast<RankedTensorType>(
            this->getTypeConverter()->convertType(op.getType()));

    if (!resultType) {
      return op.emitOpError("could not convert result type to RankedTensorType");
    }

    Value input = adaptor.getSelf();

    double alphaVal = 0.01;
    if (!matchPattern(op.getNegativeSlope(),
                      torch::Torch::m_TorchConstantFloat(&alphaVal))) {
      int64_t alphaInt = 0;
      if (!matchPattern(op.getNegativeSlope(),
                        torch::Torch::m_TorchConstantInt(&alphaInt))) {
        return rewriter.notifyMatchFailure(
            op, "negative_slope must be a torch constant float or int");
      }
      alphaVal = static_cast<double>(alphaInt);
    }

    FloatAttr alphaAttr = rewriter.getF32FloatAttr(static_cast<float>(alphaVal));

    Value init = createEmptyTensorActivation(rewriter, op->getLoc(), input, 
                                             resultType);

    rewriter.template replaceOpWithNewOp<npu::ActOp>(
        op, resultType, input, init, "leaky_relu", alphaAttr);

    return success();
  }
};

/* ==== Lowering Pass Definition ==== */
namespace compiler {
// Lowers selective torch-mlir operations to npu dialect's operations.
struct TorchToNPULoweringPass
    : public PassWrapper<TorchToNPULoweringPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TorchToNPULoweringPass);
  StringRef getArgument() const override { return "torch-to-npu"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<npu::NPUDialect>();
    registry.insert<torch::TorchConversion::TorchConversionDialect>();
    registry.insert<tensor::TensorDialect>();
  }

  void runOnOperation() final;
};
} // namespace compiler

void compiler::TorchToNPULoweringPass::runOnOperation() {
  MLIRContext *context = &getContext();
  ConversionTarget target(*context);
  // Operations are safe to exist in this dialect after the conversion.
  target.addLegalDialect<npu::NPUDialect, tensor::TensorDialect, BuiltinDialect,
                         torch::Torch::TorchDialect, func::FuncDialect,
                         arith::ArithDialect,
                         torch::TorchConversion::TorchConversionDialect>();

  // Selective torch-mlir operations that will be converted to NPU dialect
  // by this pass.
  target.addIllegalOp<torch::Torch::AtenMmOp, torch::Torch::AtenReluOp,
                      torch::Torch::AtenLeakyReluOp,
                      torch::Torch::AtenLeakyRelu_Op>();

  TypeConverter typeConverter;
  typeConverter.addConversion([](Type type) { return type; });

  // Converts to the required type and performs casting for consistent IR.
  torch::TorchConversion::setupBackendTypeConversion(target, typeConverter);

  RewritePatternSet patterns(context);
  patterns.add<AtenMmOpLowering, AtenReluOpLowering,
               AtenLeakyReluOpLowering<torch::Torch::AtenLeakyReluOp>,
               AtenLeakyReluOpLowering<torch::Torch::AtenLeakyRelu_Op>>(
      typeConverter, context);

  if (failed(
          applyPartialConversion(getOperation(), target, std::move(patterns))))
    signalPassFailure();
}

std::unique_ptr<Pass> compiler::createLowerTorchToNPUPass() {
  return std::make_unique<compiler::TorchToNPULoweringPass>();
}
