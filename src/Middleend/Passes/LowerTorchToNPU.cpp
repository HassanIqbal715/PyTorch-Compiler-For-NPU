#include "Middleend/Dialects/NPUDialect.h"
#include "Middleend/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Tensor/IR/TensorDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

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

namespace compiler {
// Lowers selective torch-mlir operations to npu dialect's operations.
struct TorchToNPULoweringPass
    : public PassWrapper<TorchToNPULoweringPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TorchToNPULoweringPass);
  StringRef getArgument() const override { return "torch-to-npu"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<npu::NPUDialect>();
  }

  void runOnOperation() final;
};
} // namespace compiler

void compiler::TorchToNPULoweringPass::runOnOperation() {
  ConversionTarget target(getContext());

  // Operations are safe to exist in this dialect after the conversion.
  target.addLegalDialect<npu::NPUDialect, tensor::TensorDialect, BuiltinDialect,
                         torch::Torch::TorchDialect, func::FuncDialect,
                         arith::ArithDialect>();

  // Selective torch-mlir operations that will be converted to NPU dialect
  // by this pass.
  // target.addIllegalOp</* operations to be converted will go here */>();

  RewritePatternSet patterns(&getContext());
  // patterns.add</* conversion passes will go here */>();

  if (failed(
        applyPartialConversion(getOperation(), target, std::move(patterns))))
  signalPassFailure();
}

std::unique_ptr<Pass> compiler::createLowerTorchToNPUPass() {
  return std::make_unique<compiler::TorchToNPULoweringPass>();
}
