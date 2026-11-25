// TODO: FIX FILE NAME TO BufferizableOpInterfaceImpl
// Find the conventional way to do that. Read MLIR code.

#include "Middleend/Dialects/NPUDialect.h"
#include "Middleend/Dialects/NPUOps.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/BufferizationTypeInterfaces.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/DstBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SparseTensor/IR/SparseTensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "Middleend/Dialects/NPUInterfaces.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"
#include <optional>

using namespace llvm;
using namespace mlir;
using namespace mlir::bufferization;

namespace mlir::npu {
struct MatmulOpInterface
    : public DstBufferizableOpInterfaceExternalModel<MatmulOpInterface, 
                                                    npu::MatmulOp> {
  // Matmul reads A and B, but completely overwrites output.
  bool bufferizesToMemoryRead(
      Operation *op,
      OpOperand &operand,
      const bufferization::AnalysisState &state) const {

    return operand.getOperandNumber() != 2;
  }
  
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options,
                          BufferizationState &state) const {
    auto matmulOp = cast<npu::MatmulOp>(op);
    auto resultType = dyn_cast<RankedTensorType>(matmulOp->getResult(0).getType());

    FailureOr<Value> buffer_A = getBuffer(rewriter, matmulOp.getMatrix_A(), options, state);
    FailureOr<Value> buffer_B = getBuffer(rewriter, matmulOp.getMatrix_B(), options, state);
    FailureOr<Value> buffer_C = getBuffer(rewriter, matmulOp.getOutput(), options, state);
    if (failed(buffer_A) || failed(buffer_B) || failed(buffer_C)) {
      return failure();
    }

    // destination style passing interface
    npu::MatmulOp::create(rewriter, op->getLoc(), {}, {*buffer_A, *buffer_B, *buffer_C});

    replaceOpWithBufferizedValues(rewriter, op, ValueRange{*buffer_C});

    return success();
  }
};

struct ActOpInterface
    : public DstBufferizableOpInterfaceExternalModel<ActOpInterface, 
                                                     npu::ActOp> {
  bool bufferizesToMemoryRead(
      Operation *op,
      OpOperand &operand,
      const bufferization::AnalysisState &state) const {

    return operand.getOperandNumber() != 1;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options,
                          BufferizationState &state) const {
    auto actOp = cast<npu::ActOp>(op);
    auto resultType = dyn_cast<RankedTensorType>(actOp->getResult(0).getType());

    FailureOr<Value> input = getBuffer(rewriter, actOp.getInput(), options, state);
    FailureOr<Value> output = getBuffer(rewriter, actOp.getOutput(), options, state);
    if (failed(input) || failed(output)) {
      return failure();
    }
    
    auto alphaAttr = actOp.getAlphaAttr();
    auto betaAttr = actOp.getBetaAttr();

    if (alphaAttr && betaAttr) {
      npu::ActOp::create(rewriter, op->getLoc(), {}, *input, *output, 
                         actOp.getActType(), alphaAttr, betaAttr);
    }
    else if (alphaAttr) {
      npu::ActOp::create(rewriter, op->getLoc(), {}, *input, *output, 
                         actOp.getActType(), alphaAttr);
    }
    else {
      npu::ActOp::create(rewriter, op->getLoc(), {}, *input, *output, actOp.getActType());
    }

    replaceOpWithBufferizedValues(rewriter, op, ValueRange{*output});

    return success();
  }
};

struct TransposeOpInterface
    : public DstBufferizableOpInterfaceExternalModel<TransposeOpInterface, 
                                                     npu::TransposeOp> {
  bool bufferizesToMemoryRead(
      Operation *op,
      OpOperand &operand,
      const bufferization::AnalysisState &state) const {

    return operand.getOperandNumber() != 1;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options,
                          BufferizationState &state) const {
    auto transposeOp = cast<npu::TransposeOp>(op);
    auto resultType = dyn_cast<RankedTensorType>(transposeOp->getResult(0).getType());

    FailureOr<Value> input = getBuffer(rewriter, transposeOp.getInput(), options, state);
    FailureOr<Value> output = getBuffer(rewriter, transposeOp.getOutput(), options, state);
    if (failed(input) || failed(output)) {
      return failure();
    }

    // destination style passing interface
    npu::TransposeOp::create(rewriter, op->getLoc(), {}, {*input, *output});

    replaceOpWithBufferizedValues(rewriter, op, ValueRange{*output});

    return success();
  }
};
}

void mlir::npu::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, NPUDialect *dialect) {
    MatmulOp::attachInterface<MatmulOpInterface>(*ctx);
    ActOp::attachInterface<ActOpInterface>(*ctx);
    TransposeOp::attachInterface<TransposeOpInterface>(*ctx);
  });
}