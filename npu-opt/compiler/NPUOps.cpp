#include "NPUOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"

// Memory effects
void mlir::npu::MatmulOp::getEffects(
    ::mlir::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
        &effects) {

  // matrix A
  if (llvm::isa<MemRefType>(getMatrix_A().getType())) {
    effects.emplace_back(MemoryEffects::Read::get(), &getMatrix_AMutable());
  }

  // matrix B
  if (llvm::isa<MemRefType>(getMatrix_B().getType())) {
    effects.emplace_back(MemoryEffects::Read::get(), &getMatrix_BMutable());
  }

  // matrix C
  if (llvm::isa<MemRefType>(getOutput().getType())) {
    effects.emplace_back(MemoryEffects::Write::get(), &getOutputMutable());
    effects.emplace_back(MemoryEffects::Read::get(), &getOutputMutable());
  }
}

// Verifier
llvm::LogicalResult mlir::npu::MatmulOp::verify() {
  auto resultType = llvm::dyn_cast<RankedTensorType>(getResult(0).getType());
  auto matrixAType = llvm::dyn_cast<RankedTensorType>(getMatrix_A().getType());
  auto matrixBType = llvm::dyn_cast<RankedTensorType>(getMatrix_B().getType());
  auto outputType = llvm::dyn_cast<RankedTensorType>(getOutput().getType());

  if (!resultType || !matrixAType || !matrixBType || !outputType) {
    return llvm::failure();
  }

  if (resultType.getElementType() != matrixAType.getElementType() ||
      resultType.getElementType() != matrixBType.getElementType() ||
      resultType.getElementType() != outputType.getElementType()) {
    return llvm::failure();
  }

  if (resultType.getRank() != 2 || matrixAType.getRank() != 2 ||
      matrixBType.getRank() != 2 || outputType.getRank() != 2) {
    return llvm::failure();
  }

  auto resultShape = resultType.getShape();
  auto matrixAShape = matrixAType.getShape();
  auto matrixBShape = matrixBType.getShape();
  auto outputShape = outputType.getShape();

  if (resultShape[0] != matrixAShape[0] || resultShape[1] != matrixBShape[1] ||
      matrixAShape[1] != matrixBShape[0] || resultShape[0] != outputShape[0] ||
      resultShape[1] != outputShape[1]) {
    return llvm::failure();
  }

  return llvm::success();
}