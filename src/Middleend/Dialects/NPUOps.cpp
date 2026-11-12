#include "Middleend/Dialects/NPUOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

void mlir::npu::MatmulOp::getEffects(::mlir::SmallVectorImpl<
    ::mlir::SideEffects::EffectInstance<
      ::mlir::MemoryEffects::Effect>> &effects) {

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

void mlir::npu::ActOp::getEffects(::mlir::SmallVectorImpl<
    ::mlir::SideEffects::EffectInstance<
      ::mlir::MemoryEffects::Effect>> &effects) {
  // input
  if (llvm::isa<MemRefType>(getInput().getType())) {
    effects.emplace_back(MemoryEffects::Read::get(), &getInputMutable());
  }

  // output
  if (llvm::isa<MemRefType>(getOutput().getType())) {
    effects.emplace_back(MemoryEffects::Write::get(), &getOutputMutable());
  }
}

void mlir::npu::TransposeOp::getEffects(::mlir::SmallVectorImpl<
    ::mlir::SideEffects::EffectInstance<
      ::mlir::MemoryEffects::Effect>> &effects) {
  // input
  if (llvm::isa<MemRefType>(getInput().getType())) {
    effects.emplace_back(MemoryEffects::Read::get(), &getInputMutable());
  }

  // output
  if (llvm::isa<MemRefType>(getOutput().getType())) {
    effects.emplace_back(MemoryEffects::Write::get(), &getOutputMutable());
  }
}