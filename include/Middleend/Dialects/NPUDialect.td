#ifndef MIDDLEEND_DIALECTS_NPU_DIALECT
#define MIDDLEEND_DIALECTS_NPU_DIALECT

include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/CastInterfaces.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"

// Dialect definition
def NPU_Dialect : Dialect {
  let name = "npu";
  let cppNamespace = "::mlir::npu";
}

// Template for creating operations in NPU dialect
class NPU_Op<string mnemonic, list<Trait> traits = []> :
  Op<NPU_Dialect, mnemonic, traits>;

#endif // MIDDLEEND_DIALECTS_NPU_DIALECT
