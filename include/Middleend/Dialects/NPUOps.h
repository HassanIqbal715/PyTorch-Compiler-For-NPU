#ifndef MIDDLEEND_DIALECTS_NPUOPS_H
#define MIDDLEEND_DIALECTS_NPUOPS_H

#include "Middleend/Dialects/NPUDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#define GET_OP_CLASSES
#include "Middleend/NPUOps.h.inc"

#endif // MIDDLEEND_DIALECTS_NPUOPS_H