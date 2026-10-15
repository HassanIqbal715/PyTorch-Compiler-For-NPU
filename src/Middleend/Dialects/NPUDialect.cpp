#include "Middleend/Dialects/NPUDialect.h"
#include "Middleend/Dialects/NPUOps.h"

#include "Middleend/NPUDialect.cpp.inc"

void mlir::npu::NPUDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Middleend/NPUOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "Middleend/NPUOps.cpp.inc"