#include "NPUDialect.h"
#include "NPUOps.h"

#include "NPUDialect.cpp.inc"

void mlir::npu::NPUDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "NPUOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "NPUOps.cpp.inc"
