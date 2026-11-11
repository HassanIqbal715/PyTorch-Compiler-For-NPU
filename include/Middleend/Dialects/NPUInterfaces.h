#ifndef MIDDLEEND_DIALECTS_INTERFACES_H
#define MIDDLEEND_DIALECTS_INTERFACES_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"

namespace mlir::npu {  
void registerBufferizableOpInterfaceExternalModels(DialectRegistry &registry);
}

#endif // MIDDLEEND_DIALECTS_INTERFACES_H