#ifndef MIDDLEEND_DIALECTS_REGISTRY_H
#define MIDDLEEND_DIALECTS_REGISTRY_H

#include "mlir/IR/DialectRegistry.h"

namespace compiler {

void initAllRegistryDialects(mlir::DialectRegistry &registry);

} // namespace compiler

#endif // MIDDLEEND_DIALECTS_REGISTRY_H