#ifndef MIDDLEEND_PASSES_PASSES_H
#define MIDDLEEND_PASSES_PASSES_H

#include <memory>

namespace mlir {
class Pass;
}

namespace compiler {
std::unique_ptr<mlir::Pass> createLowerLinalgToNPUPass();
std::unique_ptr<mlir::Pass> createLowerTorchToNPUPass();
std::unique_ptr<mlir::Pass> createLowerTorchToTensorPass();
} // compiler

#endif // MIDDLEEND_PASSES_PASSES_H