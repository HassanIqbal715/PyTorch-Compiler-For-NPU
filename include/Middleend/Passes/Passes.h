#ifndef MIDDLEEND_PASSES_PASSES_H
#define MIDDLEEND_PASSES_PASSES_H

#include <memory>

namespace mlir {
class Pass;
}

namespace compiler {
std::unique_ptr<mlir::Pass> createLowerTorchToNPUPass();
} // compiler

#endif // MIDDLEEND_PASSES_PASSES_H