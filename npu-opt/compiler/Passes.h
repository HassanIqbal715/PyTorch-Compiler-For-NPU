#ifndef NPUOPT_PASSES_PASSES_H
#define NPUOPT_PASSES_PASSES_H

#include <memory>

namespace mlir {
class Pass;
}

namespace compiler {
std::unique_ptr<mlir::Pass> createLowerLinalgToNPUPass();
std::unique_ptr<mlir::Pass> createLowerNPUToFlowPass();
} // namespace compiler

#endif // NPUOPT_PASSES_PASSES_H