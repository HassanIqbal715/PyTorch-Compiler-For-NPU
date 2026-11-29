#ifndef FRONTEND_FRONTEND_H
#define FRONTEND_FRONTEND_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include <string>
#include <vector>

namespace frontend {

struct FrontendOptions {
  std::string inputPath;
  std::vector<std::string> inputShapes;
  std::string dtype = "float32";
  std::string modelClass;
  std::string outputType = "torch";
  std::vector<std::string> extraLegalOps;
  std::string funcName = "main";
  std::string pythonExecutable;
};

// Loads a .mlir file directly or exports a .py PyTorch model via
// python/TorchMLIR/torch.py and parses it into an mlir::ModuleOp.
mlir::OwningOpRef<mlir::ModuleOp>
loadInputToMLIR(mlir::MLIRContext &context, const FrontendOptions &options);

} // namespace frontend

#endif // FRONTEND_FRONTEND_H