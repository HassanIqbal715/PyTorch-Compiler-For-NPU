#include "Frontend/Frontend.h"
#include "Middleend/Dialects/Registry.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

namespace {

llvm::cl::opt<std::string>
    inputPath(llvm::cl::Positional,
              llvm::cl::desc("<input .py or .mlir file>"), llvm::cl::Required);

llvm::cl::list<std::string> inputShapes(
    "input-shape",
    llvm::cl::desc("Comma-separated tensor shape for tracing (repeatable)"));

llvm::cl::opt<std::string>
    dtype("dtype",
          llvm::cl::desc("Element dtype for --input-shape dummy tensors"),
          llvm::cl::init("float32"));

llvm::cl::opt<std::string> modelClass(
    "model-class",
    llvm::cl::desc("Name of the nn.Module class or instance in the .py file"),
    llvm::cl::init(""));

llvm::cl::opt<std::string>
    outputType("output-type",
               llvm::cl::desc("Torch-MLIR output level (torch or raw)"),
               llvm::cl::init("torch"));

llvm::cl::list<std::string> extraLegalOps(
    "extra-legal-op",
    llvm::cl::desc("Additional op to preserve un-decomposed (repeatable)"));

llvm::cl::opt<std::string>
    funcName("func-name",
             llvm::cl::desc("Name of the emitted MLIR func.func symbol"),
             llvm::cl::init("main"));

llvm::cl::opt<std::string> pythonExe(
    "python",
    llvm::cl::desc("Path to Python interpreter with torch_mlir installed"),
    llvm::cl::init(""));

} // namespace

int main(int argc, char *argv[]) {
  llvm::cl::ParseCommandLineOptions(argc, argv,
                                    "PyTorch-Compiler-For-NPU Frontend Tool\n");

  frontend::FrontendOptions options;
  options.inputPath = inputPath;
  options.inputShapes.assign(inputShapes.begin(), inputShapes.end());
  options.dtype = dtype;
  options.modelClass = modelClass;
  options.outputType = outputType;
  options.extraLegalOps.assign(extraLegalOps.begin(), extraLegalOps.end());
  options.funcName = funcName;
  options.pythonExecutable = pythonExe;

  mlir::DialectRegistry registry;
  compiler::initAllRegistryDialects(registry);

  mlir::MLIRContext context(registry);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      frontend::loadInputToMLIR(context, options);
  if (!module) {
    return 1;
  }

  module->print(llvm::outs());
  llvm::outs() << "\n";
  return 0;
}