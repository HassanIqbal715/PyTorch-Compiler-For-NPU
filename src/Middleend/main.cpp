#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/SourceMgr.h"

#include "mlir/IR/BuiltinOps.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"

#include "Middleend/Dialects/Registry.h"
#include "Utils/File/File.h"

int main(int argc, char *argv[]) {
  if (argc <= 1) {
    llvm::errs() << "usage: ./middleend-tool <file.mlir>\n";
    return 1;
  }

  llvm::StringRef filePath = argv[1];
  llvm::SourceMgr sourceManager;

  if (!llvm::succeeded(utils::loadMLIRFile(sourceManager, filePath))) {
    return 1;
  }

  mlir::DialectRegistry registry;

  compiler::initAllRegistryDialects(registry);

  mlir::MLIRContext context(registry);

  mlir::SourceMgrDiagnosticHandler diagnostics(sourceManager, &context);
  mlir::ParserConfig config(&context);

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(sourceManager, config);

  if (!module)
    return 1;

  module->dump();
}