#include "NPUDialect.h"
#include "Passes.h"
#include "Utils/File/File.h"

#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/SourceMgr.h"

#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/Passes.h"

#include <iostream>
#include <string>

enum CompilerOption { NONE = 0, NPU, FLOW };

CompilerOption extractCompilerOptions(int argc, char *argv[]) {
  if (argc <= 2) {
    std::cerr << "usage: ./npu-opt <file.mlir> --emit=<action>\n";
    std::cerr << "<action>: none, npu, flow\n";
    std::cerr << "Running with default action = none\n";
    return CompilerOption::NONE;
  }

  std::string emitArgument = argv[2];
  std::string emitSubstring = emitArgument.substr(0, 7);

  if (emitSubstring.compare("--emit=") != 0) {
    std::cerr << "Unknown argument, running with action = none";
    return CompilerOption::NONE;
  }

  std::string actionSubstring = emitArgument.substr(7);
  if (actionSubstring.compare("none") == 0) {
    return CompilerOption::NONE;
  }
  else if (actionSubstring.compare("npu") == 0) {
    return CompilerOption::NPU;
  }
  else if (actionSubstring.compare("flow") == 0) {
    return CompilerOption::FLOW;
  }

  std::cerr << "Unknown action, running with action = none\n";
  std::flush(std::cerr);

  return CompilerOption::NONE;
}

int main(int argc, char *argv[]) {
  if (argc <= 1) {
    std::cerr << "usage: ./npu-opt <file.mlir> --emit=<action>\n";
    std::cerr << "<action>: none, npu, flow\n";
    return 1;
  }

  CompilerOption option = extractCompilerOptions(argc, argv);
  llvm::StringRef filePath = argv[1];
  llvm::SourceMgr sourceManager;

  if (!llvm::succeeded(utils::loadMLIRFile(sourceManager, filePath))) {
    return 1;
  }

  mlir::DialectRegistry registry;

  registry.insert<mlir::arith::ArithDialect, mlir::affine::AffineDialect,
                  mlir::func::FuncDialect, mlir::linalg::LinalgDialect,
                  mlir::memref::MemRefDialect, mlir::npu::NPUDialect,
                  mlir::scf::SCFDialect, mlir::tensor::TensorDialect,
                  mlir::math::MathDialect,
                  mlir::iree_compiler::IREE::Util::UtilDialect,
                  mlir::iree_compiler::IREE::HAL::HALDialect,
                  mlir::iree_compiler::IREE::Flow::FlowDialect,
                  mlir::iree_compiler::IREE::Stream::StreamDialect,
                  mlir::iree_compiler::IREE::Codegen::IREECodegenDialect>();

  mlir::MLIRContext context(registry);

  mlir::SourceMgrDiagnosticHandler diagnostics(sourceManager, &context);
  mlir::ParserConfig config(&context);

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(sourceManager, config);

  mlir::PassManager pm(&context);
  mlir::OpPassManager &funcPm =
      pm.nest<mlir::iree_compiler::IREE::Util::FuncOp>();

  if (option >= CompilerOption::NPU) {
    funcPm.addPass(compiler::createLowerLinalgToNPUPass());
    if (option >= CompilerOption::FLOW) {
      pm.addPass(compiler::createLowerNPUToFlowPass());
    }
  }

  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createCanonicalizerPass());

  if (!module)
    return 1;

  if (llvm::failed(pm.run(*module))) {
    std::cerr << "Pass manager failed\n";
    return 1;
  }

  module->print(llvm::outs());
}