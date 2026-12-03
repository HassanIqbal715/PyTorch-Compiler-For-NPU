#include "Frontend/frontend.h"
#include "Utils/File/File.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#ifndef TORCH_MLIR_FRONTEND_SCRIPT
#define TORCH_MLIR_FRONTEND_SCRIPT "python/TorchMLIR/torch.py"
#endif

namespace {

struct TempFileGuard {
  std::string path;

  ~TempFileGuard() {
    if (!path.empty()) {
      llvm::sys::fs::remove(path);
    }
  }
};

mlir::OwningOpRef<mlir::ModuleOp> parseMLIRFile(mlir::MLIRContext &context,
                                                llvm::StringRef mlirPath) {
  llvm::SourceMgr sourceManager;
  if (llvm::failed(utils::loadMLIRFile(sourceManager, mlirPath))) {
    return nullptr;
  }

  mlir::SourceMgrDiagnosticHandler diagnostics(sourceManager, &context);
  mlir::ParserConfig config(&context);
  return mlir::parseSourceFile<mlir::ModuleOp>(sourceManager, config);
}

std::optional<std::string> resolveProgram(llvm::StringRef candidate) {
  if (candidate.empty()) {
    return std::nullopt;
  }
  llvm::ErrorOr<std::string> found = llvm::sys::findProgramByName(candidate);
  if (!found) {
    return std::nullopt;
  }
  return *found;
}

std::optional<std::string>
resolvePythonExecutable(llvm::StringRef explicitPython) {
  if (!explicitPython.empty()) {
    if (auto resolved = resolveProgram(explicitPython)) {
      return resolved;
    }
    llvm::errs() << "Could not execute Python interpreter: " << explicitPython
                 << "\n";
    return std::nullopt;
  }

  if (const char *envPython = std::getenv("TORCH_MLIR_PYTHON")) {
    if (auto resolved = resolveProgram(envPython)) {
      return resolved;
    }
  }

  if (const char *venv = std::getenv("VIRTUAL_ENV")) {
    std::string venvPython = std::string(venv) + "/bin/python";
    if (llvm::sys::fs::can_execute(venvPython)) {
      return venvPython;
    }
  }

  for (const char *name : {"python3", "python"}) {
    if (auto resolved = resolveProgram(name)) {
      return resolved;
    }
  }

  llvm::errs() << "Could not locate a Python interpreter. Pass --python or "
                  "set TORCH_MLIR_PYTHON.\n";
  return std::nullopt;
}

std::optional<std::string> resolveFrontendScript() {
  if (const char *envScript = std::getenv("TORCH_MLIR_FRONTEND_SCRIPT")) {
    if (llvm::StringRef(envScript).size() > 0 &&
        llvm::sys::fs::exists(envScript)) {
      return std::string(envScript);
    }
  }

  if (llvm::sys::fs::exists(TORCH_MLIR_FRONTEND_SCRIPT)) {
    return std::string(TORCH_MLIR_FRONTEND_SCRIPT);
  }

  llvm::errs() << "Could not find TorchMLIR frontend script: "
               << TORCH_MLIR_FRONTEND_SCRIPT << "\n";
  return std::nullopt;
}

llvm::LogicalResult
exportPyTorchModelToFile(const frontend::FrontendOptions &options,
                         llvm::StringRef outputMlirPath) {
  if (!llvm::sys::fs::exists(options.inputPath)) {
    llvm::errs() << "Model file not found: " << options.inputPath << "\n";
    return llvm::failure();
  }

  auto pythonPath = resolvePythonExecutable(options.pythonExecutable);
  if (!pythonPath) {
    return llvm::failure();
  }

  auto scriptPath = resolveFrontendScript();
  if (!scriptPath) {
    return llvm::failure();
  }

  std::vector<std::string> argStorage;
  argStorage.push_back(*pythonPath);
  argStorage.push_back(*scriptPath);
  argStorage.push_back(options.inputPath);

  if (!options.modelClass.empty()) {
    argStorage.push_back("--model-class");
    argStorage.push_back(options.modelClass);
  }
  for (const std::string &shape : options.inputShapes) {
    argStorage.push_back("--input-shape");
    argStorage.push_back(shape);
  }
  if (!options.dtype.empty()) {
    argStorage.push_back("--dtype");
    argStorage.push_back(options.dtype);
  }
  if (!options.outputType.empty()) {
    argStorage.push_back("--output-type");
    argStorage.push_back(options.outputType);
  }
  for (const std::string &op : options.extraLegalOps) {
    argStorage.push_back("--extra-legal-op");
    argStorage.push_back(op);
  }
  if (!options.funcName.empty()) {
    argStorage.push_back("--func-name");
    argStorage.push_back(options.funcName);
  }
  argStorage.push_back("-o");
  argStorage.push_back(outputMlirPath.str());

  llvm::SmallVector<llvm::StringRef, 16> args(argStorage.begin(),
                                              argStorage.end());

  std::string errMsg;
  bool executionFailed = false;
  int exitCode = llvm::sys::ExecuteAndWait(
      *pythonPath, args, /*Env=*/std::nullopt, /*Redirects=*/{},
      /*SecondsToWait=*/0, /*MemoryLimit=*/0, &errMsg, &executionFailed);

  if (executionFailed || exitCode != 0) {
    llvm::errs() << "Python TorchMLIR export failed (exit code " << exitCode
                 << ")";
    if (!errMsg.empty()) {
      llvm::errs() << ": " << errMsg;
    }
    llvm::errs() << "\n";
    return llvm::failure();
  }

  return llvm::success();
}

} // namespace

mlir::OwningOpRef<mlir::ModuleOp>
frontend::loadInputToMLIR(mlir::MLIRContext &context,
                          const FrontendOptions &options) {
  if (options.inputPath.empty()) {
    llvm::errs() << "Input file path cannot be empty.\n";
    return nullptr;
  }

  llvm::StringRef inputRef(options.inputPath);
  if (inputRef.ends_with(".mlir")) {
    return parseMLIRFile(context, inputRef);
  }

  if (!inputRef.ends_with(".py")) {
    llvm::errs() << "Unsupported input file '" << inputRef
                 << "'. Expected a .py or .mlir file.\n";
    return nullptr;
  }

  int fd = -1;
  llvm::SmallString<128> tempPath;
  std::error_code ec = llvm::sys::fs::createTemporaryFile(
      "torch_mlir_frontend", "mlir", fd, tempPath);
  if (ec) {
    llvm::errs() << "Failed to create temporary MLIR file: " << ec.message()
                 << "\n";
    return nullptr;
  }

  {
    llvm::raw_fd_ostream closeHandle(fd, /*shouldClose=*/true);
  }

  TempFileGuard guard{tempPath.str().str()};
  if (llvm::failed(exportPyTorchModelToFile(options, guard.path))) {
    return nullptr;
  }

  return parseMLIRFile(context, guard.path);
}