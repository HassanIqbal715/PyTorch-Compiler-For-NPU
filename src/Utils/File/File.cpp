#include "Utils/File/File.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

// loads file into source manager
llvm::LogicalResult utils::loadMLIRFile(llvm::SourceMgr &sourceMgr,
                                        llvm::StringRef path) {

  if (!path.ends_with(".mlir")) {
    llvm::errs() << "File path: " << path << " does not end with .mlir\n";
    return llvm::failure();
  }

  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) {
    llvm::errs() << "Could not read file: " << path << " "
                 << buffer.getError().message() << "\n";
    return llvm::failure();
  }

  sourceMgr.AddNewSourceBuffer(std::move(*buffer), llvm::SMLoc());
  return llvm::success();
}