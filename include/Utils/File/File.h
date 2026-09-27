#ifndef UTILS_FILE_FILE_H
#define UTILS_FILE_FILE_H

#include <llvm/ADT/StringRef.h>
#include <llvm/Support/LogicalResult.h>
#include <llvm/Support/SourceMgr.h>

namespace utils {

llvm::LogicalResult loadMLIRFile(llvm::SourceMgr &sourceMgr,
                                 llvm::StringRef path);

} // namespace utils

#endif // UTILS_FILE_FILE_H