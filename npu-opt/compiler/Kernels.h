#ifndef NPUOPT_KERNELS_H
#define NPUOPT_KERNELS_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include <string>
#include <unordered_map>

#include <iree/compiler/Dialect/Flow/IR/FlowDialect.h>
#include <iree/compiler/Dialect/Util/IR/UtilOps.h>
#include <llvm/Support/LogicalResult.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypeInterfaces.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Value.h>

using namespace mlir;

namespace compiler {
Operation *insertEmuNpuExec(Operation *op, ConversionPatternRewriter &rewriter);
Operation *insertEmuNpuMatmulF32(Operation *op,
                                 ConversionPatternRewriter &rewriter);
} // namespace compiler

#endif // NPUOPT_KERNELS_H