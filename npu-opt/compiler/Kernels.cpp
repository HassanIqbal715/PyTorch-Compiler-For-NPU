#include "Kernels.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ExtensibleDialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/Support/LLVM.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"

using namespace iree_compiler;

Operation *compiler::insertEmuNpuExec(Operation *op,
                                      ConversionPatternRewriter &rewriter) {
  auto module = op->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return nullptr;

  if (module.lookupSymbol<IREE::Stream::ExecutableOp>("emunpu_exec"))
    return module.lookupSymbol<IREE::Stream::ExecutableOp>("emunpu_exec");

  mlir::Location loc = op->getLoc();
  mlir::MLIRContext *ctx = op->getContext();

  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());

  auto executableOp =
      IREE::Stream::ExecutableOp::create(rewriter, loc, "emunpu_exec");
  executableOp.setPrivate();
  return executableOp;
}

Operation *
compiler::insertEmuNpuMatmulF32(Operation *op,
                                ConversionPatternRewriter &rewriter) {
  auto executableOp = llvm::dyn_cast<IREE::Stream::ExecutableOp>(op);
  if (!executableOp)
    return nullptr;

  if (auto existing =
          executableOp.lookupSymbol<IREE::Stream::ExecutableExportOp>(
              "emunpu_matmul_f32"))
    return existing;

  mlir::Location loc = op->getLoc();
  mlir::MLIRContext *ctx = op->getContext();

  mlir::Block &execBlock = executableOp.getBlock();
  mlir::OpBuilder execBuilder = mlir::OpBuilder::atBlockBegin(&execBlock);

  auto exportOp = IREE::Stream::ExecutableExportOp::create(
      execBuilder, loc, "emunpu_matmul_f32",
      FlatSymbolRefAttr::get(ctx, "emunpu_matmul_f32"));
  exportOp.setPublic();

  mlir::Block &workgroup = exportOp.getWorkgroupCount().emplaceBlock();
  mlir::OpBuilder workgroupBuilder = mlir::OpBuilder::atBlockBegin(&workgroup);
  auto c1 = arith::ConstantIndexOp::create(workgroupBuilder, loc, 1);
  auto streamReturnOp = IREE::Stream::ReturnOp::create(workgroupBuilder, loc,
                                                       ValueRange{c1, c1, c1});

  // builtin.module
  auto innerModule = mlir::ModuleOp::create(execBuilder, loc);
  mlir::OpBuilder modBuilder =
      mlir::OpBuilder::atBlockBegin(innerModule.getBody());

  auto f32Type = modBuilder.getF32Type();
  auto indexType = modBuilder.getIndexType();
  auto bareMemrefType = mlir::MemRefType::get({}, f32Type);
  auto bindingType = IREE::Stream::BindingType::get(ctx);

  // emunpu_matmul_f32_call
  auto callFuncType = FunctionType::get(
      ctx,
      {bareMemrefType, indexType, bareMemrefType, indexType, bareMemrefType,
       indexType, indexType, indexType, indexType},
      {});

  auto callFunc = func::FuncOp::create(modBuilder, loc,
                                       "emunpu_matmul_f32_call", callFuncType);
  callFunc.setPrivate();
  callFunc->setAttr("llvm.bareptr", modBuilder.getBoolAttr(true));

  // emunpu_matmul_f32
  auto kernelFuncType = FunctionType::get(
      ctx,
      {bindingType, bindingType, bindingType, indexType, indexType, indexType},
      {});
  auto kernelFunc = func::FuncOp::create(modBuilder, loc, "emunpu_matmul_f32",
                                         kernelFuncType);

  mlir::Block *kernelBlock = kernelFunc.addEntryBlock();
  mlir::OpBuilder kernelBuilder = mlir::OpBuilder::atBlockBegin(kernelBlock);

  auto binding0 = kernelBlock->getArgument(0);
  auto binding1 = kernelBlock->getArgument(1);
  auto binding2 = kernelBlock->getArgument(2);
  auto dimM = kernelBlock->getArgument(3);
  auto dimN = kernelBlock->getArgument(4);
  auto dimK = kernelBlock->getArgument(5);

  Value c0 = arith::ConstantIndexOp::create(kernelBuilder, loc, 0);
  auto dynType = mlir::MemRefType::get(
      {mlir::ShapedType::kDynamic, mlir::ShapedType::kDynamic}, f32Type);
  Value memref0 = IREE::Stream::BindingSubspanOp::create(
      kernelBuilder, loc, dynType, binding0, c0, {dimM, dimK});
  Value memref1 = IREE::Stream::BindingSubspanOp::create(
      kernelBuilder, loc, dynType, binding1, c0, {dimK, dimN});
  Value memref2 = IREE::Stream::BindingSubspanOp::create(
      kernelBuilder, loc, dynType, binding2, c0, {dimM, dimN});

  auto extract0 = IREE::Codegen::ExtractStridedMetadataOp::create(kernelBuilder,
                                                                  loc, memref0);
  auto extract1 = IREE::Codegen::ExtractStridedMetadataOp::create(kernelBuilder,
                                                                  loc, memref1);
  auto extract2 = IREE::Codegen::ExtractStridedMetadataOp::create(kernelBuilder,
                                                                  loc, memref2);

  auto funcCall = func::CallOp::create(
      kernelBuilder, loc, callFunc,
      {extract0.getBaseBuffer(), extract0.getOffset(), extract1.getBaseBuffer(),
       extract1.getOffset(), extract2.getBaseBuffer(), extract2.getOffset(),
       dimM, dimN, dimK});

  func::ReturnOp::create(kernelBuilder, loc, {});
  return kernelFunc;
}