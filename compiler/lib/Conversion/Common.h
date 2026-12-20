// Helpers shared by the ring0 lowerings that target guest library calls.
#ifndef RING0_CONVERSION_COMMON_H
#define RING0_CONVERSION_COMMON_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include <atomic>
#include <map>
#include <mutex>
#include <string>

namespace ring0 {

/// Module attribute: symbols named by compiler-generated module assembly
/// (set by ring0-lower-native, consumed by ring0-keep-asm-uses).
constexpr llvm::StringLiteral kAsmUsesAttr = "ring0.asm_uses";

/// Collects all ops of `DialectT` nested in `root`, post-order, so the
/// caller may erase each one after rewriting it.
template <typename DialectT>
llvm::SmallVector<mlir::Operation *> collect(mlir::Operation *root) {
  llvm::SmallVector<mlir::Operation *> ops;
  root->walk([&](mlir::Operation *op) {
    if (mlir::isa<DialectT>(op->getDialect()))
      ops.push_back(op);
  });
  return ops;
}

/// Calls into the guest runtime by symbol name.  When the module defines
/// or declares the callee as a `func.func` (the op is lowered inside the
/// callee's own module) the call is a `func.call`; otherwise the callee is
/// declared as an `llvm.func`.  An existing symbol whose signature differs
/// from (argument types) -> result is diagnosed and marks the helper failed,
/// so a lowering never calls a guest function with the wrong signature.
/// Lookups and insertions go through one SymbolTable built per pass run
/// (O(1) per call instead of a linear module scan).
///
/// Concurrent use (a pass lowering its functions on several threads,
/// ring0::forEachTopLevelOp): between beginConcurrent() and flush() calls
/// may come from any thread; the declarations they need are created
/// detached, under a lock, and flush() inserts them into the module in name
/// order, so the module never changes during the parallel region and its
/// final form does not depend on thread timing.
class GuestCalls {
public:
  explicit GuestCalls(mlir::SymbolTable &table) : table(table) {}
  GuestCalls(const GuestCalls &) = delete;
  ~GuestCalls() {
    for (auto &e : pending)
      e.second->erase(); // never flushed: the pass failed
  }

  /// Emits the call; `result` is null for a void callee.  Returns the
  /// result value (null for void).
  mlir::Value call(mlir::OpBuilder &b, mlir::Location loc, llvm::StringRef name,
                   mlir::Type result, mlir::ValueRange args) {
    llvm::SmallVector<mlir::Type> argTypes(args.getTypes());
    auto fnType = mlir::FunctionType::get(
        b.getContext(), argTypes,
        result ? mlir::TypeRange(result) : mlir::TypeRange());
    if (auto fn = table.lookup<mlir::func::FuncOp>(name)) {
      if (fn.getFunctionType() != fnType)
        return mismatch(b, loc, name, fn.getFunctionType(), fnType, result);
      auto c = mlir::func::CallOp::create(b, loc, fn, args);
      return result ? c.getResult(0) : mlir::Value();
    }
    mlir::Type llvmResult =
        result ? result : mlir::LLVM::LLVMVoidType::get(b.getContext());
    auto llvmType = mlir::LLVM::LLVMFunctionType::get(llvmResult, argTypes);
    mlir::LLVM::LLVMFuncOp fn;
    {
      std::lock_guard<std::mutex> guard(mutex);
      auto it = pending.find(name);
      fn = it != pending.end() ? it->second
                               : table.lookup<mlir::LLVM::LLVMFuncOp>(name);
      if (!fn) {
        mlir::Operation *module = table.getOp();
        mlir::OpBuilder mb(module->getContext());
        fn = mlir::LLVM::LLVMFuncOp::create(mb, module->getLoc(), name,
                                            llvmType);
        if (concurrent)
          pending[name.str()] = fn;
        else
          table.insert(fn);
      }
    }
    if (fn.getFunctionType() != llvmType)
      return mismatch(b, loc, name, fn.getFunctionType(), llvmType, result);
    auto c = mlir::LLVM::CallOp::create(b, loc, fn, args);
    return result ? c.getResult() : mlir::Value();
  }

  /// Calls may come from several threads until flush().
  void beginConcurrent() { concurrent = true; }

  /// Inserts the declarations created since beginConcurrent(), by name.
  void flush() {
    for (auto &e : pending) // std::map: name order
      table.insert(e.second);
    pending.clear();
    concurrent = false;
  }

  bool failed() const { return hasFailed; }

private:
  mlir::Value mismatch(mlir::OpBuilder &b, mlir::Location loc,
                       llvm::StringRef name, mlir::Type have, mlir::Type want,
                       mlir::Type result) {
    mlir::emitError(loc) << "guest function '" << name << "' has type "
                         << have << ", the lowering needs " << want;
    hasFailed = true;
    return result ? mlir::LLVM::PoisonOp::create(b, loc, result).getResult()
                  : mlir::Value();
  }

  mlir::SymbolTable &table;
  std::atomic<bool> hasFailed{false};
  bool concurrent = false;
  std::mutex mutex;
  std::map<std::string, mlir::LLVM::LLVMFuncOp, std::less<>> pending;
};

/// Address of a function or global symbol as an `!llvm.ptr`.  `func.func`
/// targets go through `func.constant`, which func-to-llvm turns into
/// `llvm.mlir.addressof`; the bridging cast is removed by
/// reconcile-unrealized-casts.
inline mlir::Value symbolAddress(mlir::OpBuilder &b, mlir::Location loc,
                                 mlir::SymbolTable &table,
                                 llvm::StringRef name) {
  mlir::Type ptr = mlir::LLVM::LLVMPointerType::get(b.getContext());
  if (auto fn = table.lookup<mlir::func::FuncOp>(name)) {
    mlir::Value f = mlir::func::ConstantOp::create(b, loc, fn.getFunctionType(),
                                                   name);
    return mlir::UnrealizedConversionCastOp::create(b, loc, ptr, f)
        .getResult(0);
  }
  return mlir::LLVM::AddressOfOp::create(b, loc, ptr, name);
}

} // namespace ring0

#endif
