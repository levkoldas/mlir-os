// RUN: r0-opt %s --ring0-lower-sync -verify-diagnostics

// The lowering calls the runtime with its own signature.
llvm.func @hp_protect(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
func.func @wrong_runtime(%r: !llvm.ptr, %s: i64, %src: !llvm.ptr) -> !llvm.ptr {
  // expected-error@+1 {{guest function 'hp_protect' has type}}
  %p = sync.protect hazard %r[%s], %src
  return %p : !llvm.ptr
}
