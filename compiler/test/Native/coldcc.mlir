// Cold-path calling convention (build/llvm-patches/0003, build.sh thin_link
// -x86-use-coldcc): hot/cold splitting outlines the cold region of @hot and,
// with the flag, gives the outlined function and its call `coldcc`, which
// X86 lowers with the most-registers callee-saved set; GlobalOpt gives it to
// an internal function reached only from cold call sites of callers that
// make no other calls.  Without the flag both stay on the C convention.
// RUN: mlir-translate --mlir-to-llvmir %s | opt -mtriple=x86_64-unknown-none -passes=hotcoldsplit -hotcoldsplit-threshold=-1 -x86-use-coldcc -S | FileCheck %s --check-prefix=SPLIT
// RUN: mlir-translate --mlir-to-llvmir %s | opt -mtriple=x86_64-unknown-none -passes=globalopt -x86-use-coldcc -S | FileCheck %s --check-prefix=GOPT
// RUN: mlir-translate --mlir-to-llvmir %s | opt -mtriple=x86_64-unknown-none -passes=hotcoldsplit,globalopt -hotcoldsplit-threshold=-1 -S | FileCheck %s --check-prefix=OFF
// RUN: mlir-translate --mlir-to-llvmir %s | opt -mtriple=x86_64-unknown-none -passes=hotcoldsplit -hotcoldsplit-threshold=-1 -x86-use-coldcc | llc -O2 -mtriple=x86_64-unknown-none | FileCheck %s --check-prefix=ASM

// SPLIT-DAG: call coldcc void @hot.cold.1(
// SPLIT-DAG: define internal coldcc void @hot.cold.1(
// GOPT-DAG: call coldcc void @refill(
// GOPT-DAG: define internal coldcc void @refill(
// OFF-NOT: coldcc
// The outlined slow path saves the caller-saved registers it uses.
// ASM-LABEL: hot.cold.1:
// ASM: pushq %rdi
module {
  llvm.func @report(i64) attributes {passthrough = ["cold", "noinline"]}
  llvm.func @grow(i64)
  llvm.func @hot(%x: i64, %y: i64) -> i64 {
    %z = llvm.mlir.constant(0 : i64) : i64
    %c = llvm.icmp "eq" %x, %z : i64
    llvm.cond_br %c, ^slow, ^fast
  ^slow:
    llvm.call @report(%y) : (i64) -> ()
    llvm.call @report(%x) : (i64) -> ()
    llvm.br ^fast
  ^fast:
    %s = llvm.add %x, %y : i64
    llvm.return %s : i64
  }
  llvm.func internal @refill(%n: i64) attributes {passthrough = ["noinline"]} {
    llvm.call @grow(%n) : (i64) -> ()
    llvm.return
  }
  llvm.func @alloc(%n: i64) -> i64 {
    %z = llvm.mlir.constant(0 : i64) : i64
    %c = llvm.icmp "eq" %n, %z : i64
    llvm.cond_br %c weights([1, 1000]), ^slow, ^fast
  ^slow:
    llvm.call @refill(%n) : (i64) -> ()
    llvm.br ^fast
  ^fast:
    %r = llvm.mul %n, %n : i64
    llvm.return %r : i64
  }
}
