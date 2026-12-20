// Return values of `coldcc` functions (build/llvm-patches/0003).  X86 lowers
// coldcc on x86-64 with the most-registers callee-saved set
// (CSR_64_MostRegs: every GPR but RAX, and XMM0-15), which holds the
// registers that carry return values after RAX: RDX and RCX for
// aggregates, XMM0-3 for floating point and vectors.  Those leave the
// callee-saved set of a function that returns values in them, as for
// preserve_most: the callee neither saves nor restores them, and its
// callers take them as defined by the call.  Upstream kept them
// callee-saved, so the epilogue restored the caller's registers over the
// result: in a profile-use image, hot/cold splitting outlined a region of
// the glyph decoder returning (points, flag offset, status) in RAX, RDX and
// RCX (`fill.cold.1`), and the caller read its own stale RCX as the status.
// RUN: mlir-translate --mlir-to-llvmir %s | llc -O2 -mtriple=x86_64-unknown-none -relocation-model=static -code-model=kernel | FileCheck %s
// RUN: mlir-translate --mlir-to-llvmir %s | llc -O2 -mtriple=x86_64-unknown-none -relocation-model=static -code-model=kernel -stop-after=finalize-isel | FileCheck %s --check-prefix=CALLER

// Three i64 results in RAX, RDX and RCX: nothing saved or restored.
// CHECK-LABEL: three:
// CHECK-NOT: push
// CHECK: movq 8(%rdi), %rdx
// CHECK-NOT: pop
// CHECK: retq
// float and double results in XMM0 and XMM1: no spill or reload.
// CHECK-LABEL: flt:
// CHECK-NOT: movap
// CHECK: retq
// The calls preserve the rest of CSR_64_MostRegs (the mask runs from RBX
// to RDI to RSI: RCX and RDX are out; XMM0 and XMM1 are out for @flt) and
// define the result registers.
// CALLER-LABEL: name: use
// CALLER: CALL64pcrel32 @three, CustomRegMask({{.*}}$rbx,$rdi,$rsi,{{.*}},$xmm0,$xmm1,{{.*}}), {{.*}}implicit-def $rax, implicit-def $rdx, implicit-def $rcx
// CALLER: CALL64pcrel32 @flt, CustomRegMask({{.*}},$r15,$xmm2,{{.*}}), {{.*}}implicit-def $xmm0, implicit-def $xmm1
module {
  llvm.func internal coldcc @three(%p: !llvm.ptr) -> !llvm.struct<(i64, i64, i64)> attributes {passthrough = ["noinline"]} {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %a = llvm.load %p : !llvm.ptr -> i64
    %q = llvm.getelementptr %p[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %b = llvm.load %q : !llvm.ptr -> i64
    %c = llvm.add %a, %b : i64
    %u = llvm.mlir.poison : !llvm.struct<(i64, i64, i64)>
    %r0 = llvm.insertvalue %a, %u[0] : !llvm.struct<(i64, i64, i64)>
    %r1 = llvm.insertvalue %b, %r0[1] : !llvm.struct<(i64, i64, i64)>
    %r2 = llvm.insertvalue %c, %r1[2] : !llvm.struct<(i64, i64, i64)>
    llvm.return %r2 : !llvm.struct<(i64, i64, i64)>
  }
  llvm.func internal coldcc @flt(%x: f32, %y: f64) -> !llvm.struct<(f32, f64)> attributes {passthrough = ["noinline"]} {
    %a = llvm.fmul %x, %x : f32
    %b = llvm.fadd %y, %y : f64
    %u = llvm.mlir.poison : !llvm.struct<(f32, f64)>
    %r0 = llvm.insertvalue %a, %u[0] : !llvm.struct<(f32, f64)>
    %r1 = llvm.insertvalue %b, %r0[1] : !llvm.struct<(f32, f64)>
    llvm.return %r1 : !llvm.struct<(f32, f64)>
  }
  llvm.func @use(%p: !llvm.ptr, %x: f32, %y: f64) -> i64 {
    %r = llvm.call coldcc @three(%p) : (!llvm.ptr) -> !llvm.struct<(i64, i64, i64)>
    %a = llvm.extractvalue %r[0] : !llvm.struct<(i64, i64, i64)>
    %b = llvm.extractvalue %r[1] : !llvm.struct<(i64, i64, i64)>
    %c = llvm.extractvalue %r[2] : !llvm.struct<(i64, i64, i64)>
    %f = llvm.call coldcc @flt(%x, %y) : (f32, f64) -> !llvm.struct<(f32, f64)>
    %fa = llvm.extractvalue %f[0] : !llvm.struct<(f32, f64)>
    %fb = llvm.extractvalue %f[1] : !llvm.struct<(f32, f64)>
    %fi = llvm.fptosi %fa : f32 to i64
    %gi = llvm.fptosi %fb : f64 to i64
    %s1 = llvm.add %a, %b : i64
    %s2 = llvm.add %s1, %c : i64
    %s3 = llvm.add %s2, %fi : i64
    %s4 = llvm.add %s3, %gi : i64
    llvm.return %s4 : i64
  }
}
