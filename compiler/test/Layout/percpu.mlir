// RUN: r0-opt --ring0-lower-layout="defs=%S/Inputs/defs" %s | FileCheck %s
// RUN: r0-opt --ring0-lower-layout="defs=%S/Inputs/defs" %s | r0-opt --convert-func-to-llvm --convert-arith-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | llc -O2 -mtriple=x86_64-unknown-none | FileCheck %s --check-prefix=ASM
// RUN: r0-opt --split-input-file --verify-diagnostics --ring0-lower-layout="defs=%S/Inputs/defs" %S/Inputs/percpu-invalid.mlir

// Remote blocks: the array is declared from MAX_CPUS x size(@percpu).
// CHECK: llvm.mlir.global external @percpu_blocks() {addr_space = 0 : i32, alignment = 512 : i64} : !llvm.array<256 x i8>

// CHECK-LABEL: func.func @local
func.func @local() -> !llvm.ptr {
  // CHECK: %[[GS:.*]] = llvm.mlir.zero : !llvm.ptr<256>
  // CHECK: %[[BASE:.*]] = llvm.load %[[GS]] {alignment = 8 : i64} : !llvm.ptr<256> -> !llvm.ptr
  // CHECK: llvm.getelementptr inbounds %[[BASE]][16] : (!llvm.ptr) -> !llvm.ptr, i8
  %p = work.percpu_ref @percpu::@node
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @remote
func.func @remote(%cpu: i64) -> !llvm.ptr {
  // CHECK: %[[A:.*]] = llvm.mlir.addressof @percpu_blocks
  // CHECK: %[[M:.*]] = llvm.mul %arg0, %{{.*}} : i64
  // CHECK: %[[I:.*]] = llvm.add %[[M]], %{{.*}} : i64
  // CHECK: llvm.getelementptr inbounds %[[A]][%[[I]]]
  %p = work.percpu_ref_of %cpu, @percpu::@buf
  return %p : !llvm.ptr
}

// One gs-relative add without lock prefix (only the owner writes its block).
// CHECK-LABEL: func.func @add
// ASM-LABEL: add:
// ASM-NOT: lock
// ASM: addq %rdi, %gs:8
func.func @add(%n: i64) {
  // CHECK: llvm.inline_asm has_side_effects "addq $0, %gs:8", "ir,~{memory},~{flags}" %arg0 : (i64) -> ()
  work.percpu_add @percpu::@count, %n : i64
  return
}
