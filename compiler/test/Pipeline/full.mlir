// The whole guest pipeline on a module that uses every ring0 dialect; the
// result must contain no ring0 op and translate to LLVM IR.
// RUN: r0-opt %s --ring0-guest-lowering="defs=%S/Inputs/layout" | FileCheck %s
// RUN: r0-opt %s --ring0-guest-lowering="defs=%S/Inputs/layout" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=IR

// CHECK-NOT: {{(layout|native|work|io|data|algo|render)\.}}
// Every definition, the outlined parallel-loop body included, gets
// noredzone (interrupts push below the stack pointer), stack probes and
// the frame budget.
// IR-DAG: define i64 @everything({{.*}}) #[[NRZ:[0-9]+]]
// IR-DAG: define void @isr({{.*}}) #[[NRZ]]
// IR-DAG: define internal void @everything__pfor({{.*}}) #[[NRZ]]
// IR-DAG: attributes #[[NRZ]] = { noredzone {{.*}}"probe-stack"="inline-asm" "ring0-max-frame"="8192" }
module {
  func.func private @task(%a: !llvm.ptr) -> i64 {
    %c = arith.constant 0 : i64
    return %c : i64
  }
  func.func @isr(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 40 : i64, last = 40 : i64, ist = 0 : i64}]} {
    return
  }
  func.func @everything(%p: !llvm.ptr, %n: i64, %q: !llvm.ptr, %h: i16, %x: f64, %pk: i1) -> i64 {
    %fl = native.irq_save
    native.irq_restore %fl
    %one = arith.constant 1 : i64
    work.percpu_add @percpu::@count, %one : i64
    %b = layout.load %p, @rec::@b : !llvm.ptr -> i64
    %z = arith.constant 0 : i64
    work.parallel_for %z to %n {
    ^bb0(%i: i64):
      %pp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %i, %pp : i64, !llvm.ptr
      work.parallel_yield
    }
    %fa = work.fn_addr @task
    %t = work.spawn @task(%fa) batch
    %r = work.join %t
    io.vq_publish %q, %h, %pk
    %st = data.cow_commit %p, %n
    %seed = arith.constant 0 : i32
    %crc = algo.crc crc32c %seed, %p, %n
    render.blit %p, %p, %n, %n, %n, %n
    %e = math.exp %x : f64
    %ei = arith.fptosi %e : f64 to i64
    %s1 = arith.addi %b, %r : i64
    %s2 = arith.addi %s1, %st : i64
    %s3 = arith.addi %s2, %ei : i64
    return %s3 : i64
  }
}
