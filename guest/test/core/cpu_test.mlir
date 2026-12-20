// SMP bring-up test (core/cpu.mlir).
//
// test_cpu_bringup: after the parallel bring-up every MADT processor (up
// to MAX_CPUS) is online and the logical ids are exactly what the serial
// bring-up assigned: the BSP is 0 and the APs follow MADT order, each with
// its own per-CPU block (cpu_id, APIC id read back by the AP itself) and
// its MADT/SRAT node, whatever order the APs arrived in.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global external @acpi_cpu_count() : i64
  llvm.mlir.global external @acpi_cpu_node() : !llvm.array<64 x i64>
  llvm.func @acpi_apic_id(i64) -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @sched_cpu_node(i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_cpu_bringup() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %ag = llvm.mlir.addressof @acpi_cpu_count : !llvm.ptr
    %madt = llvm.load %ag : !llvm.ptr -> i64
    %max = layout.constant @MAX_CPUS
    %want0 = arith.maxui %madt, %c1 : i64
    %want = arith.minui %want0, %max : i64
    %acc0 = func.call @t_expect_eq(%c0, %n, %want, %c1) : (i64, i64, i64, i64) -> i64
    %bsp = llvm.call @cpu_apic_id(%c0) : (i64) -> i64
    %nodes = llvm.mlir.addressof @acpi_cpu_node : !llvm.ptr
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %r:2 = scf.for %i = %c0 to %want step %c1 iter_args(%acc = %acc0, %next = %c1) -> (i64, i64) : i64 {
      %apic = llvm.call @acpi_apic_id(%i) : (i64) -> i64
      %isbsp = arith.cmpi eq, %apic, %bsp : i64
      %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %node = llvm.load %np : !llvm.ptr -> i64
      %o:2 = scf.if %isbsp -> (i64, i64) {
        %bn = llvm.call @sched_cpu_node(%c0) : (i64) -> i64
        %a = func.call @t_expect_eq(%acc, %bn, %node, %c2) : (i64, i64, i64, i64) -> i64
        scf.yield %a, %next : i64, i64
      } else {
        %got = llvm.call @cpu_apic_id(%next) : (i64) -> i64
        %a1 = func.call @t_expect_eq(%acc, %got, %apic, %c3) : (i64, i64, i64, i64) -> i64
        %cid = work.percpu_ref_of %next, @percpu::@cpu_id
        %id = llvm.load %cid : !llvm.ptr -> i64
        %a2 = func.call @t_expect_eq(%a1, %id, %next, %c4) : (i64, i64, i64, i64) -> i64
        %gn = llvm.call @sched_cpu_node(%next) : (i64) -> i64
        %a3 = func.call @t_expect_eq(%a2, %gn, %node, %c2) : (i64, i64, i64, i64) -> i64
        %n1 = arith.addi %next, %c1 : i64
        scf.yield %a3, %n1 : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0 : i64
  }
}
