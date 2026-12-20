// Device interrupt vectors (spec §8.3): every CPU has its own vector space
// 0x40..0xEF (176 vectors; 0xF0/0xF1 are the timer and reschedule IPI,
// 0xFF the LAPIC spurious vector), so a device queue gets a vector on the
// CPU that owns it and the MSI-X entry targets that CPU's APIC id
// (io/pci.mlir; through a VT-d interrupt remapping table entry when
// io/vtd_ir.mlir turned remapping on).  r0_irq (core/idt.mlir) hands every vector in the range to
// irq_dispatch, which calls the handler registered for (this CPU, vector)
// with interrupts disabled; the LAPIC EOI follows in r0_irq.
//
//   irq_vector_alloc(cpu) -> vector | -EINVAL (cpu >= 64) | -ENOSPC
//   irq_register(cpu, vector, fn(ctx), ctx) -> 0 | -EINVAL
//   irq_vector_free(cpu, vector)          handler removed, vector reusable
//   irq_dispatch(vector) -> i1            false: nothing registered
//   irq_unhandled() -> count of interrupts that found no handler
//
// Table: 64 CPUs x 176 vectors x `layout.struct @irq_slot`
// (guest/layout/msix.mlir).  An allocated vector without a
// handler holds fn = 1 (reserved).  The handler is published with a
// release store after its context, so dispatch reads a consistent pair.
// Allocation is lock-free: a slot is claimed by one CAS of fn 0 -> 1 on
// the first free-looking vector of the CPU's row (a failed CAS moves on to
// the next vector), and freeing stores 0; allocations on different CPUs'
// rows touch disjoint cache lines and allocations on one row never wait
// for each other (there was one global lock over all 64 rows).  O(176)
// loads worst case per allocation.
module {
  llvm.mlir.global internal @irq_tab(dense<0> : tensor<22528xi64>) {alignment = 64 : i64} : !llvm.array<22528 x i64>
  llvm.mlir.global internal @irq_missed(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @cpu_id() -> i64

  // Slot of (cpu, vector), or null when either is out of range.
  func.func private @slot(%cpu: i64, %vec: i64) -> !llvm.ptr {
    %ncpu = layout.constant @MAX_CPUS
    %c176 = arith.constant 176 : i64
    %vlo = arith.constant 64 : i64
    %vhi = arith.constant 239 : i64
    %cok = arith.cmpi ult, %cpu, %ncpu : i64
    %v1 = arith.cmpi uge, %vec, %vlo : i64
    %v2 = arith.cmpi ule, %vec, %vhi : i64
    %vok = arith.andi %v1, %v2 : i1
    %ok = arith.andi %cok, %vok : i1
    %r = scf.if %ok -> (!llvm.ptr) {
      %t = llvm.mlir.addressof @irq_tab : !llvm.ptr
      %rel = arith.subi %vec, %vlo : i64
      %row = arith.muli %cpu, %c176 : i64
      %i = arith.addi %row, %rel : i64
      %ssz = layout.size @irq_slot
      %o = arith.muli %i, %ssz : i64
      %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %p : !llvm.ptr
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @irq_vector_alloc(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c240 = arith.constant 240 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %ncpu = layout.constant @MAX_CPUS
    %cok = arith.cmpi ult, %cpu, %ncpu : i64
    %r = scf.if %cok -> (i64) {
      %found = scf.while (%v = %c64) : (i64) -> i64 {
        %in = arith.cmpi ult, %v, %c240 : i64
        %more = scf.if %in -> (i1) {
          %s = func.call @slot(%cpu, %v) : (i64, i64) -> !llvm.ptr
          %f = layout.load %s, @irq_slot::@fn atomic monotonic : !llvm.ptr -> i64
          %free = arith.cmpi eq, %f, %c0 : i64
          %won = scf.if %free -> (i1) {
            %fp = layout.addr %s, @irq_slot::@fn : !llvm.ptr
            %pair = llvm.cmpxchg %fp, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
            %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
            scf.yield %ok : i1
          } else {
            %f0 = arith.constant false
            scf.yield %f0 : i1
          }
          %t = arith.constant true
          %keep = arith.xori %won, %t : i1
          scf.yield %keep : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%more) %v : i64
      } do {
      ^bb0(%v: i64):
        %v1 = arith.addi %v, %c1 : i64
        scf.yield %v1 : i64
      }
      %got = arith.cmpi ult, %found, %c240 : i64
      %res = arith.select %got, %found, %enospc : i64
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @irq_register(%cpu: i64, %vec: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %s = func.call @slot(%cpu, %vec) : (i64, i64) -> !llvm.ptr
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %ok = arith.cmpi ne, %si, %c0 : i64
    %r = scf.if %ok -> (i64) {
      layout.store %ctx, %s, @irq_slot::@ctx : !llvm.ptr, !llvm.ptr
      %fi = llvm.ptrtoint %fn : !llvm.ptr to i64
      layout.store %fi, %s, @irq_slot::@fn atomic release : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @irq_vector_free(%cpu: i64, %vec: i64) {
    %c0 = arith.constant 0 : i64
    %s = func.call @slot(%cpu, %vec) : (i64, i64) -> !llvm.ptr
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %ok = arith.cmpi ne, %si, %c0 : i64
    scf.if %ok {
      // Only fn: once it is 0 another CPU may claim the slot and write its
      // own context (irq_register writes ctx before it publishes fn).
      layout.store %c0, %s, @irq_slot::@fn atomic release : i64, !llvm.ptr
    }
    return
  }

  func.func @irq_dispatch(%vec: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %s = func.call @slot(%cpu, %vec) : (i64, i64) -> !llvm.ptr
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %ok = arith.cmpi ne, %si, %c0 : i64
    %fn = scf.if %ok -> (i64) {
      %f = layout.load %s, @irq_slot::@fn atomic acquire : !llvm.ptr -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    %live = arith.cmpi ugt, %fn, %c1 : i64
    scf.if %live {
      %ctx = layout.load %s, @irq_slot::@ctx : !llvm.ptr -> !llvm.ptr
      %fp = llvm.inttoptr %fn : i64 to !llvm.ptr
      llvm.call %fp(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
    } else {
      %m = llvm.mlir.addressof @irq_missed : !llvm.ptr
      %o = llvm.atomicrmw add %m, %c1 monotonic : !llvm.ptr, i64
    }
    return %live : i1
  }

  func.func @irq_unhandled() -> i64 {
    %m = llvm.mlir.addressof @irq_missed : !llvm.ptr
    %v = llvm.load %m atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
}
