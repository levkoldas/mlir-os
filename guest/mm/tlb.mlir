// Synchronous TLB shootdown (spec 33.7 "batch TLB invalidations"): after
// changing or removing a translation, tlb_shootdown returns once every
// CPU has flushed its TLB.  The Linux flush_tlb_others pattern with a
// generation counter instead of per-request masks:
//
//   the initiator bumps @tlb_gen to g, flushes its own TLB (CR3 reload,
//   no global pages exist), sends vector TLB_VECTOR to all other CPUs
//   (one ICR write, shorthand all-excluding-self) and waits until every
//   started CPU's @seen word is >= g;
//   the IPI handler (r0_irq, core/idt.mlir) reloads CR3 and records the
//   generation it read before the reload.
//
// A batch of PTE changes therefore costs one IPI round, whatever its
// size.  Concurrent initiators share rounds: a CPU's flush covers every
// generation up to the one it read.  A waiter must keep acknowledging
// requests aimed at itself, or two CPUs waiting on each other with
// interrupts disabled would deadlock: the wait loop calls tlb_poll, which
// flushes and records when this CPU lags.  Code that spins with
// interrupts disabled for a resource a shootdown initiator holds must
// likewise call tlb_poll (mm/mesh.mlir's write-fault wait does); spin
// locks taken with interrupts enabled need nothing.
//
// Cost: O(CPUs) per shootdown plus one IPI round trip; tlb_ipi and
// tlb_poll O(1).
//
//   tlb_shootdown()      flush every CPU's TLB; returns when all did
//   tlb_ipi()            TLB_VECTOR handler (interrupts off)
//   tlb_poll()           acknowledge a pending request on this CPU
module {
  llvm.mlir.global internal @tlb_gen(0 : i64) {alignment = 64 : i64} : i64
  // Per CPU, one cache line each: the generation its last flush covers.
  llvm.mlir.global internal @seen(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  llvm.mlir.global external @cpu_count() : i64

  llvm.func @cpu_id() -> i64
  llvm.func @lapic_write(i64, i32)

  func.func private @seen_of(%cpu: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %g = llvm.mlir.addressof @seen : !llvm.ptr
    %o = arith.muli %cpu, %c8 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Flushes this CPU's TLB and records generation g (monotonic max).
  func.func private @flush_record(%g: i64) {
    %cr3 = native.cr_read 3
    native.cr_write 3, %cr3
    %cpu = llvm.call @cpu_id() : () -> i64
    %sp = func.call @seen_of(%cpu) : (i64) -> !llvm.ptr
    %o = llvm.atomicrmw umax %sp, %g release {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  func.func @tlb_ipi() {
    %gg = llvm.mlir.addressof @tlb_gen : !llvm.ptr
    %g = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    func.call @flush_record(%g) : (i64) -> ()
    return
  }

  func.func @tlb_poll() {
    %gg = llvm.mlir.addressof @tlb_gen : !llvm.ptr
    %g = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %sp = func.call @seen_of(%cpu) : (i64) -> !llvm.ptr
    %s = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %lag = arith.cmpi ult, %s, %g : i64
    scf.if %lag {
      func.call @flush_record(%g) : (i64) -> ()
    }
    return
  }

  func.func @tlb_shootdown() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gg = llvm.mlir.addressof @tlb_gen : !llvm.ptr
    // The PTE stores before this RMW are visible to every CPU that reads
    // the new generation.
    %old = llvm.atomicrmw add %gg, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    %g = arith.addi %old, %c1 : i64
    func.call @flush_record(%g) : (i64) -> ()
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %others = arith.cmpi ugt, %n, %c1 : i64
    scf.if %others {
      // ICR: fixed delivery, all excluding self (shorthand 3 << 18).
      %icr = arith.constant 768 : i64
      %vec = layout.constant @TLB_VECTOR
      %sh = arith.constant 786432 : i64
      %cmd64 = arith.ori %sh, %vec : i64
      %cmd = arith.trunci %cmd64 : i64 to i32
      llvm.call @lapic_write(%icr, %cmd) : (i64, i32) -> ()
      scf.for %cpu = %c0 to %n step %c1 : i64 {
        %sp = func.call @seen_of(%cpu) : (i64) -> !llvm.ptr
        scf.while : () -> () {
          %s = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %behind = arith.cmpi ult, %s, %g : i64
          scf.if %behind {
            func.call @tlb_poll() : () -> ()
            native.pause
          }
          scf.condition(%behind)
        } do {
          scf.yield
        }
      }
    }
    return
  }
}
