// NMI watchdog: detects a kernel in which no task runs any more (every
// CPU spinning with interrupts disabled, a lost wake-up, a timer that never
// fires), which nothing that needs a timer interrupt or a task (the test
// runner's per-test watchdog task among them) can report.  The split is
// Linux's lockup detectors' (Documentation/admin-guide/lockup-watchdogs.rst):
// progress is proven by ordinary scheduling, the check runs in a
// non-maskable interrupt.
//
// Heartbeat: a task (interactive class) stores every CPU's KVM steal time
// (kvm_steal_ns) in @beat_steal and monotonic_ns() in @beat, then sleeps
// 1 s (sched/timer.mlir sleep_ns), forever.  The stall is the time since
// the beat less the most steal time any CPU accrued since (the heartbeat
// may wait on any CPU; time the host did not run the guest is no guest
// stall: a starved host otherwise tripped the watchdog while tasks still
// switched).  KVM publishes a vCPU's steal time when it next enters the
// guest, so a vCPU the host still holds counts what it had then; the
// steal records live in guest memory under their version seqlock, so
// reading them in the NMI takes no lock.
// Check: an HPET timer (IA-PC HPET specification 1.0a, §2.3.9) in periodic
// mode with a 1 s period is routed through the I/O APIC with NMI
// delivery to CPU 0 (io/ioapic.mlir mode bit 2), so it interrupts CPU 0
// whatever its interrupt flag; r0_exception's NMI branch (core/idt.mlir)
// calls nmiwd_stalled_ms and panics when that stall is longer than
// 20 s: the report shows the frame CPU 0 was interrupted
// in, its backtrace and every CPU's trace ring, and the panic's NMI
// broadcast parks the other CPUs.
// The timer is the highest-numbered one with periodic capability (timer 0
// may carry the legacy replacement route), the GSI the highest one of its
// route capability that an I/O APIC owns.
//
//   nmiwd_start() -> 0 | -ENODEV (no HPET, no periodic timer, or no GSI of
//       its route capability on an I/O APIC) | -ENOMEM (no heartbeat task)
//   nmiwd_stalled_ms() -> 0 while the heartbeat is recent (or not started),
//       else the stall in milliseconds (since the beat, less steal);
//       NMI-safe: no lock, no allocation, no store
// Costs: one task wake-up and one NMI per second, O(CPUs) steal reads per
// beat and per late check; O(timers + 32) setup.
module {
  // monotonic_ns of the last heartbeat; 0 until nmiwd_start.
  llvm.mlir.global internal @beat(0 : i64) {alignment = 64 : i64} : i64
  // Every CPU's KVM steal time (ns, -1 unknown) at the last heartbeat.
  llvm.mlir.global internal @beat_steal(dense<-1> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global external @acpi_hpet_base() : i64
  llvm.func @kvm_steal_snap(!llvm.ptr)
  llvm.func @kvm_unstolen_ns(!llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @ioapic_route_gsi(i64, i64, i64, i64) -> i64

  func.func private @heartbeat(%unused: !llvm.ptr) -> i64 {
    %period = arith.constant 1000000000 : i64
    %bg = llvm.mlir.addressof @beat : !llvm.ptr
    scf.while : () -> () {
      %sg = llvm.mlir.addressof @beat_steal : !llvm.ptr
      llvm.call @kvm_steal_snap(%sg) : (!llvm.ptr) -> ()
      %now = llvm.call @monotonic_ns() : () -> i64
      llvm.store %now, %bg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %s = llvm.call @sleep_ns(%period) : (i64) -> i1
      %t = arith.constant true
      scf.condition(%t)
    } do {
      scf.yield
    }
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @nmiwd_stalled_ms() -> i64 {
    %c0 = arith.constant 0 : i64
    %stall = arith.constant 20000000000 : i64
    %million = arith.constant 1000000 : i64
    %bg = llvm.mlir.addressof @beat : !llvm.ptr
    %b = llvm.load %bg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %started = arith.cmpi ne, %b, %c0 : i64
    %r = scf.if %started -> (i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %d0 = arith.subi %now, %b : i64
      %late0 = arith.cmpi sgt, %d0, %stall : i64
      // Time the host did not run the guest is no stall of the guest's:
      // the heartbeat may wait on any CPU, so the most steal any CPU
      // accrued since the beat comes off.
      %d = scf.if %late0 -> (i64) {
        %sgb = llvm.mlir.addressof @beat_steal : !llvm.ptr
        %x = llvm.call @kvm_unstolen_ns(%sgb, %d0) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %d0 : i64
      }
      %late = arith.cmpi sgt, %d, %stall : i64
      // Rounded up: a stall just past 20 s reads above 20000 ms.
      %up = arith.constant 999999 : i64
      %dr = arith.addi %d, %up : i64
      %ms = arith.divui %dr, %million : i64
      %v = arith.select %late, %ms, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Register `off` of the HPET block at base.
  func.func private @reg(%base: i64, %off: i64) -> !llvm.ptr {
    %a = arith.addi %base, %off : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  // The highest timer with periodic capability (PER_INT_CAP, bit 4) and a
  // non-empty route capability (bits 32..63 of its configuration), or -1.
  func.func private @pick_timer(%base: i64, %ntim: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %x100 = arith.constant 256 : i64
    %x20 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %ntim step %c1 iter_args(%best = %cm1) -> (i64) : i64 {
      %o0 = arith.muli %i, %x20 : i64
      %o = arith.addi %o0, %x100 : i64
      %p = func.call @reg(%base, %o) : (i64, i64) -> !llvm.ptr
      %cfg = native.mmio_load %p : i64
      %per = arith.andi %cfg, %c16 : i64
      %route = arith.shrui %cfg, %c32 : i64
      %k0 = arith.cmpi ne, %per, %c0 : i64
      %k1 = arith.cmpi ne, %route, %c0 : i64
      %k = arith.andi %k0, %k1 : i1
      %nb = arith.select %k, %i, %best : i64
      scf.yield %nb : i64
    }
    return %r : i64
  }

  // Routes the highest GSI of `cap` an I/O APIC owns as an edge-triggered,
  // active-high NMI to CPU 0: the GSI, or -ENODEV.
  func.func private @route_nmi(%cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %enodev = arith.constant -19 : i64
    %r = scf.for %k = %c0 to %c32 step %c1 iter_args(%got = %enodev) -> (i64) : i64 {
      %done = arith.cmpi sge, %got, %c0 : i64
      %next = scf.if %done -> (i64) {
        scf.yield %got : i64
      } else {
        %g0 = arith.constant 31 : i64
        %g = arith.subi %g0, %k : i64
        %b0 = arith.shrui %cap, %g : i64
        %b = arith.andi %b0, %c1 : i64
        %set = arith.cmpi ne, %b, %c0 : i64
        %v = scf.if %set -> (i64) {
          %e = llvm.call @ioapic_route_gsi(%g, %c0, %c0, %c4) : (i64, i64, i64, i64) -> i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          %w = arith.select %ok, %g, %enodev : i64
          scf.yield %w : i64
        } else {
          scf.yield %enodev : i64
        }
        scf.yield %v : i64
      }
      scf.yield %next : i64
    }
    return %r : i64
  }

  func.func @nmiwd_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c32 = arith.constant 32 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %bg0 = llvm.mlir.addressof @acpi_hpet_base : !llvm.ptr
    %base = llvm.load %bg0 : !llvm.ptr -> i64
    %has = arith.cmpi ne, %base, %c0 : i64
    cf.cond_br %has, ^caps, ^out(%enodev : i64)
  ^caps:
    // General capabilities (0x00): NUM_TIM_CAP bits 8..12 (timers - 1),
    // COUNTER_CLK_PERIOD bits 32..63 (femtoseconds).
    %gp = func.call @reg(%base, %c0) : (i64, i64) -> !llvm.ptr
    %gcap = native.mmio_load %gp : i64
    %period = arith.shrui %gcap, %c32 : i64
    %nt0 = arith.shrui %gcap, %c8 : i64
    %m5 = arith.constant 31 : i64
    %nt1 = arith.andi %nt0, %m5 : i64
    %ntim = arith.addi %nt1, %c1 : i64
    %pok = arith.cmpi ne, %period, %c0 : i64
    %n = func.call @pick_timer(%base, %ntim) : (i64, i64) -> i64
    %tok = arith.cmpi sge, %n, %c0 : i64
    %usable = arith.andi %pok, %tok : i1
    cf.cond_br %usable, ^route, ^out(%enodev : i64)
  ^route:
    %x100 = arith.constant 256 : i64
    %x20 = arith.constant 32 : i64
    %to0 = arith.muli %n, %x20 : i64
    %to = arith.addi %to0, %x100 : i64
    %cfgp = func.call @reg(%base, %to) : (i64, i64) -> !llvm.ptr
    %tc = arith.addi %to, %c8 : i64
    %cmpp = func.call @reg(%base, %tc) : (i64, i64) -> !llvm.ptr
    %cfg = native.mmio_load %cfgp : i64
    %cap = arith.shrui %cfg, %c32 : i64
    %gsi = func.call @route_nmi(%cap) : (i64) -> i64
    %routed = arith.cmpi sge, %gsi, %c0 : i64
    cf.cond_br %routed, ^beat, ^out(%gsi : i64)
  ^beat:
    // The heartbeat runs before the first NMI can look at it.
    %sg0 = llvm.mlir.addressof @beat_steal : !llvm.ptr
    llvm.call @kvm_steal_snap(%sg0) : (!llvm.ptr) -> ()
    %now0 = llvm.call @monotonic_ns() : () -> i64
    %bg = llvm.mlir.addressof @beat : !llvm.ptr
    llvm.store %now0, %bg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %fp = work.fn_addr @heartbeat
    %interactive = arith.constant 0 : i32
    %t = llvm.call @sched_spawn(%fp, %null, %interactive) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %spawned = llvm.icmp "ne" %t, %null : !llvm.ptr
    cf.cond_br %spawned, ^arm, ^nomem
  ^nomem:
    llvm.store %c0, %bg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^out(%enomem : i64)
  ^arm:
    llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    // Counter running (general configuration 0x10, ENABLE_CNF bit 0).
    %c16 = arith.constant 16 : i64
    %genp = func.call @reg(%base, %c16) : (i64, i64) -> !llvm.ptr
    %gen = native.mmio_load %genp : i64
    %on = arith.ori %gen, %c1 : i64
    native.mmio_store %genp, %on : i64
    // Timer configuration: edge (INT_TYPE bit 1 clear), INT_ENB (bit 2),
    // periodic (TYPE bit 3), VAL_SET (bit 6), 64-bit (32MODE bit 8 clear),
    // INT_ROUTE bits 9..13 = gsi, FSB delivery (bit 14) off.  With VAL_SET
    // the first comparator write sets the first expiry, the second one the
    // period (the sequence of Linux's hpet_set_periodic).
    %clear = arith.constant 32590 : i64
    %keepm = arith.constant -1 : i64
    %inv = arith.xori %clear, %keepm : i64
    %kept = arith.andi %cfg, %inv : i64
    %bits = arith.constant 76 : i64
    %rt = arith.shli %gsi, %c9 : i64
    %c0f = arith.ori %kept, %bits : i64
    %ncfg = arith.ori %c0f, %rt : i64
    %fs = arith.constant 1000000000000000 : i64
    %ticks = arith.divui %fs, %period : i64
    %ctrp = arith.constant 240 : i64
    %cp = func.call @reg(%base, %ctrp) : (i64, i64) -> !llvm.ptr
    %ctr = native.mmio_load %cp : i64
    %first = arith.addi %ctr, %ticks : i64
    native.mmio_store %cfgp, %ncfg : i64
    native.mmio_store %cmpp, %first : i64
    native.mmio_store %cmpp, %ticks : i64
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
