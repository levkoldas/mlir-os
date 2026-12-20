// Local APIC (xAPIC MMIO) and the per-CPU one-shot timer.
//
// Timer (spec 20.3).  With TSC-deadline mode (CPUID.1:ECX[24]; Intel SDM
// Vol. 3A 11.5.4.1) a deadline is one WRMSR of the absolute TSC value to
// IA32_TSC_DEADLINE.  Without it the timer runs in one-shot mode (LVT timer
// mode 00): the BSP measures the timer's count rate once against the
// clock (core/clock.mlir) with the divider at 1, over 10 ms, as a Q32
// counts-per-ns factor; arming writes the initial count
// ceil(ns * rate) clamped to [1, 2^32 - 1] (a longer delay fires early and
// the timer code re-arms, sched/timer.mlir).  Every CPU programs its own
// divide register.  Logged once as "lapic: timer tsc-deadline" or
// "lapic: timer one-shot <counts/s>".  lapic_timer_disarm stops either
// mode (deadline 0, initial count 0) for a CPU with no event to wait for.
//
// EOI goes through KVM's PV-EOI word first (per CPU, percpu offset 40): when
// the hypervisor set bit 0, clearing it acknowledges the interrupt without
// an MMIO exit.
module {
  llvm.mlir.global external @lapic_base(4276092928 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pveoi_enabled(0 : i64) {alignment = 8 : i64} : i64
  // 1: TSC-deadline mode; 0: one-shot with @lapic_rate_q32 counts per ns.
  llvm.mlir.global internal @tsc_dl(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @lapic_rate_q32(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_dl("lapic: timer tsc-deadline\0A\00")
  llvm.mlir.global internal constant @msg_os("lapic: timer one-shot \00")
  llvm.mlir.global internal constant @msg_norate("lapic: one-shot timer does not count\00")
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @clock_ns_to_cycles(i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func private @reg(%off: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @lapic_base : !llvm.ptr
    %b = llvm.load %g : !llvm.ptr -> i64
    %a = arith.addi %b, %off : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @lapic_write(%off: i64, %v: i32) {
    %p = func.call @reg(%off) : (i64) -> !llvm.ptr
    native.mmio_store %p, %v : i32
    return
  }

  func.func @lapic_read(%off: i64) -> i32 {
    %p = func.call @reg(%off) : (i64) -> !llvm.ptr
    %v = native.mmio_load %p : i32
    return %v : i32
  }

  func.func @lapic_id() -> i32 {
    %off = arith.constant 32 : i64
    %v = func.call @lapic_read(%off) : (i64) -> i32
    %c24 = arith.constant 24 : i32
    %id = arith.shrui %v, %c24 : i32
    return %id : i32
  }

  // Enables PV-EOI for this CPU when KVM offers it (CPUID 0x40000001 bit 6).
  func.func private @pveoi_cpu_init() {
    %leaf = arith.constant 1073741825 : i32
    %zero = arith.constant 0 : i32
    %a, %b, %c, %d = native.cpuid %leaf, %zero
    %bit = arith.constant 64 : i32
    %f = arith.andi %a, %bit : i32
    %has = arith.cmpi ne, %f, %zero : i32
    scf.if %has {
      %w = work.percpu_ref @percpu::@pv_eoi
      %wi = llvm.ptrtoint %w : !llvm.ptr to i64
      %one = arith.constant 1 : i64
      %v = arith.ori %wi, %one : i64
      %msr = arith.constant 1263947012 : i32
      native.wrmsr %msr, %v
      %g = llvm.mlir.addressof @pveoi_enabled : !llvm.ptr
      llvm.store %one, %g : i64, !llvm.ptr
    }
    return
  }

  func.func @lapic_eoi() {
    %g = llvm.mlir.addressof @pveoi_enabled : !llvm.ptr
    %en = llvm.load %g : !llvm.ptr -> i64
    %zero = arith.constant 0 : i64
    %pv = arith.cmpi ne, %en, %zero : i64
    %done = scf.if %pv -> (i1) {
      %w = work.percpu_ref @percpu::@pv_eoi
      %mask = arith.constant -2 : i32
      %old = llvm.atomicrmw _and %w, %mask seq_cst : !llvm.ptr, i32
      %one = arith.constant 1 : i32
      %b = arith.andi %old, %one : i32
      %z = arith.constant 0 : i32
      %set = arith.cmpi ne, %b, %z : i32
      scf.yield %set : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %done {
    } else {
      %off = arith.constant 176 : i64
      %z = arith.constant 0 : i32
      func.call @lapic_write(%off, %z) : (i64, i32) -> ()
    }
    return
  }

  // Software-enable the APIC with spurious vector `vec`; mask LVT timer,
  // LINT0/1 and error until their users arm them; TPR 0.
  func.func @lapic_init(%vec: i32) {
    %masked = arith.constant 65536 : i32
    %timer = arith.constant 800 : i64
    %lint0 = arith.constant 848 : i64
    %lint1 = arith.constant 864 : i64
    %err = arith.constant 880 : i64
    func.call @lapic_write(%timer, %masked) : (i64, i32) -> ()
    func.call @lapic_write(%lint0, %masked) : (i64, i32) -> ()
    func.call @lapic_write(%lint1, %masked) : (i64, i32) -> ()
    func.call @lapic_write(%err, %masked) : (i64, i32) -> ()
    %en = arith.constant 256 : i32
    %svr = arith.ori %vec, %en : i32
    %svroff = arith.constant 240 : i64
    func.call @lapic_write(%svroff, %svr) : (i64, i32) -> ()
    %tpr = arith.constant 128 : i64
    %z = arith.constant 0 : i32
    func.call @lapic_write(%tpr, %z) : (i64, i32) -> ()
    // Timer mode: TSC-deadline when CPUID.1:ECX[24], else one-shot with
    // the divider at 1 (divide configuration 1011b).
    %c1 = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %a, %b, %c, %d = native.cpuid %c1, %c0
    %dl = arith.constant 16777216 : i32
    %h = arith.andi %c, %dl : i32
    %has = arith.cmpi ne, %h, %c0 : i32
    %g = llvm.mlir.addressof @tsc_dl : !llvm.ptr
    %hv = arith.extui %has : i1 to i64
    llvm.store %hv, %g : i64, !llvm.ptr
    scf.if %has {
    } else {
      %div = arith.constant 992 : i64
      %by1 = arith.constant 11 : i32
      func.call @lapic_write(%div, %by1) : (i64, i32) -> ()
    }
    func.call @pveoi_cpu_init() : () -> ()
    return
  }

  // BSP, once the clock runs: measures the one-shot rate when needed and
  // logs the timer mode.
  func.func @lapic_timer_init() {
    %g = llvm.mlir.addressof @tsc_dl : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %dl = arith.cmpi ne, %v, %c0 : i64
    scf.if %dl {
      %m = llvm.mlir.addressof @msg_dl : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    } else {
      %lvt = arith.constant 800 : i64
      %init = arith.constant 896 : i64
      %cur = arith.constant 912 : i64
      %masked = arith.constant 65536 : i32
      %full = arith.constant -1 : i32
      func.call @lapic_write(%lvt, %masked) : (i64, i32) -> ()
      %m0 = llvm.call @monotonic_ns() : () -> i64
      func.call @lapic_write(%init, %full) : (i64, i32) -> ()
      %win = arith.constant 10000000 : i64
      %end = arith.addi %m0, %win : i64
      scf.while : () -> () {
        %t = llvm.call @monotonic_ns() : () -> i64
        %more = arith.cmpi slt, %t, %end : i64
        scf.condition(%more)
      } do {
        native.pause
        scf.yield
      }
      %left = func.call @lapic_read(%cur) : (i64) -> i32
      %m1 = llvm.call @monotonic_ns() : () -> i64
      %z = arith.constant 0 : i32
      func.call @lapic_write(%init, %z) : (i64, i32) -> ()
      %l64 = arith.extui %left : i32 to i64
      %max = arith.constant 4294967295 : i64
      %ticks = arith.subi %max, %l64 : i64
      %ns = arith.subi %m1, %m0 : i64
      %none = arith.cmpi eq, %ticks, %c0 : i64
      scf.if %none {
        %mm = llvm.mlir.addressof @msg_norate : !llvm.ptr
        llvm.call @r0_panic(%mm, %ticks) : (!llvm.ptr, i64) -> ()
      }
      // rate = ticks / ns in Q32: ticks < 2^32, so ticks << 32 fits an
      // unsigned 64-bit word; ticks * 1e9 (counts/s) stays below 2^63 for
      // the 10 ms window up to 900 M counts.
      %c32 = arith.constant 32 : i64
      %num = arith.shli %ticks, %c32 : i64
      %q = arith.divui %num, %ns : i64
      %rg = llvm.mlir.addressof @lapic_rate_q32 : !llvm.ptr
      llvm.store %q, %rg : i64, !llvm.ptr
      %giga = arith.constant 1000000000 : i64
      %hzn = arith.muli %ticks, %giga : i64
      %hz = arith.divui %hzn, %ns : i64
      %mo = llvm.mlir.addressof @msg_os : !llvm.ptr
      llvm.call @puts(%mo) : (!llvm.ptr) -> ()
      llvm.call @putu64(%hz) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return
  }

  func.func @lapic_ap_init(%vec: i32) {
    func.call @lapic_init(%vec) : (i32) -> ()
    %eoi = arith.constant 176 : i64
    %z = arith.constant 0 : i32
    func.call @lapic_write(%eoi, %z) : (i64, i32) -> ()
    return
  }

  // Fixed-delivery IPI to physical APIC id `dest`.  The xAPIC ICR is two
  // registers: the destination (high) then the command (low, which sends).
  // Interrupts stay disabled across both writes, so a handler that sends
  // its own IPI in between cannot redirect this one, and the previous IPI
  // must have left (delivery status, ICR bit 12, Intel SDM Vol. 3A 11.6.1).
  func.func @lapic_ipi(%dest: i32, %vec: i32) {
    %c24 = arith.constant 24 : i32
    %d = arith.shli %dest, %c24 : i32
    %hi = arith.constant 784 : i64
    %lo = arith.constant 768 : i64
    %busy = arith.constant 4096 : i32
    %z = arith.constant 0 : i32
    %fl = native.irq_save
    scf.while : () -> () {
      %icr = func.call @lapic_read(%lo) : (i64) -> i32
      %b = arith.andi %icr, %busy : i32
      %pending = arith.cmpi ne, %b, %z : i32
      scf.condition(%pending)
    } do {
      native.pause
      scf.yield
    }
    func.call @lapic_write(%hi, %d) : (i64, i32) -> ()
    func.call @lapic_write(%lo, %vec) : (i64, i32) -> ()
    native.irq_restore %fl
    return
  }

  // Arms this CPU's timer to fire `vec` after `ns` nanoseconds.
  func.func @lapic_timer_arm_ns(%vec: i32, %ns: i64) {
    %g = llvm.mlir.addressof @tsc_dl : !llvm.ptr
    %mv = llvm.load %g : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %dlmode = arith.cmpi ne, %mv, %c0 : i64
    %off = arith.constant 800 : i64
    scf.if %dlmode {
      %mode = arith.constant 262144 : i32
      %lvt = arith.ori %mode, %vec : i32
      func.call @lapic_write(%off, %lvt) : (i64, i32) -> ()
      // The LVT write must be visible before the deadline MSR (SDM 10.5.4.1).
      native.fence full
      %cyc = llvm.call @clock_ns_to_cycles(%ns) : (i64) -> i64
      %now = native.rdtsc
      %dl = arith.addi %now, %cyc : i64
      %msr = arith.constant 1760 : i32
      native.wrmsr %msr, %dl
    } else {
      // One-shot: LVT mode 00, then the initial count starts the timer.
      func.call @lapic_write(%off, %vec) : (i64, i32) -> ()
      %rg = llvm.mlir.addressof @lapic_rate_q32 : !llvm.ptr
      %q = llvm.load %rg : !llvm.ptr -> i64
      %n128 = arith.extui %ns : i64 to i128
      %q128 = arith.extui %q : i64 to i128
      %p = arith.muli %n128, %q128 : i128
      %round = arith.constant 4294967295 : i128
      %pr = arith.addi %p, %round : i128
      %c32 = arith.constant 32 : i128
      %cnt128 = arith.shrui %pr, %c32 : i128
      %max = arith.constant 4294967295 : i128
      %one = arith.constant 1 : i128
      %cl0 = arith.minui %cnt128, %max : i128
      %cl = arith.maxui %cl0, %one : i128
      %cnt = arith.trunci %cl : i128 to i32
      %init = arith.constant 896 : i64
      func.call @lapic_write(%init, %cnt) : (i64, i32) -> ()
    }
    return
  }

  // Stops this CPU's timer (nothing to wait for).
  func.func @lapic_timer_disarm() {
    %g = llvm.mlir.addressof @tsc_dl : !llvm.ptr
    %mv = llvm.load %g : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %dlmode = arith.cmpi ne, %mv, %c0 : i64
    scf.if %dlmode {
      %msr = arith.constant 1760 : i32
      native.wrmsr %msr, %c0
    } else {
      %init = arith.constant 896 : i64
      %z = arith.constant 0 : i32
      func.call @lapic_write(%init, %z) : (i64, i32) -> ()
    }
    return
  }
}
