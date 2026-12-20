// Time (spec 20.1-20.2): KVM pvclock per CPU, TSC frequency, steal time.
//
// Each CPU registers its own pvclock (@percpu::@pvclock) and steal-time
// record (@percpu::@steal).  When KVM reports PVCLOCK_TSC_STABLE every record
// describes the same global clock, so readers use the BSP record without
// pinning; otherwise the local record is read with interrupts disabled and
// the result raised to the latest value any CPU has returned (a global
// atomic maximum, @pvc_last, as Linux's pvclock_clocksource_read keeps
// last_value): unsynchronised records lag each other, and a task moving
// between CPUs must not see time go back.  Only KVM_FEATURE_CLOCKSOURCE2
// (MSR_KVM_SYSTEM_TIME_NEW) is used; without it the clock is the TSC.
// KVM publishes a record under its 32-bit version field with the seqlock
// protocol (odd while updating); readers use core/sync.mlir's
// seq_read_begin/seq_read_retry with relaxed payload loads.  The steal-time
// record provides kvm_vcpu_preempted (its `preempted` byte) and
// kvm_vcpu_epoch (its version: KVM rewrites the record, version + 2, each
// time it loads the vCPU onto a host CPU, arch/x86/kvm/x86.c
// kvm_arch_vcpu_load requesting KVM_REQ_STEAL_UPDATE and record_steal_time,
// so an unchanged version means the vCPU kept running where it was).
// Without pvclock the clock is the TSC: ns = tsc * (1e9 * 2^32 / hz) >> 32
// with a 128-bit product.
//
// TSC frequency, first source available (logged as "clock: tsc_hz=<hz>
// <source>"):
// - pvclock: hz = 1e9 * 2^32 / tsc_to_system_mul, shifted by -tsc_shift;
// - cpuid: CPUID leaf 0x16 EAX, the processor base frequency in MHz (only
//   MHz resolution: up to 0.05% off on a non-integral clock);
// - hpet: measured against the HPET main counter (ACPI HPET table,
//   acpi_hpet_base).  A reference point follows Linux's HPET reference
//   calibration (arch/x86/kernel/tsc.c: tsc_read_refs): the counter is read
//   between two TSC reads, all three lfence-ordered, 8 times, and the pair
//   with the narrowest TSC bracket is kept (an SMI, host preemption or a
//   slow emulated MMIO exit widens the bracket, so the minimum rejects
//   them); its TSC value is the bracket's midpoint.  HPET_REFS (16)
//   reference points are taken evenly over 50 ms of HPET time (counter
//   period from the capabilities register, in fs) and the TSC is fitted
//   to the counter by ordinary least squares, y = a + b x (x counter ticks,
//   y TSC cycles since the first point; the regression chrony applies to
//   clock samples, regress.c), the coefficients in Q24.  The fitted
//   polynomial is evaluated at every point with horner_eval
//   (lib/math/horner.mlir) and points whose residual has a modified
//   z-score above 3.5 (0.6745 |r| > 3.5 median |r|, Iglewicz & Hoaglin,
//   "How to Detect and Handle Outliers", 1993; residuals within 8 cycles,
//   the Q24 slope's own rounding over the window, are always kept) are
//   dropped before a second fit; at least half the points stay.  Then
//   hz = b * 1e15 / period.  With bracket noise sigma the slope's standard
//   error is 0.81 sigma / T over the T = 50 ms window, against
//   1.41 sigma / T for the two endpoints alone.  Cost: 50 ms once at boot,
//   130 MMIO reads besides the spin, O(HPET_REFS^2) arithmetic (the median
//   by insertion sort; two 128-step long divisions per fit).  A 32-bit
//   counter (COUNT_SIZE_CAP clear) is differenced modulo 2^32; it wraps
//   after at least 42 s at the 100 ns maximum period.  The enable bit is restored afterwards.
// No source at all panics.
module {
  llvm.mlir.global external @tsc_hz(0 : i64) {alignment = 8 : i64} : i64
  // Fixed-point (Q32) conversion factors derived from tsc_hz.
  llvm.mlir.global internal @ns_per_cycle_q32(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cycles_per_ns_q32(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pvc_msr(0 : i32) {alignment = 4 : i64} : i32
  // Latest unstable-pvclock reading returned on any CPU.
  llvm.mlir.global internal @pvc_last(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @steal_ok(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @boot_ns(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_hz("clock: tsc_hz=\00") : !llvm.array<15 x i8>
  llvm.mlir.global internal constant @msg_pv(" pvclock\00") : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @msg_cpuid(" cpuid\00") : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @msg_hpet(" hpet\00") : !llvm.array<6 x i8>
  llvm.mlir.global external @acpi_hpet_base() : i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @msg_stable(" stable\00") : !llvm.array<8 x i8>
  llvm.mlir.global internal constant @msg_nohz("clock: no TSC frequency source\00")
  llvm.func @r0_panic(!llvm.ptr, i64)

  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @seq_read_begin(!llvm.ptr) -> i32
  llvm.func @seq_read_retry(!llvm.ptr, i32) -> i1
  llvm.func @horner_eval(!llvm.ptr, i64, i64) -> i64

  // Reads a pvclock_vcpu_time_info record (layout @pvclock_info),
  // seqlocked by its version field.
  func.func private @pvc_read(%r: !llvm.ptr) -> i64 {
    %vp = layout.addr %r, @pvclock_info::@version : !llvm.ptr
    %ns = scf.while : () -> i64 {
      %s = llvm.call @seq_read_begin(%vp) : (!llvm.ptr) -> i32
      %tss = layout.load %r, @pvclock_info::@tsc_timestamp atomic monotonic : !llvm.ptr -> i64
      %st = layout.load %r, @pvclock_info::@system_time atomic monotonic : !llvm.ptr -> i64
      %mul = layout.load %r, @pvclock_info::@tsc_to_system_mul atomic monotonic : !llvm.ptr -> i32
      %sh = layout.load %r, @pvclock_info::@tsc_shift atomic monotonic : !llvm.ptr -> i8
      %tsc = native.rdtsc
      %retry = llvm.call @seq_read_retry(%vp, %s) : (!llvm.ptr, i32) -> i1
      %delta = arith.subi %tsc, %tss : i64
      %sh64 = arith.extsi %sh : i8 to i64
      %zero = arith.constant 0 : i64
      %pos = arith.cmpi sge, %sh64, %zero : i64
      %neg = arith.subi %zero, %sh64 : i64
      %l = arith.shli %delta, %sh64 : i64
      %rr = arith.shrui %delta, %neg : i64
      %scaled = arith.select %pos, %l, %rr : i64
      %s128 = arith.extui %scaled : i64 to i128
      %m128 = arith.extui %mul : i32 to i128
      %p = arith.muli %s128, %m128 : i128
      %c32 = arith.constant 32 : i128
      %hi = arith.shrui %p, %c32 : i128
      %d = arith.trunci %hi : i128 to i64
      %total = arith.addi %st, %d : i64
      scf.condition(%retry) %total : i64
    } do {
    ^bb0(%unused: i64):
      scf.yield
    }
    return %ns : i64
  }

  func.func private @pvc_stable() -> i1 {
    %zero = arith.constant 0 : i64
    %rec = work.percpu_ref_of %zero, @percpu::@pvclock
    %f = layout.load %rec, @pvclock_info::@flags atomic monotonic : !llvm.ptr -> i8
    %one = arith.constant 1 : i8
    %b = arith.andi %f, %one : i8
    %z = arith.constant 0 : i8
    %s = arith.cmpi ne, %b, %z : i8
    return %s : i1
  }

  // Nanoseconds of the hypervisor clock (or TSC-derived when absent).
  func.func @now_ns() -> i64 {
    %g = llvm.mlir.addressof @pvc_msr : !llvm.ptr
    %msr = llvm.load %g : !llvm.ptr -> i32
    %z = arith.constant 0 : i32
    %pv = arith.cmpi ne, %msr, %z : i32
    %r = scf.if %pv -> (i64) {
      %stable = func.call @pvc_stable() : () -> i1
      %v = scf.if %stable -> (i64) {
        %zero = arith.constant 0 : i64
        %rec = work.percpu_ref_of %zero, @percpu::@pvclock
        %n = func.call @pvc_read(%rec) : (!llvm.ptr) -> i64
        scf.yield %n : i64
      } else {
        %fl = native.irq_save
        %rec = work.percpu_ref @percpu::@pvclock
        %n = func.call @pvc_read(%rec) : (!llvm.ptr) -> i64
        native.irq_restore %fl
        // Per-CPU records drift apart: raise the global last value to n,
        // or return it when it is already later.
        %lg = llvm.mlir.addressof @pvc_last : !llvm.ptr
        %l0 = llvm.load %lg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %m = scf.while (%l = %l0) : (i64) -> i64 {
          %behind = arith.cmpi slt, %l, %n : i64
          %won = scf.if %behind -> (i1) {
            %pair = llvm.cmpxchg %lg, %l, %n monotonic monotonic {alignment = 8 : i64} : !llvm.ptr, i64
            %okx = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
            scf.yield %okx : i1
          } else {
            %t = arith.constant true
            scf.yield %t : i1
          }
          %tr = arith.constant true
          %again = arith.xori %won, %tr : i1
          scf.condition(%again) %l : i64
        } do {
        ^bb0(%l: i64):
          %cur = llvm.load %lg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          scf.yield %cur : i64
        }
        %mv = arith.maxsi %m, %n : i64
        scf.yield %mv : i64
      }
      scf.yield %v : i64
    } else {
      %t = native.rdtsc
      %qg = llvm.mlir.addressof @ns_per_cycle_q32 : !llvm.ptr
      %q = llvm.load %qg : !llvm.ptr -> i64
      %ns = func.call @mul_q32(%t, %q) : (i64, i64) -> i64
      scf.yield %ns : i64
    }
    return %r : i64
  }

  // Nanoseconds since clock_init().
  func.func @monotonic_ns() -> i64 {
    %n = func.call @now_ns() : () -> i64
    %bg = llvm.mlir.addressof @boot_ns : !llvm.ptr
    %b = llvm.load %bg : !llvm.ptr -> i64
    %d = arith.subi %n, %b : i64
    return %d : i64
  }

  // (a * q) >> 32 with a 128-bit product.
  func.func private @mul_q32(%a: i64, %q: i64) -> i64 {
    %a128 = arith.extui %a : i64 to i128
    %q128 = arith.extui %q : i64 to i128
    %p = arith.muli %a128, %q128 : i128
    %c32 = arith.constant 32 : i128
    %s = arith.shrui %p, %c32 : i128
    %r = arith.trunci %s : i128 to i64
    return %r : i64
  }

  func.func @clock_ns_to_cycles(%ns: i64) -> i64 {
    %g = llvm.mlir.addressof @cycles_per_ns_q32 : !llvm.ptr
    %q = llvm.load %g : !llvm.ptr -> i64
    %r = func.call @mul_q32(%ns, %q) : (i64, i64) -> i64
    return %r : i64
  }

  func.func @clock_tsc_hz() -> i64 {
    %g = llvm.mlir.addressof @tsc_hz : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @spin_tsc(%cycles: i64) {
    %start = native.rdtsc
    scf.while : () -> () {
      %now = native.rdtsc
      %d = arith.subi %now, %start : i64
      %go = arith.cmpi ult, %d, %cycles : i64
      scf.condition(%go)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  //===-- HPET reference calibration ----------------------------------------===//

  // HPET main counter (register 0xF0): 64-bit read when `wide`, else the
  // low 32 bits.
  func.func private @hpet_count(%base: !llvm.ptr, %wide: i1) -> i64 {
    %ctr = llvm.getelementptr %base[240] : (!llvm.ptr) -> !llvm.ptr, i8
    %v = scf.if %wide -> (i64) {
      %x = native.mmio_load %ctr : i64
      scf.yield %x : i64
    } else {
      %x = native.mmio_load %ctr : i32
      %z = arith.extui %x : i32 to i64
      scf.yield %z : i64
    }
    return %v : i64
  }

  // One reference point: (TSC at the counter read, counter), the narrowest
  // of 8 lfence-ordered tsc/counter/tsc brackets.
  func.func private @hpet_ref(%base: !llvm.ptr, %wide: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant -1 : i64
    %r:3 = scf.for %i = %c0 to %c8 step %c1 iter_args(%bw = %max, %bt = %c0, %bh = %c0) -> (i64, i64, i64) : i64 {
      native.fence load
      %t1 = native.rdtsc
      native.fence load
      %h = func.call @hpet_count(%base, %wide) : (!llvm.ptr, i1) -> i64
      native.fence load
      %t2 = native.rdtsc
      %w = arith.subi %t2, %t1 : i64
      %half = arith.shrui %w, %c1 : i64
      %mid = arith.addi %t1, %half : i64
      %better = arith.cmpi ult, %w, %bw : i64
      %nw = arith.select %better, %w, %bw : i64
      %nt = arith.select %better, %mid, %bt : i64
      %nh = arith.select %better, %h, %bh : i64
      scf.yield %nw, %nt, %nh : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  // n / d truncated toward zero, d != 0, by restoring binary long division
  // (the kernel links no compiler runtime for 128-bit division): 128 shift
  // and subtract steps.
  func.func private @sdiv128(%n: i128, %d: i128) -> i128 {
    %z = arith.constant 0 : i128
    %one = arith.constant 1 : i128
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %c127 = arith.constant 127 : i64
    %nneg = arith.cmpi slt, %n, %z : i128
    %dneg = arith.cmpi slt, %d, %z : i128
    %nm = arith.subi %z, %n : i128
    %dm = arith.subi %z, %d : i128
    %un = arith.select %nneg, %nm, %n : i128
    %ud = arith.select %dneg, %dm, %d : i128
    %qr:2 = scf.for %k = %c0 to %c128 step %c1 iter_args(%q = %z, %r = %z) -> (i128, i128) : i64 {
      %i = arith.subi %c127, %k : i64
      %i128 = arith.extui %i : i64 to i128
      %bit0 = arith.shrui %un, %i128 : i128
      %bit = arith.andi %bit0, %one : i128
      %r2 = arith.shli %r, %one : i128
      %r3 = arith.ori %r2, %bit : i128
      %ge = arith.cmpi uge, %r3, %ud : i128
      %rs = arith.subi %r3, %ud : i128
      %r4 = arith.select %ge, %rs, %r3 : i128
      %qb = arith.shli %one, %i128 : i128
      %qs = arith.ori %q, %qb : i128
      %q4 = arith.select %ge, %qs, %q : i128
      scf.yield %q4, %r4 : i128, i128
    }
    %neg = arith.xori %nneg, %dneg : i1
    %qm = arith.subi %z, %qr#0 : i128
    %res = arith.select %neg, %qm, %qr#0 : i128
    return %res : i128
  }

  // Least-squares line y = a + b x through the points (xs[i], ys[i]) whose
  // bit i is set in `keep` (at least two distinct x); stores b, a in Q24 to
  // coef[0], coef[1] (horner_eval order).  The sums are exact in i128.
  func.func private @fit_line(%xs: !llvm.ptr, %ys: !llvm.ptr, %k: i64, %keep: i64, %coef: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i128
    %one = arith.constant 1 : i128
    %s:5 = scf.for %i = %c0 to %k step %c1 iter_args(%n = %z, %sx = %z, %sy = %z, %sxx = %z, %sxy = %z) -> (i128, i128, i128, i128, i128) : i64 {
      %bit = arith.shli %c1, %i : i64
      %sel = arith.andi %keep, %bit : i64
      %on = arith.cmpi ne, %sel, %c0 : i64
      %xp = llvm.getelementptr %xs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %yp = llvm.getelementptr %ys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x0 = llvm.load %xp : !llvm.ptr -> i64
      %y0 = llvm.load %yp : !llvm.ptr -> i64
      %x1 = arith.extsi %x0 : i64 to i128
      %y1 = arith.extsi %y0 : i64 to i128
      %w = arith.select %on, %one, %z : i128
      %x = arith.muli %w, %x1 : i128
      %y = arith.muli %w, %y1 : i128
      %n1 = arith.addi %n, %w : i128
      %sx1 = arith.addi %sx, %x : i128
      %sy1 = arith.addi %sy, %y : i128
      %xx = arith.muli %x, %x : i128
      %sxx1 = arith.addi %sxx, %xx : i128
      %xy = arith.muli %x, %y : i128
      %sxy1 = arith.addi %sxy, %xy : i128
      scf.yield %n1, %sx1, %sy1, %sxx1, %sxy1 : i128, i128, i128, i128, i128
    }
    // b = (n Sxy - Sx Sy) / (n Sxx - Sx^2), a = (Sy - b Sx) / n.
    %nsxy = arith.muli %s#0, %s#4 : i128
    %sxsy = arith.muli %s#1, %s#2 : i128
    %num = arith.subi %nsxy, %sxsy : i128
    %nsxx = arith.muli %s#0, %s#3 : i128
    %sx2 = arith.muli %s#1, %s#1 : i128
    %den = arith.subi %nsxx, %sx2 : i128
    %q = arith.constant 24 : i128
    %numq = arith.shli %num, %q : i128
    %b = func.call @sdiv128(%numq, %den) : (i128, i128) -> i128
    %syq = arith.shli %s#2, %q : i128
    %bsx = arith.muli %b, %s#1 : i128
    %an = arith.subi %syq, %bsx : i128
    %a = func.call @sdiv128(%an, %s#0) : (i128, i128) -> i128
    %b64 = arith.trunci %b : i128 to i64
    %a64 = arith.trunci %a : i128 to i64
    %ap = llvm.getelementptr %coef[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %b64, %coef : i64, !llvm.ptr
    llvm.store %a64, %ap : i64, !llvm.ptr
    return
  }

  // Points kept after the fit in coef: |residual| (Q24, through horner_eval
  // into res[]) with modified z-score <= 3.5 against the median |residual|
  // (sorted into srt[]), or within 8 cycles.  Returns the bit mask.
  func.func private @inliers(%xs: !llvm.ptr, %ys: !llvm.ptr, %k: i64, %coef: !llvm.ptr, %res: !llvm.ptr, %srt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %xp = llvm.getelementptr %xs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %yp = llvm.getelementptr %ys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %xp : !llvm.ptr -> i64
      %y = llvm.load %yp : !llvm.ptr -> i64
      %fit = llvm.call @horner_eval(%coef, %c2, %x) : (!llvm.ptr, i64, i64) -> i64
      %yq = arith.shli %y, %c24 : i64
      %r = arith.subi %yq, %fit : i64
      %nr = arith.subi %c0, %r : i64
      %ar = arith.maxsi %r, %nr : i64
      %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %ar, %rp : i64, !llvm.ptr
      // Insertion sort into srt[0, i].
      %pos = scf.while (%j = %i) : (i64) -> i64 {
        %more = arith.cmpi ugt, %j, %c0 : i64
        %shift = scf.if %more -> (i1) {
          %jm = arith.subi %j, %c1 : i64
          %pp = llvm.getelementptr %srt[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pv = llvm.load %pp : !llvm.ptr -> i64
          %gt = arith.cmpi sgt, %pv, %ar : i64
          scf.yield %gt : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%shift) %j : i64
      } do {
      ^bb0(%j: i64):
        %jm = arith.subi %j, %c1 : i64
        %pp = llvm.getelementptr %srt[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pv = llvm.load %pp : !llvm.ptr -> i64
        %dp = llvm.getelementptr %srt[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pv, %dp : i64, !llvm.ptr
        scf.yield %jm : i64
      }
      %sp = llvm.getelementptr %srt[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %ar, %sp : i64, !llvm.ptr
    }
    %km = arith.subi %k, %c1 : i64
    %lo = arith.shrui %km, %c1 : i64
    %hi = arith.shrui %k, %c1 : i64
    %lp = llvm.getelementptr %srt[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %hp = llvm.getelementptr %srt[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %lv = llvm.load %lp : !llvm.ptr -> i64
    %hv = llvm.load %hp : !llvm.ptr -> i64
    %sum = arith.addi %lv, %hv : i64
    %med = arith.shrui %sum, %c1 : i64
    // 0.6745 |r| <= 3.5 med  <=>  |r| <= 35000 med / 6745 (no product of
    // a residual, which may be huge for an outlier).
    %k6745 = arith.constant 6745 : i64
    %k35000 = arith.constant 35000 : i64
    %lim0 = arith.muli %med, %k35000 : i64
    %lim = arith.divui %lim0, %k6745 : i64
    %floor = arith.constant 134217728 : i64
    %mask = scf.for %i = %c0 to %k step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %r = llvm.load %rp : !llvm.ptr -> i64
      %inl = arith.cmpi ule, %r, %lim : i64
      %small = arith.cmpi ule, %r, %floor : i64
      %keep = arith.ori %inl, %small : i1
      %bit = arith.shli %c1, %i : i64
      %b = arith.select %keep, %bit, %c0 : i64
      %m1 = arith.ori %m, %b : i64
      scf.yield %m1 : i64
    }
    return %mask : i64
  }

  // TSC frequency measured against the HPET over 50 ms; 0 without a usable
  // HPET (no ACPI table, or a counter period outside the specification's
  // (0, 100 ns]).
  func.func private @hpet_tsc_hz() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // HPET_REFS reference points.
    %nref = arith.constant 16 : i64
    %xs = llvm.alloca %nref x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ys = llvm.alloca %nref x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res = llvm.alloca %nref x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %srt = llvm.alloca %nref x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c2 = arith.constant 2 : i64
    %coef = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %bg = llvm.mlir.addressof @acpi_hpet_base : !llvm.ptr
    %ba = llvm.load %bg : !llvm.ptr -> i64
    %has = arith.cmpi ne, %ba, %c0 : i64
    %hz = scf.if %has -> (i64) {
      %base = llvm.inttoptr %ba : i64 to !llvm.ptr
      %cap = native.mmio_load %base : i64
      %c32 = arith.constant 32 : i64
      %period = arith.shrui %cap, %c32 : i64
      %maxp = arith.constant 100000000 : i64
      %pos = arith.cmpi ne, %period, %c0 : i64
      %inspec = arith.cmpi ule, %period, %maxp : i64
      %usable = arith.andi %pos, %inspec : i1
      %r = scf.if %usable -> (i64) {
        // COUNT_SIZE_CAP (bit 13): 64-bit main counter.
        %b13 = arith.constant 8192 : i64
        %wbit = arith.andi %cap, %b13 : i64
        %wide = arith.cmpi ne, %wbit, %c0 : i64
        %all = arith.constant -1 : i64
        %low = arith.constant 4294967295 : i64
        %mask = arith.select %wide, %all, %low : i64
        // General configuration (0x10): set ENABLE_CNF (bit 0).
        %cfgp = llvm.getelementptr %base[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %cfg = native.mmio_load %cfgp : i64
        %on = arith.ori %cfg, %c1 : i64
        native.mmio_store %cfgp, %on : i64
        %window = arith.constant 50000000000000 : i64
        %ticks = arith.divui %window, %period : i64
        %gaps = arith.subi %nref, %c1 : i64
        %t0, %h0 = func.call @hpet_ref(%base, %wide) : (!llvm.ptr, i1) -> (i64, i64)
        llvm.store %c0, %xs : i64, !llvm.ptr
        llvm.store %c0, %ys : i64, !llvm.ptr
        scf.for %i = %c1 to %nref step %c1 : i64 {
          %it = arith.muli %ticks, %i : i64
          %target = arith.divui %it, %gaps : i64
          scf.while : () -> () {
            %h = func.call @hpet_count(%base, %wide) : (!llvm.ptr, i1) -> i64
            %d = arith.subi %h, %h0 : i64
            %dm = arith.andi %d, %mask : i64
            %short = arith.cmpi ult, %dm, %target : i64
            scf.condition(%short)
          } do {
            native.pause
            scf.yield
          }
          %t, %h = func.call @hpet_ref(%base, %wide) : (!llvm.ptr, i1) -> (i64, i64)
          %dh0 = arith.subi %h, %h0 : i64
          %dh = arith.andi %dh0, %mask : i64
          %dt = arith.subi %t, %t0 : i64
          %xp = llvm.getelementptr %xs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %yp = llvm.getelementptr %ys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %dh, %xp : i64, !llvm.ptr
          llvm.store %dt, %yp : i64, !llvm.ptr
        }
        native.mmio_store %cfgp, %cfg : i64
        %every0 = arith.shli %c1, %nref : i64
        %every = arith.subi %every0, %c1 : i64
        func.call @fit_line(%xs, %ys, %nref, %every, %coef) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
        %keep = func.call @inliers(%xs, %ys, %nref, %coef, %res, %srt) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        func.call @fit_line(%xs, %ys, %nref, %keep, %coef) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
        // hz = b cycles/tick * 1e15 fs/s / period fs/tick (b in Q24).
        %b = llvm.load %coef : !llvm.ptr -> i64
        %b128 = arith.extsi %b : i64 to i128
        %pf = arith.constant 1000000000000000 : i128
        %num = arith.muli %b128, %pf : i128
        %p128 = arith.extui %period : i64 to i128
        %q24 = arith.constant 24 : i128
        %den = arith.shli %p128, %q24 : i128
        %q = func.call @sdiv128(%num, %den) : (i128, i128) -> i128
        %q64 = arith.trunci %q : i128 to i64
        scf.yield %q64 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    return %hz : i64
  }

  // Registers this CPU's pvclock and steal-time records.
  func.func @clock_cpu_init() {
    %g = llvm.mlir.addressof @pvc_msr : !llvm.ptr
    %msr = llvm.load %g : !llvm.ptr -> i32
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %pv = arith.cmpi ne, %msr, %z : i32
    scf.if %pv {
      %rec = work.percpu_ref @percpu::@pvclock
      %a = llvm.ptrtoint %rec : !llvm.ptr to i64
      %v = arith.ori %a, %one : i64
      native.wrmsr %msr, %v
    }
    %sg = llvm.mlir.addressof @steal_ok : !llvm.ptr
    %s = llvm.load %sg : !llvm.ptr -> i64
    %zero = arith.constant 0 : i64
    %st = arith.cmpi ne, %s, %zero : i64
    scf.if %st {
      %rec = work.percpu_ref @percpu::@steal
      %a = llvm.ptrtoint %rec : !llvm.ptr to i64
      %v = arith.ori %a, %one : i64
      %smsr = arith.constant 1263947011 : i32
      native.wrmsr %smsr, %v
    }
    return
  }

  // BSP: detect KVM clock features, derive the TSC frequency, register.
  func.func @clock_init() {
    %kleaf = arith.constant 1073741824 : i32
    %kfeat = arith.constant 1073741825 : i32
    %z = arith.constant 0 : i32
    %maxk, %b0, %c0, %d0 = native.cpuid %kleaf, %z
    %haskvm = arith.cmpi uge, %maxk, %kfeat : i32
    %feat = scf.if %haskvm -> (i32) {
      %a, %b, %c, %d = native.cpuid %kfeat, %z
      scf.yield %a : i32
    } else {
      scf.yield %z : i32
    }
    // KVM_FEATURE_CLOCKSOURCE2 (bit 3): MSR_KVM_SYSTEM_TIME_NEW; STEAL_TIME
    // (bit 5).
    %b3 = arith.constant 8 : i32
    %b5 = arith.constant 32 : i32
    %f3 = arith.andi %feat, %b3 : i32
    %f5 = arith.andi %feat, %b5 : i32
    %h3 = arith.cmpi ne, %f3, %z : i32
    %h5 = arith.cmpi ne, %f5, %z : i32
    %new = arith.constant 1263947009 : i32
    %msr = arith.select %h3, %new, %z : i32
    %g = llvm.mlir.addressof @pvc_msr : !llvm.ptr
    llvm.store %msr, %g : i32, !llvm.ptr
    %sg = llvm.mlir.addressof @steal_ok : !llvm.ptr
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    %sv = arith.select %h5, %one, %zero : i64
    llvm.store %sv, %sg : i64, !llvm.ptr
    func.call @clock_cpu_init() : () -> ()
    %pv = arith.cmpi ne, %msr, %z : i32
    // Frequency: pvclock scale (hz = 1e9 * 2^32 / mul / 2^shift), else
    // CPUID 0x16 base MHz when the maximum basic leaf allows it, else the
    // HPET reference; %src is the source's log suffix.
    %mpv = llvm.mlir.addressof @msg_pv : !llvm.ptr
    %mcpuid = llvm.mlir.addressof @msg_cpuid : !llvm.ptr
    %mhpet = llvm.mlir.addressof @msg_hpet : !llvm.ptr
    %hz, %src = scf.if %pv -> (i64, !llvm.ptr) {
      %rec = work.percpu_ref @percpu::@pvclock
      %vp = layout.addr %rec, @pvclock_info::@version : !llvm.ptr
      %scale:2 = scf.while : () -> (i32, i8) {
        %s = llvm.call @seq_read_begin(%vp) : (!llvm.ptr) -> i32
        %m = layout.load %rec, @pvclock_info::@tsc_to_system_mul atomic monotonic : !llvm.ptr -> i32
        %t = layout.load %rec, @pvclock_info::@tsc_shift atomic monotonic : !llvm.ptr -> i8
        %again = llvm.call @seq_read_retry(%vp, %s) : (!llvm.ptr, i32) -> i1
        scf.condition(%again) %m, %t : i32, i8
      } do {
      ^bb0(%m: i32, %t: i8):
        scf.yield
      }
      %num = arith.constant 4294967296000000000 : i64
      %m64 = arith.extui %scale#0 : i32 to i64
      %q = arith.divui %num, %m64 : i64
      %sh64 = arith.extsi %scale#1 : i8 to i64
      %zero64 = arith.constant 0 : i64
      %pos = arith.cmpi sge, %sh64, %zero64 : i64
      %nsh = arith.subi %zero64, %sh64 : i64
      %r1 = arith.shrui %q, %sh64 : i64
      %r2 = arith.shli %q, %nsh : i64
      %r = arith.select %pos, %r1, %r2 : i64
      scf.yield %r, %mpv : i64, !llvm.ptr
    } else {
      %c0l = arith.constant 0 : i32
      %maxb, %bb, %cb, %db = native.cpuid %c0l, %z
      %c22 = arith.constant 22 : i32
      %has16 = arith.cmpi uge, %maxb, %c22 : i32
      %mhz = scf.if %has16 -> (i32) {
        %a, %b, %c, %d = native.cpuid %c22, %z
        scf.yield %a : i32
      } else {
        scf.yield %z : i32
      }
      %m64 = arith.extui %mhz : i32 to i64
      %mega = arith.constant 1000000 : i64
      %h = arith.muli %m64, %mega : i64
      %cz = arith.constant 0 : i64
      %got = arith.cmpi ne, %h, %cz : i64
      %r:2 = scf.if %got -> (i64, !llvm.ptr) {
        scf.yield %h, %mcpuid : i64, !llvm.ptr
      } else {
        %hh = func.call @hpet_tsc_hz() : () -> i64
        scf.yield %hh, %mhpet : i64, !llvm.ptr
      }
      scf.yield %r#0, %r#1 : i64, !llvm.ptr
    }
    %hg = llvm.mlir.addressof @tsc_hz : !llvm.ptr
    llvm.store %hz, %hg : i64, !llvm.ptr
    %nohz = arith.cmpi eq, %hz, %zero : i64
    %safe = arith.maxui %hz, %one : i64
    // ns/cycle = 1e9 * 2^32 / hz; cycles/ns = (hz / 1000) * 2^32 / 1e6.
    %g32 = arith.constant 4294967296000000000 : i64
    %npc = arith.divui %g32, %safe : i64
    %npcg = llvm.mlir.addressof @ns_per_cycle_q32 : !llvm.ptr
    llvm.store %npc, %npcg : i64, !llvm.ptr
    %thousand = arith.constant 1000 : i64
    %khz = arith.divui %hz, %thousand : i64
    %c32s = arith.constant 32 : i64
    %khz32 = arith.shli %khz, %c32s : i64
    %mega = arith.constant 1000000 : i64
    %cpn = arith.divui %khz32, %mega : i64
    %cpng = llvm.mlir.addressof @cycles_per_ns_q32 : !llvm.ptr
    llvm.store %cpn, %cpng : i64, !llvm.ptr
    scf.if %nohz {
      %m = llvm.mlir.addressof @msg_nohz : !llvm.ptr
      llvm.call @r0_panic(%m, %hz) : (!llvm.ptr, i64) -> ()
    }
    %now = func.call @now_ns() : () -> i64
    %bg = llvm.mlir.addressof @boot_ns : !llvm.ptr
    llvm.store %now, %bg : i64, !llvm.ptr
    %m1 = llvm.mlir.addressof @msg_hz : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%hz) : (i64) -> ()
    llvm.call @puts(%src) : (!llvm.ptr) -> ()
    scf.if %pv {
      %stable = func.call @pvc_stable() : () -> i1
      scf.if %stable {
        %m3 = llvm.mlir.addressof @msg_stable : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      }
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // True while the host has descheduled `cpu`'s vCPU (KVM steal-time record
  // field "preempted"; KVM_FEATURE_STEAL_TIME).  False without the
  // facility.
  func.func @kvm_vcpu_preempted(%cpu: i64) -> i1 {
    %sg = llvm.mlir.addressof @steal_ok : !llvm.ptr
    %s = llvm.load %sg : !llvm.ptr -> i64
    %zero = arith.constant 0 : i64
    %has = arith.cmpi ne, %s, %zero : i64
    %r = scf.if %has -> (i1) {
      %rec = work.percpu_ref_of %cpu, @percpu::@steal
      %b = layout.load %rec, @steal_time::@preempted atomic acquire : !llvm.ptr -> i8
      %z8 = arith.constant 0 : i8
      %pre = arith.cmpi ne, %b, %z8 : i8
      scf.yield %pre : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // The host scheduling epoch of `cpu`'s vCPU: the steal-time record's
  // version, which KVM advances whenever it loads the vCPU onto a host CPU
  // (after a host preemption, a migration to another host CPU, or an exit
  // to the VMM), so two equal readings from that vCPU bracket an interval
  // it ran through on one host CPU; -1 without KVM_FEATURE_STEAL_TIME.
  func.func @kvm_vcpu_epoch(%cpu: i64) -> i64 {
    %sg = llvm.mlir.addressof @steal_ok : !llvm.ptr
    %s = llvm.load %sg : !llvm.ptr -> i64
    %zero = arith.constant 0 : i64
    %has = arith.cmpi ne, %s, %zero : i64
    %r = scf.if %has -> (i64) {
      %rec = work.percpu_ref_of %cpu, @percpu::@steal
      %v = layout.load %rec, @steal_time::@version atomic acquire : !llvm.ptr -> i32
      %w = arith.extui %v : i32 to i64
      scf.yield %w : i64
    } else {
      %none = arith.constant -1 : i64
      scf.yield %none : i64
    }
    return %r : i64
  }

  // Every CPU's kvm_steal_ns now into dst[0..cpu_count) (MAX_CPUS i64s).
  // Stall detectors (core/nmiwd.mlir, sync/rcu.mlir) take this snapshot
  // when their wait begins and subtract kvm_steal_max_since: time the host
  // did not run the guest is no stall of the guest's.  NMI-safe.
  func.func @kvm_steal_snap(%dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    scf.for %cpu = %c0 to %n step %c1 : i64 {
      %s = func.call @kvm_steal_ns(%cpu) : (i64) -> i64
      %p = llvm.getelementptr %dst[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %s, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  // The most steal time any CPU accrued since snapshot src (0 without KVM
  // steal time, or for a CPU the snapshot does not know).  NMI-safe.
  func.func @kvm_steal_max_since(%src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %m = scf.for %cpu = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %src[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s0 = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %s1 = func.call @kvm_steal_ns(%cpu) : (i64) -> i64
      %k0 = arith.cmpi sge, %s0, %c0 : i64
      %k1 = arith.cmpi sge, %s1, %c0 : i64
      %known = arith.andi %k0, %k1 : i1
      %d = arith.subi %s1, %s0 : i64
      %pos = arith.maxsi %d, %c0 : i64
      %v = arith.select %known, %pos, %c0 : i64
      %mx = arith.maxui %acc, %v : i64
      scf.yield %mx : i64
    }
    return %m : i64
  }

  func.func @kvm_unstolen_ns(%snap: !llvm.ptr, %wall: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %stolen = func.call @kvm_steal_max_since(%snap) : (!llvm.ptr) -> i64
    %d = arith.subi %wall, %stolen : i64
    %ran = arith.maxsi %d, %c0 : i64
    return %ran : i64
  }

  // Cumulative nanoseconds the host kept `cpu`'s vCPU runnable but not
  // running (KVM steal-time record field "steal", published under the
  // record's version seqlock); -1 without the facility.
  func.func @kvm_steal_ns(%cpu: i64) -> i64 {
    %sg = llvm.mlir.addressof @steal_ok : !llvm.ptr
    %s = llvm.load %sg : !llvm.ptr -> i64
    %zero = arith.constant 0 : i64
    %has = arith.cmpi ne, %s, %zero : i64
    %r = scf.if %has -> (i64) {
      %rec = work.percpu_ref_of %cpu, @percpu::@steal
      %vp = layout.addr %rec, @steal_time::@version : !llvm.ptr
      %v = scf.while : () -> i64 {
        %q = llvm.call @seq_read_begin(%vp) : (!llvm.ptr) -> i32
        %st = layout.load %rec, @steal_time::@steal atomic monotonic : !llvm.ptr -> i64
        %again = llvm.call @seq_read_retry(%vp, %q) : (!llvm.ptr, i32) -> i1
        scf.condition(%again) %st : i64
      } do {
      ^bb0(%u: i64):
        scf.yield
      }
      scf.yield %v : i64
    } else {
      %none = arith.constant -1 : i64
      scf.yield %none : i64
    }
    return %r : i64
  }
}
