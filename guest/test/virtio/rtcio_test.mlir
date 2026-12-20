// virtio-rtc driver (guest/virtio/rtcio.mlir).  test_rtcio_device needs
// a virtio-rtc device (verify `devices`: QEMU's virtio-rtc-pci without
// ALARM; `rtc`: tools/vhost/rtc_backend.py with ALARM); without one it
// skips with "rtcio: no device".  test_rtc_alarm runs in the `rtc` case
// only.  test_rtcio_slew and test_rtcio_resp are pure.
module {
  llvm.func @rtc_clocks() -> i64
  llvm.func @rtc_clock_type(i64) -> i64
  llvm.func @rtc_read(i64) -> i64
  llvm.func @rtc_wall_clock() -> i64
  llvm.func @rtc_wall_ns() -> i64
  llvm.func @rtc_sync() -> i64
  llvm.func @rtc_slew(i64, i64) -> i64
  llvm.func @rtc_resp_need(i64) -> i64
  llvm.func @rtc_resp_errno(i64, i64, i64) -> i64
  llvm.func @rtc_set_alarm(i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @rtc_alarm_disable() -> i64
  llvm.func @rtc_alarm_read(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @msg_none("rtcio: no device\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_wall("rtcio: wall clock s=\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_late("rtc: alarm late_ns=\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_alarm_ok("rtc: alarm ok\0A\00") {addr_space = 0 : i32}
  // Wall time at which on_alarm ran (0: not yet).
  llvm.mlir.global internal @alarm_at(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64

  // Every device clock has a known type and reads without error; a clock
  // id past the last is refused by the device; the wall clock exists, lies
  // between 2023 and 2100, agrees with a fresh device read within 50 ms and
  // does not go back across rtc_sync; READ_ALARM answers (ALARM) or the
  // alarm API reports -EOPNOTSUPP (no ALARM).
  func.func @test_rtcio_device() -> i64 attributes {test.cases = "devices,hotplug,https,iommu,iommu-fs,rtc,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %enodev = arith.constant -19 : i64
    %n = llvm.call @rtc_clocks() : () -> i64
    %absent = arith.cmpi eq, %n, %enodev : i64
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %some = arith.cmpi sgt, %n, %c0 : i64
      %e1 = arith.constant 1 : i64
      %r1 = scf.if %some -> (i64) {
        %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %t = llvm.call @rtc_clock_type(%i) : (i64) -> i64
          %tneg = arith.cmpi slt, %t, %c0 : i64
          %tbig = arith.cmpi sgt, %t, %c4 : i64
          %tbad = arith.ori %tneg, %tbig : i1
          %v = llvm.call @rtc_read(%i) : (i64) -> i64
          %vbad = arith.cmpi slt, %v, %c0 : i64
          %any = arith.ori %tbad, %vbad : i1
          %c2 = arith.constant 2 : i64
          %x = arith.select %any, %c2, %acc : i64
          scf.yield %x : i64
        }
        %clean = arith.cmpi eq, %bad, %c0 : i64
        %r2 = scf.if %clean -> (i64) {
          %past = llvm.call @rtc_read(%n) : (i64) -> i64
          %refused = arith.cmpi slt, %past, %c0 : i64
          %r3 = scf.if %refused -> (i64) {
            %id = llvm.call @rtc_wall_clock() : () -> i64
            %hasid = arith.cmpi sge, %id, %c0 : i64
            %r4 = scf.if %hasid -> (i64) {
              %wb = llvm.call @rtc_wall_ns() : () -> i64
              %s = llvm.call @rtc_sync() : () -> i64
              %w = llvm.call @rtc_wall_ns() : () -> i64
              %dev = llvm.call @rtc_read(%id) : (i64) -> i64
              %w2 = llvm.call @rtc_wall_ns() : () -> i64
              %lo = arith.constant 1672531200000000000 : i64
              %hi = arith.constant 4102444800000000000 : i64
              %after = arith.cmpi sgt, %w, %lo : i64
              %before = arith.cmpi slt, %w, %hi : i64
              %range = arith.andi %after, %before : i1
              %d0 = arith.subi %dev, %w : i64
              %d1 = arith.subi %w2, %dev : i64
              %win = arith.constant 50000000 : i64
              %nwin = arith.constant -50000000 : i64
              %a0 = arith.cmpi slt, %d0, %win : i64
              %a1 = arith.cmpi slt, %d1, %win : i64
              %a2 = arith.cmpi sgt, %d0, %nwin : i64
              %a3 = arith.cmpi sgt, %d1, %nwin : i64
              %mono1 = arith.cmpi sge, %w2, %w : i64
              %mono0 = arith.cmpi sge, %w, %wb : i64
              %mono = arith.andi %mono0, %mono1 : i1
              %sok0 = arith.cmpi eq, %s, %c0 : i64
              // With ALARM the alarm reads back, without it -EOPNOTSUPP.
              %al = llvm.alloca %c1 x !llvm.array<2 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
              %ar = llvm.call @rtc_alarm_read(%al) : (!llvm.ptr) -> i64
              %ar0 = arith.cmpi eq, %ar, %c0 : i64
              %eop = arith.constant -95 : i64
              %ar1 = arith.cmpi eq, %ar, %eop : i64
              %arok = arith.ori %ar0, %ar1 : i1
              %sok = arith.andi %sok0, %arok : i1
              %k1 = arith.andi %a0, %a1 : i1
              %k2 = arith.andi %a2, %a3 : i1
              %k3 = arith.andi %k1, %k2 : i1
              %k4 = arith.andi %k3, %mono : i1
              %k5 = arith.andi %k4, %range : i1
              %ok = arith.andi %k5, %sok : i1
              %m = llvm.mlir.addressof @msg_wall : !llvm.ptr
              llvm.call @puts(%m) : (!llvm.ptr) -> ()
              %billion = arith.constant 1000000000 : i64
              %secs = arith.divsi %w, %billion : i64
              llvm.call @putu64(%secs) : (i64) -> ()
              %nl = arith.constant 10 : i8
              llvm.call @putc(%nl) : (i8) -> ()
              %e5 = arith.constant 5 : i64
              %rr = arith.select %ok, %c0, %e5 : i64
              scf.yield %rr : i64
            } else {
              %e4 = arith.constant 4 : i64
              scf.yield %e4 : i64
            }
            scf.yield %r4 : i64
          } else {
            %e3 = arith.constant 3 : i64
            scf.yield %e3 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %bad : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %e1 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
  // rtc_slew(o, e) for one offset: no correction before e = 0 or for
  // negative e, never beyond o nor of the other sign, at most 500 ppm over
  // any stride (|delta| <= stride / 2000 + 1), e + rtc_slew(o, e)
  // non-decreasing (also ns by ns around the first 2000 ns boundary), and
  // exactly o from e = |o| * 2000 on.
  func.func private @slew_ok(%o: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c50 = arith.constant 50 : i64
    %div = arith.constant 2000 : i64
    %far = arith.constant 1000000000000 : i64
    %true = arith.constant true
    %neg = arith.cmpi slt, %o, %c0 : i64
    %no = arith.subi %c0, %o : i64
    %abs = arith.select %neg, %no, %o : i64
    %tend = arith.muli %abs, %div : i64
    %q = arith.divui %tend, %c50 : i64
    %step = arith.addi %q, %c1 : i64
    %two = arith.muli %step, %c50 : i64
    %last = arith.addi %tend, %two : i64
    %lim = arith.divui %step, %div : i64
    %maxd = arith.addi %lim, %c1 : i64
    %init = llvm.call @rtc_slew(%o, %c0) : (i64, i64) -> i64
    %ok0 = arith.cmpi eq, %init, %c0 : i64
    %nege = arith.constant -5000 : i64
    %pre = llvm.call @rtc_slew(%o, %nege) : (i64, i64) -> i64
    %ok1 = arith.cmpi eq, %pre, %c0 : i64
    %scan:3 = scf.for %e = %step to %last step %step iter_args(%ok = %true, %ps = %c0, %pw = %c0) -> (i1, i64, i64) : i64 {
      %s = llvm.call @rtc_slew(%o, %e) : (i64, i64) -> i64
      %sn = arith.subi %c0, %s : i64
      %sneg = arith.cmpi slt, %s, %c0 : i64
      %sabs = arith.select %sneg, %sn, %s : i64
      %within = arith.cmpi ule, %sabs, %abs : i64
      %spos = arith.cmpi sgt, %s, %c0 : i64
      %wrong1 = arith.andi %neg, %spos : i1
      %opos = arith.cmpi sgt, %o, %c0 : i64
      %wrong2 = arith.andi %opos, %sneg : i1
      %wrong = arith.ori %wrong1, %wrong2 : i1
      %signok = arith.xori %wrong, %true : i1
      %d = arith.subi %s, %ps : i64
      %dn = arith.subi %c0, %d : i64
      %dneg = arith.cmpi slt, %d, %c0 : i64
      %dabs = arith.select %dneg, %dn, %d : i64
      %rate = arith.cmpi ule, %dabs, %maxd : i64
      %w = arith.addi %e, %s : i64
      %mono = arith.cmpi sge, %w, %pw : i64
      %a1 = arith.andi %within, %signok : i1
      %a2 = arith.andi %rate, %mono : i1
      %a3 = arith.andi %a1, %a2 : i1
      %nok = arith.andi %ok, %a3 : i1
      scf.yield %nok, %s, %w : i1, i64, i64
    }
    %lo = arith.constant 1990 : i64
    %hi = arith.constant 2011 : i64
    %pw0 = arith.constant 1989 : i64
    %ps0 = llvm.call @rtc_slew(%o, %pw0) : (i64, i64) -> i64
    %w0 = arith.addi %pw0, %ps0 : i64
    %fine:2 = scf.for %e = %lo to %hi step %c1 iter_args(%ok = %true, %pw = %w0) -> (i1, i64) : i64 {
      %s = llvm.call @rtc_slew(%o, %e) : (i64, i64) -> i64
      %w = arith.addi %e, %s : i64
      %mono = arith.cmpi sge, %w, %pw : i64
      %nok = arith.andi %ok, %mono : i1
      scf.yield %nok, %w : i1, i64
    }
    %at = llvm.call @rtc_slew(%o, %tend) : (i64, i64) -> i64
    %after = arith.addi %tend, %far : i64
    %late = llvm.call @rtc_slew(%o, %after) : (i64, i64) -> i64
    %done1 = arith.cmpi eq, %at, %o : i64
    %done2 = arith.cmpi eq, %late, %o : i64
    %b1 = arith.andi %ok0, %ok1 : i1
    %b2 = arith.andi %scan#0, %fine#0 : i1
    %b3 = arith.andi %done1, %done2 : i1
    %b4 = arith.andi %b1, %b2 : i1
    %r = arith.andi %b4, %b3 : i1
    return %r : i1
  }

  // Offsets: 0, +-1 ns, 1999 ns, -7 ns, +1 ms, -1 ms, +3 s.
  llvm.mlir.global internal constant @slew_offsets(dense<[0, 1, -1, 1999, -7, 1000000, -1000000, 3000000000]> : tensor<8xi64>) {addr_space = 0 : i32} : !llvm.array<8 x i64>
  func.func @test_rtcio_slew() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,rtc,smt,viommu", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %offs = llvm.mlir.addressof @slew_offsets : !llvm.ptr
    %n = arith.constant 8 : i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %op = llvm.getelementptr %offs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %op {alignment = 8 : i64} : !llvm.ptr -> i64
      %ok = func.call @slew_ok(%o) : (i64) -> i1
      %code = arith.addi %i, %c1 : i64
      %first = arith.cmpi eq, %acc, %c0 : i64
      %fail = arith.xori %ok, %true : i1
      %take = arith.andi %first, %fail : i1
      %nacc = arith.select %take, %code, %acc : i64
      scf.yield %nacc : i64
    }
    return %bad : i64
  }

  // Response outcomes as xfer judges them: a READ answered with only its
  // 8-byte head and status OK is -EIO (it used to read as clock 0), a full
  // READ / READ_ALARM is 0, an error status keeps its errno even with the
  // head alone, an unknown status is -EIO.  Returns the first failing
  // check (1-based).
  func.func @test_rtcio_resp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %eio = arith.constant -5 : i64
    %enodev = arith.constant -19 : i64
    %eop = arith.constant -95 : i64
    %read = arith.constant 1 : i64
    %ralarm = arith.constant 4099 : i64
    %salarm = arith.constant 4100 : i64
    %nr = llvm.call @rtc_resp_need(%read) : (i64) -> i64
    %na = llvm.call @rtc_resp_need(%ralarm) : (i64) -> i64
    %ns = llvm.call @rtc_resp_need(%salarm) : (i64) -> i64
    %k1 = arith.cmpi eq, %nr, %c16 : i64
    %k2 = arith.cmpi eq, %na, %c24 : i64
    %k3 = arith.cmpi eq, %ns, %c8 : i64
    %e4 = llvm.call @rtc_resp_errno(%c0, %c8, %nr) : (i64, i64, i64) -> i64
    %k4 = arith.cmpi eq, %e4, %eio : i64
    %e5 = llvm.call @rtc_resp_errno(%c0, %c16, %nr) : (i64, i64, i64) -> i64
    %k5 = arith.cmpi eq, %e5, %c0 : i64
    %e6 = llvm.call @rtc_resp_errno(%c0, %c16, %na) : (i64, i64, i64) -> i64
    %k6 = arith.cmpi eq, %e6, %eio : i64
    %e7 = llvm.call @rtc_resp_errno(%c3, %c8, %nr) : (i64, i64, i64) -> i64
    %k7 = arith.cmpi eq, %e7, %enodev : i64
    %e8 = llvm.call @rtc_resp_errno(%c2, %c8, %na) : (i64, i64, i64) -> i64
    %k8 = arith.cmpi eq, %e8, %eop : i64
    %e9 = llvm.call @rtc_resp_errno(%c9, %c24, %na) : (i64, i64, i64) -> i64
    %k9 = arith.cmpi eq, %e9, %eio : i64
    %e10 = llvm.call @rtc_resp_errno(%c0, %c8, %ns) : (i64, i64, i64) -> i64
    %k10 = arith.cmpi eq, %e10, %c0 : i64
    %r10 = arith.select %k10, %c0, %c24 : i64
    %t9 = arith.constant 9 : i64
    %r9 = arith.select %k9, %r10, %t9 : i64
    %t8 = arith.constant 8 : i64
    %r8 = arith.select %k8, %r9, %t8 : i64
    %t7 = arith.constant 7 : i64
    %r7 = arith.select %k7, %r8, %t7 : i64
    %t6 = arith.constant 6 : i64
    %r6 = arith.select %k6, %r7, %t6 : i64
    %t5 = arith.constant 5 : i64
    %r5 = arith.select %k5, %r6, %t5 : i64
    %t4 = arith.constant 4 : i64
    %r4 = arith.select %k4, %r5, %t4 : i64
    %r3 = arith.select %k3, %r4, %c3 : i64
    %r2 = arith.select %k2, %r3, %c2 : i64
    %r1 = arith.select %k1, %r2, %c1 : i64
    return %r1 : i64
  }

  // Alarm callback (interrupt context): the wall time it ran at.
  func.func private @on_alarm(%ctx: !llvm.ptr) {
    %w = llvm.call @rtc_wall_ns() : () -> i64
    llvm.store %w, %ctx atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Waits up to `limit` ns (1 ms sleeps) for on_alarm; its wall time or 0.
  func.func private @await_alarm(%limit: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms = arith.constant 1000000 : i64
    %g = llvm.mlir.addressof @alarm_at : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %limit : i64
    %at = scf.while (%u = %c0) : (i64) -> i64 {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %none = arith.cmpi eq, %v, %c0 : i64
      %time = arith.cmpi slt, %now, %end : i64
      %more = arith.andi %none, %time : i1
      scf.condition(%more) %v : i64
    } do {
    ^bb0(%v2: i64):
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      scf.yield %v2 : i64
    }
    return %at : i64
  }

  // An alarm 200 ms ahead fires within 5 ms of its time (wall clock as
  // seen by the callback) and reads back enabled; an alarm in the past
  // fires at once (virtio 1.4 §5.23.6.6); disabling clears the enabled
  // flag.
  func.func @test_rtc_alarm() -> i64 attributes {test.cases = "rtc"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ahead = arith.constant 200000000 : i64
    %tol = arith.constant 5000000 : i64
    %second = arith.constant 1000000000 : i64
    %quick = arith.constant 100000000 : i64
    %g = llvm.mlir.addressof @alarm_at : !llvm.ptr
    %cb = work.fn_addr @on_alarm
    %id = llvm.call @rtc_wall_clock() : () -> i64
    %noid = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %noid -> (i64) {
      %e1 = arith.constant 1 : i64
      scf.yield %e1 : i64
    } else {
      %s = llvm.call @rtc_sync() : () -> i64
      llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %w0 = llvm.call @rtc_wall_ns() : () -> i64
      %t = arith.addi %w0, %ahead : i64
      %e = llvm.call @rtc_set_alarm(%t, %cb, %g) : (i64, !llvm.ptr, !llvm.ptr) -> i64
      %set = arith.cmpi eq, %e, %c0 : i64
      %r2 = scf.if %set -> (i64) {
        %out = llvm.alloca %c1 x !llvm.array<2 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %rd = llvm.call @rtc_alarm_read(%out) : (!llvm.ptr) -> i64
        %at0 = llvm.load %out {alignment = 8 : i64} : !llvm.ptr -> i64
        %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %en0 = llvm.load %o1 {alignment = 8 : i64} : !llvm.ptr -> i64
        %rdok = arith.cmpi eq, %rd, %c0 : i64
        %same = arith.cmpi eq, %at0, %t : i64
        %on = arith.cmpi eq, %en0, %c1 : i64
        %k1 = arith.andi %rdok, %same : i1
        %readok = arith.andi %k1, %on : i1
        %fired = func.call @await_alarm(%second) : (i64) -> i64
        %late = arith.subi %fired, %t : i64
        %m = llvm.mlir.addressof @msg_late : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %lneg = arith.cmpi slt, %late, %c0 : i64
        %lmag = arith.subi %c0, %late : i64
        %labs = arith.select %lneg, %lmag, %late : i64
        scf.if %lneg {
          %minus = arith.constant 45 : i8
          llvm.call @putc(%minus) : (i8) -> ()
        }
        llvm.call @putu64(%labs) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
        %gotit = arith.cmpi ne, %fired, %c0 : i64
        %close = arith.cmpi sle, %labs, %tol : i64
        %r3 = scf.if %readok -> (i64) {
          %r4 = scf.if %gotit -> (i64) {
            %r5 = scf.if %close -> (i64) {
              // An alarm already due expires when set.
              llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %w1 = llvm.call @rtc_wall_ns() : () -> i64
              %past = arith.subi %w1, %second : i64
              %e2 = llvm.call @rtc_set_alarm(%past, %cb, %g) : (i64, !llvm.ptr, !llvm.ptr) -> i64
              %f2 = func.call @await_alarm(%quick) : (i64) -> i64
              %dis = llvm.call @rtc_alarm_disable() : () -> i64
              %rd2 = llvm.call @rtc_alarm_read(%out) : (!llvm.ptr) -> i64
              %en2 = llvm.load %o1 {alignment = 8 : i64} : !llvm.ptr -> i64
              %p1 = arith.cmpi eq, %e2, %c0 : i64
              %p2 = arith.cmpi ne, %f2, %c0 : i64
              %p3 = arith.cmpi eq, %dis, %c0 : i64
              %p4 = arith.cmpi eq, %rd2, %c0 : i64
              %p5 = arith.cmpi eq, %en2, %c0 : i64
              %q1 = arith.andi %p1, %p2 : i1
              %q2 = arith.andi %p3, %p4 : i1
              %q3 = arith.andi %q1, %q2 : i1
              %all = arith.andi %q3, %p5 : i1
              scf.if %all {
                %mo = llvm.mlir.addressof @msg_alarm_ok : !llvm.ptr
                llvm.call @puts(%mo) : (!llvm.ptr) -> ()
              }
              %e7 = arith.constant 7 : i64
              %rr = arith.select %all, %c0, %e7 : i64
              scf.yield %rr : i64
            } else {
              %e6 = arith.constant 6 : i64
              scf.yield %e6 : i64
            }
            scf.yield %r5 : i64
          } else {
            %e5 = arith.constant 5 : i64
            scf.yield %e5 : i64
          }
          scf.yield %r4 : i64
        } else {
          %e4 = arith.constant 4 : i64
          scf.yield %e4 : i64
        }
        // No callback may outlive the test.
        %d = llvm.call @rtc_alarm_disable() : () -> i64
        scf.yield %r3 : i64
      } else {
        %e3 = arith.constant 3 : i64
        scf.yield %e3 : i64
      }
      %sok = arith.cmpi eq, %s, %c0 : i64
      %e2c = arith.constant 2 : i64
      %rs = arith.select %sok, %r2, %e2c : i64
      scf.yield %rs : i64
    }
    return %r : i64
  }
}
