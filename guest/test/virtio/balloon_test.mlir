// virtio-balloon driver (guest/virtio/balloon.mlir).
//
// The verify `balloon` case runs tools/balloon_ctl.py on QMP: it sets the
// target to 1000 MiB of the 1 GiB guest at boot, to 768 MiB when the test
// prints "balloon: test inflate", back to 1024 MiB on "balloon: test
// deflate", and records query-balloon and the guest statistics the device
// collected (checked by after_case).  Without a host target (the `devices`
// case) only the statistics exchange is tested.  test_balloon_free_pages
// (the `balloon` case, free-page-reporting and free-page-hint on) waits for
// free page reports, prints "balloon: test hint", on which the host
// migrates the VM to a file (the device then requests free page hints) and
// resumes it, and waits for hinted pages and for the round's DONE.
// test_balloon_off (the `balloon-off` case, boot argument balloon=off):
// the host sets a 768 MiB target on a bound device; 3 s after the target
// arrived the balloon is still empty, `actual` is 0 and nothing was
// reported, while statistics requests are still answered; the guest then
// prints "balloon: off checked", on which tools/balloon_ctl.py --off
// records query-balloon's actual (the full 1 GiB).  test_balloon_host does
// nothing with routine activity off.
module {
  llvm.func @balloon_pages() -> i64
  llvm.func @balloon_target() -> i64
  llvm.func @balloon_actual() -> i64
  llvm.func @balloon_stats_requests() -> i64
  llvm.func @balloon_features() -> i64
  llvm.func @balloon_reported_pages() -> i64
  llvm.func @balloon_hinted_pages() -> i64
  llvm.func @balloon_hint_rounds() -> i64
  llvm.func @balloon_routine() -> i1
  llvm.func @pressure_reclaim(i64) -> i64
  llvm.func @phys_free_pages() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @msg_none("balloon: no device\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_notarget("balloon: no host target\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_routine_off("balloon: routine activity off\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_inflate("balloon: test inflate\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_bench("bench: balloon inflate \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_bench_d("bench: balloon deflate \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_bench_pages(" pages in \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_bench_ms(" ms\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_deflate("balloon: test deflate\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_done("balloon: test done\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_oom("balloon: deflate on oom pages \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_hint("balloon: test hint\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_hint_done("balloon: hint done, reported \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_hinted(" hinted \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_off_checked("balloon: off checked\0A\00") {addr_space = 0 : i32}

  // Sleeps 10 ms steps until pages == target == actual == want (want < 0:
  // any target), at most `secs` seconds.  True when it got there.
  func.func private @settle(%want: i64, %secs: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %step = arith.constant 10000000 : i64
    %billion = arith.constant 1000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %span = arith.muli %secs, %billion : i64
    %dl = arith.addi %t0, %span : i64
    %true = arith.constant true
    %ok = scf.while (%u = %c0) : (i64) -> i1 {
      %t = llvm.call @balloon_target() : () -> i64
      %p = llvm.call @balloon_pages() : () -> i64
      %a = llvm.call @balloon_actual() : () -> i64
      %any = arith.cmpi slt, %want, %c0 : i64
      %tw = arith.cmpi eq, %t, %want : i64
      %tm = arith.ori %any, %tw : i1
      %pt = arith.cmpi eq, %p, %t : i64
      %at = arith.cmpi eq, %a, %t : i64
      %m1 = arith.andi %tm, %pt : i1
      %done = arith.andi %m1, %at : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %dl : i64
      %stop = arith.ori %done, %late : i1
      %cont = arith.xori %stop, %true : i1
      scf.if %cont {
        %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.condition(%cont) %done : i1
    } do {
    ^bb0(%d: i1):
      scf.yield %c0 : i64
    }
    return %ok : i1
  }

  // The device asks for statistics at the polling interval (1 s) and the
  // driver answers every request.
  func.func @test_balloon_stats() -> i64 attributes {test.cases = "balloon,balloon-off,devices,iommu,iommu-fs,viommu"} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %f = llvm.call @balloon_features() : () -> i64
    %absent = arith.cmpi eq, %f, %enodev : i64
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %sb = arith.andi %f, %c2 : i64
      %stats = arith.cmpi ne, %sb, %c0 : i64
      %rr = scf.if %stats -> (i64) {
        %step = arith.constant 100000000 : i64
        %n = scf.while (%k = %c0) : (i64) -> i64 {
          %got = llvm.call @balloon_stats_requests() : () -> i64
          %enough = arith.cmpi sge, %got, %c2 : i64
          %c100 = arith.constant 100 : i64
          %late = arith.cmpi sge, %k, %c100 : i64
          %stop = arith.ori %enough, %late : i1
          %true = arith.constant true
          %cont = arith.xori %stop, %true : i1
          scf.condition(%cont) %k : i64
        } do {
        ^bb0(%k: i64):
          %s = llvm.call @sleep_ns(%step) : (i64) -> i1
          %c1 = arith.constant 1 : i64
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %k1 : i64
        }
        %got = llvm.call @balloon_stats_requests() : () -> i64
        %ok = arith.cmpi sge, %got, %c2 : i64
        %e = arith.constant 1 : i64
        %v = arith.select %ok, %c0, %e : i64
        scf.yield %v : i64
      } else {
        %e = arith.constant 2 : i64
        scf.yield %e : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Host-driven inflate to 768 MiB, deflate on OOM through the pressure
  // shrinker, deflate back to 1 GiB; the page allocator loses and regains
  // the pages.
  func.func @test_balloon_host() -> i64 attributes {test.cases = "balloon,base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,viommu"} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c3 = arith.constant 3 : i64
    %c30 = arith.constant 30 : i64
    %enodev = arith.constant -19 : i64
    %neg = arith.constant -1 : i64
    %slack = arith.constant 1024 : i64
    %t768 = arith.constant 65536 : i64
    %nl = arith.constant 10 : i8
    %f = llvm.call @balloon_features() : () -> i64
    %absent = arith.cmpi eq, %f, %enodev : i64
    %t0 = llvm.call @balloon_target() : () -> i64
    %notarget = arith.cmpi eq, %t0, %c0 : i64
    %routine = llvm.call @balloon_routine() : () -> i1
    %true = arith.constant true
    %off = arith.xori %routine, %true : i1
    %skip0 = arith.ori %absent, %notarget : i1
    %skip = arith.ori %skip0, %off : i1
    %r = scf.if %skip -> (i64) {
      %mt = llvm.mlir.addressof @msg_notarget : !llvm.ptr
      %mo = llvm.mlir.addressof @msg_routine_off : !llvm.ptr
      %m = arith.select %off, %mo, %mt : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %s1 = func.call @settle(%neg, %c30) : (i64, i64) -> i1
      %r1 = scf.if %s1 -> (i64) {
        %base = llvm.call @balloon_pages() : () -> i64
        %free0 = llvm.call @phys_free_pages() : () -> i64
        %mi = llvm.mlir.addressof @msg_inflate : !llvm.ptr
        llvm.call @puts(%mi) : (!llvm.ptr) -> ()
        %ti0 = llvm.call @monotonic_ns() : () -> i64
        %s2 = func.call @settle(%t768, %c30) : (i64, i64) -> i1
        %ti1 = llvm.call @monotonic_ns() : () -> i64
        // Inflation rate (pipelined requests, per-node batches): pages
        // moved and the time to the target, 10 ms polling resolution.
        %mb = llvm.mlir.addressof @msg_bench : !llvm.ptr
        llvm.call @puts(%mb) : (!llvm.ptr) -> ()
        %moved = arith.subi %t768, %base : i64
        llvm.call @putu64(%moved) : (i64) -> ()
        %mbp = llvm.mlir.addressof @msg_bench_pages : !llvm.ptr
        llvm.call @puts(%mbp) : (!llvm.ptr) -> ()
        %tidt = arith.subi %ti1, %ti0 : i64
        %mil = arith.constant 1000000 : i64
        %tims = arith.divui %tidt, %mil : i64
        llvm.call @putu64(%tims) : (i64) -> ()
        %mbm = llvm.mlir.addressof @msg_bench_ms : !llvm.ptr
        llvm.call @puts(%mbm) : (!llvm.ptr) -> ()
        %r2 = scf.if %s2 -> (i64) {
          %free1 = llvm.call @phys_free_pages() : () -> i64
          %lost = arith.subi %free0, %free1 : i64
          %grew = arith.subi %t768, %base : i64
          %need = arith.subi %grew, %slack : i64
          %gone = arith.cmpi sge, %lost, %need : i64
          // Deflate on OOM (when negotiated), then the worker re-inflates.
          %ob = arith.andi %f, %c4 : i64
          %oom = arith.cmpi ne, %ob, %c0 : i64
          %oomok = scf.if %oom -> (i1) {
            %rel = llvm.call @pressure_reclaim(%c3) : (i64) -> i64
            %m = llvm.mlir.addressof @msg_oom : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
            llvm.call @putu64(%rel) : (i64) -> ()
            llvm.call @putc(%nl) : (i8) -> ()
            %some = arith.cmpi sgt, %rel, %c0 : i64
            %back = func.call @settle(%t768, %c30) : (i64, i64) -> i1
            %k = arith.andi %some, %back : i1
            scf.yield %k : i1
          } else {
            %t = arith.constant true
            scf.yield %t : i1
          }
          %md = llvm.mlir.addressof @msg_deflate : !llvm.ptr
          llvm.call @puts(%md) : (!llvm.ptr) -> ()
          %td0 = llvm.call @monotonic_ns() : () -> i64
          %s3 = func.call @settle(%c0, %c30) : (i64, i64) -> i1
          %td1 = llvm.call @monotonic_ns() : () -> i64
          // Deflation rate (pipelined requests): pages moved back and the
          // time to an empty balloon, 10 ms polling resolution.
          %mbd = llvm.mlir.addressof @msg_bench_d : !llvm.ptr
          llvm.call @puts(%mbd) : (!llvm.ptr) -> ()
          llvm.call @putu64(%t768) : (i64) -> ()
          %mbp2 = llvm.mlir.addressof @msg_bench_pages : !llvm.ptr
          llvm.call @puts(%mbp2) : (!llvm.ptr) -> ()
          %tddt = arith.subi %td1, %td0 : i64
          %mil2 = arith.constant 1000000 : i64
          %tdms = arith.divui %tddt, %mil2 : i64
          llvm.call @putu64(%tdms) : (i64) -> ()
          %mbm2 = llvm.mlir.addressof @msg_bench_ms : !llvm.ptr
          llvm.call @puts(%mbm2) : (!llvm.ptr) -> ()
          %free2 = llvm.call @phys_free_pages() : () -> i64
          %gain = arith.subi %free2, %free0 : i64
          %bneed = arith.subi %base, %slack : i64
          %regained = arith.cmpi sge, %gain, %bneed : i64
          %mdone = llvm.mlir.addressof @msg_done : !llvm.ptr
          llvm.call @puts(%mdone) : (!llvm.ptr) -> ()
          %e3 = arith.constant 3 : i64
          %e4 = arith.constant 4 : i64
          %e5 = arith.constant 5 : i64
          %e6 = arith.constant 6 : i64
          %v1 = arith.select %regained, %c0, %e6 : i64
          %v2 = arith.select %s3, %v1, %e5 : i64
          %v3 = arith.select %oomok, %v2, %e4 : i64
          %v4 = arith.select %gone, %v3, %e3 : i64
          scf.yield %v4 : i64
        } else {
          %e2 = arith.constant 2 : i64
          scf.yield %e2 : i64
        }
        scf.yield %r2 : i64
      } else {
        %e1 = arith.constant 1 : i64
        scf.yield %e1 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Sleeps 10 ms steps until fn() > 0, at most `secs` seconds; fn's value.
  func.func private @await_pos(%fn: !llvm.ptr, %secs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %step = arith.constant 10000000 : i64
    %billion = arith.constant 1000000000 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %span = arith.muli %secs, %billion : i64
    %dl = arith.addi %t0, %span : i64
    %v = scf.while (%u = %c0) : (i64) -> i64 {
      %x = llvm.call %fn() : !llvm.ptr, () -> i64
      %pos = arith.cmpi sgt, %x, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %dl : i64
      %stop = arith.ori %pos, %late : i1
      %cont = arith.xori %stop, %true : i1
      scf.if %cont {
        %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.condition(%cont) %x : i64
    } do {
    ^bb0(%x2: i64):
      scf.yield %c0 : i64
    }
    return %v : i64
  }

  // FREE_PAGE_REPORTING and FREE_PAGE_HINT (both negotiated in this case):
  // the boot's free memory is reported within 30 s; a host migration's
  // hint request is answered with hinted pages within 120 s.
  func.func @test_balloon_free_pages() -> i64 attributes {test.cases = "balloon", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c30 = arith.constant 30 : i64
    %c120 = arith.constant 120 : i64
    %nl = arith.constant 10 : i8
    %f = llvm.call @balloon_features() : () -> i64
    %hb = arith.andi %f, %c8 : i64
    %rb = arith.andi %f, %c32 : i64
    %hint = arith.cmpi ne, %hb, %c0 : i64
    %rep = arith.cmpi ne, %rb, %c0 : i64
    %rf = llvm.mlir.addressof @balloon_reported_pages : !llvm.ptr
    %reported = func.call @await_pos(%rf, %c30) : (!llvm.ptr, i64) -> i64
    %mh = llvm.mlir.addressof @msg_hint : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    %hf = llvm.mlir.addressof @balloon_hinted_pages : !llvm.ptr
    %hinted = func.call @await_pos(%hf, %c120) : (!llvm.ptr, i64) -> i64
    // The round ends (DONE: hinted blocks back) after the migration, so
    // the following tests see stable free memory.
    %df = llvm.mlir.addressof @balloon_hint_rounds : !llvm.ptr
    %rounds = func.call @await_pos(%df, %c120) : (!llvm.ptr, i64) -> i64
    %ended = arith.cmpi sgt, %rounds, %c0 : i64
    %md = llvm.mlir.addressof @msg_hint_done : !llvm.ptr
    llvm.call @puts(%md) : (!llvm.ptr) -> ()
    llvm.call @putu64(%reported) : (i64) -> ()
    %mx = llvm.mlir.addressof @msg_hinted : !llvm.ptr
    llvm.call @puts(%mx) : (!llvm.ptr) -> ()
    llvm.call @putu64(%hinted) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %rpos = arith.cmpi sgt, %reported, %c0 : i64
    %hpos = arith.cmpi sgt, %hinted, %c0 : i64
    %c5 = arith.constant 5 : i64
    %v0 = arith.select %ended, %c0, %c5 : i64
    %v1 = arith.select %hpos, %v0, %c4 : i64
    %v2 = arith.select %rpos, %v1, %c3 : i64
    %v3 = arith.select %rep, %v2, %c2 : i64
    %v4 = arith.select %hint, %v3, %c1 : i64
    return %v4 : i64
  }

  // balloon=off: bound, the host target arrives and is not followed.
  func.func @test_balloon_off() -> i64 attributes {test.cases = "balloon-off"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c30 = arith.constant 30 : i64
    %wait = arith.constant 3000000000 : i64
    %f = llvm.call @balloon_features() : () -> i64
    %bound = arith.cmpi sge, %f, %c0 : i64
    %routine = llvm.call @balloon_routine() : () -> i1
    %target = llvm.mlir.addressof @balloon_target : !llvm.ptr
    %t = func.call @await_pos(%target, %c30) : (!llvm.ptr, i64) -> i64
    %s = llvm.call @sleep_ns(%wait) : (i64) -> i1
    %held = llvm.call @balloon_pages() : () -> i64
    %actual = llvm.call @balloon_actual() : () -> i64
    %rep = llvm.call @balloon_reported_pages() : () -> i64
    %stats = llvm.call @balloon_stats_requests() : () -> i64
    %m = llvm.mlir.addressof @msg_off_checked : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %has_t = arith.cmpi sgt, %t, %c0 : i64
    %empty = arith.cmpi eq, %held, %c0 : i64
    %a0 = arith.cmpi eq, %actual, %c0 : i64
    %r0 = arith.cmpi eq, %rep, %c0 : i64
    %st = arith.cmpi sgt, %stats, %c0 : i64
    %v6 = arith.select %st, %c0, %c6 : i64
    %v5 = arith.select %r0, %v6, %c5 : i64
    %v4 = arith.select %a0, %v5, %c4 : i64
    %v3 = arith.select %empty, %v4, %c3 : i64
    %v2 = arith.select %has_t, %v3, %c2 : i64
    %v1 = arith.select %routine, %c1, %v2 : i64
    %v0 = arith.select %bound, %v1, %c1 : i64
    return %v0 : i64
  }
}
