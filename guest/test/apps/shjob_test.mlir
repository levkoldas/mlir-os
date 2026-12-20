// Shell jobs, job control and typed record pipelines (apps/shjob.mlir,
// apps/shell.mlir), each test in a SCRIPT session of its own
// (test/lib/shell.mlir t_sh_open) run as the console's task runs lines;
// keys come from a helper task through sh_session_interrupt /
// sh_session_stop as from the input task.
//
//   test_shell_typed   typed records: `wc -l` emits an integer that head
//                      and grep pass on as itself and the sink prints in
//                      decimal; fused grep | head | wc; head 0; an empty
//                      grep feeding wc -l
//   test_shell_bg      `sleep 0.3 | grep x | head 1 | wc &` returns at once
//                      (status 0 within 200 ms); `jobs -l` shows it running
//                      with 4 stages in 2 tasks (grep, head and wc fused);
//                      after it ends the next line reaps it.  A slow or
//                      failed launch prints "shell_bg: status <s> in <ns>
//                      ns, steal <ns> ns" (this vCPU's KVM steal time)
//   test_shell_stop    Ctrl-Z stops a foreground `sleep 0.5` (status 148,
//                      at once); `jobs` shows it stopped; `bg` continues it,
//                      `fg` waits for it (status 0, no earlier than 0.5 s)
//   test_shell_cancel  Ctrl-C cancels `rng 4096 | sleep 5 | wc` (status
//                      130 long before 5 s: the blocked writer and reader
//                      wake); `kill %1` cancels a background `sleep 5`;
//                      `&` misplaced is a parse error; a Ctrl-C typed
//                      while a line starts (sh_line_begin) cancels its job
//   test_shell_sleep_long  `sleep 9223372036.854 &` (just under 2^63 ns,
//                      so uptime + the sleep passes 2^63 - 1): the job is
//                      still running 200 ms later (the deadline saturates
//                      instead of wrapping to the past); `kill %1` ends it
module {
  llvm.mlir.global internal constant @m_bg("shell_bg: status \00 in \00 ns, steal \00 ns\0A\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @cpu_id() -> i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.mlir.global internal constant @l_wcl("echo a b | wc -l\00")
  llvm.mlir.global internal constant @o_one("1\0A\00")
  llvm.mlir.global internal constant @l_wclhead("echo x | wc -l | head 1 | grep 1\00")
  llvm.mlir.global internal constant @l_fused("echo needle | grep needle | head 1 | wc\00")
  llvm.mlir.global internal constant @o_fused("1 1 7\0A\00")
  llvm.mlir.global internal constant @l_head0("echo a | head 0\00")
  llvm.mlir.global internal constant @o_empty("\00")
  llvm.mlir.global internal constant @l_nomatch("echo x | grep y | wc -l\00")
  llvm.mlir.global internal constant @o_zero("0\0A\00")

  llvm.mlir.global internal constant @l_bg("sleep 0.3 | grep x | head 1 | wc &\00")
  llvm.mlir.global internal constant @l_jobsl("jobs -l\00")
  llvm.mlir.global internal constant @o_jobsl("[1] Running  sleep 0.3 | grep x | head 1 | wc &\0A    tasks 2 stages 4\0A\00")
  llvm.mlir.global internal constant @l_jobs("jobs\00")
  llvm.mlir.global internal constant @l_sleep5("sleep 0.5\00")
  llvm.mlir.global internal constant @o_stopped("[1] Stopped  sleep 0.5\0A\00")
  llvm.mlir.global internal constant @o_running("[1] Running  sleep 0.5 &\0A\00")
  llvm.mlir.global internal constant @l_bgcmd("bg\00")
  llvm.mlir.global internal constant @l_fgcmd("fg\00")
  llvm.mlir.global internal constant @l_pipe("rng 4096 | sleep 5 | wc\00")
  llvm.mlir.global internal constant @l_bgsleep("sleep 5 &\00")
  llvm.mlir.global internal constant @l_kill("kill %1\00")
  llvm.mlir.global internal constant @l_fg5("sleep 5\00")
  llvm.mlir.global internal constant @l_badamp("echo a & b\00")
  llvm.mlir.global internal constant @l_amp("&\00")
  llvm.mlir.global internal constant @l_longsleep("sleep 9223372036.854 &\00")
  llvm.mlir.global internal constant @o_longsleep("[1] Running  sleep 9223372036.854 &\0A\00")

  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @t_sh_open(i64) -> !llvm.ptr
  func.func private @t_sh_session(!llvm.ptr) -> !llvm.ptr
  func.func private @t_sh_in(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_sh_in_expect(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @t_sh_close(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @sh_session_interrupt(!llvm.ptr) -> i1
  llvm.func @sh_session_stop(!llvm.ptr) -> i1
  llvm.func @sh_line_begin(!llvm.ptr) -> i1

  // Runs a NUL-terminated line in the session of handle h; its status.
  func.func private @run(%h: !llvm.ptr, %line: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r:2 = func.call @t_sh_in(%h, %line, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    return %r#0 : i64
  }

  // A SCRIPT session for one test (null without memory: every check of
  // the test then fails).
  func.func private @open() -> !llvm.ptr {
    %ks = layout.constant @SH_SESSION_SCRIPT
    %h = func.call @t_sh_open(%ks) : (i64) -> !llvm.ptr
    return %h : !llvm.ptr
  }

  // Ctrl-C (3) or Ctrl-Z (26) for session s; true when taken.
  func.func private @key(%s: !llvm.ptr, %key: i64) -> i1 {
    %c3 = arith.constant 3 : i64
    %isc = arith.cmpi eq, %key, %c3 : i64
    %r = scf.if %isc -> (i1) {
      %v = llvm.call @sh_session_interrupt(%s) : (!llvm.ptr) -> i1
      scf.yield %v : i1
    } else {
      %v = llvm.call @sh_session_stop(%s) : (!llvm.ptr) -> i1
      scf.yield %v : i1
    }
    return %r : i1
  }

  // Helper task: after arg[1] ns, hands key arg[0] to the foreground job
  // of session arg[2] (retrying until one is in the foreground, at most
  // 2 s).
  func.func private @key_later(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c400 = arith.constant 400 : i64
    %ms5 = arith.constant 5000000 : i64
    %key = llvm.load %arg : !llvm.ptr -> i64
    %dp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %delay = llvm.load %dp : !llvm.ptr -> i64
    %sp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %sess = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %s = llvm.call @sleep_ns(%delay) : (i64) -> i1
    %tries = scf.while (%k = %c0) : (i64) -> i64 {
      %taken = func.call @key(%sess, %key) : (!llvm.ptr, i64) -> i1
      %t = arith.constant true
      %not = arith.xori %taken, %t : i1
      %under = arith.cmpi ult, %k, %c400 : i64
      %go = arith.andi %not, %under : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k2: i64):
      %z = llvm.call @sleep_ns(%ms5) : (i64) -> i1
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    return %tries : i64
  }

  func.func @test_shell_typed() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %l1 = llvm.mlir.addressof @l_wcl : !llvm.ptr
    %one = llvm.mlir.addressof @o_one : !llvm.ptr
    %ok1 = func.call @t_sh_expect(%l1, %c0, %one) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %l2 = llvm.mlir.addressof @l_wclhead : !llvm.ptr
    %ok2 = func.call @t_sh_expect(%l2, %c0, %one) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %l3 = llvm.mlir.addressof @l_fused : !llvm.ptr
    %o3 = llvm.mlir.addressof @o_fused : !llvm.ptr
    %ok3 = func.call @t_sh_expect(%l3, %c0, %o3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %l4 = llvm.mlir.addressof @l_head0 : !llvm.ptr
    %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
    %ok4 = func.call @t_sh_expect(%l4, %c0, %oe) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %l5 = llvm.mlir.addressof @l_nomatch : !llvm.ptr
    %o5 = llvm.mlir.addressof @o_zero : !llvm.ptr
    %ok5 = func.call @t_sh_expect(%l5, %c0, %o5) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    return %e5 : i64
  }

  func.func private @bg_in(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %ms200 = arith.constant 200000000 : i64
    %ms700 = arith.constant 700000000 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %s0 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %lb = llvm.mlir.addressof @l_bg : !llvm.ptr
    %st = func.call @run(%h, %lb) : (!llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %s1 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %dt = arith.subi %t1, %t0 : i64
    %ok1a = arith.cmpi eq, %st, %c0 : i64
    %ok1b = arith.cmpi slt, %dt, %ms200 : i64
    %ok1 = arith.andi %ok1a, %ok1b : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    scf.if %ok1 {
    } else {
      %m = llvm.mlir.addressof @m_bg : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%st) : (i64) -> ()
      %m1 = llvm.getelementptr %m[18] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%dt) : (i64) -> ()
      %m2 = llvm.getelementptr %m[23] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      %sd = arith.subi %s1, %s0 : i64
      llvm.call @putu64(%sd) : (i64) -> ()
      %m3 = llvm.getelementptr %m[35] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    }
    %lj = llvm.mlir.addressof @l_jobsl : !llvm.ptr
    %oj = llvm.mlir.addressof @o_jobsl : !llvm.ptr
    %ok2 = func.call @t_sh_in_expect(%h, %lj, %c0, %oj) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %s = llvm.call @sleep_ns(%ms700) : (i64) -> i1
    %lj2 = llvm.mlir.addressof @l_jobs : !llvm.ptr
    %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
    %ok3 = func.call @t_sh_in_expect(%h, %lj2, %c0, %oe) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    return %e3 : i64
  }

  func.func private @stop_in(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c148 = arith.constant 148 : i64
    %ctlz = arith.constant 26 : i64
    %ms50 = arith.constant 50000000 : i64
    %ms400 = arith.constant 400000000 : i64
    %ms500 = arith.constant 500000000 : i64
    %arg = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %ctlz, %arg : i64, !llvm.ptr
    %dp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ms50, %dp : i64, !llvm.ptr
    %sess = func.call @t_sh_session(%h) : (!llvm.ptr) -> !llvm.ptr
    %sp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %sess, %sp : !llvm.ptr, !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %task = work.spawn @key_later(%arg) interactive
    %ls = llvm.mlir.addressof @l_sleep5 : !llvm.ptr
    %st = func.call @run(%h, %ls) : (!llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %kt = work.join %task
    %dt = arith.subi %t1, %t0 : i64
    %ok1a = arith.cmpi eq, %st, %c148 : i64
    %ok1b = arith.cmpi slt, %dt, %ms400 : i64
    %ok1 = arith.andi %ok1a, %ok1b : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %lj = llvm.mlir.addressof @l_jobs : !llvm.ptr
    %os = llvm.mlir.addressof @o_stopped : !llvm.ptr
    %ok2 = func.call @t_sh_in_expect(%h, %lj, %c0, %os) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %lbg = llvm.mlir.addressof @l_bgcmd : !llvm.ptr
    %sb = func.call @run(%h, %lbg) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %sb, %c0 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %or = llvm.mlir.addressof @o_running : !llvm.ptr
    %ok4 = func.call @t_sh_in_expect(%h, %lj, %c0, %or) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %lfg = llvm.mlir.addressof @l_fgcmd : !llvm.ptr
    %sf = func.call @run(%h, %lfg) : (!llvm.ptr, !llvm.ptr) -> i64
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %dt2 = arith.subi %t2, %t0 : i64
    %ok5a = arith.cmpi eq, %sf, %c0 : i64
    %ok5b = arith.cmpi sge, %dt2, %ms500 : i64
    %ok5 = arith.andi %ok5a, %ok5b : i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
    %ok6 = func.call @t_sh_in_expect(%h, %lj, %c0, %oe) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    return %e6 : i64
  }

  func.func private @cancel_in(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c100 = arith.constant 100 : i64
    %c130 = arith.constant 130 : i64
    %ctlc = arith.constant 3 : i64
    %ms20 = arith.constant 20000000 : i64
    %ms50 = arith.constant 50000000 : i64
    %s2 = arith.constant 2000000000 : i64
    %arg = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %ctlc, %arg : i64, !llvm.ptr
    %dp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ms50, %dp : i64, !llvm.ptr
    %sess = func.call @t_sh_session(%h) : (!llvm.ptr) -> !llvm.ptr
    %sp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %sess, %sp : !llvm.ptr, !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %task = work.spawn @key_later(%arg) interactive
    %lp = llvm.mlir.addressof @l_pipe : !llvm.ptr
    %st = func.call @run(%h, %lp) : (!llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %kt = work.join %task
    %dt = arith.subi %t1, %t0 : i64
    %ok1a = arith.cmpi eq, %st, %c130 : i64
    %ok1b = arith.cmpi slt, %dt, %s2 : i64
    %ok1 = arith.andi %ok1a, %ok1b : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %lj = llvm.mlir.addressof @l_jobs : !llvm.ptr
    %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
    %ok2 = func.call @t_sh_in_expect(%h, %lj, %c0, %oe) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // kill %1 on a background job.
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %lb = llvm.mlir.addressof @l_bgsleep : !llvm.ptr
    %sb = func.call @run(%h, %lb) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %sb, %c0 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %lk = llvm.mlir.addressof @l_kill : !llvm.ptr
    %sk = func.call @run(%h, %lk) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok4 = arith.cmpi eq, %sk, %c0 : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // Reaped within 2 s (polls every 20 ms).
    %gone = scf.while (%k = %c0) : (i64) -> i64 {
      %z = llvm.call @sleep_ns(%ms20) : (i64) -> i1
      %ok = func.call @t_sh_in_expect(%h, %lj, %c0, %oe) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
      %t = arith.constant true
      %not = arith.xori %ok, %t : i1
      %under = arith.cmpi ult, %k, %c100 : i64
      %go = arith.andi %not, %under : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k2: i64):
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    %t3 = llvm.call @monotonic_ns() : () -> i64
    %dt3 = arith.subi %t3, %t2 : i64
    %ok5 = arith.cmpi slt, %dt3, %s2 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %la = llvm.mlir.addressof @l_badamp : !llvm.ptr
    %sa = func.call @run(%h, %la) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok6 = arith.cmpi eq, %sa, %c2 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    %la2 = llvm.mlir.addressof @l_amp : !llvm.ptr
    %sa2 = func.call @run(%h, %la2) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok7 = arith.cmpi eq, %sa2, %c2 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    // Ctrl-C while the line starts (its job not yet in front): kept for
    // the job, which is cancelled as it starts.
    %begun = llvm.call @sh_line_begin(%sess) : (!llvm.ptr) -> i1
    %early = llvm.call @sh_session_interrupt(%sess) : (!llvm.ptr) -> i1
    %t4 = llvm.call @monotonic_ns() : () -> i64
    %ls5 = llvm.mlir.addressof @l_fg5 : !llvm.ptr
    %s5 = func.call @run(%h, %ls5) : (!llvm.ptr, !llvm.ptr) -> i64
    %t5 = llvm.call @monotonic_ns() : () -> i64
    %dt5 = arith.subi %t5, %t4 : i64
    %ok8a = arith.cmpi eq, %s5, %c130 : i64
    %ok8b = arith.cmpi slt, %dt5, %s2 : i64
    %ok8c = arith.andi %ok8a, %ok8b : i1
    %ok8 = arith.andi %ok8c, %early : i1
    %c8 = arith.constant 8 : i64
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    return %e8 : i64
  }

  // Runs body(h) in a fresh SCRIPT session; 99 without one.
  func.func private @in_session(%body: !llvm.ptr) -> i64 {
    %c99 = arith.constant 99 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = func.call @open() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %h, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c99 : i64
    } else {
      %v = llvm.call %body(%h) : !llvm.ptr, (!llvm.ptr) -> i64
      func.call @t_sh_close(%h) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @test_shell_bg() -> i64 {
    %f = work.fn_addr @bg_in
    %r = func.call @in_session(%f) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_shell_stop() -> i64 {
    %f = work.fn_addr @stop_in
    %r = func.call @in_session(%f) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_shell_cancel() -> i64 {
    %f = work.fn_addr @cancel_in
    %r = func.call @in_session(%f) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func private @long_in(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %ms20 = arith.constant 20000000 : i64
    %ms200 = arith.constant 200000000 : i64
    %ll = llvm.mlir.addressof @l_longsleep : !llvm.ptr
    %s1 = func.call @run(%h, %ll) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %s1, %c0 : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %z = llvm.call @sleep_ns(%ms200) : (i64) -> i1
    %lj = llvm.mlir.addressof @l_jobs : !llvm.ptr
    %ol = llvm.mlir.addressof @o_longsleep : !llvm.ptr
    %ok2 = func.call @t_sh_in_expect(%h, %lj, %c0, %ol) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %lk = llvm.mlir.addressof @l_kill : !llvm.ptr
    %sk = func.call @run(%h, %lk) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %sk, %c0 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // Reaped within 2 s.
    %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
    %k = scf.while (%k0 = %c0) : (i64) -> i64 {
      %y = llvm.call @sleep_ns(%ms20) : (i64) -> i1
      %ok = func.call @t_sh_in_expect(%h, %lj, %c0, %oe) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
      %t = arith.constant true
      %not = arith.xori %ok, %t : i1
      %under = arith.cmpi ult, %k0, %c100 : i64
      %go = arith.andi %not, %under : i1
      scf.condition(%go) %k0 : i64
    } do {
    ^bb0(%k2: i64):
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    %ok4 = arith.cmpi ult, %k, %c100 : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    return %e4 : i64
  }

  func.func @test_shell_sleep_long() -> i64 {
    %f = work.fn_addr @long_in
    %r = func.call @in_session(%f) : (!llvm.ptr) -> i64
    return %r : i64
  }
}
