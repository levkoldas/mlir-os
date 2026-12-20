// Shell sessions (apps/shell.mlir sh_session_*, apps/shjob.mlir,
// apps/shhist.mlir, apps/shcomplete.mlir): sessions run lines
// concurrently and keep their jobs, text, history and keys apart.
//
//   test_shell_sessions_concurrent  two sessions each start `sleep 5 &`
//       as their job 1; while A runs `sleep 0.5 | wc -l` in a helper task,
//       a second line in A is refused (-EBUSY), B runs `echo a b | wc`
//       at once ("1 2 4"), Ctrl-C to B finds no foreground job, Ctrl-C to
//       A cancels A's line (status 130, A's text "^C") and B's job 1 is
//       still running
//   test_shell_session_errors  an unknown command, a usage error, a
//       failed command, a parse error and a usage error of a stage whose
//       output is a pipe all print in their own session's text, nothing
//       in the other session's
//   test_shell_session_history  two window sessions recall only their own
//       lines; a SCRIPT session keeps none and `history` prints nothing
//   test_shell_session_complete  "his" completes through the session to
//       commands starting with "his" (history among them); "fg %" to the
//       session's jobs "%1" and "%2", exactly
//   test_shell_read_secret  a foreground stage of a window session reads
//       "ab<DEL>c<ESC>[Ad<CR>" as "acd" with nothing echoed (the session's
//       text is the prompt and a newline), 7 bytes into a 4-byte buffer as
//       -EMSGSIZE, and a read waiting for keys ends with -ECANCELED when
//       Ctrl-C (sh_session_interrupt) cancels its job
//   test_shell_session_input  bad kind / sink combinations make no
//       session; a window's input queue takes at most SH_INPUT_CAP bytes,
//       a SCRIPT session none (-EPIPE)
module {
  llvm.mlir.global internal constant @l_bgsleep("sleep 5 &\00")
  llvm.mlir.global internal constant @o_bg1("[1] sleep 5 &\0A\00")
  llvm.mlir.global internal constant @l_jobs("jobs\00")
  llvm.mlir.global internal constant @o_run1("[1] Running  sleep 5 &\0A\00")
  llvm.mlir.global internal constant @l_slow("sleep 0.5 | wc -l\00")
  llvm.mlir.global internal constant @l_x("echo x")
  llvm.mlir.global internal constant @l_wc("echo a b | wc\00")
  llvm.mlir.global internal constant @o_wc("1 2 4\0A\00")
  llvm.mlir.global internal constant @o_cc("^C\0A\00")
  llvm.mlir.global internal constant @l_kill1("kill %1\00")
  llvm.mlir.global internal constant @l_kill2("kill %2\00")
  llvm.mlir.global internal constant @o_empty("\00")

  llvm.mlir.global internal constant @l_hlep("hlep\00")
  llvm.mlir.global internal constant @o_hlep("hlep: command not found (did you mean help?)\0A\00")
  llvm.mlir.global internal constant @l_jobsx("jobs -x\00")
  llvm.mlir.global internal constant @o_jobsx("usage: jobs [-l]\0A\00")
  llvm.mlir.global internal constant @l_kill9("kill %9\00")
  llvm.mlir.global internal constant @o_kill9("kill: ESRCH\0A\00")
  llvm.mlir.global internal constant @l_badamp("echo a & b\00")
  llvm.mlir.global internal constant @o_badamp("sh: bad command line: EINVAL\0A\00")
  llvm.mlir.global internal constant @l_midusage("jobs -x | wc -l\00")
  llvm.mlir.global internal constant @o_midusage("usage: jobs [-l]\0A0\0A\00")

  llvm.mlir.global internal constant @l_one("echo one\00")
  llvm.mlir.global internal constant @l_two("echo two\00")
  llvm.mlir.global internal constant @l_history("history\00")

  llvm.mlir.global internal constant @w_his("his")
  llvm.mlir.global internal constant @w_history("history")
  llvm.mlir.global internal constant @w_fg("fg %")
  llvm.mlir.global internal constant @w_j1("%1")
  llvm.mlir.global internal constant @w_j2("%2")
  llvm.mlir.global internal constant @l_secret("secret")
  llvm.mlir.global internal constant @l_prompt("pw: \00")
  llvm.mlir.global internal constant @o_prompt("pw: \0A")
  llvm.mlir.global internal constant @o_promptcc("pw: ^C\0A")
  llvm.mlir.global internal constant @k_edit("ab\7Fc\1B[Ad\0D")
  llvm.mlir.global internal constant @o_acd("acd")
  llvm.mlir.global internal constant @k_long("abcdefg\0D")

  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_sh_open(i64) -> !llvm.ptr
  func.func private @t_sh_session(!llvm.ptr) -> !llvm.ptr
  func.func private @t_sh_in(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_sh_in_expect(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @t_sh_pending(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @t_sh_close(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @sh_session_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sh_session_free(!llvm.ptr) -> i64
  llvm.func @sh_session_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_interrupt(!llvm.ptr) -> i1
  llvm.func @sh_session_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_editor(!llvm.ptr) -> !llvm.ptr
  llvm.func @le_history(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_complete(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @sh_completion_end(!llvm.ptr)
  llvm.func @sp_new() -> !llvm.ptr
  llvm.func @sh_job_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> !llvm.ptr
  llvm.func @sh_job_fg(!llvm.ptr)
  llvm.func @sh_job_stage_done(!llvm.ptr)
  llvm.func @sh_job_wait_fg(!llvm.ptr) -> i64
  llvm.func @sh_read_secret(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pipe_read(!llvm.ptr, !llvm.ptr, i64) -> i64

  // p[0, n) equals the NUL-free bytes q[0, m).
  func.func private @same(%p: !llvm.ptr, %n: i64, %q: !llvm.ptr, %m: i64) -> i1 {
    %z32 = arith.constant 0 : i32
    %eqlen = arith.cmpi eq, %n, %m : i64
    %r = scf.if %eqlen -> (i1) {
      %c = llvm.call @memcmp(%p, %q, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %c, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Helper task: runs arg[1] in the session of handle arg[0]; arg[2]
  // gets the status, arg[3] (a 64-byte buffer) the text, arg[4] its length.
  func.func private @runner(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %h = llvm.load %arg : !llvm.ptr -> !llvm.ptr
    %lp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %line = llvm.load %lp : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %arg[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %r:2 = func.call @t_sh_in(%h, %line, %buf, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %sp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#0, %sp : i64, !llvm.ptr
    %np = llvm.getelementptr %arg[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#1, %np : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func private @concurrent(%ha: !llvm.ptr, %hb: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c64 = arith.constant 64 : i64
    %c130 = arith.constant 130 : i64
    %ebusy = arith.constant -16 : i64
    %ms100 = arith.constant 100000000 : i64
    %ms400 = arith.constant 400000000 : i64
    %sa = func.call @t_sh_session(%ha) : (!llvm.ptr) -> !llvm.ptr
    %sb = func.call @t_sh_session(%hb) : (!llvm.ptr) -> !llvm.ptr
    // Job numbers are per session: both background jobs are [1].
    %lbg = llvm.mlir.addressof @l_bgsleep : !llvm.ptr
    %obg = llvm.mlir.addressof @o_bg1 : !llvm.ptr
    %a1 = func.call @t_sh_in_expect(%ha, %lbg, %c0, %obg) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %b1 = func.call @t_sh_in_expect(%hb, %lbg, %c0, %obg) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %ok1 = arith.andi %a1, %b1 : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // A runs a slow foreground line in a helper task.
    %buf = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    %arg = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    llvm.store %ha, %arg : !llvm.ptr, !llvm.ptr
    %ap1 = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %lslow = llvm.mlir.addressof @l_slow : !llvm.ptr
    llvm.store %lslow, %ap1 : !llvm.ptr, !llvm.ptr
    %ap3 = llvm.getelementptr %arg[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %buf, %ap3 : !llvm.ptr, !llvm.ptr
    %task = work.spawn @runner(%arg) interactive
    %w = llvm.call @sleep_ns(%ms100) : (i64) -> i1
    // One line at a time per session.
    %lx = llvm.mlir.addressof @l_x : !llvm.ptr
    %busy = llvm.call @sh_session_run(%sa, %lx, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok2 = arith.cmpi eq, %busy, %ebusy : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // B runs a pipeline meanwhile, without waiting for A.
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %lwc = llvm.mlir.addressof @l_wc : !llvm.ptr
    %owc = llvm.mlir.addressof @o_wc : !llvm.ptr
    %ok3a = func.call @t_sh_in_expect(%hb, %lwc, %c0, %owc) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %ok3b = arith.cmpi slt, %dt, %ms400 : i64
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // Ctrl-C reaches only its own session's foreground job.
    %nob = llvm.call @sh_session_interrupt(%sb) : (!llvm.ptr) -> i1
    %t = arith.constant true
    %ok4 = arith.xori %nob, %t : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %yesa = llvm.call @sh_session_interrupt(%sa) : (!llvm.ptr) -> i1
    %e5 = func.call @t_expect(%e4, %yesa, %c5) : (i64, i1, i64) -> i64
    %j = work.join %task
    %sp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %st = llvm.load %sp : !llvm.ptr -> i64
    %np = llvm.getelementptr %arg[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ok6 = arith.cmpi eq, %st, %c130 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    %occ = llvm.mlir.addressof @o_cc : !llvm.ptr
    %ok7 = func.call @same(%buf, %n, %occ, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %lj = llvm.mlir.addressof @l_jobs : !llvm.ptr
    %orun = llvm.mlir.addressof @o_run1 : !llvm.ptr
    %ok8 = func.call @t_sh_in_expect(%hb, %lj, %c0, %orun) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    %ok9 = func.call @t_sh_in_expect(%ha, %lj, %c0, %orun) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e9 = func.call @t_expect(%e8, %ok9, %c9) : (i64, i1, i64) -> i64
    // (The killed job's "Exit 130" notice may land in either capture.)
    %lk = llvm.mlir.addressof @l_kill1 : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ka:2 = func.call @t_sh_in(%ha, %lk, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ok10 = arith.cmpi eq, %ka#0, %c0 : i64
    %e10 = func.call @t_expect(%e9, %ok10, %c10) : (i64, i1, i64) -> i64
    %kb:2 = func.call @t_sh_in(%hb, %lk, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ok11 = arith.cmpi eq, %kb#0, %c0 : i64
    %e11 = func.call @t_expect(%e10, %ok11, %c11) : (i64, i1, i64) -> i64
    return %e11 : i64
  }

  // body(a, b) with two sessions of kind; 99 without them.
  func.func private @two(%kind: i64, %body: !llvm.ptr) -> i64 {
    %c99 = arith.constant 99 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ha = func.call @t_sh_open(%kind) : (i64) -> !llvm.ptr
    %hb = func.call @t_sh_open(%kind) : (i64) -> !llvm.ptr
    %noa = llvm.icmp "eq" %ha, %null : !llvm.ptr
    %nob = llvm.icmp "eq" %hb, %null : !llvm.ptr
    %none = arith.ori %noa, %nob : i1
    %r = scf.if %none -> (i64) {
      scf.yield %c99 : i64
    } else {
      %v = llvm.call %body(%ha, %hb) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    scf.if %noa {
    } else {
      func.call @t_sh_close(%ha) : (!llvm.ptr) -> ()
    }
    scf.if %nob {
    } else {
      func.call @t_sh_close(%hb) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  func.func @test_shell_sessions_concurrent() -> i64 attributes {test.cases = "base"} {
    %ks = layout.constant @SH_SESSION_SCRIPT
    %f = work.fn_addr @concurrent
    %r = func.call @two(%ks, %f) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func private @errors(%ha: !llvm.ptr, %hb: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c127 = arith.constant 127 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %l1 = llvm.mlir.addressof @l_hlep : !llvm.ptr
    %o1 = llvm.mlir.addressof @o_hlep : !llvm.ptr
    %ok1 = func.call @t_sh_in_expect(%ha, %l1, %c127, %o1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %l2 = llvm.mlir.addressof @l_jobsx : !llvm.ptr
    %o2 = llvm.mlir.addressof @o_jobsx : !llvm.ptr
    %ok2 = func.call @t_sh_in_expect(%ha, %l2, %c2, %o2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %l3 = llvm.mlir.addressof @l_kill9 : !llvm.ptr
    %o3 = llvm.mlir.addressof @o_kill9 : !llvm.ptr
    %ok3 = func.call @t_sh_in_expect(%ha, %l3, %c1, %o3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %l4 = llvm.mlir.addressof @l_badamp : !llvm.ptr
    %o4 = llvm.mlir.addressof @o_badamp : !llvm.ptr
    %ok4 = func.call @t_sh_in_expect(%ha, %l4, %c2, %o4) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %l5 = llvm.mlir.addressof @l_midusage : !llvm.ptr
    %o5 = llvm.mlir.addressof @o_midusage : !llvm.ptr
    %ok5 = func.call @t_sh_in_expect(%ha, %l5, %c0, %o5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // Nothing reached the other session.
    %nb = func.call @t_sh_pending(%hb, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok6 = arith.cmpi eq, %nb, %c0 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    return %e6 : i64
  }

  func.func @test_shell_session_errors() -> i64 {
    %ks = layout.constant @SH_SESSION_SCRIPT
    %f = work.fn_addr @errors
    %r = func.call @two(%ks, %f) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Length of the k-th newest line of the session editor's history ring
  // (copied to out), -1 when there is none (or no editor: SCRIPT).
  func.func private @hist(%s: !llvm.ptr, %k: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %le = llvm.call @sh_session_editor(%s) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %le, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %l = llvm.call @le_history(%le, %k, %out, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %l : i64
    }
    return %r : i64
  }

  // The session's history ring holds the line w[0, n) at some k < 32.
  func.func private @recalls(%s: !llvm.ptr, %w: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %f = arith.constant false
    %r = scf.for %k = %c0 to %c32 step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %l = func.call @hist(%s, %k, %buf, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %hit = func.call @same(%buf, %l, %w, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %a2 = arith.ori %a, %hit : i1
      scf.yield %a2 : i1
    }
    return %r : i1
  }

  func.func private @history(%ha: !llvm.ptr, %hb: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c99 = arith.constant 99 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %sa = func.call @t_sh_session(%ha) : (!llvm.ptr) -> !llvm.ptr
    %sb = func.call @t_sh_session(%hb) : (!llvm.ptr) -> !llvm.ptr
    %one = llvm.mlir.addressof @l_one : !llvm.ptr
    %two = llvm.mlir.addressof @l_two : !llvm.ptr
    %ra:2 = func.call @t_sh_in(%ha, %one, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %rb:2 = func.call @t_sh_in(%hb, %two, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    // Each session's newest line is its own; neither recalls the other's.
    %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %la = func.call @hist(%sa, %c0, %buf, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok1a = func.call @same(%buf, %la, %one, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %lb = func.call @hist(%sb, %c0, %buf, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok1b = func.call @same(%buf, %lb, %two, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ok1 = arith.andi %ok1a, %ok1b : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %atwo = func.call @recalls(%sa, %two, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %bone = func.call @recalls(%sb, %one, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %leak = arith.ori %atwo, %bone : i1
    %ok2 = arith.xori %leak, %t : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // A SCRIPT session keeps no history.
    %ks = layout.constant @SH_SESSION_SCRIPT
    %hs = func.call @t_sh_open(%ks) : (i64) -> !llvm.ptr
    %nohs = llvm.icmp "eq" %hs, %null : !llvm.ptr
    cf.cond_br %nohs, ^ret(%c99 : i64), ^script
  ^script:
    %ss = func.call @t_sh_session(%hs) : (!llvm.ptr) -> !llvm.ptr
    %rs:2 = func.call @t_sh_in(%hs, %one, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ls = func.call @hist(%ss, %c0, %buf, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok3 = arith.cmpi eq, %ls, %cm1 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %lh = llvm.mlir.addressof @l_history : !llvm.ptr
    %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
    %ok4 = func.call @t_sh_in_expect(%hs, %lh, %c0, %oe) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    func.call @t_sh_close(%hs) : (!llvm.ptr) -> ()
    cf.br ^ret(%e4 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Window sessions load and append the window history object when the
  // default store is mounted, so this runs only without one (base).
  func.func @test_shell_session_history() -> i64 attributes {test.cases = "base"} {
    %kw = layout.constant @SH_SESSION_WINDOW
    %f = work.fn_addr @history
    %r = func.call @two(%kw, %f) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Reads every candidate of c: (count, count equal to a, count equal to
  // b, count not starting with prefix p[0, pn)).
  func.func private @candidates(%c: !llvm.ptr, %a: !llvm.ptr, %an: i64, %b: !llvm.ptr, %bn: i64, %p: !llvm.ptr, %pn: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %z32 = arith.constant 0 : i32
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pipe = layout.load %c, @sh_completion::@pipe : !llvm.ptr -> !llvm.ptr
    %r:4 = scf.while (%n = %c0, %na = %c0, %nb = %c0, %bad = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %t = llvm.call @pipe_get(%pipe, %buf, %c64, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %got = arith.cmpi sgt, %t, %c0 : i64
      %v:4 = scf.if %got -> (i64, i64, i64, i64) {
        %l = llvm.load %lp : !llvm.ptr -> i64
        %isa = func.call @same(%buf, %l, %a, %an) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %isb = func.call @same(%buf, %l, %b, %bn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %long = arith.cmpi uge, %l, %pn : i64
        %pre = scf.if %long -> (i1) {
          %m = llvm.call @memcmp(%buf, %p, %pn) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %e = arith.cmpi eq, %m, %z32 : i32
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %ia = arith.extui %isa : i1 to i64
        %ib = arith.extui %isb : i1 to i64
        %t1 = arith.constant true
        %notpre = arith.xori %pre, %t1 : i1
        %ibad = arith.extui %notpre : i1 to i64
        %n2 = arith.addi %n, %c1 : i64
        %na2 = arith.addi %na, %ia : i64
        %nb2 = arith.addi %nb, %ib : i64
        %bad2 = arith.addi %bad, %ibad : i64
        scf.yield %n2, %na2, %nb2, %bad2 : i64, i64, i64, i64
      } else {
        scf.yield %n, %na, %nb, %bad : i64, i64, i64, i64
      }
      scf.condition(%got) %v#0, %v#1, %v#2, %v#3 : i64, i64, i64, i64
    } do {
    ^bb0(%x0: i64, %x1: i64, %x2: i64, %x3: i64):
      scf.yield %x0, %x1, %x2, %x3 : i64, i64, i64, i64
    }
    llvm.call @sh_completion_end(%c) : (!llvm.ptr) -> ()
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  func.func private @complete(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %s = func.call @t_sh_session(%h) : (!llvm.ptr) -> !llvm.ptr
    %csz = layout.size @sh_completion
    %c = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kcmd = layout.constant @SH_COMPLETE_COMMAND
    %kjob = layout.constant @SH_COMPLETE_JOB
    // Commands.
    %his = llvm.mlir.addressof @w_his : !llvm.ptr
    %hist = llvm.mlir.addressof @w_history : !llvm.ptr
    %q1 = llvm.call @sh_session_complete(%s, %his, %c3, %c3, %c) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %q1, %c0 : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %ok1, ^cmd, ^ret(%e1 : i64)
  ^cmd:
    %k1 = layout.load %c, @sh_completion::@kind : !llvm.ptr -> i64
    %st1 = layout.load %c, @sh_completion::@start : !llvm.ptr -> i64
    %r1:4 = func.call @candidates(%c, %hist, %c7, %hist, %c7, %his, %c3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64, i64, i64)
    %ok2a = arith.cmpi eq, %k1, %kcmd : i64
    %ok2b = arith.cmpi eq, %st1, %c0 : i64
    %ok2c = arith.cmpi eq, %r1#1, %c1 : i64
    %ok2d = arith.cmpi eq, %r1#3, %c0 : i64
    %ok2ab = arith.andi %ok2a, %ok2b : i1
    %ok2cd = arith.andi %ok2c, %ok2d : i1
    %ok2 = arith.andi %ok2ab, %ok2cd : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // The session's jobs.
    %lbg = llvm.mlir.addressof @l_bgsleep : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %b1:2 = func.call @t_sh_in(%h, %lbg, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %b2:2 = func.call @t_sh_in(%h, %lbg, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %wfg = llvm.mlir.addressof @w_fg : !llvm.ptr
    %q2 = llvm.call @sh_session_complete(%s, %wfg, %c4, %c4, %c) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %q2, %c0 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    cf.cond_br %ok3, ^jobs, ^ret(%e3 : i64)
  ^jobs:
    %k2 = layout.load %c, @sh_completion::@kind : !llvm.ptr -> i64
    %st2 = layout.load %c, @sh_completion::@start : !llvm.ptr -> i64
    %j1 = llvm.mlir.addressof @w_j1 : !llvm.ptr
    %j2 = llvm.mlir.addressof @w_j2 : !llvm.ptr
    %pct = llvm.getelementptr %wfg[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %r2:4 = func.call @candidates(%c, %j1, %c2, %j2, %c2, %pct, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64, i64, i64)
    %ok4a = arith.cmpi eq, %k2, %kjob : i64
    %ok4b = arith.cmpi eq, %st2, %c3 : i64
    %ok4 = arith.andi %ok4a, %ok4b : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %ok5a = arith.cmpi eq, %r2#0, %c2 : i64
    %ok5b = arith.cmpi eq, %r2#1, %c1 : i64
    %ok5c = arith.cmpi eq, %r2#2, %c1 : i64
    %ok5ab = arith.andi %ok5a, %ok5b : i1
    %ok5 = arith.andi %ok5ab, %ok5c : i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %lk1 = llvm.mlir.addressof @l_kill1 : !llvm.ptr
    %lk2 = llvm.mlir.addressof @l_kill2 : !llvm.ptr
    %x1:2 = func.call @t_sh_in(%h, %lk1, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ok6 = arith.cmpi eq, %x1#0, %c0 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    %x2:2 = func.call @t_sh_in(%h, %lk2, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ok7 = arith.cmpi eq, %x2#0, %c0 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    cf.br ^ret(%e7 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @test_shell_session_complete() -> i64 {
    %c99 = arith.constant 99 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ks = layout.constant @SH_SESSION_SCRIPT
    %h = func.call @t_sh_open(%ks) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %h, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c99 : i64
    } else {
      %v = func.call @complete(%h) : (!llvm.ptr) -> i64
      func.call @t_sh_close(%h) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @test_shell_session_input() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c5000 = arith.constant 5000 : i64
    %c4096 = arith.constant 4096 : i64
    %epipe = arith.constant -32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kc = layout.constant @SH_SESSION_CONSOLE
    %kw = layout.constant @SH_SESSION_WINDOW
    %ks = layout.constant @SH_SESSION_SCRIPT
    %cap = layout.constant @SH_INPUT_CAP
    // A console has no pipe, a window must have one, kind 7 is none.
    %p = llvm.call @pipe_create(%c4096) : (i64) -> !llvm.ptr
    %x1 = llvm.call @sh_session_new(%kc, %p) : (i64, !llvm.ptr) -> !llvm.ptr
    %x2 = llvm.call @sh_session_new(%kw, %null) : (i64, !llvm.ptr) -> !llvm.ptr
    %x3 = llvm.call @sh_session_new(%c7, %null) : (i64, !llvm.ptr) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %x1, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %x2, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %x3, %null : !llvm.ptr
    %n12 = arith.andi %n1, %n2 : i1
    %ok1 = arith.andi %n12, %n3 : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // The window session takes the pipe; its queue is bounded.
    %w = llvm.call @sh_session_new(%kw, %p) : (i64, !llvm.ptr) -> !llvm.ptr
    %now = llvm.icmp "eq" %w, %null : !llvm.ptr
    cf.cond_br %now, ^nowin, ^win
  ^nowin:
    llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %f = arith.constant false
    %e2f = func.call @t_expect(%e1, %f, %c2) : (i64, i1, i64) -> i64
    cf.br ^ret(%e2f : i64)
  ^win:
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %keys = llvm.call @alloc_zeroed(%c5000) : (i64) -> !llvm.ptr
    %k1 = llvm.call @sh_session_input(%w, %keys, %c5000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %k2 = llvm.call @sh_session_input(%w, %keys, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok2a = arith.cmpi eq, %k1, %cap : i64
    %ok2b = arith.cmpi eq, %k2, %c0 : i64
    %ok2 = arith.andi %ok2a, %ok2b : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %fw = llvm.call @sh_session_free(%w) : (!llvm.ptr) -> i64
    %s = llvm.call @sh_session_new(%ks, %null) : (i64, !llvm.ptr) -> !llvm.ptr
    %k3 = llvm.call @sh_session_input(%s, %keys, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok3 = arith.cmpi eq, %k3, %epipe : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %fs = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    %ok4a = arith.cmpi eq, %fw, %c0 : i64
    %ok4b = arith.cmpi eq, %fs, %c0 : i64
    %ok4 = arith.andi %ok4a, %ok4b : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    cf.br ^ret(%e4 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Helper task: sh_read_secret(arg[0] ctx, arg[1] prompt, arg[2] buf,
  // arg[3] cap) into arg[4].
  func.func private @secret_reader(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ctx = llvm.load %arg : !llvm.ptr -> !llvm.ptr
    %pp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %prompt = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %arg[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %r = llvm.call @sh_read_secret(%ctx, %prompt, %buf, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %rp = llvm.getelementptr %arg[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r, %rp : i64, !llvm.ptr
    return %c0 : i64
  }

  // The session text not yet read from p (s's @written counts it):
  // equals q[0, m).
  func.func private @text_is(%s: !llvm.ptr, %p: !llvm.ptr, %taken: !llvm.ptr, %q: !llvm.ptr, %m: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %w = layout.load %s, @sh_session::@written atomic acquire : !llvm.ptr -> i64
    %t0 = llvm.load %taken : !llvm.ptr -> i64
    %n = arith.subi %w, %t0 : i64
    llvm.store %w, %taken : i64, !llvm.ptr
    %fits = arith.cmpi ule, %n, %c64 : i64
    %r = scf.if %fits -> (i1) {
      %got = scf.while (%g = %c0) : (i64) -> i64 {
        %more = arith.cmpi ult, %g, %n : i64
        scf.condition(%more) %g : i64
      } do {
      ^bb0(%g2: i64):
        %dst = llvm.getelementptr %buf[%g2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %n, %g2 : i64
        %k = llvm.call @pipe_read(%p, %dst, %left) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi sgt, %k, %c0 : i64
        %step = arith.select %ok, %k, %left : i64
        %g3 = arith.addi %g2, %step : i64
        scf.yield %g3 : i64
      }
      %e = func.call @same(%buf, %n, %q, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_shell_read_secret() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c99 = arith.constant 99 : i64
    %c130 = arith.constant 130 : i64
    %c4096 = arith.constant 4096 : i64
    %emsgsize = arith.constant -90 : i64
    %ecanceled = arith.constant -125 : i64
    %ms50 = arith.constant 50000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %kw = layout.constant @SH_SESSION_WINDOW
    %p = llvm.call @pipe_create(%c4096) : (i64) -> !llvm.ptr
    %s = llvm.call @sh_session_new(%kw, %p) : (i64, !llvm.ptr) -> !llvm.ptr
    %nos = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %nos, ^nosession, ^job
  ^nosession:
    llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    cf.br ^ret(%c99 : i64)
  ^job:
    // A foreground job of one stage whose context reads the secrets.
    %pl = llvm.call @sp_new() : () -> !llvm.ptr
    %jl = llvm.mlir.addressof @l_secret : !llvm.ptr
    %job = llvm.call @sh_job_new(%s, %pl, %jl, %c6, %f) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> !llvm.ptr
    %csz = layout.size @shell_ctx
    %ctx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    layout.store %s, %ctx, @shell_ctx::@session : !llvm.ptr, !llvm.ptr
    layout.store %job, %ctx, @shell_ctx::@job : !llvm.ptr, !llvm.ptr
    layout.store %c1, %ctx, @shell_ctx::@bol : i64, !llvm.ptr
    layout.store %c1, %job, @sh_job::@nstages : i64, !llvm.ptr
    layout.store %ctx, %job, @sh_job::@ctxs[%c0] : !llvm.ptr, !llvm.ptr
    layout.store %c1, %job, @sh_job::@remaining atomic release : i64, !llvm.ptr
    llvm.call @sh_job_fg(%job) : (!llvm.ptr) -> ()
    %taken = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %taken : i64, !llvm.ptr
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %prompt = llvm.mlir.addressof @l_prompt : !llvm.ptr
    %echo = llvm.mlir.addressof @o_prompt : !llvm.ptr
    // Typeahead: edited, escape sequence dropped, nothing echoed.
    %k1 = llvm.mlir.addressof @k_edit : !llvm.ptr
    %q1 = llvm.call @sh_session_input(%s, %k1, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r1 = llvm.call @sh_read_secret(%ctx, %prompt, %buf, %c16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %want = llvm.mlir.addressof @o_acd : !llvm.ptr
    %ok1a = func.call @same(%buf, %r1, %want, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ok1b = func.call @text_is(%s, %p, %taken, %echo, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %ok1q = arith.cmpi eq, %q1, %c9 : i64
    %ok1ab = arith.andi %ok1a, %ok1b : i1
    %ok1 = arith.andi %ok1ab, %ok1q : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Overflow: the line is read to its end.
    %k2 = llvm.mlir.addressof @k_long : !llvm.ptr
    %q2 = llvm.call @sh_session_input(%s, %k2, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r2 = llvm.call @sh_read_secret(%ctx, %prompt, %buf, %c4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ok2a = arith.cmpi eq, %r2, %emsgsize : i64
    %ok2b = func.call @text_is(%s, %p, %taken, %echo, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %ok2 = arith.andi %ok2a, %ok2b : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Ctrl-C while the read waits for keys.
    %arg = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    llvm.store %ctx, %arg : !llvm.ptr, !llvm.ptr
    %ap1 = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %prompt, %ap1 : !llvm.ptr, !llvm.ptr
    %ap2 = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %buf, %ap2 : !llvm.ptr, !llvm.ptr
    %ap3 = llvm.getelementptr %arg[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c16, %ap3 : i64, !llvm.ptr
    %task = work.spawn @secret_reader(%arg) interactive
    %w = llvm.call @sleep_ns(%ms50) : (i64) -> i1
    %took = llvm.call @sh_session_interrupt(%s) : (!llvm.ptr) -> i1
    %j = work.join %task
    %ap4 = llvm.getelementptr %arg[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %r3 = llvm.load %ap4 : !llvm.ptr -> i64
    %ok3a = arith.cmpi eq, %r3, %ecanceled : i64
    %ok3 = arith.andi %ok3a, %took : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // The stage ends: the job is done, cancelled (130), "^C" echoed.
    llvm.call @sh_job_stage_done(%job) : (!llvm.ptr) -> ()
    %st = llvm.call @sh_job_wait_fg(%job) : (!llvm.ptr) -> i64
    %ok4a = arith.cmpi eq, %st, %c130 : i64
    %pc = llvm.mlir.addressof @o_promptcc : !llvm.ptr
    %ok4b = func.call @text_is(%s, %p, %taken, %pc, %c7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %ok4 = arith.andi %ok4a, %ok4b : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %fr = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
    cf.br ^ret(%e4 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
