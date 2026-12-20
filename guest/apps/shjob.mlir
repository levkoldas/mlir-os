// Shell jobs (spec §17.2): every command line a session runs is a job of
// stage tasks (apps/shell.mlir spawns them), so the task that runs the
// session's lines stays responsive while one runs.  A job is foreground
// (sh_session_run waits for it) or background (`&`: the line returns at
// once).  Every session (@sh_session, guest/layout/shell.mlir) has its own
// job table, numbers and foreground job, so two sessions' jobs never meet:
// `jobs`, `fg`, `bg`, `kill %n` and job completion see only their own
// session's jobs, as each interactive shell process keeps its own job
// table (zsh, "Jobs & Signals": https://zsh.sourceforge.io/Doc/Release/
// Jobs-_0026-Signals.html).
//
// Job control.  sh_session_stop (Ctrl-Z) stops the foreground job and its
// session's line returns; `fg [%n]` continues a job in the foreground,
// `bg [%n]` in the background, `jobs` lists them, `kill %n` cancels one,
// sh_session_interrupt (Ctrl-C) cancels the foreground job.  Neither entry
// point blocks or writes: the "^C" / "^Z" echo is session text the
// foreground wait writes when it ends (so a window may call them from its
// UI task).  A job that ends while it is not in the foreground is
// announced in its session's text:
//   [n] Done  <line>       [n] Exit <status>  <line>
// In a session with a pipe sink at once, by its last stage, as zsh does
// with its default NOTIFY option (https://zsh.sourceforge.io/Doc/Release/
// Options.html): a window lays the line out natively, nothing can split
// it.  On the console before the next prompt (sh_jobs_reap), as POSIX sh
// does without `set -b`, since a line printed while the user types would
// split the echoed line.  A job continued in the foreground just as it
// ends may be announced and waited for both.
//
// Stopping is cooperative, as there are no signals: a stopped job's stages
// block in sh_job_gate, which every stage passes when it emits or takes a
// record, while it sleeps (sh_sleep) and while it reads keys
// (sh_read_secret); a stage busy elsewhere (a device operation, a
// computation) stops at its next record.  The gate is a wait object reset
// before the state becomes STOPPED and signalled on continue, so a stage
// that sees STOPPED and then waits cannot miss the continue.
//
// Cancellation (Ctrl-C, `kill %n`) sets `cancelled`, cancels every pipe of
// the job (sync/pipe.mlir pipe_cancel: blocked readers and writers wake
// with -ECANCELED), wakes sleeping, reading and stopped stages, and stages
// not yet started do not run their command (status 130).  Nothing is torn
// down under a running stage: a stage inside a device operation finishes
// it, releases its buffers, and then fails its next record with
// -ECANCELED; the job's tasks are joined and its memory freed only after
// every stage returned.  A cancelled job's status is 130 (128 + SIGINT, as
// POSIX shells report it); a stopped foreground job returns 148 (128 +
// SIGTSTP).
//
// Table: SH_JOBS_MAX slots per session under the session's spinlock
// (never held across a block or an output); the job number is the slot +
// 1 (the smallest free one).  The current job (fg/bg default) is the
// newest unfinished one.  The foreground job is set under the lock before
// its stages start (so its first read of keys already sees it in front)
// and cleared by the foreground wait.  Only the task running the session's
// lines reaps (sh_jobs_reap before each line, the foreground wait,
// sh_jobs_end), so a job found under the lock stays valid for it.
//
// API (layouts @sh_job, @sh_job_info, @sh_session):
//   sh_job_new(s, pl, line, len, bg) -> job | null (table full or no memory)
//   sh_job_stage_done(job)            a stage task's last act (announces, with
//                                     a pipe sink, a job ending outside the
//                                     foreground)
//   sh_job_fg(job)                    make it the foreground job; a key
//                                     typed while the line started applies
//   sh_job_wait_fg(job) -> status     foreground wait; reaps a done job
//   sh_job_started(job)               "[n] <line> &" after a `&` line
//   sh_job_reap(job)                  unlist, join and free (runner)
//   sh_job_stop(job), sh_job_cont(job, bg), sh_job_cancel(job)
//   sh_job_gate(ctx) -> 0 | -ECANCELED      blocks while the job is stopped
//   sh_sleep(ctx, ns) -> 0 | -ECANCELED     interruptible sleep for commands
//   sh_session_interrupt(s) -> i1, sh_session_stop(s) -> i1
//       Ctrl-C / Ctrl-Z for the session's foreground job (or, while a
//       line starts, for the job it is starting); false when there is
//       none (the caller then treats the key as editing input)
//   sh_session_end(s) -> i1           no line of s starts any more (a
//                                     line starting now is refused) and
//                                     Ctrl-C for the one starting or in
//                                     the foreground (true: there was one);
//                                     the owner's close before
//                                     sh_session_free
//   sh_line_begin(s) -> i1, sh_line_end(s)  around starting and running a
//                                     line; begin is false after
//                                     sh_session_end (the line must not run);
//                                     end drops a window session's unread
//                                     keys
//   sh_jobs_reap(s)                   announce (console) and free the
//                                     finished background jobs
//   sh_jobs_end(s)                    cancel, wait for and free every job
//   sh_session_jobs(s, out, max) -> n @sh_job_info records, by number
//   commands sh_cmd_jobs (`jobs [-l]`), sh_cmd_fg, sh_cmd_bg, sh_cmd_kill
// Costs: table operations O(SH_JOBS_MAX); stop/cancel O(stages).
module {
  llvm.mlir.global internal constant @m_running("Running\00")
  llvm.mlir.global internal constant @m_stopped("Stopped\00")
  llvm.mlir.global internal constant @m_done("Done\00")
  llvm.mlir.global internal constant @m_exit("Exit \00")
  llvm.mlir.global internal constant @m_amp(" &\00")
  llvm.mlir.global internal constant @m_cc("^C\0A")
  llvm.mlir.global internal constant @m_cz("^Z\0A")
  llvm.mlir.global internal constant @s_fg("fg\00")
  llvm.mlir.global internal constant @s_bg("bg\00")
  llvm.mlir.global internal constant @s_kill("kill\00")
  llvm.mlir.global internal constant @s_l("-l\00")
  llvm.mlir.global internal constant @s_pct("%\00")
  llvm.mlir.global internal constant @s_pctpct("%%\00")
  llvm.mlir.global internal constant @s_pctplus("%+\00")
  llvm.mlir.global internal constant @m_tasks("    tasks \00")
  llvm.mlir.global internal constant @m_stages(" stages \00")
  llvm.mlir.global external constant @sh_usage_jobs() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_fg() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_bg() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_kill() : !llvm.array<0 x i8>

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sp_free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @sched_yield()
  llvm.func @pipe_cancel(!llvm.ptr)
  llvm.func @pipe_release(!llvm.ptr)
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_ctx_free(!llvm.ptr)
  llvm.func @sh_session_say(!llvm.ptr, !llvm.ptr, i64) -> i64

  //===-- table -----------------------------------------------------------------===//

  func.func private @lock(%s: !llvm.ptr) {
    %l = layout.addr %s, @sh_session::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @unlock(%s: !llvm.ptr) {
    %l = layout.addr %s, @sh_session::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @slot(%s: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = layout.addr %s, @sh_session::@jobs[%k] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @state(%job: !llvm.ptr) -> i64 {
    %st = layout.load %job, @sh_job::@state atomic acquire : !llvm.ptr -> i64
    return %st : i64
  }

  func.func @sh_job_new(%s: !llvm.ptr, %pl: !llvm.ptr, %line: !llvm.ptr, %len: i64, %bg: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @SH_JOBS_MAX
    %size = layout.size @sh_job
    %job = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %nomem = llvm.icmp "eq" %job, %null : !llvm.ptr
    cf.cond_br %nomem, ^ret(%null : !llvm.ptr), ^fill
  ^fill:
    layout.store %pl, %job, @sh_job::@pl : !llvm.ptr, !llvm.ptr
    layout.store %s, %job, @sh_job::@session : !llvm.ptr, !llvm.ptr
    %bgv = arith.extui %bg : i1 to i64
    layout.store %bgv, %job, @sh_job::@bg : i64, !llvm.ptr
    // The line without a trailing `&` (and the blanks around it).
    %bare = scf.while (%l = %len) : (i64) -> i64 {
      %some = arith.cmpi ugt, %l, %c0 : i64
      %trim = scf.if %some -> (i1) {
        %lm1 = arith.subi %l, %c1 : i64
        %bp = llvm.getelementptr %line[%lm1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %sp = arith.constant 32 : i8
        %tab = arith.constant 9 : i8
        %amp = arith.constant 38 : i8
        %isb = arith.cmpi eq, %b, %sp : i8
        %ist = arith.cmpi eq, %b, %tab : i8
        %isa = arith.cmpi eq, %b, %amp : i8
        %bl = arith.ori %isb, %ist : i1
        %ba = arith.andi %isa, %bg : i1
        %x = arith.ori %bl, %ba : i1
        scf.yield %x : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%trim) %l : i64
    } do {
    ^bb0(%l2: i64):
      %l3 = arith.subi %l2, %c1 : i64
      scf.yield %l3 : i64
    }
    %tl = arith.minui %bare, %c64 : i64
    %tp = layout.addr %job, @sh_job::@text : !llvm.ptr
    %x = llvm.call @memcpy(%tp, %line, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %tl, %job, @sh_job::@text_len : i64, !llvm.ptr
    %ev = layout.addr %job, @sh_job::@event : !llvm.ptr
    llvm.call @wait_init(%ev) : (!llvm.ptr) -> ()
    %gt = layout.addr %job, @sh_job::@gate : !llvm.ptr
    llvm.call @wait_init(%gt) : (!llvm.ptr) -> ()
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %free = scf.for %k = %c0 to %max step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %j = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %empty = llvm.icmp "eq" %j, %null : !llvm.ptr
      %none = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %empty, %none : i1
      %f2 = arith.select %take, %k, %f : i64
      scf.yield %f2 : i64
    }
    %full = arith.cmpi slt, %free, %c0 : i64
    cf.cond_br %full, ^full, ^place
  ^full:
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%job) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^place:
    %num = arith.addi %free, %c1 : i64
    layout.store %num, %job, @sh_job::@num : i64, !llvm.ptr
    %s0 = layout.load %s, @sh_session::@seq : !llvm.ptr -> i64
    %s1 = arith.addi %s0, %c1 : i64
    layout.store %s1, %s, @sh_session::@seq : i64, !llvm.ptr
    layout.store %s1, %job, @sh_job::@seq : i64, !llvm.ptr
    %sp2 = func.call @slot(%s, %free) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %job, %sp2 : !llvm.ptr, !llvm.ptr
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%job : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // 130 for a cancelled job, else the last stage's status.
  func.func private @job_status(%job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c130 = arith.constant 130 : i64
    %cx = layout.load %job, @sh_job::@cancelled atomic acquire : !llvm.ptr -> i64
    %n = layout.load %job, @sh_job::@nstages : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %ctx = layout.load %job, @sh_job::@ctxs[%last] : !llvm.ptr -> !llvm.ptr
    %st = layout.load %ctx, @shell_ctx::@status : !llvm.ptr -> i64
    %cancelled = arith.cmpi ne, %cx, %c0 : i64
    %r = arith.select %cancelled, %c130, %st : i64
    return %r : i64
  }

  func.func @sh_job_stage_done(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %done = layout.constant @SH_JOB_DONE
    %rp = layout.addr %job, @sh_job::@remaining : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      // Outside the foreground, a job of a session with a pipe sink
      // announces its end itself, before it is DONE (a DONE job may be
      // reaped and freed at once); the console's wait for its next prompt
      // (sh_jobs_reap).
      %s = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %fg = layout.load %s, @sh_session::@fg : !llvm.ptr -> !llvm.ptr
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      %null = llvm.mlir.zero : !llvm.ptr
      %out = layout.load %s, @sh_session::@out : !llvm.ptr -> !llvm.ptr
      %topipe = llvm.icmp "ne" %out, %null : !llvm.ptr
      %back = llvm.icmp "ne" %fg, %job : !llvm.ptr
      %now = arith.andi %back, %topipe : i1
      scf.if %now {
        func.call @announce(%job) : (!llvm.ptr) -> ()
        layout.store %c1, %job, @sh_job::@noticed : i64, !llvm.ptr
      }
      layout.store %done, %job, @sh_job::@state atomic release : i64, !llvm.ptr
      %ev = layout.addr %job, @sh_job::@event : !llvm.ptr
      work.wake %ev, %c1
    }
    return
  }

  // Unlinks the job from its session's table.  Lock held.
  func.func private @unlist_locked(%job: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
    %num = layout.load %job, @sh_job::@num : !llvm.ptr -> i64
    %k = arith.subi %num, %c1 : i64
    %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %null, %sp : !llvm.ptr, !llvm.ptr
    return
  }

  // Joins an unlisted job's tasks and frees it (also a job whose
  // construction failed part way).
  func.func private @job_free(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nt = layout.load %job, @sh_job::@ntasks : !llvm.ptr -> i64
    scf.for %i = %c0 to %nt step %c1 : i64 {
      %t = layout.load %job, @sh_job::@tasks[%i] : !llvm.ptr -> !llvm.ptr
      %spawned = llvm.icmp "ne" %t, %null : !llvm.ptr
      scf.if %spawned {
        %r = work.join %t
      }
    }
    %ns = layout.load %job, @sh_job::@nstages : !llvm.ptr -> i64
    scf.for %st = %c0 to %ns step %c1 : i64 {
      %ctx = layout.load %job, @sh_job::@ctxs[%st] : !llvm.ptr -> !llvm.ptr
      llvm.call @sh_ctx_free(%ctx) : (!llvm.ptr) -> ()
      %p = layout.load %job, @sh_job::@pipes[%st] : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %p, %null : !llvm.ptr
      scf.if %has {
        llvm.call @pipe_release(%p) : (!llvm.ptr) -> ()
      }
    }
    %pl = layout.load %job, @sh_job::@pl : !llvm.ptr -> !llvm.ptr
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    llvm.call @free(%job) : (!llvm.ptr) -> ()
    return
  }

  func.func @sh_job_reap(%job: !llvm.ptr) {
    %s = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
    func.call @lock(%s) : (!llvm.ptr) -> ()
    func.call @unlist_locked(%job) : (!llvm.ptr) -> ()
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    func.call @job_free(%job) : (!llvm.ptr) -> ()
    return
  }

  //===-- messages ----------------------------------------------------------------===//

  func.func private @mb_mem(%b: !llvm.ptr, %at: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %d = llvm.getelementptr %b[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %at, %n : i64
    return %r : i64
  }
  func.func private @mb_str(%b: !llvm.ptr, %at: i64, %str: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%str) : (!llvm.ptr) -> i64
    %r = func.call @mb_mem(%b, %at, %str, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @mb_byte(%b: !llvm.ptr, %at: i64, %c: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %d = llvm.getelementptr %b[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c, %d : i8, !llvm.ptr
    %r = arith.addi %at, %c1 : i64
    return %r : i64
  }
  func.func private @mb_num(%b: !llvm.ptr, %at: i64, %v: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %d = llvm.getelementptr %b[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = llvm.call @fmt_u64(%d, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = arith.addi %at, %n : i64
    return %r : i64
  }

  // "[n] <what>  <line>[ &]\n" into b (at least 192 bytes); `what` null
  // leaves it out.  Returns the length.
  func.func private @job_line(%b: !llvm.ptr, %num: i64, %what: !llvm.ptr, %status: i64, %text: !llvm.ptr, %tl: i64, %amp: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %lb = arith.constant 91 : i8
    %rb = arith.constant 93 : i8
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %a0 = func.call @mb_byte(%b, %c0, %lb) : (!llvm.ptr, i64, i8) -> i64
    %a1 = func.call @mb_num(%b, %a0, %num) : (!llvm.ptr, i64, i64) -> i64
    %a2 = func.call @mb_byte(%b, %a1, %rb) : (!llvm.ptr, i64, i8) -> i64
    %a3 = func.call @mb_byte(%b, %a2, %sp) : (!llvm.ptr, i64, i8) -> i64
    %has = llvm.icmp "ne" %what, %null : !llvm.ptr
    %a5 = scf.if %has -> (i64) {
      %a4 = func.call @mb_str(%b, %a3, %what) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ex = llvm.mlir.addressof @m_exit : !llvm.ptr
      %isexit = llvm.icmp "eq" %what, %ex : !llvm.ptr
      %a4b = scf.if %isexit -> (i64) {
        %y = func.call @mb_num(%b, %a4, %status) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %a4 : i64
      }
      %a4c = func.call @mb_byte(%b, %a4b, %sp) : (!llvm.ptr, i64, i8) -> i64
      %a4d = func.call @mb_byte(%b, %a4c, %sp) : (!llvm.ptr, i64, i8) -> i64
      scf.yield %a4d : i64
    } else {
      scf.yield %a3 : i64
    }
    %a6 = func.call @mb_mem(%b, %a5, %text, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a7 = scf.if %amp -> (i64) {
      %m = llvm.mlir.addressof @m_amp : !llvm.ptr
      %y = func.call @mb_str(%b, %a6, %m) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %y : i64
    } else {
      scf.yield %a6 : i64
    }
    %a8 = func.call @mb_byte(%b, %a7, %nl) : (!llvm.ptr, i64, i8) -> i64
    return %a8 : i64
  }

  // "[n] <what>  <line>[ &]" in the job's session text (log: a log record
  // on the console).
  func.func private @say_job(%job: !llvm.ptr, %what: !llvm.ptr, %status: i64, %amp: i1) {
    %c192 = arith.constant 192 : i64
    %b = llvm.alloca %c192 x i8 : (i64) -> !llvm.ptr
    %num = layout.load %job, @sh_job::@num : !llvm.ptr -> i64
    %tl = layout.load %job, @sh_job::@text_len : !llvm.ptr -> i64
    %tp = layout.addr %job, @sh_job::@text : !llvm.ptr
    %n = func.call @job_line(%b, %num, %what, %status, %tp, %tl, %amp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    %s = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
    %w = llvm.call @sh_session_say(%s, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // "[n] Done  <line>" or "[n] Exit <status>  <line>" for a job whose
  // stages all returned.
  func.func private @announce(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %st = func.call @job_status(%job) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %st, %c0 : i64
    %md = llvm.mlir.addressof @m_done : !llvm.ptr
    %me = llvm.mlir.addressof @m_exit : !llvm.ptr
    %m = arith.select %ok, %md, %me : !llvm.ptr
    func.call @say_job(%job, %m, %st, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return
  }

  //===-- control ------------------------------------------------------------------===//

  // Wakes every stage's sleep (its context's kick object) and a stage
  // waiting for the session's keys.
  func.func private @kick_all(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ns = layout.load %job, @sh_job::@nstages : !llvm.ptr -> i64
    scf.for %st = %c0 to %ns step %c1 : i64 {
      %ctx = layout.load %job, @sh_job::@ctxs[%st] : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %ctx, %null : !llvm.ptr
      scf.if %has {
        %k = layout.addr %ctx, @shell_ctx::@kick : !llvm.ptr
        work.wake %k, %c1
      }
    }
    %s = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
    %iw = layout.addr %s, @sh_session::@in_wait : !llvm.ptr
    work.wake %iw, %c1
    return
  }

  func.func @sh_job_stop(%job: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %run = layout.constant @SH_JOB_RUNNING
    %stopped = layout.constant @SH_JOB_STOPPED
    %gt = layout.addr %job, @sh_job::@gate : !llvm.ptr
    llvm.call @wait_reset(%gt) : (!llvm.ptr) -> ()
    %sp = layout.addr %job, @sh_job::@state : !llvm.ptr
    %x = llvm.cmpxchg %sp, %run, %stopped acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    scf.if %won {
      func.call @kick_all(%job) : (!llvm.ptr) -> ()
      %ev = layout.addr %job, @sh_job::@event : !llvm.ptr
      work.wake %ev, %c1
    }
    return
  }

  func.func @sh_job_cont(%job: !llvm.ptr, %bg: i1) {
    %c1 = arith.constant 1 : i64
    %run = layout.constant @SH_JOB_RUNNING
    %stopped = layout.constant @SH_JOB_STOPPED
    %bgv = arith.extui %bg : i1 to i64
    layout.store %bgv, %job, @sh_job::@bg atomic release : i64, !llvm.ptr
    %sp = layout.addr %job, @sh_job::@state : !llvm.ptr
    %x = llvm.cmpxchg %sp, %stopped, %run acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %gt = layout.addr %job, @sh_job::@gate : !llvm.ptr
    work.wake %gt, %c1
    return
  }

  func.func @sh_job_cancel(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %c1, %job, @sh_job::@cancelled atomic release : i64, !llvm.ptr
    %ns = layout.load %job, @sh_job::@nstages : !llvm.ptr -> i64
    scf.for %st = %c0 to %ns step %c1 : i64 {
      %p = layout.load %job, @sh_job::@pipes[%st] : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %p, %null : !llvm.ptr
      scf.if %has {
        llvm.call @pipe_cancel(%p) : (!llvm.ptr) -> ()
      }
    }
    func.call @kick_all(%job) : (!llvm.ptr) -> ()
    %gt = layout.addr %job, @sh_job::@gate : !llvm.ptr
    work.wake %gt, %c1
    return
  }

  func.func @sh_job_gate(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ecanceled = arith.constant -125 : i64
    %stopped = layout.constant @SH_JOB_STOPPED
    %null = llvm.mlir.zero : !llvm.ptr
    %job = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %job, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%c0 : i64), ^check
  ^check:
    %cx = layout.load %job, @sh_job::@cancelled atomic acquire : !llvm.ptr -> i64
    %cancelled = arith.cmpi ne, %cx, %c0 : i64
    cf.cond_br %cancelled, ^ret(%ecanceled : i64), ^state
  ^state:
    %st = func.call @state(%job) : (!llvm.ptr) -> i64
    %isstopped = arith.cmpi eq, %st, %stopped : i64
    cf.cond_br %isstopped, ^block, ^ret(%c0 : i64)
  ^block:
    %gt = layout.addr %job, @sh_job::@gate : !llvm.ptr
    %w = work.wait %gt
    cf.br ^check
  ^ret(%r: i64):
    return %r : i64
  }

  func.func private @kick_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // Sleeps ns nanoseconds of running time: time spent stopped counts, a
  // stop blocks in the gate, a cancel ends the sleep with -ECANCELED.
  func.func @sh_sleep(%ctx: !llvm.ptr, %ns: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %stopped = layout.constant @SH_JOB_STOPPED
    %tsz = layout.size @timer
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kick = layout.addr %ctx, @shell_ctx::@kick : !llvm.ptr
    %job = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    %hasjob = llvm.icmp "ne" %job, %null : !llvm.ptr
    %now0 = llvm.call @monotonic_ns() : () -> i64
    // Saturated: now + ns past 2^63 - 1 waits "forever" rather than
    // wrapping to a deadline already passed.
    %imax = arith.constant 9223372036854775807 : i64
    %room = arith.subi %imax, %now0 : i64
    %far = arith.cmpi ugt, %ns, %room : i64
    %sum = arith.addi %now0, %ns : i64
    %deadline = arith.select %far, %imax, %sum : i64
    cf.br ^loop
  ^loop:
    %g = func.call @sh_job_gate(%ctx) : (!llvm.ptr) -> i64
    %gbad = arith.cmpi ne, %g, %c0 : i64
    cf.cond_br %gbad, ^ret(%g : i64), ^time
  ^time:
    %now = llvm.call @monotonic_ns() : () -> i64
    %over = arith.cmpi sge, %now, %deadline : i64
    cf.cond_br %over, ^ret(%c0 : i64), ^arm
  ^arm:
    llvm.call @wait_reset(%kick) : (!llvm.ptr) -> ()
    // A stop or cancel between the gate and the reset already kicked.
    cf.cond_br %hasjob, ^recheck, ^sleep
  ^recheck:
    %cx = layout.load %job, @sh_job::@cancelled atomic acquire : !llvm.ptr -> i64
    %st = func.call @state(%job) : (!llvm.ptr) -> i64
    %cancelled = arith.cmpi ne, %cx, %c0 : i64
    %isstopped = arith.cmpi eq, %st, %stopped : i64
    %again = arith.ori %cancelled, %isstopped : i1
    cf.cond_br %again, ^loop, ^sleep
  ^sleep:
    %fp = work.fn_addr @kick_fire
    llvm.call @timer_init(%t, %fp, %kick) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %armed = llvm.call @timer_add(%t, %deadline) : (!llvm.ptr, i64) -> i1
    cf.cond_br %armed, ^wait, ^poll
  ^wait:
    %w = work.wait %kick
    %x = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    cf.br ^loop
  ^poll:
    llvm.call @sched_yield() : () -> ()
    cf.br ^loop
  ^ret(%r: i64):
    return %r : i64
  }

  // Applies a key: Ctrl-C (3) cancels, Ctrl-Z (26) stops.
  func.func private @apply_key(%job: !llvm.ptr, %c: i64) {
    %k3 = arith.constant 3 : i64
    %k26 = arith.constant 26 : i64
    %isc = arith.cmpi eq, %c, %k3 : i64
    %isz = arith.cmpi eq, %c, %k26 : i64
    scf.if %isc {
      func.call @sh_job_cancel(%job) : (!llvm.ptr) -> ()
    }
    scf.if %isz {
      func.call @sh_job_stop(%job) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @sh_job_fg(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %s = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
    func.call @lock(%s) : (!llvm.ptr) -> ()
    layout.store %job, %s, @sh_session::@fg : !llvm.ptr, !llvm.ptr
    %pk = layout.load %s, @sh_session::@pending : !llvm.ptr -> i64
    layout.store %c0, %s, @sh_session::@pending : i64, !llvm.ptr
    func.call @apply_key(%job, %pk) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return
  }

  func.func @sh_job_wait_fg(%job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c148 = arith.constant 148 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %done = layout.constant @SH_JOB_DONE
    %stopped = layout.constant @SH_JOB_STOPPED
    %s = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
    %ev = layout.addr %job, @sh_job::@event : !llvm.ptr
    cf.br ^loop
  ^loop:
    llvm.call @wait_reset(%ev) : (!llvm.ptr) -> ()
    %st = func.call @state(%job) : (!llvm.ptr) -> i64
    %isdone = arith.cmpi eq, %st, %done : i64
    %isstopped = arith.cmpi eq, %st, %stopped : i64
    %out = arith.ori %isdone, %isstopped : i1
    cf.cond_br %out, ^leave, ^block
  ^block:
    %w = work.wait %ev
    cf.br ^loop
  ^leave:
    func.call @lock(%s) : (!llvm.ptr) -> ()
    layout.store %null, %s, @sh_session::@fg : !llvm.ptr, !llvm.ptr
    %echo = layout.load %s, @sh_session::@echo : !llvm.ptr -> i64
    layout.store %c0, %s, @sh_session::@echo : i64, !llvm.ptr
    scf.if %isdone {
      func.call @unlist_locked(%job) : (!llvm.ptr) -> ()
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    %said = arith.cmpi ne, %echo, %c0 : i64
    scf.if %said {
      %mc = llvm.mlir.addressof @m_cc : !llvm.ptr
      %mz = llvm.mlir.addressof @m_cz : !llvm.ptr
      %isc = arith.cmpi eq, %echo, %c3 : i64
      %m = arith.select %isc, %mc, %mz : !llvm.ptr
      %ws = llvm.call @sh_session_say(%s, %m, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    cf.cond_br %isdone, ^finish, ^suspended
  ^finish:
    %status = func.call @job_status(%job) : (!llvm.ptr) -> i64
    func.call @job_free(%job) : (!llvm.ptr) -> ()
    cf.br ^ret(%status : i64)
  ^suspended:
    %m = llvm.mlir.addressof @m_stopped : !llvm.ptr
    %f = arith.constant false
    func.call @say_job(%job, %m, %c148, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    cf.br ^ret(%c148 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // "[n] <line> &" for a job just started in the background.
  func.func @sh_job_started(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %f = arith.constant false
    func.call @say_job(%job, %null, %c0, %t) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return
  }

  // Ctrl-C (3) / Ctrl-Z (26) for the session: the foreground job, or the
  // job of a line being started (kept in @pending); true when taken.
  func.func private @key(%s: !llvm.ptr, %c: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %job = layout.load %s, @sh_session::@fg : !llvm.ptr -> !llvm.ptr
    %hasjob = llvm.icmp "ne" %job, %null : !llvm.ptr
    scf.if %hasjob {
      func.call @apply_key(%job, %c) : (!llvm.ptr, i64) -> ()
    }
    %sv = layout.load %s, @sh_session::@starting : !llvm.ptr -> i64
    %start = arith.cmpi ne, %sv, %c0 : i64
    %nojob = arith.xori %hasjob, %t : i1
    %defer = arith.andi %nojob, %start : i1
    scf.if %defer {
      layout.store %c, %s, @sh_session::@pending : i64, !llvm.ptr
    }
    %has = arith.ori %hasjob, %defer : i1
    scf.if %has {
      layout.store %c, %s, @sh_session::@echo : i64, !llvm.ptr
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %has : i1
  }

  func.func @sh_session_interrupt(%s: !llvm.ptr) -> i1 {
    %c3 = arith.constant 3 : i64
    %r = func.call @key(%s, %c3) : (!llvm.ptr, i64) -> i1
    return %r : i1
  }

  func.func @sh_session_stop(%s: !llvm.ptr) -> i1 {
    %c26 = arith.constant 26 : i64
    %r = func.call @key(%s, %c26) : (!llvm.ptr, i64) -> i1
    return %r : i1
  }

  // The session took a line and is starting it / is done with it.  A key
  // is pending only while a line starts (sh_line_end clears it), so the
  // begin keeps one taken since an earlier begin of the same line.  The
  // begin refuses (false) once sh_session_end ran: checked and marked
  // under the session lock, so an end either sees the line starting or
  // the line never starts.
  func.func @sh_line_begin(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %e = layout.load %s, @sh_session::@ended : !llvm.ptr -> i64
    %go = arith.cmpi eq, %e, %c0 : i64
    scf.if %go {
      layout.store %c1, %s, @sh_session::@starting : i64, !llvm.ptr
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %go : i1
  }

  func.func @sh_session_end(%s: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    layout.store %c1, %s, @sh_session::@ended : i64, !llvm.ptr
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    %r = func.call @key(%s, %c3) : (!llvm.ptr, i64) -> i1
    return %r : i1
  }
  func.func @sh_line_end(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    layout.store %c0, %s, @sh_session::@starting : i64, !llvm.ptr
    layout.store %c0, %s, @sh_session::@pending : i64, !llvm.ptr
    layout.store %c0, %s, @sh_session::@echo : i64, !llvm.ptr
    // A window's keys queued during the line feed only that line's reads
    // (sh_read_secret): what is left is dropped, never typeahead for a
    // later line's secret (the window edits its next line itself).
    %kind = layout.load %s, @sh_session::@kind : !llvm.ptr -> i64
    %wk = layout.constant @SH_SESSION_WINDOW
    %win = arith.cmpi eq, %kind, %wk : i64
    scf.if %win {
      %tail = layout.load %s, @sh_session::@in_tail : !llvm.ptr -> i64
      layout.store %tail, %s, @sh_session::@in_head : i64, !llvm.ptr
      layout.store %c0, %s, @sh_session::@cr : i64, !llvm.ptr
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return
  }

  // Frees the session's finished jobs that are not in the foreground,
  // announcing those not yet announced (the console's, before its prompt).
  func.func @sh_jobs_reap(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @SH_JOBS_MAX
    %done = layout.constant @SH_JOB_DONE
    scf.for %k = %c0 to %max step %c1 : i64 {
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %job = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %fg = layout.load %s, @sh_session::@fg : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %job, %null : !llvm.ptr
      %back = llvm.icmp "ne" %job, %fg : !llvm.ptr
      %cand = arith.andi %has, %back : i1
      %take = scf.if %cand -> (i1) {
        %st = func.call @state(%job) : (!llvm.ptr) -> i64
        %fin = arith.cmpi eq, %st, %done : i64
        scf.if %fin {
          llvm.store %null, %sp : !llvm.ptr, !llvm.ptr
        }
        scf.yield %fin : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      scf.if %take {
        %nt = layout.load %job, @sh_job::@noticed : !llvm.ptr -> i64
        %quiet = arith.cmpi eq, %nt, %c0 : i64
        scf.if %quiet {
          func.call @announce(%job) : (!llvm.ptr) -> ()
        }
        func.call @job_free(%job) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Cancels every job of the session, waits until each has ended and
  // frees it (sh_session_free).
  func.func @sh_jobs_end(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @SH_JOBS_MAX
    %done = layout.constant @SH_JOB_DONE
    func.call @lock(%s) : (!llvm.ptr) -> ()
    scf.for %k = %c0 to %max step %c1 : i64 {
      %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %job = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %job, %null : !llvm.ptr
      scf.if %has {
        func.call @sh_job_cancel(%job) : (!llvm.ptr) -> ()
      }
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    scf.for %k = %c0 to %max step %c1 : i64 {
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %job = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      llvm.store %null, %sp : !llvm.ptr, !llvm.ptr
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      %has = llvm.icmp "ne" %job, %null : !llvm.ptr
      scf.if %has {
        %ev = layout.addr %job, @sh_job::@event : !llvm.ptr
        scf.while : () -> () {
          llvm.call @wait_reset(%ev) : (!llvm.ptr) -> ()
          %st = func.call @state(%job) : (!llvm.ptr) -> i64
          %running = arith.cmpi ne, %st, %done : i64
          scf.if %running {
            %w = work.wait %ev
          }
          scf.condition(%running)
        } do {
          scf.yield
        }
        func.call @job_free(%job) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Up to max @sh_job_info records of the session's jobs, by number; the
  // count.  O(SH_JOBS_MAX), under the session lock (never blocks).
  func.func @sh_session_jobs(%s: !llvm.ptr, %out: !llvm.ptr, %maxn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @SH_JOBS_MAX
    %done = layout.constant @SH_JOB_DONE
    %isz = layout.size @sh_job_info
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %n = scf.for %k = %c0 to %max step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
      %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %job = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %job, %null : !llvm.ptr
      %room = arith.cmpi ult, %cnt, %maxn : i64
      %put = arith.andi %has, %room : i1
      %cnt2 = scf.if %put -> (i64) {
        %off = arith.muli %cnt, %isz : i64
        %rec = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %num = layout.load %job, @sh_job::@num : !llvm.ptr -> i64
        layout.store %num, %rec, @sh_job_info::@num : i64, !llvm.ptr
        %st = func.call @state(%job) : (!llvm.ptr) -> i64
        layout.store %st, %rec, @sh_job_info::@state : i64, !llvm.ptr
        %bg = layout.load %job, @sh_job::@bg atomic acquire : !llvm.ptr -> i64
        layout.store %bg, %rec, @sh_job_info::@bg : i64, !llvm.ptr
        %fin = arith.cmpi eq, %st, %done : i64
        %status = scf.if %fin -> (i64) {
          %v = func.call @job_status(%job) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        layout.store %status, %rec, @sh_job_info::@status : i64, !llvm.ptr
        %tl = layout.load %job, @sh_job::@text_len : !llvm.ptr -> i64
        layout.store %tl, %rec, @sh_job_info::@text_len : i64, !llvm.ptr
        %src = layout.addr %job, @sh_job::@text : !llvm.ptr
        %dst = layout.addr %rec, @sh_job_info::@text : !llvm.ptr
        %x = llvm.call @memcpy(%dst, %src, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %c = arith.addi %cnt, %c1 : i64
        scf.yield %c : i64
      } else {
        scf.yield %cnt : i64
      }
      scf.yield %cnt2 : i64
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %n : i64
  }

  //===-- commands -------------------------------------------------------------===//

  // Job named by word 1 ("%n" or "n"), or the current job (the newest
  // unfinished one) without a word or for "%", "%%" and "%+" (POSIX job
  // ids, XCU 3.204), in the stage's session; null when there is none.
  // Lock held.
  func.func private @find_locked(%ctx: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @SH_JOBS_MAX
    %done = layout.constant @SH_JOB_DONE
    %pct = arith.constant 37 : i8
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %given = arith.cmpi ugt, %argc, %c1 : i64
    %pc = llvm.mlir.addressof @s_pct : !llvm.ptr
    %pp = llvm.mlir.addressof @s_pctpct : !llvm.ptr
    %pl = llvm.mlir.addressof @s_pctplus : !llvm.ptr
    %cur0 = llvm.call @sh_arg_is(%ctx, %c1, %pc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %cur1 = llvm.call @sh_arg_is(%ctx, %c1, %pp) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %cur2 = llvm.call @sh_arg_is(%ctx, %c1, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %cur01 = arith.ori %cur0, %cur1 : i1
    %cur = arith.ori %cur01, %cur2 : i1
    %t = arith.constant true
    %ncur = arith.xori %cur, %t : i1
    %named = arith.andi %given, %ncur : i1
    cf.cond_br %named, ^named, ^current
  ^named:
    %a = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %b0 = llvm.load %a : !llvm.ptr -> i8
    %isp = arith.cmpi eq, %b0, %pct : i8
    %skip = arith.extui %isp : i1 to i64
    %d = llvm.getelementptr %a[%skip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dl = arith.subi %al, %skip : i64
    %vp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pe = llvm.call @sh_parse_u64(%d, %dl, %vp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = llvm.load %vp : !llvm.ptr -> i64
    %okp = arith.cmpi eq, %pe, %c0 : i64
    %ge1 = arith.cmpi uge, %v, %c1 : i64
    %le = arith.cmpi ule, %v, %max : i64
    %ok0 = arith.andi %okp, %ge1 : i1
    %ok = arith.andi %ok0, %le : i1
    cf.cond_br %ok, ^byslot(%v : i64), ^ret(%null : !llvm.ptr)
  ^byslot(%n: i64):
    %k = arith.subi %n, %c1 : i64
    %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %j = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    cf.br ^ret(%j : !llvm.ptr)
  ^current:
    %best:2 = scf.for %i = %c0 to %max step %c1 iter_args(%bj = %null, %bs = %c0) -> (!llvm.ptr, i64) : i64 {
      %sp2 = func.call @slot(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %j2 = llvm.load %sp2 : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %j2, %null : !llvm.ptr
      %r:2 = scf.if %has -> (!llvm.ptr, i64) {
        %st = func.call @state(%j2) : (!llvm.ptr) -> i64
        %live = arith.cmpi ne, %st, %done : i64
        %seq = layout.load %j2, @sh_job::@seq : !llvm.ptr -> i64
        %newer = arith.cmpi ugt, %seq, %bs : i64
        %take = arith.andi %live, %newer : i1
        %nj = arith.select %take, %j2, %bj : !llvm.ptr
        %nseq = arith.select %take, %seq, %bs : i64
        scf.yield %nj, %nseq : !llvm.ptr, i64
      } else {
        scf.yield %bj, %bs : !llvm.ptr, i64
      }
      scf.yield %r#0, %r#1 : !llvm.ptr, i64
    }
    cf.br ^ret(%best#0 : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // `jobs [-l]`: "[n] Running|Stopped|Done  <line>[ &]" per job of the
  // session, by number, except the job running the listing; -l adds "
  // tasks <t> stages <s>" (fused stages share a task).  Each entry is
  // copied under the lock and printed after it.
  func.func @sh_cmd_jobs(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %c192 = arith.constant 192 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @SH_JOBS_MAX
    %run = layout.constant @SH_JOB_RUNNING
    %stopped = layout.constant @SH_JOB_STOPPED
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %ml = llvm.mlir.addressof @s_l : !llvm.ptr
    %isl = llvm.call @sh_arg_is(%ctx, %c1, %ml) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %bare = arith.cmpi eq, %argc, %c1 : i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    %long = arith.andi %two, %isl : i1
    %ok = arith.ori %bare, %long : i1
    cf.cond_br %ok, ^list, ^usage
  ^usage:
    %usage = llvm.mlir.addressof @sh_usage_jobs : !llvm.ptr
    %u = llvm.call @sh_usage(%ctx, %usage) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%u : i64)
  ^list:
    %line = llvm.alloca %c192 x i8 : (i64) -> !llvm.ptr
    %text = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %self = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    scf.for %k = %c0 to %max step %c1 : i64 {
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %sp = func.call @slot(%s, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %job = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      // Not the job running this listing.
      %some = llvm.icmp "ne" %job, %null : !llvm.ptr
      %other = llvm.icmp "ne" %job, %self : !llvm.ptr
      %has = arith.andi %some, %other : i1
      %snap:6 = scf.if %has -> (i64, i64, i64, i64, i64, i64) {
        %st = func.call @state(%job) : (!llvm.ptr) -> i64
        %bg = layout.load %job, @sh_job::@bg atomic acquire : !llvm.ptr -> i64
        %tl = layout.load %job, @sh_job::@text_len : !llvm.ptr -> i64
        %tp = layout.addr %job, @sh_job::@text : !llvm.ptr
        %x = llvm.call @memcpy(%text, %tp, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %nt = layout.load %job, @sh_job::@ntasks : !llvm.ptr -> i64
        %ns = layout.load %job, @sh_job::@nstages : !llvm.ptr -> i64
        scf.yield %c1, %st, %bg, %tl, %nt, %ns : i64, i64, i64, i64, i64, i64
      } else {
        scf.yield %c0, %c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64, i64
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      %present = arith.cmpi ne, %snap#0, %c0 : i64
      scf.if %present {
        %isrun = arith.cmpi eq, %snap#1, %run : i64
        %isstop = arith.cmpi eq, %snap#1, %stopped : i64
        %mr = llvm.mlir.addressof @m_running : !llvm.ptr
        %ms = llvm.mlir.addressof @m_stopped : !llvm.ptr
        %md = llvm.mlir.addressof @m_done : !llvm.ptr
        %m0 = arith.select %isstop, %ms, %md : !llvm.ptr
        %m = arith.select %isrun, %mr, %m0 : !llvm.ptr
        %bgset = arith.cmpi ne, %snap#2, %c0 : i64
        %amp = arith.andi %bgset, %isrun : i1
        %num = arith.addi %k, %c1 : i64
        %n = func.call @job_line(%line, %num, %m, %c0, %text, %snap#3, %amp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
        %w = llvm.call @sh_write(%ctx, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.if %long {
          %mt = llvm.mlir.addressof @m_tasks : !llvm.ptr
          %a = llvm.call @sh_puts(%ctx, %mt) : (!llvm.ptr, !llvm.ptr) -> i64
          %b = llvm.call @sh_putu(%ctx, %snap#4) : (!llvm.ptr, i64) -> i64
          %mst = llvm.mlir.addressof @m_stages : !llvm.ptr
          %c = llvm.call @sh_puts(%ctx, %mst) : (!llvm.ptr, !llvm.ptr) -> i64
          %d = llvm.call @sh_putu(%ctx, %snap#5) : (!llvm.ptr, i64) -> i64
          %nl = arith.constant 10 : i8
          %e = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
        }
      }
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Shared start of fg and bg: the job, or a reported failure (status in
  // the second result, the job null).  For fg (front) the job becomes the
  // session's foreground job under the same lock that found it.
  func.func private @control_target(%ctx: !llvm.ptr, %name: !llvm.ptr, %usage: !llvm.ptr, %front: i1) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %esrch = arith.constant -3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %many = arith.cmpi ugt, %argc, %c2 : i64
    cf.cond_br %many, ^usage, ^where
  ^usage:
    %u = llvm.call @sh_usage(%ctx, %usage) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%null, %u : !llvm.ptr, i64)
  ^where:
    // Job control needs the session's own task: not inside a job.
    %job = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    %injob = llvm.icmp "ne" %job, %null : !llvm.ptr
    cf.cond_br %injob, ^nojc, ^find
  ^nojc:
    %f = llvm.call @sh_fail(%ctx, %name, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%null, %f : !llvm.ptr, i64)
  ^find:
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %t = func.call @find_locked(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %found = llvm.icmp "ne" %t, %null : !llvm.ptr
    %setfg = arith.andi %found, %front : i1
    scf.if %setfg {
      layout.store %t, %s, @sh_session::@fg : !llvm.ptr, !llvm.ptr
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    cf.cond_br %found, ^ret(%t, %c0 : !llvm.ptr, i64), ^nojob
  ^nojob:
    %f2 = llvm.call @sh_fail(%ctx, %name, %esrch) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%null, %f2 : !llvm.ptr, i64)
  ^ret(%rj: !llvm.ptr, %rs: i64):
    return %rj, %rs : !llvm.ptr, i64
  }

  // `fg [%n]`: prints the job's line, continues it in the foreground and
  // waits for it (its status, or 148 when it stops again).
  func.func @sh_cmd_fg(%ctx: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %t = arith.constant true
    %name = llvm.mlir.addressof @s_fg : !llvm.ptr
    %usage = llvm.mlir.addressof @sh_usage_fg : !llvm.ptr
    %j:2 = func.call @control_target(%ctx, %name, %usage, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> (!llvm.ptr, i64)
    %none = llvm.icmp "eq" %j#0, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%j#1 : i64), ^go
  ^go:
    %c0 = arith.constant 0 : i64
    func.call @say_job(%j#0, %null, %c0, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    func.call @sh_job_cont(%j#0, %f) : (!llvm.ptr, i1) -> ()
    %st = func.call @sh_job_wait_fg(%j#0) : (!llvm.ptr) -> i64
    cf.br ^ret(%st : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // `bg [%n]`: continues a stopped job in the background ("[n] <line> &").
  func.func @sh_cmd_bg(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %f = arith.constant false
    %name = llvm.mlir.addressof @s_bg : !llvm.ptr
    %usage = llvm.mlir.addressof @sh_usage_bg : !llvm.ptr
    %j:2 = func.call @control_target(%ctx, %name, %usage, %f) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> (!llvm.ptr, i64)
    %none = llvm.icmp "eq" %j#0, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%j#1 : i64), ^go
  ^go:
    func.call @say_job(%j#0, %null, %c0, %t) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    func.call @sh_job_cont(%j#0, %t) : (!llvm.ptr, i1) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // `kill %n`: cancels the session's job (under the session lock, so it
  // may run in any task while the session reaps).
  func.func @sh_cmd_kill(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %esrch = arith.constant -3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %ok, ^find, ^usage
  ^usage:
    %usage = llvm.mlir.addressof @sh_usage_kill : !llvm.ptr
    %u = llvm.call @sh_usage(%ctx, %usage) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%u : i64)
  ^find:
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %t = func.call @find_locked(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %has {
      func.call @sh_job_cancel(%t) : (!llvm.ptr) -> ()
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    cf.cond_br %has, ^ret(%c0 : i64), ^nojob
  ^nojob:
    %name = llvm.mlir.addressof @s_kill : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %name, %esrch) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
