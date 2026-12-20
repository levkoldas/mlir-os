// Console output tests (io/serial.mlir).
//
// test_serial_irq_putc: the task, preemption disabled so it stays on its
// CPU and interrupts on, writes a 300-byte line one putc at a time; timer
// callbacks on the same CPU (interrupt context) write their own lines
// twice mid-way: once while the task line is only in its buffer (A: the
// handler line goes out at its '\n'), once after the task line outgrew
// the task's SERIAL_LINE-byte buffer and is partly on the wire (B: the
// handler line is held and goes out after the task's '\n').  Each
// callback checks that state from its side; the task checks that every
// buffer is empty at the end, that the next CPU's per-CPU block (right
// after this CPU's line buffers) still holds its own address and that the
// task words after its line are still zero.  tools/cases/base.sh checks
// that the three lines appear intact in the log.
// Codes (bits): 1 timer_add failed, 2 callback A did not run within
// 100 ms, 4 callback B did not run, 8 A saw a wrong state, 16 B saw a wrong
// state, 32 buffers not empty after the line, 64 next block's self or the
// task's words after its line changed.
//
// test_serial_stress: up to 8 batch tasks (they migrate between CPUs)
// each print 300 lines "sstress <w> <seq> <16 hex> <seq % 200 x>" (up to
// 230 bytes, more than a per-CPU buffer) a few putc at a time with
// preemption on, yielding mid-line (after the hex on odd lines, then every
// 64 x), so a line is often finished by its task on another CPU, or after
// other tasks printed on its CPU; and each yields between lines every 8
// lines, while a timer re-armed from its own callback prints 100 lines
// "sstress irq <seq> <16 hex>" from interrupt context; then "sstress done
// workers <n> lines 300 irq <k>", k the timer lines printed (100 unless
// they were late).
// The hex is mix(w, seq) (irq lines: w = 255).  tools/serial_stress_check.py
// (base case) checks every line arrived intact, exactly once and, per
// worker and for the timer, in program order across the CPUs the writer
// ran on.  Codes: 1 the timer lines did not all run within 5 s plus the
// least host steal time (KVM steal time) any CPU accrued since the start
// (the timer's CPU, whichever it is, lost at least that much); then
// "serial_stress: timer lines <n> steal <ns per CPU...>" reports the lines
// counted and the host steal time of every CPU over the test.
//
// test_serial_claim: with the console claimed (serial_claim), a log line
// A, a session line and a log line B, then 120 numbered 86-byte log lines
// "serial: claim fill <n> y...y" (more than SERIAL_HOLD bytes held, so the
// hold overflows and releases on the way), then serial_release and
// "serial: claim done".  tools/cases/base.sh checks that the session line
// precedes A, A precedes B, and the fill lines follow B once each and in
// order (nothing lost on the overflow).
//
// test_serial_panic (case serial-panic; it panics by design): the lines of
// test_serial_stress, then with the console claimed three held log lines
// "serial: panic held <k>" and the partial line "serial: panic partial"
// (no newline), then r0_panic("serial: panic test", 42) at once, while the
// UART is still far behind the workers' lines.  The panic must write out
// everything before its report (io/serial.mlir, Panic):
// tools/serial_stress_check.py --panic checks every stress line arrived
// intact, once and in order (a line the stopped UART writer had begun may
// appear once more as a fragment right before it), and
// tools/cases/serial-panic.sh that the held lines and the partial line
// follow, each on a line of its own, before the report.
module {
  // fired callbacks, error bits
  llvm.mlir.global internal @st(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal constant @task_prefix("serial: task line \00")
  llvm.mlir.global internal constant @line_a("serial: irq line A\0A\00")
  llvm.mlir.global internal constant @line_b("serial: irq line B\0A\00")
  llvm.mlir.global internal constant @sp_held("serial: panic held \00")
  llvm.mlir.global internal constant @sp_partial("serial: panic partial\00")
  llvm.mlir.global internal constant @sp_msg("serial: panic test\00")
  llvm.func @r0_panic(!llvm.ptr, i64)

  llvm.func @putc(i8)
  llvm.func @puts(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.mlir.global internal constant @ss_late("serial_stress: timer lines \00 steal\00")
  llvm.func @sched_yield()
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @serial_claim()
  llvm.func @serial_release()
  llvm.mlir.global internal constant @cl_a("serial: claim log A\0A\00")
  llvm.mlir.global internal constant @cl_b("serial: claim log B\0A\00")
  llvm.mlir.global internal constant @cl_s("serial: claim session\0A")
  llvm.mlir.global internal constant @cl_fill("serial: claim fill \00")
  llvm.mlir.global internal constant @cl_done("serial: claim done\0A\00")
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @ss_pre("sstress \00")
  llvm.mlir.global internal constant @ss_irq("sstress irq \00")
  llvm.mlir.global internal constant @ss_done("sstress done workers \00")
  llvm.mlir.global internal constant @ss_tail(" lines 300 irq \00")
  // Timer lines printed so far, and the timer.
  llvm.mlir.global internal @ss_irqs(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @ss_timer(dense<0> : tensor<6xi64>) {alignment = 8 : i64} : !llvm.array<6 x i64>

  func.func private @st_at(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @st : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @flag_fail(%bit: i64) {
    %c1 = arith.constant 1 : i64
    %p = func.call @st_at(%c1) : (i64) -> !llvm.ptr
    %o = llvm.atomicrmw _or %p, %bit seq_cst : !llvm.ptr, i64
    return
  }

  // Timer callback (interrupt context); ctx 0 is A, 1 is B.
  func.func private @irq_line(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %isb = arith.cmpi eq, %k, %c1 : i64
    // The interrupted task's line.
    %cur = llvm.call @sched_current() : () -> !llvm.ptr
    %tl = layout.addr %cur, @task::@line : !llvm.ptr
    %len = layout.load %tl, @serial_line::@len : !llvm.ptr -> i64
    %cont = layout.load %tl, @serial_line::@cont : !llvm.ptr -> i64
    %dp = work.percpu_ref @percpu::@irq_depth
    %depth = llvm.load %dp : !llvm.ptr -> i64
    %la = llvm.mlir.addressof @line_a : !llvm.ptr
    %lb = llvm.mlir.addressof @line_b : !llvm.ptr
    %line = arith.select %isb, %lb, %la : !llvm.ptr
    llvm.call @puts(%line) : (!llvm.ptr) -> ()
    %ip = work.percpu_ref @percpu::@irq_serial_len
    %held = llvm.load %ip : !llvm.ptr -> i64
    %inirq = arith.cmpi ne, %depth, %c0 : i64
    // A: task bytes buffered, nothing on the wire, own line written out.
    // B: task line partly on the wire, own 19-byte line held.
    %c19 = arith.constant 19 : i64
    %wantcont = arith.select %isb, %c1, %c0 : i64
    %wantheld = arith.select %isb, %c19, %c0 : i64
    %a1 = arith.cmpi eq, %cont, %wantcont : i64
    %a2 = arith.cmpi eq, %held, %wantheld : i64
    %a3 = arith.cmpi ne, %len, %c0 : i64
    %a12 = arith.andi %a1, %a2 : i1
    %a123 = arith.andi %a12, %a3 : i1
    %ok = arith.andi %a123, %inirq : i1
    scf.if %ok {
    } else {
      %c8 = arith.constant 8 : i64
      %c16 = arith.constant 16 : i64
      %bit = arith.select %isb, %c16, %c8 : i64
      func.call @flag_fail(%bit) : (i64) -> ()
    }
    %fp = func.call @st_at(%c0) : (i64) -> !llvm.ptr
    %o = llvm.atomicrmw add %fp, %c1 seq_cst : !llvm.ptr, i64
    return
  }

  // Arms timer t (ctx k) 200 us from now and spins, interrupts on, until
  // k + 1 callbacks have run or 100 ms passed; false on timeout.
  func.func private @fire_and_wait(%t: !llvm.ptr, %k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fp = work.fn_addr @irq_line
    %ctx = llvm.inttoptr %k : i64 to !llvm.ptr
    llvm.call @timer_init(%t, %fp, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %us200 = arith.constant 200000 : i64
    %at = arith.addi %now, %us200 : i64
    %armed = llvm.call @timer_add(%t, %at) : (!llvm.ptr, i64) -> i1
    scf.if %armed {
    } else {
      func.call @flag_fail(%c1) : (i64) -> ()
    }
    %want = arith.addi %k, %c1 : i64
    %ms100 = arith.constant 100000000 : i64
    %dl = arith.addi %now, %ms100 : i64
    %sp = func.call @st_at(%c0) : (i64) -> !llvm.ptr
    %done = scf.while : () -> i1 {
      %n = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %got = arith.cmpi uge, %n, %want : i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %t1, %dl : i64
      %stop = arith.ori %got, %late : i1
      %true = arith.constant true
      %pending = arith.xori %stop, %true : i1
      %more = arith.andi %pending, %armed : i1
      scf.condition(%more) %got : i1
    } do {
    ^bb0(%g: i1):
      native.pause
      scf.yield
    }
    %r = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    return %done : i1
  }

  func.func private @put_x(%from: i64, %to: i64) {
    %c1 = arith.constant 1 : i64
    %x = arith.constant 120 : i8
    scf.for %i = %from to %to step %c1 : i64 {
      llvm.call @putc(%x) : (i8) -> ()
    }
    return
  }

  func.func @test_serial_irq_putc() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %s0 = func.call @st_at(%c0) : (i64) -> !llvm.ptr
    llvm.store %c0, %s0 : i64, !llvm.ptr
    %s1 = func.call @st_at(%c1) : (i64) -> !llvm.ptr
    llvm.store %c0, %s1 : i64, !llvm.ptr
    %c6 = arith.constant 6 : i64
    %t = llvm.alloca %c6 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    %ncpu = layout.constant @MAX_CPUS
    %n1 = arith.addi %cpu, %c1 : i64
    %next = arith.remui %n1, %ncpu : i64
    %nsp = work.percpu_ref_of %next, @percpu::@self
    %nself0 = llvm.load %nsp : !llvm.ptr -> i64
    // "serial: task line " (18 bytes), 281 x 'x', '\n': 300 bytes; B
    // comes after 260, past the task's SERIAL_LINE (240) bytes.
    %pre = llvm.mlir.addressof @task_prefix : !llvm.ptr
    llvm.call @puts(%pre) : (!llvm.ptr) -> ()
    %c18 = arith.constant 18 : i64
    %c60 = arith.constant 60 : i64
    %c260 = arith.constant 260 : i64
    %c299 = arith.constant 299 : i64
    func.call @put_x(%c18, %c60) : (i64, i64) -> ()
    %oka = func.call @fire_and_wait(%t, %c0) : (!llvm.ptr, i64) -> i1
    func.call @put_x(%c60, %c260) : (i64, i64) -> ()
    %okb = func.call @fire_and_wait(%t, %c1) : (!llvm.ptr, i64) -> i1
    func.call @put_x(%c260, %c299) : (i64, i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %cur = llvm.call @sched_current() : () -> !llvm.ptr
    %tl = layout.addr %cur, @task::@line : !llvm.ptr
    %len = layout.load %tl, @serial_line::@len : !llvm.ptr -> i64
    %cont = layout.load %tl, @serial_line::@cont : !llvm.ptr -> i64
    %ip = work.percpu_ref @percpu::@irq_serial_len
    %held = llvm.load %ip : !llvm.ptr -> i64
    %nself1 = llvm.load %nsp : !llvm.ptr -> i64
    // The task words right after its line (zeroed at spawn).
    %c2i = arith.constant 2 : i64
    %pw0 = layout.load %cur, @task::@pad[%c0] : !llvm.ptr -> i64
    %pw1 = layout.load %cur, @task::@pad[%c1] : !llvm.ptr -> i64
    %pw2 = layout.load %cur, @task::@pad[%c2i] : !llvm.ptr -> i64
    llvm.call @preempt_enable() : () -> ()
    %e0 = llvm.load %s1 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ea = arith.select %oka, %c0, %c2 : i64
    %eb = arith.select %okb, %c0, %c4 : i64
    %lc = arith.ori %len, %cont : i64
    %lch = arith.ori %lc, %held : i64
    %empty = arith.cmpi eq, %lch, %c0 : i64
    %c32 = arith.constant 32 : i64
    %ee = arith.select %empty, %c0, %c32 : i64
    %same0 = arith.cmpi eq, %nself0, %nself1 : i64
    %pw01 = arith.ori %pw0, %pw1 : i64
    %pw = arith.ori %pw01, %pw2 : i64
    %padz = arith.cmpi eq, %pw, %c0 : i64
    %same = arith.andi %same0, %padz : i1
    %c64 = arith.constant 64 : i64
    %es = arith.select %same, %c0, %c64 : i64
    %r1 = arith.ori %e0, %ea : i64
    %r2 = arith.ori %r1, %eb : i64
    %r3 = arith.ori %r2, %ee : i64
    %r4 = arith.ori %r3, %es : i64
    return %r4 : i64
  }

  // mix(w, seq): splitmix64-style finaliser of w * golden + seq.
  func.func private @ss_mix(%w: i64, %seq: i64) -> i64 {
    %g = arith.constant -7046029254386353131 : i64
    %m1 = arith.constant -4658895280553007687 : i64
    %c31 = arith.constant 31 : i64
    %a = arith.muli %w, %g : i64
    %b = arith.addi %a, %seq : i64
    %s = arith.shrui %b, %c31 : i64
    %x = arith.xori %b, %s : i64
    %r = arith.muli %x, %m1 : i64
    return %r : i64
  }

  // Timer callback (interrupt context): one line, re-armed 300 us later
  // until 100 lines are out.
  func.func private @ss_tick(%ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %c255 = arith.constant 255 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %g = llvm.mlir.addressof @ss_irqs : !llvm.ptr
    %k = llvm.load %g : !llvm.ptr -> i64
    %pre = llvm.mlir.addressof @ss_irq : !llvm.ptr
    llvm.call @puts(%pre) : (!llvm.ptr) -> ()
    llvm.call @putu64(%k) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    %h = func.call @ss_mix(%c255, %k) : (i64, i64) -> i64
    llvm.call @puthex(%h) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %k1 = arith.addi %k, %c1 : i64
    llvm.store %k1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %more = arith.cmpi ult, %k1, %c100 : i64
    scf.if %more {
      %t = llvm.mlir.addressof @ss_timer : !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %us300 = arith.constant 300000 : i64
      %at = arith.addi %now, %us300 : i64
      %a = llvm.call @timer_add(%t, %at) : (!llvm.ptr, i64) -> i1
    }
    return
  }

  func.func private @ss_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c63 = arith.constant 63 : i64
    %c200 = arith.constant 200 : i64
    %lines = arith.constant 300 : i64
    %sp = arith.constant 32 : i8
    %xc = arith.constant 120 : i8
    %nl = arith.constant 10 : i8
    %w = llvm.ptrtoint %arg : !llvm.ptr to i64
    %pre = llvm.mlir.addressof @ss_pre : !llvm.ptr
    scf.for %seq = %c0 to %lines step %c1 : i64 {
      llvm.call @puts(%pre) : (!llvm.ptr) -> ()
      llvm.call @putu64(%w) : (i64) -> ()
      llvm.call @putc(%sp) : (i8) -> ()
      llvm.call @putu64(%seq) : (i64) -> ()
      llvm.call @putc(%sp) : (i8) -> ()
      %h = func.call @ss_mix(%w, %seq) : (i64, i64) -> i64
      llvm.call @puthex(%h) : (i64) -> ()
      %odd = arith.andi %seq, %c1 : i64
      %yh = arith.cmpi ne, %odd, %c0 : i64
      scf.if %yh {
        llvm.call @sched_yield() : () -> ()
      }
      llvm.call @putc(%sp) : (i8) -> ()
      %nx = arith.remui %seq, %c200 : i64
      scf.for %i = %c0 to %nx step %c1 : i64 {
        %im = arith.andi %i, %c63 : i64
        %yx = arith.cmpi eq, %im, %c63 : i64
        scf.if %yx {
          llvm.call @sched_yield() : () -> ()
        }
        llvm.call @putc(%xc) : (i8) -> ()
      }
      llvm.call @putc(%nl) : (i8) -> ()
      %r = arith.andi %seq, %c7 : i64
      %y = arith.cmpi eq, %r, %c7 : i64
      scf.if %y {
        llvm.call @sched_yield() : () -> ()
      }
    }
    return %c0 : i64
  }

  func.func @test_serial_stress() -> i64 {
    %r = func.call @ss_run() : () -> i64
    return %r : i64
  }

  // The least host steal time any of the n CPUs accrued since st0 (their
  // kvm_steal_ns then); 0 without KVM steal time.
  func.func private @ss_min_steal(%st0: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %m = scf.for %c = %c0 to %n step %c1 iter_args(%acc = %max) -> (i64) : i64 {
      %p = llvm.getelementptr %st0[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v0 = llvm.load %p : !llvm.ptr -> i64
      %v = llvm.call @kvm_steal_ns(%c) : (i64) -> i64
      %d0 = arith.subi %v, %v0 : i64
      %known = arith.cmpi sge, %v0, %c0 : i64
      %d = arith.select %known, %d0, %c0 : i64
      %a = arith.minsi %acc, %d : i64
      scf.yield %a : i64
    }
    %none = arith.cmpi eq, %m, %max : i64
    %r = arith.select %none, %c0, %m : i64
    return %r : i64
  }

  // test_serial_stress's lines: 0, or 1 when the timer lines were late.
  func.func private @ss_run() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %g = llvm.mlir.addressof @ss_irqs : !llvm.ptr
    llvm.store %c0, %g : i64, !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %n0 = arith.maxui %ncpu, %c2 : i64
    %n = arith.minui %n0, %c8 : i64
    %t = llvm.mlir.addressof @ss_timer : !llvm.ptr
    %fp = work.fn_addr @ss_tick
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.call @timer_init(%t, %fp, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %st0 = llvm.alloca %ncpu x i64 : (i64) -> !llvm.ptr
    scf.for %c = %c0 to %ncpu step %c1 : i64 {
      %v = llvm.call @kvm_steal_ns(%c) : (i64) -> i64
      %p = llvm.getelementptr %st0[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    %now = llvm.call @monotonic_ns() : () -> i64
    %us300 = arith.constant 300000 : i64
    %at = arith.addi %now, %us300 : i64
    %armed = llvm.call @timer_add(%t, %at) : (!llvm.ptr, i64) -> i1
    %tasks = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %arg = llvm.inttoptr %i : i64 to !llvm.ptr
      %tk = work.spawn @ss_worker(%arg) batch
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %tk, %slot : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tk = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %e = work.join %tk
    }
    %s5 = arith.constant 5000000000 : i64
    %dl = arith.addi %now, %s5 : i64
    %all = scf.while : () -> i1 {
      %k = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %got = arith.cmpi uge, %k, %c100 : i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %wall = arith.cmpi sgt, %t1, %dl : i64
      %late = scf.if %wall -> (i1) {
        %stolen = func.call @ss_min_steal(%st0, %ncpu) : (!llvm.ptr, i64) -> i64
        %dl2 = arith.addi %dl, %stolen : i64
        %l = arith.cmpi sgt, %t1, %dl2 : i64
        scf.yield %l : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %stop = arith.ori %got, %late : i1
      %true = arith.constant true
      %go0 = arith.xori %stop, %true : i1
      %go = arith.andi %go0, %armed : i1
      scf.condition(%go) %got : i1
    } do {
    ^bb0(%x: i1):
      llvm.call @sched_yield() : () -> ()
      scf.yield
    }
    %r = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    %ticks = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %done = llvm.mlir.addressof @ss_done : !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    llvm.call @puts(%done) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %tail = llvm.mlir.addressof @ss_tail : !llvm.ptr
    llvm.call @puts(%tail) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ticks) : (i64) -> ()
    %nl10 = arith.constant 10 : i8
    llvm.call @putc(%nl10) : (i8) -> ()
    llvm.call @preempt_enable() : () -> ()
    scf.if %all {
    } else {
      %k = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %ml = llvm.mlir.addressof @ss_late : !llvm.ptr
      llvm.call @puts(%ml) : (!llvm.ptr) -> ()
      llvm.call @putu64(%k) : (i64) -> ()
      %ms = llvm.getelementptr %ml[28] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      %spc = arith.constant 32 : i8
      scf.for %c = %c0 to %ncpu step %c1 : i64 {
        %v = llvm.call @kvm_steal_ns(%c) : (i64) -> i64
        %p = llvm.getelementptr %st0[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v0 = llvm.load %p : !llvm.ptr -> i64
        %dv = arith.subi %v, %v0 : i64
        llvm.call @putc(%spc) : (i8) -> ()
        llvm.call @putu64(%dv) : (i64) -> ()
      }
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %res = arith.select %all, %c0, %c1 : i64
    return %res : i64
  }

  func.func @test_serial_claim() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c22 = arith.constant 22 : i64
    %c60 = arith.constant 60 : i64
    %c120 = arith.constant 120 : i64
    %sp = arith.constant 32 : i8
    %y = arith.constant 121 : i8
    %nl = arith.constant 10 : i8
    llvm.call @serial_claim() : () -> ()
    %a = llvm.mlir.addressof @cl_a : !llvm.ptr
    llvm.call @puts(%a) : (!llvm.ptr) -> ()
    %s = llvm.mlir.addressof @cl_s : !llvm.ptr
    llvm.call @serial_out(%s, %c22) : (!llvm.ptr, i64) -> ()
    %b = llvm.mlir.addressof @cl_b : !llvm.ptr
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    %f = llvm.mlir.addressof @cl_fill : !llvm.ptr
    scf.for %i = %c0 to %c120 step %c1 : i64 {
      llvm.call @preempt_disable() : () -> ()
      llvm.call @puts(%f) : (!llvm.ptr) -> ()
      llvm.call @putu64(%i) : (i64) -> ()
      llvm.call @putc(%sp) : (i8) -> ()
      scf.for %j = %c0 to %c60 step %c1 : i64 {
        llvm.call @putc(%y) : (i8) -> ()
      }
      llvm.call @putc(%nl) : (i8) -> ()
      llvm.call @preempt_enable() : () -> ()
    }
    llvm.call @serial_release() : () -> ()
    %d = llvm.mlir.addressof @cl_done : !llvm.ptr
    llvm.call @puts(%d) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @test_serial_panic() -> i64 attributes {test.cases = "serial-panic"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c42 = arith.constant 42 : i64
    %nl = arith.constant 10 : i8
    %late = func.call @ss_run() : () -> i64
    llvm.call @serial_claim() : () -> ()
    %h = llvm.mlir.addressof @sp_held : !llvm.ptr
    scf.for %k = %c0 to %c3 step %c1 : i64 {
      llvm.call @preempt_disable() : () -> ()
      llvm.call @puts(%h) : (!llvm.ptr) -> ()
      llvm.call @putu64(%k) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
      llvm.call @preempt_enable() : () -> ()
    }
    %p = llvm.mlir.addressof @sp_partial : !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    llvm.call @puts(%p) : (!llvm.ptr) -> ()
    %m = llvm.mlir.addressof @sp_msg : !llvm.ptr
    llvm.call @r0_panic(%m, %c42) : (!llvm.ptr, i64) -> ()
    return %late : i64
  }
}
