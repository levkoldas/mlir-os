// 16550 UART console at I/O port 0x3F8 (COM1, ISA IRQ 4), 115200 8N1
// (National Semiconductor PC16550D datasheet, 1995).
//
// Output is line-atomic: a task collects characters in a line buffer in
// its own task record (@task::@line, SERIAL_LINE = 240 bytes) and emits
// the whole line at '\n' or when full, so the line stays whole when the
// task is preempted mid-line or moves to another CPU (a per-CPU buffer
// would keep the head on the old CPU, to be prefixed to whatever that CPU
// prints next, and emit the tail from the new one).  Interrupt context has
// a per-CPU buffer (@percpu::@irq_serial_len/@irq_serial_buf, 120 bytes),
// so a handler that prints never splices its text into the line the
// interrupted task is building (putc); so has code running before its CPU
// has a current task (@percpu::@serial_len/@serial_buf, boot).  Code
// running before its CPU's per-CPU block is installed writes directly.  A
// task that exits with an unfinished line has it ended by a newline
// (serial_task_done).  Continuations (sched/continuation.mlir) print
// through their executor task's line, so a continuation ends its line
// before it suspends.  A line longer than its buffer goes out in pieces,
// which other CPUs' lines may separate.
//
// Output ring (serial_tx_start): every CPU gets an SPSC byte ring of
// SERIAL_RING bytes (core/queue.mlir; @percpu::@serial_ring), and the UART
// task writes the rings to the UART, so a CPU that prints copies its line
// once instead of waiting for the UART (each byte is an emulated port
// write of a few microseconds, 120 bytes a line).  The producer is the CPU
// itself, always with interrupts off (task and handler output on one CPU
// never overlap).  Every emitted piece is a record {ticket << 16 | len,
// bytes} published at once; the ticket comes from one global counter
// (@tx_ticket, an atomic add taken right before the record is copied, with
// interrupts off and room already ensured, so it is published within
// microseconds).  The consumer is whoever holds the console lock: it
// writes records strictly in ticket order (@tx_next; the ring holding the
// next ticket is found by peeking each ring's head, O(CPUs) per record),
// so output keeps program order even for a task that migrates between
// CPUs, and records never interleave (a record split across lock holds,
// @tx_cur/@tx_done, is continued first by the next holder).  A record
// stays in its ring, header included, until its last byte is written:
// the consumer peeks the bytes it writes and takes the record (and
// advances @tx_next) only at its end, so at any instant every record not
// wholly written is still queued.  This is a per-CPU-buffer, globally
// sequenced log, the arrangement of Linux's lockless printk ring with
// sequence numbers (kernel/printk/printk_ringbuffer.c), here with one SPSC
// ring per CPU.  The UART task
// writes at most SERIAL_QUOTA bytes per lock hold (interrupts are off for
// about one line, as when every CPU wrote its own lines); when the next
// ticket is taken but not yet published it waits for it.  A task whose
// line would not fit in its CPU's ring blocks until the UART task made
// room (room_reserve: it kicks the task and sleeps on @room_wait, which
// the UART task signals after each batch while anyone waits), so a
// console flood throttles the printing tasks instead of spinning their
// CPUs with interrupts off; any other producer whose ring lacks room (an
// interrupt handler, code that may not block, or a task whose room an
// interrupt took meanwhile) writes records under the lock until it has
// room (back-pressure instead of loss); a piece longer than a ring takes a
// ticket and goes out directly under the lock once every earlier ticket
// is written.  Wake-up: the task re-arms its wait object, sets @tx_idle,
// fences (seq_cst) and re-checks the rings before it sleeps; a producer
// fences after publishing and wakes the task when it claims @tx_idle
// (exchange), so a record is never left behind a sleeping task
// (store-buffering with two fences).  Before serial_tx_start and on a CPU
// whose ring could not be allocated, output takes the direct path.
// Printing under a run-queue lock is not allowed (the wake-up takes one).
//
// Panic (serial_panic_write, core/idt.mlir panic_report, once the other
// CPUs are stopped or did not answer within a second): everything already
// printed goes out before the report, taking no lock and trusting no
// state a stopped CPU may have left half-updated: the unsafe takeover of
// Linux's panic flush (console_flush_on_panic, and
// nbcon_atomic_flush_unsafe in kernel/printk/nbcon.c, whose consoles
// likewise advance their record sequence only once a record is emitted).
// (1) The records in the rings, smallest head ticket first (tickets a
// stopped CPU took but never published are passed over; @tx_next is not
// needed); a record a stopped holder was writing is still queued and is
// written again whole after a newline, so its line appears intact, once
// more after the fragment already on the wire; (2) the held records of a
// claimed console; (3) every CPU's partial lines (its current task's, its
// pre-task and its interrupt line), each ended by a newline; a blocked
// task's unfinished line is not reached.  The report also goes to the
// virtio console's emergency register (io/cons.mlir cons_emerg_write,
// VIRTIO_CONSOLE_F_EMERG_WRITE, virtio 1.2 §5.3.6:
// lock-free, one configuration write per byte), so a host that captures
// only the console port still sees it.  Cost per record: O(len) copy, one
// atomic add and one fence; the consumer O(len + CPUs); the panic flush
// O(queued bytes + CPUs x records).
//
// Rule for anything the host observes: console output reaches the log
// asynchronously, so code that prints and then acts in a way the host
// (or QEMU, whose own messages share the log) observes, expecting the
// output to be in the log by then (a network or vsock signal to a host
// helper that then reads the log, a device request QEMU may report on,
// leaving QEMU), calls serial_flush() first.  Host helpers that follow
// the log for a line before acting need nothing, nor does a panic (it
// writes out everything printed before its report).
//
// Console claim (an interactive session's transcript).  Output is either
// session output (serial_out: the shell's prompt, its echo of each key,
// the foreground job's lines, `net trace` segments) or a log record (every
// line of putc/puts, interrupt-context lines, serial_log: kernel messages
// and background jobs' lines).  While the shell claims the console, from
// the first key of a command line until it has printed the next prompt
// (serial_claim, serial_release), log records are held in a buffer of
// SERIAL_HOLD bytes ({u16 length, bytes} each, in arrival order) instead
// of being emitted, and released right after that prompt; so a log line
// never lands inside the echoed line or between a command's output lines
// (it appears after the next prompt), which keystroke echo, emitted a key
// at a time, cannot otherwise guarantee.  This is the serialisation the
// line editors of interactive shells give asynchronous output
// (prompt_toolkit's patch_stdout, rustyline's ExternalPrinter), with the
// output kept after the prompt instead of redrawing the input line, since
// a redrawn prompt would split the transcript.  @hold_lock orders the
// claim against held records, and unclaimed records take no shared lock:
// each CPU flags a record in flight and the claim waits for the flags
// (Dekker), so a record that missed the claim gets its ticket before the
// first echoed key.  A held record
// that does not fit releases what is held first (nothing is lost; that
// one boundary may then fall inside the transcript).  serial_flush and the
// panic path write held records too.  Cost unclaimed: a per-CPU flag and
// a fence per log record (a shared lock here would queue every CPU's lines
// and timer callbacks behind one CPU's back-pressured UART writes);
// claimed: the hold lock and an O(len) copy; claim O(CPUs); release
// O(held bytes).
//
// Input is interrupt-driven: serial_rx_start allocates a vector on CPU 0,
// routes ISA IRQ 4 through the I/O APIC (io/ioapic.mlir, honouring the MADT
// override) and enables the received-data interrupt (IER bit 0; MCR OUT2
// is set by serial_init).  The FIFO triggers at 1 byte.  The handler reads
// RBR while LSR.DR is set (so the edge-triggered line drops before it
// returns), counts overrun errors (LSR bit 1) and hands every byte to the
// unified input queue (io/input.mlir, source 0).  Flow control: at a full
// queue the handler leaves the bytes in the UART, masks the received-data
// interrupt (IER 0) and then publishes @rx_held; the reader's next pop
// (serial_rx_resume) clears it and unmasks, and the pending data raises
// the interrupt again.  The handler re-checks the room after publishing
// and the reader checks @rx_held after popping, both behind a seq_cst
// fence (Dekker), so a hold is never left after the room it waits for
// appeared.  A full FIFO makes QEMU stop reading the character device, so
// input waits on the host instead of being lost (the 16550 has no other
// flow control here); O(1) per byte.
//
//   serial_init()                      8N1, FIFO on, interrupts off
//   serial_tx_start() -> 0|-ENOMEM     output rings and the UART task
//   serial_flush()                     writes every record emitted so far
//       (see the rule above)
//   serial_rx_start() -> gsi|err       RX interrupt on CPU 0
//   serial_rx_resume()                 the input queue has room again
//       (io/input.mlir, after a pop): unmasks a held receive interrupt
//   serial_rx_stat(k) -> interrupts (0), bytes (1), overruns (2),
//       vector (3, 0 before serial_rx_start); the shell's `irq` prints them
//   putc(c), puts(s), puthex(v), putu64(v)   console output (log records)
//   serial_out(buf, n)    session output: n bytes at once, bypassing the
//       line buffer (prompts and line editing echo, which must appear
//       before a newline); the caller's partial line stays in its buffer
//   serial_task_done()    ends the calling task's unfinished line (task exit)
//   serial_log(buf, n)    one log record of n bytes (held while claimed)
//   serial_claim(), serial_release()   the shell's claim (see above)
//   serial_panic_write(buf, n)   the panic flush (see Panic) on its first
//       call, then n bytes straight to the UART; no lock
module {
  llvm.mlir.global internal @console_lock(0 : i64) {alignment = 64 : i64} : i64
  // Console claim: 1 while claimed, the held records (@hold_buf of
  // SERIAL_HOLD bytes, @hold_len used), all under @hold_lock.
  llvm.mlir.global internal @hold_lock(0 : i64) {alignment = 64 : i64} : i64
  // Per CPU (MAX_CPUS lines): 1 while an unclaimed log record is emitted.
  llvm.mlir.global internal @log_busy(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  llvm.mlir.global internal @hold_on(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @hold_len(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @hold_buf() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal constant @hexdigits("0123456789abcdef") : !llvm.array<16 x i8>
  // RX statistics: interrupts, bytes, overruns, vector.
  llvm.mlir.global internal @rx_stat(dense<0> : tensor<4xi64>) {alignment = 64 : i64} : !llvm.array<4 x i64>
  // 1 while the receive interrupt is masked for a full input queue.
  llvm.mlir.global internal @rx_held(0 : i64) {alignment = 64 : i64} : i64
  // UART task: 1 while it sleeps (a producer claims it to wake the task),
  // its wait object (@wait, zero = unsignalled).
  llvm.mlir.global internal @tx_idle(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @tx_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // Tasks waiting for room in their CPU's ring (room_reserve): their
  // count and the wait object the UART task signals.
  llvm.mlir.global internal @room_waiters(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @room_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // Record tickets: the next to hand out (@tx_ticket, producers) and the
  // next to write (@tx_next); the record being written (@tx_cur, its ring,
  // null between records; the record is that ring's first) and its bytes
  // already written (@tx_done); the last three under the console lock.
  llvm.mlir.global internal @tx_ticket(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @tx_next(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @tx_cur() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @tx_done(0 : i64) {alignment = 8 : i64} : i64
  // Set by the first serial_panic_write (the panic flush runs once).
  llvm.mlir.global internal @panic_flushed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @nl_byte("\0A") : !llvm.array<1 x i8>
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @irq_vector_alloc(i64) -> i64
  llvm.func @irq_vector_free(i64, i64)
  llvm.func @irq_register(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ioapic_route_isa(i64, i64, i64) -> i64
  llvm.func @input_push(i64, i64)
  llvm.func @input_room() -> i64
  llvm.func @cons_emerg_write(!llvm.ptr, i64) -> i64
  llvm.func @spsc_create(i64, i64) -> !llvm.ptr
  llvm.func @spsc_fits(!llvm.ptr, i64) -> i1
  llvm.func @spsc_put(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @spsc_publish(!llvm.ptr, i64)
  llvm.func @spsc_peek(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @spsc_skip(!llvm.ptr, i64) -> i64
  llvm.func @spsc_pop_batch(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @spsc_count(!llvm.ptr) -> i64
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_may_block() -> i1
  func.func private @input_init()

  // Also sets up the unified input queue (io/input.mlir) this driver's
  // receive interrupt feeds, before that interrupt is enabled.
  func.func @serial_init() {
    func.call @input_init() : () -> ()
    %base = arith.constant 1016 : i16
    %ier = arith.constant 1017 : i16
    %fcr = arith.constant 1018 : i16
    %lcr = arith.constant 1019 : i16
    %mcr = arith.constant 1020 : i16
    %z = arith.constant 0 : i8
    %dlab = arith.constant -128 : i8
    %div = arith.constant 1 : i8
    %n81 = arith.constant 3 : i8
    // FIFO on and cleared, receive trigger at 1 byte.
    %fifo = arith.constant 7 : i8
    %dtr = arith.constant 11 : i8
    native.outb %ier, %z
    native.outb %lcr, %dlab
    native.outb %base, %div
    native.outb %ier, %z
    native.outb %lcr, %n81
    native.outb %fcr, %fifo
    native.outb %mcr, %dtr
    return
  }

  // Writes one byte to the UART, waiting for the transmit holding register.
  func.func @serial_write(%c: i8) {
    %lsr = arith.constant 1021 : i16
    %thre = arith.constant 32 : i8
    %z = arith.constant 0 : i8
    scf.while : () -> () {
      %s = native.inb %lsr
      %r = arith.andi %s, %thre : i8
      %busy = arith.cmpi eq, %r, %z : i8
      scf.condition(%busy)
    } do {
      native.pause
      scf.yield
    }
    %base = arith.constant 1016 : i16
    native.outb %base, %c
    return
  }

  // This CPU's per-CPU block, or null before it is installed.
  func.func private @cpu_block() -> !llvm.ptr {
    %self = work.percpu_ref @percpu::@self
    %first = arith.constant 0 : i64
    %ncpu = layout.constant @MAX_CPUS
    %one = arith.constant 1 : i64
    %last = arith.subi %ncpu, %one : i64
    %lo = work.percpu_ref_of %first, @percpu::@self
    %hi = work.percpu_ref_of %last, @percpu::@self
    %s = llvm.ptrtoint %self : !llvm.ptr to i64
    %l = llvm.ptrtoint %lo : !llvm.ptr to i64
    %h = llvm.ptrtoint %hi : !llvm.ptr to i64
    %ge = arith.cmpi uge, %s, %l : i64
    %le = arith.cmpi ule, %s, %h : i64
    %in = arith.andi %ge, %le : i1
    %r = scf.if %in -> (!llvm.ptr) {
      %stored = layout.load %self, @percpu::@self : !llvm.ptr -> !llvm.ptr
      %ok = llvm.icmp "eq" %stored, %self : !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %b = arith.select %ok, %self, %z : !llvm.ptr
      scf.yield %b : !llvm.ptr
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Writes buf[0, n) to the UART (the caller owns the console).  With the
  // FIFO on (serial_init), THRE means the 16-byte transmit FIFO is empty,
  // so each THRE wait is followed by up to 16 bytes without another LSR
  // read (PC16550D datasheet, FIFO mode; Linux 8250 tx_loadsz): one port
  // read per 16 bytes instead of one per byte.  Under virtualization each
  // port access is a VM exit, so this halves the exits per byte.
  func.func private @write_bytes(%buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %lsr = arith.constant 1021 : i16
    %base = arith.constant 1016 : i16
    %thre = arith.constant 32 : i8
    %z = arith.constant 0 : i8
    scf.for %i = %c0 to %n step %c16 : i64 {
      scf.while : () -> () {
        %s = native.inb %lsr
        %r = arith.andi %s, %thre : i8
        %busy = arith.cmpi eq, %r, %z : i8
        scf.condition(%busy)
      } do {
        native.pause
        scf.yield
      }
      %left = arith.subi %n, %i : i64
      %k = arith.minui %left, %c16 : i64
      scf.for %j = %c0 to %k step %c1 : i64 {
        %o = arith.addi %i, %j : i64
        %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = llvm.load %p : !llvm.ptr -> i8
        native.outb %base, %c
      }
    }
    return
  }

  // CPU cpu's output ring, or null.
  func.func private @ring_of(%cpu: i64) -> !llvm.ptr {
    %rp = work.percpu_ref_of %cpu, @percpu::@serial_ring
    %r = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %r : !llvm.ptr
  }

  // Ticket and length of ring's first record; ticket -1 when the ring is
  // empty (a record is published whole, so a visible header means a
  // complete record).
  func.func private @head_rec(%ring: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %lenmask = arith.constant 65535 : i64
    %none = arith.constant -1 : i64
    %h = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @spsc_peek(%ring, %c0, %h, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %n, %c8 : i64
    %v = llvm.load %h : !llvm.ptr -> i64
    %t = arith.shrui %v, %c16 : i64
    %len = arith.andi %v, %lenmask : i64
    %r = arith.select %full, %t, %none : i64
    return %r, %len : i64, i64
  }

  // The ring whose first record has ticket t, or null.
  func.func private @ring_with(%t: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %found = scf.for %cpu = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %done = llvm.icmp "ne" %acc, %null : !llvm.ptr
      %r = func.call @ring_of(%cpu) : (i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %r, %null : !llvm.ptr
      %true = arith.constant true
      %try0 = arith.xori %done, %true : i1
      %try = arith.andi %try0, %has : i1
      %hit = scf.if %try -> (i1) {
        %ht:2 = func.call @head_rec(%r) : (!llvm.ptr) -> (i64, i64)
        %eq = arith.cmpi eq, %ht#0, %t : i64
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %nacc = arith.select %hit, %r, %acc : !llvm.ptr
      scf.yield %nacc : !llvm.ptr
    }
    return %found : !llvm.ptr
  }

  // Writes records in ticket order, at most `quota` bytes (console lock
  // held, interrupts off).  Returns 0 when nothing is left to write (every
  // ticket handed out is written), 1 when the quota ran out, 2 when the
  // next ticket is handed out but its record is not published yet.  The
  // record being written stays first in its ring until its last byte is
  // out (see the header): bytes are peeked, written and counted in
  // @tx_done, and the record is taken and @tx_next advanced at its end.
  func.func private @consume(%quota: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %go = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tmp = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @tx_cur : !llvm.ptr
    %gd = llvm.mlir.addressof @tx_done : !llvm.ptr
    %gn = llvm.mlir.addressof @tx_next : !llvm.ptr
    %gt = llvm.mlir.addressof @tx_ticket : !llvm.ptr
    %fin:2 = scf.while (%out = %c0, %st = %go) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %st, %c0 : i64
      scf.condition(%more) %out, %st : i64, i64
    } do {
    ^bb0(%out: i64, %st0: i64):
      %cur = llvm.load %gc : !llvm.ptr -> !llvm.ptr
      %busy = llvm.icmp "ne" %cur, %null : !llvm.ptr
      %room = arith.subi %quota, %out : i64
      %spent = arith.cmpi ule, %room, %c0 : i64
      %step:2 = scf.if %spent -> (i64, i64) {
        scf.yield %out, %c1 : i64, i64
      } else {
        %r:2 = scf.if %busy -> (i64, i64) {
          %tk, %len = func.call @head_rec(%cur) : (!llvm.ptr) -> (i64, i64)
          %done = llvm.load %gd : !llvm.ptr -> i64
          %left = arith.subi %len, %done : i64
          %k0 = arith.minui %left, %c64 : i64
          %k = arith.minui %k0, %room : i64
          %at = arith.addi %done, %c8 : i64
          %n = llvm.call @spsc_peek(%cur, %at, %tmp, %k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          func.call @write_bytes(%tmp, %n) : (!llvm.ptr, i64) -> ()
          %d1 = arith.addi %done, %n : i64
          %end = arith.cmpi uge, %d1, %len : i64
          scf.if %end {
            %rec = arith.addi %len, %c8 : i64
            %sk = llvm.call @spsc_skip(%cur, %rec) : (!llvm.ptr, i64) -> i64
            %next = llvm.load %gn : !llvm.ptr -> i64
            %n1 = arith.addi %next, %c1 : i64
            llvm.store %n1, %gn : i64, !llvm.ptr
            llvm.store %null, %gc : !llvm.ptr, !llvm.ptr
            llvm.store %c0, %gd : i64, !llvm.ptr
          } else {
            llvm.store %d1, %gd : i64, !llvm.ptr
          }
          %o1 = arith.addi %out, %n : i64
          scf.yield %o1, %go : i64, i64
        } else {
          %next = llvm.load %gn : !llvm.ptr -> i64
          %ring = func.call @ring_with(%next) : (i64) -> !llvm.ptr
          %has = llvm.icmp "ne" %ring, %null : !llvm.ptr
          %s = scf.if %has -> (i64) {
            llvm.store %c0, %gd : i64, !llvm.ptr
            llvm.store %ring, %gc : !llvm.ptr, !llvm.ptr
            scf.yield %go : i64
          } else {
            %issued = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
            %flight = arith.cmpi ugt, %issued, %next : i64
            %w = arith.select %flight, %c2, %c0 : i64
            scf.yield %w : i64
          }
          scf.yield %out, %s : i64, i64
        }
        scf.yield %r#0, %r#1 : i64, i64
      }
      scf.yield %step#0, %step#1 : i64, i64
    }
    return %fin#1 : i64
  }

  // Writes every record handed a ticket so far (console lock held,
  // interrupts off), waiting for records still being published.
  // The ring whose first record has the smallest ticket, or null when
  // every ring is empty.
  func.func private @ring_min() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %none = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %best:2 = scf.for %cpu = %c0 to %n step %c1 iter_args(%br = %null, %bt = %none) -> (!llvm.ptr, i64) : i64 {
      %r = func.call @ring_of(%cpu) : (i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %r, %null : !llvm.ptr
      %t = scf.if %has -> (i64) {
        %hd:2 = func.call @head_rec(%r) : (!llvm.ptr) -> (i64, i64)
        scf.yield %hd#0 : i64
      } else {
        scf.yield %none : i64
      }
      %some = arith.cmpi sge, %t, %c0 : i64
      %first = llvm.icmp "eq" %br, %null : !llvm.ptr
      %less = arith.cmpi ult, %t, %bt : i64
      %better0 = arith.ori %first, %less : i1
      %better = arith.andi %some, %better0 : i1
      %nr = arith.select %better, %r, %br : !llvm.ptr
      %nt = arith.select %better, %t, %bt : i64
      scf.yield %nr, %nt : !llvm.ptr, i64
    }
    return %best#0 : !llvm.ptr
  }

  // Panic, step (1) of the header: every record left in the rings, in
  // ticket order, taking no lock.  A record a stopped holder was writing
  // (@tx_cur set) is still first in its ring: a newline ends the fragment
  // already on the wire and the record follows whole.  O(queued bytes +
  // CPUs x records).
  func.func private @panic_drain() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tmp = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @tx_cur : !llvm.ptr
    %gd = llvm.mlir.addressof @tx_done : !llvm.ptr
    %gn = llvm.mlir.addressof @tx_next : !llvm.ptr
    %cur = llvm.load %gc : !llvm.ptr -> !llvm.ptr
    %cut = llvm.icmp "ne" %cur, %null : !llvm.ptr
    scf.if %cut {
      %nl = llvm.mlir.addressof @nl_byte : !llvm.ptr
      func.call @write_bytes(%nl, %c1) : (!llvm.ptr, i64) -> ()
      llvm.store %null, %gc : !llvm.ptr, !llvm.ptr
      llvm.store %c0, %gd : i64, !llvm.ptr
    }
    scf.while : () -> () {
      %ring = func.call @ring_min() : () -> !llvm.ptr
      %has = llvm.icmp "ne" %ring, %null : !llvm.ptr
      scf.if %has {
        %hd:2 = func.call @head_rec(%ring) : (!llvm.ptr) -> (i64, i64)
        %sk = llvm.call @spsc_skip(%ring, %c8) : (!llvm.ptr, i64) -> i64
        // The data is published with its header: each pop finds it.
        %w = scf.while (%left = %hd#1) : (i64) -> i64 {
          %more = arith.cmpi ugt, %left, %c0 : i64
          scf.condition(%more) %left : i64
        } do {
        ^bb0(%left: i64):
          %k = arith.minui %left, %c64 : i64
          %n = llvm.call @spsc_pop_batch(%ring, %tmp, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          func.call @write_bytes(%tmp, %n) : (!llvm.ptr, i64) -> ()
          %l1 = arith.subi %left, %k : i64
          scf.yield %l1 : i64
        }
        %n1 = arith.addi %hd#0, %c1 : i64
        llvm.store %n1, %gn : i64, !llvm.ptr
      }
      scf.condition(%has)
    } do {
      scf.yield
    }
    return
  }

  // Panic, step (3) of the header: every CPU's partial lines, each ended
  // by a newline: its current task's (at most SERIAL_LINE bytes), its
  // pre-task and its interrupt line (at most 120 bytes each, whatever a
  // stopped CPU left in the length); the lines are emptied.
  func.func private @panic_lines() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 120 : i64
    %tcap = layout.constant @SERIAL_LINE
    %null = llvm.mlir.zero : !llvm.ptr
    %nl = llvm.mlir.addressof @nl_byte : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n0 = llvm.load %cg : !llvm.ptr -> i64
    // The boot CPU's block is in use before cpu_count is set.
    %n = arith.maxui %n0, %c1 : i64
    scf.for %cpu = %c0 to %n step %c1 : i64 {
      %rq = llvm.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
      %hascur = llvm.icmp "ne" %cur, %null : !llvm.ptr
      scf.if %hascur {
        %l = layout.addr %cur, @task::@line : !llvm.ptr
        %ll = layout.load %l, @serial_line::@len : !llvm.ptr -> i64
        %ln = arith.minui %ll, %tcap : i64
        %lb = layout.addr %l, @serial_line::@buf[%c0] : !llvm.ptr
        %hl = arith.cmpi ne, %ln, %c0 : i64
        scf.if %hl {
          func.call @write_bytes(%lb, %ln) : (!llvm.ptr, i64) -> ()
          func.call @write_bytes(%nl, %c1) : (!llvm.ptr, i64) -> ()
          layout.store %c0, %l, @serial_line::@len : i64, !llvm.ptr
        }
      }
      %blk = work.percpu_ref_of %cpu, @percpu::@self
      %tl = layout.load %blk, @percpu::@serial_len : !llvm.ptr -> i64
      %tn = arith.minui %tl, %cap : i64
      %tb = layout.addr %blk, @percpu::@serial_buf[%c0] : !llvm.ptr
      %il = layout.load %blk, @percpu::@irq_serial_len : !llvm.ptr -> i64
      %in = arith.minui %il, %cap : i64
      %ib = layout.addr %blk, @percpu::@irq_serial_buf[%c0] : !llvm.ptr
      %ht = arith.cmpi ne, %tn, %c0 : i64
      scf.if %ht {
        func.call @write_bytes(%tb, %tn) : (!llvm.ptr, i64) -> ()
        func.call @write_bytes(%nl, %c1) : (!llvm.ptr, i64) -> ()
        layout.store %c0, %blk, @percpu::@serial_len : i64, !llvm.ptr
      }
      %hi = arith.cmpi ne, %in, %c0 : i64
      scf.if %hi {
        func.call @write_bytes(%ib, %in) : (!llvm.ptr, i64) -> ()
        func.call @write_bytes(%nl, %c1) : (!llvm.ptr, i64) -> ()
        layout.store %c0, %blk, @percpu::@irq_serial_len : i64, !llvm.ptr
      }
    }
    return
  }

  // True when some ring holds output.
  func.func private @pending() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %any = scf.for %cpu = %c0 to %n step %c1 iter_args(%acc = %false) -> (i1) : i64 {
      %r = func.call @ring_of(%cpu) : (i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %r, %null : !llvm.ptr
      %some = scf.if %has -> (i1) {
        %k = llvm.call @spsc_count(%r) : (!llvm.ptr) -> i64
        %nz = arith.cmpi ne, %k, %c0 : i64
        scf.yield %nz : i1
      } else {
        scf.yield %false : i1
      }
      %a = arith.ori %acc, %some : i1
      scf.yield %a : i1
    }
    return %any : i1
  }

  // Wakes the UART task if it sleeps (after a publication).
  func.func private @kick() {
    %c0 = arith.constant 0 : i64
    llvm.fence seq_cst
    %g = llvm.mlir.addressof @tx_idle : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %idle = arith.cmpi ne, %v, %c0 : i64
    scf.if %idle {
      %old = llvm.atomicrmw xchg %g, %c0 acq_rel : !llvm.ptr, i64
      %mine = arith.cmpi ne, %old, %c0 : i64
      scf.if %mine {
        %w = llvm.mlir.addressof @tx_wait : !llvm.ptr
        work.wake %w, %c0
      }
    }
    return
  }

  // Emits buf[0, n) as one record into this CPU's ring for the UART task,
  // or directly under the console lock in ticket order (see the header).
  // The caller has interrupts off, so a handler that prints on this CPU
  // cannot spin on the lock against it, nor push into its ring
  // concurrently.
  func.func private @emit(%buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %all = arith.constant 9223372036854775807 : i64
    %lk = llvm.mlir.addressof @console_lock : !llvm.ptr
    %gt = llvm.mlir.addressof @tx_ticket : !llvm.ptr
    %blk = func.call @cpu_block() : () -> !llvm.ptr
    %hasblk = llvm.icmp "ne" %blk, %null : !llvm.ptr
    %ring = scf.if %hasblk -> (!llvm.ptr) {
      %rp = layout.addr %blk, @percpu::@serial_ring : !llvm.ptr
      %r = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      scf.yield %r : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %cap = layout.constant @SERIAL_RING
    %rec = arith.addi %n, %c8 : i64
    %hasring = llvm.icmp "ne" %ring, %null : !llvm.ptr
    %fits = arith.cmpi ule, %rec, %cap : i64
    %queue = arith.andi %hasring, %fits : i1
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      scf.if %queue {
        %room0 = llvm.call @spsc_fits(%ring, %rec) : (!llvm.ptr, i64) -> i1
        scf.if %room0 {
        } else {
          // Back-pressure: write records (in ticket order) until this
          // ring has room for the record.
          llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
          scf.while : () -> () {
            %st = func.call @consume(%rec) : (i64) -> i64
            %room = llvm.call @spsc_fits(%ring, %rec) : (!llvm.ptr, i64) -> i1
            %yes = arith.constant true
            %wait = arith.xori %room, %yes : i1
            scf.condition(%wait)
          } do {
            native.pause
            scf.yield
          }
          llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        }
        %t = llvm.atomicrmw add %gt, %c1 acq_rel : !llvm.ptr, i64
        %ts = arith.shli %t, %c16 : i64
        %hv = arith.ori %ts, %n : i64
        %h = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        llvm.store %hv, %h : i64, !llvm.ptr
        llvm.call @spsc_put(%ring, %c0, %h, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        llvm.call @spsc_put(%ring, %c8, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        llvm.call @spsc_publish(%ring, %rec) : (!llvm.ptr, i64) -> ()
        func.call @kick() : () -> ()
      } else {
        // Direct: a ticket, every earlier one written, then these bytes.
        llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
        %t = llvm.atomicrmw add %gt, %c1 acq_rel : !llvm.ptr, i64
        %gn = llvm.mlir.addressof @tx_next : !llvm.ptr
        scf.while : () -> () {
          %st = func.call @consume(%all) : (i64) -> i64
          %next = llvm.load %gn : !llvm.ptr -> i64
          %behind = arith.cmpi ult, %next, %t : i64
          scf.condition(%behind)
        } do {
          native.pause
          scf.yield
        }
        func.call @write_bytes(%buf, %n) : (!llvm.ptr, i64) -> ()
        %t1 = arith.addi %t, %c1 : i64
        llvm.store %t1, %gn : i64, !llvm.ptr
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Writes the held log records in order and empties the buffer: emitted
  // (hold lock held, interrupts off), or with `direct` straight to the
  // UART (the panic path: no lock, the other CPUs are stopped).
  func.func private @hold_drain(%direct: i1) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %gb = llvm.mlir.addressof @hold_buf : !llvm.ptr
    %b = llvm.load %gb : !llvm.ptr -> !llvm.ptr
    %gl = llvm.mlir.addressof @hold_len : !llvm.ptr
    %len = llvm.load %gl : !llvm.ptr -> i64
    %end = scf.while (%off = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %off, %len : i64
      scf.condition(%more) %off : i64
    } do {
    ^bb0(%o: i64):
      %hp = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i16
      %n = arith.extui %h : i16 to i64
      %dp = llvm.getelementptr %hp[2] : (!llvm.ptr) -> !llvm.ptr, i8
      scf.if %direct {
        func.call @write_bytes(%dp, %n) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @emit(%dp, %n) : (!llvm.ptr, i64) -> ()
      }
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o2, %n : i64
      scf.yield %o3 : i64
    }
    llvm.store %c0, %gl : i64, !llvm.ptr
    return
  }

  // Appends buf[0, n) as a held record; false when it can never fit (or
  // there is no buffer).  A record that does not fit behind the held ones
  // releases them first.  Hold lock held, interrupts off.
  func.func private @hold_put(%buf: !llvm.ptr, %n: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gb = llvm.mlir.addressof @hold_buf : !llvm.ptr
    %b = llvm.load %gb : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %b, %null : !llvm.ptr
    %cap = layout.constant @SERIAL_HOLD
    %rec = arith.addi %n, %c2 : i64
    %fits = arith.cmpi ule, %rec, %cap : i64
    %ok = arith.andi %has, %fits : i1
    scf.if %ok {
      %gl = llvm.mlir.addressof @hold_len : !llvm.ptr
      %len = llvm.load %gl : !llvm.ptr -> i64
      %end = arith.addi %len, %rec : i64
      %room = arith.cmpi ule, %end, %cap : i64
      scf.if %room {
      } else {
        %nd = arith.constant false
        func.call @hold_drain(%nd) : (i1) -> ()
      }
      %at = llvm.load %gl : !llvm.ptr -> i64
      %hp = llvm.getelementptr %b[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h = arith.trunci %n : i64 to i16
      llvm.store %h, %hp {alignment = 1 : i64} : i16, !llvm.ptr
      %dp = llvm.getelementptr %hp[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %x = llvm.call @memcpy(%dp, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %at2 = arith.addi %at, %rec : i64
      llvm.store %at2, %gl : i64, !llvm.ptr
    }
    return %ok : i1
  }

  // This CPU's in-flight flag (@log_busy, one line per CPU).
  func.func private @busy_slot(%cpu: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %g = llvm.mlir.addressof @log_busy : !llvm.ptr
    %o = arith.muli %cpu, %c8 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Emits a log record, or holds it while the console is claimed (see
  // Console claim).  Interrupts off.  Unclaimed it takes no shared lock:
  // the CPU raises its in-flight flag, fences and reads @hold_on, and the
  // claimer stores @hold_on, fences and waits for every flag to drop
  // (Dekker), so a record either goes out before the claim completes or
  // takes the hold path.
  func.func private @emit_log(%buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %cp = work.percpu_ref @percpu::@cpu_id
    %cpu = llvm.load %cp : !llvm.ptr -> i64
    %slot = func.call @busy_slot(%cpu) : (i64) -> !llvm.ptr
    %go = llvm.mlir.addressof @hold_on : !llvm.ptr
    llvm.store %c1, %slot atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.fence seq_cst
    %on0 = llvm.load %go atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %free = arith.cmpi eq, %on0, %c0 : i64
    scf.if %free {
      func.call @emit(%buf, %n) : (!llvm.ptr, i64) -> ()
      llvm.store %c0, %slot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    } else {
      llvm.store %c0, %slot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %hl = llvm.mlir.addressof @hold_lock : !llvm.ptr
      llvm.call @spin_lock(%hl) : (!llvm.ptr) -> ()
      %on = llvm.load %go atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %claimed = arith.cmpi ne, %on, %c0 : i64
      %held = scf.if %claimed -> (i1) {
        %h = func.call @hold_put(%buf, %n) : (!llvm.ptr, i64) -> i1
        scf.yield %h : i1
      } else {
        scf.yield %f : i1
      }
      scf.if %held {
      } else {
        // Released meanwhile (nothing is held), or a record too large to
        // hold, which goes after the held ones.
        %nd = arith.constant false
        func.call @hold_drain(%nd) : (i1) -> ()
        func.call @emit(%buf, %n) : (!llvm.ptr, i64) -> ()
      }
      llvm.call @spin_unlock(%hl) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @serial_log(%buf: !llvm.ptr, %n: i64) {
    %fl = native.irq_save
    func.call @emit_log(%buf, %n) : (!llvm.ptr, i64) -> ()
    native.irq_restore %fl
    return
  }

  // The shell's claim on the console (see Console claim).
  func.func @serial_claim() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %go = llvm.mlir.addressof @hold_on : !llvm.ptr
    %on = llvm.load %go atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %already = arith.cmpi ne, %on, %c0 : i64
    scf.if %already {
    } else {
      %hl = llvm.mlir.addressof @hold_lock : !llvm.ptr
      %fl = native.irq_save
      llvm.call @spin_lock(%hl) : (!llvm.ptr) -> ()
      llvm.store %c1, %go atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.fence seq_cst
      // Records already past their check finish first.
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg : !llvm.ptr -> i64
      scf.for %cpu = %c0 to %n step %c1 : i64 {
        %slot = func.call @busy_slot(%cpu) : (i64) -> !llvm.ptr
        scf.while : () -> () {
          %b = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %busy = arith.cmpi ne, %b, %c0 : i64
          scf.condition(%busy)
        } do {
          native.pause
          scf.yield
        }
      }
      llvm.call @spin_unlock(%hl) : (!llvm.ptr) -> ()
      native.irq_restore %fl
    }
    return
  }

  // Held records go out first, then the claim ends (a record that saw the
  // claim waits on the hold lock and follows them).
  func.func @serial_release() {
    %c0 = arith.constant 0 : i64
    %hl = llvm.mlir.addressof @hold_lock : !llvm.ptr
    %go = llvm.mlir.addressof @hold_on : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%hl) : (!llvm.ptr) -> ()
    %nd = arith.constant false
    func.call @hold_drain(%nd) : (i1) -> ()
    llvm.store %c0, %go atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @spin_unlock(%hl) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // Wakes the tasks waiting for ring room (room_reserve) after the UART
  // task wrote records: it took them out of their rings, so the fence
  // orders those takes before the waiter count is read (the waiter adds
  // itself, fences and re-checks its ring: Dekker, no lost wake-up).
  func.func private @room_wake() {
    %c0 = arith.constant 0 : i64
    llvm.fence seq_cst
    %g = llvm.mlir.addressof @room_waiters : !llvm.ptr
    %n = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      %w = llvm.mlir.addressof @room_wait : !llvm.ptr
      work.wake %w, %c0
    }
    return
  }

  // A task about to emit a record of `rec` bytes (header included) waits,
  // blocked, until its CPU's ring has room, kicking the UART task, instead
  // of writing other CPUs' records itself with interrupts disabled (emit's
  // back-pressure path, whose time grows with the backlog and the cost of
  // a port write: on a host stealing most of the vCPUs' time, seconds per
  // line, so a console flood starved every task, the NMI watchdog's
  // heartbeat included).  Returns with preemption disabled, so the task
  // stays on the CPU whose ring it checked until it has emitted; an
  // interrupt handler on that CPU may still take the room meanwhile, and
  // emit then falls back to back-pressure for that one record.  Only
  // where the caller may block (sched_may_block); elsewhere it only
  // disables preemption.
  func.func private @room_reserve(%rec: i64) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gn = llvm.mlir.addressof @room_waiters : !llvm.ptr
    %w = llvm.mlir.addressof @room_wait : !llvm.ptr
    %cap = layout.constant @SERIAL_RING
    %fits_cap = arith.cmpi ule, %rec, %cap : i64
    %may = func.call @sched_may_block() : () -> i1
    scf.while : () -> () {
      llvm.call @preempt_disable() : () -> ()
      %blk = func.call @cpu_block() : () -> !llvm.ptr
      %hasblk = llvm.icmp "ne" %blk, %null : !llvm.ptr
      %ring = scf.if %hasblk -> (!llvm.ptr) {
        %rp = layout.addr %blk, @percpu::@serial_ring : !llvm.ptr
        %r = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        scf.yield %r : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %hasring = llvm.icmp "ne" %ring, %null : !llvm.ptr
      %queued = arith.andi %hasring, %fits_cap : i1
      %wait = scf.if %queued -> (i1) {
        %room = llvm.call @spsc_fits(%ring, %rec) : (!llvm.ptr, i64) -> i1
        %t = arith.constant true
        %full = arith.xori %room, %t : i1
        %block = arith.andi %full, %may : i1
        scf.yield %block : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %wait {
        llvm.call @preempt_enable() : () -> ()
        %a = llvm.atomicrmw add %gn, %c1 seq_cst : !llvm.ptr, i64
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
        llvm.fence seq_cst
        func.call @kick() : () -> ()
        %again = llvm.call @spsc_fits(%ring, %rec) : (!llvm.ptr, i64) -> i1
        scf.if %again {
        } else {
          %v = work.wait %w
        }
        %b = llvm.atomicrmw sub %gn, %c1 seq_cst : !llvm.ptr, i64
      }
      scf.condition(%wait)
    } do {
      scf.yield
    }
    return
  }

  // UART task: writes records a quota per console-lock hold, then sleeps
  // until a producer kicks it.
  func.func private @uart_main(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %quota = layout.constant @SERIAL_QUOTA
    %lk = llvm.mlir.addressof @console_lock : !llvm.ptr
    %w = llvm.mlir.addressof @tx_wait : !llvm.ptr
    %gi = llvm.mlir.addressof @tx_idle : !llvm.ptr
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      scf.while : () -> () {
        %fl = native.irq_save
        llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
        %st = func.call @consume(%quota) : (i64) -> i64
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        native.irq_restore %fl
        func.call @room_wake() : () -> ()
        // 2: the next record is being published on another CPU.
        %wait = arith.cmpi eq, %st, %c2 : i64
        scf.if %wait {
          native.pause
        }
        %more = arith.cmpi ne, %st, %c0 : i64
        scf.condition(%more)
      } do {
        scf.yield
      }
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      llvm.store %c1, %gi atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.fence seq_cst
      %more = func.call @pending() : () -> i1
      scf.if %more {
        %o = llvm.atomicrmw xchg %gi, %c0 acq_rel : !llvm.ptr, i64
      } else {
        %v = work.wait %w
      }
      scf.yield
    }
    return %c0 : i64
  }

  func.func @serial_tx_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @uart_main(%null) io
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %cap = layout.constant @SERIAL_RING
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg : !llvm.ptr -> i64
      scf.for %cpu = %c0 to %n step %c1 : i64 {
        %ring = llvm.call @spsc_create(%cap, %c1) : (i64, i64) -> !llvm.ptr
        %rp = work.percpu_ref_of %cpu, @percpu::@serial_ring
        llvm.store %ring, %rp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      }
      // Held log records (Console claim).
      %hcap = layout.constant @SERIAL_HOLD
      %hb = llvm.call @alloc(%hcap) : (i64) -> !llvm.ptr
      %gb = llvm.mlir.addressof @hold_buf : !llvm.ptr
      llvm.store %hb, %gb atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %hok = llvm.icmp "ne" %hb, %null : !llvm.ptr
      %hr = arith.select %hok, %c0, %enomem : i64
      scf.yield %hr : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  // Writes until every ring is empty, SERIAL_QUOTA bytes per console-lock
  // hold with interrupts off, as the UART task does: a flush behind a
  // large backlog (hundreds of KiB at one VM exit per byte) leaves the
  // caller's interrupts on between holds, so its CPU's timers and wake-ups
  // keep running (it held them off for the whole backlog: 20 s under host
  // load, which tripped the NMI watchdog).
  func.func @serial_flush() {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %quota = layout.constant @SERIAL_QUOTA
    %lk = llvm.mlir.addressof @console_lock : !llvm.ptr
    %hl = llvm.mlir.addressof @hold_lock : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%hl) : (!llvm.ptr) -> ()
    %nd = arith.constant false
    func.call @hold_drain(%nd) : (i1) -> ()
    llvm.call @spin_unlock(%hl) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    scf.while : () -> () {
      %f2 = native.irq_save
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %st = func.call @consume(%quota) : (i64) -> i64
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      native.irq_restore %f2
      func.call @room_wake() : () -> ()
      // 2: the next record is being published on another CPU.
      %wait = arith.cmpi eq, %st, %c2 : i64
      scf.if %wait {
        native.pause
      }
      %more = arith.cmpi ne, %st, %c0 : i64
      scf.condition(%more)
    } do {
      scf.yield
    }
    return
  }

  // Writes and empties the interrupt-context line buffer of `blk`.
  func.func private @flush_irq(%blk: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %n = layout.load %blk, @percpu::@irq_serial_len : !llvm.ptr -> i64
    %b = layout.addr %blk, @percpu::@irq_serial_buf[%c0] : !llvm.ptr
    func.call @emit_log(%b, %n) : (!llvm.ptr, i64) -> ()
    layout.store %c0, %blk, @percpu::@irq_serial_len : i64, !llvm.ptr
    return
  }

  // The line a task context builds, as the addresses of its length,
  // continuation flag and bytes, and its capacity: the current task's
  // (@task::@line, SERIAL_LINE bytes), so a line stays whole when its
  // writer is preempted or moves to another CPU mid-line; with no current
  // task (boot, before this CPU's scheduler runs) the per-CPU one (120
  // bytes).  Interrupts off.
  func.func private @task_line(%blk: !llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cur = llvm.call @sched_current() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %r:4 = scf.if %has -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) {
      %l = layout.addr %cur, @task::@line : !llvm.ptr
      %lp = layout.addr %l, @serial_line::@len : !llvm.ptr
      %cp = layout.addr %l, @serial_line::@cont : !llvm.ptr
      %bp = layout.addr %l, @serial_line::@buf[%c0] : !llvm.ptr
      %cap = layout.constant @SERIAL_LINE
      scf.yield %lp, %cp, %bp, %cap : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64
    } else {
      %lp = layout.addr %blk, @percpu::@serial_len : !llvm.ptr
      %cp = layout.addr %blk, @percpu::@serial_cont : !llvm.ptr
      %bp = layout.addr %blk, @percpu::@serial_buf[%c0] : !llvm.ptr
      %cap = arith.constant 120 : i64
      scf.yield %lp, %cp, %bp, %cap : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64
  }

  // Appends c to the caller's line and writes the line at '\n' or when the
  // line is full: a task's own line (task_line), or in interrupt context
  // (irq_depth > 0) this CPU's interrupt line, so a handler's line never
  // lands inside the line the interrupted task is building.  Interrupts
  // are off (and preemption disabled, so the per-CPU block stays this
  // CPU's) from the lookup to the flush: a handler that prints cannot
  // touch a half-updated line.  A handler's complete line also waits while
  // the interrupted task's line is partly on the wire (it outgrew its
  // buffer) and goes out right after that line's '\n' on this CPU.
  func.func @putc(%c: i8) {
    // A task's line that this byte ends goes out as a record: wait for
    // room first (room_reserve), with interrupts on.
    %c8r = arith.constant 8 : i64
    %c1r = arith.constant 1 : i64
    %nlr = arith.constant 10 : i8
    %zr = llvm.mlir.zero : !llvm.ptr
    %cur = llvm.call @sched_current() : () -> !llvm.ptr
    %task = llvm.icmp "ne" %cur, %zr : !llvm.ptr
    %rec = scf.if %task -> (i64) {
      %l = layout.addr %cur, @task::@line : !llvm.ptr
      %n0 = layout.load %l, @serial_line::@len : !llvm.ptr -> i64
      %n1 = arith.addi %n0, %c1r : i64
      %lcap = layout.constant @SERIAL_LINE
      %eolr = arith.cmpi eq, %c, %nlr : i8
      %fullr = arith.cmpi uge, %n1, %lcap : i64
      %ends = arith.ori %eolr, %fullr : i1
      %r1 = arith.addi %n1, %c8r : i64
      %c0r = arith.constant 0 : i64
      %r = arith.select %ends, %r1, %c0r : i64
      scf.yield %r : i64
    } else {
      %c0r = arith.constant 0 : i64
      scf.yield %c0r : i64
    }
    func.call @room_reserve(%rec) : (i64) -> ()
    %fl = native.irq_save
    llvm.call @preempt_disable() : () -> ()
    %blk = func.call @cpu_block() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %direct = llvm.icmp "eq" %blk, %z : !llvm.ptr
    scf.if %direct {
      func.call @serial_write(%c) : (i8) -> ()
    } else {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %icap = arith.constant 120 : i64
      %true = arith.constant true
      %nl = arith.constant 10 : i8
      %eol = arith.cmpi eq, %c, %nl : i8
      %line:4 = func.call @task_line(%blk) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
      %depth = layout.load %blk, @percpu::@irq_depth : !llvm.ptr -> i64
      %inirq = arith.cmpi ne, %depth, %c0 : i64
      scf.if %inirq {
        %n = layout.load %blk, @percpu::@irq_serial_len : !llvm.ptr -> i64
        layout.store %c, %blk, @percpu::@irq_serial_buf[%n] : i8, !llvm.ptr
        %nn = arith.addi %n, %c1 : i64
        layout.store %nn, %blk, @percpu::@irq_serial_len : i64, !llvm.ptr
        %cont = llvm.load %line#1 : !llvm.ptr -> i64
        %clear = arith.cmpi eq, %cont, %c0 : i64
        %ready = arith.andi %eol, %clear : i1
        %full = arith.cmpi uge, %nn, %icap : i64
        %go = arith.ori %ready, %full : i1
        scf.if %go {
          func.call @flush_irq(%blk) : (!llvm.ptr) -> ()
        }
      } else {
        %n = llvm.load %line#0 : !llvm.ptr -> i64
        %at = llvm.getelementptr %line#2[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %c, %at : i8, !llvm.ptr
        %nn = arith.addi %n, %c1 : i64
        llvm.store %nn, %line#0 : i64, !llvm.ptr
        %full = arith.cmpi uge, %nn, %line#3 : i64
        %go = arith.ori %eol, %full : i1
        scf.if %go {
          func.call @emit_log(%line#2, %nn) : (!llvm.ptr, i64) -> ()
          llvm.store %c0, %line#0 : i64, !llvm.ptr
          %partial = arith.xori %eol, %true : i1
          %cont = arith.extui %partial : i1 to i64
          llvm.store %cont, %line#1 : i64, !llvm.ptr
          %m = layout.load %blk, @percpu::@irq_serial_len : !llvm.ptr -> i64
          %held = arith.cmpi ne, %m, %c0 : i64
          %release = arith.andi %eol, %held : i1
          scf.if %release {
            func.call @flush_irq(%blk) : (!llvm.ptr) -> ()
          }
        }
      }
    }
    llvm.call @preempt_enable() : () -> ()
    native.irq_restore %fl
    llvm.call @preempt_enable() : () -> ()
    return
  }

  // Ends the calling task's unfinished line, if any, with a newline (task
  // exit, sched/task.mlir task_entry): the line is the task's own, so it
  // would otherwise be lost with the task.
  func.func @serial_task_done() {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cur = llvm.call @sched_current() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %cur, %null : !llvm.ptr
    scf.if %has {
      %l = layout.addr %cur, @task::@line : !llvm.ptr
      %n = layout.load %l, @serial_line::@len : !llvm.ptr -> i64
      %k = layout.load %l, @serial_line::@cont : !llvm.ptr -> i64
      %any = arith.ori %n, %k : i64
      %open = arith.cmpi ne, %any, %c0 : i64
      scf.if %open {
        %nl = arith.constant 10 : i8
        func.call @putc(%nl) : (i8) -> ()
      }
    }
    return
  }

  func.func @puts(%s: !llvm.ptr) {
    %zero = arith.constant 0 : i8
    %one = arith.constant 1 : i64
    %end = scf.while (%p = %s) : (!llvm.ptr) -> !llvm.ptr {
      %c = llvm.load %p : !llvm.ptr -> i8
      %more = arith.cmpi ne, %c, %zero : i8
      scf.condition(%more) %p : !llvm.ptr
    } do {
    ^bb0(%p: !llvm.ptr):
      %c = llvm.load %p : !llvm.ptr -> i8
      func.call @putc(%c) : (i8) -> ()
      %n = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
      scf.yield %n : !llvm.ptr
    }
    return
  }

  func.func @serial_out(%buf: !llvm.ptr, %n: i64) {
    %fl = native.irq_save
    func.call @emit(%buf, %n) : (!llvm.ptr, i64) -> ()
    native.irq_restore %fl
    return
  }

  // Panic output (the panicking CPU only, the others stopped): the first
  // call flushes everything printed so far (Panic in the header: rings,
  // held records, line buffers), then each call writes buf[0, n) straight
  // to the UART and the virtio console's emergency register.  It takes no
  // lock, so it works from any context, including one that interrupted a
  // holder of the console or hold lock.
  func.func @serial_panic_write(%buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gf = llvm.mlir.addressof @panic_flushed : !llvm.ptr
    %f = llvm.load %gf : !llvm.ptr -> i64
    %first = arith.cmpi eq, %f, %c0 : i64
    scf.if %first {
      llvm.store %c1, %gf : i64, !llvm.ptr
      func.call @panic_drain() : () -> ()
      %dir = arith.constant true
      func.call @hold_drain(%dir) : (i1) -> ()
      func.call @panic_lines() : () -> ()
    }
    func.call @write_bytes(%buf, %n) : (!llvm.ptr, i64) -> ()
    // -ENODEV / -EOPNOTSUPP: no console with emergency output.
    %e = llvm.call @cons_emerg_write(%buf, %n) : (!llvm.ptr, i64) -> i64
    return
  }

  // 16 hex digits, zero padded.
  func.func @puthex(%v: i64) {
    %d = llvm.mlir.addressof @hexdigits : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c15 = arith.constant 15 : i64
    %c4 = arith.constant 4 : i64
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %k = arith.subi %c15, %i : i64
      %sh = arith.muli %k, %c4 : i64
      %x = arith.shrui %v, %sh : i64
      %nib = arith.andi %x, %c15 : i64
      %p = llvm.getelementptr %d[%nib] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.load %p : !llvm.ptr -> i8
      func.call @putc(%c) : (i8) -> ()
    }
    return
  }

  // Unsigned decimal.
  func.func @putu64(%v: i64) {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %zero = arith.constant 0 : i64
    // Largest power of ten not above v (1 for v < 10).
    %top = scf.while (%p = %c1) : (i64) -> i64 {
      %q = arith.divui %v, %p : i64
      %more = arith.cmpi uge, %q, %c10 : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%p: i64):
      %n = arith.muli %p, %c10 : i64
      scf.yield %n : i64
    }
    %r = scf.while (%p = %top) : (i64) -> i64 {
      %more = arith.cmpi ne, %p, %zero : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%p: i64):
      %q = arith.divui %v, %p : i64
      %dgt = arith.remui %q, %c10 : i64
      %t = arith.trunci %dgt : i64 to i8
      %zc = arith.constant 48 : i8
      %c = arith.addi %t, %zc : i8
      func.call @putc(%c) : (i8) -> ()
      %n = arith.divui %p, %c10 : i64
      scf.yield %n : i64
    }
    return
  }
  //===-- receive -------------------------------------------------------===//

  func.func private @stat_add(%k: i64, %n: i64) {
    %g = llvm.mlir.addressof @rx_stat : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %n monotonic : !llvm.ptr, i64
    return
  }

  func.func @serial_rx_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %ok = arith.cmpi ult, %k, %c4 : i64
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @rx_stat : !llvm.ptr
      %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // True when the input queue takes another byte; otherwise the receive
  // interrupt is masked and held (header: flow control), unless the
  // reader freed a record meanwhile.
  func.func private @rx_room() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ier = arith.constant 1017 : i16
    %z8 = arith.constant 0 : i8
    %rda = arith.constant 1 : i8
    %room = llvm.call @input_room() : () -> i64
    %has = arith.cmpi sgt, %room, %c0 : i64
    %ok = scf.if %has -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      native.outb %ier, %z8
      %hp = llvm.mlir.addressof @rx_held : !llvm.ptr
      llvm.store %c1, %hp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.fence seq_cst
      %room2 = llvm.call @input_room() : () -> i64
      %has2 = arith.cmpi sgt, %room2, %c0 : i64
      scf.if %has2 {
        %x = llvm.cmpxchg %hp, %c1, %c0 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        // A lost exchange: serial_rx_resume unmasked it already.
        scf.if %won {
          native.outb %ier, %rda
        }
      }
      scf.yield %has2 : i1
    }
    return %ok : i1
  }

  func.func @serial_rx_resume() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ier = arith.constant 1017 : i16
    %rda = arith.constant 1 : i8
    llvm.fence seq_cst
    %hp = llvm.mlir.addressof @rx_held : !llvm.ptr
    %h = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %held = arith.cmpi ne, %h, %c0 : i64
    scf.if %held {
      %x = llvm.cmpxchg %hp, %c1, %c0 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        native.outb %ier, %rda
      }
    }
    return
  }

  // Moves received bytes to the input queue until the UART is empty or
  // the queue is full (then held); the count moved.
  func.func private @rx_drain() -> i64 {
    %lsr = arith.constant 1021 : i16
    %rbr = arith.constant 1016 : i16
    %dr = arith.constant 1 : i8
    %oe = arith.constant 2 : i8
    %z8 = arith.constant 0 : i8
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %uart = arith.constant 0 : i64
    %n = scf.while (%k = %c0) : (i64) -> i64 {
      %s = native.inb %lsr
      %o = arith.andi %s, %oe : i8
      %over = arith.cmpi ne, %o, %z8 : i8
      scf.if %over {
        func.call @stat_add(%c2, %c1) : (i64, i64) -> ()
      }
      %d = arith.andi %s, %dr : i8
      %ready0 = arith.cmpi ne, %d, %z8 : i8
      %ready = scf.if %ready0 -> (i1) {
        %r = func.call @rx_room() : () -> i1
        scf.yield %r : i1
      } else {
        scf.yield %ready0 : i1
      }
      scf.condition(%ready) %k : i64
    } do {
    ^bb0(%k2: i64):
      %b = native.inb %rbr
      %v = arith.extui %b : i8 to i64
      // Counted before it is queued: a reader that has the byte sees it.
      func.call @stat_add(%c1, %c1) : (i64, i64) -> ()
      llvm.call @input_push(%v, %uart) : (i64, i64) -> ()
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    return %n : i64
  }

  // RX interrupt (CPU 0, interrupts off); counted before any byte moves.  IIR is read to acknowledge the
  // interrupt identification; the data itself clears the condition.
  func.func private @rx_irq(%ctx: !llvm.ptr) {
    %iir = arith.constant 1018 : i16
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %id = native.inb %iir
    func.call @stat_add(%c0, %c1) : (i64, i64) -> ()
    %n = func.call @rx_drain() : () -> i64
    return
  }

  func.func @serial_rx_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cpu = arith.constant 0 : i64
    %vec = llvm.call @irq_vector_alloc(%cpu) : (i64) -> i64
    %bad = arith.cmpi slt, %vec, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %vec : i64
    } else {
      %fp = work.fn_addr @rx_irq
      %z = llvm.mlir.zero : !llvm.ptr
      %reg = llvm.call @irq_register(%cpu, %vec, %fp, %z) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %gsi = llvm.call @ioapic_route_isa(%c4, %cpu, %vec) : (i64, i64, i64) -> i64
      %fail = arith.cmpi slt, %gsi, %c0 : i64
      scf.if %fail {
        llvm.call @irq_vector_free(%cpu, %vec) : (i64, i64) -> ()
      } else {
        %g = llvm.mlir.addressof @rx_stat : !llvm.ptr
        %vp = llvm.getelementptr %g[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %vec, %vp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        // Bytes that arrived before the interrupt was routed, then IER.RDA.
        %fl = native.irq_save
        %n = func.call @rx_drain() : () -> i64
        %ier = arith.constant 1017 : i16
        %rda = arith.constant 1 : i8
        native.outb %ier, %rda
        native.irq_restore %fl
      }
      scf.yield %gsi : i64
    }
    return %r : i64
  }
}
