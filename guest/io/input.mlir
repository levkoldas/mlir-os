// Unified character input (spec §17.3): one ordered queue for every text
// source, so the shell reads typed characters without caring whether they
// came from the serial line or a keyboard.  Producers run in interrupt
// context: the 16550 receive interrupt (io/serial.mlir, source 0) and the
// UI layer's console text (io/ui.mlir, source 1: the UTF-8 of what the
// keyboards type while the console has the focus).  Characters keep their
// arrival order across sources; the queue carries bytes, and a character
// of several UTF-8 bytes enters it atomically (input_push_text: all its
// bytes, adjacent, or none).
//
// Queue: a lib/container/ring.mlir ring of 256 two-byte records
// {u8 byte, u8 source} (interrupt-safe): a full queue drops the new
// character (typed order is kept) and counts its bytes.  The serial line is flow-controlled instead of dropped: its
// receive interrupt stops at a full queue (input_room, io/serial.mlir)
// and every pop lets it resume (serial_rx_resume), so a pasted line
// longer than the queue arrives whole.  Producers serialize on a producer lock (spin_lock_irqsave), so
// the free space a producer sees can only grow until it has pushed.
// input_init sets the queue and the UI layer (ui_init) up before the first
// producer runs (serial_init).
// Every push signals a wait object.  There is one
// reader at a time: it re-arms the wait object, re-checks the queue and
// only then blocks (a push between the check and the block signals the
// re-armed object, so no wake-up is lost).  A timeout is a timer that
// signals the same object; after the block the reader cancels it or, when
// it already fired, waits for its callback to finish before the timer is
// reused.  A reader that cannot block (no task, interrupts off, preemption
// disabled, or this CPU's timer heap full) polls the queue until its
// deadline.
//
// API (errors are negative errno values):
//   input_init()                    once, before any other call
//   input_push(byte, source)        producers (interrupt-safe)
//   input_push_text(buf, n, source) -> i1   the n bytes of one character
//       atomically; false when the queue had no room for all of them
//   input_read_event(timeout_ns) -> source << 8 | byte
//       |-ETIMEDOUT|-EBUSY (another reader is active); timeout_ns < 0
//       waits forever, 0 only takes a queued byte
//   input_read_char(timeout_ns) -> byte|err      the same without source
//   input_dropped() -> bytes dropped on a full queue
//   input_room() -> records free in the queue (a lower bound for
//       producers holding no lock: only producers fill it)
// Push is O(n) for n bytes, pop O(1).
module {
  // @ring header (guest/layout/ring.mlir, 64 bytes) and its 256 slots.
  llvm.mlir.global internal @inq(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @inq_slots(dense<0> : tensor<256xi16>) {alignment = 64 : i64} : !llvm.array<256 x i16>
  // Reader state: active flag, wait object (zeroed = wait_init state),
  // timeout timer and its fired flag.
  llvm.mlir.global internal @inq_reader(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @inq_wait(dense<0> : tensor<4xi64>) {alignment = 64 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @inq_timer(dense<0> : tensor<6xi64>) {alignment = 64 : i64} : !llvm.array<6 x i64>
  llvm.mlir.global internal @inq_fired(0 : i64) {alignment = 8 : i64} : i64
  // Producer lock (spin_lock_irqsave).
  llvm.mlir.global internal @inq_plock(0 : i32) {alignment = 64 : i64} : i32
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @ui_init()
  func.func private @ring_init(!llvm.ptr, !llvm.ptr, i64, i64)
  func.func private @ring_push(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @ring_pop(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @ring_dropped(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @serial_rx_resume()
  llvm.func @sched_may_block() -> i1
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1

  func.func @input_init() {
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %r = llvm.mlir.addressof @inq : !llvm.ptr
    %slots = llvm.mlir.addressof @inq_slots : !llvm.ptr
    func.call @ring_init(%r, %slots, %c2, %c256) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    llvm.call @ui_init() : () -> ()
    return
  }

  func.func @input_push(%c: i64, %source: i64) {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %b = arith.trunci %c : i64 to i8
    llvm.store %b, %buf : i8, !llvm.ptr
    %ok = func.call @input_push_text(%buf, %c1, %source) : (!llvm.ptr, i64, i64) -> i1
    return
  }

  func.func @input_push_text(%buf: !llvm.ptr, %n: i64, %source: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %r = llvm.mlir.addressof @inq : !llvm.ptr
    %pl = llvm.mlir.addressof @inq_plock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%pl) : (!llvm.ptr) -> i64
    // Only producers move head, and they hold the producer lock; tail
    // only grows, so the room seen here is a lower bound.
    %head = layout.load %r, @ring::@head atomic monotonic : !llvm.ptr -> i64
    %tail = layout.load %r, @ring::@tail atomic monotonic : !llvm.ptr -> i64
    %mask = layout.load %r, @ring::@mask : !llvm.ptr -> i64
    %cap = arith.addi %mask, %c1 : i64
    %used = arith.subi %head, %tail : i64
    %room = arith.subi %cap, %used : i64
    %fits = arith.cmpi ule, %n, %room : i64
    scf.if %fits {
      %src = arith.andi %source, %c255 : i64
      %ss = arith.shli %src, %c8 : i64
      %rec = llvm.alloca %c1 x i16 {alignment = 2 : i64} : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %p : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %e = arith.ori %ss, %b : i64
        %e16 = arith.trunci %e : i64 to i16
        llvm.store %e16, %rec : i16, !llvm.ptr
        %ok = func.call @ring_push(%r, %rec) : (!llvm.ptr, !llvm.ptr) -> i1
      }
    } else {
      %dp = layout.addr %r, @ring::@dropped : !llvm.ptr
      %old = llvm.atomicrmw add %dp, %n monotonic : !llvm.ptr, i64
    }
    func.call @spin_unlock_irqrestore(%pl, %fl) : (!llvm.ptr, i64) -> ()
    %w = llvm.mlir.addressof @inq_wait : !llvm.ptr
    work.wake %w, %c0
    return %fits : i1
  }

  // The oldest entry (source << 8 | char), or -1 when the queue is empty.
  func.func private @pop() -> i64 {
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %rec = llvm.alloca %c1 x i16 {alignment = 2 : i64} : (i64) -> !llvm.ptr
    %r = llvm.mlir.addressof @inq : !llvm.ptr
    %got = func.call @ring_pop(%r, %rec) : (!llvm.ptr, !llvm.ptr) -> i1
    scf.if %got {
      llvm.call @serial_rx_resume() : () -> ()
    }
    %e16 = llvm.load %rec : !llvm.ptr -> i16
    %e = arith.extui %e16 : i16 to i64
    %v = arith.select %got, %e, %neg : i64
    return %v : i64
  }

  func.func private @timeout_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    work.wake %w, %c0
    %fp = llvm.mlir.addressof @inq_fired : !llvm.ptr
    llvm.store %c1, %fp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }


  // Sleeps until a push or the deadline (forever: INT64_MAX).  False when
  // it could not sleep (the caller then polls).
  func.func private @sleep_until(%deadline: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %forever = arith.constant 9223372036854775807 : i64
    %w = llvm.mlir.addressof @inq_wait : !llvm.ptr
    %t = llvm.mlir.addressof @inq_timer : !llvm.ptr
    %fp = llvm.mlir.addressof @inq_fired : !llvm.ptr
    %timed = arith.cmpi ne, %deadline, %forever : i64
    %armed = scf.if %timed -> (i1) {
      llvm.store %c0, %fp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %tfp = work.fn_addr @timeout_fire
      llvm.call @timer_init(%t, %tfp, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %ok = llvm.call @timer_add(%t, %deadline) : (!llvm.ptr, i64) -> i1
      scf.yield %ok : i1
    } else {
      scf.yield %true : i1
    }
    scf.if %armed {
      %v = work.wait %w
      scf.if %timed {
        %cancelled = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
        %fired = arith.xori %cancelled, %true : i1
        scf.if %fired {
          scf.while : () -> () {
            %f = llvm.load %fp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
            %pending = arith.cmpi eq, %f, %c0 : i64
            scf.condition(%pending)
          } do {
            native.pause
            scf.yield
          }
        }
      }
    }
    return %armed : i1
  }

  func.func @input_read_event(%timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %etimedout = arith.constant -110 : i64
    %ebusy = arith.constant -16 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %forever = arith.constant 9223372036854775807 : i64
    %rp = llvm.mlir.addressof @inq_reader : !llvm.ptr
    %claim = llvm.cmpxchg %rp, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %claim[1] : !llvm.struct<(i64, i1)>
    %r = scf.if %won -> (i64) {
      %now0 = llvm.call @monotonic_ns() : () -> i64
      %d0 = arith.addi %now0, %timeout : i64
      %neg = arith.cmpi slt, %timeout, %c0 : i64
      %ovf = arith.cmpi slt, %d0, %now0 : i64
      %inf = arith.ori %neg, %ovf : i1
      %deadline = arith.select %inf, %forever, %d0 : i64
      %w = llvm.mlir.addressof @inq_wait : !llvm.ptr
      %res = scf.while (%st = %pending) : (i64) -> i64 {
        %go = arith.cmpi eq, %st, %pending : i64
        scf.condition(%go) %st : i64
      } do {
      ^bb0(%st2: i64):
        %e = func.call @pop() : () -> i64
        %got = arith.cmpi sge, %e, %c0 : i64
        %nx = scf.if %got -> (i64) {
          scf.yield %e : i64
        } else {
          %now = llvm.call @monotonic_ns() : () -> i64
          %late = arith.cmpi sge, %now, %deadline : i64
          %v = scf.if %late -> (i64) {
            scf.yield %etimedout : i64
          } else {
            %blk = llvm.call @sched_may_block() : () -> i1
            %v2 = scf.if %blk -> (i64) {
              llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
              %e2 = func.call @pop() : () -> i64
              %got2 = arith.cmpi sge, %e2, %c0 : i64
              %v3 = scf.if %got2 -> (i64) {
                scf.yield %e2 : i64
              } else {
                %slept = func.call @sleep_until(%deadline) : (i64) -> i1
                scf.if %slept {
                } else {
                  native.pause
                }
                scf.yield %pending : i64
              }
              scf.yield %v3 : i64
            } else {
              native.pause
              scf.yield %pending : i64
            }
            scf.yield %v2 : i64
          }
          scf.yield %v : i64
        }
        scf.yield %nx : i64
      }
      llvm.store %c0, %rp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %res : i64
    } else {
      scf.yield %ebusy : i64
    }
    return %r : i64
  }

  func.func @input_read_char(%timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %e = func.call @input_read_event(%timeout) : (i64) -> i64
    %err = arith.cmpi slt, %e, %c0 : i64
    %ch = arith.andi %e, %c255 : i64
    %r = arith.select %err, %e, %ch : i64
    return %r : i64
  }

  func.func @input_room() -> i64 {
    %c1 = arith.constant 1 : i64
    %r = llvm.mlir.addressof @inq : !llvm.ptr
    %head = layout.load %r, @ring::@head atomic monotonic : !llvm.ptr -> i64
    %tail = layout.load %r, @ring::@tail atomic monotonic : !llvm.ptr -> i64
    %mask = layout.load %r, @ring::@mask : !llvm.ptr -> i64
    %cap = arith.addi %mask, %c1 : i64
    %used = arith.subi %head, %tail : i64
    %room = arith.subi %cap, %used : i64
    return %room : i64
  }

  func.func @input_dropped() -> i64 {
    %r = llvm.mlir.addressof @inq : !llvm.ptr
    %v = func.call @ring_dropped(%r) : (!llvm.ptr) -> i64
    return %v : i64
  }
}
