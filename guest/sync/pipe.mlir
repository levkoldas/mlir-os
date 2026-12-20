// Pipe between one writer task and one reader task (shell pipelines and
// completion streams, spec §17.2: a bounded queue where stages run
// concurrently), carrying bytes or typed records.
//
// A single-producer single-consumer ring (Lamport 1983): the writer owns
// `head`, the reader owns `tail`, each publishes its index with a release
// store and reads the other's with an acquire load, so the ring needs no
// lock.  Blocking uses two wait objects (sched/wait.mlir): `readable`
// (signalled after every write and on writer close) and `writable`
// (signalled after every read and on reader close).  A side that finds the
// ring empty/full re-arms its own object, re-checks, and only then blocks:
// a signal between the check and the block lands on the re-armed object, so
// no wake-up is lost.  Each object has a single waiter (its owning side).
//
// Closing: the writer's close is the reader's EOF (after the buffered
// bytes); the reader's close makes further writes fail with -EPIPE.
// Cancelling (a third party, e.g. job cancellation) wakes both sides and
// makes every later read and write fail with -ECANCELED.  The pipe holds a
// reference count, 2 at creation (one per side, dropped by its close);
// pipe_retain adds one for a third holder (pipe_release drops it), and the
// last drop frees the pipe.
//
// Records (spec §17.2 typed pipes): a u64 header, type (@REC_*, guest/
// layout/pipe.mlir) in the low byte and payload length above it, then the
// payload.  One writer frames records whole, so the reader sees them in
// order and intact; a reader that only wants bytes is not mixed with a
// record writer on the same pipe.
//
// Layout: @pipe (guest/layout/pipe.mlir, 112 B).
//
// API (errors negative errno):
//   pipe_create(cap) -> pipe | null   cap rounded up to a power of two >= 16
//   pipe_write(p, buf, n) -> n | -EPIPE | -ECANCELED   blocks while full
//   pipe_read(p, buf, max) -> 1..max | 0 at end of stream | -ECANCELED
//       blocks while empty
//   pipe_close_write(p), pipe_close_read(p)
//   pipe_cancel(p)                       wake both sides, fail later calls
//   pipe_retain(p), pipe_release(p)      an extra reference
//   pipe_put(p, type, data, n) -> 0 | -EPIPE | -ECANCELED   one record
//   pipe_get(p, buf, cap, len_out) -> type | 0 at end of stream |
//       -EMSGSIZE (payload over cap, skipped) | -EIO (stream ends inside a
//       record) | -ECANCELED
// Every byte is copied once in and once out: O(n) per transfer.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)

  func.func private @flags(%p: !llvm.ptr) -> i64 {
    %v = layout.load %p, @pipe::@flags atomic acquire : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @readable(%p: !llvm.ptr) -> !llvm.ptr {
    %q = layout.addr %p, @pipe::@readable : !llvm.ptr
    return %q : !llvm.ptr
  }
  func.func private @writable(%p: !llvm.ptr) -> !llvm.ptr {
    %q = layout.addr %p, @pipe::@writable : !llvm.ptr
    return %q : !llvm.ptr
  }

  func.func @pipe_create(%cap0: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c112 = layout.size @pipe
    %null = llvm.mlir.zero : !llvm.ptr
    %want = arith.maxui %cap0, %c16 : i64
    %cap = scf.while (%c = %c16) : (i64) -> i64 {
      %small = arith.cmpi ult, %c, %want : i64
      scf.condition(%small) %c : i64
    } do {
    ^bb0(%c2x: i64):
      %d = arith.shli %c2x, %c1 : i64
      scf.yield %d : i64
    }
    %p = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %pok = llvm.icmp "ne" %p, %null : !llvm.ptr
    %r = scf.if %pok -> (!llvm.ptr) {
      %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %bok = llvm.icmp "ne" %buf, %null : !llvm.ptr
      %r2 = scf.if %bok -> (!llvm.ptr) {
        layout.store %cap, %p, @pipe::@cap : i64, !llvm.ptr
        layout.store %buf, %p, @pipe::@buf : !llvm.ptr, !llvm.ptr
        layout.store %c2, %p, @pipe::@refs : i64, !llvm.ptr
        %rw = func.call @readable(%p) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @wait_init(%rw) : (!llvm.ptr) -> ()
        %ww = func.call @writable(%p) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @wait_init(%ww) : (!llvm.ptr) -> ()
        scf.yield %p : !llvm.ptr
      } else {
        llvm.call @free(%p) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Copies n bytes between the ring (at logical index idx) and mem; `in`
  // selects mem -> ring.  The span wraps at most once.
  func.func private @ring_copy(%p: !llvm.ptr, %idx: i64, %mem: !llvm.ptr, %n: i64, %in: i1) {
    %c1 = arith.constant 1 : i64
    %cap = layout.load %p, @pipe::@cap : !llvm.ptr -> i64
    %buf = layout.load %p, @pipe::@buf : !llvm.ptr -> !llvm.ptr
    %mask = arith.subi %cap, %c1 : i64
    %off = arith.andi %idx, %mask : i64
    %room = arith.subi %cap, %off : i64
    %first = arith.minui %n, %room : i64
    %rest = arith.subi %n, %first : i64
    %ring = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mem2 = llvm.getelementptr %mem[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.if %in {
      %a = llvm.call @memcpy(%ring, %mem, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %b = llvm.call @memcpy(%buf, %mem2, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      %a = llvm.call @memcpy(%mem, %ring, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %b = llvm.call @memcpy(%mem2, %buf, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  func.func @pipe_write(%p: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %epipe0 = arith.constant -32 : i64
    %ecanceled = arith.constant -125 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %more = arith.constant -1 : i64
    %t = arith.constant true
    %cap = layout.load %p, @pipe::@cap : !llvm.ptr -> i64
    %ww = func.call @writable(%p) : (!llvm.ptr) -> !llvm.ptr
    %rw = func.call @readable(%p) : (!llvm.ptr) -> !llvm.ptr
    // (bytes done, result once finished; -1 while running)
    %res:2 = scf.while (%done = %c0, %r = %more) : (i64, i64) -> (i64, i64) {
      %running = arith.cmpi eq, %r, %more : i64
      scf.condition(%running) %done, %r : i64, i64
    } do {
    ^bb0(%d: i64, %r0: i64):
      %fl = func.call @flags(%p) : (!llvm.ptr) -> i64
      // Reader closed or pipe cancelled.
      %rc = arith.andi %fl, %c6 : i64
      %gone = arith.cmpi ne, %rc, %c0 : i64
      %cx = arith.andi %fl, %c4 : i64
      %cancelled = arith.cmpi ne, %cx, %c0 : i64
      %epipe = arith.select %cancelled, %ecanceled, %epipe0 : i64
      %fin = arith.cmpi uge, %d, %n : i64
      %out:2 = scf.if %gone -> (i64, i64) {
        scf.yield %d, %epipe : i64, i64
      } else {
        %out2:2 = scf.if %fin -> (i64, i64) {
          scf.yield %d, %n : i64, i64
        } else {
          %head = layout.load %p, @pipe::@head atomic acquire : !llvm.ptr -> i64
          %tail = layout.load %p, @pipe::@tail atomic acquire : !llvm.ptr -> i64
          %used = arith.subi %head, %tail : i64
          %space = arith.subi %cap, %used : i64
          %full = arith.cmpi eq, %space, %c0 : i64
          %step = scf.if %full -> (i64) {
            llvm.call @wait_reset(%ww) : (!llvm.ptr) -> ()
            %tail2 = layout.load %p, @pipe::@tail atomic acquire : !llvm.ptr -> i64
            %fl2 = func.call @flags(%p) : (!llvm.ptr) -> i64
            %rc2 = arith.andi %fl2, %c6 : i64
            %open = arith.cmpi eq, %rc2, %c0 : i64
            %still = arith.cmpi eq, %tail2, %tail : i64
            %sleep = arith.andi %open, %still : i1
            scf.if %sleep {
              %w = work.wait %ww
            }
            scf.yield %c0 : i64
          } else {
            %left = arith.subi %n, %d : i64
            %k = arith.minui %left, %space : i64
            %from = llvm.getelementptr %src[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            func.call @ring_copy(%p, %head, %from, %k, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
            %h2 = arith.addi %head, %k : i64
            layout.store %h2, %p, @pipe::@head atomic release : i64, !llvm.ptr
            work.wake %rw, %c1
            scf.yield %k : i64
          }
          %d2 = arith.addi %d, %step : i64
          scf.yield %d2, %more : i64, i64
        }
        scf.yield %out2#0, %out2#1 : i64, i64
      }
      scf.yield %out#0, %out#1 : i64, i64
    }
    return %res#1 : i64
  }

  func.func @pipe_read(%p: !llvm.ptr, %dst: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %more = arith.constant -1 : i64
    %ecanceled = arith.constant -125 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %f = arith.constant false
    %ww = func.call @writable(%p) : (!llvm.ptr) -> !llvm.ptr
    %rw = func.call @readable(%p) : (!llvm.ptr) -> !llvm.ptr
    %res = scf.while (%r = %more) : (i64) -> i64 {
      %running = arith.cmpi eq, %r, %more : i64
      scf.condition(%running) %r : i64
    } do {
    ^bb0(%r0: i64):
      // Flags before head: a writer that closed after its last write has
      // published that write by the time its close is visible.
      %fl = func.call @flags(%p) : (!llvm.ptr) -> i64
      %wc = arith.andi %fl, %c1 : i64
      %closed = arith.cmpi ne, %wc, %c0 : i64
      %cx = arith.andi %fl, %c4 : i64
      %cancelled = arith.cmpi ne, %cx, %c0 : i64
      %tail = layout.load %p, @pipe::@tail atomic acquire : !llvm.ptr -> i64
      %head = layout.load %p, @pipe::@head atomic acquire : !llvm.ptr -> i64
      %avail = arith.subi %head, %tail : i64
      %has = arith.cmpi ne, %avail, %c0 : i64
      %v = scf.if %cancelled -> (i64) {
        scf.yield %ecanceled : i64
      } else {
      %v1 = scf.if %has -> (i64) {
        %k = arith.minui %avail, %max : i64
        func.call @ring_copy(%p, %tail, %dst, %k, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
        %t2 = arith.addi %tail, %k : i64
        layout.store %t2, %p, @pipe::@tail atomic release : i64, !llvm.ptr
        work.wake %ww, %c1
        scf.yield %k : i64
      } else {
        %v2 = scf.if %closed -> (i64) {
          scf.yield %c0 : i64
        } else {
          llvm.call @wait_reset(%rw) : (!llvm.ptr) -> ()
          %fl2 = func.call @flags(%p) : (!llvm.ptr) -> i64
          %wc2 = arith.andi %fl2, %c5 : i64
          %open = arith.cmpi eq, %wc2, %c0 : i64
          %head2 = layout.load %p, @pipe::@head atomic acquire : !llvm.ptr -> i64
          %still = arith.cmpi eq, %head2, %tail : i64
          %sleep = arith.andi %open, %still : i1
          scf.if %sleep {
            %w = work.wait %rw
          }
          scf.yield %more : i64
        }
        scf.yield %v2 : i64
      }
      scf.yield %v1 : i64
      }
      scf.yield %v : i64
    }
    return %res : i64
  }

  // Drops one reference; the last one frees the ring and the pipe.
  func.func private @unref(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %refp = layout.addr %p, @pipe::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %refp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %buf = layout.load %p, @pipe::@buf : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @close_side(%p: !llvm.ptr, %bit: i64, %peer: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %fp = layout.addr %p, @pipe::@flags : !llvm.ptr
    %o = llvm.atomicrmw _or %fp, %bit acq_rel : !llvm.ptr, i64
    work.wake %peer, %c1
    func.call @unref(%p) : (!llvm.ptr) -> ()
    return
  }

  func.func @pipe_close_write(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rw = func.call @readable(%p) : (!llvm.ptr) -> !llvm.ptr
    func.call @close_side(%p, %c1, %rw) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    return
  }

  func.func @pipe_close_read(%p: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %ww = func.call @writable(%p) : (!llvm.ptr) -> !llvm.ptr
    func.call @close_side(%p, %c2, %ww) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    return
  }

  func.func @pipe_cancel(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %fp = layout.addr %p, @pipe::@flags : !llvm.ptr
    %o = llvm.atomicrmw _or %fp, %c4 acq_rel : !llvm.ptr, i64
    %rw = func.call @readable(%p) : (!llvm.ptr) -> !llvm.ptr
    %ww = func.call @writable(%p) : (!llvm.ptr) -> !llvm.ptr
    work.wake %rw, %c1
    work.wake %ww, %c1
    return
  }

  func.func @pipe_retain(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %refp = layout.addr %p, @pipe::@refs : !llvm.ptr
    %old = llvm.atomicrmw add %refp, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func @pipe_release(%p: !llvm.ptr) {
    func.call @unref(%p) : (!llvm.ptr) -> ()
    return
  }

  //===-- records --------------------------------------------------------------===//

  func.func @pipe_put(%p: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %len = arith.shli %n, %c8 : i64
    %h = arith.ori %len, %type : i64
    llvm.store %h, %hp : i64, !llvm.ptr
    %w = func.call @pipe_write(%p, %hp, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %w, %c0 : i64
    cf.cond_br %bad, ^ret(%w : i64), ^body
  ^body:
    %some = arith.cmpi ne, %n, %c0 : i64
    cf.cond_br %some, ^payload, ^ret(%c0 : i64)
  ^payload:
    %w2 = func.call @pipe_write(%p, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad2 = arith.cmpi slt, %w2, %c0 : i64
    %r = arith.select %bad2, %w2, %c0 : i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Reads exactly n bytes: n, fewer at end of stream, or an error.
  func.func private @read_full(%p: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %more = arith.constant -1 : i64
    %res:2 = scf.while (%got = %c0, %r = %more) : (i64, i64) -> (i64, i64) {
      %running = arith.cmpi eq, %r, %more : i64
      scf.condition(%running) %got, %r : i64, i64
    } do {
    ^bb0(%g: i64, %r0: i64):
      %done = arith.cmpi uge, %g, %n : i64
      %o:2 = scf.if %done -> (i64, i64) {
        scf.yield %g, %g : i64, i64
      } else {
        %at = llvm.getelementptr %dst[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %n, %g : i64
        %k = func.call @pipe_read(%p, %at, %left) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %err = arith.cmpi slt, %k, %c0 : i64
        %eof = arith.cmpi eq, %k, %c0 : i64
        %g2 = arith.addi %g, %k : i64
        %r1 = arith.select %eof, %g, %more : i64
        %r2 = arith.select %err, %k, %r1 : i64
        scf.yield %g2, %r2 : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %res#1 : i64
  }

  func.func @pipe_get(%p: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %len_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %eio = arith.constant -5 : i64
    %emsgsize = arith.constant -90 : i64
    %c64 = arith.constant 64 : i64
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %scratch = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %k = func.call @read_full(%p, %hp, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %err = arith.cmpi slt, %k, %c0 : i64
    cf.cond_br %err, ^ret(%k : i64), ^hdr
  ^hdr:
    %end = arith.cmpi eq, %k, %c0 : i64
    %partial = arith.cmpi ne, %k, %c8 : i64
    cf.cond_br %end, ^ret(%c0 : i64), ^whole
  ^whole:
    cf.cond_br %partial, ^ret(%eio : i64), ^parse
  ^parse:
    %h = llvm.load %hp : !llvm.ptr -> i64
    %type = arith.andi %h, %c255 : i64
    %n = arith.shrui %h, %c8 : i64
    %fits = arith.cmpi ule, %n, %cap : i64
    cf.cond_br %fits, ^payload, ^skip
  ^payload:
    %got = func.call @read_full(%p, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %got, %c0 : i64
    %short = arith.cmpi ne, %got, %n : i64
    llvm.store %n, %len_out : i64, !llvm.ptr
    %r1 = arith.select %short, %eio, %type : i64
    %r2 = arith.select %bad, %got, %r1 : i64
    cf.br ^ret(%r2 : i64)
  ^skip:
    // Drain the payload in pieces through buf, or through a stack buffer
    // when buf holds fewer than 64 bytes (a zero cap included).  The end
    // of the stream inside the record is -EIO and an error is passed on,
    // as when the record is read whole.
    %small = arith.cmpi ult, %cap, %c64 : i64
    %sbuf = arith.select %small, %scratch, %buf : !llvm.ptr
    %scap = arith.select %small, %c64, %cap : i64
    %sk:2 = scf.while (%l = %n, %e = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sgt, %l, %c0 : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %more, %clean : i1
      scf.condition(%go) %l, %e : i64, i64
    } do {
    ^bb0(%l2: i64, %e2: i64):
      %want = arith.minui %l2, %scap : i64
      %g = func.call @read_full(%p, %sbuf, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %gerr = arith.cmpi slt, %g, %c0 : i64
      %cut = arith.cmpi ne, %g, %want : i64
      %e3 = arith.select %cut, %eio, %c0 : i64
      %e4 = arith.select %gerr, %g, %e3 : i64
      %l3 = arith.subi %l2, %want : i64
      scf.yield %l3, %e4 : i64, i64
    }
    %failed = arith.cmpi ne, %sk#1, %c0 : i64
    %sr = arith.select %failed, %sk#1, %emsgsize : i64
    cf.br ^ret(%sr : i64)
  ^ret(%v: i64):
    return %v : i64
  }
}
