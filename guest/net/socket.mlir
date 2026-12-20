// TCP socket API (spec §10.1, §11.2): blocking calls over the connection
// operations of net/tcp_conn.mlir.  A socket is its TCB; calls return the
// socket (as a non-negative i64) or a negative errno.
//
// Blocking.  A call parks on the connection's wait objects
// (sched/wait.mlir): the object is re-armed, the condition re-checked and
// the caller suspends until the TCP input path or the TCP task signals it.
// An untimed wait is the `work.wait` suspension point (stackful callers
// block their task; a `work.continuation` caller keeps only the values live
// across it); a timed wait uses net_timed_wait, which the work dialect has
// no deadline form for.  Timeouts: 0 polls
// (-EAGAIN when it would block), < 0 waits forever, > 0 is a relative
// timeout in ns (-ETIMEDOUT).  One receiver, one sender and one acceptor
// may block on a socket at a time.  The calls that never block
// (tcp_listen, tcp_accept_queues, tcp_recv_consume, tcp_recv_oob,
// tcp_urgent_mark, tcp_shutdown, tcp_close, tcp_setopt, tcp_peer,
// tcp_info) are net/tcp_conn.mlir's connection operations themselves.
//
//   tcp_listen(a16|null, port, backlog) -> sock|-EINVAL|-EADDRINUSE|-ENOMEM
//   tcp_accept(listener, q, timeout_ns) -> sock|-EAGAIN|-ETIMEDOUT|-EINVAL
//       q >= 0: one acceptor per accept sub-queue: sub-queue q first, then
//       the others, sleeping on sub-queue q's wait object (woken only by
//       children joining there), so per-CPU acceptors do not all wake per
//       connection; q = -1: any task, this CPU's sub-queue first, sleeping
//       on the listener's wait object
//   tcp_accept_queues(listener) -> n   accept sub-queues (one per CPU at
//       listen time, net/tcp_conn.mlir)
//   tcp_connect(a16, port, timeout_ns) -> sock|-ECONNREFUSED|-ETIMEDOUT|
//       -ECONNRESET|-EADDRNOTAVAIL|-ENOMEM   (the half-open connection is
//       aborted on failure)
//   tcp_send(sock, buf, len, timeout_ns) -> bytes queued (len unless the
//       timeout or an error cut it short) | -EPIPE|-ECONNRESET|-ETIMEDOUT|
//       -EAGAIN
//   tcp_send_urgent(sock, buf, len, timeout_ns) -> as tcp_send, and the
//       urgent pointer marks the end of the queued data (RFC 9293 §3.8.5;
//       BSD send(MSG_OOB): the last byte is the urgent byte) | -EINVAL
//       for len < 1
//   tcp_recv(sock, buf, cap, timeout_ns) -> n > 0 | 0 end of stream | err
//       (a read never crosses the urgent mark)
//   tcp_recv_view(sock, sg, timeout_ns) -> n > 0 | 0 | err   zero-copy
//       receive, blocking like tcp_recv: the n readable bytes stay in the
//       connection's receive ring and sg (two @sg elements,
//       guest/layout/sg.mlir) receives them in place, one piece or two
//       when they wrap the ring; nothing moves until tcp_recv_consume
//   tcp_recv_consume(sock, n)         releases the first n bytes of the
//       last view (n <= its length): they become receive window again,
//       with a window update to the peer when it has grown enough.  The
//       view stays valid until then (arriving data only lands beyond it);
//       one view per socket at a time.  The parse-in-place receive of
//       Linux TCP_ZEROCOPY_RECEIVE and the IX / Arrakis zero-copy APIs
//       (net/tcp_rbuf.mlir); O(1) per call, no copy
//   tcp_recv_oob(sock, buf) -> 1 (the out-of-band byte in buf[0], once)
//       | -EAGAIN (urgent pointer known, byte not yet here) | -EINVAL
//       (OOBINLINE, none, or already read) | 0 (stream ended); never blocks
//   tcp_urgent_mark(sock) -> bytes readable before the urgent mark (0: at
//       the mark) | -ENODATA (no mark ahead)
//   tcp_shutdown(sock, how) -> 0|-ENOTCONN|-EINVAL  (0 read, 1 write, 2 both)
//   tcp_close(sock)                   graceful close; the socket is freed
//       once the connection finishes (RST when unread data remains)
//   tcp_setopt(sock, opt, val) -> 0|-EINVAL   1 NODELAY, 2 keepalive idle
//       ms (0 off), 3 TLS transport timeout ns (default -1 = forever),
//       4 OOBINLINE (urgent byte read in line; default out of band),
//       5 congestion controller id (net/cc.mlir cc_by_name; the system
//       default cc_default otherwise; switchable mid-connection)
//   tcp_peer(sock, out16|null) -> remote port
//   tcp_info(sock, out[TCP_INFO_WORDS]) see tcp_info in net/tcp_conn.mlir
//   tcp_tls_send(sock, buf, len), tcp_tls_recv(sock, buf, cap)
//       transport functions for tls_conn_new (net/tls/conn.mlir), using
//       the socket's TLS transport timeout
module {
  llvm.func @tcpi_connect(!llvm.ptr, i64) -> i64
  llvm.func @tcpi_accept_pop(!llvm.ptr, i64) -> i64
  llvm.func @tcpi_accept_wait(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tcpi_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tcpi_read_view(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcpi_write(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcpi_state(!llvm.ptr) -> i64
  llvm.func @tcpi_error(!llvm.ptr) -> i64
  llvm.func @tcpi_wait(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tcpi_iotimeout(!llvm.ptr) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @monotonic_ns() -> i64

  // Absolute deadline of a timeout (< 0 forever, 0 poll).
  func.func private @deadline(%timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %timed = arith.cmpi sgt, %timeout, %c0 : i64
    %d = scf.if %timed -> (i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %now, %timeout : i64
      scf.yield %end : i64
    } else {
      scf.yield %c0 : i64
    }
    return %d : i64
  }

  // Parks on w until signalled; false once the deadline has passed.
  func.func private @park(%w: !llvm.ptr, %timeout: i64, %dl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %forever = arith.cmpi slt, %timeout, %c0 : i64
    %r = scf.if %forever -> (i1) {
      %v = work.wait %w
      %true = arith.constant true
      scf.yield %true : i1
    } else {
      %now = llvm.call @monotonic_ns() : () -> i64
      %left = arith.cmpi slt, %now, %dl : i64
      %x = scf.if %left -> (i1) {
        %woke = llvm.call @net_timed_wait(%w, %dl) : (!llvm.ptr, i64) -> i1
        scf.yield %woke : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      scf.yield %x : i1
    }
    return %r : i1
  }

  // q >= 0: the acceptor of sub-queue q (sleeps on its wait object);
  // q = -1: any acceptor (sleeps on the listener's, this CPU's sub-queue
  // first).
  func.func @tcp_accept(%l: !llvm.ptr, %q: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %one = arith.cmpi sge, %q, %c0 : i64
    %w = scf.if %one -> (!llvm.ptr) {
      %x = llvm.call @tcpi_accept_wait(%l, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      %x = llvm.call @tcpi_wait(%l, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %r = func.call @accept_on(%l, %w, %q, %timeout) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Accept loop: pops from sub-queue home first (-1: this CPU's) and
  // sleeps on w between attempts.
  func.func private @accept_on(%l: !llvm.ptr, %w: !llvm.ptr, %home: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %etimedout = arith.constant -110 : i64
    %dl = func.call @deadline(%timeout) : (i64) -> i64
    %poll = arith.cmpi eq, %timeout, %c0 : i64
    // (result, done)
    %r:2 = scf.while (%res = %c0, %done = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi eq, %done, %c0 : i64
      scf.condition(%more) %res, %done : i64, i64
    } do {
    ^bb0(%res: i64, %done: i64):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %x = llvm.call @tcpi_accept_pop(%l, %home) : (!llvm.ptr, i64) -> i64
      %got = arith.cmpi ne, %x, %c0 : i64
      %o:2 = scf.if %got -> (i64, i64) {
        scf.yield %x, %c1 : i64, i64
      } else {
        %p:2 = scf.if %poll -> (i64, i64) {
          scf.yield %eagain, %c1 : i64, i64
        } else {
          %woke = func.call @park(%w, %timeout, %dl) : (!llvm.ptr, i64, i64) -> i1
          %v = arith.select %woke, %c0, %etimedout : i64
          %d = arith.select %woke, %c0, %c1 : i64
          scf.yield %v, %d : i64, i64
        }
        scf.yield %p#0, %p#1 : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0 : i64
  }

  func.func @tcp_connect(%a: !llvm.ptr, %port: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %eagain = arith.constant -11 : i64
    %etimedout = arith.constant -110 : i64
    %erefused = arith.constant -111 : i64
    %ti = llvm.call @tcpi_connect(%a, %port) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %ti, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %ti : i64
    } else {
      %t = llvm.inttoptr %ti : i64 to !llvm.ptr
      %w = llvm.call @tcpi_wait(%t, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %dl = func.call @deadline(%timeout) : (i64) -> i64
      %poll = arith.cmpi eq, %timeout, %c0 : i64
      %res:2 = scf.while (%v = %c0, %done = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi eq, %done, %c0 : i64
        scf.condition(%more) %v, %done : i64, i64
      } do {
      ^bb0(%v: i64, %done: i64):
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
        %st = llvm.call @tcpi_state(%t) : (!llvm.ptr) -> i64
        %closed = arith.cmpi eq, %st, %c0 : i64
        %opening0 = arith.cmpi eq, %st, %c2 : i64
        %opening1 = arith.cmpi eq, %st, %c3 : i64
        %opening = arith.ori %opening0, %opening1 : i1
        %o:2 = scf.if %closed -> (i64, i64) {
          %e = llvm.call @tcpi_error(%t) : (!llvm.ptr) -> i64
          %has = arith.cmpi ne, %e, %c0 : i64
          %ee = arith.select %has, %e, %erefused : i64
          scf.yield %ee, %c1 : i64, i64
        } else {
          %p:2 = scf.if %opening -> (i64, i64) {
            %q:2 = scf.if %poll -> (i64, i64) {
              scf.yield %eagain, %c1 : i64, i64
            } else {
              %woke = func.call @park(%w, %timeout, %dl) : (!llvm.ptr, i64, i64) -> i1
              %x = arith.select %woke, %c0, %etimedout : i64
              %d = arith.select %woke, %c0, %c1 : i64
              scf.yield %x, %d : i64, i64
            }
            scf.yield %q#0, %q#1 : i64, i64
          } else {
            scf.yield %ti, %c1 : i64, i64
          }
          scf.yield %p#0, %p#1 : i64, i64
        }
        scf.yield %o#0, %o#1 : i64, i64
      }
      %failed = arith.cmpi slt, %res#0, %c0 : i64
      scf.if %failed {
        llvm.call @tcp_close(%t) : (!llvm.ptr) -> ()
      }
      scf.yield %res#0 : i64
    }
    return %r : i64
  }

  func.func @tcp_send(%t: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @send_impl(%t, %buf, %len, %timeout, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @tcp_send_urgent(%t: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %bad = arith.cmpi slt, %len, %c1 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %n = func.call @send_impl(%t, %buf, %len, %timeout, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      // Cut short after queuing some data: the mark goes to the end of
      // what was queued (as BSD does).
      %pos = arith.cmpi sgt, %n, %c0 : i64
      %short = arith.cmpi slt, %n, %len : i64
      %partial = arith.andi %pos, %short : i1
      scf.if %partial {
        %m = llvm.call @tcpi_write(%t, %buf, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      }
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Queues buf, blocking for buffer space; urg marks the end as urgent.
  func.func private @send_impl(%t: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %timeout: i64, %urg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %etimedout = arith.constant -110 : i64
    %w = llvm.call @tcpi_wait(%t, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %dl = func.call @deadline(%timeout) : (i64) -> i64
    %poll = arith.cmpi eq, %timeout, %c0 : i64
    // (bytes queued, error, done)
    %r:3 = scf.while (%sent = %c0, %err = %c0, %done = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %all = arith.cmpi sge, %sent, %len : i64
      %fin = arith.cmpi ne, %done, %c0 : i64
      %stop = arith.ori %all, %fin : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      scf.condition(%more) %sent, %err, %done : i64, i64, i64
    } do {
    ^bb0(%sent: i64, %err: i64, %done: i64):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %p = llvm.getelementptr %buf[%sent] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %len, %sent : i64
      %n = llvm.call @tcpi_write(%t, %p, %left, %urg) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %progress = arith.cmpi sgt, %n, %c0 : i64
      %again = arith.cmpi eq, %n, %eagain : i64
      %zero = arith.cmpi eq, %n, %c0 : i64
      %blocked = arith.ori %again, %zero : i1
      %o:3 = scf.if %progress -> (i64, i64, i64) {
        %s1 = arith.addi %sent, %n : i64
        scf.yield %s1, %c0, %c0 : i64, i64, i64
      } else {
        %q:3 = scf.if %blocked -> (i64, i64, i64) {
          %x:3 = scf.if %poll -> (i64, i64, i64) {
            scf.yield %sent, %eagain, %c1 : i64, i64, i64
          } else {
            %woke = func.call @park(%w, %timeout, %dl) : (!llvm.ptr, i64, i64) -> i1
            %e = arith.select %woke, %c0, %etimedout : i64
            %d = arith.select %woke, %c0, %c1 : i64
            scf.yield %sent, %e, %d : i64, i64, i64
          }
          scf.yield %x#0, %x#1, %x#2 : i64, i64, i64
        } else {
          scf.yield %sent, %n, %c1 : i64, i64, i64
        }
        scf.yield %q#0, %q#1, %q#2 : i64, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
    }
    %some = arith.cmpi sgt, %r#0, %c0 : i64
    %res = arith.select %some, %r#0, %r#1 : i64
    return %res : i64
  }

  // The blocking receive loop of tcp_recv (copy into buf) and
  // tcp_recv_view (buf null: a view into sg).
  func.func private @recv_impl(%t: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %sg: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %etimedout = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %view = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %w = llvm.call @tcpi_wait(%t, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %dl = func.call @deadline(%timeout) : (i64) -> i64
    %poll = arith.cmpi eq, %timeout, %c0 : i64
    %r:2 = scf.while (%res = %c0, %done = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi eq, %done, %c0 : i64
      scf.condition(%more) %res, %done : i64, i64
    } do {
    ^bb0(%res: i64, %done: i64):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %n = scf.if %view -> (i64) {
        %v = llvm.call @tcpi_read_view(%t, %sg) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        %v = llvm.call @tcpi_read(%t, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      %again = arith.cmpi eq, %n, %eagain : i64
      %o:2 = scf.if %again -> (i64, i64) {
        %p:2 = scf.if %poll -> (i64, i64) {
          scf.yield %eagain, %c1 : i64, i64
        } else {
          %woke = func.call @park(%w, %timeout, %dl) : (!llvm.ptr, i64, i64) -> i1
          %v = arith.select %woke, %c0, %etimedout : i64
          %d = arith.select %woke, %c0, %c1 : i64
          scf.yield %v, %d : i64, i64
        }
        scf.yield %p#0, %p#1 : i64, i64
      } else {
        scf.yield %n, %c1 : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0 : i64
  }

  func.func @tcp_recv(%t: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %timeout: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @recv_impl(%t, %buf, %cap, %null, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @tcp_recv_view(%t: !llvm.ptr, %sg: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @recv_impl(%t, %null, %c0, %sg, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @tcp_tls_send(%t: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %to = llvm.call @tcpi_iotimeout(%t) : (!llvm.ptr) -> i64
    %r = func.call @tcp_send(%t, %buf, %len, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @tcp_tls_recv(%t: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %to = llvm.call @tcpi_iotimeout(%t) : (!llvm.ptr) -> i64
    %r = func.call @tcp_recv(%t, %buf, %cap, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
}
