// Shell helpers shared by guest tests that run command lines through shell
// sessions (apps/shell.mlir sh_session_*).  O(output) each.
//
//   t_sh_run(line) -> status
//       runs the NUL-terminated line in a SCRIPT session printing on the
//       console (a fresh session per line)
//   t_sh_capture(line, out, cap) -> (status, output length)
//       runs the NUL-terminated line in a fresh SCRIPT session whose sink
//       is a 64 KiB pipe; copies at most cap bytes of its text to out
//   t_sh_expect(line, status, expect) -> i1
//       the line exits with status and prints exactly the NUL-terminated
//       expect; otherwise prints "shell test: <line>" and the output
//   t_sh_expect_usage(line, usage) -> i1
//       the line exits with status 2 and prints exactly the usage line
//       usage (@sh_usage_<name>) and a newline
//   t_sh_open(kind) -> handle | null
//       a session of kind (SH_SESSION_WINDOW or _SCRIPT) with a 64 KiB
//       pipe sink, kept across lines (its jobs, numbers, history)
//   t_sh_in(h, line, out, cap) -> (status, output length)
//       drops the session text that arrived since the last call (job
//       notices), runs the line and copies its text: what the sink
//       received until the line returned (sh_session's @written counts
//       it, so the copy never waits for more)
//   t_sh_in_expect(h, line, status, expect) -> i1    as t_sh_expect
//   t_sh_pending(h, out, cap) -> length   the session text not yet taken
//   t_sh_session(h) -> session
//   t_sh_close(h)          closes the pipe's read end and frees the session
module {
  llvm.mlir.global internal constant @m_fail("shell test: \00")
  llvm.mlir.global internal constant @m_status(" -> status \00")
  llvm.mlir.global internal constant @m_output(", output:\0A\00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @sh_session_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sh_session_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_free(!llvm.ptr) -> i64

  func.func @t_sh_run(%line: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ks = layout.constant @SH_SESSION_SCRIPT
    %s = llvm.call @sh_session_new(%ks, %null) : (i64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c1 : i64
    } else {
      %len = llvm.call @strlen(%line) : (!llvm.ptr) -> i64
      %st = llvm.call @sh_session_run(%s, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %f = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
      scf.yield %st : i64
    }
    return %r : i64
  }

  // Reads exactly n bytes of p (they are there: the sink counted them),
  // keeping at most cap of them in out; the count kept.
  func.func private @take(%p: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %scratch = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %res:2 = scf.while (%got = %c0, %kept = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %got, %n : i64
      scf.condition(%more) %got, %kept : i64, i64
    } do {
    ^bb0(%g: i64, %k: i64):
      %left = arith.subi %n, %g : i64
      %room = arith.subi %cap, %k : i64
      %fits = arith.cmpi ugt, %room, %c0 : i64
      %dst0 = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = arith.select %fits, %dst0, %scratch : !llvm.ptr
      %lim0 = arith.select %fits, %room, %c256 : i64
      %lim = arith.minui %lim0, %left : i64
      %r = llvm.call @pipe_read(%p, %dst, %lim) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sgt, %r, %c0 : i64
      // A failed read (it cannot happen while the bytes are counted) ends
      // the loop.
      %step = arith.select %ok, %r, %left : i64
      %g2 = arith.addi %g, %step : i64
      %add = arith.select %fits, %step, %c0 : i64
      %addk = arith.select %ok, %add, %c0 : i64
      %k2 = arith.addi %k, %addk : i64
      scf.yield %g2, %k2 : i64, i64
    }
    return %res#1 : i64
  }

  func.func @t_sh_capture(%line: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pcap = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ks = layout.constant @SH_SESSION_SCRIPT
    %p = llvm.call @pipe_create(%pcap) : (i64) -> !llvm.ptr
    %s = llvm.call @sh_session_new(%ks, %p) : (i64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r:2 = scf.if %none -> (i64, i64) {
      llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
      llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
      scf.yield %c1, %c0 : i64, i64
    } else {
      %len = llvm.call @strlen(%line) : (!llvm.ptr) -> i64
      %st = llvm.call @sh_session_run(%s, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %w = layout.load %s, @sh_session::@written atomic acquire : !llvm.ptr -> i64
      %n = func.call @take(%p, %w, %out, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
      %f = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
      scf.yield %st, %n : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Prints the failure report unless status and output match.
  func.func private @judge(%line: !llvm.ptr, %st: i64, %buf: !llvm.ptr, %n: i64, %status: i64, %expect: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %el = llvm.call @strlen(%expect) : (!llvm.ptr) -> i64
    %samelen = arith.cmpi eq, %n, %el : i64
    %samest = arith.cmpi eq, %st, %status : i64
    %same = scf.if %samelen -> (i1) {
      %c = llvm.call @memcmp(%buf, %expect, %el) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %ok = arith.andi %same, %samest : i1
    scf.if %ok {
    } else {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @puts(%line) : (!llvm.ptr) -> ()
      %ms = llvm.mlir.addressof @m_status : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      llvm.call @putu64(%st) : (i64) -> ()
      %mo = llvm.mlir.addressof @m_output : !llvm.ptr
      llvm.call @puts(%mo) : (!llvm.ptr) -> ()
      llvm.call @serial_out(%buf, %n) : (!llvm.ptr, i64) -> ()
    }
    return %ok : i1
  }

  func.func @t_sh_expect(%line: !llvm.ptr, %status: i64, %expect: !llvm.ptr) -> i1 {
    %cap = arith.constant 8192 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ok = func.call @judge(%line, %r#0, %buf, %r#1, %status, %expect) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i1
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %ok : i1
  }

  // The line exits with status 2 and prints exactly the usage line
  // `usage` (r0-gen mph @sh_usage_<name>, NUL-terminated) and a newline.
  func.func @t_sh_expect_usage(%line: !llvm.ptr, %usage: !llvm.ptr) -> i1 {
    %c2 = arith.constant 2 : i64
    %nl = arith.constant 10 : i8
    %nul = arith.constant 0 : i8
    %ul = llvm.call @strlen(%usage) : (!llvm.ptr) -> i64
    %cap = arith.addi %ul, %c2 : i64
    %want = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %x = llvm.call @memcpy(%want, %usage, %ul) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %np = llvm.getelementptr %want[%ul] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %np : i8, !llvm.ptr
    %zp = llvm.getelementptr %np[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %nul, %zp : i8, !llvm.ptr
    %ok = func.call @t_sh_expect(%line, %c2, %want) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    return %ok : i1
  }

  // Handle: {session, pipe, bytes taken}.
  func.func @t_sh_open(%kind: i64) -> !llvm.ptr {
    %c24 = arith.constant 24 : i64
    %pcap = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.call @alloc_zeroed(%c24) : (i64) -> !llvm.ptr
    %p = llvm.call @pipe_create(%pcap) : (i64) -> !llvm.ptr
    %s = llvm.call @sh_session_new(%kind, %p) : (i64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
      llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
      llvm.call @free(%h) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    } else {
      llvm.store %s, %h : !llvm.ptr, !llvm.ptr
      %pp = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
      scf.yield %h : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @t_sh_session(%h: !llvm.ptr) -> !llvm.ptr {
    %s = llvm.load %h : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func @t_sh_pending(%h: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %s = llvm.load %h : !llvm.ptr -> !llvm.ptr
    %pp = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %taken = llvm.load %tp : !llvm.ptr -> i64
    %w = layout.load %s, @sh_session::@written atomic acquire : !llvm.ptr -> i64
    %n = arith.subi %w, %taken : i64
    %k = func.call @take(%p, %n, %out, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.store %w, %tp : i64, !llvm.ptr
    return %k : i64
  }

  func.func @t_sh_in(%h: !llvm.ptr, %line: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = llvm.load %h : !llvm.ptr -> !llvm.ptr
    %d = func.call @t_sh_pending(%h, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %len = llvm.call @strlen(%line) : (!llvm.ptr) -> i64
    %st = llvm.call @sh_session_run(%s, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %n = func.call @t_sh_pending(%h, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st, %n : i64, i64
  }

  func.func @t_sh_in_expect(%h: !llvm.ptr, %line: !llvm.ptr, %status: i64, %expect: !llvm.ptr) -> i1 {
    %cap = arith.constant 8192 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_in(%h, %line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ok = func.call @judge(%line, %r#0, %buf, %r#1, %status, %expect) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i1
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %ok : i1
  }

  func.func @t_sh_close(%h: !llvm.ptr) {
    %s = llvm.load %h : !llvm.ptr -> !llvm.ptr
    %pp = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    // Without a reader the session's last writers fail at once.
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %f = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    return
  }
}
