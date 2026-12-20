// virtio-vsock driver (guest/io/vsock.mlir) against tools/vsock_e2e.py
// (verify case `vsock`, the only one with a vsock device and the only one
// the test runs in; without the device it fails with 90).  The ports are the boot command
// line's ports= "echo", "listen" and "closed" (test/hostenv.mlir).  The host
// listens on port "echo": the guest connects, echoes everything it
// receives until the host shuts
// down its sending side (1 MiB, sixteen times the 64 KiB receive window, so
// credit updates must flow both ways) while checking that it never has more
// bytes in flight than the host's credit, closes cleanly and prints the
// SHA-256 of the stream.  Then the host connects to port "closed" (no
// listener: the guest answers RST) and to the guest's listener on "listen",
// sends "PING\n", expects "PONG\n" and closes.
//
// test_vsock_seqpacket (after it): the guest listens for SEQPACKET on port
// "seq"; the host connects and sends seven messages of 1, 100, 4052 (one
// full 4 KiB receive buffer), 4053, 10000, 30000 (with MSG_EOR) and 3000
// bytes before reading anything, so several whole messages wait in the
// guest; the guest receives each as one message (the last into a 1000-byte
// buffer: truncated, length 3000), checks lengths, EOR and TRUNC, and
// echoes every message (the truncated one's first 1000 bytes) with the EOR
// it carried; the host checks boundaries, bytes and MSG_EOR, then closes.
//
// test_vsock_shell (after that) runs the shell's `vsock` command against
// the host's steps 5-7 (see itself).
//
// test_vsock_parallel: concurrent connections from several CPUs against
// the host's echo listener on port "multi" (per-connection locks, the
// lock-free receive demux).
module {
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @k_echo("echo")
  llvm.mlir.global internal constant @k_listen("listen")
  llvm.mlir.global internal constant @k_seq("seq")
  llvm.mlir.global internal constant @k_multi("multi")
  llvm.mlir.global internal constant @msg_par("vsock: parallel connections 8 of 32768 bytes: one at a time \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_par2(" ns, concurrently \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_par3(" ns\0A\00") {addr_space = 0 : i32}
  llvm.func @vsock_shutdown(i64, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.mlir.global external @cpu_count() : i64
  // tools/vsock_e2e.py SEQ_SIZES / SEQ_EOR / SEQ_TRUNC / SEQ_TRUNC_KEEP.
  llvm.mlir.global internal constant @seq_sizes(dense<[1, 100, 4052, 4053, 10000, 30000, 3000]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @msg_seq("vsock: seqpacket messages \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_seq_eor(" eor \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_seq_trunc(" trunc \00") {addr_space = 0 : i32}
  llvm.func @vsock_local_cid() -> i64
  llvm.func @vsock_listen(i64, i64) -> i64
  llvm.func @vsock_accept(i64, i64) -> i64
  llvm.func @vsock_connect(i64, i64, i64, i64) -> i64
  llvm.func @vsock_seqpacket() -> i1
  llvm.func @vsock_sendmsg(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vsock_recvmsg(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vsock_send(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @vsock_recv(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @vsock_close(i64) -> i64
  llvm.func @vsock_conn_info(i64, !llvm.ptr) -> i64
  llvm.func @vsock_counter(i64) -> i64
  llvm.func @sha256_init(!llvm.ptr)
  llvm.func @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha256_final(!llvm.ptr, !llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  llvm.mlir.global internal constant @l_info("vsock\00")
  llvm.mlir.global internal constant @o_info_cid("cid ")
  llvm.mlir.global internal constant @o_info_seq(" seqpacket yes\0A")
  llvm.mlir.global internal constant @l_listen("vsock listen ")
  llvm.mlir.global internal constant @l_listen_seq("vsock listen -s ")
  llvm.mlir.global internal constant @l_pong(" PONG\00")
  llvm.mlir.global internal constant @o_ping("PING\0A\00")
  llvm.mlir.global internal constant @l_connect("vsock connect 2 ")
  llvm.mlir.global internal constant @l_hello(" hello vsock\00")
  llvm.mlir.global internal constant @o_hello("hello vsock\0A\00")
  llvm.mlir.global internal constant @msg_none("vsock: no device\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_echo("vsock: echo bytes \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_sha(" sha256 \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_step("vsock: failed step \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ping("PING\0A") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pong("PONG\0A") {addr_space = 0 : i32}

  // The host side of the credit invariant: bytes in flight
  // (tx_cnt - peer fwd_cnt, 32-bit) never exceed the peer's buf_alloc.
  func.func private @within_credit(%h: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %info = llvm.alloca %c11 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @vsock_conn_info(%h, %info) : (i64, !llvm.ptr) -> i64
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ba = llvm.load %info : !llvm.ptr -> i64
    %fwd = llvm.load %p1 : !llvm.ptr -> i64
    %tx = llvm.load %p2 : !llvm.ptr -> i64
    %d = arith.subi %tx, %fwd : i64
    %m32 = arith.constant 4294967295 : i64
    %inflight = arith.andi %d, %m32 : i64
    %ok = arith.cmpi ule, %inflight, %ba : i64
    %c0 = arith.constant 0 : i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %r = arith.andi %ok, %eok : i1
    return %r : i1
  }

  // Echoes until end of stream; returns the byte count or a negative step.
  func.func private @echo(%h: i64, %sha: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %size = arith.constant 4096 : i64
    %ms = arith.constant 30000 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %nobuf -> (i64) {
      scf.yield %enomem : i64
    } else {
      // (total, state): state 0 running, 1 end of stream, < 0 failure.
      %res:2 = scf.while (%total = %c0, %st = %c0) : (i64, i64) -> (i64, i64) {
        %go = arith.cmpi eq, %st, %c0 : i64
        scf.condition(%go) %total, %st : i64, i64
      } do {
      ^bb0(%t: i64, %s: i64):
        %n = llvm.call @vsock_recv(%h, %buf, %size, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
        %eos = arith.cmpi eq, %n, %c0 : i64
        %err = arith.cmpi slt, %n, %c0 : i64
        %data = arith.cmpi sgt, %n, %c0 : i64
        %out = scf.if %data -> (i64) {
          llvm.call @sha256_update(%sha, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %w = llvm.call @vsock_send(%h, %buf, %n, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
          %full = arith.cmpi eq, %w, %n : i64
          %credit = func.call @within_credit(%h) : (i64) -> i1
          %e2 = arith.constant -2 : i64
          %e3 = arith.constant -3 : i64
          %a = arith.select %credit, %c0, %e3 : i64
          %b = arith.select %full, %a, %e2 : i64
          scf.yield %b : i64
        } else {
          %c1 = arith.constant 1 : i64
          %e1 = arith.constant -1 : i64
          %v = arith.select %err, %e1, %c1 : i64
          scf.yield %v : i64
        }
        %add = arith.select %data, %n, %c0 : i64
        %t1 = arith.addi %t, %add : i64
        scf.yield %t1, %out : i64, i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %one = arith.constant 1 : i64
      %done = arith.cmpi eq, %res#1, %one : i64
      %v = arith.select %done, %res#0, %res#1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Reads exactly n bytes into buf; n or an error.
  func.func private @read_n(%h: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms = arith.constant 30000 : i64
    %eio = arith.constant -5 : i64
    %got = scf.while (%k = %c0) : (i64) -> i64 {
      %more = arith.cmpi slt, %k, %n : i64
      %pos = arith.cmpi sge, %k, %c0 : i64
      %go = arith.andi %more, %pos : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %dst = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %room = arith.subi %n, %k : i64
      %r = llvm.call @vsock_recv(%h, %dst, %room, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
      %pos = arith.cmpi sgt, %r, %c0 : i64
      %zero = arith.cmpi eq, %r, %c0 : i64
      %k1 = arith.addi %k, %r : i64
      %e = arith.select %zero, %eio, %r : i64
      %nx = arith.select %pos, %k1, %e : i64
      scf.yield %nx : i64
    }
    return %got : i64
  }

  // Prints the failed step and a diagnostic value; returns the step.
  func.func private @report_step(%step: i64, %v: i64) -> i64 {
    %nl = arith.constant 10 : i8
    %sp = arith.constant 32 : i8
    %m = llvm.mlir.addressof @msg_step : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%step) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @puthex(%v) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return %step : i64
  }

  func.func @test_vsock_echo() -> i64 attributes {test.cases = "vsock", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %host = arith.constant 2 : i64
    %ke = llvm.mlir.addressof @k_echo : !llvm.ptr
    %kl = llvm.mlir.addressof @k_listen : !llvm.ptr
    %c6 = arith.constant 6 : i64
    %pecho = llvm.call @t_port(%ke, %c4) : (!llvm.ptr, i64) -> i64
    %plisten = llvm.call @t_port(%kl, %c6) : (!llvm.ptr, i64) -> i64
    %ms = arith.constant 30000 : i64
    %mib = arith.constant 1048576 : i64
    %enodev = arith.constant -19 : i64
    %nl = arith.constant 10 : i8
    %cid = llvm.call @vsock_local_cid() : () -> i64
    %absent = arith.cmpi eq, %cid, %enodev : i64
    %r = scf.if %absent -> (i64) {
      %m = llvm.mlir.addressof @msg_none : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %nodev = arith.constant 90 : i64
      scf.yield %nodev : i64
    } else {
      %l = llvm.call @vsock_listen(%plisten, %c1) : (i64, i64) -> i64
      %c = llvm.call @vsock_connect(%host, %pecho, %c1, %ms) : (i64, i64, i64, i64) -> i64
      %lok = arith.cmpi sge, %l, %c0 : i64
      %cok = arith.cmpi sge, %c, %c0 : i64
      %up = arith.andi %lok, %cok : i1
      %r1 = scf.if %up -> (i64) {
        %ctx = llvm.alloca %c1 x !llvm.array<112 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
        llvm.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
        %total = func.call @echo(%c, %ctx) : (i64, !llvm.ptr) -> i64
        %cl = llvm.call @vsock_close(%c) : (i64) -> i64
        %dg = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
        llvm.call @sha256_final(%ctx, %dg) : (!llvm.ptr, !llvm.ptr) -> ()
        %m = llvm.mlir.addressof @msg_echo : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%total) : (i64) -> ()
        %ms2 = llvm.mlir.addressof @msg_sha : !llvm.ptr
        llvm.call @puts(%ms2) : (!llvm.ptr) -> ()
        scf.for %i = %c0 to %c4 step %c1 : i64 {
          %wp = llvm.getelementptr %dg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %w = llvm.load %wp : !llvm.ptr -> i64
          %be = llvm.intr.bswap(%w) : (i64) -> i64
          llvm.call @puthex(%be) : (i64) -> ()
        }
        llvm.call @putc(%nl) : (i8) -> ()
        %whole = arith.cmpi eq, %total, %mib : i64
        %closed = arith.cmpi eq, %cl, %c0 : i64
        %credits = llvm.call @vsock_counter(%c1) : (i64) -> i64
        %updated = arith.cmpi sgt, %credits, %c0 : i64
        %c3 = arith.constant 3 : i64
        %viol = llvm.call @vsock_counter(%c3) : (i64) -> i64
        %r2 = scf.if %whole -> (i64) {
          %ok1 = arith.andi %closed, %updated : i1
          %r3 = scf.if %ok1 -> (i64) {
            // Host-initiated connection on the listener.
            %a = llvm.call @vsock_accept(%l, %ms) : (i64, i64) -> i64
            %aok = arith.cmpi sge, %a, %c0 : i64
            %r4 = scf.if %aok -> (i64) {
              %buf = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
              %n = func.call @read_n(%a, %buf, %c5) : (i64, !llvm.ptr, i64) -> i64
              %pi = llvm.mlir.addressof @ping : !llvm.ptr
              %d = llvm.call @memcmp(%buf, %pi, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
              %z = arith.constant 0 : i32
              %same = arith.cmpi eq, %d, %z : i32
              %po = llvm.mlir.addressof @pong : !llvm.ptr
              %w = llvm.call @vsock_send(%a, %po, %c5, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
              // The host closes: end of stream.
              %eos = llvm.call @vsock_recv(%a, %buf, %c8, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
              %ca = llvm.call @vsock_close(%a) : (i64) -> i64
              %cl2 = llvm.call @vsock_close(%l) : (i64) -> i64
              %k1 = arith.cmpi eq, %n, %c5 : i64
              %k2 = arith.cmpi eq, %w, %c5 : i64
              %k3 = arith.cmpi eq, %eos, %c0 : i64
              %k12 = arith.andi %k1, %k2 : i1
              %k123 = arith.andi %k12, %k3 : i1
              %all = arith.andi %k123, %same : i1
              %r5 = scf.if %all -> (i64) {
                scf.yield %c0 : i64
              } else {
                %s6 = arith.constant 6 : i64
                %f = func.call @report_step(%s6, %eos) : (i64, i64) -> i64
                scf.yield %f : i64
              }
              scf.yield %r5 : i64
            } else {
              %s5 = arith.constant 5 : i64
              %f = func.call @report_step(%s5, %a) : (i64, i64) -> i64
              scf.yield %f : i64
            }
            scf.yield %r4 : i64
          } else {
            %s4 = arith.constant 4 : i64
            %f = func.call @report_step(%s4, %credits) : (i64, i64) -> i64
            scf.yield %f : i64
          }
          scf.yield %r3 : i64
        } else {
          %s3 = arith.constant 3 : i64
          %f = func.call @report_step(%s3, %total) : (i64, i64) -> i64
          scf.yield %f : i64
        }
        %noviol = arith.cmpi eq, %viol, %c0 : i64
        %s7 = arith.constant 7 : i64
        %rv = arith.select %noviol, %r2, %s7 : i64
        scf.yield %rv : i64
      } else {
        %s2 = arith.constant 2 : i64
        %v = arith.select %lok, %c, %l : i64
        %f = func.call @report_step(%s2, %v) : (i64, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Echoes SEQPACKET messages until the end; message 6 is read into 1000
  // bytes.  Returns (messages, EORs, truncations, failed step or 0).
  func.func private @seq_echo(%a: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c1000 = arith.constant 1000 : i64
    %cap = arith.constant 65536 : i64
    %ms = arith.constant 30000 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %flp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sizes = llvm.mlir.addressof @seq_sizes : !llvm.ptr
    // (messages, EORs, truncations, state): state 0 running, 1 end, else
    // the failed step.
    %res:4 = scf.while (%i = %c0, %ne = %c0, %nt = %c0, %st = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%go) %i, %ne, %nt, %st : i64, i64, i64, i64
    } do {
    ^bb0(%i0: i64, %ne0: i64, %nt0: i64, %s0: i64):
      %last = arith.cmpi eq, %i0, %c6 : i64
      %max = arith.select %last, %c1000, %cap : i64
      %n = llvm.call @vsock_recvmsg(%a, %buf, %max, %ms, %flp) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %f = llvm.load %flp : !llvm.ptr -> i64
      %m0 = arith.andi %f, %c4 : i64
      %msg = arith.cmpi ne, %m0, %c0 : i64
      %err = arith.cmpi slt, %n, %c0 : i64
      %eor = arith.andi %f, %c1 : i64
      %tr0 = arith.andi %f, %c2 : i64
      %tr = arith.cmpi ne, %tr0, %c0 : i64
      %known = arith.cmpi ult, %i0, %c7 : i64
      %ki = arith.select %known, %i0, %c0 : i64
      %sp = llvm.getelementptr %sizes[0, %ki] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<7 x i64>
      %want = llvm.load %sp : !llvm.ptr -> i64
      %sizeok = arith.cmpi eq, %n, %want : i64
      %five = arith.cmpi eq, %i0, %c5 : i64
      %waneor = arith.extui %five : i1 to i64
      %eorok = arith.cmpi eq, %eor, %waneor : i64
      %trok = arith.cmpi eq, %tr, %last : i1
      %step = scf.if %err -> (i64) {
        %s10 = arith.constant 10 : i64
        scf.yield %s10 : i64
      } else {
        %s1 = scf.if %msg -> (i64) {
          %got = arith.minui %n, %max : i64
          %w = llvm.call @vsock_sendmsg(%a, %buf, %got, %eor, %ms) : (i64, !llvm.ptr, i64, i64, i64) -> i64
          %sent = arith.cmpi eq, %w, %got : i64
          %s11 = arith.constant 11 : i64
          %s12 = arith.constant 12 : i64
          %s13 = arith.constant 13 : i64
          %s14 = arith.constant 14 : i64
          %s15 = arith.constant 15 : i64
          %x0 = arith.select %trok, %c0, %s14 : i64
          %x1 = arith.select %eorok, %x0, %s13 : i64
          %x2 = arith.select %sizeok, %x1, %s12 : i64
          %x3 = arith.select %known, %x2, %s15 : i64
          %x4 = arith.select %sent, %x3, %s11 : i64
          scf.yield %x4 : i64
        } else {
          scf.yield %c1 : i64
        }
        scf.yield %s1 : i64
      }
      %one = arith.extui %msg : i1 to i64
      %i1 = arith.addi %i0, %one : i64
      %ne1 = arith.addi %ne0, %eor : i64
      %tri = arith.extui %tr : i1 to i64
      %nt1 = arith.addi %nt0, %tri : i64
      scf.yield %i1, %ne1, %nt1, %step : i64, i64, i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %ended = arith.cmpi eq, %res#3, %c1 : i64
    %all = arith.cmpi eq, %res#0, %c7 : i64
    %s16 = arith.constant 16 : i64
    %e0 = arith.select %all, %c0, %s16 : i64
    %e1 = arith.select %ended, %e0, %res#3 : i64
    return %res#0, %res#1, %res#2, %e1 : i64, i64, i64, i64
  }

  func.func @test_vsock_seqpacket() -> i64 attributes {test.cases = "vsock", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %ms = arith.constant 60000 : i64
    %nl = arith.constant 10 : i8
    %ks = llvm.mlir.addressof @k_seq : !llvm.ptr
    %pseq = llvm.call @t_port(%ks, %c3) : (!llvm.ptr, i64) -> i64
    %seq = llvm.call @vsock_seqpacket() : () -> i1
    %r = scf.if %seq -> (i64) {
      %l = llvm.call @vsock_listen(%pseq, %c2) : (i64, i64) -> i64
      %lok = arith.cmpi sge, %l, %c0 : i64
      %r1 = scf.if %lok -> (i64) {
        %a = llvm.call @vsock_accept(%l, %ms) : (i64, i64) -> i64
        %aok = arith.cmpi sge, %a, %c0 : i64
        %r2 = scf.if %aok -> (i64) {
          // A stream operation on a SEQPACKET socket is refused.
          %one = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %ws = llvm.call @vsock_send(%a, %one, %c1, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
          %eopnotsupp = arith.constant -95 : i64
          %refused = arith.cmpi eq, %ws, %eopnotsupp : i64
          %e:4 = func.call @seq_echo(%a) : (i64) -> (i64, i64, i64, i64)
          %ca = llvm.call @vsock_close(%a) : (i64) -> i64
          %m = llvm.mlir.addressof @msg_seq : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          llvm.call @putu64(%e#0) : (i64) -> ()
          %me = llvm.mlir.addressof @msg_seq_eor : !llvm.ptr
          llvm.call @puts(%me) : (!llvm.ptr) -> ()
          llvm.call @putu64(%e#1) : (i64) -> ()
          %mt = llvm.mlir.addressof @msg_seq_trunc : !llvm.ptr
          llvm.call @puts(%mt) : (!llvm.ptr) -> ()
          llvm.call @putu64(%e#2) : (i64) -> ()
          llvm.call @putc(%nl) : (i8) -> ()
          %echook = arith.cmpi eq, %e#3, %c0 : i64
          %r3 = scf.if %echook -> (i64) {
            %s9 = arith.constant 9 : i64
            %v = arith.select %refused, %c0, %s9 : i64
            %bad = arith.cmpi ne, %v, %c0 : i64
            %f = scf.if %bad -> (i64) {
              %x = func.call @report_step(%s9, %ws) : (i64, i64) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %f : i64
          } else {
            %f = func.call @report_step(%e#3, %e#0) : (i64, i64) -> i64
            scf.yield %f : i64
          }
          scf.yield %r3 : i64
        } else {
          %s8 = arith.constant 8 : i64
          %f = func.call @report_step(%s8, %a) : (i64, i64) -> i64
          scf.yield %f : i64
        }
        %cl = llvm.call @vsock_close(%l) : (i64) -> i64
        scf.yield %r2 : i64
      } else {
        %s7 = arith.constant 7 : i64
        %f = func.call @report_step(%s7, %l) : (i64, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %r1 : i64
    } else {
      // Case vsock attaches the device with seqpacket=on.
      %s6 = arith.constant 6 : i64
      %f = func.call @report_step(%s6, %c0) : (i64, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  // dst = pre[0, np) ++ decimal v ++ post[0, nq); the length.
  func.func private @compose(%dst: !llvm.ptr, %pre: !llvm.ptr, %np: i64, %v: i64, %post: !llvm.ptr, %nq: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    "llvm.intr.memcpy"(%dst, %pre, %np) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d = llvm.getelementptr %dst[%np] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nd = llvm.call @fmt_u64(%d, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %at = arith.addi %np, %nd : i64
    %e = llvm.getelementptr %dst[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%e, %post, %nq) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %n = arith.addi %at, %nq : i64
    return %n : i64
  }

  // The shell's `vsock` command (after test_vsock_seqpacket; tools/
  // vsock_e2e.py steps 5-7): the info line, `vsock listen <listen> PONG`
  // serving the host's stream PING, `vsock listen -s <seq> PONG` its
  // SEQPACKET PING message, and `vsock connect 2 <echo> hello vsock`
  // against the host's echo service.
  func.func @test_vsock_shell() -> i64 attributes {test.cases = "vsock", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %cap = arith.constant 4096 : i64
    %enodev = arith.constant -19 : i64
    %z32 = arith.constant 0 : i32
    %cid = llvm.call @vsock_local_cid() : () -> i64
    %absent = arith.cmpi eq, %cid, %enodev : i64
    %r = scf.if %absent -> (i64) {
      %m = llvm.mlir.addressof @msg_none : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %nodev = arith.constant 90 : i64
      scf.yield %nodev : i64
    } else {
      %ke = llvm.mlir.addressof @k_echo : !llvm.ptr
      %kl = llvm.mlir.addressof @k_listen : !llvm.ptr
      %ks = llvm.mlir.addressof @k_seq : !llvm.ptr
      %pecho = llvm.call @t_port(%ke, %c4) : (!llvm.ptr, i64) -> i64
      %plisten = llvm.call @t_port(%kl, %c6) : (!llvm.ptr, i64) -> i64
      %pseq = llvm.call @t_port(%ks, %c3) : (!llvm.ptr, i64) -> i64
      %line = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
      %want = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
      // "cid <cid> seqpacket yes" first.
      %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %li = llvm.mlir.addressof @l_info : !llvm.ptr
      %st, %n = func.call @t_sh_capture(%li, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %oc = llvm.mlir.addressof @o_info_cid : !llvm.ptr
      %os = llvm.mlir.addressof @o_info_seq : !llvm.ptr
      %wn = func.call @compose(%want, %oc, %c4, %cid, %os, %c15) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %long = arith.cmpi uge, %n, %wn : i64
      %d = llvm.call @memcmp(%out, %want, %wn) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %same = arith.cmpi eq, %d, %z32 : i32
      %k1a = arith.andi %long, %same : i1
      %k1b = arith.cmpi eq, %st, %c0 : i64
      %k1 = arith.andi %k1a, %k1b : i1
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      %ping = llvm.mlir.addressof @o_ping : !llvm.ptr
      %pong = llvm.mlir.addressof @l_pong : !llvm.ptr
      %ll = llvm.mlir.addressof @l_listen : !llvm.ptr
      %n2 = func.call @compose(%line, %ll, %c13, %plisten, %pong, %c6) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k2 = func.call @t_sh_expect(%line, %c0, %ping) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %ls = llvm.mlir.addressof @l_listen_seq : !llvm.ptr
      %n3 = func.call @compose(%line, %ls, %c16, %pseq, %pong, %c6) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k3 = func.call @t_sh_expect(%line, %c0, %ping) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %lc = llvm.mlir.addressof @l_connect : !llvm.ptr
      %lh = llvm.mlir.addressof @l_hello : !llvm.ptr
      %n4 = func.call @compose(%line, %lc, %c16, %pecho, %lh, %c13) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %oh = llvm.mlir.addressof @o_hello : !llvm.ptr
      %k4 = func.call @t_sh_expect(%line, %c0, %oh) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %s1 = arith.constant 1 : i64
      %s2 = arith.constant 2 : i64
      %s3 = arith.constant 3 : i64
      %s4 = arith.constant 4 : i64
      %f4 = arith.select %k4, %c0, %s4 : i64
      %f3 = arith.select %k3, %f4, %s3 : i64
      %f2 = arith.select %k2, %f3, %s2 : i64
      %f1 = arith.select %k1, %f2, %s1 : i64
      %bad = arith.cmpi ne, %f1, %c0 : i64
      %res = scf.if %bad -> (i64) {
        %x = func.call @report_step(%f1, %c0) : (i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }

  //===-- concurrent connections --------------------------------------===//

  // One connection of test_vsock_parallel; a = {port, index, result}:
  // connect to the host's "multi" echo, send 32 KiB (a pattern of the
  // index), shut down sending, read the echo to the end of stream and
  // compare, close.  Result 0, or the failed step.
  func.func private @par_worker(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %host = arith.constant 2 : i64
    %n = arith.constant 32768 : i64
    %ms = arith.constant 30000 : i64
    %port = llvm.load %a : !llvm.ptr -> i64
    %ip = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %idx = llvm.load %ip : !llvm.ptr -> i64
    %rp = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sbuf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %rbuf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %seed = arith.muli %idx, %c13 : i64
    scf.for %j = %c0 to %n step %c1 : i64 {
      %v0 = arith.muli %j, %c7 : i64
      %v = arith.addi %v0, %seed : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %sbuf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %h = llvm.call @vsock_connect(%host, %port, %c1, %ms) : (i64, i64, i64, i64) -> i64
    %up = arith.cmpi sge, %h, %c0 : i64
    %res = scf.if %up -> (i64) {
      %w = llvm.call @vsock_send(%h, %sbuf, %n, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
      %sd = llvm.call @vsock_shutdown(%h, %c2) : (i64, i64) -> i64
      %got = func.call @read_n(%h, %rbuf, %n) : (i64, !llvm.ptr, i64) -> i64
      %cmp = llvm.call @memcmp(%sbuf, %rbuf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %one = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
      %eof = llvm.call @vsock_recv(%h, %one, %c1, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
      %cl = llvm.call @vsock_close(%h) : (i64) -> i64
      %z32 = arith.constant 0 : i32
      %wok = arith.cmpi eq, %w, %n : i64
      %sok = arith.cmpi eq, %sd, %c0 : i64
      %gok = arith.cmpi eq, %got, %n : i64
      %same = arith.cmpi eq, %cmp, %z32 : i32
      %eok = arith.cmpi eq, %eof, %c0 : i64
      %clok = arith.cmpi eq, %cl, %c0 : i64
      %e7 = arith.select %clok, %c0, %c7 : i64
      %c6 = arith.constant 6 : i64
      %e6 = arith.select %eok, %e7, %c6 : i64
      %c5 = arith.constant 5 : i64
      %e5 = arith.select %same, %e6, %c5 : i64
      %c4 = arith.constant 4 : i64
      %e4 = arith.select %gok, %e5, %c4 : i64
      %c3 = arith.constant 3 : i64
      %e3 = arith.select %sok, %e4, %c3 : i64
      %e2 = arith.select %wok, %e3, %c2 : i64
      scf.yield %e2 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.store %res, %rp : i64, !llvm.ptr
    llvm.call @free(%sbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%rbuf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Starts worker i (record i of recs) as a task on CPU i mod CPUs.
  func.func private @par_spawn(%recs: !llvm.ptr, %i: i64, %port: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %o = arith.muli %i, %c3 : i64
    %a = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %port, %a : i64, !llvm.ptr
    %ip = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %i, %ip : i64, !llvm.ptr
    %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %gc : !llvm.ptr -> i64
    %cpu = arith.remui %i, %ncpu : i64
    %t = work.spawn @par_worker(%a) io on %cpu
    return %t : !llvm.ptr
  }

  // The first nonzero worker result of recs[0..8) as 10 * round + step
  // (acc when nonzero already).
  func.func private @par_check(%recs: !llvm.ptr, %round: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%x = %acc) -> (i64) : i64 {
      %o0 = arith.muli %i, %c3 : i64
      %o = arith.addi %o0, %c1 : i64
      %o2 = arith.addi %o, %c1 : i64
      %p = llvm.getelementptr %recs[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %bad = arith.cmpi ne, %v, %c0 : i64
      %fresh = arith.cmpi eq, %x, %c0 : i64
      %take = arith.andi %bad, %fresh : i1
      %t0 = arith.muli %round, %c10 : i64
      %code = arith.addi %t0, %v : i64
      %y = arith.select %take, %code, %x : i64
      scf.yield %y : i64
    }
    return %r : i64
  }

  // 8 connections to the host's echo on port "multi", 32 KiB each, first
  // one after another, then all at once from tasks on different CPUs
  // (each connection's packets, sends and receives under its own lock);
  // every echo must match.  Prints both times.
  func.func @test_vsock_parallel() -> i64 attributes {test.cases = "vsock", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %enodev = arith.constant -19 : i64
    %cid = llvm.call @vsock_local_cid() : () -> i64
    %absent = arith.cmpi eq, %cid, %enodev : i64
    %r = scf.if %absent -> (i64) {
      %m = llvm.mlir.addressof @msg_none : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %nodev = arith.constant 90 : i64
      scf.yield %nodev : i64
    } else {
      %km = llvm.mlir.addressof @k_multi : !llvm.ptr
      %port = llvm.call @t_port(%km, %c5) : (!llvm.ptr, i64) -> i64
      %recs = llvm.alloca %c24 x i64 : (i64) -> !llvm.ptr
      %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %t = func.call @par_spawn(%recs, %i, %port) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %x = work.join %t
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %e1 = func.call @par_check(%recs, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %t = func.call @par_spawn(%recs, %i, %port) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      }
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %x = work.join %t
      }
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %e2 = func.call @par_check(%recs, %c2, %e1) : (!llvm.ptr, i64, i64) -> i64
      %ser = arith.subi %t1, %t0 : i64
      %con = arith.subi %t3, %t2 : i64
      %m1 = llvm.mlir.addressof @msg_par : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ser) : (i64) -> ()
      %m2 = llvm.mlir.addressof @msg_par2 : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%con) : (i64) -> ()
      %m3 = llvm.mlir.addressof @msg_par3 : !llvm.ptr
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      scf.yield %e2 : i64
    }
    return %r : i64
  }
}
