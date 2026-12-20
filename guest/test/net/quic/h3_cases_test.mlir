// Guest side of the verify cases quic-retry, quic-0rtt and quic-0rtt-reject
// (tools/quic_cases.py drives curl --http3-only against the guest's HTTP/3
// server, net/quic/h3.mlir, through a hostfwd rule to udp 443).
//
// The guest connects to the host's control port (the gateway, port "ctrl"
// of the boot command line's ports=, see test/hostenv.mlir) and follows
// the protocol of
// tools/quic_cases.py:
//   host  MODE retry | zrtt | zrtt-reject
//         the guest starts h3_start(443, the test certificate of test/net/tls_fixture.mlir) and configures its endpoint:
//         retry: Retry for every new connection (quic_ep_set_retry 1);
//         zrtt: 0-RTT accepted (h3_early 1); zrtt-reject: tickets allow
//         early data but every attempt is rejected (h3_early 2)
//   guest READY
//   host  STATS
//   guest STATS retry_sent=N tokens_valid=N zrtt_accepted=N
//         zrtt_rejected=N zrtt_packets=N requests=N   (counted since MODE:
//         quic_ep_stat 5, 6, 11, 12, 15 and h3_stat 1)
//   host  DONE ok | DONE fail
// test_quic_host_cases returns 0 for "DONE ok", 2 for anything else, 1 for
// a bad MODE line, 90 without a network device or lease, 91 without a
// listener on the control port; it runs only in those cases (test.cases).
module {
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.mlir.global internal constant @k_ctrl("ctrl")
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @h3_start(i64, !llvm.ptr) -> i64
  func.func private @t_tls_server_cfg() -> !llvm.ptr
  func.func private @http_test_routes() -> i64
  func.func private @h3_stat(i64) -> i64
  func.func private @h3_endpoint() -> !llvm.ptr
  func.func private @h3_early(i64) -> i64
  func.func private @quic_ep_set_retry(!llvm.ptr, i64) -> i64
  func.func private @quic_ep_stat(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_nodev("quic-cases: no network device or lease\0A\00")
  llvm.mlir.global internal constant @m_nopeer("quic-cases: no host peer on the control port, error \00")
  llvm.mlir.global internal constant @m_mode("quic-cases: \00")
  llvm.mlir.global internal constant @s_mode_retry("MODE retry")
  llvm.mlir.global internal constant @s_mode_zrtt("MODE zrtt")
  llvm.mlir.global internal constant @s_mode_reject("MODE zrtt-reject")
  llvm.mlir.global internal constant @s_ready("READY\0A")
  llvm.mlir.global internal constant @s_stats("STATS")
  llvm.mlir.global internal constant @s_doneok("DONE ok")
  llvm.mlir.global internal constant @k0("STATS retry_sent=")
  llvm.mlir.global internal constant @k1(" tokens_valid=")
  llvm.mlir.global internal constant @k2(" zrtt_accepted=")
  llvm.mlir.global internal constant @k3(" zrtt_rejected=")
  llvm.mlir.global internal constant @k4(" zrtt_packets=")
  llvm.mlir.global internal constant @k5(" requests=")


  // Reads one line (without "\n") into buf; length or a negative error.
  func.func private @read_line(%s: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %eio = arith.constant -5 : i64
    %r:2 = scf.while (%n = %c0, %st = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%go) %n, %st : i64, i64
    } do {
    ^bb0(%n: i64, %st: i64):
      %p = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.call @tcp_recv(%s, %p, %c1, %timeout) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %one = arith.cmpi eq, %g, %c1 : i64
      %o:2 = scf.if %one -> (i64, i64) {
        %ch = llvm.load %p : !llvm.ptr -> i8
        %isnl = arith.cmpi eq, %ch, %nl : i8
        %n1 = arith.addi %n, %c1 : i64
        %full = arith.cmpi sge, %n1, %cap : i64
        %end = arith.ori %isnl, %full : i1
        %ns = arith.select %isnl, %n, %n1 : i64
        %s1 = arith.select %end, %c1, %c0 : i64
        scf.yield %ns, %s1 : i64, i64
      } else {
        %err = arith.cmpi slt, %g, %c0 : i64
        %e = arith.select %err, %g, %eio : i64
        scf.yield %e, %c1 : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0 : i64
  }

  // The line is exactly lit[0..ln).
  func.func private @is(%line: !llvm.ptr, %n: i64, %lit: !llvm.ptr, %ln: i64) -> i1 {
    %eq = arith.cmpi eq, %n, %ln : i64
    %r = scf.if %eq -> (i1) {
      %m = llvm.call @memcmp(%line, %lit, %ln) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %e = arith.cmpi eq, %m, %z : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Appends lit[0..ln) at out + pos; the new position.
  func.func private @put(%out: !llvm.ptr, %pos: i64, %lit: !llvm.ptr, %ln: i64) -> i64 {
    %q = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%q, %lit, %ln) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %np = arith.addi %pos, %ln : i64
    return %np : i64
  }

  // Appends the decimal digits of v >= 0; the new position.
  func.func private @put_dec(%out: !llvm.ptr, %pos: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %zero = arith.constant 48 : i64
    %tmp = llvm.alloca %c20 x i8 : (i64) -> !llvm.ptr
    %v0 = arith.maxsi %v, %c0 : i64
    // Digits in reverse into tmp (at least one).
    %r:2 = scf.while (%x = %v0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %first = arith.cmpi eq, %k, %c0 : i64
      %more = arith.cmpi sgt, %x, %c0 : i64
      %go = arith.ori %first, %more : i1
      scf.condition(%go) %x, %k : i64, i64
    } do {
    ^bb0(%x: i64, %k: i64):
      %d = arith.remui %x, %c10 : i64
      %ch = arith.addi %d, %zero : i64
      %c8 = arith.trunci %ch : i64 to i8
      %q = llvm.getelementptr %tmp[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %c8, %q : i8, !llvm.ptr
      %x2 = arith.divui %x, %c10 : i64
      %k2 = arith.addi %k, %c1 : i64
      scf.yield %x2, %k2 : i64, i64
    }
    scf.for %i = %c0 to %r#1 step %c1 : i64 {
      %j0 = arith.subi %r#1, %i : i64
      %j = arith.subi %j0, %c1 : i64
      %src = llvm.getelementptr %tmp[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %src : !llvm.ptr -> i8
      %o = arith.addi %pos, %i : i64
      %dst = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %dst : i8, !llvm.ptr
    }
    %np = arith.addi %pos, %r#1 : i64
    return %np : i64
  }

  // Counters followed by the STATS line: quic_ep_stat 5, 6, 11, 12, 15 and
  // h3_stat 1, into out[6].
  func.func private @snapshot(%ep: !llvm.ptr, %out: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k11 = arith.constant 11 : i64
    %k12 = arith.constant 12 : i64
    %k15 = arith.constant 15 : i64
    %a = func.call @quic_ep_stat(%ep, %k5) : (!llvm.ptr, i64) -> i64
    %b = func.call @quic_ep_stat(%ep, %k6) : (!llvm.ptr, i64) -> i64
    %c = func.call @quic_ep_stat(%ep, %k11) : (!llvm.ptr, i64) -> i64
    %d = func.call @quic_ep_stat(%ep, %k12) : (!llvm.ptr, i64) -> i64
    %e = func.call @quic_ep_stat(%ep, %k15) : (!llvm.ptr, i64) -> i64
    %f = func.call @h3_stat(%c1) : (i64) -> i64
    %p0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %p5 = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %a, %p0 : i64, !llvm.ptr
    llvm.store %b, %p1 : i64, !llvm.ptr
    llvm.store %c, %p2 : i64, !llvm.ptr
    llvm.store %d, %p3 : i64, !llvm.ptr
    llvm.store %e, %p4 : i64, !llvm.ptr
    llvm.store %f, %p5 : i64, !llvm.ptr
    return
  }
  func.func private @delta(%now: !llvm.ptr, %base: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %now[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q = llvm.getelementptr %base[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %a = llvm.load %p : !llvm.ptr -> i64
    %b = llvm.load %q : !llvm.ptr -> i64
    %d = arith.subi %a, %b : i64
    return %d : i64
  }

  func.func private @session(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %c443 = arith.constant 443 : i64
    %to = arith.constant 30000000000 : i64
    %longto = arith.constant 170000000000 : i64
    %line = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    %base = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %now = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %n = func.call @read_line(%s, %line, %c64, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %mr = llvm.mlir.addressof @s_mode_retry : !llvm.ptr
    %mz = llvm.mlir.addressof @s_mode_zrtt : !llvm.ptr
    %mj = llvm.mlir.addressof @s_mode_reject : !llvm.ptr
    %isr = func.call @is(%line, %n, %mr, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %isz = func.call @is(%line, %n, %mz, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %isj = func.call @is(%line, %n, %mj, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %mm = llvm.mlir.addressof @m_mode : !llvm.ptr
    llvm.call @puts(%mm) : (!llvm.ptr) -> ()
    %pos = arith.cmpi sgt, %n, %c0 : i64
    scf.if %pos {
      %end = llvm.getelementptr %line[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z8 = arith.constant 0 : i8
      llvm.store %z8, %end : i8, !llvm.ptr
      llvm.call @puts(%line) : (!llvm.ptr) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %a = arith.ori %isr, %isz : i1
    %known = arith.ori %a, %isj : i1
    cf.cond_br %known, ^start, ^bad
  ^bad:
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^start:
    %h3cfg = func.call @t_tls_server_cfg() : () -> !llvm.ptr
    %rs_s = func.call @h3_start(%c443, %h3cfg) : (i64, !llvm.ptr) -> i64
    %rs_t = func.call @http_test_routes() : () -> i64
    %rs_tbad = arith.cmpi ne, %rs_t, %c0 : i64
    %rs = arith.select %rs_tbad, %rs_t, %rs_s : i64
    %ep = func.call @h3_endpoint() : () -> !llvm.ptr
    %rsbad = arith.cmpi ne, %rs, %c0 : i64
    cf.cond_br %rsbad, ^bad, ^config
  ^config:
    %pol = arith.select %isr, %c1, %c2 : i64
    %r1 = func.call @quic_ep_set_retry(%ep, %pol) : (!llvm.ptr, i64) -> i64
    %em = arith.select %isj, %c2, %c1 : i64
    %r2 = func.call @h3_early(%em) : (i64) -> i64
    func.call @snapshot(%ep, %base) : (!llvm.ptr, !llvm.ptr) -> ()
    %rd = llvm.mlir.addressof @s_ready : !llvm.ptr
    %w = llvm.call @tcp_send(%s, %rd, %c6, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %n2 = func.call @read_line(%s, %line, %c64, %longto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %sk = llvm.mlir.addressof @s_stats : !llvm.ptr
    %iss = func.call @is(%line, %n2, %sk, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %iss, ^report, ^fail
  ^report:
    func.call @snapshot(%ep, %now) : (!llvm.ptr, !llvm.ptr) -> ()
    %out = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    %l0 = llvm.mlir.addressof @k0 : !llvm.ptr
    %l1 = llvm.mlir.addressof @k1 : !llvm.ptr
    %l2 = llvm.mlir.addressof @k2 : !llvm.ptr
    %l3 = llvm.mlir.addressof @k3 : !llvm.ptr
    %l4 = llvm.mlir.addressof @k4 : !llvm.ptr
    %l5 = llvm.mlir.addressof @k5 : !llvm.ptr
    %d0 = func.call @delta(%now, %base, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d1 = func.call @delta(%now, %base, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d2 = func.call @delta(%now, %base, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d3 = func.call @delta(%now, %base, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d4 = func.call @delta(%now, %base, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d5 = func.call @delta(%now, %base, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %q0 = func.call @put(%out, %c0, %l0, %c17) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q1 = func.call @put_dec(%out, %q0, %d0) : (!llvm.ptr, i64, i64) -> i64
    %q2 = func.call @put(%out, %q1, %l1, %c14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q3 = func.call @put_dec(%out, %q2, %d1) : (!llvm.ptr, i64, i64) -> i64
    %q4 = func.call @put(%out, %q3, %l2, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q5 = func.call @put_dec(%out, %q4, %d2) : (!llvm.ptr, i64, i64) -> i64
    %q6 = func.call @put(%out, %q5, %l3, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q7 = func.call @put_dec(%out, %q6, %d3) : (!llvm.ptr, i64, i64) -> i64
    %q8 = func.call @put(%out, %q7, %l4, %c14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q9 = func.call @put_dec(%out, %q8, %d4) : (!llvm.ptr, i64, i64) -> i64
    %c10l = arith.constant 10 : i64
    %q10 = func.call @put(%out, %q9, %l5, %c10l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q11 = func.call @put_dec(%out, %q10, %d5) : (!llvm.ptr, i64, i64) -> i64
    %nlp = llvm.getelementptr %out[%q11] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %nlp : i8, !llvm.ptr
    %q12 = arith.addi %q11, %c1 : i64
    %w2 = llvm.call @tcp_send(%s, %out, %q12, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @puts(%mm) : (!llvm.ptr) -> ()
    %term = llvm.getelementptr %out[%q11] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z8b = arith.constant 0 : i8
    llvm.store %z8b, %term : i8, !llvm.ptr
    llvm.call @puts(%out) : (!llvm.ptr) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %n3 = func.call @read_line(%s, %line, %c64, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %dk = llvm.mlir.addressof @s_doneok : !llvm.ptr
    %ok = func.call @is(%line, %n3, %dk, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    // Back to the defaults for later tests in this boot.
    %r3 = func.call @quic_ep_set_retry(%ep, %c2) : (!llvm.ptr, i64) -> i64
    %r4 = func.call @h3_early(%c1) : (i64) -> i64
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    %res = arith.select %ok, %c0, %c2 : i64
    return %res : i64
  ^fail:
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    return %c2 : i64
  }

  func.func @test_quic_host_cases() -> i64 attributes {test.cases = "quic-retry,quic-0rtt,quic-0rtt-reject", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %dev = arith.cmpi ne, %np, %c0 : i64
    %lease = scf.if %dev -> (i1) {
      %t = arith.constant 20000000000 : i64
      %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %lease -> (i64) {
      %host = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %gw = llvm.call @t_gateway4() : () -> i64
      llvm.call @ipa_set4(%host, %gw) : (!llvm.ptr, i64) -> ()
      %kp_ctrl = llvm.mlir.addressof @k_ctrl : !llvm.ptr
      %kl_ctrl = arith.constant 4 : i64
      %port = llvm.call @t_port(%kp_ctrl, %kl_ctrl) : (!llvm.ptr, i64) -> i64
      %cto = arith.constant 3000000000 : i64
      %ti = llvm.call @tcp_connect(%host, %port, %cto) : (!llvm.ptr, i64, i64) -> i64
      %conn = arith.cmpi sge, %ti, %c0 : i64
      %x = scf.if %conn -> (i64) {
        %s = llvm.inttoptr %ti : i64 to !llvm.ptr
        %v = func.call @session(%s) : (!llvm.ptr) -> i64
        llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
        scf.yield %v : i64
      } else {
        %m = llvm.mlir.addressof @m_nopeer : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %e = arith.subi %c0, %ti : i64
        llvm.call @putu64(%e) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
        %nopeer = arith.constant 91 : i64
        scf.yield %nopeer : i64
      }
      llvm.call @free(%host) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      %m = llvm.mlir.addressof @m_nodev : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %nodev = arith.constant 90 : i64
      scf.yield %nodev : i64
    }
    return %r : i64
  }
}
