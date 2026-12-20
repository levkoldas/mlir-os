// `net nc [--urgent] [--cc <name>] <host|ip> <port> [text...]`: a TCP
// client in the style
// of netcat.  Connects (net_connect_name: an address literal or a DNS name
// with Happy Eyeballs, 5 s), prints "nc: connected to <addr>:<port>"
// (tcp_peer), sends the text words joined by single spaces plus a newline
// (with --urgent through tcp_send_urgent: the last byte is the urgent
// byte, RFC 9293 §3.8.5), half-closes (tcp_shutdown write), then prints
// what the peer sends until it closes or 5 s pass without data.  Urgent
// data from the peer is reported where it sits in the stream: at the
// urgent mark (tcp_urgent_mark = 0) the out-of-band byte is read with
// tcp_recv_oob and shown as "[urgent 0xNN]".  --cc selects the
// connection's congestion controller (tcp_setopt option 5, net/cc.mlir
// names; e.g. ledbat for a background transfer).  Finally one line of
// tcp_info: smoothed and latest RTT (us), cwnd (bytes), the controller
// and its two details (cc_detail: CUBIC W_max bytes and K ns, BBR max_bw
// bytes/s and min_rtt ns, Vegas BaseRTT ns and Diff bytes, LEDBAT base
// and queuing delay ns), retransmissions and the receive reassembly span
// (bytes).
// Cost: O(bytes received); one 4 KiB buffer.
module {
  llvm.mlir.global external constant @sh_usage_net() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_urgent("--urgent\00")
  llvm.mlir.global internal constant @e_nc("net nc\00")
  llvm.mlir.global internal constant @m_conn("nc: connected to \00")
  llvm.mlir.global internal constant @m_urg("[urgent 0x\00")
  llvm.mlir.global internal constant @m_info("nc: srtt_us=\00")
  llvm.mlir.global internal constant @m_lat(" latest_rtt_us=\00")
  llvm.mlir.global internal constant @m_cwnd(" cwnd=\00")
  llvm.mlir.global internal constant @s_cc("--cc\00")
  llvm.mlir.global internal constant @m_cc(" cc=\00")
  llvm.mlir.global internal constant @m_d0(" detail=\00")
  llvm.mlir.global internal constant @m_d1(",\00")
  llvm.mlir.global internal constant @m_retx(" retrans=\00")
  llvm.mlir.global internal constant @m_ooo(" ooo=\00")
  llvm.mlir.global internal constant @hexdig("0123456789abcdef")

  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ipa_format(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @net_connect_name(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @tcp_peer(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send_urgent(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv_oob(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcp_urgent_mark(!llvm.ptr) -> i64
  llvm.func @tcp_shutdown(!llvm.ptr, i64) -> i64
  llvm.func @tcp_info(!llvm.ptr, !llvm.ptr)
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @tcp_setopt(!llvm.ptr, i64, i64) -> i64
  llvm.func @cc_by_name(!llvm.ptr, i64) -> i64
  llvm.func @cc_name(i64) -> !llvm.ptr

  func.func private @sh_arg_join_into(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  // " <label><out[i] / div>".
  func.func private @kv(%ctx: !llvm.ptr, %label: !llvm.ptr, %info: !llvm.ptr, %i: i64, %div: i64) {
    %p = llvm.getelementptr %info[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %q = arith.divui %v, %div : i64
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    %u = llvm.call @sh_putu(%ctx, %q) : (!llvm.ptr, i64) -> i64
    return
  }

  // The message: words first..argc-1 joined by spaces, then "\n"; its
  // length (buf holds cap bytes).
  func.func private @message(%ctx: !llvm.ptr, %first: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %lf = arith.constant 10 : i8
    %room = arith.subi %cap, %c1 : i64
    %n = func.call @sh_arg_join_into(%ctx, %first, %buf, %room) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %lf, %e : i8, !llvm.ptr
    %len = arith.addi %n, %c1 : i64
    return %len : i64
  }


  // Reads until end of stream, an error or 5 s of silence, reporting the
  // urgent byte at its mark.
  func.func private @drain(%ctx: !llvm.ptr, %s: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %t5 = arith.constant 5000000000 : i64
    %true = arith.constant true
    %ob = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %hex = llvm.mlir.addressof @hexdig : !llvm.ptr
    %mu = llvm.mlir.addressof @m_urg : !llvm.ptr
    scf.while (%go = %true) : (i1) -> () {
      scf.condition(%go)
    } do {
      %mark = llvm.call @tcp_urgent_mark(%s) : (!llvm.ptr) -> i64
      %at = arith.cmpi eq, %mark, %c0 : i64
      scf.if %at {
        %o = llvm.call @tcp_recv_oob(%s, %ob) : (!llvm.ptr, !llvm.ptr) -> i64
        %got = arith.cmpi eq, %o, %c1 : i64
        scf.if %got {
          %b8 = llvm.load %ob : !llvm.ptr -> i8
          %b = arith.extui %b8 : i8 to i64
          %hi = arith.shrui %b, %c4 : i64
          %lo = arith.andi %b, %c15 : i64
          %hp = llvm.getelementptr %hex[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %lp = llvm.getelementptr %hex[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %hc = llvm.load %hp : !llvm.ptr -> i8
          %lc = llvm.load %lp : !llvm.ptr -> i8
          func.call @str(%ctx, %mu) : (!llvm.ptr, !llvm.ptr) -> ()
          %w1 = llvm.call @sh_putc(%ctx, %hc) : (!llvm.ptr, i8) -> i64
          %w2 = llvm.call @sh_putc(%ctx, %lc) : (!llvm.ptr, i8) -> i64
          %rb = arith.constant 93 : i8
          %w3 = llvm.call @sh_putc(%ctx, %rb) : (!llvm.ptr, i8) -> i64
        }
      }
      %n = llvm.call @tcp_recv(%s, %buf, %cap, %t5) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %more = arith.cmpi sgt, %n, %c0 : i64
      scf.if %more {
        %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
      scf.yield %more : i1
    }
    return
  }

  func.func @net_cmd_nc(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %c65535 = arith.constant 65535 : i64
    %cap = arith.constant 4096 : i64
    %t5 = arith.constant 5000000000 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %su = llvm.mlir.addressof @s_urgent : !llvm.ptr
    %urg = llvm.call @sh_arg_is(%ctx, %c2, %su) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %hi0 = arith.select %urg, %c3, %c2 : i64
    // --cc <name>
    %sc = llvm.mlir.addressof @s_cc : !llvm.ptr
    %hascc = llvm.call @sh_arg_is(%ctx, %hi0, %sc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ni = arith.addi %hi0, %c1 : i64
    %hi2 = arith.addi %hi0, %c2 : i64
    %hi = arith.select %hascc, %hi2, %hi0 : i64
    %namein = arith.cmpi ugt, %argc, %ni : i64
    %lookup = arith.andi %hascc, %namein : i1
    %m1 = arith.constant -1 : i64
    %ccid = scf.if %lookup -> (i64) {
      %na = llvm.call @sh_arg(%ctx, %ni) : (!llvm.ptr, i64) -> !llvm.ptr
      %nl = llvm.call @sh_arglen(%ctx, %ni) : (!llvm.ptr, i64) -> i64
      %x = llvm.call @cc_by_name(%na, %nl) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    %pi = arith.addi %hi, %c1 : i64
    %ti = arith.addi %pi, %c1 : i64
    %enough = arith.cmpi ugt, %argc, %pi : i64
    %m = llvm.mlir.addressof @e_nc : !llvm.ptr
    %r = scf.if %enough -> (i64) {
      %pa = llvm.call @sh_arg(%ctx, %pi) : (!llvm.ptr, i64) -> !llvm.ptr
      %pl = llvm.call @sh_arglen(%ctx, %pi) : (!llvm.ptr, i64) -> i64
      %pp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %pp : i64, !llvm.ptr
      %pe = llvm.call @sh_parse_u64(%pa, %pl, %pp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %port = llvm.load %pp : !llvm.ptr -> i64
      %pok0 = arith.cmpi eq, %pe, %c0 : i64
      %pnz = arith.cmpi ne, %port, %c0 : i64
      %pbig = arith.cmpi ule, %port, %c65535 : i64
      %pok1 = arith.andi %pok0, %pnz : i1
      %pok = arith.andi %pok1, %pbig : i1
      %hasmsg = arith.cmpi ugt, %argc, %ti : i64
      // --urgent needs text to mark.
      %true = arith.constant true
      %nomsg = arith.xori %hasmsg, %true : i1
      %badurg = arith.andi %urg, %nomsg : i1
      %goodurg = arith.xori %badurg, %true : i1
      %ok0 = arith.andi %pok, %goodurg : i1
      %ccok0 = arith.cmpi sge, %ccid, %c0 : i64
      %nocc = arith.xori %hascc, %true : i1
      %ccok = arith.ori %nocc, %ccok0 : i1
      %ok = arith.andi %ok0, %ccok : i1
      %r2 = scf.if %ok -> (i64) {
        %host = llvm.call @sh_arg(%ctx, %hi) : (!llvm.ptr, i64) -> !llvm.ptr
        %hl = llvm.call @sh_arglen(%ctx, %hi) : (!llvm.ptr, i64) -> i64
        %sv = llvm.call @net_connect_name(%host, %hl, %port, %t5) : (!llvm.ptr, i64, i64, i64) -> i64
        %connected = arith.cmpi sge, %sv, %c0 : i64
        %r3 = scf.if %connected -> (i64) {
          %s = llvm.inttoptr %sv : i64 to !llvm.ptr
          scf.if %hascc {
            %c5o = arith.constant 5 : i64
            %so = llvm.call @tcp_setopt(%s, %c5o, %ccid) : (!llvm.ptr, i64, i64) -> i64
          }
          %pa16 = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
          %rp = llvm.call @tcp_peer(%s, %pa16) : (!llvm.ptr, !llvm.ptr) -> i64
          %mc = llvm.mlir.addressof @m_conn : !llvm.ptr
          func.call @str(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
          %txt = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
          %tn = llvm.call @ipa_format(%pa16, %txt, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %w0 = llvm.call @sh_write(%ctx, %txt, %tn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %colon = arith.constant 58 : i8
          %w1 = llvm.call @sh_putc(%ctx, %colon) : (!llvm.ptr, i8) -> i64
          %u0 = llvm.call @sh_putu(%ctx, %rp) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
          %se = scf.if %hasmsg -> (i64) {
            %len = func.call @message(%ctx, %ti, %buf, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %x = scf.if %urg -> (i64) {
              %y = llvm.call @tcp_send_urgent(%s, %buf, %len, %t5) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
              scf.yield %y : i64
            } else {
              %y = llvm.call @tcp_send(%s, %buf, %len, %t5) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
              scf.yield %y : i64
            }
            scf.yield %x : i64
          } else {
            scf.yield %c0 : i64
          }
          %sh = llvm.call @tcp_shutdown(%s, %c1) : (!llvm.ptr, i64) -> i64
          func.call @drain(%ctx, %s, %buf, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          %niw = layout.constant @TCP_INFO_WORDS
          %info = llvm.alloca %niw x i64 : (i64) -> !llvm.ptr
          llvm.call @tcp_info(%s, %info) : (!llvm.ptr, !llvm.ptr) -> ()
          %mi = llvm.mlir.addressof @m_info : !llvm.ptr
          %i4 = arith.constant 4 : i64
          %p4 = llvm.getelementptr %info[%i4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %srtt = llvm.load %p4 : !llvm.ptr -> i64
          %srtt_us = arith.divui %srtt, %c1000 : i64
          func.call @str(%ctx, %mi) : (!llvm.ptr, !llvm.ptr) -> ()
          %u1 = llvm.call @sh_putu(%ctx, %srtt_us) : (!llvm.ptr, i64) -> i64
          %ml = llvm.mlir.addressof @m_lat : !llvm.ptr
          %i32 = arith.constant 32 : i64
          func.call @kv(%ctx, %ml, %info, %i32, %c1000) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %mcw = llvm.mlir.addressof @m_cwnd : !llvm.ptr
          func.call @kv(%ctx, %mcw, %info, %c2, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %mccl = llvm.mlir.addressof @m_cc : !llvm.ptr
          func.call @str(%ctx, %mccl) : (!llvm.ptr, !llvm.ptr) -> ()
          %i34 = arith.constant 34 : i64
          %p34 = llvm.getelementptr %info[%i34] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %cid = llvm.load %p34 : !llvm.ptr -> i64
          %cn = llvm.call @cc_name(%cid) : (i64) -> !llvm.ptr
          func.call @str(%ctx, %cn) : (!llvm.ptr, !llvm.ptr) -> ()
          %md0 = llvm.mlir.addressof @m_d0 : !llvm.ptr
          %i30 = arith.constant 30 : i64
          func.call @kv(%ctx, %md0, %info, %i30, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %md1 = llvm.mlir.addressof @m_d1 : !llvm.ptr
          %i31 = arith.constant 31 : i64
          func.call @kv(%ctx, %md1, %info, %i31, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %mr = llvm.mlir.addressof @m_retx : !llvm.ptr
          %i13 = arith.constant 13 : i64
          func.call @kv(%ctx, %mr, %info, %i13, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %mo = llvm.mlir.addressof @m_ooo : !llvm.ptr
          %i33 = arith.constant 33 : i64
          func.call @kv(%ctx, %mo, %info, %i33, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
          %serr = arith.cmpi slt, %se, %c0 : i64
          %r4 = scf.if %serr -> (i64) {
            %f = llvm.call @sh_fail(%ctx, %m, %se) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %f : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %r4 : i64
        } else {
          %f = llvm.call @sh_fail(%ctx, %m, %sv) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %r3 : i64
      } else {
        %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %r2 : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_net : !llvm.ptr
      %f = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }
}
