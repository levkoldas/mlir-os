// TCP input (net/tcp_in.mlir): segment parsing, the state machine for
// arriving segments, SYN cookies, tcp_input and receive-buffer
// right-sizing.
//
// Arriving segments (RFC 9293 §3.10.7): header length and checksum
// checked, broadcast/multicast destinations dropped.  CLOSED (no TCB): RST
// per §3.10.7.1.  LISTEN: RST for an ACK, a SYN creates a SYN-RECEIVED
// child (bounded SYN queue: at most `backlog` half-open children and
// `backlog` established ones waiting for accept) answered with SYN-ACK;
// with the SYN queue full the SYN-ACK carries a SYN cookie instead (RFC
// 4987, below), with the accept queue full the SYN is dropped and the
// peer retransmits.  SYN-SENT: §3.10.7.3.
// Synchronized states, in order: PAWS (RFC 7323 §5.3, TS.Recent older than
// 24 days is ignored), the acceptability test (with the zero-window
// allowance for ACK/RST processing), RST (RFC 5961 §3.2: exact match
// resets, in-window draws a challenge ACK), SYN (RFC 5961 §4: challenge
// ACK; a retransmitted SYN in SYN-RECEIVED re-sends the SYN-ACK), ACK (RFC
// 5961 §5.2 range check, SYN-RECEIVED -> ESTABLISHED and the accept queue,
// tcpo_ack, FIN acknowledged transitions), TS.Recent update (RFC 7323 §4.3
// rule: SEG.TSval >= TS.Recent and SEG.SEQ <= Last.ACK.sent), URG (below),
// text (copied into the reassembly buffer at its stream offset;
// out-of-order or hole-filling data is acknowledged at once with SACK
// blocks; data for an orphaned FIN-WAIT connection resets it), FIN
// (processed when every byte before it has arrived, remembered
// otherwise).  Challenge ACKs share one system-wide budget of 1000 per
// second on average (RFC 5961 §7, challenge_ok).
//
// ECN (RFC 3168).  An active open sends an ECN-setup SYN (ECE|CWR; a
// retransmitted SYN does not, §6.1.1.1); a passive child accepts ECN when
// the SYN was ECN-setup and answers ECE.  On an ECN connection new data
// leaves as ECT(0); a CE-marked data segment makes every following ACK
// carry ECE until a segment with CWR arrives (and is ACKed at once); an
// ECE reduces cwnd through cc_on_ecn (net/cc.mlir) once per window of data
// and the next new data segment carries CWR (net/tcp_out.mlir).
//
// D-SACK (RFC 2883): on SACK connections a segment carrying duplicate
// text (wholly below rcv.nxt and dropped by the acceptability or PAWS
// test, §4.3, or partly duplicate: tcp_rbuf's first duplicate sub-range,
// §4.2) leaves a pending D-SACK block; the immediate ACK it draws reports
// it as the first SACK block, once (§4 rules 1-5).  A due ACK with SACK
// information goes out as a pure ACK before any data segment.  The
// sender's use of D-SACKs is in net/tcp_out.mlir.
//
// Urgent data (RFC 9293 §3.8.5, §3.10.7.4 sixth check; RFC 6093).  The
// urgent pointer points to the octet after the urgent data (MUST-62, RFC
// 6093 §4 resolving RFC 1122 §4.2.2.4).  Sending: tcpi_write with urg
// moves SND.UP to the end of the queued data; every later segment whose
// SEG.SEQ is below SND.UP carries URG (tcp_out).  Receiving, in
// ESTABLISHED and FIN-WAIT: the urgent byte SEG.UP - 1 becomes the mark
// unless it was already read or received or is not beyond the current
// mark; the reader is woken.  BSD semantics follow: reads stop at the
// mark; by default the urgent byte is out of band (taken by
// tcp_recv_oob, skipped in the stream; a newer mark drops an unread
// out-of-band byte at the read position); with OOBINLINE (RFC 6093 §6)
// it is read in line.  One urgent byte is held (RFC 6093 §3.3).
//
// ICMP errors (tcp_icmp_error, from net/icmp4.mlir icmp_err_deliver for
// ICMP and ICMPv6, RFC 1122 §4.2.3.9, RFC 4443 §3, RFC 5927).  The quoted
// segment names the connection by its 4-tuple; its sequence number must
// lie in [SND.UNA, SND.NXT) (RFC 5927 §4.1: an off-path attacker has to
// guess it), else the message is ignored.  Kinds: a path MTU report
// (Fragmentation Needed / Packet Too Big, RFC 1191 §6.3, RFC 8201 §5.2)
// lowers the route's path MTU (pmtu_update) only after this check (RFC
// 5927 §7.2) and, once synchronized, the send MSS with an immediate
// retransmission of every longer outstanding segment (tcpo_mtu_reduced);
// a hard error (port / protocol unreachable, administratively prohibited)
// aborts a connection in SYN-SENT or SYN-RECEIVED with that error;
// anything else, and hard errors on synchronized connections (RFC 5927
// §4.2), is recorded as the soft error (Linux sk_err_soft) that a later
// timeout reports instead of -ETIMEDOUT (net/tcp_timer.mlir) and that new
// acknowledged data clears.  No PLPMTUD probing (RFC 4821 / 8899) runs, so
// the ICMP report is the only path MTU signal; datagrams leave with DF
// set (net/tcp_out.mlir) and the IP layers report a segment above a
// lowered path MTU back here as a local Fragmentation Needed.  O(1)
// besides the lookup and the O(records) MTU scan.
module {
  func.func private @tcp_tab_lock2(i64, i64)
  func.func private @tcp_tab_unlock2(i64, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @rcu_read_lock()
  llvm.func @pkt_linear_len(!llvm.ptr) -> i64
  llvm.func @rcu_read_unlock()
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @l4_csum_ok(!llvm.ptr) -> i1
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ip6_nd_confirm(!llvm.ptr)
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @rbuf_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @rbuf_size(!llvm.ptr) -> i64
  llvm.func @rbuf_grow(!llvm.ptr, i64) -> i64
  llvm.func @rbuf_nxt(!llvm.ptr) -> i64
  llvm.func @rbuf_ooo(!llvm.ptr) -> i64
  llvm.func @rbuf_head(!llvm.ptr) -> i64
  llvm.func @rbuf_dup(!llvm.ptr, i64, i64, !llvm.ptr) -> i1
  llvm.func @rbuf_byte(!llvm.ptr, i64) -> i64
  llvm.func @rbuf_skip(!llvm.ptr, i64) -> i64
  llvm.func @rtt_sample(!llvm.ptr, i64)
  llvm.func @tcpo_output(!llvm.ptr, i64)
  llvm.func @tcpo_build(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @tcpo_send_ack(!llvm.ptr)
  llvm.func @tcpo_send_rst(!llvm.ptr)
  llvm.func @tcpo_send_syn(!llvm.ptr)
  llvm.func @tcpo_ack(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tcpo_una_seq(!llvm.ptr) -> i64
  llvm.func @tcpo_nxt_seq(!llvm.ptr) -> i64
  llvm.func @tcpo_rcv_nxt_seq(!llvm.ptr) -> i64
  llvm.func @tcpo_mtu_reduced(!llvm.ptr, i64, i64)
  llvm.func @pmtu_update(!llvm.ptr, i64)
  func.func private @tcp_has(!llvm.ptr, i64) -> i1
  func.func private @tcp_fset(!llvm.ptr, i64)
  func.func private @tcp_fclr(!llvm.ptr, i64)
  func.func private @tcp_state(!llvm.ptr) -> i64
  func.func private @tcp_set_state(!llvm.ptr, i64)
  func.func private @tcp_sdiff(i64, i64) -> i64
  func.func private @tcp_count(i64)
  func.func private @tcp_ref_get(!llvm.ptr)
  func.func private @tcp_ref_put(!llvm.ptr)
  func.func private @tcp_note_wake(!llvm.ptr, i64)
  func.func private @tcp_lock(!llvm.ptr)
  func.func private @tcp_xmit(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @tcp_unlock_tx(!llvm.ptr)
  func.func private @tcp_tcb_bucket(!llvm.ptr) -> i64
  func.func private @tcp_link(!llvm.ptr)
  func.func private @tcp_scan(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @tcp_lookup(!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @tcp_timer_update(!llvm.ptr)
  func.func private @tcp_tcb_new() -> !llvm.ptr
  func.func private @tcp_tcb_discard(!llvm.ptr)
  func.func private @tcp_tuple_hash(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  func.func private @tcp_init_seq(!llvm.ptr)
  func.func private @tcp_mss_for(!llvm.ptr) -> i64
  func.func private @tcp_conn_setup(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tcp_set_closed(!llvm.ptr, i64)
  func.func private @tcp_enter_timewait(!llvm.ptr, i64)
  func.func private @tcp_join_accept(!llvm.ptr) -> i1

  // Challenge-ACK budget (RFC 5961 §7): start of the current one-second
  // window (far in the past at boot) and the ACKs still allowed in it.
  llvm.mlir.global internal @chal_start(-4611686018427387904 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @chal_left(0 : i64) {alignment = 8 : i64} : i64
  // Time of the last SYN cookie sent (ns, 0 never): ACKs to a listener
  // are checked as cookies only within two cookie periods of it.
  llvm.mlir.global internal @cookie_last(0 : i64) {alignment = 8 : i64} : i64
  // MSS values a cookie can encode (3-bit index).
  llvm.mlir.global internal constant @cookie_mss(dense<[536, 1220, 1340, 1400, 1440, 1460, 4312, 8960]> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>

  //===-- arriving segments -----------------------------------------------===//

  func.func private @parse_opts(%seg: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %e = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %kindp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kind8 = llvm.load %kindp : !llvm.ptr -> i8
      %kind = arith.extui %kind8 : i8 to i64
      %eol = arith.cmpi eq, %kind, %c0 : i64
      %nop = arith.cmpi eq, %kind, %c1 : i64
      %ni = scf.if %eol -> (i64) {
        scf.yield %n : i64
      } else {
        %x = scf.if %nop -> (i64) {
          %i1 = arith.addi %i, %c1 : i64
          scf.yield %i1 : i64
        } else {
          %i1 = arith.addi %i, %c1 : i64
          %haslen = arith.cmpi slt, %i1, %n : i64
          %y = scf.if %haslen -> (i64) {
            %lenp = llvm.getelementptr %p[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %len8 = llvm.load %lenp : !llvm.ptr -> i8
            %len = arith.extui %len8 : i8 to i64
            %end = arith.addi %i, %len : i64
            %short = arith.cmpi slt, %len, %c2 : i64
            %over = arith.cmpi sgt, %end, %n : i64
            %bad = arith.ori %short, %over : i1
            %z = scf.if %bad -> (i64) {
              scf.yield %n : i64
            } else {
              %i2 = arith.addi %i, %c2 : i64
              %body = llvm.getelementptr %p[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %k2 = arith.cmpi eq, %kind, %c2 : i64
              %l4 = arith.cmpi eq, %len, %c4 : i64
              %mss = arith.andi %k2, %l4 : i1
              scf.if %mss {
                %v = llvm.call @be16_ld(%body) : (!llvm.ptr) -> i64
                layout.store %v, %seg, @tcp_seg::@mss : i64, !llvm.ptr
              }
              %k3 = arith.cmpi eq, %kind, %c3 : i64
              %l3 = arith.cmpi eq, %len, %c3 : i64
              %ws = arith.andi %k3, %l3 : i1
              scf.if %ws {
                %v_b = llvm.load %body : !llvm.ptr -> i8
                %v = arith.extui %v_b : i8 to i64
                %v14 = arith.minui %v, %c14 : i64
                layout.store %v14, %seg, @tcp_seg::@wshift : i64, !llvm.ptr
              }
              %k4 = arith.cmpi eq, %kind, %c4 : i64
              %l2 = arith.cmpi eq, %len, %c2 : i64
              %sp = arith.andi %k4, %l2 : i1
              scf.if %sp {
                layout.store %c1, %seg, @tcp_seg::@sack_ok : i64, !llvm.ptr
              }
              %k5 = arith.cmpi eq, %kind, %c5 : i64
              %bl = arith.subi %len, %c2 : i64
              %c7m = arith.constant 7 : i64
              %blm = arith.andi %bl, %c7m : i64
              %al = arith.cmpi eq, %blm, %c0 : i64
              %ge = arith.cmpi sge, %len, %c10 : i64
              %s1 = arith.andi %k5, %al : i1
              %sk = arith.andi %s1, %ge : i1
              scf.if %sk {
                %nb0 = arith.shrui %bl, %c3 : i64
                %nb = arith.minui %nb0, %c4 : i64
                layout.store %nb, %seg, @tcp_seg::@nblocks : i64, !llvm.ptr
                layout.store %body, %seg, @tcp_seg::@blocks : !llvm.ptr, !llvm.ptr
              }
              %k8 = arith.cmpi eq, %kind, %c8 : i64
              %l10 = arith.cmpi eq, %len, %c10 : i64
              %ts = arith.andi %k8, %l10 : i1
              scf.if %ts {
                layout.store %c1, %seg, @tcp_seg::@ts_ok : i64, !llvm.ptr
                %tv = llvm.call @be32_ld(%body) : (!llvm.ptr) -> i64
                layout.store %tv, %seg, @tcp_seg::@tsval : i64, !llvm.ptr
                %b4 = llvm.getelementptr %body[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %te = llvm.call @be32_ld(%b4) : (!llvm.ptr) -> i64
                layout.store %te, %seg, @tcp_seg::@tsecr : i64, !llvm.ptr
              }
              scf.yield %end : i64
            }
            scf.yield %z : i64
          } else {
            scf.yield %n : i64
          }
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      scf.yield %ni : i64
    }
    return
  }

  // Places the segment's data at receive offset off: the head buffer's
  // part, then each piece of its fragment chain where it lies (no
  // linearizing copy).  Returns how far rcv.nxt advanced (rbuf_put).
  // O(data bytes + pieces).
  func.func private @put_data(%rb: !llvm.ptr, %off: i64, %seg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %data = layout.load %seg, @tcp_seg::@data : !llvm.ptr -> !llvm.ptr
    %dlen = layout.load %seg, @tcp_seg::@data_len : !llvm.ptr -> i64
    %hlen = layout.load %seg, @tcp_seg::@head_len : !llvm.ptr -> i64
    %frag = layout.load %seg, @tcp_seg::@frag : !llvm.ptr -> !llvm.ptr
    %a0 = llvm.call @rbuf_put(%rb, %off, %data, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rem0 = arith.subi %dlen, %hlen : i64
    %o0 = arith.addi %off, %hlen : i64
    %r:4 = scf.while (%c = %frag, %o = %o0, %rem = %rem0, %adv = %a0) : (!llvm.ptr, i64, i64, i64) -> (!llvm.ptr, i64, i64, i64) {
      %has = llvm.icmp "ne" %c, %null : !llvm.ptr
      %left = arith.cmpi sgt, %rem, %c0 : i64
      %more = arith.andi %has, %left : i1
      scf.condition(%more) %c, %o, %rem, %adv : !llvm.ptr, i64, i64, i64
    } do {
    ^bb0(%c: !llvm.ptr, %o: i64, %rem: i64, %adv: i64):
      %cf = llvm.call @pkt_frame(%c) : (!llvm.ptr) -> !llvm.ptr
      %cl = layout.load %c, @pkt::@len : !llvm.ptr -> i64
      %k = arith.minsi %cl, %rem : i64
      %a = llvm.call @rbuf_put(%rb, %o, %cf, %k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %adv1 = arith.addi %adv, %a : i64
      %o1 = arith.addi %o, %k : i64
      %r1 = arith.subi %rem, %k : i64
      %nx = layout.load %c, @pkt::@frag : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %o1, %r1, %adv1 : !llvm.ptr, i64, i64, i64
    }
    return %r#3 : i64
  }

  // Parses the segment into `seg`; false for a malformed or misdirected one.
  func.func private @parse(%pkt: !llvm.ptr, %seg: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %frame = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %flags = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %len = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
    %bc = arith.andi %flags, %c64 : i64
    %unicast = arith.cmpi eq, %bc, %c0 : i64
    %big = arith.cmpi sge, %len, %c20 : i64
    %ok0 = arith.andi %unicast, %big : i1
    %r = scf.if %ok0 -> (i1) {
      %h = llvm.getelementptr %frame[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b12_p = llvm.getelementptr %h[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b12_b = llvm.load %b12_p : !llvm.ptr -> i8
      %b12 = arith.extui %b12_b : i8 to i64
      %dw = arith.shrui %b12, %c4 : i64
      %doff = arith.shli %dw, %c2 : i64
      %d1 = arith.cmpi sge, %doff, %c20 : i64
      %d2 = arith.cmpi sle, %doff, %len : i64
      %dok = arith.andi %d1, %d2 : i1
      %x = scf.if %dok -> (i1) {
        %csum = llvm.call @l4_csum_ok(%pkt) : (!llvm.ptr) -> i1
        scf.if %csum {
          // Defaults: no MSS, no window shift, no SACK / timestamps.
          layout.store %c0, %seg, @tcp_seg::@mss : i64, !llvm.ptr
          layout.store %m1, %seg, @tcp_seg::@wshift : i64, !llvm.ptr
          layout.store %c0, %seg, @tcp_seg::@sack_ok : i64, !llvm.ptr
          layout.store %c0, %seg, @tcp_seg::@ts_ok : i64, !llvm.ptr
          layout.store %c0, %seg, @tcp_seg::@nblocks : i64, !llvm.ptr
          %sport = llvm.call @be16_ld(%h) : (!llvm.ptr) -> i64
          %h2 = llvm.getelementptr %h[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dport = llvm.call @be16_ld(%h2) : (!llvm.ptr) -> i64
          layout.store %sport, %seg, @tcp_seg::@sport : i64, !llvm.ptr
          layout.store %dport, %seg, @tcp_seg::@dport : i64, !llvm.ptr
          %h4 = llvm.getelementptr %h[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %seqv = llvm.call @be32_ld(%h4) : (!llvm.ptr) -> i64
          layout.store %seqv, %seg, @tcp_seg::@seq : i64, !llvm.ptr
          %h8 = llvm.getelementptr %h[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ack = llvm.call @be32_ld(%h8) : (!llvm.ptr) -> i64
          layout.store %ack, %seg, @tcp_seg::@ack : i64, !llvm.ptr
          %tf_p = llvm.getelementptr %h[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %tf_b = llvm.load %tf_p : !llvm.ptr -> i8
          %tf = arith.extui %tf_b : i8 to i64
          layout.store %tf, %seg, @tcp_seg::@flags : i64, !llvm.ptr
          %h14 = llvm.getelementptr %h[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %wnd = llvm.call @be16_ld(%h14) : (!llvm.ptr) -> i64
          layout.store %wnd, %seg, @tcp_seg::@window : i64, !llvm.ptr
          %c18u = arith.constant 18 : i64
          %h18 = llvm.getelementptr %h[%c18u] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %urp = llvm.call @be16_ld(%h18) : (!llvm.ptr) -> i64
          layout.store %urp, %seg, @tcp_seg::@urp : i64, !llvm.ptr
          %data = llvm.getelementptr %h[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %data, %seg, @tcp_seg::@data : !llvm.ptr, !llvm.ptr
          %dlen = arith.subi %len, %doff : i64
          layout.store %dlen, %seg, @tcp_seg::@data_len : i64, !llvm.ptr
          // Data beyond the head buffer stays in the fragment chain.
          %lin = llvm.call @pkt_linear_len(%pkt) : (!llvm.ptr) -> i64
          %dstart = arith.addi %l4, %doff : i64
          %inhead = arith.subi %lin, %dstart : i64
          %hlen = arith.minsi %dlen, %inhead : i64
          layout.store %hlen, %seg, @tcp_seg::@head_len : i64, !llvm.ptr
          %pfrag = layout.load %pkt, @pkt::@frag : !llvm.ptr -> !llvm.ptr
          layout.store %pfrag, %seg, @tcp_seg::@frag : !llvm.ptr, !llvm.ptr
          %ol = arith.subi %doff, %c20 : i64
          %op = llvm.getelementptr %h[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @parse_opts(%seg, %op, %ol) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          // Addresses from the IP header.
          %ip = llvm.getelementptr %frame[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %sa = layout.addr %seg, @tcp_seg::@src : !llvm.ptr
          %da = layout.addr %seg, @tcp_seg::@dst : !llvm.ptr
          %v6b = arith.andi %flags, %c8 : i64
          %v6 = arith.cmpi ne, %v6b, %c0 : i64
          scf.if %v6 {
            %s6 = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %d6 = llvm.getelementptr %ip[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.call @ipa_copy(%sa, %s6) : (!llvm.ptr, !llvm.ptr) -> ()
            llvm.call @ipa_copy(%da, %d6) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            %s4p = llvm.getelementptr %ip[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %d4p = llvm.getelementptr %ip[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %s4 = llvm.call @be32_ld(%s4p) : (!llvm.ptr) -> i64
            %d4 = llvm.call @be32_ld(%d4p) : (!llvm.ptr) -> i64
            llvm.call @ipa_set4(%sa, %s4) : (!llvm.ptr, i64) -> ()
            llvm.call @ipa_set4(%da, %d4) : (!llvm.ptr, i64) -> ()
          }
          // ECN field (RFC 3168 §5): the low two bits of the IPv4 TOS
          // byte, bits 4-5 of the second IPv6 header byte (the low bits of
          // the Traffic Class).
          %ib1p = llvm.getelementptr %ip[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ib1b = llvm.load %ib1p : !llvm.ptr -> i8
          %ib1 = arith.extui %ib1b : i8 to i64
          %c3e = arith.constant 3 : i64
          %ib1s = arith.shrui %ib1, %c4 : i64
          %e6 = arith.andi %ib1s, %c3e : i64
          %e4 = arith.andi %ib1, %c3e : i64
          %ecnf = arith.select %v6, %e6, %e4 : i64
          layout.store %ecnf, %seg, @tcp_seg::@ecn : i64, !llvm.ptr
        }
        scf.yield %csum : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      scf.yield %x : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Segment length in sequence space.
  func.func private @seg_len(%seg: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %tf = layout.load %seg, @tcp_seg::@flags : !llvm.ptr -> i64
    %d = layout.load %seg, @tcp_seg::@data_len : !llvm.ptr -> i64
    %f = arith.andi %tf, %c1 : i64
    %s0 = arith.andi %tf, %c2 : i64
    %s = arith.shrui %s0, %c1 : i64
    %a = arith.addi %d, %f : i64
    %r = arith.addi %a, %s : i64
    return %r : i64
  }

  func.func private @tflag(%seg: !llvm.ptr, %bit: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %tf = layout.load %seg, @tcp_seg::@flags : !llvm.ptr -> i64
    %b = arith.andi %tf, %bit : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  // RST for a segment without a connection (RFC 9293 §3.10.7.1).
  func.func private @rst_reply(%seg: !llvm.ptr) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %mask = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rst = func.call @tflag(%seg, %c4) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %go = arith.xori %rst, %true : i1
    scf.if %go {
      %pkt = llvm.call @pkt_alloc_cap(%c20) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %pkt, %null : !llvm.ptr
      scf.if %ok {
        %h = llvm.call @pkt_put(%pkt, %c20) : (!llvm.ptr, i64) -> !llvm.ptr
        %sp = layout.load %seg, @tcp_seg::@sport : !llvm.ptr -> i64
        %dp = layout.load %seg, @tcp_seg::@dport : !llvm.ptr -> i64
        llvm.call @be16_st(%h, %dp) : (!llvm.ptr, i64) -> ()
        %h2 = llvm.getelementptr %h[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%h2, %sp) : (!llvm.ptr, i64) -> ()
        %hasack = func.call @tflag(%seg, %c16) : (!llvm.ptr, i64) -> i1
        %ack = layout.load %seg, @tcp_seg::@ack : !llvm.ptr -> i64
        %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
        %sl = func.call @seg_len(%seg) : (!llvm.ptr) -> i64
        %a0 = arith.addi %sq, %sl : i64
        %a1 = arith.andi %a0, %mask : i64
        %seqv = arith.select %hasack, %ack, %c0 : i64
        %ackv = arith.select %hasack, %c0, %a1 : i64
        %rstack = arith.constant 20 : i64
        %fl = arith.select %hasack, %c4, %rstack : i64
        %h4 = llvm.getelementptr %h[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%h4, %seqv) : (!llvm.ptr, i64) -> ()
        %h8 = llvm.getelementptr %h[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%h8, %ackv) : (!llvm.ptr, i64) -> ()
        %h12 = llvm.getelementptr %h[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w0 = arith.constant 20480 : i64
        %w = arith.ori %w0, %fl : i64
        llvm.call @be16_st(%h12, %w) : (!llvm.ptr, i64) -> ()
        %h14 = llvm.getelementptr %h[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%h14, %c0) : (!llvm.ptr, i64) -> ()
        %h16 = llvm.getelementptr %h[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%h16, %c0) : (!llvm.ptr, i64) -> ()
        %src = layout.addr %seg, @tcp_seg::@dst : !llvm.ptr
        %dst = layout.addr %seg, @tcp_seg::@src : !llvm.ptr
        func.call @tcp_count(%c7) : (i64) -> ()
        func.call @tcp_xmit(%pkt, %src, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // Creates and publishes a SYN-RECEIVED child of listener l for the SYN
  // described by seg (peer ISN seg.seq, its options); iss >= 0 replaces
  // the RFC 6528 ISN (a SYN cookie).  References: table, owner (accept
  // queue / user); the child is a SYN-queue member.  Null when out of
  // memory or another SYN for the tuple won the race.
  func.func private @child_new(%l: !llvm.ptr, %seg: !llvm.ptr, %now: i64, %iss: i64) -> !llvm.ptr attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %f_passive = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tcp_tcb_new() : () -> !llvm.ptr
    %tok = llvm.icmp "ne" %t, %null : !llvm.ptr
    %r = scf.if %tok -> (!llvm.ptr) {
      %cold60 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %qp = layout.addr %cold60, @tcp_cold::@synq : !llvm.ptr
      %la = layout.addr %t, @tcp_conn::@laddr : !llvm.ptr
      %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
      %sa = layout.addr %seg, @tcp_seg::@src : !llvm.ptr
      %da = layout.addr %seg, @tcp_seg::@dst : !llvm.ptr
      llvm.call @ipa_copy(%la, %da) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @ipa_copy(%ra, %sa) : (!llvm.ptr, !llvm.ptr) -> ()
      %sp = layout.load %seg, @tcp_seg::@sport : !llvm.ptr -> i64
      %dp = layout.load %seg, @tcp_seg::@dport : !llvm.ptr -> i64
      layout.store %dp, %t, @tcp_conn::@lport : i64, !llvm.ptr
      layout.store %sp, %t, @tcp_conn::@rport : i64, !llvm.ptr
      %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
      layout.store %sq, %t, @tcp_conn::@irs : i64, !llvm.ptr
      func.call @tcp_fset(%t, %f_passive) : (!llvm.ptr, i64) -> ()
      layout.store %c3, %t, @tcp_conn::@state : i64, !llvm.ptr
      func.call @tcp_init_seq(%t) : (!llvm.ptr) -> ()
      %given = arith.cmpi sge, %iss, %c0 : i64
      scf.if %given {
        layout.store %iss, %t, @tcp_conn::@iss : i64, !llvm.ptr
      }
      %e = func.call @tcp_conn_setup(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %eok = arith.cmpi eq, %e, %c0 : i64
      // Publish unless another SYN for the tuple won the race.
      %inserted = scf.if %eok -> (i1) {
        %b = func.call @tcp_tcb_bucket(%t) : (!llvm.ptr) -> i64
        // The listener was found without a reference (tcp_input): it may
        // take one only while the table still holds it (its unhash takes
        // its bucket's lock, held here with the child's).  A listener's
        // bucket only ever changes to -1.
        %lcold = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %lb0 = layout.load %lcold, @tcp_cold::@bucket : !llvm.ptr -> i64
        %lbk = arith.maxsi %lb0, %c0 : i64
        func.call @tcp_tab_lock2(%b, %lbk) : (i64, i64) -> ()
        %dup = func.call @tcp_scan(%b, %c0, %la, %dp, %ra, %sp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
        %nodup = llvm.icmp "eq" %dup, %null : !llvm.ptr
        %lb = layout.load %lcold, @tcp_cold::@bucket : !llvm.ptr -> i64
        %lhashed = arith.cmpi sge, %lb, %c0 : i64
        %free = arith.andi %nodup, %lhashed : i1
        scf.if %free {
          layout.store %c2, %t, @tcp_conn::@refs : i64, !llvm.ptr
          func.call @tcp_ref_get(%l) : (!llvm.ptr) -> ()
          %cold61 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          layout.store %l, %cold61, @tcp_cold::@listener : !llvm.ptr, !llvm.ptr
          %cold62 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          layout.store %c1, %cold62, @tcp_cold::@in_synq : i64, !llvm.ptr
          %o = llvm.atomicrmw add %qp, %c1 acq_rel : !llvm.ptr, i64
          func.call @tcp_link(%t) : (!llvm.ptr) -> ()
        }
        func.call @tcp_tab_unlock2(%b, %lbk) : (i64, i64) -> ()
        scf.yield %free : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %res = scf.if %inserted -> (!llvm.ptr) {
        %c6 = arith.constant 6 : i64
        func.call @tcp_count(%c6) : (i64) -> ()
        scf.yield %t : !llvm.ptr
      } else {
        func.call @tcp_tcb_discard(%t) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  //===-- SYN cookies (RFC 4987 §3.6) --------------------------------------===//
  //
  // A SYN arriving while the listener's SYN queue is full (and its accept
  // queue is not) is answered statelessly: the SYN-ACK's ISS is
  //   bits 31-27  t = (now / 64 s) mod 32
  //   bits 26-24  index of the largest @cookie_mss value <= the MSS
  //   bits 23-0   SipHash-2-4 (secret words 4-5) of the addresses, ports,
  //               the peer's ISN and t.
  // Options that cannot live in the sequence number ride in the low six
  // bits of our TSval when the SYN carried timestamps (Linux's
  // cookie_init_timestamp): bits 0-3 the peer's window shift (15 none),
  // bit 4 SACK-permitted, bit 5 ECN; the TSval is lowered into the
  // previous 64 ms when that would put it ahead of the clock.  Without
  // timestamps the SYN-ACK offers only the MSS.  A bare ACK reaching the
  // listener within two periods (128 s) of the last cookie is checked: t
  // current or one period old, the hash of ack - 1 matching for peer ISN
  // seq - 1.  A valid one recreates the child (cookie as ISS, the decoded
  // options) and processes the ACK through the normal SYN-RECEIVED path,
  // which moves it to the accept queue.  O(1) per SYN or ACK.

  func.func private @cookie_tc(%now: i64) -> i64 {
    %c31 = arith.constant 31 : i64
    %per = arith.constant 64000000000 : i64
    %q = arith.divui %now, %per : i64
    %r = arith.andi %q, %c31 : i64
    return %r : i64
  }

  func.func private @cookie_mac(%seg: !llvm.ptr, %pisn: i64, %tc: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %m24 = arith.constant 16777215 : i64
    %la = layout.addr %seg, @tcp_seg::@dst : !llvm.ptr
    %ra = layout.addr %seg, @tcp_seg::@src : !llvm.ptr
    %lp = layout.load %seg, @tcp_seg::@dport : !llvm.ptr -> i64
    %rp = layout.load %seg, @tcp_seg::@sport : !llvm.ptr -> i64
    %h = func.call @tcp_tuple_hash(%la, %ra, %lp, %rp, %c4, %c2, %pisn, %tc) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %r = arith.andi %h, %m24 : i64
    return %r : i64
  }

  func.func private @cookie_mss_at(%i: i64) -> i64 {
    %g = llvm.mlir.addressof @cookie_mss : !llvm.ptr
    %p = llvm.getelementptr %g[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Stateless SYN-ACK carrying a cookie for the SYN seg.
  func.func private @cookie_synack(%seg: !llvm.ptr, %now: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c27 = arith.constant 27 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c192 = arith.constant 192 : i64
    %c65535 = arith.constant 65535 : i64
    %min4 = arith.constant 536 : i64
    %min6 = arith.constant 1220 : i64
    %ms = arith.constant 1000000 : i64
    %mask = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sa = layout.addr %seg, @tcp_seg::@src : !llvm.ptr
    %da = layout.addr %seg, @tcp_seg::@dst : !llvm.ptr
    %ours = func.call @tcp_mss_for(%sa) : (!llvm.ptr) -> i64
    %v4 = llvm.call @ipa_is4(%sa) : (!llvm.ptr) -> i1
    %dflt = arith.select %v4, %min4, %min6 : i64
    %pm = layout.load %seg, @tcp_seg::@mss : !llvm.ptr -> i64
    %hasm = arith.cmpi ne, %pm, %c0 : i64
    %peer = arith.select %hasm, %pm, %dflt : i64
    %m = arith.minui %peer, %ours : i64
    %idx = scf.for %i = %c1 to %c8 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %v = func.call @cookie_mss_at(%i) : (i64) -> i64
      %le = arith.cmpi ule, %v, %m : i64
      %k2 = arith.select %le, %i, %k : i64
      scf.yield %k2 : i64
    }
    %tc = func.call @cookie_tc(%now) : (i64) -> i64
    %pisn = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
    %h = func.call @cookie_mac(%seg, %pisn, %tc) : (!llvm.ptr, i64, i64) -> i64
    %t5 = arith.shli %tc, %c27 : i64
    %i3 = arith.shli %idx, %c24 : i64
    %ti = arith.ori %t5, %i3 : i64
    %cookie = arith.ori %ti, %h : i64
    %tsp = layout.load %seg, @tcp_seg::@ts_ok : !llvm.ptr -> i64
    %ts = arith.cmpi ne, %tsp, %c0 : i64
    %skp = layout.load %seg, @tcp_seg::@sack_ok : !llvm.ptr -> i64
    %sack0 = arith.cmpi ne, %skp, %c0 : i64
    %ws = layout.load %seg, @tcp_seg::@wshift : !llvm.ptr -> i64
    %hasws0 = arith.cmpi sge, %ws, %c0 : i64
    %sfl = layout.load %seg, @tcp_seg::@flags : !llvm.ptr -> i64
    %eb = arith.andi %sfl, %c192 : i64
    %ecn0 = arith.cmpi eq, %eb, %c192 : i64
    %sack = arith.andi %sack0, %ts : i1
    %hasws = arith.andi %hasws0, %ts : i1
    %ecn = arith.andi %ecn0, %ts : i1
    %tsl = arith.select %ts, %c12, %c0 : i64
    %wsl = arith.select %hasws, %c4, %c0 : i64
    %o0 = arith.addi %c4, %tsl : i64
    %optlen = arith.addi %o0, %wsl : i64
    %total = arith.addi %c20, %optlen : i64
    %pkt = llvm.call @pkt_alloc_cap(%total) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %pkt, %null : !llvm.ptr
    scf.if %ok {
      %hd = llvm.call @pkt_put(%pkt, %total) : (!llvm.ptr, i64) -> !llvm.ptr
      %sp = layout.load %seg, @tcp_seg::@sport : !llvm.ptr -> i64
      %dp = layout.load %seg, @tcp_seg::@dport : !llvm.ptr -> i64
      llvm.call @be16_st(%hd, %dp) : (!llvm.ptr, i64) -> ()
      %h2 = llvm.getelementptr %hd[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h2, %sp) : (!llvm.ptr, i64) -> ()
      %h4 = llvm.getelementptr %hd[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%h4, %cookie) : (!llvm.ptr, i64) -> ()
      %a0 = arith.addi %pisn, %c1 : i64
      %ackv = arith.andi %a0, %mask : i64
      %h8 = llvm.getelementptr %hd[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%h8, %ackv) : (!llvm.ptr, i64) -> ()
      // Data offset and flags: SYN|ACK, ECE when ECN was requested.
      %dw = arith.shrui %total, %c2 : i64
      %doffb = arith.shli %dw, %c12 : i64
      %ecef = arith.select %ecn, %c64, %c0 : i64
      %fl = arith.ori %c18, %ecef : i64
      %w12 = arith.ori %doffb, %fl : i64
      %h12 = llvm.getelementptr %hd[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h12, %w12) : (!llvm.ptr, i64) -> ()
      %h14 = llvm.getelementptr %hd[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h14, %c65535) : (!llvm.ptr, i64) -> ()
      %h16 = llvm.getelementptr %hd[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%h16, %c0) : (!llvm.ptr, i64) -> ()
      // MSS option (our receive MSS).
      %mw0 = arith.constant 33816576 : i64
      %mw = arith.ori %mw0, %ours : i64
      %h20 = llvm.getelementptr %hd[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%h20, %mw) : (!llvm.ptr, i64) -> ()
      scf.if %ts {
        // SACK-permitted + TS, or NOP NOP TS.
        %w_sts = arith.constant 67241994 : i64
        %w_nts = arith.constant 16844810 : i64
        %wv = arith.select %sack, %w_sts, %w_nts : i64
        %h24 = llvm.getelementptr %hd[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%h24, %wv) : (!llvm.ptr, i64) -> ()
        %c2h = arith.constant 2 : i64
        %off = func.call @tcp_tuple_hash(%da, %sa, %dp, %sp, %c2h, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        %nms = arith.divui %now, %ms : i64
        %cur0 = arith.addi %nms, %off : i64
        %cur = arith.andi %cur0, %mask : i64
        %wsb = arith.select %hasws, %ws, %c15 : i64
        %skb = arith.select %sack, %c16, %c0 : i64
        %ecb = arith.select %ecn, %c32, %c0 : i64
        %o1 = arith.ori %wsb, %skb : i64
        %opts6 = arith.ori %o1, %ecb : i64
        %nm63 = arith.constant -64 : i64
        %hi = arith.andi %cur, %nm63 : i64
        %tv0 = arith.ori %hi, %opts6 : i64
        %ahead = arith.cmpi ugt, %tv0, %cur : i64
        %tv1 = arith.subi %tv0, %c64 : i64
        %tv2 = arith.select %ahead, %tv1, %tv0 : i64
        %tsval = arith.andi %tv2, %mask : i64
        %c28 = arith.constant 28 : i64
        %h28 = llvm.getelementptr %hd[%c28] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%h28, %tsval) : (!llvm.ptr, i64) -> ()
        %tsecr = layout.load %seg, @tcp_seg::@tsval : !llvm.ptr -> i64
        %h32 = llvm.getelementptr %hd[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%h32, %tsecr) : (!llvm.ptr, i64) -> ()
        scf.if %hasws {
          %w_ws = arith.constant 16974592 : i64
          %rsh = layout.constant @TCP_RCV_SHIFT
          %wwv = arith.ori %w_ws, %rsh : i64
          %c36 = arith.constant 36 : i64
          %h36 = llvm.getelementptr %hd[%c36] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.call @be32_st(%h36, %wwv) : (!llvm.ptr, i64) -> ()
        }
      }
      %cl = llvm.mlir.addressof @cookie_last : !llvm.ptr
      llvm.store %now, %cl atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %c15s = arith.constant 15 : i64
      func.call @tcp_count(%c15s) : (i64) -> ()
      func.call @tcp_xmit(%pkt, %da, %sa) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    } else {
      %c10 = arith.constant 10 : i64
      func.call @tcp_count(%c10) : (i64) -> ()
    }
    return
  }

  // A bare ACK to listener l: true when it completed a cookie handshake
  // (the child exists and has processed the ACK).
  func.func private @cookie_accept(%l: !llvm.ptr, %seg: !llvm.ptr, %now: i64) -> i1 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c27 = arith.constant 27 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c192 = arith.constant 192 : i64
    %m1 = arith.constant -1 : i64
    %m24 = arith.constant 16777215 : i64
    %mask = arith.constant 4294967295 : i64
    %two = arith.constant 128000000000 : i64
    %f_synretx = arith.constant 1048576 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %cl = llvm.mlir.addressof @cookie_last : !llvm.ptr
    %last = llvm.load %cl atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %sent = arith.cmpi ne, %last, %c0 : i64
    %age = arith.subi %now, %last : i64
    %young = arith.cmpi slt, %age, %two : i64
    %recent = arith.andi %sent, %young : i1
    %cold63 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %backlog = layout.load %cold63, @tcp_cold::@backlog : !llvm.ptr -> i64
    %cold64 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %aq = layout.load %cold64, @tcp_cold::@accept_count atomic monotonic : !llvm.ptr -> i64
    %cold65 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %closed = layout.load %cold65, @tcp_cold::@accept_closed atomic monotonic : !llvm.ptr -> i64
    %room = arith.cmpi slt, %aq, %backlog : i64
    %open = arith.cmpi eq, %closed, %c0 : i64
    %g0 = arith.andi %recent, %room : i1
    %go = arith.andi %g0, %open : i1
    %r = scf.if %go -> (i1) {
      %ack = layout.load %seg, @tcp_seg::@ack : !llvm.ptr -> i64
      %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
      %ck0 = arith.subi %ack, %c1 : i64
      %cookie = arith.andi %ck0, %mask : i64
      %ps0 = arith.subi %sq, %c1 : i64
      %pisn = arith.andi %ps0, %mask : i64
      %tc = arith.shrui %cookie, %c27 : i64
      %ix0 = arith.shrui %cookie, %c24 : i64
      %idx = arith.andi %ix0, %c7 : i64
      %hv = arith.andi %cookie, %m24 : i64
      %ntc = func.call @cookie_tc(%now) : (i64) -> i64
      %d0 = arith.subi %ntc, %tc : i64
      %d = arith.andi %d0, %c31 : i64
      %fresh = arith.cmpi ule, %d, %c1 : i64
      %want = func.call @cookie_mac(%seg, %pisn, %tc) : (!llvm.ptr, i64, i64) -> i64
      %match = arith.cmpi eq, %want, %hv : i64
      %valid = arith.andi %fresh, %match : i1
      %x = scf.if %valid -> (i1) {
        // The SYN as the cookie remembers it.
        %segsz = layout.size @tcp_seg
        %syn = llvm.alloca %segsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %cp = llvm.call @memcpy(%syn, %seg, %segsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %mssv = func.call @cookie_mss_at(%idx) : (i64) -> i64
        layout.store %mssv, %syn, @tcp_seg::@mss : i64, !llvm.ptr
        layout.store %pisn, %syn, @tcp_seg::@seq : i64, !llvm.ptr
        %tsp = layout.load %seg, @tcp_seg::@ts_ok : !llvm.ptr -> i64
        %ts = arith.cmpi ne, %tsp, %c0 : i64
        %ecr = layout.load %seg, @tcp_seg::@tsecr : !llvm.ptr -> i64
        %bits0 = arith.andi %ecr, %c63 : i64
        %bits = arith.select %ts, %bits0, %c15 : i64
        %wsv = arith.andi %bits, %c15 : i64
        %nows = arith.cmpi eq, %wsv, %c15 : i64
        %ws = arith.select %nows, %m1, %wsv : i64
        layout.store %ws, %syn, @tcp_seg::@wshift : i64, !llvm.ptr
        %skb = arith.andi %bits, %c16 : i64
        %sk = arith.cmpi ne, %skb, %c0 : i64
        %ski = arith.extui %sk : i1 to i64
        layout.store %ski, %syn, @tcp_seg::@sack_ok : i64, !llvm.ptr
        %ecb = arith.andi %bits, %c32 : i64
        %ec = arith.cmpi ne, %ecb, %c0 : i64
        %eflags = arith.select %ec, %c192, %c0 : i64
        %sflags = arith.ori %eflags, %c2 : i64
        layout.store %sflags, %syn, @tcp_seg::@flags : i64, !llvm.ptr
        %t = func.call @child_new(%l, %syn, %now, %cookie) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
        %made = llvm.icmp "ne" %t, %null : !llvm.ptr
        scf.if %made {
          %c16s = arith.constant 16 : i64
          func.call @tcp_count(%c16s) : (i64) -> ()
          func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
          // No SYN-ACK send time: no RTT sample from the handshake.
          func.call @tcp_fset(%t, %f_synretx) : (!llvm.ptr, i64) -> ()
          // What the cookie SYN-ACK advertised: its unscaled 65535-byte
          // window and the acknowledgement of the peer's SYN.
          %c65535 = arith.constant 65535 : i64
          layout.store %c65535, %t, @tcp_conn::@adv_edge : i64, !llvm.ptr
          layout.store %sq, %t, @tcp_conn::@last_ack_sent : i64, !llvm.ptr
          func.call @sync_input(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          func.call @tcp_finish(%t, %now) : (!llvm.ptr, i64) -> ()
          func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
        }
        scf.yield %made : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %x : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // LISTEN (RFC 9293 §3.10.7.2).  No lock: the listener's fields used here
  // are fixed or atomic.  A full SYN queue answers with a SYN cookie, a
  // full accept queue (or a closed one) drops the SYN; a bare ACK may
  // complete a cookie handshake, any other ACK draws a RST.
  func.func private @listen_input(%l: !llvm.ptr, %seg: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rst = func.call @tflag(%seg, %c4) : (!llvm.ptr, i64) -> i1
    %ack = func.call @tflag(%seg, %c16) : (!llvm.ptr, i64) -> i1
    %syn = func.call @tflag(%seg, %c2) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %nrst = arith.xori %rst, %true : i1
    %ackrst = arith.andi %nrst, %ack : i1
    scf.if %ackrst {
      %bare = arith.xori %syn, %true : i1
      %cooked = scf.if %bare -> (i1) {
        %x = func.call @cookie_accept(%l, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %x : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %nc = arith.xori %cooked, %true : i1
      scf.if %nc {
        func.call @rst_reply(%seg) : (!llvm.ptr) -> ()
      }
    }
    %nack = arith.xori %ack, %true : i1
    %s0 = arith.andi %nrst, %nack : i1
    %s1 = arith.andi %s0, %syn : i1
    scf.if %s1 {
      %cold66 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %backlog = layout.load %cold66, @tcp_cold::@backlog : !llvm.ptr -> i64
      %cold67 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %synq = layout.load %cold67, @tcp_cold::@synq atomic monotonic : !llvm.ptr -> i64
      %cold68 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %aq = layout.load %cold68, @tcp_cold::@accept_count atomic monotonic : !llvm.ptr -> i64
      %cold69 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %closed = layout.load %cold69, @tcp_cold::@accept_closed atomic monotonic : !llvm.ptr -> i64
      %full1 = arith.cmpi sge, %synq, %backlog : i64
      %full2 = arith.cmpi sge, %aq, %backlog : i64
      %cl = arith.cmpi ne, %closed, %c0 : i64
      %refuse = arith.ori %full2, %cl : i1
      scf.if %refuse {
        func.call @tcp_count(%c9) : (i64) -> ()
      } else {
        scf.if %full1 {
          func.call @cookie_synack(%seg, %now) : (!llvm.ptr, i64) -> ()
        } else {
          %t = func.call @child_new(%l, %seg, %now, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
          %made = llvm.icmp "ne" %t, %null : !llvm.ptr
          scf.if %made {
            func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
            %cold70 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
            layout.store %now, %cold70, @tcp_cold::@syn_time : i64, !llvm.ptr
            llvm.call @tcpo_send_syn(%t) : (!llvm.ptr) -> ()
            func.call @tcp_timer_update(%t) : (!llvm.ptr) -> ()
            func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
          }
        }
      }
    }
    return
  }

  // An RTT sample from our SYN / SYN-ACK unless it was retransmitted.
  func.func private @syn_rtt(%t: !llvm.ptr, %now: i64) {
    %f_retx = arith.constant 1048576 : i64
    %rt = func.call @tcp_has(%t, %f_retx) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %fresh = arith.xori %rt, %true : i1
    scf.if %fresh {
      %cold71 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %s = layout.load %cold71, @tcp_cold::@syn_time : !llvm.ptr -> i64
      %d = arith.subi %now, %s : i64
      %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
      llvm.call @rtt_sample(%rs, %d) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // The handshake completed (our SYN acknowledged by `seg`).
  func.func private @established(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %f_synacked = arith.constant 65536 : i64
    %f_syn = arith.constant 2 : i64
    func.call @tcp_fset(%t, %f_synacked) : (!llvm.ptr, i64) -> ()
    func.call @tcp_set_state(%t, %c4) : (!llvm.ptr, i64) -> ()
    %w = layout.load %seg, @tcp_seg::@window : !llvm.ptr -> i64
    // Window fields of SYN segments are never scaled.
    %syn = func.call @tflag(%seg, %f_syn) : (!llvm.ptr, i64) -> i1
    %sh = layout.load %t, @tcp_conn::@snd_shift : !llvm.ptr -> i64
    %ws = arith.shli %w, %sh : i64
    %wnd = arith.select %syn, %w, %ws : i64
    layout.store %wnd, %t, @tcp_conn::@snd_wnd : i64, !llvm.ptr
    layout.store %wnd, %t, @tcp_conn::@max_snd_wnd : i64, !llvm.ptr
    %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
    %ack = layout.load %seg, @tcp_seg::@ack : !llvm.ptr -> i64
    layout.store %sq, %t, @tcp_conn::@snd_wl1 : i64, !llvm.ptr
    layout.store %ack, %t, @tcp_conn::@snd_wl2 : i64, !llvm.ptr
    func.call @syn_rtt(%t, %now) : (!llvm.ptr, i64) -> ()
    layout.store %c0, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
    layout.store %c0, %t, @tcp_conn::@rto_count : i64, !llvm.ptr
    %c12s = arith.constant 12 : i64
    func.call @tcp_count(%c12s) : (i64) -> ()
    return
  }

  // SYN-SENT (RFC 9293 §3.10.7.3).
  func.func private @synsent_input(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %f_acknow = arith.constant 4096 : i64
    %true = arith.constant true
    %hasack = func.call @tflag(%seg, %c16) : (!llvm.ptr, i64) -> i1
    %rst = func.call @tflag(%seg, %c4) : (!llvm.ptr, i64) -> i1
    %syn = func.call @tflag(%seg, %c2) : (!llvm.ptr, i64) -> i1
    %iss = layout.load %t, @tcp_conn::@iss : !llvm.ptr -> i64
    %ack = layout.load %seg, @tcp_seg::@ack : !llvm.ptr -> i64
    %d0 = func.call @tcp_sdiff(%ack, %iss) : (i64, i64) -> i64
    %ackok0 = arith.cmpi eq, %d0, %c1 : i64
    %nackok = arith.xori %ackok0, %true : i1
    %unacceptable = arith.andi %hasack, %nackok : i1
    scf.if %unacceptable {
      %nrst = arith.xori %rst, %true : i1
      scf.if %nrst {
        func.call @rst_reply(%seg) : (!llvm.ptr) -> ()
      }
    } else {
      scf.if %rst {
        scf.if %hasack {
          %refused = arith.constant -111 : i64
          func.call @tcp_set_closed(%t, %refused) : (!llvm.ptr, i64) -> ()
        }
      } else {
        scf.if %syn {
          %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
          layout.store %sq, %t, @tcp_conn::@irs : i64, !llvm.ptr
          %e = func.call @tcp_conn_setup(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.if %hasack {
            func.call @established(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
          } else {
            // Simultaneous open.
            func.call @tcp_set_state(%t, %c3) : (!llvm.ptr, i64) -> ()
            llvm.call @tcpo_send_syn(%t) : (!llvm.ptr) -> ()
          }
        }
      }
    }
    return
  }

  // Receive stream offset of sequence number `seq` (relative to rcv.nxt
  // of the data, i.e. without our count of a received FIN).
  func.func private @rcv_off(%t: !llvm.ptr, %seq: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %mask = arith.constant 4294967295 : i64
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %n = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
    %irs = layout.load %t, @tcp_conn::@irs : !llvm.ptr -> i64
    %a = arith.addi %irs, %c1 : i64
    %b = arith.addi %a, %n : i64
    %ns = arith.andi %b, %mask : i64
    %d = func.call @tcp_sdiff(%seq, %ns) : (i64, i64) -> i64
    %r = arith.addi %n, %d : i64
    return %r : i64
  }

  // A dropped segment whose text lies wholly below rcv.nxt is a duplicate:
  // its range becomes the pending D-SACK block of the ACK that answers it
  // (RFC 2883 §4, §4.3 for segments PAWS rejects).  SACK connections only.
  func.func private @dsack_old(%t: !llvm.ptr, %seg: !llvm.ptr) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %f_sack = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sack = func.call @tcp_has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
    %dlen = layout.load %seg, @tcp_seg::@data_len : !llvm.ptr -> i64
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %hasrb = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %data = arith.cmpi sgt, %dlen, %c0 : i64
    %g0 = arith.andi %sack, %data : i1
    %go = arith.andi %g0, %hasrb : i1
    scf.if %go {
      %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
      %off = func.call @rcv_off(%t, %sq) : (!llvm.ptr, i64) -> i64
      %e = arith.addi %off, %dlen : i64
      %nxt = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
      %below = arith.cmpi sle, %e, %nxt : i64
      scf.if %below {
        layout.store %off, %t, @tcp_conn::@dsack_start : i64, !llvm.ptr
        layout.store %e, %t, @tcp_conn::@dsack_end : i64, !llvm.ptr
      }
    }
    return
  }

  // Receive window in sequence space (advertised edge - rcv.nxt).
  func.func @tcp_rcv_wnd(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %n = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
    %adv = layout.load %t, @tcp_conn::@adv_edge : !llvm.ptr -> i64
    %w = arith.subi %adv, %n : i64
    %r = arith.maxsi %w, %c0 : i64
    return %r : i64
  }

  // Segment acceptability (RFC 9293 §3.10.7.4 first check) with PAWS.
  // Returns 0 continue, 1 drop.  A zero-window segment at rcv.nxt keeps
  // its control information (its text is cleared).
  func.func private @acceptable(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %days24 = arith.constant 2073600000000000 : i64
    %f_ts = arith.constant 8 : i64
    %f_acknow = arith.constant 4096 : i64
    %true = arith.constant true
    %rst = func.call @tflag(%seg, %c4) : (!llvm.ptr, i64) -> i1
    %nrst = arith.xori %rst, %true : i1
    // PAWS (RFC 7323 §5.3).
    %tsok = func.call @tcp_has(%t, %f_ts) : (!llvm.ptr, i64) -> i1
    %tsp = layout.load %seg, @tcp_seg::@ts_ok : !llvm.ptr -> i64
    %hasts = arith.cmpi ne, %tsp, %c0 : i64
    %tsv = layout.load %seg, @tcp_seg::@tsval : !llvm.ptr -> i64
    %rec = layout.load %t, @tcp_conn::@ts_recent : !llvm.ptr -> i64
    %recns = layout.load %t, @tcp_conn::@ts_recent_time : !llvm.ptr -> i64
    %d = func.call @tcp_sdiff(%tsv, %rec) : (i64, i64) -> i64
    %older = arith.cmpi slt, %d, %c0 : i64
    %age = arith.subi %now, %recns : i64
    %young = arith.cmpi slt, %age, %days24 : i64
    %p1 = arith.andi %tsok, %hasts : i1
    %p2 = arith.andi %p1, %nrst : i1
    %p3 = arith.andi %p2, %older : i1
    %paws = arith.andi %p3, %young : i1
    %r = scf.if %paws -> (i64) {
      func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
      func.call @dsack_old(%t, %seg) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c1 : i64
    } else {
      %rn = llvm.call @tcpo_rcv_nxt_seq(%t) : (!llvm.ptr) -> i64
      %wnd = func.call @tcp_rcv_wnd(%t) : (!llvm.ptr) -> i64
      %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
      %sl = func.call @seg_len(%seg) : (!llvm.ptr) -> i64
      %ds = func.call @tcp_sdiff(%sq, %rn) : (i64, i64) -> i64
      %sl1 = arith.subi %sl, %c1 : i64
      %de = arith.addi %ds, %sl1 : i64
      %w0 = arith.cmpi eq, %wnd, %c0 : i64
      %l0 = arith.cmpi eq, %sl, %c0 : i64
      %at = arith.cmpi eq, %ds, %c0 : i64
      %sin1 = arith.cmpi sge, %ds, %c0 : i64
      %sin2 = arith.cmpi slt, %ds, %wnd : i64
      %sin = arith.andi %sin1, %sin2 : i1
      %ein1 = arith.cmpi sge, %de, %c0 : i64
      %ein2 = arith.cmpi slt, %de, %wnd : i64
      %ein = arith.andi %ein1, %ein2 : i1
      %either = arith.ori %sin, %ein : i1
      // len 0: wnd 0 -> seq = rcv.nxt; else start in window.
      %k0 = arith.select %w0, %at, %sin : i1
      %false = arith.constant false
      %k1 = arith.select %w0, %false, %either : i1
      %ok = arith.select %l0, %k0, %k1 : i1
      %x = scf.if %ok -> (i64) {
        scf.yield %c0 : i64
      } else {
        %zw = arith.andi %w0, %at : i1
        %y = scf.if %zw -> (i64) {
          layout.store %c0, %seg, @tcp_seg::@data_len : i64, !llvm.ptr
          %tf = layout.load %seg, @tcp_seg::@flags : !llvm.ptr -> i64
          %nofin = arith.constant -2 : i64
          %tf2 = arith.andi %tf, %nofin : i64
          layout.store %tf2, %seg, @tcp_seg::@flags : i64, !llvm.ptr
          func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
          scf.yield %c0 : i64
        } else {
          scf.if %nrst {
            func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
            func.call @dsack_old(%t, %seg) : (!llvm.ptr, !llvm.ptr) -> ()
            // A retransmitted FIN in TIME-WAIT restarts the 2 MSL timer.
            %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
            %tw = arith.cmpi eq, %st, %c10 : i64
            %fin = func.call @tflag(%seg, %c1) : (!llvm.ptr, i64) -> i1
            %re = arith.andi %tw, %fin : i1
            scf.if %re {
              %msl2 = arith.constant 60000000000 : i64
              %dd = arith.addi %now, %msl2 : i64
              layout.store %dd, %t, @tcp_conn::@tw_due : i64, !llvm.ptr
            }
          }
          scf.yield %c1 : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // RFC 5961 §7 challenge-ACK throttling: one system-wide budget per
  // second, drawn uniformly from 500..1499 (mean 1000) for each window
  // so the shared counter does not leak whether another connection's
  // segment drew a challenge (CVE-2016-5696; Linux randomises the same
  // way).  True when this challenge ACK may go out.  O(1).
  func.func private @challenge_ok(%now: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sec = arith.constant 1000000000 : i64
    %c500 = arith.constant 500 : i64
    %c1000 = arith.constant 1000 : i64
    %gs = llvm.mlir.addressof @chal_start : !llvm.ptr
    %gl = llvm.mlir.addressof @chal_left : !llvm.ptr
    %st = llvm.load %gs atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %age = arith.subi %now, %st : i64
    %old = arith.cmpi sge, %age, %sec : i64
    scf.if %old {
      %x = llvm.cmpxchg %gs, %st, %now acq_rel acquire : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        %rv = llvm.call @rng_u64() : () -> i64
        %rr = arith.remui %rv, %c1000 : i64
        %b = arith.addi %rr, %c500 : i64
        llvm.store %b, %gl atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
    }
    %prev = llvm.atomicrmw sub %gl, %c1 acq_rel : !llvm.ptr, i64
    %ok = arith.cmpi sgt, %prev, %c0 : i64
    return %ok : i1
  }

  // A challenge ACK (RFC 5961 §3.2, §4.2, §5.2) within the budget:
  // tcp_stat 8, else dropped (tcp_stat 14).
  func.func private @challenge_ack(%t: !llvm.ptr, %now: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %f_acknow = arith.constant 4096 : i64
    %ok = func.call @challenge_ok(%now) : (i64) -> i1
    scf.if %ok {
      %c8 = arith.constant 8 : i64
      func.call @tcp_count(%c8) : (i64) -> ()
      func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
    } else {
      %c14 = arith.constant 14 : i64
      func.call @tcp_count(%c14) : (i64) -> ()
    }
    return
  }

  // RST and SYN checks (RFC 5961 §3.2, §4).  Returns 0 continue, 1 done.
  func.func private @rst_syn(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) -> i64 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %f_acknow = arith.constant 4096 : i64
    %f_passive = arith.constant 512 : i64
    %rst = func.call @tflag(%seg, %c4) : (!llvm.ptr, i64) -> i1
    %syn = func.call @tflag(%seg, %c2) : (!llvm.ptr, i64) -> i1
    %r = scf.if %rst -> (i64) {
      %rn = llvm.call @tcpo_rcv_nxt_seq(%t) : (!llvm.ptr) -> i64
      %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
      %ds = func.call @tcp_sdiff(%sq, %rn) : (i64, i64) -> i64
      %exact = arith.cmpi eq, %ds, %c0 : i64
      scf.if %exact {
        %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
        %sr = arith.cmpi eq, %st, %c3 : i64
        %pas = func.call @tcp_has(%t, %f_passive) : (!llvm.ptr, i64) -> i1
        %late = arith.cmpi sge, %st, %c8 : i64
        %refused = arith.constant -111 : i64
        %reset = arith.constant -104 : i64
        %e0 = arith.select %pas, %c0, %refused : i64
        %e1 = arith.select %late, %c0, %reset : i64
        %err = arith.select %sr, %e0, %e1 : i64
        func.call @tcp_set_closed(%t, %err) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @challenge_ack(%t, %now) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %c1 : i64
    } else {
      %x = scf.if %syn -> (i64) {
        %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
        %sr = arith.cmpi eq, %st, %c3 : i64
        %irs = layout.load %t, @tcp_conn::@irs : !llvm.ptr -> i64
        %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
        %same = arith.cmpi eq, %sq, %irs : i64
        %resend = arith.andi %sr, %same : i1
        scf.if %resend {
          llvm.call @tcpo_send_syn(%t) : (!llvm.ptr) -> ()
        } else {
          func.call @challenge_ack(%t, %now) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %c1 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // New data acknowledged by an IPv6 peer is a reachability confirmation
  // for its neighbor (RFC 4861 §7.3.1), passed on at most once a second.
  func.func private @nd_progress(%t: !llvm.ptr, %now: i64) {
    %sec = arith.constant 1000000000 : i64
    %true = arith.constant true
    %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %v4 = llvm.call @ipa_is4(%ra) : (!llvm.ptr) -> i1
    %v6 = arith.xori %v4, %true : i1
    %last = layout.load %t, @tcp_conn::@nd_confirm : !llvm.ptr -> i64
    %age = arith.subi %now, %last : i64
    %old = arith.cmpi sge, %age, %sec : i64
    %go = arith.andi %v6, %old : i1
    scf.if %go {
      layout.store %now, %t, @tcp_conn::@nd_confirm : i64, !llvm.ptr
      llvm.call @ip6_nd_confirm(%ra) : (!llvm.ptr) -> ()
    }
    return
  }

  // ACK check (fifth check).  Returns 0 continue, 1 done.
  func.func private @ack_check(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %f_acknow = arith.constant 4096 : i64
    %f_passive = arith.constant 512 : i64
    %f_orphan = arith.constant 2048 : i64
    %rstf = arith.constant 4 : i64
    %fw2tmo = arith.constant 60000000000 : i64
    %hasack = func.call @tflag(%seg, %c16) : (!llvm.ptr, i64) -> i1
    %ack = layout.load %seg, @tcp_seg::@ack : !llvm.ptr -> i64
    %r = scf.if %hasack -> (i64) {
      %st0 = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
      %synrcvd = arith.cmpi eq, %st0, %c3 : i64
      %go = scf.if %synrcvd -> (i64) {
        %iss = layout.load %t, @tcp_conn::@iss : !llvm.ptr -> i64
        %d = func.call @tcp_sdiff(%ack, %iss) : (i64, i64) -> i64
        %good = arith.cmpi eq, %d, %c1 : i64
        %y = scf.if %good -> (i64) {
          func.call @established(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %pas = func.call @tcp_has(%t, %f_passive) : (!llvm.ptr, i64) -> i1
          %z = scf.if %pas -> (i64) {
            %joined = func.call @tcp_join_accept(%t) : (!llvm.ptr) -> i1
            %v = arith.select %joined, %c0, %c1 : i64
            scf.yield %v : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %z : i64
        } else {
          llvm.call @tcpo_build(%t, %rstf, %ack, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          scf.yield %c1 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %cont = arith.cmpi eq, %go, %c0 : i64
      %res = scf.if %cont -> (i64) {
        %una = llvm.call @tcpo_una_seq(%t) : (!llvm.ptr) -> i64
        %nxt = llvm.call @tcpo_nxt_seq(%t) : (!llvm.ptr) -> i64
        %dn = func.call @tcp_sdiff(%ack, %nxt) : (i64, i64) -> i64
        %du = func.call @tcp_sdiff(%ack, %una) : (i64, i64) -> i64
        %maxw = layout.load %t, @tcp_conn::@max_snd_wnd : !llvm.ptr -> i64
        %negw = arith.subi %c0, %maxw : i64
        %ahead = arith.cmpi sgt, %dn, %c0 : i64
        %ancient = arith.cmpi slt, %du, %negw : i64
        %bad = arith.ori %ahead, %ancient : i1
        %v = scf.if %bad -> (i64) {
          // RFC 5961 §5.2: ACK (a challenge ACK for an ancient one), drop.
          scf.if %ancient {
            func.call @challenge_ack(%t, %now) : (!llvm.ptr, i64) -> ()
          } else {
            func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
          }
          scf.yield %c1 : i64
        } else {
          %dup = arith.cmpi slt, %du, %c0 : i64
          %true = arith.constant true
          %fresh = arith.xori %dup, %true : i1
          %w = scf.if %fresh -> (i64) {
            %bits = llvm.call @tcpo_ack(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %b0 = arith.andi %bits, %c1 : i64
            %dataack = arith.cmpi ne, %b0, %c0 : i64
            scf.if %dataack {
              func.call @tcp_note_wake(%t, %c2) : (!llvm.ptr, i64) -> ()
              func.call @nd_progress(%t, %now) : (!llvm.ptr, i64) -> ()
              // Forward progress: an earlier ICMP soft error is stale.
              %secold = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
              %sev = layout.load %secold, @tcp_cold::@soft_err : !llvm.ptr -> i64
              %sehas = arith.cmpi ne, %sev, %c0 : i64
              scf.if %sehas {
                layout.store %c0, %secold, @tcp_cold::@soft_err : i64, !llvm.ptr
              }
            }
            %b1 = arith.andi %bits, %c2 : i64
            %finack = arith.cmpi ne, %b1, %c0 : i64
            %z = scf.if %finack -> (i64) {
              %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
              %fw1 = arith.cmpi eq, %st, %c5 : i64
              %closing = arith.cmpi eq, %st, %c8 : i64
              %lastack = arith.cmpi eq, %st, %c9 : i64
              scf.if %fw1 {
                func.call @tcp_set_state(%t, %c6) : (!llvm.ptr, i64) -> ()
                %orph = func.call @tcp_has(%t, %f_orphan) : (!llvm.ptr, i64) -> i1
                scf.if %orph {
                  %dd = arith.addi %now, %fw2tmo : i64
                  layout.store %dd, %t, @tcp_conn::@tw_due : i64, !llvm.ptr
                }
              }
              scf.if %closing {
                func.call @tcp_enter_timewait(%t, %now) : (!llvm.ptr, i64) -> ()
              }
              scf.if %lastack {
                func.call @tcp_set_closed(%t, %c0) : (!llvm.ptr, i64) -> ()
              }
              %done = arith.select %lastack, %c1, %c0 : i64
              scf.yield %done : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %z : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %w : i64
        }
        scf.yield %v : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func private @do_fin(%t: !llvm.ptr, %now: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %f_finrcvd = arith.constant 32 : i64
    %f_acknow = arith.constant 4096 : i64
    %f_finacked = arith.constant 256 : i64
    func.call @tcp_fset(%t, %f_finrcvd) : (!llvm.ptr, i64) -> ()
    func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
    layout.store %m1, %t, @tcp_conn::@peer_fin_off : i64, !llvm.ptr
    func.call @tcp_note_wake(%t, %c1) : (!llvm.ptr, i64) -> ()
    %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
    %est = arith.cmpi eq, %st, %c4 : i64
    %fw1 = arith.cmpi eq, %st, %c5 : i64
    %fw2 = arith.cmpi eq, %st, %c6 : i64
    scf.if %est {
      func.call @tcp_set_state(%t, %c7) : (!llvm.ptr, i64) -> ()
    }
    scf.if %fw1 {
      %fa = func.call @tcp_has(%t, %f_finacked) : (!llvm.ptr, i64) -> i1
      scf.if %fa {
        func.call @tcp_enter_timewait(%t, %now) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @tcp_set_state(%t, %c8) : (!llvm.ptr, i64) -> ()
      }
    }
    scf.if %fw2 {
      func.call @tcp_enter_timewait(%t, %now) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Sixth check, the URG bit (RFC 9293 §3.10.7.4; ESTABLISHED and
  // FIN-WAIT states): SEG.UP = SEG.SEQ + urgent pointer is the octet after
  // the urgent data (RFC 9293 §3.8.5 MUST-62, RFC 6093 §4), so the urgent
  // byte (the "mark", BSD's out-of-band byte) is SEG.UP - 1.  A pointer to
  // a byte already read or already received (a retransmission) or not
  // beyond the current mark is ignored; a newer one moves the mark,
  // notifies the reader (MUST-32) and, when the previous out-of-band byte
  // is the next one to read, drops that byte from the stream so it is not
  // read as data.
  func.func private @urg_check(%t: !llvm.ptr, %seg: !llvm.ptr) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f_inline = arith.constant 16384 : i64
    %true = arith.constant true
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
    %up = layout.load %seg, @tcp_seg::@urp : !llvm.ptr -> i64
    %base = func.call @rcv_off(%t, %sq) : (!llvm.ptr, i64) -> i64
    %upoff = arith.addi %base, %up : i64
    %uoff = arith.subi %upoff, %c1 : i64
    %head = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
    %nxt = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
    %stt = layout.load %t, @tcp_conn::@urg_state : !llvm.ptr -> i64
    %old = layout.load %t, @tcp_conn::@urg_off : !llvm.ptr -> i64
    %unread = arith.cmpi sge, %uoff, %head : i64
    %unseen = arith.cmpi sge, %uoff, %nxt : i64
    %none = arith.cmpi eq, %stt, %c0 : i64
    %newer = arith.cmpi sgt, %uoff, %old : i64
    %fresh = arith.ori %none, %newer : i1
    %g0 = arith.andi %unread, %unseen : i1
    %go = arith.andi %g0, %fresh : i1
    scf.if %go {
      %inline = func.call @tcp_has(%t, %f_inline) : (!llvm.ptr, i64) -> i1
      %oob = arith.xori %inline, %true : i1
      %held = arith.xori %none, %true : i1
      %athead = arith.cmpi eq, %old, %head : i64
      %more = arith.cmpi ne, %head, %nxt : i64
      %k0 = arith.andi %held, %athead : i1
      %k1 = arith.andi %k0, %oob : i1
      %skip = arith.andi %k1, %more : i1
      scf.if %skip {
        %n = llvm.call @rbuf_skip(%rb, %c1) : (!llvm.ptr, i64) -> i64
      }
      layout.store %c1, %t, @tcp_conn::@urg_state : i64, !llvm.ptr
      layout.store %uoff, %t, @tcp_conn::@urg_off : i64, !llvm.ptr
      %cold72 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %urg_rcvd = layout.load %cold72, @tcp_cold::@urg_rcvd : !llvm.ptr -> i64
      %urg_rcvd_inc = arith.addi %urg_rcvd, %c1 : i64
      %cold73 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %urg_rcvd_inc, %cold73, @tcp_cold::@urg_rcvd : i64, !llvm.ptr
      func.call @tcp_note_wake(%t, %c1) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Once the urgent byte is in order in the receive buffer it is held as
  // the out-of-band byte (state 1 -> 2).
  func.func private @urg_capture(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %stt = layout.load %t, @tcp_conn::@urg_state : !llvm.ptr -> i64
    %pend = arith.cmpi eq, %stt, %c1 : i64
    scf.if %pend {
      %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
      %uoff = layout.load %t, @tcp_conn::@urg_off : !llvm.ptr -> i64
      %nxt = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
      %arrived = arith.cmpi slt, %uoff, %nxt : i64
      scf.if %arrived {
        %b = llvm.call @rbuf_byte(%rb, %uoff) : (!llvm.ptr, i64) -> i64
        %cold74 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %b, %cold74, @tcp_cold::@urg_byte : i64, !llvm.ptr
        layout.store %c2, %t, @tcp_conn::@urg_state : i64, !llvm.ptr
      }
    }
    return
  }

  // Segment text and FIN (sixth to eighth checks).
  func.func private @text_fin(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %delack = arith.constant 40000000 : i64
    %f_sack = arith.constant 4 : i64
    %f_orphan = arith.constant 2048 : i64
    %f_acknow = arith.constant 4096 : i64
    %f_ts = arith.constant 8 : i64
    %true = arith.constant true
    // TS.Recent (RFC 7323 §4.3).
    %tsok = func.call @tcp_has(%t, %f_ts) : (!llvm.ptr, i64) -> i1
    %tsp = layout.load %seg, @tcp_seg::@ts_ok : !llvm.ptr -> i64
    %hasts = arith.cmpi ne, %tsp, %c0 : i64
    %u1 = arith.andi %tsok, %hasts : i1
    scf.if %u1 {
      %tsv = layout.load %seg, @tcp_seg::@tsval : !llvm.ptr -> i64
      %rec = layout.load %t, @tcp_conn::@ts_recent : !llvm.ptr -> i64
      %d = func.call @tcp_sdiff(%tsv, %rec) : (i64, i64) -> i64
      %newer = arith.cmpi sge, %d, %c0 : i64
      %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
      %las = layout.load %t, @tcp_conn::@last_ack_sent : !llvm.ptr -> i64
      %ds = func.call @tcp_sdiff(%sq, %las) : (i64, i64) -> i64
      %le = arith.cmpi sle, %ds, %c0 : i64
      %upd = arith.andi %newer, %le : i1
      scf.if %upd {
        layout.store %tsv, %t, @tcp_conn::@ts_recent : i64, !llvm.ptr
        layout.store %now, %t, @tcp_conn::@ts_recent_time : i64, !llvm.ptr
      }
    }
    %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
    %s4 = arith.cmpi eq, %st, %c4 : i64
    %s5 = arith.cmpi eq, %st, %c5 : i64
    %s6 = arith.cmpi eq, %st, %c6 : i64
    %s56 = arith.ori %s5, %s6 : i1
    %rcvstate = arith.ori %s4, %s56 : i1
    %dlen = layout.load %seg, @tcp_seg::@data_len : !llvm.ptr -> i64
    %hasdata = arith.cmpi sgt, %dlen, %c0 : i64
    %orph = func.call @tcp_has(%t, %f_orphan) : (!llvm.ptr, i64) -> i1
    %o1 = arith.andi %orph, %s56 : i1
    %abort = arith.andi %o1, %hasdata : i1
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    // D-SACK (RFC 2883 §4): the first duplicate sub-range of the text,
    // found before the text is merged.
    %sack = func.call @tcp_has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
    %nabort = arith.xori %abort, %true : i1
    %dq0 = arith.andi %sack, %hasdata : i1
    %dq = arith.andi %dq0, %nabort : i1
    scf.if %dq {
      %dsq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
      %doff0 = func.call @rcv_off(%t, %dsq) : (!llvm.ptr, i64) -> i64
      %pair = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %dup = llvm.call @rbuf_dup(%rb, %doff0, %dlen, %pair) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      scf.if %dup {
        %dlo = llvm.load %pair : !llvm.ptr -> i64
        %dhi_p = llvm.getelementptr %pair[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %dhi = llvm.load %dhi_p : !llvm.ptr -> i64
        layout.store %dlo, %t, @tcp_conn::@dsack_start : i64, !llvm.ptr
        layout.store %dhi, %t, @tcp_conn::@dsack_end : i64, !llvm.ptr
      }
    }
    scf.if %abort {
      llvm.call @tcpo_send_rst(%t) : (!llvm.ptr) -> ()
      func.call @tcp_set_closed(%t, %c0) : (!llvm.ptr, i64) -> ()
    } else {
      scf.if %rcvstate {
        %urg = func.call @tflag(%seg, %c32) : (!llvm.ptr, i64) -> i1
        %urp = layout.load %seg, @tcp_seg::@urp : !llvm.ptr -> i64
        %urpset = arith.cmpi sgt, %urp, %c0 : i64
        %urgon = arith.andi %urg, %urpset : i1
        scf.if %urgon {
          func.call @urg_check(%t, %seg) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %nxt0 = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
        %rn = llvm.call @tcpo_rcv_nxt_seq(%t) : (!llvm.ptr) -> i64
        %sq = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
        %ds = func.call @tcp_sdiff(%sq, %rn) : (i64, i64) -> i64
        %off = arith.addi %nxt0, %ds : i64
        scf.if %hasdata {
          %ooo0 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
          %adv = func.call @put_data(%rb, %off, %seg) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %ooo1 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
          %bytes_rcvd = layout.load %t, @tcp_conn::@bytes_rcvd : !llvm.ptr -> i64
          %bytes_rcvd_inc = arith.addi %bytes_rcvd, %adv : i64
          layout.store %bytes_rcvd_inc, %t, @tcp_conn::@bytes_rcvd : i64, !llvm.ptr
          %got = arith.cmpi sgt, %adv, %c0 : i64
          scf.if %got {
            func.call @tcp_note_wake(%t, %c1) : (!llvm.ptr, i64) -> ()
            func.call @urg_capture(%t) : (!llvm.ptr) -> ()
            func.call @rcv_rtt_measure(%t, %rb, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          %misplaced = arith.cmpi ne, %off, %nxt0 : i64
          %h0 = arith.cmpi ne, %ooo0, %c0 : i64
          %h1 = arith.cmpi ne, %ooo1, %c0 : i64
          %a0 = arith.ori %misplaced, %h0 : i1
          %now_ack = arith.ori %a0, %h1 : i1
          scf.if %now_ack {
            func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
          } else {
            %unacked_segs = layout.load %t, @tcp_conn::@unacked_segs : !llvm.ptr -> i64
            %unacked_segs_inc = arith.addi %unacked_segs, %c1 : i64
            layout.store %unacked_segs_inc, %t, @tcp_conn::@unacked_segs : i64, !llvm.ptr
            %segs = layout.load %t, @tcp_conn::@unacked_segs : !llvm.ptr -> i64
            %two = arith.cmpi sge, %segs, %c2 : i64
            scf.if %two {
              func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
            } else {
              %dd = layout.load %t, @tcp_conn::@delack_due : !llvm.ptr -> i64
              %none = arith.cmpi eq, %dd, %c0 : i64
              scf.if %none {
                %x = arith.addi %now, %delack : i64
                layout.store %x, %t, @tcp_conn::@delack_due : i64, !llvm.ptr
              }
            }
          }
        }
        // FIN: in order now, or remembered until the gap fills.
        %fin = func.call @tflag(%seg, %c1) : (!llvm.ptr, i64) -> i1
        %nxt1 = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
        scf.if %fin {
          %fo = arith.addi %off, %dlen : i64
          %inorder = arith.cmpi eq, %fo, %nxt1 : i64
          %later = arith.cmpi sgt, %fo, %nxt1 : i64
          scf.if %inorder {
            func.call @do_fin(%t, %now) : (!llvm.ptr, i64) -> ()
          }
          scf.if %later {
            layout.store %fo, %t, @tcp_conn::@peer_fin_off : i64, !llvm.ptr
            func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
          }
        } else {
          %rf = layout.load %t, @tcp_conn::@peer_fin_off : !llvm.ptr -> i64
          %pend = arith.cmpi sge, %rf, %c0 : i64
          %reached = arith.cmpi eq, %rf, %nxt1 : i64
          %go = arith.andi %pend, %reached : i1
          scf.if %go {
            func.call @do_fin(%t, %now) : (!llvm.ptr, i64) -> ()
          }
        }
      }
    }
    return
  }

  // ECN receiver (RFC 3168 §6.1.3): CWR from the sender ends the echo; a
  // CE-marked segment carrying data starts it (every ACK carries ECE
  // until a CWR arrives) and is acknowledged at once.
  func.func private @ecn_input(%t: !llvm.ptr, %seg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %f_ecn = arith.constant 4194304 : i64
    %f_ecep = arith.constant 8388608 : i64
    %f_acknow = arith.constant 4096 : i64
    %on = func.call @tcp_has(%t, %f_ecn) : (!llvm.ptr, i64) -> i1
    scf.if %on {
      %cwr = func.call @tflag(%seg, %c128) : (!llvm.ptr, i64) -> i1
      scf.if %cwr {
        func.call @tcp_fclr(%t, %f_ecep) : (!llvm.ptr, i64) -> ()
      }
      %e = layout.load %seg, @tcp_seg::@ecn : !llvm.ptr -> i64
      %ce = arith.cmpi eq, %e, %c3 : i64
      %dlen = layout.load %seg, @tcp_seg::@data_len : !llvm.ptr -> i64
      %data = arith.cmpi sgt, %dlen, %c0 : i64
      %mark = arith.andi %ce, %data : i1
      scf.if %mark {
        func.call @tcp_fset(%t, %f_ecep) : (!llvm.ptr, i64) -> ()
        func.call @tcp_fset(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
        %cold75 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %n = layout.load %cold75, @tcp_cold::@ce_rcvd : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        %cold76 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %n1, %cold76, @tcp_cold::@ce_rcvd : i64, !llvm.ptr
      }
    }
    return
  }

  // Synchronized states.
  func.func private @sync_input(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %a = func.call @acceptable(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi eq, %a, %c0 : i64
    scf.if %ok1 {
      %b = func.call @rst_syn(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok2 = arith.cmpi eq, %b, %c0 : i64
      scf.if %ok2 {
        %c = func.call @ack_check(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %ok3 = arith.cmpi eq, %c, %c0 : i64
        scf.if %ok3 {
          func.call @ecn_input(%t, %seg) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @text_fin(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }

  // SACK information waits for the next ACK: a D-SACK block or
  // out-of-order data (SACK connections).
  func.func private @sack_pending(%t: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %f_sack = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sack = func.call @tcp_has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %hasrb = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %go = arith.andi %sack, %hasrb : i1
    %r = scf.if %go -> (i1) {
      %ds = layout.load %t, @tcp_conn::@dsack_start : !llvm.ptr -> i64
      %de = layout.load %t, @tcp_conn::@dsack_end : !llvm.ptr -> i64
      %d = arith.cmpi slt, %ds, %de : i64
      %n = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
      %o = arith.cmpi ne, %n, %c0 : i64
      %p = arith.ori %d, %o : i1
      scf.yield %p : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  // After processing (lock held): output, a pending ACK, timers.  SACK
  // blocks ride on pure ACKs only (tcpo_build), so a due ACK with SACK
  // information goes out before any data segment would carry the ACK.
  func.func @tcp_finish(%t: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %f_acknow = arith.constant 4096 : i64
    %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
    %live = arith.cmpi ne, %st, %c0 : i64
    scf.if %live {
      %notsyn = arith.cmpi ne, %st, %c2 : i64
      %an0 = func.call @tcp_has(%t, %f_acknow) : (!llvm.ptr, i64) -> i1
      %sp = func.call @sack_pending(%t) : (!llvm.ptr) -> i1
      %f0 = arith.andi %an0, %notsyn : i1
      %first = arith.andi %f0, %sp : i1
      scf.if %first {
        llvm.call @tcpo_send_ack(%t) : (!llvm.ptr) -> ()
      }
      llvm.call @tcpo_output(%t, %now) : (!llvm.ptr, i64) -> ()
      %an = func.call @tcp_has(%t, %f_acknow) : (!llvm.ptr, i64) -> i1
      %send = arith.andi %an, %notsyn : i1
      scf.if %send {
        llvm.call @tcpo_send_ack(%t) : (!llvm.ptr) -> ()
      }
    }
    func.call @tcp_timer_update(%t) : (!llvm.ptr) -> ()
    return
  }

  func.func @tcp_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %segsz = layout.size @tcp_seg
    %seg = llvm.alloca %segsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ok = func.call @parse(%pkt, %seg) : (!llvm.ptr, !llvm.ptr) -> i1
    scf.if %ok {
      func.call @tcp_count(%c0) : (i64) -> ()
      %now = llvm.call @monotonic_ns() : () -> i64
      %sa = layout.addr %seg, @tcp_seg::@src : !llvm.ptr
      %da = layout.addr %seg, @tcp_seg::@dst : !llvm.ptr
      %sp = layout.load %seg, @tcp_seg::@sport : !llvm.ptr -> i64
      %dp = layout.load %seg, @tcp_seg::@dport : !llvm.ptr -> i64
      // The lookup and everything done with t are one RCU read-side
      // section: no reference is taken per segment.  t stays allocated
      // until rcu_read_unlock (tcb_free_rcu runs after a grace period);
      // it is live while the table still holds it, which only changes
      // under t's lock (tcp_set_closed unhashes with the lock held), so
      // the check under the lock guarantees the table's reference for the
      // whole processing and any reference taken meanwhile (timers) is
      // taken from a nonzero count.
      llvm.call @rcu_read_lock() : () -> ()
      %t = func.call @tcp_lookup(%da, %dp, %sa, %sp) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
      %found = llvm.icmp "ne" %t, %null : !llvm.ptr
      scf.if %found {
        %st0 = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
        %listen = arith.cmpi eq, %st0, %c1 : i64
        scf.if %listen {
          func.call @listen_input(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        } else {
          func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
          %coldh = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          %bkt = layout.load %coldh, @tcp_cold::@bucket : !llvm.ptr -> i64
          %live = arith.cmpi sge, %bkt, %c0 : i64
          scf.if %live {
            // The pair this segment arrived on owns the flow (bit 63 of
            // @pkt::@rx_hash: a device receive pair, net/netdrv.mlir).
            %rh = layout.load %pkt, @pkt::@rx_hash : !llvm.ptr -> i64
            %dev = arith.cmpi slt, %rh, %c0 : i64
            scf.if %dev {
              %c48 = arith.constant 48 : i64
              %m255 = arith.constant 255 : i64
              %rs = arith.shrui %rh, %c48 : i64
              %rp = arith.andi %rs, %m255 : i64
              %rp1 = arith.addi %rp, %c1 : i64
              %rp32 = arith.trunci %rp1 : i64 to i32
              layout.store %rp32, %t, @tcp_conn::@owner : i32, !llvm.ptr
            }
            %segs_in = layout.load %t, @tcp_conn::@segs_in : !llvm.ptr -> i64
            %segs_in_inc = arith.addi %segs_in, %c1 : i64
            layout.store %segs_in_inc, %t, @tcp_conn::@segs_in : i64, !llvm.ptr
            layout.store %now, %t, @tcp_conn::@last_rx : i64, !llvm.ptr
            %cold77 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
            layout.store %c0, %cold77, @tcp_cold::@ka_probes : i64, !llvm.ptr
            // A D-SACK block reports the most recent segment only (RFC 2883
            // §4 rule 1).
            layout.store %c0, %t, @tcp_conn::@dsack_start : i64, !llvm.ptr
            layout.store %c0, %t, @tcp_conn::@dsack_end : i64, !llvm.ptr
            %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
            %synsent = arith.cmpi eq, %st, %c2 : i64
            %sync = arith.cmpi sge, %st, %c3 : i64
            %closed = arith.cmpi eq, %st, %c0 : i64
            scf.if %synsent {
              func.call @synsent_input(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            }
            scf.if %sync {
              func.call @sync_input(%t, %seg, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            }
            func.call @tcp_finish(%t, %now) : (!llvm.ptr, i64) -> ()
            func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
            scf.if %closed {
              func.call @rst_reply(%seg) : (!llvm.ptr) -> ()
            }
          } else {
            // Closed and unhashed meanwhile: as for no connection.
            llvm.call @spin_unlock(%t) : (!llvm.ptr) -> ()
            func.call @rst_reply(%seg) : (!llvm.ptr) -> ()
          }
        }
      } else {
        func.call @tcp_count(%c3) : (i64) -> ()
        func.call @rst_reply(%seg) : (!llvm.ptr) -> ()
      }
      llvm.call @rcu_read_unlock() : () -> ()
    } else {
      func.call @tcp_count(%c2) : (i64) -> ()
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return
  }

  //===-- ICMP errors -----------------------------------------------------===//

  // An ICMP / ICMPv6 error quoting one of our segments from la16 to ra16;
  // th points at the quoted TCP header (len >= 8 bytes: ports and sequence
  // number).  err is -errno; kind 0 soft, 1 hard, 2 path MTU report (mtu).
  // Returns 0 applied, -ENOENT no such connection, -EINVAL the sequence
  // number check failed.
  func.func @tcp_icmp_error(%la: !llvm.ptr, %ra: !llvm.ptr, %th: !llvm.ptr, %len: i64, %err: i64, %kind: i64, %mtu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lport = llvm.call @be16_ld(%th) : (!llvm.ptr) -> i64
    %th2 = llvm.getelementptr %th[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rport = llvm.call @be16_ld(%th2) : (!llvm.ptr) -> i64
    %th4 = llvm.getelementptr %th[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %seq = llvm.call @be32_ld(%th4) : (!llvm.ptr) -> i64
    // RCU-protected lookup without a reference (as tcp_input): a state
    // other than CLOSED under the lock means the table still holds t.
    llvm.call @rcu_read_lock() : () -> ()
    %t = func.call @tcp_lookup(%la, %lport, %ra, %rport) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %found = llvm.icmp "ne" %t, %null : !llvm.ptr
    %r = scf.if %found -> (i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
      %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
      // Listeners and closed TCBs have no segments in flight.
      %live = arith.cmpi sge, %st, %c2 : i64
      %una = llvm.call @tcpo_una_seq(%t) : (!llvm.ptr) -> i64
      %nxt = llvm.call @tcpo_nxt_seq(%t) : (!llvm.ptr) -> i64
      %du = func.call @tcp_sdiff(%seq, %una) : (i64, i64) -> i64
      %dn = func.call @tcp_sdiff(%seq, %nxt) : (i64, i64) -> i64
      %ge = arith.cmpi sge, %du, %c0 : i64
      %lt = arith.cmpi slt, %dn, %c0 : i64
      %inw = arith.andi %ge, %lt : i1
      %valid = arith.andi %live, %inw : i1
      %res = scf.if %valid -> (i64) {
        %ki = arith.index_cast %kind : i64 to index
        scf.index_switch %ki
        case 2 {
          llvm.call @pmtu_update(%ra, %mtu) : (!llvm.ptr, i64) -> ()
          %m = func.call @tcp_mss_for(%ra) : (!llvm.ptr) -> i64
          %cur = layout.load %t, @tcp_conn::@snd_mss : !llvm.ptr -> i64
          %sync = arith.cmpi sge, %st, %c3 : i64
          %less = arith.cmpi slt, %m, %cur : i64
          %cut = arith.andi %sync, %less : i1
          scf.if %cut {
            llvm.call @tcpo_mtu_reduced(%t, %m, %now) : (!llvm.ptr, i64, i64) -> ()
          }
          scf.yield
        }
        case 1 {
          %syn = arith.cmpi sle, %st, %c3 : i64
          scf.if %syn {
            func.call @tcp_set_closed(%t, %err) : (!llvm.ptr, i64) -> ()
          } else {
            %secold1 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
            layout.store %err, %secold1, @tcp_cold::@soft_err : i64, !llvm.ptr
          }
          scf.yield
        }
        default {
          %secold2 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          layout.store %err, %secold2, @tcp_cold::@soft_err : i64, !llvm.ptr
          scf.yield
        }
        func.call @tcp_finish(%t, %now) : (!llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        %why = arith.select %live, %einval, %enoent : i64
        scf.yield %why : i64
      }
      func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    } else {
      scf.yield %enoent : i64
    }
    llvm.call @rcu_read_unlock() : () -> ()
    return %r : i64
  }

  //===-- receive buffer right-sizing -----------------------------------===//
  //
  // Dynamic right-sizing (Linux tcp_rcv_space_adjust, after Fisk and
  // Feng's DRS): the receiver estimates the RTT as the time the sender
  // needs to fill one advertised window (rcv_rtt_measure: rcv.nxt
  // reaching the edge recorded at the start of a measurement; the
  // smallest sample wins, as Linux does without timestamps), and once per
  // estimated RTT compares the bytes the application read in it with the
  // largest such amount seen; a new maximum grows the buffer to twice it,
  // at most TCP_RCVBUF_MAX (6 MiB, so window scale 7 covers it).  The
  // buffer never shrinks.  O(1) per call plus rbuf_grow's copy.

  func.func private @rcv_rtt_measure(%t: !llvm.ptr, %rb: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %nxt = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
    %goal = layout.load %t, @tcp_conn::@rcv_rtt_off : !llvm.ptr -> i64
    %t0 = layout.load %t, @tcp_conn::@rcv_rtt_time : !llvm.ptr -> i64
    %started = arith.cmpi ne, %t0, %c0 : i64
    %reached = arith.cmpi sge, %nxt, %goal : i64
    %done = arith.andi %started, %reached : i1
    scf.if %done {
      %sample = arith.subi %now, %t0 : i64
      %est = layout.load %t, @tcp_conn::@rcv_rtt : !llvm.ptr -> i64
      %first = arith.cmpi eq, %est, %c0 : i64
      %lo = arith.minsi %est, %sample : i64
      %nv = arith.select %first, %sample, %lo : i64
      layout.store %nv, %t, @tcp_conn::@rcv_rtt : i64, !llvm.ptr
    }
    %true = arith.constant true
    %idle = arith.xori %started, %true : i1
    %restart = arith.ori %idle, %reached : i1
    scf.if %restart {
      %w = func.call @tcp_rcv_wnd(%t) : (!llvm.ptr) -> i64
      %g = arith.addi %nxt, %w : i64
      layout.store %g, %t, @tcp_conn::@rcv_rtt_off : i64, !llvm.ptr
      layout.store %now, %t, @tcp_conn::@rcv_rtt_time : i64, !llvm.ptr
    }
    return
  }

  func.func @tcp_rcv_space_adjust(%t: !llvm.ptr, %rb: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rtt = layout.load %t, @tcp_conn::@rcv_rtt : !llvm.ptr -> i64
    %start = layout.load %t, @tcp_conn::@rcvq_time : !llvm.ptr -> i64
    %el = arith.subi %now, %start : i64
    %has = arith.cmpi sgt, %rtt, %c0 : i64
    %long = arith.cmpi sge, %el, %rtt : i64
    %due = arith.andi %has, %long : i1
    scf.if %due {
      %head = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
      %cold78 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %h0 = layout.load %cold78, @tcp_cold::@rcvq_head : !llvm.ptr -> i64
      %copied = arith.subi %head, %h0 : i64
      %cold79 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %space = layout.load %cold79, @tcp_cold::@rcvq_space : !llvm.ptr -> i64
      %more = arith.cmpi sgt, %copied, %space : i64
      scf.if %more {
        %cold80 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %copied, %cold80, @tcp_cold::@rcvq_space : i64, !llvm.ptr
        %two = arith.shli %copied, %c1 : i64
        %max = layout.constant @TCP_RCVBUF_MAX
        %target = arith.minsi %two, %max : i64
        %cur = llvm.call @rbuf_size(%rb) : (!llvm.ptr) -> i64
        %grow = arith.cmpi sgt, %target, %cur : i64
        scf.if %grow {
          %e = llvm.call @rbuf_grow(%rb, %target) : (!llvm.ptr, i64) -> i64
          %fail = arith.cmpi ne, %e, %c0 : i64
          scf.if %fail {
            // Out of memory: the buffer keeps its size.
            %c10 = arith.constant 10 : i64
            func.call @tcp_count(%c10) : (i64) -> ()
          }
        }
      }
      %cold81 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %head, %cold81, @tcp_cold::@rcvq_head : i64, !llvm.ptr
      layout.store %now, %t, @tcp_conn::@rcvq_time : i64, !llvm.ptr
    }
    return
  }
}
