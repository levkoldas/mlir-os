// Multicast group membership, host side (spec §10.4): IGMPv3 (RFC 9776)
// for IPv4 and MLDv2 (RFC 9777) for IPv6 share one state machine, with the
// lightweight source-filter semantics of RFC 5790 / RFC 4604 (a socket
// joins a group either from any source, EXCLUDE {}, or from listed
// sources, INCLUDE (S); EXCLUDE with sources is not offered) and the
// compatibility modes of RFC 9776 §7 (IGMPv1, IGMPv2) and RFC 9777 §8
// (MLDv1).
//
// State (@mc_state, guest/layout/igmp.mlir; one irq-safe lock).  At most
// MC_GROUPS = 32 groups of both families, each with the number of
// any-source joins and up to MC_SOURCES = 8 included sources with join
// counts.  The interface state of a group (RFC 9776 §3.2 merged over the
// sockets) is EXCLUDE {} while any socket joined it from any source, else
// INCLUDE (union of the sockets' sources); no joins is INCLUDE {}.  The
// all-systems group 224.0.0.1 and all-nodes ff02::1 are always joined and,
// like reserved-scope ff00::/16 and interface-local ff01::/16 groups,
// never reported (RFC 9776 §5,
// RFC 9777 §6).  mc_joined is the IP layers' receive filter (net/ip4.mlir,
// net/ip6.mlir): multicast for a group without joins is dropped; it reads
// the group table under a sequence lock (core/sync; every locked section
// writes it), so receive CPUs take no lock per packet.  The per-source
// filter is applied per socket by UDP (net/udp.mlir).
//
// State changes (RFC 9776 §5.1, RFC 9777 §6.1).  A filter-mode change
// (INCLUDE <-> EXCLUDE, including the first any-source join and the last
// leave) is reported as TO_EX({}) / TO_IN(current sources) Robustness
// Variable (default 2) times; a source added to or removed from an
// INCLUDE group as ALLOW / BLOCK, each source retransmitted Robustness
// Variable times (a pending mode change absorbs source changes, as the
// RFC's merging rules require).  The first report goes out at once, the
// retransmissions after random delays below the Unsolicited Report
// Interval (1 s).  Records of all groups due together share one Report
// (at most MC_MSG_MAX = 1200 bytes, more Reports when larger).
//
// Queries (RFC 9776 §5.2, RFC 9777 §6.2).  The Max Resp Code (exponential
// form above 127 / 32767), QRV and QQIC are decoded by the caller
// (igmp_input below; net/ip6.mlir for MLD); a response waits a random
// delay below Max Resp Time.  General Query: one interface timer, answered
// with a current-state record per group (IS_EX({}) or IS_IN(sources)), not
// rescheduled when an earlier answer is pending (rule 1).  Group-specific
// and group-and-source-specific queries: a per-group timer at the earlier
// of the pending and the new delay; queried sources accumulate (up to
// MC_QSRC = 8, more turn the answer group-wide), a group-specific query
// makes it group-wide (rules 3-5); the answer is the current state, or
// IS_IN(queried sources) in EXCLUDE {} mode / IS_IN(included ∩ queried)
// in INCLUDE mode (§5.2 table).  The QRV and Query Interval of the last
// version-3 query replace the defaults (2, 125 s; §8.1-§8.2).
//
// Compatibility (RFC 9776 §7.2, RFC 9777 §8.2).  An IGMPv1 query (8
// bytes, Max Resp Code 0) or IGMPv2 / MLDv1 query (8 / 24 bytes) starts an
// Older Version Querier Present timer of QRV * QI + QRI (260 s by
// default); while one runs the family is in IGMPv1 / IGMPv2 / MLDv1 mode:
// the first join is reported with v1 / v2 Membership Reports (MLDv1
// Report) to the group Robustness Variable times 10 s apart at random
// (Unsolicited Report Interval of RFC 2236 / RFC 2710), the last leave
// with one Leave Group to 224.0.0.2 (MLDv1 Done to ff02::2; nothing in
// IGMPv1), queries are answered per group with such reports, source
// lists are ignored, and a report heard from another host for a group
// cancels our pending answer (report suppression, RFC 2236 §3).  Changing
// mode cancels every pending answer and retransmission (§7.2.1).
//
// Output.  IGMP goes through ip4_output_ctl (net/ip4.mlir: TTL 1, Router
// Alert, RFC 9776 §4) to 224.0.0.22 (v3) or the group / 224.0.0.2; MLD
// through ip6_mld_output (net/ip6.mlir: hop limit 1, Hop-by-Hop Router
// Alert) to ff02::16 (v2) or the group / ff02::2.
//
// Link-layer filter.  Every change of the group set marks the virtio-net
// multicast MAC table stale; the task installs 01:00:5e:00:00:01,
// 33:33:00:00:00:01 and the MAC of every group (RFC 1112 §6.4, RFC 2464
// §7) with net_rx_mc_filter (net/netdrv.mlir), which leaves the device
// promiscuous when it has no VIRTIO_NET_F_CTRL_RX or rejects the table.
//
// The membership task (I/O class, started with protocol 2 by the first
// join, mc_init) sends every report: it sleeps with net_timed_wait until
// the earliest timer or a wake from a join, leave or query.  Nothing is
// sent with the lock held.  Costs: join / leave / query O(MC_GROUPS +
// MC_SOURCES), mc_joined O(MC_GROUPS), a task round O(MC_GROUPS *
// (MC_SOURCES + MC_QSRC)).
//
// API (addresses 16 bytes; errors negative errno):
//   mc_join(group16, source16|null) -> 0|-EINVAL (not a multicast group,
//       or a source of another family)|-ENOSPC   one more join; a null or
//       unspecified source joins from any source
//   mc_leave(group16, source16|null) -> 0|-ENOENT   drops one such join
//   mc_joined(group16) -> i1         some join of the group exists (always
//                                     for 224.0.0.1 and ff02::1)
//   mc_always(group16) -> i1          224.0.0.1 or ff02::1 (joined without
//                                     joins, by every socket too)
//   mc_query(v6, group16|null, srcs16, nsrc, max_resp_ns, qrv, qi_ns,
//       version)                      a parsed query (group null: general;
//                                     version 1 IGMPv1, 2 IGMPv2 / MLDv1,
//                                     3 IGMPv3 / MLDv2; qrv, qi 0 = absent;
//                                     nsrc 0 = group-wide)
//   mc_report_heard(v6, group16)      another host's v1/v2 report
//   mc_record(v6, p, type, group16, srcs16, n) -> length   one IGMPv3 /
//       MLDv2 group record (type 1 IS_IN, 2 IS_EX, 3 TO_IN, 4 TO_EX,
//       5 ALLOW, 6 BLOCK) with n sources
//   mc_group_at(i, out) -> 1 INCLUDE | 2 EXCLUDE | 0 slot i empty |
//       -ENOENT (i >= MC_GROUPS)       out: @mc_info
//   igmp_input(pkt)                   protocol 2; consumes pkt
//   mc_init()                         idempotent
//   mc_link_up()                      a NIC was attached (net_attach): every
//       joined group is reported again (see mc_link_up)
//   mc_stat(k): 0 IGMP messages received, 1 IGMP bad length / checksum,
//       2 IGMP queries, 3 MLD queries, 4 IGMPv3 reports sent, 5 MLDv2
//       reports sent, 6 IGMPv1/v2 reports sent, 7 IGMPv2 leaves sent,
//       8 MLDv1 reports sent, 9 MLDv1 dones sent, 10 joins refused (table
//       full), 11-16 records sent of type 1-6 (IS_IN, IS_EX, TO_IN, TO_EX,
//       ALLOW, BLOCK), 17 answers suppressed by another host's report,
//       18 MAC filter updates, 19 MAC filter failures
module {
  // Sequence count of the group table (core/sync seqlock), on its own
  // line: odd while a locked section runs.
  llvm.mlir.global internal @mc_seq(0 : i32) {alignment = 64 : i64} : i32
  llvm.mlir.global internal @mc_lock(0 : i32) {alignment = 8 : i64} : i32
  // @mc_state (14464 bytes).
  llvm.mlir.global internal @mc(dense<0> : tensor<1808xi64>) {alignment = 8 : i64} : !llvm.array<1808 x i64>
  llvm.mlir.global internal @mc_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // 0 not started, 1 starting, 2 running.
  llvm.mlir.global internal @inited(0 : i64) {alignment = 8 : i64} : i64
  // The MAC filter no longer matches the group set.
  llvm.mlir.global internal @dirty(0 : i64) {alignment = 8 : i64} : i64
  // Per-CPU counter block (core/pcpuctr.mlir), created on first use.
  llvm.mlir.global internal @stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @stats_ctr() -> !llvm.ptr {
    %s = llvm.mlir.addressof @stats : !llvm.ptr
    %n = arith.constant 20 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  llvm.mlir.global internal constant @a_allsys("\00\00\00\00\00\00\00\00\00\00\FF\FF\E0\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_v3rep("\00\00\00\00\00\00\00\00\00\00\FF\FF\E0\00\00\16") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_allrtr4("\00\00\00\00\00\00\00\00\00\00\FF\FF\E0\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_allnodes("\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_allrtr6("\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_mld2("\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\16") {addr_space = 0 : i32}

  llvm.func @seq_write_begin(!llvm.ptr)
  llvm.func @seq_write_end(!llvm.ptr)
  llvm.func @seq_read_begin(!llvm.ptr) -> i32
  llvm.func @seq_read_retry(!llvm.ptr, i32) -> i1
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @sched_yield()
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_is_unspec(!llvm.ptr) -> i1
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @ip4_output_ctl(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ip6_mld_output(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ip6_mcast_mac(!llvm.ptr, !llvm.ptr)
  llvm.func @ip4_mcast_mac(i64, !llvm.ptr)
  llvm.func @net_rx_mc_filter(!llvm.ptr, i64) -> i64
  llvm.func @ip_register_proto(i64, !llvm.ptr) -> i64

  //===-- small helpers -------------------------------------------------===//

  func.func private @count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @mc_stat(%k: i64) -> i64 {
    %c19 = arith.constant 19 : i64
    %kk = arith.minui %k, %c19 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%g, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  // Every locked section is a @mc_seq write section, so mc_joined reads
  // the group table without the lock (core/sync seqlock).
  func.func private @lock() -> i64 {
    %lk = llvm.mlir.addressof @mc_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %sq = llvm.mlir.addressof @mc_seq : !llvm.ptr
    llvm.call @seq_write_begin(%sq) : (!llvm.ptr) -> ()
    return %fl : i64
  }
  func.func private @unlock(%fl: i64) {
    %sq = llvm.mlir.addressof @mc_seq : !llvm.ptr
    llvm.call @seq_write_end(%sq) : (!llvm.ptr) -> ()
    %lk = llvm.mlir.addressof @mc_lock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @wake() {
    %c1 = arith.constant 1 : i64
    %w = llvm.mlir.addressof @mc_wait : !llvm.ptr
    work.wake %w, %c1
    return
  }
  func.func private @mark_dirty() {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @dirty : !llvm.ptr
    llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @grp(%i: i64) -> !llvm.ptr {
    %s = llvm.mlir.addressof @mc : !llvm.ptr
    %p = layout.addr %s, @mc_state::@group[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @fam(%v6: i1) -> !llvm.ptr {
    %s = llvm.mlir.addressof @mc : !llvm.ptr
    %i = arith.extui %v6 : i1 to i64
    %p = layout.addr %s, @mc_state::@fam[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @gsrc(%g: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %p = layout.addr %g, @mc_group::@src[%j] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @qsrc(%g: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c16 = arith.constant 16 : i64
    %b = layout.addr %g, @mc_group::@qsrc : !llvm.ptr
    %o = arith.muli %k, %c16 : i64
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @slot16(%b: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c16 = arith.constant 16 : i64
    %o = arith.muli %k, %c16 : i64
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @is6(%a: !llvm.ptr) -> i1 {
    %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %r = arith.xori %v4, %true : i1
    return %r : i1
  }

  // Uniform in [0, max) (max <= 0: 0).
  func.func private @rand_below(%max: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %m = arith.maxsi %max, %c1 : i64
    %v = llvm.call @rng_u64() : () -> i64
    %r = arith.remui %v, %m : i64
    return %r : i64
  }

  // 224.0.0.0/4 or ff00::/8.
  func.func private @is_group(%a: !llvm.ptr) -> i1 {
    %c28 = arith.constant 28 : i64
    %c14 = arith.constant 14 : i64
    %ff = arith.constant -1 : i8
    %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %g4 = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
    %top = arith.shrui %g4, %c28 : i64
    %m4 = arith.cmpi eq, %top, %c14 : i64
    %b0 = llvm.load %a : !llvm.ptr -> i8
    %m6 = arith.cmpi eq, %b0, %ff : i8
    %r = arith.select %v4, %m4, %m6 : i1
    return %r : i1
  }

  // Joined without any join: all-systems, all-nodes.
  func.func @mc_always(%a: !llvm.ptr) -> i1 {
    %s = llvm.mlir.addressof @a_allsys : !llvm.ptr
    %n = llvm.mlir.addressof @a_allnodes : !llvm.ptr
    %e1 = llvm.call @ipa_eq(%a, %s) : (!llvm.ptr, !llvm.ptr) -> i1
    %e2 = llvm.call @ipa_eq(%a, %n) : (!llvm.ptr, !llvm.ptr) -> i1
    %r = arith.ori %e1, %e2 : i1
    return %r : i1
  }

  // Never reported: the always-joined groups and interface-local ff01::/16
  // (any ffx1::/16 scope 1).
  func.func private @silent(%a: !llvm.ptr) -> i1 {
    %c15 = arith.constant 15 : i8
    %one = arith.constant 1 : i8
    %al = func.call @mc_always(%a) : (!llvm.ptr) -> i1
    %v6 = func.call @is6(%a) : (!llvm.ptr) -> i1
    %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b1 = llvm.load %a1 : !llvm.ptr -> i8
    %sc = arith.andi %b1, %c15 : i8
    // Scopes 0 (reserved) and 1 (interface-local), RFC 9777 §6.
    %il0 = arith.cmpi ule, %sc, %one : i8
    %il = arith.andi %v6, %il0 : i1
    %r = arith.ori %al, %il : i1
    return %r : i1
  }

  //===-- group table (lock held) ---------------------------------------===//

  func.func private @qrv_of(%f: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %v = layout.load %f, @mc_family::@qrv : !llvm.ptr -> i64
    %z = arith.cmpi eq, %v, %c0 : i64
    %r = arith.select %z, %c2, %v : i64
    return %r : i64
  }

  // Older Version Querier Present Timeout: QRV * QI + QRI.
  func.func private @ovq(%f: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %qi0 = arith.constant 125000000000 : i64
    %qri0 = arith.constant 10000000000 : i64
    %r = func.call @qrv_of(%f) : (!llvm.ptr) -> i64
    %qi = layout.load %f, @mc_family::@qi : !llvm.ptr -> i64
    %qri = layout.load %f, @mc_family::@qri : !llvm.ptr -> i64
    %qiz = arith.cmpi eq, %qi, %c0 : i64
    %qriz = arith.cmpi eq, %qri, %c0 : i64
    %qiv = arith.select %qiz, %qi0, %qi : i64
    %qriv = arith.select %qriz, %qri0, %qri : i64
    %a = arith.muli %r, %qiv : i64
    %b = arith.addi %a, %qriv : i64
    return %b : i64
  }

  func.func private @active(%g: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.constant @MC_SOURCES
    %ar = layout.load %g, @mc_group::@asm_refs : !llvm.ptr -> i64
    %ex = arith.cmpi sgt, %ar, %c0 : i64
    %r = scf.for %j = %c0 to %ns step %c1 iter_args(%acc = %ex) -> (i1) : i64 {
      %s = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %refs = layout.load %s, @mc_src::@refs : !llvm.ptr -> i64
      %in = arith.cmpi sgt, %refs, %c0 : i64
      %a = arith.ori %acc, %in : i1
      scf.yield %a : i1
    }
    return %r : i1
  }

  func.func private @excl(%g: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %ar = layout.load %g, @mc_group::@asm_refs : !llvm.ptr -> i64
    %ex = arith.cmpi sgt, %ar, %c0 : i64
    return %ex : i1
  }

  // A report is still to be (re)sent.
  func.func private @pending(%g: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.constant @MC_SOURCES
    %m = layout.load %g, @mc_group::@mode_cr : !llvm.ptr -> i64
    %p0 = arith.cmpi sgt, %m, %c0 : i64
    %r = scf.for %j = %c0 to %ns step %c1 iter_args(%acc = %p0) -> (i1) : i64 {
      %s = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %cr = layout.load %s, @mc_src::@cr : !llvm.ptr -> i64
      %p = arith.cmpi sgt, %cr, %c0 : i64
      %a = arith.ori %acc, %p : i1
      scf.yield %a : i1
    }
    return %r : i1
  }

  func.func private @clear_cr(%g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.constant @MC_SOURCES
    scf.for %j = %c0 to %ns step %c1 : i64 {
      %s = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c0, %s, @mc_src::@cr : i64, !llvm.ptr
    }
    return
  }

  // Frees a slot with nothing joined and nothing left to report.
  func.func private @maybe_free(%g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %live = layout.load %g, @mc_group::@live : !llvm.ptr -> i64
    %isl = arith.cmpi ne, %live, %c0 : i64
    %act = func.call @active(%g) : (!llvm.ptr) -> i1
    %pend = func.call @pending(%g) : (!llvm.ptr) -> i1
    %busy = arith.ori %act, %pend : i1
    %idle = arith.xori %busy, %true : i1
    %go = arith.andi %isl, %idle : i1
    scf.if %go {
      layout.store %c0, %g, @mc_group::@live : i64, !llvm.ptr
      func.call @mark_dirty() : () -> ()
    }
    return
  }

  // Slot of live group a, -1 none.
  func.func private @find(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @MC_GROUPS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %g = func.call @grp(%i) : (i64) -> !llvm.ptr
      %live = layout.load %g, @mc_group::@live : !llvm.ptr -> i64
      %isl = arith.cmpi ne, %live, %c0 : i64
      %eq = llvm.call @ipa_eq(%g, %a) : (!llvm.ptr, !llvm.ptr) -> i1
      %hit0 = arith.andi %isl, %eq : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = arith.andi %hit0, %none : i1
      %x = arith.select %hit, %i, %f : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // A fresh slot for group a (the link-layer filter goes stale), -1 none.
  func.func private @slot_new(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @MC_GROUPS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %g = func.call @grp(%i) : (i64) -> !llvm.ptr
      %live = layout.load %g, @mc_group::@live : !llvm.ptr -> i64
      %free = arith.cmpi eq, %live, %c0 : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = arith.andi %free, %none : i1
      %x = arith.select %hit, %i, %f : i64
      scf.yield %x : i64
    }
    %ok = arith.cmpi sge, %r, %c0 : i64
    scf.if %ok {
      %g = func.call @grp(%r) : (i64) -> !llvm.ptr
      %sz = layout.size @mc_group
      %z8 = arith.constant 0 : i8
      %u = llvm.call @memset(%g, %z8, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      llvm.call @ipa_copy(%g, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %c1, %g, @mc_group::@live : i64, !llvm.ptr
      layout.store %m1, %g, @mc_group::@qsrc_n : i64, !llvm.ptr
      func.call @mark_dirty() : () -> ()
    }
    return %r : i64
  }

  // Source slot of g holding s (joined or still reported), -1 none.
  func.func private @src_find(%g: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %ns = layout.constant @MC_SOURCES
    %r = scf.for %j = %c0 to %ns step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %p = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %refs = layout.load %p, @mc_src::@refs : !llvm.ptr -> i64
      %cr = layout.load %p, @mc_src::@cr : !llvm.ptr -> i64
      %u = arith.ori %refs, %cr : i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %eq = llvm.call @ipa_eq(%p, %s) : (!llvm.ptr, !llvm.ptr) -> i1
      %hit0 = arith.andi %used, %eq : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = arith.andi %hit0, %none : i1
      %x = arith.select %hit, %j, %f : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @src_free(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %ns = layout.constant @MC_SOURCES
    %r = scf.for %j = %c0 to %ns step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %p = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %refs = layout.load %p, @mc_src::@refs : !llvm.ptr -> i64
      %cr = layout.load %p, @mc_src::@cr : !llvm.ptr -> i64
      %u = arith.ori %refs, %cr : i64
      %free = arith.cmpi eq, %u, %c0 : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = arith.andi %free, %none : i1
      %x = arith.select %hit, %j, %f : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Compatibility mode of a family at now: 1 IGMPv1, 2 IGMPv2 / MLDv1,
  // 3 IGMPv3 / MLDv2.  A change cancels every pending answer and
  // retransmission of the family (RFC 9776 §7.2.1).
  func.func private @sync_mode(%v6: i1, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %f = func.call @fam(%v6) : (i1) -> !llvm.ptr
    %u1 = layout.load %f, @mc_family::@v1_until : !llvm.ptr -> i64
    %u2 = layout.load %f, @mc_family::@v2_until : !llvm.ptr -> i64
    %in1 = arith.cmpi sgt, %u1, %now : i64
    %in2 = arith.cmpi sgt, %u2, %now : i64
    %l2 = arith.select %in2, %c2, %c3 : i64
    %l = arith.select %in1, %c1, %l2 : i64
    %m0 = layout.load %f, @mc_family::@mode : !llvm.ptr -> i64
    %z = arith.cmpi eq, %m0, %c0 : i64
    %m = arith.select %z, %c3, %m0 : i64
    %chg = arith.cmpi ne, %l, %m : i64
    scf.if %chg {
      layout.store %l, %f, @mc_family::@mode : i64, !llvm.ptr
      layout.store %c0, %f, @mc_family::@gen_due : i64, !llvm.ptr
      %n = layout.constant @MC_GROUPS
      scf.for %i = %c0 to %n step %c1 : i64 {
        %g = func.call @grp(%i) : (i64) -> !llvm.ptr
        %live = layout.load %g, @mc_group::@live : !llvm.ptr -> i64
        %isl = arith.cmpi ne, %live, %c0 : i64
        %g6 = func.call @is6(%g) : (!llvm.ptr) -> i1
        %same = arith.cmpi eq, %g6, %v6 : i1
        %mine = arith.andi %isl, %same : i1
        scf.if %mine {
          layout.store %c0, %g, @mc_group::@mode_cr : i64, !llvm.ptr
          layout.store %c0, %g, @mc_group::@next : i64, !llvm.ptr
          layout.store %c0, %g, @mc_group::@query_due : i64, !llvm.ptr
          func.call @clear_cr(%g) : (!llvm.ptr) -> ()
          func.call @maybe_free(%g) : (!llvm.ptr) -> ()
        }
      }
    }
    return %l : i64
  }

  // Schedules the reports for a change of g: wasact / wasex its state
  // before, sp the source whose join count left or reached 0 (null when
  // none did).
  func.func private @changed(%g: !llvm.ptr, %lvl: i64, %qrv: i64, %wasact: i1, %wasex: i1, %sp: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %isex = func.call @excl(%g) : (!llvm.ptr) -> i1
    %act = func.call @active(%g) : (!llvm.ptr) -> i1
    %v3 = arith.cmpi eq, %lvl, %c3 : i64
    scf.if %v3 {
      %modechg = arith.cmpi ne, %wasex, %isex : i1
      scf.if %modechg {
        layout.store %qrv, %g, @mc_group::@mode_cr : i64, !llvm.ptr
        func.call @clear_cr(%g) : (!llvm.ptr) -> ()
      } else {
        %srcchg = llvm.icmp "ne" %sp, %null : !llvm.ptr
        %incl = arith.xori %isex, %true : i1
        %go = arith.andi %srcchg, %incl : i1
        scf.if %go {
          %mcr = layout.load %g, @mc_group::@mode_cr : !llvm.ptr -> i64
          %inmode = arith.cmpi sgt, %mcr, %c0 : i64
          scf.if %inmode {
            layout.store %qrv, %g, @mc_group::@mode_cr : i64, !llvm.ptr
          } else {
            layout.store %qrv, %sp, @mc_src::@cr : i64, !llvm.ptr
          }
        }
      }
    } else {
      func.call @clear_cr(%g) : (!llvm.ptr) -> ()
      %notwas = arith.xori %wasact, %true : i1
      %joined = arith.andi %notwas, %act : i1
      %notnow = arith.xori %act, %true : i1
      %left = arith.andi %wasact, %notnow : i1
      scf.if %joined {
        layout.store %qrv, %g, @mc_group::@mode_cr : i64, !llvm.ptr
      }
      scf.if %left {
        // One Leave Group / Done in v2 mode, nothing in IGMPv1.
        %isv2 = arith.cmpi eq, %lvl, %c2 : i64
        %n = arith.select %isv2, %c1, %c0 : i64
        layout.store %n, %g, @mc_group::@mode_cr : i64, !llvm.ptr
      }
    }
    %pend = func.call @pending(%g) : (!llvm.ptr) -> i1
    scf.if %pend {
      layout.store %now, %g, @mc_group::@next : i64, !llvm.ptr
    }
    func.call @maybe_free(%g) : (!llvm.ptr) -> ()
    return
  }

  //===-- joins ---------------------------------------------------------===//

  // A NIC was attached (net/stack.mlir net_attach): the new link knows
  // nothing of our memberships and its queriers are unknown.  Both
  // families return to version 3 with the protocol defaults, pending query
  // answers are dropped, and every joined group is reported as a
  // filter-mode change (TO_EX({}) / TO_IN(sources); a v1/v2 report would
  // follow a querier's mode switch) Robustness Variable times, the first
  // at once, like a new join (RFC 9776 §5.1, RFC 9777 §6.1); the MAC
  // filter is installed on the new device.  O(MC_GROUPS * MC_SOURCES).
  func.func @mc_link_up() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %g = llvm.mlir.addressof @inited : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %up = arith.cmpi eq, %v, %c2 : i64
    scf.if %up {
      %now = llvm.call @monotonic_ns() : () -> i64
      %fl = func.call @lock() : () -> i64
      %fsz = layout.size @mc_family
      %z8 = arith.constant 0 : i8
      %false = arith.constant false
      %f4 = func.call @fam(%false) : (i1) -> !llvm.ptr
      %u4 = llvm.call @memset(%f4, %z8, %fsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %true = arith.constant true
      %f6 = func.call @fam(%true) : (i1) -> !llvm.ptr
      %u6 = llvm.call @memset(%f6, %z8, %fsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %qrv = func.call @qrv_of(%f4) : (!llvm.ptr) -> i64
      %n = layout.constant @MC_GROUPS
      scf.for %i = %c0 to %n step %c1 : i64 {
        %gp = func.call @grp(%i) : (i64) -> !llvm.ptr
        %live = layout.load %gp, @mc_group::@live : !llvm.ptr -> i64
        %isl = arith.cmpi ne, %live, %c0 : i64
        scf.if %isl {
          layout.store %c0, %gp, @mc_group::@query_due : i64, !llvm.ptr
          layout.store %c0, %gp, @mc_group::@qsrc_n : i64, !llvm.ptr
          func.call @clear_cr(%gp) : (!llvm.ptr) -> ()
          %act = func.call @active(%gp) : (!llvm.ptr) -> i1
          %cr = arith.select %act, %qrv, %c0 : i64
          %nx = arith.select %act, %now, %c0 : i64
          layout.store %cr, %gp, @mc_group::@mode_cr : i64, !llvm.ptr
          layout.store %nx, %gp, @mc_group::@next : i64, !llvm.ptr
          func.call @maybe_free(%gp) : (!llvm.ptr) -> ()
        }
      }
      func.call @unlock(%fl) : (i64) -> ()
      func.call @mark_dirty() : () -> ()
      func.call @wake() : () -> ()
    }
    return
  }

  func.func @mc_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %g = llvm.mlir.addressof @inited : !llvm.ptr
    %res = llvm.cmpxchg %g, %c0, %c1 acq_rel acquire : !llvm.ptr, i64
    %won = llvm.extractvalue %res[1] : !llvm.struct<(i64, i1)>
    scf.if %won {
      %w = llvm.mlir.addressof @mc_wait : !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      func.call @mark_dirty() : () -> ()
      %fp = work.fn_addr @igmp_input
      %r = llvm.call @ip_register_proto(%c2, %fp) : (i64, !llvm.ptr) -> i64
      %null = llvm.mlir.zero : !llvm.ptr
      %t = work.spawn @mc_task(%null) io
      llvm.store %c2, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    } else {
      // Another caller is starting it: wait until the wait object exists.
      scf.while : () -> () {
        %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %starting = arith.cmpi ne, %v, %c2 : i64
        scf.condition(%starting)
      } do {
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
    }
    return
  }

  // A null or unspecified source: any-source.
  func.func private @is_ssm(%s: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %s, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %u = llvm.call @ipa_is_unspec(%s) : (!llvm.ptr) -> i1
      %true = arith.constant true
      %n = arith.xori %u, %true : i1
      scf.yield %n : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func @mc_join(%a: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %isg = func.call @is_group(%a) : (!llvm.ptr) -> i1
    %ssm = func.call @is_ssm(%s) : (!llvm.ptr) -> i1
    %a4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %famok = scf.if %ssm -> (i1) {
      %s4 = llvm.call @ipa_is4(%s) : (!llvm.ptr) -> i1
      %e = arith.cmpi eq, %s4, %a4 : i1
      scf.yield %e : i1
    } else {
      scf.yield %true : i1
    }
    %valid = arith.andi %isg, %famok : i1
    %r = scf.if %valid -> (i64) {
      func.call @mc_init() : () -> ()
      %now = llvm.call @monotonic_ns() : () -> i64
      %v6 = arith.xori %a4, %true : i1
      %fl = func.call @lock() : () -> i64
      %f = func.call @fam(%v6) : (i1) -> !llvm.ptr
      %lvl = func.call @sync_mode(%v6, %now) : (i1, i64) -> i64
      %qrv = func.call @qrv_of(%f) : (!llvm.ptr) -> i64
      %i0 = func.call @find(%a) : (!llvm.ptr) -> i64
      %new = arith.cmpi slt, %i0, %c0 : i64
      %i = scf.if %new -> (i64) {
        %x = func.call @slot_new(%a) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %i0 : i64
      }
      %have = arith.cmpi sge, %i, %c0 : i64
      %res = scf.if %have -> (i64) {
        %g = func.call @grp(%i) : (i64) -> !llvm.ptr
        %wasact = func.call @active(%g) : (!llvm.ptr) -> i1
        %wasex = func.call @excl(%g) : (!llvm.ptr) -> i1
        %rr = scf.if %ssm -> (i64) {
          %j0 = func.call @src_find(%g, %s) : (!llvm.ptr, !llvm.ptr) -> i64
          %nf = arith.cmpi slt, %j0, %c0 : i64
          %j = scf.if %nf -> (i64) {
            %x = func.call @src_free(%g) : (!llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %j0 : i64
          }
          %got = arith.cmpi sge, %j, %c0 : i64
          %x = scf.if %got -> (i64) {
            %sp = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.call @ipa_copy(%sp, %s) : (!llvm.ptr, !llvm.ptr) -> ()
            %refs = layout.load %sp, @mc_src::@refs : !llvm.ptr -> i64
            %r1 = arith.addi %refs, %c1 : i64
            layout.store %r1, %sp, @mc_src::@refs : i64, !llvm.ptr
            %first = arith.cmpi eq, %refs, %c0 : i64
            %chg = arith.select %first, %sp, %null : !llvm.ptr
            func.call @changed(%g, %lvl, %qrv, %wasact, %wasex, %chg, %now) : (!llvm.ptr, i64, i64, i1, i1, !llvm.ptr, i64) -> ()
            scf.yield %c0 : i64
          } else {
            func.call @maybe_free(%g) : (!llvm.ptr) -> ()
            scf.yield %enospc : i64
          }
          scf.yield %x : i64
        } else {
          %ar = layout.load %g, @mc_group::@asm_refs : !llvm.ptr -> i64
          %ar1 = arith.addi %ar, %c1 : i64
          layout.store %ar1, %g, @mc_group::@asm_refs : i64, !llvm.ptr
          func.call @changed(%g, %lvl, %qrv, %wasact, %wasex, %null, %now) : (!llvm.ptr, i64, i64, i1, i1, !llvm.ptr, i64) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %rr : i64
      } else {
        scf.yield %enospc : i64
      }
      func.call @unlock(%fl) : (i64) -> ()
      %ok = arith.cmpi eq, %res, %c0 : i64
      scf.if %ok {
        func.call @wake() : () -> ()
      } else {
        func.call @count(%c10) : (i64) -> ()
      }
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @mc_leave(%a: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ssm = func.call @is_ssm(%s) : (!llvm.ptr) -> i1
    %now = llvm.call @monotonic_ns() : () -> i64
    %v6 = func.call @is6(%a) : (!llvm.ptr) -> i1
    %fl = func.call @lock() : () -> i64
    %f = func.call @fam(%v6) : (i1) -> !llvm.ptr
    %lvl = func.call @sync_mode(%v6, %now) : (i1, i64) -> i64
    %qrv = func.call @qrv_of(%f) : (!llvm.ptr) -> i64
    %i = func.call @find(%a) : (!llvm.ptr) -> i64
    %have = arith.cmpi sge, %i, %c0 : i64
    %res = scf.if %have -> (i64) {
      %g = func.call @grp(%i) : (i64) -> !llvm.ptr
      %wasact = func.call @active(%g) : (!llvm.ptr) -> i1
      %wasex = func.call @excl(%g) : (!llvm.ptr) -> i1
      %rr = scf.if %ssm -> (i64) {
        %j = func.call @src_find(%g, %s) : (!llvm.ptr, !llvm.ptr) -> i64
        %got = arith.cmpi sge, %j, %c0 : i64
        %refs = scf.if %got -> (i64) {
          %sp = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %x = layout.load %sp, @mc_src::@refs : !llvm.ptr -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %joined = arith.cmpi sgt, %refs, %c0 : i64
        %x = scf.if %joined -> (i64) {
          %sp = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %r1 = arith.subi %refs, %c1 : i64
          layout.store %r1, %sp, @mc_src::@refs : i64, !llvm.ptr
          %last = arith.cmpi eq, %r1, %c0 : i64
          %chg = arith.select %last, %sp, %null : !llvm.ptr
          func.call @changed(%g, %lvl, %qrv, %wasact, %wasex, %chg, %now) : (!llvm.ptr, i64, i64, i1, i1, !llvm.ptr, i64) -> ()
          scf.yield %c0 : i64
        } else {
          scf.yield %enoent : i64
        }
        scf.yield %x : i64
      } else {
        %ar = layout.load %g, @mc_group::@asm_refs : !llvm.ptr -> i64
        %joined = arith.cmpi sgt, %ar, %c0 : i64
        %x = scf.if %joined -> (i64) {
          %ar1 = arith.subi %ar, %c1 : i64
          layout.store %ar1, %g, @mc_group::@asm_refs : i64, !llvm.ptr
          func.call @changed(%g, %lvl, %qrv, %wasact, %wasex, %null, %now) : (!llvm.ptr, i64, i64, i1, i1, !llvm.ptr, i64) -> ()
          scf.yield %c0 : i64
        } else {
          scf.yield %enoent : i64
        }
        scf.yield %x : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %enoent : i64
    }
    func.call @unlock(%fl) : (i64) -> ()
    %ok = arith.cmpi eq, %res, %c0 : i64
    scf.if %ok {
      func.call @wake() : () -> ()
    }
    return %res : i64
  }

  func.func @mc_joined(%a: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %al = func.call @mc_always(%a) : (!llvm.ptr) -> i1
    %r = scf.if %al -> (i1) {
      scf.yield %al : i1
    } else {
      // Per received multicast packet on every CPU: a seqlock read, no
      // lock and no shared write.
      %sq = llvm.mlir.addressof @mc_seq : !llvm.ptr
      %false = arith.constant false
      %j = scf.while (%prev = %false) : (i1) -> i1 {
        %s = llvm.call @seq_read_begin(%sq) : (!llvm.ptr) -> i32
        %i = func.call @find(%a) : (!llvm.ptr) -> i64
        %has = arith.cmpi sge, %i, %c0 : i64
        %x = scf.if %has -> (i1) {
          %g = func.call @grp(%i) : (i64) -> !llvm.ptr
          %y = func.call @active(%g) : (!llvm.ptr) -> i1
          scf.yield %y : i1
        } else {
          scf.yield %has : i1
        }
        %again = llvm.call @seq_read_retry(%sq, %s) : (!llvm.ptr, i32) -> i1
        scf.condition(%again) %x : i1
      } do {
      ^bb0(%v: i1):
        scf.yield %v : i1
      }
      scf.yield %j : i1
    }
    return %r : i1
  }

  // Copies g's included sources (join count > 0) to out; their number.
  func.func private @incl_srcs(%g: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.constant @MC_SOURCES
    %n = scf.for %j = %c0 to %ns step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %p = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %refs = layout.load %p, @mc_src::@refs : !llvm.ptr -> i64
      %in = arith.cmpi sgt, %refs, %c0 : i64
      scf.if %in {
        %d = func.call @slot16(%out, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @ipa_copy(%d, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %inc = arith.extui %in : i1 to i64
      %k1 = arith.addi %k, %inc : i64
      scf.yield %k1 : i64
    }
    return %n : i64
  }

  func.func @mc_group_at(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enoent = arith.constant -2 : i64
    %n = layout.constant @MC_GROUPS
    %in = arith.cmpi ult, %i, %n : i64
    %r = scf.if %in -> (i64) {
      %fl = func.call @lock() : () -> i64
      %g = func.call @grp(%i) : (i64) -> !llvm.ptr
      %live = layout.load %g, @mc_group::@live : !llvm.ptr -> i64
      %isl = arith.cmpi ne, %live, %c0 : i64
      %act = func.call @active(%g) : (!llvm.ptr) -> i1
      %show = arith.andi %isl, %act : i1
      %x = scf.if %show -> (i64) {
        llvm.call @ipa_copy(%out, %g) : (!llvm.ptr, !llvm.ptr) -> ()
        %so = layout.addr %out, @mc_info::@src : !llvm.ptr
        %k = func.call @incl_srcs(%g, %so) : (!llvm.ptr, !llvm.ptr) -> i64
        layout.store %k, %out, @mc_info::@nsrc : i64, !llvm.ptr
        %ex = func.call @excl(%g) : (!llvm.ptr) -> i1
        %m = arith.select %ex, %c2, %c1 : i64
        scf.yield %m : i64
      } else {
        scf.yield %c0 : i64
      }
      func.call @unlock(%fl) : (i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %enoent : i64
    }
    return %r : i64
  }

  //===-- queries -------------------------------------------------------===//

  // Adds the n queried sources to g's recorded list; overflow makes the
  // answer group-wide (qsrc_n -1).
  func.func private @add_qsrc(%g: !llvm.ptr, %srcs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %cap = layout.constant @MC_QSRC
    %q0 = layout.load %g, @mc_group::@qsrc_n : !llvm.ptr -> i64
    %start = arith.maxsi %q0, %c0 : i64
    %end = scf.for %k = %c0 to %n step %c1 iter_args(%q = %start) -> (i64) : i64 {
      %s = func.call @slot16(%srcs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = arith.cmpi sge, %q, %c0 : i64
      %nq = scf.if %ok -> (i64) {
        %qn = arith.maxsi %q, %c0 : i64
        %dup = scf.for %t = %c0 to %qn step %c1 iter_args(%d = %false) -> (i1) : i64 {
          %p = func.call @qsrc(%g, %t) : (!llvm.ptr, i64) -> !llvm.ptr
          %e = llvm.call @ipa_eq(%p, %s) : (!llvm.ptr, !llvm.ptr) -> i1
          %d2 = arith.ori %d, %e : i1
          scf.yield %d2 : i1
        }
        %y = scf.if %dup -> (i64) {
          scf.yield %q : i64
        } else {
          %room = arith.cmpi slt, %q, %cap : i64
          %z = scf.if %room -> (i64) {
            %p = func.call @qsrc(%g, %q) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.call @ipa_copy(%p, %s) : (!llvm.ptr, !llvm.ptr) -> ()
            %q1 = arith.addi %q, %c1 : i64
            scf.yield %q1 : i64
          } else {
            scf.yield %m1 : i64
          }
          scf.yield %z : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %q : i64
      }
      scf.yield %nq : i64
    }
    layout.store %end, %g, @mc_group::@qsrc_n : i64, !llvm.ptr
    return
  }

  func.func @mc_query(%v6: i1, %grp: !llvm.ptr, %srcs: !llvm.ptr, %nsrc: i64, %mrd: i64, %qrv: i64, %qi: i64, %ver: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ck = arith.select %v6, %c3, %c2 : i64
    func.call @count(%ck) : (i64) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %delay = func.call @rand_below(%mrd) : (i64) -> i64
    %due = arith.addi %now, %delay : i64
    %fl = func.call @lock() : () -> i64
    %f = func.call @fam(%v6) : (i1) -> !llvm.ptr
    %isv3 = arith.cmpi eq, %ver, %c3 : i64
    scf.if %isv3 {
      %hq = arith.cmpi ne, %qrv, %c0 : i64
      scf.if %hq {
        layout.store %qrv, %f, @mc_family::@qrv : i64, !llvm.ptr
      }
      %hi = arith.cmpi ne, %qi, %c0 : i64
      scf.if %hi {
        layout.store %qi, %f, @mc_family::@qi : i64, !llvm.ptr
      }
      %hr = arith.cmpi ne, %mrd, %c0 : i64
      scf.if %hr {
        layout.store %mrd, %f, @mc_family::@qri : i64, !llvm.ptr
      }
    }
    %ov = func.call @ovq(%f) : (!llvm.ptr) -> i64
    %until = arith.addi %now, %ov : i64
    // Only an older-version General Query sets its Querier Present timer
    // (RFC 9776 §7.2.1, RFC 9777 §8.2.1: a Group-Specific one MUST NOT
    // change the compatibility mode).
    %gq = llvm.icmp "eq" %grp, %null : !llvm.ptr
    %isv1a = arith.cmpi eq, %ver, %c1 : i64
    %isv2a = arith.cmpi eq, %ver, %c2 : i64
    %isv1 = arith.andi %isv1a, %gq : i1
    %isv2 = arith.andi %isv2a, %gq : i1
    scf.if %isv1 {
      layout.store %until, %f, @mc_family::@v1_until : i64, !llvm.ptr
    }
    scf.if %isv2 {
      layout.store %until, %f, @mc_family::@v2_until : i64, !llvm.ptr
    }
    %lvl = func.call @sync_mode(%v6, %now) : (i1, i64) -> i64
    %v3m = arith.cmpi eq, %lvl, %c3 : i64
    %gd = layout.load %f, @mc_family::@gen_due : !llvm.ptr -> i64
    %gpend = arith.cmpi ne, %gd, %c0 : i64
    %gsoon = arith.cmpi sle, %gd, %due : i64
    // Rule 1: an earlier General Query answer covers this query.
    %covered0 = arith.andi %gpend, %gsoon : i1
    %covered = arith.andi %covered0, %v3m : i1
    %general = llvm.icmp "eq" %grp, %null : !llvm.ptr
    scf.if %general {
      scf.if %v3m {
        %true = arith.constant true
        %set = arith.xori %covered, %true : i1
        scf.if %set {
          layout.store %due, %f, @mc_family::@gen_due : i64, !llvm.ptr
        }
      } else {
        %n = layout.constant @MC_GROUPS
        scf.for %i = %c0 to %n step %c1 : i64 {
          %g = func.call @grp(%i) : (i64) -> !llvm.ptr
          %live = layout.load %g, @mc_group::@live : !llvm.ptr -> i64
          %isl = arith.cmpi ne, %live, %c0 : i64
          %g6 = func.call @is6(%g) : (!llvm.ptr) -> i1
          %same = arith.cmpi eq, %g6, %v6 : i1
          %mine = arith.andi %isl, %same : i1
          scf.if %mine {
            %qd = layout.load %g, @mc_group::@query_due : !llvm.ptr -> i64
            %none = arith.cmpi eq, %qd, %c0 : i64
            %later = arith.cmpi sgt, %qd, %due : i64
            %set = arith.ori %none, %later : i1
            scf.if %set {
              layout.store %due, %g, @mc_group::@query_due : i64, !llvm.ptr
            }
            layout.store %m1, %g, @mc_group::@qsrc_n : i64, !llvm.ptr
          }
        }
      }
    } else {
      %i = func.call @find(%grp) : (!llvm.ptr) -> i64
      %has = arith.cmpi sge, %i, %c0 : i64
      %true = arith.constant true
      %ncov = arith.xori %covered, %true : i1
      %go = arith.andi %has, %ncov : i1
      scf.if %go {
        %g = func.call @grp(%i) : (i64) -> !llvm.ptr
        %qd = layout.load %g, @mc_group::@query_due : !llvm.ptr -> i64
        %pend = arith.cmpi ne, %qd, %c0 : i64
        %earlier = arith.minsi %qd, %due : i64
        %nd = arith.select %pend, %earlier, %due : i64
        layout.store %nd, %g, @mc_group::@query_due : i64, !llvm.ptr
        // Rules 3-5: a fresh or source-specific answer records the
        // queried sources; a group-specific query or a group-wide pending
        // answer stays group-wide.
        %qn = layout.load %g, @mc_group::@qsrc_n : !llvm.ptr -> i64
        %wide0 = arith.cmpi slt, %qn, %c0 : i64
        %wide1 = arith.andi %pend, %wide0 : i1
        %nosrc = arith.cmpi eq, %nsrc, %c0 : i64
        %wide2 = arith.ori %wide1, %nosrc : i1
        %nov3 = arith.xori %v3m, %true : i1
        %wide = arith.ori %wide2, %nov3 : i1
        scf.if %wide {
          layout.store %m1, %g, @mc_group::@qsrc_n : i64, !llvm.ptr
        } else {
          %fresh = arith.xori %pend, %true : i1
          scf.if %fresh {
            layout.store %c0, %g, @mc_group::@qsrc_n : i64, !llvm.ptr
          }
          func.call @add_qsrc(%g, %srcs, %nsrc) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
    }
    func.call @unlock(%fl) : (i64) -> ()
    func.call @wake() : () -> ()
    return
  }

  func.func @mc_report_heard(%v6: i1, %grp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c17 = arith.constant 17 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %fl = func.call @lock() : () -> i64
    %lvl = func.call @sync_mode(%v6, %now) : (i1, i64) -> i64
    %compat = arith.cmpi slt, %lvl, %c3 : i64
    %i = func.call @find(%grp) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %i, %c0 : i64
    %go = arith.andi %compat, %has : i1
    %cut = scf.if %go -> (i1) {
      %g = func.call @grp(%i) : (i64) -> !llvm.ptr
      %qd = layout.load %g, @mc_group::@query_due : !llvm.ptr -> i64
      %pend = arith.cmpi ne, %qd, %c0 : i64
      scf.if %pend {
        layout.store %c0, %g, @mc_group::@query_due : i64, !llvm.ptr
      }
      scf.yield %pend : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    func.call @unlock(%fl) : (i64) -> ()
    scf.if %cut {
      func.call @count(%c17) : (i64) -> ()
    }
    return
  }

  //===-- reports -------------------------------------------------------===//

  func.func @mc_record(%v6: i1, %p: !llvm.ptr, %type: i64, %grp: !llvm.ptr, %srcs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %t8 = arith.trunci %type : i64 to i8
    llvm.store %t8, %p : i8, !llvm.ptr
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %z8 = arith.constant 0 : i8
    llvm.store %z8, %p1 : i8, !llvm.ptr
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%p2, %n) : (!llvm.ptr, i64) -> ()
    %p4 = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %len = scf.if %v6 -> (i64) {
      llvm.call @ipa_copy(%p4, %grp) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.for %k = %c0 to %n step %c1 : i64 {
        %s = func.call @slot16(%srcs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %o0 = arith.muli %k, %c16 : i64
        %o = arith.addi %o0, %c20 : i64
        %d = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @ipa_copy(%d, %s) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %sl = arith.muli %n, %c16 : i64
      %l = arith.addi %sl, %c20 : i64
      scf.yield %l : i64
    } else {
      %g4 = llvm.call @ipa_get4(%grp) : (!llvm.ptr) -> i64
      llvm.call @be32_st(%p4, %g4) : (!llvm.ptr, i64) -> ()
      scf.for %k = %c0 to %n step %c1 : i64 {
        %s = func.call @slot16(%srcs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %s4 = llvm.call @ipa_get4(%s) : (!llvm.ptr) -> i64
        %o0 = arith.muli %k, %c4 : i64
        %o = arith.addi %o0, %c8 : i64
        %d = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%d, %s4) : (!llvm.ptr, i64) -> ()
      }
      %sl = arith.muli %n, %c4 : i64
      %l = arith.addi %sl, %c8 : i64
      scf.yield %l : i64
    }
    return %len : i64
  }

  // Appends a record to the per-group buffer at offset off; counts it.
  func.func private @put_rec(%v6: i1, %buf: !llvm.ptr, %off: i64, %type: i64, %grp: !llvm.ptr, %srcs: !llvm.ptr, %n: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l = func.call @mc_record(%v6, %p, %type, %grp, %srcs, %n) : (i1, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k = arith.addi %c10, %type : i64
    func.call @count(%k) : (i64) -> ()
    %r = arith.addi %off, %l : i64
    return %r : i64
  }

  // Current-state record of g (IS_EX({}) or IS_IN(sources)).
  func.func private @cur_rec(%v6: i1, %g: !llvm.ptr, %buf: !llvm.ptr, %off: i64, %tmp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ex = func.call @excl(%g) : (!llvm.ptr) -> i1
    %n = scf.if %ex -> (i64) {
      scf.yield %c0 : i64
    } else {
      %k = func.call @incl_srcs(%g, %tmp) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %k : i64
    }
    %t = arith.select %ex, %c2, %c1 : i64
    %r = func.call @put_rec(%v6, %buf, %off, %t, %g, %tmp, %n) : (i1, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Sources with retransmissions left whose join count is (allow) or is
  // not (block) positive, copied to out with one retransmission used.
  func.func private @cr_srcs(%g: !llvm.ptr, %out: !llvm.ptr, %allow: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.constant @MC_SOURCES
    %n = scf.for %j = %c0 to %ns step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %p = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %refs = layout.load %p, @mc_src::@refs : !llvm.ptr -> i64
      %cr = layout.load %p, @mc_src::@cr : !llvm.ptr -> i64
      %in = arith.cmpi sgt, %refs, %c0 : i64
      %kind = arith.cmpi eq, %in, %allow : i1
      %due = arith.cmpi sgt, %cr, %c0 : i64
      %take = arith.andi %kind, %due : i1
      scf.if %take {
        %d = func.call @slot16(%out, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @ipa_copy(%d, %p) : (!llvm.ptr, !llvm.ptr) -> ()
        %cr1 = arith.subi %cr, %c1 : i64
        layout.store %cr1, %p, @mc_src::@cr : i64, !llvm.ptr
      }
      %inc = arith.extui %take : i1 to i64
      %k1 = arith.addi %k, %inc : i64
      scf.yield %k1 : i64
    }
    return %n : i64
  }

  // Answer to a group-and-source-specific query (RFC 9776 §5.2): in
  // EXCLUDE {} mode IS_IN(queried), in INCLUDE (A) mode IS_IN(A ∩ queried)
  // when not empty.
  func.func private @src_answer(%v6: i1, %g: !llvm.ptr, %buf: !llvm.ptr, %off: i64, %tmp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.constant @MC_SOURCES
    %false = arith.constant false
    %qn = layout.load %g, @mc_group::@qsrc_n : !llvm.ptr -> i64
    %ex = func.call @excl(%g) : (!llvm.ptr) -> i1
    %n = scf.for %t = %c0 to %qn step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %q = func.call @qsrc(%g, %t) : (!llvm.ptr, i64) -> !llvm.ptr
      %inc0 = scf.for %j = %c0 to %ns step %c1 iter_args(%f = %false) -> (i1) : i64 {
        %p = func.call @gsrc(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %refs = layout.load %p, @mc_src::@refs : !llvm.ptr -> i64
        %in = arith.cmpi sgt, %refs, %c0 : i64
        %eq = llvm.call @ipa_eq(%p, %q) : (!llvm.ptr, !llvm.ptr) -> i1
        %h = arith.andi %in, %eq : i1
        %f2 = arith.ori %f, %h : i1
        scf.yield %f2 : i1
      }
      %take = arith.ori %ex, %inc0 : i1
      scf.if %take {
        %d = func.call @slot16(%tmp, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @ipa_copy(%d, %q) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %inc = arith.extui %take : i1 to i64
      %k1 = arith.addi %k, %inc : i64
      scf.yield %k1 : i64
    }
    %some = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %x = func.call @put_rec(%v6, %buf, %off, %c1, %g, %tmp, %n) : (i1, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %off : i64
    }
    return %r : i64
  }

  // Sends an IGMPv3 / MLDv2 Report whose records fill msg[8, len).
  func.func private @flush(%v6: i1, %msg: !llvm.ptr, %len: i64, %nrec: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant 34 : i64
    %t6 = arith.constant 143 : i64
    %ty = arith.select %v6, %t6, %t : i64
    %t8 = arith.trunci %ty : i64 to i8
    llvm.store %t8, %msg : i8, !llvm.ptr
    %m1 = llvm.getelementptr %msg[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %z8 = arith.constant 0 : i8
    llvm.store %z8, %m1 : i8, !llvm.ptr
    %m2 = llvm.getelementptr %msg[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%m2, %c0) : (!llvm.ptr, i64) -> ()
    %m4 = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%m4, %c0) : (!llvm.ptr, i64) -> ()
    %m6 = llvm.getelementptr %msg[6] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%m6, %nrec) : (!llvm.ptr, i64) -> ()
    %q = llvm.call @pkt_alloc_cap(%len) : (i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %has {
      %d = llvm.call @pkt_put(%q, %len) : (!llvm.ptr, i64) -> !llvm.ptr
      %u = llvm.call @memcpy(%d, %msg, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %v6 {
        %dst = llvm.mlir.addressof @a_mld2 : !llvm.ptr
        %x = llvm.call @ip6_mld_output(%q, %dst) : (!llvm.ptr, !llvm.ptr) -> i64
        func.call @count(%c5) : (i64) -> ()
      } else {
        %s = llvm.call @inet_csum_add(%c0, %d, %len) : (i64, !llvm.ptr, i64) -> i64
        %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
        %d2 = llvm.getelementptr %d[2] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @be16_st(%d2, %ck) : (!llvm.ptr, i64) -> ()
        %dst = llvm.mlir.addressof @a_v3rep : !llvm.ptr
        %x = llvm.call @ip4_output_ctl(%q, %dst, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @count(%c4) : (i64) -> ()
      }
    }
    return
  }

  // Older-version message for group grp: kind 1 IGMPv1 Report, 2 IGMPv2
  // Report, 3 IGMPv2 Leave Group, 4 MLDv1 Report, 5 MLDv1 Done.
  func.func private @send_compat(%kind: i64, %grp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v6 = arith.cmpi sge, %kind, %c4 : i64
    %len = arith.select %v6, %c24, %c8 : i64
    %q = llvm.call @pkt_alloc_cap(%len) : (i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %has {
      %d = llvm.call @pkt_put(%q, %len) : (!llvm.ptr, i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      %u = llvm.call @memset(%d, %z8, %len) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %ki = arith.index_cast %kind : i64 to index
      %ty = scf.index_switch %ki -> i64
      case 1 {
        %t = arith.constant 18 : i64
        scf.yield %t : i64
      }
      case 2 {
        %t = arith.constant 22 : i64
        scf.yield %t : i64
      }
      case 3 {
        %t = arith.constant 23 : i64
        scf.yield %t : i64
      }
      case 4 {
        %t = arith.constant 131 : i64
        scf.yield %t : i64
      }
      default {
        %t = arith.constant 132 : i64
        scf.yield %t : i64
      }
      %t8 = arith.trunci %ty : i64 to i8
      llvm.store %t8, %d : i8, !llvm.ptr
      %leave = arith.cmpi eq, %kind, %c3 : i64
      %done = arith.cmpi eq, %kind, %c5 : i64
      scf.if %v6 {
        %d8 = llvm.getelementptr %d[8] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @ipa_copy(%d8, %grp) : (!llvm.ptr, !llvm.ptr) -> ()
        %ar = llvm.mlir.addressof @a_allrtr6 : !llvm.ptr
        %dst = arith.select %done, %ar, %grp : !llvm.ptr
        %x = llvm.call @ip6_mld_output(%q, %dst) : (!llvm.ptr, !llvm.ptr) -> i64
      } else {
        %d4 = llvm.getelementptr %d[4] : (!llvm.ptr) -> !llvm.ptr, i8
        %g4 = llvm.call @ipa_get4(%grp) : (!llvm.ptr) -> i64
        llvm.call @be32_st(%d4, %g4) : (!llvm.ptr, i64) -> ()
        %s = llvm.call @inet_csum_add(%c0, %d, %len) : (i64, !llvm.ptr, i64) -> i64
        %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
        %d2 = llvm.getelementptr %d[2] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @be16_st(%d2, %ck) : (!llvm.ptr, i64) -> ()
        %ar = llvm.mlir.addressof @a_allrtr4 : !llvm.ptr
        %dst = arith.select %leave, %ar, %grp : !llvm.ptr
        %x = llvm.call @ip4_output_ctl(%q, %dst, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
      // Stats 6 v1/v2 reports, 7 leaves, 8 MLDv1 reports, 9 dones.
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c9 = arith.constant 9 : i64
      %k4 = arith.select %leave, %c7, %c6 : i64
      %k6a = arith.cmpi eq, %kind, %c4 : i64
      %k6 = arith.select %k6a, %c8, %c9 : i64
      %k = arith.select %v6, %k6, %k4 : i64
      func.call @count(%k) : (i64) -> ()
    }
    return
  }

  // One family's due reports and answers at now; returns its next
  // deadline.
  func.func private @step(%v6: i1, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %inf = arith.constant 9223372036854775807 : i64
    %sec = arith.constant 1000000000 : i64
    %tensec = arith.constant 10000000000 : i64
    %max = layout.constant @MC_MSG_MAX
    %ng = layout.constant @MC_GROUPS
    %c1280 = arith.constant 1280 : i64
    %c1024 = arith.constant 1024 : i64
    %c128 = arith.constant 128 : i64
    %msg = llvm.alloca %c1280 x i8 : (i64) -> !llvm.ptr
    %rec = llvm.alloca %c1024 x i8 : (i64) -> !llvm.ptr
    %tmp = llvm.alloca %c128 x i8 : (i64) -> !llvm.ptr
    %gaddr = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %fl0 = func.call @lock() : () -> i64
    %f = func.call @fam(%v6) : (i1) -> !llvm.ptr
    %lvl = func.call @sync_mode(%v6, %now) : (i1, i64) -> i64
    %gd = layout.load %f, @mc_family::@gen_due : !llvm.ptr -> i64
    %gset = arith.cmpi ne, %gd, %c0 : i64
    %gdue0 = arith.cmpi sle, %gd, %now : i64
    %gen = arith.andi %gset, %gdue0 : i1
    scf.if %gen {
      layout.store %c0, %f, @mc_family::@gen_due : i64, !llvm.ptr
    }
    %u1 = layout.load %f, @mc_family::@v1_until : !llvm.ptr -> i64
    %u2 = layout.load %f, @mc_family::@v2_until : !llvm.ptr -> i64
    func.call @unlock(%fl0) : (i64) -> ()
    %v3 = arith.cmpi eq, %lvl, %c3 : i64
    %ngen = arith.xori %gen, %true : i1
    %gkeep = arith.andi %gset, %ngen : i1
    %d0 = arith.select %gkeep, %gd, %inf : i64
    // A querier-present timer running out changes the mode.
    %f1 = arith.cmpi sgt, %u1, %now : i64
    %f2 = arith.cmpi sgt, %u2, %now : i64
    %t1 = arith.select %f1, %u1, %inf : i64
    %t2 = arith.select %f2, %u2, %inf : i64
    %d1 = arith.minsi %d0, %t1 : i64
    %dl0 = arith.minsi %d1, %t2 : i64
    %uri = arith.select %v3, %sec, %tensec : i64
    %out:3 = scf.for %i = %c0 to %ng step %c1 iter_args(%cur = %c8, %nrec = %c0, %best = %dl0) -> (i64, i64, i64) : i64 {
      %jit = func.call @rand_below(%uri) : (i64) -> i64
      %fl = func.call @lock() : () -> i64
      %g = func.call @grp(%i) : (i64) -> !llvm.ptr
      %live = layout.load %g, @mc_group::@live : !llvm.ptr -> i64
      %isl = arith.cmpi ne, %live, %c0 : i64
      %g6 = func.call @is6(%g) : (!llvm.ptr) -> i1
      %same = arith.cmpi eq, %g6, %v6 : i1
      %mine = arith.andi %isl, %same : i1
      // (record bytes, records, compat kind, next deadline)
      %w:4 = scf.if %mine -> (i64, i64, i64, i64) {
        llvm.call @ipa_copy(%gaddr, %g) : (!llvm.ptr, !llvm.ptr) -> ()
        %act = func.call @active(%g) : (!llvm.ptr) -> i1
        %isex = func.call @excl(%g) : (!llvm.ptr) -> i1
        %sil = func.call @silent(%g) : (!llvm.ptr) -> i1
        %rep = arith.xori %sil, %true : i1
        %nx = layout.load %g, @mc_group::@next : !llvm.ptr -> i64
        %nset = arith.cmpi ne, %nx, %c0 : i64
        %ndue0 = arith.cmpi sle, %nx, %now : i64
        %ndue = arith.andi %nset, %ndue0 : i1
        // State-change report.
        %sc:2 = scf.if %ndue -> (i64, i64) {
          %mcr = layout.load %g, @mc_group::@mode_cr : !llvm.ptr -> i64
          %mpend = arith.cmpi sgt, %mcr, %c0 : i64
          %mcr1 = arith.subi %mcr, %c1 : i64
          %res:2 = scf.if %v3 -> (i64, i64) {
            %r3 = scf.if %mpend -> (i64) {
              layout.store %mcr1, %g, @mc_group::@mode_cr : i64, !llvm.ptr
              %o = scf.if %rep -> (i64) {
                %n = scf.if %isex -> (i64) {
                  scf.yield %c0 : i64
                } else {
                  %k = func.call @incl_srcs(%g, %tmp) : (!llvm.ptr, !llvm.ptr) -> i64
                  scf.yield %k : i64
                }
                %t = arith.select %isex, %c4, %c3 : i64
                %x = func.call @put_rec(%v6, %rec, %c0, %t, %g, %tmp, %n) : (i1, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
                scf.yield %x : i64
              } else {
                scf.yield %c0 : i64
              }
              scf.yield %o : i64
            } else {
              %na = func.call @cr_srcs(%g, %tmp, %true) : (!llvm.ptr, !llvm.ptr, i1) -> i64
              %ha = arith.cmpi sgt, %na, %c0 : i64
              %pa = arith.andi %ha, %rep : i1
              %o1 = scf.if %pa -> (i64) {
                %x = func.call @put_rec(%v6, %rec, %c0, %c5, %g, %tmp, %na) : (i1, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
                scf.yield %x : i64
              } else {
                scf.yield %c0 : i64
              }
              %false = arith.constant false
              %nb = func.call @cr_srcs(%g, %tmp, %false) : (!llvm.ptr, !llvm.ptr, i1) -> i64
              %hb = arith.cmpi sgt, %nb, %c0 : i64
              %pb = arith.andi %hb, %rep : i1
              %o2 = scf.if %pb -> (i64) {
                %x = func.call @put_rec(%v6, %rec, %o1, %c6, %g, %tmp, %nb) : (i1, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
                scf.yield %x : i64
              } else {
                scf.yield %o1 : i64
              }
              scf.yield %o2 : i64
            }
            scf.yield %r3, %c0 : i64, i64
          } else {
            func.call @clear_cr(%g) : (!llvm.ptr) -> ()
            %k = scf.if %mpend -> (i64) {
              layout.store %mcr1, %g, @mc_group::@mode_cr : i64, !llvm.ptr
              // Report (kind = mode 1 / 2) while joined, Leave / Done
              // after the last leave.
              %k4 = arith.select %act, %lvl, %c3 : i64
              %k6 = arith.select %act, %c4, %c5 : i64
              %kk = arith.select %v6, %k6, %k4 : i64
              %ks = arith.select %rep, %kk, %c0 : i64
              scf.yield %ks : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %c0, %k : i64, i64
          }
          %pend = func.call @pending(%g) : (!llvm.ptr) -> i1
          %later = arith.addi %now, %jit : i64
          %nn = arith.select %pend, %later, %c0 : i64
          layout.store %nn, %g, @mc_group::@next : i64, !llvm.ptr
          scf.yield %res#0, %res#1 : i64, i64
        } else {
          scf.yield %c0, %c0 : i64, i64
        }
        // Query answer.
        %qd = layout.load %g, @mc_group::@query_due : !llvm.ptr -> i64
        %qset = arith.cmpi ne, %qd, %c0 : i64
        %qdue0 = arith.cmpi sle, %qd, %now : i64
        %qdue = arith.andi %qset, %qdue0 : i1
        %ans = arith.andi %act, %rep : i1
        %qa:2 = scf.if %qdue -> (i64, i64) {
          layout.store %c0, %g, @mc_group::@query_due : i64, !llvm.ptr
          %r:2 = scf.if %ans -> (i64, i64) {
            %x:2 = scf.if %v3 -> (i64, i64) {
              %qn = layout.load %g, @mc_group::@qsrc_n : !llvm.ptr -> i64
              %wide = arith.cmpi slt, %qn, %c0 : i64
              %o = scf.if %wide -> (i64) {
                %y = func.call @cur_rec(%v6, %g, %rec, %sc#0, %tmp) : (i1, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
                scf.yield %y : i64
              } else {
                %y = func.call @src_answer(%v6, %g, %rec, %sc#0, %tmp) : (i1, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
                scf.yield %y : i64
              }
              scf.yield %o, %sc#1 : i64, i64
            } else {
              %kk = arith.select %v6, %c4, %lvl : i64
              scf.yield %sc#0, %kk : i64, i64
            }
            scf.yield %x#0, %x#1 : i64, i64
          } else {
            scf.yield %sc#0, %sc#1 : i64, i64
          }
          scf.yield %r#0, %r#1 : i64, i64
        } else {
          scf.yield %sc#0, %sc#1 : i64, i64
        }
        // General Query answer.
        %ga0 = arith.andi %gen, %ans : i1
        %ga = arith.andi %ga0, %v3 : i1
        %rl = scf.if %ga -> (i64) {
          %y = func.call @cur_rec(%v6, %g, %rec, %qa#0, %tmp) : (i1, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %qa#0 : i64
        }
        // Records in rec: count them back from their headers.
        %nrr = func.call @rec_count(%v6, %rec, %rl) : (i1, !llvm.ptr, i64) -> i64
        %nx2 = layout.load %g, @mc_group::@next : !llvm.ptr -> i64
        %qd2 = layout.load %g, @mc_group::@query_due : !llvm.ptr -> i64
        %nz = arith.cmpi ne, %nx2, %c0 : i64
        %qz = arith.cmpi ne, %qd2, %c0 : i64
        %e1 = arith.select %nz, %nx2, %inf : i64
        %e2 = arith.select %qz, %qd2, %inf : i64
        %e = arith.minsi %e1, %e2 : i64
        func.call @maybe_free(%g) : (!llvm.ptr) -> ()
        scf.yield %rl, %nrr, %qa#1, %e : i64, i64, i64, i64
      } else {
        scf.yield %c0, %c0, %c0, %inf : i64, i64, i64, i64
      }
      func.call @unlock(%fl) : (i64) -> ()
      %kind = arith.cmpi ne, %w#2, %c0 : i64
      scf.if %kind {
        func.call @send_compat(%w#2, %gaddr) : (i64, !llvm.ptr) -> ()
      }
      %some = arith.cmpi sgt, %w#0, %c0 : i64
      %r:2 = scf.if %some -> (i64, i64) {
        %end = arith.addi %cur, %w#0 : i64
        %over = arith.cmpi sgt, %end, %max : i64
        %base:2 = scf.if %over -> (i64, i64) {
          func.call @flush(%v6, %msg, %cur, %nrec) : (i1, !llvm.ptr, i64, i64) -> ()
          scf.yield %c8, %c0 : i64, i64
        } else {
          scf.yield %cur, %nrec : i64, i64
        }
        %dp = llvm.getelementptr %msg[%base#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u = llvm.call @memcpy(%dp, %rec, %w#0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %c2b = arith.addi %base#0, %w#0 : i64
        %n2 = arith.addi %base#1, %w#1 : i64
        scf.yield %c2b, %n2 : i64, i64
      } else {
        scf.yield %cur, %nrec : i64, i64
      }
      %b2 = arith.minsi %best, %w#3 : i64
      scf.yield %r#0, %r#1, %b2 : i64, i64, i64
    }
    %left = arith.cmpi sgt, %out#1, %c0 : i64
    scf.if %left {
      func.call @flush(%v6, %msg, %out#0, %out#1) : (i1, !llvm.ptr, i64, i64) -> ()
    }
    return %out#2 : i64
  }

  // Number of group records in buf[0, len).
  func.func private @rec_count(%v6: i1, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %hl = arith.select %v6, %c20, %c8 : i64
    %al = arith.select %v6, %c16, %c4 : i64
    %r:2 = scf.while (%o = %c0, %n = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %o, %len : i64
      scf.condition(%more) %o, %n : i64, i64
    } do {
    ^bb0(%o: i64, %n: i64):
      %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %ns = llvm.call @be16_ld(%p2) : (!llvm.ptr) -> i64
      %sl = arith.muli %ns, %al : i64
      %rl = arith.addi %hl, %sl : i64
      %o2 = arith.addi %o, %rl : i64
      %n2 = arith.addi %n, %c1 : i64
      scf.yield %o2, %n2 : i64, i64
    }
    return %r#1 : i64
  }

  // Installs the link-layer multicast filter when the group set changed.
  func.func private @filter_sync() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %g = llvm.mlir.addressof @dirty : !llvm.ptr
    %d = llvm.atomicrmw xchg %g, %c0 acq_rel : !llvm.ptr, i64
    %go = arith.cmpi ne, %d, %c0 : i64
    scf.if %go {
      %nm = layout.constant @MC_MACS
      %bytes = arith.muli %nm, %c8 : i64
      %macs = llvm.alloca %bytes x i8 : (i64) -> !llvm.ptr
      %a = llvm.mlir.addressof @a_allsys : !llvm.ptr
      %b = llvm.mlir.addressof @a_allnodes : !llvm.ptr
      func.call @mac_of(%a, %macs) : (!llvm.ptr, !llvm.ptr) -> ()
      %m1 = llvm.getelementptr %macs[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @mac_of(%b, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %ng = layout.constant @MC_GROUPS
      %fl = func.call @lock() : () -> i64
      %two = arith.constant 2 : i64
      %n = scf.for %i = %c0 to %ng step %c1 iter_args(%k = %two) -> (i64) : i64 {
        %gp = func.call @grp(%i) : (i64) -> !llvm.ptr
        %live = layout.load %gp, @mc_group::@live : !llvm.ptr -> i64
        %isl = arith.cmpi ne, %live, %c0 : i64
        scf.if %isl {
          %o = arith.muli %k, %c6 : i64
          %mp = llvm.getelementptr %macs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @mac_of(%gp, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %inc = arith.extui %isl : i1 to i64
        %k1 = arith.addi %k, %inc : i64
        scf.yield %k1 : i64
      }
      func.call @unlock(%fl) : (i64) -> ()
      %r = llvm.call @net_rx_mc_filter(%macs, %n) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %nosup = arith.cmpi eq, %r, %eopnotsupp : i64
      scf.if %ok {
        func.call @count(%c18) : (i64) -> ()
      } else {
        %true = arith.constant true
        %fail = arith.xori %nosup, %true : i1
        scf.if %fail {
          func.call @count(%c19) : (i64) -> ()
        }
      }
    }
    return
  }

  // Ethernet multicast MAC of group a (RFC 1112 §6.4, RFC 2464 §7).
  func.func private @mac_of(%a: !llvm.ptr, %out: !llvm.ptr) {
    %v6 = func.call @is6(%a) : (!llvm.ptr) -> i1
    scf.if %v6 {
      llvm.call @ip6_mcast_mac(%a, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %g4 = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      llvm.call @ip4_mcast_mac(%g4, %out) : (i64, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @mc_task(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %idle = arith.constant 60000000000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %w = llvm.mlir.addressof @mc_wait : !llvm.ptr
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %now = llvm.call @monotonic_ns() : () -> i64
      %a = func.call @step(%false, %now) : (i1, i64) -> i64
      %b = func.call @step(%true, %now) : (i1, i64) -> i64
      func.call @filter_sync() : () -> ()
      %cap = arith.addi %now, %idle : i64
      %m = arith.minsi %a, %b : i64
      %dl = arith.minsi %m, %cap : i64
      %woke = llvm.call @net_timed_wait(%w, %dl) : (!llvm.ptr, i64) -> i1
      scf.yield
    }
    return %c0 : i64
  }

  //===-- IGMP input (RFC 9776 §4.1, §7.1; RFC 2236 §2) -------------------===//

  // Max Resp Code / QQIC (RFC 9776 §4.1.1, §4.1.7): below 128 the value,
  // else (mant | 0x10) << (exp + 3).
  func.func private @fp8(%c: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %small = arith.cmpi ult, %c, %c128 : i64
    %mant0 = arith.andi %c, %c15 : i64
    %mant = arith.ori %mant0, %c16 : i64
    %e0 = arith.shrui %c, %c4 : i64
    %e1 = arith.andi %e0, %c7 : i64
    %e = arith.addi %e1, %c3 : i64
    %big = arith.shli %mant, %e : i64
    %r = arith.select %small, %c, %big : i64
    return %r : i64
  }

  func.func @igmp_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c22 = arith.constant 22 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %tenth = arith.constant 100000000 : i64
    %sec = arith.constant 1000000000 : i64
    %allsys = arith.constant 3758096385 : i64
    func.call @count(%c0) : (i64) -> ()
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %len = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
    %m = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %long = arith.cmpi uge, %len, %c8 : i64
    %ok = scf.if %long -> (i1) {
      %s = llvm.call @inet_csum_add(%c0, %m, %len) : (i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
      %g = arith.cmpi eq, %ck, %c0 : i64
      scf.yield %g : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %ok {
      %tb = llvm.load %m : !llvm.ptr -> i8
      %type = arith.extui %tb : i8 to i64
      %m1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %mb = llvm.load %m1 : !llvm.ptr -> i8
      %mrc = arith.extui %mb : i8 to i64
      %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
      %g4 = llvm.call @be32_ld(%m4) : (!llvm.ptr) -> i64
      %hd = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %dst = llvm.call @be32_ld(%hd) : (!llvm.ptr) -> i64
      %g16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      llvm.call @ipa_set4(%g16, %g4) : (!llvm.ptr, i64) -> ()
      %isq = arith.cmpi eq, %type, %c17 : i64
      scf.if %isq {
        // Version by length (RFC 9776 §7.1): 8 bytes v1 (Max Resp Code
        // 0) or v2, 12+ v3, anything else ignored.
        %is8 = arith.cmpi eq, %len, %c8 : i64
        %v3 = arith.cmpi uge, %len, %c12 : i64
        %mz = arith.cmpi eq, %mrc, %c0 : i64
        %v1 = arith.andi %is8, %mz : i1
        %ver0 = arith.select %v3, %c3, %c0 : i64
        %ver1 = arith.select %is8, %c2, %ver0 : i64
        %ver = arith.select %v1, %c1, %ver1 : i64
        %nsrc = scf.if %v3 -> (i64) {
          %m10 = llvm.getelementptr %m[10] : (!llvm.ptr) -> !llvm.ptr, i8
          %n = llvm.call @be16_ld(%m10) : (!llvm.ptr) -> i64
          scf.yield %n : i64
        } else {
          scf.yield %c0 : i64
        }
        %sl = arith.muli %nsrc, %c4 : i64
        %need = arith.addi %sl, %c12 : i64
        %fits0 = arith.cmpi ule, %need, %len : i64
        %true = arith.constant true
        %nv3 = arith.xori %v3, %true : i1
        %fits = arith.ori %fits0, %nv3 : i1
        // General queries go to all-systems, specific ones to the group.
        %general = arith.cmpi eq, %g4, %c0 : i64
        %tosys = arith.cmpi eq, %dst, %allsys : i64
        %togrp = arith.cmpi eq, %dst, %g4 : i64
        %dok = arith.select %general, %tosys, %togrp : i1
        %known = arith.cmpi ne, %ver, %c0 : i64
        %a1 = arith.andi %known, %fits : i1
        %valid = arith.andi %a1, %dok : i1
        scf.if %valid {
          // Max Resp Time: IGMPv1 10 s, else the code in 1/10 s.
          %code = func.call @fp8(%mrc) : (i64) -> i64
          %v2 = arith.cmpi eq, %ver, %c2 : i64
          %raw = arith.select %v3, %code, %mrc : i64
          %t = arith.muli %raw, %tenth : i64
          %ten = arith.constant 10000000000 : i64
          %mrd = arith.select %v1, %ten, %t : i64
          %qrv = scf.if %v3 -> (i64) {
            %m8 = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
            %b8 = llvm.load %m8 : !llvm.ptr -> i8
            %b = arith.extui %b8 : i8 to i64
            %q = arith.andi %b, %c7 : i64
            scf.yield %q : i64
          } else {
            scf.yield %c0 : i64
          }
          %qi = scf.if %v3 -> (i64) {
            %m9 = llvm.getelementptr %m[9] : (!llvm.ptr) -> !llvm.ptr, i8
            %b9 = llvm.load %m9 : !llvm.ptr -> i8
            %b = arith.extui %b9 : i8 to i64
            %q = func.call @fp8(%b) : (i64) -> i64
            %qn = arith.muli %q, %sec : i64
            scf.yield %qn : i64
          } else {
            scf.yield %c0 : i64
          }
          // Queried sources (more than MC_QSRC: answered group-wide).
          %cap = layout.constant @MC_QSRC
          %c128 = arith.constant 128 : i64
          %srcs = llvm.alloca %c128 x i8 : (i64) -> !llvm.ptr
          %fitq = arith.cmpi ule, %nsrc, %cap : i64
          %n = arith.select %fitq, %nsrc, %c0 : i64
          scf.for %k = %c0 to %n step %c1 : i64 {
            %o0 = arith.muli %k, %c4 : i64
            %o = arith.addi %o0, %c12 : i64
            %sp = llvm.getelementptr %m[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %s4 = llvm.call @be32_ld(%sp) : (!llvm.ptr) -> i64
            %d = func.call @slot16(%srcs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.call @ipa_set4(%d, %s4) : (!llvm.ptr, i64) -> ()
          }
          %gp = arith.select %general, %null, %g16 : !llvm.ptr
          func.call @mc_query(%false, %gp, %srcs, %n, %mrd, %qrv, %qi, %ver) : (i1, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
        }
      }
      // Another host's IGMPv1 / IGMPv2 report (RFC 2236 §3 suppression).
      %r1 = arith.cmpi eq, %type, %c18 : i64
      %r2 = arith.cmpi eq, %type, %c22 : i64
      %isr = arith.ori %r1, %r2 : i1
      scf.if %isr {
        func.call @mc_report_heard(%false, %g16) : (i1, !llvm.ptr) -> ()
      }
    } else {
      func.call @count(%c1) : (i64) -> ()
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return
  }
}
