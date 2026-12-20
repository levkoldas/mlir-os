// UDP over IPv4 and IPv6 (RFC 768; RFC 8200 §8.1; RFC 1122 §4.1) with a
// native socket API (spec §10.1: datagrams delivered to a function pointer
// or a per-socket queue, no descriptors).
//
// Socket table: 256 hash buckets of singly linked sockets.  A connected
// socket is hashed by its 4-tuple (local port, remote address, remote
// port) with the shared mix64 finaliser (lib/hash/mix.mlir); a socket that
// is only bound is hashed by (local port, ::, 0).  Input looks up the exact
// 4-tuple first, then the bound-only entry, so connected sockets win.  A
// socket bound to a specific local address only accepts datagrams for it.
// Lookups run under rcu_read_lock (sync/rcu.mlir); an insertion or removal
// takes only its bucket's lock (one per bucket, on its own cache line; a
// connect moving a socket takes both buckets in index order) and
// publishes links with release stores; closed sockets are freed after a
// grace period (call_rcu).  So binds, connects and closes on different
// CPUs (every DNS query opens an ephemeral socket) proceed in parallel.
// Each socket owns its local port exclusively (a 65536-bit port map
// claimed and released with atomic OR / AND, lock-free) unless every
// socket on the port asked for sharing (udp_set_reuse before binding, BSD
// SO_REUSEADDR for UDP, so several listeners get a multicast group's
// datagrams; checking and releasing a shared port scans the table,
// O(buckets + sockets), under @share_lock, which only binds, connects and
// closes of sharing sockets take); ephemeral ports are drawn at random from
// 49152-65535 (RFC 6056 §3.3.1, Algorithm 1).
// Lookup is O(1) expected; delivery holds the RCU read lock, so receive
// callbacks must not block.
//
// Input: UDP length >= 8 and within the IP payload (the datagram is
// trimmed to it), checksum verified unless it is 0 over IPv4 (RFC 768); a
// zero checksum over IPv6 is invalid (RFC 8200 §8.1).  A datagram for no
// socket answers ICMP port unreachable unless it was sent to a
// broadcast/multicast address.  Delivery: a socket with a callback gets
// fn(ctx, sock, data, len, from16, port) in the receive task; otherwise the
// datagram (its packet buffer) joins the socket's queue, at most 64 deep
// (further datagrams are dropped and counted), and wakes the receiver.
// A datagram to a broadcast or multicast address goes to every matching
// socket bound to its port (a copy per queue), for a multicast group only
// to the sockets that joined it for the datagram's source (all-systems
// 224.0.0.1 and all-nodes ff02::1 count as joined by everyone; Linux's
// IP_MULTICAST_ALL = 0 behaviour), O(sockets in two buckets *
// memberships).
//
// Multicast membership (RFC 3376 §2 / RFC 3810 §3 socket interface, the
// lightweight form of RFC 5790: per socket a group is joined from any
// source or from listed sources, not both): udp_join_group /
// udp_leave_group keep at most UDP_MC_MAX = 8 (group, source) pairs per
// socket and feed the interface state of net/igmp.mlir (IGMPv3 / MLDv2
// reports); udp_close leaves them all.  There is one interface, so no
// interface index is taken.
//
// Output: 8-byte header, checksum always computed (or offloaded), sent
// through ip_output from the socket's bound address (or the route's
// source).  Datagrams up to 65507 bytes; IP fragments larger ones.
//
// Socket: @udp_sock (guest/layout/udp.mlir; field meanings there).
//
// ICMP errors (udp_icmp_error, from net/icmp4.mlir icmp_err_deliver for
// ICMP and ICMPv6; RFC 1122 §4.1.3.3: UDP passes every ICMP error to the
// application).  The quoted datagram's 4-tuple finds the socket like an
// arriving datagram from the quoted destination (connected sockets
// first).  A connected socket latches the error (ECONNREFUSED for port
// unreachable, EHOSTUNREACH, ENETUNREACH, ...; EMSGSIZE for a path MTU
// report only with udp_set_dontfrag, else IP fragments the datagram), and
// its next udp_recvfrom or udp_sendto returns it once, waking a blocked
// receiver (Linux semantics for connected sockets, where unconnected ones
// would see errors meant for any peer).  Every matching socket with an
// error callback also gets ecb(ctx, sock, -errno, dst16, dport, info) in
// the receive path (RCU read lock held: must not block; info = the path
// MTU for EMSGSIZE, else 0).
//
// ECN (RFC 3168 §5): per datagram, as Linux's IP_TOS control message:
// udp_sendto_ecn gives the codepoint of one datagram's IP header, and a
// packet callback (udp_set_pkt_callback) receives the ECN field of each
// arriving datagram.  Readiness of
// several sockets: udp_set_notify(sock, w) additionally wakes wait object
// w whenever a datagram is queued, so one task can wait for any of its
// sockets with net_timed_wait(w) and poll them with timeout 0.
//
// API (errors are negative errno values):
//   udp_open() -> sock|null            udp_close(sock)
//   udp_bind(sock, a16|null, port) -> 0|-EADDRINUSE|-EINVAL
//       port 0 = random ephemeral port; a16 null or unspecified = any
//   udp_connect(sock, a16, port) -> 0|err   binds an ephemeral port first
//   udp_sendto(sock, a16|null, port, buf, len) -> len|err
//       null address = the connected peer (-ENOTCONN when unconnected);
//       a pending ICMP error of a connected socket is returned first
//   udp_recvfrom(sock, buf, cap, from16|null, port_ptr|null, timeout_ns)
//       -> bytes copied|-ETIMEDOUT|-EAGAIN|pending ICMP error (timeout 0 =
//       poll, < 0 = forever; one receiver per socket; longer datagrams are
//       truncated)
//   udp_set_callback(sock, fn, ctx)    fn null = back to queued delivery
//   udp_set_pkt_callback(sock, fn, ctx)   ownership transfer: every
//       datagram goes to fn(ctx, sock, pkt, data, len, from16, port, ecn)
//       -> 1 kept (fn now owns pkt; data stays valid until it frees pkt) |
//       0 (pkt freed here), in the receive task of the CPU the packet was
//       steered to (RCU read lock held: fn must not block); a consumer on
//       another task receives it with no copy (fn null = queued delivery)
//   udp_sendto_ecn(sock, a16|null, port, buf, len, cp) -> len|err   as
//       udp_sendto (which sends Not-ECT), with ECN codepoint cp (0 Not-ECT,
//       1 ECT(1), 2 ECT(0), 3 CE): no socket state, so tasks on several
//       CPUs may send on one socket with different codepoints at once
//   udp_set_dontfrag(sock, on)         DF / no fragmentation: a datagram
//       above the path MTU fails with -EMSGSIZE (RFC 9000 §14)
//   udp_set_class(sock, cls) -> 0|-EINVAL   TX service class of later
//       datagrams (@pkt::@class, TXC_* of guest/layout/txsched.mlir; 0 =
//       TXC_UDP, the default)
//   udp_set_notify(sock, w|null)       extra wait object woken on arrival
//   udp_set_err_callback(sock, fn, ctx)   ICMP error callback (fn null: none)
//   udp_set_reuse(sock, on)            before udp_bind: share the port with
//       other sockets that set it (an explicit port only)
//   udp_join_group(sock, group16, source16|null) -> 0|-EINVAL (not a
//       group, or the group is joined in the other mode)|-EADDRINUSE
//       (already joined)|-ENOBUFS (UDP_MC_MAX memberships)|-ENOSPC
//       (interface table full)|-ENOMEM   null / :: source = any source
//   udp_leave_group(sock, group16, source16|null) -> 0|-EADDRNOTAVAIL
//   udp_icmp_error(la16, ra16, uh, len, err, kind, mtu) -> 0 delivered |
//       -ENOENT no socket   (icmp_err_deliver; kind 0 soft, 1 hard, 2 MTU)
//   udp_local_port(sock) -> port
//   udp_input(pkt)                     registered for protocol 17
//   udp_stat(k): 0 received, 1 bad length/checksum, 2 no socket,
//       3 queue overflow, 4 sent
module {
  // One lock per bucket, each on its own 64-byte line; @share_lock
  // serialises the operations that change who shares a port.
  llvm.mlir.global internal @bucket_locks() {alignment = 64 : i64} : !llvm.array<16384 x i8> {
    %z = llvm.mlir.zero : !llvm.array<16384 x i8>
    llvm.return %z : !llvm.array<16384 x i8>
  }
  llvm.mlir.global internal @share_lock(0 : i32) {alignment = 8 : i64} : i32
  llvm.mlir.global internal @buckets(dense<0> : tensor<256xi64>) {alignment = 8 : i64} : !llvm.array<256 x i64>
  llvm.mlir.global internal @ports(dense<0> : tensor<1024xi64>) {alignment = 8 : i64} : !llvm.array<1024 x i64>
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
    %n = arith.constant 5 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @rcu_read_lock()
  llvm.func @rcu_read_unlock()
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @mix64(i64) -> i64
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ip_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @l4_csum_ok(!llvm.ptr) -> i1
  llvm.func @icmp_send_unreach(!llvm.ptr, i64)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_is_unspec(!llvm.ptr) -> i1
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @mc_join(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mc_leave(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mc_always(!llvm.ptr) -> i1

  func.func private @count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func @udp_stat(%k: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %kk = arith.minui %k, %c4 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%g, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  //===-- hashing and the table -----------------------------------------===//

  func.func private @hash(%lport: i64, %raddr: !llvm.ptr, %rport: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c29 = arith.constant 29 : i64
    %c255 = arith.constant 255 : i64
    %lo = llvm.load %raddr {alignment = 1 : i64} : !llvm.ptr -> i64
    %hp = llvm.getelementptr %raddr[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hi = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i64
    %hr = llvm.intr.fshl(%hi, %hi, %c29) : (i64, i64, i64) -> i64
    %pp = arith.shli %lport, %c16 : i64
    %ports = arith.ori %pp, %rport : i64
    %k1 = arith.xori %ports, %lo : i64
    %k = arith.xori %k1, %hr : i64
    %m = llvm.call @mix64(%k) : (i64) -> i64
    %b = arith.andi %m, %c255 : i64
    return %b : i64
  }

  func.func private @bucket(%b: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @buckets : !llvm.ptr
    %p = llvm.getelementptr %g[0, %b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
    return %p : !llvm.ptr
  }

  // Bucket of s from its current state.
  func.func private @sock_bucket(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lport = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
    %conn = layout.load %s, @udp_sock::@connected : !llvm.ptr -> i64
    %isc = arith.cmpi ne, %conn, %c0 : i64
    %b = scf.if %isc -> (i64) {
      %ra = layout.addr %s, @udp_sock::@raddr : !llvm.ptr
      %rp = layout.load %s, @udp_sock::@rport : !llvm.ptr -> i64
      %h = func.call @hash(%lport, %ra, %rp) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %h : i64
    } else {
      %z = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      llvm.store %c0, %z : i64, !llvm.ptr
      %z8 = llvm.getelementptr %z[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %z8 : i64, !llvm.ptr
      %h = func.call @hash(%lport, %z, %c0) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %h : i64
    }
    return %b : i64
  }

  func.func private @bucket_lock(%b: i64) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %g = llvm.mlir.addressof @bucket_locks : !llvm.ptr
    %o = arith.muli %b, %c64 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Locks buckets b1 and b2 in index order (once when equal).
  func.func private @lock2(%b1: i64, %b2: i64) -> i64 {
    %lo = arith.minui %b1, %b2 : i64
    %hi = arith.maxui %b1, %b2 : i64
    %l1 = func.call @bucket_lock(%lo) : (i64) -> !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%l1) : (!llvm.ptr) -> i64
    %two = arith.cmpi ne, %lo, %hi : i64
    scf.if %two {
      %l2 = func.call @bucket_lock(%hi) : (i64) -> !llvm.ptr
      llvm.call @spin_lock(%l2) : (!llvm.ptr) -> ()
    }
    return %fl : i64
  }
  func.func private @unlock2(%b1: i64, %b2: i64, %fl: i64) {
    %lo = arith.minui %b1, %b2 : i64
    %hi = arith.maxui %b1, %b2 : i64
    %two = arith.cmpi ne, %lo, %hi : i64
    scf.if %two {
      %l2 = func.call @bucket_lock(%hi) : (i64) -> !llvm.ptr
      llvm.call @spin_unlock(%l2) : (!llvm.ptr) -> ()
    }
    %l1 = func.call @bucket_lock(%lo) : (i64) -> !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%l1, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Links s into the bucket of its state; that bucket's lock held.
  func.func private @link(%s: !llvm.ptr) {
    %b = func.call @sock_bucket(%s) : (!llvm.ptr) -> i64
    %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
    %head = llvm.load %bp : !llvm.ptr -> i64
    layout.store %head, %s, @udp_sock::@link : i64, !llvm.ptr
    layout.store %b, %s, @udp_sock::@bucket : i64, !llvm.ptr
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    llvm.store %si, %bp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // s's bucket lock held; s must be linked.
  func.func private @unlink(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %b = layout.load %s, @udp_sock::@bucket : !llvm.ptr -> i64
    %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %next = layout.load %s, @udp_sock::@link : !llvm.ptr -> i64
    // Walk to the link that points at s.
    %slot = scf.while (%p = %bp) : (!llvm.ptr) -> !llvm.ptr {
      %v = llvm.load %p : !llvm.ptr -> i64
      %found = arith.cmpi eq, %v, %si : i64
      %end = arith.cmpi eq, %v, %c0 : i64
      %stop = arith.ori %found, %end : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      scf.condition(%more) %p : !llvm.ptr
    } do {
    ^bb0(%p: !llvm.ptr):
      %v = llvm.load %p : !llvm.ptr -> i64
      %n = llvm.inttoptr %v : i64 to !llvm.ptr
      %np = layout.addr %n, @udp_sock::@link : !llvm.ptr
      scf.yield %np : !llvm.ptr
    }
    %v = llvm.load %slot : !llvm.ptr -> i64
    %hit = arith.cmpi eq, %v, %si : i64
    scf.if %hit {
      llvm.store %next, %slot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    layout.store %m1, %s, @udp_sock::@bucket : i64, !llvm.ptr
    return
  }

  func.func private @port_word(%port: i64) -> !llvm.ptr {
    %c6 = arith.constant 6 : i64
    %w = arith.shrui %port, %c6 : i64
    %g = llvm.mlir.addressof @ports : !llvm.ptr
    %p = llvm.getelementptr %g[0, %w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<1024 x i64>
    return %p : !llvm.ptr
  }
  // Claims port (one atomic OR on the port map); false when in use.
  func.func private @port_take(%port: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %p = func.call @port_word(%port) : (i64) -> !llvm.ptr
    %b = arith.andi %port, %c63 : i64
    %bit = arith.shli %c1, %b : i64
    %w = llvm.atomicrmw _or %p, %bit acq_rel : !llvm.ptr, i64
    %u = arith.andi %w, %bit : i64
    %free = arith.cmpi eq, %u, %c0 : i64
    return %free : i1
  }
  func.func private @port_release(%port: i64) {
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %all = arith.constant -1 : i64
    %p = func.call @port_word(%port) : (i64) -> !llvm.ptr
    %b = arith.andi %port, %c63 : i64
    %bit = arith.shli %c1, %b : i64
    %nb = arith.xori %bit, %all : i64
    %w = llvm.atomicrmw _and %p, %nb acq_rel : !llvm.ptr, i64
    return
  }

  // Some socket other than except holds port, and every one that does
  // allows sharing (@share_lock held: no sharer of the port binds,
  // connects or closes meanwhile; the lists are walked under RCU).
  // O(buckets + sockets).
  func.func private @port_shareable(%port: i64, %except: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %false = arith.constant false
    llvm.call @rcu_read_lock() : () -> ()
    %r:2 = scf.for %b = %c0 to %c256 step %c1 iter_args(%any = %false, %all = %true) -> (i1, i1) : i64 {
      %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
      %h = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %w:3 = scf.while (%cur = %h, %a1 = %any, %a2 = %all) : (i64, i1, i1) -> (i64, i1, i1) {
        %more = arith.cmpi ne, %cur, %c0 : i64
        scf.condition(%more) %cur, %a1, %a2 : i64, i1, i1
      } do {
      ^bb0(%cur: i64, %a1: i1, %a2: i1):
        %s = llvm.inttoptr %cur : i64 to !llvm.ptr
        %lp = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
        %same = arith.cmpi eq, %lp, %port : i64
        %other = llvm.icmp "ne" %s, %except : !llvm.ptr
        %hit = arith.andi %same, %other : i1
        %ru = layout.load %s, @udp_sock::@reuse : !llvm.ptr -> i64
        %isru = arith.cmpi ne, %ru, %c0 : i64
        %n1 = arith.ori %a1, %hit : i1
        %bad = arith.xori %isru, %true : i1
        %hb = arith.andi %hit, %bad : i1
        %ok = arith.xori %hb, %true : i1
        %n2 = arith.andi %a2, %ok : i1
        %nx = layout.load %s, @udp_sock::@link atomic acquire : !llvm.ptr -> i64
        scf.yield %nx, %n1, %n2 : i64, i1, i1
      }
      scf.yield %w#1, %w#2 : i1, i1
    }
    llvm.call @rcu_read_unlock() : () -> ()
    %res = arith.andi %r#0, %r#1 : i1
    return %res : i1
  }

  //===-- socket API ----------------------------------------------------===//

  func.func @udp_open() -> !llvm.ptr {
    %size = layout.size @udp_sock
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %s, %null : !llvm.ptr
    scf.if %ok {
      %w = layout.addr %s, @udp_sock::@wait : !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      layout.store %m1, %s, @udp_sock::@bucket : i64, !llvm.ptr
    }
    return %s : !llvm.ptr
  }

  // Links s under its bucket's lock.
  func.func private @link_one(%s: !llvm.ptr) {
    %b = func.call @sock_bucket(%s) : (!llvm.ptr) -> i64
    %fl = func.call @lock2(%b, %b) : (i64, i64) -> i64
    func.call @link(%s) : (!llvm.ptr) -> ()
    func.call @unlock2(%b, %b, %fl) : (i64, i64, i64) -> ()
    return
  }

  // Binds s: the port is claimed on the atomic port map; only a sharing
  // (udp_set_reuse) bind to an explicit port serialises on @share_lock.
  func.func private @bind_port(%s: !llvm.ptr, %a: !llvm.ptr, %port: i64) -> i64 {
    %c0s = arith.constant 0 : i64
    %ru0 = layout.load %s, @udp_sock::@reuse : !llvm.ptr -> i64
    %isru0 = arith.cmpi ne, %ru0, %c0s : i64
    %expl = arith.cmpi ne, %port, %c0s : i64
    %shr = arith.andi %isru0, %expl : i1
    %sl = llvm.mlir.addressof @share_lock : !llvm.ptr
    %sfl = scf.if %shr -> (i64) {
      %f = llvm.call @spin_lock_irqsave(%sl) : (!llvm.ptr) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0s : i64
    }
    %r = func.call @bind_claim(%s, %a, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    scf.if %shr {
      llvm.call @spin_unlock_irqrestore(%sl, %sfl) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }

  // The claim and link of bind_port.
  func.func private @bind_claim(%s: !llvm.ptr, %a: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c65535 = arith.constant 65535 : i64
    %c16384 = arith.constant 16384 : i64
    %c49152 = arith.constant 49152 : i64
    %tries = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %eaddr = arith.constant -98 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bound = layout.load %s, @udp_sock::@bound : !llvm.ptr -> i64
    %already = arith.cmpi ne, %bound, %c0 : i64
    %big = arith.cmpi ugt, %port, %c65535 : i64
    %bad = arith.ori %already, %big : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %eph = arith.cmpi eq, %port, %c0 : i64
      %p = scf.if %eph -> (i64) {
        %pick = scf.for %i = %c0 to %tries step %c1 iter_args(%f = %m1) -> (i64) : i64 {
          %none = arith.cmpi slt, %f, %c0 : i64
          %n = scf.if %none -> (i64) {
            %rv = llvm.call @rng_u64() : () -> i64
            %o = arith.remui %rv, %c16384 : i64
            %cand = arith.addi %c49152, %o : i64
            %ok = func.call @port_take(%cand) : (i64) -> i1
            %x = arith.select %ok, %cand, %m1 : i64
            scf.yield %x : i64
          } else {
            scf.yield %f : i64
          }
          scf.yield %n : i64
        }
        scf.yield %pick : i64
      } else {
        %ok0 = func.call @port_take(%port) : (i64) -> i1
        %ru = layout.load %s, @udp_sock::@reuse : !llvm.ptr -> i64
        %isru = arith.cmpi ne, %ru, %c0 : i64
        %true = arith.constant true
        %taken = arith.xori %ok0, %true : i1
        %try = arith.andi %taken, %isru : i1
        %share = scf.if %try -> (i1) {
          %x = func.call @port_shareable(%port, %null) : (i64, !llvm.ptr) -> i1
          scf.yield %x : i1
        } else {
          %false = arith.constant false
          scf.yield %false : i1
        }
        %ok = arith.ori %ok0, %share : i1
        %x = arith.select %ok, %port, %m1 : i64
        scf.yield %x : i64
      }
      %got = arith.cmpi sge, %p, %c0 : i64
      %rr = scf.if %got -> (i64) {
        layout.store %p, %s, @udp_sock::@lport : i64, !llvm.ptr
        %la = layout.addr %s, @udp_sock::@laddr : !llvm.ptr
        %hasa = llvm.icmp "ne" %a, %null : !llvm.ptr
        scf.if %hasa {
          llvm.call @ipa_copy(%la, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        layout.store %c1, %s, @udp_sock::@bound : i64, !llvm.ptr
        func.call @link_one(%s) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %eaddr : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @udp_bind(%s: !llvm.ptr, %a: !llvm.ptr, %port: i64) -> i64 {
    %r = func.call @bind_port(%s, %a, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @udp_connect(%s: !llvm.ptr, %a: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c65535 = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %zp = arith.cmpi eq, %port, %c0 : i64
    %big = arith.cmpi ugt, %port, %c65535 : i64
    %bad = arith.ori %zp, %big : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %bound = layout.load %s, @udp_sock::@bound : !llvm.ptr -> i64
      %unb = arith.cmpi eq, %bound, %c0 : i64
      %b = scf.if %unb -> (i64) {
        %x = func.call @bind_port(%s, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %ok = arith.cmpi eq, %b, %c0 : i64
      scf.if %ok {
        // Moved from its bucket to the 4-tuple's with both buckets
        // locked; a sharing socket also holds @share_lock, so a sharer's
        // port_shareable scan never misses it mid-move.
        %ru = layout.load %s, @udp_sock::@reuse : !llvm.ptr -> i64
        %isru = arith.cmpi ne, %ru, %c0 : i64
        %sl = llvm.mlir.addressof @share_lock : !llvm.ptr
        %sfl = scf.if %isru -> (i64) {
          %f = llvm.call @spin_lock_irqsave(%sl) : (!llvm.ptr) -> i64
          scf.yield %f : i64
        } else {
          scf.yield %c0 : i64
        }
        %lp = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
        %bo = layout.load %s, @udp_sock::@bucket : !llvm.ptr -> i64
        %bn = func.call @hash(%lp, %a, %port) : (i64, !llvm.ptr, i64) -> i64
        %fl = func.call @lock2(%bo, %bn) : (i64, i64) -> i64
        func.call @unlink(%s) : (!llvm.ptr) -> ()
        %ra = layout.addr %s, @udp_sock::@raddr : !llvm.ptr
        llvm.call @ipa_copy(%ra, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %port, %s, @udp_sock::@rport : i64, !llvm.ptr
        layout.store %c1, %s, @udp_sock::@connected : i64, !llvm.ptr
        func.call @link(%s) : (!llvm.ptr) -> ()
        func.call @unlock2(%bo, %bn, %fl) : (i64, i64, i64) -> ()
        scf.if %isru {
          llvm.call @spin_unlock_irqrestore(%sl, %sfl) : (!llvm.ptr, i64) -> ()
        }
      }
      scf.yield %b : i64
    }
    return %r : i64
  }

  func.func @udp_local_port(%s: !llvm.ptr) -> i64 {
    %p = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
    return %p : i64
  }

func.func @udp_set_callback(%s: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %s, @udp_sock::@pcb atomic release : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %s, @udp_sock::@cb_ctx atomic release : !llvm.ptr, !llvm.ptr
    layout.store %fn, %s, @udp_sock::@cb atomic release : !llvm.ptr, !llvm.ptr
    return
  }
  func.func @udp_set_pkt_callback(%s: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %s, @udp_sock::@cb atomic release : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %s, @udp_sock::@cb_ctx atomic release : !llvm.ptr, !llvm.ptr
    layout.store %fn, %s, @udp_sock::@pcb atomic release : !llvm.ptr, !llvm.ptr
    return
  }
  func.func @udp_set_reuse(%s: !llvm.ptr, %on: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %set = arith.cmpi ne, %on, %c0 : i64
    %v = arith.select %set, %c1, %c0 : i64
    layout.store %v, %s, @udp_sock::@reuse : i64, !llvm.ptr
    return
  }

  func.func @udp_set_dontfrag(%s: !llvm.ptr, %on: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %o = layout.load %s, @udp_sock::@txopt : !llvm.ptr -> i64
    %m = arith.constant -5 : i64
    %o2 = arith.andi %o, %m : i64
    %set = arith.cmpi ne, %on, %c0 : i64
    %b = arith.select %set, %c4, %c0 : i64
    %o3 = arith.ori %o2, %b : i64
    layout.store %o3, %s, @udp_sock::@txopt : i64, !llvm.ptr
    return
  }

  func.func @udp_set_class(%s: !llvm.ptr, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %nc = layout.constant @TXS_CLASSES
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %cls, %nc : i64
    scf.if %ok {
      %o = layout.load %s, @udp_sock::@txopt : !llvm.ptr -> i64
      %m = arith.constant -458753 : i64
      %o2 = arith.andi %o, %m : i64
      %b = arith.shli %cls, %c16 : i64
      %o3 = arith.ori %o2, %b : i64
      layout.store %o3, %s, @udp_sock::@txopt : i64, !llvm.ptr
    }
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  func.func @udp_set_notify(%s: !llvm.ptr, %w: !llvm.ptr) {
    layout.store %w, %s, @udp_sock::@notify atomic release : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @udp_set_err_callback(%s: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    layout.store %ctx, %s, @udp_sock::@ecb_ctx atomic release : !llvm.ptr, !llvm.ptr
    layout.store %fn, %s, @udp_sock::@ecb atomic release : !llvm.ptr, !llvm.ptr
    return
  }

  // Takes the pending ICMP error of s (0 none).
  func.func private @take_err(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %p = layout.addr %s, @udp_sock::@err : !llvm.ptr
    %e = llvm.atomicrmw xchg %p, %c0 acq_rel : !llvm.ptr, i64
    return %e : i64
  }

  // ECN field of the IP header of a received datagram (RFC 3168 §5;
  // IPv6 traffic class, RFC 8200 §7).
  func.func private @dgram_ecn(%pkt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %v6b = arith.andi %fl, %c8 : i64
    %v6 = arith.cmpi ne, %v6b, %c0 : i64
    %h = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h1 = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b = llvm.load %h1 : !llvm.ptr -> i8
    %bv = arith.extui %b : i8 to i64
    // IPv4: TOS byte bits 0-1; IPv6: traffic class bits 0-1 sit in bits
    // 4-5 of the second byte.
    %sh = arith.select %v6, %c4, %c0 : i64
    %x = arith.shrui %bv, %sh : i64
    %r = arith.andi %x, %c3 : i64
    return %r : i64
  }

  func.func @udp_close(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @mc_leave_all(%s) : (!llvm.ptr) -> ()
    %bound = layout.load %s, @udp_sock::@bound : !llvm.ptr -> i64
    %isb = arith.cmpi ne, %bound, %c0 : i64
    scf.if %isb {
      %ru = layout.load %s, @udp_sock::@reuse : !llvm.ptr -> i64
      %isru = arith.cmpi ne, %ru, %c0 : i64
      %sl = llvm.mlir.addressof @share_lock : !llvm.ptr
      %sfl = scf.if %isru -> (i64) {
        %f = llvm.call @spin_lock_irqsave(%sl) : (!llvm.ptr) -> i64
        scf.yield %f : i64
      } else {
        scf.yield %c0 : i64
      }
      %bo = layout.load %s, @udp_sock::@bucket : !llvm.ptr -> i64
      %fl = func.call @lock2(%bo, %bo) : (i64, i64) -> i64
      func.call @unlink(%s) : (!llvm.ptr) -> ()
      func.call @unlock2(%bo, %bo, %fl) : (i64, i64, i64) -> ()
      %p = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
      // A shared port stays taken while another socket holds it.
      %held = scf.if %isru -> (i1) {
        %x = func.call @port_shareable(%p, %s) : (i64, !llvm.ptr) -> i1
        scf.yield %x : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %true = arith.constant true
      %free = arith.xori %held, %true : i1
      scf.if %free {
        func.call @port_release(%p) : (i64) -> ()
      }
      scf.if %isru {
        llvm.call @spin_unlock_irqrestore(%sl, %sfl) : (!llvm.ptr, i64) -> ()
      }
    }
    %fl2 = llvm.call @spin_lock_irqsave(%s) : (!llvm.ptr) -> i64
    layout.store %c1, %s, @udp_sock::@closed : i64, !llvm.ptr
    %head = layout.load %s, @udp_sock::@qhead : !llvm.ptr -> i64
    layout.store %c0, %s, @udp_sock::@qhead : i64, !llvm.ptr
    layout.store %c0, %s, @udp_sock::@qtail : i64, !llvm.ptr
    layout.store %c0, %s, @udp_sock::@queued : i64, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%s, %fl2) : (!llvm.ptr, i64) -> ()
    %e = scf.while (%p = %head) : (i64) -> i64 {
      %more = arith.cmpi ne, %p, %c0 : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%p: i64):
      %pk = llvm.inttoptr %p : i64 to !llvm.ptr
      %fv1 = layout.load %pk, @pkt::@next : !llvm.ptr -> !llvm.ptr
      %n = llvm.ptrtoint %fv1 : !llvm.ptr to i64
      llvm.call @pkt_free(%pk) : (!llvm.ptr) -> ()
      scf.yield %n : i64
    }
    %f = llvm.mlir.addressof @free : !llvm.ptr
    llvm.call @call_rcu(%f, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @udp_sendto(%s: !llvm.ptr, %a: !llvm.ptr, %port: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @udp_sendto_ecn(%s, %a, %port, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @udp_sendto_ecn(%s: !llvm.ptr, %a: !llvm.ptr, %port: i64, %buf: !llvm.ptr, %len: i64, %ecn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %max = arith.constant 65507 : i64
    %enotconn = arith.constant -107 : i64
    %emsg = arith.constant -90 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hasa = llvm.icmp "ne" %a, %null : !llvm.ptr
    %conn = layout.load %s, @udp_sock::@connected : !llvm.ptr -> i64
    %isc = arith.cmpi ne, %conn, %c0 : i64
    %true = arith.constant true
    %noa = arith.xori %hasa, %true : i1
    %notc = arith.xori %isc, %true : i1
    %nopeer = arith.andi %noa, %notc : i1
    %big = arith.cmpi ugt, %len, %max : i64
    %perr = scf.if %isc -> (i64) {
      %e = func.call @take_err(%s) : (!llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %haserr = arith.cmpi ne, %perr, %c0 : i64
    %r = scf.if %nopeer -> (i64) {
      scf.yield %enotconn : i64
    } else {
      %rr0 = scf.if %haserr -> (i64) {
        scf.yield %perr : i64
      } else {
      %rr = scf.if %big -> (i64) {
        scf.yield %emsg : i64
      } else {
        %bound = layout.load %s, @udp_sock::@bound : !llvm.ptr -> i64
        %unb = arith.cmpi eq, %bound, %c0 : i64
        %b = scf.if %unb -> (i64) {
          %x = func.call @udp_bind(%s, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %bok = arith.cmpi eq, %b, %c0 : i64
        %res = scf.if %bok -> (i64) {
          %ra = layout.addr %s, @udp_sock::@raddr : !llvm.ptr
          %dst = arith.select %hasa, %a, %ra : !llvm.ptr
          %rp = layout.load %s, @udp_sock::@rport : !llvm.ptr -> i64
          %dport = arith.select %hasa, %port, %rp : i64
          %n = arith.addi %len, %c8 : i64
          %q = llvm.call @pkt_alloc_cap(%n) : (i64) -> !llvm.ptr
          %none = llvm.icmp "eq" %q, %null : !llvm.ptr
          %x = scf.if %none -> (i64) {
            scf.yield %enomem : i64
          } else {
            %h = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
            %topt = layout.load %s, @udp_sock::@txopt : !llvm.ptr -> i64
            %c7o = arith.constant 7 : i64
            %c16o = arith.constant 16 : i64
            // bits 8-9 the ECN codepoint of this datagram, bit 10 DF.
            %c4o = arith.constant 4 : i64
            %c3o = arith.constant 3 : i64
            %tdf = arith.andi %topt, %c4o : i64
            %tecn = arith.andi %ecn, %c3o : i64
            %tlo = arith.ori %tdf, %tecn : i64
            %tfl = arith.shli %tlo, %c8 : i64
            %pfl = layout.load %q, @pkt::@flags : !llvm.ptr -> i64
            %pfl2 = arith.ori %pfl, %tfl : i64
            layout.store %pfl2, %q, @pkt::@flags : i64, !llvm.ptr
            %tcs = arith.shrui %topt, %c16o : i64
            %tcl = arith.andi %tcs, %c7o : i64
            %txudp = layout.constant @TXC_UDP
            %tcz = arith.cmpi eq, %tcl, %c0 : i64
            %tcls = arith.select %tcz, %txudp, %tcl : i64
            layout.store %tcls, %q, @pkt::@class : i64, !llvm.ptr
            %lp = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
            llvm.call @be16_st(%h, %lp) : (!llvm.ptr, i64) -> ()
            %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
            llvm.call @be16_st(%h2, %dport) : (!llvm.ptr, i64) -> ()
            %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
            llvm.call @be16_st(%h4, %n) : (!llvm.ptr, i64) -> ()
            %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
            llvm.call @be16_st(%h6, %c0) : (!llvm.ptr, i64) -> ()
            %h8 = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
            %u = llvm.call @memcpy(%h8, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %la = layout.addr %s, @udp_sock::@laddr : !llvm.ptr
            %o = llvm.call @ip_output(%q, %la, %dst, %c17, %c6) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %sent = arith.cmpi eq, %o, %c0 : i64
            scf.if %sent {
              func.call @count(%c4) : (i64) -> ()
            }
            %v = arith.select %sent, %len, %o : i64
            scf.yield %v : i64
          }
          scf.yield %x : i64
        } else {
          scf.yield %b : i64
        }
        scf.yield %res : i64
      }
      scf.yield %rr : i64
      }
      scf.yield %rr0 : i64
    }
    return %r : i64
  }

  // Source address and port of a queued/received datagram.
  func.func private @dgram_from(%pkt: !llvm.ptr, %from: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %v6b = arith.andi %fl, %c8 : i64
    %v6 = arith.cmpi ne, %v6b, %c0 : i64
    %h = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.if %v6 {
      %s = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @ipa_copy(%from, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %s = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %v = llvm.call @be32_ld(%s) : (!llvm.ptr) -> i64
      llvm.call @ipa_set4(%from, %v) : (!llvm.ptr, i64) -> ()
    }
    %u = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sp = llvm.call @be16_ld(%u) : (!llvm.ptr) -> i64
    return %sp : i64
  }

  func.func @udp_recvfrom(%s: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %from: !llvm.ptr, %portp: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %eagain = arith.constant -11 : i64
    %etime = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = layout.addr %s, @udp_sock::@wait : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %deadline = arith.addi %t0, %timeout : i64
    %forever = arith.cmpi slt, %timeout, %c0 : i64
    %poll = arith.cmpi eq, %timeout, %c0 : i64
    // Loop state: the result, or WAIT (-4096, below every errno) while
    // the receiver keeps waiting.
    %wait = arith.constant -4096 : i64
    %res = scf.while (%st = %wait) : (i64) -> i64 {
      %again = arith.cmpi eq, %st, %wait : i64
      scf.condition(%again) %st : i64
    } do {
    ^bb0(%st: i64):
      %perr = func.call @take_err(%s) : (!llvm.ptr) -> i64
      %haserr = arith.cmpi ne, %perr, %c0 : i64
      %next0 = scf.if %haserr -> (i64) {
        scf.yield %perr : i64
      } else {
      %fl = llvm.call @spin_lock_irqsave(%s) : (!llvm.ptr) -> i64
      %head = layout.load %s, @udp_sock::@qhead : !llvm.ptr -> i64
      %has = arith.cmpi ne, %head, %c0 : i64
      scf.if %has {
        %pk = llvm.inttoptr %head : i64 to !llvm.ptr
        %fv2 = layout.load %pk, @pkt::@next : !llvm.ptr -> !llvm.ptr
        %n = llvm.ptrtoint %fv2 : !llvm.ptr to i64
        layout.store %n, %s, @udp_sock::@qhead : i64, !llvm.ptr
        %empty = arith.cmpi eq, %n, %c0 : i64
        scf.if %empty {
          layout.store %c0, %s, @udp_sock::@qtail : i64, !llvm.ptr
        }
        %q = layout.load %s, @udp_sock::@queued : !llvm.ptr -> i64
        %q1 = arith.subi %q, %c1 : i64
        layout.store %q1, %s, @udp_sock::@queued : i64, !llvm.ptr
      } else {
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      }
      llvm.call @spin_unlock_irqrestore(%s, %fl) : (!llvm.ptr, i64) -> ()
      %next = scf.if %has -> (i64) {
        %pk = llvm.inttoptr %head : i64 to !llvm.ptr
        %f = llvm.call @pkt_frame(%pk) : (!llvm.ptr) -> !llvm.ptr
        %l4 = layout.load %pk, @pkt::@l4_off : !llvm.ptr -> i64
        %u = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u4 = llvm.getelementptr %u[4] : (!llvm.ptr) -> !llvm.ptr, i8
        %ulen = llvm.call @be16_ld(%u4) : (!llvm.ptr) -> i64
        %dlen = arith.subi %ulen, %c8 : i64
        %n = arith.minui %dlen, %cap : i64
        %d = llvm.getelementptr %u[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %x = llvm.call @memcpy(%buf, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %tmp = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        %sp = func.call @dgram_from(%pk, %tmp) : (!llvm.ptr, !llvm.ptr) -> i64
        %hf = llvm.icmp "ne" %from, %null : !llvm.ptr
        scf.if %hf {
          llvm.call @ipa_copy(%from, %tmp) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %hp = llvm.icmp "ne" %portp, %null : !llvm.ptr
        scf.if %hp {
          llvm.store %sp, %portp : i64, !llvm.ptr
        }
        llvm.call @pkt_free(%pk) : (!llvm.ptr) -> ()
        scf.yield %n : i64
      } else {
        // An error that arrived after the check above but before
        // wait_reset would lose its wake: look again.
        %lateerr = func.call @take_err(%s) : (!llvm.ptr) -> i64
        %haslate = arith.cmpi ne, %lateerr, %c0 : i64
        %polled = arith.ori %haslate, %poll : i1
        %pres = arith.select %haslate, %lateerr, %eagain : i64
        %r2 = scf.if %polled -> (i64) {
          scf.yield %pres : i64
        } else {
          %r3 = scf.if %forever -> (i64) {
            %v = work.wait %w
            scf.yield %wait : i64
          } else {
            %now = llvm.call @monotonic_ns() : () -> i64
            %late = arith.cmpi sge, %now, %deadline : i64
            %r4 = scf.if %late -> (i64) {
              scf.yield %etime : i64
            } else {
              %wk = llvm.call @net_timed_wait(%w, %deadline) : (!llvm.ptr, i64) -> i1
              scf.yield %wait : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %next : i64
      }
      scf.yield %next0 : i64
    }
    return %res : i64
  }

  //===-- input ---------------------------------------------------------===//

  // Socket for (dport, src, sport) and our destination address, or null
  // (RCU read lock held).
  func.func private @lookup(%dport: i64, %src: !llvm.ptr, %sport: i64, %dst: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %z = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %z : i64, !llvm.ptr
    %z8 = llvm.getelementptr %z[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %z8 : i64, !llvm.ptr
    %b1 = func.call @hash(%dport, %src, %sport) : (i64, !llvm.ptr, i64) -> i64
    %b2 = func.call @hash(%dport, %z, %c0) : (i64, !llvm.ptr, i64) -> i64
    // pass 0: connected sockets in b1; pass 1: bound-only sockets in b2.
    %two = arith.constant 2 : i64
    %found = scf.for %pass = %c0 to %two step %c1 iter_args(%hit = %null) -> (!llvm.ptr) : i64 {
      %go = llvm.icmp "eq" %hit, %null : !llvm.ptr
      %r = scf.if %go -> (!llvm.ptr) {
        %first = arith.cmpi eq, %pass, %c0 : i64
        %b = arith.select %first, %b1, %b2 : i64
        %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
        %h = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %m = scf.while (%cur = %h) : (i64) -> i64 {
          %more = arith.cmpi ne, %cur, %c0 : i64
          %stop = scf.if %more -> (i1) {
            %s = llvm.inttoptr %cur : i64 to !llvm.ptr
            %lp = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
            %conn = layout.load %s, @udp_sock::@connected : !llvm.ptr -> i64
            %dead = layout.load %s, @udp_sock::@closed : !llvm.ptr -> i64
            %isc = arith.cmpi ne, %conn, %c0 : i64
            %pm = arith.cmpi eq, %lp, %dport : i64
            %alive = arith.cmpi eq, %dead, %c0 : i64
            %la = layout.addr %s, @udp_sock::@laddr : !llvm.ptr
            %anyl = llvm.call @ipa_is_unspec(%la) : (!llvm.ptr) -> i1
            %lmatch = llvm.call @ipa_eq(%la, %dst) : (!llvm.ptr, !llvm.ptr) -> i1
            %lok = arith.ori %anyl, %lmatch : i1
            %ra = layout.addr %s, @udp_sock::@raddr : !llvm.ptr
            %rp = layout.load %s, @udp_sock::@rport : !llvm.ptr -> i64
            %rm = llvm.call @ipa_eq(%ra, %src) : (!llvm.ptr, !llvm.ptr) -> i1
            %rpm = arith.cmpi eq, %rp, %sport : i64
            %peer = arith.andi %rm, %rpm : i1
            %true = arith.constant true
            %notc = arith.xori %isc, %true : i1
            // pass 0 wants connected+peer, pass 1 unconnected.
            %want0 = arith.andi %isc, %peer : i1
            %kind = arith.select %first, %want0, %notc : i1
            %a1 = arith.andi %pm, %alive : i1
            %a2 = arith.andi %lok, %kind : i1
            %ok = arith.andi %a1, %a2 : i1
            scf.yield %ok : i1
          } else {
            %true = arith.constant true
            scf.yield %true : i1
          }
          %true2 = arith.constant true
          %cont = arith.xori %stop, %true2 : i1
          scf.condition(%cont) %cur : i64
        } do {
        ^bb0(%cur: i64):
          %s = llvm.inttoptr %cur : i64 to !llvm.ptr
          %n = layout.load %s, @udp_sock::@link atomic acquire : !llvm.ptr -> i64
          scf.yield %n : i64
        }
        %mp = llvm.inttoptr %m : i64 to !llvm.ptr
        scf.yield %mp : !llvm.ptr
      } else {
        scf.yield %hit : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    return %found : !llvm.ptr
  }

  func.func @udp_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    func.call @count(%c0) : (i64) -> ()
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %avail = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
    %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %v6b = arith.andi %fl, %c8 : i64
    %v6 = arith.cmpi ne, %v6b, %c0 : i64
    %u = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %big = arith.cmpi uge, %avail, %c8 : i64
    %ok = scf.if %big -> (i1) {
      %u4 = llvm.getelementptr %u[4] : (!llvm.ptr) -> !llvm.ptr, i8
      %ulen = llvm.call @be16_ld(%u4) : (!llvm.ptr) -> i64
      %lmin = arith.cmpi uge, %ulen, %c8 : i64
      %lmax = arith.cmpi ule, %ulen, %avail : i64
      %lok = arith.andi %lmin, %lmax : i1
      %r = scf.if %lok -> (i1) {
        layout.store %ulen, %pkt, @pkt::@l4_len : i64, !llvm.ptr
        %u6 = llvm.getelementptr %u[6] : (!llvm.ptr) -> !llvm.ptr, i8
        %ck = llvm.call @be16_ld(%u6) : (!llvm.ptr) -> i64
        %none = arith.cmpi eq, %ck, %c0 : i64
        %true = arith.constant true
        %v4 = arith.xori %v6, %true : i1
        %skip = arith.andi %none, %v4 : i1
        %bad6 = arith.andi %none, %v6 : i1
        %res = scf.if %skip -> (i1) {
          scf.yield %true : i1
        } else {
          %good = llvm.call @l4_csum_ok(%pkt) : (!llvm.ptr) -> i1
          %nb = arith.xori %bad6, %true : i1
          %g = arith.andi %good, %nb : i1
          scf.yield %g : i1
        }
        scf.yield %res : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      scf.yield %r : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    scf.if %ok {
      %src = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      %dst = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      %h = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %v6 {
        %d = llvm.getelementptr %h[24] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @ipa_copy(%dst, %d) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %d = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %dv = llvm.call @be32_ld(%d) : (!llvm.ptr) -> i64
        llvm.call @ipa_set4(%dst, %dv) : (!llvm.ptr, i64) -> ()
      }
      %sport = func.call @dgram_from(%pkt, %src) : (!llvm.ptr, !llvm.ptr) -> i64
      %u2 = llvm.getelementptr %u[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %dport = llvm.call @be16_ld(%u2) : (!llvm.ptr) -> i64
      %grpb = arith.constant 64 : i64
      %gb = arith.andi %fl, %grpb : i64
      %togrp = arith.cmpi ne, %gb, %c0 : i64
      llvm.call @rcu_read_lock() : () -> ()
      // 0 freed here, 1 queued
      %kept = scf.if %togrp -> (i64) {
        %n = func.call @group_deliver(%pkt, %dport, %src, %sport, %dst) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %none = arith.cmpi eq, %n, %c0 : i64
        scf.if %none {
          func.call @count(%c2) : (i64) -> ()
        }
        scf.yield %c0 : i64
      } else {
        %s = func.call @lookup(%dport, %src, %sport, %dst) : (i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
        %null = llvm.mlir.zero : !llvm.ptr
        %found = llvm.icmp "ne" %s, %null : !llvm.ptr
        %k = scf.if %found -> (i64) {
          %true = arith.constant true
          %x = func.call @deliver(%s, %pkt, %src, %sport, %true) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> i64
          scf.yield %x : i64
        } else {
          func.call @count(%c2) : (i64) -> ()
          // Not for a datagram that came as a link-layer broadcast.
          %grp = arith.constant 70 : i64
          %g = arith.andi %fl, %grp : i64
          %uni = arith.cmpi eq, %g, %c0 : i64
          scf.if %uni {
            llvm.call @icmp_send_unreach(%pkt, %c0) : (!llvm.ptr, i64) -> ()
          }
          scf.yield %c0 : i64
        }
        scf.yield %k : i64
      }
      llvm.call @rcu_read_unlock() : () -> ()
      %free = arith.cmpi eq, %kept, %c0 : i64
      scf.if %free {
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      }
    } else {
      func.call @count(%c1) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    }
    return
  }

  // Hands datagram pkt (from src:sport) to socket s: its callback, or its
  // queue (the pkt itself when own, else a copy).  1 when pkt was queued
  // (no longer the caller's).  RCU read lock held.
  func.func private @deliver(%s: !llvm.ptr, %pkt: !llvm.ptr, %src: !llvm.ptr, %sport: i64, %own: i1) -> i64 {
    %true1 = arith.constant true
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pfn = layout.load %s, @udp_sock::@pcb atomic acquire : !llvm.ptr -> !llvm.ptr
    %haspcb = llvm.icmp "ne" %pfn, %null : !llvm.ptr
    %fn = layout.load %s, @udp_sock::@cb atomic acquire : !llvm.ptr -> !llvm.ptr
    %hascb = llvm.icmp "ne" %fn, %null : !llvm.ptr
    %k = scf.if %haspcb -> (i64) {
      // Ownership transfer: the callback keeps pkt (own) or a copy.
      %pp = scf.if %own -> (!llvm.ptr) {
        scf.yield %pkt : !llvm.ptr
      } else {
        %q = func.call @dgram_copy(%pkt) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %q : !llvm.ptr
      }
      %got = llvm.icmp "ne" %pp, %null : !llvm.ptr
      %kk = scf.if %got -> (i64) {
        %f = llvm.call @pkt_frame(%pp) : (!llvm.ptr) -> !llvm.ptr
        %l4 = layout.load %pp, @pkt::@l4_off : !llvm.ptr -> i64
        %u = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ctx = layout.load %s, @udp_sock::@cb_ctx atomic acquire : !llvm.ptr -> !llvm.ptr
        %u4 = llvm.getelementptr %u[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ulen = llvm.call @be16_ld(%u4) : (!llvm.ptr) -> i64
        %dlen = arith.subi %ulen, %c8 : i64
        %data = llvm.getelementptr %u[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ecn = func.call @dgram_ecn(%pp) : (!llvm.ptr) -> i64
        %kept = llvm.call %pfn(%ctx, %s, %pp, %data, %dlen, %src, %sport, %ecn) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %mine = arith.cmpi eq, %kept, %c0 : i64
        %copy = arith.xori %own, %true1 : i1
        // A copy the callback did not keep is freed here; the original
        // stays the caller's unless kept.
        %fc = arith.andi %mine, %copy : i1
        scf.if %fc {
          llvm.call @pkt_free(%pp) : (!llvm.ptr) -> ()
        }
        %r = arith.select %own, %kept, %c0 : i64
        scf.yield %r : i64
      } else {
        func.call @count(%c3) : (i64) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %kk : i64
    } else {
    %k0 = scf.if %hascb -> (i64) {
      %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
      %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
      %u = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ctx = layout.load %s, @udp_sock::@cb_ctx atomic acquire : !llvm.ptr -> !llvm.ptr
      %u4 = llvm.getelementptr %u[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ulen = llvm.call @be16_ld(%u4) : (!llvm.ptr) -> i64
      %dlen = arith.subi %ulen, %c8 : i64
      %data = llvm.getelementptr %u[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call %fn(%ctx, %s, %data, %dlen, %src, %sport) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    } else {
      %x = scf.if %own -> (i64) {
        %y = func.call @enqueue(%s, %pkt) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        %q = func.call @dgram_copy(%pkt) : (!llvm.ptr) -> !llvm.ptr
        %got = llvm.icmp "ne" %q, %null : !llvm.ptr
        scf.if %got {
          %y = func.call @enqueue(%s, %q) : (!llvm.ptr, !llvm.ptr) -> i64
          %dropped = arith.cmpi eq, %y, %c0 : i64
          scf.if %dropped {
            llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
          }
        } else {
          func.call @count(%c3) : (i64) -> ()
        }
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    scf.yield %k0 : i64
    }
    return %k : i64
  }

  // A copy of received datagram pkt with its parsed view, or null.
  func.func private @dgram_copy(%pkt: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %q = llvm.call @pkt_alloc_cap(%len) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %ok {
      %d = llvm.call @pkt_put(%q, %len) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
      %u = llvm.call @memcpy(%d, %f, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %l2 = layout.load %pkt, @pkt::@l2_off : !llvm.ptr -> i64
      layout.store %l2, %q, @pkt::@l2_off : i64, !llvm.ptr
      %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
      layout.store %l3, %q, @pkt::@l3_off : i64, !llvm.ptr
      %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
      layout.store %l4, %q, @pkt::@l4_off : i64, !llvm.ptr
      %et = layout.load %pkt, @pkt::@ethertype : !llvm.ptr -> i64
      layout.store %et, %q, @pkt::@ethertype : i64, !llvm.ptr
      %pr = layout.load %pkt, @pkt::@proto : !llvm.ptr -> i64
      layout.store %pr, %q, @pkt::@proto : i64, !llvm.ptr
      %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
      layout.store %fl, %q, @pkt::@flags : i64, !llvm.ptr
      %ll = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
      layout.store %ll, %q, @pkt::@l4_len : i64, !llvm.ptr
    }
    return %q : !llvm.ptr
  }

  // Socket s accepts a datagram for group g from src: the implicitly
  // joined all-systems / all-nodes groups always, others when s joined g
  // from any source or from src.
  func.func private @member(%s: !llvm.ptr, %g: !llvm.ptr, %src: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %al = llvm.call @mc_always(%g) : (!llvm.ptr) -> i1
    %r = scf.if %al -> (i1) {
      scf.yield %al : i1
    } else {
      %fl = llvm.call @spin_lock_irqsave(%s) : (!llvm.ptr) -> i64
      %set = layout.load %s, @udp_sock::@mc : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %set, %null : !llvm.ptr
      %m = scf.if %has -> (i1) {
        %n = layout.load %set, @udp_mc::@n : !llvm.ptr -> i64
        %x = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %false) -> (i1) : i64 {
          %e = layout.addr %set, @udp_mc::@ent[%k] : !llvm.ptr
          %eg = layout.addr %e, @udp_mc_ent::@group : !llvm.ptr
          %es = layout.addr %e, @udp_mc_ent::@source : !llvm.ptr
          %ge = llvm.call @ipa_eq(%eg, %g) : (!llvm.ptr, !llvm.ptr) -> i1
          %any = llvm.call @ipa_is_unspec(%es) : (!llvm.ptr) -> i1
          %se = llvm.call @ipa_eq(%es, %src) : (!llvm.ptr, !llvm.ptr) -> i1
          %sok = arith.ori %any, %se : i1
          %hit = arith.andi %ge, %sok : i1
          %a = arith.ori %acc, %hit : i1
          scf.yield %a : i1
        }
        scf.yield %x : i1
      } else {
        scf.yield %false : i1
      }
      llvm.call @spin_unlock_irqrestore(%s, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %m : i1
    }
    return %r : i1
  }

  // A datagram to a broadcast or multicast address: every socket bound to
  // the port (and to the destination or any address; a connected one only
  // for its peer) gets it, for a multicast group only sockets that joined
  // it for this source (member).  Returns the number of sockets.  RCU
  // read lock held.
  func.func private @group_deliver(%pkt: !llvm.ptr, %dport: i64, %src: !llvm.ptr, %sport: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c28 = arith.constant 28 : i64
    %c14 = arith.constant 14 : i64
    %ff = arith.constant -1 : i8
    %true = arith.constant true
    %false = arith.constant false
    %v4 = llvm.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
    %d4 = llvm.call @ipa_get4(%dst) : (!llvm.ptr) -> i64
    %top = arith.shrui %d4, %c28 : i64
    %m4 = arith.cmpi eq, %top, %c14 : i64
    %b0 = llvm.load %dst : !llvm.ptr -> i8
    %m6 = arith.cmpi eq, %b0, %ff : i8
    %mcast = arith.select %v4, %m4, %m6 : i1
    %z = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %z : i64, !llvm.ptr
    %z8 = llvm.getelementptr %z[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %z8 : i64, !llvm.ptr
    %b1 = func.call @hash(%dport, %src, %sport) : (i64, !llvm.ptr, i64) -> i64
    %b2 = func.call @hash(%dport, %z, %c0) : (i64, !llvm.ptr, i64) -> i64
    // pass 0: connected sockets of this peer in b1; pass 1: unconnected
    // ones in b2.
    %total = scf.for %pass = %c0 to %c2 step %c1 iter_args(%n0 = %c0) -> (i64) : i64 {
      %first = arith.cmpi eq, %pass, %c0 : i64
      %b = arith.select %first, %b1, %b2 : i64
      %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
      %h = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %r:2 = scf.while (%cur = %h, %n = %n0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ne, %cur, %c0 : i64
        scf.condition(%more) %cur, %n : i64, i64
      } do {
      ^bb0(%cur: i64, %n: i64):
        %s = llvm.inttoptr %cur : i64 to !llvm.ptr
        %lp = layout.load %s, @udp_sock::@lport : !llvm.ptr -> i64
        %conn = layout.load %s, @udp_sock::@connected : !llvm.ptr -> i64
        %dead = layout.load %s, @udp_sock::@closed : !llvm.ptr -> i64
        %isc = arith.cmpi ne, %conn, %c0 : i64
        %pm = arith.cmpi eq, %lp, %dport : i64
        %alive = arith.cmpi eq, %dead, %c0 : i64
        %la = layout.addr %s, @udp_sock::@laddr : !llvm.ptr
        %anyl = llvm.call @ipa_is_unspec(%la) : (!llvm.ptr) -> i1
        %lmatch = llvm.call @ipa_eq(%la, %dst) : (!llvm.ptr, !llvm.ptr) -> i1
        %lok = arith.ori %anyl, %lmatch : i1
        %ra = layout.addr %s, @udp_sock::@raddr : !llvm.ptr
        %rp = layout.load %s, @udp_sock::@rport : !llvm.ptr -> i64
        %rm = llvm.call @ipa_eq(%ra, %src) : (!llvm.ptr, !llvm.ptr) -> i1
        %rpm = arith.cmpi eq, %rp, %sport : i64
        %peer = arith.andi %rm, %rpm : i1
        %notc = arith.xori %isc, %true : i1
        %want0 = arith.andi %isc, %peer : i1
        %kind = arith.select %first, %want0, %notc : i1
        %a1 = arith.andi %pm, %alive : i1
        %a2 = arith.andi %lok, %kind : i1
        %ok0 = arith.andi %a1, %a2 : i1
        %ok = scf.if %ok0 -> (i1) {
          %j = scf.if %mcast -> (i1) {
            %x = func.call @member(%s, %dst, %src) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
            scf.yield %x : i1
          } else {
            scf.yield %true : i1
          }
          scf.yield %j : i1
        } else {
          scf.yield %false : i1
        }
        scf.if %ok {
          %k = func.call @deliver(%s, %pkt, %src, %sport, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> i64
        }
        %inc = arith.extui %ok : i1 to i64
        %n1 = arith.addi %n, %inc : i64
        %nx = layout.load %s, @udp_sock::@link atomic acquire : !llvm.ptr -> i64
        scf.yield %nx, %n1 : i64, i64
      }
      scf.yield %r#1 : i64
    }
    return %total : i64
  }

  //===-- multicast membership ------------------------------------------===//

  // Index of membership (g, source s16 normalized) in set, -1 none; sets
  // *mixed when g is joined in the other mode (any-source vs sources).
  func.func private @mc_find(%set: !llvm.ptr, %g: !llvm.ptr, %s: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %n = layout.load %set, @udp_mc::@n : !llvm.ptr -> i64
    %sany = llvm.call @ipa_is_unspec(%s) : (!llvm.ptr) -> i1
    %r:2 = scf.for %k = %c0 to %n step %c1 iter_args(%f = %m1, %mx = %false) -> (i64, i1) : i64 {
      %e = layout.addr %set, @udp_mc::@ent[%k] : !llvm.ptr
      %eg = layout.addr %e, @udp_mc_ent::@group : !llvm.ptr
      %es = layout.addr %e, @udp_mc_ent::@source : !llvm.ptr
      %ge = llvm.call @ipa_eq(%eg, %g) : (!llvm.ptr, !llvm.ptr) -> i1
      %se = llvm.call @ipa_eq(%es, %s) : (!llvm.ptr, !llvm.ptr) -> i1
      %eany = llvm.call @ipa_is_unspec(%es) : (!llvm.ptr) -> i1
      %hit0 = arith.andi %ge, %se : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = arith.andi %hit0, %none : i1
      %f2 = arith.select %hit, %k, %f : i64
      %other = arith.cmpi ne, %eany, %sany : i1
      %mix0 = arith.andi %ge, %other : i1
      %mx2 = arith.ori %mx, %mix0 : i1
      scf.yield %f2, %mx2 : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  func.func @udp_join_group(%sk: !llvm.ptr, %g: !llvm.ptr, %src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %eaddrinuse = arith.constant -98 : i64
    %enobufs = arith.constant -105 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @UDP_MC_MAX
    %s16 = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %s16 : i64, !llvm.ptr
    %s8 = llvm.getelementptr %s16[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %s8 : i64, !llvm.ptr
    %hs = llvm.icmp "ne" %src, %null : !llvm.ptr
    scf.if %hs {
      llvm.call @ipa_copy(%s16, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    // The membership set exists before the lock is taken.
    %set0 = layout.load %sk, @udp_sock::@mc : !llvm.ptr -> !llvm.ptr
    %noset = llvm.icmp "eq" %set0, %null : !llvm.ptr
    %set = scf.if %noset -> (!llvm.ptr) {
      %sz = layout.size @udp_mc
      %x = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      layout.store %x, %sk, @udp_sock::@mc : !llvm.ptr, !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %set0 : !llvm.ptr
    }
    %nomem = llvm.icmp "eq" %set, %null : !llvm.ptr
    %r = scf.if %nomem -> (i64) {
      scf.yield %enomem : i64
    } else {
      // Reserve the entry, then join on the interface.
      %fl = llvm.call @spin_lock_irqsave(%sk) : (!llvm.ptr) -> i64
      %f:2 = func.call @mc_find(%set, %g, %s16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
      %n = layout.load %set, @udp_mc::@n : !llvm.ptr -> i64
      %dup = arith.cmpi sge, %f#0, %c0 : i64
      %full = arith.cmpi sge, %n, %max : i64
      %e0 = arith.select %full, %enobufs, %c0 : i64
      %e1 = arith.select %f#1, %einval, %e0 : i64
      %e = arith.select %dup, %eaddrinuse, %e1 : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      scf.if %ok {
        %ent = layout.addr %set, @udp_mc::@ent[%n] : !llvm.ptr
        %eg = layout.addr %ent, @udp_mc_ent::@group : !llvm.ptr
        %es = layout.addr %ent, @udp_mc_ent::@source : !llvm.ptr
        llvm.call @ipa_copy(%eg, %g) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.call @ipa_copy(%es, %s16) : (!llvm.ptr, !llvm.ptr) -> ()
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %set, @udp_mc::@n : i64, !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%sk, %fl) : (!llvm.ptr, i64) -> ()
      %res = scf.if %ok -> (i64) {
        %j = llvm.call @mc_join(%g, %s16) : (!llvm.ptr, !llvm.ptr) -> i64
        %bad = arith.cmpi ne, %j, %c0 : i64
        scf.if %bad {
          func.call @mc_drop(%sk, %g, %s16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
        }
        scf.yield %j : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }

  // Removes membership (g, s16) from sk's set; false when absent.
  func.func private @mc_drop(%sk: !llvm.ptr, %g: !llvm.ptr, %s16: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%sk) : (!llvm.ptr) -> i64
    %set = layout.load %sk, @udp_sock::@mc : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %set, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %f:2 = func.call @mc_find(%set, %g, %s16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
      %found = arith.cmpi sge, %f#0, %c0 : i64
      scf.if %found {
        // The last entry takes the freed place.
        %n = layout.load %set, @udp_mc::@n : !llvm.ptr -> i64
        %n1 = arith.subi %n, %c1 : i64
        %d = layout.addr %set, @udp_mc::@ent[%f#0] : !llvm.ptr
        %l = layout.addr %set, @udp_mc::@ent[%n1] : !llvm.ptr
        %sz = layout.size @udp_mc_ent
        %u = llvm.call @memcpy(%d, %l, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %n1, %set, @udp_mc::@n : i64, !llvm.ptr
      }
      scf.yield %found : i1
    } else {
      scf.yield %false : i1
    }
    llvm.call @spin_unlock_irqrestore(%sk, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i1
  }

  func.func @udp_leave_group(%sk: !llvm.ptr, %g: !llvm.ptr, %src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eaddrnotavail = arith.constant -99 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s16 = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %s16 : i64, !llvm.ptr
    %s8 = llvm.getelementptr %s16[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %s8 : i64, !llvm.ptr
    %hs = llvm.icmp "ne" %src, %null : !llvm.ptr
    scf.if %hs {
      llvm.call @ipa_copy(%s16, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %had = func.call @mc_drop(%sk, %g, %s16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %r = scf.if %had -> (i64) {
      %x = llvm.call @mc_leave(%g, %s16) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %eaddrnotavail : i64
    }
    return %r : i64
  }

  // Leaves every group of sk (udp_close).
  func.func private @mc_leave_all(%sk: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%sk) : (!llvm.ptr) -> i64
    %set = layout.load %sk, @udp_sock::@mc : !llvm.ptr -> !llvm.ptr
    layout.store %null, %sk, @udp_sock::@mc : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%sk, %fl) : (!llvm.ptr, i64) -> ()
    %has = llvm.icmp "ne" %set, %null : !llvm.ptr
    scf.if %has {
      %n = layout.load %set, @udp_mc::@n : !llvm.ptr -> i64
      scf.for %k = %c0 to %n step %c1 : i64 {
        %e = layout.addr %set, @udp_mc::@ent[%k] : !llvm.ptr
        %eg = layout.addr %e, @udp_mc_ent::@group : !llvm.ptr
        %es = layout.addr %e, @udp_mc_ent::@source : !llvm.ptr
        %x = llvm.call @mc_leave(%eg, %es) : (!llvm.ptr, !llvm.ptr) -> i64
      }
      llvm.call @free(%set) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- ICMP errors ---------------------------------------------------===//

  // An ICMP / ICMPv6 error quoting our datagram from la16 to ra16; uh
  // points at its UDP header (len >= 8).  err is -errno, kind 0 soft, 1
  // hard, 2 path MTU report with mtu.
  func.func @udp_icmp_error(%la: !llvm.ptr, %ra: !llvm.ptr, %uh: !llvm.ptr, %len: i64, %err: i64, %kind: i64, %mtu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lport = llvm.call @be16_ld(%uh) : (!llvm.ptr) -> i64
    %uh2 = llvm.getelementptr %uh[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rport = llvm.call @be16_ld(%uh2) : (!llvm.ptr) -> i64
    llvm.call @rcu_read_lock() : () -> ()
    %s = func.call @lookup(%lport, %ra, %rport, %la) : (i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %found = llvm.icmp "ne" %s, %null : !llvm.ptr
    %r = scf.if %found -> (i64) {
      // A path MTU report is the application's business only when it
      // forbade fragmentation.
      %ismtu = arith.cmpi eq, %kind, %c2 : i64
      %topt = layout.load %s, @udp_sock::@txopt : !llvm.ptr -> i64
      %dfb = arith.andi %topt, %c4 : i64
      %df = arith.cmpi ne, %dfb, %c0 : i64
      %true = arith.constant true
      %notmtu = arith.xori %ismtu, %true : i1
      %report = arith.ori %notmtu, %df : i1
      scf.if %report {
        %conn = layout.load %s, @udp_sock::@connected : !llvm.ptr -> i64
        %isc = arith.cmpi ne, %conn, %c0 : i64
        scf.if %isc {
          %ep = layout.addr %s, @udp_sock::@err : !llvm.ptr
          llvm.store %err, %ep atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %w = layout.addr %s, @udp_sock::@wait : !llvm.ptr
          work.wake %w, %c1
          %nw = layout.load %s, @udp_sock::@notify atomic acquire : !llvm.ptr -> !llvm.ptr
          %hasn = llvm.icmp "ne" %nw, %null : !llvm.ptr
          scf.if %hasn {
            work.wake %nw, %c1
          }
        }
        %fn = layout.load %s, @udp_sock::@ecb atomic acquire : !llvm.ptr -> !llvm.ptr
        %hascb = llvm.icmp "ne" %fn, %null : !llvm.ptr
        scf.if %hascb {
          %ctx = layout.load %s, @udp_sock::@ecb_ctx atomic acquire : !llvm.ptr -> !llvm.ptr
          %info = arith.select %ismtu, %mtu, %c0 : i64
          llvm.call %fn(%ctx, %s, %err, %ra, %rport, %info) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
        }
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %enoent : i64
    }
    llvm.call @rcu_read_unlock() : () -> ()
    return %r : i64
  }

  // Queues pkt on s: 1 queued, 0 dropped (caller frees).
  func.func private @enqueue(%s: !llvm.ptr, %pkt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %fl = llvm.call @spin_lock_irqsave(%s) : (!llvm.ptr) -> i64
    %n = layout.load %s, @udp_sock::@queued : !llvm.ptr -> i64
    %dead = layout.load %s, @udp_sock::@closed : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %c64 : i64
    %alive = arith.cmpi eq, %dead, %c0 : i64
    %take = arith.andi %room, %alive : i1
    scf.if %take {
      %fv3 = llvm.mlir.zero : !llvm.ptr
      layout.store %fv3, %pkt, @pkt::@next : !llvm.ptr, !llvm.ptr
      %pv = llvm.ptrtoint %pkt : !llvm.ptr to i64
      %tail = layout.load %s, @udp_sock::@qtail : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %tail, %c0 : i64
      scf.if %empty {
        layout.store %pv, %s, @udp_sock::@qhead : i64, !llvm.ptr
      } else {
        %tp = llvm.inttoptr %tail : i64 to !llvm.ptr
        %fv4 = llvm.inttoptr %pv : i64 to !llvm.ptr
        layout.store %fv4, %tp, @pkt::@next : !llvm.ptr, !llvm.ptr
      }
      layout.store %pv, %s, @udp_sock::@qtail : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %s, @udp_sock::@queued : i64, !llvm.ptr
      %w = layout.addr %s, @udp_sock::@wait : !llvm.ptr
      work.wake %w, %c1
      %nw = layout.load %s, @udp_sock::@notify atomic acquire : !llvm.ptr -> !llvm.ptr
      %nul = llvm.mlir.zero : !llvm.ptr
      %hasn = llvm.icmp "ne" %nw, %nul : !llvm.ptr
      scf.if %hasn {
        work.wake %nw, %c1
      }
    } else {
      %d = layout.load %s, @udp_sock::@drops : !llvm.ptr -> i64
      %d1 = arith.addi %d, %c1 : i64
      layout.store %d1, %s, @udp_sock::@drops : i64, !llvm.ptr
      func.call @count(%c3) : (i64) -> ()
    }
    llvm.call @spin_unlock_irqrestore(%s, %fl) : (!llvm.ptr, i64) -> ()
    %r = arith.extui %take : i1 to i64
    return %r : i64
  }
}
