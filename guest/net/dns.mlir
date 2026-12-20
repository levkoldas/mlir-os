// DNS stub resolver (RFC 1035 §4 message format, §4.1.4 compression;
// RFC 2308 negative caching; RFC 5452 forgery resilience; RFC 2181 §8 TTLs;
// RFC 6891 EDNS(0); RFC 7766 DNS over TCP; RFC 7858 / RFC 8310 DNS over
// TLS).
//
// Pure message helpers (no state, safe in any context):
//   dns_build_query(buf, cap, id, name, namelen, qtype) -> len | -EINVAL
//       (empty name, empty label, label > 63, name > 253 characters; one
//       trailing dot is accepted) | -EMSGSIZE (cap too small).  Standard
//       query with RD set (§4.1.1), one question of class IN and an
//       EDNS(0) OPT pseudo-record in the additional section (RFC 6891
//       §6.1.2: owner root, type 41, CLASS = requestor's UDP payload size
//       1232, the DNS Flag Day 2020 value that avoids IP fragmentation on
//       a 1280-byte IPv6 path; TTL 0 = extended RCODE 0, version 0, DO
//       clear; no options).  O(namelen).
//   dns_parse_response(msg, len, id, qtype, out, max, ttl_out) -> n
//       | -ENOENT | -EIO | -EMSGSIZE | -EINVAL (qtype not 1 A / 28 AAAA).
//       Checks ID, QR, opcode 0, one question of the given type and class
//       IN; TC set -> -EMSGSIZE (truncated: ask again over TCP, RFC 7766
//       §5) and nothing else is read; RCODE 3 (NXDOMAIN) -> -ENOENT, other
//       non-zero RCODEs -> -EIO.  Follows CNAME chains (at most 16 links)
//       inside the answer section, in any record order, then collects every
//       record of type qtype and class IN owned by the chain's last name.
//       Success: n >= 1 addresses (A as IPv4-mapped ::ffff:a.b.c.d), the
//       first min(n, max) in out (16 bytes each) in answer order, and the
//       minimum TTL of the chain and the collected records, capped at 86400
//       s, in *ttl_out.  -ENOENT (NXDOMAIN or NODATA): *ttl_out = negative
//       TTL = min(SOA TTL, SOA MINIMUM) from the authority section (RFC
//       2308 §5), 60 s without an SOA, capped at 10800 s.  TTLs with the
//       top bit set count as 0 (RFC 2181 §8).  Names are compared
//       case-insensitively (RFC 1035 §2.3.3); compression pointers must
//       point strictly backwards, chains of more than 16 pointers and names
//       longer than 255 bytes are malformed (-EIO), so every walk
//       terminates.  A response's OPT record is not interpreted.
//       O(answers^2) for a chain (one answer-section scan per link) plus
//       one scan to collect.
//
// Cache: lru_map of 256 entries keyed by fnv1a64(lower-cased name without
// the trailing dot) ^ qtype; the value holds the full name hash (rejects
// key collisions between the qtype bits), the kind (0 addresses, 1
// negative) and up to DNS_MAX_ADDRS = 8 addresses.  Positive entries live
// min(TTL, 1 day), negative ones min(negative TTL, 3 h); TTL 0 is not
// cached (RFC 1035 §3.2.1).
//   dns_cache_put(name, namelen, qtype, status, addrs, n, ttl_s, now_ns)
//       -> 0 | -EINVAL | -ENOMEM     status 0 (n = 1..8 addresses at
//       addrs) or -ENOENT
//   dns_cache_get(name, namelen, qtype, out, max, now_ns) -> n (the first
//       min(n, max) addresses copied to out when non-null) | -ENOENT
//       (cached negative answer) | -ENODATA (absent or expired) | -EINVAL
//       | -ENOMEM
//
// Resolver:
//   dns_query(name, namelen, qtype, cb, ctx) -> 0 | -EINVAL | -EACCES |
//       -ENOMEM | -ENETUNREACH (no server in net_dns) | udp_bind error.
//       -EACCES: the name or a parent domain is on the compiled-in
//       blocklist (dns_blocked, net/dnsblock.mlir), checked before the
//       cache, so a blocked name is never cached, sent or answered.
//       Every valid question, refused or not, is first counted by the
//       heavy-hitter tracker (dnstop_record, net/dnstop.mlir).
//       cb(ctx, status, addrs, n) runs exactly once: status = n >= 1 with
//       n addresses (16 bytes each, valid only during the call), -ENOENT
//       (addrs null, n 0), -EIO (every server answered with an error or a
//       malformed message), -ETIMEDOUT (no answer), or the last send or
//       connection error.  A cache hit runs cb in the caller before
//       dns_query returns; otherwise cb runs in a resolver task.
//   dns_resolve_all(name, namelen, family_mask, out, max, timeout_ns) -> n
//       | err   AAAA (family_mask bit 1) and A (bit 0) queried at once (both
//       queued before the resolver and DoT tasks are woken, so a DoT
//       connection carries them in one pipelined write); the
//       IPv6 answers first, then the IPv4 ones (RFC 6724 §10.3 default
//       policy order), at most max into out (16 bytes each).  Without any
//       address: -ENOENT when every family is NXDOMAIN / NODATA, else the
//       first other error, -ETIMEDOUT when the deadline passes first
//       (late answers then complete unseen).  timeout_ns < 0 waits until
//       every query completes.  -EINVAL for an empty mask or max < 1.
//   dns_resolve(name, namelen, qtype, out16, timeout_ns) -> 0 | err
//       dns_resolve_all for one family (qtype 1 or 28, else -EINVAL); the
//       first address.
//   dns_set_tls(addr16 | null, port, auth_name, auth_len) -> 0 | -EINVAL
//       DNS over TLS (RFC 7858): every later query goes to addr16:port
//       (normally 853) over TLS 1.3 instead of the net_dns servers.  With
//       an authentication name (1..255 bytes) the strict privacy profile
//       applies (RFC 8310 §5, §8.1): SNI, and the certificate validated
//       against the compiled-in trust store for that name; a failure fails
//       the query.  Without one, the opportunistic profile (no
//       authentication; the handshake's signatures are still verified).
//       null turns DoT off (port and name ignored).
//   dns_get_tls(out16, port_out) -> mode: 0 off, 1 opportunistic, 2
//       strict (out16 and *port_out filled when mode > 0 and non-null)
//
// UDP (RFC 1035 §4.2.1).  Each query has its own UDP socket bound to port
// 0 (a fresh ephemeral source port, RFC 5452 §9.2) and a random 16-bit ID
// (§9.1); a reply is accepted only from the server's address and port with
// the same ID and question name (§9.1 / §4.1).  The question name's letters
// also get a random case (DNS 0x20, draft-vixie-dnsext-dns0x20, as
// Unbound's use-caps-for-id) that the reply must echo byte for byte; a
// reply naming the question in another case is not used and the query is
// sent again at once in lower case without that check (Unbound's caps
// fallback for servers that do not preserve case).  The resolver task (I/O
// class, spawned by the first query) owns transmission: a query is sent to
// the first configured server net_dns(i), i < 4 (address and UDP port,
// normally 53), retransmitted after 1 s, and after 3 unanswered tries (or
// an error reply) moves to the next server.  An ICMP error about the query
// (port or host unreachable from the server's address and port, delivered
// through udp_set_err_callback; RFC 1122 §4.1.3.3) counts as an error reply
// with that errno, so a dead server is skipped at once instead of after
// three timeouts.  Each query socket's callbacks get the query's record as
// their context, so a datagram finds its query in O(1); they only record
// the outcome under that record's lock and wake the task; net_timed_wait's
// timer only wakes it as well.  A record is freed a grace period after its
// socket closed (call_rcu), as a callback may still hold it.
//
// TCP fallback (RFC 7766 §5, RFC 1035 §4.2.2).  A matching UDP answer with
// TC set makes the resolver task start a detached I/O worker for the query:
// it connects to the same server address and port over TCP (5 s for the
// connection and for each transfer), sends the query with its 2-byte
// length prefix, reads one length-prefixed answer (<= 65535 bytes) and
// records the parsed outcome; a connection error or an error answer moves
// the query to the next server like an unanswered one.
//
// DNS over TLS.  A query made while DoT is on is queued for one I/O task
// (spawned with the first such query) that keeps a single TLS connection to
// the server.  It claims up to DOT_PIPE queued queries with distinct IDs at
// a time and sends them in one write, each with its 2-byte length prefix
// (RFC 7858 §3.3; pipelining, RFC 7766 §6.2.1.1), then reads the answers
// in whatever order the server sends them, matching each to its query by
// ID and question name (5 s per transfer), so independent queries (A and
// AAAA of dns_resolve_all, Happy Eyeballs) share one round trip.  The
// connection is reused across queries (§3.4) and closed after 10 s without
// one; a connection that fails (or sends an answer matching no
// outstanding query) is closed, and its outstanding queries are retried
// once on a new connection when it had been reused, else fail with the
// error (no fallback to clear text in either profile, RFC 8310 §5).
//
// Locking.  Each pending record has its own IRQ-safe lock for its fields
// (taken by the receive callbacks, the stream workers and the resolver);
// @dns_lock covers only the pending list's links, taken by a new query,
// the resolver's pass and the DoT task's claim, never on the receive path;
// @dns_cfg_lock covers the DoT setting.  The resolver's pass and the DoT
// claim walk the list: O(pending) per pass, in those two tasks.  Records:
// @dns_req, @dns_server, @dns_cache_val, @dns_tls_cfg, @dns_slot and
// @dns_group (guest/layout/dns.mlir).
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @dns_blocked(!llvm.ptr, i64) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @lru_create(i64, i64) -> !llvm.ptr
  llvm.func @dnstop_record(!llvm.ptr, i64)
  llvm.func @lru_destroy(!llvm.ptr)
  llvm.func @lru_put(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @lru_get(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_set_class(!llvm.ptr, i64) -> i64
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_callback(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @udp_set_err_callback(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @net_dns(i64, !llvm.ptr) -> i64
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @tcp_setopt(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_tls_send(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tcp_tls_recv(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_new(i64) -> !llvm.ptr
  llvm.func @tls_config_free(!llvm.ptr)
  llvm.func @tls_config_set_verify(!llvm.ptr, i64)
  llvm.func @tls_config_set_server_name(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_conn_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @tls_conn_free(!llvm.ptr)
  llvm.func @tls_handshake(!llvm.ptr) -> i64
  llvm.func @tls_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_close(!llvm.ptr) -> i64
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)

  // Pending list links (a record's fields have the record's own lock).
  llvm.mlir.global internal @dns_lock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  // DoT setting (@dns_tls) and its generation (@dns_tls_gen).
  llvm.mlir.global internal @dns_cfg_lock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  // Wait object of the resolver task.
  llvm.mlir.global internal @dns_wq(dense<0> : tensor<4xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @dns_head() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @dns_cache() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // 1 once the resolver task has been spawned.
  llvm.mlir.global internal @dns_task(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // DNS-over-TLS setting (@dns_tls_cfg), under @dns_cfg_lock.
  llvm.mlir.global internal @dns_tls(dense<0> : tensor<37xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<37 x i64>
  // Wait object of the DoT task, and 1 once it has been spawned.
  llvm.mlir.global internal @dot_wq(dense<0> : tensor<4xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @dot_task(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // Bumped by every dns_set_tls; the DoT connection remembers the value it
  // was opened for.
  llvm.mlir.global internal @dns_tls_gen(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // The DoT task's connection (@dns_dot).
  llvm.mlir.global internal @dot_conn(dense<0> : tensor<5xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<5 x i64>

  // Pending query record: @dns_req (guest/layout/dns.mlir).

  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %b : i8 to i64
    return %r : i64
  }

  func.func private @stb(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }








  // ASCII case folding (RFC 1035 §2.3.3, RFC 4343).
  func.func private @lower(%c: i64) -> i64 {
    %cA = arith.constant 65 : i64
    %cZ = arith.constant 90 : i64
    %c32 = arith.constant 32 : i64
    %ge = arith.cmpi uge, %c, %cA : i64
    %le = arith.cmpi ule, %c, %cZ : i64
    %up = arith.andi %ge, %le : i1
    %l = arith.ori %c, %c32 : i64
    %r = arith.select %up, %l, %c : i64
    return %r : i64
  }

  // Length of a presentation name without one trailing dot.
  func.func private @strip_dot(%name: !llvm.ptr, %n0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c46 = arith.constant 46 : i64
    %some = arith.cmpi sgt, %n0, %c0 : i64
    %n = scf.if %some -> (i64) {
      %li = arith.subi %n0, %c1 : i64
      %ch = func.call @ldb(%name, %li) : (!llvm.ptr, i64) -> i64
      %dot = arith.cmpi eq, %ch, %c46 : i64
      %nn = arith.select %dot, %li, %n0 : i64
      scf.yield %nn : i64
    } else {
      scf.yield %c0 : i64
    }
    return %n : i64
  }

  // One step of following compression pointers at p (h pointers taken so
  // far): -2 when p holds a label length, -1 when malformed (out of
  // bounds, reserved 01/10 label type, forward pointer, > 16 pointers),
  // else the pointer target.
  func.func private @ptr_step(%m: !llvm.ptr, %len: i64, %p: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c192 = arith.constant 192 : i64
    %inb = arith.cmpi ult, %p, %len : i64
    %hok = arith.cmpi ult, %h, %c16 : i64
    %ok = arith.andi %inb, %hok : i1
    %r = scf.if %ok -> (i64) {
      %b = func.call @ldb(%m, %p) : (!llvm.ptr, i64) -> i64
      %top = arith.andi %b, %c192 : i64
      %lab = arith.cmpi eq, %top, %c0 : i64
      %isptr = arith.cmpi eq, %top, %c192 : i64
      %p1 = arith.addi %p, %c1 : i64
      %p1in = arith.cmpi ult, %p1, %len : i64
      %pv = scf.if %p1in -> (i64) {
        %lo = func.call @ldb(%m, %p1) : (!llvm.ptr, i64) -> i64
        %hi6 = arith.andi %b, %c63 : i64
        %hi = arith.shli %hi6, %c8 : i64
        %t = arith.ori %hi, %lo : i64
        scf.yield %t : i64
      } else {
        scf.yield %cm1 : i64
      }
      %back = arith.cmpi ult, %pv, %p : i64
      %good = arith.andi %isptr, %back : i1
      %tgt = arith.select %good, %pv, %cm1 : i64
      %res = arith.select %lab, %cm2, %tgt : i64
      scf.yield %res : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Offset of the label length byte reached from p through compression
  // pointers, or -1 when malformed.
  func.func private @resolve(%m: !llvm.ptr, %len: i64, %p0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %r:2 = scf.while (%p = %p0, %h = %c0) : (i64, i64) -> (i64, i64) {
      %s = func.call @ptr_step(%m, %len, %p, %h) : (!llvm.ptr, i64, i64, i64) -> i64
      %more = arith.cmpi sge, %s, %c0 : i64
      %fin = arith.cmpi eq, %s, %cm2 : i64
      %out0 = arith.select %fin, %p, %cm1 : i64
      %out = arith.select %more, %s, %out0 : i64
      %h1 = arith.addi %h, %c1 : i64
      scf.condition(%more) %out, %h1 : i64, i64
    } do {
    ^bb0(%q: i64, %g: i64):
      scf.yield %q, %g : i64, i64
    }
    return %r#0 : i64
  }

  // Case-insensitive equality of n bytes.
  func.func private @ieq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%eq = %true) -> (i1) : i64 {
      %x = func.call @ldb(%a, %i) : (!llvm.ptr, i64) -> i64
      %y = func.call @ldb(%b, %i) : (!llvm.ptr, i64) -> i64
      %lx = func.call @lower(%x) : (i64) -> i64
      %ly = func.call @lower(%y) : (i64) -> i64
      %e = arith.cmpi eq, %lx, %ly : i64
      %eq1 = arith.andi %eq, %e : i1
      scf.yield %eq1 : i1
    }
    return %r : i1
  }

  // One label of name_cmp: (next a, next b, bytes so far, status) with
  // status 2 continue, 1 equal, 0 different, -1 malformed.
  func.func private @cmp_step(%a: !llvm.ptr, %alen: i64, %ai: i64, %b: !llvm.ptr, %blen: i64, %bi: i64, %tot: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %c255 = arith.constant 255 : i64
    %false = arith.constant false
    %pa = func.call @resolve(%a, %alen, %ai) : (!llvm.ptr, i64, i64) -> i64
    %pb = func.call @resolve(%b, %blen, %bi) : (!llvm.ptr, i64, i64) -> i64
    %na = arith.cmpi slt, %pa, %c0 : i64
    %nb = arith.cmpi slt, %pb, %c0 : i64
    %bad = arith.ori %na, %nb : i1
    %r:4 = scf.if %bad -> (i64, i64, i64, i64) {
      scf.yield %ai, %bi, %tot, %cm1 : i64, i64, i64, i64
    } else {
      %la = func.call @ldb(%a, %pa) : (!llvm.ptr, i64) -> i64
      %lb = func.call @ldb(%b, %pb) : (!llvm.ptr, i64) -> i64
      %pa1 = arith.addi %pa, %c1 : i64
      %pb1 = arith.addi %pb, %c1 : i64
      %ea = arith.addi %pa1, %la : i64
      %eb = arith.addi %pb1, %lb : i64
      %t1 = arith.addi %tot, %la : i64
      %nt = arith.addi %t1, %c1 : i64
      %oa = arith.cmpi ugt, %ea, %alen : i64
      %ob = arith.cmpi ugt, %eb, %blen : i64
      %ot = arith.cmpi ugt, %nt, %c255 : i64
      %o1 = arith.ori %oa, %ob : i1
      %over = arith.ori %o1, %ot : i1
      %s:4 = scf.if %over -> (i64, i64, i64, i64) {
        scf.yield %ai, %bi, %tot, %cm1 : i64, i64, i64, i64
      } else {
        %same = arith.cmpi eq, %la, %lb : i64
        %zero = arith.cmpi eq, %la, %c0 : i64
        %eqb = scf.if %same -> (i1) {
          %qa = llvm.getelementptr %a[%pa1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %qb = llvm.getelementptr %b[%pb1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %e = func.call @ieq(%qa, %qb, %la) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.yield %e : i1
        } else {
          scf.yield %false : i1
        }
        %ez = arith.select %zero, %c1, %c2 : i64
        %st = arith.select %eqb, %ez, %c0 : i64
        scf.yield %ea, %eb, %nt, %st : i64, i64, i64, i64
      }
      scf.yield %s#0, %s#1, %s#2, %s#3 : i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // Compares the (possibly compressed) names at a[ai] and b[bi]:
  // 1 equal (ASCII case-insensitive), 0 different, -1 malformed.
  // O(name length); at most 128 labels (255 bytes).
  func.func private @name_cmp(%a: !llvm.ptr, %alen: i64, %ai0: i64, %b: !llvm.ptr, %blen: i64, %bi0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %r:4 = scf.while (%ai = %ai0, %bi = %bi0, %t = %c0) : (i64, i64, i64) -> (i64, i64, i64, i64) {
      %s:4 = func.call @cmp_step(%a, %alen, %ai, %b, %blen, %bi, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> (i64, i64, i64, i64)
      %more = arith.cmpi eq, %s#3, %c2 : i64
      scf.condition(%more) %s#0, %s#1, %s#2, %s#3 : i64, i64, i64, i64
    } do {
    ^bb0(%x: i64, %y: i64, %z: i64, %w: i64):
      scf.yield %x, %y, %z : i64, i64, i64
    }
    return %r#3 : i64
  }

  // One step of skip_name: (next, status) with status 0 continue, 1 done
  // (next = end of the name in the record stream), -1 malformed.
  func.func private @skip_step(%m: !llvm.ptr, %len: i64, %p: i64, %start: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %c192 = arith.constant 192 : i64
    %c255 = arith.constant 255 : i64
    %inb = arith.cmpi ult, %p, %len : i64
    %r:2 = scf.if %inb -> (i64, i64) {
      %b = func.call @ldb(%m, %p) : (!llvm.ptr, i64) -> i64
      %top = arith.andi %b, %c192 : i64
      %isptr = arith.cmpi eq, %top, %c192 : i64
      %rsv = arith.cmpi ne, %top, %c0 : i64
      %end = arith.cmpi eq, %b, %c0 : i64
      %p1 = arith.addi %p, %c1 : i64
      %p2 = arith.addi %p, %c2 : i64
      %p1in = arith.cmpi ult, %p1, %len : i64
      %nl = arith.addi %p1, %b : i64
      %used = arith.subi %nl, %start : i64
      %long = arith.cmpi sgt, %used, %c255 : i64
      %stp = arith.select %p1in, %c1, %cm1 : i64
      %s3 = arith.select %long, %cm1, %c0 : i64
      %s2 = arith.select %end, %c1, %s3 : i64
      %s1 = arith.select %rsv, %cm1, %s2 : i64
      %st = arith.select %isptr, %stp, %s1 : i64
      %n2 = arith.select %end, %p1, %nl : i64
      %nx = arith.select %isptr, %p2, %n2 : i64
      scf.yield %nx, %st : i64, i64
    } else {
      scf.yield %p, %cm1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Offset just past the name at off (a compression pointer ends it), or
  // -1 when malformed.  O(name length).
  func.func private @skip_name(%m: !llvm.ptr, %len: i64, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %r:2 = scf.while (%p = %off, %st = %c0) : (i64, i64) -> (i64, i64) {
      %s:2 = func.call @skip_step(%m, %len, %p, %off) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %more = arith.cmpi eq, %s#1, %c0 : i64
      scf.condition(%more) %s#0, %s#1 : i64, i64
    } do {
    ^bb0(%q: i64, %u: i64):
      scf.yield %q, %u : i64, i64
    }
    %ok = arith.cmpi eq, %r#1, %c1 : i64
    %res = arith.select %ok, %r#0, %cm1 : i64
    return %res : i64
  }

  // Presentation name -> wire labels at dst (RFC 1035 §3.1).
  func.func private @wire_name(%dst: !llvm.ptr, %cap: i64, %name: !llvm.ptr, %n0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c46 = arith.constant 46 : i64
    %c63 = arith.constant 63 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    %false = arith.constant false
    %n = func.call @strip_dot(%name, %n0) : (!llvm.ptr, i64) -> i64
    %enc = arith.addi %n, %c2 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %long = arith.cmpi sgt, %enc, %c255 : i64
    %inval = arith.ori %empty, %long : i1
    %small = arith.cmpi sgt, %enc, %cap : i64
    %r = scf.if %inval -> (i64) {
      scf.yield %einval : i64
    } else {
      %r2 = scf.if %small -> (i64) {
        scf.yield %emsgsize : i64
      } else {
        %d1 = llvm.getelementptr %dst[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cp = llvm.call @memcpy(%d1, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %zi = arith.addi %n, %c1 : i64
        func.call @stb(%dst, %zi, %c0) : (!llvm.ptr, i64, i64) -> ()
        %lim = arith.addi %n, %c1 : i64
        %lp:2 = scf.for %j = %c0 to %lim step %c1 iter_args(%start = %c0, %bad = %false) -> (i64, i1) : i64 {
          %atend = arith.cmpi eq, %j, %n : i64
          %isdot = scf.if %atend -> (i1) {
            scf.yield %false : i1
          } else {
            %ch = func.call @ldb(%name, %j) : (!llvm.ptr, i64) -> i64
            %dd = arith.cmpi eq, %ch, %c46 : i64
            scf.yield %dd : i1
          }
          %brk = arith.ori %atend, %isdot : i1
          %nx:2 = scf.if %brk -> (i64, i1) {
            %l = arith.subi %j, %start : i64
            %l0 = arith.cmpi eq, %l, %c0 : i64
            %lb = arith.cmpi sgt, %l, %c63 : i64
            %b2 = arith.ori %l0, %lb : i1
            %b3 = arith.ori %bad, %b2 : i1
            func.call @stb(%dst, %start, %l) : (!llvm.ptr, i64, i64) -> ()
            %j1 = arith.addi %j, %c1 : i64
            scf.yield %j1, %b3 : i64, i1
          } else {
            scf.yield %start, %bad : i64, i1
          }
          scf.yield %nx#0, %nx#1 : i64, i1
        }
        %rr = arith.select %lp#1, %einval, %enc : i64
        scf.yield %rr : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @dns_build_query(%buf: !llvm.ptr, %cap: i64, %id: i64, %name: !llvm.ptr, %namelen: i64, %qtype: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %crd = arith.constant 256 : i64
    %c27 = arith.constant 27 : i64
    %emsgsize = arith.constant -90 : i64
    // Header 12, QTYPE and QCLASS 4, OPT record 11.
    %avail = arith.subi %cap, %c27 : i64
    %small = arith.cmpi slt, %avail, %c0 : i64
    %r = scf.if %small -> (i64) {
      scf.yield %emsgsize : i64
    } else {
      %qn = llvm.getelementptr %buf[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %enc = func.call @wire_name(%qn, %avail, %name, %namelen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %enc, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        scf.yield %enc : i64
      } else {
        llvm.call @be16_st(%buf, %id) : (!llvm.ptr, i64) -> ()
        %f = llvm.getelementptr %buf[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%f, %crd) : (!llvm.ptr, i64) -> ()
        %qd = llvm.getelementptr %buf[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%qd, %c1) : (!llvm.ptr, i64) -> ()
        %an = llvm.getelementptr %buf[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%an, %c0) : (!llvm.ptr, i64) -> ()
        %ns = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%ns, %c0) : (!llvm.ptr, i64) -> ()
        %ar = llvm.getelementptr %buf[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%ar, %c1) : (!llvm.ptr, i64) -> ()
        %qt = llvm.getelementptr %qn[%enc] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%qt, %qtype) : (!llvm.ptr, i64) -> ()
        %qc = llvm.getelementptr %qt[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%qc, %c1) : (!llvm.ptr, i64) -> ()
        // OPT: root name 00, TYPE 41, CLASS 1232, TTL 0, RDLENGTH 0.
        %opt = llvm.getelementptr %qc[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %zb = arith.constant 0 : i8
        llvm.store %zb, %opt : i8, !llvm.ptr
        %c41 = arith.constant 41 : i64
        %cudp = arith.constant 1232 : i64
        %ot = llvm.getelementptr %opt[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%ot, %c41) : (!llvm.ptr, i64) -> ()
        %oc = llvm.getelementptr %opt[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%oc, %cudp) : (!llvm.ptr, i64) -> ()
        %c5 = arith.constant 5 : i64
        %ottl = llvm.getelementptr %opt[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%ottl, %c0) : (!llvm.ptr, i64) -> ()
        %ottl2 = llvm.getelementptr %opt[%c7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%ottl2, %c0) : (!llvm.ptr, i64) -> ()
        %ordl = llvm.getelementptr %opt[%c9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%ordl, %c0) : (!llvm.ptr, i64) -> ()
        %tot = arith.addi %enc, %c27 : i64
        scf.yield %tot : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Resource record at pos: (next, type, class, ttl, rdata, rdlength),
  // next = -1 when malformed.  TTLs >= 2^31 read as 0 (RFC 2181 §8).
  func.func private @rr_hdr(%m: !llvm.ptr, %len: i64, %pos: i64) -> (i64, i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %top = arith.constant 2147483648 : i64
    %e = func.call @skip_name(%m, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
    %eok = arith.cmpi sge, %e, %c0 : i64
    %rd = arith.addi %e, %c10 : i64
    %fit = arith.cmpi sle, %rd, %len : i64
    %ok = arith.andi %eok, %fit : i1
    %r:6 = scf.if %ok -> (i64, i64, i64, i64, i64, i64) {
      %pt = llvm.getelementptr %m[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %typ = llvm.call @be16_ld(%pt) : (!llvm.ptr) -> i64
      %pc = llvm.getelementptr %pt[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cls = llvm.call @be16_ld(%pc) : (!llvm.ptr) -> i64
      %pl = llvm.getelementptr %pt[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ttl32 = llvm.call @be32_ld(%pl) : (!llvm.ptr) -> i64
      %neg = arith.cmpi uge, %ttl32, %top : i64
      %ttl = arith.select %neg, %c0, %ttl32 : i64
      %pd = llvm.getelementptr %pt[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rdlen = llvm.call @be16_ld(%pd) : (!llvm.ptr) -> i64
      %nx = arith.addi %rd, %rdlen : i64
      %over = arith.cmpi sgt, %nx, %len : i64
      %nxr = arith.select %over, %cm1, %nx : i64
      scf.yield %nxr, %typ, %cls, %ttl, %rd, %rdlen : i64, i64, i64, i64, i64, i64
    } else {
      scf.yield %cm1, %c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#2, %r#3, %r#4, %r#5 : i64, i64, i64, i64, i64, i64
  }

  // Offset after `count` records starting at pos, or -1.
  func.func private @skip_rrs(%m: !llvm.ptr, %len: i64, %pos: i64, %count: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:2 = scf.while (%i = %c0, %p = %pos) : (i64, i64) -> (i64, i64) {
      %lt = arith.cmpi ult, %i, %count : i64
      %ok = arith.cmpi sge, %p, %c0 : i64
      %more = arith.andi %lt, %ok : i1
      scf.condition(%more) %i, %p : i64, i64
    } do {
    ^bb0(%j: i64, %q: i64):
      %h:6 = func.call @rr_hdr(%m, %len, %q) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64, i64, i64)
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1, %h#0 : i64, i64
    }
    return %r#1 : i64
  }

  // Scans `count` answer records from pos for owner == the name at
  // target, class IN: (1, rdata, rdlength, ttl) for type qtype,
  // (2, rdata, 0, ttl) for a CNAME (RFC 1034 §3.6.2: no other data
  // beside it), (0, end of section, 0, 0) when absent, (-1, ...) when
  // malformed.
  func.func private @scan(%m: !llvm.ptr, %len: i64, %pos: i64, %count: i64, %target: i64, %qtype: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %cm1 = arith.constant -1 : i64
    %r:6 = scf.while (%i = %c0, %p = %pos, %k = %c0, %a = %c0, %b = %c0, %t = %c0) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64) {
      %lt = arith.cmpi ult, %i, %count : i64
      %none = arith.cmpi eq, %k, %c0 : i64
      %more = arith.andi %lt, %none : i1
      scf.condition(%more) %i, %p, %k, %a, %b, %t : i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%j: i64, %q: i64, %k0: i64, %a0: i64, %b0: i64, %t0: i64):
      %h:6 = func.call @rr_hdr(%m, %len, %q) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64, i64, i64)
      %j1 = arith.addi %j, %c1 : i64
      %err = arith.cmpi slt, %h#0, %c0 : i64
      %s:6 = scf.if %err -> (i64, i64, i64, i64, i64, i64) {
        scf.yield %j1, %q, %cm1, %c0, %c0, %c0 : i64, i64, i64, i64, i64, i64
      } else {
        %c = func.call @name_cmp(%m, %len, %q, %m, %len, %target) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
        %cbad = arith.cmpi slt, %c, %c0 : i64
        %same = arith.cmpi eq, %c, %c1 : i64
        %isin = arith.cmpi eq, %h#2, %c1 : i64
        %hit = arith.andi %same, %isin : i1
        %isq = arith.cmpi eq, %h#1, %qtype : i64
        %iscn = arith.cmpi eq, %h#1, %c5 : i64
        %hq = arith.andi %hit, %isq : i1
        %hc = arith.andi %hit, %iscn : i1
        %k2 = arith.select %hc, %c2, %c0 : i64
        %k1 = arith.select %hq, %c1, %k2 : i64
        %kk = arith.select %cbad, %cm1, %k1 : i64
        scf.yield %j1, %h#0, %kk, %h#4, %h#5, %h#3 : i64, i64, i64, i64, i64, i64
      }
      scf.yield %s#0, %s#1, %s#2, %s#3, %s#4, %s#5 : i64, i64, i64, i64, i64, i64
    }
    %absent = arith.cmpi eq, %r#2, %c0 : i64
    %ra = arith.select %absent, %r#1, %r#3 : i64
    return %r#2, %ra, %r#4, %r#5 : i64, i64, i64, i64
  }

  // Negative-answer TTL (RFC 2308 §5) from the `count` authority records
  // at pos: min(SOA TTL, SOA MINIMUM) of the first SOA, 60 without one,
  // capped at 10800; -1 when malformed.
  func.func private @neg_ttl(%m: !llvm.ptr, %len: i64, %pos: i64, %count: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c60 = arith.constant 60 : i64
    %cmax = arith.constant 10800 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %top = arith.constant 2147483648 : i64
    %r:3 = scf.while (%i = %c0, %p = %pos, %res = %cm2) : (i64, i64, i64) -> (i64, i64, i64) {
      %lt = arith.cmpi ult, %i, %count : i64
      %open = arith.cmpi eq, %res, %cm2 : i64
      %more = arith.andi %lt, %open : i1
      scf.condition(%more) %i, %p, %res : i64, i64, i64
    } do {
    ^bb0(%j: i64, %q: i64, %u: i64):
      %h:6 = func.call @rr_hdr(%m, %len, %q) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64, i64, i64)
      %j1 = arith.addi %j, %c1 : i64
      %err = arith.cmpi slt, %h#0, %c0 : i64
      %soa = arith.cmpi eq, %h#1, %c6 : i64
      %v = scf.if %soa -> (i64) {
        %mn = func.call @skip_name(%m, %len, %h#4) : (!llvm.ptr, i64, i64) -> i64
        %rn = func.call @skip_name(%m, %len, %mn) : (!llvm.ptr, i64, i64) -> i64
        %rok = arith.cmpi sge, %rn, %c0 : i64
        %fend = arith.addi %rn, %c20 : i64
        %rdend = arith.addi %h#4, %h#5 : i64
        %fit = arith.cmpi sle, %fend, %rdend : i64
        %ok = arith.andi %rok, %fit : i1
        %mv = scf.if %ok -> (i64) {
          %mo = arith.addi %rn, %c16 : i64
          %mp = llvm.getelementptr %m[%mo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %min32 = llvm.call @be32_ld(%mp) : (!llvm.ptr) -> i64
          %mneg = arith.cmpi uge, %min32, %top : i64
          %mina = arith.select %mneg, %c0, %min32 : i64
          %mm = arith.minui %mina, %h#3 : i64
          scf.yield %mm : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %mv : i64
      } else {
        scf.yield %cm2 : i64
      }
      %vv = arith.select %err, %cm1, %v : i64
      scf.yield %j1, %h#0, %vv : i64, i64, i64
    }
    %nf = arith.cmpi eq, %r#2, %cm2 : i64
    %v1 = arith.select %nf, %c60, %r#2 : i64
    %ok2 = arith.cmpi sge, %v1, %c0 : i64
    %capd = arith.minsi %v1, %cmax : i64
    %res2 = arith.select %ok2, %capd, %cm1 : i64
    return %res2 : i64
  }

  // Header and question checks: (status, offset after the question,
  // ancount, nscount) with status 0 NOERROR, -ENOENT NXDOMAIN, -EIO,
  // -EMSGSIZE (TC set), -EINVAL (qtype).
  func.func private @hdr_check(%m: !llvm.ptr, %len: i64, %id: i64, %qtype: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c28 = arith.constant 28 : i64
    %cqr = arith.constant 32768 : i64
    %cop = arith.constant 30720 : i64
    %ctc = arith.constant 512 : i64
    %c16b = arith.constant 65535 : i64
    %eio = arith.constant -5 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %is1 = arith.cmpi eq, %qtype, %c1 : i64
    %is28 = arith.cmpi eq, %qtype, %c28 : i64
    %qok = arith.ori %is1, %is28 : i1
    %big = arith.cmpi sge, %len, %c12 : i64
    %r:4 = scf.if %qok -> (i64, i64, i64, i64) {
      %r1:4 = scf.if %big -> (i64, i64, i64, i64) {
        %hid = llvm.call @be16_ld(%m) : (!llvm.ptr) -> i64
        %idm = arith.andi %id, %c16b : i64
        %idok = arith.cmpi eq, %hid, %idm : i64
        %pf = llvm.getelementptr %m[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %fl = llvm.call @be16_ld(%pf) : (!llvm.ptr) -> i64
        %qrb = arith.andi %fl, %cqr : i64
        %isr = arith.cmpi ne, %qrb, %c0 : i64
        %opb = arith.andi %fl, %cop : i64
        %op0 = arith.cmpi eq, %opb, %c0 : i64
        %tcb = arith.andi %fl, %ctc : i64
        %tc0 = arith.cmpi eq, %tcb, %c0 : i64
        %pq = llvm.getelementptr %m[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %qd = llvm.call @be16_ld(%pq) : (!llvm.ptr) -> i64
        %qd1 = arith.cmpi eq, %qd, %c1 : i64
        %pa = llvm.getelementptr %m[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %an = llvm.call @be16_ld(%pa) : (!llvm.ptr) -> i64
        %pn = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ns = llvm.call @be16_ld(%pn) : (!llvm.ptr) -> i64
        %qe = func.call @skip_name(%m, %len, %c12) : (!llvm.ptr, i64, i64) -> i64
        %qeok = arith.cmpi sge, %qe, %c0 : i64
        %qend = arith.addi %qe, %c4 : i64
        %qfit = arith.cmpi sle, %qend, %len : i64
        %a1 = arith.andi %idok, %isr : i1
        %a2 = arith.andi %a1, %op0 : i1
        %a4 = arith.andi %a2, %qd1 : i1
        %a5 = arith.andi %a4, %qeok : i1
        %a6 = arith.andi %a5, %qfit : i1
        %r2:4 = scf.if %a6 -> (i64, i64, i64, i64) {
          %pqt = llvm.getelementptr %m[%qe] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %qt = llvm.call @be16_ld(%pqt) : (!llvm.ptr) -> i64
          %pqc = llvm.getelementptr %pqt[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %qc = llvm.call @be16_ld(%pqc) : (!llvm.ptr) -> i64
          %qtok = arith.cmpi eq, %qt, %qtype : i64
          %qcok = arith.cmpi eq, %qc, %c1 : i64
          %qmatch = arith.andi %qtok, %qcok : i1
          %rc = arith.andi %fl, %c15 : i64
          %rc0 = arith.cmpi eq, %rc, %c0 : i64
          %rc3 = arith.cmpi eq, %rc, %c3 : i64
          %s3 = arith.select %rc3, %enoent, %eio : i64
          %s0 = arith.select %rc0, %c0, %s3 : i64
          %emsgsize = arith.constant -90 : i64
          %s1 = arith.select %tc0, %s0, %emsgsize : i64
          %st = arith.select %qmatch, %s1, %eio : i64
          scf.yield %st, %qend, %an, %ns : i64, i64, i64, i64
        } else {
          scf.yield %eio, %c0, %c0, %c0 : i64, i64, i64, i64
        }
        scf.yield %r2#0, %r2#1, %r2#2, %r2#3 : i64, i64, i64, i64
      } else {
        scf.yield %eio, %c0, %c0, %c0 : i64, i64, i64, i64
      }
      scf.yield %r1#0, %r1#1, %r1#2, %r1#3 : i64, i64, i64, i64
    } else {
      scf.yield %einval, %c0, %c0, %c0 : i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // Collects the `count` answer records from pos owned by the name at
  // target with type qtype and class IN: (n, min ttl), the first max
  // addresses into out; n = -1 when a record is malformed or has the wrong
  // RDLENGTH (4 for A, 16 for AAAA).
  func.func private @collect(%m: !llvm.ptr, %len: i64, %pos: i64, %count: i64, %target: i64, %qtype: i64, %out: !llvm.ptr, %max: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %cday = arith.constant 86400 : i64
    %is4 = arith.cmpi eq, %qtype, %c1 : i64
    %want = arith.select %is4, %c4, %c16 : i64
    %r:4 = scf.while (%i = %c0, %p = %pos, %n = %c0, %t = %cday) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %lt = arith.cmpi ult, %i, %count : i64
      %ok = arith.cmpi sge, %n, %c0 : i64
      %more = arith.andi %lt, %ok : i1
      scf.condition(%more) %i, %p, %n, %t : i64, i64, i64, i64
    } do {
    ^bb0(%j: i64, %q: i64, %n0: i64, %t0: i64):
      %h:6 = func.call @rr_hdr(%m, %len, %q) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64, i64, i64)
      %j1 = arith.addi %j, %c1 : i64
      %err = arith.cmpi slt, %h#0, %c0 : i64
      %s:3 = scf.if %err -> (i64, i64, i64) {
        scf.yield %q, %cm1, %t0 : i64, i64, i64
      } else {
        %c = func.call @name_cmp(%m, %len, %q, %m, %len, %target) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
        %cbad = arith.cmpi slt, %c, %c0 : i64
        %same = arith.cmpi eq, %c, %c1 : i64
        %isin = arith.cmpi eq, %h#2, %c1 : i64
        %isq = arith.cmpi eq, %h#1, %qtype : i64
        %h1 = arith.andi %same, %isin : i1
        %hit = arith.andi %h1, %isq : i1
        %lenok = arith.cmpi eq, %h#5, %want : i64
        %true = arith.constant true
        %nolen = arith.xori %lenok, %true : i1
        %badlen = arith.andi %hit, %nolen : i1
        %bad = arith.ori %cbad, %badlen : i1
        %take = arith.andi %hit, %lenok : i1
        %room = arith.cmpi slt, %n0, %max : i64
        %copy = arith.andi %take, %room : i1
        scf.if %copy {
          %rd = llvm.getelementptr %m[%h#4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %oo = arith.muli %n0, %c16 : i64
          %dst = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          scf.if %is4 {
            %v4 = llvm.call @be32_ld(%rd) : (!llvm.ptr) -> i64
            llvm.call @ipa_set4(%dst, %v4) : (!llvm.ptr, i64) -> ()
          } else {
            %cp = llvm.call @memcpy(%dst, %rd, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
        }
        %n1 = arith.addi %n0, %c1 : i64
        %n2 = arith.select %take, %n1, %n0 : i64
        %n3 = arith.select %bad, %cm1, %n2 : i64
        %tm = arith.minui %t0, %h#3 : i64
        %t1 = arith.select %take, %tm, %t0 : i64
        scf.yield %h#0, %n3, %t1 : i64, i64, i64
      }
      scf.yield %j1, %s#0, %s#1, %s#2 : i64, i64, i64, i64
    }
    return %r#2, %r#3 : i64, i64
  }

  func.func @dns_parse_response(%m: !llvm.ptr, %len: i64, %id: i64, %qtype: i64, %out: !llvm.ptr, %max: i64, %ttl_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %cday = arith.constant 86400 : i64
    %cm2 = arith.constant -2 : i64
    %eio = arith.constant -5 : i64
    %enoent = arith.constant -2 : i64
    %h:4 = func.call @hdr_check(%m, %len, %id, %qtype) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64, i64)
    %isok = arith.cmpi eq, %h#0, %c0 : i64
    %isnx = arith.cmpi eq, %h#0, %enoent : i64
    %r = scf.if %isok -> (i64) {
      // Chain walk: state (target, min ttl, links, result, last target);
      // result 1 continue, 0 found (last target = the owner name the
      // answer records carry), -2 no data (target = end of the answer
      // section), -5 malformed.
      %w:5 = scf.while (%tg = %c12, %mt = %cday, %lk = %c0, %res = %c1, %lt = %c12) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
        %more = arith.cmpi eq, %res, %c1 : i64
        scf.condition(%more) %tg, %mt, %lk, %res, %lt : i64, i64, i64, i64, i64
      } do {
      ^bb0(%tg0: i64, %mt0: i64, %lk0: i64, %res0: i64, %lt0: i64):
        %s:4 = func.call @scan(%m, %len, %h#1, %h#2, %tg0, %qtype) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
        %found = arith.cmpi eq, %s#0, %c1 : i64
        %cname = arith.cmpi eq, %s#0, %c2 : i64
        %absent = arith.cmpi eq, %s#0, %c0 : i64
        %mt1 = arith.minui %mt0, %s#3 : i64
        %lk1 = arith.addi %lk0, %c1 : i64
        %toolong = arith.cmpi ugt, %lk1, %c16 : i64
        %cres = arith.select %toolong, %eio, %c1 : i64
        %ra = arith.select %absent, %cm2, %eio : i64
        %rc = arith.select %cname, %cres, %ra : i64
        %rnew = arith.select %found, %c0, %rc : i64
        // A CNAME's TTL bounds the answer; the collected records add theirs.
        %mtn = arith.select %cname, %mt1, %mt0 : i64
        scf.yield %s#1, %mtn, %lk1, %rnew, %tg0 : i64, i64, i64, i64, i64
      }
      %got = arith.cmpi eq, %w#3, %c0 : i64
      %nodata = arith.cmpi eq, %w#3, %cm2 : i64
      %r1 = scf.if %got -> (i64) {
        %cl:2 = func.call @collect(%m, %len, %h#1, %h#2, %w#4, %qtype, %out, %max) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
        %cok = arith.cmpi sgt, %cl#0, %c0 : i64
        %r2 = scf.if %cok -> (i64) {
          %tt = arith.minui %w#1, %cl#1 : i64
          llvm.store %tt, %ttl_out : i64, !llvm.ptr
          scf.yield %cl#0 : i64
        } else {
          scf.yield %eio : i64
        }
        scf.yield %r2 : i64
      } else {
        %r3 = scf.if %nodata -> (i64) {
          %nt = func.call @neg_ttl(%m, %len, %w#0, %h#3) : (!llvm.ptr, i64, i64, i64) -> i64
          %ntok = arith.cmpi sge, %nt, %c0 : i64
          %r4 = scf.if %ntok -> (i64) {
            llvm.store %nt, %ttl_out : i64, !llvm.ptr
            scf.yield %enoent : i64
          } else {
            scf.yield %eio : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %eio : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r1 : i64
    } else {
      %r5 = scf.if %isnx -> (i64) {
        %au = func.call @skip_rrs(%m, %len, %h#1, %h#2) : (!llvm.ptr, i64, i64, i64) -> i64
        %nt2 = func.call @neg_ttl(%m, %len, %au, %h#3) : (!llvm.ptr, i64, i64, i64) -> i64
        %ok2 = arith.cmpi sge, %nt2, %c0 : i64
        %r6 = scf.if %ok2 -> (i64) {
          llvm.store %nt2, %ttl_out : i64, !llvm.ptr
          scf.yield %enoent : i64
        } else {
          scf.yield %eio : i64
        }
        scf.yield %r6 : i64
      } else {
        scf.yield %h#0 : i64
      }
      scf.yield %r5 : i64
    }
    return %r : i64
  }

  // ---- cache ----

  // (valid, fnv1a64 of the lower-cased name without its trailing dot).
  func.func private @name_hash(%name: !llvm.ptr, %n0: i64) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c253 = arith.constant 253 : i64
    %c256 = arith.constant 256 : i64
    %false = arith.constant false
    %n = func.call @strip_dot(%name, %n0) : (!llvm.ptr, i64) -> i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %long = arith.cmpi sgt, %n, %c253 : i64
    %bad = arith.ori %empty, %long : i1
    %r:2 = scf.if %bad -> (i1, i64) {
      scf.yield %false, %c0 : i1, i64
    } else {
      %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %ch = func.call @ldb(%name, %i) : (!llvm.ptr, i64) -> i64
        %lc = func.call @lower(%ch) : (i64) -> i64
        func.call @stb(%buf, %i, %lc) : (!llvm.ptr, i64, i64) -> ()
      }
      %h = llvm.call @fnv1a64(%buf, %n) : (!llvm.ptr, i64) -> i64
      %true = arith.constant true
      scf.yield %true, %h : i1, i64
    }
    return %r#0, %r#1 : i1, i64
  }

  // The cache map, created on first use; null when out of memory.
  func.func private @cache_map() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %ccap = arith.constant 256 : i64
    %cval = layout.size @dns_cache_val
    %g = llvm.mlir.addressof @dns_cache : !llvm.ptr
    %cur = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %ci = llvm.ptrtoint %cur : !llvm.ptr to i64
    %have = arith.cmpi ne, %ci, %c0 : i64
    %r = scf.if %have -> (!llvm.ptr) {
      scf.yield %cur : !llvm.ptr
    } else {
      %m = llvm.call @lru_create(%ccap, %cval) : (i64, i64) -> !llvm.ptr
      %mi = llvm.ptrtoint %m : !llvm.ptr to i64
      %made = arith.cmpi ne, %mi, %c0 : i64
      %r2 = scf.if %made -> (!llvm.ptr) {
        %z = llvm.mlir.zero : !llvm.ptr
        %x = llvm.cmpxchg %g, %z, %m acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
        %old = llvm.extractvalue %x[0] : !llvm.struct<(ptr, i1)>
        %r3 = scf.if %won -> (!llvm.ptr) {
          scf.yield %m : !llvm.ptr
        } else {
          llvm.call @lru_destroy(%m) : (!llvm.ptr) -> ()
          scf.yield %old : !llvm.ptr
        }
        scf.yield %r3 : !llvm.ptr
      } else {
        scf.yield %m : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Stores {hash, kind, n, addrs} (n <= DNS_MAX_ADDRS addresses for kind
  // 0) for ttl_s seconds (capped per kind); TTL 0 is not cached.
  // 0 | -ENOMEM.
  func.func private @cache_store(%key: i64, %h: i64, %kind: i64, %addr: !llvm.ptr, %n: i64, %ttl: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %cday = arith.constant 86400 : i64
    %cneg = arith.constant 10800 : i64
    %cns = arith.constant 1000000000 : i64
    %enomem = arith.constant -12 : i64
    %keep = arith.cmpi sgt, %ttl, %c0 : i64
    %r = scf.if %keep -> (i64) {
      %m = func.call @cache_map() : () -> !llvm.ptr
      %mi = llvm.ptrtoint %m : !llvm.ptr to i64
      %have = arith.cmpi ne, %mi, %c0 : i64
      %r2 = scf.if %have -> (i64) {
        %pos = arith.cmpi eq, %kind, %c0 : i64
        %cap = arith.select %pos, %cday, %cneg : i64
        %t = arith.minsi %ttl, %cap : i64
        %vsz = layout.size @dns_cache_val
        %val = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %va = layout.addr %val, @dns_cache_val::@addr : !llvm.ptr
        %c128 = arith.constant 128 : i64
        %z8 = arith.constant 0 : i8
        %ms = llvm.call @memset(%val, %z8, %vsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        layout.store %h, %val, @dns_cache_val::@hash : i64, !llvm.ptr
        layout.store %kind, %val, @dns_cache_val::@kind : i64, !llvm.ptr
        %maxa = layout.constant @DNS_MAX_ADDRS
        %nn = arith.minsi %n, %maxa : i64
        %nk = arith.select %pos, %nn, %c0 : i64
        layout.store %nk, %val, @dns_cache_val::@n : i64, !llvm.ptr
        %bytes = arith.muli %nk, %c16 : i64
        %cp = llvm.call @memcpy(%va, %addr, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %tn = arith.muli %t, %cns : i64
        %exp = arith.addi %now, %tn : i64
        llvm.call @lru_put(%m, %key, %val, %exp) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Looks key up into val (@dns_cache_val): 1 hit (hash matches), 0 miss, -ENOMEM.
  func.func private @cache_lookup(%key: i64, %h: i64, %val: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %m = func.call @cache_map() : () -> !llvm.ptr
    %mi = llvm.ptrtoint %m : !llvm.ptr to i64
    %have = arith.cmpi ne, %mi, %c0 : i64
    %r = scf.if %have -> (i64) {
      %f = llvm.call @lru_get(%m, %key, %val, %now) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %found = arith.cmpi eq, %f, %c1 : i64
      %r2 = scf.if %found -> (i64) {
        %vh = layout.load %val, @dns_cache_val::@hash : !llvm.ptr -> i64
        %same = arith.cmpi eq, %vh, %h : i64
        %hit = arith.select %same, %c1, %c0 : i64
        scf.yield %hit : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  func.func private @qtype_ok(%qtype: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c28 = arith.constant 28 : i64
    %is1 = arith.cmpi eq, %qtype, %c1 : i64
    %is28 = arith.cmpi eq, %qtype, %c28 : i64
    %ok = arith.ori %is1, %is28 : i1
    return %ok : i1
  }

  func.func @dns_cache_put(%name: !llvm.ptr, %namelen: i64, %qtype: i64, %status: i64, %addr: !llvm.ptr, %n: i64, %ttl: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %qok = func.call @qtype_ok(%qtype) : (i64) -> i1
    %hv:2 = func.call @name_hash(%name, %namelen) : (!llvm.ptr, i64) -> (i1, i64)
    %pos = arith.cmpi eq, %status, %c0 : i64
    %neg = arith.cmpi eq, %status, %enoent : i64
    %ai = llvm.ptrtoint %addr : !llvm.ptr to i64
    %anull = arith.cmpi eq, %ai, %c0 : i64
    %maxa = layout.constant @DNS_MAX_ADDRS
    %nlo = arith.cmpi slt, %n, %c1 : i64
    %nhi = arith.cmpi sgt, %n, %maxa : i64
    %nbad = arith.ori %nlo, %nhi : i1
    %abad = arith.ori %anull, %nbad : i1
    %posbad = arith.andi %pos, %abad : i1
    %sok0 = arith.ori %pos, %neg : i1
    %true = arith.constant true
    %nposbad = arith.xori %posbad, %true : i1
    %sok = arith.andi %sok0, %nposbad : i1
    %a1 = arith.andi %qok, %hv#0 : i1
    %ok = arith.andi %a1, %sok : i1
    %r = scf.if %ok -> (i64) {
      %key = arith.xori %hv#1, %qtype : i64
      %kind = arith.select %pos, %c0, %c1 : i64
      %s = func.call @cache_store(%key, %hv#1, %kind, %addr, %n, %ttl, %now) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %s : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @dns_cache_get(%name: !llvm.ptr, %namelen: i64, %qtype: i64, %out: !llvm.ptr, %max: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %enoent = arith.constant -2 : i64
    %enodata = arith.constant -61 : i64
    %einval = arith.constant -22 : i64
    %qok = func.call @qtype_ok(%qtype) : (i64) -> i1
    %hv:2 = func.call @name_hash(%name, %namelen) : (!llvm.ptr, i64) -> (i1, i64)
    %ok = arith.andi %qok, %hv#0 : i1
    %r = scf.if %ok -> (i64) {
      %key = arith.xori %hv#1, %qtype : i64
      %vsz = layout.size @dns_cache_val
      %val = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %l = func.call @cache_lookup(%key, %hv#1, %val, %now) : (i64, i64, !llvm.ptr, i64) -> i64
      %hit = arith.cmpi eq, %l, %c1 : i64
      %miss = arith.cmpi eq, %l, %c0 : i64
      %r2 = scf.if %hit -> (i64) {
        %kind = layout.load %val, @dns_cache_val::@kind : !llvm.ptr -> i64
        %pos = arith.cmpi eq, %kind, %c0 : i64
        %oi = llvm.ptrtoint %out : !llvm.ptr to i64
        %onn = arith.cmpi ne, %oi, %c0 : i64
        %copy = arith.andi %pos, %onn : i1
        %cn = layout.load %val, @dns_cache_val::@n : !llvm.ptr -> i64
        scf.if %copy {
          %va = layout.addr %val, @dns_cache_val::@addr : !llvm.ptr
          %k = arith.minsi %cn, %max : i64
          %k0 = arith.maxsi %k, %c0 : i64
          %bytes = arith.muli %k0, %c16 : i64
          %cp = llvm.call @memcpy(%out, %va, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %st = arith.select %pos, %cn, %enoent : i64
        scf.yield %st : i64
      } else {
        %st2 = arith.select %miss, %enodata, %l : i64
        scf.yield %st2 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // ---- resolver ----

  // First i >= start, i < 4, with a configured server (address and port
  // copied to the @dns_server at out); 4 when none.
  func.func private @next_server(%start: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %r = scf.while (%i = %start) : (i64) -> i64 {
      %lt = arith.cmpi slt, %i, %c4 : i64
      %miss = scf.if %lt -> (i1) {
        %oa = layout.addr %out, @dns_server::@addr : !llvm.ptr
        %s = llvm.call @net_dns(%i, %oa) : (i64, !llvm.ptr) -> i64
        %no = arith.cmpi slt, %s, %c0 : i64
        %yes = arith.cmpi sge, %s, %c0 : i64
        scf.if %yes {
          layout.store %s, %out, @dns_server::@port : i64, !llvm.ptr
        }
        scf.yield %no : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%miss) %i : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    return %r : i64
  }

  // A record's field lock (IRQ-safe): the saved flags.
  func.func private @rlock(%r: !llvm.ptr) -> i64 {
    %lp = layout.addr %r, @dns_req::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lp) : (!llvm.ptr) -> i64
    return %fl : i64
  }
  func.func private @runlock(%r: !llvm.ptr, %fl: i64) {
    %lp = layout.addr %r, @dns_req::@lock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lp, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // A pending record needs the resolver task: complete, truncated (TCP
  // fallback to start), or a UDP query with a server error or due.
  func.func private @due(%r: !llvm.ptr, %now: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %fl = func.call @rlock(%r) : (!llvm.ptr) -> i64
    %st = layout.load %r, @dns_req::@state : !llvm.ptr -> i64
    %se = layout.load %r, @dns_req::@srv_err : !llvm.ptr -> i64
    %dl = layout.load %r, @dns_req::@deadline : !llvm.ptr -> i64
    func.call @runlock(%r, %fl) : (!llvm.ptr, i64) -> ()
    %done = arith.cmpi eq, %st, %c1 : i64
    %trunc = arith.cmpi eq, %st, %c4 : i64
    %udp = arith.cmpi eq, %st, %c0 : i64
    %err = arith.cmpi ne, %se, %c0 : i64
    %late = arith.cmpi sle, %dl, %now : i64
    %a = arith.ori %err, %late : i1
    %u = arith.andi %udp, %a : i1
    %b = arith.ori %done, %trunc : i1
    %c = arith.ori %b, %u : i1
    return %c : i1
  }

  // Takes the first record needing work: (record | null, its state).  A
  // complete record (1) is unlinked (the caller owns it); a truncated one
  // (4) is claimed for the TCP worker (state 2).  The state is read again
  // under the record's lock: a UDP query found due may have been answered
  // since (1 or 4), which only the resolver changes further.
  func.func private @pick(%now: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %lk = llvm.mlir.addressof @dns_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @dns_head : !llvm.ptr
    %head = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %w:2 = scf.while (%pv = %z, %cu = %head) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
      %nn = llvm.icmp "ne" %cu, %z : !llvm.ptr
      %d = scf.if %nn -> (i1) {
        %dd = func.call @due(%cu, %now) : (!llvm.ptr, i64) -> i1
        scf.yield %dd : i1
      } else {
        scf.yield %false : i1
      }
      %nd = arith.xori %d, %true : i1
      %cont = arith.andi %nn, %nd : i1
      scf.condition(%cont) %pv, %cu : !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%pv2: !llvm.ptr, %cu2: !llvm.ptr):
      %nx = layout.load %cu2, @dns_req::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %cu2, %nx : !llvm.ptr, !llvm.ptr
    }
    %got = llvm.icmp "ne" %w#1, %z : !llvm.ptr
    %state = scf.if %got -> (i64) {
      %rf = func.call @rlock(%w#1) : (!llvm.ptr) -> i64
      %st = layout.load %w#1, @dns_req::@state : !llvm.ptr -> i64
      %cpl = arith.cmpi eq, %st, %c1 : i64
      %trunc = arith.cmpi eq, %st, %c4 : i64
      scf.if %trunc {
        layout.store %c2, %w#1, @dns_req::@state : i64, !llvm.ptr
      }
      func.call @runlock(%w#1, %rf) : (!llvm.ptr, i64) -> ()
      scf.if %cpl {
        %nxt = layout.load %w#1, @dns_req::@next : !llvm.ptr -> !llvm.ptr
        %first = llvm.icmp "eq" %w#0, %z : !llvm.ptr
        scf.if %first {
          llvm.store %nxt, %g : !llvm.ptr, !llvm.ptr
        } else {
          layout.store %nxt, %w#0, @dns_req::@next : !llvm.ptr, !llvm.ptr
        }
      }
      scf.yield %st : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %w#1, %state : !llvm.ptr, i64
  }

  // Sends (or retransmits) a due UDP query; moves to the next server after
  // three tries or an error; completes it with r.err when the servers run
  // out.
  func.func private @service(%r: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cns = arith.constant 1000000000 : i64
    %etime = arith.constant -110 : i64
    %false = arith.constant false
    %fl = func.call @rlock(%r) : (!llvm.ptr) -> i64
    %tries = layout.load %r, @dns_req::@tries : !llvm.ptr -> i64
    %se = layout.load %r, @dns_req::@srv_err : !llvm.ptr -> i64
    %srv = layout.load %r, @dns_req::@server : !llvm.ptr -> i64
    func.call @runlock(%r, %fl) : (!llvm.ptr, i64) -> ()
    %used = arith.cmpi sge, %tries, %c3 : i64
    %bad = arith.cmpi ne, %se, %c0 : i64
    %adv = arith.ori %used, %bad : i1
    %out = scf.if %adv -> (i1) {
      %dsz = layout.size @dns_server
      %tmp = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %start = arith.addi %srv, %c1 : i64
      %i = func.call @next_server(%start, %tmp) : (i64, !llvm.ptr) -> i64
      %none = arith.cmpi sge, %i, %c4 : i64
      %fl2 = func.call @rlock(%r) : (!llvm.ptr) -> i64
      scf.if %none {
        // An answer recorded since pick() wins over the failure status.
        %stn = layout.load %r, @dns_req::@state : !llvm.ptr -> i64
        %open = arith.cmpi eq, %stn, %c0 : i64
        scf.if %open {
          %err = layout.load %r, @dns_req::@err : !llvm.ptr -> i64
          layout.store %err, %r, @dns_req::@status : i64, !llvm.ptr
          layout.store %c1, %r, @dns_req::@state : i64, !llvm.ptr
        }
      } else {
        %sa = layout.addr %r, @dns_req::@srv_addr : !llvm.ptr
        llvm.call @ipa_copy(%sa, %tmp) : (!llvm.ptr, !llvm.ptr) -> ()
        %sport = layout.load %tmp, @dns_server::@port : !llvm.ptr -> i64
        layout.store %sport, %r, @dns_req::@port : i64, !llvm.ptr
        layout.store %i, %r, @dns_req::@server : i64, !llvm.ptr
        layout.store %c0, %r, @dns_req::@tries : i64, !llvm.ptr
        layout.store %c0, %r, @dns_req::@srv_err : i64, !llvm.ptr
      }
      func.call @runlock(%r, %fl2) : (!llvm.ptr, i64) -> ()
      scf.yield %none : i1
    } else {
      scf.yield %false : i1
    }
    %true = arith.constant true
    %nout = arith.xori %out, %true : i1
    scf.if %nout {
      %s = layout.load %r, @dns_req::@sock : !llvm.ptr -> !llvm.ptr
      %sa2 = layout.addr %r, @dns_req::@srv_addr : !llvm.ptr
      %q = layout.addr %r, @dns_req::@query : !llvm.ptr
      %ql = layout.load %r, @dns_req::@qlen : !llvm.ptr -> i64
      %dport = layout.load %r, @dns_req::@port : !llvm.ptr -> i64
      %n = llvm.call @udp_sendto(%s, %sa2, %dport, %q, %ql) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %fl3 = func.call @rlock(%r) : (!llvm.ptr) -> i64
      %t0 = layout.load %r, @dns_req::@tries : !llvm.ptr -> i64
      %t1 = arith.addi %t0, %c1 : i64
      layout.store %t1, %r, @dns_req::@tries : i64, !llvm.ptr
      %dl = arith.addi %now, %cns : i64
      layout.store %dl, %r, @dns_req::@deadline : i64, !llvm.ptr
      %failed = arith.cmpi slt, %n, %c0 : i64
      %e0 = layout.load %r, @dns_req::@err : !llvm.ptr -> i64
      %plain = arith.cmpi eq, %e0, %etime : i64
      %rec = arith.andi %failed, %plain : i1
      scf.if %rec {
        layout.store %n, %r, @dns_req::@err : i64, !llvm.ptr
      }
      func.call @runlock(%r, %fl3) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Completes an unlinked record: caches the outcome, runs the callback,
  // releases the socket and the record (a grace period after the socket
  // closed when it had one: a receive callback may still hold it).
  func.func private @deliver(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %st = layout.load %r, @dns_req::@status : !llvm.ptr -> i64
    %ttl = layout.load %r, @dns_req::@ttl : !llvm.ptr -> i64
    %key = layout.load %r, @dns_req::@key : !llvm.ptr -> i64
    %h = layout.load %r, @dns_req::@hash : !llvm.ptr -> i64
    %addr = layout.addr %r, @dns_req::@addrs : !llvm.ptr
    %pos = arith.cmpi sgt, %st, %c0 : i64
    %neg = arith.cmpi eq, %st, %enoent : i64
    %keep = arith.ori %pos, %neg : i1
    %maxa = layout.constant @DNS_MAX_ADDRS
    %nst = arith.minsi %st, %maxa : i64
    %n = arith.select %pos, %nst, %c0 : i64
    // A cache insertion failure (-ENOMEM) only loses the caching; the
    // answer itself is still delivered.
    scf.if %keep {
      %now = llvm.call @monotonic_ns() : () -> i64
      %kind = arith.select %pos, %c0, %c1 : i64
      %cs = func.call @cache_store(%key, %h, %kind, %addr, %n, %ttl, %now) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    }
    %z = llvm.mlir.zero : !llvm.ptr
    %ap = arith.select %pos, %addr, %z : !llvm.ptr
    %stc = arith.select %pos, %n, %st : i64
    %cb = layout.load %r, @dns_req::@cb : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %r, @dns_req::@ctx : !llvm.ptr -> !llvm.ptr
    llvm.call %cb(%ctx, %stc, %ap, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %s = layout.load %r, @dns_req::@sock : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %s, %z : !llvm.ptr
    scf.if %hs {
      llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
      %fr = llvm.mlir.addressof @free : !llvm.ptr
      llvm.call @call_rcu(%fr, %r) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      llvm.call @free(%r) : (!llvm.ptr) -> ()
    }
    return
  }

  // ---- stream transports (TCP fallback, DoT) ----

  // Records a stream exchange's outcome on a record the caller owns
  // (state 2): a final status completes it; a server error (fail = true)
  // sends it back to UDP service with srv_err set so it moves to the next
  // server, err = status.  Wakes the resolver task.
  func.func private @stream_done(%r: !llvm.ptr, %status: i64, %fail: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = func.call @rlock(%r) : (!llvm.ptr) -> i64
    scf.if %fail {
      layout.store %c1, %r, @dns_req::@srv_err : i64, !llvm.ptr
      layout.store %status, %r, @dns_req::@err : i64, !llvm.ptr
      layout.store %c0, %r, @dns_req::@state : i64, !llvm.ptr
    } else {
      layout.store %status, %r, @dns_req::@status : i64, !llvm.ptr
      layout.store %c1, %r, @dns_req::@state : i64, !llvm.ptr
    }
    func.call @runlock(%r, %fl) : (!llvm.ptr, i64) -> ()
    %w = llvm.mlir.addressof @dns_wq : !llvm.ptr
    work.wake %w, %c0
    return
  }

  // Reads exactly n bytes through recv_fn(io, buf, cap): 0 | error
  // (-ECONNRESET when the stream ends first).
  func.func private @recv_full(%io: !llvm.ptr, %recv: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ereset = arith.constant -104 : i64
    %r:2 = scf.while (%got = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %short = arith.cmpi slt, %got, %n : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %more = arith.andi %short, %ok : i1
      scf.condition(%more) %got, %err : i64, i64
    } do {
    ^bb0(%g: i64, %e: i64):
      %p = llvm.getelementptr %buf[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %want = arith.subi %n, %g : i64
      %k = llvm.call %recv(%io, %p, %want) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
      %pos = arith.cmpi sgt, %k, %c0 : i64
      %eof = arith.cmpi eq, %k, %c0 : i64
      %ke = arith.select %eof, %ereset, %k : i64
      %g1 = arith.addi %g, %k : i64
      %gn = arith.select %pos, %g1, %g : i64
      %en = arith.select %pos, %c0, %ke : i64
      scf.yield %gn, %en : i64, i64
    }
    return %r#1 : i64
  }

  // Sends the queries of the non-null records of recs[0, n) as one write
  // of 2-byte-length-prefixed messages (RFC 1035 §4.2.2; pipelined, RFC
  // 7766 §6.2.1.1): 0 | the stream error | -ETIMEDOUT (short write) |
  // -ENOMEM.  The records belong to the caller (state 2).
  func.func private @stream_send(%io: !llvm.ptr, %send: !llvm.ptr, %recs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %etime = arith.constant -110 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tl = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %r = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %r, %z : !llvm.ptr
      %v = scf.if %has -> (i64) {
        %ql = layout.load %r, @dns_req::@qlen : !llvm.ptr -> i64
        %a1 = arith.addi %acc, %ql : i64
        %a2 = arith.addi %a1, %c2 : i64
        scf.yield %a2 : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %v : i64
    }
    %buf = llvm.call @alloc(%tl) : (i64) -> !llvm.ptr
    %nob = llvm.icmp "eq" %buf, %z : !llvm.ptr
    %res = scf.if %nob -> (i64) {
      scf.yield %enomem : i64
    } else {
      %end = scf.for %i = %c0 to %n step %c1 iter_args(%off = %c0) -> (i64) : i64 {
        %rp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %r = llvm.load %rp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %r, %z : !llvm.ptr
        %v = scf.if %has -> (i64) {
          %ql = layout.load %r, @dns_req::@qlen : !llvm.ptr -> i64
          %q = layout.addr %r, @dns_req::@query : !llvm.ptr
          %dst = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.call @be16_st(%dst, %ql) : (!llvm.ptr, i64) -> ()
          %bq = llvm.getelementptr %dst[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %cp = llvm.call @memcpy(%bq, %q, %ql) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %o1 = arith.addi %off, %ql : i64
          %o2 = arith.addi %o1, %c2 : i64
          scf.yield %o2 : i64
        } else {
          scf.yield %off : i64
        }
        scf.yield %v : i64
      }
      %sent = llvm.call %send(%io, %buf, %tl) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %serr = arith.cmpi slt, %sent, %c0 : i64
      %short = arith.cmpi ne, %sent, %tl : i64
      %e = arith.select %serr, %sent, %etime : i64
      %r = arith.select %short, %e, %c0 : i64
      scf.yield %r : i64
    }
    return %res : i64
  }

  // Reads one length-prefixed answer and completes the non-null record of
  // recs[0, n) it answers (ID and question name: matches), clearing that
  // entry: 0 | -EIO (no outstanding record matches) | -ENOMEM | the
  // stream error.  The status is dns_parse_response's into the record's
  // addresses and TTL (-EIO for an answer with TC set).  retry: a
  // non-final status (an error answer) sends the record back to UDP
  // service on the next server (TCP fallback) instead of completing it
  // (DoT: no clear-text fallback).
  func.func private @stream_answer(%io: !llvm.ptr, %recv: !llvm.ptr, %recs: !llvm.ptr, %n: i64, %retry: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %emsgsize = arith.constant -90 : i64
    %false = arith.constant false
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %lb = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %e1 = func.call @recv_full(%io, %recv, %lb, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e1bad = arith.cmpi ne, %e1, %c0 : i64
    cf.cond_br %e1bad, ^ret(%e1 : i64), ^body
  ^body:
    %ml = llvm.call @be16_ld(%lb) : (!llvm.ptr) -> i64
    %m = llvm.call @alloc(%ml) : (i64) -> !llvm.ptr
    %nom = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %nom, ^ret(%enomem : i64), ^read
  ^read:
    %e2 = func.call @recv_full(%io, %recv, %m, %ml) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e2bad = arith.cmpi ne, %e2, %c0 : i64
    cf.cond_br %e2bad, ^free(%e2 : i64), ^match
  ^match:
    %idx = scf.while (%i = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %n : i64
      %miss = scf.if %in -> (i1) {
        %rp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %r = llvm.load %rp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %r, %z : !llvm.ptr
        %mt = scf.if %has -> (i1) {
          // Over a stream any letter case answers (0x20 guards UDP).
          %x0 = func.call @matches(%m, %ml, %r) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %z0 = arith.constant 0 : i64
          %x = arith.cmpi ne, %x0, %z0 : i64
          scf.yield %x : i1
        } else {
          scf.yield %false : i1
        }
        %nm = arith.xori %mt, %true : i1
        scf.yield %nm : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%miss) %i : i64
    } do {
    ^bb0(%i1: i64):
      %i2 = arith.addi %i1, %c1 : i64
      scf.yield %i2 : i64
    }
    %found = arith.cmpi slt, %idx, %n : i64
    cf.cond_br %found, ^done, ^free(%eio : i64)
  ^done:
    %rp = llvm.getelementptr %recs[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %r = llvm.load %rp : !llvm.ptr -> !llvm.ptr
    %id = layout.load %r, @dns_req::@id : !llvm.ptr -> i64
    %qt = layout.load %r, @dns_req::@qtype : !llvm.ptr -> i64
    %ra = layout.addr %r, @dns_req::@addrs : !llvm.ptr
    %rt = layout.addr %r, @dns_req::@ttl : !llvm.ptr
    %maxa = layout.constant @DNS_MAX_ADDRS
    %ps = func.call @dns_parse_response(%m, %ml, %id, %qt, %ra, %maxa, %rt) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %tc = arith.cmpi eq, %ps, %emsgsize : i64
    %pr = arith.select %tc, %eio, %ps : i64
    %fin = func.call @final_answer(%pr) : (i64) -> i1
    %nfin = arith.xori %fin, %true : i1
    %fail = arith.andi %retry, %nfin : i1
    llvm.store %z, %rp : !llvm.ptr, !llvm.ptr
    func.call @stream_done(%r, %pr, %fail) : (!llvm.ptr, i64, i1) -> ()
    cf.br ^free(%c0 : i64)
  ^free(%fe: i64):
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    cf.br ^ret(%fe : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // A final answer status: addresses or NXDOMAIN / NODATA.
  func.func private @final_answer(%st: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %pos = arith.cmpi sgt, %st, %c0 : i64
    %neg = arith.cmpi eq, %st, %enoent : i64
    %f = arith.ori %pos, %neg : i1
    return %f : i1
  }

  // TCP fallback worker (detached I/O task) for a truncated UDP answer;
  // owns r (state 2) until stream_done.
  func.func private @dns_tcp_main(%r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %t5 = arith.constant 5000000000 : i64
    %true = arith.constant true
    %sa = layout.addr %r, @dns_req::@srv_addr : !llvm.ptr
    %port = layout.load %r, @dns_req::@port : !llvm.ptr -> i64
    %s = llvm.call @tcp_connect(%sa, %port, %t5) : (!llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %s, %c0 : i64
    scf.if %bad {
      func.call @stream_done(%r, %s, %true) : (!llvm.ptr, i64, i1) -> ()
    } else {
      %sp = llvm.inttoptr %s : i64 to !llvm.ptr
      %o1 = llvm.call @tcp_setopt(%sp, %c3, %t5) : (!llvm.ptr, i64, i64) -> i64
      %o2 = llvm.call @tcp_setopt(%sp, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %sf = work.fn_addr @tcp_tls_send
      %rf = work.fn_addr @tcp_tls_recv
      %recs = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %r, %recs : !llvm.ptr, !llvm.ptr
      %e = func.call @stream_send(%sp, %sf, %recs, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %sent = arith.cmpi eq, %e, %c0 : i64
      %e2 = scf.if %sent -> (i64) {
        %a = func.call @stream_answer(%sp, %rf, %recs, %c1, %true) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> i64
        scf.yield %a : i64
      } else {
        scf.yield %e : i64
      }
      llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
      // Not answered (stream error, or an answer to another query): the
      // next server.
      %open = arith.cmpi ne, %e2, %c0 : i64
      scf.if %open {
        func.call @stream_done(%r, %e2, %true) : (!llvm.ptr, i64, i1) -> ()
      }
    }
    return %c0 : i64
  }

  // Starts the TCP fallback worker for a claimed record (state 2); without
  // memory the record goes to the next server with -ENOMEM.
  func.func private @start_tcp(%r: !llvm.ptr) {
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @dns_tcp_main(%r) io
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
      func.call @stream_done(%r, %enomem, %true) : (!llvm.ptr, i64, i1) -> ()
    } else {
      llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // Works through every record needing attention; returns the earliest
  // retransmission deadline of a UDP query, -1 when there is none.
  func.func private @dns_pass() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    scf.while : () -> () {
      %now = llvm.call @monotonic_ns() : () -> i64
      %p:2 = func.call @pick(%now) : (i64) -> (!llvm.ptr, i64)
      %got = llvm.icmp "ne" %p#0, %z : !llvm.ptr
      scf.if %got {
        %cpl = arith.cmpi eq, %p#1, %c1 : i64
        %trunc = arith.cmpi eq, %p#1, %c4 : i64
        scf.if %cpl {
          func.call @deliver(%p#0) : (!llvm.ptr) -> ()
        } else {
          scf.if %trunc {
            func.call @start_tcp(%p#0) : (!llvm.ptr) -> ()
          } else {
            func.call @service(%p#0, %now) : (!llvm.ptr, i64) -> ()
          }
        }
      }
      scf.condition(%got)
    } do {
      scf.yield
    }
    %lk = llvm.mlir.addressof @dns_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @dns_head : !llvm.ptr
    %head = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %w:2 = scf.while (%cu = %head, %best = %cm1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %nn = llvm.icmp "ne" %cu, %z : !llvm.ptr
      scf.condition(%nn) %cu, %best : !llvm.ptr, i64
    } do {
    ^bb0(%cu2: !llvm.ptr, %b2: i64):
      %rf = func.call @rlock(%cu2) : (!llvm.ptr) -> i64
      %st = layout.load %cu2, @dns_req::@state : !llvm.ptr -> i64
      %dl = layout.load %cu2, @dns_req::@deadline : !llvm.ptr -> i64
      func.call @runlock(%cu2, %rf) : (!llvm.ptr, i64) -> ()
      %udp = arith.cmpi eq, %st, %c0 : i64
      %first = arith.cmpi slt, %b2, %c0 : i64
      %less = arith.cmpi slt, %dl, %b2 : i64
      %better = arith.ori %first, %less : i1
      %take = arith.andi %udp, %better : i1
      %nb = arith.select %take, %dl, %b2 : i64
      %nx = layout.load %cu2, @dns_req::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %nb : !llvm.ptr, i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %w#1 : i64
  }

  // Resolver task (I/O class): never exits.
  func.func private @dns_main(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %w = llvm.mlir.addressof @dns_wq : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %nd = func.call @dns_pass() : () -> i64
      %idle = arith.cmpi slt, %nd, %c0 : i64
      scf.if %idle {
        %v = work.wait %w
      } else {
        %b = llvm.call @net_timed_wait(%w, %nd) : (!llvm.ptr, i64) -> i1
      }
      scf.condition(%true)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // Whether msg answers the query of r: ID and question name (the
  // question type and class are checked by dns_parse_response).
  // Letters (A-Z, a-z) of q[12, end) get a random case (DNS 0x20,
  // draft-vixie-dnsext-dns0x20: about one bit of entropy per letter on
  // top of the 16-bit ID and the random port, RFC 5452 §9.3).  Label
  // lengths are at most 63, below 'A', so the bytes need no parsing.
  func.func private @caps_mix(%q: !llvm.ptr, %end: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %r0 = llvm.call @rng_u64() : () -> i64
    %fin = scf.for %i = %c12 to %end step %c1 iter_args(%bits = %r0) -> (i64) : i64 {
      %k = arith.subi %i, %c12 : i64
      %km = arith.andi %k, %c63 : i64
      %fresh = arith.cmpi eq, %km, %c0 : i64
      %nz = arith.cmpi ne, %k, %c0 : i64
      %refill = arith.andi %fresh, %nz : i1
      %b = scf.if %refill -> (i64) {
        %r = llvm.call @rng_u64() : () -> i64
        scf.yield %r : i64
      } else {
        scf.yield %bits : i64
      }
      %c = func.call @ldb(%q, %i) : (!llvm.ptr, i64) -> i64
      %lc = func.call @lower(%c) : (i64) -> i64
      %lo = arith.constant 97 : i64
      %hi = arith.constant 122 : i64
      %ge = arith.cmpi uge, %lc, %lo : i64
      %le = arith.cmpi ule, %lc, %hi : i64
      %letter = arith.andi %ge, %le : i1
      scf.if %letter {
        %bit = arith.andi %b, %c1 : i64
        %up = arith.cmpi ne, %bit, %c0 : i64
        %uc = arith.subi %lc, %c32 : i64
        %v = arith.select %up, %uc, %lc : i64
        func.call @stb(%q, %i, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      %b1 = arith.shrui %b, %c1 : i64
      scf.yield %b1 : i64
    }
    return
  }

  // The fallback for a server that does not echo the case: q[12, end)
  // in lower case.
  func.func private @caps_lower(%q: !llvm.ptr, %end: i64) {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    scf.for %i = %c12 to %end step %c1 : i64 {
      %c = func.call @ldb(%q, %i) : (!llvm.ptr, i64) -> i64
      %lc = func.call @lower(%c) : (i64) -> i64
      func.call @stb(%q, %i, %lc) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Whether m answers r's query: 0 no; 1 yes (same ID and question name;
  // with DNS 0x20 the name byte for byte); 2 the same question in another
  // letter case (rec's lock held).
  func.func private @matches(%m: !llvm.ptr, %len: i64, %r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %big = arith.cmpi sge, %len, %c12 : i64
    %ok = scf.if %big -> (i64) {
      %hid = llvm.call @be16_ld(%m) : (!llvm.ptr) -> i64
      %id = layout.load %r, @dns_req::@id : !llvm.ptr -> i64
      %ideq = arith.cmpi eq, %hid, %id : i64
      %ok2 = scf.if %ideq -> (i64) {
        %q = layout.addr %r, @dns_req::@query : !llvm.ptr
        %ql = layout.load %r, @dns_req::@qlen : !llvm.ptr -> i64
        %c = func.call @name_cmp(%m, %len, %c12, %q, %ql, %c12) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
        %e = arith.cmpi eq, %c, %c1 : i64
        %cp = layout.load %r, @dns_req::@caps : !llvm.ptr -> i32
        %z32 = arith.constant 0 : i32
        %caps = arith.cmpi ne, %cp, %z32 : i32
        %chk = arith.andi %e, %caps : i1
        %res = scf.if %chk -> (i64) {
          // The question is never compressed: compare its bytes.
          %qe = func.call @skip_name(%q, %ql, %c12) : (!llvm.ptr, i64, i64) -> i64
          %wf = arith.cmpi sgt, %qe, %c12 : i64
          %wl = arith.cmpi sle, %qe, %len : i64
          %fits = arith.andi %wf, %wl : i1
          %same = scf.if %fits -> (i1) {
            %n = arith.subi %qe, %c12 : i64
            %a = llvm.getelementptr %m[12] : (!llvm.ptr) -> !llvm.ptr, i8
            %b = llvm.getelementptr %q[12] : (!llvm.ptr) -> !llvm.ptr, i8
            %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
            %eq = arith.cmpi eq, %d, %z32 : i32
            scf.yield %eq : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          %v = arith.select %same, %c1, %c2 : i64
          scf.yield %v : i64
        } else {
          %v = arith.select %e, %c1, %c0 : i64
          scf.yield %v : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %ok2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %ok : i64
  }

  // Whether a datagram from from:port can answer rec's query: an open UDP
  // exchange already sent to that server with no error recorded (rec's
  // lock held).
  func.func private @sent_ok(%rec: !llvm.ptr, %from: !llvm.ptr, %port: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %st = layout.load %rec, @dns_req::@state : !llvm.ptr -> i64
    %se = layout.load %rec, @dns_req::@srv_err : !llvm.ptr -> i64
    %srv = layout.load %rec, @dns_req::@server : !llvm.ptr -> i64
    %act = arith.cmpi eq, %st, %c0 : i64
    %clean = arith.cmpi eq, %se, %c0 : i64
    %sent = arith.cmpi sge, %srv, %c0 : i64
    %sport = layout.load %rec, @dns_req::@port : !llvm.ptr -> i64
    %psrv = arith.cmpi eq, %port, %sport : i64
    %sa = layout.addr %rec, @dns_req::@srv_addr : !llvm.ptr
    %same = llvm.call @ipa_eq(%from, %sa) : (!llvm.ptr, !llvm.ptr) -> i1
    %a1 = arith.andi %act, %clean : i1
    %a2 = arith.andi %a1, %sent : i1
    %a3 = arith.andi %a2, %psrv : i1
    %a4 = arith.andi %a3, %same : i1
    return %a4 : i1
  }

  // ICMP error callback of a query socket (ctx = its record): the server
  // is unreachable; the resolver task moves on to the next one with this
  // error.
  func.func private @dns_err(%rec: !llvm.ptr, %s: !llvm.ptr, %err: i64, %to: !llvm.ptr, %port: i64, %info: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = func.call @rlock(%rec) : (!llvm.ptr) -> i64
    %found = func.call @sent_ok(%rec, %to, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    scf.if %found {
      layout.store %c1, %rec, @dns_req::@srv_err : i64, !llvm.ptr
      layout.store %err, %rec, @dns_req::@err : i64, !llvm.ptr
    }
    func.call @runlock(%rec, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %found {
      %w = llvm.mlir.addressof @dns_wq : !llvm.ptr
      work.wake %w, %c0
    }
    return
  }

  // UDP receive callback (RX task; ctx = the query's record): records the
  // outcome of a datagram answering the query (a truncated answer asks for
  // the TCP fallback) and wakes the resolver.
  func.func private @dns_rx(%rec: !llvm.ptr, %s: !llvm.ptr, %data: !llvm.ptr, %len: i64, %from: !llvm.ptr, %port: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %eio = arith.constant -5 : i64
    %emsgsize = arith.constant -90 : i64
    %false = arith.constant false
    %fl = func.call @rlock(%rec) : (!llvm.ptr) -> i64
    %found = func.call @sent_ok(%rec, %from, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %wake = scf.if %found -> (i1) {
      %mk = func.call @matches(%data, %len, %rec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %mt = arith.cmpi eq, %mk, %c1 : i64
      // The question came back in another case: the server (or a
      // forwarder) does not preserve it, or the answer is forged.  Like
      // Unbound's caps fallback, ask again at once in lower case without
      // the check; this datagram is not used.
      %c2m = arith.constant 2 : i64
      %miss = arith.cmpi eq, %mk, %c2m : i64
      scf.if %miss {
        %z32 = arith.constant 0 : i32
        layout.store %z32, %rec, @dns_req::@caps : i32, !llvm.ptr
        %q = layout.addr %rec, @dns_req::@query : !llvm.ptr
        %ql = layout.load %rec, @dns_req::@qlen : !llvm.ptr -> i64
        %c12 = arith.constant 12 : i64
        %qe = func.call @skip_name(%q, %ql, %c12) : (!llvm.ptr, i64, i64) -> i64
        func.call @caps_lower(%q, %qe) : (!llvm.ptr, i64) -> ()
        layout.store %c0, %rec, @dns_req::@deadline : i64, !llvm.ptr
      }
      scf.if %mt {
        %id = layout.load %rec, @dns_req::@id : !llvm.ptr -> i64
        %qt = layout.load %rec, @dns_req::@qtype : !llvm.ptr -> i64
        %ra = layout.addr %rec, @dns_req::@addrs : !llvm.ptr
        %rt = layout.addr %rec, @dns_req::@ttl : !llvm.ptr
        %maxa = layout.constant @DNS_MAX_ADDRS
        %ps = func.call @dns_parse_response(%data, %len, %id, %qt, %ra, %maxa, %rt) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %isio = arith.cmpi eq, %ps, %eio : i64
        %istc = arith.cmpi eq, %ps, %emsgsize : i64
        scf.if %isio {
          layout.store %c1, %rec, @dns_req::@srv_err : i64, !llvm.ptr
          layout.store %eio, %rec, @dns_req::@err : i64, !llvm.ptr
        } else {
          scf.if %istc {
            layout.store %c4, %rec, @dns_req::@state : i64, !llvm.ptr
          } else {
            layout.store %ps, %rec, @dns_req::@status : i64, !llvm.ptr
            layout.store %c1, %rec, @dns_req::@state : i64, !llvm.ptr
          }
        }
      }
      %wk = arith.ori %mt, %miss : i1
      scf.yield %wk : i1
    } else {
      scf.yield %false : i1
    }
    func.call @runlock(%rec, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %wake {
      %w = llvm.mlir.addressof @dns_wq : !llvm.ptr
      work.wake %w, %c0
    }
    return
  }

  // Spawns a never-exiting I/O task once (flag g: 0 not yet, 1 spawned).
  // 0 | -ENOMEM.
  func.func private @ensure(%g: !llvm.ptr, %dot: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %x = llvm.cmpxchg %g, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    %r = scf.if %won -> (i64) {
      %z = llvm.mlir.zero : !llvm.ptr
      %t = scf.if %dot -> (!llvm.ptr) {
        %t1 = work.spawn @dot_main(%z) io
        scf.yield %t1 : !llvm.ptr
      } else {
        %t2 = work.spawn @dns_main(%z) io
        scf.yield %t2 : !llvm.ptr
      }
      %fail = llvm.icmp "eq" %t, %z : !llvm.ptr
      %r2 = scf.if %fail -> (i64) {
        llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %enomem : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // ---- DNS over TLS ----

  func.func @dns_set_tls(%addr: !llvm.ptr, %port: i64, %name: !llvm.ptr, %nlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %off = llvm.icmp "eq" %addr, %z : !llvm.ptr
    %plo = arith.cmpi slt, %port, %c1 : i64
    %phi = arith.cmpi sgt, %port, %c65535 : i64
    %nneg = arith.cmpi slt, %nlen, %c0 : i64
    %nbig = arith.cmpi sgt, %nlen, %c255 : i64
    %b1 = arith.ori %plo, %phi : i1
    %b2 = arith.ori %nneg, %nbig : i1
    %b3 = arith.ori %b1, %b2 : i1
    %true = arith.constant true
    %on = arith.xori %off, %true : i1
    %bad = arith.andi %on, %b3 : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %cfg = llvm.mlir.addressof @dns_tls : !llvm.ptr
      %lk = llvm.mlir.addressof @dns_cfg_lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      scf.if %off {
        layout.store %c0, %cfg, @dns_tls_cfg::@mode : i64, !llvm.ptr
      } else {
        %strict = arith.cmpi sgt, %nlen, %c0 : i64
        %mode = arith.select %strict, %c2, %c1 : i64
        layout.store %mode, %cfg, @dns_tls_cfg::@mode : i64, !llvm.ptr
        %ca = layout.addr %cfg, @dns_tls_cfg::@addr : !llvm.ptr
        llvm.call @ipa_copy(%ca, %addr) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %port, %cfg, @dns_tls_cfg::@port : i64, !llvm.ptr
        layout.store %nlen, %cfg, @dns_tls_cfg::@name_len : i64, !llvm.ptr
        %cn = layout.addr %cfg, @dns_tls_cfg::@name : !llvm.ptr
        %cp = llvm.call @memcpy(%cn, %name, %nlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %gp = llvm.mlir.addressof @dns_tls_gen : !llvm.ptr
      %gen = llvm.load %gp : !llvm.ptr -> i64
      %gen1 = arith.addi %gen, %c1 : i64
      llvm.store %gen1, %gp : i64, !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      // The DoT task drops a connection made for the old setting.
      %w = llvm.mlir.addressof @dot_wq : !llvm.ptr
      work.wake %w, %c0
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @dns_get_tls(%out: !llvm.ptr, %port_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cfg = llvm.mlir.addressof @dns_tls : !llvm.ptr
    %lk = llvm.mlir.addressof @dns_cfg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %mode = layout.load %cfg, @dns_tls_cfg::@mode : !llvm.ptr -> i64
    %on = arith.cmpi sgt, %mode, %c0 : i64
    %ho = llvm.icmp "ne" %out, %z : !llvm.ptr
    %hp = llvm.icmp "ne" %port_out, %z : !llvm.ptr
    %wa = arith.andi %on, %ho : i1
    %wp = arith.andi %on, %hp : i1
    scf.if %wa {
      %ca = layout.addr %cfg, @dns_tls_cfg::@addr : !llvm.ptr
      llvm.call @ipa_copy(%out, %ca) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    scf.if %wp {
      %p = layout.load %cfg, @dns_tls_cfg::@port : !llvm.ptr -> i64
      llvm.store %p, %port_out : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %mode : i64
  }

  // Closes the DoT connection, if any (close_notify first).
  func.func private @dot_close(%d: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %conn = layout.load %d, @dns_dot::@conn : !llvm.ptr -> !llvm.ptr
    %open = llvm.icmp "ne" %conn, %z : !llvm.ptr
    scf.if %open {
      %cl = llvm.call @tls_close(%conn) : (!llvm.ptr) -> i64
      llvm.call @tls_conn_free(%conn) : (!llvm.ptr) -> ()
      %s = layout.load %d, @dns_dot::@sock : !llvm.ptr -> !llvm.ptr
      llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
      %cfg = layout.load %d, @dns_dot::@cfg : !llvm.ptr -> !llvm.ptr
      llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
      layout.store %z, %d, @dns_dot::@conn : !llvm.ptr, !llvm.ptr
      layout.store %z, %d, @dns_dot::@sock : !llvm.ptr, !llvm.ptr
      layout.store %z, %d, @dns_dot::@cfg : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Opens the DoT connection for the current setting: TCP (5 s), TLS 1.3
  // handshake with the profile's checks.  0 | error | -ENETUNREACH (DoT
  // turned off meanwhile).
  func.func private @dot_open(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %t5 = arith.constant 5000000000 : i64
    %enomem = arith.constant -12 : i64
    %enet = arith.constant -101 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %a = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %nm = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %cfgg = llvm.mlir.addressof @dns_tls : !llvm.ptr
    %lk = llvm.mlir.addressof @dns_cfg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %mode = layout.load %cfgg, @dns_tls_cfg::@mode : !llvm.ptr -> i64
    %ca = layout.addr %cfgg, @dns_tls_cfg::@addr : !llvm.ptr
    llvm.call @ipa_copy(%a, %ca) : (!llvm.ptr, !llvm.ptr) -> ()
    %port = layout.load %cfgg, @dns_tls_cfg::@port : !llvm.ptr -> i64
    %nl = layout.load %cfgg, @dns_tls_cfg::@name_len : !llvm.ptr -> i64
    %cn = layout.addr %cfgg, @dns_tls_cfg::@name : !llvm.ptr
    %cp = llvm.call @memcpy(%nm, %cn, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %gp = llvm.mlir.addressof @dns_tls_gen : !llvm.ptr
    %gen = llvm.load %gp : !llvm.ptr -> i64
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %off = arith.cmpi eq, %mode, %c0 : i64
    cf.cond_br %off, ^ret(%enet : i64), ^connect
  ^connect:
    %s = llvm.call @tcp_connect(%a, %port, %t5) : (!llvm.ptr, i64, i64) -> i64
    %sbad = arith.cmpi slt, %s, %c0 : i64
    cf.cond_br %sbad, ^ret(%s : i64), ^tls
  ^tls:
    %sp = llvm.inttoptr %s : i64 to !llvm.ptr
    %o1 = llvm.call @tcp_setopt(%sp, %c3, %t5) : (!llvm.ptr, i64, i64) -> i64
    %o2 = llvm.call @tcp_setopt(%sp, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %tc = llvm.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    %tcn = llvm.icmp "eq" %tc, %z : !llvm.ptr
    cf.cond_br %tcn, ^nocfg, ^profile
  ^nocfg:
    llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^profile:
    %strict = arith.cmpi eq, %mode, %c2 : i64
    scf.if %strict {
      %sn = llvm.call @tls_config_set_server_name(%tc, %nm, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    } else {
      llvm.call @tls_config_set_verify(%tc, %c0) : (!llvm.ptr, i64) -> ()
    }
    %sf = work.fn_addr @tcp_tls_send
    %rf = work.fn_addr @tcp_tls_recv
    %conn = llvm.call @tls_conn_new(%tc, %sp, %sf, %rf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cnull = llvm.icmp "eq" %conn, %z : !llvm.ptr
    cf.cond_br %cnull, ^undo(%enomem : i64), ^handshake
  ^handshake:
    %h = llvm.call @tls_handshake(%conn) : (!llvm.ptr) -> i64
    %hbad = arith.cmpi slt, %h, %c0 : i64
    cf.cond_br %hbad, ^hsfail(%h : i64), ^up
  ^hsfail(%he: i64):
    llvm.call @tls_conn_free(%conn) : (!llvm.ptr) -> ()
    cf.br ^undo(%he : i64)
  ^undo(%e: i64):
    llvm.call @tls_config_free(%tc) : (!llvm.ptr) -> ()
    llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^up:
    layout.store %conn, %d, @dns_dot::@conn : !llvm.ptr, !llvm.ptr
    layout.store %sp, %d, @dns_dot::@sock : !llvm.ptr, !llvm.ptr
    layout.store %tc, %d, @dns_dot::@cfg : !llvm.ptr, !llvm.ptr
    layout.store %gen, %d, @dns_dot::@gen : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Outstanding claimed records recs[0, n) (null: answered): how many.
  func.func private @dot_left(%recs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %r = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %r, %z : !llvm.ptr
      %hi = arith.extui %has : i1 to i64
      %a = arith.addi %acc, %hi : i64
      scf.yield %a : i64
    }
    return %k : i64
  }

  // Reads answers on conn until every outstanding record is answered:
  // 0 | the first stream_answer error.
  func.func private @dot_answers(%conn: !llvm.ptr, %sr: !llvm.ptr, %recs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %left0 = func.call @dot_left(%recs, %n) : (!llvm.ptr, i64) -> i64
    %r:2 = scf.while (%left = %left0, %e = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sgt, %left, %c0 : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %left, %e : i64, i64
    } do {
    ^bb0(%l: i64, %e0: i64):
      %a = func.call @stream_answer(%conn, %sr, %recs, %n, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> i64
      %got = arith.cmpi eq, %a, %c0 : i64
      %l1 = arith.subi %l, %c1 : i64
      %l2 = arith.select %got, %l1, %l : i64
      scf.yield %l2, %a : i64, i64
    }
    return %r#1 : i64
  }

  // Runs the claimed records recs[0, n) over the DoT connection: one
  // pipelined write, then the answers in any order, each completing its
  // record as it arrives.  A failure (open, write, read, an answer that
  // matches no outstanding query) closes the connection; the records still
  // outstanding are sent again once on a new connection when the failed
  // one had been reused, else complete with the error.
  func.func private @dot_run(%d: !llvm.ptr, %recs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %gp = llvm.mlir.addressof @dns_tls_gen : !llvm.ptr
    %gen = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %cgen = layout.load %d, @dns_dot::@gen : !llvm.ptr -> i64
    %stale = arith.cmpi ne, %gen, %cgen : i64
    scf.if %stale {
      func.call @dot_close(%d) : (!llvm.ptr) -> ()
    }
    %sw = work.fn_addr @tls_write
    %sr = work.fn_addr @tls_read
    // (attempt, status, done): attempt 0 may reuse the open connection,
    // attempt 1 runs only when attempt 0 failed on a reused one.
    %res:3 = scf.while (%k = %c0, %st = %c0, %done = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %lt = arith.cmpi slt, %k, %c2 : i64
      %open = arith.cmpi eq, %done, %c0 : i64
      %more = arith.andi %lt, %open : i1
      scf.condition(%more) %k, %st, %done : i64, i64, i64
    } do {
    ^bb0(%k0: i64, %st0: i64, %d0: i64):
      %conn0 = layout.load %d, @dns_dot::@conn : !llvm.ptr -> !llvm.ptr
      %reused = llvm.icmp "ne" %conn0, %z : !llvm.ptr
      %oe = scf.if %reused -> (i64) {
        scf.yield %c0 : i64
      } else {
        %e = func.call @dot_open(%d) : (!llvm.ptr) -> i64
        scf.yield %e : i64
      }
      %obad = arith.cmpi ne, %oe, %c0 : i64
      %k1 = arith.addi %k0, %c1 : i64
      %o:3 = scf.if %obad -> (i64, i64, i64) {
        scf.yield %k1, %oe, %c1 : i64, i64, i64
      } else {
        %conn = layout.load %d, @dns_dot::@conn : !llvm.ptr -> !llvm.ptr
        %e = func.call @stream_send(%conn, %sw, %recs, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %sent = arith.cmpi eq, %e, %c0 : i64
        %e2 = scf.if %sent -> (i64) {
          %a = func.call @dot_answers(%conn, %sr, %recs, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %a : i64
        } else {
          scf.yield %e : i64
        }
        %terr = arith.cmpi ne, %e2, %c0 : i64
        %p:3 = scf.if %terr -> (i64, i64, i64) {
          func.call @dot_close(%d) : (!llvm.ptr) -> ()
          %again = arith.select %reused, %c0, %c1 : i64
          scf.yield %k1, %e2, %again : i64, i64, i64
        } else {
          %now = llvm.call @monotonic_ns() : () -> i64
          layout.store %now, %d, @dns_dot::@last : i64, !llvm.ptr
          scf.yield %k1, %c0, %c1 : i64, i64, i64
        }
        scf.yield %p#0, %p#1, %p#2 : i64, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
    }
    // Whatever is still outstanding fails with the last error.
    scf.for %i = %c0 to %n step %c1 : i64 {
      %rp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %r = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %r, %z : !llvm.ptr
      scf.if %has {
        func.call @stream_done(%r, %res#1, %false) : (!llvm.ptr, i64, i1) -> ()
      }
    }
    return
  }

  // Claims up to DOT_PIPE queued DoT records (state 3 -> 2) into recs, in
  // list order, with pairwise distinct IDs (RFC 7766 §7: unique among a
  // connection's outstanding queries; a record whose ID a claimed one has
  // waits for the next round): how many.
  func.func private @dot_claim(%recs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %pipe = layout.constant @DOT_PIPE
    %lk = llvm.mlir.addressof @dns_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @dns_head : !llvm.ptr
    %head = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %w:2 = scf.while (%cu = %head, %k = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %nn = llvm.icmp "ne" %cu, %z : !llvm.ptr
      %room = arith.cmpi slt, %k, %pipe : i64
      %go = arith.andi %nn, %room : i1
      scf.condition(%go) %cu, %k : !llvm.ptr, i64
    } do {
    ^bb0(%cu2: !llvm.ptr, %k2: i64):
      %rf = func.call @rlock(%cu2) : (!llvm.ptr) -> i64
      %st = layout.load %cu2, @dns_req::@state : !llvm.ptr -> i64
      %queued = arith.cmpi eq, %st, %c3 : i64
      %id = layout.load %cu2, @dns_req::@id : !llvm.ptr -> i64
      %dup = scf.for %j = %c0 to %k2 step %c1 iter_args(%dd = %false) -> (i1) : i64 {
        %jp = llvm.getelementptr %recs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %jr = llvm.load %jp : !llvm.ptr -> !llvm.ptr
        %jid = layout.load %jr, @dns_req::@id : !llvm.ptr -> i64
        %same = arith.cmpi eq, %jid, %id : i64
        %d2 = arith.ori %dd, %same : i1
        scf.yield %d2 : i1
      }
      %fresh = arith.xori %dup, %true : i1
      %take = arith.andi %queued, %fresh : i1
      scf.if %take {
        layout.store %c2, %cu2, @dns_req::@state : i64, !llvm.ptr
        %kp = llvm.getelementptr %recs[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %cu2, %kp : !llvm.ptr, !llvm.ptr
      }
      func.call @runlock(%cu2, %rf) : (!llvm.ptr, i64) -> ()
      %ti = arith.extui %take : i1 to i64
      %k3 = arith.addi %k2, %ti : i64
      %nx = layout.load %cu2, @dns_req::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %k3 : !llvm.ptr, i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %w#1 : i64
  }

  // DoT task (I/O class): serves queued queries over one connection in
  // pipelined rounds, closes it after 10 s without queries; never exits.
  func.func private @dot_main(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %idle = arith.constant 10000000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %w = llvm.mlir.addressof @dot_wq : !llvm.ptr
    %d = llvm.mlir.addressof @dot_conn : !llvm.ptr
    %pipe = layout.constant @DOT_PIPE
    %recs = llvm.alloca %pipe x !llvm.ptr : (i64) -> !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %n = func.call @dot_claim(%recs) : (!llvm.ptr) -> i64
      %got = arith.cmpi sgt, %n, %c0 : i64
      scf.if %got {
        func.call @dot_run(%d, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        %conn = layout.load %d, @dns_dot::@conn : !llvm.ptr -> !llvm.ptr
        %open = llvm.icmp "ne" %conn, %z : !llvm.ptr
        scf.if %open {
          %last = layout.load %d, @dns_dot::@last : !llvm.ptr -> i64
          %dl = arith.addi %last, %idle : i64
          %woke = llvm.call @net_timed_wait(%w, %dl) : (!llvm.ptr, i64) -> i1
          %now = llvm.call @monotonic_ns() : () -> i64
          %expired = arith.cmpi sge, %now, %dl : i64
          %gp = llvm.mlir.addressof @dns_tls_gen : !llvm.ptr
          %gen = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %cgen = layout.load %d, @dns_dot::@gen : !llvm.ptr -> i64
          %stale = arith.cmpi ne, %gen, %cgen : i64
          %drop = arith.ori %expired, %stale : i1
          scf.if %drop {
            func.call @dot_close(%d) : (!llvm.ptr) -> ()
          }
        } else {
          %v = work.wait %w
        }
      }
      scf.condition(%true)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // ---- queries ----

  // Links a filled record into the pending list; wake: wakes its task (a
  // caller queuing several wakes once after the last).
  func.func private @enqueue(%rec: !llvm.ptr, %dot: i1, %wake: i1) {
    %c0 = arith.constant 0 : i64
    %lk = llvm.mlir.addressof @dns_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @dns_head : !llvm.ptr
    %head = llvm.load %g : !llvm.ptr -> !llvm.ptr
    layout.store %head, %rec, @dns_req::@next : !llvm.ptr, !llvm.ptr
    llvm.store %rec, %g : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %wake {
      scf.if %dot {
        %w = llvm.mlir.addressof @dot_wq : !llvm.ptr
        work.wake %w, %c0
      } else {
        %w = llvm.mlir.addressof @dns_wq : !llvm.ptr
        work.wake %w, %c0
      }
    }
    return
  }

  // Copies the DoT server into rec when DoT is on: 1 on, 0 off.
  func.func private @tls_target(%rec: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cfg = llvm.mlir.addressof @dns_tls : !llvm.ptr
    %lk = llvm.mlir.addressof @dns_cfg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %mode = layout.load %cfg, @dns_tls_cfg::@mode : !llvm.ptr -> i64
    %on = arith.cmpi ne, %mode, %c0 : i64
    scf.if %on {
      %ca = layout.addr %cfg, @dns_tls_cfg::@addr : !llvm.ptr
      %ra = layout.addr %rec, @dns_req::@srv_addr : !llvm.ptr
      llvm.call @ipa_copy(%ra, %ca) : (!llvm.ptr, !llvm.ptr) -> ()
      %p = layout.load %cfg, @dns_tls_cfg::@port : !llvm.ptr -> i64
      layout.store %p, %rec, @dns_req::@port : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %on : i1
  }

  // UDP transport of a new record: socket bound to an ephemeral port with
  // the receive callback, resolver task running.  0 | error (nothing kept).
  func.func private @udp_setup(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    %nosock = llvm.icmp "eq" %s, %z : !llvm.ptr
    %r = scf.if %nosock -> (i64) {
      scf.yield %enomem : i64
    } else {
      %b = llvm.call @udp_bind(%s, %z, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %dnscls = layout.constant @TXC_DNS
      %dnsc = llvm.call @udp_set_class(%s, %dnscls) : (!llvm.ptr, i64) -> i64
      %bbad = arith.cmpi slt, %b, %c0 : i64
      %tsk = scf.if %bbad -> (i64) {
        scf.yield %b : i64
      } else {
        %g = llvm.mlir.addressof @dns_task : !llvm.ptr
        %e = func.call @ensure(%g, %false) : (!llvm.ptr, i1) -> i64
        scf.yield %e : i64
      }
      %fail = arith.cmpi slt, %tsk, %c0 : i64
      scf.if %fail {
        llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
      } else {
        %fp = work.fn_addr @dns_rx
        llvm.call @udp_set_callback(%s, %fp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %ep = work.fn_addr @dns_err
        llvm.call @udp_set_err_callback(%s, %ep, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        layout.store %s, %rec, @dns_req::@sock : !llvm.ptr, !llvm.ptr
      }
      scf.yield %tsk : i64
    }
    return %r : i64
  }

  // A cache miss: a new pending record over DoT or UDP.
  func.func private @query_new(%name: !llvm.ptr, %namelen: i64, %qtype: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr, %key: i64, %hash: i64, %wake: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %c16b = arith.constant 65535 : i64
    %c12q = arith.constant 12 : i64
    %enomem = arith.constant -12 : i64
    %enet = arith.constant -101 : i64
    %etime = arith.constant -110 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @dns_req
    %rec = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %nomem = llvm.icmp "eq" %rec, %z : !llvm.ptr
    cf.cond_br %nomem, ^ret(%enomem : i64), ^build
  ^build:
    %rnd = llvm.call @rng_u64() : () -> i64
    %id = arith.andi %rnd, %c16b : i64
    %q = layout.addr %rec, @dns_req::@query : !llvm.ptr
    %qcap = arith.constant 288 : i64
    %ql = func.call @dns_build_query(%q, %qcap, %id, %name, %namelen, %qtype) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %qbad = arith.cmpi slt, %ql, %c0 : i64
    cf.cond_br %qbad, ^drop(%ql : i64), ^fill
  ^fill:
    layout.store %cb, %rec, @dns_req::@cb : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %rec, @dns_req::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %id, %rec, @dns_req::@id : i64, !llvm.ptr
    layout.store %qtype, %rec, @dns_req::@qtype : i64, !llvm.ptr
    layout.store %key, %rec, @dns_req::@key : i64, !llvm.ptr
    layout.store %hash, %rec, @dns_req::@hash : i64, !llvm.ptr
    layout.store %ql, %rec, @dns_req::@qlen : i64, !llvm.ptr
    layout.store %etime, %rec, @dns_req::@err : i64, !llvm.ptr
    %dot = func.call @tls_target(%rec) : (!llvm.ptr) -> i1
    cf.cond_br %dot, ^dot, ^udp
  ^dot:
    // The DoT task runs the exchange, the resolver task delivers.
    %gd = llvm.mlir.addressof @dot_task : !llvm.ptr
    %ed = func.call @ensure(%gd, %true) : (!llvm.ptr, i1) -> i64
    %gr = llvm.mlir.addressof @dns_task : !llvm.ptr
    %false0 = arith.constant false
    %er = func.call @ensure(%gr, %false0) : (!llvm.ptr, i1) -> i64
    %ee = arith.minsi %ed, %er : i64
    %edbad = arith.cmpi slt, %ee, %c0 : i64
    cf.cond_br %edbad, ^drop(%ee : i64), ^dotgo
  ^dotgo:
    layout.store %c1, %rec, @dns_req::@tls : i64, !llvm.ptr
    layout.store %c3, %rec, @dns_req::@state : i64, !llvm.ptr
    func.call @enqueue(%rec, %true, %wake) : (!llvm.ptr, i1, i1) -> ()
    cf.br ^ret(%c0 : i64)
  ^udp:
    %dsz = layout.size @dns_server
    %tmp = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %si = func.call @next_server(%c0, %tmp) : (i64, !llvm.ptr) -> i64
    %nosrv = arith.cmpi sge, %si, %c4 : i64
    cf.cond_br %nosrv, ^drop(%enet : i64), ^sock
  ^sock:
    %us = func.call @udp_setup(%rec) : (!llvm.ptr) -> i64
    %usbad = arith.cmpi slt, %us, %c0 : i64
    cf.cond_br %usbad, ^drop(%us : i64), ^udpgo
  ^udpgo:
    // DNS 0x20: random letter case in the question name (UDP only).
    %qe = func.call @skip_name(%q, %ql, %c12q) : (!llvm.ptr, i64, i64) -> i64
    func.call @caps_mix(%q, %qe) : (!llvm.ptr, i64) -> ()
    %one32 = arith.constant 1 : i32
    layout.store %one32, %rec, @dns_req::@caps : i32, !llvm.ptr
    // server -1 with tries 3: the resolver's first service picks server 0.
    layout.store %cm1, %rec, @dns_req::@server : i64, !llvm.ptr
    layout.store %c3, %rec, @dns_req::@tries : i64, !llvm.ptr
    %false = arith.constant false
    func.call @enqueue(%rec, %false, %wake) : (!llvm.ptr, i1, i1) -> ()
    cf.br ^ret(%c0 : i64)
  ^drop(%e: i64):
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @dns_query(%name: !llvm.ptr, %namelen: i64, %qtype: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %r = func.call @query(%name, %namelen, %qtype, %cb, %ctx, %true) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i1) -> i64
    return %r : i64
  }

  // dns_query; wake = false leaves waking the resolver and DoT tasks to
  // the caller (dns_resolve_all queues all its questions first).
  func.func private @query(%name: !llvm.ptr, %namelen: i64, %qtype: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr, %wake: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %eacces = arith.constant -13 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %qok = func.call @qtype_ok(%qtype) : (i64) -> i1
    %hv:2 = func.call @name_hash(%name, %namelen) : (!llvm.ptr, i64) -> (i1, i64)
    %valid = arith.andi %qok, %hv#0 : i1
    // Every valid question counts towards the heavy hitters, refused ones
    // included (net/dnstop.mlir).
    scf.if %valid {
      llvm.call @dnstop_record(%name, %namelen) : (!llvm.ptr, i64) -> ()
    }
    // Policy first: a blocked name never reaches the cache or the wire.
    %blk = scf.if %valid -> (i64) {
      %b = llvm.call @dns_blocked(%name, %namelen) : (!llvm.ptr, i64) -> i64
      scf.yield %b : i64
    } else {
      scf.yield %c0 : i64
    }
    %blocked = arith.cmpi ne, %blk, %c0 : i64
    %true = arith.constant true
    %allowed = arith.xori %blocked, %true : i1
    %ok = arith.andi %valid, %allowed : i1
    %r = scf.if %ok -> (i64) {
      %key = arith.xori %hv#1, %qtype : i64
      %vsz = layout.size @dns_cache_val
      %val = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %l = func.call @cache_lookup(%key, %hv#1, %val, %now) : (i64, i64, !llvm.ptr, i64) -> i64
      %hit = arith.cmpi eq, %l, %c1 : i64
      %lerr = arith.cmpi slt, %l, %c0 : i64
      %r1 = scf.if %hit -> (i64) {
        %kind = layout.load %val, @dns_cache_val::@kind : !llvm.ptr -> i64
        %pos = arith.cmpi eq, %kind, %c0 : i64
        %va = layout.addr %val, @dns_cache_val::@addr : !llvm.ptr
        %cn = layout.load %val, @dns_cache_val::@n : !llvm.ptr -> i64
        %ap = arith.select %pos, %va, %z : !llvm.ptr
        %st = arith.select %pos, %cn, %enoent : i64
        %n = arith.select %pos, %cn, %c0 : i64
        llvm.call %cb(%ctx, %st, %ap, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        %r2 = scf.if %lerr -> (i64) {
          scf.yield %l : i64
        } else {
          %q = func.call @query_new(%name, %namelen, %qtype, %cb, %ctx, %key, %hv#1, %wake) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i1) -> i64
          scf.yield %q : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    } else {
      %e = arith.select %blocked, %eacces, %einval : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // ---- blocking lookups ----

  // Group reference release: the last of the waiter and the callbacks
  // frees the group.
  func.func private @grp_release(%g: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %g, @dns_group::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      llvm.call @free(%g) : (!llvm.ptr) -> ()
    }
    return
  }

  // dns_query callback of a group slot: records the answer, publishes it
  // (done, release), wakes the waiter with the last answer.
  func.func private @grp_cb(%sl: !llvm.ptr, %status: i64, %addrs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    func.call @dns_slot_fill(%sl, %status, %addrs, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %g = layout.load %sl, @dns_slot::@grp : !llvm.ptr -> !llvm.ptr
    %pp = layout.addr %g, @dns_group::@pending : !llvm.ptr
    %old = llvm.atomicrmw sub %pp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %wq = layout.addr %g, @dns_group::@wait : !llvm.ptr
      work.wake %wq, %c0
    }
    func.call @grp_release(%g) : (!llvm.ptr) -> ()
    return
  }

  // Stores an answer into a @dns_slot and sets done (release).  Public for
  // net/connect.mlir, whose Happy Eyeballs context embeds the same slots.
  func.func @dns_slot_fill(%sl: !llvm.ptr, %status: i64, %addrs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    layout.store %status, %sl, @dns_slot::@status : i64, !llvm.ptr
    %maxa = layout.constant @DNS_MAX_ADDRS
    %k = arith.minsi %n, %maxa : i64
    %pos = arith.cmpi sgt, %status, %c0 : i64
    %kk = arith.select %pos, %k, %c0 : i64
    layout.store %kk, %sl, @dns_slot::@n : i64, !llvm.ptr
    %dst = layout.addr %sl, @dns_slot::@addrs : !llvm.ptr
    %bytes = arith.muli %kk, %c16 : i64
    %cp = llvm.call @memcpy(%dst, %addrs, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %dp = layout.addr %sl, @dns_slot::@done : !llvm.ptr
    llvm.store %c1, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @dns_resolve_all(%name: !llvm.ptr, %namelen: i64, %mask: i64, %out: !llvm.ptr, %max: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c28 = arith.constant 28 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %etime = arith.constant -110 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fam = arith.andi %mask, %c3 : i64
    %nofam = arith.cmpi eq, %fam, %c0 : i64
    %nomax = arith.cmpi slt, %max, %c1 : i64
    %bad = arith.ori %nofam, %nomax : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^alloc
  ^alloc:
    %gsz = layout.size @dns_group
    %g = llvm.call @alloc_zeroed(%gsz) : (i64) -> !llvm.ptr
    %gn = llvm.icmp "eq" %g, %z : !llvm.ptr
    cf.cond_br %gn, ^ret(%enomem : i64), ^start
  ^start:
    %wq = layout.addr %g, @dns_group::@wait : !llvm.ptr
    llvm.call @wait_init(%wq) : (!llvm.ptr) -> ()
    %want6 = arith.andi %mask, %c2 : i64
    %want4 = arith.andi %mask, %c1 : i64
    %w6 = arith.cmpi ne, %want6, %c0 : i64
    %w4 = arith.cmpi ne, %want4, %c0 : i64
    %nq6 = arith.extui %w6 : i1 to i64
    %nq4 = arith.extui %w4 : i1 to i64
    %nq = arith.addi %nq6, %nq4 : i64
    // References: the waiter and one per query; pending: one per query.
    // A query that fails to start releases both at once below.
    %refs = arith.addi %nq, %c1 : i64
    layout.store %refs, %g, @dns_group::@refs : i64, !llvm.ptr
    layout.store %nq, %g, @dns_group::@pending : i64, !llvm.ptr
    %fp = work.fn_addr @grp_cb
    %s6 = layout.addr %g, @dns_group::@slots[%c0] : !llvm.ptr
    %s4 = layout.addr %g, @dns_group::@slots[%c1] : !llvm.ptr
    layout.store %g, %s6, @dns_slot::@grp : !llvm.ptr, !llvm.ptr
    layout.store %g, %s4, @dns_slot::@grp : !llvm.ptr, !llvm.ptr
    // AAAA first (RFC 8305 §3), then A.
    scf.if %w6 {
      %q = func.call @query(%name, %namelen, %c28, %fp, %s6, %false) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i1) -> i64
      %qbad = arith.cmpi slt, %q, %c0 : i64
      scf.if %qbad {
        llvm.call %fp(%s6, %q, %z, %c0) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
    }
    scf.if %w4 {
      %q = func.call @query(%name, %namelen, %c1, %fp, %s4, %false) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i1) -> i64
      %qbad = arith.cmpi slt, %q, %c0 : i64
      scf.if %qbad {
        llvm.call %fp(%s4, %q, %z, %c0) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
    }
    // Every question is queued: one wake each for the resolver and the DoT
    // task, so DoT pipelines them in one write.
    %wr = llvm.mlir.addressof @dns_wq : !llvm.ptr
    work.wake %wr, %c0
    %wd = llvm.mlir.addressof @dot_wq : !llvm.ptr
    work.wake %wd, %c0
    %forever = arith.cmpi slt, %timeout, %c0 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %now, %timeout : i64
    %pp = layout.addr %g, @dns_group::@pending : !llvm.ptr
    scf.while : () -> () {
      %pend = llvm.load %pp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %open = arith.cmpi ne, %pend, %c0 : i64
      %more = scf.if %open -> (i1) {
        %m = scf.if %forever -> (i1) {
          %v = work.wait %wq
          %true = arith.constant true
          scf.yield %true : i1
        } else {
          %wk = llvm.call @net_timed_wait(%wq, %dl) : (!llvm.ptr, i64) -> i1
          scf.yield %wk : i1
        }
        scf.yield %m : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    // Collect the published slots: IPv6 first.
    %res:3 = scf.for %i = %c0 to %c2 step %c1 iter_args(%cnt = %c0, %neg = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
      %sl = layout.addr %g, @dns_group::@slots[%i] : !llvm.ptr
      %isv6 = arith.cmpi eq, %i, %c0 : i64
      %asked = arith.select %isv6, %w6, %w4 : i1
      %dp = layout.addr %sl, @dns_slot::@done : !llvm.ptr
      %dn = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %done = arith.cmpi ne, %dn, %c0 : i64
      %use = arith.andi %asked, %done : i1
      %o:3 = scf.if %use -> (i64, i64, i64) {
        %st = layout.load %sl, @dns_slot::@status : !llvm.ptr -> i64
        %n = layout.load %sl, @dns_slot::@n : !llvm.ptr -> i64
        %room = arith.subi %max, %cnt : i64
        %k = arith.minsi %n, %room : i64
        %kk = arith.maxsi %k, %c0 : i64
        %src = layout.addr %sl, @dns_slot::@addrs : !llvm.ptr
        %oo = arith.muli %cnt, %c16 : i64
        %dst = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bytes = arith.muli %kk, %c16 : i64
        %cp = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %cnt1 = arith.addi %cnt, %kk : i64
        %isneg = arith.cmpi eq, %st, %enoent : i64
        %negi = arith.extui %isneg : i1 to i64
        %neg1 = arith.addi %neg, %negi : i64
        %iserr = arith.cmpi slt, %st, %c0 : i64
        %other = arith.cmpi ne, %st, %enoent : i64
        %e1 = arith.andi %iserr, %other : i1
        %nerr = arith.cmpi eq, %err, %c0 : i64
        %take = arith.andi %e1, %nerr : i1
        %err1 = arith.select %take, %st, %err : i64
        scf.yield %cnt1, %neg1, %err1 : i64, i64, i64
      } else {
        // An asked family without an answer: the deadline passed.
        %nerr = arith.cmpi eq, %err, %c0 : i64
        %take = arith.andi %asked, %nerr : i1
        %err1 = arith.select %take, %etime, %err : i64
        scf.yield %cnt, %neg, %err1 : i64, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
    }
    func.call @grp_release(%g) : (!llvm.ptr) -> ()
    %some = arith.cmpi sgt, %res#0, %c0 : i64
    %allneg = arith.cmpi eq, %res#1, %nq : i64
    %e0 = arith.select %allneg, %enoent, %res#2 : i64
    %result = arith.select %some, %res#0, %e0 : i64
    cf.br ^ret(%result : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @dns_resolve(%name: !llvm.ptr, %namelen: i64, %qtype: i64, %out: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c28 = arith.constant 28 : i64
    %einval = arith.constant -22 : i64
    %is4 = arith.cmpi eq, %qtype, %c1 : i64
    %is6 = arith.cmpi eq, %qtype, %c28 : i64
    %m6 = arith.select %is6, %c2, %c0 : i64
    %mask = arith.select %is4, %c1, %m6 : i64
    %r = func.call @dns_resolve_all(%name, %namelen, %mask, %out, %c1, %timeout) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %got = arith.cmpi sgt, %r, %c0 : i64
    %res = arith.select %got, %c0, %r : i64
    return %res : i64
  }
}
