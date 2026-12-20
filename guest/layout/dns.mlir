// DNS stub resolver records (guest/net/dns.mlir): the pending query, the
// cache value stored in the lru_map, the DNS-over-TLS server setting, the
// dns_resolve_all group, and the Happy Eyeballs context of
// guest/net/connect.mlir.
module {
  // Addresses one answer keeps (cache value, pending query, resolve slot).
  layout.const @DNS_MAX_ADDRS = 8

  // Queries one DNS-over-TLS write pipelines (RFC 7766 §6.2.1.1).
  layout.const @DOT_PIPE = 16

  // Pending query (alloc_zeroed, linked from @dns_head under @dns_lock;
  // every other field under its own @lock).  States: 0 UDP exchange (sent
  // or due), 1 complete (the resolver task delivers it), 2 stream exchange
  // running (TCP fallback worker or the DoT task owns it), 3 queued for
  // the DoT task, 4 UDP answer truncated: the resolver starts the TCP
  // fallback worker.
  layout.struct @dns_req expect_size 600 {
    layout.field @next : !llvm.ptr
    layout.field @sock : !llvm.ptr      // UDP socket; null for DoT queries
    layout.field @cb : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @id : i64
    layout.field @qtype : i64
    layout.field @server : i64          // server index, -1 before the first
    layout.field @tries : i64           // tries on this server
    layout.field @deadline : i64        // retransmission deadline
    layout.field @state : i64
    layout.field @status : i64          // address count (> 0) or -errno
    layout.field @ttl : i64             // seconds
    layout.field @err : i64             // status when the servers run out
    layout.field @srv_err : i64         // server error flag
    layout.field @key : i64             // cache key
    layout.field @hash : i64            // name hash
    layout.field @qlen : i64            // query length
    layout.field @srv_addr : i8 count 16
    layout.field @port : i64            // UDP / TCP port of the current server
    layout.field @naddr : i64           // addresses in @addrs
    layout.field @addrs : i8 count 128  // answer addresses (DNS_MAX_ADDRS)
    layout.field @query : i8 count 288  // query message (<= 282 B)
    layout.field @tls : i64             // 1: sent over DNS-over-TLS
    layout.field @lock : i32            // IRQ-safe spinlock of the fields
    layout.field @caps : i32            // 1: the UDP query's name has random
                                        // letter case an answer must echo
  }

  // next_server's result: a configured server's address and UDP port.
  layout.struct @dns_server expect_size 24 {
    layout.field @addr : i8 count 16
    layout.field @port : i64
  }

  // Cache value: full name hash, kind (0 addresses, 1 negative), address
  // count and the addresses.
  layout.struct @dns_cache_val expect_size 152 {
    layout.field @hash : i64
    layout.field @kind : i64
    layout.field @n : i64
    layout.field @addr : i64 count 16
  }

  // DNS-over-TLS server (RFC 7858), under @dns_lock: mode 0 off (UDP and
  // TCP, RFC 1035 / RFC 7766), 1 opportunistic privacy profile (no
  // authentication, RFC 8310 §5), 2 strict profile (the certificate must
  // validate against the trust store for the authentication name, RFC
  // 8310 §8.1).
  layout.struct @dns_tls_cfg expect_size 296 {
    layout.field @mode : i64
    layout.field @addr : i8 count 16
    layout.field @port : i64
    layout.field @name_len : i64
    layout.field @name : i8 count 256
  }

  // The DoT task's connection (only that task touches it).
  layout.struct @dns_dot expect_size 40 {
    layout.field @conn : !llvm.ptr      // tls_conn | null
    layout.field @sock : !llvm.ptr      // its TCP socket
    layout.field @cfg : !llvm.ptr       // its TLS client configuration
    layout.field @gen : i64             // @dns_tls generation it was opened for
    layout.field @last : i64            // monotonic ns of its last exchange
  }

  // One query of a dns_resolve_all group: written by its callback, then
  // @done is set with release order; the waiter reads it with acquire.
  layout.struct @dns_slot expect_size 160 {
    layout.field @grp : !llvm.ptr
    layout.field @done : i64
    layout.field @status : i64          // address count or -errno
    layout.field @n : i64
    layout.field @addrs : i8 count 128
  }

  // dns_resolve_all group.  @refs counts the waiter and every callback
  // still to run; the last one frees the group.  @pending counts the
  // queries not yet answered; the callback that brings it to 0 wakes the
  // waiter.
  layout.struct @dns_group expect_size 368 {
    layout.field @wait : i64 count 4    // wait object
    layout.field @refs : i64
    layout.field @pending : i64
    layout.field @slots : @dns_slot count 2   // 0 AAAA, 1 A
  }

  // guest/test/net/dns_test.mlir: what its dns_query callback recorded.
  layout.struct @dns_test_cb expect_size 48 {
    layout.field @calls : i64
    layout.field @status : i64
    layout.field @null_addr : i64       // 1 when the addresses were null
    layout.field @addr : i8 count 16    // first address
    layout.field @n : i64
  }

  // Happy Eyeballs (guest/net/connect.mlir).  Connection attempt; the
  // owning attempt task writes @state/@tcb/@err under @he_ctx::@lock.
  layout.const @HE_MAX_ATTEMPTS = 16
  layout.struct @he_attempt expect_size 72 {
    layout.field @he : !llvm.ptr
    layout.field @addr : i8 count 16
    layout.field @state : i64           // 0 unused, 1 running, 2 failed, 3 established, 4 cancelled
    layout.field @tcb : !llvm.ptr       // live connection while running
    layout.field @sock : i64            // established socket
    layout.field @err : i64
    layout.field @cancel : i64          // set by the caller, read by the attempt
    layout.field @pad0 : i64
  }
  layout.struct @he_ctx expect_size 1536 {
    layout.field @lock : i32
    layout.field @pad0 : i32
    layout.field @wait : i64 count 4    // wait object of the caller
    layout.field @refs : i64            // caller, pending DNS callbacks, attempt tasks
    layout.field @port : i64
    layout.field @deadline : i64
    layout.field @slots : @dns_slot count 2   // 0 AAAA, 1 A
    layout.field @att : @he_attempt count 16
  }

  // Hierarchical heavy hitters of queried names (net/dnstop.mlir).
  layout.const @DNSTOP_K = 16          // suffixes tracked as candidates
  layout.const @DNSTOP_LEVELS = 8      // suffixes counted per name (= HM_BATCH)
  layout.const @DNSTOP_EPS_PPM = 2000  // Count-Min eps = 0.2% of the suffixes counted
  layout.const @DNSTOP_DELTA_PPM = 10000 // failure probability 1%

  layout.struct @dnstop_cand expect_size 280 {
    layout.field @hash : i64           // cms_hash of the suffix
    layout.field @est : i64            // Count-Min estimate
    layout.field @len : i64
    layout.field @name : i8 count 256  // lower case, no trailing dot
  }

  layout.struct @dnstop expect_size 4520 {
    layout.field @lock : i64
    layout.field @n : i64              // candidates in use
    layout.field @queries : i64        // questions counted
    layout.field @cms : !llvm.ptr      // Count-Min sketch of suffix hashes
    layout.field @index : !llvm.ptr    // hashmap: suffix hash -> candidate
    layout.field @cand : @dnstop_cand count @DNSTOP_K
  }
}
