// IPv6 / Neighbor Discovery state records (guest/net/ip6.mlir): the
// pending-resolution, tentative-address, default-router, prefix-list,
// neighbor-probe and ping-waiter tables (static arrays of
// these records) and the neighbor-cache value.
module {
  layout.const @IP6_PREFIXES = 8
  layout.const @IP6_NUDS = 16
  layout.const @IP6_REDIRS = 16         // redirect routes ip6 keeps track of

  // Pending neighbor resolution (16 in @pends).
  layout.struct @ip6_pend expect_size 96 {
    layout.field @target : i8 count 16
    layout.field @source : i8 count 16  // source of the first queued packet
    layout.field @used : i64
    layout.field @tries : i64           // solicitations sent
    layout.field @next_tx : i64         // next retransmit (ns)
    layout.field @queued : i64          // packets in @queue (<= 3)
    layout.field @queue : !llvm.ptr count 3
    layout.field @pad0 : i64
  }

  // Tentative address under duplicate address detection (4 in @tents).
  layout.struct @ip6_tent expect_size 48 {
    layout.field @addr : i8 count 16
    layout.field @state : i64           // 0 free, 1 waiting to probe, 2 probed
    layout.field @deadline : i64
    layout.field @plen : i64            // prefix length
    layout.field @prefix : i64          // @prefixes index, -1 link-local
  }

  // Default router (@router).
  layout.struct @ip6_router expect_size 56 {
    layout.field @addr : i8 count 16    // link-local address
    layout.field @valid : i64
    layout.field @expire : i64          // router lifetime end (ns)
    layout.field @gaddr : i8 count 16   // global address (PIO R flag)
    layout.field @has_gaddr : i64
  }

  // Prefix list entry (RFC 4861 §5.1, RFC 4862 §5.5.3; 8 in @prefixes).
  // Times are ns, IP6_INF for an infinite lifetime.
  layout.struct @ip6_prefix expect_size 96 {
    layout.field @prefix : i8 count 16  // masked
    layout.field @plen : i64
    layout.field @used : i64
    layout.field @onlink_until : i64    // 0: not on-link
    layout.field @addr : i8 count 16    // autoconfigured address
    layout.field @has_addr : i64        // 0 none, 1 tentative, 2 assigned
    layout.field @valid_until : i64
    layout.field @pref_until : i64
    layout.field @dad_count : i64       // RFC 7217 DAD_Counter
    layout.field @deprecated : i64
  }

  // Neighbor in DELAY or PROBE (RFC 4861 §7.3.2; 16 in @nuds).
  layout.struct @ip6_nud expect_size 48 {
    layout.field @addr : i8 count 16
    layout.field @state : i64           // 0 free, 3 DELAY, 4 PROBE
    layout.field @deadline : i64
    layout.field @probes : i64
    layout.field @pad0 : i64
  }

  // Ping waiter (8 in @pings): claimed by a CAS on @used, its other
  // fields under its own @lock.
  layout.struct @ip6_ping expect_size 112 {
    layout.field @used : i64
    layout.field @id : i64
    layout.field @seq : i64
    layout.field @data : !llvm.ptr
    layout.field @len : i64
    layout.field @status : i64          // 1 pending, 0 ok, -EIO, 2 closed
    layout.field @rtime : i64           // reply time (ns)
    layout.field @dst : i8 count 16
    layout.field @wait : i8 count 32    // wait object
    layout.field @lock : i32            // IRQ-safe spinlock of the slot
    layout.field @pad0 : i32
  }

  // Neighbor-cache value (lru_map entry): REACHABLE until reach_until,
  // STALE after (RFC 4861 §7.3.2; DELAY / PROBE live in @nuds).
  layout.struct @ip6_nc_val expect_size 40 {
    layout.field @addr : i8 count 16
    layout.field @mac : i64             // 6-byte MAC, zero padded
    layout.field @router : i64
    layout.field @reach_until : i64     // ns, 0 stale
  }
}
