// Link configuration and routing records (guest/net/route.mlir): interface
// address slots, DNS and NTP server slots and the RCU-published route
// table.
// Addresses are 16-byte network-order buffers (IPv4-mapped for IPv4).
module {
  layout.const @ROUTE_ADDRS = 8
  layout.const @ROUTE_DNS = 4
  // Poptrie route lookup (guest/net/route.mlir): a direct-pointing root
  // of 2^PT_ROOT_BITS slots per address family, 6-bit strides below it.
  layout.const @PT_ROOT_BITS = 12
  layout.const @PT_ROOT_SLOTS = 4096

  layout.struct @route_addr expect_size 64 {
    layout.field @addr : i8 count 16
    layout.field @plen : i64
    layout.field @used : i64
    layout.field @deprecated : i64      // RFC 4862 §5.5.4: avoided as source
    layout.field @bcast : i8 count 16   // IPv4 subnet broadcast address
    layout.field @has_bcast : i64       // 1: IPv4 prefix shorter than /31
  }

  // An RCU-published address snapshot (route.mlir @addr_snap).
  layout.struct @route_addr_table expect_size 512 {
    layout.field @slot : @route_addr count @ROUTE_ADDRS
  }

  // A DNS or NTP server slot.
  layout.struct @route_server expect_size 32 {
    layout.field @addr : i8 count 16
    layout.field @used : i64
    layout.field @port : i64            // UDP port, normally 53 / 123
  }

  // The global @dns.
  layout.struct @route_dns_table expect_size 128 {
    layout.field @slot : @route_server count @ROUTE_DNS
  }

  // The global @ntp: the configured server wins over the DHCP one.
  layout.struct @route_ntp_table expect_size 64 {
    layout.field @configured : @route_server
    layout.field @dhcp : @route_server
  }

  // One route; route_at copies the bytes before @pad0 (56) to the caller.
  // The fields after it cache the route's Poptrie key (route_add).
  layout.struct @route_entry expect_size 96 {
    layout.field @dst : i8 count 16
    layout.field @gw : i8 count 16
    layout.field @plen : i64
    layout.field @metric : i64
    layout.field @has_gw : i64
    layout.field @pad0 : i64
    layout.field @fam : i64             // 0 IPv4, 1 IPv6
    layout.field @kplen : i64           // prefix length within the family
    layout.field @khi : i64             // left-aligned key bits 0-63
    layout.field @klo : i64             // key bits 64-127
  }

  // The RCU-published route list (route_at's enumeration order: longest
  // prefix first, then metric): @count route pointers follow the header.
  layout.struct @route_vec expect_size 16 {
    layout.field @count : i64
    layout.field @pad0 : i64
  }

  // One Poptrie node (Asai & Ohara, SIGCOMM 2015): bit v of @vector set
  // when chunk value v continues in a child node, bit v of @leafvec set
  // where a run of equal leaves starts; children and leaves are
  // contiguous from @base1 / @base0.
  layout.struct @pt_node expect_size 24 {
    layout.field @vector : i64
    layout.field @leafvec : i64
    layout.field @base0 : i32           // first leaf index
    layout.field @base1 : i32           // first child node index
  }

  // A sub-trie (one allocation): the header, @nnodes @pt_node records
  // (root at index 0), then @nleaves route pointers (null: no route
  // longer than the root bits matches).
  layout.struct @pt_trie expect_size 16 {
    layout.field @nnodes : i64
    layout.field @nleaves : i64
  }

  // Per-family root: slot s (the top PT_ROOT_BITS bits of the key) holds
  // the sub-trie of the routes longer than PT_ROOT_BITS under s and the
  // longest route of at most PT_ROOT_BITS covering s.
  layout.struct @pt_root expect_size 65536 {
    layout.field @sub : !llvm.ptr count @PT_ROOT_SLOTS
    layout.field @def : !llvm.ptr count @PT_ROOT_SLOTS
  }

  // Growable arrays of one sub-trie build (writer only).
  layout.struct @pt_build expect_size 48 {
    layout.field @nodes : !llvm.ptr
    layout.field @ncap : i64
    layout.field @nnodes : i64
    layout.field @leaves : !llvm.ptr
    layout.field @lcap : i64
    layout.field @nleaves : i64
  }
}
