// Multicast membership records (guest/net/igmp.mlir: IGMPv3 / MLDv2 host
// state for both address families).  Addresses are 16-byte network-order
// buffers (IPv4-mapped for IPv4).
module {
  layout.const @MC_GROUPS = 32
  layout.const @MC_SOURCES = 8
  layout.const @MC_QSRC = 8
  // Largest report message (bytes after the IP / Hop-by-Hop headers): fits
  // the IPv6 minimum MTU with its 48 header bytes.
  layout.const @MC_MSG_MAX = 1200
  // MAC filter entries: every group plus all-systems and all-nodes.
  layout.const @MC_MACS = 34

  // A source of an INCLUDE-mode group (RFC 3376 §3.1 / RFC 4604 §3: the
  // union of the sockets' source lists).
  layout.struct @mc_src expect_size 32 {
    layout.field @addr : i8 count 16
    layout.field @refs : i64            // source joins including it
    layout.field @cr : i64              // state-change retransmissions left:
                                        // ALLOW while refs > 0, BLOCK at 0
  }

  layout.struct @mc_group expect_size 448 {
    layout.field @addr : i8 count 16
    layout.field @live : i64            // slot in use
    layout.field @asm_refs : i64        // any-source joins (EXCLUDE {})
    layout.field @mode_cr : i64         // filter-mode change (or IGMPv1/v2 /
                                        // MLDv1 report / leave) retransmissions left
    layout.field @next : i64            // next state-change report (ns, 0 none)
    layout.field @query_due : i64       // group(-and-source) query answer (ns, 0 none)
    layout.field @qsrc_n : i64          // -1 group-specific, else sources in @qsrc
    layout.field @qsrc : i8 count 128   // MC_QSRC queried sources
    layout.field @src : @mc_src count @MC_SOURCES
  }

  // Per address family (0 IPv4 / IGMP, 1 IPv6 / MLD); zero fields mean
  // the protocol defaults.
  layout.struct @mc_family expect_size 64 {
    layout.field @v1_until : i64        // IGMPv1 querier present until (ns)
    layout.field @v2_until : i64        // IGMPv2 / MLDv1 querier present until (ns)
    layout.field @gen_due : i64         // General Query answer (ns, 0 none)
    layout.field @qrv : i64             // Robustness Variable (0: 2)
    layout.field @qi : i64              // Query Interval ns (0: 125 s)
    layout.field @qri : i64             // Query Response Interval ns (0: 10 s)
    layout.field @mode : i64            // compatibility mode in effect (0: 3)
    layout.field @pad0 : i64
  }

  layout.struct @mc_state expect_size 14464 {
    layout.field @group : @mc_group count @MC_GROUPS
    layout.field @fam : @mc_family count 2
  }

  // mc_group_at's output.
  layout.struct @mc_info expect_size 160 {
    layout.field @addr : i8 count 16
    layout.field @nsrc : i64            // INCLUDE sources in @src
    layout.field @pad0 : i64
    layout.field @src : i8 count 128
  }
}
