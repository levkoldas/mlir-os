// UDP socket (guest/net/udp.mlir): one alloc_zeroed record per udp_open,
// linked into the 256-bucket socket hash table and freed through call_rcu.
module {
  layout.struct @udp_sock expect_size 240 {
    layout.field @lock : i32
    layout.field @pad0 : i32
    layout.field @link : i64            // next socket in the bucket (release/acquire)
    layout.field @lport : i64           // local port
    layout.field @rport : i64           // remote port
    layout.field @laddr : i8 count 16   // local address (:: = any)
    layout.field @raddr : i8 count 16   // remote address
    layout.field @bound : i64
    layout.field @connected : i64
    layout.field @qhead : i64           // queued pkts, linked through @pkt::@next
    layout.field @qtail : i64
    layout.field @queued : i64
    layout.field @wait : i8 count 32    // receiver wait object
    layout.field @cb : !llvm.ptr        // receive callback (release/acquire)
    layout.field @cb_ctx : !llvm.ptr
    layout.field @closed : i64
    layout.field @drops : i64
    layout.field @bucket : i64          // hash bucket index, -1 not hashed
    layout.field @txopt : i64           // bit 2 DF, bits 16-18 TX class
    layout.field @pcb : !llvm.ptr       // packet callback (release/acquire), ctx @cb_ctx
    layout.field @notify : !llvm.ptr    // extra wait object (release/acquire)
    layout.field @err : i64             // pending ICMP error (-errno, 0 none), connected only
    layout.field @ecb : !llvm.ptr       // ICMP error callback (release/acquire)
    layout.field @ecb_ctx : !llvm.ptr
    layout.field @mc : !llvm.ptr        // @udp_mc memberships (socket lock), null none
    layout.field @reuse : i64           // may share its port (udp_set_reuse)
  }

  // Multicast memberships of a socket (udp_join_group): at most UDP_MC_MAX
  // (group, source) pairs, source :: for any source.
  layout.const @UDP_MC_MAX = 8
  layout.struct @udp_mc_ent expect_size 32 {
    layout.field @group : i8 count 16
    layout.field @source : i8 count 16
  }
  layout.struct @udp_mc expect_size 264 {
    layout.field @n : i64
    layout.field @ent : @udp_mc_ent count @UDP_MC_MAX
  }
}
