// TX packet scheduler records (guest/net/txsched.mlir) and the transmit
// service classes protocols store in @pkt::@class (spec §10.5).
module {
  layout.const @TXS_CLASSES = 8
  // Flow buckets per class (FQ-CoDel, RFC 8290) and in the whole instance.
  layout.const @TXS_CLASS_FLOWS = 128
  layout.const @TXS_FLOWS = 1024

  // Transmit service classes (@pkt::@class).  0 is what an unclassified
  // packet carries; ip_output / eth_output (net/stack.mlir) give
  // unclassified ICMP, ICMPv6, IGMP and ARP the control class and other
  // unclassified UDP the UDP class.
  layout.const @TXC_DEFAULT = 0
  layout.const @TXC_CONTROL = 1         // ARP, ND, ICMP, IGMP / MLD
  layout.const @TXC_TCP_INTERACTIVE = 2 // TCP control segments, TCP_NODELAY data
  layout.const @TXC_TCP_BULK = 3        // other TCP data
  layout.const @TXC_UDP = 4
  layout.const @TXC_DNS = 5
  layout.const @TXC_QUIC = 6
  layout.const @TXC_MSG = 7

  // One flow queue.  @list: 0 idle, 1 new-flow list, 2 old-flow list,
  // 3 throttled (waiting in the departure-time heap at @hpos until
  // @tnext).  @next links the new/old lists (flow index, -1 end).
  layout.struct @txs_flow expect_size 128 {
    layout.field @head : !llvm.ptr
    layout.field @tail : !llvm.ptr
    layout.field @bytes : i64
    layout.field @deficit : i64
    layout.field @next : i64
    layout.field @list : i64
    layout.field @hpos : i64
    layout.field @tnext : i64
    layout.field @codel : @codel
  }

  // A FIFO of flow indices linked through @txs_flow::@next (-1 empty).
  layout.struct @txs_list expect_size 16 {
    layout.field @head : i64
    layout.field @tail : i64
  }

  // One service class.  Token bucket in nanobytes (bytes * 10^9).
  layout.struct @txs_class expect_size 128 {
    layout.field @bytes : i64           // backlog, throttled flows included
    layout.field @weight : i64
    layout.field @deficit : i64
    layout.field @rate : i64            // bytes/s, 0 unshaped
    layout.field @burst : i64           // nanobytes
    layout.field @tokens : i64          // nanobytes
    layout.field @last : i64            // last refill (ns)
    layout.field @next : i64            // ActiveList link (class, -1 end)
    layout.field @active : i64          // on the ActiveList
    layout.field @newf : @txs_list
    layout.field @oldf : @txs_list
    layout.field @pad0 : i64 count 3
  }

  // One scheduler instance (alloc_zeroed by txs_create).  @heap[0, nthr)
  // is a binary min-heap of throttled flow indices keyed by @tnext.
  layout.struct @txs expect_size 140416 {
    layout.field @quantum : i64
    layout.field @limit : i64
    layout.field @backlog : i64
    layout.field @stats : i64 count 5
    layout.field @act_head : i64
    layout.field @act_tail : i64
    layout.field @nact : i64
    layout.field @perturb : i64
    layout.field @slack : i64           // pacing tolerance (ns)
    layout.field @horizon : i64         // departure horizon (ns)
    layout.field @nthr : i64
    layout.field @pad0 : i64
    layout.field @cls : @txs_class count @TXS_CLASSES
    layout.field @heap : i64 count @TXS_FLOWS
    layout.field @flow : @txs_flow count @TXS_FLOWS
  }
}
