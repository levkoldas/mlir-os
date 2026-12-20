// Packet buffer header (guest/net/netdrv.mlir, spec §10.3): the metadata at
// the start of every pkt (2048-byte pool buffer or larger heap buffer from
// pkt_alloc_cap), then the transmit headroom (80 bytes: Ethernet, IPv6 and
// the 20-byte virtio-net header need 74).  The frame proper starts at
// `layout.size @pkt` (256) by default; `data` holds its current offset.
// l2_off/l3_off/l4_off/csum_start are relative to the frame start.
module {
  layout.struct @pkt expect_size 256 {
    layout.field @next : !llvm.ptr      // queue / free-list link
    layout.field @data : i64            // frame offset within the buffer
    layout.field @len : i64             // frame length
    layout.field @l2_off : i64
    layout.field @l3_off : i64
    layout.field @l4_off : i64
    layout.field @ethertype : i64
    layout.field @proto : i64           // L4 protocol
    layout.field @flags : i64           // PKT flag bits (netdrv.mlir header)
    layout.field @class : i64           // RX queue / TX class
    layout.field @tstamp : i64
    layout.field @cap : i64             // buffer bytes (2048 = pooled)
    layout.field @l4_len : i64          // L4 bytes available
    layout.field @csum_start : i64      // TX checksum offload start
    layout.field @csum_off : i64        // ... and checksum field offset
    layout.field @gso : i64             // TX: mss | gso_type << 32; RX: IPv6 nh_off
    layout.field @rx_hash : i64         // hash_value | hash_report << 32
    // Transmit payload by reference (net/pktring.mlir): the frame's last
    // ext_len bytes (counted in len) are not in this buffer but in the
    // @pkt_ring ext at the owner's offset ext_off (ring index ext_off &
    // (cap - 1), wrapping); null ext: none.
    layout.field @ext : !llvm.ptr
    layout.field @ext_off : i64
    layout.field @ext_len : i64
    // Receive fragment chain (net/netdrv.mlir): the frame's last frag_len
    // bytes (counted in len) are in the buffers linked from @frag, each
    // holding its piece at its own @data / @len and linking the next
    // through its @frag; null @frag: the frame is linear.
    layout.field @frag : !llvm.ptr
    layout.field @frag_len : i64
    layout.field @headroom : i8 count 80    // transmit headers prepend here
  }

  // A transmit payload ring (net/pktring.mlir): a DMA-pool byte ring whose
  // ranges in-flight packets reference, with pin counts per chunk of
  // cap / PKT_RING_CHUNKS bytes (PKT_RING_PINS counters, by chunk number
  // modulo PKT_RING_PINS).
  layout.const @PKT_RING_CHUNKS = 64
  layout.const @PKT_RING_PINS = 128
  layout.const @PKT_SG_MAX = 3
  layout.struct @pkt_ring expect_size 1088 {
    layout.field @lock : i32
    layout.field @pad : i32
    layout.field @base : !llvm.ptr      // cap bytes, a DMA pool block
    layout.field @cap : i64             // power of two >= 4096
    layout.field @shift : i64           // log2(cap / PKT_RING_CHUNKS)
    layout.field @refs : i64            // the owner + referencing packets
    layout.field @pinned : i64          // referencing packets
    layout.field @want : i64            // the owner waits for a release
    layout.field @waiter : !llvm.ptr    // woken then (null once put)
    layout.field @pins : i64 count 128  // referencing packets per chunk
  }

  // Packet pool magazines (net/netdrv.mlir): rounds (free buffer indices)
  // per magazine, and one CPU's loaded / previous magazine pair on a cache
  // line of its own.
  layout.const @PKT_MAG_ROUNDS = 16
  layout.struct @pkt_pool_cpu align 64 expect_size 64 {
    layout.field @pair : @mag_pair
  }
}
