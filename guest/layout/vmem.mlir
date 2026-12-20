// virtio-mem driver state, requests and configuration (virtio/mem.mlir).
module {
  // Driver state, one per bound device.
  layout.struct @vmem_state expect_size 128 {
    layout.field @dev : !llvm.ptr       // virtio device
    layout.field @q : !llvm.ptr         // request queue
    layout.field @block_size : i64
    layout.field @addr : i64            // region start
    layout.field @usable : i64          // usable region size
    layout.field @nblocks : i64
    layout.field @bitmap : !llvm.ptr    // per block: 0 unplugged, 1 plugged,
                                        // 2 changing (plug/unplug in flight)
    layout.field @lock : i32
    layout.field @req : !llvm.ptr       // @vmem_req buffer
    layout.field @resp : !llvm.ptr      // @vmem_resp buffer
    layout.field @last : i64            // last device response
    layout.field @hot : i64             // blocks go to the page allocator
    layout.field @pad : i64 count 4
  }

  // Request (§5.15.6): PLUG 0, UNPLUG 1, UNPLUG_ALL 2, STATE 3.
  layout.struct @vmem_req expect_size 24 {
    layout.field @type : i16
    layout.field @pad0 : i16 count 3
    layout.field @addr : i64
    layout.field @nb_blocks : i16
    layout.field @pad1 : i16 count 3
  }

  // Response: ACK 0, NACK 1, BUSY 2, ERROR 3; state for STATE requests.
  layout.struct @vmem_resp expect_size 16 {
    layout.field @type : i16
    layout.field @pad0 : i16 count 3
    layout.field @state : i16
    layout.field @pad1 : i16 count 3
  }

  // Device configuration space (§5.15.4).
  layout.struct @vmem_cfg expect_size 56 {
    layout.field @block_size : i64
    layout.field @node_id : i16
    layout.field @pad : i16 count 3
    layout.field @addr : i64
    layout.field @region_size : i64
    layout.field @usable_region_size : i64
    layout.field @plugged_size : i64
    layout.field @requested_size : i64
  }
}
