// virtio-net queue objects (guest/net/netdrv.mlir): one receive and one
// transmit object per queue pair, alloc_zeroed by pair_create.  The packet
// buffer header is @pkt (guest/layout/pkt.mlir).
module {
  layout.struct @net_rxq expect_size 128 {
    layout.field @vq : !llvm.ptr
    layout.field @compq : !llvm.ptr     // completion queue (io/compq.mlir)
    layout.field @wait : i8 count 32    // wait object
    layout.field @posted : i64          // buffers posted (atomic)
    layout.field @target : i64          // RX_TARGET
    layout.field @pair : i64
    layout.field @merge : !llvm.ptr     // frame being merged: chain head
    layout.field @merge_left : i64      // buffers still to merge
    layout.field @frames : i64          // frames received (atomic)
    layout.field @merge_tail : !llvm.ptr // last buffer of the chain
    layout.field @bytes : i64           // frame bytes received (atomic)
    layout.field @pad0 : i64 count 2
  }

  layout.struct @net_txq expect_size 192 {
    layout.field @lock : i32
    layout.field @pad0 : i32
    layout.field @vq : !llvm.ptr
    layout.field @sched : !llvm.ptr     // txsched instance
    layout.field @inflight : i64
    layout.field @limit : i64           // in-flight limit (ring size)
    layout.field @timer : i8 count 48   // shaping timer
    layout.field @armed : i64           // timer armed
    layout.field @pair : i64
    layout.field @frames : i64          // frames sent (atomic)
    layout.field @handoff : !llvm.ptr   // packets handed to the lock holder
                                        // (LIFO through @pkt::@next)
    layout.field @groups : i64          // handoff groups drained
    layout.field @defer : i8 count 48   // deferral timer (tx_defer)
    layout.field @deferred : i64        // deferral timer pending (atomic)
    layout.field @bytes : i64           // frame bytes sent (atomic)
  }
}
