// virtio-vsock records (guest/io/vsock.mlir): packet header (virtio 1.2
// §5.10.6), transmit packet block and connection slot.
module {
  layout.const @VSOCK_NCONN = 32        // connection slots
  // Unread whole messages a SEQPACKET connection holds (boundary FIFO
  // entries, @vsock_conn::@msgs); a power of two.
  layout.const @VSOCK_SEQ_MSGS = 1024

  // struct virtio_vsock_hdr, packed little-endian (44 bytes).  The le64 cids
  // are declared as i32 pairs so the record keeps its 4-byte alignment;
  // they are accessed through layout.addr with 4-byte-aligned i64 loads.
  layout.struct @vsock_hdr expect_size 44 {
    layout.field @src_cid : i32 count 2
    layout.field @dst_cid : i32 count 2
    layout.field @src_port : i32
    layout.field @dst_port : i32
    layout.field @len : i32
    layout.field @type : i16
    layout.field @op : i16
    layout.field @flags : i32
    layout.field @buf_alloc : i32
    layout.field @fwd_cnt : i32
  }

  // Transmit packet block: FIFO link, packet length, then the packet
  // (header + payload, @len bytes).
  layout.struct @vsock_txblk expect_size 64 {
    layout.field @next : !llvm.ptr
    layout.field @len : i64
    layout.field @pkt : @vsock_hdr
    layout.field @payload : i8 count 4  // first payload bytes (packet continues)
  }

  // One blocking direction of a connection: wait object (sched/wait) and
  // its deadline timer.
  layout.struct @vsock_dir expect_size 80 {
    layout.field @wait : i64 count 4
    layout.field @timer : i64 count 6
  }

  layout.struct @vsock_conn expect_size 344 {
    layout.field @state : i64           // FREE 0 .. CLOSED 5
    // The connection's lock (spin lock word in the low 32 bits): every
    // field below except @listener and @unaccepted (the listen/accept
    // table, vs_lock).  claim leaves it alone (it precedes @lport).
    layout.field @lock : i64
    layout.field @lport : i64
    layout.field @peer_cid : i64
    layout.field @peer_port : i64
    layout.field @ring : !llvm.ptr      // BUF_ALLOC receive ring
    layout.field @rx_bytes : i64        // bytes received
    layout.field @fwd_cnt : i64         // bytes consumed
    layout.field @fwd_adv : i64         // fwd_cnt last advertised
    layout.field @peer_buf_alloc : i64
    layout.field @peer_fwd_cnt : i64
    layout.field @tx_cnt : i64
    layout.field @peer_shut : i64       // peer shutdown flags
    layout.field @local_shut : i64      // local shutdown flags
    layout.field @err : i64
    layout.field @rx : @vsock_dir
    layout.field @tx : @vsock_dir
    layout.field @listener : !llvm.ptr
    layout.field @unaccepted : i64
    layout.field @rst_sent : i64
    layout.field @credit_req : i64      // CREDIT_REQUEST outstanding
    layout.field @type : i64            // STREAM 1 / SEQPACKET 2
    // SEQPACKET: VSOCK_SEQ_MSGS boundary records of the messages whose
    // EOM arrived, oldest at msg_head: (rx_bytes at the message's end mod
    // 2^32) | (EOR 1 << 32); null for streams and listeners.
    layout.field @msgs : !llvm.ptr
    layout.field @msg_head : i64        // records consumed
    layout.field @msg_tail : i64        // records queued
  }
}
