// virtio-vsock driver (virtio 1.2 §5.10): stream and SEQPACKET sockets with
// credit-based flow control.  Queues: rx 0, tx 1, event 2.
// VIRTIO_VSOCK_F_STREAM (0) and VIRTIO_VSOCK_F_SEQPACKET (1) are requested
// (a device offering no feature bit is stream-only, §5.10.3).  Packets are
// a 44-byte little-endian header {le64 src_cid, le64 dst_cid, le32
// src_port, le32 dst_port, le32 len, le16 type, le16 op, le32 flags, le32
// buf_alloc, le32 fwd_cnt} plus `len` payload bytes (§5.10.6); type is the
// connection's socket type (STREAM 1, SEQPACKET 2).  Linux's
// net/vmw_vsock/virtio_transport_common.c is the reference for what the
// specification leaves open.
//
// Connections (§5.10.6.4-6): VSOCK_NCONN = 32 slots; a socket handle is the
// slot index.  States: FREE 0, LISTEN 1, CONNECTING 2 (REQUEST sent),
// ESTABLISHED 3, CLOSING 4 (SHUTDOWN sent, waiting for the peer's RST),
// CLOSED 5 (reset or done; the owner still has to release it).
//   REQUEST to a listening port of the packet's type opens an ESTABLISHED
//   connection queued for accept (at most 8 unaccepted per listener) and
//   is answered RESPONSE; anything else that names no connection, a packet
//   whose type differs from its connection's, and a packet of an unknown
//   type are answered RST of the packet's type (§5.10.6.6), except an RST.
//   RESPONSE completes a connect.  SHUTDOWN records the peer's flags (RCV
//   1, SEND 2); with both the driver answers RST.  RST closes the
//   connection (-ECONNREFUSED while connecting, no error while closing or
//   once the peer has shut its sending side, -ECONNRESET otherwise).  TRANSPORT_RESET on the event queue closes every
//   connection with -ECONNRESET and re-reads guest_cid.
//
// Credit (§5.10.6.3), both types: each connection receives into a
// BUF_ALLOC = 64 KiB ring; every packet sent carries buf_alloc and fwd_cnt
// (bytes the application consumed).  An RW that does not fit the free
// space violates the peer's credit and resets the connection.  The
// receiver sends CREDIT_UPDATE when the consumed bytes not yet advertised
// reach 16 KiB, or when any are unadvertised and the space the peer
// believes free falls below 16 KiB; it answers CREDIT_REQUEST with
// CREDIT_UPDATE.  A sender never has more than peer_buf_alloc - (tx_cnt -
// peer_fwd_cnt) bytes in flight; without credit it sends one
// CREDIT_REQUEST and waits for the peer's next packet.  RW payloads are at
// most 4 KiB.
//
// SEQPACKET (§5.10.6.3, VIRTIO_VSOCK_SEQ_EOM 1 / VIRTIO_VSOCK_SEQ_EOR 2 in
// the RW header's flags): a message is sent as RW packets of up to 4 KiB,
// the last one flagged EOM, and also EOR when the caller marks the end of
// a record (as Linux since 5.16: EOR only with EOM).  A message longer
// than the peer's buf_alloc is refused (-EMSGSIZE); otherwise the sender
// waits until the peer's credit covers the whole message and then queues
// all its packets at once, so a message is never left half sent (a
// timeout sends nothing).  The receiver stores message bytes in the ring
// like a stream and, on EOM, appends a boundary record {end position,
// EOR} to the connection's FIFO of VSOCK_SEQ_MSGS (1024) records; a
// message arriving with the FIFO full counts as a credit violation and
// resets the connection.  vsock_recvmsg returns exactly one whole message
// (O(message length)): the bytes that fit, the message length, EOR, and
// TRUNC when bytes were discarded (they count as consumed for credit).
// Bytes of a message whose EOM has not arrived are never returned.
//
// Receive: RX_N = 32 buffers of 4 KiB stay posted; the rx callback
// (interrupt or poller context) processes each packet under its
// connection's lock, copies payload into the connection ring and reposts
// the buffer.
//
// Concurrency (Linux: lock_sock per socket, vsock_table_lock for the
// tables only).  Each connection slot has its own lock (@vsock_conn::@lock,
// interrupts off) over its state, ring, credit and transmit counters; the
// table lock vs_lock covers only what changes the table: claiming and
// releasing slots (listen, connect's port choice, a REQUEST that creates a
// connection, close), the listener/unaccepted links that accept consumes,
// transport reset and remove.  The receive demux searches the slots
// without a lock (the slots never move: atomic loads of state and
// addresses), then takes the connection's lock and re-checks the match,
// searching again when the slot was claimed or released in between; so
// packets, sends and receives of different connections never share a
// lock (the transmit FIFO lock vs_txp_lock excepted, held for an enqueue).
// Lock order: vs_lock -> one connection lock -> vs_txp_lock; two
// connection locks are never held together.  Costs: demux O(VSOCK_NCONN)
// lock-free compares; claim O(VSOCK_NCONN) under vs_lock.
// Transmit is asynchronous: each packet is a heap copy freed by its
// completion; when the ring is full packets wait in a FIFO that completions
// drain, so packets leave in order.  A blocked task (one per connection and
// direction) sleeps on the connection's rx or tx wait object, woken by the
// rx callback or by a timer at its deadline (at most 10 ms, each wake also
// reaps all three queues).
//
// Records (connection, packet header, packet block): guest/layout/vsock.mlir.
//
//   vsock_probe(pci) -> 0|err          bind the first vsock device
//                                      (device_init); -EBUSY for a second
//   vsock_remove(pci) -> 0|-ENODEV     unbind the bound device pci
//       (device_remove): the device is closed (posted receive and event
//       buffers come back with -EIO and are freed, queued and in-flight
//       packets fail and are freed), every connection and listener is
//       closed with -ECONNRESET (its waiters woken; its owner releases the
//       handle with vsock_close, which sends nothing), the queues and CID
//       unpublished (new sockets get -ENODEV).  The connection table stays
//       for the handles still held and serves the next device
//   vsock_local_cid() -> cid|-ENODEV
//   vsock_seqpacket() -> i1            SEQPACKET negotiated
//   Socket type: VSOCK_STREAM 1, VSOCK_SEQPACKET 2 (-EOPNOTSUPP without
//   the feature, -EINVAL for another value).
//   vsock_listen(port, type) -> handle|-EADDRINUSE|-EMFILE|-ENODEV|
//       -EOPNOTSUPP|-EINVAL
//   vsock_accept(listener, ms) -> handle|-ETIMEDOUT|-EINVAL   the
//       connection has the listener's type
//   vsock_connect(cid, port, type, ms) -> handle|-ECONNREFUSED|
//       -ECONNRESET|-ETIMEDOUT|-EMFILE|-ENOMEM|-ENODEV|-EOPNOTSUPP|-EINVAL
//   Streams:
//   vsock_send(h, buf, len, ms) -> bytes sent (all of len unless the
//       deadline passed)|-EPIPE|-ECONNRESET|-ETIMEDOUT|-EINVAL|-EOPNOTSUPP
//       (SEQPACKET handle)
//   vsock_recv(h, buf, max, ms) -> bytes (0: the peer will send no more)|
//       -ECONNRESET|-ETIMEDOUT|-EINVAL|-EOPNOTSUPP (SEQPACKET handle)
//   SEQPACKET:
//   vsock_sendmsg(h, buf, len, flags, ms) -> len|-EMSGSIZE|-EPIPE|
//       -ECONNRESET|-ETIMEDOUT|-EINVAL|-EOPNOTSUPP (stream handle)|-ENOMEM
//       one message; flags VSOCK_MSG_EOR 1 ends a record.  A packet the
//       transport refuses midway resets the connection.
//   vsock_recvmsg(h, buf, max, ms, flags_out) -> message length (the first
//       min(length, max) bytes are in buf)|0 at the end (*flags_out 0)|
//       -ECONNRESET|-ETIMEDOUT|-EINVAL|-EOPNOTSUPP (stream handle);
//       *flags_out = VSOCK_MSG_EOR 1 | VSOCK_MSG_TRUNC 2 (length > max) |
//       VSOCK_MSG_EOM 4 (set for every message, so a zero-length message
//       differs from the end)
//   Both:
//   vsock_shutdown(h, flags) -> 0|err  SHUTDOWN with RCV 1 / SEND 2
//   vsock_close(h) -> 0|-EINVAL        clean disconnect (SHUTDOWN, then up
//       to 2 s for the peer's RST, else RST), then the slot is released
//   vsock_conn_info(h, out) -> 0|-EINVAL   out = {peer buf_alloc, peer
//       fwd_cnt, tx_cnt, buf_alloc, fwd_cnt, bytes buffered, state, type,
//       local port, peer cid, peer port} (11 x i64; state FREE for an
//       unused handle)
//   vsock_counter(k) -> RSTs sent (0), CREDIT_UPDATEs sent (1),
//       CREDIT_REQUESTs sent (2), credit violations seen (3)
// The shell's `vsock` command (apps/cmd_io.mlir) lists these and runs one
// stream or SEQPACKET connection in either direction.
module {
  llvm.mlir.global internal @vs_dev() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vs_rxq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vs_txq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vs_evq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vs_conns() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vs_txp_head() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vs_txp_tail() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vs_cid(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // 1 when VIRTIO_VSOCK_F_SEQPACKET was negotiated.
  llvm.mlir.global internal @vs_seq(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @vs_lock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.global internal @vs_txp_lock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.global internal @vs_next_port(49152 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @vs_counters(dense<0> : tensor<4xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @vs_msg("vsock: guest cid \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @vs_msg_feat(" features \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @vs_bad("vsock: setup failed \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @vs_rxfail("vsock: rx buffer post failed\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @vs_reset("vsock: transport reset\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @vs_gone("vsock: removed\0A\00") {addr_space = 0 : i32}
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @virtio_cfg_read64(!llvm.ptr, i64) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  llvm.func @vq_reap(!llvm.ptr) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)

  //===-- helpers -------------------------------------------------------===//

  func.func private @count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @vs_counters : !llvm.ptr
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
    %old = llvm.atomicrmw add %p, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // The connection lock of c (interrupts off: the rx callback takes it).
  func.func private @clock(%c: !llvm.ptr) -> i64 {
    %l = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %fl : i64
  }
  func.func private @cunlock(%c: !llvm.ptr, %fl: i64) {
    %l = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }
  // The table lock vs_lock (slot claims and releases, listeners, accept).
  func.func private @tlock() -> i64 {
    %l = llvm.mlir.addressof @vs_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %fl : i64
  }
  func.func private @tunlock(%fl: i64) {
    %l = llvm.mlir.addressof @vs_lock : !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Connection i (null when there is no device or i is out of range).
  func.func private @conn(%i: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %nconn = arith.constant 32 : i64
    %size = layout.size @vsock_conn
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @vs_conns : !llvm.ptr
    %t = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %notab = llvm.icmp "eq" %t, %null : !llvm.ptr
    %neg = arith.cmpi slt, %i, %c0 : i64
    %big = arith.cmpi sge, %i, %nconn : i64
    %b1 = arith.ori %notab, %neg : i1
    %bad = arith.ori %b1, %big : i1
    %r = scf.if %bad -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %o = arith.muli %i, %size : i64
      %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @wake(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %w = layout.addr %d, @vsock_dir::@wait : !llvm.ptr
    work.wake %w, %c0
    return
  }
  func.func private @wake_both(%c: !llvm.ptr) {
    %rxd1 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
    func.call @wake(%rxd1) : (!llvm.ptr) -> ()
    %txd2 = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
    func.call @wake(%txd2) : (!llvm.ptr) -> ()
    return
  }

  //===-- transmit ------------------------------------------------------===//


  func.func private @tx_submit(%q: !llvm.ptr, %blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %len = layout.load %blk, @vsock_txblk::@len : !llvm.ptr -> i64
    %pkt = layout.addr %blk, @vsock_txblk::@pkt : !llvm.ptr
    %esz = layout.size @sg
    %sg = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%sg, %c0, %pkt, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %tok = llvm.ptrtoint %blk : !llvm.ptr to i64
    %r = llvm.call @vq_submit(%q, %sg, %c1, %c0, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func private @txp_append(%blk: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %blk, @vsock_txblk::@next : !llvm.ptr, !llvm.ptr
    %gh = llvm.mlir.addressof @vs_txp_head : !llvm.ptr
    %gt = llvm.mlir.addressof @vs_txp_tail : !llvm.ptr
    %tail = llvm.load %gt : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %tail, %null : !llvm.ptr
    scf.if %empty {
      llvm.store %blk, %gh : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %blk, %tail, @vsock_txblk::@next : !llvm.ptr, !llvm.ptr
    }
    llvm.store %blk, %gt : !llvm.ptr, !llvm.ptr
    return
  }

  // Submits queued packets in order until the ring is full; true when any
  // went out.  Caller holds the FIFO lock.
  func.func private @txp_flush(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %enospc = arith.constant -28 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %gh = llvm.mlir.addressof @vs_txp_head : !llvm.ptr
    %gt = llvm.mlir.addressof @vs_txp_tail : !llvm.ptr
    %sent:2 = scf.while (%any = %false) : (i1) -> (i1, i1) {
      %h = llvm.load %gh : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %h, %null : !llvm.ptr
      %go = scf.if %some -> (i1) {
        %r = func.call @tx_submit(%q, %h) : (!llvm.ptr, !llvm.ptr) -> i64
        %full = arith.cmpi eq, %r, %enospc : i64
        %ok = arith.cmpi eq, %r, %c0 : i64
        %true = arith.constant true
        %nfull = arith.xori %full, %true : i1
        scf.if %nfull {
          // Sent, or refused for good (device failed): leave the FIFO.
          %next = layout.load %h, @vsock_txblk::@next : !llvm.ptr -> !llvm.ptr
          llvm.store %next, %gh : !llvm.ptr, !llvm.ptr
          %last = llvm.icmp "eq" %next, %null : !llvm.ptr
          scf.if %last {
            llvm.store %null, %gt : !llvm.ptr, !llvm.ptr
          }
          scf.if %ok {
          } else {
            llvm.call @free(%h) : (!llvm.ptr) -> ()
          }
        }
        scf.yield %nfull : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%go) %any, %go : i1, i1
    } do {
    ^bb0(%a: i1, %g: i1):
      %true = arith.constant true
      scf.yield %true : i1
    }
    return %sent#0 : i1
  }

  // Sends a packet block (in order behind queued ones); frees it on error.
  func.func private @tx_queue(%blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enospc = arith.constant -28 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @vs_txq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      llvm.call @free(%blk) : (!llvm.ptr) -> ()
      scf.yield %enodev : i64
    } else {
      %irqlk39 = llvm.mlir.addressof @vs_txp_lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%irqlk39) : (!llvm.ptr) -> i64
      %gh = llvm.mlir.addressof @vs_txp_head : !llvm.ptr
      %h = llvm.load %gh : !llvm.ptr -> !llvm.ptr
      %queued = llvm.icmp "ne" %h, %null : !llvm.ptr
      %rr = scf.if %queued -> (i64) {
        func.call @txp_append(%blk) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %s = func.call @tx_submit(%q, %blk) : (!llvm.ptr, !llvm.ptr) -> i64
        %full = arith.cmpi eq, %s, %enospc : i64
        %ok = arith.cmpi eq, %s, %c0 : i64
        %x = scf.if %full -> (i64) {
          func.call @txp_append(%blk) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          scf.if %ok {
            llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
          } else {
            llvm.call @free(%blk) : (!llvm.ptr) -> ()
          }
          scf.yield %s : i64
        }
        scf.yield %x : i64
      }
      %irqlk41 = llvm.mlir.addressof @vs_txp_lock : !llvm.ptr
      func.call @spin_unlock_irqrestore(%irqlk41, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // txq callback: the packet left; refill the ring from the FIFO.
  func.func private @tx_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %blk = llvm.inttoptr %tok : i64 to !llvm.ptr
    llvm.call @free(%blk) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @vs_txq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %irqlk40 = llvm.mlir.addressof @vs_txp_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%irqlk40) : (!llvm.ptr) -> i64
    %any = func.call @txp_flush(%q) : (!llvm.ptr) -> i1
    scf.if %any {
      llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    }
    %irqlk42 = llvm.mlir.addressof @vs_txp_lock : !llvm.ptr
    func.call @spin_unlock_irqrestore(%irqlk42, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Builds and sends one packet.  With a connection c (caller holds c's
  // lock) the addresses and the type come from c and the packet
  // advertises c's credit; otherwise (c null) it goes from local_port to
  // peer (peer_cid, peer_port) with type ptype and zero credit.  Payload
  // len bytes at data.
  func.func private @send_pkt(%c: !llvm.ptr, %op: i64, %flags: i64, %data: !llvm.ptr, %len: i64, %lport: i64, %pcid: i64, %pport: i64, %ptype: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @vsock_hdr
    %bufalloc = arith.constant 65536 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %plen = arith.addi %hdr, %len : i64
    %pko = layout.offset @vsock_txblk::@pkt
    %blen = arith.addi %plen, %pko : i64
    %blk = llvm.call @alloc(%blen) : (i64) -> !llvm.ptr
    %noblk = llvm.icmp "eq" %blk, %null : !llvm.ptr
    %r = scf.if %noblk -> (i64) {
      scf.yield %enomem : i64
    } else {
      layout.store %plen, %blk, @vsock_txblk::@len : i64, !llvm.ptr
      %p = layout.addr %blk, @vsock_txblk::@pkt : !llvm.ptr
      %hasc = llvm.icmp "ne" %c, %null : !llvm.ptr
      %addr:6 = scf.if %hasc -> (i64, i64, i64, i64, i64, i64) {
        %lp = layout.load %c, @vsock_conn::@lport : !llvm.ptr -> i64
        %pc = layout.load %c, @vsock_conn::@peer_cid : !llvm.ptr -> i64
        %pp = layout.load %c, @vsock_conn::@peer_port : !llvm.ptr -> i64
        %fwd = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
        %ty = layout.load %c, @vsock_conn::@type : !llvm.ptr -> i64
        layout.store %fwd, %c, @vsock_conn::@fwd_adv : i64, !llvm.ptr
        scf.yield %lp, %pc, %pp, %bufalloc, %fwd, %ty : i64, i64, i64, i64, i64, i64
      } else {
        scf.yield %lport, %pcid, %pport, %c0, %c0, %ptype : i64, i64, i64, i64, i64, i64
      }
      %gcid = llvm.mlir.addressof @vs_cid : !llvm.ptr
      %self = llvm.load %gcid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %scp = layout.addr %p, @vsock_hdr::@src_cid : !llvm.ptr
      llvm.store %self, %scp {alignment = 4 : i64} : i64, !llvm.ptr
      %dcp = layout.addr %p, @vsock_hdr::@dst_cid : !llvm.ptr
      llvm.store %addr#1, %dcp {alignment = 4 : i64} : i64, !llvm.ptr
      %addr_0_src_port = arith.trunci %addr#0 : i64 to i32
      layout.store %addr_0_src_port, %p, @vsock_hdr::@src_port : i32, !llvm.ptr
      %addr_2_dst_port = arith.trunci %addr#2 : i64 to i32
      layout.store %addr_2_dst_port, %p, @vsock_hdr::@dst_port : i32, !llvm.ptr
      %len_len = arith.trunci %len : i64 to i32
      layout.store %len_len, %p, @vsock_hdr::@len : i32, !llvm.ptr
      %addr_5_type = arith.trunci %addr#5 : i64 to i16
      layout.store %addr_5_type, %p, @vsock_hdr::@type : i16, !llvm.ptr
      %op_op = arith.trunci %op : i64 to i16
      layout.store %op_op, %p, @vsock_hdr::@op : i16, !llvm.ptr
      %flags_flags = arith.trunci %flags : i64 to i32
      layout.store %flags_flags, %p, @vsock_hdr::@flags : i32, !llvm.ptr
      %addr_3_buf_alloc = arith.trunci %addr#3 : i64 to i32
      layout.store %addr_3_buf_alloc, %p, @vsock_hdr::@buf_alloc : i32, !llvm.ptr
      %addr_4_fwd_cnt = arith.trunci %addr#4 : i64 to i32
      layout.store %addr_4_fwd_cnt, %p, @vsock_hdr::@fwd_cnt : i32, !llvm.ptr
      %some = arith.cmpi ugt, %len, %c0 : i64
      scf.if %some {
        %dst = layout.addr %blk, @vsock_txblk::@payload : !llvm.ptr
        "llvm.intr.memcpy"(%dst, %data, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %s = func.call @tx_queue(%blk) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  // Control packet on connection c (no payload).
  func.func private @send_ctl(%c: !llvm.ptr, %op: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @send_pkt(%c, %op, %flags, %null, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // RST on connection c (once).
  func.func private @send_rst(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %done = layout.load %c, @vsock_conn::@rst_sent : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %done, %c0 : i64
    scf.if %fresh {
      layout.store %c1, %c, @vsock_conn::@rst_sent : i64, !llvm.ptr
      %s = func.call @send_ctl(%c, %c3, %c0) : (!llvm.ptr, i64, i64) -> i64
      func.call @count(%c0) : (i64) -> ()
    }
    return
  }

  func.func private @send_credit(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %s = func.call @send_ctl(%c, %c6, %c0) : (!llvm.ptr, i64, i64) -> i64
    func.call @count(%c1) : (i64) -> ()
    return
  }

  //===-- connection table ----------------------------------------------===//

  // First connection in a state in [2, 5] with these addresses, or -1.
  // Lock-free (the receive demux; every slot stays allocated): the key
  // fields are read with atomic loads and the caller re-checks them under
  // the connection lock (demux), since the slot may be claimed or released
  // meanwhile.
  func.func private @find_conn(%lport: i64, %pcid: i64, %pport: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %nconn = arith.constant 32 : i64
    %neg = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %nconn step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %c = func.call @conn(%i) : (i64) -> !llvm.ptr
      %st = layout.load %c, @vsock_conn::@state atomic acquire : !llvm.ptr -> i64
      %lp = layout.load %c, @vsock_conn::@lport atomic monotonic : !llvm.ptr -> i64
      %pc = layout.load %c, @vsock_conn::@peer_cid atomic monotonic : !llvm.ptr -> i64
      %pp = layout.load %c, @vsock_conn::@peer_port atomic monotonic : !llvm.ptr -> i64
      %live = arith.cmpi uge, %st, %c2 : i64
      %e1 = arith.cmpi eq, %lp, %lport : i64
      %e2 = arith.cmpi eq, %pc, %pcid : i64
      %e3 = arith.cmpi eq, %pp, %pport : i64
      %a1 = arith.andi %live, %e1 : i1
      %a2 = arith.andi %e2, %e3 : i1
      %hit = arith.andi %a1, %a2 : i1
      %first = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %hit, %first : i1
      %x = arith.select %take, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Whether c is live (state 2..5) with these addresses (its lock held).
  func.func private @conn_is(%c: !llvm.ptr, %lport: i64, %pcid: i64, %pport: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
    %lp = layout.load %c, @vsock_conn::@lport : !llvm.ptr -> i64
    %pc = layout.load %c, @vsock_conn::@peer_cid : !llvm.ptr -> i64
    %pp = layout.load %c, @vsock_conn::@peer_port : !llvm.ptr -> i64
    %live = arith.cmpi uge, %st, %c2 : i64
    %e1 = arith.cmpi eq, %lp, %lport : i64
    %e2 = arith.cmpi eq, %pc, %pcid : i64
    %e3 = arith.cmpi eq, %pp, %pport : i64
    %a1 = arith.andi %live, %e1 : i1
    %a2 = arith.andi %e2, %e3 : i1
    %hit = arith.andi %a1, %a2 : i1
    return %hit : i1
  }

  // Receive demux: the connection with these addresses, locked (and the
  // saved flags), or null.  The lock-free lookup runs before the lock; a
  // slot that changed between the two is looked up again.  O(VSOCK_NCONN)
  // per lookup, no table lock.
  func.func private @demux(%lport: i64, %pcid: i64, %pport: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %r:3 = scf.while (%again = %true, %c = %null, %fl = %c0) : (i1, !llvm.ptr, i64) -> (i1, !llvm.ptr, i64) {
      scf.condition(%again) %again, %c, %fl : i1, !llvm.ptr, i64
    } do {
    ^bb0(%a: i1, %c0p: !llvm.ptr, %f0: i64):
      %i = func.call @find_conn(%lport, %pcid, %pport) : (i64, i64, i64) -> i64
      %none = arith.cmpi slt, %i, %c0 : i64
      %x:3 = scf.if %none -> (i1, !llvm.ptr, i64) {
        scf.yield %false, %null, %c0 : i1, !llvm.ptr, i64
      } else {
        %c = func.call @conn(%i) : (i64) -> !llvm.ptr
        %fl = func.call @clock(%c) : (!llvm.ptr) -> i64
        %same = func.call @conn_is(%c, %lport, %pcid, %pport) : (!llvm.ptr, i64, i64, i64) -> i1
        %y:3 = scf.if %same -> (i1, !llvm.ptr, i64) {
          scf.yield %false, %c, %fl : i1, !llvm.ptr, i64
        } else {
          func.call @cunlock(%c, %fl) : (!llvm.ptr, i64) -> ()
          scf.yield %true, %null, %c0 : i1, !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1, %y#2 : i1, !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1, %x#2 : i1, !llvm.ptr, i64
    }
    return %r#1, %r#2 : !llvm.ptr, i64
  }

  // Listening connection on port, or -1.
  func.func private @find_listener(%port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nconn = arith.constant 32 : i64
    %neg = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %nconn step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %c = func.call @conn(%i) : (i64) -> !llvm.ptr
      %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      %lp = layout.load %c, @vsock_conn::@lport : !llvm.ptr -> i64
      %l = arith.cmpi eq, %st, %c1 : i64
      %e = arith.cmpi eq, %lp, %port : i64
      %hit = arith.andi %l, %e : i1
      %first = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %hit, %first : i1
      %x = arith.select %take, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Unaccepted children of listener lc.
  func.func private @backlog(%lc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nconn = arith.constant 32 : i64
    %r = scf.for %i = %c0 to %nconn step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %c = func.call @conn(%i) : (i64) -> !llvm.ptr
      %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      %par = layout.load %c, @vsock_conn::@listener : !llvm.ptr -> !llvm.ptr
      %un = layout.load %c, @vsock_conn::@unaccepted : !llvm.ptr -> i64
      %used = arith.cmpi ne, %st, %c0 : i64
      %mine = llvm.icmp "eq" %par, %lc : !llvm.ptr
      %pend = arith.cmpi ne, %un, %c0 : i64
      %a = arith.andi %used, %mine : i1
      %b = arith.andi %a, %pend : i1
      %one = arith.extui %b : i1 to i64
      %s = arith.addi %acc, %one : i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  // Claims a FREE slot as `state` of socket type `type` with these
  // addresses and, when ring is set, a fresh receive ring (and for
  // SEQPACKET its message boundary FIFO); -EMFILE without a slot, -ENOMEM.
  // vs_lock held (FREE slots change only under it); the slot is set up
  // under its own lock and published by the state store.
  func.func private @claim(%state: i64, %lport: i64, %pcid: i64, %pport: i64, %ring: i1, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nconn = arith.constant 32 : i64
    %neg = arith.constant -1 : i64
    %emfile = arith.constant -24 : i64
    %enomem = arith.constant -12 : i64
    %bufalloc = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = scf.for %i = %c0 to %nconn step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %c = func.call @conn(%i) : (i64) -> !llvm.ptr
      %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      %free = arith.cmpi eq, %st, %c0 : i64
      %first = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %free, %first : i1
      %x = arith.select %take, %i, %acc : i64
      scf.yield %x : i64
    }
    %none = arith.cmpi slt, %slot, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %emfile : i64
    } else {
      %c = func.call @conn(%slot) : (i64) -> !llvm.ptr
      %buf = scf.if %ring -> (!llvm.ptr) {
        %b = llvm.call @alloc(%bufalloc) : (i64) -> !llvm.ptr
        scf.yield %b : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %c2s = arith.constant 2 : i64
      %isseq = arith.cmpi eq, %type, %c2s : i64
      %wantmsgs = arith.andi %ring, %isseq : i1
      %msgs = scf.if %wantmsgs -> (!llvm.ptr) {
        %nm = layout.constant @VSOCK_SEQ_MSGS
        %c8m = arith.constant 8 : i64
        %mb = arith.muli %nm, %c8m : i64
        %m = llvm.call @alloc(%mb) : (i64) -> !llvm.ptr
        scf.yield %m : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %nomsgs = llvm.icmp "eq" %msgs, %null : !llvm.ptr
      %fail0 = arith.andi %ring, %nobuf : i1
      %fail1 = arith.andi %wantmsgs, %nomsgs : i1
      %fail = arith.ori %fail0, %fail1 : i1
      %rr = scf.if %fail -> (i64) {
        %tr = arith.constant true
        %hb = arith.xori %nobuf, %tr : i1
        scf.if %hb {
          llvm.call @free(%buf) : (!llvm.ptr) -> ()
        }
        %hm = arith.xori %nomsgs, %tr : i1
        scf.if %hm {
          llvm.call @free(%msgs) : (!llvm.ptr) -> ()
        }
        scf.yield %enomem : i64
      } else {
        // Zero every field after the state and the lock, then the
        // timers/waits keep their initialised form (re-initialised below).
        %fl = func.call @clock(%c) : (!llvm.ptr) -> i64
        %csz = layout.size @vsock_conn
        %boff = layout.offset @vsock_conn::@lport
        %nbody = arith.subi %csz, %boff : i64
        %body = layout.addr %c, @vsock_conn::@lport : !llvm.ptr
        %z8 = arith.constant 0 : i8
        "llvm.intr.memset"(%body, %z8, %nbody) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        layout.store %lport, %c, @vsock_conn::@lport atomic monotonic : i64, !llvm.ptr
        layout.store %pcid, %c, @vsock_conn::@peer_cid atomic monotonic : i64, !llvm.ptr
        layout.store %pport, %c, @vsock_conn::@peer_port atomic monotonic : i64, !llvm.ptr
        layout.store %buf, %c, @vsock_conn::@ring : !llvm.ptr, !llvm.ptr
        layout.store %type, %c, @vsock_conn::@type : i64, !llvm.ptr
        layout.store %msgs, %c, @vsock_conn::@msgs : !llvm.ptr, !llvm.ptr
        func.call @init_waits(%c) : (!llvm.ptr) -> ()
        layout.store %state, %c, @vsock_conn::@state atomic release : i64, !llvm.ptr
        func.call @cunlock(%c, %fl) : (!llvm.ptr, i64) -> ()
        scf.yield %slot : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func private @wake_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  func.func private @init_waits(%c: !llvm.ptr) {
    %fp = work.fn_addr @wake_fire
    %rd = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
    %td = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
    %rw = layout.addr %rd, @vsock_dir::@wait : !llvm.ptr
    %rt = layout.addr %rd, @vsock_dir::@timer : !llvm.ptr
    %tw = layout.addr %td, @vsock_dir::@wait : !llvm.ptr
    %tt = layout.addr %td, @vsock_dir::@timer : !llvm.ptr
    llvm.call @wait_init(%rw) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%tw) : (!llvm.ptr) -> ()
    llvm.call @timer_init(%rt, %fp, %rw) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @timer_init(%tt, %fp, %tw) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Marks c CLOSED with `err` (0 for an orderly end) and wakes its waiters.
  func.func private @close_with(%c: !llvm.ptr, %err: i64) {
    %c5 = arith.constant 5 : i64
    layout.store %c5, %c, @vsock_conn::@state : i64, !llvm.ptr
    layout.store %err, %c, @vsock_conn::@err : i64, !llvm.ptr
    func.call @wake_both(%c) : (!llvm.ptr) -> ()
    return
  }

  // Returns slot c to FREE (vs_lock and c's lock held); the timers must
  // be idle.
  func.func private @release(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rd = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
    %td = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
    %rt = layout.addr %rd, @vsock_dir::@timer : !llvm.ptr
    %tt = layout.addr %td, @vsock_dir::@timer : !llvm.ptr
    %a = llvm.call @timer_cancel(%rt) : (!llvm.ptr) -> i1
    %b = llvm.call @timer_cancel(%tt) : (!llvm.ptr) -> i1
    %ring = layout.load %c, @vsock_conn::@ring : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %ring, %null : !llvm.ptr
    scf.if %has {
      llvm.call @free(%ring) : (!llvm.ptr) -> ()
    }
    layout.store %null, %c, @vsock_conn::@ring : !llvm.ptr, !llvm.ptr
    %msgs = layout.load %c, @vsock_conn::@msgs : !llvm.ptr -> !llvm.ptr
    %hasm = llvm.icmp "ne" %msgs, %null : !llvm.ptr
    scf.if %hasm {
      llvm.call @free(%msgs) : (!llvm.ptr) -> ()
    }
    layout.store %null, %c, @vsock_conn::@msgs : !llvm.ptr, !llvm.ptr
    layout.store %c0, %c, @vsock_conn::@state atomic release : i64, !llvm.ptr
    return
  }

  // release under both locks (vs_lock, then c's).
  func.func private @release_slot(%c: !llvm.ptr) {
    %tf = func.call @tlock() : () -> i64
    %fl = func.call @clock(%c) : (!llvm.ptr) -> i64
    func.call @release(%c) : (!llvm.ptr) -> ()
    func.call @cunlock(%c, %fl) : (!llvm.ptr, i64) -> ()
    func.call @tunlock(%tf) : (i64) -> ()
    return
  }

  //===-- receive -------------------------------------------------------===//

  // Copies n payload bytes into c's ring (fits: checked by the caller).
  func.func private @ring_put(%c: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %mask = arith.constant 65535 : i64
    %size = arith.constant 65536 : i64
    %ring = layout.load %c, @vsock_conn::@ring : !llvm.ptr -> !llvm.ptr
    %head = layout.load %c, @vsock_conn::@rx_bytes : !llvm.ptr -> i64
    %pos = arith.andi %head, %mask : i64
    %room = arith.subi %size, %pos : i64
    %first = arith.minui %n, %room : i64
    %rest = arith.subi %n, %first : i64
    %d0 = llvm.getelementptr %ring[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%d0, %src, %first) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s1 = llvm.getelementptr %src[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%ring, %s1, %rest) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %h1 = arith.addi %head, %n : i64
    layout.store %h1, %c, @vsock_conn::@rx_bytes : i64, !llvm.ptr
    return
  }

  // Copies up to max buffered bytes of c to dst; returns the count.
  func.func private @ring_get(%c: !llvm.ptr, %dst: !llvm.ptr, %max: i64) -> i64 {
    %mask = arith.constant 65535 : i64
    %size = arith.constant 65536 : i64
    %ring = layout.load %c, @vsock_conn::@ring : !llvm.ptr -> !llvm.ptr
    %head = layout.load %c, @vsock_conn::@rx_bytes : !llvm.ptr -> i64
    %tail = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
    %avail = arith.subi %head, %tail : i64
    %n = arith.minui %avail, %max : i64
    %pos = arith.andi %tail, %mask : i64
    %room = arith.subi %size, %pos : i64
    %first = arith.minui %n, %room : i64
    %rest = arith.subi %n, %first : i64
    %s0 = llvm.getelementptr %ring[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%dst, %s0, %first) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d1 = llvm.getelementptr %dst[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%d1, %ring, %rest) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t1 = arith.addi %tail, %n : i64
    layout.store %t1, %c, @vsock_conn::@fwd_cnt : i64, !llvm.ptr
    return %n : i64
  }

  // Receiver credit policy after the application consumed data.
  func.func private @maybe_credit(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %quarter = arith.constant 16384 : i64
    %size = arith.constant 65536 : i64
    %head = layout.load %c, @vsock_conn::@rx_bytes : !llvm.ptr -> i64
    %fwd = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
    %adv = layout.load %c, @vsock_conn::@fwd_adv : !llvm.ptr -> i64
    %unadv = arith.subi %fwd, %adv : i64
    %inflight = arith.subi %head, %adv : i64
    %seen = arith.subi %size, %inflight : i64
    %big = arith.cmpi uge, %unadv, %quarter : i64
    %some = arith.cmpi ugt, %unadv, %c0 : i64
    %tight = arith.cmpi slt, %seen, %quarter : i64
    %stall = arith.andi %some, %tight : i1
    %go = arith.ori %big, %stall : i1
    scf.if %go {
      func.call @send_credit(%c) : (!llvm.ptr) -> ()
    }
    return
  }

  // State of c, FREE for null.
  func.func private @state_of(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %c, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %v = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // SEQPACKET: the RW just stored ended a message (EOM; EOR in flags bit
  // 1): queue its boundary record, or reset the connection when
  // VSOCK_SEQ_MSGS messages are already unread.  c's lock held.
  func.func private @msg_end(%c: !llvm.ptr, %flags: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %nm = layout.constant @VSOCK_SEQ_MSGS
    %head = layout.load %c, @vsock_conn::@msg_head : !llvm.ptr -> i64
    %tail = layout.load %c, @vsock_conn::@msg_tail : !llvm.ptr -> i64
    %queued = arith.subi %tail, %head : i64
    %full = arith.cmpi uge, %queued, %nm : i64
    scf.if %full {
      func.call @count(%c3) : (i64) -> ()
      func.call @send_rst(%c) : (!llvm.ptr) -> ()
      %econnreset = arith.constant -104 : i64
      func.call @close_with(%c, %econnreset) : (!llvm.ptr, i64) -> ()
    } else {
      %end = layout.load %c, @vsock_conn::@rx_bytes : !llvm.ptr -> i64
      %end32 = arith.andi %end, %m32 : i64
      %eor0 = arith.shrui %flags, %c1 : i64
      %eor = arith.andi %eor0, %c1 : i64
      %eorhi = arith.shli %eor, %c32 : i64
      %rec = arith.ori %end32, %eorhi : i64
      %mask = arith.subi %nm, %c1 : i64
      %slot = arith.andi %tail, %mask : i64
      %msgs = layout.load %c, @vsock_conn::@msgs : !llvm.ptr -> !llvm.ptr
      %p = llvm.getelementptr %msgs[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %rec, %p : i64, !llvm.ptr
      %t1 = arith.addi %tail, %c1 : i64
      layout.store %t1, %c, @vsock_conn::@msg_tail : i64, !llvm.ptr
    }
    return
  }

  // Handles one received packet.  The demux finds the connection without
  // a lock and the packet is processed under that connection's lock only;
  // a REQUEST for a listener takes vs_lock (the listen/accept table) and
  // no connection lock but the new connection's.
  func.func private @handle(%pkt: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %scp = layout.addr %pkt, @vsock_hdr::@src_cid : !llvm.ptr
    %scid = llvm.load %scp {alignment = 4 : i64} : !llvm.ptr -> i64
    %sport_w = layout.load %pkt, @vsock_hdr::@src_port : !llvm.ptr -> i32
    %sport = arith.extui %sport_w : i32 to i64
    %dport_w = layout.load %pkt, @vsock_hdr::@dst_port : !llvm.ptr -> i32
    %dport = arith.extui %dport_w : i32 to i64
    %plen0_w = layout.load %pkt, @vsock_hdr::@len : !llvm.ptr -> i32
    %plen0 = arith.extui %plen0_w : i32 to i64
    %type_w = layout.load %pkt, @vsock_hdr::@type : !llvm.ptr -> i16
    %type = arith.extui %type_w : i16 to i64
    %op_w = layout.load %pkt, @vsock_hdr::@op : !llvm.ptr -> i16
    %op = arith.extui %op_w : i16 to i64
    %flags_w = layout.load %pkt, @vsock_hdr::@flags : !llvm.ptr -> i32
    %flags = arith.extui %flags_w : i32 to i64
    %pba_w = layout.load %pkt, @vsock_hdr::@buf_alloc : !llvm.ptr -> i32
    %pba = arith.extui %pba_w : i32 to i64
    %pfwd_w = layout.load %pkt, @vsock_hdr::@fwd_cnt : !llvm.ptr -> i32
    %pfwd = arith.extui %pfwd_w : i32 to i64
    %hsz = layout.size @vsock_hdr
    %room = arith.subi %len, %hsz : i64
    %plen = arith.minui %plen0, %room : i64
    %payload = llvm.getelementptr %pkt[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c, %cfl = func.call @demux(%dport, %scid, %sport) : (i64, i64, i64) -> (!llvm.ptr, i64)
    %found0 = llvm.icmp "ne" %c, %null : !llvm.ptr
    // A packet of a connection must carry the connection's type.
    %ctype = scf.if %found0 -> (i64) {
      %t = layout.load %c, @vsock_conn::@type : !llvm.ptr -> i64
      scf.yield %t : i64
    } else {
      scf.yield %type : i64
    }
    %match = arith.cmpi eq, %ctype, %type : i64
    %found = arith.andi %found0, %match : i1
    %isstream = arith.cmpi eq, %type, %c1 : i64
    %isseq = arith.cmpi eq, %type, %c2 : i64
    %valid = arith.ori %isstream, %isseq : i1
    %accept = arith.andi %valid, %match : i1
    %isrst = arith.cmpi eq, %op, %c3 : i64
    // Every packet of a connection carries the peer's credit.
    scf.if %found {
      layout.store %pba, %c, @vsock_conn::@peer_buf_alloc : i64, !llvm.ptr
      layout.store %pfwd, %c, @vsock_conn::@peer_fwd_cnt : i64, !llvm.ptr
    }
    %true = arith.constant true
    %refuse = arith.xori %accept, %true : i1
    scf.if %refuse {
      %nr = arith.xori %isrst, %true : i1
      scf.if %nr {
        %s = func.call @send_pkt(%null, %c3, %c0, %null, %c0, %dport, %scid, %sport, %type) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        func.call @count(%c0) : (i64) -> ()
      }
    } else {
      %opi = arith.index_cast %op : i64 to index
      // 1 REQUEST, 2 RESPONSE, 3 RST, 4 SHUTDOWN, 5 RW, 6 CREDIT_UPDATE,
      // 7 CREDIT_REQUEST.  `unknown` = answer RST.
      %unknown = scf.index_switch %opi -> i1
      case 1 {
        %u = scf.if %found -> (i1) {
          // Duplicate request: reset that connection.
          func.call @send_rst(%c) : (!llvm.ptr) -> ()
          %econnreset = arith.constant -104 : i64
          func.call @close_with(%c, %econnreset) : (!llvm.ptr, i64) -> ()
          %f = arith.constant false
          scf.yield %f : i1
        } else {
          %tfl = func.call @tlock() : () -> i64
          %li = func.call @find_listener(%dport) : (i64) -> i64
          %lis0 = arith.cmpi sge, %li, %c0 : i64
          %lc0 = func.call @conn(%li) : (i64) -> !llvm.ptr
          %ltype = scf.if %lis0 -> (i64) {
            %t = layout.load %lc0, @vsock_conn::@type : !llvm.ptr -> i64
            scf.yield %t : i64
          } else {
            scf.yield %c0 : i64
          }
          %lmatch = arith.cmpi eq, %ltype, %type : i64
          %haslis = arith.andi %lis0, %lmatch : i1
          %u2 = scf.if %haslis -> (i1) {
            %lc = func.call @conn(%li) : (i64) -> !llvm.ptr
            %bl = func.call @backlog(%lc) : (!llvm.ptr) -> i64
            %c8b = arith.constant 8 : i64
            %fits = arith.cmpi ult, %bl, %c8b : i64
            %u3 = scf.if %fits -> (i1) {
              %ni = func.call @claim(%c3, %dport, %scid, %sport, %true, %type) : (i64, i64, i64, i64, i1, i64) -> i64
              %ok = arith.cmpi sge, %ni, %c0 : i64
              scf.if %ok {
                %nc = func.call @conn(%ni) : (i64) -> !llvm.ptr
                %nfl = func.call @clock(%nc) : (!llvm.ptr) -> i64
                layout.store %pba, %nc, @vsock_conn::@peer_buf_alloc : i64, !llvm.ptr
                layout.store %pfwd, %nc, @vsock_conn::@peer_fwd_cnt : i64, !llvm.ptr
                layout.store %lc, %nc, @vsock_conn::@listener : !llvm.ptr, !llvm.ptr
                layout.store %c1, %nc, @vsock_conn::@unaccepted : i64, !llvm.ptr
                %s = func.call @send_ctl(%nc, %c2, %c0) : (!llvm.ptr, i64, i64) -> i64
                func.call @cunlock(%nc, %nfl) : (!llvm.ptr, i64) -> ()
                %rxd3 = layout.addr %lc, @vsock_conn::@rx : !llvm.ptr
                func.call @wake(%rxd3) : (!llvm.ptr) -> ()
              }
              %bad = arith.xori %ok, %true : i1
              scf.yield %bad : i1
            } else {
              scf.yield %true : i1
            }
            scf.yield %u3 : i1
          } else {
            scf.yield %true : i1
          }
          func.call @tunlock(%tfl) : (i64) -> ()
          scf.yield %u2 : i1
        }
        scf.yield %u : i1
      }
      case 2 {
        %st = func.call @state_of(%c) : (!llvm.ptr) -> i64
        %connecting = arith.cmpi eq, %st, %c2 : i64
        %ok = arith.andi %found, %connecting : i1
        scf.if %ok {
          layout.store %c3, %c, @vsock_conn::@state : i64, !llvm.ptr
          func.call @wake_both(%c) : (!llvm.ptr) -> ()
        }
        %bad = arith.xori %ok, %true : i1
        scf.yield %bad : i1
      }
      case 3 {
        scf.if %found {
          %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
          %connecting = arith.cmpi eq, %st, %c2 : i64
          %closing = arith.cmpi eq, %st, %c4 : i64
          %econnrefused = arith.constant -111 : i64
          %econnreset = arith.constant -104 : i64
          %e1 = arith.select %connecting, %econnrefused, %econnreset : i64
          // A peer that had shut its sending side ended the stream in
          // order: the reset closes without an error (buffered bytes stay
          // readable, then end of stream), as Linux's vsock does.
          %ps = layout.load %c, @vsock_conn::@peer_shut : !llvm.ptr -> i64
          %psend = arith.andi %ps, %c2 : i64
          %peerdone = arith.cmpi ne, %psend, %c0 : i64
          %orderly = arith.ori %closing, %peerdone : i1
          %e = arith.select %orderly, %c0, %e1 : i64
          // The peer is gone: no RST back.
          layout.store %c1, %c, @vsock_conn::@rst_sent : i64, !llvm.ptr
          %old = layout.load %c, @vsock_conn::@err : !llvm.ptr -> i64
          %closed = arith.cmpi eq, %st, %c5 : i64
          %keep = arith.select %closed, %old, %e : i64
          func.call @close_with(%c, %keep) : (!llvm.ptr, i64) -> ()
        }
        %f = arith.constant false
        scf.yield %f : i1
      }
      case 4 {
        scf.if %found {
          %ps = layout.load %c, @vsock_conn::@peer_shut : !llvm.ptr -> i64
          %fl3 = arith.andi %flags, %c3 : i64
          %ps1 = arith.ori %ps, %fl3 : i64
          layout.store %ps1, %c, @vsock_conn::@peer_shut : i64, !llvm.ptr
          %both = arith.cmpi eq, %ps1, %c3 : i64
          scf.if %both {
            // The peer closed: answer RST; buffered data stays readable.
            func.call @send_rst(%c) : (!llvm.ptr) -> ()
            %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
            %closing = arith.cmpi eq, %st, %c4 : i64
            scf.if %closing {
              func.call @close_with(%c, %c0) : (!llvm.ptr, i64) -> ()
            }
          }
          func.call @wake_both(%c) : (!llvm.ptr) -> ()
        }
        %bad = arith.xori %found, %true : i1
        scf.yield %bad : i1
      }
      case 5 {
        %st = func.call @state_of(%c) : (!llvm.ptr) -> i64
        %est = arith.cmpi eq, %st, %c3 : i64
        %clos = arith.cmpi eq, %st, %c4 : i64
        %open = arith.ori %est, %clos : i1
        %ok = arith.andi %found, %open : i1
        scf.if %ok {
          %head = layout.load %c, @vsock_conn::@rx_bytes : !llvm.ptr -> i64
          %tail = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
          %used = arith.subi %head, %tail : i64
          %size = arith.constant 65536 : i64
          %free = arith.subi %size, %used : i64
          %fits = arith.cmpi ule, %plen, %free : i64
          scf.if %fits {
            func.call @ring_put(%c, %payload, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %eom0 = arith.andi %flags, %c1 : i64
            %eom = arith.cmpi ne, %eom0, %c0 : i64
            %msgend = arith.andi %isseq, %eom : i1
            scf.if %msgend {
              func.call @msg_end(%c, %flags) : (!llvm.ptr, i64) -> ()
            }
            %rxd4 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
            func.call @wake(%rxd4) : (!llvm.ptr) -> ()
          } else {
            // The peer exceeded the credit we advertised.
            func.call @count(%c3) : (i64) -> ()
            func.call @send_rst(%c) : (!llvm.ptr) -> ()
            %econnreset = arith.constant -104 : i64
            func.call @close_with(%c, %econnreset) : (!llvm.ptr, i64) -> ()
          }
        }
        %bad = arith.xori %found, %true : i1
        scf.yield %bad : i1
      }
      case 6 {
        scf.if %found {
          layout.store %c0, %c, @vsock_conn::@credit_req : i64, !llvm.ptr
          %txd5 = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
          func.call @wake(%txd5) : (!llvm.ptr) -> ()
        }
        %bad = arith.xori %found, %true : i1
        scf.yield %bad : i1
      }
      case 7 {
        scf.if %found {
          func.call @send_credit(%c) : (!llvm.ptr) -> ()
        }
        %bad = arith.xori %found, %true : i1
        scf.yield %bad : i1
      }
      default {
        scf.yield %true : i1
      }
      // Any packet with credit may unblock a sender.
      scf.if %found {
        %txd6 = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
        func.call @wake(%txd6) : (!llvm.ptr) -> ()
      }
      %nr = arith.xori %isrst, %true : i1
      %answer = arith.andi %unknown, %nr : i1
      scf.if %answer {
        %s = func.call @send_pkt(%null, %c3, %c0, %null, %c0, %dport, %scid, %sport, %type) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        func.call @count(%c0) : (i64) -> ()
      }
    }
    scf.if %found0 {
      func.call @cunlock(%c, %cfl) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Posts receive buffer buf (4 KiB) on q; frees it when that fails.
  func.func private @rx_post(%q: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %size = arith.constant 4096 : i64
    %r = func.call @vq_post_in(%q, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi ne, %r, %c0 : i64
    scf.if %failed {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @vs_rxfail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // rxq callback (interrupt or poller context).  A buffer the closed device
  // returned (-EIO) is freed, any other one reposted.
  func.func private @rx_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %eio = arith.constant -5 : i64
    %dead = arith.cmpi eq, %len, %eio : i64
    %buf0 = llvm.inttoptr %tok : i64 to !llvm.ptr
    scf.if %dead {
      llvm.call @free(%buf0) : (!llvm.ptr) -> ()
    } else {
      func.call @rx_take(%tok, %len) : (i64, i64) -> ()
    }
    return
  }

  func.func private @rx_take(%tok: i64, %len: i64) {
    %hsz = layout.size @vsock_hdr
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %whole = arith.cmpi sge, %len, %hsz : i64
    scf.if %whole {
      %size = arith.constant 4096 : i64
      %n = arith.minui %len, %size : i64
      func.call @handle(%buf, %n) : (!llvm.ptr, i64) -> ()
    }
    %gq = llvm.mlir.addressof @vs_rxq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %r = func.call @rx_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }

  // Event buffer (4 bytes) on the event queue; freed when that fails.
  func.func private @ev_post(%q: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %r = func.call @vq_post_in(%q, %buf, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi ne, %r, %c0 : i64
    scf.if %failed {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // evq callback: VIRTIO_VSOCK_EVENT_TRANSPORT_RESET (0) closes every
  // connection and re-reads guest_cid (§5.10.6.7).
  func.func private @ev_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %nconn = arith.constant 32 : i64
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %whole = arith.cmpi sge, %len, %c4 : i64
    scf.if %whole {
      %id = llvm.load %buf {alignment = 4 : i64} : !llvm.ptr -> i32
      %z = arith.constant 0 : i32
      %reset = arith.cmpi eq, %id, %z : i32
      scf.if %reset {
        %m = llvm.mlir.addressof @vs_reset : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        // vs_lock keeps slots from being claimed while every live one is
        // closed, each under its own lock.
        %fl = func.call @tlock() : () -> i64
        %gd = llvm.mlir.addressof @vs_dev : !llvm.ptr
        %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %cid = llvm.call @virtio_cfg_read64(%dev, %c0) : (!llvm.ptr, i64) -> i64
        %gcid = llvm.mlir.addressof @vs_cid : !llvm.ptr
        llvm.store %cid, %gcid atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.for %i = %c0 to %nconn step %c1 : i64 {
          %c = func.call @conn(%i) : (i64) -> !llvm.ptr
          %cfl = func.call @clock(%c) : (!llvm.ptr) -> i64
          %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
          %live = arith.cmpi uge, %st, %c2 : i64
          scf.if %live {
            layout.store %c1, %c, @vsock_conn::@rst_sent : i64, !llvm.ptr
            %econnreset = arith.constant -104 : i64
            func.call @close_with(%c, %econnreset) : (!llvm.ptr, i64) -> ()
          }
          func.call @cunlock(%c, %cfl) : (!llvm.ptr, i64) -> ()
        }
        func.call @tunlock(%fl) : (i64) -> ()
      }
    }
    %gq = llvm.mlir.addressof @vs_evq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %r = func.call @ev_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }

  //===-- probe ---------------------------------------------------------===//

  func.func @vsock_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %size = arith.constant 4096 : i64
    %nconn = layout.constant @VSOCK_NCONN
    %csz = layout.size @vsock_conn
    %tab = arith.muli %nconn, %csz : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @vs_dev : !llvm.ptr
    %old = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      // VIRTIO_VSOCK_F_STREAM | VIRTIO_VSOCK_F_SEQPACKET
      %c3w = arith.constant 3 : i64
      %o = llvm.call @virtio_open(%pci, %c3w, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        // The table a removed device left (handles its owners still hold)
        // serves the new one.
        %gct = llvm.mlir.addressof @vs_conns : !llvm.ptr
        %kept = llvm.load %gct atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %fresh = llvm.icmp "eq" %kept, %null : !llvm.ptr
        %conns = scf.if %fresh -> (!llvm.ptr) {
          %x = llvm.call @alloc_zeroed(%tab) : (i64) -> !llvm.ptr
          scf.yield %x : !llvm.ptr
        } else {
          scf.yield %kept : !llvm.ptr
        }
        %rcp = work.fn_addr @rx_done
        %tcp = work.fn_addr @tx_done
        %ecp = work.fn_addr @ev_done
        %rxq = llvm.call @vq_create(%dev, %c0, %c0, %rcp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %txq = llvm.call @vq_create(%dev, %c1, %c0, %tcp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %evq = llvm.call @vq_create(%dev, %c2, %c0, %ecp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %a = llvm.icmp "ne" %rxq, %null : !llvm.ptr
        %b = llvm.icmp "ne" %txq, %null : !llvm.ptr
        %e = llvm.icmp "ne" %evq, %null : !llvm.ptr
        %t = llvm.icmp "ne" %conns, %null : !llvm.ptr
        %ab = arith.andi %a, %b : i1
        %et = arith.andi %e, %t : i1
        %qok = arith.andi %ab, %et : i1
        %r3 = scf.if %qok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          scf.if %dok {
            // guest_cid (le64) at configuration offset 0.
            %cid = llvm.call @virtio_cfg_read64(%dev, %c0) : (!llvm.ptr, i64) -> i64
            %gcid = llvm.mlir.addressof @vs_cid : !llvm.ptr
            llvm.store %cid, %gcid atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
            %seqb = arith.shrui %feat, %c1 : i64
            %seq = arith.andi %seqb, %c1 : i64
            %gseq = llvm.mlir.addressof @vs_seq : !llvm.ptr
            llvm.store %seq, %gseq atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %gc = llvm.mlir.addressof @vs_conns : !llvm.ptr
            llvm.store %conns, %gc atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %gr = llvm.mlir.addressof @vs_rxq : !llvm.ptr
            %gt = llvm.mlir.addressof @vs_txq : !llvm.ptr
            %ge = llvm.mlir.addressof @vs_evq : !llvm.ptr
            llvm.store %rxq, %gr atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %txq, %gt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %evq, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            scf.for %i = %c0 to %c32 step %c1 : i64 {
              %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
              %have = llvm.icmp "ne" %buf, %null : !llvm.ptr
              scf.if %have {
                %s = func.call @rx_post(%rxq, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
              }
            }
            scf.for %i = %c0 to %c4 step %c1 : i64 {
              %buf = llvm.call @alloc_zeroed(%c4) : (i64) -> !llvm.ptr
              %have = llvm.icmp "ne" %buf, %null : !llvm.ptr
              scf.if %have {
                %s = func.call @ev_post(%evq, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
              }
            }
          }
          scf.yield %d : i64
        } else {
          %own = arith.andi %t, %fresh : i1
          scf.if %own {
            llvm.call @free(%conns) : (!llvm.ptr) -> ()
          }
          scf.yield %enomem : i64
        }
        %vfail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %vfail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %ok = arith.cmpi eq, %rr, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @vs_msg : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %gcid = llvm.mlir.addressof @vs_cid : !llvm.ptr
        %cid = llvm.load %gcid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        llvm.call @putu64(%cid) : (i64) -> ()
        %mf = llvm.mlir.addressof @vs_msg_feat : !llvm.ptr
        llvm.call @puts(%mf) : (!llvm.ptr) -> ()
        %gd2 = llvm.mlir.addressof @vs_dev : !llvm.ptr
        %dev2 = llvm.load %gd2 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %feat = llvm.call @virtio_features(%dev2) : (!llvm.ptr) -> i64
        llvm.call @puthex(%feat) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      } else {
        %m = llvm.mlir.addressof @vs_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- blocking ------------------------------------------------------===//

  // Reaps every queue (needed for queues without an interrupt vector).
  func.func private @poll() {
    %null = llvm.mlir.zero : !llvm.ptr
    %gr = llvm.mlir.addressof @vs_rxq : !llvm.ptr
    %gt = llvm.mlir.addressof @vs_txq : !llvm.ptr
    %ge = llvm.mlir.addressof @vs_evq : !llvm.ptr
    %r = llvm.load %gr atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %t = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %e = llvm.load %ge atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %r, %null : !llvm.ptr
    scf.if %have {
      %a = llvm.call @vq_reap(%r) : (!llvm.ptr) -> i64
      %b = llvm.call @vq_reap(%t) : (!llvm.ptr) -> i64
      %c = llvm.call @vq_reap(%e) : (!llvm.ptr) -> i64
    }
    return
  }

  // Arms direction d's wait object (reset by the caller under the driver
  // lock) to fire at min(deadline, now + 10 ms) and blocks until woken.
  func.func private @sleep_on(%d: !llvm.ptr, %deadline: i64) {
    %tick = arith.constant 10000000 : i64
    %w = layout.addr %d, @vsock_dir::@wait : !llvm.ptr
    %t = layout.addr %d, @vsock_dir::@timer : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %soon = arith.addi %now, %tick : i64
    %at = arith.minsi %soon, %deadline : i64
    %x = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    %armed = llvm.call @timer_add(%t, %at) : (!llvm.ptr, i64) -> i1
    scf.if %armed {
      %v = work.wait %w
    }
    %y = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    return
  }

  func.func private @reset_wait(%d: !llvm.ptr) {
    %w = layout.addr %d, @vsock_dir::@wait : !llvm.ptr
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    return
  }

  func.func private @deadline(%ms: i64) -> i64 {
    %million = arith.constant 1000000 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %span = arith.muli %ms, %million : i64
    %d = arith.addi %now, %span : i64
    return %d : i64
  }

  func.func private @past(%deadline: i64) -> i1 {
    %now = llvm.call @monotonic_ns() : () -> i64
    %p = arith.cmpi sgt, %now, %deadline : i64
    return %p : i1
  }

  //===-- socket API ----------------------------------------------------===//

  func.func @vsock_local_cid() -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @vs_dev : !llvm.ptr
    %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %gcid = llvm.mlir.addressof @vs_cid : !llvm.ptr
    %cid = llvm.load %gcid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.select %nodev, %enodev, %cid : i64
    return %r : i64
  }

  func.func private @nodev() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @vs_dev : !llvm.ptr
    %t = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %n = llvm.icmp "eq" %t, %null : !llvm.ptr
    return %n : i1
  }

  func.func @vsock_seqpacket() -> i1 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @vs_seq : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.cmpi ne, %v, %c0 : i64
    return %r : i1
  }

  // Whether a socket of `type` can be opened: 0, -ENODEV without a device,
  // -EINVAL for an unknown type, -EOPNOTSUPP for SEQPACKET without the
  // feature.
  func.func private @open_check(%type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %nd = func.call @nodev() : () -> i1
    %seq = func.call @vsock_seqpacket() : () -> i1
    %isstream = arith.cmpi eq, %type, %c1 : i64
    %isseq = arith.cmpi eq, %type, %c2 : i64
    %known = arith.ori %isstream, %isseq : i1
    %true = arith.constant true
    %noseq = arith.xori %seq, %true : i1
    %unsup = arith.andi %isseq, %noseq : i1
    %e0 = arith.select %unsup, %eopnotsupp, %c0 : i64
    %e1 = arith.select %known, %e0, %einval : i64
    %e2 = arith.select %nd, %enodev, %e1 : i64
    return %e2 : i64
  }

  func.func @vsock_listen(%port: i64, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eaddrinuse = arith.constant -98 : i64
    %false = arith.constant false
    %oe = func.call @open_check(%type) : (i64) -> i64
    %nd = arith.cmpi ne, %oe, %c0 : i64
    %r = scf.if %nd -> (i64) {
      scf.yield %oe : i64
    } else {
      %irqlk15 = llvm.mlir.addressof @vs_lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%irqlk15) : (!llvm.ptr) -> i64
      %l = func.call @find_listener(%port) : (i64) -> i64
      %used = arith.cmpi sge, %l, %c0 : i64
      %rr = scf.if %used -> (i64) {
        scf.yield %eaddrinuse : i64
      } else {
        %h = func.call @claim(%c1, %port, %c0, %c0, %false, %type) : (i64, i64, i64, i64, i1, i64) -> i64
        scf.yield %h : i64
      }
      %irqlk28 = llvm.mlir.addressof @vs_lock : !llvm.ptr
      func.call @spin_unlock_irqrestore(%irqlk28, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @vsock_accept(%l: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nconn = arith.constant 32 : i64
    %neg = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lc = func.call @conn(%l) : (i64) -> !llvm.ptr
    %nolc = llvm.icmp "eq" %lc, %null : !llvm.ptr
    %r = scf.if %nolc -> (i64) {
      scf.yield %einval : i64
    } else {
      %dl = func.call @deadline(%ms) : (i64) -> i64
      %v = scf.while (%st = %pending) : (i64) -> i64 {
        %go = arith.cmpi eq, %st, %pending : i64
        scf.condition(%go) %st : i64
      } do {
      ^bb0(%st2: i64):
        func.call @poll() : () -> ()
        %irqlk16 = llvm.mlir.addressof @vs_lock : !llvm.ptr
        %fl = func.call @spin_lock_irqsave(%irqlk16) : (!llvm.ptr) -> i64
        %lst = layout.load %lc, @vsock_conn::@state : !llvm.ptr -> i64
        %islis = arith.cmpi eq, %lst, %c1 : i64
        %child = scf.for %i = %c0 to %nconn step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
          %c = func.call @conn(%i) : (i64) -> !llvm.ptr
          %cs = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
          %par = layout.load %c, @vsock_conn::@listener : !llvm.ptr -> !llvm.ptr
          %un = layout.load %c, @vsock_conn::@unaccepted : !llvm.ptr -> i64
          %used = arith.cmpi ne, %cs, %c0 : i64
          %mine = llvm.icmp "eq" %par, %lc : !llvm.ptr
          %pend = arith.cmpi ne, %un, %c0 : i64
          %a = arith.andi %used, %mine : i1
          %b = arith.andi %a, %pend : i1
          %first = arith.cmpi slt, %acc, %c0 : i64
          %take = arith.andi %b, %first : i1
          %x = arith.select %take, %i, %acc : i64
          scf.yield %x : i64
        }
        %got = arith.cmpi sge, %child, %c0 : i64
        scf.if %got {
          %c = func.call @conn(%child) : (i64) -> !llvm.ptr
          layout.store %c0, %c, @vsock_conn::@unaccepted : i64, !llvm.ptr
        }
        %late = func.call @past(%dl) : (i64) -> i1
        %true = arith.constant true
        %notlis = arith.xori %islis, %true : i1
        %nogot = arith.xori %got, %true : i1
        %wait = arith.andi %nogot, %islis : i1
        %sleep0 = arith.xori %late, %true : i1
        %sleep = arith.andi %wait, %sleep0 : i1
        scf.if %sleep {
          %rxd7 = layout.addr %lc, @vsock_conn::@rx : !llvm.ptr
          func.call @reset_wait(%rxd7) : (!llvm.ptr) -> ()
        }
        %irqlk29 = llvm.mlir.addressof @vs_lock : !llvm.ptr
        func.call @spin_unlock_irqrestore(%irqlk29, %fl) : (!llvm.ptr, i64) -> ()
        scf.if %sleep {
          %rxd8 = layout.addr %lc, @vsock_conn::@rx : !llvm.ptr
          func.call @sleep_on(%rxd8, %dl) : (!llvm.ptr, i64) -> ()
        }
        %e1 = arith.select %late, %etimedout, %pending : i64
        %e2 = arith.select %notlis, %einval, %e1 : i64
        %res = arith.select %got, %child, %e2 : i64
        scf.yield %res : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @vsock_connect(%cid: i64, %port: i64, %type: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %true = arith.constant true
    %oe = func.call @open_check(%type) : (i64) -> i64
    %nd = arith.cmpi ne, %oe, %c0 : i64
    %r = scf.if %nd -> (i64) {
      scf.yield %oe : i64
    } else {
      // vs_lock: the port choice and the slot claim.
      %fl = func.call @tlock() : () -> i64
      // Ephemeral local port: next free one from 49152 up (wrapping).
      %gp = llvm.mlir.addressof @vs_next_port : !llvm.ptr
      %lport = scf.while (%k = %c0) : (i64) -> i64 {
        %p = llvm.load %gp : !llvm.ptr -> i64
        %p1 = arith.addi %p, %c1 : i64
        %top = arith.constant 65535 : i64
        %low = arith.constant 49152 : i64
        %wrap = arith.cmpi ugt, %p1, %top : i64
        %pn = arith.select %wrap, %low, %p1 : i64
        llvm.store %pn, %gp : i64, !llvm.ptr
        %inuse = func.call @find_conn(%p, %cid, %port) : (i64, i64, i64) -> i64
        %busy = arith.cmpi sge, %inuse, %c0 : i64
        scf.condition(%busy) %p : i64
      } do {
      ^bb0(%p: i64):
        scf.yield %c0 : i64
      }
      %h = func.call @claim(%c2, %lport, %cid, %port, %true, %type) : (i64, i64, i64, i64, i1, i64) -> i64
      %ok = arith.cmpi sge, %h, %c0 : i64
      scf.if %ok {
        %c = func.call @conn(%h) : (i64) -> !llvm.ptr
        %cfl = func.call @clock(%c) : (!llvm.ptr) -> i64
        %s = func.call @send_ctl(%c, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
        func.call @cunlock(%c, %cfl) : (!llvm.ptr, i64) -> ()
      }
      func.call @tunlock(%fl) : (i64) -> ()
      %rr = scf.if %ok -> (i64) {
        %c = func.call @conn(%h) : (i64) -> !llvm.ptr
        %dl = func.call @deadline(%ms) : (i64) -> i64
        %v = scf.while (%st = %pending) : (i64) -> i64 {
          %go = arith.cmpi eq, %st, %pending : i64
          scf.condition(%go) %st : i64
        } do {
        ^bb0(%st2: i64):
          func.call @poll() : () -> ()
          %fl2 = func.call @clock(%c) : (!llvm.ptr) -> i64
          %s = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
          %est = arith.cmpi eq, %s, %c3 : i64
          %closed = arith.cmpi eq, %s, %c5 : i64
          %err = layout.load %c, @vsock_conn::@err : !llvm.ptr -> i64
          %late = func.call @past(%dl) : (i64) -> i1
          %done = arith.ori %est, %closed : i1
          %stop = arith.ori %done, %late : i1
          %cont = arith.xori %stop, %true : i1
          scf.if %cont {
            %rxd9 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
            func.call @reset_wait(%rxd9) : (!llvm.ptr) -> ()
          }
          // Refused, reset or timed out: give the slot back (CLOSED first,
          // so a RESPONSE arriving before the release finds no
          // connection to complete).
          %fail = arith.xori %est, %true : i1
          %give = arith.andi %fail, %stop : i1
          scf.if %give {
            %waiting = arith.xori %closed, %true : i1
            scf.if %waiting {
              func.call @send_rst(%c) : (!llvm.ptr) -> ()
              layout.store %c5, %c, @vsock_conn::@state : i64, !llvm.ptr
            }
          }
          func.call @cunlock(%c, %fl2) : (!llvm.ptr, i64) -> ()
          scf.if %give {
            func.call @release_slot(%c) : (!llvm.ptr) -> ()
          }
          scf.if %cont {
            %rxd10 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
            func.call @sleep_on(%rxd10, %dl) : (!llvm.ptr, i64) -> ()
          }
          %e1 = arith.select %closed, %err, %etimedout : i64
          %e2 = arith.select %stop, %e1, %pending : i64
          %res = arith.select %est, %h, %e2 : i64
          scf.yield %res : i64
        }
        scf.yield %v : i64
      } else {
        scf.yield %h : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Credit the peer gives us now: peer_buf_alloc - (tx_cnt - peer_fwd_cnt)
  // in 32-bit arithmetic.
  func.func private @peer_credit(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m32 = arith.constant 4294967295 : i64
    %ba = layout.load %c, @vsock_conn::@peer_buf_alloc : !llvm.ptr -> i64
    %fwd = layout.load %c, @vsock_conn::@peer_fwd_cnt : !llvm.ptr -> i64
    %tx = layout.load %c, @vsock_conn::@tx_cnt : !llvm.ptr -> i64
    %d = arith.subi %tx, %fwd : i64
    %inflight = arith.andi %d, %m32 : i64
    %over = arith.cmpi ugt, %inflight, %ba : i64
    %cr = arith.subi %ba, %inflight : i64
    %r = arith.select %over, %c0, %cr : i64
    return %r : i64
  }

  // -EOPNOTSUPP when handle h names a connection of another socket type
  // than `type`, else 0 (the operation reports bad handles itself).
  func.func private @type_err(%h: i64, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %r = scf.if %noc -> (i64) {
      scf.yield %c0 : i64
    } else {
      %t = layout.load %c, @vsock_conn::@type : !llvm.ptr -> i64
      %same = arith.cmpi eq, %t, %type : i64
      %e = arith.select %same, %c0, %eopnotsupp : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @vsock_send(%h: i64, %buf: !llvm.ptr, %len: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %te = func.call @type_err(%h, %c1) : (i64, i64) -> i64
    %bad = arith.cmpi ne, %te, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %te : i64
    } else {
      %v = func.call @stream_send(%h, %buf, %len, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @stream_send(%h: i64, %buf: !llvm.ptr, %len: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %maxpay = arith.constant 4096 : i64
    %einval = arith.constant -22 : i64
    %epipe = arith.constant -32 : i64
    %etimedout = arith.constant -110 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %neg = arith.cmpi slt, %len, %c0 : i64
    %bad = arith.ori %noc, %neg : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %dl = func.call @deadline(%ms) : (i64) -> i64
      // (bytes sent, error or 0); loop while sent < len and no error.
      %res:2 = scf.while (%sent = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %sent, %len : i64
        %noerr = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %noerr : i1
        scf.condition(%go) %sent, %err : i64, i64
      } do {
      ^bb0(%s0: i64, %e0: i64):
        func.call @poll() : () -> ()
        %irqlk19 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
        %fl = func.call @spin_lock_irqsave(%irqlk19) : (!llvm.ptr) -> i64
        %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
        %est = arith.cmpi eq, %st, %c3 : i64
        %ps = layout.load %c, @vsock_conn::@peer_shut : !llvm.ptr -> i64
        %ls = layout.load %c, @vsock_conn::@local_shut : !llvm.ptr -> i64
        %prcv = arith.andi %ps, %c1 : i64
        %lsnd = arith.andi %ls, %c2 : i64
        %peerdone = arith.cmpi ne, %prcv, %c0 : i64
        %wedone = arith.cmpi ne, %lsnd, %c0 : i64
        %shut = arith.ori %peerdone, %wedone : i1
        %closed = arith.cmpi eq, %st, %c5 : i64
        %cerr = layout.load %c, @vsock_conn::@err : !llvm.ptr -> i64
        %haserr = arith.cmpi ne, %cerr, %c0 : i64
        %reset = arith.andi %closed, %haserr : i1
        %e1 = arith.select %reset, %cerr, %epipe : i64
        %nest = arith.xori %est, %true : i1
        %broken = arith.ori %nest, %shut : i1
        %credit = func.call @peer_credit(%c) : (!llvm.ptr) -> i64
        %left = arith.subi %len, %s0 : i64
        %n0 = arith.minui %left, %credit : i64
        %n = arith.minui %n0, %maxpay : i64
        %can = arith.cmpi ugt, %n, %c0 : i64
        %nb = arith.xori %broken, %true : i1
        %sendnow = arith.andi %nb, %can : i1
        %sent1 = scf.if %sendnow -> (i64) {
          %src = llvm.getelementptr %buf[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %x = func.call @send_pkt(%c, %c5, %c0, %src, %n, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %okx = arith.cmpi eq, %x, %c0 : i64
          %tx = layout.load %c, @vsock_conn::@tx_cnt : !llvm.ptr -> i64
          %tx1 = arith.addi %tx, %n : i64
          %txn = arith.select %okx, %tx1, %tx : i64
          layout.store %txn, %c, @vsock_conn::@tx_cnt : i64, !llvm.ptr
          %add = arith.select %okx, %n, %c0 : i64
          %sx = arith.addi %s0, %add : i64
          scf.yield %sx : i64
        } else {
          scf.yield %s0 : i64
        }
        // No credit: ask once, then sleep until the peer's next packet.
        %nocan = arith.xori %can, %true : i1
        %starve = arith.andi %nb, %nocan : i1
        %late = func.call @past(%dl) : (i64) -> i1
        %nlate = arith.xori %late, %true : i1
        %sleep = arith.andi %starve, %nlate : i1
        scf.if %sleep {
          %asked = layout.load %c, @vsock_conn::@credit_req : !llvm.ptr -> i64
          %fresh = arith.cmpi eq, %asked, %c0 : i64
          scf.if %fresh {
            layout.store %c1, %c, @vsock_conn::@credit_req : i64, !llvm.ptr
            %x = func.call @send_ctl(%c, %c7, %c0) : (!llvm.ptr, i64, i64) -> i64
            func.call @count(%c2) : (i64) -> ()
          }
          %txd11 = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
          func.call @reset_wait(%txd11) : (!llvm.ptr) -> ()
        }
        %irqlk32 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
        func.call @spin_unlock_irqrestore(%irqlk32, %fl) : (!llvm.ptr, i64) -> ()
        scf.if %sleep {
          %txd12 = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
          func.call @sleep_on(%txd12, %dl) : (!llvm.ptr, i64) -> ()
        }
        %timeout = arith.andi %starve, %late : i1
        %ea = arith.select %timeout, %etimedout, %c0 : i64
        %eb = arith.select %broken, %e1, %ea : i64
        scf.yield %sent1, %eb : i64, i64
      }
      // Bytes sent win over a later error.
      %some = arith.cmpi sgt, %res#0, %c0 : i64
      %v = arith.select %some, %res#0, %res#1 : i64
      %all = arith.cmpi eq, %len, %c0 : i64
      %v2 = arith.select %all, %c0, %v : i64
      scf.yield %v2 : i64
    }
    return %r : i64
  }

  func.func @vsock_recv(%h: i64, %buf: !llvm.ptr, %max: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %te = func.call @type_err(%h, %c1) : (i64, i64) -> i64
    %bad = arith.cmpi ne, %te, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %te : i64
    } else {
      %v = func.call @stream_recv(%h, %buf, %max, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @stream_recv(%h: i64, %buf: !llvm.ptr, %max: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %neg = arith.cmpi slt, %max, %c0 : i64
    %bad = arith.ori %noc, %neg : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %dl = func.call @deadline(%ms) : (i64) -> i64
      %v = scf.while (%st = %pending) : (i64) -> i64 {
        %go = arith.cmpi eq, %st, %pending : i64
        scf.condition(%go) %st : i64
      } do {
      ^bb0(%st2: i64):
        func.call @poll() : () -> ()
        %irqlk20 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
        %fl = func.call @spin_lock_irqsave(%irqlk20) : (!llvm.ptr) -> i64
        %s = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
        %head = layout.load %c, @vsock_conn::@rx_bytes : !llvm.ptr -> i64
        %tail = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
        %avail = arith.subi %head, %tail : i64
        %has = arith.cmpi ugt, %avail, %c0 : i64
        %got = scf.if %has -> (i64) {
          %n = func.call @ring_get(%c, %buf, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %open = arith.cmpi eq, %s, %c3 : i64
          scf.if %open {
            func.call @maybe_credit(%c) : (!llvm.ptr) -> ()
          }
          scf.yield %n : i64
        } else {
          scf.yield %c0 : i64
        }
        %ps = layout.load %c, @vsock_conn::@peer_shut : !llvm.ptr -> i64
        %psnd = arith.andi %ps, %c2 : i64
        %eof = arith.cmpi ne, %psnd, %c0 : i64
        %closed = arith.cmpi eq, %s, %c5 : i64
        %closing = arith.cmpi eq, %s, %c4 : i64
        %cerr = layout.load %c, @vsock_conn::@err : !llvm.ptr -> i64
        %ended0 = arith.ori %eof, %closed : i1
        %ended = arith.ori %ended0, %closing : i1
        %late = func.call @past(%dl) : (i64) -> i1
        %nohas = arith.xori %has, %true : i1
        %nend = arith.xori %ended, %true : i1
        %wait = arith.andi %nohas, %nend : i1
        %nlate = arith.xori %late, %true : i1
        %sleep = arith.andi %wait, %nlate : i1
        scf.if %sleep {
          %rxd13 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
          func.call @reset_wait(%rxd13) : (!llvm.ptr) -> ()
        }
        %irqlk33 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
        func.call @spin_unlock_irqrestore(%irqlk33, %fl) : (!llvm.ptr, i64) -> ()
        scf.if %sleep {
          %rxd14 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
          func.call @sleep_on(%rxd14, %dl) : (!llvm.ptr, i64) -> ()
        }
        // Data, else end of stream (0 or the reset error), else timeout.
        %fin = arith.select %closed, %cerr, %c0 : i64
        %e1 = arith.select %late, %etimedout, %pending : i64
        %e2 = arith.select %ended, %fin, %e1 : i64
        %res = arith.select %has, %got, %e2 : i64
        scf.yield %res : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- SEQPACKET messages ---------------------------------------------===//

  // Queues the RW packets of one message of len bytes at buf (c's lock
  // held, the peer's credit covers len): payloads of up to 4 KiB, the last
  // flagged EOM, and EOR when flags has VSOCK_MSG_EOR; a zero-length
  // message is one empty EOM packet.  Returns 0 or the error of the packet
  // that could not be queued; when that happens after the first packet the
  // connection is reset (the peer holds a message without its end).
  func.func private @send_msg_pkts(%c: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %maxpay = arith.constant 4096 : i64
    %true = arith.constant true
    %false = arith.constant false
    %eor0 = arith.andi %flags, %c1 : i64
    %eor = arith.shli %eor0, %c1 : i64
    // VIRTIO_VSOCK_SEQ_EOM 1 | VIRTIO_VSOCK_SEQ_EOR 2
    %lastfl = arith.ori %eor, %c1 : i64
    %res:3 = scf.while (%off = %c0, %err = %c0, %first = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi ult, %off, %len : i64
      %want = arith.ori %more, %first : i1
      %noerr = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %want, %noerr : i1
      scf.condition(%go) %off, %err, %first : i64, i64, i1
    } do {
    ^bb0(%o0: i64, %e0: i64, %f0: i1):
      %left = arith.subi %len, %o0 : i64
      %n = arith.minui %left, %maxpay : i64
      %end = arith.addi %o0, %n : i64
      %last = arith.cmpi eq, %end, %len : i64
      %fl = arith.select %last, %lastfl, %c0 : i64
      %src = llvm.getelementptr %buf[%o0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = func.call @send_pkt(%c, %c5, %fl, %src, %n, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        %tx = layout.load %c, @vsock_conn::@tx_cnt : !llvm.ptr -> i64
        %tx1 = arith.addi %tx, %n : i64
        layout.store %tx1, %c, @vsock_conn::@tx_cnt : i64, !llvm.ptr
      }
      // Bytes queued so far (the failed packet's are not).
      %next = arith.select %ok, %end, %o0 : i64
      scf.yield %next, %x, %false : i64, i64, i1
    }
    %failed = arith.cmpi ne, %res#1, %c0 : i64
    %sentsome = arith.cmpi ugt, %res#0, %c0 : i64
    %partial = arith.andi %failed, %sentsome : i1
    scf.if %partial {
      func.call @send_rst(%c) : (!llvm.ptr) -> ()
      func.call @close_with(%c, %res#1) : (!llvm.ptr, i64) -> ()
    }
    return %res#1 : i64
  }

  func.func @vsock_sendmsg(%h: i64, %buf: !llvm.ptr, %len: i64, %flags: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %epipe = arith.constant -32 : i64
    %emsgsize = arith.constant -90 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %neg = arith.cmpi slt, %len, %c0 : i64
    %bad = arith.ori %noc, %neg : i1
    %te = func.call @type_err(%h, %c2) : (i64, i64) -> i64
    %wrong = arith.cmpi ne, %te, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %r0 = scf.if %wrong -> (i64) {
        scf.yield %te : i64
      } else {
        %dl = func.call @deadline(%ms) : (i64) -> i64
        %v = scf.while (%st = %pending) : (i64) -> i64 {
          %go = arith.cmpi eq, %st, %pending : i64
          scf.condition(%go) %st : i64
        } do {
        ^bb0(%st2: i64):
          func.call @poll() : () -> ()
          %lk = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
          %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %s = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
          %est = arith.cmpi eq, %s, %c3 : i64
          %ps = layout.load %c, @vsock_conn::@peer_shut : !llvm.ptr -> i64
          %ls = layout.load %c, @vsock_conn::@local_shut : !llvm.ptr -> i64
          %prcv = arith.andi %ps, %c1 : i64
          %lsnd = arith.andi %ls, %c2 : i64
          %peerdone = arith.cmpi ne, %prcv, %c0 : i64
          %wedone = arith.cmpi ne, %lsnd, %c0 : i64
          %shut = arith.ori %peerdone, %wedone : i1
          %closed = arith.cmpi eq, %s, %c5 : i64
          %cerr = layout.load %c, @vsock_conn::@err : !llvm.ptr -> i64
          %haserr = arith.cmpi ne, %cerr, %c0 : i64
          %reset = arith.andi %closed, %haserr : i1
          %e1 = arith.select %reset, %cerr, %epipe : i64
          %nest = arith.xori %est, %true : i1
          %broken = arith.ori %nest, %shut : i1
          %nb = arith.xori %broken, %true : i1
          %ba = layout.load %c, @vsock_conn::@peer_buf_alloc : !llvm.ptr -> i64
          %big = arith.cmpi ugt, %len, %ba : i64
          %toobig = arith.andi %nb, %big : i1
          %fits = arith.xori %big, %true : i1
          %usable = arith.andi %nb, %fits : i1
          %credit = func.call @peer_credit(%c) : (!llvm.ptr) -> i64
          %can = arith.cmpi uge, %credit, %len : i64
          %sendnow = arith.andi %usable, %can : i1
          %sent = scf.if %sendnow -> (i64) {
            %x = func.call @send_msg_pkts(%c, %buf, %len, %flags) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %okx = arith.cmpi eq, %x, %c0 : i64
            %y = arith.select %okx, %len, %x : i64
            scf.yield %y : i64
          } else {
            scf.yield %c0 : i64
          }
          // Not enough credit for the whole message: ask once, then sleep
          // until the peer's next packet.
          %nocan = arith.xori %can, %true : i1
          %starve = arith.andi %usable, %nocan : i1
          %late = func.call @past(%dl) : (i64) -> i1
          %nlate = arith.xori %late, %true : i1
          %sleep = arith.andi %starve, %nlate : i1
          scf.if %sleep {
            %asked = layout.load %c, @vsock_conn::@credit_req : !llvm.ptr -> i64
            %fresh = arith.cmpi eq, %asked, %c0 : i64
            scf.if %fresh {
              layout.store %c1, %c, @vsock_conn::@credit_req : i64, !llvm.ptr
              %x = func.call @send_ctl(%c, %c7, %c0) : (!llvm.ptr, i64, i64) -> i64
              func.call @count(%c2) : (i64) -> ()
            }
            %txd = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
            func.call @reset_wait(%txd) : (!llvm.ptr) -> ()
          }
          %lk2 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
          func.call @spin_unlock_irqrestore(%lk2, %fl) : (!llvm.ptr, i64) -> ()
          scf.if %sleep {
            %txd2 = layout.addr %c, @vsock_conn::@tx : !llvm.ptr
            func.call @sleep_on(%txd2, %dl) : (!llvm.ptr, i64) -> ()
          }
          %timeout = arith.andi %starve, %late : i1
          %ra = arith.select %timeout, %etimedout, %pending : i64
          %rb = arith.select %sendnow, %sent, %ra : i64
          %rc = arith.select %toobig, %emsgsize, %rb : i64
          %rd = arith.select %broken, %e1, %rc : i64
          scf.yield %rd : i64
        }
        scf.yield %v : i64
      }
      scf.yield %r0 : i64
    }
    return %r : i64
  }

  // Takes the oldest whole message of c (c's lock held, one is queued):
  // copies min(length, max) bytes to buf, consumes the rest.  Returns the
  // message length and its VSOCK_MSG_* flags.
  func.func private @take_msg(%c: !llvm.ptr, %buf: !llvm.ptr, %max: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %nm = layout.constant @VSOCK_SEQ_MSGS
    %mask = arith.subi %nm, %c1 : i64
    %head = layout.load %c, @vsock_conn::@msg_head : !llvm.ptr -> i64
    %slot = arith.andi %head, %mask : i64
    %msgs = layout.load %c, @vsock_conn::@msgs : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %msgs[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %rec = llvm.load %p : !llvm.ptr -> i64
    %end = arith.andi %rec, %m32 : i64
    %eor0 = arith.shrui %rec, %c32 : i64
    %eor = arith.andi %eor0, %c1 : i64
    %tail = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
    %d = arith.subi %end, %tail : i64
    %len = arith.andi %d, %m32 : i64
    %n = arith.minui %len, %max : i64
    %got = func.call @ring_get(%c, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rest = arith.subi %len, %n : i64
    %fwd = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
    %fwd1 = arith.addi %fwd, %rest : i64
    layout.store %fwd1, %c, @vsock_conn::@fwd_cnt : i64, !llvm.ptr
    %h1 = arith.addi %head, %c1 : i64
    layout.store %h1, %c, @vsock_conn::@msg_head : i64, !llvm.ptr
    %trunc = arith.cmpi ugt, %len, %max : i64
    %tf = arith.select %trunc, %c2, %c0 : i64
    %f0 = arith.ori %eor, %c4 : i64
    %f = arith.ori %f0, %tf : i64
    return %len, %f : i64, i64
  }

  func.func @vsock_recvmsg(%h: i64, %buf: !llvm.ptr, %max: i64, %ms: i64, %flags_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %c0, %flags_out : i64, !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %neg = arith.cmpi slt, %max, %c0 : i64
    %bad = arith.ori %noc, %neg : i1
    %te = func.call @type_err(%h, %c2) : (i64, i64) -> i64
    %wrong = arith.cmpi ne, %te, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %r0 = scf.if %wrong -> (i64) {
        scf.yield %te : i64
      } else {
        %dl = func.call @deadline(%ms) : (i64) -> i64
        %v = scf.while (%st = %pending) : (i64) -> i64 {
          %go = arith.cmpi eq, %st, %pending : i64
          scf.condition(%go) %st : i64
        } do {
        ^bb0(%st2: i64):
          func.call @poll() : () -> ()
          %lk = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
          %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %s = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
          %mh = layout.load %c, @vsock_conn::@msg_head : !llvm.ptr -> i64
          %mt = layout.load %c, @vsock_conn::@msg_tail : !llvm.ptr -> i64
          %has = arith.cmpi ne, %mh, %mt : i64
          %got:2 = scf.if %has -> (i64, i64) {
            %m:2 = func.call @take_msg(%c, %buf, %max) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
            llvm.store %m#1, %flags_out : i64, !llvm.ptr
            %open = arith.cmpi eq, %s, %c3 : i64
            scf.if %open {
              func.call @maybe_credit(%c) : (!llvm.ptr) -> ()
            }
            scf.yield %m#0, %m#1 : i64, i64
          } else {
            scf.yield %c0, %c0 : i64, i64
          }
          %ps = layout.load %c, @vsock_conn::@peer_shut : !llvm.ptr -> i64
          %psnd = arith.andi %ps, %c2 : i64
          %eof = arith.cmpi ne, %psnd, %c0 : i64
          %closed = arith.cmpi eq, %s, %c5 : i64
          %closing = arith.cmpi eq, %s, %c4 : i64
          %cerr = layout.load %c, @vsock_conn::@err : !llvm.ptr -> i64
          %ended0 = arith.ori %eof, %closed : i1
          %ended = arith.ori %ended0, %closing : i1
          %late = func.call @past(%dl) : (i64) -> i1
          %nohas = arith.xori %has, %true : i1
          %nend = arith.xori %ended, %true : i1
          %wait = arith.andi %nohas, %nend : i1
          %nlate = arith.xori %late, %true : i1
          %sleep = arith.andi %wait, %nlate : i1
          scf.if %sleep {
            %rxd = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
            func.call @reset_wait(%rxd) : (!llvm.ptr) -> ()
          }
          %lk2 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
          func.call @spin_unlock_irqrestore(%lk2, %fl) : (!llvm.ptr, i64) -> ()
          scf.if %sleep {
            %rxd2 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
            func.call @sleep_on(%rxd2, %dl) : (!llvm.ptr, i64) -> ()
          }
          // A message, else the end (0 or the reset error), else timeout.
          %fin = arith.select %closed, %cerr, %c0 : i64
          %e1 = arith.select %late, %etimedout, %pending : i64
          %e2 = arith.select %ended, %fin, %e1 : i64
          %res = arith.select %has, %got#0, %e2 : i64
          scf.yield %res : i64
        }
        scf.yield %v : i64
      }
      scf.yield %r0 : i64
    }
    return %r : i64
  }

  func.func @vsock_shutdown(%h: i64, %flags: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %enotconn = arith.constant -107 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %r = scf.if %noc -> (i64) {
      scf.yield %einval : i64
    } else {
      %irqlk21 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%irqlk21) : (!llvm.ptr) -> i64
      %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      %est = arith.cmpi eq, %st, %c3 : i64
      %rr = scf.if %est -> (i64) {
        %f = arith.andi %flags, %c3 : i64
        %ls = layout.load %c, @vsock_conn::@local_shut : !llvm.ptr -> i64
        %ls1 = arith.ori %ls, %f : i64
        layout.store %ls1, %c, @vsock_conn::@local_shut : i64, !llvm.ptr
        %s = func.call @send_ctl(%c, %c4, %f) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %s : i64
      } else {
        scf.yield %enotconn : i64
      }
      %irqlk34 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
      func.call @spin_unlock_irqrestore(%irqlk34, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @vsock_close(%h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %two_s = arith.constant 2000 : i64
    %nconn = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %r = scf.if %noc -> (i64) {
      scf.yield %einval : i64
    } else {
      // vs_lock for the listen/accept table: a listener drops the
      // connections nobody accepted (each under its own lock).
      %tfl = func.call @tlock() : () -> i64
      %st0 = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      %free = arith.cmpi eq, %st0, %c0 : i64
      %lis = arith.cmpi eq, %st0, %c1 : i64
      scf.if %lis {
        scf.for %i = %c0 to %nconn step %c1 : i64 {
          %k = func.call @conn(%i) : (i64) -> !llvm.ptr
          %ks = layout.load %k, @vsock_conn::@state : !llvm.ptr -> i64
          %par = layout.load %k, @vsock_conn::@listener : !llvm.ptr -> !llvm.ptr
          %un = layout.load %k, @vsock_conn::@unaccepted : !llvm.ptr -> i64
          %used = arith.cmpi ne, %ks, %c0 : i64
          %mine = llvm.icmp "eq" %par, %c : !llvm.ptr
          %pend = arith.cmpi ne, %un, %c0 : i64
          %a = arith.andi %used, %mine : i1
          %b = arith.andi %a, %pend : i1
          scf.if %b {
            %kfl = func.call @clock(%k) : (!llvm.ptr) -> i64
            func.call @send_rst(%k) : (!llvm.ptr) -> ()
            func.call @release(%k) : (!llvm.ptr) -> ()
            func.call @cunlock(%k, %kfl) : (!llvm.ptr, i64) -> ()
          }
        }
      }
      func.call @tunlock(%tfl) : (i64) -> ()
      %fl = func.call @clock(%c) : (!llvm.ptr) -> i64
      %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      %est = arith.cmpi eq, %st, %c3 : i64
      %rstd = layout.load %c, @vsock_conn::@rst_sent : !llvm.ptr -> i64
      %gone = arith.cmpi ne, %rstd, %c0 : i64
      // Clean disconnect for a live connection the peer has not reset.
      %ngone = arith.xori %gone, %true : i1
      %orderly = arith.andi %est, %ngone : i1
      scf.if %orderly {
        %s = func.call @send_ctl(%c, %c4, %c3) : (!llvm.ptr, i64, i64) -> i64
        layout.store %c4, %c, @vsock_conn::@state : i64, !llvm.ptr
      }
      func.call @cunlock(%c, %fl) : (!llvm.ptr, i64) -> ()
      scf.if %orderly {
        %dl = func.call @deadline(%two_s) : (i64) -> i64
        scf.while : () -> () {
          func.call @poll() : () -> ()
          %fl2 = func.call @clock(%c) : (!llvm.ptr) -> i64
          %s2 = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
          %done = arith.cmpi eq, %s2, %c5 : i64
          %late = func.call @past(%dl) : (i64) -> i1
          %stop = arith.ori %done, %late : i1
          %cont = arith.xori %stop, %true : i1
          scf.if %cont {
            %rxd15 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
            func.call @reset_wait(%rxd15) : (!llvm.ptr) -> ()
          }
          func.call @cunlock(%c, %fl2) : (!llvm.ptr, i64) -> ()
          scf.if %cont {
            %rxd16 = layout.addr %c, @vsock_conn::@rx : !llvm.ptr
            func.call @sleep_on(%rxd16, %dl) : (!llvm.ptr, i64) -> ()
          }
          scf.condition(%cont)
        } do {
          scf.yield
        }
      }
      %tfl3 = func.call @tlock() : () -> i64
      %fl3 = func.call @clock(%c) : (!llvm.ptr) -> i64
      %nfree = arith.xori %free, %true : i1
      scf.if %nfree {
        // No RST from the peer (or a connection never established): send
        // ours unless one already went either way.
        %s3 = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
        %notlis = arith.cmpi ne, %s3, %c1 : i64
        scf.if %notlis {
          func.call @send_rst(%c) : (!llvm.ptr) -> ()
        }
        func.call @release(%c) : (!llvm.ptr) -> ()
      }
      func.call @cunlock(%c, %fl3) : (!llvm.ptr, i64) -> ()
      func.call @tunlock(%tfl3) : (i64) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @vsock_conn_info(%h: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %bufalloc = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c = func.call @conn(%h) : (i64) -> !llvm.ptr
    %noc = llvm.icmp "eq" %c, %null : !llvm.ptr
    %r = scf.if %noc -> (i64) {
      scf.yield %einval : i64
    } else {
      %irqlk25 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%irqlk25) : (!llvm.ptr) -> i64
      %ba = layout.load %c, @vsock_conn::@peer_buf_alloc : !llvm.ptr -> i64
      %pf = layout.load %c, @vsock_conn::@peer_fwd_cnt : !llvm.ptr -> i64
      %tx = layout.load %c, @vsock_conn::@tx_cnt : !llvm.ptr -> i64
      %head = layout.load %c, @vsock_conn::@rx_bytes : !llvm.ptr -> i64
      %tail = layout.load %c, @vsock_conn::@fwd_cnt : !llvm.ptr -> i64
      %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
      %ty = layout.load %c, @vsock_conn::@type : !llvm.ptr -> i64
      %lp = layout.load %c, @vsock_conn::@lport : !llvm.ptr -> i64
      %pc = layout.load %c, @vsock_conn::@peer_cid : !llvm.ptr -> i64
      %pp = layout.load %c, @vsock_conn::@peer_port : !llvm.ptr -> i64
      %irqlk38 = layout.addr %c, @vsock_conn::@lock : !llvm.ptr
      func.call @spin_unlock_irqrestore(%irqlk38, %fl) : (!llvm.ptr, i64) -> ()
      %buffered = arith.subi %head, %tail : i64
      %m32 = arith.constant 4294967295 : i64
      %fwd = arith.andi %tail, %m32 : i64
      %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %p4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %p5 = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %ba, %out : i64, !llvm.ptr
      llvm.store %pf, %p1 : i64, !llvm.ptr
      llvm.store %tx, %p2 : i64, !llvm.ptr
      llvm.store %bufalloc, %p3 : i64, !llvm.ptr
      llvm.store %fwd, %p4 : i64, !llvm.ptr
      llvm.store %buffered, %p5 : i64, !llvm.ptr
      %p6 = llvm.getelementptr %out[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %p7 = llvm.getelementptr %out[7] : (!llvm.ptr) -> !llvm.ptr, i64
      %p8 = llvm.getelementptr %out[8] : (!llvm.ptr) -> !llvm.ptr, i64
      %p9 = llvm.getelementptr %out[9] : (!llvm.ptr) -> !llvm.ptr, i64
      %p10 = llvm.getelementptr %out[10] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %st, %p6 : i64, !llvm.ptr
      llvm.store %ty, %p7 : i64, !llvm.ptr
      llvm.store %lp, %p8 : i64, !llvm.ptr
      llvm.store %pc, %p9 : i64, !llvm.ptr
      llvm.store %pp, %p10 : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @vsock_counter(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %ok = arith.cmpi ule, %k, %c3 : i64
    %kk = arith.select %ok, %k, %c0 : i64
    %g = llvm.mlir.addressof @vs_counters : !llvm.ptr
    %p = llvm.getelementptr %g[0, %kk] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %neg = arith.constant -1 : i64
    %r = arith.select %ok, %v, %neg : i64
    return %r : i64
  }

  func.func @vsock_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nconn = arith.constant 32 : i64
    %enodev = arith.constant -19 : i64
    %econnreset = arith.constant -104 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @vs_dev : !llvm.ptr
    %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %mine = scf.if %has -> (i1) {
      %p = llvm.call @virtio_pci(%dev) : (!llvm.ptr) -> !llvm.ptr
      %same = llvm.icmp "eq" %p, %pci : !llvm.ptr
      scf.yield %same : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %irqlk = llvm.mlir.addressof @vs_lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%irqlk) : (!llvm.ptr) -> i64
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gr = llvm.mlir.addressof @vs_rxq : !llvm.ptr
      %gt = llvm.mlir.addressof @vs_txq : !llvm.ptr
      %ge = llvm.mlir.addressof @vs_evq : !llvm.ptr
      llvm.store %null, %gr atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gcid = llvm.mlir.addressof @vs_cid : !llvm.ptr
      llvm.store %c0, %gcid atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      // Every socket ends as after TRANSPORT_RESET; nothing more is sent.
      scf.for %i = %c0 to %nconn step %c1 : i64 {
        %c = func.call @conn(%i) : (i64) -> !llvm.ptr
        %cfl = func.call @clock(%c) : (!llvm.ptr) -> i64
        %st = layout.load %c, @vsock_conn::@state : !llvm.ptr -> i64
        %used = arith.cmpi ne, %st, %c0 : i64
        %un = layout.load %c, @vsock_conn::@unaccepted : !llvm.ptr -> i64
        %pend = arith.cmpi ne, %un, %c0 : i64
        %orphan = arith.andi %used, %pend : i1
        %owned = arith.xori %pend, %true : i1
        %live = arith.andi %used, %owned : i1
        // A connection nobody accepted has no owner to release it.
        scf.if %orphan {
          func.call @release(%c) : (!llvm.ptr) -> ()
        }
        scf.if %live {
          layout.store %c1, %c, @vsock_conn::@rst_sent : i64, !llvm.ptr
          func.call @close_with(%c, %econnreset) : (!llvm.ptr, i64) -> ()
        }
        func.call @cunlock(%c, %cfl) : (!llvm.ptr, i64) -> ()
      }
      func.call @spin_unlock_irqrestore(%irqlk, %fl) : (!llvm.ptr, i64) -> ()
      %m = llvm.mlir.addressof @vs_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
