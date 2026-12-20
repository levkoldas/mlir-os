// virtio-net driver (virtio 1.2 §5.1; spec §10.2, §10.3, §10.5).
//
// Features negotiated when offered: VIRTIO_NET_F_CSUM (0), GUEST_CSUM (1),
// MTU (3), MAC (5), GUEST_TSO4 (7), GUEST_TSO6 (8), HOST_TSO4 (11),
// HOST_TSO6 (12), MRG_RXBUF (15), STATUS (16), CTRL_VQ (17), CTRL_RX (18),
// MQ (22), VQ_NOTF_COAL (52), NOTF_COAL (53), HASH_REPORT (57), RSS (60),
// plus the transport's VERSION_1 / EVENT_IDX /
// INDIRECT_DESC / RING_PACKED.  Every buffer starts with the 12-byte
// struct virtio_net_hdr_v1 {flags u8, gso_type u8, hdr_len le16, gso_size
// le16, csum_start le16, csum_offset le16, num_buffers le16} (§5.1.6), or
// with HASH_REPORT the 20-byte virtio_net_hdr_v1_hash (+ le32 hash_value,
// le16 hash_report, le16 padding) in both directions.
//
// Queues (§5.1.2): pair k uses receiveq k = 2k and transmitq k = 2k + 1;
// the control queue is 2 * max_virtqueue_pairs with MQ or RSS, else 2.
// The driver creates P = min(max_virtqueue_pairs, CPUs, MAX_CPUS) pairs
// before DRIVER_OK: one receive task and one transmit queue per CPU, so
// receive and transmit parallelism scales with the CPUs (RSS spreads over
// up to 128 indirection entries, net/steer.mlir).  With P > 1 it steers receive traffic: RSS (§5.1.6.5.7.1)
// with the Microsoft Toeplitz key and a Maglev indirection table over the
// pairs (lib/hash/maglev.mlir: equal shares within one entry, few groups
// re-steered when the pair count changes) over every IPv4/IPv6 TCP/UDP
// hash type the device supports, otherwise
// VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET (the device's automatic steering).  When
// the device offers neither (QEMU's user and socket backends expose one
// pair) all traffic uses pair 0.  A frame is transmitted on its flow
// owner's pair (tx_owner, see Transmit), never on a pair chosen by the
// sending CPU.
// Every pair queue is created with owner -1 (io/virtio.mlir): its MSI-X
// vector moves to the first CPU that submits on it after DRIVER_OK, the
// CPU that first pumps a transmit queue and the CPU whose receive task
// refills a receive queue (the probe fills the receive rings before
// DRIVER_OK, so its posts do not count).
// Notification coalescing (VQ_NOTF_COAL / NOTF_COAL, virtio 1.3
// §5.1.6.5.6) is net/netcoal.mlir: the probe starts it after steering and
// net_rx_poll feeds every poll's frames and bytes to its adaptive tuner.
//
// Packet buffers (spec §10.3; header @pkt, guest/layout/pkt.mlir).  A pkt
// is a 2048-byte pool buffer (or a larger heap buffer from pkt_alloc_cap,
// for segmentation offload and merged or big receive frames):
//   0 next link   8 data (frame offset)   16 len   24 l2_off   32 l3_off
//   40 l4_off   48 ethertype   56 proto   64 flags   72 TX class (0 on
//   receive; the receive pair is in rx_hash)   80 tstamp (receive time; transmit: earliest departure, 0 =
//   now)   88 cap   96 l4_len   104 csum_start   112 csum_off
//   120 transmit: gso = mss (bits 0-15) | gso_type (32-39) for a TCP
//       segmentation offload request (NEEDS_CSUM required; the driver
//       derives hdr_len from csum_start and the TCP data offset)
//   128 receive hash: hash_value (bits 0-31) | hash_report (32-47) |
//       receive queue pair (48-55) | 1 << 63 (pair valid); transmit: the
//       owner pair hint in the same bits, then the flow hash
//   136 ext, 144 ext_off, 152 ext_len: transmit payload referenced in a
//       payload ring (net/pktring.mlir), counted in len
//   160 frag, 168 frag_len: receive fragment chain, counted in len
// (l*_off relative to the frame start).  Frames start at offset 256: 176 B
// of metadata, then 80 B of headroom in which transmit paths prepend
// their headers and the virtio header.  Receive buffers are posted at
// offset 256 - header length, so the device's header lands right before
// the frame.
// Fragment chains (spec §10.3): a received frame may continue in other
// buffers, linked through @pkt::@frag, each holding its piece at its own
// data offset and length; the head's len counts the whole frame and
// frag_len the chained part, so the head's own bytes are len - frag_len
// (pkt_linear_len).  Merged receive buffers (MRG_RXBUF) and IP reassembly
// (net/ip4.mlir) build chains instead of copying; every header a protocol
// parses is in the head (the first merged buffer holds 1792 bytes, the
// first fragment its headers).  Scatter/gather consumers read the pieces
// (TCP, registered with ip_register_proto_sg); ip_deliver gives other
// protocols a linear copy (pkt_pullup).  pkt_free frees the chain.
// The pool grows by 2 MiB buddy blocks (naturally aligned heap blocks)
// carved into 1024 buffers (up to POOL_MAX = 4096 buffers, 8 MiB: 4
// blocks), never shrinks, and recycles freed buffers for receive refill
// and transmit.  Each block is a DMA pool
// (dma_pool_mark), so a translated NIC maps it once through the io/dma.mlir
// mapping cache, as one 2 MiB superpage leaf when the IOMMU supports them
// (one IOTLB entry covers 1024 buffers), instead of mapping every packet.
// pkt_free returns heap buffers (cap != 2048) to the heap.  The free
// buffers are indices (block << 10 | slot) held in per-CPU magazines in
// front of an SCQ lock-free MPMC queue (core/scq.mlir, order 12) that is
// the depot's backing store (mm/magazine.mlir, Bonwick and Adams 2001;
// Linux page_pool's per-queue alloc cache): pkt_alloc pops and pkt_free
// pushes the calling CPU's magazine of PKT_MAG_ROUNDS = 16 indices with
// interrupts disabled, touching no shared line; a magazine exchange with
// the depot (one lock acquisition) or a refill / spill of up to 16
// indices through the SCQ happens at most once per 16 operations.  At
// most 2 x 16 x MAX_CPUS = 2048 buffers (half of POOL_MAX) sit in the
// CPUs' magazines, so the depot and the SCQ always hold the rest.  Only a
// growth takes the pool lock, to assign the block's index range (O(1024)
// enqueues once per block).  Measured (test_pkt_pool_rate, bursts of 16
// allocations then 16 frees, 4 vCPUs pinned to host CPUs 16-19 with
// SCHED_RR, host load average 50-60, medians of 3 boots before and 7
// after): the SCQ alone 101.5 ns per operation on one CPU and 380.7 ns
// with all 4 CPUs at once (its head and tail lines shared by every CPU);
// with the magazines 53.9 ns and 57.2 ns (6.7x with every CPU busy).
// Flags: bit 0 CSUM_VALID (device validated, or GUEST_CSUM partial
// checksum from a local peer), bit 1 L2 broadcast, bit 2 L2 multicast,
// bit 3 IPv6, bit 4 reassembled, bit 5 TX checksum offload request
// (csum_start/csum_off), bit 6 L3 broadcast/multicast destination, bit 7
// GSO frame received from the device (GUEST_TSO4/6: several TCP segments
// coalesced, longer than the MTU), bits 8-9 transmit ECN codepoint for the
// IP header (RFC 3168 §5), bit 10 transmit don't-fragment (IPv4 DF; IPv6:
// no source fragmentation).
//
// Receive.  Each receive queue keeps RX_TARGET = 128 buffers posted (1792
// frame bytes each).  With GUEST_TSO4/6 the device may deliver frames of
// up to 65550 bytes: with MRG_RXBUF it spreads them over num_buffers
// consecutive buffers, which net_rx_poll links into a fragment chain
// (O(buffers), no copy; the assembly state survives across polls in the
// queue object, a num_buffers outside 1..64 is dropped with its buffer);
// without MRG_RXBUF the driver posts
// 64 "big" heap buffers of 65550 frame bytes instead (§5.1.6.3.1).  The
// callback (interrupt context) records {buffer, len} in the queue's
// completion queue (io/compq.mlir) and wakes the queue's wait object; the
// queue's single consumer (the stack's RX task) takes up to `max` frames
// with net_rx_poll, which also refills the ring from the pool.  The
// callback stamps each completion with its time, which becomes the
// frame's @pkt::@tstamp, so receive tasks see the queueing delay since
// the interrupt (net/steer.mlir).  Every
// queue is reaped by its MSI-X interrupt (io/virtio.mlir: own or shared
// table entry).
//
// Transmit.  net_xmit computes the frame's flow hash (net_flow_hash),
// service class (@pkt::@class as the protocol set it; unclassified ARP,
// ICMP, IGMP and ICMPv6 / MLD frames get TXC_CONTROL) and owner pair
// (tx_owner: the pair a protocol names in @pkt::@rx_hash bit 63 / bits
// 48-55 -- TCP's connection records the pair its segments arrive on, a
// reply built in a received buffer keeps its pair --, else with RSS the
// pair the accepted indirection table steers the reversed flow to, from
// the Toeplitz hash the device will compute (lib/hash/toeplitz.mlir byte
// tables of the accepted key), else @net_tx_tab, a Maglev table of the
// active pairs indexed by the flow hash), prepends the virtio header
// (NEEDS_CSUM / GSO fields from the pkt when the matching offload was
// negotiated) and hands the pkt to the owner queue (compact handoff,
// tx_push: one CAS on the queue's handoff stack).  The sender then tries
// the queue lock once (tx_run); whoever holds it drains every handed-off
// pkt with one exchange (work-aware grouping: the group is whatever
// arrived, so the batch grows with the offered load) into the queue's
// scheduler, pumps once and notifies once, and looks again after dropping
// the lock (a sequentially consistent fence pairs with the senders'
// pushes, so no handed-off pkt is stranded); a sender that finds the lock
// taken returns at once.  After TX_GROUPS = 16 groups in a row the rest is
// left to the queue's deferral timer, due at once (tx_defer: its own timer,
// armed once until it fired, so the shaping timer is only ever armed
// under the queue lock while @armed is clear and never queued twice).
// Completions and timers drain the handoff too.  The drained pkts go into
// the queue's scheduler (net/txsched.mlir: weighted DRR across classes,
// FQ-CoDel per class, token-bucket shaping, Earliest-Departure-Time pacing from
// @pkt::@tstamp, soft shares with a shared reserve) and pumps the
// scheduler into the ring while the descriptors in flight leave room for
// a PKT_SG_MAX chain: a pkt whose payload is referenced in a payload ring
// (TCP's send buffer, net/pktring.mlir) goes out as the chain {virtio
// header + headers, ring piece[, ring piece after the wrap]} (virtio 1.2
// §5.1.6.2), each piece DMA-mapped by vq_submit like any buffer (the ring
// is a DMA pool block, mapped once when translated).  The completion
// callback frees the pkt (releasing the ring piece) and pumps again.  A
// backlog that is not yet due (a later departure time or a shaped class)
// arms the queue's exact timer (sched/timer.mlir) for txs_next_ns; when
// an earlier time appears while it is armed, the timer is cancelled after
// the lock is dropped and re-armed (tx_rearm).  Pacing tolerance and
// horizon come from the boot arguments net.pace_slack_us (50) and
// net.pace_horizon_ms (10000).  All of this runs under the TX queue's
// interrupt-safe lock.
//
// API (errors are negative errno values):
//   net_probe(pci) -> 0|err          device_init / hot-plug; -EBUSY for a
//       second device.  A bound device is attached to the IP stack
//       (net_attach, net/stack.mlir); when that fails (-ENOMEM: no receive
//       task) the device is released again (net_remove)
//   net_remove(pci) -> 0|-ENODEV     unbind the bound device pci
//       (device_remove): the device is closed (posted receive buffers and
//       transmits in flight come back with -EIO and are freed), the pairs
//       unpublished (net_xmit gets -ENODEV, net_rx_poll 0), the callers
//       inside net_xmit / net_rx_poll waited for (io/drvusers.mlir: a
//       user count taken before the pair count is read), then each
//       pair's received but unpolled frames, frame being merged and
//       transmit backlog freed and its shaping timer cancelled, and the
//       stack detaches (net_detach).  The pair objects stay (the stack's
//       receive task of a pair keeps its wait object; net/stack.mlir
//       spawns one per pair index, at the first attach with that many
//       pairs) and a device probed later reuses them
//   net_pairs() -> active pairs (0 without a device)
//   net_max_pairs() -> device max_virtqueue_pairs (1 without MQ/RSS)
//   net_features() -> negotiated bits   net_mac(out6)   net_dev_mtu() -> MTU
//   net_rx_poll(k, out, max) -> n    up to max received pkts of pair k
//   net_rx_wait(k) -> wait object    signalled when pair k received
//   net_rx_reap(k) -> n              run pair k's posted completions now
//   net_rss_entry(i) -> pair         entry i of the accepted RSS table
//   net_xmit(pkt) -> 0|err           consumes pkt (frame at its data
//                                     offset, TX class @pkt::@class,
//                                     earliest departure @pkt::@tstamp)
//   net_flow_hash(frame, len) -> hash   flow hash of an Ethernet frame
//   net_stat(k): 0 rx frames, 1 tx frames, 2 rx dropped (bad length or
//       num_buffers, merge without memory), 3 tx errors, 4 tx scheduler
//       drops (CoDel + push-out + horizon), 5 tx frames with NEEDS_CSUM, 6 tx GSO
//       frames, 7 rx frames the device checksummed (DATA_VALID or
//       NEEDS_CSUM), 8 rx GSO frames, 9 rx frames merged from several
//       buffers, 10 handed-off tx frames the scheduler refused, 11 handoff
//       groups drained, 12 rx frame bytes, 13 tx frame bytes (Ethernet
//       frames without the virtio header, as Linux's rx_bytes / tx_bytes;
//       a GSO frame counts its length before segmentation, a merged or
//       big receive frame its whole length; added once per poll from the
//       sum net_rx_poll already forms, once per pump from the lengths of
//       the frames submitted); per-CPU counters (core/pcpuctr.mlir: an
//       update touches only the updating CPU's line, 15 ns against 180 ns
//       for a shared atomic with 4 CPUs counting, test_pcpu_ctr), summed
//       on read; k = 4 sums the pairs' schedulers (work.parallel_reduce)
//   net_pair_stat(k, kind) -> pair k's frames received (kind 0),
//       transmitted (kind 1), bytes waiting in its TX scheduler (kind 2),
//       interrupts of its receive queue's MSI-X entry (kind 3), frame bytes
//       received (kind 4) or transmitted (kind 5), -1 out of range
//   net_link_up() -> 1 | 0   the NIC is bound and attached and, with
//       VIRTIO_NET_F_STATUS, its status reports VIRTIO_NET_S_LINK_UP
//       (§5.1.4: the configuration-change interrupt re-reads it; without
//       STATUS the link of a bound device is up, §5.1.4.2); every change
//       posts EV_LINK_UP (a = queue pairs) or EV_LINK_DOWN on the event bus
//       (core/evbus.mlir).  O(1)
//   net_rss_entries() -> entries of the accepted RSS indirection table (0
//       before the device accepted one); the device reports the Toeplitz
//       hash of a received frame in @pkt::@rx_hash (HASH_REPORT)
//   net_tx_class(class, weight, rate_bytes_per_s, burst_bytes) -> 0|err
//       txs_set_class on every TX queue (-ENODEV without a device)
//   net_tx_limit(bytes) -> 0|-ENODEV   txs_set_limit on every TX queue
//   net_tx_codel(pair, class, count_out) -> txs_codel of pair's TX
//       scheduler (flows of the class in CoDel's dropping state, their
//       drop count in *count_out; -EINVAL class; -ENODEV no such pair)
//   pkt_alloc() -> pkt|null, pkt_alloc_cap(bytes) -> pkt|null, pkt_free(pkt),
//   pkt_frame(pkt) -> ptr, pkt_push(pkt, n) -> ptr|null,
//   pkt_put(pkt, n) -> ptr|null, pkt_len(pkt) -> i64,
//   pkt_pool_stat(k): 0 pool buffers carved so far, 1 free buffers
//   pkt_linear_len(pkt) -> bytes of the frame in the head buffer
//   pkt_pullup(pkt) -> pkt | null   a linear pkt with the same frame and
//       metadata (the pkt itself when it is linear; else a copy into one
//       buffer, O(len), freeing the chain); consumes pkt, null when no
//       buffer is available
//   pkt_trim(pkt, n)                 shortens the frame to n bytes (chain
//       pieces beyond n are freed)
//   net_ctrl(class, cmd, data, len) -> 0|err   -EOPNOTSUPP without the
//                                     control queue
//   net_ctrl_reply(class, cmd, data, len, res, reslen) -> 0|err   the same
//       with a reslen-byte command-specific result the device writes after
//       the ack (virtio 1.3 §5.1.6.5); -EIO unless the device acked and
//       wrote all of it
//   net_rss_config(types, table, n, unclassified, pairs, key, keylen)
//       -> 0|err                     n a power of two <= 128, keylen <= 40;
//                                     -EOPNOTSUPP without RSS; the device
//                                     also reports hashes of these types
//                                     when HASH_REPORT was negotiated
//   net_rss_table_fill(table, n, pairs) -> 0|err   u16 Maglev table of the
//       pairs (lib/hash/maglev.mlir, seed 0)
//   net_rx_mc_filter(macs, n) -> 0|err   receive filter (§5.1.6.5.1-2,
//       VIRTIO_NET_F_CTRL_RX): the multicast MAC table becomes the n
//       6-byte MACs at macs (unicast table empty: the device's own MAC and
//       broadcast always pass) and promiscuous mode, the device's reset
//       default, goes off; when the table is refused promiscuous mode goes
//       back on (every frame reaches net_input, whose IP layers filter);
//       -EOPNOTSUPP without CTRL_RX (the device stays as it is)
//   net_hdr_set_csum(hdr, start, offset), net_hdr_set_gso(hdr, type,
//       hdr_len, gso_size)
//   net_rss_default_key                40-byte key of the RSS specification
//   net_dev                           the bound virtio device (or null)
module {
  llvm.mlir.global external @net_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @net_npairs(0 : i64) {alignment = 8 : i64} : i64
  // Receive and transmit queue of each pair (MAX_CPUS at most).
  llvm.mlir.global internal @net_rxqs(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @net_txqs(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @net_macaddr(dense<[2, 0, 0, 0, 0, 1]> : tensor<6xi8>) {alignment = 8 : i64} : !llvm.array<6 x i8>
  llvm.mlir.global internal @net_mtu_dev(1500 : i64) {alignment = 8 : i64} : i64
  // The 14 net_stat counters, per CPU (core/pcpuctr.mlir): every queue's
  // CPU counts frames and drops on its own cache line.
  llvm.mlir.global internal @net_stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  // Receive header length (12, 20 with HASH_REPORT) and posted receive
  // buffer length (header included).
  llvm.mlir.global internal @net_hdrlen(12 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @net_rxarea(1804 : i64) {alignment = 8 : i64} : i64
  // The indirection table of the RSS configuration the device accepted
  // (net_rss_n entries, 0 before one was accepted).
  llvm.mlir.global internal @net_rss_n(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @net_rss_tab(dense<0> : tensor<128xi16>) {alignment = 8 : i64} : !llvm.array<128 x i16>
  // Hash types of the accepted RSS configuration, and the byte tables of
  // its key (lib/hash/toeplitz.mlir, 36 input positions: the IPv6 4-tuple)
  // with the key they were built from (@net_tz_keylen 0: none yet).
  llvm.mlir.global internal @net_rss_types(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @net_tz(dense<0> : tensor<9216xi32>) {alignment = 64 : i64} : !llvm.array<9216 x i32>
  llvm.mlir.global internal @net_tz_key(dense<0> : tensor<40xi8>) {alignment = 8 : i64} : !llvm.array<40 x i8>
  llvm.mlir.global internal @net_tz_keylen(0 : i64) {alignment = 8 : i64} : i64
  // Transmit owner table without RSS: flow hash & 255 -> pair (Maglev over
  // the active pairs, lib/hash/maglev.mlir).
  llvm.mlir.global internal @net_tx_tab(dense<0> : tensor<256xi16>) {alignment = 64 : i64} : !llvm.array<256 x i16>
  llvm.mlir.global internal @net_ctrlq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @net_maxp(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @net_feat(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @net_hash_types(0 : i64) {alignment = 8 : i64} : i64
  // Pool: growth lock (i32), the free buffers' indices (an SCQ of order
  // POOL_ORDER = 12, core/scq.mlir: header and 8192 entries, all-zero is
  // empty), the blocks (buffer index i lives in block i >> 10 at
  // (i & 1023) * 2048), free count, buffers carved.
  llvm.mlir.global internal @pool_lock(0 : i32) {alignment = 8 : i64} : i32
  llvm.mlir.global internal @pool_q(dense<0> : tensor<8216xi64>) {alignment = 64 : i64} : !llvm.array<8216 x i64>
  llvm.mlir.global internal @pool_blocks(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // Magazine depot (@mag_depot, 128 bytes) over the SCQ, initialised on
  // first use (@pool_dep_state: 0, 1 initialising, 2 ready), and the
  // CPUs' magazine pairs (MAX_CPUS x @pkt_pool_cpu, 64 bytes each).
  llvm.mlir.global internal @pool_depot(dense<0> : tensor<16xi64>) {alignment = 64 : i64} : !llvm.array<16 x i64>
  llvm.mlir.global internal @pool_dep_state(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pool_mags(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  // Free pooled buffers: per-CPU deltas (+1 per pkt_free into the pool,
  // -1 per pkt_alloc from it, + the spares of a growth) summed on read
  // (core/pcpuctr.mlir), so the hot path touches no shared line.
  llvm.mlir.global internal @pool_free() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @pool_free_add(%d: i64) {
    %s = llvm.mlir.addressof @pool_free : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c = func.call @pcpu_ctr_once(%s, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @pcpu_ctr_add(%c, %c0, %d) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  llvm.mlir.global internal @pool_total(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external constant @net_rss_default_key("\6D\5A\56\DA\25\5B\0E\C2\41\67\25\3D\43\A3\8F\B0\D0\CA\2B\CB\AE\7B\30\B4\77\CB\2D\A3\80\30\F2\0C\6A\42\B7\3B\BE\AC\01\FA")
  llvm.mlir.global internal constant @net_fail("net: probe failed \00")
  llvm.mlir.global internal constant @net_steerfail("net: queue steering failed \00")
  llvm.mlir.global internal constant @net_msg("net: ready, queue pairs \00")
  llvm.mlir.global internal constant @net_rssmsg(" (rss)\00")
  llvm.mlir.global internal constant @net_coalfail("net: notification coalescing failed \00")
  llvm.mlir.global internal constant @net_gone("net: removed\0A\00")
  // Callers inside net_xmit / net_rx_poll (io/drvusers.mlir: counted
  // before the pair count is read; net_remove drains them).
  llvm.mlir.global internal @net_users(0 : i64) {alignment = 8 : i64} : i64
  // Link state (net_link_up) and the device it is read from (null: none),
  // both under @net_link_lock.
  llvm.mlir.global internal @net_link(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @net_link_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @net_link_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @k_pace_slack("net.pace_slack_us")
  llvm.mlir.global internal constant @k_pace_horizon("net.pace_horizon_ms")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read8(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read16(!llvm.ptr, i64) -> i64
  llvm.func @virtio_set_config_cb(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @compq_new(i64) -> !llvm.ptr
  llvm.func @compq_push(!llvm.ptr, i64, i64, i64)
  llvm.func @compq_pop(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @dma_pool_mark(!llvm.ptr) -> i64
  llvm.func @pkt_ring_release(!llvm.ptr, i64, i64)
  llvm.func @pkt_sg(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pkt_nsg(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_signalled(!llvm.ptr) -> i1
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @txs_create(i64, i64) -> !llvm.ptr
  llvm.func @txs_set_pacing(!llvm.ptr, i64, i64) -> i64
  llvm.func @txs_enqueue(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @txs_dequeue(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @txs_next_ns(!llvm.ptr, i64) -> i64
  llvm.func @txs_stat(!llvm.ptr, i64) -> i64
  llvm.func @txs_destroy(!llvm.ptr)
  llvm.func @txs_backlog(!llvm.ptr) -> i64
  llvm.func @txs_set_class(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txs_set_limit(!llvm.ptr, i64)
  llvm.func @txs_codel(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @netcoal_start() -> i64
  llvm.func @net_attach() -> i64
  llvm.func @net_detach()
  llvm.func @netcoal_rx_sample(i64, i64, i64)
  func.func private @mix64(i64) -> i64
  llvm.func @boot_arg_num(!llvm.ptr, i64, i64) -> i64
  llvm.func @vq_reap(!llvm.ptr) -> i64
  llvm.func @spin_trylock(!llvm.ptr) -> i1
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @scq_enqueue(!llvm.ptr, i64, i64)
  llvm.func @scq_dequeue(!llvm.ptr, i64) -> i64
  llvm.func @mag_bytes(i64) -> i64
  llvm.func @mag_depot_init(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mag_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  llvm.func @mag_put(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @maglev_fill(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @toeplitz_build(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @toeplitz_hash(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.mlir.global external @acpi_cpu_count() : i64
  llvm.mlir.global external @cpu_count() : i64

  //===-- field access --------------------------------------------------===//

  func.func private @stats_ctr() -> !llvm.ptr {
    %g = llvm.mlir.addressof @net_stats : !llvm.ptr
    %n = arith.constant 14 : i64
    %c = func.call @pcpu_ctr_once(%g, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  func.func private @stat_add(%k: i64, %n: i64) {
    %c = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%c, %k, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @queue_at(%g: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i64>
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %q = llvm.inttoptr %v : i64 to !llvm.ptr
    return %q : !llvm.ptr
  }

  //===-- packet buffers ------------------------------------------------===//

  // Resets the metadata of a buffer with `cap` bytes.
  func.func private @pkt_reset(%p: !llvm.ptr, %cap: i64) {
    %c0 = arith.constant 0 : i64
    %meta = layout.offset @pkt::@headroom
    %fstart = layout.size @pkt
    %z = arith.constant 0 : i8
    %u = llvm.call @memset(%p, %z, %meta) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %fstart, %p, @pkt::@data : i64, !llvm.ptr
    layout.store %cap, %p, @pkt::@cap : i64, !llvm.ptr
    return
  }

  // Address of pool buffer `idx`.
  func.func private @pool_buf(%idx: i64) -> !llvm.ptr {
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %m1023 = arith.constant 1023 : i64
    %gb = llvm.mlir.addressof @pool_blocks : !llvm.ptr
    %bi = arith.shrui %idx, %c10 : i64
    %bp = llvm.getelementptr %gb[0, %bi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
    %b = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %w = arith.andi %idx, %m1023 : i64
    %o = arith.shli %w, %c11 : i64
    %a = arith.addi %b, %o : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  // Index of pool buffer p: its 2 MiB block (naturally aligned) among the
  // at most four, O(4).
  func.func private @pool_index(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %m1 = arith.constant -1 : i64
    %blkmask = arith.constant -2097152 : i64
    %gb = llvm.mlir.addressof @pool_blocks : !llvm.ptr
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %base = arith.andi %a, %blkmask : i64
    %bi = scf.for %i = %c0 to %c4 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %bp = llvm.getelementptr %gb[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
      %b = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %b, %base : i64
      %n = arith.select %hit, %i, %f : i64
      scf.yield %n : i64
    }
    %off = arith.subi %a, %base : i64
    %w = arith.shrui %off, %c11 : i64
    %hi = arith.shli %bi, %c10 : i64
    %idx = arith.addi %hi, %w : i64
    return %idx : i64
  }

  // Adds a 2 MiB block of 1024 buffers to the pool and returns its first
  // buffer (the other 1023 go to the free queue), or null when the pool is
  // at POOL_MAX = 4096 buffers or the heap has no block.  The block is a
  // DMA pool: the unit the DMA layer maps (io/dma.mlir mapping cache, a
  // superpage leaf), so a translated NIC maps the pool once per 1024
  // buffers and never per packet.  Concurrent growers each allocate; the
  // index range is assigned under the growth lock, and a grower that finds
  // the pool full by then returns its block to the heap.
  func.func private @pool_grow() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %per = arith.constant 1024 : i64
    %max = arith.constant 4096 : i64
    %spare = arith.constant 1023 : i64
    %slab = arith.constant 2097152 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b0 = llvm.call @alloc(%slab) : (i64) -> !llvm.ptr
    %none0 = llvm.icmp "eq" %b0, %null : !llvm.ptr
    // A refusal by dma_pool_mark (impossible for a fresh 2 MiB
    // allocation, which always starts a block) fails the growth.
    %b = scf.if %none0 -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %mk = llvm.call @dma_pool_mark(%b0) : (!llvm.ptr) -> i64
      %mok = arith.cmpi eq, %mk, %c0 : i64
      %keep = scf.if %mok -> (!llvm.ptr) {
        scf.yield %b0 : !llvm.ptr
      } else {
        llvm.call @free(%b0) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %keep : !llvm.ptr
    }
    %have = llvm.icmp "ne" %b, %null : !llvm.ptr
    %r = scf.if %have -> (!llvm.ptr) {
      %lk = llvm.mlir.addressof @pool_lock : !llvm.ptr
      %gt = llvm.mlir.addressof @pool_total : !llvm.ptr
      %gb = llvm.mlir.addressof @pool_blocks : !llvm.ptr
      %fl = native.irq_save
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %t = llvm.load %gt : !llvm.ptr -> i64
      %room = arith.cmpi ult, %t, %max : i64
      scf.if %room {
        %bi = arith.shrui %t, %c10 : i64
        %bp = llvm.getelementptr %gb[0, %bi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
        %ba = llvm.ptrtoint %b : !llvm.ptr to i64
        llvm.store %ba, %bp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %t1 = arith.addi %t, %per : i64
        llvm.store %t1, %gt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      %rr = scf.if %room -> (!llvm.ptr) {
        %q = llvm.mlir.addressof @pool_q : !llvm.ptr
        func.call @pool_free_add(%spare) : (i64) -> ()
        %first = arith.addi %t, %c1 : i64
        %end = arith.addi %t, %per : i64
        scf.for %i = %first to %end step %c1 : i64 {
          llvm.call @scq_enqueue(%q, %c12, %i) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %b : !llvm.ptr
      } else {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Magazine refill: up to n free indices from the SCQ into out; how many.
  func.func private @pool_refill(%ctx: !llvm.ptr, %arg: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %q = llvm.mlir.addressof @pool_q : !llvm.ptr
    %k = scf.while (%i = %c0) : (i64) -> i64 {
      %room = arith.cmpi slt, %i, %n : i64
      %got = scf.if %room -> (i1) {
        %x = llvm.call @scq_dequeue(%q, %c12) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi sge, %x, %c0 : i64
        scf.if %ok {
          %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %x, %op : i64, !llvm.ptr
        }
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%got) %i : i64
    } do {
    ^bb0(%i1: i64):
      %i2 = arith.addi %i1, %c1 : i64
      scf.yield %i2 : i64
    }
    return %k : i64
  }
  // Magazine spill: n indices back to the SCQ.
  func.func private @pool_spill(%ctx: !llvm.ptr, %arg: i64, %rounds: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %q = llvm.mlir.addressof @pool_q : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %rp = llvm.getelementptr %rounds[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %rp : !llvm.ptr -> i64
      llvm.call @scq_enqueue(%q, %c12, %x) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  func.func private @pool_mnew(%ctx: !llvm.ptr, %arg: i64) -> !llvm.ptr {
    %r = layout.constant @PKT_MAG_ROUNDS
    %b = llvm.call @mag_bytes(%r) : (i64) -> i64
    %m = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    return %m : !llvm.ptr
  }
  func.func private @pool_mfree(%ctx: !llvm.ptr, %arg: i64, %m: !llvm.ptr) {
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  // The magazine depot, initialised by the first caller (the others wait
  // for it).  Interrupts disabled by the caller, so an interrupt on this
  // CPU never waits for an initialisation it interrupted.
  func.func private @pool_dep() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %unb = arith.constant 0 : i64
    %d = llvm.mlir.addressof @pool_depot : !llvm.ptr
    %s = llvm.mlir.addressof @pool_dep_state : !llvm.ptr
    %v = llvm.load %s atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ready = arith.cmpi eq, %v, %c2 : i64
    scf.if %ready {
    } else {
      %x = llvm.cmpxchg %s, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        %r = layout.constant @PKT_MAG_ROUNDS
        %z = llvm.mlir.zero : !llvm.ptr
        %fr = work.fn_addr @pool_refill
        %fs = work.fn_addr @pool_spill
        %fn = work.fn_addr @pool_mnew
        %ff = work.fn_addr @pool_mfree
        // Unbounded depot (full magazines are reachable by every CPU),
        // refilled a magazine at a time.
        llvm.call @mag_depot_init(%d, %r, %unb, %r, %z, %c0, %fr, %fs, %fn, %ff) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        llvm.store %c2, %s atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        scf.while : () -> () {
          %w = llvm.load %s atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %wait = arith.cmpi ne, %w, %c2 : i64
          scf.condition(%wait)
        } do {
          native.pause
          scf.yield
        }
      }
    }
    return %d : !llvm.ptr
  }

  // This CPU's magazine pair (interrupts disabled by the caller).
  func.func private @pool_pair() -> !llvm.ptr {
    %cpu = llvm.call @cpu_id() : () -> i64
    %sz = layout.size @pkt_pool_cpu
    %o = arith.muli %cpu, %sz : i64
    %g = llvm.mlir.addressof @pool_mags : !llvm.ptr
    %c = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p = layout.addr %c, @pkt_pool_cpu::@pair : !llvm.ptr
    return %p : !llvm.ptr
  }

  // A free pool index from this CPU's magazine (refilled from the depot
  // or the SCQ): the index, or -1 when the pool has none.
  func.func private @pool_take() -> i64 {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %fl = native.irq_save
    %d = func.call @pool_dep() : () -> !llvm.ptr
    %pair = func.call @pool_pair() : () -> !llvm.ptr
    %got = llvm.call @mag_get(%d, %pair, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    native.irq_restore %fl
    %i = llvm.load %out : !llvm.ptr -> i64
    %r = arith.select %got, %i, %m1 : i64
    return %r : i64
  }

  func.func @pkt_alloc() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %size = arith.constant 2048 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %i = func.call @pool_take() : () -> i64
    %got = arith.cmpi sge, %i, %c0 : i64
    %p = scf.if %got -> (!llvm.ptr) {
      func.call @pool_free_add(%m1) : (i64) -> ()
      %b = func.call @pool_buf(%i) : (i64) -> !llvm.ptr
      scf.yield %b : !llvm.ptr
    } else {
      // Empty: another grower may just have filled the queue.
      %j = func.call @pool_take() : () -> i64
      %got2 = arith.cmpi sge, %j, %c0 : i64
      %b2 = scf.if %got2 -> (!llvm.ptr) {
        func.call @pool_free_add(%m1) : (i64) -> ()
        %b = func.call @pool_buf(%j) : (i64) -> !llvm.ptr
        scf.yield %b : !llvm.ptr
      } else {
        %g = func.call @pool_grow() : () -> !llvm.ptr
        scf.yield %g : !llvm.ptr
      }
      scf.yield %b2 : !llvm.ptr
    }
    %ok = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %ok {
      func.call @pkt_reset(%p, %size) : (!llvm.ptr, i64) -> ()
    }
    return %p : !llvm.ptr
  }

  // A buffer whose frame area holds at least `bytes` after the default
  // headroom; pool buffers serve up to 1792 bytes.
  func.func @pkt_alloc_cap(%bytes: i64) -> !llvm.ptr {
    %fstart = layout.size @pkt
    %small = arith.constant 1792 : i64
    %fits = arith.cmpi ule, %bytes, %small : i64
    %r = scf.if %fits -> (!llvm.ptr) {
      %p = func.call @pkt_alloc() : () -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      %cap = arith.addi %bytes, %fstart : i64
      %p = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %ok = llvm.icmp "ne" %p, %null : !llvm.ptr
      scf.if %ok {
        func.call @pkt_reset(%p, %cap) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // One buffer: unpins its ring payload, returns it to the pool or heap.
  func.func private @pkt_free_one(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %size = arith.constant 2048 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Payload referenced in a ring (net/pktring.mlir): unpin it.
    %rg = layout.load %p, @pkt::@ext : !llvm.ptr -> !llvm.ptr
    %ext = llvm.icmp "ne" %rg, %null : !llvm.ptr
    scf.if %ext {
      %eo = layout.load %p, @pkt::@ext_off : !llvm.ptr -> i64
      %el = layout.load %p, @pkt::@ext_len : !llvm.ptr -> i64
      llvm.call @pkt_ring_release(%rg, %eo, %el) : (!llvm.ptr, i64, i64) -> ()
    }
    %cap = layout.load %p, @pkt::@cap : !llvm.ptr -> i64
    %pooled = arith.cmpi eq, %cap, %size : i64
    scf.if %pooled {
      %i = func.call @pool_index(%p) : (!llvm.ptr) -> i64
      %fl = native.irq_save
      %d = func.call @pool_dep() : () -> !llvm.ptr
      %pair = func.call @pool_pair() : () -> !llvm.ptr
      llvm.call @mag_put(%d, %pair, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      native.irq_restore %fl
      func.call @pool_free_add(%c1) : (i64) -> ()
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // Frees p and its fragment chain.  O(pieces).
  func.func @pkt_free(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %e = scf.while (%cur = %p) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %cur, %null : !llvm.ptr
      scf.condition(%more) %cur : !llvm.ptr
    } do {
    ^bb0(%cur: !llvm.ptr):
      %nx = layout.load %cur, @pkt::@frag : !llvm.ptr -> !llvm.ptr
      func.call @pkt_free_one(%cur) : (!llvm.ptr) -> ()
      scf.yield %nx : !llvm.ptr
    }
    return
  }

  func.func @pkt_linear_len(%p: !llvm.ptr) -> i64 {
    %l = layout.load %p, @pkt::@len : !llvm.ptr -> i64
    %f = layout.load %p, @pkt::@frag_len : !llvm.ptr -> i64
    %r = arith.subi %l, %f : i64
    return %r : i64
  }

  func.func @pkt_pullup(%p: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %frag = layout.load %p, @pkt::@frag : !llvm.ptr -> !llvm.ptr
    %linear = llvm.icmp "eq" %frag, %null : !llvm.ptr
    %r = scf.if %linear -> (!llvm.ptr) {
      scf.yield %p : !llvm.ptr
    } else {
      %len = layout.load %p, @pkt::@len : !llvm.ptr -> i64
      %q = func.call @pkt_alloc_cap(%len) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.if %got {
        // The metadata (parsed view, flags, receive hash and time) moves
        // over; the buffer's own fields stay.
        %qd = layout.load %q, @pkt::@data : !llvm.ptr -> i64
        %qc = layout.load %q, @pkt::@cap : !llvm.ptr -> i64
        %meta = layout.offset @pkt::@headroom
        %u = llvm.call @memcpy(%q, %p, %meta) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %qd, %q, @pkt::@data : i64, !llvm.ptr
        layout.store %qc, %q, @pkt::@cap : i64, !llvm.ptr
        layout.store %null, %q, @pkt::@next : !llvm.ptr, !llvm.ptr
        layout.store %null, %q, @pkt::@ext : !llvm.ptr, !llvm.ptr
        layout.store %c0, %q, @pkt::@ext_off : i64, !llvm.ptr
        layout.store %c0, %q, @pkt::@ext_len : i64, !llvm.ptr
        layout.store %null, %q, @pkt::@frag : !llvm.ptr, !llvm.ptr
        layout.store %c0, %q, @pkt::@frag_len : i64, !llvm.ptr
        %dst = func.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
        %src = func.call @pkt_frame(%p) : (!llvm.ptr) -> !llvm.ptr
        %hl = func.call @pkt_linear_len(%p) : (!llvm.ptr) -> i64
        %u2 = llvm.call @memcpy(%dst, %src, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %e:2 = scf.while (%c = %frag, %off = %hl) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
          %more = llvm.icmp "ne" %c, %null : !llvm.ptr
          scf.condition(%more) %c, %off : !llvm.ptr, i64
        } do {
        ^bb0(%c: !llvm.ptr, %off: i64):
          %cf = func.call @pkt_frame(%c) : (!llvm.ptr) -> !llvm.ptr
          %cl = layout.load %c, @pkt::@len : !llvm.ptr -> i64
          %d = llvm.getelementptr %dst[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u3 = llvm.call @memcpy(%d, %cf, %cl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %nx = layout.load %c, @pkt::@frag : !llvm.ptr -> !llvm.ptr
          %o1 = arith.addi %off, %cl : i64
          scf.yield %nx, %o1 : !llvm.ptr, i64
        }
        layout.store %len, %q, @pkt::@len : i64, !llvm.ptr
      }
      func.call @pkt_free(%p) : (!llvm.ptr) -> ()
      scf.yield %q : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @pkt_trim(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = layout.load %p, @pkt::@len : !llvm.ptr -> i64
    %shorter = arith.cmpi ult, %n, %len : i64
    scf.if %shorter {
      %hl = func.call @pkt_linear_len(%p) : (!llvm.ptr) -> i64
      %frag = layout.load %p, @pkt::@frag : !llvm.ptr -> !llvm.ptr
      %inhead = arith.cmpi ule, %n, %hl : i64
      scf.if %inhead {
        func.call @pkt_free(%frag) : (!llvm.ptr) -> ()
        layout.store %null, %p, @pkt::@frag : !llvm.ptr, !llvm.ptr
        layout.store %c0, %p, @pkt::@frag_len : i64, !llvm.ptr
      } else {
        // Keep pieces up to byte n, cut the last one, free the rest.
        %e:2 = scf.while (%prev = %p, %acc = %hl) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
          %c = layout.load %prev, @pkt::@frag : !llvm.ptr -> !llvm.ptr
          %has = llvm.icmp "ne" %c, %null : !llvm.ptr
          %under = arith.cmpi ult, %acc, %n : i64
          %more = arith.andi %has, %under : i1
          scf.condition(%more) %prev, %acc : !llvm.ptr, i64
        } do {
        ^bb0(%prev: !llvm.ptr, %acc: i64):
          %c = layout.load %prev, @pkt::@frag : !llvm.ptr -> !llvm.ptr
          %cl = layout.load %c, @pkt::@len : !llvm.ptr -> i64
          %left = arith.subi %n, %acc : i64
          %keep = arith.minui %cl, %left : i64
          layout.store %keep, %c, @pkt::@len : i64, !llvm.ptr
          %a1 = arith.addi %acc, %keep : i64
          scf.yield %c, %a1 : !llvm.ptr, i64
        }
        %rest = layout.load %e#0, @pkt::@frag : !llvm.ptr -> !llvm.ptr
        func.call @pkt_free(%rest) : (!llvm.ptr) -> ()
        layout.store %null, %e#0, @pkt::@frag : !llvm.ptr, !llvm.ptr
        %fl = arith.subi %n, %hl : i64
        layout.store %fl, %p, @pkt::@frag_len : i64, !llvm.ptr
      }
      layout.store %n, %p, @pkt::@len : i64, !llvm.ptr
    }
    return
  }

  func.func @pkt_pool_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %gt = llvm.mlir.addressof @pool_total : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %t = llvm.load %gt atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %gf = llvm.mlir.addressof @pool_free : !llvm.ptr
    %fc = func.call @pcpu_ctr_once(%gf, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %f = func.call @pcpu_ctr_sum(%fc, %c0) : (!llvm.ptr, i64) -> i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %r = arith.select %is0, %t, %f : i64
    return %r : i64
  }

  func.func @pkt_frame(%p: !llvm.ptr) -> !llvm.ptr {
    %d = layout.load %p, @pkt::@data : !llvm.ptr -> i64
    %f = llvm.getelementptr %p[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %f : !llvm.ptr
  }

  func.func @pkt_len(%p: !llvm.ptr) -> i64 {
    %l = layout.load %p, @pkt::@len : !llvm.ptr -> i64
    return %l : i64
  }

  // Byte k of f as i64.
  func.func private @byte_at(%f: !llvm.ptr, %k: i64) -> i64 {
    %q = llvm.getelementptr %f[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  // Unaligned 32-bit word at f + k (raw byte order) as i64.
  func.func private @word_at(%f: !llvm.ptr, %k: i64) -> i64 {
    %q = llvm.getelementptr %f[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i32
    %v = arith.extui %w : i32 to i64
    return %v : i64
  }

  // Unaligned 64-bit word at f + k (raw byte order).
  func.func private @dword_at(%f: !llvm.ptr, %k: i64) -> i64 {
    %q = llvm.getelementptr %f[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
    return %w : i64
  }

  // TX service class of a frame whose protocol set class `cls`
  // (@pkt::@class): kept when nonzero (masked to 0..7); an unclassified
  // ARP, ICMP, IGMP, ICMPv6 or IPv6 hop-by-hop (MLD) frame gets
  // TXC_CONTROL, anything else TXC_DEFAULT.  O(1).
  func.func private @tx_class(%f: !llvm.ptr, %len: i64, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c20 = arith.constant 20 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c58 = arith.constant 58 : i64
    %set = arith.cmpi ne, %cls, %c0 : i64
    %r = scf.if %set -> (i64) {
      %m = arith.andi %cls, %c7 : i64
      scf.yield %m : i64
    } else {
      %ctl = layout.constant @TXC_CONTROL
      %dflt = layout.constant @TXC_DEFAULT
      %long = arith.cmpi uge, %len, %c24 : i64
      %rr = scf.if %long -> (i64) {
        %hi = func.call @byte_at(%f, %c12) : (!llvm.ptr, i64) -> i64
        %lo = func.call @byte_at(%f, %c13) : (!llvm.ptr, i64) -> i64
        %hs = arith.shli %hi, %c8 : i64
        %et = arith.ori %hs, %lo : i64
        %p4 = func.call @byte_at(%f, %c23) : (!llvm.ptr, i64) -> i64
        %p6 = func.call @byte_at(%f, %c20) : (!llvm.ptr, i64) -> i64
        %arp = arith.constant 2054 : i64
        %ip4 = arith.constant 2048 : i64
        %ip6 = arith.constant 34525 : i64
        %isarp = arith.cmpi eq, %et, %arp : i64
        %is4 = arith.cmpi eq, %et, %ip4 : i64
        %is6 = arith.cmpi eq, %et, %ip6 : i64
        %icmp = arith.cmpi eq, %p4, %c1 : i64
        %igmp = arith.cmpi eq, %p4, %c2 : i64
        %ctl4a = arith.ori %icmp, %igmp : i1
        %ctl4 = arith.andi %is4, %ctl4a : i1
        %icmp6 = arith.cmpi eq, %p6, %c58 : i64
        %hbh = arith.cmpi eq, %p6, %c0 : i64
        %ctl6a = arith.ori %icmp6, %hbh : i1
        %ctl6 = arith.andi %is6, %ctl6a : i1
        %a = arith.ori %isarp, %ctl4 : i1
        %b = arith.ori %a, %ctl6 : i1
        %v = arith.select %b, %ctl, %dflt : i64
        scf.yield %v : i64
      } else {
        scf.yield %dflt : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Flow hash of an Ethernet frame of len bytes (TX fair queueing,
  // net/txsched.mlir, and software receive steering, net/steer.mlir):
  // mix64 chains over the IPv4 / IPv6 addresses, the protocol and, for
  // TCP and UDP outside IPv4 fragments, the port pair; other frames hash
  // their EtherType.  Direction-dependent.  O(1).
  func.func @net_flow_hash(%f: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c17 = arith.constant 17 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c54 = arith.constant 54 : i64
    %c58 = arith.constant 58 : i64
    %et4 = arith.constant 2048 : i64
    %et6 = arith.constant 34525 : i64
    %eth = arith.cmpi uge, %len, %c14 : i64
    %et = scf.if %eth -> (i64) {
      %c12 = arith.constant 12 : i64
      %c13 = arith.constant 13 : i64
      %hi = func.call @byte_at(%f, %c12) : (!llvm.ptr, i64) -> i64
      %lo = func.call @byte_at(%f, %c13) : (!llvm.ptr, i64) -> i64
      %hs = arith.shli %hi, %c8 : i64
      %e = arith.ori %hs, %lo : i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %is4 = arith.cmpi eq, %et, %et4 : i64
    %is6 = arith.cmpi eq, %et, %et6 : i64
    %l4ok = arith.cmpi uge, %len, %c34 : i64
    %l6ok = arith.cmpi uge, %len, %c54 : i64
    %v4 = arith.andi %is4, %l4ok : i1
    %v6 = arith.andi %is6, %l6ok : i1
    %r = scf.if %v4 -> (i64) {
      %c20 = arith.constant 20 : i64
      %c21 = arith.constant 21 : i64
      %c23 = arith.constant 23 : i64
      %c26 = arith.constant 26 : i64
      %c30 = arith.constant 30 : i64
      %b14 = func.call @byte_at(%f, %c14) : (!llvm.ptr, i64) -> i64
      %ihlw = arith.andi %b14, %c15 : i64
      %ihl = arith.muli %ihlw, %c4 : i64
      %proto = func.call @byte_at(%f, %c23) : (!llvm.ptr, i64) -> i64
      %src = func.call @word_at(%f, %c26) : (!llvm.ptr, i64) -> i64
      %dst = func.call @word_at(%f, %c30) : (!llvm.ptr, i64) -> i64
      %fh = func.call @byte_at(%f, %c20) : (!llvm.ptr, i64) -> i64
      %fl = func.call @byte_at(%f, %c21) : (!llvm.ptr, i64) -> i64
      %m3f = arith.constant 63 : i64
      %fhm = arith.andi %fh, %m3f : i64
      %frag0 = arith.ori %fhm, %fl : i64
      %unfrag = arith.cmpi eq, %frag0, %c0 : i64
      %l4 = arith.addi %c14, %ihl : i64
      %l4e = arith.addi %l4, %c4 : i64
      %room = arith.cmpi uge, %len, %l4e : i64
      %tcp = arith.cmpi eq, %proto, %c6 : i64
      %udp = arith.cmpi eq, %proto, %c17 : i64
      %tu = arith.ori %tcp, %udp : i1
      %p0 = arith.andi %tu, %unfrag : i1
      %hasp = arith.andi %p0, %room : i1
      %ports = scf.if %hasp -> (i64) {
        %w = func.call @word_at(%f, %l4) : (!llvm.ptr, i64) -> i64
        scf.yield %w : i64
      } else {
        scf.yield %c0 : i64
      }
      %ds = arith.shli %dst, %c32 : i64
      %a = arith.ori %src, %ds : i64
      %h1 = func.call @mix64(%a) : (i64) -> i64
      %ps = arith.shli %proto, %c32 : i64
      %pp = arith.ori %ps, %ports : i64
      %x = arith.xori %h1, %pp : i64
      %h2 = func.call @mix64(%x) : (i64) -> i64
      scf.yield %h2 : i64
    } else {
      %r6 = scf.if %v6 -> (i64) {
        %c20 = arith.constant 20 : i64
        %c22 = arith.constant 22 : i64
        %c30 = arith.constant 30 : i64
        %c38 = arith.constant 38 : i64
        %c46 = arith.constant 46 : i64
        %nh = func.call @byte_at(%f, %c20) : (!llvm.ptr, i64) -> i64
        %tcp = arith.cmpi eq, %nh, %c6 : i64
        %udp = arith.cmpi eq, %nh, %c17 : i64
        %tu = arith.ori %tcp, %udp : i1
        %room = arith.cmpi uge, %len, %c58 : i64
        %hasp = arith.andi %tu, %room : i1
        %ports = scf.if %hasp -> (i64) {
          %w = func.call @word_at(%f, %c54) : (!llvm.ptr, i64) -> i64
          scf.yield %w : i64
        } else {
          scf.yield %c0 : i64
        }
        %ns = arith.shli %nh, %c32 : i64
        %np = arith.ori %ns, %ports : i64
        %a3 = func.call @dword_at(%f, %c46) : (!llvm.ptr, i64) -> i64
        %x3 = arith.xori %a3, %np : i64
        %h3 = func.call @mix64(%x3) : (i64) -> i64
        %a2 = func.call @dword_at(%f, %c38) : (!llvm.ptr, i64) -> i64
        %x2 = arith.xori %a2, %h3 : i64
        %h2 = func.call @mix64(%x2) : (i64) -> i64
        %a1 = func.call @dword_at(%f, %c30) : (!llvm.ptr, i64) -> i64
        %x1 = arith.xori %a1, %h2 : i64
        %h1 = func.call @mix64(%x1) : (i64) -> i64
        %a0 = func.call @dword_at(%f, %c22) : (!llvm.ptr, i64) -> i64
        %x0 = arith.xori %a0, %h1 : i64
        %h0 = func.call @mix64(%x0) : (i64) -> i64
        scf.yield %h0 : i64
      } else {
        %h = func.call @mix64(%et) : (i64) -> i64
        scf.yield %h : i64
      }
      scf.yield %r6 : i64
    }
    return %r : i64
  }

  // Prepends n bytes: the frame then starts n bytes earlier.  The offsets of
  // the parsed view move with it.
  func.func @pkt_push(%p: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %meta = layout.offset @pkt::@headroom
    %d = layout.load %p, @pkt::@data : !llvm.ptr -> i64
    %nd = arith.subi %d, %n : i64
    %ok = arith.cmpi sge, %nd, %meta : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      layout.store %nd, %p, @pkt::@data : i64, !llvm.ptr
      %l = layout.load %p, @pkt::@len : !llvm.ptr -> i64
      %l1 = arith.addi %l, %n : i64
      layout.store %l1, %p, @pkt::@len : i64, !llvm.ptr
      %l2_off = layout.load %p, @pkt::@l2_off : !llvm.ptr -> i64
      %l2_off1 = arith.addi %l2_off, %n : i64
      layout.store %l2_off1, %p, @pkt::@l2_off : i64, !llvm.ptr
      %l3_off = layout.load %p, @pkt::@l3_off : !llvm.ptr -> i64
      %l3_off1 = arith.addi %l3_off, %n : i64
      layout.store %l3_off1, %p, @pkt::@l3_off : i64, !llvm.ptr
      %l4_off = layout.load %p, @pkt::@l4_off : !llvm.ptr -> i64
      %l4_off1 = arith.addi %l4_off, %n : i64
      layout.store %l4_off1, %p, @pkt::@l4_off : i64, !llvm.ptr
      %csum_start = layout.load %p, @pkt::@csum_start : !llvm.ptr -> i64
      %csum_start1 = arith.addi %csum_start, %n : i64
      layout.store %csum_start1, %p, @pkt::@csum_start : i64, !llvm.ptr
      %f = llvm.getelementptr %p[%nd] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %f : !llvm.ptr
    } else {
      %null = llvm.mlir.zero : !llvm.ptr
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }


  func.func @pkt_put(%p: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %d = layout.load %p, @pkt::@data : !llvm.ptr -> i64
    %l = layout.load %p, @pkt::@len : !llvm.ptr -> i64
    %cap = layout.load %p, @pkt::@cap : !llvm.ptr -> i64
    %end = arith.addi %d, %l : i64
    %nend = arith.addi %end, %n : i64
    %ok = arith.cmpi ule, %nend, %cap : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %l1 = arith.addi %l, %n : i64
      layout.store %l1, %p, @pkt::@len : i64, !llvm.ptr
      %f = llvm.getelementptr %p[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %f : !llvm.ptr
    } else {
      %null = llvm.mlir.zero : !llvm.ptr
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  //===-- receive -------------------------------------------------------===//

  // Receive queue object: @net_rxq (guest/layout/netdrv.mlir).

  // Posts one pool buffer on rxq's ring (no kick); false when the pool is
  // empty or the ring refuses it.
  func.func private @rx_post(%rxq: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fstart = layout.size @pkt
    %gh = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
    %hl = llvm.load %gh : !llvm.ptr -> i64
    %ga = llvm.mlir.addressof @net_rxarea : !llvm.ptr
    %area = llvm.load %ga : !llvm.ptr -> i64
    %hdr = arith.subi %fstart, %hl : i64
    %fcap = arith.subi %area, %hl : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %b = func.call @pkt_alloc_cap(%fcap) : (i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %b, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %vq = layout.load %rxq, @net_rxq::@vq : !llvm.ptr -> !llvm.ptr
      %sgb = layout.size @sg
      %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %base = llvm.getelementptr %b[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sg_set(%sg, %c0, %base, %area) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %posted = layout.addr %rxq, @net_rxq::@posted : !llvm.ptr
      %o = llvm.atomicrmw add %posted, %c1 acq_rel : !llvm.ptr, i64
      %tok = llvm.ptrtoint %b : !llvm.ptr to i64
      %s = llvm.call @vq_submit(%vq, %sg, %c0, %c1, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %s, %c0 : i64
      %bad = arith.xori %ok, %true : i1
      scf.if %bad {
        %m1 = arith.constant -1 : i64
        %o2 = llvm.atomicrmw add %posted, %m1 acq_rel : !llvm.ptr, i64
        func.call @pkt_free(%b) : (!llvm.ptr) -> ()
      }
      scf.yield %ok : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Tops rxq's ring up to its target (no kick); returns the buffers
  // posted.
  func.func private @rx_fill(%rxq: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %target = layout.load %rxq, @net_rxq::@target : !llvm.ptr -> i64
    %n = scf.while (%k = %c0) : (i64) -> i64 {
      %cur = layout.load %rxq, @net_rxq::@posted atomic acquire : !llvm.ptr -> i64
      %need = arith.cmpi slt, %cur, %target : i64
      %ok = scf.if %need -> (i1) {
        %r = func.call @rx_post(%rxq) : (!llvm.ptr) -> i1
        scf.yield %r : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %k1 = arith.addi %k, %c1 : i64
      %kn = arith.select %ok, %k1, %k : i64
      scf.condition(%ok) %kn : i64
    } do {
    ^bb0(%k: i64):
      scf.yield %k : i64
    }
    return %n : i64
  }

  // Tops rxq's ring up to its target and kicks once.
  func.func private @rx_refill(%rxq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %n = func.call @rx_fill(%rxq) : (!llvm.ptr) -> i64
    %any = arith.cmpi ugt, %n, %c0 : i64
    scf.if %any {
      %vq = layout.load %rxq, @net_rxq::@vq : !llvm.ptr -> !llvm.ptr
      llvm.call @vq_kick(%vq) : (!llvm.ptr) -> ()
    }
    return
  }

  // Receive queue callback (possibly interrupt context).
  func.func private @rx_done(%rxq: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %failed = arith.cmpi slt, %len, %c0 : i64
    scf.if %failed {
      %posted = layout.addr %rxq, @net_rxq::@posted : !llvm.ptr
      %m1 = arith.constant -1 : i64
      %o = llvm.atomicrmw add %posted, %m1 acq_rel : !llvm.ptr, i64
      func.call @pkt_free(%buf) : (!llvm.ptr) -> ()
    } else {
      %cq = layout.load %rxq, @net_rxq::@compq : !llvm.ptr -> !llvm.ptr
      %at = llvm.call @monotonic_ns() : () -> i64
      llvm.call @compq_push(%cq, %tok, %len, %at) : (!llvm.ptr, i64, i64, i64) -> ()
      %w = layout.addr %rxq, @net_rxq::@wait : !llvm.ptr
      llvm.fence seq_cst
      %awake = llvm.call @wait_signalled(%w) : (!llvm.ptr) -> i1
      scf.if %awake {
      } else {
        work.wake %w, %c1
      }
    }
    return
  }

  // Receive metadata from a frame's virtio header (§5.1.6.4): flags bit 0
  // for NEEDS_CSUM / DATA_VALID, bit 7 for a GSO frame, the receive time
  // and @pkt::@rx_hash = 1 << 63 | queue pair k << 48 | (with
  // HASH_REPORT) the hash word.
  func.func private @rx_meta(%p: !llvm.ptr, %hdr: !llvm.ptr, %k: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %hf = llvm.load %hdr : !llvm.ptr -> i8
    %p1 = llvm.getelementptr %hdr[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %gt = llvm.load %p1 : !llvm.ptr -> i8
    %three = arith.constant 3 : i8
    %m7f = arith.constant 127 : i8
    %z8 = arith.constant 0 : i8
    %cs = arith.andi %hf, %three : i8
    %csv = arith.cmpi ne, %cs, %z8 : i8
    %g = arith.andi %gt, %m7f : i8
    %gso = arith.cmpi ne, %g, %z8 : i8
    %f0 = arith.extui %csv : i1 to i64
    %g0 = arith.extui %gso : i1 to i64
    %g7 = arith.shli %g0, %c7 : i64
    %fl = arith.ori %f0, %g7 : i64
    layout.store %fl, %p, @pkt::@flags : i64, !llvm.ptr
    layout.store %now, %p, @pkt::@tstamp : i64, !llvm.ptr
    scf.if %csv {
      func.call @stat_add(%c7, %c1) : (i64, i64) -> ()
    }
    scf.if %gso {
      func.call @stat_add(%c8, %c1) : (i64, i64) -> ()
    }
    %gh = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
    %hl = llvm.load %gh : !llvm.ptr -> i64
    %hash = arith.cmpi eq, %hl, %c20 : i64
    %c48 = arith.constant 48 : i64
    %kq = arith.shli %k, %c48 : i64
    %hw = scf.if %hash -> (i64) {
      %c12 = arith.constant 12 : i64
      %c16 = arith.constant 16 : i64
      %pv = llvm.getelementptr %hdr[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v32 = llvm.load %pv {alignment = 1 : i64} : !llvm.ptr -> i32
      %pr = llvm.getelementptr %hdr[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r16 = llvm.load %pr {alignment = 1 : i64} : !llvm.ptr -> i16
      %v = arith.extui %v32 : i32 to i64
      %r = arith.extui %r16 : i16 to i64
      %rs = arith.shli %r, %c32 : i64
      %w = arith.ori %v, %rs : i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    // Bit 63: the pair is valid (a reply built in this buffer leaves on
    // it, tx_owner).
    %valid = arith.constant -9223372036854775808 : i64
    %wk0 = arith.ori %hw, %kq : i64
    %wk = arith.ori %wk0, %valid : i64
    layout.store %wk, %p, @pkt::@rx_hash : i64, !llvm.ptr
    return
  }

  // A receive buffer that continues a merged frame (MRG_RXBUF): its bytes
  // (no header, from the posted offset hoff) become the next piece of the
  // frame's chain, no copy.  Returns the completed frame or null.  A used
  // length beyond the posted area (a device bug, like Linux virtio_net's
  // "len > truesize" check) drops the frame: the pieces so far are freed
  // and the frame's remaining buffers are freed as they arrive (merge null
  // with merge_left > 0).
  func.func private @rx_merge(%rxq: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %hoff: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mp = layout.load %rxq, @net_rxq::@merge : !llvm.ptr -> !llvm.ptr
    %ga = llvm.mlir.addressof @net_rxarea : !llvm.ptr
    %area = llvm.load %ga : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %len, %area : i64
    %dropping = llvm.icmp "eq" %mp, %null : !llvm.ptr
    %bad = arith.ori %over, %dropping : i1
    %r = scf.if %bad -> (!llvm.ptr) {
      %true = arith.constant true
      %held = arith.xori %dropping, %true : i1
      %first = arith.andi %over, %held : i1
      scf.if %first {
        func.call @pkt_free(%mp) : (!llvm.ptr) -> ()
        layout.store %null, %rxq, @net_rxq::@merge : !llvm.ptr, !llvm.ptr
        layout.store %null, %rxq, @net_rxq::@merge_tail : !llvm.ptr, !llvm.ptr
        func.call @stat_add(%c2, %c1) : (i64, i64) -> ()
      }
      func.call @pkt_free(%buf) : (!llvm.ptr) -> ()
      %rem = layout.load %rxq, @net_rxq::@merge_left : !llvm.ptr -> i64
      %rem1 = arith.subi %rem, %c1 : i64
      layout.store %rem1, %rxq, @net_rxq::@merge_left : i64, !llvm.ptr
      scf.yield %null : !llvm.ptr
    } else {
      %f = func.call @rx_append(%rxq, %mp, %buf, %len, %hoff) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      scf.yield %f : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // rx_merge for a buffer that fits: appends it to the frame mp.
  func.func private @rx_append(%rxq: !llvm.ptr, %mp: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %hoff: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %hoff, %buf, @pkt::@data : i64, !llvm.ptr
    layout.store %len, %buf, @pkt::@len : i64, !llvm.ptr
    layout.store %null, %buf, @pkt::@frag : !llvm.ptr, !llvm.ptr
    layout.store %c0, %buf, @pkt::@frag_len : i64, !llvm.ptr
    %tail = layout.load %rxq, @net_rxq::@merge_tail : !llvm.ptr -> !llvm.ptr
    layout.store %buf, %tail, @pkt::@frag : !llvm.ptr, !llvm.ptr
    layout.store %buf, %rxq, @net_rxq::@merge_tail : !llvm.ptr, !llvm.ptr
    %ml = layout.load %mp, @pkt::@len : !llvm.ptr -> i64
    %ml1 = arith.addi %ml, %len : i64
    layout.store %ml1, %mp, @pkt::@len : i64, !llvm.ptr
    %fl = layout.load %mp, @pkt::@frag_len : !llvm.ptr -> i64
    %fl1 = arith.addi %fl, %len : i64
    layout.store %fl1, %mp, @pkt::@frag_len : i64, !llvm.ptr
    %rem = layout.load %rxq, @net_rxq::@merge_left : !llvm.ptr -> i64
    %rem1 = arith.subi %rem, %c1 : i64
    layout.store %rem1, %rxq, @net_rxq::@merge_left : i64, !llvm.ptr
    %done = arith.cmpi eq, %rem1, %c0 : i64
    %r = scf.if %done -> (!llvm.ptr) {
      layout.store %null, %rxq, @net_rxq::@merge : !llvm.ptr, !llvm.ptr
      layout.store %null, %rxq, @net_rxq::@merge_tail : !llvm.ptr, !llvm.ptr
      scf.yield %mp : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // The first buffer of a frame: a whole frame (returned) or, with
  // num_buffers > 1, the head of a merged one (null; the chain grows in
  // rx_merge).  Invalid buffers are dropped.
  func.func private @rx_first(%rxq: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %k: i64, %now: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c64 = arith.constant 64 : i64
    %fstart = layout.size @pkt
    %null = llvm.mlir.zero : !llvm.ptr
    %gh = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
    %hl = llvm.load %gh : !llvm.ptr -> i64
    %ga = llvm.mlir.addressof @net_rxarea : !llvm.ptr
    %area = llvm.load %ga : !llvm.ptr -> i64
    %hoff = arith.subi %fstart, %hl : i64
    %hdr = llvm.getelementptr %buf[%hoff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %feat = func.call @net_features() : () -> i64
    %fmrg = arith.constant 32768 : i64
    %mb = arith.andi %feat, %fmrg : i64
    %mrg = arith.cmpi ne, %mb, %c0 : i64
    %nb = scf.if %mrg -> (i64) {
      %pn = llvm.getelementptr %hdr[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n16 = llvm.load %pn {alignment = 1 : i64} : !llvm.ptr -> i16
      %n = arith.extui %n16 : i16 to i64
      scf.yield %n : i64
    } else {
      scf.yield %c1 : i64
    }
    %minlen = arith.addi %hl, %c14 : i64
    %big = arith.cmpi uge, %len, %minlen : i64
    %fits = arith.cmpi ule, %len, %area : i64
    %nbok0 = arith.cmpi uge, %nb, %c1 : i64
    %nbok1 = arith.cmpi ule, %nb, %c64 : i64
    %v0 = arith.andi %big, %fits : i1
    %v1 = arith.andi %nbok0, %nbok1 : i1
    %valid = arith.andi %v0, %v1 : i1
    %flen = arith.subi %len, %hl : i64
    %r = scf.if %valid -> (!llvm.ptr) {
      layout.store %flen, %buf, @pkt::@len : i64, !llvm.ptr
      func.call @rx_meta(%buf, %hdr, %k, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %single = arith.cmpi eq, %nb, %c1 : i64
      %rr = scf.if %single -> (!llvm.ptr) {
        scf.yield %buf : !llvm.ptr
      } else {
        func.call @stat_add(%c9, %c1) : (i64, i64) -> ()
        layout.store %buf, %rxq, @net_rxq::@merge : !llvm.ptr, !llvm.ptr
        layout.store %buf, %rxq, @net_rxq::@merge_tail : !llvm.ptr, !llvm.ptr
        %rest = arith.subi %nb, %c1 : i64
        layout.store %rest, %rxq, @net_rxq::@merge_left : i64, !llvm.ptr
        scf.yield %null : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    } else {
      func.call @pkt_free(%buf) : (!llvm.ptr) -> ()
      func.call @stat_add(%c2, %c1) : (i64, i64) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @net_rx_poll(%k: i64, %out: !llvm.ptr, %max: i64) -> i64 {
    %drvu1 = llvm.mlir.addressof @net_users : !llvm.ptr
    llvm.call @drv_enter(%drvu1) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %fstart = layout.size @pkt
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @net_rxqs : !llvm.ptr
    %np = func.call @net_pairs() : () -> i64
    %inr = arith.cmpi ult, %k, %np : i64
    %r = scf.if %inr -> (i64) {
      %rxq = func.call @queue_at(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %cq = layout.load %rxq, @net_rxq::@compq : !llvm.ptr -> !llvm.ptr
      %posted = layout.addr %rxq, @net_rxq::@posted : !llvm.ptr
      %rec = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
      %gh = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
      %hl = llvm.load %gh : !llvm.ptr -> i64
      %hoff = arith.subi %fstart, %hl : i64
      %n, %bytes, %used = scf.while (%i = %c0, %total = %c0, %count = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %room = arith.cmpi ult, %i, %max : i64
        %more = scf.if %room -> (i1) {
          %got = llvm.call @compq_pop(%cq, %rec) : (!llvm.ptr, !llvm.ptr) -> i1
          scf.yield %got : i1
        } else {
          %false = arith.constant false
          scf.yield %false : i1
        }
        scf.condition(%more) %i, %total, %count : i64, i64, i64
      } do {
      ^bb0(%i: i64, %total: i64, %count: i64):
        %buf = llvm.load %rec : !llvm.ptr -> !llvm.ptr
        %lp = llvm.getelementptr %rec[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %len = llvm.load %lp : !llvm.ptr -> i64
        %rem = layout.load %rxq, @net_rxq::@merge_left : !llvm.ptr -> i64
        %cont = arith.cmpi ugt, %rem, %c0 : i64
        %pkt = scf.if %cont -> (!llvm.ptr) {
          %f = func.call @rx_merge(%rxq, %buf, %len, %hoff) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
          scf.yield %f : !llvm.ptr
        } else {
          %c16t = arith.constant 16 : i64
          %tp = llvm.getelementptr %rec[%c16t] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %at = llvm.load %tp : !llvm.ptr -> i64
          %f = func.call @rx_first(%rxq, %buf, %len, %k, %at) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> !llvm.ptr
          scf.yield %f : !llvm.ptr
        }
        %done = llvm.icmp "ne" %pkt, %null : !llvm.ptr
        %ni, %nb = scf.if %done -> (i64, i64) {
          %slot = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %pkt, %slot : !llvm.ptr, !llvm.ptr
          %pl = layout.load %pkt, @pkt::@len : !llvm.ptr -> i64
          %sum = arith.addi %total, %pl : i64
          %i1 = arith.addi %i, %c1 : i64
          scf.yield %i1, %sum : i64, i64
        } else {
          scf.yield %i, %total : i64, i64
        }
        %next = arith.addi %count, %c1 : i64
        scf.yield %ni, %nb, %next : i64, i64, i64
      }
      %consumed = arith.cmpi ne, %used, %c0 : i64
      scf.if %consumed {
        %o = llvm.atomicrmw sub %posted, %used acq_rel : !llvm.ptr, i64
      }
      func.call @rx_refill(%rxq) : (!llvm.ptr) -> ()
      llvm.call @netcoal_rx_sample(%k, %n, %bytes) : (i64, i64, i64) -> ()
      %any = arith.cmpi ne, %n, %c0 : i64
      scf.if %any {
        %c12b = arith.constant 12 : i64
        func.call @stat_add(%c0, %n) : (i64, i64) -> ()
        func.call @stat_add(%c12b, %bytes) : (i64, i64) -> ()
        %cnt = layout.addr %rxq, @net_rxq::@frames : !llvm.ptr
        %oc = llvm.atomicrmw add %cnt, %n monotonic : !llvm.ptr, i64
        %bcnt = layout.addr %rxq, @net_rxq::@bytes : !llvm.ptr
        %ob = llvm.atomicrmw add %bcnt, %bytes monotonic : !llvm.ptr, i64
      }
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    %drvu2 = llvm.mlir.addressof @net_users : !llvm.ptr
    llvm.call @drv_exit(%drvu2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Runs pair k's receive completions the device has already posted
  // (vq_reap), so they are in the completion queue for the next
  // net_rx_poll.  Returns the completions run.
  func.func @net_rx_reap(%k: i64) -> i64 {
    %g = llvm.mlir.addressof @net_rxqs : !llvm.ptr
    %rxq = func.call @queue_at(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %vq = layout.load %rxq, @net_rxq::@vq : !llvm.ptr -> !llvm.ptr
    %n = llvm.call @vq_reap(%vq) : (!llvm.ptr) -> i64
    return %n : i64
  }

  // Pair of entry i of the accepted RSS indirection table.
  func.func @net_rss_entry(%i: i64) -> i64 {
    %gtab = llvm.mlir.addressof @net_rss_tab : !llvm.ptr
    %d = llvm.getelementptr %gtab[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<128 x i16>
    %v = llvm.load %d : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func @net_rx_wait(%k: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @net_rxqs : !llvm.ptr
    %rxq = func.call @queue_at(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = layout.addr %rxq, @net_rxq::@wait : !llvm.ptr
    return %w : !llvm.ptr
  }

  //===-- transmit ------------------------------------------------------===//

  // Transmit queue object: @net_txq (guest/layout/netdrv.mlir).

  // Moves eligible packets from the scheduler into the ring (lock held)
  // and arms the queue's timer for the scheduler's next departure or
  // shaping time.  True when the timer is armed for a later time than
  // that: the caller re-arms it with tx_rearm after dropping the lock.
  func.func private @tx_pump(%txq: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vq = layout.load %txq, @net_txq::@vq : !llvm.ptr -> !llvm.ptr
    %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
    %limit = layout.load %txq, @net_txq::@limit : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %sgb = layout.size @sg
    %sgmax = layout.constant @PKT_SG_MAX
    %sgn = arith.muli %sgb, %sgmax : i64
    %sg = llvm.alloca %sgn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Frame bytes: the pkt's length less the virtio header in front.
    %ghl = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
    %hl = llvm.load %ghl : !llvm.ptr -> i64
    %sent, %sbytes = scf.while (%k = %c0, %by = %c0) : (i64, i64) -> (i64, i64) {
      // In flight counts descriptors: room for the largest chain.
      %inf = layout.load %txq, @net_txq::@inflight : !llvm.ptr -> i64
      %infm = arith.addi %inf, %sgmax : i64
      %room = arith.cmpi sle, %infm, %limit : i64
      %p = scf.if %room -> (!llvm.ptr) {
        %d = llvm.call @txs_dequeue(%ts, %now) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %d : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %got = llvm.icmp "ne" %p, %null : !llvm.ptr
      %k2, %by2 = scf.if %got -> (i64, i64) {
        // The headers and any payload referenced in a ring
        // (net/pktring.mlir): one descriptor per piece.  The length is
        // read first: once submitted, the completion may free the pkt.
        %plen = layout.load %p, @pkt::@len : !llvm.ptr -> i64
        %flen = arith.subi %plen, %hl : i64
        %nd = llvm.call @pkt_sg(%p, %sg) : (!llvm.ptr, !llvm.ptr) -> i64
        %tok = llvm.ptrtoint %p : !llvm.ptr to i64
        %s = llvm.call @vq_submit(%vq, %sg, %nd, %c0, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %s, %c0 : i64
        %k1, %by1 = scf.if %ok -> (i64, i64) {
          %i1 = arith.addi %inf, %nd : i64
          layout.store %i1, %txq, @net_txq::@inflight : i64, !llvm.ptr
          %kk = arith.addi %k, %c1 : i64
          %bb = arith.addi %by, %flen : i64
          scf.yield %kk, %bb : i64, i64
        } else {
          func.call @pkt_free(%p) : (!llvm.ptr) -> ()
          func.call @stat_add(%c3, %c1) : (i64, i64) -> ()
          scf.yield %k, %by : i64, i64
        }
        scf.yield %k1, %by1 : i64, i64
      } else {
        scf.yield %k, %by : i64, i64
      }
      scf.condition(%got) %k2, %by2 : i64, i64
    } do {
    ^bb0(%k: i64, %by: i64):
      scf.yield %k, %by : i64, i64
    }
    %any = arith.cmpi ugt, %sent, %c0 : i64
    scf.if %any {
      llvm.call @vq_kick(%vq) : (!llvm.ptr) -> ()
      func.call @stat_add(%c1, %sent) : (i64, i64) -> ()
      %c13b = arith.constant 13 : i64
      func.call @stat_add(%c13b, %sbytes) : (i64, i64) -> ()
      %cnt = layout.addr %txq, @net_txq::@frames : !llvm.ptr
      %oc = llvm.atomicrmw add %cnt, %sent monotonic : !llvm.ptr, i64
      %bcnt = layout.addr %txq, @net_txq::@bytes : !llvm.ptr
      %ob = llvm.atomicrmw add %bcnt, %sbytes monotonic : !llvm.ptr, i64
    }
    %armed = layout.load %txq, @net_txq::@armed : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %armed, %c0 : i64
    %nx = llvm.call @txs_next_ns(%ts, %now) : (!llvm.ptr, i64) -> i64
    %later = arith.cmpi sgt, %nx, %now : i64
    %arm = arith.andi %idle, %later : i1
    scf.if %arm {
      %t = layout.addr %txq, @net_txq::@timer : !llvm.ptr
      %added = llvm.call @timer_add(%t, %nx) : (!llvm.ptr, i64) -> i1
      %a = arith.select %added, %nx, %c0 : i64
      layout.store %a, %txq, @net_txq::@armed : i64, !llvm.ptr
    }
    %busy = arith.cmpi ne, %armed, %c0 : i64
    %sooner = arith.cmpi slt, %nx, %armed : i64
    %w0 = arith.andi %busy, %later : i1
    %want = arith.andi %w0, %sooner : i1
    return %want : i1
  }

  // The timer is armed for later than the scheduler's next time: cancel it
  // (lock not held: a callback already running may be waiting for it) and,
  // when it was still pending, pump again to arm it for the right time.
  // When it had fired, its callback takes the lock after the caller's
  // enqueue and arms it itself.
  func.func private @tx_rearm(%txq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %t = layout.addr %txq, @net_txq::@timer : !llvm.ptr
    %was = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    scf.if %was {
      %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
      layout.store %c0, %txq, @net_txq::@armed : i64, !llvm.ptr
      %w = func.call @tx_pump(%txq) : (!llvm.ptr) -> i1
      func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @tx_lock(%txq: !llvm.ptr) -> i64 {
    %fl = native.irq_save
    llvm.call @spin_lock(%txq) : (!llvm.ptr) -> ()
    return %fl : i64
  }

  func.func private @tx_unlock(%txq: !llvm.ptr, %fl: i64) {
    llvm.call @spin_unlock(%txq) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // Compact handoff: pushes p on txq's handoff stack (through
  // @pkt::@next; class and flow hash already in @pkt::@class and
  // @pkt::@rx_hash), sequentially consistent so a lock holder that drops
  // the lock afterwards sees it (tx_after).  O(1) expected.
  func.func private @tx_push(%txq: !llvm.ptr, %p: !llvm.ptr) {
    %hp = layout.addr %txq, @net_txq::@handoff : !llvm.ptr
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %h0 = llvm.load %hp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %e = scf.while (%h = %h0) : (i64) -> i64 {
      %hn = llvm.inttoptr %h : i64 to !llvm.ptr
      layout.store %hn, %p, @pkt::@next : !llvm.ptr, !llvm.ptr
      %x = llvm.cmpxchg %hp, %h, %pi seq_cst seq_cst : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      %cur = llvm.extractvalue %x[0] : !llvm.struct<(i64, i1)>
      %true = arith.constant true
      %more = arith.xori %won, %true : i1
      scf.condition(%more) %cur : i64
    } do {
    ^bb0(%c: i64):
      scf.yield %c : i64
    }
    return
  }

  // Lock held: takes every handed-off packet with one exchange and
  // enqueues the group in arrival order (the stack is reversed), so one
  // pump and one notification serve every sender that found the queue
  // busy.  A packet the scheduler refuses is freed and counted (stat 10).
  func.func private @tx_drain(%txq: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hp = layout.addr %txq, @net_txq::@handoff : !llvm.ptr
    %l = llvm.atomicrmw xchg %hp, %c0 seq_cst : !llvm.ptr, i64
    %any = arith.cmpi ne, %l, %c0 : i64
    scf.if %any {
      %l0 = llvm.inttoptr %l : i64 to !llvm.ptr
      %fifo:2 = scf.while (%cur = %l0, %acc = %null) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
        %more = llvm.icmp "ne" %cur, %null : !llvm.ptr
        scf.condition(%more) %cur, %acc : !llvm.ptr, !llvm.ptr
      } do {
      ^bb0(%cur: !llvm.ptr, %acc: !llvm.ptr):
        %nx = layout.load %cur, @pkt::@next : !llvm.ptr -> !llvm.ptr
        layout.store %acc, %cur, @pkt::@next : !llvm.ptr, !llvm.ptr
        scf.yield %nx, %cur : !llvm.ptr, !llvm.ptr
      }
      %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
      %e = scf.while (%cur = %fifo#1) : (!llvm.ptr) -> !llvm.ptr {
        %more = llvm.icmp "ne" %cur, %null : !llvm.ptr
        scf.condition(%more) %cur : !llvm.ptr
      } do {
      ^bb0(%cur: !llvm.ptr):
        %nx = layout.load %cur, @pkt::@next : !llvm.ptr -> !llvm.ptr
        layout.store %null, %cur, @pkt::@next : !llvm.ptr, !llvm.ptr
        %cls = layout.load %cur, @pkt::@class : !llvm.ptr -> i64
        %flow = layout.load %cur, @pkt::@rx_hash : !llvm.ptr -> i64
        %r = llvm.call @txs_enqueue(%ts, %cur, %cls, %flow, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi ne, %r, %c0 : i64
        scf.if %bad {
          func.call @pkt_free(%cur) : (!llvm.ptr) -> ()
          func.call @stat_add(%c10, %c1) : (i64, i64) -> ()
        }
        scf.yield %nx : !llvm.ptr
      }
      %g = layout.load %txq, @net_txq::@groups : !llvm.ptr -> i64
      %g1 = arith.addi %g, %c1 : i64
      layout.store %g1, %txq, @net_txq::@groups : i64, !llvm.ptr
      %c11 = arith.constant 11 : i64
      func.call @stat_add(%c11, %c1) : (i64, i64) -> ()
    }
    return
  }

  // Leftovers after TX_GROUPS rounds of tx_run go to the queue's deferral
  // timer, due now, whose callback drains them (Linux's qdisc quota
  // followed by a deferred run), so one sender does not transmit for every
  // other CPU indefinitely.  The sender that moves @deferred from 0 to 1
  // arms it; the callback clears @deferred before it drains, so a group
  // handed off after its drain arms it again.  The shaping timer is not
  // touched: re-adding it here after a cancel could queue it a second
  // time once its own callback had re-armed it meanwhile.
  func.func private @tx_defer(%txq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %dp = layout.addr %txq, @net_txq::@deferred : !llvm.ptr
    %pair = llvm.cmpxchg %dp, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
    scf.if %won {
      %t = layout.addr %txq, @net_txq::@defer : !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %added = llvm.call @timer_add(%t, %now) : (!llvm.ptr, i64) -> i1
      // No memory for the timer heap: the next tx_run drains instead.
      %true = arith.constant true
      %lost = arith.xori %added, %true : i1
      scf.if %lost {
        llvm.store %c0, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
    }
    return
  }

  // Deferral timer callback (interrupt context): drain and pump as a
  // completion does.
  func.func private @tx_defer_fire(%txq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %dp = layout.addr %txq, @net_txq::@deferred : !llvm.ptr
    llvm.store %c0, %dp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    func.call @tx_drain(%txq, %now) : (!llvm.ptr, i64) -> ()
    %re = func.call @tx_pump(%txq) : (!llvm.ptr) -> i1
    func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %re {
      func.call @tx_rearm(%txq) : (!llvm.ptr) -> ()
    }
    func.call @tx_after(%txq) : (!llvm.ptr) -> ()
    return
  }

  // Runs txq for its handed-off packets: whoever gets the lock drains
  // every waiting group, pumps once per group and, after dropping the
  // lock, looks again (a sender whose trylock failed meanwhile relied on
  // it); a sender that does not get the lock leaves at once.  At most
  // TX_GROUPS = 16 rounds, then tx_defer.
  func.func private @tx_run(%txq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %hp = layout.addr %txq, @net_txq::@handoff : !llvm.ptr
    %res:2 = scf.while (%round = %c0, %go = %c1) : (i64, i64) -> (i64, i64) {
      %g = arith.cmpi ne, %go, %c0 : i64
      %under = arith.cmpi ult, %round, %c16 : i64
      %more = arith.andi %g, %under : i1
      scf.condition(%more) %round, %go : i64, i64
    } do {
    ^bb0(%round: i64, %go: i64):
      %fl = native.irq_save
      %got = llvm.call @spin_trylock(%txq) : (!llvm.ptr) -> i1
      %cont = scf.if %got -> (i64) {
        %now = llvm.call @monotonic_ns() : () -> i64
        func.call @tx_drain(%txq, %now) : (!llvm.ptr, i64) -> ()
        %re = func.call @tx_pump(%txq) : (!llvm.ptr) -> i1
        func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
        scf.if %re {
          func.call @tx_rearm(%txq) : (!llvm.ptr) -> ()
        }
        llvm.fence seq_cst
        %h = llvm.load %hp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %h, %c0 : i64
        %v = arith.extui %ne : i1 to i64
        scf.yield %v : i64
      } else {
        native.irq_restore %fl
        scf.yield %c0 : i64
      }
      %r1 = arith.addi %round, %c1 : i64
      scf.yield %r1, %cont : i64, i64
    }
    %left = arith.cmpi ne, %res#1, %c0 : i64
    scf.if %left {
      func.call @tx_defer(%txq) : (!llvm.ptr) -> ()
    }
    return
  }

  // After dropping a lock taken unconditionally: packets handed off while
  // it was held are run now (see tx_run).
  func.func private @tx_after(%txq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    llvm.fence seq_cst
    %hp = layout.addr %txq, @net_txq::@handoff : !llvm.ptr
    %h = llvm.load %hp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %ne = arith.cmpi ne, %h, %c0 : i64
    scf.if %ne {
      func.call @tx_run(%txq) : (!llvm.ptr) -> ()
    }
    return
  }

  // Transmit completion (possibly interrupt context).
  func.func private @tx_done(%txq: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %p = llvm.inttoptr %tok : i64 to !llvm.ptr
    %nd = llvm.call @pkt_nsg(%p) : (!llvm.ptr) -> i64
    func.call @pkt_free(%p) : (!llvm.ptr) -> ()
    %failed = arith.cmpi slt, %len, %c0 : i64
    scf.if %failed {
      func.call @stat_add(%c3, %c1) : (i64, i64) -> ()
    }
    %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
    %inf = layout.load %txq, @net_txq::@inflight : !llvm.ptr -> i64
    %i1 = arith.subi %inf, %nd : i64
    layout.store %i1, %txq, @net_txq::@inflight : i64, !llvm.ptr
    %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
    %backlog = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
    %queued = arith.cmpi ne, %backlog, %c0 : i64
    %re = scf.if %queued -> (i1) {
      %now = llvm.call @monotonic_ns() : () -> i64
      func.call @tx_drain(%txq, %now) : (!llvm.ptr, i64) -> ()
      %rearm = func.call @tx_pump(%txq) : (!llvm.ptr) -> i1
      scf.yield %rearm : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %re {
      func.call @tx_rearm(%txq) : (!llvm.ptr) -> ()
    }
    func.call @tx_after(%txq) : (!llvm.ptr) -> ()
    return
  }

  // Departure / shaping timer (interrupt context).  With @armed cleared
  // the pump arms the timer itself, so it never asks for a re-arm.
  func.func private @tx_timer(%txq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
    layout.store %c0, %txq, @net_txq::@armed : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    func.call @tx_drain(%txq, %now) : (!llvm.ptr, i64) -> ()
    %re = func.call @tx_pump(%txq) : (!llvm.ptr) -> i1
    func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
    func.call @tx_after(%txq) : (!llvm.ptr) -> ()
    return
  }

  // Fills the virtio header in front of the frame from the pkt's offload
  // requests; -EOPNOTSUPP when a request needs a feature not negotiated.
  func.func private @tx_header(%p: !llvm.ptr, %hdr: !llvm.ptr, %cstart: i64, %coff: i64, %gso: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m16 = arith.constant 65535 : i64
    %m8 = arith.constant 255 : i64
    %enotsup = arith.constant -95 : i64
    %z = arith.constant 0 : i8
    %gh = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
    %hl = llvm.load %gh : !llvm.ptr -> i64
    %u = llvm.call @memset(%hdr, %z, %hl) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %feat = func.call @net_features() : () -> i64
    %flags = layout.load %p, @pkt::@flags : !llvm.ptr -> i64
    %wantcs = arith.andi %flags, %c32 : i64
    %cs = arith.cmpi ne, %wantcs, %c0 : i64
    %fcsum = arith.andi %feat, %c1 : i64
    %hascs = arith.cmpi ne, %fcsum, %c0 : i64
    %true = arith.constant true
    %nocs = arith.xori %hascs, %true : i1
    %csbad = arith.andi %cs, %nocs : i1
    %r1 = scf.if %csbad -> (i64) {
      scf.yield %enotsup : i64
    } else {
      scf.if %cs {
        func.call @net_hdr_set_csum(%hdr, %cstart, %coff) : (!llvm.ptr, i64, i64) -> ()
        %c5 = arith.constant 5 : i64
        func.call @stat_add(%c5, %c1) : (i64, i64) -> ()
      }
      scf.yield %c0 : i64
    }
    %isgso = arith.cmpi ne, %gso, %c0 : i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %dogso = arith.andi %isgso, %ok1 : i1
    %r = scf.if %dogso -> (i64) {
      %mss = arith.andi %gso, %m16 : i64
      // hdr_len: Ethernet, IP and TCP headers (csum_start is the TCP
      // header's offset in the frame, data offset in its byte 12).
      %frame = llvm.getelementptr %hdr[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %doffp = llvm.getelementptr %frame[%cstart] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %doffp12 = llvm.getelementptr %doffp[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %doff8 = llvm.load %doffp12 : !llvm.ptr -> i8
      %doff = arith.extui %doff8 : i8 to i64
      %c4s = arith.constant 4 : i64
      %words = arith.shrui %doff, %c4s : i64
      %thl = arith.muli %words, %c4s : i64
      %hlen = arith.addi %cstart, %thl : i64
      %ts = arith.shrui %gso, %c32 : i64
      %type = arith.andi %ts, %m8 : i64
      // TCPV4 (1) needs HOST_TSO4 (bit 11), TCPV6 (4) HOST_TSO6 (bit 12).
      %tso4 = arith.constant 2048 : i64
      %tso6 = arith.constant 4096 : i64
      %is4 = arith.cmpi eq, %type, %c1 : i64
      %is6 = arith.cmpi eq, %type, %c4 : i64
      %b4 = arith.andi %feat, %tso4 : i64
      %b6 = arith.andi %feat, %tso6 : i64
      %h4 = arith.cmpi ne, %b4, %c0 : i64
      %h6 = arith.cmpi ne, %b6, %c0 : i64
      %ok4 = arith.andi %is4, %h4 : i1
      %ok6 = arith.andi %is6, %h6 : i1
      %okg0 = arith.ori %ok4, %ok6 : i1
      %okg = arith.andi %okg0, %cs : i1
      %rg = scf.if %okg -> (i64) {
        func.call @net_hdr_set_gso(%hdr, %type, %hlen, %mss) : (!llvm.ptr, i64, i64, i64) -> ()
        %c6 = arith.constant 6 : i64
        func.call @stat_add(%c6, %c1) : (i64, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %enotsup : i64
      }
      scf.yield %rg : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Toeplitz hash the device computes for the frames of this transmit
  // frame's flow in the receive direction (addresses and ports swapped),
  // under the accepted RSS key and hash types; -1 when no enabled hash
  // type applies or no configuration was accepted.  O(input bytes).
  func.func private @rss_hash_rev(%f: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c36 = arith.constant 36 : i64
    %c54 = arith.constant 54 : i64
    %c58 = arith.constant 58 : i64
    %m1 = arith.constant -1 : i64
    %fragmask = arith.constant 16383 : i64
    %e4 = arith.constant 2048 : i64
    %e6 = arith.constant 34525 : i64
    %gk = llvm.mlir.addressof @net_tz_keylen : !llvm.ptr
    %kl = llvm.load %gk atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %gty = llvm.mlir.addressof @net_rss_types : !llvm.ptr
    %types = llvm.load %gty atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %in = llvm.alloca %c36 x i8 : (i64) -> !llvm.ptr
    %hasl2 = arith.cmpi uge, %len, %c14 : i64
    %et = scf.if %hasl2 -> (i64) {
      %pe = llvm.getelementptr %f[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.call @be16_ld(%pe) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %is4 = arith.cmpi eq, %et, %e4 : i64
    %is6 = arith.cmpi eq, %et, %e6 : i64
    %n = scf.if %is4 -> (i64) {
      %ok = arith.cmpi uge, %len, %c34 : i64
      %r = scf.if %ok -> (i64) {
        %vihl = func.call @byte_at(%f, %c14) : (!llvm.ptr, i64) -> i64
        %ihlw = arith.andi %vihl, %c15 : i64
        %ihl = arith.muli %ihlw, %c4 : i64
        %c23 = arith.constant 23 : i64
        %proto = func.call @byte_at(%f, %c23) : (!llvm.ptr, i64) -> i64
        %c20 = arith.constant 20 : i64
        %pfo = llvm.getelementptr %f[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %fo0 = llvm.call @be16_ld(%pfo) : (!llvm.ptr) -> i64
        %fo = arith.andi %fo0, %fragmask : i64
        %whole = arith.cmpi eq, %fo, %c0 : i64
        %l4 = arith.addi %c14, %ihl : i64
        %l4e = arith.addi %l4, %c4 : i64
        %plen = arith.cmpi uge, %len, %l4e : i64
        %ports = arith.andi %whole, %plen : i1
        %c30 = arith.constant 30 : i64
        %c26 = arith.constant 26 : i64
        %pd = llvm.getelementptr %f[%c30] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ps = llvm.getelementptr %f[%c26] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u1 = llvm.call @memcpy(%in, %pd, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %in4 = llvm.getelementptr %in[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u2 = llvm.call @memcpy(%in4, %ps, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %tcp = arith.cmpi eq, %proto, %c6 : i64
        %udp = arith.cmpi eq, %proto, %c17 : i64
        %t2 = arith.andi %types, %c2 : i64
        %t4 = arith.andi %types, %c4 : i64
        %t1 = arith.andi %types, %c1 : i64
        %tcpon = arith.cmpi ne, %t2, %c0 : i64
        %udpon = arith.cmpi ne, %t4, %c0 : i64
        %ipon = arith.cmpi ne, %t1, %c0 : i64
        %a = arith.andi %tcp, %tcpon : i1
        %b = arith.andi %udp, %udpon : i1
        %ab = arith.ori %a, %b : i1
        %useports = arith.andi %ab, %ports : i1
        %k = scf.if %useports -> (i64) {
          %l4p = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dport = llvm.getelementptr %l4p[2] : (!llvm.ptr) -> !llvm.ptr, i8
          %in8 = llvm.getelementptr %in[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u3 = llvm.call @memcpy(%in8, %dport, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %c10 = arith.constant 10 : i64
          %in10 = llvm.getelementptr %in[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u4 = llvm.call @memcpy(%in10, %l4p, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          scf.yield %c12 : i64
        } else {
          %ipn = arith.select %ipon, %c8, %c0 : i64
          scf.yield %ipn : i64
        }
        scf.yield %k : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r : i64
    } else {
      %ok = arith.andi %is6, %hasl2 : i1
      %big = arith.cmpi uge, %len, %c54 : i64
      %ok6 = arith.andi %ok, %big : i1
      %r = scf.if %ok6 -> (i64) {
        %c20 = arith.constant 20 : i64
        %nh = func.call @byte_at(%f, %c20) : (!llvm.ptr, i64) -> i64
        %c38 = arith.constant 38 : i64
        %c22 = arith.constant 22 : i64
        %pd = llvm.getelementptr %f[%c38] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ps = llvm.getelementptr %f[%c22] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u1 = llvm.call @memcpy(%in, %pd, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %in16 = llvm.getelementptr %in[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u2 = llvm.call @memcpy(%in16, %ps, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %ports = arith.cmpi uge, %len, %c58 : i64
        %tcp = arith.cmpi eq, %nh, %c6 : i64
        %udp = arith.cmpi eq, %nh, %c17 : i64
        %t16 = arith.andi %types, %c16 : i64
        %t32 = arith.andi %types, %c32 : i64
        %t8 = arith.andi %types, %c8 : i64
        %tcpon = arith.cmpi ne, %t16, %c0 : i64
        %udpon = arith.cmpi ne, %t32, %c0 : i64
        %ipon = arith.cmpi ne, %t8, %c0 : i64
        %a = arith.andi %tcp, %tcpon : i1
        %b = arith.andi %udp, %udpon : i1
        %ab = arith.ori %a, %b : i1
        %useports = arith.andi %ab, %ports : i1
        %k = scf.if %useports -> (i64) {
          %l4p = llvm.getelementptr %f[%c54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dport = llvm.getelementptr %l4p[2] : (!llvm.ptr) -> !llvm.ptr, i8
          %in32 = llvm.getelementptr %in[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u3 = llvm.call @memcpy(%in32, %dport, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %in34 = llvm.getelementptr %in[%c34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u4 = llvm.call @memcpy(%in34, %l4p, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          scf.yield %c36 : i64
        } else {
          %ipn = arith.select %ipon, %c32, %c0 : i64
          scf.yield %ipn : i64
        }
        scf.yield %k : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r : i64
    }
    %keyed = arith.cmpi ne, %kl, %c0 : i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %go = arith.andi %keyed, %some : i1
    %h = scf.if %go -> (i64) {
      %tz = llvm.mlir.addressof @net_tz : !llvm.ptr
      %x = llvm.call @toeplitz_hash(%tz, %in, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    return %h : i64
  }

  // The transmit queue pair of a frame: its flow's owner.  A protocol that
  // knows it says so (@pkt::@rx_hash bit 63 with the pair in bits 48-55:
  // TCP passes on the pair its connection's segments arrive on, a reused
  // receive buffer keeps its own); otherwise, with RSS, the pair the
  // accepted indirection table steers the reversed flow to (rss_hash_rev);
  // otherwise the Maglev table of the active pairs indexed by the flow
  // hash, so each flow keeps one pair (and, with the device's automatic
  // multiqueue steering, its replies come back on it, virtio 1.2
  // §5.1.6.5.5).  O(1), plus the Toeplitz hash for unhinted RSS traffic.
  func.func private @tx_owner(%p: !llvm.ptr, %f: !llvm.ptr, %len: i64, %flow: i64, %np: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %m255 = arith.constant 255 : i64
    %hint = layout.load %p, @pkt::@rx_hash : !llvm.ptr -> i64
    %hinted = arith.cmpi slt, %hint, %c0 : i64
    %k = scf.if %hinted -> (i64) {
      %s = arith.shrui %hint, %c48 : i64
      %v = arith.andi %s, %m255 : i64
      scf.yield %v : i64
    } else {
      %gt = llvm.mlir.addressof @net_tx_tab : !llvm.ptr
      %fi = arith.andi %flow, %m255 : i64
      %tp = llvm.getelementptr %gt[0, %fi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i16>
      %t16 = llvm.load %tp : !llvm.ptr -> i16
      %byflow = arith.extui %t16 : i16 to i64
      %gn = llvm.mlir.addressof @net_rss_n : !llvm.ptr
      %n = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %rss = arith.cmpi ne, %n, %c0 : i64
      %v = scf.if %rss -> (i64) {
        %h = func.call @rss_hash_rev(%f, %len) : (!llvm.ptr, i64) -> i64
        %hok = arith.cmpi sge, %h, %c0 : i64
        %e = scf.if %hok -> (i64) {
          %nm = arith.subi %n, %c1 : i64
          %i = arith.andi %h, %nm : i64
          %q = func.call @net_rss_entry(%i) : (i64) -> i64
          scf.yield %q : i64
        } else {
          scf.yield %byflow : i64
        }
        scf.yield %e : i64
      } else {
        scf.yield %byflow : i64
      }
      scf.yield %v : i64
    }
    %in = arith.cmpi ult, %k, %np : i64
    %w = arith.remui %k, %np : i64
    %r = arith.select %in, %k, %w : i64
    return %r : i64
  }

  func.func @net_xmit(%p: !llvm.ptr) -> i64 {
    %drvu3 = llvm.mlir.addressof @net_users : !llvm.ptr
    llvm.call @drv_enter(%drvu3) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %np = func.call @net_pairs() : () -> i64
    %nodev = arith.cmpi eq, %np, %c0 : i64
    %r = scf.if %nodev -> (i64) {
      func.call @pkt_free(%p) : (!llvm.ptr) -> ()
      scf.yield %enodev : i64
    } else {
      %cstart = layout.load %p, @pkt::@csum_start : !llvm.ptr -> i64
      %coff = layout.load %p, @pkt::@csum_off : !llvm.ptr -> i64
      %gso = layout.load %p, @pkt::@gso : !llvm.ptr -> i64
      %ff = func.call @pkt_frame(%p) : (!llvm.ptr) -> !llvm.ptr
      %fln = func.call @pkt_len(%p) : (!llvm.ptr) -> i64
      %flow = func.call @net_flow_hash(%ff, %fln) : (!llvm.ptr, i64) -> i64
      %cset = layout.load %p, @pkt::@class : !llvm.ptr -> i64
      %cls = func.call @tx_class(%ff, %fln, %cset) : (!llvm.ptr, i64, i64) -> i64
      %k = func.call @tx_owner(%p, %ff, %fln, %flow, %np) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %gh = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
      %hl = llvm.load %gh : !llvm.ptr -> i64
      %hdr = func.call @pkt_push(%p, %hl) : (!llvm.ptr, i64) -> !llvm.ptr
      %nohdr = llvm.icmp "eq" %hdr, %null : !llvm.ptr
      %hr = scf.if %nohdr -> (i64) {
        scf.yield %enobufs : i64
      } else {
        %h = func.call @tx_header(%p, %hdr, %cstart, %coff, %gso) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        scf.yield %h : i64
      }
      %hok = arith.cmpi eq, %hr, %c0 : i64
      %rr = scf.if %hok -> (i64) {
        // Handed to the owner pair's queue: whoever holds its lock sends
        // it with its group (tx_run).
        layout.store %cls, %p, @pkt::@class : i64, !llvm.ptr
        layout.store %flow, %p, @pkt::@rx_hash : i64, !llvm.ptr
        %g = llvm.mlir.addressof @net_txqs : !llvm.ptr
        %txq = func.call @queue_at(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @tx_push(%txq, %p) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @tx_run(%txq) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        func.call @pkt_free(%p) : (!llvm.ptr) -> ()
        scf.yield %hr : i64
      }
      scf.yield %rr : i64
    }
    %drvu4 = llvm.mlir.addressof @net_users : !llvm.ptr
    llvm.call @drv_exit(%drvu4) : (!llvm.ptr) -> ()
    return %r : i64
  }

  //===-- probe ---------------------------------------------------------===//

  func.func private @queues_free(%rxq: !llvm.ptr, %txq: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %hr = llvm.icmp "ne" %rxq, %null : !llvm.ptr
    scf.if %hr {
      %cq = layout.load %rxq, @net_rxq::@compq : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%cq) : (!llvm.ptr) -> ()
      llvm.call @free(%rxq) : (!llvm.ptr) -> ()
    }
    %ht = llvm.icmp "ne" %txq, %null : !llvm.ptr
    scf.if %ht {
      %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      llvm.call @free(%txq) : (!llvm.ptr) -> ()
    }
    return
  }

  // Pacing tolerance and horizon of a new TX scheduler from the boot
  // arguments net.pace_slack_us (default 50) and net.pace_horizon_ms
  // (default 10000); out-of-range values keep the defaults.
  func.func private @tx_pacing_args(%ts: !llvm.ptr) {
    %c17 = arith.constant 17 : i64
    %c19 = arith.constant 19 : i64
    %d_s = arith.constant 50 : i64
    %d_h = arith.constant 10000 : i64
    %k1000 = arith.constant 1000 : i64
    %m1000000 = arith.constant 1000000 : i64
    %ks = llvm.mlir.addressof @k_pace_slack : !llvm.ptr
    %kh = llvm.mlir.addressof @k_pace_horizon : !llvm.ptr
    %su = llvm.call @boot_arg_num(%ks, %c17, %d_s) : (!llvm.ptr, i64, i64) -> i64
    %hm = llvm.call @boot_arg_num(%kh, %c19, %d_h) : (!llvm.ptr, i64, i64) -> i64
    %sn = arith.muli %su, %k1000 : i64
    %hn = arith.muli %hm, %m1000000 : i64
    %e = llvm.call @txs_set_pacing(%ts, %sn, %hn) : (!llvm.ptr, i64, i64) -> i64
    return
  }

  // Allocates and creates pair k's queue objects and virtqueues; stores
  // them at index k of the queue tables.  0 or a negative errno (the
  // objects of pair k are then freed).
  // Pair k's queues on dev: the objects a removed device left (net_remove
  // keeps them: the stack's receive task of pair k waits on the receive
  // object for good) get the new device's queues, otherwise new ones are
  // made.
  func.func private @pair_create(%dev: !llvm.ptr, %k: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %gr = llvm.mlir.addressof @net_rxqs : !llvm.ptr
    %old = func.call @queue_at(%gr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %kept = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %kept -> (i64) {
      %x = func.call @pair_reuse(%dev, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @pair_new(%dev, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // RX_TARGET: 128 buffers, 64 of the 64 KiB "big" buffers.
  func.func private @rx_target() -> i64 {
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c2048 = arith.constant 2048 : i64
    %ga = llvm.mlir.addressof @net_rxarea : !llvm.ptr
    %area = llvm.load %ga : !llvm.ptr -> i64
    %bigbuf = arith.cmpi ugt, %area, %c2048 : i64
    %t = arith.select %bigbuf, %c64, %c128 : i64
    return %t : i64
  }

  func.func private @pair_reuse(%dev: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gr = llvm.mlir.addressof @net_rxqs : !llvm.ptr
    %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
    %rxq = func.call @queue_at(%gr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %txq = func.call @queue_at(%gt, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %target = func.call @rx_target() : () -> i64
    layout.store %target, %rxq, @net_rxq::@target : i64, !llvm.ptr
    %rfp = work.fn_addr @rx_done
    %xfp = work.fn_addr @tx_done
    %ri = arith.muli %k, %c2 : i64
    %ti = arith.addi %ri, %c1 : i64
    %follow = arith.constant -1 : i64
    %rvq = llvm.call @vq_create(%dev, %ri, %follow, %rfp, %rxq) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %tvq = llvm.call @vq_create(%dev, %ti, %follow, %xfp, %txq) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %ro = llvm.icmp "ne" %rvq, %null : !llvm.ptr
    %to = llvm.icmp "ne" %tvq, %null : !llvm.ptr
    %qo = arith.andi %ro, %to : i1
    %r = scf.if %qo -> (i64) {
      layout.store %rvq, %rxq, @net_rxq::@vq : !llvm.ptr, !llvm.ptr
      layout.store %tvq, %txq, @net_txq::@vq : !llvm.ptr, !llvm.ptr
      %size = llvm.call @vq_stat(%tvq, %c7) : (!llvm.ptr, i64) -> i64
      layout.store %size, %txq, @net_txq::@limit : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func private @pair_new(%dev: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c40 = arith.constant 40 : i64
    %c72 = arith.constant 72 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %quantum = arith.constant 1514 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rxsz = layout.size @net_rxq
    %txsz = layout.size @net_txq
    %rxq = llvm.call @alloc_zeroed(%rxsz) : (i64) -> !llvm.ptr
    %txq = llvm.call @alloc_zeroed(%txsz) : (i64) -> !llvm.ptr
    %cq = llvm.call @compq_new(%c256) : (i64) -> !llvm.ptr
    // FQ perturbation: the boot-relative clock, distinct per pair (the
    // probe runs before the random generator is seeded).
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %c56 = arith.constant 56 : i64
    %ks = arith.shli %k, %c56 : i64
    %t1 = arith.xori %t0, %ks : i64
    %pert = func.call @mix64(%t1) : (i64) -> i64
    %ts = llvm.call @txs_create(%quantum, %pert) : (i64, i64) -> !llvm.ptr
    %a = llvm.icmp "ne" %rxq, %null : !llvm.ptr
    %b = llvm.icmp "ne" %txq, %null : !llvm.ptr
    %c = llvm.icmp "ne" %cq, %null : !llvm.ptr
    %d = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %ab = arith.andi %a, %b : i1
    %cd = arith.andi %c, %d : i1
    %all = arith.andi %ab, %cd : i1
    %r = scf.if %all -> (i64) {
      layout.store %cq, %rxq, @net_rxq::@compq : !llvm.ptr, !llvm.ptr
      %w = layout.addr %rxq, @net_rxq::@wait : !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      %target = func.call @rx_target() : () -> i64
      layout.store %target, %rxq, @net_rxq::@target : i64, !llvm.ptr
      layout.store %k, %rxq, @net_rxq::@pair : i64, !llvm.ptr
      layout.store %ts, %txq, @net_txq::@sched : !llvm.ptr, !llvm.ptr
      func.call @tx_pacing_args(%ts) : (!llvm.ptr) -> ()
      layout.store %k, %txq, @net_txq::@pair : i64, !llvm.ptr
      %t = layout.addr %txq, @net_txq::@timer : !llvm.ptr
      %tfp = work.fn_addr @tx_timer
      llvm.call @timer_init(%t, %tfp, %txq) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %dt = layout.addr %txq, @net_txq::@defer : !llvm.ptr
      %dfp = work.fn_addr @tx_defer_fire
      llvm.call @timer_init(%dt, %dfp, %txq) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %rfp = work.fn_addr @rx_done
      %xfp = work.fn_addr @tx_done
      %ri = arith.muli %k, %c2 : i64
      %ti = arith.addi %ri, %c1 : i64
      // Each queue's vector follows the first CPU that submits on it
      // after DRIVER_OK: the transmitting CPU, the receive task refilling.
      %follow = arith.constant -1 : i64
      %rvq = llvm.call @vq_create(%dev, %ri, %follow, %rfp, %rxq) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %tvq = llvm.call @vq_create(%dev, %ti, %follow, %xfp, %txq) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %ro = llvm.icmp "ne" %rvq, %null : !llvm.ptr
      %to = llvm.icmp "ne" %tvq, %null : !llvm.ptr
      %qo = arith.andi %ro, %to : i1
      %rr = scf.if %qo -> (i64) {
        layout.store %rvq, %rxq, @net_rxq::@vq : !llvm.ptr, !llvm.ptr
        layout.store %tvq, %txq, @net_txq::@vq : !llvm.ptr, !llvm.ptr
        %size = llvm.call @vq_stat(%tvq, %c7) : (!llvm.ptr, i64) -> i64
        layout.store %size, %txq, @net_txq::@limit : i64, !llvm.ptr
        %gr = llvm.mlir.addressof @net_rxqs : !llvm.ptr
        %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
        %pr = llvm.getelementptr %gr[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i64>
        %pt = llvm.getelementptr %gt[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i64>
        %ir = llvm.ptrtoint %rxq : !llvm.ptr to i64
        %it = llvm.ptrtoint %txq : !llvm.ptr to i64
        llvm.store %ir, %pr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.store %it, %pt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        func.call @queues_free(%rxq, %txq) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %enodev : i64
      }
      scf.yield %rr : i64
    } else {
      llvm.call @free(%cq) : (!llvm.ptr) -> ()
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      llvm.call @free(%rxq) : (!llvm.ptr) -> ()
      llvm.call @free(%txq) : (!llvm.ptr) -> ()
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  // Steers receive traffic over `np` pairs: RSS when negotiated, else
  // VQ_PAIRS_SET.  0 or a negative errno.
  func.func private @steer(%np: i64, %feat: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c18 = arith.constant 18 : i64
    %c40 = arith.constant 40 : i64
    %c128 = arith.constant 128 : i64
    %types = arith.constant 63 : i64
    %frss = arith.constant 1152921504606846976 : i64
    %rb = arith.andi %feat, %frss : i64
    %rss = arith.cmpi ne, %rb, %c0 : i64
    %r = scf.if %rss -> (i64) {
      %g = llvm.mlir.addressof @net_dev : !llvm.ptr
      %dev = llvm.load %g : !llvm.ptr -> !llvm.ptr
      %tl = llvm.call @virtio_cfg_read16(%dev, %c18) : (!llvm.ptr, i64) -> i64
      // Largest power of two <= min(device table length, 128), at least 1.
      %cap = arith.minui %tl, %c128 : i64
      %n = scf.while (%v = %c128) : (i64) -> i64 {
        %big = arith.cmpi ugt, %v, %cap : i64
        %gt1 = arith.cmpi ugt, %v, %c1 : i64
        %more = arith.andi %big, %gt1 : i1
        scf.condition(%more) %v : i64
      } do {
      ^bb0(%v: i64):
        %h = arith.shrui %v, %c1 : i64
        scf.yield %h : i64
      }
      %table = llvm.alloca %c128 x i16 : (i64) -> !llvm.ptr
      %fe = func.call @net_rss_table_fill(%table, %n, %np) : (!llvm.ptr, i64, i64) -> i64
      %fok = arith.cmpi eq, %fe, %c0 : i64
      %x = scf.if %fok -> (i64) {
        %key = llvm.mlir.addressof @net_rss_default_key : !llvm.ptr
        %y = func.call @net_rss_config(%types, %table, %n, %c0, %np, %key, %c40) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %fe : i64
      }
      scf.yield %x : i64
    } else {
      %pd = llvm.alloca %c1 x i16 : (i64) -> !llvm.ptr
      %n16 = arith.trunci %np : i64 to i16
      llvm.store %n16, %pd : i16, !llvm.ptr
      %x = func.call @net_ctrl(%c4, %c0, %pd, %c2) : (i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @net_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %ebusy = arith.constant -16 : i64
    // CSUM 0, GUEST_CSUM 1, MTU 3, MAC 5, GUEST_TSO4 7, GUEST_TSO6 8,
    // HOST_TSO4 11, HOST_TSO6 12, MRG_RXBUF 15, STATUS 16, CTRL_VQ 17,
    // CTRL_RX 18, MQ 22, VQ_NOTF_COAL 52, NOTF_COAL 53, HASH_REPORT 57,
    // RSS 60.
    %wanted = arith.constant 1310547491569506731 : i64
    %fmac = arith.constant 32 : i64
    %fmtu = arith.constant 8 : i64
    %fctrl = arith.constant 131072 : i64
    %fmq = arith.constant 4194304 : i64
    %frss = arith.constant 1152921504606846976 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gdev = llvm.mlir.addressof @net_dev : !llvm.ptr
    %old = llvm.load %gdev atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %r2 = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %gf = llvm.mlir.addressof @net_feat : !llvm.ptr
        llvm.store %feat, %gf atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        // Header: 12 bytes, 20 with HASH_REPORT.  Receive buffers: 1792
        // frame bytes (one pool buffer); with GUEST_TSO4/6 but without
        // MRG_RXBUF 65550 ("big packets", §5.1.6.3.1).
        %fhash = arith.constant 144115188075855872 : i64
        %hb = arith.andi %feat, %fhash : i64
        %hashrep = arith.cmpi ne, %hb, %c0 : i64
        %c12h = arith.constant 12 : i64
        %c20h = arith.constant 20 : i64
        %hl = arith.select %hashrep, %c20h, %c12h : i64
        %fgtso = arith.constant 384 : i64
        %fmrgb = arith.constant 32768 : i64
        %tb = arith.andi %feat, %fgtso : i64
        %mb = arith.andi %feat, %fmrgb : i64
        %gtso = arith.cmpi ne, %tb, %c0 : i64
        %nomrg = arith.cmpi eq, %mb, %c0 : i64
        %bigrx = arith.andi %gtso, %nomrg : i1
        %small = arith.constant 1792 : i64
        %large = arith.constant 65550 : i64
        %fcap = arith.select %bigrx, %large, %small : i64
        %area = arith.addi %fcap, %hl : i64
        %ghl = llvm.mlir.addressof @net_hdrlen : !llvm.ptr
        llvm.store %hl, %ghl : i64, !llvm.ptr
        %gar = llvm.mlir.addressof @net_rxarea : !llvm.ptr
        llvm.store %area, %gar : i64, !llvm.ptr
        %mqb = arith.andi %feat, %fmq : i64
        %rssb = arith.andi %feat, %frss : i64
        %mqrss = arith.ori %mqb, %rssb : i64
        %haspairs = arith.cmpi ne, %mqrss, %c0 : i64
        %maxp = scf.if %haspairs -> (i64) {
          %v = llvm.call @virtio_cfg_read16(%dev, %c8) : (!llvm.ptr, i64) -> i64
          %v1 = arith.maxui %v, %c1 : i64
          scf.yield %v1 : i64
        } else {
          scf.yield %c1 : i64
        }
        %gac = llvm.mlir.addressof @acpi_cpu_count : !llvm.ptr
        %cpus0 = llvm.load %gac : !llvm.ptr -> i64
        %cpus = arith.maxui %cpus0, %c1 : i64
        %np0 = arith.minui %maxp, %cpus : i64
        %maxc = layout.constant @MAX_CPUS
        %np = arith.minui %np0, %maxc : i64
        %made = scf.while (%k = %c0) : (i64) -> i64 {
          %more = arith.cmpi ult, %k, %np : i64
          %ok = scf.if %more -> (i1) {
            %e = func.call @pair_create(%dev, %k) : (!llvm.ptr, i64) -> i64
            %okk = arith.cmpi eq, %e, %c0 : i64
            scf.yield %okk : i1
          } else {
            %false = arith.constant false
            scf.yield %false : i1
          }
          %k1 = arith.addi %k, %c1 : i64
          %kn = arith.select %ok, %k1, %k : i64
          scf.condition(%ok) %kn : i64
        } do {
        ^bb0(%k: i64):
          scf.yield %k : i64
        }
        %ctrlb = arith.andi %feat, %fctrl : i64
        %hasctrl = arith.cmpi ne, %ctrlb, %c0 : i64
        %ctrlq = scf.if %hasctrl -> (!llvm.ptr) {
          %two = arith.muli %maxp, %c2 : i64
          %ci = arith.select %haspairs, %two, %c2 : i64
          %ctl = llvm.call @vq_create(%dev, %ci, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %ctl : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %anypair = arith.cmpi ugt, %made, %c0 : i64
        %r3 = scf.if %anypair -> (i64) {
          // Receive rings are populated before DRIVER_OK (§3.1.1 step 7)
          // and kicked after it, so these posts do not count as a queue's
          // first submission (its vector follows the receive task).
          %grf = llvm.mlir.addressof @net_rxqs : !llvm.ptr
          scf.for %k = %c0 to %made step %c1 : i64 {
            %rxq = func.call @queue_at(%grf, %k) : (!llvm.ptr, i64) -> !llvm.ptr
            %n = func.call @rx_fill(%rxq) : (!llvm.ptr) -> i64
          }
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          scf.if %dok {
            %macb = arith.andi %feat, %fmac : i64
            %hasmac = arith.cmpi ne, %macb, %c0 : i64
            scf.if %hasmac {
              %gm = llvm.mlir.addressof @net_macaddr : !llvm.ptr
              %c6 = arith.constant 6 : i64
              scf.for %i = %c0 to %c6 step %c1 : i64 {
                %m = llvm.call @virtio_cfg_read8(%dev, %i) : (!llvm.ptr, i64) -> i64
                %b = arith.trunci %m : i64 to i8
                %mp = llvm.getelementptr %gm[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<6 x i8>
                llvm.store %b, %mp : i8, !llvm.ptr
              }
            }
            %mtub = arith.andi %feat, %fmtu : i64
            %hasmtu = arith.cmpi ne, %mtub, %c0 : i64
            scf.if %hasmtu {
              %mtu = llvm.call @virtio_cfg_read16(%dev, %c10) : (!llvm.ptr, i64) -> i64
              %gmtu = llvm.mlir.addressof @net_mtu_dev : !llvm.ptr
              llvm.store %mtu, %gmtu : i64, !llvm.ptr
            }
            %rss = arith.cmpi ne, %rssb, %c0 : i64
            scf.if %rss {
              %ht = llvm.call @virtio_cfg_read32(%dev, %c20) : (!llvm.ptr, i64) -> i64
              %ght = llvm.mlir.addressof @net_hash_types : !llvm.ptr
              llvm.store %ht, %ght atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            }
            %gp = llvm.mlir.addressof @net_maxp : !llvm.ptr
            llvm.store %maxp, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %gctl = llvm.mlir.addressof @net_ctrlq : !llvm.ptr
            llvm.store %ctrlq, %gctl atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %dev, %gdev atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            // Link changes (VIRTIO_NET_F_STATUS) reach link_cfg_changed;
            // the link is read once the stack is attached (link_bind).
            %lcb = work.fn_addr @link_cfg_changed
            llvm.call @virtio_set_config_cb(%dev, %lcb, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
            // More than one pair carries traffic only once steering is set
            // (§5.1.6.5.5); on failure everything stays on pair 0.
            %multi = arith.cmpi ugt, %made, %c1 : i64
            %ctrlok = llvm.icmp "ne" %ctrlq, %null : !llvm.ptr
            %trysteer = arith.andi %multi, %ctrlok : i1
            %active = scf.if %trysteer -> (i64) {
              %s = func.call @steer(%made, %feat) : (i64, i64) -> i64
              %sok = arith.cmpi eq, %s, %c0 : i64
              %act = arith.select %sok, %made, %c1 : i64
              %sbad = arith.cmpi ne, %s, %c0 : i64
              scf.if %sbad {
                %m = llvm.mlir.addressof @net_steerfail : !llvm.ptr
                llvm.call @puts(%m) : (!llvm.ptr) -> ()
                llvm.call @putu64(%s) : (i64) -> ()
                %nl = arith.constant 10 : i8
                llvm.call @putc(%nl) : (i8) -> ()
              }
              scf.yield %act : i64
            } else {
              scf.yield %c1 : i64
            }
            // Transmit owners of unhinted flows without RSS (tx_owner).
            %spread = arith.cmpi ugt, %active, %c1 : i64
            %te = scf.if %spread -> (i64) {
              %gtt = llvm.mlir.addressof @net_tx_tab : !llvm.ptr
              %c256t = arith.constant 256 : i64
              %x = llvm.call @maglev_fill(%gtt, %c256t, %active, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %c0 : i64
            }
            %teok = arith.cmpi eq, %te, %c0 : i64
            scf.if %teok {
            } else {
              %m = llvm.mlir.addressof @net_steerfail : !llvm.ptr
              llvm.call @puts(%m) : (!llvm.ptr) -> ()
              llvm.call @putu64(%te) : (i64) -> ()
              %nl = arith.constant 10 : i8
              llvm.call @putc(%nl) : (i8) -> ()
            }
            %gnp = llvm.mlir.addressof @net_npairs : !llvm.ptr
            llvm.store %active, %gnp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %gr = llvm.mlir.addressof @net_rxqs : !llvm.ptr
            scf.for %k = %c0 to %made step %c1 : i64 {
              %rxq = func.call @queue_at(%gr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
              %rvq = layout.load %rxq, @net_rxq::@vq : !llvm.ptr -> !llvm.ptr
              llvm.call @vq_kick(%rvq) : (!llvm.ptr) -> ()
            }
            %m = llvm.mlir.addressof @net_msg : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
            llvm.call @putu64(%active) : (i64) -> ()
            %rssact = arith.andi %rss, %trysteer : i1
            scf.if %rssact {
              %mr = llvm.mlir.addressof @net_rssmsg : !llvm.ptr
              llvm.call @puts(%mr) : (!llvm.ptr) -> ()
            }
            %nl = arith.constant 10 : i8
            llvm.call @putc(%nl) : (i8) -> ()
            // Coalescing is best effort (§5.1.6.5.6): a refusal leaves
            // every notification immediate.
            %ce = llvm.call @netcoal_start() : () -> i64
            %cbad = arith.cmpi ne, %ce, %c0 : i64
            scf.if %cbad {
              %mc = llvm.mlir.addressof @net_coalfail : !llvm.ptr
              llvm.call @puts(%mc) : (!llvm.ptr) -> ()
              llvm.call @putu64(%ce) : (i64) -> ()
              llvm.call @putc(%nl) : (i8) -> ()
            }
          }
          scf.yield %d : i64
        } else {
          %enodev = arith.constant -19 : i64
          scf.yield %enodev : i64
        }
        %vfail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %vfail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      // The stack attaches the bound NIC (receive tasks, DHCP, IPv6); when
      // it cannot, the device is released again.
      %attachable = arith.cmpi eq, %r2, %c0 : i64
      %r4 = scf.if %attachable -> (i64) {
        %at = llvm.call @net_attach() : () -> i64
        %afail = arith.cmpi ne, %at, %c0 : i64
        scf.if %afail {
          %u = func.call @net_remove(%pci) : (!llvm.ptr) -> i64
        } else {
          %bd = llvm.load %gdev atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
          func.call @link_bind(%bd) : (!llvm.ptr) -> ()
        }
        scf.yield %at : i64
      } else {
        scf.yield %r2 : i64
      }
      %bad = arith.cmpi ne, %r4, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @net_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%r4) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %r4 : i64
    }
    return %r : i64
  }

  //===-- link state ----------------------------------------------------===//

  // Re-reads the link of the device it is read from (lock held): up when
  // a device is bound and, with VIRTIO_NET_F_STATUS, its configuration's
  // status has VIRTIO_NET_S_LINK_UP (bit 0; without STATUS the link is
  // up, §5.1.4.2); a change is recorded and posted (EV_LINK_UP with the
  // queue pairs, EV_LINK_DOWN; a post the bus refuses is counted there).
  func.func private @link_eval() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %fstatus = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @net_link_dev : !llvm.ptr
    %dev = llvm.load %gd : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %up = scf.if %bound -> (i64) {
      %feat = func.call @net_features() : () -> i64
      %sb = arith.andi %feat, %fstatus : i64
      %hass = arith.cmpi ne, %sb, %c0 : i64
      %v = scf.if %hass -> (i64) {
        %st = llvm.call @virtio_cfg_read16(%dev, %c6) : (!llvm.ptr, i64) -> i64
        %u = arith.andi %st, %c1 : i64
        scf.yield %u : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %gl = llvm.mlir.addressof @net_link : !llvm.ptr
    %old = llvm.load %gl : !llvm.ptr -> i64
    llvm.store %up, %gl atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %changed = arith.cmpi ne, %old, %up : i64
    scf.if %changed {
      %isup = arith.cmpi ne, %up, %c0 : i64
      %kup = layout.constant @EV_LINK_UP
      %kdown = layout.constant @EV_LINK_DOWN
      %k = arith.select %isup, %kup, %kdown : i64
      %np = func.call @net_pairs() : () -> i64
      %a = arith.select %isup, %np, %c0 : i64
      %e = llvm.call @evbus_post(%k, %a, %c0, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  // The link is read from dev from now on (null: no device, link down).
  func.func private @link_bind(%dev: !llvm.ptr) {
    %lk = llvm.mlir.addressof @net_link_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %gd = llvm.mlir.addressof @net_link_dev : !llvm.ptr
    llvm.store %dev, %gd : !llvm.ptr, !llvm.ptr
    func.call @link_eval() : () -> ()
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Configuration-change callback (interrupt context; may run without a
  // change when MSI-X entry 0 also serves queues).
  func.func private @link_cfg_changed(%unused: !llvm.ptr) {
    %lk = llvm.mlir.addressof @net_link_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    func.call @link_eval() : () -> ()
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @net_link_up() -> i64 {
    %gl = llvm.mlir.addressof @net_link : !llvm.ptr
    %v = llvm.load %gl atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  //===-- accessors -----------------------------------------------------===//

  func.func @net_pairs() -> i64 {
    %g = llvm.mlir.addressof @net_npairs : !llvm.ptr
    %v = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @net_features() -> i64 {
    %g = llvm.mlir.addressof @net_feat : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @net_mac(%out: !llvm.ptr) {
    %c6 = arith.constant 6 : i64
    %g = llvm.mlir.addressof @net_macaddr : !llvm.ptr
    %u = llvm.call @memcpy(%out, %g, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func @net_dev_mtu() -> i64 {
    %g = llvm.mlir.addressof @net_mtu_dev : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @net_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %isq = arith.cmpi eq, %k, %c4 : i64
    %r = scf.if %isq -> (i64) {
      %np = func.call @net_pairs() : () -> i64
      %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
      %s = work.parallel_reduce addi %c0 to %np {
      ^bb0(%i: i64):
        %txq = func.call @queue_at(%gt, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
        %d = llvm.call @txs_stat(%ts, %c2) : (!llvm.ptr, i64) -> i64
        %l = llvm.call @txs_stat(%ts, %c3) : (!llvm.ptr, i64) -> i64
        %h = llvm.call @txs_stat(%ts, %c4) : (!llvm.ptr, i64) -> i64
        %a1 = arith.addi %d, %l : i64
        %a2 = arith.addi %a1, %h : i64
        work.reduce_yield %a2
      }
      scf.yield %s : i64
    } else {
      %c14 = arith.constant 14 : i64
      %ok = arith.cmpi ult, %k, %c14 : i64
      %kk = arith.select %ok, %k, %c0 : i64
      %sc = func.call @stats_ctr() : () -> !llvm.ptr
      %v = func.call @pcpu_ctr_sum(%sc, %kk) : (!llvm.ptr, i64) -> i64
      %m1 = arith.constant -1 : i64
      %v1 = arith.select %ok, %v, %m1 : i64
      scf.yield %v1 : i64
    }
    return %r : i64
  }

  //===-- control queue (§5.1.6.5) --------------------------------------===//

  func.func @net_ctrl(%class: i64, %cmd: i64, %data: !llvm.ptr, %len: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %r = func.call @net_ctrl_reply(%class, %cmd, %data, %len, %null, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @net_ctrl_reply(%class: i64, %cmd: i64, %data: !llvm.ptr, %len: i64, %res: !llvm.ptr, %reslen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %eio = arith.constant -5 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sgb = layout.size @sg
    %sgn = arith.muli %sgb, %c4 : i64
    %sg = llvm.alloca %sgn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hdr = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %ack = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %gq = llvm.mlir.addressof @net_ctrlq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %eopnotsupp : i64
    } else {
      %cl = arith.trunci %class : i64 to i8
      %cm = arith.trunci %cmd : i64 to i8
      llvm.store %cl, %hdr : i8, !llvm.ptr
      %h1 = llvm.getelementptr %hdr[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %cm, %h1 : i8, !llvm.ptr
      %unset = arith.constant -1 : i8
      llvm.store %unset, %ack : i8, !llvm.ptr
      func.call @sg_set(%sg, %c0, %hdr, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %hasdata = arith.cmpi ne, %len, %c0 : i64
      %nout = scf.if %hasdata -> (i64) {
        func.call @sg_set(%sg, %c1, %data, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c2 : i64
      } else {
        scf.yield %c1 : i64
      }
      func.call @sg_set(%sg, %nout, %ack, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %hasres = arith.cmpi ne, %reslen, %c0 : i64
      %nin = scf.if %hasres -> (i64) {
        %ri = arith.addi %nout, %c1 : i64
        func.call @sg_set(%sg, %ri, %res, %reslen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c2 : i64
      } else {
        scf.yield %c1 : i64
      }
      %second = arith.constant 1000000000 : i64
      %got = llvm.call @vq_call(%q, %sg, %nout, %nin, %second) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %failed = arith.cmpi slt, %got, %c0 : i64
      %rr = scf.if %failed -> (i64) {
        scf.yield %got : i64
      } else {
        %a8 = llvm.load %ack : !llvm.ptr -> i8
        %z8 = arith.constant 0 : i8
        %ok = arith.cmpi eq, %a8, %z8 : i8
        %want = arith.addi %reslen, %c1 : i64
        %all = arith.cmpi eq, %got, %want : i64
        %good = arith.andi %ok, %all : i1
        %rc = arith.select %good, %c0, %eio : i64
        scf.yield %rc : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  llvm.mlir.global internal @net_promisc(1 : i64) {alignment = 8 : i64} : i64

  // VIRTIO_NET_CTRL_RX (class 0) command cmd with a one-byte on / off.
  func.func private @rx_mode(%cmd: i64, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %v = arith.trunci %on : i64 to i8
    llvm.store %v, %b : i8, !llvm.ptr
    %r = func.call @net_ctrl(%c0, %cmd, %b, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @net_rx_mc_filter(%macs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %eopnotsupp = arith.constant -95 : i64
    %fctrlrx = arith.constant 262144 : i64
    %feat = func.call @net_features() : () -> i64
    %fb = arith.andi %feat, %fctrlrx : i64
    %has = arith.cmpi ne, %fb, %c0 : i64
    %r = scf.if %has -> (i64) {
      // struct virtio_net_ctrl_mac twice: unicast {le32 0}, multicast
      // {le32 n, n MACs}.
      %ml = arith.muli %n, %c6 : i64
      %len = arith.addi %ml, %c8 : i64
      %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %nomem = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        %enomem = arith.constant -12 : i64
        scf.yield %enomem : i64
      } else {
        %z = arith.constant 0 : i32
        llvm.store %z, %buf {alignment = 1 : i64} : i32, !llvm.ptr
        %b4 = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i8
        %n32 = arith.trunci %n : i64 to i32
        llvm.store %n32, %b4 {alignment = 1 : i64} : i32, !llvm.ptr
        %b8 = llvm.getelementptr %buf[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %u = llvm.call @memcpy(%b8, %macs, %ml) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %t = func.call @net_ctrl(%c1, %c0, %buf, %len) : (i64, i64, !llvm.ptr, i64) -> i64
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %tok = arith.cmpi eq, %t, %c0 : i64
        %gp = llvm.mlir.addressof @net_promisc : !llvm.ptr
        %pr = llvm.load %gp : !llvm.ptr -> i64
        %want = arith.select %tok, %c0, %c1 : i64
        %chg = arith.cmpi ne, %pr, %want : i64
        %y = scf.if %chg -> (i64) {
          %m = func.call @rx_mode(%c0, %want) : (i64, i64) -> i64
          %mok = arith.cmpi eq, %m, %c0 : i64
          scf.if %mok {
            llvm.store %want, %gp : i64, !llvm.ptr
          }
          %e = arith.select %tok, %m, %t : i64
          scf.yield %e : i64
        } else {
          scf.yield %t : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %eopnotsupp : i64
    }
    return %r : i64
  }

  func.func @net_max_pairs() -> i64 {
    %g = llvm.mlir.addressof @net_maxp : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  //===-- receive-side scaling ------------------------------------------===//

  // Maglev table of the pairs (lib/hash/maglev.mlir, seed 0): every pair
  // owns n / pairs entries rounded either way, and a different pair count
  // re-steers few flow groups.
  func.func @net_rss_table_fill(%table: !llvm.ptr, %n: i64, %pairs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p1 = arith.maxui %pairs, %c1 : i64
    %r = llvm.call @maglev_fill(%table, %n, %p1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  // struct virtio_net_rss_config: le32 hash_types, le16
  // indirection_table_mask, le16 unclassified_queue, le16 table[n], le16
  // max_tx_vq, u8 hash_key_length, key.
  func.func @net_rss_config(%types: i64, %table: !llvm.ptr, %n: i64, %unclass: i64, %pairs: i64, %key: !llvm.ptr, %keylen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c128 = arith.constant 128 : i64
    %c320 = arith.constant 320 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %buf = llvm.alloca %c320 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gf = llvm.mlir.addressof @net_feat : !llvm.ptr
    %feat = llvm.load %gf atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %frss = arith.constant 1152921504606846976 : i64
    %rb = arith.andi %feat, %frss : i64
    %rss = arith.cmpi ne, %rb, %c0 : i64
    %nm1 = arith.subi %n, %c1 : i64
    %and = arith.andi %n, %nm1 : i64
    %pow2 = arith.cmpi eq, %and, %c0 : i64
    %nz = arith.cmpi ne, %n, %c0 : i64
    %small = arith.cmpi ule, %n, %c128 : i64
    %kfit = arith.cmpi ule, %keylen, %c40 : i64
    %v0 = arith.andi %pow2, %nz : i1
    %v1 = arith.andi %v0, %small : i1
    %valid = arith.andi %v1, %kfit : i1
    %r = scf.if %rss -> (i64) {
      %rr = scf.if %valid -> (i64) {
        %gt = llvm.mlir.addressof @net_hash_types : !llvm.ptr
        %sup = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %t = arith.andi %types, %sup : i64
        %t32 = arith.trunci %t : i64 to i32
        llvm.store %t32, %buf {alignment = 1 : i64} : i32, !llvm.ptr
        %p4 = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i8
        %m16 = arith.trunci %nm1 : i64 to i16
        llvm.store %m16, %p4 {alignment = 1 : i64} : i16, !llvm.ptr
        %p6 = llvm.getelementptr %buf[6] : (!llvm.ptr) -> !llvm.ptr, i8
        %u16 = arith.trunci %unclass : i64 to i16
        llvm.store %u16, %p6 {alignment = 1 : i64} : i16, !llvm.ptr
        scf.for %i = %c0 to %n step %c1 : i64 {
          %e = llvm.getelementptr %table[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %v = llvm.load %e : !llvm.ptr -> i16
          %i2 = arith.muli %i, %c2 : i64
          %o = arith.addi %i2, %c8 : i64
          %d = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %v, %d {alignment = 1 : i64} : i16, !llvm.ptr
        }
        %n2 = arith.muli %n, %c2 : i64
        %after = arith.addi %n2, %c8 : i64
        %pm = llvm.getelementptr %buf[%after] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pr16 = arith.trunci %pairs : i64 to i16
        llvm.store %pr16, %pm {alignment = 1 : i64} : i16, !llvm.ptr
        %ko = arith.addi %after, %c2 : i64
        %pk = llvm.getelementptr %buf[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %kl8 = arith.trunci %keylen : i64 to i8
        llvm.store %kl8, %pk : i8, !llvm.ptr
        %kd = arith.addi %ko, %c1 : i64
        scf.for %i = %c0 to %keylen step %c1 : i64 {
          %sp = llvm.getelementptr %key[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %sp : !llvm.ptr -> i8
          %o = arith.addi %kd, %i : i64
          %d = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b, %d : i8, !llvm.ptr
        }
        %total = arith.addi %kd, %keylen : i64
        %cmq = arith.constant 4 : i64
        %x = func.call @net_ctrl(%cmq, %c1, %buf, %total) : (i64, i64, !llvm.ptr, i64) -> i64
        %accepted = arith.cmpi eq, %x, %c0 : i64
        scf.if %accepted {
          %gn = llvm.mlir.addressof @net_rss_n : !llvm.ptr
          llvm.store %c0, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %gty = llvm.mlir.addressof @net_rss_types : !llvm.ptr
          llvm.store %t, %gty atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          // The transmit side predicts the device's hash (tx_owner): byte
          // tables of the key, rebuilt only when the key changes (the
          // steering controller resends the same key with every move).
          %gkl = llvm.mlir.addressof @net_tz_keylen : !llvm.ptr
          %gk = llvm.mlir.addressof @net_tz_key : !llvm.ptr
          %okl = llvm.load %gkl atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %samelen = arith.cmpi eq, %okl, %keylen : i64
          %same = scf.if %samelen -> (i1) {
            %d = llvm.call @memcmp(%gk, %key, %keylen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
            %z = arith.constant 0 : i32
            %e = arith.cmpi eq, %d, %z : i32
            scf.yield %e : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.if %same {
          } else {
            llvm.store %c0, %gkl atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %tz = llvm.mlir.addressof @net_tz : !llvm.ptr
            %c36 = arith.constant 36 : i64
            llvm.call @toeplitz_build(%tz, %key, %keylen, %c36) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
            %u = llvm.call @memcpy(%gk, %key, %keylen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.store %keylen, %gkl atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          %gtab = llvm.mlir.addressof @net_rss_tab : !llvm.ptr
          scf.for %i = %c0 to %n step %c1 : i64 {
            %e = llvm.getelementptr %table[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
            %v = llvm.load %e : !llvm.ptr -> i16
            %d = llvm.getelementptr %gtab[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<128 x i16>
            llvm.store %v, %d : i16, !llvm.ptr
          }
          llvm.store %n, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        }
        scf.yield %x : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %eopnotsupp : i64
    }
    return %r : i64
  }

  //===-- offload header fields (§5.1.6.2) ------------------------------===//

  // flags |= VIRTIO_NET_HDR_F_NEEDS_CSUM; csum_start @6, csum_offset @8.
  func.func @net_hdr_set_csum(%hdr: !llvm.ptr, %start: i64, %off: i64) {
    %f = llvm.load %hdr : !llvm.ptr -> i8
    %one = arith.constant 1 : i8
    %fn = arith.ori %f, %one : i8
    llvm.store %fn, %hdr : i8, !llvm.ptr
    %p6 = llvm.getelementptr %hdr[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %s16 = arith.trunci %start : i64 to i16
    llvm.store %s16, %p6 {alignment = 1 : i64} : i16, !llvm.ptr
    %p8 = llvm.getelementptr %hdr[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %o16 = arith.trunci %off : i64 to i16
    llvm.store %o16, %p8 {alignment = 1 : i64} : i16, !llvm.ptr
    return
  }

  // gso_type @1 (TCPV4 1, UDP 3, TCPV6 4, UDP_L4 5), hdr_len @2,
  // gso_size @4.
  func.func @net_hdr_set_gso(%hdr: !llvm.ptr, %type: i64, %hdrlen: i64, %size: i64) {
    %p1 = llvm.getelementptr %hdr[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %t8 = arith.trunci %type : i64 to i8
    llvm.store %t8, %p1 : i8, !llvm.ptr
    %p2 = llvm.getelementptr %hdr[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %h16 = arith.trunci %hdrlen : i64 to i16
    llvm.store %h16, %p2 {alignment = 1 : i64} : i16, !llvm.ptr
    %p4 = llvm.getelementptr %hdr[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %s16 = arith.trunci %size : i64 to i16
    llvm.store %s16, %p4 {alignment = 1 : i64} : i16, !llvm.ptr
    return
  }

  //===-- receive steering and per-pair state ---------------------------===//

  // Entries of the accepted RSS indirection table (0 before the device
  // accepted a configuration, or without RSS).
  func.func @net_rss_entries() -> i64 {
    %gn = llvm.mlir.addressof @net_rss_n : !llvm.ptr
    %n = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  // Per-pair counters: kind 0 frames received, 1 frames transmitted, 2
  // bytes queued in the TX scheduler, 3 interrupts of the receive queue's
  // MSI-X entry (vq_stat 1), 4 frame bytes received, 5 frame bytes
  // transmitted; -1 for a pair or kind out of range.
  func.func @net_pair_stat(%k: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %np = func.call @net_pairs() : () -> i64
    %inr = arith.cmpi ult, %k, %np : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %kok = arith.cmpi ule, %kind, %c5 : i64
    %ok0 = arith.andi %inr, %kok : i1
    %isb = arith.cmpi uge, %kind, %c4 : i64
    %okb = arith.andi %ok0, %isb : i1
    %true = arith.constant true
    %notb = arith.xori %isb, %true : i1
    %ok = arith.andi %ok0, %notb : i1
    %rb = scf.if %okb -> (i64) {
      %isrb = arith.cmpi eq, %kind, %c4 : i64
      %x = scf.if %isrb -> (i64) {
        %gr = llvm.mlir.addressof @net_rxqs : !llvm.ptr
        %rxq = func.call @queue_at(%gr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = layout.load %rxq, @net_rxq::@bytes atomic monotonic : !llvm.ptr -> i64
        scf.yield %v : i64
      } else {
        %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
        %txq = func.call @queue_at(%gt, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = layout.load %txq, @net_txq::@bytes atomic monotonic : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    %r = scf.if %ok -> (i64) {
      %isf = arith.cmpi eq, %kind, %c0 : i64
      %isirq = arith.cmpi eq, %kind, %c3 : i64
      %isrx = arith.ori %isf, %isirq : i1
      %isbl = arith.cmpi eq, %kind, %c2 : i64
      %v = scf.if %isrx -> (i64) {
        %gr = llvm.mlir.addressof @net_rxqs : !llvm.ptr
        %rxq = func.call @queue_at(%gr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %n = scf.if %isirq -> (i64) {
          %rvq = layout.load %rxq, @net_rxq::@vq : !llvm.ptr -> !llvm.ptr
          %x = llvm.call @vq_stat(%rvq, %c1) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = layout.load %rxq, @net_rxq::@frames atomic monotonic : !llvm.ptr -> i64
          scf.yield %x : i64
        }
        scf.yield %n : i64
      } else {
        %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
        %txq = func.call @queue_at(%gt, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %n = scf.if %isbl -> (i64) {
          %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
          %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
          %b = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
          func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
          scf.yield %b : i64
        } else {
          %f = layout.load %txq, @net_txq::@frames atomic monotonic : !llvm.ptr -> i64
          scf.yield %f : i64
        }
        scf.yield %n : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %rb : i64
    }
    return %r : i64
  }

  //===-- transmit shaping ------------------------------------------------===//

  // txs_set_class on every TX queue's scheduler (under its lock); the
  // first error stops.  O(pairs).
  func.func @net_tx_class(%cls: i64, %w: i64, %rate: i64, %burst: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %np = func.call @net_pairs() : () -> i64
    %none = arith.cmpi eq, %np, %c0 : i64
    %r0 = arith.select %none, %enodev, %c0 : i64
    %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
    %r = scf.for %k = %c0 to %np step %c1 iter_args(%acc = %r0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %acc, %c0 : i64
      %n = scf.if %ok -> (i64) {
        %txq = func.call @queue_at(%gt, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
        %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
        %e = llvm.call @txs_set_class(%ts, %cls, %w, %rate, %burst) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
        scf.yield %e : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %n : i64
    }
    return %r : i64
  }

  // txs_set_limit on every TX queue's scheduler.  O(pairs).
  func.func @net_tx_limit(%bytes: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %np = func.call @net_pairs() : () -> i64
    %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
    scf.for %k = %c0 to %np step %c1 : i64 {
      %txq = func.call @queue_at(%gt, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
      %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
      llvm.call @txs_set_limit(%ts, %bytes) : (!llvm.ptr, i64) -> ()
      func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
    }
    %none = arith.cmpi eq, %np, %c0 : i64
    %r = arith.select %none, %enodev, %c0 : i64
    return %r : i64
  }

  // CoDel state of one class of pair k's TX scheduler.  O(1).
  func.func @net_tx_codel(%k: i64, %cls: i64, %count: !llvm.ptr) -> i64 {
    %enodev = arith.constant -19 : i64
    %np = func.call @net_pairs() : () -> i64
    %in = arith.cmpi ult, %k, %np : i64
    %r = scf.if %in -> (i64) {
      %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
      %txq = func.call @queue_at(%gt, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
      %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
      %e = llvm.call @txs_codel(%ts, %cls, %count) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %e : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func @net_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %never = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gdev = llvm.mlir.addressof @net_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gdev, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      // Link down first: no configuration read reaches the closed device.
      func.call @link_bind(%null) : (!llvm.ptr) -> ()
      llvm.call @virtio_set_config_cb(%dev, %null, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gnp = llvm.mlir.addressof @net_npairs : !llvm.ptr
      llvm.store %c0, %gnp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      %gu = llvm.mlir.addressof @net_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      %gr = llvm.mlir.addressof @net_rxqs : !llvm.ptr
      %gt = llvm.mlir.addressof @net_txqs : !llvm.ptr
      %rec = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
      // Every pair slot (up to MAX_CPUS pairs were set up).
      %nq = layout.constant @MAX_CPUS
      scf.for %k = %c0 to %nq step %c1 : i64 {
        %rxq = func.call @queue_at(%gr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %txq = func.call @queue_at(%gt, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %hr = llvm.icmp "ne" %rxq, %null : !llvm.ptr
        scf.if %hr {
          // Frames received but never polled, and a merge in progress.
          %cq = layout.load %rxq, @net_rxq::@compq : !llvm.ptr -> !llvm.ptr
          scf.while : () -> () {
            %got = llvm.call @compq_pop(%cq, %rec) : (!llvm.ptr, !llvm.ptr) -> i1
            scf.if %got {
              %b = llvm.load %rec : !llvm.ptr -> !llvm.ptr
              func.call @pkt_free(%b) : (!llvm.ptr) -> ()
            }
            scf.condition(%got)
          } do {
            scf.yield
          }
          %mp = layout.load %rxq, @net_rxq::@merge : !llvm.ptr -> !llvm.ptr
          %hm = llvm.icmp "ne" %mp, %null : !llvm.ptr
          scf.if %hm {
            func.call @pkt_free(%mp) : (!llvm.ptr) -> ()
          }
          layout.store %null, %rxq, @net_rxq::@merge : !llvm.ptr, !llvm.ptr
          layout.store %null, %rxq, @net_rxq::@merge_tail : !llvm.ptr, !llvm.ptr
          layout.store %c0, %rxq, @net_rxq::@merge_left : i64, !llvm.ptr
          %posted = layout.addr %rxq, @net_rxq::@posted : !llvm.ptr
          llvm.store %c0, %posted atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        }
        %ht = llvm.icmp "ne" %txq, %null : !llvm.ptr
        scf.if %ht {
          %tm = layout.addr %txq, @net_txq::@timer : !llvm.ptr
          %was = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
          %dtm = layout.addr %txq, @net_txq::@defer : !llvm.ptr
          %dwas = llvm.call @timer_cancel(%dtm) : (!llvm.ptr) -> i1
          // The backlog: every packet is due at the end of time; packets
          // still handed off go into it first.
          %fl = func.call @tx_lock(%txq) : (!llvm.ptr) -> i64
          func.call @tx_drain(%txq, %c0) : (!llvm.ptr, i64) -> ()
          %ts = layout.load %txq, @net_txq::@sched : !llvm.ptr -> !llvm.ptr
          scf.while : () -> () {
            %p = llvm.call @txs_dequeue(%ts, %never) : (!llvm.ptr, i64) -> !llvm.ptr
            %got = llvm.icmp "ne" %p, %null : !llvm.ptr
            scf.if %got {
              func.call @pkt_free(%p) : (!llvm.ptr) -> ()
            }
            scf.condition(%got)
          } do {
            scf.yield
          }
          layout.store %c0, %txq, @net_txq::@inflight : i64, !llvm.ptr
          layout.store %c0, %txq, @net_txq::@armed : i64, !llvm.ptr
          layout.store %c0, %txq, @net_txq::@deferred atomic release : i64, !llvm.ptr
          func.call @tx_unlock(%txq, %fl) : (!llvm.ptr, i64) -> ()
        }
      }
      %gctl = llvm.mlir.addressof @net_ctrlq : !llvm.ptr
      llvm.store %null, %gctl atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %grn = llvm.mlir.addressof @net_rss_n : !llvm.ptr
      llvm.store %c0, %grn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %null, %gdev atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.call @net_detach() : () -> ()
      %m = llvm.mlir.addressof @net_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
