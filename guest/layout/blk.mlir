// virtio-blk driver records (io/blk.mlir) and the per-queue helpers it
// embeds: request accounting (io/blkqueue.mlir), per-class fair sharing
// (io/blkfair.mlir) and sequential-read detection (io/readahead.mlir).
module {
  layout.const @BLKFAIR_CLASSES = 4
  // Zones per range of the probe's concurrent zone scan (io/blk.mlir
  // zones_init): one ZONE_REPORT answers up to 64 zones, so a range is at
  // least one report.  Measured (test_blkz_scan_split, storage-zoned case:
  // k zones reported by one task against two tasks on CPUs 0 and 1 with
  // k/2 each, 4 vCPUs pinned on host CPUs 16-19 under SCHED_RR, host load
  // average 35-45, 5 boots, best of 5; cycles): one report wins at every
  // k from 2 to 64 in every boot (k = 16: 184-996 k against 477-1762 k;
  // k = 64: 217-759 k against 394-1507 k, one boot even), as two reports
  // take two round trips to the device and a task each where one takes
  // one; splitting pays only once a range needs more than one report.
  layout.const @BLK_ZONES_PER_RANGE = 64
  // Data segments a pooled command carries (at most the device's seg_max).
  layout.const @BLK_CMD_SEGS = 32
  // Request counters (blk_stat keys).
  layout.const @BLK_COUNTERS = 16
  // Plug bound: a request held back for merging waits at most this long
  // (ns) before the queue is dispatched.
  layout.const @BLK_PLUG_NS = 50000
  // A plugged queue is dispatched once this many requests are backlogged.
  layout.const @BLK_PLUG_REQS = 32

  // io/readahead.mlir stream state.
  layout.struct @ra expect_size 32 {
    layout.field @last_end : i64        // end of the last read, -1 none
    layout.field @run : i64             // sequential run length
    layout.field @window : i64          // current window (sectors)
    layout.field @max : i64             // maximum window (sectors)
  }

  // Read-ahead streams per device (io/blk.mlir): a read joins the stream
  // ending where it starts, else the one its 16 MiB region hashes to.
  layout.const @RA_STREAMS = 4
  layout.const @RA_STREAM_BITS = 2
  layout.struct @ra_slot expect_size 72 {
    layout.field @lock : i64            // @ra, @gen, @issuing (interrupts off)
    layout.field @ra : @ra              // sequential detection (io/readahead.mlir)
    layout.field @gen : !llvm.ptr       // current @ra_gen (the slot's reference)
    layout.field @spare : !llvm.ptr     // a released generation kept for reuse
    layout.field @issuing : i64         // a prefetch is being prepared
    layout.field @span : i64            // @gen's sectors, first << RA_SPAN_SHIFT
                                        // | count (0: none); stored with @gen
                                        // under the lock, read without it
  }
  // @ra_slot::@span packing: a generation holds at most 1 MiB = 2048
  // sectors (blk_dev ra_cap), below 2^RA_SPAN_SHIFT.
  layout.const @RA_SPAN_SHIFT = 16
  // One read-ahead generation: a prefetch and, once valid, its immutable
  // data, alive while referenced (slot, prefetch, readers copying).
  layout.struct @ra_gen expect_size 288 {
    layout.field @refs : i64
    layout.field @state : i64           // 1 in flight, 2 valid, 0 dead
    layout.field @stale : i64           // overwritten (or a write pending) while in flight
    layout.field @first : i64           // first sector
    layout.field @sectors : i64
    layout.field @dev : !llvm.ptr
    layout.field @slot : !llvm.ptr      // @ra_slot
    layout.field @waiters : !llvm.ptr   // coalesced @blk_req list
    layout.field @buf : !llvm.ptr       // @blk_dev::@ra_cap sectors
    layout.field @span : @sg
    layout.field @req : @blk_req        // the prefetch
  }

  // io/blkqueue.mlir in-flight list node, embedded in the command.
  layout.struct @bq_node expect_size 24 {
    layout.field @prev : !llvm.ptr
    layout.field @next : !llvm.ptr
    layout.field @start : i64           // submission time (ns)
  }

  // io/blkqueue.mlir per-queue accounting.
  layout.struct @bq expect_size 48 {
    layout.field @depth : i64           // in-flight limit
    layout.field @inflight : i64
    layout.field @head : !llvm.ptr      // oldest @bq_node
    layout.field @tail : !llvm.ptr
    layout.field @completed : i64
    layout.field @peak : i64            // peak in flight
  }

  // io/blkfair.mlir backlog node, embedded in the request.
  layout.struct @bf_node expect_size 16 {
    layout.field @next : !llvm.ptr
    layout.field @cost : i64            // sectors
  }

  // io/blkfair.mlir per-class state.
  layout.struct @bf_class expect_size 40 {
    layout.field @head : !llvm.ptr
    layout.field @tail : !llvm.ptr
    layout.field @count : i64
    layout.field @deficit : i64
    layout.field @quantum : i64
  }

  // io/blkfair.mlir deficit round robin over the classes.
  layout.struct @bf expect_size 176 {
    layout.field @pos : i64             // round-robin position
    layout.field @queued : i64          // queued nodes
    layout.field @classes : @bf_class count @BLKFAIR_CLASSES
  }

  // Block request (caller-owned; BLK_REQ).
  layout.struct @blk_req expect_size 200 {
    layout.field @op : i64              // VIRTIO_BLK_T_* (io/blk.mlir header)
    layout.field @sector : i64          // 512-byte units
    layout.field @bufs : !llvm.ptr      // @sg[nbufs] (lib/container/sgspan.mlir)
    layout.field @nbufs : i64
    layout.field @nsectors : i64
    layout.field @cb : !llvm.ptr        // cb(req)
    layout.field @ctx : !llvm.ptr
    layout.field @status : i64
    layout.field @class : i64           // blkfair class
    layout.field @pending : i64         // driver: build hold + commands outstanding
    layout.field @error : i64           // driver: first error
    layout.field @dev : !llvm.ptr       // driver: device
    layout.field @next : !llvm.ptr      // driver: list link (coalesced waiters)
    layout.field @bf_node : @bf_node    // driver: backlog / zone wait link
    layout.field @queue : !llvm.ptr     // driver: queue it was submitted on
    layout.field @si : i64              // driver: build cursor, next buffer
    layout.field @so : i64              //   byte offset in it
    layout.field @cur : i64             //   next sector
    layout.field @flags : i64           // driver: 1 sync (dispatch at once)
    layout.field @result : i64          // driver: ZONE_APPEND written sector
    layout.field @zone : i64            // driver: serialised zone, -1 none
    layout.field @mnext : !llvm.ptr     // driver: next request of its command
    layout.field @cpu : i64             // driver: CPU a read-ahead waiter came from
    layout.field @ra : !llvm.ptr        // driver: @ra_gen it waits for
  }

  // virtio-blk command header (virtio 1.2 §5.2.6).
  layout.struct @blk_hdr expect_size 16 {
    layout.field @type : i32
    layout.field @ioprio : i32
    layout.field @sector : i64
  }

  // Discard / write-zeroes / secure-erase segment (virtio 1.2 §5.2.6).
  layout.struct @blk_dseg expect_size 16 {
    layout.field @sector : i64
    layout.field @sectors : i32
    layout.field @flags : i32
  }

  // Pooled device command (one per queue-depth slot); the scatter list
  // (@sg[BLK_CMD_SEGS + 2] at most) follows at layout.size @blk_cmd.  The
  // device writes ZONE_APPEND's sector and the status byte as one 9-byte
  // element, so @zsector immediately precedes @status.
  layout.struct @blk_cmd expect_size 144 {
    layout.field @hdr : @blk_hdr
    layout.field @zsector : i64         // ZONE_APPEND: sector the device wrote
    layout.field @status : i64          // status byte, or the submission error
    layout.field @req : !llvm.ptr       // first request (@blk_req::@mnext chain)
    layout.field @queue : !llvm.ptr
    layout.field @bq_node : @bq_node
    layout.field @link : !llvm.ptr      // free list / failed list
    layout.field @class : i64
    layout.field @nseg : i64            // data segments
    layout.field @dseg : @blk_dseg
    layout.field @written : i64         // device-written data bytes
    layout.field @n_out : i64
    layout.field @n_in : i64
    layout.field @zone : i64            // zone it serialises, -1 none
  }

  // Request queue.
  layout.struct @blk_queue expect_size 384 {
    layout.field @lock : i32
    layout.field @pad0 : i32
    layout.field @vq : !llvm.ptr
    layout.field @dev : !llvm.ptr
    layout.field @index : i64
    layout.field @ra_inflight : i64     // read-ahead commands in flight
    layout.field @bq : @bq
    layout.field @bf : @bf              // backlog of requests
    layout.field @pool : !llvm.ptr      // command slots (npool x cmdsz bytes)
    layout.field @free : !llvm.ptr      // free command list
    layout.field @nfree : i64
    layout.field @npool : i64
    layout.field @cmdsz : i64
    layout.field @stalled : !llvm.ptr   // built command the ring refused
    layout.field @plugged : i64         // dispatch held for merging
    layout.field @armed : i64           // plug timer pending
    layout.field @timer : @timer        // plug bound (sched/timer.mlir)
    layout.field @pad1 : i64
  }

  // Per-zone serialisation state of a host-managed device.
  layout.struct @blk_zstate expect_size 32 {
    layout.field @holder : !llvm.ptr    // request whose command owns the zone
    layout.field @whead : !llvm.ptr     // waiting requests (@bf_node links)
    layout.field @wtail : !llvm.ptr
    layout.field @type : i64            // VIRTIO_BLK_ZT_*
  }

  // One zone as blk_zone_report returns it.
  layout.struct @blk_zone expect_size 40 {
    layout.field @start : i64           // first sector
    layout.field @cap : i64             // writable sectors
    layout.field @wp : i64              // write pointer
    layout.field @type : i64            // 1 conventional, 2 sequential write
                                        // required, 3 sequential write preferred
    layout.field @state : i64           // VIRTIO_BLK_ZS_* (virtio 1.3 §5.2.6.3)
  }

  // Device zone report header and descriptor (virtio 1.3 §5.2.6.3).
  layout.struct @blk_zone_rhdr expect_size 64 {
    layout.field @nr_zones : i64
    layout.field @pad : i8 count 56
  }
  layout.struct @blk_zone_desc expect_size 64 {
    layout.field @cap : i64
    layout.field @start : i64
    layout.field @wp : i64
    layout.field @type : i8
    layout.field @state : i8
    layout.field @pad : i8 count 38
  }

  // GET_LIFETIME answer (virtio 1.2 §5.2.6), padded to 8 bytes.
  layout.struct @blk_lifetime expect_size 8 {
    layout.field @pre_eol : i16
    layout.field @typ_a : i16
    layout.field @typ_b : i16
    layout.field @pad : i16
  }

  // virtio-blk device.
  layout.struct @blk_dev expect_size 784 {
    layout.field @vdev : !llvm.ptr
    layout.field @vqs : !llvm.ptr       // request queue set (io/vqset.mlir)
    layout.field @queues : !llvm.ptr    // @blk_queue ptr[vqset_count(vqs)]
    layout.field @capacity : i64
    layout.field @block_size : i64
    layout.field @seg_max : i64
    layout.field @size_max : i64
    layout.field @features : i64
    layout.field @max_discard : i64     // sectors
    layout.field @max_wzeroes : i64     // sectors
    layout.field @serial : i8 count 24
    layout.field @timeout : i64         // ns
    layout.field @ra_cap : i64          // read-ahead buffer (sectors)
    layout.field @recovering : i64
    layout.field @ra_slots : @ra_slot count @RA_STREAMS  // read-ahead streams
    layout.field @counters : i64 count @BLK_COUNTERS
    layout.field @inflight : i64        // commands in flight
    layout.field @watchdog : i64 count 4  // wait object (sched/wait.mlir)
    layout.field @wd_started : i64
    layout.field @wd_task : !llvm.ptr   // the watchdog task (joined by blk_release)
    layout.field @wd_stop : i64         // 1: the watchdog task returns
    layout.field @writes_pending : i64  // write-type requests submitted, not completed
    layout.field @segcap : i64          // data segments per command
    layout.field @cyls : i64            // GEOMETRY
    layout.field @heads : i64
    layout.field @secs : i64
    layout.field @pbs : i64             // TOPOLOGY: physical block (bytes)
    layout.field @align_off : i64       //   alignment offset (bytes)
    layout.field @min_io : i64          //   bytes
    layout.field @opt_io : i64          //   bytes
    layout.field @writeback : i64       // 1 writeback, 0 writethrough
    layout.field @se_max : i64          // SECURE_ERASE: sectors per segment
    layout.field @se_seg : i64          //   segments per command
    layout.field @se_align : i64        //   split alignment (sectors)
    layout.field @zmodel : i64          // ZONED: 0 none, 1 HM, 2 HA
    layout.field @zsectors : i64        //   zone size (sectors)
    layout.field @nzones : i64
    layout.field @zmax_open : i64
    layout.field @zmax_active : i64
    layout.field @zmax_append : i64     //   sectors
    layout.field @zgran : i64           //   write granularity (bytes)
    layout.field @zones : !llvm.ptr     //   @blk_zstate[nzones] (HM only)
    layout.field @zlock : i32           //   guards @zones
    layout.field @pad2 : i32
  }
}
