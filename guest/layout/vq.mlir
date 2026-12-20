// Virtqueue object, shared by the PCI transport (io/virtio.mlir: locking,
// in-flight table, completion, reset) and the ring layouts (io/vring.mlir).
module {
  // Flag bits of @vq::@flags (bit 0 EVENT_IDX and bit 1 INDIRECT_DESC are
  // io/vring.mlir's).
  layout.const @VQ_FROZEN = 4         // submissions refused (reset in progress)
  layout.const @VQ_CLOSED = 8         // ring freed (device closed)

  // Entries of each head's preallocated indirect table (io/vring.mlir):
  // chains of 5..VRING_IND_MAX buffers use one.
  layout.const @VRING_IND_MAX = 16

  // Used elements vq_reap takes under one hold of the queue lock.
  layout.const @VQ_REAP_BATCH = 32

  // Completion polling (io/virtio.mlir poll_main, spec §8.3): after an
  // interrupt's first reap the entry's poll task keeps reaping in windows
  // of the entry's adaptive budget (starting at VQ_POLL_START_NS; on a CPU
  // without other runnable work doubled after a window that found work and
  // halved after an empty one, divided by the competing load otherwise;
  // within [VQ_POLL_MIN_NS, VQ_POLL_MAX_NS]); it stops after VQ_POLL_EMPTY
  // consecutive empty windows, and once VQ_POLL_MAX_NS have passed in any
  // case.
  layout.const @VQ_POLL_START_NS = 20000
  layout.const @VQ_POLL_MIN_NS = 1000
  layout.const @VQ_POLL_MAX_NS = 200000
  layout.const @VQ_POLL_EMPTY = 2

  // One MSI-X table entry of a virtio function (io/virtio.mlir): its
  // vector, the queues it serves (a list through @vq::@vec_next) and,
  // for entry 0, the configuration-change interrupt.
  layout.struct @vq_vec expect_size 232 {
    layout.field @vdev : !llvm.ptr
    layout.field @entry : i64           // MSI-X table entry
    layout.field @cpu : i64             // CPU the vector is on
    layout.field @vector : i64          // 0 none
    layout.field @queues : !llvm.ptr    // first queue served, null none
    layout.field @config : i64          // 1: the configuration-change entry
    layout.field @irqs : i64            // interrupts taken
    layout.field @irq_cpu : i64         // CPU of the last one
    layout.field @retire : i64 count 6  // wheel timer node (sched/wheel.mlir)
    layout.field @retire_cpu : i64      // CPU of the vector being retired
    layout.field @retire_vec : i64      // vector awaiting release, 0 none
    layout.field @owner_pending : i64   // 1: the vector moves to the first CPU submitting after DRIVER_OK
    layout.field @budget : i64          // poll window ns (VQ_POLL_*)
    layout.field @poll_started : i64    // 1: the poll task was spawned (or its spawn failed)
    layout.field @poll_task : !llvm.ptr // the entry's poll task, null until started
    layout.field @poll_wait : i64 count 4  // wait object the poll task sleeps on
    layout.field @poll_state : i64      // 1: a poll round is requested or running
    layout.field @poll_stop : i64       // 1: the device was torn down, the task exits
    layout.field @poll_rounds : i64     // poll rounds run
    layout.field @poll_windows : i64    // poll windows run
    layout.field @poll_busy : i64       // windows that saw other runnable work on their CPU
  }

  // Element of the reset drain array: a request collected from the
  // in-flight table whose completion is still to be delivered.
  layout.struct @vq_drained expect_size 32 {
    layout.field @kind : i64            // 1 asynchronous, 2 vq_call waiter, 3 cancelled (vq_cancel)
    layout.field @token : i64
    layout.field @rel : !llvm.ptr       // kind 3: release(rel_ctx, token, len)
    layout.field @rel_ctx : !llvm.ptr
  }

  // A used element taken off the ring, dispatched after the lock is
  // dropped (io/virtio.mlir reap_batch).
  layout.struct @vq_used expect_size 40 {
    layout.field @kind : i64            // 0 not in flight (bad id)
    layout.field @token : i64
    layout.field @len : i64
    layout.field @rel : !llvm.ptr       // kind 3: the release function and its context
    layout.field @rel_ctx : !llvm.ptr
  }

  // Release of a cancelled in-flight request (vq_cancel), one per head
  // (@vq::@rel).
  layout.struct @vq_rel expect_size 16 {
    layout.field @fn : !llvm.ptr
    layout.field @ctx : !llvm.ptr
  }

  layout.struct @vq expect_size 360 {
    layout.field @lock : i32
    layout.field @pad0 : i32
    layout.field @vdev : !llvm.ptr      // null for a detached queue
    layout.field @index : i64
    layout.field @size : i64            // N
    layout.field @mode : i64            // 0 split, 1 packed
    layout.field @desc : !llvm.ptr      // descriptor table / ring
    layout.field @driver_area : !llvm.ptr
    layout.field @device_area : !llvm.ptr
    layout.field @notify : !llvm.ptr
    layout.field @flags : i64           // VQ_* bits
    layout.field @free : i64            // free descriptors
    layout.field @free_head : i64
    layout.field @avail_next : i64      // split avail idx shadow / packed next avail slot
    layout.field @used_next : i64       // split last used idx / packed next used slot
    layout.field @wrap : i64            // packed wrap counters
    layout.field @kick_mark : i64
    layout.field @ndesc : !llvm.ptr     // i64[N]
    layout.field @ind_tables : !llvm.ptr  // N x VRING_IND_MAX descriptors, null without INDIRECT_DESC
    layout.field @extra : !llvm.ptr     // 16 B x N
    layout.field @pend_slot : i64
    layout.field @pend_flags : i64
    layout.field @token : !llvm.ptr     // i64[N]
    layout.field @kind : !llvm.ptr      // i64[N]
    layout.field @cb : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @reaping : i64         // single-reaper flag
    layout.field @doorbells : i64
    layout.field @completions : i64
    layout.field @bad_ids : i64
    layout.field @ring : !llvm.ptr      // ring memory
    layout.field @ring_bytes : i64
    layout.field @indirect_chains : i64
    layout.field @dma_dev : !llvm.ptr   // PCI record or null
    layout.field @ring_daddr : i64
    layout.field @unmap_failures : i64
    layout.field @drain : !llvm.ptr     // @vq_drained[N]
    layout.field @drained : i64         // entries in @drain
    layout.field @heads : i64           // requests in flight (chain heads posted, not reaped or collected)
    layout.field @ind_daddr : i64       // device address of @ind_tables
    layout.field @vec : !llvm.ptr       // @vq_vec routing its interrupt, null none
    layout.field @vec_next : !llvm.ptr  // next queue on the same entry
    layout.field @polled : i64          // 1: the entry's poll task polls q (interrupts stay suppressed)
    layout.field @rel : !llvm.ptr       // @vq_rel[N]: release of a cancelled head
    layout.field @resets : i64          // queue resets (vq_reset) done
    layout.field @cancelled : i64       // cancelled requests whose release is still due
  }

  // Waiter of one request (vq_call's stack record, whose address is the
  // request token, or a driver's own completion slot).  The completer
  // stores @result, signals @wait, then stores @done: its last touch.
  layout.struct @vq_waiter expect_size 96 {
    layout.field @wait : i64 count 4    // wait object (sched/wait.mlir)
    layout.field @result : i64          // used len / errno, I64_MIN pending
    layout.field @timer : i64 count 6   // vq_wait's timeout (sched/timer.mlir)
    layout.field @done : i64            // completer finished with the record
  }

  // Split ring descriptor (§2.7.5); also the split indirect table format.
  layout.struct @vring_desc expect_size 16 {
    layout.field @addr : i64
    layout.field @len : i32
    layout.field @flags : i16
    layout.field @next : i16
  }

  // Packed ring descriptor (§2.8.13); also the packed indirect table format.
  layout.struct @vring_pdesc expect_size 16 {
    layout.field @addr : i64
    layout.field @len : i32
    layout.field @id : i16
    layout.field @flags : i16
  }

  // Driver-side mapping of descriptor / extra entry i (@vq::@extra).
  // flags: 1 device-writable, 2 mapped here, 4 indirect table, 8 table
  // entries mapped here.
  layout.struct @vring_ext expect_size 16 {
    layout.field @addr : i64
    layout.field @len : i32
    layout.field @flags : i16
    layout.field @next : i16
  }

  // Split available ring header; u16 ring[N] and u16 used_event follow.
  layout.struct @vring_avail expect_size 4 {
    layout.field @flags : i16
    layout.field @idx : i16
  }

  // Split used ring header; @vring_used_elem ring[N] and u16 avail_event
  // follow.
  layout.struct @vring_used expect_size 4 {
    layout.field @flags : i16
    layout.field @idx : i16
  }

  layout.struct @vring_used_elem expect_size 8 {
    layout.field @id : i32
    layout.field @len : i32
  }

  // Packed ring event suppression structure (§2.8.14).
  layout.struct @vring_event expect_size 4 {
    layout.field @off_wrap : i16
    layout.field @flags : i16
  }
}
