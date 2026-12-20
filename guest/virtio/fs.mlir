// virtio-fs driver and FUSE client (virtio 1.2 §5.11, FUSE protocol 7.38 as
// in linux/fuse.h; spec §15.5: an optional host-export adapter).
//
// Queues (§5.11.2): 0 hiprio (FORGET); with VIRTIO_FS_F_NOTIFICATION
// (feature bit 0, negotiated when offered) 1 is the notification queue and
// the request queues follow from 2, otherwise from 1.  Queue model
// (io/vqset.mlir): n = min(num_request_queues, CPUs) request queues are
// created before DRIVER_OK; a request goes to the submitting CPU's queue
// (cpu mod n, Linux blk-mq's map; Linux virtio_fs.c virtio_fs_map_queues
// also binds each CPU to one request queue), whose MSI-X vector follows the
// first CPU submitting on it.  Picking the queue is O(1).  FUSE requests
// carry their own unique id, so replies on different queues need no
// ordering.  The configuration space is @virtio_fs_config (§5.11.4).  FUSE
// structures and the driver's own records are in layout/fs.mlir.
//
// A request is one chain (§5.11.6): device-readable @fuse_in_header and the
// operation's in-arguments, then device-writable @fuse_out_header and the
// out-arguments.  FORGET has no reply.  Requests are
// synchronous vq_call chains with per-call headers; a negative error in
// the reply is returned as is (it is -errno).
//
// Operations (FUSE opcodes): INIT 26 (at probe: major 7, minor 38), LOOKUP
// 1, FORGET 2, GETATTR 3, OPEN 14, READ 15, WRITE 16, RELEASE 18, OPENDIR
// 27, READDIR 28, RELEASEDIR 29, SETUPMAPPING 48, REMOVEMAPPING 49.  READ
// and WRITE are split at the negotiated max_write, and the chunks of one
// transfer are in flight together on the request queues (read_op,
// write_op).
//
// Freshness (spec §15.5): host data can change at any time.
//  * Attributes of a node returned by LOOKUP or GETATTR are cached until the
//    reply's attr_valid timeout (16 entries, round-robin replacement) and
//    dropped when this client writes the node; hits read the cache
//    without its lock (a seqlock read section).
//  * Dentries: the node table (32 entries) records, per node, the server
//    lookups this driver holds (nlookup), its callers' references (users)
//    and the name that found it, valid until the LOOKUP reply's entry_valid
//    timeout.  fs_lookup of a valid (parent, name) (names under 48 bytes)
//    takes a reference without a request; fs_forget drops callers'
//    references, and a node without users stays cached while its dentry is
//    valid.  FORGET (with every lookup held) goes out when a node without
//    users and without a valid dentry is forgotten or its entry is reused
//    (a free entry first, else one without users); a node the full table
//    cannot hold is passed through (its reference is one server lookup).
//    Lookup and forget are O(32); a lookup searches the table outside its
//    lock (a seqlock read section; entries change identity or dentry only
//    in write sections) and holds the lock only to take its reference.
//  * Notifications (§5.11.6.4, with the feature): FUSE notify messages
//    arrive in FS_NOTIFY_BUFS (8) driver-posted buffers of max(notify_buf_
//    size, 320) bytes, reposted as they complete; the queue's completion
//    callback (interrupt context; both caches take their locks with
//    interrupts saved) applies them: FUSE_NOTIFY_INVAL_INODE drops the
//    inode's attributes, FUSE_NOTIFY_INVAL_ENTRY invalidates the dentry
//    (parent, name), FUSE_NOTIFY_DELETE both (the child's attributes).
//    O(32) each.
//
// DAX (§5.11.5, Linux fs/fuse/dax.c): the device's shared memory region 0
// (VIRTIO_FS_SHMCAP_ID_CACHE) is mapped write-back (virtio_shm_map) and
// cut into 2 MiB slots (at most 64 tracked); INIT then asks for
// FUSE_MAP_ALIGNMENT, and DAX is used when the reply grants it with an
// alignment of at most 2 MiB.  fs_read and fs_write then go through the
// window for the whole pages below the node's size (fs_getattr, cached):
// nothing past end of file is mapped or touched (virtiofsd's host faults
// on such pages, QEMU's vhost-user SHMEM_MAP refuses them), so the page
// straddling end of file goes through READ, and a write's part from there
// on through WRITE (Linux: file-extending DAX writes use WRITE too).  The
// 2 MiB chunks of one transfer run as one blocking work.parallel_for
// iteration each (as read_op; a single chunk inline), the result cut at
// the first failed or short chunk.  Measured (test_fs_dax, both chunks
// mapped, best of 3 per boot, 3 boots, 4 vCPUs pinned under SCHED_RR):
// 4 MiB in one read 815 / 785 / 841 us against two 2 MiB reads one after
// another 938 / 884 / 954 us, 1.14x.  Each chunk is found in the slot table
// or mapped with FUSE_SETUPMAPPING (fh, file offset, the chunk's whole
// pages below end of file, READ, plus WRITE for a store) into a free
// slot, else the least recently used unpinned slot, whose old mapping
// FUSE_REMOVEMAPPING drops first; a mapping that is read-only for a store
// or shorter than needed (the file grew) is set up again.  Data moves by
// loads and stores (memcpy) while the slot is pinned; a chunk with no
// slot to take (all pinned) or a refused mapping goes through READ/WRITE.
// Hits take no lock: a 128-entry hint table maps (node, chunk) to a slot,
// the slot is pinned by a CAS on its state word (pins << 1 | ready) while
// it is ready and then confirmed, since a pinned ready slot cannot change
// identity (a claim needs state 0 or 1 by CAS, under the window lock,
// which only claims, set-up results and forgets take); the LRU stamp is
// the slot's own (TSC), not a shared clock (Linux fs/fuse/dax.c looks
// mappings up in a per-inode interval tree under a per-inode lock).
// Forgetting a node with FORGET removes its unpinned mappings first.  The
// host truncating a mapped file under a load is outside this protocol (the
// host faults).  A hit is O(1); a claim O(slots); data copies O(bytes).
// Without the window (QEMU's vhost-user-fs-pci / virtiofsd) READ and
// WRITE carry all data.
//
//   fs_probe(pci) -> 0|err          bind the first virtio-fs device
//                                   (device_init); -EBUSY for a second one
//   fs_remove(pci) -> 0|-ENODEV     release the bound device pci
//                                   (device_remove, io/device.mlir; below)
//   fs_present() -> i1, fs_tag() -> NUL-terminated tag, fs_max_write()
//   fs_notifications() -> i1        VIRTIO_FS_F_NOTIFICATION negotiated
//   fs_dax_slots() -> 2 MiB DAX slots (0: no DAX)
//   fs_lookup(parent, name) -> nodeid|err   (root nodeid 1)
//   fs_forget(nodeid, nlookup)      drop nlookup references of nodeid
//   fs_getattr(nodeid, out) -> 0|err        out = @fs_attr_result
//   fs_open(nodeid, flags) -> fh|err, fs_release(nodeid, fh) -> 0|err
//   fs_opendir(nodeid) -> fh|err, fs_releasedir(nodeid, fh) -> 0|err
//   fs_read(nodeid, fh, off, buf, len) -> bytes|err   stops at end of file
//   fs_write(nodeid, fh, off, buf, len) -> bytes|err
//   fs_readdir(nodeid, fh, off, buf, len) -> bytes of fuse_dirent records
//   fs_dirent(buf, len, pos, out) -> next pos | -1   out = @fs_dirent_out
//   fs_stat(k): 0 requests, 1 attribute cache hits, 2 notifications
//       applied, 3 DAX mappings set up, 4 DAX mappings removed, 5 dentry
//       cache hits, 6 bytes moved through the DAX window
//   fs_queues() -> request queue set (io/vqset.mlir) | null without a
//                                   device
// Removal (fs_remove): the queues are unpublished and DAX switched off
// (later operations answer -ENODEV and fs_present is false), then the
// callers inside the API (requests, lookups and forgets on the node table,
// attribute reads, and reads and writes that may be copying through the
// DAX window: counted, io/drvusers.mlir) are drained.  With none left
// every mapped DAX slot gets a REMOVEMAPPING on the unpublished queue set,
// so the host drops the window mappings this session set up (a device
// the hot-plug worker closed already fails them at once), and the device
// is closed (posted notification buffers complete with an error and are
// freed).  Then the DAX slot table (and the window's base), the node
// table and the attribute cache are cleared, so node ids, file handles and
// mappings of the removed session name nothing on the next one, the
// request queue set is freed and the driver is unbound: a device added
// later probes, maps its own window and sends INIT like the first.  The
// window's identity mapping stays (a later device maps its own).  A probe that
// fails after publishing its queues closes the device and undoes the rest
// the same way.  O(slots) requests plus the drain and O(table sizes).
//
// Operator interface: the shell's `fs` command (apps/cmd_dev.mlir).
module {
  llvm.mlir.global internal @fs_hq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // Notification queue (null without VIRTIO_FS_F_NOTIFICATION) and the
  // size of its buffers.
  llvm.mlir.global internal @fs_nq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @fs_nbuf(0 : i64) {alignment = 8 : i64} : i64
  // Request queue set (io/vqset.mlir), published after DRIVER_OK.
  llvm.mlir.global internal @fs_reqs() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @fs_unique(0 : i64) {alignment = 8 : i64} : i64
  // The bound device and the callers inside the API (io/drvusers.mlir).
  llvm.mlir.global internal @fs_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @fs_users(0 : i64) {alignment = 8 : i64} : i64
  // DAX slots of the session fs_remove is tearing down (quiesce to
  // forget_session).
  llvm.mlir.global internal @fs_dax_gone(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @fs_gone("fs: removed\0A\00")
  llvm.mlir.global internal @fs_maxw(0 : i64) {alignment = 8 : i64} : i64
  // Tag (@virtio_fs_config::@tag) plus a NUL.
  llvm.mlir.global internal @fs_tagbuf(dense<0> : tensor<40xi8>) {alignment = 8 : i64} : !llvm.array<40 x i8>
  llvm.mlir.global internal @fs_stats(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  // Attribute cache (@fs_attr_cache, 536 bytes).
  llvm.mlir.global internal @fs_cache(dense<0> : tensor<67xi64>) {alignment = 8 : i64} : !llvm.array<67 x i64>
  // Node table (@fs_node_table, 3088 bytes).
  llvm.mlir.global internal @fs_nodes(dense<0> : tensor<386xi64>) {alignment = 8 : i64} : !llvm.array<386 x i64>
  // DAX window (@fs_dax_state, 3744 bytes).
  llvm.mlir.global internal @fs_dax(dense<0> : tensor<468xi64>) {alignment = 8 : i64} : !llvm.array<468 x i64>
  llvm.mlir.global internal constant @fs_ready("fs: mounted \00")
  llvm.mlir.global internal constant @fs_bad("fs: setup failed \00")
  llvm.mlir.global internal constant @fs_daxmsg("fs: DAX window slots \00")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read8(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_shm_map(!llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @vqset_new(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vqset_pick(!llvm.ptr) -> !llvm.ptr
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @seq_write_begin(!llvm.ptr)
  llvm.func @seq_write_end(!llvm.ptr)
  llvm.func @seq_read_begin(!llvm.ptr) -> i32
  llvm.func @seq_read_retry(!llvm.ptr, i32) -> i1
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func private @stat_add(%k: i64, %n: i64) {
    %g = llvm.mlir.addressof @fs_stats : !llvm.ptr
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<7 x i64>
    %o = llvm.atomicrmw add %p, %n acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }
  func.func private @stat_inc(%k: i64) {
    %c1 = arith.constant 1 : i64
    func.call @stat_add(%k, %c1) : (i64, i64) -> ()
    return
  }
  func.func @fs_stat(%k: i64) -> i64 {
    %g = llvm.mlir.addressof @fs_stats : !llvm.ptr
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<7 x i64>
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @fs_queues() -> !llvm.ptr {
    %g = llvm.mlir.addressof @fs_reqs : !llvm.ptr
    %s = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }
  func.func private @hiprio_queue() -> !llvm.ptr {
    %g = llvm.mlir.addressof @fs_hq : !llvm.ptr
    %q = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %q : !llvm.ptr
  }
  func.func @fs_notifications() -> i1 {
    %g = llvm.mlir.addressof @fs_nq : !llvm.ptr
    %q = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %on = llvm.icmp "ne" %q, %z : !llvm.ptr
    return %on : i1
  }

  // One FUSE request on the published queue set (call_on).
  func.func private @call(%op: i64, %node: i64, %a1: !llvm.ptr, %n1: i64, %a2: !llvm.ptr, %n2: i64, %o: !llvm.ptr, %no: i64) -> i64 {
    %u = llvm.mlir.addressof @fs_users : !llvm.ptr
    llvm.call @drv_enter(%u) : (!llvm.ptr) -> ()
    %set = func.call @fs_queues() : () -> !llvm.ptr
    %r = func.call @call_on(%set, %op, %node, %a1, %n1, %a2, %n2, %o, %no) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @drv_exit(%u) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // One FUSE request on queue set `set` (null: -ENODEV): in-arguments a1
  // (n1 bytes) and a2 (n2), out-argument buffer o (no bytes).  Returns the
  // reply payload length or -errno.  A reply is -EIO when the device wrote
  // less than its header, the header's unique does not match, or its len
  // is below the header, above what the device wrote (used length) or
  // above the header plus the out-argument buffer: a payload length a
  // caller gets back never exceeds the bytes the device put in o.  The
  // headers live on this stack (the call is synchronous and a timeout
  // recovers the queue before vq_call returns; io/vring.mlir translates
  // stack pages), so a request allocates nothing.
  func.func private @call_on(%set: !llvm.ptr, %op: i64, %node: i64, %a1: !llvm.ptr, %n1: i64, %a2: !llvm.ptr, %n2: i64, %o: !llvm.ptr, %no: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = layout.size @fuse_out_header
    %c40 = layout.size @fuse_in_header
    %eio = arith.constant -5 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %noq = llvm.icmp "eq" %set, %z : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @stat_inc(%c0) : (i64) -> ()
      %z8 = arith.constant 0 : i8
      %hin = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %hout = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      "llvm.intr.memset"(%hin, %z8, %c40) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      "llvm.intr.memset"(%hout, %z8, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %g = llvm.mlir.addressof @fs_unique : !llvm.ptr
      %u0 = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %uniq = arith.addi %u0, %c1 : i64
      %t0 = arith.addi %c40, %n1 : i64
      %total = arith.addi %t0, %n2 : i64
      %total32 = arith.trunci %total : i64 to i32
      %op32 = arith.trunci %op : i64 to i32
      layout.store %total32, %hin, @fuse_in_header::@len : i32, !llvm.ptr
      layout.store %op32, %hin, @fuse_in_header::@opcode : i32, !llvm.ptr
      layout.store %uniq, %hin, @fuse_in_header::@unique : i64, !llvm.ptr
      layout.store %node, %hin, @fuse_in_header::@nodeid : i64, !llvm.ptr
      // The chain as a span: the in header, the present in-arguments, the
      // out header and the present out-argument.  At most five push sites,
      // each run at most once, so ring0-lower-span proves the five
      // elements suffice (no capacity check).
      %h1 = arith.cmpi ne, %n1, %c0 : i64
      %h2 = arith.cmpi ne, %n2, %c0 : i64
      %ho = arith.cmpi ne, %no, %c0 : i64
      %s0 = io.sg_new : !io.sg<5>
      %s1 = io.sg_push %s0, %hin, %c40 : !io.sg<5>
      %s2 = scf.if %h1 -> (!io.sg<5>) {
        %t = io.sg_push %s1, %a1, %n1 : !io.sg<5>
        scf.yield %t : !io.sg<5>
      } else {
        scf.yield %s1 : !io.sg<5>
      }
      %s3 = scf.if %h2 -> (!io.sg<5>) {
        %t = io.sg_push %s2, %a2, %n2 : !io.sg<5>
        scf.yield %t : !io.sg<5>
      } else {
        scf.yield %s2 : !io.sg<5>
      }
      %nout = io.sg_len %s3 : !io.sg<5>
      %s4 = io.sg_push %s3, %hout, %c16 : !io.sg<5>
      %s5 = scf.if %ho -> (!io.sg<5>) {
        %t = io.sg_push %s4, %o, %no : !io.sg<5>
        scf.yield %t : !io.sg<5>
      } else {
        scf.yield %s4 : !io.sg<5>
      }
      %nall = io.sg_len %s5 : !io.sg<5>
      %nin = arith.subi %nall, %nout : i64
      %sg = io.sg_data %s5 : !io.sg<5>
      %tmo = arith.constant 5000000000 : i64
      %q = func.call @vqset_pick(%set) : (!llvm.ptr) -> !llvm.ptr
      %used = llvm.call @vq_call(%q, %sg, %nout, %nin, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %failed = arith.cmpi slt, %used, %c0 : i64
      %len32 = layout.load %hout, @fuse_out_header::@len : !llvm.ptr -> i32
      %err32 = layout.load %hout, @fuse_out_header::@error : !llvm.ptr -> i32
      %ru = layout.load %hout, @fuse_out_header::@unique : !llvm.ptr -> i64
      %len = arith.extui %len32 : i32 to i64
      %err = arith.extsi %err32 : i32 to i64
      %short = arith.cmpi ult, %used, %c16 : i64
      %badu = arith.cmpi ne, %ru, %uniq : i64
      %small = arith.cmpi ult, %len, %c16 : i64
      %over = arith.cmpi ugt, %len, %used : i64
      %room = arith.addi %c16, %no : i64
      %big = arith.cmpi ugt, %len, %room : i64
      %b0 = arith.ori %short, %badu : i1
      %b1 = arith.ori %b0, %small : i1
      %b2 = arith.ori %over, %big : i1
      %bad = arith.ori %b1, %b2 : i1
      %iserr = arith.cmpi slt, %err, %c0 : i64
      %payload = arith.subi %len, %c16 : i64
      %v1 = arith.select %iserr, %err, %payload : i64
      %v2 = arith.select %bad, %eio, %v1 : i64
      %v3 = arith.select %failed, %used, %v2 : i64
      scf.yield %v3 : i64
    }
    return %r : i64
  }

  //===-- attribute cache -----------------------------------------------===//

  func.func private @cache_slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @fs_cache : !llvm.ptr
    %p = layout.addr %g, @fs_attr_cache::@slots[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  // Writers (cache_put, cache_drop) take the lock, interrupts saved
  // (notifications drop entries from the queue's completion callback), and
  // open a seqlock write section; fs_getattr reads without the lock in a
  // seqlock read section that retries when a write overlapped it (Lameter,
  // "Effective Synchronization on Linux/NUMA Systems", 2005), so hits on
  // every CPU share the cache's lines read-only.
  func.func private @cache_lock() -> i64 {
    %g = llvm.mlir.addressof @fs_cache : !llvm.ptr
    %l = layout.addr %g, @fs_attr_cache::@lock : !llvm.ptr
    %f = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    %sq = layout.addr %g, @fs_attr_cache::@seq : !llvm.ptr
    llvm.call @seq_write_begin(%sq) : (!llvm.ptr) -> ()
    return %f : i64
  }
  func.func private @cache_unlock(%f: i64) {
    %g = llvm.mlir.addressof @fs_cache : !llvm.ptr
    %sq = layout.addr %g, @fs_attr_cache::@seq : !llvm.ptr
    llvm.call @seq_write_end(%sq) : (!llvm.ptr) -> ()
    %l = layout.addr %g, @fs_attr_cache::@lock : !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %f) : (!llvm.ptr, i64) -> ()
    return
  }
  // Slot holding nodeid, or -1.
  func.func private @cache_find(%node: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = layout.constant @FS_CACHE_SLOTS
    %m1 = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %c16 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %s = func.call @cache_slot(%i) : (i64) -> !llvm.ptr
      %n = layout.load %s, @fs_cache_slot::@nodeid atomic monotonic : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %n, %node : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %hit, %none : i1
      %v = arith.select %take, %i, %f : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Records the attributes of fuse_attr `a` valid for `valid_ns`.
  func.func private @cache_put(%node: i64, %a: !llvm.ptr, %valid_s: i64, %valid_ns: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nslots = layout.constant @FS_CACHE_SLOTS
    %c15 = arith.subi %nslots, %c1 : i64
    %size = layout.load %a, @fuse_attr::@size : !llvm.ptr -> i64
    %mode32 = layout.load %a, @fuse_attr::@mode : !llvm.ptr -> i32
    %mode = arith.extui %mode32 : i32 to i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %exp = func.call @expiry(%now, %valid_s, %valid_ns) : (i64, i64, i64) -> i64
    %fl = func.call @cache_lock() : () -> i64
    %f = func.call @cache_find(%node) : (i64) -> i64
    %miss = arith.cmpi slt, %f, %c0 : i64
    %g = llvm.mlir.addressof @fs_cache : !llvm.ptr
    %np = layout.addr %g, @fs_attr_cache::@next : !llvm.ptr
    %next = llvm.load %np : !llvm.ptr -> i64
    %slot = arith.select %miss, %next, %f : i64
    %n1 = arith.addi %next, %c1 : i64
    %n2 = arith.andi %n1, %c15 : i64
    scf.if %miss {
      llvm.store %n2, %np : i64, !llvm.ptr
    }
    %s = func.call @cache_slot(%slot) : (i64) -> !llvm.ptr
    layout.store %node, %s, @fs_cache_slot::@nodeid atomic monotonic : i64, !llvm.ptr
    layout.store %size, %s, @fs_cache_slot::@size atomic monotonic : i64, !llvm.ptr
    layout.store %mode, %s, @fs_cache_slot::@mode atomic monotonic : i64, !llvm.ptr
    layout.store %exp, %s, @fs_cache_slot::@expires atomic monotonic : i64, !llvm.ptr
    func.call @cache_unlock(%fl) : (i64) -> ()
    return
  }
  func.func private @cache_drop(%node: i64) {
    %c0 = arith.constant 0 : i64
    %fl = func.call @cache_lock() : () -> i64
    %f = func.call @cache_find(%node) : (i64) -> i64
    %hit = arith.cmpi sge, %f, %c0 : i64
    scf.if %hit {
      %s = func.call @cache_slot(%f) : (i64) -> !llvm.ptr
      layout.store %c0, %s, @fs_cache_slot::@nodeid atomic monotonic : i64, !llvm.ptr
    }
    func.call @cache_unlock(%fl) : (i64) -> ()
    return
  }

  // now + a FUSE validity (seconds, nanoseconds); the seconds are capped
  // at 10^9 so the sum cannot overflow.
  func.func private @expiry(%now: i64, %s: i64, %ns: i64) -> i64 {
    %e9 = arith.constant 1000000000 : i64
    %cs = arith.minui %s, %e9 : i64
    %t0 = arith.muli %cs, %e9 : i64
    %t1 = arith.addi %t0, %ns : i64
    %r = arith.addi %now, %t1 : i64
    return %r : i64
  }

  //===-- node table (dentry cache) -------------------------------------===//

  func.func private @node_slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @fs_nodes : !llvm.ptr
    %p = layout.addr %g, @fs_node_table::@slots[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @nodes_lock() -> i64 {
    %g = llvm.mlir.addressof @fs_nodes : !llvm.ptr
    %l = layout.addr %g, @fs_node_table::@lock : !llvm.ptr
    %f = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %f : i64
  }
  func.func private @nodes_unlock(%f: i64) {
    %g = llvm.mlir.addressof @fs_nodes : !llvm.ptr
    %l = layout.addr %g, @fs_node_table::@lock : !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %f) : (!llvm.ptr, i64) -> ()
    return
  }
  // The lock plus a seqlock write section, for every change of an entry's
  // identity (nodeid) or dentry (parent, name, expiry): fs_lookup finds
  // its entry outside the lock and only commits the reference under it,
  // when no such write happened in between.
  func.func private @nodes_lock_w() -> i64 {
    %f = func.call @nodes_lock() : () -> i64
    %g = llvm.mlir.addressof @fs_nodes : !llvm.ptr
    %sq = layout.addr %g, @fs_node_table::@seq : !llvm.ptr
    llvm.call @seq_write_begin(%sq) : (!llvm.ptr) -> ()
    return %f : i64
  }
  func.func private @nodes_unlock_w(%f: i64) {
    %g = llvm.mlir.addressof @fs_nodes : !llvm.ptr
    %sq = layout.addr %g, @fs_node_table::@seq : !llvm.ptr
    llvm.call @seq_write_end(%sq) : (!llvm.ptr) -> ()
    func.call @nodes_unlock(%f) : (i64) -> ()
    return
  }
  // Entry s is in use and its dentry names (parent, name[0, len)).
  func.func private @dentry_match(%s: !llvm.ptr, %parent: i64, %name: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %n = layout.load %s, @fs_node::@nodeid atomic monotonic : !llvm.ptr -> i64
    %p = layout.load %s, @fs_node::@parent atomic monotonic : !llvm.ptr -> i64
    %l = layout.load %s, @fs_node::@namelen atomic monotonic : !llvm.ptr -> i64
    %used = arith.cmpi ne, %n, %c0 : i64
    %samep = arith.cmpi eq, %p, %parent : i64
    %samel = arith.cmpi eq, %l, %len : i64
    %a0 = arith.andi %used, %samep : i1
    %a = arith.andi %a0, %samel : i1
    %r = scf.if %a -> (i1) {
      %np = layout.addr %s, @fs_node::@name : !llvm.ptr
      %d = llvm.call @memcmp(%np, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %d, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // Entry whose dentry (parent, name) is valid at now, or -1 (lock held).
  func.func private @dentry_find(%parent: i64, %name: !llvm.ptr, %len: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @FS_NODE_SLOTS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = scf.if %none -> (i1) {
        %s = func.call @node_slot(%i) : (i64) -> !llvm.ptr
        %m = func.call @dentry_match(%s, %parent, %name, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %e = layout.load %s, @fs_node::@dexpires atomic monotonic : !llvm.ptr -> i64
        %live = arith.cmpi slt, %now, %e : i64
        %h = arith.andi %m, %live : i1
        scf.yield %h : i1
      } else {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      }
      %v = arith.select %hit, %i, %f : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Entry of nodeid, or -1 (lock held).
  func.func private @node_find(%node: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @FS_NODE_SLOTS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %s = func.call @node_slot(%i) : (i64) -> !llvm.ptr
      %id = layout.load %s, @fs_node::@nodeid atomic monotonic : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %id, %node : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %hit, %none : i1
      %v = arith.select %take, %i, %f : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  func.func private @set_dentry(%s: !llvm.ptr, %parent: i64, %name: !llvm.ptr, %len: i64, %exp: i64) {
    layout.store %parent, %s, @fs_node::@parent atomic monotonic : i64, !llvm.ptr
    layout.store %len, %s, @fs_node::@namelen atomic monotonic : i64, !llvm.ptr
    %np = layout.addr %s, @fs_node::@name : !llvm.ptr
    %m = llvm.call @memcpy(%np, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %exp, %s, @fs_node::@dexpires atomic monotonic : i64, !llvm.ptr
    return
  }
  // Invalidates every dentry (parent, name[0, len)); interrupt context.
  func.func private @dentry_inval(%parent: i64, %name: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @FS_NODE_SLOTS
    %fl = func.call @nodes_lock_w() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @node_slot(%i) : (i64) -> !llvm.ptr
      %m = func.call @dentry_match(%s, %parent, %name, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      scf.if %m {
        layout.store %c0, %s, @fs_node::@dexpires atomic monotonic : i64, !llvm.ptr
      }
    }
    func.call @nodes_unlock_w(%fl) : (i64) -> ()
    return
  }

  // Records a LOOKUP of node through (parent, name[0, len)) (the dentry
  // only when `fits`), valid until exp: one more server lookup and one more
  // user.  A new node takes a free entry, else one without users, whose
  // lookups are forgotten.
  func.func private @node_track(%node: i64, %parent: i64, %name: !llvm.ptr, %len: i64, %fits: i1, %exp: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @FS_NODE_SLOTS
    %fl = func.call @nodes_lock_w() : () -> i64
    %f = func.call @node_find(%node) : (i64) -> i64
    %found = arith.cmpi sge, %f, %c0 : i64
    %v:2 = scf.if %found -> (i64, i64) {
      %s = func.call @node_slot(%f) : (i64) -> !llvm.ptr
      %nl = layout.load %s, @fs_node::@nlookup : !llvm.ptr -> i64
      %u = layout.load %s, @fs_node::@users : !llvm.ptr -> i64
      %nl1 = arith.addi %nl, %c1 : i64
      %u1 = arith.addi %u, %c1 : i64
      layout.store %nl1, %s, @fs_node::@nlookup : i64, !llvm.ptr
      layout.store %u1, %s, @fs_node::@users : i64, !llvm.ptr
      scf.if %fits {
        func.call @set_dentry(%s, %parent, %name, %len, %exp) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
      }
      scf.yield %c0, %c0 : i64, i64
    } else {
      %pick:2 = scf.for %i = %c0 to %n step %c1 iter_args(%fr = %m1, %rc = %m1) -> (i64, i64) : i64 {
        %s = func.call @node_slot(%i) : (i64) -> !llvm.ptr
        %id = layout.load %s, @fs_node::@nodeid atomic monotonic : !llvm.ptr -> i64
        %u = layout.load %s, @fs_node::@users : !llvm.ptr -> i64
        %isfree = arith.cmpi eq, %id, %c0 : i64
        %idle = arith.cmpi sle, %u, %c0 : i64
        %tt = arith.constant true
        %used = arith.xori %isfree, %tt : i1
        %isrc = arith.andi %used, %idle : i1
        %nofr = arith.cmpi slt, %fr, %c0 : i64
        %norc = arith.cmpi slt, %rc, %c0 : i64
        %tf = arith.andi %nofr, %isfree : i1
        %tr = arith.andi %norc, %isrc : i1
        %fr1 = arith.select %tf, %i, %fr : i64
        %rc1 = arith.select %tr, %i, %rc : i64
        scf.yield %fr1, %rc1 : i64, i64
      }
      %hasfree = arith.cmpi sge, %pick#0, %c0 : i64
      %t = arith.select %hasfree, %pick#0, %pick#1 : i64
      %have = arith.cmpi sge, %t, %c0 : i64
      %vv:2 = scf.if %have -> (i64, i64) {
        %s = func.call @node_slot(%t) : (i64) -> !llvm.ptr
        %old = layout.load %s, @fs_node::@nodeid atomic monotonic : !llvm.ptr -> i64
        %oldn = layout.load %s, @fs_node::@nlookup : !llvm.ptr -> i64
        %vn = arith.select %hasfree, %c0, %old : i64
        %vl = arith.select %hasfree, %c0, %oldn : i64
        layout.store %node, %s, @fs_node::@nodeid atomic monotonic : i64, !llvm.ptr
        layout.store %c1, %s, @fs_node::@nlookup : i64, !llvm.ptr
        layout.store %c1, %s, @fs_node::@users : i64, !llvm.ptr
        layout.store %c0, %s, @fs_node::@dexpires atomic monotonic : i64, !llvm.ptr
        layout.store %m1, %s, @fs_node::@namelen atomic monotonic : i64, !llvm.ptr
        scf.if %fits {
          func.call @set_dentry(%s, %parent, %name, %len, %exp) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
        }
        scf.yield %vn, %vl : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      scf.yield %vv#0, %vv#1 : i64, i64
    }
    func.call @nodes_unlock_w(%fl) : (i64) -> ()
    %evict = arith.cmpi ne, %v#0, %c0 : i64
    scf.if %evict {
      func.call @forget_send(%v#0, %v#1) : (i64, i64) -> ()
    }
    return
  }

  //===-- operations ----------------------------------------------------===//

  // LOOKUP: name (NUL-terminated) -> @fuse_entry_out, unless the node
  // table holds a valid dentry for it.
  func.func @fs_lookup(%parent: i64, %name: !llvm.ptr) -> i64 {
    %drv_u = llvm.mlir.addressof @fs_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %c128 = layout.size @fuse_entry_out
    %max = layout.constant @FS_NAME_MAX
    %null = llvm.mlir.zero : !llvm.ptr
    %l = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
    %fits = arith.cmpi ult, %l, %max : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    // The O(slots) search runs outside the lock in a seqlock read section;
    // under the lock only the reference is taken, after checking that no
    // entry changed identity or dentry since (else the search is redone
    // under the lock).
    %gn = llvm.mlir.addressof @fs_nodes : !llvm.ptr
    %sq = layout.addr %gn, @fs_node_table::@seq : !llvm.ptr
    %st = llvm.call @seq_read_begin(%sq) : (!llvm.ptr) -> i32
    %cand = scf.if %fits -> (i64) {
      %x = func.call @dentry_find(%parent, %name, %l, %now) : (i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    %fl = func.call @nodes_lock() : () -> i64
    %moved = llvm.call @seq_read_retry(%sq, %st) : (!llvm.ptr, i32) -> i1
    %again = arith.andi %moved, %fits : i1
    %slot = scf.if %again -> (i64) {
      %x = func.call @dentry_find(%parent, %name, %l, %now) : (i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %cand : i64
    }
    %hit = arith.cmpi sge, %slot, %c0 : i64
    %hn = scf.if %hit -> (i64) {
      %s = func.call @node_slot(%slot) : (i64) -> !llvm.ptr
      %u = layout.load %s, @fs_node::@users : !llvm.ptr -> i64
      %u1 = arith.addi %u, %c1 : i64
      layout.store %u1, %s, @fs_node::@users : i64, !llvm.ptr
      %id = layout.load %s, @fs_node::@nodeid atomic monotonic : !llvm.ptr -> i64
      scf.yield %id : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @nodes_unlock(%fl) : (i64) -> ()
    %r = scf.if %hit -> (i64) {
      func.call @stat_inc(%c5) : (i64) -> ()
      scf.yield %hn : i64
    } else {
      %z8 = arith.constant 0 : i8
      %out = llvm.alloca %c128 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      "llvm.intr.memset"(%out, %z8, %c128) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %l1 = arith.addi %l, %c1 : i64
      %rc = func.call @call(%c1, %parent, %name, %l1, %null, %c0, %out, %c128) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %rc, %c0 : i64
      %rr = scf.if %ok -> (i64) {
        %node = layout.load %out, @fuse_entry_out::@nodeid : !llvm.ptr -> i64
        %as = layout.load %out, @fuse_entry_out::@attr_valid : !llvm.ptr -> i64
        %ans32 = layout.load %out, @fuse_entry_out::@attr_valid_nsec : !llvm.ptr -> i32
        %ans = arith.extui %ans32 : i32 to i64
        %attr = layout.addr %out, @fuse_entry_out::@attr : !llvm.ptr
        func.call @cache_put(%node, %attr, %as, %ans) : (i64, !llvm.ptr, i64, i64) -> ()
        %es = layout.load %out, @fuse_entry_out::@entry_valid : !llvm.ptr -> i64
        %ens32 = layout.load %out, @fuse_entry_out::@entry_valid_nsec : !llvm.ptr -> i32
        %ens = arith.extui %ens32 : i32 to i64
        %exp = func.call @expiry(%now, %es, %ens) : (i64, i64, i64) -> i64
        func.call @node_track(%node, %parent, %name, %l, %fits, %exp) : (i64, i64, !llvm.ptr, i64, i1, i64) -> ()
        scf.yield %node : i64
      } else {
        scf.yield %rc : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // FORGET on the hiprio queue: @fuse_forget_msg; no reply.  The node's
  // DAX mappings are removed first.
  func.func private @forget_send(%node: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = layout.size @fuse_forget_msg
    %q = func.call @hiprio_queue() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %noq = llvm.icmp "eq" %q, %z : !llvm.ptr
    scf.if %noq {
    } else {
      func.call @dax_drop_node(%node) : (i64) -> ()
      func.call @cache_drop(%node) : (i64) -> ()
      %z8 = arith.constant 0 : i8
      %m = llvm.alloca %c48 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      "llvm.intr.memset"(%m, %z8, %c48) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %g = llvm.mlir.addressof @fs_unique : !llvm.ptr
      %u0 = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %uniq = arith.addi %u0, %c1 : i64
      %len32 = arith.trunci %c48 : i64 to i32
      %forget = arith.constant 2 : i32
      layout.store %len32, %m, @fuse_in_header::@len : i32, !llvm.ptr
      layout.store %forget, %m, @fuse_in_header::@opcode : i32, !llvm.ptr
      layout.store %uniq, %m, @fuse_in_header::@unique : i64, !llvm.ptr
      layout.store %node, %m, @fuse_in_header::@nodeid : i64, !llvm.ptr
      layout.store %n, %m, @fuse_forget_msg::@nlookup : i64, !llvm.ptr
      %none = llvm.mlir.zero : !llvm.ptr
      %tmo = arith.constant 5000000000 : i64
      %u = func.call @vq_request(%q, %m, %c48, %none, %c0, %c0, %tmo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    }
    return
  }

  // Drops n references: a tracked node without users and without a valid
  // dentry is forgotten with every lookup the table holds; an untracked
  // one with n.
  func.func @fs_forget(%node: i64, %n: i64) {
    %drv_u = llvm.mlir.addressof @fs_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %fl = func.call @nodes_lock_w() : () -> i64
    %f = func.call @node_find(%node) : (i64) -> i64
    %found = arith.cmpi sge, %f, %c0 : i64
    %v:2 = scf.if %found -> (i64, i64) {
      %s = func.call @node_slot(%f) : (i64) -> !llvm.ptr
      %u = layout.load %s, @fs_node::@users : !llvm.ptr -> i64
      %u1 = arith.subi %u, %n : i64
      %u2 = arith.maxsi %u1, %c0 : i64
      layout.store %u2, %s, @fs_node::@users : i64, !llvm.ptr
      %e = layout.load %s, @fs_node::@dexpires atomic monotonic : !llvm.ptr -> i64
      %live = arith.cmpi slt, %now, %e : i64
      %idle = arith.cmpi eq, %u2, %c0 : i64
      %t = arith.constant true
      %dead = arith.xori %live, %t : i1
      %drop = arith.andi %idle, %dead : i1
      %nl = layout.load %s, @fs_node::@nlookup : !llvm.ptr -> i64
      scf.if %drop {
        layout.store %c0, %s, @fs_node::@nodeid atomic monotonic : i64, !llvm.ptr
      }
      %vn = arith.select %drop, %node, %c0 : i64
      %vl = arith.select %drop, %nl, %c0 : i64
      scf.yield %vn, %vl : i64, i64
    } else {
      scf.yield %node, %n : i64, i64
    }
    func.call @nodes_unlock_w(%fl) : (i64) -> ()
    %send = arith.cmpi ne, %v#0, %c0 : i64
    scf.if %send {
      func.call @forget_send(%v#0, %v#1) : (i64, i64) -> ()
    }
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return
  }

  // GETATTR: @fuse_getattr_in -> @fuse_attr_out.  Served from the cache
  // while valid.
  func.func @fs_getattr(%node: i64, %res: !llvm.ptr) -> i64 {
    %drv_u = llvm.mlir.addressof @fs_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = layout.size @fuse_getattr_in
    %c104 = layout.size @fuse_attr_out
    %null = llvm.mlir.zero : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %cg = llvm.mlir.addressof @fs_cache : !llvm.ptr
    %sq = layout.addr %cg, @fs_attr_cache::@seq : !llvm.ptr
    %f0 = arith.constant false
    // Seqlock read section: the slot's fields as of one write-free window.
    %rd:3 = scf.while : () -> (i1, i64, i64) {
      %st = llvm.call @seq_read_begin(%sq) : (!llvm.ptr) -> i32
      %f = func.call @cache_find(%node) : (i64) -> i64
      %found = arith.cmpi sge, %f, %c0 : i64
      %v:3 = scf.if %found -> (i1, i64, i64) {
        %s = func.call @cache_slot(%f) : (i64) -> !llvm.ptr
        %exp = layout.load %s, @fs_cache_slot::@expires atomic monotonic : !llvm.ptr -> i64
        %sz = layout.load %s, @fs_cache_slot::@size atomic monotonic : !llvm.ptr -> i64
        %md = layout.load %s, @fs_cache_slot::@mode atomic monotonic : !llvm.ptr -> i64
        %live = arith.cmpi slt, %now, %exp : i64
        scf.yield %live, %sz, %md : i1, i64, i64
      } else {
        scf.yield %f0, %c0, %c0 : i1, i64, i64
      }
      %again = llvm.call @seq_read_retry(%sq, %st) : (!llvm.ptr, i32) -> i1
      scf.condition(%again) %v#0, %v#1, %v#2 : i1, i64, i64
    } do {
    ^bb0(%a: i1, %b: i64, %c: i64):
      scf.yield
    }
    scf.if %rd#0 {
      layout.store %rd#1, %res, @fs_attr_result::@size : i64, !llvm.ptr
      layout.store %rd#2, %res, @fs_attr_result::@mode : i64, !llvm.ptr
    }
    %r = scf.if %rd#0 -> (i64) {
      func.call @stat_inc(%c1) : (i64) -> ()
      scf.yield %c0 : i64
    } else {
      %z8 = arith.constant 0 : i8
      %in = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %out = llvm.alloca %c104 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      "llvm.intr.memset"(%in, %z8, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      "llvm.intr.memset"(%out, %z8, %c104) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %rc = func.call @call(%c3, %node, %in, %c16, %null, %c0, %out, %c104) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %rc, %c0 : i64
      %v = scf.if %ok -> (i64) {
        %as = layout.load %out, @fuse_attr_out::@attr_valid : !llvm.ptr -> i64
        %ans32 = layout.load %out, @fuse_attr_out::@attr_valid_nsec : !llvm.ptr -> i32
        %ans = arith.extui %ans32 : i32 to i64
        %attr = layout.addr %out, @fuse_attr_out::@attr : !llvm.ptr
        func.call @cache_put(%node, %attr, %as, %ans) : (i64, !llvm.ptr, i64, i64) -> ()
        %sz = layout.load %attr, @fuse_attr::@size : !llvm.ptr -> i64
        %md32 = layout.load %attr, @fuse_attr::@mode : !llvm.ptr -> i32
        %md = arith.extui %md32 : i32 to i64
        layout.store %sz, %res, @fs_attr_result::@size : i64, !llvm.ptr
        layout.store %md, %res, @fs_attr_result::@mode : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %rc : i64
      }
      scf.yield %v : i64
    }
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // OPEN / OPENDIR: @fuse_open_in -> @fuse_open_out.
  func.func private @open_op(%op: i64, %node: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = layout.size @fuse_open_in
    %c16 = layout.size @fuse_open_out
    %null = llvm.mlir.zero : !llvm.ptr
    %z8 = arith.constant 0 : i8
    %in = llvm.alloca %c8 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %out = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%in, %z8, %c8) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%out, %z8, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %flags32 = arith.trunci %flags : i64 to i32
    layout.store %flags32, %in, @fuse_open_in::@flags : i32, !llvm.ptr
    %rc = func.call @call(%op, %node, %in, %c8, %null, %c0, %out, %c16) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %rc, %c0 : i64
    %fh = layout.load %out, @fuse_open_out::@fh : !llvm.ptr -> i64
    %r = arith.select %ok, %fh, %rc : i64
    return %r : i64
  }
  func.func @fs_open(%node: i64, %flags: i64) -> i64 {
    %c14 = arith.constant 14 : i64
    %r = func.call @open_op(%c14, %node, %flags) : (i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @fs_opendir(%node: i64) -> i64 {
    %c27 = arith.constant 27 : i64
    %c0 = arith.constant 0 : i64
    %r = func.call @open_op(%c27, %node, %c0) : (i64, i64, i64) -> i64
    return %r : i64
  }

  // RELEASE / RELEASEDIR: @fuse_release_in; empty reply.
  func.func private @release_op(%op: i64, %node: i64, %fh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = layout.size @fuse_release_in
    %null = llvm.mlir.zero : !llvm.ptr
    %z8 = arith.constant 0 : i8
    %in = llvm.alloca %c24 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%in, %z8, %c24) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    layout.store %fh, %in, @fuse_release_in::@fh : i64, !llvm.ptr
    %rc = func.call @call(%op, %node, %in, %c24, %null, %c0, %null, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %rc, %c0 : i64
    %r = arith.select %ok, %c0, %rc : i64
    return %r : i64
  }
  func.func @fs_release(%node: i64, %fh: i64) -> i64 {
    %c18 = arith.constant 18 : i64
    %r = func.call @release_op(%c18, %node, %fh) : (i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @fs_releasedir(%node: i64, %fh: i64) -> i64 {
    %c29 = arith.constant 29 : i64
    %r = func.call @release_op(%c29, %node, %fh) : (i64, i64, i64) -> i64
    return %r : i64
  }

  // Fills the @fuse_rw_in (fuse_read_in / fuse_write_in) at in.
  func.func private @rw_in(%in: !llvm.ptr, %fh: i64, %off: i64, %n: i64) {
    %c40 = layout.size @fuse_rw_in
    %z8 = arith.constant 0 : i8
    "llvm.intr.memset"(%in, %z8, %c40) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    layout.store %fh, %in, @fuse_rw_in::@fh : i64, !llvm.ptr
    layout.store %off, %in, @fuse_rw_in::@offset : i64, !llvm.ptr
    %n32 = arith.trunci %n : i64 to i32
    layout.store %n32, %in, @fuse_rw_in::@size : i32, !llvm.ptr
    return
  }

  func.func private @max_io() -> i64 {
    %g = llvm.mlir.addressof @fs_maxw : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // One READ or READDIR request of n bytes at pos into dst: bytes read or
  // -errno (-EIO when the reply claims more than asked).
  func.func private @read_chunk(%op: i64, %node: i64, %fh: i64, %pos: i64, %dst: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c40 = layout.size @fuse_rw_in
    %null = llvm.mlir.zero : !llvm.ptr
    %in = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @rw_in(%in, %fh, %pos, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    %rc = func.call @call(%op, %node, %in, %c40, %null, %c0, %dst, %n) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %over = arith.cmpi sgt, %rc, %n : i64
    %eio = arith.constant -5 : i64
    %r = arith.select %over, %eio, %rc : i64
    return %r : i64
  }

  // One WRITE request of n bytes from src at pos: bytes written or -errno.
  func.func private @write_chunk(%node: i64, %fh: i64, %pos: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = layout.size @fuse_write_out
    %c16 = arith.constant 16 : i64
    %c40 = layout.size @fuse_rw_in
    %out = llvm.alloca %c8 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z32 = arith.constant 0 : i32
    layout.store %z32, %out, @fuse_write_out::@size : i32, !llvm.ptr
    %in = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @rw_in(%in, %fh, %pos, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    %rc = func.call @call(%c16, %node, %in, %c40, %src, %n, %out, %c8) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %rc, %c0 : i64
    %w32 = layout.load %out, @fuse_write_out::@size : !llvm.ptr -> i32
    %w = arith.extui %w32 : i32 to i64
    %over = arith.cmpi ugt, %w, %n : i64
    %eio = arith.constant -5 : i64
    %v = arith.select %over, %eio, %w : i64
    %r = arith.select %ok, %v, %rc : i64
    return %r : i64
  }

  // Joins the per-chunk results res[0..k) of a transfer of len bytes in
  // chunks of `chunk`: as a serial transfer would end, at the first error
  // (returned) or the first short chunk (the bytes up to it).
  func.func private @chunks_result(%res: !llvm.ptr, %k: i64, %len: i64, %chunk: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %out:3 = scf.while (%i = %c0, %done = %c0, %go = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi ult, %i, %k : i64
      %g = arith.andi %more, %go : i1
      scf.condition(%g) %i, %done, %go : i64, i64, i1
    } do {
    ^bb0(%i: i64, %done: i64, %go: i1):
      %p = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %r = llvm.load %p : !llvm.ptr -> i64
      %err = arith.cmpi slt, %r, %c0 : i64
      %at = arith.muli %i, %chunk : i64
      %rest = arith.subi %len, %at : i64
      %n = arith.minui %rest, %chunk : i64
      %full = arith.cmpi eq, %r, %n : i64
      %d1 = arith.addi %done, %r : i64
      %dn = arith.select %err, %r, %d1 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %dn, %full : i64, i64, i1
    }
    return %out#1 : i64
  }

  // READ (op 15) or READDIR (op 28) into buf.  READDIR returns whole
  // entries in one reply: one request.  A READ longer than max_write is
  // split into max_write chunks that are all in flight at once, one
  // blocking work.parallel_for iteration each (eager workers, up to
  // PFOR_BLOCKING_WORKERS chunks waiting at once; each a synchronous request on the
  // queue of the CPU running it, so the chunks spread over the request
  // queues; FUSE max_background asynchronous reads), and the result is cut
  // at the first short or failed chunk as a serial transfer would stop
  // there (later replies are discarded).  A single chunk is issued inline.
  func.func private @read_op(%op: i64, %node: i64, %fh: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c28 = arith.constant 28 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chunk = func.call @max_io() : () -> i64
    %isdir = arith.cmpi eq, %op, %c28 : i64
    %one = arith.cmpi ule, %len, %chunk : i64
    %inline = arith.ori %isdir, %one : i1
    %r = scf.if %inline -> (i64) {
      %n = arith.minui %len, %chunk : i64
      %x = func.call @read_chunk(%op, %node, %fh, %off, %buf, %n) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %cm1 = arith.subi %chunk, %c1 : i64
      %l1 = arith.addi %len, %cm1 : i64
      %k = arith.divui %l1, %chunk : i64
      %bytes = arith.muli %k, %c8 : i64
      %res = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %nomem = llvm.icmp "eq" %res, %null : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        work.parallel_for %c0 to %k grain %c1 blocking {
        ^bb0(%i: i64):
          %at = arith.muli %i, %chunk : i64
          %rest = arith.subi %len, %at : i64
          %n = arith.minui %rest, %chunk : i64
          %pos = arith.addi %off, %at : i64
          %dst = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %rc = func.call @read_chunk(%op, %node, %fh, %pos, %dst, %n) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
          %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %rc, %rp : i64, !llvm.ptr
          work.parallel_yield
        }
        %v = func.call @chunks_result(%res, %k, %len, %chunk) : (!llvm.ptr, i64, i64, i64) -> i64
        llvm.call @free(%res) : (!llvm.ptr) -> ()
        scf.yield %v : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // WRITE (16): @fuse_rw_in + data -> @fuse_write_out.  As READ: one
  // request up to max_write, else max_write chunks all in flight at once,
  // the result cut at the first short or failed chunk.  Chunks after that
  // one may still have reached the file (as with Linux's parallel FUSE
  // writeback); the count returned never covers them.
  func.func private @write_op(%node: i64, %fh: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chunk = func.call @max_io() : () -> i64
    %one = arith.cmpi ule, %len, %chunk : i64
    %r = scf.if %one -> (i64) {
      %x = func.call @write_chunk(%node, %fh, %off, %buf, %len) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %cm1 = arith.subi %chunk, %c1 : i64
      %l1 = arith.addi %len, %cm1 : i64
      %k = arith.divui %l1, %chunk : i64
      %bytes = arith.muli %k, %c8 : i64
      %res = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %nomem = llvm.icmp "eq" %res, %null : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        work.parallel_for %c0 to %k grain %c1 blocking {
        ^bb0(%i: i64):
          %at = arith.muli %i, %chunk : i64
          %rest = arith.subi %len, %at : i64
          %n = arith.minui %rest, %chunk : i64
          %pos = arith.addi %off, %at : i64
          %src = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %rc = func.call @write_chunk(%node, %fh, %pos, %src, %n) : (i64, i64, i64, !llvm.ptr, i64) -> i64
          %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %rc, %rp : i64, !llvm.ptr
          work.parallel_yield
        }
        %v = func.call @chunks_result(%res, %k, %len, %chunk) : (!llvm.ptr, i64, i64, i64) -> i64
        llvm.call @free(%res) : (!llvm.ptr) -> ()
        scf.yield %v : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- DAX window ----------------------------------------------------===//

  func.func private @dax_state() -> !llvm.ptr {
    %g = llvm.mlir.addressof @fs_dax : !llvm.ptr
    return %g : !llvm.ptr
  }
  func.func private @dax_slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @fs_dax : !llvm.ptr
    %p = layout.addr %g, @fs_dax_state::@slots[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @dax_lock() {
    %g = llvm.mlir.addressof @fs_dax : !llvm.ptr
    %l = layout.addr %g, @fs_dax_state::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @dax_unlock() {
    %g = llvm.mlir.addressof @fs_dax : !llvm.ptr
    %l = layout.addr %g, @fs_dax_state::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func @fs_dax_slots() -> i64 {
    %g = llvm.mlir.addressof @fs_dax : !llvm.ptr
    %p = layout.addr %g, @fs_dax_state::@nslots : !llvm.ptr
    %n = llvm.load %p atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  // FUSE_SETUPMAPPING of len bytes from file chunk `chunk` (2 MiB) of node
  // through fh at window slot `slot`.
  func.func private @setupmapping(%node: i64, %fh: i64, %chunk: i64, %len: i64, %write: i1, %slot: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c48 = arith.constant 48 : i64
    %c40 = layout.size @fuse_setupmapping_in
    %shift = layout.constant @FS_DAX_SHIFT
    %fr = layout.constant @FUSE_SETUPMAPPING_FLAG_READ
    %fw = layout.constant @FUSE_SETUPMAPPING_FLAG_WRITE
    %null = llvm.mlir.zero : !llvm.ptr
    %in = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %foff = arith.shli %chunk, %shift : i64
    %moff = arith.shli %slot, %shift : i64
    %wb = arith.select %write, %fw, %c0 : i64
    %flags = arith.ori %fr, %wb : i64
    layout.store %fh, %in, @fuse_setupmapping_in::@fh : i64, !llvm.ptr
    layout.store %foff, %in, @fuse_setupmapping_in::@foffset : i64, !llvm.ptr
    layout.store %len, %in, @fuse_setupmapping_in::@len : i64, !llvm.ptr
    layout.store %flags, %in, @fuse_setupmapping_in::@flags : i64, !llvm.ptr
    layout.store %moff, %in, @fuse_setupmapping_in::@moffset : i64, !llvm.ptr
    %rc = func.call @call(%c48, %node, %in, %c40, %null, %c0, %null, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %rc : i64
  }

  // FUSE_REMOVEMAPPING of count @fuse_removemapping_one ranges of node.
  func.func private @removemapping(%node: i64, %ranges: !llvm.ptr, %count: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c49 = arith.constant 49 : i64
    %one = layout.size @fuse_removemapping_one
    %null = llvm.mlir.zero : !llvm.ptr
    %cnt = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %c32 = arith.trunci %count : i64 to i32
    llvm.store %c32, %cnt : i32, !llvm.ptr
    %bytes = arith.muli %count, %one : i64
    %rc = func.call @call(%c49, %node, %cnt, %c4, %ranges, %bytes, %null, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %rc, %c0 : i64
    scf.if %ok {
      func.call @stat_add(%c4, %count) : (i64, i64) -> ()
    }
    return %rc : i64
  }

  // Hint table entry of (node, chunk): multiplicative hashing (Knuth,
  // TAOCP vol. 3 §6.4) to log2 FS_DAX_HINTS = 7 bits.
  func.func private @dax_hint(%node: i64, %chunk: i64) -> !llvm.ptr {
    %k1 = arith.constant -7046029254386353131 : i64
    %k2 = arith.constant -4417276706812531889 : i64
    %c57 = arith.constant 57 : i64
    %a = arith.muli %node, %k1 : i64
    %b = arith.muli %chunk, %k2 : i64
    %x = arith.xori %a, %b : i64
    %h = arith.shrui %x, %c57 : i64
    %g = llvm.mlir.addressof @fs_dax : !llvm.ptr
    %p = layout.addr %g, @fs_dax_state::@hint[%h] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Points the hint of (node, chunk) at slot (under the lock).
  func.func private @dax_hint_set(%node: i64, %chunk: i64, %slot: i64) {
    %c1 = arith.constant 1 : i64
    %hp = func.call @dax_hint(%node, %chunk) : (i64, i64) -> !llvm.ptr
    %v = arith.addi %slot, %c1 : i64
    %v8 = arith.trunci %v : i64 to i8
    llvm.store %v8, %hp atomic monotonic {alignment = 1 : i64} : i8, !llvm.ptr
    return
  }

  // Lock-free hit: the slot the hint names for (node, chunk), pinned by a
  // CAS on its state while it is ready, then confirmed (identity, length,
  // writable) on the pinned slot, whose identity cannot change while it
  // is pinned and ready; its LRU stamp is the TSC.  -1 on a miss
  // (dax_claim decides under the lock).  O(1).
  func.func private @dax_pin_hit(%node: i64, %chunk: i64, %need: i64, %write: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %hp = func.call @dax_hint(%node, %chunk) : (i64, i64) -> !llvm.ptr
    %h8 = llvm.load %hp atomic monotonic {alignment = 1 : i64} : !llvm.ptr -> i8
    %h = arith.extui %h8 : i8 to i64
    %st = func.call @dax_state() : () -> !llvm.ptr
    %np = layout.addr %st, @fs_dax_state::@nslots : !llvm.ptr
    %n = llvm.load %np atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %i = arith.subi %h, %c1 : i64
    %has = arith.cmpi ne, %h, %c0 : i64
    %inr = arith.cmpi ult, %i, %n : i64
    %go = arith.andi %has, %inr : i1
    cf.cond_br %go, ^try, ^miss
  ^try:
    %s = func.call @dax_slot(%i) : (i64) -> !llvm.ptr
    %sp = layout.addr %s, @fs_dax_slot::@state : !llvm.ptr
    %v0 = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    cf.br ^pin(%v0 : i64)
  ^pin(%v: i64):
    %rb = arith.andi %v, %c1 : i64
    %ready = arith.cmpi ne, %rb, %c0 : i64
    cf.cond_br %ready, ^cas, ^miss
  ^cas:
    %v2 = arith.addi %v, %c2 : i64
    %x = llvm.cmpxchg %sp, %v, %v2 acq_rel monotonic : !llvm.ptr, i64
    %old = llvm.extractvalue %x[0] : !llvm.struct<(i64, i1)>
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^check, ^pin(%old : i64)
  ^check:
    %sn = layout.load %s, @fs_dax_slot::@node atomic monotonic : !llvm.ptr -> i64
    %sc = layout.load %s, @fs_dax_slot::@chunk atomic monotonic : !llvm.ptr -> i64
    %sl = layout.load %s, @fs_dax_slot::@len atomic monotonic : !llvm.ptr -> i64
    %sw = layout.load %s, @fs_dax_slot::@writable atomic monotonic : !llvm.ptr -> i64
    %sameN = arith.cmpi eq, %sn, %node : i64
    %sameC = arith.cmpi eq, %sc, %chunk : i64
    %lok = arith.cmpi uge, %sl, %need : i64
    %ro = arith.cmpi eq, %sw, %c0 : i64
    %needup = arith.andi %ro, %write : i1
    %wok = arith.xori %needup, %true : i1
    %k0 = arith.andi %sameN, %sameC : i1
    %k1 = arith.andi %lok, %wok : i1
    %ok = arith.andi %k0, %k1 : i1
    cf.cond_br %ok, ^hit, ^unpin
  ^hit:
    %t = native.rdtsc
    layout.store %t, %s, @fs_dax_slot::@stamp atomic monotonic : i64, !llvm.ptr
    return %i : i64
  ^unpin:
    %u = llvm.atomicrmw sub %sp, %c2 release {alignment = 8 : i64} : !llvm.ptr, i64
    cf.br ^miss
  ^miss:
    return %m1 : i64
  }

  // Claims a window slot under the lock for chunk of node whose first
  // `need` bytes must be mapped (writable for a store): (slot, action, old
  // node, old length) with action 0 mapped (pinned), 1 free slot to set
  // up, 2 mapping of this chunk to set up again (writable or longer), 3
  // slot of an old mapping to remove and set up; slot -1 when every
  // candidate is pinned or being set up.  A slot is claimed for set-up by
  // a CAS of its state from 0 (free) or 1 (ready, unpinned) to 2 (one pin,
  // not ready), so a lock-free pin (dax_pin_hit) and a claim never both
  // win; the victim is the least recently stamped ready, unpinned slot.
  // The hint of (node, chunk) is pointed at the slot.  O(slots).
  func.func private @dax_claim(%node: i64, %chunk: i64, %need: i64, %write: i1) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %st = func.call @dax_state() : () -> !llvm.ptr
    func.call @dax_lock() : () -> ()
    %n = layout.load %st, @fs_dax_state::@nslots : !llvm.ptr -> i64
    %now = native.rdtsc
    %scan:4 = scf.for %i = %c0 to %n step %c1 iter_args(%h = %m1, %fr = %m1, %v = %m1, %vs = %m1) -> (i64, i64, i64, i64) : i64 {
      %s = func.call @dax_slot(%i) : (i64) -> !llvm.ptr
      %sn = layout.load %s, @fs_dax_slot::@node : !llvm.ptr -> i64
      %sc = layout.load %s, @fs_dax_slot::@chunk : !llvm.ptr -> i64
      %sv = layout.load %s, @fs_dax_slot::@state atomic monotonic : !llvm.ptr -> i64
      %stamp = layout.load %s, @fs_dax_slot::@stamp atomic monotonic : !llvm.ptr -> i64
      %sameN = arith.cmpi eq, %sn, %node : i64
      %sameC = arith.cmpi eq, %sc, %chunk : i64
      %ishit = arith.andi %sameN, %sameC : i1
      %nonode = arith.cmpi eq, %sn, %c0 : i64
      %idle = arith.cmpi eq, %sv, %c0 : i64
      %isfree = arith.andi %nonode, %idle : i1
      %used = arith.xori %nonode, %true : i1
      %unpinned = arith.cmpi eq, %sv, %c1 : i64
      %older = arith.cmpi ult, %stamp, %vs : i64
      %c0a = arith.andi %used, %unpinned : i1
      %cand = arith.andi %c0a, %older : i1
      %noh = arith.cmpi slt, %h, %c0 : i64
      %nofr = arith.cmpi slt, %fr, %c0 : i64
      %th = arith.andi %noh, %ishit : i1
      %tf = arith.andi %nofr, %isfree : i1
      %h1 = arith.select %th, %i, %h : i64
      %fr1 = arith.select %tf, %i, %fr : i64
      %v1 = arith.select %cand, %i, %v : i64
      %vs1 = arith.select %cand, %stamp, %vs : i64
      scf.yield %h1, %fr1, %v1, %vs1 : i64, i64, i64, i64
    }
    %found = arith.cmpi sge, %scan#0, %c0 : i64
    %r:4 = scf.if %found -> (i64, i64, i64, i64) {
      %s = func.call @dax_slot(%scan#0) : (i64) -> !llvm.ptr
      %sp = layout.addr %s, @fs_dax_slot::@state : !llvm.ptr
      %sv = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %wr = layout.load %s, @fs_dax_slot::@writable : !llvm.ptr -> i64
      %len = layout.load %s, @fs_dax_slot::@len : !llvm.ptr -> i64
      %rb = arith.andi %sv, %c1 : i64
      %ready = arith.cmpi ne, %rb, %c0 : i64
      %ro = arith.cmpi eq, %wr, %c0 : i64
      %needup = arith.andi %ro, %write : i1
      %wok = arith.xori %needup, %true : i1
      %lok = arith.cmpi uge, %len, %need : i64
      %ok = arith.andi %wok, %lok : i1
      %usable = arith.andi %ready, %ok : i1
      func.call @dax_hint_set(%node, %chunk, %scan#0) : (i64, i64, i64) -> ()
      %rr:4 = scf.if %usable -> (i64, i64, i64, i64) {
        // The ready bit only changes under the lock: pinning keeps it.
        %p = llvm.atomicrmw add %sp, %c2 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        layout.store %now, %s, @fs_dax_slot::@stamp atomic monotonic : i64, !llvm.ptr
        scf.yield %scan#0, %c0, %c0, %c0 : i64, i64, i64, i64
      } else {
        %x = llvm.cmpxchg %sp, %c1, %c2 acq_rel monotonic : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %ru:4 = scf.if %won -> (i64, i64, i64, i64) {
          layout.store %now, %s, @fs_dax_slot::@stamp atomic monotonic : i64, !llvm.ptr
          scf.yield %scan#0, %c2, %c0, %c0 : i64, i64, i64, i64
        } else {
          scf.yield %m1, %c0, %c0, %c0 : i64, i64, i64, i64
        }
        scf.yield %ru#0, %ru#1, %ru#2, %ru#3 : i64, i64, i64, i64
      }
      scf.yield %rr#0, %rr#1, %rr#2, %rr#3 : i64, i64, i64, i64
    } else {
      %hasfree = arith.cmpi sge, %scan#1, %c0 : i64
      %t = arith.select %hasfree, %scan#1, %scan#2 : i64
      %have = arith.cmpi sge, %t, %c0 : i64
      %rt:4 = scf.if %have -> (i64, i64, i64, i64) {
        %s = func.call @dax_slot(%t) : (i64) -> !llvm.ptr
        %sp = layout.addr %s, @fs_dax_slot::@state : !llvm.ptr
        %expect = arith.select %hasfree, %c0, %c1 : i64
        %x = llvm.cmpxchg %sp, %expect, %c2 acq_rel monotonic : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %rw:4 = scf.if %won -> (i64, i64, i64, i64) {
          %old = layout.load %s, @fs_dax_slot::@node : !llvm.ptr -> i64
          %olen = layout.load %s, @fs_dax_slot::@len : !llvm.ptr -> i64
          layout.store %node, %s, @fs_dax_slot::@node atomic monotonic : i64, !llvm.ptr
          layout.store %chunk, %s, @fs_dax_slot::@chunk atomic monotonic : i64, !llvm.ptr
          layout.store %c0, %s, @fs_dax_slot::@writable atomic monotonic : i64, !llvm.ptr
          layout.store %c0, %s, @fs_dax_slot::@len atomic monotonic : i64, !llvm.ptr
          layout.store %now, %s, @fs_dax_slot::@stamp atomic monotonic : i64, !llvm.ptr
          func.call @dax_hint_set(%node, %chunk, %t) : (i64, i64, i64) -> ()
          %evict = arith.cmpi ne, %old, %c0 : i64
          %act = arith.select %evict, %c3, %c1 : i64
          scf.yield %t, %act, %old, %olen : i64, i64, i64, i64
        } else {
          scf.yield %m1, %c0, %c0, %c0 : i64, i64, i64, i64
        }
        scf.yield %rw#0, %rw#1, %rw#2, %rw#3 : i64, i64, i64, i64
      } else {
        scf.yield %m1, %c0, %c0, %c0 : i64, i64, i64, i64
      }
      scf.yield %rt#0, %rt#1, %rt#2, %rt#3 : i64, i64, i64, i64
    }
    func.call @dax_unlock() : () -> ()
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // Pinned slot mapping at least the first `need` bytes of chunk of node
  // (writable for a store): a lock-free hit, else claimed and set up with
  // `avail` bytes (the chunk's whole pages below end of file); -1: the
  // caller moves the data with READ/WRITE.  The set-up result is
  // published under the lock: ready (release, after len and writable) or
  // the slot freed.
  func.func private @dax_get(%node: i64, %fh: i64, %chunk: i64, %need: i64, %avail: i64, %write: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %shift = layout.constant @FS_DAX_SHIFT
    %hit = func.call @dax_pin_hit(%node, %chunk, %need, %write) : (i64, i64, i64, i1) -> i64
    %got = arith.cmpi sge, %hit, %c0 : i64
    cf.cond_br %got, ^ret(%hit : i64), ^claim
  ^claim:
    %cl:4 = func.call @dax_claim(%node, %chunk, %need, %write) : (i64, i64, i64, i1) -> (i64, i64, i64, i64)
    %claimed = arith.cmpi sge, %cl#0, %c0 : i64
    %setup = arith.cmpi ne, %cl#1, %c0 : i64
    %go = arith.andi %claimed, %setup : i1
    cf.cond_br %go, ^setup, ^ret(%cl#0 : i64)
  ^setup:
    %evict = arith.cmpi eq, %cl#1, %c3 : i64
    scf.if %evict {
      %one = layout.size @fuse_removemapping_one
      %rg = llvm.alloca %one x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %moff = arith.shli %cl#0, %shift : i64
      layout.store %moff, %rg, @fuse_removemapping_one::@moffset : i64, !llvm.ptr
      layout.store %cl#3, %rg, @fuse_removemapping_one::@len : i64, !llvm.ptr
      // A refused removal leaves the range mapped: SETUPMAPPING
      // replaces it.
      %x = func.call @removemapping(%cl#2, %rg, %c1) : (i64, !llvm.ptr, i64) -> i64
    }
    %rc = func.call @setupmapping(%node, %fh, %chunk, %avail, %write, %cl#0) : (i64, i64, i64, i64, i1, i64) -> i64
    %ok = arith.cmpi sge, %rc, %c0 : i64
    %s = func.call @dax_slot(%cl#0) : (i64) -> !llvm.ptr
    %sp = layout.addr %s, @fs_dax_slot::@state : !llvm.ptr
    %wr = arith.extui %write : i1 to i64
    func.call @dax_lock() : () -> ()
    scf.if %ok {
      layout.store %wr, %s, @fs_dax_slot::@writable atomic monotonic : i64, !llvm.ptr
      layout.store %avail, %s, @fs_dax_slot::@len atomic monotonic : i64, !llvm.ptr
      %o = llvm.atomicrmw _or %sp, %c1 release {alignment = 8 : i64} : !llvm.ptr, i64
    } else {
      layout.store %c0, %s, @fs_dax_slot::@node atomic monotonic : i64, !llvm.ptr
      %o = llvm.atomicrmw sub %sp, %c2 release {alignment = 8 : i64} : !llvm.ptr, i64
    }
    func.call @dax_unlock() : () -> ()
    scf.if %ok {
      func.call @stat_inc(%c3) : (i64) -> ()
    }
    %v = arith.select %ok, %cl#0, %m1 : i64
    cf.br ^ret(%v : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Drops the pin dax_get took (lock-free).
  func.func private @dax_put(%slot: i64) {
    %c2 = arith.constant 2 : i64
    %s = func.call @dax_slot(%slot) : (i64) -> !llvm.ptr
    %sp = layout.addr %s, @fs_dax_slot::@state : !llvm.ptr
    %o = llvm.atomicrmw sub %sp, %c2 release {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // Removes every ready, unpinned mapping of node (claimed by a CAS of its
  // state 1 -> 0 under the lock) with one FUSE_REMOVEMAPPING.
  func.func private @dax_drop_node(%node: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %shift = layout.constant @FS_DAX_SHIFT
    %one = layout.size @fuse_removemapping_one
    %n = func.call @fs_dax_slots() : () -> i64
    %any = arith.cmpi ne, %n, %c0 : i64
    scf.if %any {
      %bytes = arith.muli %n, %one : i64
      %arr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      func.call @dax_lock() : () -> ()
      %cnt = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %s = func.call @dax_slot(%i) : (i64) -> !llvm.ptr
        %sn = layout.load %s, @fs_dax_slot::@node : !llvm.ptr -> i64
        %mine = arith.cmpi eq, %sn, %node : i64
        %m = scf.if %mine -> (i1) {
          %sp = layout.addr %s, @fs_dax_slot::@state : !llvm.ptr
          %x = llvm.cmpxchg %sp, %c1, %c0 acq_rel monotonic : !llvm.ptr, i64
          %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
          scf.if %won {
            %len = layout.load %s, @fs_dax_slot::@len : !llvm.ptr -> i64
            %e = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
            %moff = arith.shli %i, %shift : i64
            layout.store %moff, %e, @fuse_removemapping_one::@moffset : i64, !llvm.ptr
            layout.store %len, %e, @fuse_removemapping_one::@len : i64, !llvm.ptr
            layout.store %c0, %s, @fs_dax_slot::@node atomic monotonic : i64, !llvm.ptr
          }
          scf.yield %won : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %x = arith.extui %m : i1 to i64
        %k1 = arith.addi %k, %x : i64
        scf.yield %k1 : i64
      }
      func.call @dax_unlock() : () -> ()
      %some = arith.cmpi ne, %cnt, %c0 : i64
      scf.if %some {
        %rc = func.call @removemapping(%node, %arr, %cnt) : (i64, !llvm.ptr, i64) -> i64
      }
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
    }
    return
  }

  // Bytes [pos, pos + n) of node (within one 2 MiB chunk) to or from buf
  // p: through the chunk's slot (loads and stores while it is pinned) or,
  // with no slot to be had, READ/WRITE.  psz: the node's size rounded
  // down to pages.  Returns the bytes moved or an error.
  func.func private @dax_chunk(%node: i64, %fh: i64, %pos: i64, %p: !llvm.ptr, %n: i64, %psz: i64, %base: !llvm.ptr, %store: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c15 = arith.constant 15 : i64
    %shift = layout.constant @FS_DAX_SHIFT
    %csz = arith.shli %c1, %shift : i64
    %mask = arith.subi %csz, %c1 : i64
    %chunk = arith.shrui %pos, %shift : i64
    %in = arith.andi %pos, %mask : i64
    %need = arith.addi %in, %n : i64
    %cstart = arith.subi %pos, %in : i64
    %left = arith.subi %psz, %cstart : i64
    %avail = arith.minui %left, %csz : i64
    %slot = func.call @dax_get(%node, %fh, %chunk, %need, %avail, %store) : (i64, i64, i64, i64, i64, i1) -> i64
    %c0 = arith.constant 0 : i64
    %mapped = arith.cmpi sge, %slot, %c0 : i64
    %rc = scf.if %mapped -> (i64) {
      %wo0 = arith.shli %slot, %shift : i64
      %wo = arith.addi %wo0, %in : i64
      %wp = llvm.getelementptr %base[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %store {
        %x = llvm.call @memcpy(%wp, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      } else {
        %x = llvm.call @memcpy(%p, %wp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      func.call @dax_put(%slot) : (i64) -> ()
      func.call @stat_add(%c6, %n) : (i64, i64) -> ()
      scf.yield %n : i64
    } else {
      %x = scf.if %store -> (i64) {
        %y = func.call @write_op(%node, %fh, %pos, %p, %n) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = func.call @read_op(%c15, %node, %fh, %pos, %p, %n) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %rc : i64
  }

  // Chunk i of a window transfer of [off, off + dlen) whose first chunk
  // is `first`: (file position, length).
  func.func private @dax_piece(%off: i64, %dlen: i64, %first: i64, %i: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %shift = layout.constant @FS_DAX_SHIFT
    %ci = arith.addi %first, %i : i64
    %cb = arith.shli %ci, %shift : i64
    %ci1 = arith.addi %ci, %c1 : i64
    %ce = arith.shli %ci1, %shift : i64
    %end0 = arith.addi %off, %dlen : i64
    %pos = arith.maxui %off, %cb : i64
    %end = arith.minui %end0, %ce : i64
    %n = arith.subi %end, %pos : i64
    return %pos, %n : i64, i64
  }

  // Read (store false) or write through the window: the bytes of [off,
  // off + len) in whole pages below the node's size, one 2 MiB chunk per
  // blocking work.parallel_for iteration (as read_op: every chunk's
  // mapping, copy or READ/WRITE fallback in flight at once; one chunk runs
  // inline), each falling back to READ/WRITE on its own; the result is cut
  // at the first failed or short chunk as a serial transfer would stop
  // there.  Returns (bytes moved, error, min(off + len, size)).
  func.func private @dax_rw(%node: i64, %fh: i64, %off: i64, %buf: !llvm.ptr, %len: i64, %store: i1) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %pmask = arith.constant -4096 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %shift = layout.constant @FS_DAX_SHIFT
    %asz = layout.size @fs_attr_result
    %attr = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = func.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
    %gok = arith.cmpi sge, %g, %c0 : i64
    %r:3 = scf.if %gok -> (i64, i64, i64) {
      %size = layout.load %attr, @fs_attr_result::@size : !llvm.ptr -> i64
      %psz = arith.andi %size, %pmask : i64
      %end0 = arith.addi %off, %len : i64
      %fend = arith.minui %end0, %size : i64
      %end = arith.minui %end0, %psz : i64
      %inside = arith.cmpi ult, %off, %end : i64
      %span = arith.subi %end, %off : i64
      %dlen = arith.select %inside, %span, %c0 : i64
      %gst = func.call @dax_state() : () -> !llvm.ptr
      %base = layout.load %gst, @fs_dax_state::@base : !llvm.ptr -> !llvm.ptr
      %first = arith.shrui %off, %shift : i64
      %lastb0 = arith.addi %off, %dlen : i64
      %lastb = arith.subi %lastb0, %c1 : i64
      %last = arith.shrui %lastb, %shift : i64
      %k0 = arith.subi %last, %first : i64
      %k1 = arith.addi %k0, %c1 : i64
      %k = arith.select %inside, %k1, %c0 : i64
      %many = arith.cmpi ugt, %k, %c1 : i64
      %res:2 = scf.if %many -> (i64, i64) {
        %bytes = arith.muli %k, %c8 : i64
        %rs = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %nomem = llvm.icmp "eq" %rs, %null : !llvm.ptr
        %j:2 = scf.if %nomem -> (i64, i64) {
          scf.yield %c0, %enomem : i64, i64
        } else {
          work.parallel_for %c0 to %k grain %c1 blocking {
          ^bb0(%i: i64):
            %pc:2 = func.call @dax_piece(%off, %dlen, %first, %i) : (i64, i64, i64, i64) -> (i64, i64)
            %d = arith.subi %pc#0, %off : i64
            %p = llvm.getelementptr %buf[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %rc = func.call @dax_chunk(%node, %fh, %pc#0, %p, %pc#1, %psz, %base, %store) : (i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> i64
            %rp = llvm.getelementptr %rs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %rc, %rp : i64, !llvm.ptr
            work.parallel_yield
          }
          %out:4 = scf.while (%i = %c0, %done = %c0, %err = %c0, %go = %true) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
            %more = arith.cmpi ult, %i, %k : i64
            %w = arith.andi %more, %go : i1
            scf.condition(%w) %i, %done, %err, %go : i64, i64, i64, i1
          } do {
          ^bb0(%i: i64, %done: i64, %err: i64, %go: i1):
            %pc:2 = func.call @dax_piece(%off, %dlen, %first, %i) : (i64, i64, i64, i64) -> (i64, i64)
            %rp = llvm.getelementptr %rs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %rc = llvm.load %rp : !llvm.ptr -> i64
            %bad = arith.cmpi slt, %rc, %c0 : i64
            %gotb = arith.select %bad, %c0, %rc : i64
            %e1 = arith.select %bad, %rc, %c0 : i64
            %d1 = arith.addi %done, %gotb : i64
            %full = arith.cmpi eq, %rc, %pc#1 : i64
            %i1 = arith.addi %i, %c1 : i64
            scf.yield %i1, %d1, %e1, %full : i64, i64, i64, i1
          }
          llvm.call @free(%rs) : (!llvm.ptr) -> ()
          scf.yield %out#1, %out#2 : i64, i64
        }
        scf.yield %j#0, %j#1 : i64, i64
      } else {
        %one:2 = scf.if %inside -> (i64, i64) {
          %rc = func.call @dax_chunk(%node, %fh, %off, %buf, %dlen, %psz, %base, %store) : (i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> i64
          %bad = arith.cmpi slt, %rc, %c0 : i64
          %gotb = arith.select %bad, %c0, %rc : i64
          %e1 = arith.select %bad, %rc, %c0 : i64
          scf.yield %gotb, %e1 : i64, i64
        } else {
          scf.yield %c0, %c0 : i64, i64
        }
        scf.yield %one#0, %one#1 : i64, i64
      }
      scf.yield %res#0, %res#1, %fend : i64, i64, i64
    } else {
      scf.yield %c0, %g, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // With DAX: the window, then READ for the rest below end of file (the
  // page straddling it).
  func.func @fs_read(%node: i64, %fh: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %drv_u = llvm.mlir.addressof @fs_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c15 = arith.constant 15 : i64
    %false = arith.constant false
    %slots = func.call @fs_dax_slots() : () -> i64
    %dax = arith.cmpi ne, %slots, %c0 : i64
    %r = scf.if %dax -> (i64) {
      %d:3 = func.call @dax_rw(%node, %fh, %off, %buf, %len, %false) : (i64, i64, i64, !llvm.ptr, i64, i1) -> (i64, i64, i64)
      %failed = arith.cmpi ne, %d#1, %c0 : i64
      %v = scf.if %failed -> (i64) {
        scf.yield %d#1 : i64
      } else {
        %pos = arith.addi %off, %d#0 : i64
        %more = arith.cmpi ult, %pos, %d#2 : i64
        %w = scf.if %more -> (i64) {
          %rest = arith.subi %len, %d#0 : i64
          %p = llvm.getelementptr %buf[%d#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %x = func.call @read_op(%c15, %node, %fh, %pos, %p, %rest) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
          %bad = arith.cmpi slt, %x, %c0 : i64
          %sum = arith.addi %d#0, %x : i64
          %y = arith.select %bad, %x, %sum : i64
          scf.yield %y : i64
        } else {
          scf.yield %d#0 : i64
        }
        scf.yield %w : i64
      }
      scf.yield %v : i64
    } else {
      %v = func.call @read_op(%c15, %node, %fh, %off, %buf, %len) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @fs_readdir(%node: i64, %fh: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c28 = arith.constant 28 : i64
    %r = func.call @read_op(%c28, %node, %fh, %off, %buf, %len) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // The part below end of file through the window (with DAX), the rest
  // with WRITE; the node's cached attributes are dropped afterwards.
  func.func @fs_write(%node: i64, %fh: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %drv_u = llvm.mlir.addressof @fs_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %slots = func.call @fs_dax_slots() : () -> i64
    %dax = arith.cmpi ne, %slots, %c0 : i64
    %r = scf.if %dax -> (i64) {
      %d:3 = func.call @dax_rw(%node, %fh, %off, %buf, %len, %true) : (i64, i64, i64, !llvm.ptr, i64, i1) -> (i64, i64, i64)
      %failed = arith.cmpi ne, %d#1, %c0 : i64
      %v = scf.if %failed -> (i64) {
        scf.yield %d#1 : i64
      } else {
        %rest = arith.subi %len, %d#0 : i64
        %more = arith.cmpi ne, %rest, %c0 : i64
        %w = scf.if %more -> (i64) {
          %pos = arith.addi %off, %d#0 : i64
          %p = llvm.getelementptr %buf[%d#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %x = func.call @write_op(%node, %fh, %pos, %p, %rest) : (i64, i64, i64, !llvm.ptr, i64) -> i64
          %bad = arith.cmpi slt, %x, %c0 : i64
          %sum = arith.addi %d#0, %x : i64
          %y = arith.select %bad, %x, %sum : i64
          scf.yield %y : i64
        } else {
          scf.yield %d#0 : i64
        }
        scf.yield %w : i64
      }
      scf.yield %v : i64
    } else {
      %v = func.call @write_op(%node, %fh, %off, %buf, %len) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    func.call @cache_drop(%node) : (i64) -> ()
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // @fuse_dirent then the name, padded to 8 bytes.  out = @fs_dirent_out.
  func.func @fs_dirent(%buf: !llvm.ptr, %len: i64, %pos: i64, %out: !llvm.ptr) -> i64 {
    %c7 = arith.constant 7 : i64
    %c24 = layout.size @fuse_dirent
    %m8 = arith.constant -8 : i64
    %m1 = arith.constant -1 : i64
    %hdr = arith.addi %pos, %c24 : i64
    %fits = arith.cmpi ule, %hdr, %len : i64
    %r = scf.if %fits -> (i64) {
      %e = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ino = layout.load %e, @fuse_dirent::@ino : !llvm.ptr -> i64
      %off = layout.load %e, @fuse_dirent::@off : !llvm.ptr -> i64
      %nl32 = layout.load %e, @fuse_dirent::@namelen : !llvm.ptr -> i32
      %ty32 = layout.load %e, @fuse_dirent::@type : !llvm.ptr -> i32
      %nl = arith.extui %nl32 : i32 to i64
      %ty = arith.extui %ty32 : i32 to i64
      %end0 = arith.addi %hdr, %nl : i64
      %end1 = arith.addi %end0, %c7 : i64
      %next = arith.andi %end1, %m8 : i64
      %whole = arith.cmpi ule, %end0, %len : i64
      %rr = scf.if %whole -> (i64) {
        layout.store %ino, %out, @fs_dirent_out::@ino : i64, !llvm.ptr
        layout.store %off, %out, @fs_dirent_out::@off : i64, !llvm.ptr
        layout.store %ty, %out, @fs_dirent_out::@type : i64, !llvm.ptr
        layout.store %nl, %out, @fs_dirent_out::@namelen : i64, !llvm.ptr
        %np = llvm.getelementptr %e[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %np, %out, @fs_dirent_out::@name : !llvm.ptr, !llvm.ptr
        scf.yield %next : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  //===-- notifications -------------------------------------------------===//

  // Applies one notification buffer (len bytes): @fuse_out_header with
  // unique 0 and the notify code in error, then its record.
  func.func private @notify_apply(%buf: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %hl = layout.size @fuse_out_header
    %ii = layout.constant @FUSE_NOTIFY_INVAL_INODE
    %ie = layout.constant @FUSE_NOTIFY_INVAL_ENTRY
    %de = layout.constant @FUSE_NOTIFY_DELETE
    %iisz = layout.size @fuse_notify_inval_inode_out
    %iesz = layout.size @fuse_notify_inval_entry_out
    %desz = layout.size @fuse_notify_delete_out
    %uniq = layout.load %buf, @fuse_out_header::@unique : !llvm.ptr -> i64
    %code32 = layout.load %buf, @fuse_out_header::@error : !llvm.ptr -> i32
    %code = arith.extsi %code32 : i32 to i64
    %blen = arith.subi %len, %hl : i64
    %body = llvm.getelementptr %buf[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %notif = arith.cmpi eq, %uniq, %c0 : i64
    %isii = arith.cmpi eq, %code, %ii : i64
    %isie = arith.cmpi eq, %code, %ie : i64
    %isde = arith.cmpi eq, %code, %de : i64
    %iifit = arith.cmpi sge, %blen, %iisz : i64
    %a0 = arith.andi %notif, %isii : i1
    %doii = arith.andi %a0, %iifit : i1
    scf.if %doii {
      %ino = layout.load %body, @fuse_notify_inval_inode_out::@ino : !llvm.ptr -> i64
      func.call @cache_drop(%ino) : (i64) -> ()
      func.call @stat_inc(%c2) : (i64) -> ()
    }
    %iefit = arith.cmpi sge, %blen, %iesz : i64
    %a1 = arith.andi %notif, %isie : i1
    %doie = arith.andi %a1, %iefit : i1
    scf.if %doie {
      %parent = layout.load %body, @fuse_notify_inval_entry_out::@parent : !llvm.ptr -> i64
      %nl32 = layout.load %body, @fuse_notify_inval_entry_out::@namelen : !llvm.ptr -> i32
      %nl = arith.extui %nl32 : i32 to i64
      %need = arith.addi %iesz, %nl : i64
      %whole = arith.cmpi sge, %blen, %need : i64
      scf.if %whole {
        %name = llvm.getelementptr %body[%iesz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @dentry_inval(%parent, %name, %nl) : (i64, !llvm.ptr, i64) -> ()
        func.call @stat_inc(%c2) : (i64) -> ()
      }
    }
    %defit = arith.cmpi sge, %blen, %desz : i64
    %a2 = arith.andi %notif, %isde : i1
    %dode = arith.andi %a2, %defit : i1
    scf.if %dode {
      %parent = layout.load %body, @fuse_notify_delete_out::@parent : !llvm.ptr -> i64
      %child = layout.load %body, @fuse_notify_delete_out::@child : !llvm.ptr -> i64
      %nl32 = layout.load %body, @fuse_notify_delete_out::@namelen : !llvm.ptr -> i32
      %nl = arith.extui %nl32 : i32 to i64
      %need = arith.addi %desz, %nl : i64
      %whole = arith.cmpi sge, %blen, %need : i64
      scf.if %whole {
        %name = llvm.getelementptr %body[%desz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @dentry_inval(%parent, %name, %nl) : (i64, !llvm.ptr, i64) -> ()
        func.call @cache_drop(%child) : (i64) -> ()
        func.call @stat_inc(%c2) : (i64) -> ()
      }
    }
    return
  }

  func.func private @nq_post(%q: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @fs_nbuf : !llvm.ptr
    %sz = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = func.call @vq_post_in(%q, %buf, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Notification queue completion (interrupt context): apply, repost.
  func.func private @nq_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %hl = layout.size @fuse_out_header
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %got = arith.cmpi sge, %len, %hl : i64
    %gq = llvm.mlir.addressof @fs_nq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    // Null: not yet published, removed or a failed probe; the buffer goes
    // (fs_remove clears the caches the notification would touch).
    %null = llvm.mlir.zero : !llvm.ptr
    %gone = llvm.icmp "eq" %q, %null : !llvm.ptr
    scf.if %gone {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    } else {
      scf.if %got {
        func.call @notify_apply(%buf, %len) : (!llvm.ptr, i64) -> ()
      }
      %p = func.call @nq_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return
  }


  //===-- probe ---------------------------------------------------------===//

  func.func @fs_present() -> i1 {
    %m = func.call @max_io() : () -> i64
    %c0 = arith.constant 0 : i64
    %r = arith.cmpi ne, %m, %c0 : i64
    return %r : i1
  }
  func.func @fs_max_write() -> i64 {
    %m = func.call @max_io() : () -> i64
    return %m : i64
  }
  func.func @fs_tag() -> !llvm.ptr {
    %g = llvm.mlir.addressof @fs_tagbuf : !llvm.ptr
    return %g : !llvm.ptr
  }

  // INIT: @fuse_init_in {major 7, minor 38, FUSE_MAP_ALIGNMENT when the
  // window has slots} -> @fuse_init_out.  DAX is enabled (nslots
  // published) when the reply grants FUSE_MAP_ALIGNMENT with an alignment
  // of at most 2 MiB.  Returns max_write or -errno.
  func.func private @init(%slots: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c26 = arith.constant 26 : i64
    %c64 = layout.size @fuse_init_in
    %o64 = layout.size @fuse_init_out
    %c4096 = arith.constant 4096 : i64
    %cap = arith.constant 65536 : i64
    %eproto = arith.constant -71 : i64
    %mapal = layout.constant @FUSE_MAP_ALIGNMENT
    %shift = layout.constant @FS_DAX_SHIFT
    %null = llvm.mlir.zero : !llvm.ptr
    %in = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%o64) : (i64) -> !llvm.ptr
    %maj7 = arith.constant 7 : i32
    %min38 = arith.constant 38 : i32
    layout.store %maj7, %in, @fuse_init_in::@major : i32, !llvm.ptr
    layout.store %min38, %in, @fuse_init_in::@minor : i32, !llvm.ptr
    %want = arith.cmpi ne, %slots, %c0 : i64
    %fl = arith.select %want, %mapal, %c0 : i64
    %fl32 = arith.trunci %fl : i64 to i32
    layout.store %fl32, %in, @fuse_init_in::@flags : i32, !llvm.ptr
    %root = arith.constant 0 : i64
    %rc = func.call @call(%c26, %root, %in, %c64, %null, %c0, %out, %o64) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %rc, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %maj32 = layout.load %out, @fuse_init_out::@major : !llvm.ptr -> i32
      %mw32 = layout.load %out, @fuse_init_out::@max_write : !llvm.ptr -> i32
      %of32 = layout.load %out, @fuse_init_out::@flags : !llvm.ptr -> i32
      %al16 = layout.load %out, @fuse_init_out::@map_alignment : !llvm.ptr -> i16
      %maj = arith.extui %maj32 : i32 to i64
      %mw = arith.extui %mw32 : i32 to i64
      %of = arith.extui %of32 : i32 to i64
      %al = arith.extui %al16 : i16 to i64
      %majok = arith.cmpi eq, %maj, %c7 : i64
      %big = arith.cmpi uge, %mw, %c4096 : i64
      %good = arith.andi %majok, %big : i1
      %m = arith.minui %mw, %cap : i64
      %v = arith.select %good, %m, %eproto : i64
      %gb = arith.andi %of, %mapal : i64
      %granted = arith.cmpi ne, %gb, %c0 : i64
      %alok = arith.cmpi ule, %al, %shift : i64
      %d0 = arith.andi %want, %granted : i1
      %d1 = arith.andi %d0, %alok : i1
      %dax = arith.andi %d1, %good : i1
      scf.if %dax {
        %st = func.call @dax_state() : () -> !llvm.ptr
        %np = layout.addr %st, @fs_dax_state::@nslots : !llvm.ptr
        llvm.store %slots, %np atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      scf.yield %v : i64
    } else {
      scf.yield %rc : i64
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%in) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Maps the DAX window (shared memory region 0) write-back; returns its
  // 2 MiB slots (at most FS_DAX_SLOTS), 0 without one.  The base is
  // recorded; DAX starts only when INIT grants it.
  func.func private @dax_window(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %shmid = layout.constant @VIRTIO_FS_SHMCAP_ID_CACHE
    %wb = layout.constant @MEMTYPE_WB
    %shift = layout.constant @FS_DAX_SHIFT
    %max = layout.constant @FS_DAX_SLOTS
    %null = llvm.mlir.zero : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %lenp : i64, !llvm.ptr
    %win = llvm.call @virtio_shm_map(%dev, %shmid, %wb, %lenp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
    %have = llvm.icmp "ne" %win, %null : !llvm.ptr
    %r = scf.if %have -> (i64) {
      %len = llvm.load %lenp : !llvm.ptr -> i64
      %n0 = arith.shrui %len, %shift : i64
      %n = arith.minui %n0, %max : i64
      %st = func.call @dax_state() : () -> !llvm.ptr
      layout.store %win, %st, @fs_dax_state::@base : !llvm.ptr, !llvm.ptr
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Posts FS_NOTIFY_BUFS notification buffers; 0 or the first error.
  func.func private @nq_fill(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %nb = layout.constant @FS_NOTIFY_BUFS
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @fs_nbuf : !llvm.ptr
    %sz = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %e = scf.for %i = %c0 to %nb step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %buf = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %pe = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        %x = func.call @nq_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %acc1 = arith.select %first, %pe, %acc : i64
      scf.yield %acc1 : i64
    }
    return %e : i64
  }

  // Unpublishes the queues and DAX (later callers get -ENODEV) and drains
  // the callers inside; returns the request queue set it unpublished.
  func.func private @quiesce() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gr = llvm.mlir.addressof @fs_reqs : !llvm.ptr
    %gh = llvm.mlir.addressof @fs_hq : !llvm.ptr
    %gn = llvm.mlir.addressof @fs_nq : !llvm.ptr
    %set = llvm.load %gr atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    llvm.store %null, %gr atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %null, %gh atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %null, %gn atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %gm = llvm.mlir.addressof @fs_maxw : !llvm.ptr
    llvm.store %c0, %gm atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %st = func.call @dax_state() : () -> !llvm.ptr
    %np = layout.addr %st, @fs_dax_state::@nslots : !llvm.ptr
    %n = llvm.load %np atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    llvm.store %c0, %np atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %gu = llvm.mlir.addressof @fs_users : !llvm.ptr
    llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
    // The slot count stays readable for dax_release (no caller is left).
    %gs = llvm.mlir.addressof @fs_dax_gone : !llvm.ptr
    llvm.store %n, %gs {alignment = 8 : i64} : i64, !llvm.ptr
    return %set : !llvm.ptr
  }

  // REMOVEMAPPING of every mapped DAX slot, one request per slot (its
  // node), on `set` (fs_remove, before the device is closed: the host
  // drops the window mappings it set up; on a device already closed the
  // requests fail at once).
  func.func private @dax_release(%set: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c49 = arith.constant 49 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %shift = layout.constant @FS_DAX_SHIFT
    %one = layout.size @fuse_removemapping_one
    %cnt = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %rg = llvm.alloca %one x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %one32 = arith.constant 1 : i32
    llvm.store %one32, %cnt : i32, !llvm.ptr
    %gs = llvm.mlir.addressof @fs_dax_gone : !llvm.ptr
    %n = llvm.load %gs {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @dax_slot(%i) : (i64) -> !llvm.ptr
      %sv = layout.load %s, @fs_dax_slot::@state : !llvm.ptr -> i64
      %rdy = arith.andi %sv, %c1 : i64
      %ready = arith.cmpi ne, %rdy, %c0 : i64
      scf.if %ready {
        %node = layout.load %s, @fs_dax_slot::@node : !llvm.ptr -> i64
        %len = layout.load %s, @fs_dax_slot::@len : !llvm.ptr -> i64
        %moff = arith.shli %i, %shift : i64
        layout.store %moff, %rg, @fuse_removemapping_one::@moffset : i64, !llvm.ptr
        layout.store %len, %rg, @fuse_removemapping_one::@len : i64, !llvm.ptr
        %rc = func.call @call_on(%set, %c49, %node, %cnt, %c4, %rg, %one, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi sge, %rc, %c0 : i64
        scf.if %ok {
          func.call @stat_add(%c4, %c1) : (i64, i64) -> ()
        }
      }
    }
    return
  }

  // Clears the session's tables (DAX slots and window base, nodes,
  // attributes) and frees the request queue set (after virtio_close).
  func.func private @forget_session(%set: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @dax_state() : () -> !llvm.ptr
    %dsz = layout.size @fs_dax_state
    %nsz = layout.size @fs_node_table
    %csz = layout.size @fs_attr_cache
    %gnodes = llvm.mlir.addressof @fs_nodes : !llvm.ptr
    %gcache = llvm.mlir.addressof @fs_cache : !llvm.ptr
    "llvm.intr.memset"(%st, %z8, %dsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%gnodes, %z8, %nsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%gcache, %z8, %csz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %gs = llvm.mlir.addressof @fs_dax_gone : !llvm.ptr
    llvm.store %c0, %gs {alignment = 8 : i64} : i64, !llvm.ptr
    %gnb = llvm.mlir.addressof @fs_nbuf : !llvm.ptr
    llvm.store %c0, %gnb atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %has = llvm.icmp "ne" %set, %null : !llvm.ptr
    scf.if %has {
      llvm.call @free(%set) : (!llvm.ptr) -> ()
    }
    return
  }


  func.func @fs_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c36 = layout.offset @virtio_fs_config::@num_request_queues
    %nbo = layout.offset @virtio_fs_config::@notify_buf_size
    %fnotif = layout.constant @VIRTIO_FS_F_NOTIFICATION
    %minbuf = arith.constant 320 : i64
    %maxbuf = arith.constant 65536 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %nl = arith.constant 10 : i8
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %gr = llvm.mlir.addressof @fs_reqs : !llvm.ptr
    %old = llvm.load %gr atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %fnotif, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %tb = llvm.mlir.addressof @fs_tagbuf : !llvm.ptr
        scf.for %i = %c0 to %c36 step %c1 : i64 {
          %b = llvm.call @virtio_cfg_read8(%dev, %i) : (!llvm.ptr, i64) -> i64
          %b8 = arith.trunci %b : i64 to i8
          %p = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b8, %p : i8, !llvm.ptr
        }
        %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %fb = arith.andi %feat, %fnotif : i64
        %notif = arith.cmpi ne, %fb, %c0 : i64
        %nbs = scf.if %notif -> (i64) {
          %x = llvm.call @virtio_cfg_read32(%dev, %nbo) : (!llvm.ptr, i64) -> i64
          %y = arith.maxui %x, %minbuf : i64
          scf.yield %y : i64
        } else {
          scf.yield %c0 : i64
        }
        %nbbig = arith.cmpi ugt, %nbs, %maxbuf : i64
        %gnb = llvm.mlir.addressof @fs_nbuf : !llvm.ptr
        llvm.store %nbs, %gnb atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %hq = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %nq = scf.if %notif -> (!llvm.ptr) {
          %cb = work.fn_addr @nq_done
          %x = llvm.call @vq_create(%dev, %c1, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %x : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %ni = arith.extui %notif : i1 to i64
        %first = arith.addi %c1, %ni : i64
        %nrq = llvm.call @virtio_cfg_read32(%dev, %c36) : (!llvm.ptr, i64) -> i64
        %set = func.call @vqset_new(%dev, %first, %nrq, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %slots = func.call @dax_window(%dev) : (!llvm.ptr) -> i64
        %h_ok = llvm.icmp "ne" %hq, %null : !llvm.ptr
        %r_ok = llvm.icmp "ne" %set, %null : !llvm.ptr
        %nqnull = llvm.icmp "eq" %nq, %null : !llvm.ptr
        %nqbad = arith.andi %notif, %nqnull : i1
        %nqok = arith.xori %nqbad, %true : i1
        %q0 = arith.andi %h_ok, %r_ok : i1
        %qok = arith.andi %q0, %nqok : i1
        %nbok = arith.xori %nbbig, %true : i1
        %allok = arith.andi %qok, %nbok : i1
        %r3 = scf.if %allok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          %r4 = scf.if %dok -> (i64) {
            %gh = llvm.mlir.addressof @fs_hq : !llvm.ptr
            llvm.store %hq, %gh atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %set, %gr atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %posted = scf.if %notif -> (i64) {
              %x = func.call @nq_fill(%nq) : (!llvm.ptr) -> i64
              %ok = arith.cmpi eq, %x, %c0 : i64
              scf.if %ok {
                %gn = llvm.mlir.addressof @fs_nq : !llvm.ptr
                llvm.store %nq, %gn atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              }
              scf.yield %x : i64
            } else {
              scf.yield %c0 : i64
            }
            %pok = arith.cmpi eq, %posted, %c0 : i64
            %r5 = scf.if %pok -> (i64) {
              %mw = func.call @init(%slots) : (i64) -> i64
              %iok = arith.cmpi sgt, %mw, %c0 : i64
              scf.if %iok {
                %gd = llvm.mlir.addressof @fs_dev : !llvm.ptr
                llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
                %gm = llvm.mlir.addressof @fs_maxw : !llvm.ptr
                llvm.store %mw, %gm atomic release {alignment = 8 : i64} : i64, !llvm.ptr
                %m = llvm.mlir.addressof @fs_ready : !llvm.ptr
                llvm.call @puts(%m) : (!llvm.ptr) -> ()
                llvm.call @puts(%tb) : (!llvm.ptr) -> ()
                llvm.call @putc(%nl) : (i8) -> ()
                %ds = func.call @fs_dax_slots() : () -> i64
                %hasdax = arith.cmpi ne, %ds, %c0 : i64
                scf.if %hasdax {
                  %dm = llvm.mlir.addressof @fs_daxmsg : !llvm.ptr
                  llvm.call @puts(%dm) : (!llvm.ptr) -> ()
                  llvm.call @putu64(%ds) : (i64) -> ()
                  llvm.call @putc(%nl) : (i8) -> ()
                }
              }
              %v = arith.select %iok, %c0, %mw : i64
              scf.yield %v : i64
            } else {
              scf.yield %posted : i64
            }
            scf.yield %r5 : i64
          } else {
            llvm.call @free(%set) : (!llvm.ptr) -> ()
            scf.yield %d : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.if %r_ok {
            llvm.call @free(%set) : (!llvm.ptr) -> ()
          }
          %why = arith.select %nbbig, %einval, %enomem : i64
          scf.yield %why : i64
        }
        // What the set-up published goes as in fs_remove (the set itself
        // was freed above when it was never published).
        %fail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %fail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
          %qs = func.call @quiesce() : () -> !llvm.ptr
          func.call @forget_session(%qs) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        %m = llvm.mlir.addressof @fs_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @fs_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @fs_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      %set = func.call @quiesce() : () -> !llvm.ptr
      func.call @dax_release(%set) : (!llvm.ptr) -> ()
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      func.call @forget_session(%set) : (!llvm.ptr) -> ()
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @fs_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
