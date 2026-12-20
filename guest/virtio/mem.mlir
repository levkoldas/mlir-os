// virtio-mem driver (virtio 1.2 §5.15): a device-managed memory region of
// equally sized blocks that the driver plugs and unplugs on request.
// Negotiated when offered: VIRTIO_MEM_F_ACPI_PXM (0, node_id is the
// region's ACPI proximity domain) and VIRTIO_MEM_F_UNPLUGGED_INACCESSIBLE
// (1, the driver never reads unplugged memory: a block range is mapped
// only after the device acknowledged plugging it and unmapped once it
// acknowledged unplugging it).
//
// One request queue carries {u16 type, u16 pad[3], u64 addr, u16 nb_blocks,
// u16 pad[3]} requests (24 B) answered by {u16 type, u16 pad[3], u16 state}
// (§5.15.6): PLUG 0, UNPLUG 1, UNPLUG_ALL 2, STATE 3; ACK 0, NACK 1, BUSY 2
// (retried, at most 16 attempts), ERROR 3.  The driver keeps a bitmap of
// the blocks it plugged.  vmem_resize moves the plugged size toward the
// device's requested_size (§5.15.5) range by range, as Linux virtio_mem
// plugs ranges of blocks per request: growing plugs each maximal run of
// unplugged blocks it needs with one PLUG of nb_blocks > 1 (§5.15.6.1);
// shrinking claims up to the surplus in plugged blocks from the top,
// offlines them (apply_list) and unplugs each run of emptied blocks with
// one UNPLUG, skipping blocks that cannot be emptied (spec 22.2 "find or
// prepare removable blocks"): O(runs) requests instead of O(blocks).
// Onlining or offlining a range of blocks (vmem_plug, vmem_unplug,
// vmem_resize) runs block after block in the caller (apply_list).  A
// task per block (work.parallel_for, blocking) was built and measured
// against it, and never won: test_vmem_range's range_bench (memio case,
// 256 MiB region, 2 MiB blocks; 4 vCPUs pinned on host CPUs 16-19 under
// SCHED_RR, host load average 38-43; builds with the cutoff at 1 and
// past the region, 6 rotated boots each, best of 3 per range, medians
// over boots, k cycles at 2.19 GHz, inline against parallel): plug of
// k = 1 blocks 362 / 403, 8: 2151 / 2645, 16: 662 / 953, 64: 2189 /
// 2718, 128: 4229 / 5063; unplug 1: 1180 / 1217, 8: 2366 / 10141, 16:
// 1934 / 10539, 64: 6303 / 8522, 128: 12498 / 25502.  Per block that is
// about 15 us for a plug at k = 128 (the device's PLUG, the mapping and
// the onlining together) and 45 us for an unplug, too little to pay for
// forking, waking and joining the tasks that would spread it; unplugs run
// as concurrent tasks were up to 5x slower.
// test_vmem_range checks a range of 64 blocks (state, bitmap edges,
// allocator, every word of its memory) and the range path against
// block-at-a-time plugging, and prints the timings.  The
// operator drives the device with the shell command `mem`
// (apps/cmd_hw.mlir).
//
// Plugged memory belongs to the page allocator (mm/phys.mlir, spec 22.2):
// at probe the usable region is registered as hot-added memory
// (phys_hot_add, node from the SRAT), each plugged block is mapped and
// onlined (phys_online: its pageblocks are MOVABLE, so movable
// allocations take it first and unmovable ones only as a last resort),
// and unplugging first offlines it (phys_offline: refused while it holds
// unmovable or pinned data, after moving movable data such as meshing-pool
// frames out through their relocators).  An unplug that finds a block busy
// drains the per-CPU caches (heap_drain_all: cached free pages count as
// allocated) and tries once more.  Blocks being plugged or unplugged are
// marked changing in the bitmap, so the slow online/offline work runs
// without the driver lock.  Unplugged blocks are unmapped (@request) and
// no descriptor covers them, which is what UNPLUGGED_INACCESSIBLE requires
// of the driver.  Memory
// a previous driver left plugged (a re-bound device keeps its plug state)
// is unplugged at probe with UNPLUG_ALL (Linux: unplug_all_required).
//
// Removal (vmem_remove, through device_remove): API calls are refused
// from the start (the state is unpublished: -ENODEV, vmem_present false)
// and the ones inside are waited for.  While the device is still open a
// plugged block refuses the removal (-EBUSY; its memory would vanish under
// the page allocator: unplug it first).  Once the device is closed under
// the driver (pciehp's surprise removal closes it before device_remove;
// it is FAILED with bus mastering off, so refusing keeps nothing alive)
// the driver is orphaned and fences the memory itself: every plugged
// block is taken back without the device (phys_retire: movable data moves
// out through its relocator); a block whose pages cannot all be freed
// stays retired, keeps its mapping (its remaining allocations stay valid)
// and is logged.  Then the region is unregistered (phys_hot_remove: the
// slot is free for the next device, whatever its region) and unmapped
// (paging_unmap); with retired blocks it stays registered as the leftover
// (@vmem_region) instead, the free blocks unmapped, and the next probe
// first retires the leftover's blocks again and unregisters it, failing
// with -EBUSY while one still holds pages.
//
//   vmem_probe(pci) -> 0|err       bind the first virtio-mem device
//                                  (device_init); -EBUSY for a second one,
//                                  or while a removed device's memory is
//                                  still in use
//   vmem_remove(pci) -> 0|-EBUSY|-ENODEV   unbind the bound device pci
//                                  (device_remove, above): -EBUSY while
//                                  the device is open and a block is
//                                  plugged
//   vmem_present() -> i1
//   vmem_config(k) -> configuration field: 0 block_size, 1 node_id,
//       2 addr, 3 region_size, 4 usable_region_size, 5 plugged_size,
//       6 requested_size (§5.15.4); -ENODEV without a device
//   vmem_plug / vmem_unplug(addr, nb) -> 0|err   -EINVAL for a range
//       outside the usable region or not block-aligned (or, for unplug, not
//       plugged by this driver), -EBUSY for a device still BUSY, -ENOSPC
//       when the device NACKs, -EIO on ERROR
//   vmem_unplug_all() -> 0|err
//   vmem_state(addr, nb) -> 0 plugged, 1 unplugged, 2 mixed | err
//   vmem_resize() -> 0|err          plug/unplug toward requested_size;
//                                   -EBUSY when it was not reached
//
// State, requests and configuration space: guest/layout/vmem.mlir.
module {
  llvm.mlir.global internal @vmem() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal constant @vmem_msg("vmem: ready, blocks \00")
  llvm.mlir.global internal constant @vmem_fail("vmem: setup failed\0A\00")
  llvm.mlir.global internal constant @vmem_gone("vmem: removed\0A\00")
  llvm.mlir.global internal constant @vmem_orphan("vmem: device gone with memory plugged, taking it back\0A\00")
  llvm.mlir.global internal constant @vmem_kept("vmem: block \00")
  llvm.mlir.global internal constant @vmem_kept2(" kept reserved, pages in use\0A\00")
  llvm.mlir.global internal constant @vmem_held("vmem: memory of a removed device still in use\0A\00")
  llvm.mlir.global internal constant @vmem_reg("vmem: region kept registered, error \00")
  llvm.mlir.global internal @vmem_users(0 : i64) {alignment = 8 : i64} : i64
  // The leftover: a region a removal left registered with phys_hot_add
  // {base, bytes, block size} because blocks of it stayed retired (bytes 0:
  // none); the next probe releases it first.
  llvm.mlir.global internal @vmem_region(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @paging_map(i64, i64, i64) -> i64
  llvm.func @paging_unmap(i64, i64) -> i64
  llvm.func @phys_hot_add(i64, i64, i64, i64) -> i64
  llvm.func @phys_hot_remove(i64) -> i64
  llvm.func @phys_online(i64) -> i64
  llvm.func @phys_offline(i64) -> i64
  llvm.func @phys_retire(i64) -> i64
  llvm.func @phys_node_of(i64) -> i64
  llvm.func @puthex(i64)
  llvm.func @heap_drain_all()
  llvm.func @sched_may_block() -> i1
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @virtio_failed(!llvm.ptr) -> i1
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @free(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read16(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read64(!llvm.ptr, i64) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @virtio_status_errno(i64, !llvm.ptr, i64) -> i64
  // PLUG / UNPLUG response type (ACK, NACK, BUSY, ERROR) -> 0 / errno.
  llvm.mlir.global internal constant @vmem_ack_errnos(dense<[0, -28, 0, -5]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>

  func.func private @state() -> !llvm.ptr {
    %g = llvm.mlir.addressof @vmem : !llvm.ptr
    %s = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }
  // An API call enters (io/drvusers.mlir drv_enter, before it loads the
  // state: either it sees no state or vmem_remove sees it inside) and
  // exits (drv_exit) before it returns; vmem_remove frees the state once
  // none is inside (drv_drain).
  func.func private @enter() -> !llvm.ptr {
    %gu = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @vmem : !llvm.ptr
    %s = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }
  func.func private @lock(%s: !llvm.ptr) {
    %l = layout.addr %s, @vmem_state::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @unlock(%s: !llvm.ptr) {
    %l = layout.addr %s, @vmem_state::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  // Plugged flag of block i.
  func.func private @bit(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %b = layout.load %s, @vmem_state::@bitmap : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @plugged(%s: !llvm.ptr, %i: i64) -> i1 {
    %one = arith.constant 1 : i8
    %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i8
    %r = arith.cmpi eq, %v, %one : i8
    return %r : i1
  }
  // Blocks [first, first + nb) all in bitmap state v.
  func.func private @all_in(%s: !llvm.ptr, %first: i64, %nb: i64, %v: i8) -> i1 {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %end = arith.addi %first, %nb : i64
    %all = scf.for %i = %first to %end step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %p : !llvm.ptr -> i8
      %e = arith.cmpi eq, %x, %v : i8
      %a = arith.andi %acc, %e : i1
      scf.yield %a : i1
    }
    return %all : i1
  }
  // Address of block i.
  func.func private @block_addr(%s: !llvm.ptr, %i: i64) -> i64 {
    %bs = layout.load %s, @vmem_state::@block_size : !llvm.ptr -> i64
    %base = layout.load %s, @vmem_state::@addr : !llvm.ptr -> i64
    %o = arith.muli %i, %bs : i64
    %a = arith.addi %base, %o : i64
    return %a : i64
  }
  // Onlines (`online`) or offlines (offline_block) the blocks of `list`, n
  // entries {block index, result}, storing each result, one after another
  // in the caller (header: tasks per block measured slower).
  func.func private @apply_list(%s: !llvm.ptr, %list: !llvm.ptr, %n: i64, %online: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k = arith.muli %i, %c2 : i64
      %bp = llvm.getelementptr %list[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rp = llvm.getelementptr %bp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %blk = llvm.load %bp : !llvm.ptr -> i64
      %a = func.call @block_addr(%s, %blk) : (!llvm.ptr, i64) -> i64
      %x = scf.if %online -> (i64) {
        %o = llvm.call @phys_online(%a) : (i64) -> i64
        scf.yield %o : i64
      } else {
        %o = func.call @offline_block(%a) : (i64) -> i64
        scf.yield %o : i64
      }
      llvm.store %x, %rp : i64, !llvm.ptr
    }
    return
  }
  // The first nonzero result of list's n entries, 0 when all succeeded.
  func.func private @list_error(%list: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k0 = arith.muli %i, %c2 : i64
      %k = arith.addi %k0, %c1 : i64
      %rp = llvm.getelementptr %list[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %rp : !llvm.ptr -> i64
      %first = arith.cmpi eq, %acc, %c0 : i64
      %v = arith.select %first, %x, %acc : i64
      scf.yield %v : i64
    }
    return %e : i64
  }
  // Keeps the entries of list whose result is `ok` (0) or not, in order,
  // at its front; returns how many.
  func.func private @list_keep(%list: !llvm.ptr, %n: i64, %ok: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%j = %c0) -> (i64) : i64 {
      %k = arith.muli %i, %c2 : i64
      %bp = llvm.getelementptr %list[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rp = llvm.getelementptr %bp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %b = llvm.load %bp : !llvm.ptr -> i64
      %x = llvm.load %rp : !llvm.ptr -> i64
      %z = arith.cmpi eq, %x, %c0 : i64
      %keep = arith.cmpi eq, %z, %ok : i1
      %j1 = scf.if %keep -> (i64) {
        %kj = arith.muli %j, %c2 : i64
        %dp = llvm.getelementptr %list[%kj] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dr = llvm.getelementptr %dp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %b, %dp : i64, !llvm.ptr
        llvm.store %x, %dr : i64, !llvm.ptr
        %n1 = arith.addi %j, %c1 : i64
        scf.yield %n1 : i64
      } else {
        scf.yield %j : i64
      }
      scf.yield %j1 : i64
    }
    return %m : i64
  }
  // A list of the blocks [first, first + nb) (free with free), or null.
  func.func private @range_list(%first: i64, %nb: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %bytes = arith.muli %nb, %c16 : i64
    %l = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %l, %z : !llvm.ptr
    scf.if %ok {
      scf.for %i = %c0 to %nb step %c1 : i64 {
        %k = arith.muli %i, %c2 : i64
        %bp = llvm.getelementptr %l[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %b = arith.addi %first, %i : i64
        llvm.store %b, %bp : i64, !llvm.ptr
      }
    }
    return %l : !llvm.ptr
  }
  // Onlines (`online`) or offlines blocks [first, first + nb) (hot mode,
  // apply_list); when one fails the others are turned back and the first
  // error returned.
  func.func private @change_range(%s: !llvm.ptr, %first: i64, %nb: i64, %online: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %hot = layout.load %s, @vmem_state::@hot : !llvm.ptr -> i64
    %on = arith.cmpi ne, %hot, %c0 : i64
    %r = scf.if %on -> (i64) {
      %l = func.call @range_list(%first, %nb) : (i64, i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %oom = llvm.icmp "eq" %l, %z : !llvm.ptr
      %rr = scf.if %oom -> (i64) {
        scf.yield %enomem : i64
      } else {
        func.call @apply_list(%s, %l, %nb, %online) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
        %e = func.call @list_error(%l, %nb) : (!llvm.ptr, i64) -> i64
        %failed = arith.cmpi ne, %e, %c0 : i64
        scf.if %failed {
          %done = func.call @list_keep(%l, %nb, %true) : (!llvm.ptr, i64, i1) -> i64
          %back = arith.xori %online, %true : i1
          func.call @apply_list(%s, %l, %done, %back) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
        }
        llvm.call @free(%l) : (!llvm.ptr) -> ()
        scf.yield %e : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func private @online_range(%s: !llvm.ptr, %first: i64, %nb: i64) -> i64 {
    %t = arith.constant true
    %r = func.call @change_range(%s, %first, %nb, %t) : (!llvm.ptr, i64, i64, i1) -> i64
    return %r : i64
  }
  // Offlines one block, draining the per-CPU caches and retrying once
  // when it is busy and the caller may block.
  func.func private @offline_block(%a: i64) -> i64 {
    %ebusy = arith.constant -16 : i64
    %x = llvm.call @phys_offline(%a) : (i64) -> i64
    %busy = arith.cmpi eq, %x, %ebusy : i64
    %may = llvm.call @sched_may_block() : () -> i1
    %retry = arith.andi %busy, %may : i1
    %r = scf.if %retry -> (i64) {
      llvm.call @heap_drain_all() : () -> ()
      %y = llvm.call @phys_offline(%a) : (i64) -> i64
      scf.yield %y : i64
    } else {
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @offline_range(%s: !llvm.ptr, %first: i64, %nb: i64) -> i64 {
    %f = arith.constant false
    %r = func.call @change_range(%s, %first, %nb, %f) : (!llvm.ptr, i64, i64, i1) -> i64
    return %r : i64
  }
  // Block index range [first, first + nb) of [addr, addr + nb blocks), or
  // first = -1 when it is not block-aligned or leaves the usable region.
  func.func private @blocks_of(%s: !llvm.ptr, %addr: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %bs = layout.load %s, @vmem_state::@block_size : !llvm.ptr -> i64
    %base = layout.load %s, @vmem_state::@addr : !llvm.ptr -> i64
    %n = layout.load %s, @vmem_state::@nblocks : !llvm.ptr -> i64
    %below = arith.cmpi ult, %addr, %base : i64
    %off = arith.subi %addr, %base : i64
    %bm1 = arith.subi %bs, %c1 : i64
    %mis0 = arith.andi %off, %bm1 : i64
    %mis = arith.cmpi ne, %mis0, %c0 : i64
    %first = arith.divui %off, %bs : i64
    %end = arith.addi %first, %nb : i64
    %past = arith.cmpi ugt, %end, %n : i64
    %zero = arith.cmpi eq, %nb, %c0 : i64
    %b0 = arith.ori %below, %mis : i1
    %b1 = arith.ori %b0, %past : i1
    %bad = arith.ori %b1, %zero : i1
    %r = arith.select %bad, %m1, %first : i64
    return %r : i64
  }

  //===-- requests ------------------------------------------------------===//

  // One attempt: the response type (0..3), -EIO for a malformed response,
  // or the vq_request error.
  func.func private @request_once(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %eio = arith.constant -5 : i64
    %ff = arith.constant -1 : i8
    %q = layout.load %s, @vmem_state::@q : !llvm.ptr -> !llvm.ptr
    %req = layout.load %s, @vmem_state::@req : !llvm.ptr -> !llvm.ptr
    %resp = layout.load %s, @vmem_state::@resp : !llvm.ptr -> !llvm.ptr
    %resplen = layout.size @vmem_resp
    %reqlen = layout.size @vmem_req
    %fill = llvm.call @memset(%resp, %ff, %resplen) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %timeout = arith.constant 1000000000 : i64
    %used = func.call @vq_request(%q, %req, %reqlen, %resp, %resplen, %c10, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %failed = arith.cmpi slt, %used, %c0 : i64
    %lenok = arith.cmpi ule, %used, %resplen : i64
    %t16 = layout.load %resp, @vmem_resp::@type : !llvm.ptr -> i16
    %t = arith.extui %t16 : i16 to i64
    %tok = arith.cmpi ule, %t, %c3 : i64
    %good = arith.andi %lenok, %tok : i1
    %chk = arith.select %good, %t, %eio : i64
    %r = arith.select %failed, %used, %chk : i64
    return %r : i64
  }

  // Builds and issues a request (lock held); retries while the device
  // answers BUSY.  Returns the response type or an errno.  An acknowledged
  // UNPLUG unmaps its blocks and an acknowledged UNPLUG_ALL the usable
  // region (paging_unmap, every CPU's TLB flushed): unplugged memory is
  // never mapped, so no access, speculative ones included, can reach it
  // (VIRTIO_MEM_F_UNPLUGGED_INACCESSIBLE, virtio 1.2 §5.15.6.2; Linux
  // removes the direct map of removed memory, arch_remove_memory).
  func.func private @request(%s: !llvm.ptr, %type: i64, %addr: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %z8 = arith.constant 0 : i8
    %ebusy = arith.constant -16 : i64
    %req = layout.load %s, @vmem_state::@req : !llvm.ptr -> !llvm.ptr
    %reqlen = layout.size @vmem_req
    %z = llvm.call @memset(%req, %z8, %reqlen) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t16 = arith.trunci %type : i64 to i16
    layout.store %t16, %req, @vmem_req::@type : i16, !llvm.ptr
    layout.store %addr, %req, @vmem_req::@addr : i64, !llvm.ptr
    %n16 = arith.trunci %nb : i64 to i16
    layout.store %n16, %req, @vmem_req::@nb_blocks : i16, !llvm.ptr
    %res:2 = scf.while (%n = %c0, %last = %c2) : (i64, i64) -> (i64, i64) {
      %busy = arith.cmpi eq, %last, %c2 : i64
      %more = arith.cmpi ult, %n, %c16 : i64
      %go = arith.andi %busy, %more : i1
      scf.condition(%go) %n, %last : i64, i64
    } do {
    ^bb0(%i: i64, %prev: i64):
      %v = func.call @request_once(%s) : (!llvm.ptr) -> i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %v : i64, i64
    }
    %stillbusy = arith.cmpi eq, %res#1, %c2 : i64
    %r = arith.select %stillbusy, %ebusy, %res#1 : i64
    layout.store %r, %s, @vmem_state::@last : i64, !llvm.ptr
    %acked = arith.cmpi eq, %r, %c0 : i64
    %one = arith.cmpi eq, %type, %c1 : i64
    %all = arith.cmpi eq, %type, %c2 : i64
    %unplug = arith.ori %one, %all : i1
    %gone = arith.andi %acked, %unplug : i1
    scf.if %gone {
      %bs = layout.load %s, @vmem_state::@block_size : !llvm.ptr -> i64
      %base = layout.load %s, @vmem_state::@addr : !llvm.ptr -> i64
      %usable = layout.load %s, @vmem_state::@usable : !llvm.ptr -> i64
      %blen = arith.muli %nb, %bs : i64
      %ua = arith.select %all, %base, %addr : i64
      %ul = arith.select %all, %usable, %blen : i64
      %u = llvm.call @paging_unmap(%ua, %ul) : (i64, i64) -> i64
    }
    return %r : i64
  }

  // Response type -> 0 / errno for PLUG and UNPLUG requests.
  func.func private @ack_errno(%t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = arith.constant 4 : i64
    %neg = arith.cmpi slt, %t, %c0 : i64
    %tab = llvm.mlir.addressof @vmem_ack_errnos : !llvm.ptr
    %e = func.call @virtio_status_errno(%t, %tab, %n) : (i64, !llvm.ptr, i64) -> i64
    %v = arith.select %neg, %t, %e : i64
    return %v : i64
  }

  func.func private @mark(%s: !llvm.ptr, %first: i64, %nb: i64, %v: i8) {
    %c1 = arith.constant 1 : i64
    %end = arith.addi %first, %nb : i64
    scf.for %i = %first to %end step %c1 : i64 {
      %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %p : i8, !llvm.ptr
    }
    return
  }

  //===-- API -----------------------------------------------------------===//

  func.func @vmem_present() -> i1 {
    %s = func.call @enter() : () -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    %true = arith.constant true
    %r = arith.xori %n, %true : i1
    %vmu1 = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_exit(%vmu1) : (!llvm.ptr) -> ()
    return %r : i1
  }

  func.func @vmem_config(%k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %s = func.call @enter() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %none_z : !llvm.ptr
    %bad = arith.cmpi ugt, %k, %c6 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %rr = scf.if %bad -> (i64) {
        scf.yield %einval : i64
      } else {
        %dev = layout.load %s, @vmem_state::@dev : !llvm.ptr -> !llvm.ptr
        %ki = arith.index_cast %k : i64 to index
        %off = scf.index_switch %ki -> i64
        case 0 {
          %o = layout.offset @vmem_cfg::@block_size
          scf.yield %o : i64
        }
        case 1 {
          %o = layout.offset @vmem_cfg::@node_id
          scf.yield %o : i64
        }
        case 2 {
          %o = layout.offset @vmem_cfg::@addr
          scf.yield %o : i64
        }
        case 3 {
          %o = layout.offset @vmem_cfg::@region_size
          scf.yield %o : i64
        }
        case 4 {
          %o = layout.offset @vmem_cfg::@usable_region_size
          scf.yield %o : i64
        }
        case 5 {
          %o = layout.offset @vmem_cfg::@plugged_size
          scf.yield %o : i64
        }
        default {
          %o = layout.offset @vmem_cfg::@requested_size
          scf.yield %o : i64
        }
        %isnode = arith.cmpi eq, %k, %c1 : i64
        %v = scf.if %isnode -> (i64) {
          %x = llvm.call @virtio_cfg_read16(%dev, %off) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @virtio_cfg_read64(%dev, %off) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %v : i64
      }
      scf.yield %rr : i64
    }
    %vmu2 = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_exit(%vmu2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Plugs [addr, addr + nb blocks): the device's PLUG, then the blocks
  // are mapped and onlined (hot mode); an online failure unplugs them
  // again.
  func.func @vmem_plug(%addr: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %one8 = arith.constant 1 : i8
    %two8 = arith.constant 2 : i8
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %s = func.call @enter() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %first = func.call @blocks_of(%s, %addr, %nb) : (!llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi slt, %first, %c0 : i64
      %false = arith.constant false
      %pre:2 = scf.if %bad -> (i64, i1) {
        scf.yield %einval, %false : i64, i1
      } else {
        %free = func.call @all_in(%s, %first, %nb, %z8) : (!llvm.ptr, i64, i64, i8) -> i1
        %e:2 = scf.if %free -> (i64, i1) {
          %t = func.call @request(%s, %c0, %addr, %nb) : (!llvm.ptr, i64, i64, i64) -> i64
          %ea = func.call @ack_errno(%t) : (i64) -> i64
          %ok = arith.cmpi eq, %ea, %c0 : i64
          %em = scf.if %ok -> (i64) {
            %bs = layout.load %s, @vmem_state::@block_size : !llvm.ptr -> i64
            %len = arith.muli %bs, %nb : i64
            %wb = layout.constant @MEMTYPE_WB
            %m = llvm.call @paging_map(%addr, %len, %wb) : (i64, i64, i64) -> i64
            %mok = arith.cmpi eq, %m, %c0 : i64
            %v = arith.select %mok, %c0, %enomem : i64
            scf.yield %v : i64
          } else {
            scf.yield %ea : i64
          }
          // Plugged (mapped or not): changing until onlined.
          scf.if %ok {
            func.call @mark(%s, %first, %nb, %two8) : (!llvm.ptr, i64, i64, i8) -> ()
          }
          scf.yield %em, %ok : i64, i1
        } else {
          scf.yield %einval, %false : i64, i1
        }
        scf.yield %e#0, %e#1 : i64, i1
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      // Online without the lock; an error gives the blocks back.
      %res = scf.if %pre#1 -> (i64) {
        %pre_ok = arith.cmpi eq, %pre#0, %c0 : i64
        %on = scf.if %pre_ok -> (i64) {
          %o = func.call @online_range(%s, %first, %nb) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %o : i64
        } else {
          scf.yield %pre#0 : i64
        }
        %good = arith.cmpi eq, %on, %c0 : i64
        func.call @lock(%s) : (!llvm.ptr) -> ()
        scf.if %good {
          func.call @mark(%s, %first, %nb, %one8) : (!llvm.ptr, i64, i64, i8) -> ()
        } else {
          %t = func.call @request(%s, %c1, %addr, %nb) : (!llvm.ptr, i64, i64, i64) -> i64
          %eu = func.call @ack_errno(%t) : (i64) -> i64
          %back = arith.cmpi eq, %eu, %c0 : i64
          %st = arith.select %back, %z8, %one8 : i8
          func.call @mark(%s, %first, %nb, %st) : (!llvm.ptr, i64, i64, i8) -> ()
        }
        func.call @unlock(%s) : (!llvm.ptr) -> ()
        scf.yield %on : i64
      } else {
        scf.yield %pre#0 : i64
      }
      scf.yield %res : i64
    }
    %vmu3 = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_exit(%vmu3) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Unplugs [addr, addr + nb blocks), all plugged by this driver: the
  // blocks are offlined first (-EBUSY when one cannot be emptied; nothing
  // changes then), then the device's UNPLUG; a device error onlines them
  // again.
  func.func @vmem_unplug(%addr: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %one8 = arith.constant 1 : i8
    %two8 = arith.constant 2 : i8
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %s = func.call @enter() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %first = func.call @blocks_of(%s, %addr, %nb) : (!llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi slt, %first, %c0 : i64
      %claim = scf.if %bad -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %all = func.call @all_in(%s, %first, %nb, %one8) : (!llvm.ptr, i64, i64, i8) -> i1
        scf.if %all {
          func.call @mark(%s, %first, %nb, %two8) : (!llvm.ptr, i64, i64, i8) -> ()
        }
        scf.yield %all : i1
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      %res = scf.if %claim -> (i64) {
        %off = func.call @offline_range(%s, %first, %nb) : (!llvm.ptr, i64, i64) -> i64
        %offok = arith.cmpi eq, %off, %c0 : i64
        func.call @lock(%s) : (!llvm.ptr) -> ()
        %e = scf.if %offok -> (i64) {
          %t = func.call @request(%s, %c1, %addr, %nb) : (!llvm.ptr, i64, i64, i64) -> i64
          %eu = func.call @ack_errno(%t) : (i64) -> i64
          scf.yield %eu : i64
        } else {
          scf.yield %off : i64
        }
        %gone = arith.cmpi eq, %e, %c0 : i64
        %st = arith.select %gone, %z8, %one8 : i8
        func.call @mark(%s, %first, %nb, %st) : (!llvm.ptr, i64, i64, i8) -> ()
        func.call @unlock(%s) : (!llvm.ptr) -> ()
        // The device kept them: back online.
        %t2 = arith.constant true
        %keep = arith.xori %gone, %t2 : i1
        %back = arith.andi %offok, %keep : i1
        scf.if %back {
          %o = func.call @online_range(%s, %first, %nb) : (!llvm.ptr, i64, i64) -> i64
        }
        scf.yield %e : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %res : i64
    }
    %vmu4 = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_exit(%vmu4) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // UNPLUG_ALL after offlining every plugged block (-EBUSY, nothing
  // changed, when one cannot be emptied).
  func.func @vmem_unplug_all() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z8 = arith.constant 0 : i8
    %one8 = arith.constant 1 : i8
    %two8 = arith.constant 2 : i8
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %s = func.call @enter() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %n = layout.load %s, @vmem_state::@nblocks : !llvm.ptr -> i64
      // Claim every plugged block (changing), refuse while one is changing.
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %quiet = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
        %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %p : !llvm.ptr -> i8
        %ch = arith.cmpi eq, %v, %two8 : i8
        %a = arith.select %ch, %c0, %acc : i64
        scf.yield %a : i64
      }
      %go = arith.cmpi ne, %quiet, %c0 : i64
      scf.if %go {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %pl = func.call @plugged(%s, %i) : (!llvm.ptr, i64) -> i1
          scf.if %pl {
            %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %two8, %p : i8, !llvm.ptr
          }
        }
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      %res = scf.if %go -> (i64) {
        // Offline the claimed blocks; on a failure re-online those done.
        %done:2 = scf.while (%i = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ult, %i, %n : i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          %g = arith.andi %more, %ok : i1
          scf.condition(%g) %i, %e : i64, i64
        } do {
        ^bb0(%i: i64, %e: i64):
          %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = llvm.load %p : !llvm.ptr -> i8
          %mine = arith.cmpi eq, %v, %two8 : i8
          %x = scf.if %mine -> (i64) {
            %hot = layout.load %s, @vmem_state::@hot : !llvm.ptr -> i64
            %on = arith.cmpi ne, %hot, %c0 : i64
            %y = scf.if %on -> (i64) {
              %a = func.call @block_addr(%s, %i) : (!llvm.ptr, i64) -> i64
              %o = func.call @offline_block(%a) : (i64) -> i64
              scf.yield %o : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %y : i64
          } else {
            scf.yield %c0 : i64
          }
          %i1 = arith.addi %i, %c1 : i64
          scf.yield %i1, %x : i64, i64
        }
        %offok = arith.cmpi eq, %done#1, %c0 : i64
        func.call @lock(%s) : (!llvm.ptr) -> ()
        %e = scf.if %offok -> (i64) {
          %t = func.call @request(%s, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          %ea = func.call @ack_errno(%t) : (i64) -> i64
          scf.yield %ea : i64
        } else {
          scf.yield %done#1 : i64
        }
        %gone = arith.cmpi eq, %e, %c0 : i64
        // Blocks offlined before a failure (or all, when the device
        // refused) go back online.
        %limit = scf.if %offok -> (i64) {
          scf.yield %n : i64
        } else {
          %l = arith.subi %done#0, %c1 : i64
          scf.yield %l : i64
        }
        scf.for %i = %c0 to %n step %c1 : i64 {
          %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = llvm.load %p : !llvm.ptr -> i8
          %mine = arith.cmpi eq, %v, %two8 : i8
          scf.if %mine {
            %st = arith.select %gone, %z8, %one8 : i8
            llvm.store %st, %p : i8, !llvm.ptr
          }
        }
        func.call @unlock(%s) : (!llvm.ptr) -> ()
        scf.if %gone {
        } else {
          %hot = layout.load %s, @vmem_state::@hot : !llvm.ptr -> i64
          %on = arith.cmpi ne, %hot, %c0 : i64
          scf.if %on {
            scf.for %i = %c0 to %limit step %c1 : i64 {
              %pl = func.call @plugged(%s, %i) : (!llvm.ptr, i64) -> i1
              scf.if %pl {
                %a = func.call @block_addr(%s, %i) : (!llvm.ptr, i64) -> i64
                %o = llvm.call @phys_online(%a) : (i64) -> i64
              }
            }
          }
        }
        scf.yield %e : i64
      } else {
        scf.yield %ebusy : i64
      }
      scf.yield %res : i64
    }
    %vmu5 = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_exit(%vmu5) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // STATE (§5.15.6.4): 0 plugged, 1 unplugged, 2 mixed.
  func.func @vmem_state(%addr: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %s = func.call @enter() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %first = func.call @blocks_of(%s, %addr, %nb) : (!llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi slt, %first, %c0 : i64
      %rr = scf.if %bad -> (i64) {
        scf.yield %einval : i64
      } else {
        %t = func.call @request(%s, %c3, %addr, %nb) : (!llvm.ptr, i64, i64, i64) -> i64
        %ack = arith.cmpi eq, %t, %c0 : i64
        %res = scf.if %ack -> (i64) {
          %resp = layout.load %s, @vmem_state::@resp : !llvm.ptr -> !llvm.ptr
          %s16 = layout.load %resp, @vmem_resp::@state : !llvm.ptr -> i16
          %sv = arith.extui %s16 : i16 to i64
          scf.yield %sv : i64
        } else {
          %e = func.call @ack_errno(%t) : (i64) -> i64
          %eio = arith.constant -5 : i64
          %z = arith.cmpi eq, %e, %c0 : i64
          %v = arith.select %z, %eio, %e : i64
          scf.yield %v : i64
        }
        scf.yield %res : i64
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      scf.yield %rr : i64
    }
    %vmu6 = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_exit(%vmu6) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Growing step of vmem_resize: the lowest run of unplugged blocks, at
  // most `need` long, plugged with one request (nb_blocks > 1, §5.15.6.1)
  // and onlined in parallel (vmem_plug).  0, 1 when no block is unplugged,
  // or vmem_plug's error.
  func.func private @grow_step(%s: !llvm.ptr, %need: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %n = layout.load %s, @vmem_state::@nblocks : !llvm.ptr -> i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %first = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %n : i64
      %busy = scf.if %more -> (i1) {
        %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %p : !llvm.ptr -> i8
        %u = arith.cmpi ne, %v, %z8 : i8
        scf.yield %u : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%busy) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %len = scf.while (%k = %c0) : (i64) -> i64 {
      %b = arith.addi %first, %k : i64
      %in = arith.cmpi ult, %b, %n : i64
      %room = arith.cmpi ult, %k, %need : i64
      %go0 = arith.andi %in, %room : i1
      %go = scf.if %go0 -> (i1) {
        %p = func.call @bit(%s, %b) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %p : !llvm.ptr -> i8
        %u = arith.cmpi eq, %v, %z8 : i8
        scf.yield %u : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    %none = arith.cmpi eq, %len, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c1 : i64
    } else {
      %a = func.call @block_addr(%s, %first) : (!llvm.ptr, i64) -> i64
      %x = func.call @vmem_plug(%a, %len) : (i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Shrinking step of vmem_resize: up to `need` plugged blocks below `top`,
  // highest first, are claimed (changing), offlined (apply_list), and
  // every run of consecutive emptied blocks is unplugged
  // with one request; a block that cannot be emptied (-EBUSY) stays
  // plugged and is skipped, a run the device keeps goes back online.
  // Returns (blocks unplugged, the lowest block scanned: the next top, 0
  // once every block was scanned, error: a device error or an offline
  // error other than -EBUSY, else 0).
  func.func private @shrink_step(%s: !llvm.ptr, %need: i64, %top: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %z8 = arith.constant 0 : i8
    %one8 = arith.constant 1 : i8
    %two8 = arith.constant 2 : i8
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %false = arith.constant false
    %bytes = arith.muli %need, %c16 : i64
    %l = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %oom = llvm.icmp "eq" %l, %z : !llvm.ptr
    %r:3 = scf.if %oom -> (i64, i64, i64) {
      scf.yield %c0, %top, %enomem : i64, i64, i64
    } else {
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %scan:2 = scf.while (%t = %top, %k = %c0) : (i64, i64) -> (i64, i64) {
        %left = arith.cmpi ugt, %t, %c0 : i64
        %room = arith.cmpi ult, %k, %need : i64
        %go = arith.andi %left, %room : i1
        scf.condition(%go) %t, %k : i64, i64
      } do {
      ^bb0(%t: i64, %k: i64):
        %b = arith.subi %t, %c1 : i64
        %p = func.call @bit(%s, %b) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %p : !llvm.ptr -> i8
        %pl = arith.cmpi eq, %v, %one8 : i8
        %k1 = scf.if %pl -> (i64) {
          llvm.store %two8, %p : i8, !llvm.ptr
          %e = arith.muli %k, %c2 : i64
          %bp = llvm.getelementptr %l[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %rp = llvm.getelementptr %bp[1] : (!llvm.ptr) -> !llvm.ptr, i64
          llvm.store %b, %bp : i64, !llvm.ptr
          llvm.store %c0, %rp : i64, !llvm.ptr
          %kk = arith.addi %k, %c1 : i64
          scf.yield %kk : i64
        } else {
          scf.yield %k : i64
        }
        scf.yield %b, %k1 : i64, i64
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      %cnt = arith.addi %scan#1, %c0 : i64
      %hot = layout.load %s, @vmem_state::@hot : !llvm.ptr -> i64
      %ishot = arith.cmpi ne, %hot, %c0 : i64
      scf.if %ishot {
        func.call @apply_list(%s, %l, %cnt, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      }
      // Runs of emptied blocks (descending, consecutive) -> UNPLUG.  The
      // results are rewritten: 0 for a block to put back online (its
      // run's UNPLUG failed), 1 for an unplugged one; failed offlines keep
      // their error.
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %w:3 = scf.while (%j = %c0, %done = %c0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ult, %j, %cnt : i64
        scf.condition(%more) %j, %done, %err : i64, i64, i64
      } do {
      ^bb0(%j: i64, %done: i64, %err: i64):
        %e = arith.muli %j, %c2 : i64
        %bp = llvm.getelementptr %l[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %rp = llvm.getelementptr %bp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %b0 = llvm.load %bp : !llvm.ptr -> i64
        %x0 = llvm.load %rp : !llvm.ptr -> i64
        %ok = arith.cmpi eq, %x0, %c0 : i64
        %step:3 = scf.if %ok -> (i64, i64, i64) {
          // The run: entries j .. j + len - 1, blocks b0, b0 - 1, ...
          %len = scf.while (%m = %c1) : (i64) -> i64 {
            %jm = arith.addi %j, %m : i64
            %in = arith.cmpi ult, %jm, %cnt : i64
            %go = scf.if %in -> (i1) {
              %em = arith.muli %jm, %c2 : i64
              %bpm = llvm.getelementptr %l[%em] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %rpm = llvm.getelementptr %bpm[1] : (!llvm.ptr) -> !llvm.ptr, i64
              %bm = llvm.load %bpm : !llvm.ptr -> i64
              %xm = llvm.load %rpm : !llvm.ptr -> i64
              %okm = arith.cmpi eq, %xm, %c0 : i64
              %want = arith.subi %b0, %m : i64
              %next = arith.cmpi eq, %bm, %want : i64
              %g = arith.andi %okm, %next : i1
              scf.yield %g : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%go) %m : i64
          } do {
          ^bb0(%m: i64):
            %m1 = arith.addi %m, %c1 : i64
            scf.yield %m1 : i64
          }
          %lm1 = arith.subi %len, %c1 : i64
          %low = arith.subi %b0, %lm1 : i64
          %a = func.call @block_addr(%s, %low) : (!llvm.ptr, i64) -> i64
          %t = func.call @request(%s, %c1, %a, %len) : (!llvm.ptr, i64, i64, i64) -> i64
          %eu = func.call @ack_errno(%t) : (i64) -> i64
          %gone = arith.cmpi eq, %eu, %c0 : i64
          %st = arith.select %gone, %z8, %one8 : i8
          func.call @mark(%s, %low, %len, %st) : (!llvm.ptr, i64, i64, i8) -> ()
          %res = arith.select %gone, %c1, %c0 : i64
          %jend = arith.addi %j, %len : i64
          scf.for %q = %j to %jend step %c1 : i64 {
            %eq = arith.muli %q, %c2 : i64
            %bq = llvm.getelementptr %l[%eq] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %rq = llvm.getelementptr %bq[1] : (!llvm.ptr) -> !llvm.ptr, i64
            llvm.store %res, %rq : i64, !llvm.ptr
          }
          %d1 = arith.addi %done, %len : i64
          %d = arith.select %gone, %d1, %done : i64
          %first = arith.cmpi eq, %err, %c0 : i64
          %e1 = arith.select %first, %eu, %err : i64
          scf.yield %jend, %d, %e1 : i64, i64, i64
        } else {
          // Not emptied: stays plugged; -EBUSY only skips it.
          %p = func.call @bit(%s, %b0) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %one8, %p : i8, !llvm.ptr
          %busy = arith.cmpi eq, %x0, %ebusy : i64
          %first = arith.cmpi eq, %err, %c0 : i64
          %bad = arith.xori %busy, %true : i1
          %take = arith.andi %first, %bad : i1
          %e1 = arith.select %take, %x0, %err : i64
          %j1 = arith.addi %j, %c1 : i64
          scf.yield %j1, %done, %e1 : i64, i64, i64
        }
        scf.yield %step#0, %step#1, %step#2 : i64, i64, i64
      }
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      scf.if %ishot {
        %back = func.call @list_keep(%l, %cnt, %true) : (!llvm.ptr, i64, i1) -> i64
        func.call @apply_list(%s, %l, %back, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      }
      llvm.call @free(%l) : (!llvm.ptr) -> ()
      scf.yield %w#1, %scan#0, %w#2 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // Moves the plugged size toward the device's requested_size (header):
  // growing plugs runs of unplugged blocks with one request each
  // (grow_step), shrinking empties candidate blocks in parallel and
  // unplugs their runs (shrink_step), skipping blocks that cannot be
  // emptied.  O(blocks) bitmap work and O(runs) requests.
  func.func @vmem_resize() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %nbmax = arith.constant 65535 : i64
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %true = arith.constant true
    %false = arith.constant false
    %s = func.call @enter() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %bs = layout.load %s, @vmem_state::@block_size : !llvm.ptr -> i64
      %n = layout.load %s, @vmem_state::@nblocks : !llvm.ptr -> i64
      %res:3 = scf.while (%top = %n, %err = %c0, %go = %true) : (i64, i64, i1) -> (i64, i64, i1) {
        scf.condition(%go) %top, %err, %go : i64, i64, i1
      } do {
      ^bb0(%top: i64, %err: i64, %g: i1):
        %plugged = func.call @vmem_config(%c5) : (i64) -> i64
        %want = func.call @vmem_config(%c6) : (i64) -> i64
        %differ = arith.cmpi ne, %plugged, %want : i64
        %grow = arith.cmpi ult, %plugged, %want : i64
        %up = arith.subi %want, %plugged : i64
        %dn = arith.subi %plugged, %want : i64
        %gap = arith.select %grow, %up, %dn : i64
        %need0 = arith.divui %gap, %bs : i64
        %need = arith.minui %need0, %nbmax : i64
        %some = arith.cmpi ne, %need, %c0 : i64
        %act = arith.andi %differ, %some : i1
        %o:3 = scf.if %act -> (i64, i64, i1) {
          %oo:3 = scf.if %grow -> (i64, i64, i1) {
            %x = func.call @grow_step(%s, %need) : (!llvm.ptr, i64) -> i64
            %plug = arith.cmpi eq, %x, %c0 : i64
            %neg = arith.cmpi slt, %x, %c0 : i64
            %e = arith.select %neg, %x, %c0 : i64
            scf.yield %top, %e, %plug : i64, i64, i1
          } else {
            %u, %nt, %e = func.call @shrink_step(%s, %need, %top) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
            %ok = arith.cmpi eq, %e, %c0 : i64
            %more = arith.cmpi ne, %nt, %c0 : i64
            %cont = arith.andi %ok, %more : i1
            scf.yield %nt, %e, %cont : i64, i64, i1
          }
          scf.yield %oo#0, %oo#1, %oo#2 : i64, i64, i1
        } else {
          scf.yield %top, %c0, %false : i64, i64, i1
        }
        scf.yield %o#0, %o#1, %o#2 : i64, i64, i1
      }
      %plugged = func.call @vmem_config(%c5) : (i64) -> i64
      %want = func.call @vmem_config(%c6) : (i64) -> i64
      %reached = arith.cmpi eq, %plugged, %want : i64
      %failed = arith.cmpi ne, %res#1, %c0 : i64
      %v = arith.select %reached, %c0, %ebusy : i64
      %out = arith.select %failed, %res#1, %v : i64
      scf.yield %out : i64
    }
    %vmu7 = llvm.mlir.addressof @vmem_users : !llvm.ptr
    llvm.call @drv_exit(%vmu7) : (!llvm.ptr) -> ()
    return %r : i64
  }

  //===-- region --------------------------------------------------------===//

  // Releases the leftover region (@vmem_region, header): its blocks are
  // retired again (phys_retire offlines one whose pages were all freed
  // since; offline blocks answer -EINVAL), then the region is unregistered
  // and unmapped.  0 when nothing is left over, -EBUSY while a block still
  // holds pages.
  func.func private @release_leftover() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %greg = llvm.mlir.addressof @vmem_region : !llvm.ptr
    %rb = llvm.getelementptr %greg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x i64>
    %rn = llvm.getelementptr %greg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x i64>
    %rs = llvm.getelementptr %greg[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x i64>
    %base = llvm.load %rb : !llvm.ptr -> i64
    %bytes = llvm.load %rn : !llvm.ptr -> i64
    %bs = llvm.load %rs : !llvm.ptr -> i64
    %none = arith.cmpi eq, %bytes, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %may = llvm.call @sched_may_block() : () -> i1
      scf.if %may {
        llvm.call @heap_drain_all() : () -> ()
      }
      %nb = arith.divui %bytes, %bs : i64
      scf.for %i = %c0 to %nb step %c1 : i64 {
        %o = arith.muli %i, %bs : i64
        %a = arith.addi %base, %o : i64
        %x = llvm.call @phys_retire(%a) : (i64) -> i64
      }
      %h = llvm.call @phys_hot_remove(%base) : (i64) -> i64
      %gone = arith.cmpi eq, %h, %c0 : i64
      scf.if %gone {
        %u = llvm.call @paging_unmap(%base, %bytes) : (i64, i64) -> i64
        llvm.store %c0, %rn : i64, !llvm.ptr
      }
      scf.yield %h : i64
    }
    return %r : i64
  }

  // Forced removal (header): every plugged block is taken back without the
  // device; one that keeps pages is marked 3 (retired) in the bitmap and
  // logged, the others 0.  Returns the number kept.
  func.func private @fence_blocks(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %three8 = arith.constant 3 : i8
    %m = llvm.mlir.addressof @vmem_orphan : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %nb = layout.load %s, @vmem_state::@nblocks : !llvm.ptr -> i64
    %hot = layout.load %s, @vmem_state::@hot : !llvm.ptr -> i64
    %on = arith.cmpi ne, %hot, %c0 : i64
    // Cached free pages count as allocated.
    %may = llvm.call @sched_may_block() : () -> i1
    %drain = arith.andi %on, %may : i1
    scf.if %drain {
      llvm.call @heap_drain_all() : () -> ()
    }
    %kept = scf.for %i = %c0 to %nb step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %pl = func.call @plugged(%s, %i) : (!llvm.ptr, i64) -> i1
      %k = scf.if %pl -> (i64) {
        %a = func.call @block_addr(%s, %i) : (!llvm.ptr, i64) -> i64
        // Without the page allocator the block holds nothing of ours.
        %x = scf.if %on -> (i64) {
          %y = llvm.call @phys_retire(%a) : (i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %c0 : i64
        }
        %retired = arith.cmpi eq, %x, %c1 : i64
        %st = arith.select %retired, %three8, %z8 : i8
        %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %st, %p : i8, !llvm.ptr
        scf.if %retired {
          %m1 = llvm.mlir.addressof @vmem_kept : !llvm.ptr
          llvm.call @puts(%m1) : (!llvm.ptr) -> ()
          llvm.call @puthex(%a) : (i64) -> ()
          %m2 = llvm.mlir.addressof @vmem_kept2 : !llvm.ptr
          llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        }
        %one = arith.extui %retired : i1 to i64
        scf.yield %one : i64
      } else {
        scf.yield %c0 : i64
      }
      %a2 = arith.addi %acc, %k : i64
      scf.yield %a2 : i64
    }
    return %kept : i64
  }

  // Gives the region back at removal: unregistered (hot mode) and
  // unmapped when no block was kept; otherwise it becomes the leftover
  // and only the stretches between kept blocks are unmapped.
  func.func private @release_region(%s: !llvm.ptr, %kept: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %three8 = arith.constant 3 : i8
    %nl = arith.constant 10 : i8
    %addr = layout.load %s, @vmem_state::@addr : !llvm.ptr -> i64
    %bs = layout.load %s, @vmem_state::@block_size : !llvm.ptr -> i64
    %nb = layout.load %s, @vmem_state::@nblocks : !llvm.ptr -> i64
    %hot = layout.load %s, @vmem_state::@hot : !llvm.ptr -> i64
    %bytes = arith.muli %nb, %bs : i64
    %on = arith.cmpi ne, %hot, %c0 : i64
    %none = arith.cmpi eq, %kept, %c0 : i64
    %unreg = arith.andi %on, %none : i1
    %h = scf.if %unreg -> (i64) {
      %x = llvm.call @phys_hot_remove(%addr) : (i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %hok = arith.cmpi eq, %h, %c0 : i64
    %free = arith.andi %none, %hok : i1
    scf.if %free {
      %u = llvm.call @paging_unmap(%addr, %bytes) : (i64, i64) -> i64
    } else {
      // A region phys_hot_remove refused keeps every mapping.
      scf.if %hok {
        %end = arith.addi %addr, %bytes : i64
        %start = scf.for %i = %c0 to %nb step %c1 iter_args(%run = %addr) -> (i64) : i64 {
          %p = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = llvm.load %p : !llvm.ptr -> i8
          %isk = arith.cmpi eq, %v, %three8 : i8
          %ba = func.call @block_addr(%s, %i) : (!llvm.ptr, i64) -> i64
          scf.if %isk {
            %len = arith.subi %ba, %run : i64
            %has = arith.cmpi ne, %len, %c0 : i64
            scf.if %has {
              %u = llvm.call @paging_unmap(%run, %len) : (i64, i64) -> i64
            }
          }
          %nx = arith.addi %ba, %bs : i64
          %nr = arith.select %isk, %nx, %run : i64
          scf.yield %nr : i64
        }
        %tail = arith.subi %end, %start : i64
        %has = arith.cmpi ne, %tail, %c0 : i64
        scf.if %has {
          %u = llvm.call @paging_unmap(%start, %tail) : (i64, i64) -> i64
        }
      } else {
        %m = llvm.mlir.addressof @vmem_reg : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %h : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      %greg = llvm.mlir.addressof @vmem_region : !llvm.ptr
      %rb = llvm.getelementptr %greg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x i64>
      %rn = llvm.getelementptr %greg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x i64>
      %rs = llvm.getelementptr %greg[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x i64>
      llvm.store %addr, %rb : i64, !llvm.ptr
      llvm.store %bs, %rs : i64, !llvm.ptr
      llvm.store %bytes, %rn : i64, !llvm.ptr
    }
    return
  }

  //===-- probe ---------------------------------------------------------===//

  func.func @vmem_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %old = func.call @state() : () -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %left = func.call @release_leftover() : () -> i64
      %clear = arith.cmpi eq, %left, %c0 : i64
      %rr = scf.if %clear -> (i64) {
        // VIRTIO_MEM_F_ACPI_PXM (0) | VIRTIO_MEM_F_UNPLUGGED_INACCESSIBLE (1).
        %wanted = arith.constant 3 : i64
        %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %opened = arith.cmpi eq, %o, %c0 : i64
        %ro = scf.if %opened -> (i64) {
          %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
          // Only vq_request is used, so the queue needs no callback.
          %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %obs = layout.offset @vmem_cfg::@block_size
          %oaddr = layout.offset @vmem_cfg::@addr
          %ousable = layout.offset @vmem_cfg::@usable_region_size
          %bs = llvm.call @virtio_cfg_read64(%dev, %obs) : (!llvm.ptr, i64) -> i64
          %addr = llvm.call @virtio_cfg_read64(%dev, %oaddr) : (!llvm.ptr, i64) -> i64
          %usable = llvm.call @virtio_cfg_read64(%dev, %ousable) : (!llvm.ptr, i64) -> i64
          %bs1 = arith.maxui %bs, %c1 : i64
          %n = arith.divui %usable, %bs1 : i64
          %ssize = layout.size @vmem_state
          %s = llvm.call @alloc_zeroed(%ssize) : (i64) -> !llvm.ptr
          %bm = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
          %reqlen = layout.size @vmem_req
          %resplen = layout.size @vmem_resp
          %req = llvm.call @alloc_zeroed(%reqlen) : (i64) -> !llvm.ptr
          %resp = llvm.call @alloc_zeroed(%resplen) : (i64) -> !llvm.ptr
          %n0 = llvm.icmp "eq" %q, %null : !llvm.ptr
          %n1 = llvm.icmp "eq" %s, %null : !llvm.ptr
          %n2 = llvm.icmp "eq" %bm, %null : !llvm.ptr
          %n4 = llvm.icmp "eq" %req, %null : !llvm.ptr
          %n5 = llvm.icmp "eq" %resp, %null : !llvm.ptr
          %a0 = arith.ori %n0, %n1 : i1
          %a1 = arith.ori %a0, %n2 : i1
          %a3 = arith.ori %a1, %n4 : i1
          %nomem = arith.ori %a3, %n5 : i1
          %r3 = scf.if %nomem -> (i64) {
            scf.yield %enomem : i64
          } else {
            layout.store %dev, %s, @vmem_state::@dev : !llvm.ptr, !llvm.ptr
            layout.store %q, %s, @vmem_state::@q : !llvm.ptr, !llvm.ptr
            layout.store %bs1, %s, @vmem_state::@block_size : i64, !llvm.ptr
            layout.store %addr, %s, @vmem_state::@addr : i64, !llvm.ptr
            layout.store %usable, %s, @vmem_state::@usable : i64, !llvm.ptr
            layout.store %n, %s, @vmem_state::@nblocks : i64, !llvm.ptr
            layout.store %bm, %s, @vmem_state::@bitmap : !llvm.ptr, !llvm.ptr
            layout.store %req, %s, @vmem_state::@req : !llvm.ptr, !llvm.ptr
            layout.store %resp, %s, @vmem_state::@resp : !llvm.ptr, !llvm.ptr
            // The usable region (whole blocks) as hot-added memory; without
            // it (block size below 2 MiB, no slot) plugged blocks are only
            // mapped.
            %ubytes = arith.muli %n, %bs1 : i64
            %node = llvm.call @phys_node_of(%addr) : (i64) -> i64
            %ha = llvm.call @phys_hot_add(%addr, %ubytes, %bs1, %node) : (i64, i64, i64, i64) -> i64
            %hok = arith.cmpi eq, %ha, %c0 : i64
            %hotv = arith.select %hok, %c1, %c0 : i64
            layout.store %hotv, %s, @vmem_state::@hot : i64, !llvm.ptr
            %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
            %dok = arith.cmpi eq, %d, %c0 : i64
            %r6 = scf.if %dok -> (i64) {
              // Memory a previous driver left plugged goes first.
              %opl = layout.offset @vmem_cfg::@plugged_size
              %pl = llvm.call @virtio_cfg_read64(%dev, %opl) : (!llvm.ptr, i64) -> i64
              %any = arith.cmpi ne, %pl, %c0 : i64
              %u = scf.if %any -> (i64) {
                %t = func.call @request(%s, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
                %e = func.call @ack_errno(%t) : (i64) -> i64
                scf.yield %e : i64
              } else {
                scf.yield %c0 : i64
              }
              %uok = arith.cmpi eq, %u, %c0 : i64
              scf.if %uok {
                %g = llvm.mlir.addressof @vmem : !llvm.ptr
                llvm.store %s, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
                %m = llvm.mlir.addressof @vmem_msg : !llvm.ptr
                llvm.call @puts(%m) : (!llvm.ptr) -> ()
                llvm.call @putu64(%n) : (i64) -> ()
                llvm.call @putc(%nl) : (i8) -> ()
              }
              scf.yield %u : i64
            } else {
              scf.yield %d : i64
            }
            // A failed bring-up gives the region back (nothing is online).
            %failed = arith.cmpi ne, %r6, %c0 : i64
            %unreg = arith.andi %failed, %hok : i1
            scf.if %unreg {
              %x = llvm.call @phys_hot_remove(%addr) : (i64) -> i64
            }
            scf.yield %r6 : i64
          }
          %fail = arith.cmpi ne, %r3, %c0 : i64
          scf.if %fail {
            llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
            llvm.call @free(%bm) : (!llvm.ptr) -> ()
            llvm.call @free(%req) : (!llvm.ptr) -> ()
            llvm.call @free(%resp) : (!llvm.ptr) -> ()
            llvm.call @free(%s) : (!llvm.ptr) -> ()
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %o : i64
        }
        scf.yield %ro : i64
      } else {
        %m = llvm.mlir.addressof @vmem_held : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        scf.yield %left : i64
      }
      %bad = arith.cmpi ne, %rr, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @vmem_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @vmem_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @vmem : !llvm.ptr
    %s = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %s, %null : !llvm.ptr
    %mine = scf.if %has -> (i1) {
      %dev = layout.load %s, @vmem_state::@dev : !llvm.ptr -> !llvm.ptr
      %p = llvm.call @virtio_pci(%dev) : (!llvm.ptr) -> !llvm.ptr
      %same = llvm.icmp "eq" %p, %pci : !llvm.ptr
      scf.yield %same : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %mine -> (i64) {
      llvm.store %null, %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @vmem_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      // A plugged block keeps an open device; a closed one fences.
      %nb = layout.load %s, @vmem_state::@nblocks : !llvm.ptr -> i64
      %used = scf.for %i = %c0 to %nb step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %bp = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %bp : !llvm.ptr -> i8
        %on = arith.cmpi ne, %v, %z8 : i8
        %one = arith.extui %on : i1 to i64
        %a = arith.addi %acc, %one : i64
        scf.yield %a : i64
      }
      %inuse = arith.cmpi ne, %used, %c0 : i64
      %dev = layout.load %s, @vmem_state::@dev : !llvm.ptr -> !llvm.ptr
      %closed = llvm.call @virtio_failed(%dev) : (!llvm.ptr) -> i1
      %open = arith.xori %closed, %true : i1
      %refuse = arith.andi %inuse, %open : i1
      %rr = scf.if %refuse -> (i64) {
        llvm.store %s, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        scf.yield %ebusy : i64
      } else {
        llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        %kept = scf.if %inuse -> (i64) {
          %k = func.call @fence_blocks(%s) : (!llvm.ptr) -> i64
          scf.yield %k : i64
        } else {
          scf.yield %c0 : i64
        }
        func.call @release_region(%s, %kept) : (!llvm.ptr, i64) -> ()
        %bm = layout.load %s, @vmem_state::@bitmap : !llvm.ptr -> !llvm.ptr
        %req = layout.load %s, @vmem_state::@req : !llvm.ptr -> !llvm.ptr
        %resp = layout.load %s, @vmem_state::@resp : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%bm) : (!llvm.ptr) -> ()
        llvm.call @free(%req) : (!llvm.ptr) -> ()
        llvm.call @free(%resp) : (!llvm.ptr) -> ()
        llvm.call @free(%s) : (!llvm.ptr) -> ()
        %m = llvm.mlir.addressof @vmem_gone : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
