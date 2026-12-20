// virtio-pmem driver (virtio 1.2 §5.19; spec §15.5): the device exposes a
// persistent memory region {start u64, size u64} in its configuration
// space and one request queue carrying FLUSH requests.  No feature bits
// are defined for the device.
//
// The region is mapped write-back and accessed directly (DAX): pmem_get
// hands out bounds-checked pointers into it, each holding a reference on
// the binding (io/drvusers.mlir) until the caller's pmem_put; a pointer is
// valid only between the two, because removal unmaps the region.
// Durability follows the device's semantics (spec §15.5): stores are
// written back from the CPU caches with CLWB (when CPUID.(EAX=7,ECX=0):
// EBX[24] reports it; without it the write-back is left to the flush
// below) and ordered by SFENCE, then a FLUSH request makes the host
// persist its backing (for QEMU an fsync of the memory-backend file).
// Only a completed FLUSH makes data durable.
//
//   pmem_probe(pci) -> 0|err        bind the first pmem device (device_init),
//                                   map its region; -EBUSY for a second one
//   pmem_size() -> region bytes (0 without a device)
//   pmem_get(off, len) -> pointer to [off, off + len) of the region | null
//                                   when outside it or without a device; a
//                                   pointer comes with a reference the
//                                   caller drops with pmem_put once it no
//                                   longer touches the range (keep it short:
//                                   removal waits for it)
//   pmem_put()                      drops a pmem_get reference
//   pmem_writeback(ptr, len)        CLWB every cache line of the range
//                                   (ptr from pmem_get, reference held);
//                                   from PMEM_PERSIST_PAR_MIN = 1 MiB, when
//                                   the caller may block and a CPU is free
//                                   (sched_parallel_ok), a work.parallel_for
//                                   over PMEM_STRIPE (64 KiB) stripes, each
//                                   CLWB loop ending in its own SFENCE.
//                                   The lines are only ordered by the next
//                                   pmem_flush (its SFENCE), so a caller
//                                   writing many separate blocks (the
//                                   store's commit, store_log.mlir
//                                   st_pm_write) fences once instead of
//                                   once per block.  A CLWB on another
//                                   CPU (a parallel loop's iteration) is
//                                   ordered by that CPU's next locked
//                                   instruction (Intel SDM vol. 2A CLWB:
//                                   "SFENCE, MFENCE, XCHG, or
//                                   LOCK-prefixed instructions"), which
//                                   its join (sched/group.mlir, a locked
//                                   sub) is, before the caller's flush.
//                                   Measured (test_pmem_persist_par, case
//                                   pmem, 4 vCPUs pinned to host CPUs 16-19
//                                   with SCHED_RR, cutoff lowered to 0,
//                                   best of 3, TSC cycles serial -> striped,
//                                   write-back and SFENCE):
//                                   64 KiB 26338 -> 26804 (0.98x), 256 KiB
//                                   109016 -> 112181 (0.97x), 1 MiB 395425
//                                   -> 218709 (1.81x), 4 MiB 1083666 ->
//                                   641938 (1.69x).
//   pmem_flush() -> 0|err           SFENCE, then the FLUSH request:
//                                   -ENODEV without a device, -EIO when
//                                   the device reports an error, or the
//                                   vq_request error
//   pmem_remove(pci) -> 0|-ENODEV   release the bound device pci
//                                   (device_remove, io/device.mlir): closed,
//                                   unpublished (pmem_size 0, pmem_get null,
//                                   pmem_flush -ENODEV), the references and
//                                   flushes inside drained (-EIO on the
//                                   closed device), the region unmapped
//                                   from every CPU (paging_unmap: a pointer
//                                   kept past its pmem_put faults instead of
//                                   reaching memory no FLUSH can make
//                                   durable any more), unbound so a later
//                                   device binds; -ENODEV when pci is not
//                                   the bound device.
// O(1) per call except pmem_writeback (O(len / 64)) and
// the removal's unmap.
// The object store (store/store_{sb,log}.mlir) keeps metadata in the
// region: it writes back each block it writes and issues one FLUSH (one
// SFENCE) per commit.
module {
  llvm.mlir.global internal constant @pmem_ok("pmem: ready \00")
  llvm.mlir.global internal constant @pmem_bad("pmem: setup failed\0A\00")
  llvm.mlir.global internal @pmem_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // The bound device, and the pmem_get references and flushes inside
  // (io/drvusers.mlir).
  llvm.mlir.global internal @pmem_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @pmem_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @pmem_gone("pmem: removed\0A\00")
  llvm.mlir.global internal @pmem_start(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pmem_len(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pmem_clwb(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @paging_map(i64, i64, i64) -> i64
  llvm.func @paging_unmap(i64, i64) -> i64
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_cfg_read64(!llvm.ptr, i64) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64

  func.func private @load(%g: !llvm.ptr) -> i64 {
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @pmem_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i32
    %c24 = arith.constant 24 : i32
    %z32 = arith.constant 0 : i32
    %one32 = arith.constant 1 : i32
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @pmem_q : !llvm.ptr
    %old = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %c0, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        // Only vq_request is used, so the queue needs no callback.
        %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %r3 = scf.if %qok -> (i64) {
          %ostart = layout.offset @pmem_cfg::@start
          %osize = layout.offset @pmem_cfg::@size
          %start = llvm.call @virtio_cfg_read64(%dev, %ostart) : (!llvm.ptr, i64) -> i64
          %size = llvm.call @virtio_cfg_read64(%dev, %osize) : (!llvm.ptr, i64) -> i64
          %wb = layout.constant @MEMTYPE_WB
          %m = llvm.call @paging_map(%start, %size, %wb) : (i64, i64, i64) -> i64
          %mok = arith.cmpi eq, %m, %c0 : i64
          %r4 = scf.if %mok -> (i64) {
            %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
            %dok = arith.cmpi eq, %d, %c0 : i64
            scf.if %dok {
              %maxl, %b0, %c0r, %d0 = native.cpuid %z32, %z32
              %has7 = arith.cmpi uge, %maxl, %c7 : i32
              %clwb = scf.if %has7 -> (i64) {
                %a, %b, %c, %dd = native.cpuid %c7, %z32
                %sh = arith.shrui %b, %c24 : i32
                %bit = arith.andi %sh, %one32 : i32
                %v = arith.extui %bit : i32 to i64
                scf.yield %v : i64
              } else {
                scf.yield %c0 : i64
              }
              %gc = llvm.mlir.addressof @pmem_clwb : !llvm.ptr
              llvm.store %clwb, %gc : i64, !llvm.ptr
              %gs = llvm.mlir.addressof @pmem_start : !llvm.ptr
              %gz = llvm.mlir.addressof @pmem_len : !llvm.ptr
              llvm.store %start, %gs : i64, !llvm.ptr
              llvm.store %size, %gz : i64, !llvm.ptr
              %gd = llvm.mlir.addressof @pmem_dev : !llvm.ptr
              llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %msg = llvm.mlir.addressof @pmem_ok : !llvm.ptr
              llvm.call @puts(%msg) : (!llvm.ptr) -> ()
              llvm.call @putu64(%size) : (i64) -> ()
              llvm.call @putc(%nl) : (i8) -> ()
            }
            scf.yield %d : i64
          } else {
            scf.yield %m : i64
          }
          // A device that never got DRIVER_OK leaves no mapping behind.
          %dfail = arith.cmpi ne, %r4, %c0 : i64
          %unmap = arith.andi %mok, %dfail : i1
          scf.if %unmap {
            %u = llvm.call @paging_unmap(%start, %size) : (i64, i64) -> i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %enomem : i64
        }
        %closefail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %closefail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %bad = arith.cmpi ne, %rr, %c0 : i64
      scf.if %bad {
        %msg = llvm.mlir.addressof @pmem_bad : !llvm.ptr
        llvm.call @puts(%msg) : (!llvm.ptr) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @pmem_size() -> i64 {
    %gq = llvm.mlir.addressof @pmem_q : !llvm.ptr
    %q = func.call @load(%gq) : (!llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %has = arith.cmpi ne, %q, %c0 : i64
    %gz = llvm.mlir.addressof @pmem_len : !llvm.ptr
    %z = llvm.load %gz : !llvm.ptr -> i64
    %r = arith.select %has, %z, %c0 : i64
    return %r : i64
  }

  // A reference first (drv_enter, sequentially consistent before the
  // queue is read): either the caller sees the device unpublished and
  // gets null, or pmem_remove sees the reference and waits for pmem_put.
  func.func @pmem_get(%off: i64, %len: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gu = llvm.mlir.addressof @pmem_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @pmem_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %gz = llvm.mlir.addressof @pmem_len : !llvm.ptr
    %size = llvm.load %gz : !llvm.ptr -> i64
    %end = arith.addi %off, %len : i64
    %nowrap = arith.cmpi uge, %end, %off : i64
    %inside = arith.cmpi ule, %end, %size : i64
    %a = arith.andi %nowrap, %inside : i1
    %ok = arith.andi %a, %present : i1
    %r = scf.if %ok -> (!llvm.ptr) {
      %gs = llvm.mlir.addressof @pmem_start : !llvm.ptr
      %s = llvm.load %gs : !llvm.ptr -> i64
      %addr = arith.addi %s, %off : i64
      %p = llvm.inttoptr %addr : i64 to !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @pmem_put() {
    %gu = llvm.mlir.addressof @pmem_users : !llvm.ptr
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return
  }

  func.func private @sched_parallel_ok() -> i1

  // CLWB of every cache line in [lo, hi) (lo 64-byte aligned).
  func.func private @wb_lines(%lo: i64, %hi: i64) {
    %c64 = arith.constant 64 : i64
    scf.for %line = %lo to %hi step %c64 : i64 {
      %lp = llvm.inttoptr %line : i64 to !llvm.ptr
      native.clwb %lp
    }
    return
  }

  func.func @pmem_writeback(%p: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m64 = arith.constant -64 : i64
    %gc = llvm.mlir.addressof @pmem_clwb : !llvm.ptr
    %clwb = llvm.load %gc : !llvm.ptr -> i64
    %has = arith.cmpi ne, %clwb, %c0 : i64
    scf.if %has {
      %a = llvm.ptrtoint %p : !llvm.ptr to i64
      %first = arith.andi %a, %m64 : i64
      %end = arith.addi %a, %len : i64
      %min = layout.constant @PMEM_PERSIST_PAR_MIN
      %big = arith.cmpi uge, %len, %min : i64
      %par = scf.if %big -> (i1) {
        %ok = func.call @sched_parallel_ok() : () -> i1
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %par {
        // Stripes of PMEM_STRIPE bytes from the first line, each written
        // back by the CPU that runs it and ordered by its own SFENCE (CLWB
        // writes the line back from whichever cache in the coherence
        // domain holds it, so the stores need not be this CPU's); the
        // join orders them before the caller's next fence.
        %st = layout.constant @PMEM_STRIPE
        %span = arith.subi %end, %first : i64
        %sm = arith.subi %st, %c1 : i64
        %s1 = arith.addi %span, %sm : i64
        %ns = arith.divui %s1, %st : i64
        work.parallel_for %c0 to %ns grain %c1 {
        ^bb0(%i: i64):
          %off = arith.muli %i, %st : i64
          %lo = arith.addi %first, %off : i64
          %hi0 = arith.addi %lo, %st : i64
          %hi = arith.minui %hi0, %end : i64
          func.call @wb_lines(%lo, %hi) : (i64, i64) -> ()
          io.device_fence store_store persistent
          work.parallel_yield
        }
      } else {
        func.call @wb_lines(%first, %end) : (i64, i64) -> ()
      }
    }
    return
  }

  // FLUSH: {u32 type = 0} out, {u32 ret} in; ret 0 means success (§5.19.6).
  // The SFENCE first orders every pmem_writeback of this CPU (and of the
  // parallel loops it joined) before the request.
  func.func @pmem_flush() -> i64 {
    io.device_fence store_store persistent
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %enodev = arith.constant -19 : i64
    %eio = arith.constant -5 : i64
    %z32 = arith.constant 0 : i32
    %m1 = arith.constant -1 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %gu = llvm.mlir.addressof @pmem_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @pmem_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      // Request and response on this stack: the request is synchronous
      // and a timeout recovers the queue before vq_request returns
      // (io/vring.mlir translates stack pages).
      %c1 = arith.constant 1 : i64
      %req = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %resp = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      llvm.store %z32, %req {alignment = 4 : i64} : i32, !llvm.ptr
      llvm.store %m1, %resp {alignment = 4 : i64} : i32, !llvm.ptr
      // A host flush may take a while (fsync of the backing file).  The
      // whole le32 ret must come back.
      %timeout = arith.constant 10000000000 : i64
      %used = func.call @vq_request(%q, %req, %c4, %resp, %c4, %c4, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
      %ret = llvm.load %resp {alignment = 4 : i64} : !llvm.ptr -> i32
      %failed = arith.cmpi slt, %used, %c0 : i64
      %retok = arith.cmpi eq, %ret, %z32 : i32
      %okv = arith.select %retok, %c0, %eio : i64
      %res = arith.select %failed, %used, %okv : i64
      scf.yield %res : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @pmem_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @pmem_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @pmem_q : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @pmem_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      %gs = llvm.mlir.addressof @pmem_start : !llvm.ptr
      %gz = llvm.mlir.addressof @pmem_len : !llvm.ptr
      %start = llvm.load %gs : !llvm.ptr -> i64
      %len = llvm.load %gz : !llvm.ptr -> i64
      // No reference is left: nothing may touch the region any more.
      %u = llvm.call @paging_unmap(%start, %len) : (i64, i64) -> i64
      llvm.store %c0, %gs : i64, !llvm.ptr
      llvm.store %c0, %gz : i64, !llvm.ptr
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @pmem_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
