// virtio-rng driver (virtio 1.2 §5.4): one request queue; the device fills
// driver-supplied device-writable buffers with host entropy.  It is the
// entropy source of the per-CPU generator in crypto/rng.mlir.
//
// The device writes into one 4 KiB buffer allocated with
// dma_alloc_coherent at probe and kept mapped for the device's lifetime (a
// failed probe frees it before virtio_close detaches the device; rng_remove
// frees it once the device is closed).  The buffer is RNG_SLOTS = 8 slots of
// RNG_SLOT = 512 bytes; a reader claims a free slot (one compare-and-swap
// on the slot bitmap; when all are taken it yields, or spins when it may
// not block), posts the slot premapped (vq_call_dma, which sleeps on
// the completion when the caller may block), copies the bytes out and frees
// the slot, so up to 8 readers have requests in flight at once and no lock
// is held across the request.  A reader whose request takes longer than
// 1 s gives up on it (consumer cancel, io/virtio.mlir vq_cancel) and
// returns -ETIMEDOUT at once; its slot stays taken until the late
// completion, or the recovery of the queue once a second request is
// abandoned or the device reports DEVICE_NEEDS_RESET, releases it
// (slot_release).  The alternative, mapping the caller's
// buffer per request (vq_request), costs a map and an unmap per read, and
// under a strict IOMMU domain the unmap is a synchronous IOTLB
// invalidation (io/dma.mlir); the premapped slot costs one copy of at most
// 512 bytes instead (the trade of the long-lived coherent buffers in the
// DMA-API guidance, Linux Documentation/core-api/dma-api-howto.rst).
//
// Removal (the device left its hot-plug slot, io/pciehp.mlir through
// device_remove): the queue is unpublished, so readers arriving later get
// -ENODEV and the generator in crypto/rng.mlir reseeds from RDSEED alone;
// readers already inside rng_dev_read are counted (@rng_users, incremented
// before they load the queue: with the sequentially consistent increment
// and unpublishing store, either the reader sees no queue or the remover
// sees the reader) and waited for; their requests end with -EIO once the
// device is closed.  So are the slots of requests a reader gave up on:
// closing the device collects them and runs their slot_release (possibly
// in the context of whoever closed it, just after it marked the device
// FAILED).  With no reader inside and every slot free the device holds
// none of the buffer, which is then freed, and the driver is unbound, so
// a device added later probes like the first.  Probe and remove are
// serialized: device_init runs them before the hot-plug worker starts, the
// worker one at a time.  O(1) plus the wait for the readers.
//
//   rng_probe(pci) -> 0|err       bind the first entropy device (device_init,
//                                 device_probe); -EBUSY for a second one
//   rng_remove(pci) -> 0|-ENODEV|dma_free_coherent errno   unbind the
//                                 bound device pci (closing it first) and
//                                 free its buffer; -ENODEV when pci is not
//                                 the bound device
//   rng_dev_read(buf, len) -> i64  bytes written (1..min(len, 512)),
//                                 -ENODEV without a device, -EINVAL when
//                                 len is 0, -EIO when the device returned
//                                 nothing or more than it was given,
//                                 -ETIMEDOUT when it gave up, or the
//                                 vq_call_dma error
//   rng_vq                        the request queue (tests drive it directly)
module {
  llvm.mlir.global external @rng_dev() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global external @rng_vq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // The premapped buffer and its device address.
  llvm.mlir.global internal @rng_buf() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @rng_buf_daddr(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // Bit i set: slot i (bytes [512 i, 512 i + 512) of the buffer) is taken.
  llvm.mlir.global internal @rng_slots(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // Readers inside rng_dev_read (rng_remove waits for none).
  llvm.mlir.global internal @rng_users(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @rng_msg("rng: virtio-rng ready\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rng_gone("rng: virtio-rng removed\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rng_bad("rng: virtio-rng setup failed\0A\00") {addr_space = 0 : i32}
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @vq_call_dma(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @dma_alloc_coherent(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @dma_free_coherent(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @sched_may_block() -> i1
  llvm.func @sched_yield()
  llvm.func @puts(!llvm.ptr)

  func.func @rng_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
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
        // Only vq_call_dma is used, so the queue needs no callback.
        %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %r3 = scf.if %qok -> (i64) {
          %pci2 = llvm.call @virtio_pci(%dev) : (!llvm.ptr) -> !llvm.ptr
          %size = arith.constant 4096 : i64
          %dap = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %buf = llvm.call @dma_alloc_coherent(%pci2, %size, %dap) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
          %daddr = llvm.load %dap : !llvm.ptr -> i64
          %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
          %r4 = scf.if %nobuf -> (i64) {
            // *out holds the errno when the allocation failed.
            scf.yield %daddr : i64
          } else {
            %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
            %dok = arith.cmpi eq, %d, %c0 : i64
            scf.if %dok {
              %gb = llvm.mlir.addressof @rng_buf : !llvm.ptr
              llvm.store %buf, %gb {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %ga = llvm.mlir.addressof @rng_buf_daddr : !llvm.ptr
              llvm.store %daddr, %ga {alignment = 8 : i64} : i64, !llvm.ptr
              %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
              llvm.store %dev, %gd {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            } else {
              %fr = llvm.call @dma_free_coherent(%pci2, %buf, %size, %daddr) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            }
            scf.yield %d : i64
          }
          scf.yield %r4 : i64
        } else {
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
        %m = llvm.mlir.addressof @rng_msg : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      } else {
        %m = llvm.mlir.addressof @rng_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Claims a free slot of the premapped buffer; its index.
  func.func private @slot_claim() -> i64 {
    %c1 = arith.constant 1 : i64
    %all = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    %g = llvm.mlir.addressof @rng_slots : !llvm.ptr
    %slot = scf.while (%got = %m1) : (i64) -> i64 {
      %want = arith.cmpi eq, %got, %m1 : i64
      scf.condition(%want) %got : i64
    } do {
    ^bb0(%x: i64):
      %m = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %busy = arith.andi %m, %all : i64
      %freem = arith.xori %busy, %all : i64
      %c0 = arith.constant 0 : i64
      %some = arith.cmpi ne, %freem, %c0 : i64
      %next = scf.if %some -> (i64) {
        %i = "llvm.intr.cttz"(%freem) <{is_zero_poison = true}> : (i64) -> i64
        %bit = arith.shli %c1, %i : i64
        %nm = arith.ori %m, %bit : i64
        %res = llvm.cmpxchg %g, %m, %nm acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %res[1] : !llvm.struct<(i64, i1)>
        %v = arith.select %won, %i, %m1 : i64
        scf.yield %v : i64
      } else {
        %may = llvm.call @sched_may_block() : () -> i1
        scf.if %may {
          llvm.call @sched_yield() : () -> ()
        } else {
          native.pause
        }
        scf.yield %m1 : i64
      }
      scf.yield %next : i64
    }
    return %slot : i64
  }

  func.func private @slot_free(%slot: i64) {
    %c1 = arith.constant 1 : i64
    %bit = arith.shli %c1, %slot : i64
    %m1 = arith.constant -1 : i64
    %keep = arith.xori %bit, %m1 : i64
    %gs = llvm.mlir.addressof @rng_slots : !llvm.ptr
    %old = llvm.atomicrmw _and %gs, %keep release {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // Release of a request a reader gave up on (vq_call_dma): the device
  // is done with its slot (ctx: the slot index).
  func.func private @slot_release(%ctx: !llvm.ptr, %token: i64, %len: i64) {
    %slot = llvm.ptrtoint %ctx : !llvm.ptr to i64
    func.call @slot_free(%slot) : (i64) -> ()
    return
  }

  func.func @rng_dev_read(%buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %slotsz = arith.constant 512 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gu = llvm.mlir.addressof @rng_users : !llvm.ptr
    %in = llvm.atomicrmw add %gu, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %zero = arith.cmpi eq, %len, %c0 : i64
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %rr = scf.if %zero -> (i64) {
        scf.yield %einval : i64
      } else {
        %n = arith.minui %len, %slotsz : i64
        %slot = func.call @slot_claim() : () -> i64
        %off = arith.shli %slot, %c9 : i64
        %gb = llvm.mlir.addressof @rng_buf : !llvm.ptr
        %rb0 = llvm.load %gb {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %rb = llvm.getelementptr %rb0[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ga = llvm.mlir.addressof @rng_buf_daddr : !llvm.ptr
        %da0 = llvm.load %ga {alignment = 8 : i64} : !llvm.ptr -> i64
        %daddr = arith.addi %da0, %off : i64
        // One device-writable premapped element; an empty reply is -EIO.
        %sgb = layout.size @sg
        %dsg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        layout.store %daddr, %dsg, @sg::@addr : i64, !llvm.ptr
        layout.store %n, %dsg, @sg::@len : i64, !llvm.ptr
        %second = arith.constant 1000000000 : i64
        %rel = work.fn_addr @slot_release
        %sctx = llvm.inttoptr %slot : i64 to !llvm.ptr
        %got = llvm.call @vq_call_dma(%q, %dsg, %c0, %c1, %second, %rel, %sctx) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %some = arith.cmpi sgt, %got, %c0 : i64
        %fits = arith.cmpi sle, %got, %n : i64
        %good = arith.andi %some, %fits : i1
        scf.if %good {
          "llvm.intr.memcpy"(%buf, %rb, %got) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        // Given up (-ECANCELED): slot_release frees the slot later.
        %ecanceled = arith.constant -125 : i64
        %gaveup = arith.cmpi eq, %got, %ecanceled : i64
        scf.if %gaveup {
        } else {
          func.call @slot_free(%slot) : (i64) -> ()
        }
        %etimedout = arith.constant -110 : i64
        %neg = arith.cmpi slt, %got, %c0 : i64
        %err = arith.select %gaveup, %etimedout, %got : i64
        %bad = arith.select %neg, %err, %eio : i64
        %res = arith.select %good, %got, %bad : i64
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    }
    %out = llvm.atomicrmw sub %gu, %c1 release {alignment = 8 : i64} : !llvm.ptr, i64
    return %r : i64
  }

  func.func @rng_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %size = arith.constant 4096 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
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
      %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @rng_users : !llvm.ptr
      %gs0 = llvm.mlir.addressof @rng_slots : !llvm.ptr
      scf.while : () -> () {
        %n = llvm.load %gu atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
        %held = llvm.load %gs0 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %inside = arith.cmpi ne, %n, %c0 : i64
        %taken = arith.cmpi ne, %held, %c0 : i64
        %busy = arith.ori %inside, %taken : i1
        scf.condition(%busy)
      } do {
        %may = llvm.call @sched_may_block() : () -> i1
        scf.if %may {
          llvm.call @sched_yield() : () -> ()
        } else {
          native.pause
        }
        scf.yield
      }
      %gb = llvm.mlir.addressof @rng_buf : !llvm.ptr
      %ga = llvm.mlir.addressof @rng_buf_daddr : !llvm.ptr
      %buf = llvm.load %gb {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %daddr = llvm.load %ga {alignment = 8 : i64} : !llvm.ptr -> i64
      // The closed device is out of its DMA domain: the memory is free to
      // go (it stays allocated if the unmap fails).
      %fr = llvm.call @dma_free_coherent(%pci, %buf, %size, %daddr) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      llvm.store %null, %gb {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %c0, %ga {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @rng_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %fr : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
