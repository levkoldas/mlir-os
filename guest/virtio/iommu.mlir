// virtio-iommu driver (virtio 1.2 §5.13).  Request queue 0 carries
// ATTACH, DETACH, MAP, UNMAP and PROBE (§5.13.6); event queue 1 receives
// fault reports (§5.13.6.9), which are counted, recorded and printed when
// the queue is reaped: by its interrupt when the function has MSI-X, by
// viommu_faults otherwise (QEMU's virtio-iommu-pci has no MSI-X table and
// this driver has no INTx path, so there its queues are polled).
//
// Negotiated when offered: VIRTIO_IOMMU_F_INPUT_RANGE (0), DOMAIN_RANGE (1),
// MAP_UNMAP (2, required), PROBE (4), MMIO (5: the VIRTIO_IOMMU_MAP_F_MMIO
// map flag) and BYPASS_CONFIG (6).  The configuration
// (§5.13.4) gives the page size mask (the smallest set bit is the mapping
// granule), the IOVA input range and the domain id range; without the
// range features the ranges are the whole 64-bit / 32-bit spaces.
//
// DMA: the driver provides the requests; io/dma.mlir builds the per-group
// DMA domains on top of them (one domain per IOMMU group, its own IOVA
// space, MAP/UNMAP per dma_map/dma_unmap, batched for scatter lists and
// unmap gathers: n requests posted, one kick and one wait, Linux
// viommu_add_req / viommu_sync_req; PROBE's reserved regions kept out
// of the IOVA space, the x86 MSI doorbell mapped write-only unless PROBE
// reports it as an MSI bypass region).  device_init binds the IOMMU before
// every other device, and with BYPASS_CONFIG the probe turns the global
// bypass off (config.bypass = 0): DMA from an endpoint attached to no
// domain faults instead of reaching memory.
//
// Records (requests, fault report, configuration, the reserved-region and
// fault triples handed out) are in layout/iommu.mlir.
//
// Endpoint ids are PCI requester ids (bus << 8 | dev << 3 | fn).  Errors are
// negative errno values; device status codes map as OK 0, IOERR/DEVERR
// -EIO, UNSUPP -EOPNOTSUPP, INVAL -EINVAL, RANGE -ERANGE, NOENT -ENOENT,
// FAULT -EFAULT, NOMEM -ENOMEM.
//
//   viommu_probe(pci) -> 0|err          bind the first IOMMU (device_init);
//                                       -EBUSY for a second one
//   viommu_remove(pci) -> 0|-EBUSY|-ENODEV   unbind it (device_remove):
//                                       -EBUSY while the device is open
//                                       and an endpoint is attached
//                                       (attach / detach keep a bitmap of
//                                       the attached endpoint ids); once
//                                       the device was closed under it
//                                       (pciehp surprise removal) the
//                                       driver is orphaned, every API
//                                       answers -ENODEV, and the attached
//                                       endpoints' devices are failed
//                                       (virtio_close, their DMA domains
//                                       torn down) before it unbinds;
//                                       domain ids are not reused by a
//                                       re-bound IOMMU
//   viommu_endpoint(pci) -> endpoint id of a PCI function
//   viommu_features() -> negotiated feature bits (0 without a device)
//   viommu_page_mask() -> config page_size_mask
//   viommu_domain_alloc() -> fresh domain id | -ENOSPC | -ENODEV
//   viommu_attach(domain, ep, flags) -> 0|err   flags: ATTACH_F_BYPASS (1)
//                                       needs BYPASS_CONFIG (-EOPNOTSUPP)
//   viommu_detach(domain, ep) -> 0|err
//   viommu_map(domain, iova, pa, len, flags) -> 0|err   flags READ 1,
//                                       WRITE 2, MMIO 4 (needs F_MMIO);
//                                       iova/pa/len granule-aligned and
//                                       inside the input range (-EINVAL)
//   viommu_map_batch(domain, runs, n, flags) -> 0|err   n @viommu_run
//                                       {iova, pa, len} as viommu_map takes
//                                       them, one MAP each, posted together
//                                       (one kick, one wait per ring-full);
//                                       on an error the accepted ones are
//                                       unmapped again
//   viommu_unmap_batch(domain, runs, n) -> 0|err   n @viommu_run (pa
//                                       unused): IOVA-contiguous ranges
//                                       merge into one UNMAP, the UNMAPs go
//                                       out together as above
//   viommu_unmap(domain, iova, len) -> 0|err
//   viommu_probe_ep(ep, out, max) -> n|err   reserved memory regions
//                                       (PROBE_T_RESV_MEM); the first max
//                                       are stored as @viommu_resv records
//                                       at out
//   viommu_input_range(out) -> *out = @viommu_range {first, last} input
//                                       address
//   viommu_faults() -> fault reports received (reaps the event queue);
//                     viommu_last_fault (@viommu_fault_rec) holds the
//                     latest
module {
  // Device status -> errno: OK, IOERR, UNSUPP, DEVERR, INVAL, RANGE, NOENT,
  // FAULT, NOMEM.
  llvm.mlir.global internal constant @viommu_errnos(dense<[0, -5, -95, -5, -22, -34, -2, -14, -12]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal @viommu_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @viommu_rq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @viommu_evq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // Probe guard: set by the first probe that gets past -EBUSY.
  llvm.mlir.global internal @viommu_claimed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_feat(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_psm(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_in_start(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_in_end(-1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_dom_end(4294967295 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_probe_size(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_next_dom(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_nfaults(0 : i64) {alignment = 8 : i64} : i64
  // @viommu_fault_rec
  llvm.mlir.global external @viommu_last_fault(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @msg_ready("viommu: ready, page mask \00")
  llvm.mlir.global internal constant @msg_bypass(", bypass off\00")
  llvm.mlir.global internal constant @msg_bad("viommu: setup failed \00")
  llvm.mlir.global internal constant @msg_fault("viommu: fault reason \00")
  llvm.mlir.global internal constant @msg_fep(" endpoint \00")
  llvm.mlir.global internal constant @msg_faddr(" address \00")
  llvm.mlir.global internal constant @msg_gone("viommu: removed\0A\00")
  llvm.mlir.global internal constant @msg_orphan("viommu: device gone with endpoints attached, failing them\0A\00")
  llvm.mlir.global internal constant @msg_epfail("viommu: failed endpoint \00")
  // Attached endpoints: one bit per endpoint id (16-bit requester ids) and
  // their count; viommu_remove refuses while it is not 0 and the device is
  // open, and fails their devices once it is closed.
  llvm.mlir.global internal @viommu_eps(dense<0> : tensor<1024xi64>) {alignment = 8 : i64} : !llvm.array<1024 x i64>
  llvm.mlir.global internal @viommu_nattached(0 : i64) {alignment = 8 : i64} : i64
  // Attaches in progress and the removal flag that refuses new ones.
  llvm.mlir.global internal @viommu_attaching(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @viommu_closing(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_failed(!llvm.ptr) -> i1
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read64(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_write8(!llvm.ptr, i64, i64)
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @virtio_status_errno(i64, !llvm.ptr, i64) -> i64
  llvm.func @vq_reap(!llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  func.func private @le16_ld(!llvm.ptr) -> i64
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  llvm.func @vq_wait_unstolen(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @vq_waiter_init(!llvm.ptr)
  func.func private @vq_waiter_complete(!llvm.ptr, i64)
  func.func private @vq_waiter_result(!llvm.ptr) -> i64
  llvm.func @vq_reset(!llvm.ptr) -> i64
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  func.func private @le64_ld(!llvm.ptr) -> i64

  func.func private @gget(%g: !llvm.ptr) -> i64 {
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @has(%bit: i64) -> i1 {
    %g = llvm.mlir.addressof @viommu_feat : !llvm.ptr
    %f = func.call @gget(%g) : (!llvm.ptr) -> i64
    %c1 = arith.constant 1 : i64
    %m = arith.shli %c1, %bit : i64
    %a = arith.andi %f, %m : i64
    %c0 = arith.constant 0 : i64
    %r = arith.cmpi ne, %a, %c0 : i64
    return %r : i1
  }
  // No IOMMU is published (none bound, or it is being removed): every
  // request answers -ENODEV.
  func.func private @absent() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @viommu_rq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.icmp "eq" %q, %null : !llvm.ptr
    return %r : i1
  }

  //===-- requests (§5.13.6) --------------------------------------------===//

  // One request: `olen` device-readable bytes at req, then `ilen`
  // device-writable bytes at resp ending in the @viommu_req_tail.  The
  // device must write all of them.
  func.func private @request(%req: !llvm.ptr, %olen: i64, %resp: !llvm.ptr, %ilen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = layout.size @viommu_req_tail
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @viommu_rq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %toff = arith.subi %ilen, %c4 : i64
      %tail = llvm.getelementptr %resp[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %unset = arith.constant -1 : i8
      layout.store %unset, %tail, @viommu_req_tail::@status : i8, !llvm.ptr
      %tmo = arith.constant 1000000000 : i64
      %got = func.call @vq_request(%q, %req, %olen, %resp, %ilen, %ilen, %tmo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
      %failed = arith.cmpi slt, %got, %c0 : i64
      %rr = scf.if %failed -> (i64) {
        scf.yield %got : i64
      } else {
        %st8 = layout.load %tail, @viommu_req_tail::@status : !llvm.ptr -> i8
        %st = arith.extui %st8 : i8 to i64
        %t = llvm.mlir.addressof @viommu_errnos : !llvm.ptr
        %n = arith.constant 9 : i64
        %e = func.call @virtio_status_errno(%st, %t, %n) : (i64, !llvm.ptr, i64) -> i64
        scf.yield %e : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // A request whose writable part is only its tail, which follows the
  // `olen` readable bytes in the same buffer (olen = the tail's offset).
  func.func private @simple(%req: !llvm.ptr, %olen: i64) -> i64 {
    %c4 = layout.size @viommu_req_tail
    %tail = llvm.getelementptr %req[%olen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @request(%req, %olen, %tail, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Records endpoint ep attached (on) or detached; an attach to another
  // domain moves the endpoint (§5.13.6.3), so it counts once.
  func.func private @ep_mark(%ep: i64, %on: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %lim = arith.constant 65536 : i64
    %inr = arith.cmpi ult, %ep, %lim : i64
    scf.if %inr {
      %wi = arith.shrui %ep, %c6 : i64
      %b = arith.andi %ep, %c63 : i64
      %bit = arith.shli %c1, %b : i64
      %g = llvm.mlir.addressof @viommu_eps : !llvm.ptr
      %wp = llvm.getelementptr %g[0, %wi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<1024 x i64>
      %gn = llvm.mlir.addressof @viommu_nattached : !llvm.ptr
      scf.if %on {
        %old = llvm.atomicrmw _or %wp, %bit acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %was = arith.andi %old, %bit : i64
        %fresh = arith.cmpi eq, %was, %c0 : i64
        scf.if %fresh {
          %o = llvm.atomicrmw add %gn, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
        }
      } else {
        %m1 = arith.constant -1 : i64
        %keep = arith.xori %bit, %m1 : i64
        %old = llvm.atomicrmw _and %wp, %keep acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %was = arith.andi %old, %bit : i64
        %set = arith.cmpi ne, %was, %c0 : i64
        scf.if %set {
          %o = llvm.atomicrmw sub %gn, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
        }
      }
    }
    return
  }

  func.func @viommu_endpoint(%pci: !llvm.ptr) -> i64 {
    %w = layout.load %pci, @pci::@bdf : !llvm.ptr -> i32
    %w64 = arith.extui %w : i32 to i64
    %c8 = arith.constant 8 : i64
    %ep = arith.shrui %w64, %c8 : i64
    return %ep : i64
  }

  func.func @viommu_features() -> i64 {
    %g = llvm.mlir.addressof @viommu_feat : !llvm.ptr
    %f = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %f : i64
  }

  func.func @viommu_page_mask() -> i64 {
    %g = llvm.mlir.addressof @viommu_psm : !llvm.ptr
    %f = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %f : i64
  }

  func.func @viommu_domain_alloc() -> i64 {
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @viommu_rq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %gn = llvm.mlir.addressof @viommu_next_dom : !llvm.ptr
      %d = llvm.atomicrmw add %gn, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %ge = llvm.mlir.addressof @viommu_dom_end : !llvm.ptr
      %end = func.call @gget(%ge) : (!llvm.ptr) -> i64
      %ok = arith.cmpi ule, %d, %end : i64
      %res = arith.select %ok, %d, %enospc : i64
      scf.yield %res : i64
    }
    return %r : i64
  }

  func.func @viommu_attach(%dom: i64, %ep: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c20 = layout.offset @viommu_attach::@status
    %rsz = layout.size @viommu_attach
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %req = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %bypass = arith.andi %flags, %c1 : i64
    %wantb = arith.cmpi ne, %bypass, %c0 : i64
    %canb = func.call @has(%c6) : (i64) -> i1
    %t = arith.constant true
    %nob = arith.xori %canb, %t : i1
    %unsupp = arith.andi %wantb, %nob : i1
    %other = arith.cmpi ugt, %flags, %c1 : i64
    %r = scf.if %unsupp -> (i64) {
      %gone = func.call @absent() : () -> i1
      %enodev0 = arith.constant -19 : i64
      %e = arith.select %gone, %enodev0, %eopnotsupp : i64
      scf.yield %e : i64
    } else {
      %rr = scf.if %other -> (i64) {
        scf.yield %einval : i64
      } else {
        %z = arith.constant 0 : i8
        "llvm.intr.memset"(%req, %z, %c20) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        %type8 = arith.constant 1 : i8
        layout.store %type8, %req, @viommu_attach::@type : i8, !llvm.ptr
        %domain_32 = arith.trunci %dom : i64 to i32
        layout.store %domain_32, %req, @viommu_attach::@domain : i32, !llvm.ptr
        %endpoint_32 = arith.trunci %ep : i64 to i32
        layout.store %endpoint_32, %req, @viommu_attach::@endpoint : i32, !llvm.ptr
        %flags_32 = arith.trunci %flags : i64 to i32
        layout.store %flags_32, %req, @viommu_attach::@flags : i32, !llvm.ptr
        // Counted as attaching before the removal flag is read (both
        // sequentially consistent, against viommu_remove's flag store and
        // count read): an attach either sees the removal or is waited for.
        %ga = llvm.mlir.addressof @viommu_attaching : !llvm.ptr
        llvm.call @drv_enter(%ga) : (!llvm.ptr) -> ()
        %gcl = llvm.mlir.addressof @viommu_closing : !llvm.ptr
        %cl = llvm.load %gcl atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
        %closing = arith.cmpi ne, %cl, %c0 : i64
        %s = scf.if %closing -> (i64) {
          %enodev = arith.constant -19 : i64
          scf.yield %enodev : i64
        } else {
          %x = func.call @simple(%req, %c20) : (!llvm.ptr, i64) -> i64
          %ok = arith.cmpi eq, %x, %c0 : i64
          scf.if %ok {
            %t1 = arith.constant true
            func.call @ep_mark(%ep, %t1) : (i64, i1) -> ()
          }
          scf.yield %x : i64
        }
        llvm.call @drv_exit(%ga) : (!llvm.ptr) -> ()
        scf.yield %s : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @viommu_detach(%dom: i64, %ep: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = layout.offset @viommu_detach::@status
    %rsz = layout.size @viommu_detach
    %req = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%req, %z, %c20) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %type8 = arith.constant 2 : i8
    layout.store %type8, %req, @viommu_detach::@type : i8, !llvm.ptr
    %domain_32 = arith.trunci %dom : i64 to i32
    layout.store %domain_32, %req, @viommu_detach::@domain : i32, !llvm.ptr
    %endpoint_32 = arith.trunci %ep : i64 to i32
    layout.store %endpoint_32, %req, @viommu_detach::@endpoint : i32, !llvm.ptr
    %s = func.call @simple(%req, %c20) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %s, %c0 : i64
    scf.if %ok {
      %f = arith.constant false
      func.call @ep_mark(%ep, %f) : (i64, i1) -> ()
    }
    return %s : i64
  }

  // [iova, iova + len) is non-empty, granule-aligned (with pa) and inside
  // the input range.
  func.func private @range_ok(%iova: i64, %pa: i64, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gp = llvm.mlir.addressof @viommu_psm : !llvm.ptr
    %psm = func.call @gget(%gp) : (!llvm.ptr) -> i64
    %neg = arith.subi %c0, %psm : i64
    %gran = arith.andi %psm, %neg : i64
    %hasg = arith.cmpi ne, %gran, %c0 : i64
    %gm = arith.subi %gran, %c1 : i64
    %u = arith.ori %iova, %pa : i64
    %u2 = arith.ori %u, %len : i64
    %mis = arith.andi %u2, %gm : i64
    %aligned = arith.cmpi eq, %mis, %c0 : i64
    %nz = arith.cmpi ne, %len, %c0 : i64
    %lm1 = arith.subi %len, %c1 : i64
    %last = arith.addi %iova, %lm1 : i64
    %nowrap = arith.cmpi uge, %last, %iova : i64
    %gs = llvm.mlir.addressof @viommu_in_start : !llvm.ptr
    %ge = llvm.mlir.addressof @viommu_in_end : !llvm.ptr
    %s = func.call @gget(%gs) : (!llvm.ptr) -> i64
    %e = func.call @gget(%ge) : (!llvm.ptr) -> i64
    %lo = arith.cmpi uge, %iova, %s : i64
    %hi = arith.cmpi ule, %last, %e : i64
    %a = arith.andi %hasg, %aligned : i1
    %b = arith.andi %a, %nz : i1
    %c = arith.andi %b, %nowrap : i1
    %d = arith.andi %c, %lo : i1
    %r = arith.andi %d, %hi : i1
    return %r : i1
  }

  func.func @viommu_map(%dom: i64, %iova: i64, %pa: i64, %len: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c36 = layout.offset @viommu_map::@status
    %rsz = layout.size @viommu_map
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %req = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ok = func.call @range_ok(%iova, %pa, %len) : (i64, i64, i64) -> i1
    %nf = arith.constant -8 : i64
    %extra = arith.andi %flags, %nf : i64
    %fok = arith.cmpi eq, %extra, %c0 : i64
    %valid = arith.andi %ok, %fok : i1
    %mm = arith.andi %flags, %c4 : i64
    %wantmm = arith.cmpi ne, %mm, %c0 : i64
    %canmm = func.call @has(%c5) : (i64) -> i1
    %t = arith.constant true
    %nomm = arith.xori %canmm, %t : i1
    %unsupp = arith.andi %wantmm, %nomm : i1
    %r = scf.if %valid -> (i64) {
      %rr = scf.if %unsupp -> (i64) {
        %gone = func.call @absent() : () -> i1
        %enodev0 = arith.constant -19 : i64
        %e = arith.select %gone, %enodev0, %eopnotsupp : i64
        scf.yield %e : i64
      } else {
        %z = arith.constant 0 : i8
        "llvm.intr.memset"(%req, %z, %c36) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        %type8 = arith.constant 3 : i8
        layout.store %type8, %req, @viommu_map::@type : i8, !llvm.ptr
        %domain_32 = arith.trunci %dom : i64 to i32
        layout.store %domain_32, %req, @viommu_map::@domain : i32, !llvm.ptr
        layout.store %iova, %req, @viommu_map::@virt_start : i64, !llvm.ptr
        %lm1 = arith.subi %len, %c1 : i64
        %last = arith.addi %iova, %lm1 : i64
        layout.store %last, %req, @viommu_map::@virt_end : i64, !llvm.ptr
        layout.store %pa, %req, @viommu_map::@phys_start : i64, !llvm.ptr
        %flags_32 = arith.trunci %flags : i64 to i32
        layout.store %flags_32, %req, @viommu_map::@flags : i32, !llvm.ptr
        %s = func.call @simple(%req, %c36) : (!llvm.ptr, i64) -> i64
        scf.yield %s : i64
      }
      scf.yield %rr : i64
    } else {
      %gone = func.call @absent() : () -> i1
      %enodev0 = arith.constant -19 : i64
      %e = arith.select %gone, %enodev0, %einval : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @viommu_unmap(%dom: i64, %iova: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c28 = layout.offset @viommu_unmap::@status
    %rsz = layout.size @viommu_unmap
    %einval = arith.constant -22 : i64
    %req = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ok = func.call @range_ok(%iova, %iova, %len) : (i64, i64, i64) -> i1
    %r = scf.if %ok -> (i64) {
      %z = arith.constant 0 : i8
      "llvm.intr.memset"(%req, %z, %c28) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %type8 = arith.constant 4 : i8
      layout.store %type8, %req, @viommu_unmap::@type : i8, !llvm.ptr
      %domain_32 = arith.trunci %dom : i64 to i32
      layout.store %domain_32, %req, @viommu_unmap::@domain : i32, !llvm.ptr
      layout.store %iova, %req, @viommu_unmap::@virt_start : i64, !llvm.ptr
      %lm1 = arith.subi %len, %c1 : i64
      %last = arith.addi %iova, %lm1 : i64
      layout.store %last, %req, @viommu_unmap::@virt_end : i64, !llvm.ptr
      %s = func.call @simple(%req, %c28) : (!llvm.ptr, i64) -> i64
      scf.yield %s : i64
    } else {
      %gone = func.call @absent() : () -> i1
      %enodev0 = arith.constant -19 : i64
      %e = arith.select %gone, %enodev0, %einval : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  //===-- batched MAP / UNMAP (Linux viommu_add_req / viommu_sync_req) ---===//

  // Request-queue callback of a batched request: token = its slot, whose
  // first word is the batch; the used length (negative: the queue was
  // reset under it) is recorded in the slot's second word and the batch
  // completes when its last request has.
  func.func private @rq_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %slot = llvm.inttoptr %tok : i64 to !llvm.ptr
    %bp = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    %lp = llvm.getelementptr %slot[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %len, %lp : i64, !llvm.ptr
    %pp = layout.addr %bp, @viommu_batch::@pending : !llvm.ptr
    %old = llvm.atomicrmw sub %pp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %w = layout.addr %bp, @viommu_batch::@waiter : !llvm.ptr
      func.call @vq_waiter_complete(%w, %c0) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Bytes of one batch slot: {batch, used length}, then a MAP or UNMAP
  // request (MAP is the larger).
  func.func private @bslot_bytes() -> i64 {
    %c16 = arith.constant 16 : i64
    %c7 = arith.constant 7 : i64
    %m8 = arith.constant -8 : i64
    %rsz = layout.size @viommu_map
    %b0 = arith.addi %rsz, %c16 : i64
    %b1 = arith.addi %b0, %c7 : i64
    %b = arith.andi %b1, %m8 : i64
    return %b : i64
  }

  // The request of slot i.
  func.func private @slot_req(%slots: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c16 = arith.constant 16 : i64
    %ssz = func.call @bslot_bytes() : () -> i64
    %so = arith.muli %i, %ssz : i64
    %o = arith.addi %so, %c16 : i64
    %req = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %req : !llvm.ptr
  }

  // A fresh request in slot i of batch b: zeroed up to its tail at toff,
  // the tail's status unset (the device has not answered).
  func.func private @slot_init(%slots: !llvm.ptr, %i: i64, %b: !llvm.ptr, %toff: i64) -> !llvm.ptr {
    %c16 = arith.constant 16 : i64
    %ssz = func.call @bslot_bytes() : () -> i64
    %so = arith.muli %i, %ssz : i64
    %slot = llvm.getelementptr %slots[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %slot : !llvm.ptr, !llvm.ptr
    %req = llvm.getelementptr %slot[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%req, %z, %toff) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %tail = llvm.getelementptr %req[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %unset = arith.constant -1 : i8
    layout.store %unset, %tail, @viommu_req_tail::@status : i8, !llvm.ptr
    return %req : !llvm.ptr
  }

  // Posts requests [first, first + n) of the batch's slots (built already,
  // tails at toff), kicks once and waits for all of them; a request that
  // cannot be posted (ring full) ends the round early.  Returns how many
  // were posted (0 with *err set when none could be).
  func.func private @batch_round(%q: !llvm.ptr, %b: !llvm.ptr, %slots: !llvm.ptr, %first: i64, %n: i64, %toff: i64, %err: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sec = arith.constant 1000000000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %tsz = layout.size @viommu_req_tail
    %esz = layout.size @sg
    %sgb = arith.muli %esz, %c2 : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sg1 = llvm.getelementptr %sg[%esz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w = layout.addr %b, @viommu_batch::@waiter : !llvm.ptr
    func.call @vq_waiter_init(%w) : (!llvm.ptr) -> ()
    %pp = layout.addr %b, @viommu_batch::@pending : !llvm.ptr
    // Biased by one while posting, so no completion finishes the batch
    // before the last post.
    llvm.store %c1, %pp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %posted:2 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %go = %true) -> (i64, i1) : i64 {
      %x:2 = scf.if %go -> (i64, i1) {
        %j = arith.addi %first, %i : i64
        %req = func.call @slot_req(%slots, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %c16 = arith.constant 16 : i64
        %m16 = arith.subi %c0, %c16 : i64
        %slot = llvm.getelementptr %req[%m16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tail = llvm.getelementptr %req[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ri = llvm.ptrtoint %req : !llvm.ptr to i64
        %ti = llvm.ptrtoint %tail : !llvm.ptr to i64
        layout.store %ri, %sg, @sg::@addr : i64, !llvm.ptr
        layout.store %toff, %sg, @sg::@len : i64, !llvm.ptr
        layout.store %ti, %sg1, @sg::@addr : i64, !llvm.ptr
        layout.store %tsz, %sg1, @sg::@len : i64, !llvm.ptr
        %o = llvm.atomicrmw add %pp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %si = llvm.ptrtoint %slot : !llvm.ptr to i64
        %s = llvm.call @vq_submit(%q, %sg, %c1, %c1, %si) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %s, %c0 : i64
        %k1 = arith.addi %k, %c1 : i64
        %kk = arith.select %ok, %k1, %k : i64
        scf.if %ok {
        } else {
          %u = llvm.atomicrmw sub %pp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
          %none = arith.cmpi eq, %k, %c0 : i64
          scf.if %none {
            llvm.store %s, %err : i64, !llvm.ptr
          }
        }
        scf.yield %kk, %ok : i64, i1
      } else {
        scf.yield %k, %false : i64, i1
      }
      scf.yield %x#0, %x#1 : i64, i1
    }
    %any = arith.cmpi ne, %posted#0, %c0 : i64
    scf.if %any {
      llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    }
    // Drop the posting bias; the last completion (or this) finishes it.
    %old = llvm.atomicrmw sub %pp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      func.call @vq_waiter_complete(%w, %c0) : (!llvm.ptr, i64) -> ()
    }
    %expired = llvm.call @vq_wait_unstolen(%q, %w, %sec) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    scf.if %expired {
      // As vq_call: the queue alone when it can be reset, else the device;
      // either completes every request in flight (negative used length).
      %rq = llvm.call @vq_reset(%q) : (!llvm.ptr) -> i64
      %rok = arith.cmpi eq, %rq, %c0 : i64
      scf.if %rok {
      } else {
        %gd = llvm.mlir.addressof @viommu_dev : !llvm.ptr
        %v = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %rr = llvm.call @virtio_reset(%v) : (!llvm.ptr) -> i64
      }
    }
    %res = func.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
    return %posted#0 : i64
  }

  // The errno of slot i's request: its tail's status, or the negative used
  // length of a request a reset collected; an unanswered request (never
  // posted) is -EIO.
  func.func private @slot_errno(%slots: !llvm.ptr, %i: i64, %toff: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %req = func.call @slot_req(%slots, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %m8 = arith.constant -8 : i64
    %lp = llvm.getelementptr %req[%m8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %used = llvm.load %lp : !llvm.ptr -> i64
    %tail = llvm.getelementptr %req[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s8 = layout.load %tail, @viommu_req_tail::@status : !llvm.ptr -> i8
    %s = arith.extui %s8 : i8 to i64
    %t = llvm.mlir.addressof @viommu_errnos : !llvm.ptr
    %e = func.call @virtio_status_errno(%s, %t, %c9) : (i64, !llvm.ptr, i64) -> i64
    %neg = arith.cmpi slt, %used, %c0 : i64
    %r = arith.select %neg, %used, %e : i64
    return %r : i64
  }

  // Sends the k requests built in slots (tails at toff) in rounds of what
  // the ring holds: one kick and one wait per round.  0, or the first
  // error (posting, or a request's status).  O(k) posts, O(rounds) waits.
  func.func private @batch_send(%q: !llvm.ptr, %b: !llvm.ptr, %slots: !llvm.ptr, %k: i64, %toff: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %errp : i64, !llvm.ptr
    %done = scf.while (%at = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %at, %k : i64
      %e = llvm.load %errp : !llvm.ptr -> i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %more, %clean : i1
      scf.condition(%go) %at : i64
    } do {
    ^bb0(%at2: i64):
      %left = arith.subi %k, %at2 : i64
      %p = func.call @batch_round(%q, %b, %slots, %at2, %left, %toff, %errp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %at3 = arith.addi %at2, %p : i64
      scf.yield %at3 : i64
    }
    %e0 = llvm.load %errp : !llvm.ptr -> i64
    %st = scf.for %i = %c0 to %done step %c1 iter_args(%acc = %e0) -> (i64) : i64 {
      %e = func.call @slot_errno(%slots, %i, %toff) : (!llvm.ptr, i64, i64) -> i64
      %clean = arith.cmpi eq, %acc, %c0 : i64
      %a1 = arith.select %clean, %e, %acc : i64
      scf.yield %a1 : i64
    }
    return %st : i64
  }

  // Batch record and k slots, or null pointers (-ENOMEM) when either
  // allocation failed (both freed).
  func.func private @batch_alloc(%k: i64) -> (!llvm.ptr, !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = func.call @bslot_bytes() : () -> i64
    %all = arith.muli %ssz, %k : i64
    %bsz = layout.size @viommu_batch
    %b = llvm.call @alloc_zeroed(%bsz) : (i64) -> !llvm.ptr
    %slots = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %bn = llvm.icmp "eq" %b, %null : !llvm.ptr
    %sn = llvm.icmp "eq" %slots, %null : !llvm.ptr
    %oom = arith.ori %bn, %sn : i1
    %rb, %rs = scf.if %oom -> (!llvm.ptr, !llvm.ptr) {
      llvm.call @free(%b) : (!llvm.ptr) -> ()
      llvm.call @free(%slots) : (!llvm.ptr) -> ()
      scf.yield %null, %null : !llvm.ptr, !llvm.ptr
    } else {
      scf.yield %b, %slots : !llvm.ptr, !llvm.ptr
    }
    return %rb, %rs : !llvm.ptr, !llvm.ptr
  }

  // Maps the n runs runs[0..n) (@viommu_run {iova, pa, len}, each as
  // viommu_map takes it, one MAP each: a caller may unmap them one by
  // one, and an UNMAP must cover a mapping whole, §5.13.6.6) into domain
  // dom with one batch: the MAP requests are posted together, one kick and
  // one wait per round of what the ring holds.  0, or the first error
  // after every run the device accepted is unmapped again.  O(n) requests,
  // O(n / ring size) waits.
  func.func @viommu_map_batch(%dom: i64, %runs: !llvm.ptr, %n: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %toff = layout.offset @viommu_map::@status
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %rsz = layout.size @viommu_run
    %gq = llvm.mlir.addressof @viommu_rq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %valid = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %ro = arith.muli %i, %rsz : i64
      %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %iova = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
      %pa = layout.load %rp, @viommu_run::@pa : !llvm.ptr -> i64
      %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
      %good = func.call @range_ok(%iova, %pa, %len) : (i64, i64, i64) -> i1
      %ok1 = arith.andi %ok, %good : i1
      scf.yield %ok1 : i1
    }
    %nf = arith.constant -8 : i64
    %extra = arith.andi %flags, %nf : i64
    %fok = arith.cmpi eq, %extra, %c0 : i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %v0 = arith.andi %valid, %fok : i1
    %v1 = arith.andi %v0, %some : i1
    %mm = arith.andi %flags, %c4 : i64
    %wantmm = arith.cmpi ne, %mm, %c0 : i64
    %canmm = func.call @has(%c5) : (i64) -> i1
    %nomm = arith.xori %canmm, %true : i1
    %unsupp = arith.andi %wantmm, %nomm : i1
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %x = scf.if %v1 -> (i64) {
        %y = scf.if %unsupp -> (i64) {
          scf.yield %eopnotsupp : i64
        } else {
          %b, %slots = func.call @batch_alloc(%n) : (i64) -> (!llvm.ptr, !llvm.ptr)
          %oom = llvm.icmp "eq" %b, %null : !llvm.ptr
          %z = scf.if %oom -> (i64) {
            scf.yield %enomem : i64
          } else {
            %d32 = arith.trunci %dom : i64 to i32
            %f32 = arith.trunci %flags : i64 to i32
            %type8 = arith.constant 3 : i8
            scf.for %i = %c0 to %n step %c1 : i64 {
              %ro = arith.muli %i, %rsz : i64
              %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %iova = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
              %pa = layout.load %rp, @viommu_run::@pa : !llvm.ptr -> i64
              %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
              %lm1 = arith.subi %len, %c1 : i64
              %last = arith.addi %iova, %lm1 : i64
              %req = func.call @slot_init(%slots, %i, %b, %toff) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
              layout.store %type8, %req, @viommu_map::@type : i8, !llvm.ptr
              layout.store %d32, %req, @viommu_map::@domain : i32, !llvm.ptr
              layout.store %iova, %req, @viommu_map::@virt_start : i64, !llvm.ptr
              layout.store %last, %req, @viommu_map::@virt_end : i64, !llvm.ptr
              layout.store %pa, %req, @viommu_map::@phys_start : i64, !llvm.ptr
              layout.store %f32, %req, @viommu_map::@flags : i32, !llvm.ptr
            }
            %st = func.call @batch_send(%q, %b, %slots, %n, %toff) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %bad = arith.cmpi ne, %st, %c0 : i64
            scf.if %bad {
              // Undo the MAPs the device accepted.
              scf.for %i = %c0 to %n step %c1 : i64 {
                %e = func.call @slot_errno(%slots, %i, %toff) : (!llvm.ptr, i64, i64) -> i64
                %acc = arith.cmpi eq, %e, %c0 : i64
                scf.if %acc {
                  %req = func.call @slot_req(%slots, %i) : (!llvm.ptr, i64) -> !llvm.ptr
                  %vs = layout.load %req, @viommu_map::@virt_start : !llvm.ptr -> i64
                  %ve = layout.load %req, @viommu_map::@virt_end : !llvm.ptr -> i64
                  %l0 = arith.subi %ve, %vs : i64
                  %l = arith.addi %l0, %c1 : i64
                  %u = func.call @viommu_unmap(%dom, %vs, %l) : (i64, i64, i64) -> i64
                }
              }
            }
            llvm.call @free(%slots) : (!llvm.ptr) -> ()
            llvm.call @free(%b) : (!llvm.ptr) -> ()
            scf.yield %st : i64
          }
          scf.yield %z : i64
        }
        scf.yield %y : i64
      } else {
        %gone = func.call @absent() : () -> i1
        %e = arith.select %gone, %enodev, %einval : i64
        scf.yield %e : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Unmaps the n ranges runs[0..n) (@viommu_run, pa unused) of domain dom
  // with one batch: IOVA-contiguous neighbours merge into one UNMAP (an
  // UNMAP removes every mapping its range covers whole, §5.13.6.6), the
  // requests are posted together, one kick and one wait per round.  0 or
  // the first error.  O(n).
  func.func @viommu_unmap_batch(%dom: i64, %runs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %toff = layout.offset @viommu_unmap::@status
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %rsz = layout.size @viommu_run
    %gq = llvm.mlir.addressof @viommu_rq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %valid = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %ro = arith.muli %i, %rsz : i64
      %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %iova = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
      %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
      %good = func.call @range_ok(%iova, %iova, %len) : (i64, i64, i64) -> i1
      %ok1 = arith.andi %ok, %good : i1
      scf.yield %ok1 : i1
    }
    %some = arith.cmpi ne, %n, %c0 : i64
    %v1 = arith.andi %valid, %some : i1
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %x = scf.if %v1 -> (i64) {
        %b, %slots = func.call @batch_alloc(%n) : (i64) -> (!llvm.ptr, !llvm.ptr)
        %oom = llvm.icmp "eq" %b, %null : !llvm.ptr
        %z = scf.if %oom -> (i64) {
          scf.yield %enomem : i64
        } else {
          %d32 = arith.trunci %dom : i64 to i32
          %type8 = arith.constant 4 : i8
          // (requests, end of the last range)
          %m:2 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %ie = %c0) -> (i64, i64) : i64 {
            %ro = arith.muli %i, %rsz : i64
            %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %iova = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
            %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
            %iend = arith.addi %iova, %len : i64
            %lm1 = arith.subi %iend, %c1 : i64
            %started = arith.cmpi ne, %k, %c0 : i64
            %adj = arith.cmpi eq, %iova, %ie : i64
            %join = arith.andi %started, %adj : i1
            %k2 = scf.if %join -> (i64) {
              %km = arith.subi %k, %c1 : i64
              %req = func.call @slot_req(%slots, %km) : (!llvm.ptr, i64) -> !llvm.ptr
              layout.store %lm1, %req, @viommu_unmap::@virt_end : i64, !llvm.ptr
              scf.yield %k : i64
            } else {
              %req = func.call @slot_init(%slots, %k, %b, %toff) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
              layout.store %type8, %req, @viommu_unmap::@type : i8, !llvm.ptr
              layout.store %d32, %req, @viommu_unmap::@domain : i32, !llvm.ptr
              layout.store %iova, %req, @viommu_unmap::@virt_start : i64, !llvm.ptr
              layout.store %lm1, %req, @viommu_unmap::@virt_end : i64, !llvm.ptr
              %k1 = arith.addi %k, %c1 : i64
              scf.yield %k1 : i64
            }
            scf.yield %k2, %iend : i64, i64
          }
          %st = func.call @batch_send(%q, %b, %slots, %m#0, %toff) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
          llvm.call @free(%slots) : (!llvm.ptr) -> ()
          llvm.call @free(%b) : (!llvm.ptr) -> ()
          scf.yield %st : i64
        }
        scf.yield %z : i64
      } else {
        %gone = func.call @absent() : () -> i1
        %e = arith.select %gone, %enodev, %einval : i64
        scf.yield %e : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // PROBE (§5.13.6.8): @viommu_probe, then probe_size bytes of properties
  // and the tail written by the device.  Properties are 4-byte aligned
  // only, so their fields are read with le*_ld at layout offsets.
  func.func @viommu_probe_ep(%ep: i64, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c72 = layout.size @viommu_probe
    %tsz = layout.size @viommu_req_tail
    %phead = layout.size @viommu_prop_head
    %rmsz = layout.size @viommu_probe_resv_mem
    %c20 = arith.subi %rmsz, %phead : i64
    %otype = layout.offset @viommu_prop_head::@type
    %olength = layout.offset @viommu_prop_head::@length
    %osub = layout.offset @viommu_probe_resv_mem::@subtype
    %ostart = layout.offset @viommu_probe_resv_mem::@start
    %oend = layout.offset @viommu_probe_resv_mem::@end
    %rsz = layout.size @viommu_resv
    %eopnotsupp = arith.constant -95 : i64
    %enomem = arith.constant -12 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %canp = func.call @has(%c4) : (i64) -> i1
    %gs = llvm.mlir.addressof @viommu_probe_size : !llvm.ptr
    %ps = func.call @gget(%gs) : (!llvm.ptr) -> i64
    %r = scf.if %canp -> (i64) {
      %ilen = arith.addi %ps, %tsz : i64
      %total = arith.addi %ilen, %c72 : i64
      %buf = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
      %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %rr = scf.if %nobuf -> (i64) {
        scf.yield %enomem : i64
      } else {
        %ptype = arith.constant 5 : i8
        layout.store %ptype, %buf, @viommu_probe::@type : i8, !llvm.ptr
        %ep32 = arith.trunci %ep : i64 to i32
        layout.store %ep32, %buf, @viommu_probe::@endpoint : i32, !llvm.ptr
        %props = llvm.getelementptr %buf[%c72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s = func.call @request(%buf, %c72, %props, %ilen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %sok = arith.cmpi eq, %s, %c0 : i64
        %res = scf.if %sok -> (i64) {
          // Walk {type, length, value[length]} properties until NONE.
          %mask = arith.constant 4095 : i64
          %end:3 = scf.while (%off = %c0, %n = %c0, %bad = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
            %hdr = arith.addi %off, %phead : i64
            %room = arith.cmpi ule, %hdr, %ps : i64
            %ok = arith.cmpi eq, %bad, %c0 : i64
            %more = arith.andi %room, %ok : i1
            %go = scf.if %more -> (i1) {
              %pp = llvm.getelementptr %props[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %tp = llvm.getelementptr %pp[%otype] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %ty0 = func.call @le16_ld(%tp) : (!llvm.ptr) -> i64
              %ty = arith.andi %ty0, %mask : i64
              %notnone = arith.cmpi ne, %ty, %c0 : i64
              scf.yield %notnone : i1
            } else {
              %f = arith.constant false
              scf.yield %f : i1
            }
            scf.condition(%go) %off, %n, %bad : i64, i64, i64
          } do {
          ^bb0(%o: i64, %k: i64, %b: i64):
            %pp = llvm.getelementptr %props[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %tp = llvm.getelementptr %pp[%otype] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %ty0 = func.call @le16_ld(%tp) : (!llvm.ptr) -> i64
            %ty = arith.andi %ty0, %mask : i64
            %lp = llvm.getelementptr %pp[%olength] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %plen = func.call @le16_ld(%lp) : (!llvm.ptr) -> i64
            %vo = arith.addi %o, %phead : i64
            %next = arith.addi %vo, %plen : i64
            %fits = arith.cmpi ule, %next, %ps : i64
            %isresv = arith.cmpi eq, %ty, %c1 : i64
            %biglen = arith.cmpi uge, %plen, %c20 : i64
            %resv = arith.andi %isresv, %biglen : i1
            %take = arith.andi %resv, %fits : i1
            %store = arith.cmpi ult, %k, %max : i64
            %doit = arith.andi %take, %store : i1
            scf.if %doit {
              %sp = llvm.getelementptr %pp[%osub] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %sub8 = llvm.load %sp : !llvm.ptr -> i8
              %sub = arith.extui %sub8 : i8 to i64
              %stp = llvm.getelementptr %pp[%ostart] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %start = func.call @le64_ld(%stp) : (!llvm.ptr) -> i64
              %ep2 = llvm.getelementptr %pp[%oend] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %stop = func.call @le64_ld(%ep2) : (!llvm.ptr) -> i64
              %ko = arith.muli %k, %rsz : i64
              %p0 = llvm.getelementptr %out[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              layout.store %sub, %p0, @viommu_resv::@subtype : i64, !llvm.ptr
              layout.store %start, %p0, @viommu_resv::@start : i64, !llvm.ptr
              layout.store %stop, %p0, @viommu_resv::@end : i64, !llvm.ptr
            }
            %k1 = arith.addi %k, %c1 : i64
            %kn = arith.select %take, %k1, %k : i64
            %bn = arith.select %fits, %b, %c1 : i64
            scf.yield %next, %kn, %bn : i64, i64, i64
          }
          %malformed = arith.cmpi ne, %end#2, %c0 : i64
          %v = arith.select %malformed, %eio, %end#1 : i64
          scf.yield %v : i64
        } else {
          scf.yield %s : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    } else {
      %gone = func.call @absent() : () -> i1
      %enodev0 = arith.constant -19 : i64
      %e = arith.select %gone, %enodev0, %eopnotsupp : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @viommu_input_range(%out: !llvm.ptr) {
    %gs = llvm.mlir.addressof @viommu_in_start : !llvm.ptr
    %ge = llvm.mlir.addressof @viommu_in_end : !llvm.ptr
    %s = func.call @gget(%gs) : (!llvm.ptr) -> i64
    %e = func.call @gget(%ge) : (!llvm.ptr) -> i64
    layout.store %s, %out, @viommu_range::@first : i64, !llvm.ptr
    layout.store %e, %out, @viommu_range::@last : i64, !llvm.ptr
    return
  }


  // Reaps the event queue first (a no-op when its interrupt already did).
  func.func @viommu_faults() -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @viommu_evq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %has {
      %n = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    }
    %g = llvm.mlir.addressof @viommu_nfaults : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }

  //===-- fault events (§5.13.6.9) --------------------------------------===//

  // Posts one @viommu_fault buffer (token = buffer) on the event queue.
  func.func private @ev_post(%q: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = layout.size @viommu_fault
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%buf, %z, %c24) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %r = func.call @vq_post_in(%q, %buf, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Event queue callback: records a complete fault report, then hands the
  // buffer back to the device (also after a reset abandoned it).
  func.func private @ev_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = layout.size @viommu_fault
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %full = arith.cmpi sge, %len, %c24 : i64
    scf.if %full {
      %reason8 = layout.load %buf, @viommu_fault::@reason : !llvm.ptr -> i8
      %flags32 = layout.load %buf, @viommu_fault::@flags : !llvm.ptr -> i32
      %ep32 = layout.load %buf, @viommu_fault::@endpoint : !llvm.ptr -> i32
      %addr = layout.load %buf, @viommu_fault::@address : !llvm.ptr -> i64
      %reason = arith.extui %reason8 : i8 to i64
      %flags = arith.extui %flags32 : i32 to i64
      %ep = arith.extui %ep32 : i32 to i64
      %lf = llvm.mlir.addressof @viommu_last_fault : !llvm.ptr
      layout.store %reason, %lf, @viommu_fault_rec::@reason : i64, !llvm.ptr
      layout.store %flags, %lf, @viommu_fault_rec::@flags : i64, !llvm.ptr
      layout.store %ep, %lf, @viommu_fault_rec::@endpoint : i64, !llvm.ptr
      layout.store %addr, %lf, @viommu_fault_rec::@address : i64, !llvm.ptr
      %gn = llvm.mlir.addressof @viommu_nfaults : !llvm.ptr
      %o = llvm.atomicrmw add %gn, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %m = llvm.mlir.addressof @msg_fault : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%reason) : (i64) -> ()
      %m2 = llvm.mlir.addressof @msg_fep : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @puthex(%ep) : (i64) -> ()
      %m3 = llvm.mlir.addressof @msg_faddr : !llvm.ptr
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @puthex(%addr) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %gq = llvm.mlir.addressof @viommu_evq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %p = func.call @ev_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }

  //===-- probe ---------------------------------------------------------===//

  func.func @viommu_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c24 = layout.size @viommu_fault
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @viommu_claimed : !llvm.ptr
    %prev = llvm.atomicrmw xchg %gc, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %bound = arith.cmpi ne, %prev, %c0 : i64
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      // INPUT_RANGE | DOMAIN_RANGE | MAP_UNMAP | PROBE | MMIO |
      // BYPASS_CONFIG
      %wanted = arith.constant 119 : i64
      %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %mapbit = arith.andi %feat, %c4 : i64
        %canmap = arith.cmpi ne, %mapbit, %c0 : i64
        %r2 = scf.if %canmap -> (i64) {
          %cb = work.fn_addr @ev_done
          %rqcb = work.fn_addr @rq_done
          %rq = llvm.call @vq_create(%dev, %c0, %c0, %rqcb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %evq = llvm.call @vq_create(%dev, %c1, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %rok = llvm.icmp "ne" %rq, %null : !llvm.ptr
          %eok = llvm.icmp "ne" %evq, %null : !llvm.ptr
          %qok = arith.andi %rok, %eok : i1
          %r3 = scf.if %qok -> (i64) {
            %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
            %dok = arith.cmpi eq, %d, %c0 : i64
            %r4 = scf.if %dok -> (i64) {
              // Configuration (§5.13.4).
              %gf = llvm.mlir.addressof @viommu_feat : !llvm.ptr
              llvm.store %feat, %gf atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %opsm = layout.offset @viommu_config::@page_size_mask
              %psm = llvm.call @virtio_cfg_read64(%dev, %opsm) : (!llvm.ptr, i64) -> i64
              %gp = llvm.mlir.addressof @viommu_psm : !llvm.ptr
              llvm.store %psm, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %inr = func.call @has(%c0) : (i64) -> i1
              scf.if %inr {
                %os = layout.offset @viommu_config::@input_start
                %oe = layout.offset @viommu_config::@input_end
                %s = llvm.call @virtio_cfg_read64(%dev, %os) : (!llvm.ptr, i64) -> i64
                %e = llvm.call @virtio_cfg_read64(%dev, %oe) : (!llvm.ptr, i64) -> i64
                %gs = llvm.mlir.addressof @viommu_in_start : !llvm.ptr
                %ge = llvm.mlir.addressof @viommu_in_end : !llvm.ptr
                llvm.store %s, %gs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
                llvm.store %e, %ge atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              }
              %dr = func.call @has(%c1) : (i64) -> i1
              scf.if %dr {
                %os = layout.offset @viommu_config::@domain_start
                %oe = layout.offset @viommu_config::@domain_end
                %s0 = llvm.call @virtio_cfg_read32(%dev, %os) : (!llvm.ptr, i64) -> i64
                %e = llvm.call @virtio_cfg_read32(%dev, %oe) : (!llvm.ptr, i64) -> i64
                %gs = llvm.mlir.addressof @viommu_next_dom : !llvm.ptr
                %ge = llvm.mlir.addressof @viommu_dom_end : !llvm.ptr
                // Ids are never reused across a re-bind: a domain id
                // someone kept (io/dma.mlir's bypass domain) names no
                // other domain of a re-added IOMMU.
                %lastdom = llvm.load %gs atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
                %s = arith.maxui %s0, %lastdom : i64
                llvm.store %s, %gs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
                llvm.store %e, %ge atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              }
              %c4b = arith.constant 4 : i64
              %pr = func.call @has(%c4b) : (i64) -> i1
              scf.if %pr {
                %ops = layout.offset @viommu_config::@probe_size
                %s = llvm.call @virtio_cfg_read32(%dev, %ops) : (!llvm.ptr, i64) -> i64
                %gs = llvm.mlir.addressof @viommu_probe_size : !llvm.ptr
                llvm.store %s, %gs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              }
              %gd = llvm.mlir.addressof @viommu_dev : !llvm.ptr
              llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %gev = llvm.mlir.addressof @viommu_evq : !llvm.ptr
              llvm.store %evq, %gev atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %grq = llvm.mlir.addressof @viommu_rq : !llvm.ptr
              llvm.store %rq, %grq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              // Eight fault buffers.
              %posted = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
                %buf = llvm.call @alloc_zeroed(%c24) : (i64) -> !llvm.ptr
                %nb = llvm.icmp "eq" %buf, %null : !llvm.ptr
                %pe = scf.if %nb -> (i64) {
                  scf.yield %enomem : i64
                } else {
                  %x = func.call @ev_post(%evq, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
                  scf.yield %x : i64
                }
                %firstbad = arith.cmpi eq, %acc, %c0 : i64
                %acc1 = arith.select %firstbad, %pe, %acc : i64
                scf.yield %acc1 : i64
              }
              %pok = arith.cmpi eq, %posted, %c0 : i64
              %r5 = scf.if %pok -> (i64) {
                // Global bypass off (BYPASS_CONFIG): DMA of an endpoint
                // attached to no domain faults instead of reaching memory.
                %bc = func.call @has(%c6) : (i64) -> i1
                scf.if %bc {
                  %obp = layout.offset @viommu_config::@bypass
                  llvm.call @virtio_cfg_write8(%dev, %obp, %c0) : (!llvm.ptr, i64, i64) -> ()
                }
                %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
                llvm.call @puts(%m) : (!llvm.ptr) -> ()
                llvm.call @puthex(%psm) : (i64) -> ()
                scf.if %bc {
                  %m3 = llvm.mlir.addressof @msg_bypass : !llvm.ptr
                  llvm.call @puts(%m3) : (!llvm.ptr) -> ()
                }
                %nl = arith.constant 10 : i8
                llvm.call @putc(%nl) : (i8) -> ()
                scf.yield %c0 : i64
              } else {
                scf.yield %posted : i64
              }
              scf.yield %r5 : i64
            } else {
              scf.yield %d : i64
            }
            scf.yield %r4 : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %eopnotsupp : i64
        }
        %fail = arith.cmpi ne, %r2, %c0 : i64
        scf.if %fail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        llvm.store %c0, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %m = llvm.mlir.addressof @msg_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Forced removal (viommu_remove): every device whose endpoint is still
  // attached loses its DMA and MSI paths with the IOMMU, so it is failed
  // (virtio_close: FAILED, bus mastering off, its DMA domain left, the
  // last device's departure tearing the domain down; dma_detach takes the
  // gone IOMMU's -ENODEV as detached) and logged, and its endpoint is
  // dropped.  O(PCI functions + attached endpoints' closes).
  func.func private @fence_endpoints() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %lim = arith.constant 65536 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %nl = arith.constant 10 : i8
    %m0 = llvm.mlir.addressof @msg_orphan : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @viommu_eps : !llvm.ptr
    %n = llvm.call @pci_dev_count() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %ep = func.call @viommu_endpoint(%d) : (!llvm.ptr) -> i64
      %inr = arith.cmpi ult, %ep, %lim : i64
      %epc = arith.select %inr, %ep, %c0 : i64
      %wi = arith.shrui %epc, %c6 : i64
      %b = arith.andi %epc, %c63 : i64
      %bit = arith.shli %c1, %b : i64
      %wp = llvm.getelementptr %g[0, %wi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<1024 x i64>
      %w = llvm.load %wp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %set = arith.andi %w, %bit : i64
      %on0 = arith.cmpi ne, %set, %c0 : i64
      %on = arith.andi %on0, %inr : i1
      scf.if %on {
        %v = layout.load %d, @pci::@vdev atomic acquire : !llvm.ptr -> !llvm.ptr
        %open = llvm.icmp "ne" %v, %null : !llvm.ptr
        scf.if %open {
          llvm.call @virtio_close(%v) : (!llvm.ptr) -> ()
        }
        // A bypass endpoint (no DMA domain) is still attached.
        func.call @ep_mark(%ep, %false) : (i64, i1) -> ()
        %m = llvm.mlir.addressof @msg_epfail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @puthex(%ep) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
    }
    return
  }

  // Unbinds the bound IOMMU pci.  While the device is open an attached
  // endpoint refuses (-EBUSY: the devices it translates would lose their
  // DMA and MSI paths, so they must be detached first; the IOMMU stays
  // bound and working).  Attaches are refused (-ENODEV) from the moment
  // the removal starts; one that was already under way is waited for and
  // makes such a removal fail -EBUSY if it attached.  Otherwise the device
  // is closed (the fault buffers come back and are freed, viommu_faults
  // keeps its count), the queues and configuration are unpublished
  // (requests and every API answer -ENODEV, features read 0) and the
  // claim dropped.  A device closed under the driver (pciehp's surprise
  // removal closes it before device_remove) cannot be kept by refusing:
  // the driver is orphaned (unpublished as above, still claimed) and fails
  // the attached endpoints' devices (fence_endpoints) before the claim
  // goes.  -ENODEV when pci is not the bound IOMMU.
  func.func @viommu_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @viommu_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      %gcl = llvm.mlir.addressof @viommu_closing : !llvm.ptr
      llvm.store %c1, %gcl atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      %ga = llvm.mlir.addressof @viommu_attaching : !llvm.ptr
      llvm.call @drv_drain(%ga) : (!llvm.ptr) -> ()
      %gn = llvm.mlir.addressof @viommu_nattached : !llvm.ptr
      %na = llvm.load %gn atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %inuse = arith.cmpi ne, %na, %c0 : i64
      %closed = llvm.call @virtio_failed(%dev) : (!llvm.ptr) -> i1
      %open = arith.xori %closed, %true : i1
      %refuse = arith.andi %inuse, %open : i1
      %rr = scf.if %refuse -> (i64) {
        llvm.store %c0, %gcl atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %ebusy : i64
      } else {
        llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        %grq = llvm.mlir.addressof @viommu_rq : !llvm.ptr
        llvm.store %null, %grq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %gev = llvm.mlir.addressof @viommu_evq : !llvm.ptr
        llvm.store %null, %gev atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %gf = llvm.mlir.addressof @viommu_feat : !llvm.ptr
        llvm.store %c0, %gf atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %gp = llvm.mlir.addressof @viommu_psm : !llvm.ptr
        llvm.store %c0, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %gs = llvm.mlir.addressof @viommu_in_start : !llvm.ptr
        llvm.store %c0, %gs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %ge = llvm.mlir.addressof @viommu_in_end : !llvm.ptr
        llvm.store %m1, %ge atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %gde = llvm.mlir.addressof @viommu_dom_end : !llvm.ptr
        %u32 = arith.constant 4294967295 : i64
        llvm.store %u32, %gde atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %gps = llvm.mlir.addressof @viommu_probe_size : !llvm.ptr
        llvm.store %c0, %gps atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.if %inuse {
          func.call @fence_endpoints() : () -> ()
        }
        llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        llvm.store %c0, %gcl atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
        %gc = llvm.mlir.addressof @viommu_claimed : !llvm.ptr
        llvm.store %c0, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %m = llvm.mlir.addressof @msg_gone : !llvm.ptr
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
