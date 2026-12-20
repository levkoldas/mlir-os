// Device binding (spec §9): one owner driver per virtio device.  device_init
// walks the PCI functions found by pci_init and hands each to the probe of
// the driver that owns its virtio device id (virtio 1.2 §5).  A probe
// returns 0 when it bound the device or a negative errno (-EBUSY when the
// driver already owns an instance and supports only one); the device is
// then left alone.  Before any probe, bus mastering is turned off on every
// function (a device the firmware left running cannot DMA until its driver
// has reset it and turned it back on, io/virtio.mlir), then vtd_init
// (io/vtd_unit.mlir) brings up the VT-d units of the DMAR table, so MSI-X
// messages are programmed in remappable format from the first probe on.
// IOMMUs bind first: the virtio-iommu functions (device id 23) are probed
// before every other device, so each driver's dma_attach (io/dma.mlir)
// finds the IOMMU that translates its device.  Last, device_init starts
// native PCIe hot-plug (io/pciehp.mlir, PCIe 6.0 §6.7): a function added
// to a hot-plug slot later goes through the same device_probe.
//
// Parallel probing (Linux asynchronous probing: PROBE_PREFER_ASYNCHRONOUS,
// async_schedule_dev, with async_synchronize_full as the barrier):
// device_init runs in a task after every AP is online
// (core/kernel.mlir system_start).  The functions are grouped into lanes,
// each a child task of a work.group.  A single-instance type has one
// lane probing its functions in PCI order, so its driver still binds the
// first function.  A multi-instance type (virtio-blk, virtio-input) has
// one lane per function, so N disks probe at once: the probes run without
// the type's mutex, and each driver numbers its device only after
// device_turn, which waits until every earlier function of the type (PCI
// order) has finished probing (a per-function wait object, signalled once
// the function's probe returned and its predecessor's was signalled), so
// the devices are numbered exactly as a serial probe in PCI order numbers
// them (Linux numbers asynchronously probed disks in completion order;
// here the order stays deterministic).  Different drivers' probes (each
// mostly waiting on its device: reset polls, configuration and discovery
// requests, zone reports, EDID and capsets) overlap on all CPUs.  The
// IOMMU phase (the virtio-iommu lanes) is a group of its own that
// completes before the other lanes start.  Time: O(functions^2) to form
// the lanes and turns (a few dozen functions) plus the longest lane
// instead of the sum of all probes.  Each driver's other probe and
// remove calls (hot-plug, tests, single-instance boot lanes) hold that
// virtio type's mutex (@drv_locks), so a driver never sees them overlap,
// whether they come from the boot lanes or from hot-plug slots, which
// have one task each (io/pciehp.mlir) and start after device_init.  The
// console line "device: bound N in us T" records it: 12 devices (case
// devices, 4 vCPUs pinned under SCHED_RR) in 140 / 143 / 192 ms.
//
//   device_init() -> number of devices bound
//   device_probe(pci) -> 0 bound | 1 no driver for its virtio id | -errno
//       hands one function to its driver; failures other than -EBUSY and
//       a missing driver are reported on the console
//   virtio_type_name(t) -> "net", "blk", ... | null   the short name of
//       virtio device id t's driver (null: no driver here)
//   device_turn(pci)    a multi-instance driver's probe, right before it
//       numbers the device: waits for the earlier boot functions of its
//       type (returns at once outside device_init)
//   device_remove(pci) -> 0 released | 1 its driver has no remove hook |
//       -ENODEV not bound to its driver | -EBUSY the driver keeps the
//       open device | -errno
//       the function left its hot-plug slot (io/pciehp.mlir, after
//       virtio_close) or a test unbinds a boot device: its driver closes
//       the device if still open, unpublishes it (later calls get
//       -ENODEV), waits for the callers inside, stops its tasks and
//       timers, drops its registrations and frees what the probe
//       allocated, so a single-instance driver binds the device added (or
//       probed) next like the first.  A driver may refuse (-EBUSY) only
//       while the device is open; one closed under it (pciehp) is FAILED
//       with bus mastering off already, so the driver is orphaned (every
//       API -ENODEV) and fences what depended on the device itself before
//       it completes the removal.  Remove hooks: virtio-net
//       (net_remove), virtio-console (cons_remove), virtio-rng
//       (rng_remove), virtio-balloon (balloon_remove), virtio-scsi
//       (scsi_remove), 9P (p9_remove), GPU (gpu_remove: its display task
//       joined, the renderer told), RTC (rtc_remove: its resync task
//       joined, a pending alarm dropped), vsock (vsock_remove),
//       virtio-crypto (vcrypto_remove), virtio-iommu (viommu_remove:
//       -EBUSY while an endpoint is attached; closed, the devices it
//       translated are failed and their DMA domains torn down),
//       virtio-mem (vmem_remove: -EBUSY while a block is plugged; closed,
//       the plugged memory is taken back from the page allocator, what
//       cannot be moved kept reserved; the region's slot released and
//       unmapped), virtio-sound (snd_remove), virtio-fs (fs_remove: DAX
//       mappings removed, session tables cleared), pmem (pmem_remove:
//       waits for the pmem_get references, unmaps the region), SCMI
//       (scmi_remove), NSM (nsm_remove), I2C (i2c_remove), GPIO
//       (gpio_remove), SPI (spi_remove).  Multi-instance drivers keep the
//       closed (FAILED) device in their tables and need none to bind a new
//       one.
// Events (core/evbus.mlir): a bound function posts EV_DEVICE_ADDED, a
// released one EV_DEVICE_REMOVED (a = virtio device id, b = PCI BDF, text
// = virtio_type_name); a sound device also posts EV_AUDIO_ADDED /
// EV_AUDIO_REMOVED (a = PCI BDF).  Boot probes post too: a subscriber
// that starts later finds them in the ring while it has not wrapped.
module {
  llvm.mlir.global internal constant @msg_nodrv("virtio: no driver for device id \00")
  llvm.mlir.global internal constant @msg_fail("virtio: probe failed, device id \00")
  llvm.mlir.global internal constant @msg_err(" error \00")
  llvm.mlir.global internal constant @msg_nomem("device: no memory for the probe lanes\00")
  llvm.mlir.global internal constant @msg_bound("device: bound \00")
  llvm.mlir.global internal constant @msg_us(" in us \00")
  llvm.mlir.global internal constant @n_net("net\00")
  llvm.mlir.global internal constant @n_blk("blk\00")
  llvm.mlir.global internal constant @n_console("console\00")
  llvm.mlir.global internal constant @n_rng("rng\00")
  llvm.mlir.global internal constant @n_balloon("balloon\00")
  llvm.mlir.global internal constant @n_scsi("scsi\00")
  llvm.mlir.global internal constant @n_9p("9p\00")
  llvm.mlir.global internal constant @n_gpu("gpu\00")
  llvm.mlir.global internal constant @n_rtc("rtc\00")
  llvm.mlir.global internal constant @n_input("input\00")
  llvm.mlir.global internal constant @n_vsock("vsock\00")
  llvm.mlir.global internal constant @n_crypto("crypto\00")
  llvm.mlir.global internal constant @n_iommu("iommu\00")
  llvm.mlir.global internal constant @n_mem("mem\00")
  llvm.mlir.global internal constant @n_sound("sound\00")
  llvm.mlir.global internal constant @n_fs("fs\00")
  llvm.mlir.global internal constant @n_pmem("pmem\00")
  llvm.mlir.global internal constant @n_scmi("scmi\00")
  llvm.mlir.global internal constant @n_nsm("nsm\00")
  llvm.mlir.global internal constant @n_i2c("i2c\00")
  llvm.mlir.global internal constant @n_gpio("gpio\00")
  llvm.mlir.global internal constant @n_spi("spi\00")
  // One @mutex per virtio type (DRV_TYPES of them): a driver's probes and
  // removes never overlap each other.
  llvm.mlir.global internal @drv_locks(dense<0> : tensor<448xi64>) {alignment = 64 : i64} : !llvm.array<448 x i64>
  // Publication turns of the boot functions (@probe_turn, one per PCI
  // index) while device_init's lanes run, null otherwise (device_turn).
  llvm.mlir.global internal @dev_turns() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @dev_nturns(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_virtio_type(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @net_probe(!llvm.ptr) -> i64
  llvm.func @blk_probe(!llvm.ptr) -> i64
  llvm.func @cons_probe(!llvm.ptr) -> i64
  llvm.func @rng_probe(!llvm.ptr) -> i64
  llvm.func @balloon_probe(!llvm.ptr) -> i64
  llvm.func @scsi_probe(!llvm.ptr) -> i64
  llvm.func @p9_probe(!llvm.ptr) -> i64
  llvm.func @gpu_probe(!llvm.ptr) -> i64
  llvm.func @rtc_probe(!llvm.ptr) -> i64
  llvm.func @input_probe(!llvm.ptr) -> i64
  llvm.func @vsock_probe(!llvm.ptr) -> i64
  llvm.func @vcrypto_probe(!llvm.ptr) -> i64
  llvm.func @viommu_probe(!llvm.ptr) -> i64
  llvm.func @vmem_probe(!llvm.ptr) -> i64
  llvm.func @snd_probe(!llvm.ptr) -> i64
  llvm.func @fs_probe(!llvm.ptr) -> i64
  llvm.func @pmem_probe(!llvm.ptr) -> i64
  llvm.func @nsm_probe(!llvm.ptr) -> i64
  llvm.func @scmi_probe(!llvm.ptr) -> i64
  llvm.func @i2c_probe(!llvm.ptr) -> i64
  llvm.func @gpio_probe(!llvm.ptr) -> i64
  llvm.func @spi_probe(!llvm.ptr) -> i64
  llvm.func @vtd_init() -> i64
  llvm.func @pci_bus_master(!llvm.ptr, i1)
  llvm.func @pciehp_start() -> i64
  llvm.func @net_remove(!llvm.ptr) -> i64
  llvm.func @cons_remove(!llvm.ptr) -> i64
  llvm.func @rng_remove(!llvm.ptr) -> i64
  llvm.func @p9_remove(!llvm.ptr) -> i64
  llvm.func @gpu_remove(!llvm.ptr) -> i64
  llvm.func @rtc_remove(!llvm.ptr) -> i64
  llvm.func @fs_remove(!llvm.ptr) -> i64
  llvm.func @pmem_remove(!llvm.ptr) -> i64
  llvm.func @scmi_remove(!llvm.ptr) -> i64
  llvm.func @nsm_remove(!llvm.ptr) -> i64
  llvm.func @i2c_remove(!llvm.ptr) -> i64
  llvm.func @gpio_remove(!llvm.ptr) -> i64
  llvm.func @spi_remove(!llvm.ptr) -> i64
  llvm.func @balloon_remove(!llvm.ptr) -> i64
  llvm.func @scsi_remove(!llvm.ptr) -> i64
  llvm.func @vsock_remove(!llvm.ptr) -> i64
  llvm.func @vcrypto_remove(!llvm.ptr) -> i64
  llvm.func @viommu_remove(!llvm.ptr) -> i64
  llvm.func @vmem_remove(!llvm.ptr) -> i64
  llvm.func @snd_remove(!llvm.ptr) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64

  func.func @virtio_type_name(%t: i64) -> !llvm.ptr {
    %ti = arith.index_cast %t : i64 to index
    %r = scf.index_switch %ti -> !llvm.ptr
    case 1 { %p = llvm.mlir.addressof @n_net : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 2 { %p = llvm.mlir.addressof @n_blk : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 3 { %p = llvm.mlir.addressof @n_console : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 4 { %p = llvm.mlir.addressof @n_rng : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 5 { %p = llvm.mlir.addressof @n_balloon : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 8 { %p = llvm.mlir.addressof @n_scsi : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 9 { %p = llvm.mlir.addressof @n_9p : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 16 { %p = llvm.mlir.addressof @n_gpu : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 17 { %p = llvm.mlir.addressof @n_rtc : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 18 { %p = llvm.mlir.addressof @n_input : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 19 { %p = llvm.mlir.addressof @n_vsock : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 20 { %p = llvm.mlir.addressof @n_crypto : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 23 { %p = llvm.mlir.addressof @n_iommu : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 24 { %p = llvm.mlir.addressof @n_mem : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 25 { %p = llvm.mlir.addressof @n_sound : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 26 { %p = llvm.mlir.addressof @n_fs : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 27 { %p = llvm.mlir.addressof @n_pmem : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 32 { %p = llvm.mlir.addressof @n_scmi : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 33 { %p = llvm.mlir.addressof @n_nsm : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 34 { %p = llvm.mlir.addressof @n_i2c : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 41 { %p = llvm.mlir.addressof @n_gpio : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 45 { %p = llvm.mlir.addressof @n_spi : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    default { %p = llvm.mlir.zero : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    return %r : !llvm.ptr
  }

  // Posts the binding (added) or release of `dev` (virtio type t).
  func.func private @post_device(%dev: !llvm.ptr, %t: i64, %added: i1) {
    %c0 = arith.constant 0 : i64
    %c25 = arith.constant 25 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b32 = layout.load %dev, @pci::@bdf : !llvm.ptr -> i32
    %bdf = arith.extui %b32 : i32 to i64
    %name = func.call @virtio_type_name(%t) : (i64) -> !llvm.ptr
    %named = llvm.icmp "ne" %name, %null : !llvm.ptr
    %len = scf.if %named -> (i64) {
      %l = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    %ka = layout.constant @EV_DEVICE_ADDED
    %kr = layout.constant @EV_DEVICE_REMOVED
    %k = arith.select %added, %ka, %kr : i64
    %e = llvm.call @evbus_post(%k, %t, %bdf, %name, %len) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    %snd = arith.cmpi eq, %t, %c25 : i64
    scf.if %snd {
      %sa = layout.constant @EV_AUDIO_ADDED
      %sr = layout.constant @EV_AUDIO_REMOVED
      %sk = arith.select %added, %sa, %sr : i64
      %e2 = llvm.call @evbus_post(%sk, %bdf, %c0, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  // Probe result for `dev` of virtio type `t`; 1 when no driver owns t.
  func.func private @probe(%t: i64, %dev: !llvm.ptr) -> i64 {
    %none = arith.constant 1 : i64
    %ti = arith.index_cast %t : i64 to index
    %r = scf.index_switch %ti -> i64
    case 1 {
      %x = llvm.call @net_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %x = llvm.call @blk_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 3 {
      %x = llvm.call @cons_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 4 {
      %x = llvm.call @rng_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 5 {
      %x = llvm.call @balloon_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 8 {
      %x = llvm.call @scsi_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 9 {
      %x = llvm.call @p9_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 16 {
      %x = llvm.call @gpu_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 17 {
      %x = llvm.call @rtc_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 18 {
      %x = llvm.call @input_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 19 {
      %x = llvm.call @vsock_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 20 {
      %x = llvm.call @vcrypto_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 23 {
      %x = llvm.call @viommu_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 24 {
      %x = llvm.call @vmem_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 25 {
      %x = llvm.call @snd_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 26 {
      %x = llvm.call @fs_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 27 {
      %x = llvm.call @pmem_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 32 {
      %x = llvm.call @scmi_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 33 {
      %x = llvm.call @nsm_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 34 {
      %x = llvm.call @i2c_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 41 {
      %x = llvm.call @gpio_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 45 {
      %x = llvm.call @spi_probe(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    default {
      scf.yield %none : i64
    }
    return %r : i64
  }

  // Remove hook result for `dev` of virtio type `t`; 1 when its driver has
  // none.
  func.func private @remove(%t: i64, %dev: !llvm.ptr) -> i64 {
    %none = arith.constant 1 : i64
    %ti = arith.index_cast %t : i64 to index
    %r = scf.index_switch %ti -> i64
    case 1 {
      %x = llvm.call @net_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 3 {
      %x = llvm.call @cons_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 4 {
      %x = llvm.call @rng_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 5 {
      %x = llvm.call @balloon_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 8 {
      %x = llvm.call @scsi_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 9 {
      %x = llvm.call @p9_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 16 {
      %x = llvm.call @gpu_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 17 {
      %x = llvm.call @rtc_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 19 {
      %x = llvm.call @vsock_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 20 {
      %x = llvm.call @vcrypto_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 23 {
      %x = llvm.call @viommu_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 24 {
      %x = llvm.call @vmem_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 25 {
      %x = llvm.call @snd_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 26 {
      %x = llvm.call @fs_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 27 {
      %x = llvm.call @pmem_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 32 {
      %x = llvm.call @scmi_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 33 {
      %x = llvm.call @nsm_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 34 {
      %x = llvm.call @i2c_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 41 {
      %x = llvm.call @gpio_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 45 {
      %x = llvm.call @spi_remove(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    default {
      scf.yield %none : i64
    }
    return %r : i64
  }

  // The probe/remove mutex of virtio type `t` (null past the table, where
  // no driver exists).
  func.func private @drv_lock(%t: i64) -> !llvm.ptr {
    %n = layout.constant @DRV_TYPES
    %in = arith.cmpi ult, %t, %n : i64
    %r = scf.if %in -> (!llvm.ptr) {
      %g = llvm.mlir.addressof @drv_locks : !llvm.ptr
      %sz = layout.size @mutex
      %o = arith.muli %t, %sz : i64
      %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %p : !llvm.ptr
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @drv_enter(%l: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %l, %z : !llvm.ptr
    scf.if %some {
      llvm.call @mutex_lock(%l) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @drv_leave(%l: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %l, %z : !llvm.ptr
    scf.if %some {
      llvm.call @mutex_unlock(%l) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @device_remove(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = llvm.call @pci_virtio_type(%dev) : (!llvm.ptr) -> i64
    %l = func.call @drv_lock(%t) : (i64) -> !llvm.ptr
    func.call @drv_enter(%l) : (!llvm.ptr) -> ()
    %r = func.call @remove(%t, %dev) : (i64, !llvm.ptr) -> i64
    func.call @drv_leave(%l) : (!llvm.ptr) -> ()
    %gone = arith.cmpi eq, %r, %c0 : i64
    scf.if %gone {
      %f = arith.constant false
      func.call @post_device(%dev, %t, %f) : (!llvm.ptr, i64, i1) -> ()
    }
    return %r : i64
  }

  func.func @device_probe(%dev: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %r = func.call @probe_report(%dev, %true) : (!llvm.ptr, i1) -> i64
    return %r : i64
  }

  // Multi-instance drivers (virtio-blk, virtio-input): boot probes of one
  // such type run at once, one lane per function, and publish in PCI
  // order through device_turn.
  func.func private @multi_instance(%t: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %c18 = arith.constant 18 : i64
    %b = arith.cmpi eq, %t, %c2 : i64
    %i = arith.cmpi eq, %t, %c18 : i64
    %m = arith.ori %b, %i : i1
    return %m : i1
  }

  // Called by a multi-instance driver's probe right before it publishes
  // (numbers) the device: during device_init's lanes, waits until every
  // earlier function of its type (PCI order) has finished probing, so the
  // devices are numbered as a serial probe in PCI order numbers them;
  // otherwise (hot-plug, tests) returns at once.  O(functions).
  func.func @device_turn(%pci: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gt = llvm.mlir.addressof @dev_turns : !llvm.ptr
    %turns = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %on = llvm.icmp "ne" %turns, %null : !llvm.ptr
    scf.if %on {
      %gn = llvm.mlir.addressof @dev_nturns : !llvm.ptr
      %n = llvm.load %gn {alignment = 8 : i64} : !llvm.ptr -> i64
      %sz = layout.size @probe_turn
      %prev = scf.for %i = %c0 to %n step %c1 iter_args(%pv = %null) -> (!llvm.ptr) : i64 {
        %o = arith.muli %i, %sz : i64
        %rec = llvm.getelementptr %turns[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p = layout.load %rec, @probe_turn::@pci : !llvm.ptr -> !llvm.ptr
        %mine = llvm.icmp "eq" %p, %pci : !llvm.ptr
        %pr = layout.load %rec, @probe_turn::@prev : !llvm.ptr -> !llvm.ptr
        %v = llvm.select %mine, %pr, %pv : i1, !llvm.ptr
        scf.yield %v : !llvm.ptr
      }
      %wait = llvm.icmp "ne" %prev, %null : !llvm.ptr
      scf.if %wait {
        %w = layout.addr %prev, @probe_turn::@done : !llvm.ptr
        %x = work.wait %w
      }
    }
    return
  }

  // device_probe with the type's mutex held (locked) or not (a boot lane
  // of a multi-instance type: its probes run at once and publish through
  // device_turn; no remove or hot-plug probe runs before device_init
  // returns).
  func.func private @probe_report(%dev: !llvm.ptr, %locked: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @pci_virtio_type(%dev) : (!llvm.ptr) -> i64
    %l0 = func.call @drv_lock(%t) : (i64) -> !llvm.ptr
    %l = llvm.select %locked, %l0, %null : i1, !llvm.ptr
    func.call @drv_enter(%l) : (!llvm.ptr) -> ()
    %r = func.call @probe(%t, %dev) : (i64, !llvm.ptr) -> i64
    func.call @drv_leave(%l) : (!llvm.ptr) -> ()
    %bound = arith.cmpi eq, %r, %c0 : i64
    scf.if %bound {
      %tr = arith.constant true
      func.call @post_device(%dev, %t, %tr) : (!llvm.ptr, i64, i1) -> ()
    }
    %nodrv = arith.cmpi eq, %r, %c1 : i64
    scf.if %nodrv {
      %m = llvm.mlir.addressof @msg_nodrv : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%t) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %neg = arith.cmpi slt, %r, %c0 : i64
    %notbusy = arith.cmpi ne, %r, %ebusy : i64
    %report = arith.andi %neg, %notbusy : i1
    scf.if %report {
      %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%t) : (i64) -> ()
      %e = llvm.mlir.addressof @msg_err : !llvm.ptr
      llvm.call @puts(%e) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %r : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r : i64
  }

  // Lane task: probes, in PCI order, every function of the lane's type,
  // or the lane's one function of a multi-instance type (without the
  // type's mutex), then signals its turn once the earlier functions of
  // its type are done.
  func.func private @probe_lane(%l: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = layout.load %l, @probe_lane::@type : !llvm.ptr -> i64
    %fn = layout.load %l, @probe_lane::@fn : !llvm.ptr -> i64
    %one = arith.cmpi sge, %fn, %c0 : i64
    cf.cond_br %one, ^single, ^all
  ^single:
    %false = arith.constant false
    %gt = llvm.mlir.addressof @dev_turns : !llvm.ptr
    %turns = llvm.load %gt {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @probe_turn
    %o = arith.muli %fn, %sz : i64
    %rec = llvm.getelementptr %turns[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pci = layout.load %rec, @probe_turn::@pci : !llvm.ptr -> !llvm.ptr
    %r1 = func.call @probe_report(%pci, %false) : (!llvm.ptr, i1) -> i64
    func.call @device_turn(%pci) : (!llvm.ptr) -> ()
    %done = layout.addr %rec, @probe_turn::@done : !llvm.ptr
    work.wake %done, %c1
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %b1 = arith.extui %ok1 : i1 to i64
    layout.store %b1, %l, @probe_lane::@bound : i64, !llvm.ptr
    return %c0 : i64
  ^all:
    %n = llvm.call @pci_dev_count() : () -> i64
    %b = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %dev = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %ti = llvm.call @pci_virtio_type(%dev) : (!llvm.ptr) -> i64
      %mine = arith.cmpi eq, %ti, %t : i64
      %got = scf.if %mine -> (i64) {
        %r = func.call @device_probe(%dev) : (!llvm.ptr) -> i64
        %ok = arith.cmpi eq, %r, %c0 : i64
        %inc = arith.select %ok, %c1, %c0 : i64
        scf.yield %inc : i64
      } else {
        scf.yield %c0 : i64
      }
      %acc1 = arith.addi %acc, %got : i64
      scf.yield %acc1 : i64
    }
    layout.store %b, %l, @probe_lane::@bound : i64, !llvm.ptr
    return %c0 : i64
  }

  // Runs the lanes of phase `iommu` (1: the virtio-iommu type, 0: every
  // other type) as children of one group; returns the functions bound.
  func.func private @probe_phase(%lanes: !llvm.ptr, %nl: i64, %iommu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sz = layout.size @probe_lane
    %g = work.group_new
    scf.for %i = %c0 to %nl step %c1 : i64 {
      %o = arith.muli %i, %sz : i64
      %l = llvm.getelementptr %lanes[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ph = layout.load %l, @probe_lane::@iommu : !llvm.ptr -> i64
      %now = arith.cmpi eq, %ph, %iommu : i64
      scf.if %now {
        work.group_spawn %g, @probe_lane(%l) io
      }
    }
    work.group_wait %g
    %b = scf.for %i = %c0 to %nl step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %sz : i64
      %l = llvm.getelementptr %lanes[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ph = layout.load %l, @probe_lane::@iommu : !llvm.ptr -> i64
      %now = arith.cmpi eq, %ph, %iommu : i64
      %v = layout.load %l, @probe_lane::@bound : !llvm.ptr -> i64
      %add = arith.select %now, %v, %c0 : i64
      %acc1 = arith.addi %acc, %add : i64
      scf.yield %acc1 : i64
    }
    return %b : i64
  }

  func.func @device_init() -> i64 {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.call @pci_dev_count() : () -> i64
    %off = arith.constant false
    %true = arith.constant true
    scf.for %j = %c0 to %n step %c1 : i64 {
      %d = llvm.call @pci_dev_at(%j) : (i64) -> !llvm.ptr
      llvm.call @pci_bus_master(%d, %off) : (!llvm.ptr, i1) -> ()
    }
    %units = llvm.call @vtd_init() : () -> i64
    %sz = layout.size @probe_lane
    %n1 = arith.maxui %n, %c1 : i64
    %bytes = arith.muli %n1, %sz : i64
    %lanes = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %lanes, %z : !llvm.ptr
    scf.if %nomem {
      %m = llvm.mlir.addressof @msg_nomem : !llvm.ptr
      llvm.call @r0_panic(%m, %bytes) : (!llvm.ptr, i64) -> ()
    }
    // Publication turns, one per function (used by the multi-instance
    // types' functions), each linked to the previous function of its type.
    %tsz = layout.size @probe_turn
    %tbytes = arith.muli %n1, %tsz : i64
    %turns = llvm.call @alloc_zeroed(%tbytes) : (i64) -> !llvm.ptr
    %tnomem = llvm.icmp "eq" %turns, %z : !llvm.ptr
    scf.if %tnomem {
      %m = llvm.mlir.addressof @msg_nomem : !llvm.ptr
      llvm.call @r0_panic(%m, %tbytes) : (!llvm.ptr, i64) -> ()
    }
    %c23 = arith.constant 23 : i64
    %cm1 = arith.constant -1 : i64
    // One lane per distinct single-instance type, in order of first
    // appearance, and one per function of a multi-instance type.
    // O(functions^2) for the lanes and turns (a few dozen functions).
    %nl = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %dev = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %t = llvm.call @pci_virtio_type(%dev) : (!llvm.ptr) -> i64
      %multi = func.call @multi_instance(%t) : (i64) -> i1
      %seen = scf.for %j = %c0 to %k step %c1 iter_args(%f = %off) -> (i1) : i64 {
        %o = arith.muli %j, %sz : i64
        %l = llvm.getelementptr %lanes[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lt = layout.load %l, @probe_lane::@type : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %lt, %t : i64
        %f1 = arith.ori %f, %eq : i1
        scf.yield %f1 : i1
      }
      %single = arith.xori %multi, %true : i1
      %skip = arith.andi %seen, %single : i1
      scf.if %multi {
        %to = arith.muli %i, %tsz : i64
        %rec = llvm.getelementptr %turns[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %dev, %rec, @probe_turn::@pci : !llvm.ptr, !llvm.ptr
        %prev = scf.for %j = %c0 to %i step %c1 iter_args(%pv = %z) -> (!llvm.ptr) : i64 {
          %dj = llvm.call @pci_dev_at(%j) : (i64) -> !llvm.ptr
          %tj = llvm.call @pci_virtio_type(%dj) : (!llvm.ptr) -> i64
          %same = arith.cmpi eq, %tj, %t : i64
          %jo = arith.muli %j, %tsz : i64
          %rj = llvm.getelementptr %turns[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.select %same, %rj, %pv : i1, !llvm.ptr
          scf.yield %v : !llvm.ptr
        }
        layout.store %prev, %rec, @probe_turn::@prev : !llvm.ptr, !llvm.ptr
      }
      %k1 = scf.if %skip -> (i64) {
        scf.yield %k : i64
      } else {
        %o = arith.muli %k, %sz : i64
        %l = llvm.getelementptr %lanes[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %t, %l, @probe_lane::@type : i64, !llvm.ptr
        %io = arith.cmpi eq, %t, %c23 : i64
        %iov = arith.extui %io : i1 to i64
        layout.store %iov, %l, @probe_lane::@iommu : i64, !llvm.ptr
        %fn = arith.select %multi, %i, %cm1 : i64
        layout.store %fn, %l, @probe_lane::@fn : i64, !llvm.ptr
        %kn = arith.addi %k, %c1 : i64
        scf.yield %kn : i64
      }
      scf.yield %k1 : i64
    }
    %gnt = llvm.mlir.addressof @dev_nturns : !llvm.ptr
    llvm.store %n, %gnt {alignment = 8 : i64} : i64, !llvm.ptr
    %gtt = llvm.mlir.addressof @dev_turns : !llvm.ptr
    llvm.store %turns, %gtt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    // IOMMUs bind first, so every later dma_attach finds its translator.
    %b0 = func.call @probe_phase(%lanes, %nl, %c1) : (!llvm.ptr, i64, i64) -> i64
    %b1 = func.call @probe_phase(%lanes, %nl, %c0) : (!llvm.ptr, i64, i64) -> i64
    llvm.store %z, %gtt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.call @free(%turns) : (!llvm.ptr) -> ()
    llvm.call @free(%lanes) : (!llvm.ptr) -> ()
    %bound = arith.addi %b0, %b1 : i64
    %slots = llvm.call @pciehp_start() : () -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %k1000 = arith.constant 1000 : i64
    %us = arith.divui %dt, %k1000 : i64
    %m = llvm.mlir.addressof @msg_bound : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%bound) : (i64) -> ()
    %mu = llvm.mlir.addressof @msg_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    %nlc = arith.constant 10 : i8
    llvm.call @putc(%nlc) : (i8) -> ()
    return %bound : i64
  }
}
