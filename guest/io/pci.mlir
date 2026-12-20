// PCI enumeration over the MCFG ECAM window, MSI-X and MSI programming.
//
// pci_init scans bus 0 and, breadth-first, the secondary buses of bridges
// (type 1 headers; bus numbers as the firmware assigned them) for virtio
// functions (vendor 0x1AF4) and records one device record each
// (@pci, layout/pci.mlir: bdf, ids, BARs, virtio capability addresses
// (§4.1.4), MSI-X (PCI 3.0 §6.8.2), MSI (§6.8.1), IRTE block, DMA domain,
// bridge above, the virtio device opened on it).  A bridge whose PCI
// Express capability has a slot that is Hot-Plug Capable (PCIe 6.0
// §7.5.3.9) gets a record of its own (BAR0/1, MSI-X or MSI) handed to the
// native hot-plug driver (io/pciehp.mlir), which later adds and removes
// the functions behind it with pci_add_function and @pci::@gone.
// Enumeration O(buses x 256 functions); pci_add_function O(records) for
// the reuse of a removed function's index, under a mutex (the hot-plug
// slots' tasks add functions concurrently).
//
//   pci_dev_count() -> n, pci_dev_at(i) -> record (null past the end)
//       Entries only grow or are replaced by a re-added function: a record
//       stays allocated once published (its driver may hold it).
//   pci_add_function(bdf, port) -> record | null   the virtio function at
//       bdf (behind bridge `port`, -1 on bus 0) recorded and published:
//       in the index of a removed function with the same bdf, else
//       appended (64 at most); null for other functions or when full
//   pci_virtio_type(record) -> virtio device id
//   pci_read{8,16,32}(bdf, off), pci_write{16,32}(bdf, off, v)
//                                      configuration space (ECAM)
//   pci_enable(record)                 memory decoding on, INTx off (MSI-X,
//                                      MSI or polling only)
//   pci_bus_master(record, on)         bus mastering (DMA) on or off
//   pci_msix_count(record) -> table size (0 without MSI-X)
//   pci_msix_enable(record, masked)    MSI-X enable, function mask on/off
//   pci_msix_mask(record, entry)       mask one table entry
//   pci_msix_set(record, entry, apic, vector) -> 0|-EINVAL|IOMMU errno
//       message address 0xFEE00000 | apic << 12 (physical destination,
//       fixed delivery), data = vector (edge), entry unmasked.  With VT-d
//       interrupt remapping on (io/vtd_ir.mlir) the function owns a block of
//       IRTEs, one per table entry (allocated at its first entry); the
//       entry's IRTE gets (requester id, apic, vector, edge) and the message
//       is the remappable format: address vtd_msi_address(IRTE), data 0.
//   pci_msi_set(record, apic, vector) -> 0|-ENODEV|IOMMU errno   one MSI
//       message (Multiple Message Enable 0), the same message format (a
//       one-IRTE block under remapping), vector 0 unmasked when the
//       function masks per vector, MSI enabled
//   pci_msix_release(record) -> 0|IOMMU errno   every entry masked and the
//       function's IRTE block (if any) freed: its driver gives the
//       function's interrupts up
//   pci_present(record) -> i1   the function answers config reads and its
//       hot-plug slot has not dropped it
// The hot-plug slot calls pci_slot_status and pci_slot_power_off live in
// io/pciehp.mlir.
module {
  // Serialises pci_add_function (@mutex, all zero is unlocked).
  llvm.mlir.global internal @pci_add_lock(dense<0> : tensor<7xi64>) {alignment = 16 : i64} : !llvm.array<7 x i64>
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.mlir.global external @pci_devices() {addr_space = 0 : i32, alignment = 16 : i64} : !llvm.array<64 x ptr> {
    %z = llvm.mlir.zero : !llvm.array<64 x ptr>
    llvm.return %z : !llvm.array<64 x ptr>
  }
  llvm.mlir.global external @pci_count(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @pci_msg("PCI dev \00") {addr_space = 0 : i32}
  llvm.mlir.global external @acpi_ecam() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @puthex(i64)
  llvm.func @vtd_ir_enabled() -> i1
  llvm.func @vtd_irte_alloc(i64) -> i64
  llvm.func @vtd_irte_set(i64, i64, i64, i64, i64) -> i64
  llvm.func @vtd_msi_address(i64) -> i64
  llvm.func @vtd_irte_free(i64, i64) -> i64
  llvm.func @pciehp_add_port(!llvm.ptr, i64) -> i64
  // Configuration space through the MCFG ECAM window: bdf is
  // bus << 16 | dev << 11 | fn << 8, so the function's 4 KiB page starts at
  // ecam + (bdf << 4).
  func.func private @pci_cfg(%bdf: i64, %off: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
    %ecam = llvm.load %g : !llvm.ptr -> i64
    %c4 = arith.constant 4 : i64
    %m = arith.constant 4092 : i64
    %f = arith.shli %bdf, %c4 : i64
    %o = arith.andi %off, %m : i64
    %a0 = arith.addi %ecam, %f : i64
    %a = arith.addi %a0, %o : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @pci_read32(%bdf: i64, %off: i64) -> i32 {
    %p = func.call @pci_cfg(%bdf, %off) : (i64, i64) -> !llvm.ptr
    %v = native.mmio_load %p : i32
    return %v : i32
  }
  // The byte lane of off within its dword.
  func.func private @cfg_lane(%bdf: i64, %off: i64) -> i32 {
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %w = func.call @pci_read32(%bdf, %off) : (i64, i64) -> i32
    %b = arith.andi %off, %c3 : i64
    %s = arith.muli %b, %c8 : i64
    %s32 = arith.trunci %s : i64 to i32
    %v = arith.shrui %w, %s32 : i32
    return %v : i32
  }
  func.func @pci_read16(%bdf: i64, %off: i64) -> i16 {
    %v = func.call @cfg_lane(%bdf, %off) : (i64, i64) -> i32
    %r = arith.trunci %v : i32 to i16
    return %r : i16
  }
  func.func @pci_read8(%bdf: i64, %off: i64) -> i8 {
    %v = func.call @cfg_lane(%bdf, %off) : (i64, i64) -> i32
    %r = arith.trunci %v : i32 to i8
    return %r : i8
  }
  func.func @pci_write32(%bdf: i64, %off: i64, %v: i32) {
    %p = func.call @pci_cfg(%bdf, %off) : (i64, i64) -> !llvm.ptr
    native.mmio_store %p, %v : i32
    return
  }
  func.func @pci_write16(%bdf: i64, %off: i64, %v: i16) {
    %p = func.call @ecam16(%bdf, %off) : (i64, i64) -> !llvm.ptr
    native.mmio_store %p, %v : i16
    return
  }
  func.func @pci_bdf(%bus: i64, %dev: i64, %fn: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c11 = arith.constant 11 : i64
    %c8 = arith.constant 8 : i64
    %b = arith.shli %bus, %c16 : i64
    %d = arith.shli %dev, %c11 : i64
    %f = arith.shli %fn, %c8 : i64
    %bd = arith.ori %b, %d : i64
    %r = arith.ori %bd, %f : i64
    return %r : i64
  }
  // BAR0..n-1 (config 0x10 + 4i; n is 6 for a type 0 header, 2 for a
  // bridge): I/O BARs read as 0, 64-bit memory BARs (type 10b) take the
  // next dword as the high half and skip it.
  func.func private @read_bars(%d: !llvm.ptr, %bdf: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %mmask = arith.constant -16 : i64
    %w = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %n : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %o4 = arith.muli %i, %c4 : i64
      %off = arith.addi %c16, %o4 : i64
      %lo32 = func.call @pci_read32(%bdf, %off) : (i64, i64) -> i32
      %lo = arith.extui %lo32 : i32 to i64
      %io0 = arith.andi %lo, %c1 : i64
      %io = arith.cmpi ne, %io0, %c0 : i64
      %mem = arith.andi %lo, %mmask : i64
      %base = arith.select %io, %c0, %mem : i64
      %ty = arith.andi %lo, %c6 : i64
      %is64 = arith.cmpi eq, %ty, %c4 : i64
      %v = scf.if %is64 -> (i64) {
        %ho = arith.addi %off, %c4 : i64
        %hi32 = func.call @pci_read32(%bdf, %ho) : (i64, i64) -> i32
        %hi0 = arith.extui %hi32 : i32 to i64
        %hi = arith.shli %hi0, %c32 : i64
        %x = arith.ori %base, %hi : i64
        scf.yield %x : i64
      } else {
        scf.yield %base : i64
      }
      layout.store %v, %d, @pci::@bar[%i] : i64, !llvm.ptr
      %step = arith.select %is64, %c2, %c1 : i64
      %i1 = arith.addi %i, %step : i64
      scf.yield %i1 : i64
    }
    return
  }
  // Capability list (from config 0x34): virtio PCI capabilities (vendor
  // specific, ID 9, only on a virtio function; cfg_type at +3, BAR at +4,
  // offset at +8, notify multiplier at +16; shared memory regions, cfg_type
  // 8, are the 64-bit virtio_pci_cap64 form), MSI-X (ID 0x11; table and PBA
  // BIR/offset at +4 and +8, message control bits 10:0 = table size - 1)
  // and MSI (ID 5, its offset).
  func.func private @read_caps(%d: !llvm.ptr, %bdf: i64, %virtio: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c52 = arith.constant 52 : i64
    %c255 = arith.constant 255 : i64
    %c2047 = arith.constant 2047 : i64
    %omask = arith.constant -8 : i64
    %c12 = arith.constant 12 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c8i = arith.constant 8 : i32
    %c24i = arith.constant 24 : i32
    %c255i = arith.constant 255 : i32
    %one32 = arith.constant 1 : i32
    %p8 = func.call @pci_read8(%bdf, %c52) : (i64, i64) -> i8
    %first = arith.extui %p8 : i8 to i64
    %w = scf.while (%cap = %first) : (i64) -> i64 {
      %more = arith.cmpi ne, %cap, %c0 : i64
      scf.condition(%more) %cap : i64
    } do {
    ^bb0(%cap: i64):
      %h32 = func.call @pci_read32(%bdf, %cap) : (i64, i64) -> i32
      %h = arith.extui %h32 : i32 to i64
      %id = arith.andi %h, %c255 : i64
      %nx0 = arith.shrui %h, %c8 : i64
      %next = arith.andi %nx0, %c255 : i64
      %isv0 = arith.cmpi eq, %id, %c9 : i64
      %isv = arith.andi %isv0, %virtio : i1
      %ismsi = arith.cmpi eq, %id, %c5 : i64
      scf.if %ismsi {
        layout.store %cap, %d, @pci::@msi_cap : i64, !llvm.ptr
      }
      scf.if %isv {
        %o4 = arith.addi %cap, %c4 : i64
        %w1 = func.call @pci_read32(%bdf, %o4) : (i64, i64) -> i32
        %ty32 = arith.shrui %h32, %c24i : i32
        %ty = arith.extui %ty32 : i32 to i64
        %bar32 = arith.andi %w1, %c255i : i32
        %bar = arith.extui %bar32 : i32 to i64
        %okbar = arith.cmpi ult, %bar, %c6 : i64
        scf.if %okbar {
          %bb = layout.load %d, @pci::@bar[%bar] : !llvm.ptr -> i64
          %o8 = arith.addi %cap, %c8 : i64
          %bo32 = func.call @pci_read32(%bdf, %o8) : (i64, i64) -> i32
          %bo = arith.extui %bo32 : i32 to i64
          %a = arith.addi %bb, %bo : i64
          %t = arith.index_cast %ty : i64 to index
          scf.index_switch %t
          case 1 {
            layout.store %a, %d, @pci::@common_cfg : i64, !llvm.ptr
            scf.yield
          }
          case 2 {
            layout.store %a, %d, @pci::@notify_cfg : i64, !llvm.ptr
            %o16 = arith.addi %cap, %c16 : i64
            %mult = func.call @pci_read32(%bdf, %o16) : (i64, i64) -> i32
            layout.store %mult, %d, @pci::@notify_mult : i32, !llvm.ptr
            scf.yield
          }
          case 3 {
            layout.store %a, %d, @pci::@isr_cfg : i64, !llvm.ptr
            scf.yield
          }
          case 4 {
            layout.store %a, %d, @pci::@device_cfg : i64, !llvm.ptr
            scf.yield
          }
          case 8 {
            // struct virtio_pci_cap64: id at +5, offset_hi at +16,
            // length at +12 / length_hi at +20.
            %n = layout.load %d, @pci::@nshm : !llvm.ptr -> i64
            %max = layout.constant @PCI_SHM_MAX
            %room = arith.cmpi ult, %n, %max : i64
            scf.if %room {
              %sid0 = arith.shrui %w1, %c8i : i32
              %sid1 = arith.andi %sid0, %c255i : i32
              %sid = arith.extui %sid1 : i32 to i64
              %o12 = arith.addi %cap, %c12 : i64
              %o16 = arith.addi %cap, %c16 : i64
              %o20 = arith.addi %cap, %c20 : i64
              %ll32 = func.call @pci_read32(%bdf, %o12) : (i64, i64) -> i32
              %oh32 = func.call @pci_read32(%bdf, %o16) : (i64, i64) -> i32
              %lh32 = func.call @pci_read32(%bdf, %o20) : (i64, i64) -> i32
              %ll = arith.extui %ll32 : i32 to i64
              %oh0 = arith.extui %oh32 : i32 to i64
              %lh0 = arith.extui %lh32 : i32 to i64
              %oh = arith.shli %oh0, %c32 : i64
              %lh = arith.shli %lh0, %c32 : i64
              %addr = arith.addi %a, %oh : i64
              %len = arith.ori %ll, %lh : i64
              %e = layout.addr %d, @pci::@shm[%n] : !llvm.ptr
              layout.store %sid, %e, @pci_shm::@id : i64, !llvm.ptr
              layout.store %addr, %e, @pci_shm::@addr : i64, !llvm.ptr
              layout.store %len, %e, @pci_shm::@len : i64, !llvm.ptr
              %n1 = arith.addi %n, %c1 : i64
              layout.store %n1, %d, @pci::@nshm : i64, !llvm.ptr
            }
            scf.yield
          }
          default {
          }
        }
      } else {
        %ismx = arith.cmpi eq, %id, %c17 : i64
        scf.if %ismx {
          %o4 = arith.addi %cap, %c4 : i64
          %o8 = arith.addi %cap, %c8 : i64
          %t32 = func.call @pci_read32(%bdf, %o4) : (i64, i64) -> i32
          %p32 = func.call @pci_read32(%bdf, %o8) : (i64, i64) -> i32
          %tw = arith.extui %t32 : i32 to i64
          %pw = arith.extui %p32 : i32 to i64
          %tbir = arith.andi %tw, %c7 : i64
          %toff = arith.andi %tw, %omask : i64
          %pbir = arith.andi %pw, %c7 : i64
          %poff = arith.andi %pw, %omask : i64
          %tok = arith.cmpi ult, %tbir, %c6 : i64
          %pok = arith.cmpi ult, %pbir, %c6 : i64
          %ok = arith.andi %tok, %pok : i1
          scf.if %ok {
            %tb = layout.load %d, @pci::@bar[%tbir] : !llvm.ptr -> i64
            %pb = layout.load %d, @pci::@bar[%pbir] : !llvm.ptr -> i64
            %ta = arith.addi %tb, %toff : i64
            %pa = arith.addi %pb, %poff : i64
            layout.store %ta, %d, @pci::@msix_table : i64, !llvm.ptr
            layout.store %pa, %d, @pci::@msix_pba : i64, !llvm.ptr
            layout.store %one32, %d, @pci::@msix_present : i32, !llvm.ptr
            layout.store %cap, %d, @pci::@msix_cap : i64, !llvm.ptr
            %mc0 = arith.shrui %h, %c16 : i64
            %mc = arith.andi %mc0, %c2047 : i64
            %size = arith.addi %mc, %c1 : i64
            layout.store %size, %d, @pci::@msix_size : i64, !llvm.ptr
          }
        }
      }
      scf.yield %next : i64
    }
    return
  }
  // Virtio device id from the PCI device id: modern 0x1040 + id, or the
  // transitional ids 0x1000..0x1005 and 0x1009; 0 for anything else.
  func.func private @virtio_type(%did32: i32) -> i64 {
    %did = arith.extui %did32 : i32 to i64
    %modern = arith.constant 4160 : i64
    %c0 = arith.constant 0 : i64
    %ism = arith.cmpi uge, %did, %modern : i64
    %r = scf.if %ism -> (i64) {
      %x = arith.subi %did, %modern : i64
      scf.yield %x : i64
    } else {
      %di = arith.index_cast %did : i64 to index
      %x = scf.index_switch %di -> i64
      case 4096 {
        %v = arith.constant 1 : i64
        scf.yield %v : i64
      }
      case 4097 {
        %v = arith.constant 2 : i64
        scf.yield %v : i64
      }
      case 4098 {
        %v = arith.constant 5 : i64
        scf.yield %v : i64
      }
      case 4099 {
        %v = arith.constant 3 : i64
        scf.yield %v : i64
      }
      case 4100 {
        %v = arith.constant 8 : i64
        scf.yield %v : i64
      }
      case 4101 {
        %v = arith.constant 4 : i64
        scf.yield %v : i64
      }
      case 4105 {
        %v = arith.constant 9 : i64
        scf.yield %v : i64
      }
      default {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Record of the function at bdf behind bridge `port` (-1 on bus 0):
  // ids, `nbars` BARs and the capabilities (virtio ones when `virtio`);
  // null when memory is out.
  func.func private @new_record(%bdf: i64, %port: i64, %nbars: i64, %virtio: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16i = arith.constant 16 : i32
    %ffffi = arith.constant 65535 : i32
    %z32 = arith.constant 0 : i32
    %rsz = layout.size @pci
    %rec = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %rec, %null : !llvm.ptr
    scf.if %none {
    } else {
      %id32 = func.call @pci_read32(%bdf, %c0) : (i64, i64) -> i32
      %did = arith.shrui %id32, %c16i : i32
      %ven = arith.andi %id32, %ffffi : i32
      %b32 = arith.trunci %bdf : i64 to i32
      layout.store %b32, %rec, @pci::@bdf : i32, !llvm.ptr
      layout.store %ven, %rec, @pci::@vendor : i32, !llvm.ptr
      layout.store %did, %rec, @pci::@device : i32, !llvm.ptr
      %vt = scf.if %virtio -> (i32) {
        %t = func.call @virtio_type(%did) : (i32) -> i64
        %t32 = arith.trunci %t : i64 to i32
        scf.yield %t32 : i32
      } else {
        scf.yield %z32 : i32
      }
      layout.store %vt, %rec, @pci::@virtio_type : i32, !llvm.ptr
      %pp1 = arith.addi %port, %c1 : i64
      layout.store %pp1, %rec, @pci::@bridge : i64, !llvm.ptr
      func.call @read_bars(%rec, %bdf, %nbars) : (!llvm.ptr, i64, i64) -> ()
      func.call @read_caps(%rec, %bdf, %virtio) : (!llvm.ptr, i64, i1) -> ()
    }
    return %rec : !llvm.ptr
  }

  // Index for a record of bdf: that of a removed function with the same
  // bdf (a re-added slot), else the next free one, else -1 (64 taken).
  func.func private @index_for(%bdf: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %gc = llvm.mlir.addressof @pci_count : !llvm.ptr
    %gd = llvm.mlir.addressof @pci_devices : !llvm.ptr
    %n = llvm.load %gc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %c64 : i64
    %fresh = arith.select %room, %n, %m1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %fresh) -> (i64) : i64 {
      %p = llvm.getelementptr %gd[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %d = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %b32 = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
      %b = arith.extui %b32 : i32 to i64
      %g = layout.load %d, @pci::@gone atomic acquire : !llvm.ptr -> i64
      %same = arith.cmpi eq, %b, %bdf : i64
      %dead = arith.cmpi ne, %g, %c0 : i64
      %hit0 = arith.andi %same, %dead : i1
      %first = arith.cmpi eq, %acc, %fresh : i64
      %hit = arith.andi %hit0, %first : i1
      %x = arith.select %hit, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @pci_add_function(%bdf: i64, %port: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16i = arith.constant 16 : i32
    %ffff = arith.constant 65535 : i64
    %vvirtio = arith.constant 6900 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %id32 = func.call @pci_read32(%bdf, %c0) : (i64, i64) -> i32
    %id = arith.extui %id32 : i32 to i64
    %vendor = arith.andi %id, %ffff : i64
    %did = arith.shrui %id32, %c16i : i32
    %vt = func.call @virtio_type(%did) : (i32) -> i64
    %isv = arith.cmpi eq, %vendor, %vvirtio : i64
    %known = arith.cmpi ugt, %vt, %c0 : i64
    %take = arith.andi %isv, %known : i1
    %r = scf.if %take -> (!llvm.ptr) {
      // Slots' hot-plug tasks add functions concurrently: the index choice
      // and the publication are one critical section.
      %alk = llvm.mlir.addressof @pci_add_lock : !llvm.ptr
      llvm.call @mutex_lock(%alk) : (!llvm.ptr) -> ()
      %idx = func.call @index_for(%bdf) : (i64) -> i64
      %room = arith.cmpi sge, %idx, %c0 : i64
      %x = scf.if %room -> (!llvm.ptr) {
        %t = arith.constant true
        %c6 = arith.constant 6 : i64
        %rec = func.call @new_record(%bdf, %port, %c6, %t) : (i64, i64, i64, i1) -> !llvm.ptr
        %got = llvm.icmp "ne" %rec, %null : !llvm.ptr
        scf.if %got {
          // Published complete: the record before the count that covers it.
          %gd = llvm.mlir.addressof @pci_devices : !llvm.ptr
          %gc = llvm.mlir.addressof @pci_count : !llvm.ptr
          %slot = llvm.getelementptr %gd[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %rec, %slot atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          %n = llvm.load %gc : !llvm.ptr -> i64
          %append = arith.cmpi eq, %idx, %n : i64
          scf.if %append {
            %n1 = arith.addi %n, %c1 : i64
            llvm.store %n1, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          %msg = llvm.mlir.addressof @pci_msg : !llvm.ptr
          llvm.call @puts(%msg) : (!llvm.ptr) -> ()
          llvm.call @putu64(%vt) : (i64) -> ()
          llvm.call @putc(%nl) : (i8) -> ()
        }
        scf.yield %rec : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      llvm.call @mutex_unlock(%alk) : (!llvm.ptr) -> ()
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // A bridge that is a root or downstream port (PCI Express Capabilities
  // bits 7:4 = 4 or 6) with a slot (bit 8) that is Hot-Plug Capable (Slot
  // Capabilities bit 6) goes to the hot-plug driver with a record of its
  // own (two BARs, its MSI-X or MSI capability).
  func.func private @hotplug_port(%bdf: i64, %port: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %cap = func.call @pcie_cap(%bdf) : (i64) -> i64
    %has = arith.cmpi ne, %cap, %c0 : i64
    scf.if %has {
      %fo = arith.addi %cap, %c2 : i64
      %f16 = func.call @pci_read16(%bdf, %fo) : (i64, i64) -> i16
      %flags = arith.extui %f16 : i16 to i64
      %ty0 = arith.shrui %flags, %c4 : i64
      %ty = arith.andi %ty0, %c15 : i64
      %root = arith.cmpi eq, %ty, %c4 : i64
      %down = arith.cmpi eq, %ty, %c6 : i64
      %isport = arith.ori %root, %down : i1
      %si = arith.andi %flags, %c256 : i64
      %slot = arith.cmpi ne, %si, %c0 : i64
      %so = arith.addi %cap, %c20 : i64
      %sc32 = func.call @pci_read32(%bdf, %so) : (i64, i64) -> i32
      %sc = arith.extui %sc32 : i32 to i64
      %hpc0 = arith.andi %sc, %c64 : i64
      %hpc = arith.cmpi ne, %hpc0, %c0 : i64
      %p0 = arith.andi %isport, %slot : i1
      %take = arith.andi %p0, %hpc : i1
      scf.if %take {
        %f = arith.constant false
        %rec = func.call @new_record(%bdf, %port, %c2, %f) : (i64, i64, i64, i1) -> !llvm.ptr
        %null = llvm.mlir.zero : !llvm.ptr
        %got = llvm.icmp "ne" %rec, %null : !llvm.ptr
        scf.if %got {
          %r = llvm.call @pciehp_add_port(%rec, %cap) : (!llvm.ptr, i64) -> i64
        }
      }
    }
    return
  }

  // Breadth-first over bus 0 and the secondary buses of its bridges (type 1
  // headers, bus numbers as the firmware assigned them), so every function
  // on bus 0 precedes those behind bridges.
  func.func @pci_init() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c25 = arith.constant 25 : i64
    %c32 = arith.constant 32 : i64
    %c127 = arith.constant 127 : i64
    %c256 = arith.constant 256 : i64
    %ffff = arith.constant 65535 : i64
    %m1 = arith.constant -1 : i64
    %gc = llvm.mlir.addressof @pci_count : !llvm.ptr
    llvm.store %c0, %gc : i64, !llvm.ptr
    // Queue of {bus, bridge bdf or -1}.
    %q = llvm.alloca %c256 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %q0 = llvm.getelementptr %q[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i64>
    %q1 = llvm.getelementptr %q[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i64>
    llvm.store %c0, %q0 : i64, !llvm.ptr
    llvm.store %m1, %q1 : i64, !llvm.ptr
    %w:2 = scf.while (%head = %c0, %tail = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %head, %tail : i64
      scf.condition(%more) %head, %tail : i64, i64
    } do {
    ^bb0(%h: i64, %t: i64):
      %bp = llvm.getelementptr %q[%h, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      %pp = llvm.getelementptr %q[%h, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      %bus = llvm.load %bp : !llvm.ptr -> i64
      %port = llvm.load %pp : !llvm.ptr -> i64
      %t2 = scf.for %dev = %c0 to %c32 step %c1 iter_args(%td = %t) -> (i64) : i64 {
        %t3 = scf.for %fn = %c0 to %c8 step %c1 iter_args(%tf = %td) -> (i64) : i64 {
          %bdf = func.call @pci_bdf(%bus, %dev, %fn) : (i64, i64, i64) -> i64
          %id32 = func.call @pci_read32(%bdf, %c0) : (i64, i64) -> i32
          %id = arith.extui %id32 : i32 to i64
          %vendor = arith.andi %id, %ffff : i64
          %present = arith.cmpi ne, %vendor, %ffff : i64
          %tn = scf.if %present -> (i64) {
            %rec = func.call @pci_add_function(%bdf, %port) : (i64, i64) -> !llvm.ptr
            // A bridge: queue its secondary bus.
            %hdr8 = func.call @pci_read8(%bdf, %c14) : (i64, i64) -> i8
            %hdr0 = arith.extui %hdr8 : i8 to i64
            %hdr = arith.andi %hdr0, %c127 : i64
            %bridge = arith.cmpi eq, %hdr, %c1 : i64
            scf.if %bridge {
              func.call @hotplug_port(%bdf, %port) : (i64, i64) -> ()
            }
            %sec8 = func.call @pci_read8(%bdf, %c25) : (i64, i64) -> i8
            %sec = arith.extui %sec8 : i8 to i64
            %down = arith.cmpi ugt, %sec, %bus : i64
            %qroom = arith.cmpi ult, %tf, %c256 : i64
            %b0 = arith.andi %bridge, %down : i1
            %push = arith.andi %b0, %qroom : i1
            %tq = scf.if %push -> (i64) {
              %nb = llvm.getelementptr %q[%tf, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
              %np = llvm.getelementptr %q[%tf, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
              llvm.store %sec, %nb : i64, !llvm.ptr
              llvm.store %bdf, %np : i64, !llvm.ptr
              %tf1 = arith.addi %tf, %c1 : i64
              scf.yield %tf1 : i64
            } else {
              scf.yield %tf : i64
            }
            scf.yield %tq : i64
          } else {
            scf.yield %tf : i64
          }
          scf.yield %tn : i64
        }
        scf.yield %t3 : i64
      }
      %h1 = arith.addi %h, %c1 : i64
      scf.yield %h1, %t2 : i64, i64
    }
    %r = llvm.load %gc : !llvm.ptr -> i64
    return %r : i64
  }

  func.func private @ecam16(%bdf: i64, %off: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
    %ecam = llvm.load %g : !llvm.ptr -> i64
    %c4 = arith.constant 4 : i64
    %m = arith.constant 4094 : i64
    %f = arith.shli %bdf, %c4 : i64
    %o = arith.andi %off, %m : i64
    %a0 = arith.addi %ecam, %f : i64
    %a = arith.addi %a0, %o : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @rec_bdf(%d: !llvm.ptr) -> i64 {
    %v = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func @pci_dev_count() -> i64 {
    %g = llvm.mlir.addressof @pci_count : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @pci_dev_at(%i: i64) -> !llvm.ptr {
    %n = func.call @pci_dev_count() : () -> i64
    %in = arith.cmpi ult, %i, %n : i64
    %r = scf.if %in -> (!llvm.ptr) {
      %g = llvm.mlir.addressof @pci_devices : !llvm.ptr
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %d = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      scf.yield %d : !llvm.ptr
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @pci_virtio_type(%d: !llvm.ptr) -> i64 {
    %v = layout.load %d, @pci::@virtio_type : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // Command register: memory space (bit 1), INTx disable (bit 10).
  func.func @pci_enable(%d: !llvm.ptr) {
    %bdf = func.call @rec_bdf(%d) : (!llvm.ptr) -> i64
    %c4 = arith.constant 4 : i64
    %p = func.call @ecam16(%bdf, %c4) : (i64, i64) -> !llvm.ptr
    %cmd = native.mmio_load %p : i16
    %bits = arith.constant 1026 : i16
    %n = arith.ori %cmd, %bits : i16
    native.mmio_store %p, %n : i16
    return
  }

  // Command register bit 2 (bus master).
  func.func @pci_bus_master(%d: !llvm.ptr, %on: i1) {
    %bdf = func.call @rec_bdf(%d) : (!llvm.ptr) -> i64
    %c4 = arith.constant 4 : i64
    %p = func.call @ecam16(%bdf, %c4) : (i64, i64) -> !llvm.ptr
    %cmd = native.mmio_load %p : i16
    %bm = arith.constant 4 : i16
    %nbm = arith.constant -5 : i16
    %set = arith.ori %cmd, %bm : i16
    %clr = arith.andi %cmd, %nbm : i16
    %n = arith.select %on, %set, %clr : i16
    native.mmio_store %p, %n : i16
    return
  }

  func.func @pci_msix_count(%d: !llvm.ptr) -> i64 {
    %f = layout.load %d, @pci::@msix_present : !llvm.ptr -> i32
    %z = arith.constant 0 : i32
    %has = arith.cmpi ne, %f, %z : i32
    %n = layout.load %d, @pci::@msix_size : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %r = arith.select %has, %n, %c0 : i64
    return %r : i64
  }

  // Message control (capability + 2): bit 15 enable, bit 14 function mask.
  func.func @pci_msix_enable(%d: !llvm.ptr, %masked: i1) {
    %n = func.call @pci_msix_count(%d) : (!llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %has = arith.cmpi ne, %n, %c0 : i64
    scf.if %has {
      %bdf = func.call @rec_bdf(%d) : (!llvm.ptr) -> i64
      %cap = layout.load %d, @pci::@msix_cap : !llvm.ptr -> i64
      %c2 = arith.constant 2 : i64
      %off = arith.addi %cap, %c2 : i64
      %p = func.call @ecam16(%bdf, %off) : (i64, i64) -> !llvm.ptr
      %ctl = native.mmio_load %p : i16
      %keep = arith.constant 16383 : i16
      %en = arith.constant -32768 : i16
      %fm = arith.constant 16384 : i16
      %z16 = arith.constant 0 : i16
      %k = arith.andi %ctl, %keep : i16
      %m = arith.select %masked, %fm, %z16 : i16
      %e = arith.ori %k, %en : i16
      %v = arith.ori %e, %m : i16
      native.mmio_store %p, %v : i16
    }
    return
  }

  func.func private @msix_entry(%d: !llvm.ptr, %e: i64) -> !llvm.ptr {
    %t = layout.load %d, @pci::@msix_table : !llvm.ptr -> i64
    %c16 = layout.size @msix_entry
    %o = arith.muli %e, %c16 : i64
    %a = arith.addi %t, %o : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  // Vector control (entry + 12) bit 0; the reserved bits are preserved.
  func.func private @msix_vc(%d: !llvm.ptr, %e: i64, %mask: i1) {
    %ent = func.call @msix_entry(%d, %e) : (!llvm.ptr, i64) -> !llvm.ptr
    %vcp = layout.addr %ent, @msix_entry::@vector_ctl : !llvm.ptr
    %vc = native.mmio_load %vcp : i32
    %m1 = arith.constant -2 : i32
    %one = arith.constant 1 : i32
    %z = arith.constant 0 : i32
    %k = arith.andi %vc, %m1 : i32
    %b = arith.select %mask, %one, %z : i32
    %v = arith.ori %k, %b : i32
    native.mmio_store %vcp, %v : i32
    return
  }

  func.func @pci_msix_mask(%d: !llvm.ptr, %e: i64) {
    %n = func.call @pci_msix_count(%d) : (!llvm.ptr) -> i64
    %in = arith.cmpi ult, %e, %n : i64
    scf.if %in {
      %t = arith.constant true
      func.call @msix_vc(%d, %e, %t) : (!llvm.ptr, i64, i1) -> ()
    }
    return
  }

  // MSI or MSI-X message {address, data} for entry e of d targeting
  // (apic, vector): compatibility format, or remappable through the
  // function's IRTE block (n entries, allocated with the first message).
  // The address is an errno when the IOMMU refused.
  func.func private @irq_msg(%d: !llvm.ptr, %e: i64, %n: i64, %apic: i64, %vec: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %remap = llvm.call @vtd_ir_enabled() : () -> i1
    %a, %v = scf.if %remap -> (i64, i64) {
      %b1 = layout.load %d, @pci::@irte_base : !llvm.ptr -> i64
      %fresh = arith.cmpi eq, %b1, %c0 : i64
      %base = scf.if %fresh -> (i64) {
        %x = llvm.call @vtd_irte_alloc(%n) : (i64) -> i64
        %got = arith.cmpi sge, %x, %c0 : i64
        scf.if %got {
          %x1 = arith.addi %x, %c1 : i64
          layout.store %x1, %d, @pci::@irte_base : i64, !llvm.ptr
        }
        scf.yield %x : i64
      } else {
        %x = arith.subi %b1, %c1 : i64
        scf.yield %x : i64
      }
      %have = arith.cmpi sge, %base, %c0 : i64
      %r:2 = scf.if %have -> (i64, i64) {
        %idx = arith.addi %base, %e : i64
        %bdf = func.call @rec_bdf(%d) : (!llvm.ptr) -> i64
        %rid = arith.shrui %bdf, %c8 : i64
        %st = llvm.call @vtd_irte_set(%idx, %rid, %apic, %vec, %c0) : (i64, i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %st, %c0 : i64
        %ma = llvm.call @vtd_msi_address(%idx) : (i64) -> i64
        %addr = arith.select %ok, %ma, %st : i64
        scf.yield %addr, %c0 : i64, i64
      } else {
        scf.yield %base, %c0 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    } else {
      %base = arith.constant 4276092928 : i64
      %sh = arith.shli %apic, %c12 : i64
      %addr = arith.ori %base, %sh : i64
      scf.yield %addr, %vec : i64, i64
    }
    return %a, %v : i64, i64
  }

  func.func @pci_msix_set(%d: !llvm.ptr, %e: i64, %apic: i64, %vec: i64) -> i64 {
    %n = func.call @pci_msix_count(%d) : (!llvm.ptr) -> i64
    %in = arith.cmpi ult, %e, %n : i64
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %r = scf.if %in -> (i64) {
      %t = arith.constant true
      %f = arith.constant false
      func.call @msix_vc(%d, %e, %t) : (!llvm.ptr, i64, i1) -> ()
      %addr, %data = func.call @irq_msg(%d, %e, %n, %apic, %vec) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
      %bad = arith.cmpi slt, %addr, %c0 : i64
      %rr = scf.if %bad -> (i64) {
        scf.yield %addr : i64
      } else {
        %ent = func.call @msix_entry(%d, %e) : (!llvm.ptr, i64) -> !llvm.ptr
        %a32 = arith.trunci %addr : i64 to i32
        %alo = layout.addr %ent, @msix_entry::@addr_lo : !llvm.ptr
        native.mmio_store %alo, %a32 : i32
        %hip = layout.addr %ent, @msix_entry::@addr_hi : !llvm.ptr
        %z32 = arith.constant 0 : i32
        native.mmio_store %hip, %z32 : i32
        %dp = layout.addr %ent, @msix_entry::@data : !llvm.ptr
        %v32 = arith.trunci %data : i64 to i32
        native.mmio_store %dp, %v32 : i32
        func.call @msix_vc(%d, %e, %f) : (!llvm.ptr, i64, i1) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // MSI capability (PCI 3.0 §6.8.1): message control at +2 (bit 0
  // enable, bits 6:4 Multiple Message Enable, bit 7 64-bit address, bit 8
  // per-vector masking), address at +4, upper address at +8 (64-bit), data
  // at +8 or +12, mask bits at +12 or +16.
  func.func @pci_msi_set(%d: !llvm.ptr, %apic: i64, %vec: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %enodev = arith.constant -19 : i64
    %cap = layout.load %d, @pci::@msi_cap : !llvm.ptr -> i64
    %has = arith.cmpi ne, %cap, %c0 : i64
    %r = scf.if %has -> (i64) {
      %bdf = func.call @rec_bdf(%d) : (!llvm.ptr) -> i64
      %co = arith.addi %cap, %c2 : i64
      %cp = func.call @ecam16(%bdf, %co) : (i64, i64) -> !llvm.ptr
      %ctl = native.mmio_load %cp : i16
      // Disabled, one message, while the message is rewritten.
      %keep = arith.constant -114 : i16
      %off = arith.andi %ctl, %keep : i16
      native.mmio_store %cp, %off : i16
      %addr, %data = func.call @irq_msg(%d, %c0, %c1, %apic, %vec) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
      %bad = arith.cmpi slt, %addr, %c0 : i64
      %rr = scf.if %bad -> (i64) {
        scf.yield %addr : i64
      } else {
        %c64 = arith.extui %ctl : i16 to i64
        %w64b = arith.andi %c64, %c128 : i64
        %is64 = arith.cmpi ne, %w64b, %c0 : i64
        %pvmb = arith.andi %c64, %c256 : i64
        %pvm = arith.cmpi ne, %pvmb, %c0 : i64
        %ao = arith.addi %cap, %c4 : i64
        %a32 = arith.trunci %addr : i64 to i32
        func.call @pci_write32(%bdf, %ao, %a32) : (i64, i64, i32) -> ()
        %d8 = arith.addi %cap, %c8 : i64
        %d12 = arith.addi %cap, %c12 : i64
        %d16 = arith.addi %cap, %c16 : i64
        %z32 = arith.constant 0 : i32
        scf.if %is64 {
          func.call @pci_write32(%bdf, %d8, %z32) : (i64, i64, i32) -> ()
        }
        %dof = arith.select %is64, %d12, %d8 : i64
        %v16 = arith.trunci %data : i64 to i16
        func.call @pci_write16(%bdf, %dof, %v16) : (i64, i64, i16) -> ()
        scf.if %pvm {
          %mof = arith.select %is64, %d16, %d12 : i64
          %mw = func.call @pci_read32(%bdf, %mof) : (i64, i64) -> i32
          %clr = arith.constant -2 : i32
          %mn = arith.andi %mw, %clr : i32
          func.call @pci_write32(%bdf, %mof, %mn) : (i64, i64, i32) -> ()
        }
        %en = arith.constant 1 : i16
        %on = arith.ori %off, %en : i16
        native.mmio_store %cp, %on : i16
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func @pci_msix_release(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %n = func.call @pci_msix_count(%d) : (!llvm.ptr) -> i64
    scf.for %e = %c0 to %n step %c1 : i64 {
      func.call @msix_vc(%d, %e, %t) : (!llvm.ptr, i64, i1) -> ()
    }
    %b1 = layout.load %d, @pci::@irte_base : !llvm.ptr -> i64
    %owned = arith.cmpi ne, %b1, %c0 : i64
    %r = scf.if %owned -> (i64) {
      %base = arith.subi %b1, %c1 : i64
      %x = llvm.call @vtd_irte_free(%base, %n) : (i64, i64) -> i64
      layout.store %c0, %d, @pci::@irte_base : i64, !llvm.ptr
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Offset of the PCI Express capability (ID 0x10) of function bdf, 0
  // without one (at most 48 capabilities walked).
  func.func private @pcie_cap(%bdf: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c52 = arith.constant 52 : i64
    %c252 = arith.constant 252 : i64
    %p8 = func.call @pci_read8(%bdf, %c52) : (i64, i64) -> i8
    %p0 = arith.extui %p8 : i8 to i64
    %first = arith.andi %p0, %c252 : i64
    %w:3 = scf.while (%off = %first, %k = %c0, %hit = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %valid = arith.cmpi uge, %off, %c52 : i64
      %more = arith.cmpi ult, %k, %c48 : i64
      %none = arith.cmpi eq, %hit, %c0 : i64
      %g0 = arith.andi %valid, %more : i1
      %go = arith.andi %g0, %none : i1
      scf.condition(%go) %off, %k, %hit : i64, i64, i64
    } do {
    ^bb0(%o: i64, %k2: i64, %h2: i64):
      %id8 = func.call @pci_read8(%bdf, %o) : (i64, i64) -> i8
      %id = arith.extui %id8 : i8 to i64
      %o1 = arith.addi %o, %c1 : i64
      %nx8 = func.call @pci_read8(%bdf, %o1) : (i64, i64) -> i8
      %nx0 = arith.extui %nx8 : i8 to i64
      %nx = arith.andi %nx0, %c252 : i64
      %is = arith.cmpi eq, %id, %c16 : i64
      %h3 = arith.select %is, %o, %c0 : i64
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %nx, %k3, %h3 : i64, i64, i64
    }
    return %w#2 : i64
  }

  // The function was not dropped by its hot-plug slot (io/pciehp.mlir)
  // and still answers configuration reads (vendor id != 0xFFFF).
  func.func @pci_present(%d: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %ffff = arith.constant 65535 : i64
    %g = layout.load %d, @pci::@gone atomic acquire : !llvm.ptr -> i64
    %kept = arith.cmpi eq, %g, %c0 : i64
    %r = scf.if %kept -> (i1) {
      %bdf = func.call @rec_bdf(%d) : (!llvm.ptr) -> i64
      %id32 = func.call @pci_read32(%bdf, %c0) : (i64, i64) -> i32
      %id = arith.extui %id32 : i32 to i64
      %v = arith.andi %id, %ffff : i64
      %x = arith.cmpi ne, %v, %ffff : i64
      scf.yield %x : i1
    } else {
      scf.yield %kept : i1
    }
    return %r : i1
  }
}
