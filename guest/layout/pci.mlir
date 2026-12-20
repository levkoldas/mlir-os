// PCI function record (io/pci.mlir), one per enumerated virtio function and
// one per native hot-plug port (io/pciehp.mlir); read by the virtio
// transport, DMA (io/dma.mlir) and VT-d (io/vtd_*.mlir).
module {
  // Virtio shared memory region (virtio 1.2 §4.1.4.7, VIRTIO_PCI_CAP_
  // SHARED_MEMORY_CFG): shmid, physical address (BAR + offset), length.
  layout.const @PCI_SHM_MAX = 4
  layout.struct @pci_shm expect_size 24 {
    layout.field @id : i64
    layout.field @addr : i64
    layout.field @len : i64
  }
  layout.struct @pci expect_size 296 {
    layout.field @bdf : i32             // bus << 16 | dev << 11 | fn << 8
    layout.field @pad0 : i32
    layout.field @vendor : i32
    layout.field @device : i32          // PCI device id
    layout.field @virtio_type : i32     // virtio device id
    layout.field @pad1 : i32
    layout.field @bar : i64 count 6     // BAR0..5 base addresses
    layout.field @common_cfg : i64      // virtio capabilities (§4.1.4)
    layout.field @notify_cfg : i64
    layout.field @isr_cfg : i64
    layout.field @device_cfg : i64
    layout.field @notify_mult : i32     // notify_off_multiplier
    layout.field @msix_present : i32
    layout.field @msix_table : i64      // MSI-X table address
    layout.field @msix_pba : i64        // PBA address
    layout.field @msix_cap : i64        // capability offset
    layout.field @msix_size : i64       // table size
    layout.field @irte_base : i64       // first IRTE of the block + 1, 0 none
    layout.field @domain : !llvm.ptr    // DMA domain (io/dma.mlir), null direct
    layout.field @bridge : i64          // bdf of the bridge above + 1, 0 bus 0
    layout.field @nshm : i64            // shared memory regions recorded
    layout.field @shm : @pci_shm count 4
    layout.field @msi_cap : i64         // MSI capability offset, 0 none
    layout.field @vdev : !llvm.ptr      // virtio device opened on it, null none
    layout.field @gone : i64            // 1 once its hot-plug slot dropped it
  }
  // MSI-X table entry (PCI 3.0 §6.8.2.6), in the function's BAR.
  layout.struct @msix_entry expect_size 16 {
    layout.field @addr_lo : i32
    layout.field @addr_hi : i32
    layout.field @data : i32
    layout.field @vector_ctl : i32     // bit 0 masked
  }

  // Native PCIe hot-plug slot (io/pciehp.mlir; PCIe 6.0 §6.7): one per
  // downstream or root port whose Slot Capabilities say Hot-Plug Capable.
  layout.const @PCIEHP_SLOTS = 32
  layout.const @HP_OFF = 0              // slot powered off (or never on)
  layout.const @HP_ON = 1               // powered, functions enumerated
  layout.const @HP_BLINK_OFF = 2        // button pressed: removal in 5 s
  layout.const @HP_BLINK_ON = 3         // button pressed: insertion in 5 s
  layout.const @HP_EV_EJECT = 65536     // software event: pci_slot_power_off
  layout.struct @hp_slot expect_size 224 {
    layout.field @port : !llvm.ptr      // @pci record of the port (MSI/MSI-X)
    layout.field @bdf : i64             // port bdf
    layout.field @cap : i64             // PCI Express capability offset
    layout.field @sltcap : i64          // Slot Capabilities (§7.5.3.9)
    layout.field @lnkcap : i64          // Link Capabilities (§7.5.3.6)
    layout.field @state : i64           // HP_OFF / HP_ON / HP_BLINK_*
    layout.field @events : i64          // latched Slot Status events | HP_EV_EJECT
    layout.field @button_at : i64       // end of the button's abort interval, 0 none
    layout.field @teardown_at : i64     // functions of a powered-off slot torn down then, 0 none
    layout.field @cpu : i64             // interrupt: CPU and vector (0 none)
    layout.field @vector : i64
    layout.field @irqs : i64            // hot-plug interrupts taken
    layout.field @adds : i64            // functions added since boot
    layout.field @removes : i64         // functions removed since boot
    layout.field @ack : @wait           // signalled when an eject request is done
    layout.field @wake : @wait          // the slot's task: an event or its deadline
    layout.field @timer : @timer        // that deadline
  }
}
