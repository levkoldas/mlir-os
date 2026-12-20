// Native PCIe hot-plug (PCI Express Base 6.0 §6.7; the structure of Linux
// drivers/pci/hotplug/pciehp_{core,ctrl,hpc,pci}.c).
//
// Slots.  pci_init (io/pci.mlir) hands every root or downstream port whose
// slot is Hot-Plug Capable (Slot Capabilities bit 6, §7.5.3.9) to
// pciehp_add_port with a @pci record of the port.  pciehp_start (end of
// device_init, after VT-d and the boot probes) sets the slots up in
// parallel (one work.group child each) and gives each slot an
// interrupt: a vector on the CPU that set it up (io/msix.mlir) programmed into
// the port's MSI-X table entry named by the Interrupt Message Number of
// its PCI Express Capabilities register (§7.5.3.2), or into its MSI
// capability (pci_msix_set / pci_msi_set, remappable through VT-d when
// interrupt remapping is on).  A slot without either is left unmanaged:
// hot-plug events are never polled.  The slot then gets Presence Detect
// Changed, Data Link Layer State Changed (when the port reports Data Link
// Layer Link Active, Link Capabilities bit 20), Attention Button Pressed
// (when the slot has a button) and Hot-Plug Interrupt Enable in Slot
// Control (§7.5.3.10); stale events are acknowledged and a presence the
// slot's state does not reflect is replayed as a Presence Detect Changed
// event (so a card inserted while the system was off is configured).
//
// Interrupt (hp_irq, interrupt context): reads Slot Status (§7.5.3.11),
// writes back exactly the enabled event bits it read as set (RW1C; with
// MSI or MSI-X the port signals again only once every enabled event is
// clear, §6.7.3.4, hence up to 8 rounds), ORs them into the slot's latched
// events and wakes that slot's task.  Nothing else runs there.
//
// Workers: one task per managed slot (`io` class, spawned by pciehp_start;
// Linux threads its pciehp_ist per slot the same way), each sleeping on
// the slot's own wait object and a timer at the slot's own deadline.  A
// slot's waits (Command Completed up to 1 s, link up to 1 s, the 100 ms
// settle, the 5 s button interval, its drivers' probes and closes) hold up
// only that slot: slots are configured, probed and torn down in parallel
// (a single worker for all slots used to run them one after another).
// Slots share nothing but the PCI function table (pci_add_function
// serialises its own update) and the drivers, which serialise their own
// probes per device type (io/device.mlir).  Each task takes its slot's
// latched events and runs the slot state machine of pciehp_ctrl.c:
//   Attention Button (§6.7.1.5): a press on an ON slot blinks the Power
//     Indicator and powers the slot off after the 5 s abort interval, one
//     on an OFF slot powers it on after 5 s; a second press within the
//     interval cancels.  Button events are handled before presence and
//     link events of the same batch.
//   Presence Detect Changed / Data Link Layer State Changed: an ON (or
//     blinking-off) slot is turned off first (surprise removal: the card
//     may have been swapped); then a slot that is OFF (or blinking-on)
//     with a card present or its link up is turned on.
//   Slot on: Power Fault cleared, Power Controller on with the Power
//     Indicator blinking (one command, §6.7.3.2: each Slot Control write
//     waits for Command Completed, at most 1 s, unless the slot has No
//     Command Completed Support), Data Link Layer Link Active awaited (at
//     most 1 s, every 10 ms; 1 s flat without Link Active Reporting), then
//     100 ms before the first configuration request (§6.6.1).  The
//     secondary bus (as the firmware numbered it; unnumbered: -ENODEV) is
//     scanned at device 0, functions 0-7 when function 0 is multi-function.
//     Every memory BAR of a type 0 function is sized (PCI 3.0 §6.2.5.1,
//     decoding off) and the BARs of the slot are placed in decreasing size
//     order, each naturally aligned, from the port's windows (PCI-to-PCI
//     Bridge 1.2 §3.2.5.8-9: prefetchable BARs from the prefetchable
//     window when it fits their width, everything else from the memory
//     window; a BAR above 4 GiB is identity-mapped uncached, paging_map).
//     A function whose BARs all fit is recorded (pci_add_function) and
//     probed through device_probe (io/device.mlir), the boot path; virtio
//     drivers turn memory decoding and bus mastering on in virtio_open.
//     The Power Indicator goes on and presence or link events raised by
//     the enable itself are discarded.  No function answering: the slot is
//     powered off again.  Functions with I/O BARs keep them unassigned; a
//     bridge behind the slot is not configured.
//   Slot off: every published function behind the port is closed
//     (virtio_close on the virtio device opened on it, @pci::@vdev: a
//     present device is reset properly; a vanished one fails its reset
//     and is torn down, the surprise-removal path of io/virtio.mlir), its
//     driver releases the instance (device_remove, io/device.mlir: a
//     single-instance driver can bind the next device) and it is
//     marked gone (@pci::@gone; pci_present answers false, the record
//     stays allocated for the driver still holding it and its index is
//     reused when the slot is filled again), then Power Controller off
//     and Power Indicator off in one command (QEMU completes a device_del
//     there).
//   pci_slot_power_off (the shell's `pci eject`): the worker powers the
//     slot off at once, without closing anything first (a surprise
//     removal for the drivers), acknowledges the caller, and closes the
//     functions 1 s later, once power removal is complete (the 1 s of
//     pciehp's remove_board).
//
// Events (core/evbus.mlir): a slot turned on posts EV_HOTPLUG with a = the
// port's BDF and b = the functions configured, a slot turned off (or
// ejected) the same with b = 0; the functions' drivers post their own
// EV_DEVICE_ADDED / EV_DEVICE_REMOVED (io/device.mlir).
//
// Cost: an interrupt O(1) (at most 8 Slot Status rounds); a slot task's
// wake O(1) plus the events: slot on O(f + b^2) configuration accesses for
// f <= 8 functions and b <= 48 BARs (insertion sort), bounded waits of at
// most 1 s + 1 s + 100 ms; slot off O(records) plus each driver's close.
//
//   pciehp_add_port(port record, PCIe capability offset) -> 0|-ENOSPC|
//       -ENOMEM                       a hot-plug slot (pci_init; 32 at most)
//   pciehp_start() -> slots managed   interrupts on, one task per managed
//       slot started (device_init)
//   pci_slot_status(record) -> Slot Status of the slot above the function,
//       with a pending event folded in: bit 0 (Attention Button Pressed)
//       while a press awaits the worker or its 5 s abort interval runs,
//       bit 3 (Presence Detect Changed) while a change awaits the worker;
//       bit 6 Presence Detect State.  -ENODEV without a hot-plug slot.
//   pci_slot_power_off(record) -> 0|-ENODEV   powers the slot above the
//       function off (above); on an unmanaged slot directly, after the
//       button and presence events are acknowledged
module {
  llvm.mlir.global internal @hp_slots(dense<0> : tensor<32xi64>) {alignment = 8 : i64} : !llvm.array<32 x i64>
  llvm.mlir.global internal @hp_count(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @hexd("0123456789abcdef")
  llvm.mlir.global internal constant @m_pre("pciehp \00")
  llvm.mlir.global internal constant @m_sep(": \00")
  llvm.mlir.global internal constant @m_irq("interrupt vector \00")
  llvm.mlir.global internal constant @m_msix(" MSI-X, slot \00")
  llvm.mlir.global internal constant @m_msi(" MSI, slot \00")
  llvm.mlir.global internal constant @m_on("on\0A\00")
  llvm.mlir.global internal constant @m_off("off\0A\00")
  llvm.mlir.global internal constant @m_noirq("no MSI-X or MSI interrupt, slot not managed, error \00")
  llvm.mlir.global internal constant @m_notask("no task, slot not managed\0A\00")
  llvm.mlir.global internal constant @m_events("events 0x\00")
  llvm.mlir.global internal constant @m_btn_off("attention button: slot off in 5 s\0A\00")
  llvm.mlir.global internal constant @m_btn_on("attention button: slot on in 5 s\0A\00")
  llvm.mlir.global internal constant @m_btn_cancel("attention button: cancelled\0A\00")
  llvm.mlir.global internal constant @m_changed("presence or link changed, slot off\0A\00")
  llvm.mlir.global internal constant @m_slot_on("slot on, functions \00")
  llvm.mlir.global internal constant @m_slot_off("slot off\0A\00")
  llvm.mlir.global internal constant @m_enfail("slot enable failed, error \00")
  llvm.mlir.global internal constant @m_eject("slot powered off by request\0A\00")
  llvm.mlir.global internal constant @m_func("function \00")
  llvm.mlir.global internal constant @m_added(" added\0A\00")
  llvm.mlir.global internal constant @m_removed(" removed\0A\00")
  llvm.mlir.global internal constant @m_rmfail(": driver remove failed, error \00")
  llvm.mlir.global internal constant @m_nobar(" has a BAR the windows cannot hold\0A\00")
  llvm.mlir.global internal constant @m_nobus("no secondary bus number\0A\00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @pci_read8(i64, i64) -> i8
  llvm.func @pci_read16(i64, i64) -> i16
  llvm.func @pci_read32(i64, i64) -> i32
  llvm.func @pci_write16(i64, i64, i16)
  llvm.func @pci_write32(i64, i64, i32)
  llvm.func @pci_bdf(i64, i64, i64) -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_add_function(i64, i64) -> !llvm.ptr
  llvm.func @pci_enable(!llvm.ptr)
  llvm.func @pci_bus_master(!llvm.ptr, i1)
  llvm.func @pci_msix_count(!llvm.ptr) -> i64
  llvm.func @pci_msix_enable(!llvm.ptr, i1)
  llvm.func @pci_msix_set(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @pci_msi_set(!llvm.ptr, i64, i64) -> i64
  llvm.func @device_probe(!llvm.ptr) -> i64
  llvm.func @device_remove(!llvm.ptr) -> i64
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64

  // Posts EV_HOTPLUG for slot s: n functions configured (on) or 0 (off).
  func.func private @post_slot(%s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bdf = layout.load %s, @hp_slot::@bdf : !llvm.ptr -> i64
    %k = layout.constant @EV_HOTPLUG
    %e = llvm.call @evbus_post(%k, %bdf, %n, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    return
  }
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @irq_vector_alloc(i64) -> i64
  llvm.func @irq_register(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @irq_vector_free(i64, i64)
  llvm.func @cpu_id() -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_may_block() -> i1
  llvm.func @paging_map(i64, i64, i64) -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)

  //===-- console ---------------------------------------------------------===//

  func.func private @put_hex2(%v: i64) {
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %d = llvm.mlir.addressof @hexd : !llvm.ptr
    %h0 = arith.shrui %v, %c4 : i64
    %h = arith.andi %h0, %c15 : i64
    %l = arith.andi %v, %c15 : i64
    %ph = llvm.getelementptr %d[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ch = llvm.load %ph : !llvm.ptr -> i8
    llvm.call @putc(%ch) : (i8) -> ()
    %pl = llvm.getelementptr %d[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cl = llvm.load %pl : !llvm.ptr -> i8
    llvm.call @putc(%cl) : (i8) -> ()
    return
  }

  // bb:dd.f in hexadecimal.
  func.func private @put_bdf(%bdf: i64) {
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c255 = arith.constant 255 : i64
    %colon = arith.constant 58 : i8
    %dot = arith.constant 46 : i8
    %zero = arith.constant 48 : i8
    %b0 = arith.shrui %bdf, %c16 : i64
    %b = arith.andi %b0, %c255 : i64
    %d0 = arith.shrui %bdf, %c11 : i64
    %d = arith.andi %d0, %c31 : i64
    %f0 = arith.shrui %bdf, %c8 : i64
    %f = arith.andi %f0, %c7 : i64
    func.call @put_hex2(%b) : (i64) -> ()
    llvm.call @putc(%colon) : (i8) -> ()
    func.call @put_hex2(%d) : (i64) -> ()
    llvm.call @putc(%dot) : (i8) -> ()
    %f8 = arith.trunci %f : i64 to i8
    %fc = arith.addi %zero, %f8 : i8
    llvm.call @putc(%fc) : (i8) -> ()
    return
  }

  // "pciehp <port>: " then m.
  func.func private @say(%s: !llvm.ptr, %m: !llvm.ptr) {
    %pre = llvm.mlir.addressof @m_pre : !llvm.ptr
    llvm.call @puts(%pre) : (!llvm.ptr) -> ()
    %bdf = layout.load %s, @hp_slot::@bdf : !llvm.ptr -> i64
    func.call @put_bdf(%bdf) : (i64) -> ()
    %sep = llvm.mlir.addressof @m_sep : !llvm.ptr
    llvm.call @puts(%sep) : (!llvm.ptr) -> ()
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }

  func.func private @say_n(%s: !llvm.ptr, %m: !llvm.ptr, %n: i64) {
    %nl = arith.constant 10 : i8
    func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // "pciehp <port>: function <bdf>" then m.
  func.func private @say_fn(%s: !llvm.ptr, %bdf: i64, %m: !llvm.ptr) {
    %mf = llvm.mlir.addressof @m_func : !llvm.ptr
    func.call @say(%s, %mf) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @put_bdf(%bdf) : (i64) -> ()
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }

  //===-- slot registers --------------------------------------------------===//

  func.func private @slot_at(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @hp_slots : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %s = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @slot_count() -> i64 {
    %g = llvm.mlir.addressof @hp_count : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  // 16-bit register at `off` in the port's PCI Express capability.
  func.func private @rd16(%s: !llvm.ptr, %off: i64) -> i64 {
    %bdf = layout.load %s, @hp_slot::@bdf : !llvm.ptr -> i64
    %cap = layout.load %s, @hp_slot::@cap : !llvm.ptr -> i64
    %o = arith.addi %cap, %off : i64
    %v = llvm.call @pci_read16(%bdf, %o) : (i64, i64) -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @wr16(%s: !llvm.ptr, %off: i64, %v: i64) {
    %bdf = layout.load %s, @hp_slot::@bdf : !llvm.ptr -> i64
    %cap = layout.load %s, @hp_slot::@cap : !llvm.ptr -> i64
    %o = arith.addi %cap, %off : i64
    %v16 = arith.trunci %v : i64 to i16
    llvm.call @pci_write16(%bdf, %o, %v16) : (i64, i64, i16) -> ()
    return
  }

  // Slot Capabilities has every bit of `mask`.
  func.func private @has(%s: !llvm.ptr, %mask: i64) -> i1 {
    %sc = layout.load %s, @hp_slot::@sltcap : !llvm.ptr -> i64
    %b = arith.andi %sc, %mask : i64
    %r = arith.cmpi eq, %b, %mask : i64
    return %r : i1
  }

  // Data Link Layer Link Active Reporting Capable (Link Capabilities
  // bit 20).
  func.func private @link_reporting(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %bit = arith.constant 1048576 : i64
    %lc = layout.load %s, @hp_slot::@lnkcap : !llvm.ptr -> i64
    %b = arith.andi %lc, %bit : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  // Data Link Layer Link Active (Link Status bit 13), false without
  // reporting.
  func.func private @link_up(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c18 = arith.constant 18 : i64
    %bit = arith.constant 8192 : i64
    %rep = func.call @link_reporting(%s) : (!llvm.ptr) -> i1
    %r = scf.if %rep -> (i1) {
      %ls = func.call @rd16(%s, %c18) : (!llvm.ptr, i64) -> i64
      %b = arith.andi %ls, %bit : i64
      %x = arith.cmpi ne, %b, %c0 : i64
      scf.yield %x : i1
    } else {
      scf.yield %rep : i1
    }
    return %r : i1
  }

  // A card is present (Presence Detect State, Slot Status bit 6) or the
  // link is up.
  func.func private @occupied(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c26 = arith.constant 26 : i64
    %c64 = arith.constant 64 : i64
    %st = func.call @rd16(%s, %c26) : (!llvm.ptr, i64) -> i64
    %p = arith.andi %st, %c64 : i64
    %pds = arith.cmpi ne, %p, %c0 : i64
    %up = func.call @link_up(%s) : (!llvm.ptr) -> i1
    %r = arith.ori %pds, %up : i1
    return %r : i1
  }

  // Waits ns: asleep when the caller may block, else spinning (boot).
  func.func private @pause_ns(%ns: i64) {
    %true = arith.constant true
    %may = llvm.call @sched_may_block() : () -> i1
    scf.if %may {
      %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
    } else {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      scf.while : () -> () {
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %more = arith.cmpi ult, %el, %ns : i64
        scf.condition(%more)
      } do {
        native.pause
        scf.yield
      }
    }
    return
  }

  // One Slot Control command (§6.7.3.2): the bits of `mask` become those
  // of `val`.  Unless the slot has No Command Completed Support (Slot
  // Capabilities bit 18), Command Completed (Slot Status bit 4) is awaited
  // for at most 1 s and acknowledged; the next command may follow.
  func.func private @slot_cmd(%s: !llvm.ptr, %val: i64, %mask: i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %m1 = arith.constant -1 : i64
    %ms = arith.constant 1000000 : i64
    %sec = arith.constant 1000000000 : i64
    %nccs = arith.constant 262144 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ctl = func.call @rd16(%s, %c24) : (!llvm.ptr, i64) -> i64
    %nm = arith.xori %mask, %m1 : i64
    %keep = arith.andi %ctl, %nm : i64
    %new = arith.ori %keep, %val : i64
    func.call @wr16(%s, %c24, %new) : (!llvm.ptr, i64, i64) -> ()
    %nocc = func.call @has(%s, %nccs) : (!llvm.ptr, i64) -> i1
    scf.if %nocc {
    } else {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %done = scf.while (%k = %false) : (i1) -> i1 {
        %st = func.call @rd16(%s, %c26) : (!llvm.ptr, i64) -> i64
        %cc = arith.andi %st, %c16 : i64
        %got = arith.cmpi ne, %cc, %c0 : i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %late = arith.cmpi ugt, %el, %sec : i64
        %stop = arith.ori %got, %late : i1
        %go = arith.xori %stop, %true : i1
        scf.condition(%go) %got : i1
      } do {
      ^bb0(%x: i1):
        func.call @pause_ns(%ms) : (i64) -> ()
        scf.yield %x : i1
      }
      scf.if %done {
        func.call @wr16(%s, %c26, %c16) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Power (pi) and Attention (ai) Indicator Control, each 1 on, 2 blink,
  // 3 off, 0 unchanged; indicators the slot lacks are left alone.
  func.func private @indicators(%s: !llvm.ptr, %pi: i64, %ai: i64) {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %pip = arith.constant 16 : i64
    %aip = arith.constant 8 : i64
    %pim = arith.constant 768 : i64
    %aim = arith.constant 192 : i64
    %hp = func.call @has(%s, %pip) : (!llvm.ptr, i64) -> i1
    %ha = func.call @has(%s, %aip) : (!llvm.ptr, i64) -> i1
    %wp = arith.cmpi ne, %pi, %c0 : i64
    %wa = arith.cmpi ne, %ai, %c0 : i64
    %up = arith.andi %hp, %wp : i1
    %ua = arith.andi %ha, %wa : i1
    %pv = arith.shli %pi, %c8 : i64
    %av = arith.shli %ai, %c6 : i64
    %v1 = arith.select %up, %pv, %c0 : i64
    %v2 = arith.select %ua, %av, %c0 : i64
    %m1 = arith.select %up, %pim, %c0 : i64
    %m2 = arith.select %ua, %aim, %c0 : i64
    %val = arith.ori %v1, %v2 : i64
    %mask = arith.ori %m1, %m2 : i64
    %any = arith.cmpi ne, %mask, %c0 : i64
    scf.if %any {
      func.call @slot_cmd(%s, %val, %mask) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Power Controller off and Power Indicator off, one command.
  func.func private @power_off(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %pcp = arith.constant 2 : i64
    %pip = arith.constant 16 : i64
    %pcc = arith.constant 1024 : i64
    %pioff = arith.constant 768 : i64
    %hc = func.call @has(%s, %pcp) : (!llvm.ptr, i64) -> i1
    %hp = func.call @has(%s, %pip) : (!llvm.ptr, i64) -> i1
    %v1 = arith.select %hc, %pcc, %c0 : i64
    %v2 = arith.select %hp, %pioff, %c0 : i64
    %v = arith.ori %v1, %v2 : i64
    %any = arith.cmpi ne, %v, %c0 : i64
    scf.if %any {
      func.call @slot_cmd(%s, %v, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- slot off --------------------------------------------------------===//

  // Closes every published function behind the port, lets its driver
  // release it (device_remove) and marks it gone.
  func.func private @teardown(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %bdf = layout.load %s, @hp_slot::@bdf : !llvm.ptr -> i64
    %port1 = arith.addi %bdf, %c1 : i64
    %n = llvm.call @pci_dev_count() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %br = layout.load %d, @pci::@bridge : !llvm.ptr -> i64
      %g = layout.load %d, @pci::@gone atomic acquire : !llvm.ptr -> i64
      %below = arith.cmpi eq, %br, %port1 : i64
      %live = arith.cmpi eq, %g, %c0 : i64
      %mine = arith.andi %below, %live : i1
      scf.if %mine {
        %v = layout.load %d, @pci::@vdev atomic acquire : !llvm.ptr -> !llvm.ptr
        %open = llvm.icmp "ne" %v, %null : !llvm.ptr
        scf.if %open {
          llvm.call @virtio_close(%v) : (!llvm.ptr) -> ()
          %rm = llvm.call @device_remove(%d) : (!llvm.ptr) -> i64
          %b32r = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
          %fbr = arith.extui %b32r : i32 to i64
          %enodev = arith.constant -19 : i64
          %bad0 = arith.cmpi slt, %rm, %c0 : i64
          %unbound = arith.cmpi eq, %rm, %enodev : i64
          %bound = arith.xori %unbound, %c1true : i1
          %bad = arith.andi %bad0, %bound : i1
          scf.if %bad {
            %pos = arith.subi %c0, %rm : i64
            %mf = llvm.mlir.addressof @m_rmfail : !llvm.ptr
            func.call @say_fn(%s, %fbr, %mf) : (!llvm.ptr, i64, !llvm.ptr) -> ()
            llvm.call @putu64(%pos) : (i64) -> ()
            %nl = arith.constant 10 : i8
            llvm.call @putc(%nl) : (i8) -> ()
          }
        }
        layout.store %c1, %d, @pci::@gone atomic release : i64, !llvm.ptr
        %rp = layout.addr %s, @hp_slot::@removes : !llvm.ptr
        %o = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
        %b32 = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
        %fb = arith.extui %b32 : i32 to i64
        %mr = llvm.mlir.addressof @m_removed : !llvm.ptr
        func.call @say_fn(%s, %fb, %mr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      }
    }
    return
  }

  func.func private @disable(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %off = layout.constant @HP_OFF
    func.call @teardown(%s) : (!llvm.ptr) -> ()
    func.call @power_off(%s) : (!llvm.ptr) -> ()
    layout.store %off, %s, @hp_slot::@state : i64, !llvm.ptr
    layout.store %c0, %s, @hp_slot::@button_at : i64, !llvm.ptr
    layout.store %c0, %s, @hp_slot::@teardown_at : i64, !llvm.ptr
    %m = llvm.mlir.addressof @m_slot_off : !llvm.ptr
    func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @post_slot(%s, %c0) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- slot on ---------------------------------------------------------===//

  // Link up (at most 1 s) and the 100 ms of §6.6.1: 0 or -ETIMEDOUT.
  func.func private @wait_link(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ms10 = arith.constant 10000000 : i64
    %ms100 = arith.constant 100000000 : i64
    %sec = arith.constant 1000000000 : i64
    %etimedout = arith.constant -110 : i64
    %rep = func.call @link_reporting(%s) : (!llvm.ptr) -> i1
    %r = scf.if %rep -> (i64) {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %up = scf.while (%k = %false) : (i1) -> i1 {
        %u = func.call @link_up(%s) : (!llvm.ptr) -> i1
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %late = arith.cmpi ugt, %el, %sec : i64
        %stop = arith.ori %u, %late : i1
        %go = arith.xori %stop, %true : i1
        scf.condition(%go) %u : i1
      } do {
      ^bb0(%x: i1):
        func.call @pause_ns(%ms10) : (i64) -> ()
        scf.yield %x : i1
      }
      %x = arith.select %up, %c0, %etimedout : i64
      scf.yield %x : i64
    } else {
      func.call @pause_ns(%sec) : (i64) -> ()
      scf.yield %c0 : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      func.call @pause_ns(%ms100) : (i64) -> ()
    }
    return %r : i64
  }

  // Sizes the memory BARs of type 0 function fb (decoding off) into rows
  // {bdf, BAR offset, size, flags: bit 0 64-bit, bit 1 prefetchable} of
  // tab from row n (48 rows at most); the next free row.
  func.func private @size_bars(%fb: i64, %tab: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %m1 = arith.constant -1 : i64
    %m16 = arith.constant -16 : i64
    %lo32 = arith.constant 4294967295 : i64
    %ones = arith.constant -1 : i32
    %cmd16 = llvm.call @pci_read16(%fb, %c4) : (i64, i64) -> i16
    %nodec = arith.constant -4 : i16
    %cmd0 = arith.andi %cmd16, %nodec : i16
    llvm.call @pci_write16(%fb, %c4, %cmd0) : (i64, i64, i16) -> ()
    %w:2 = scf.while (%i = %c0, %k = %n) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %c6 : i64
      scf.condition(%more) %i, %k : i64, i64
    } do {
    ^bb0(%i2: i64, %k2: i64):
      %o4 = arith.muli %i2, %c4 : i64
      %off = arith.addi %c16, %o4 : i64
      %orig32 = llvm.call @pci_read32(%fb, %off) : (i64, i64) -> i32
      %orig = arith.extui %orig32 : i32 to i64
      %io0 = arith.andi %orig, %c1 : i64
      %io = arith.cmpi ne, %io0, %c0 : i64
      %ty = arith.andi %orig, %c6 : i64
      %is64m = arith.cmpi eq, %ty, %c4 : i64
      %notio = arith.cmpi eq, %io0, %c0 : i64
      %is64 = arith.andi %is64m, %notio : i1
      %pf0 = arith.andi %orig, %c8 : i64
      %pref = arith.cmpi ne, %pf0, %c0 : i64
      %ho = arith.addi %off, %c4 : i64
      %k3 = scf.if %notio -> (i64) {
        llvm.call @pci_write32(%fb, %off, %ones) : (i64, i64, i32) -> ()
        %l32 = llvm.call @pci_read32(%fb, %off) : (i64, i64) -> i32
        llvm.call @pci_write32(%fb, %off, %orig32) : (i64, i64, i32) -> ()
        %l0 = arith.extui %l32 : i32 to i64
        %l = arith.andi %l0, %m16 : i64
        %h = scf.if %is64 -> (i64) {
          %oh = llvm.call @pci_read32(%fb, %ho) : (i64, i64) -> i32
          llvm.call @pci_write32(%fb, %ho, %ones) : (i64, i64, i32) -> ()
          %h32 = llvm.call @pci_read32(%fb, %ho) : (i64, i64) -> i32
          llvm.call @pci_write32(%fb, %ho, %oh) : (i64, i64, i32) -> ()
          %hx = arith.extui %h32 : i32 to i64
          scf.yield %hx : i64
        } else {
          scf.yield %lo32 : i64
        }
        %hs = arith.shli %h, %c32 : i64
        %mask = arith.ori %hs, %l : i64
        %nmask = arith.xori %mask, %m1 : i64
        %size = arith.addi %nmask, %c1 : i64
        // Implemented: some address bit is writable.
        %lnz = arith.cmpi ne, %l, %c0 : i64
        %hnz0 = arith.cmpi ne, %h, %c0 : i64
        %hnz = arith.andi %is64, %hnz0 : i1
        %impl = arith.ori %lnz, %hnz : i1
        %room = arith.cmpi ult, %k2, %c48 : i64
        %take = arith.andi %impl, %room : i1
        %kk = scf.if %take -> (i64) {
          %row = llvm.getelementptr %tab[%k2, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %r1 = llvm.getelementptr %tab[%k2, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %r2 = llvm.getelementptr %tab[%k2, 2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %r3 = llvm.getelementptr %tab[%k2, 3] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %f64 = arith.extui %is64 : i1 to i64
          %fpf = arith.extui %pref : i1 to i64
          %fpf2 = arith.shli %fpf, %c1 : i64
          %fl = arith.ori %f64, %fpf2 : i64
          llvm.store %fb, %row : i64, !llvm.ptr
          llvm.store %off, %r1 : i64, !llvm.ptr
          llvm.store %size, %r2 : i64, !llvm.ptr
          llvm.store %fl, %r3 : i64, !llvm.ptr
          %k4 = arith.addi %k2, %c1 : i64
          scf.yield %k4 : i64
        } else {
          scf.yield %k2 : i64
        }
        scf.yield %kk : i64
      } else {
        scf.yield %k2 : i64
      }
      %step = arith.select %is64, %c2, %c1 : i64
      %i3 = arith.addi %i2, %step : i64
      scf.yield %i3, %k3 : i64, i64
    }
    return %w#1 : i64
  }

  // Rows of tab in decreasing size (insertion sort, n <= 48).
  func.func private @sort_bars(%tab: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %false = arith.constant false
    scf.for %k = %c1 to %n step %c1 : i64 {
      %jf = scf.while (%j = %k) : (i64) -> i64 {
        %pos = arith.cmpi ugt, %j, %c0 : i64
        %go = scf.if %pos -> (i1) {
          %jm = arith.subi %j, %c1 : i64
          %pa = llvm.getelementptr %tab[%jm, 2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %pb = llvm.getelementptr %tab[%j, 2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %sa = llvm.load %pa : !llvm.ptr -> i64
          %sb = llvm.load %pb : !llvm.ptr -> i64
          %lt = arith.cmpi ult, %sa, %sb : i64
          scf.yield %lt : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%go) %j : i64
      } do {
      ^bb0(%j2: i64):
        %jm = arith.subi %j2, %c1 : i64
        scf.for %f = %c0 to %c4 step %c1 : i64 {
          %pa = llvm.getelementptr %tab[%jm, %f] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %pb = llvm.getelementptr %tab[%j2, %f] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<4 x i64>
          %a = llvm.load %pa : !llvm.ptr -> i64
          %b = llvm.load %pb : !llvm.ptr -> i64
          llvm.store %b, %pa : i64, !llvm.ptr
          llvm.store %a, %pb : i64, !llvm.ptr
        }
        scf.yield %jm : i64
      }
    }
    return
  }

  // Window [base, limit] place for a BAR of `size` at cursor cur:
  // (address, fits).
  func.func private @fit(%cur: i64, %limit: i64, %size: i64, %valid: i1) -> (i64, i1) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %sm1 = arith.subi %size, %c1 : i64
    %up = arith.addi %cur, %sm1 : i64
    %neg = arith.subi %c0, %size : i64
    %a = arith.andi %up, %neg : i64
    %last = arith.addi %a, %sm1 : i64
    %nowrap = arith.cmpi uge, %a, %cur : i64
    %inside = arith.cmpi ule, %last, %limit : i64
    %ok0 = arith.andi %nowrap, %inside : i1
    %ok = arith.andi %ok0, %valid : i1
    return %a, %ok : i64, i1
  }

  // Scans, places and probes the functions behind the slot (see the
  // header): the number of functions answering, or -ENODEV.
  func.func private @configure(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c32 = arith.constant 32 : i64
    %c36 = arith.constant 36 : i64
    %c40 = arith.constant 40 : i64
    %c44 = arith.constant 44 : i64
    %c48 = arith.constant 48 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %ffff = arith.constant 65535 : i64
    %wb = arith.constant 65520 : i64
    %wl = arith.constant 4293918720 : i64
    %wlo = arith.constant 1048575 : i64
    %g4 = arith.constant 4294967296 : i64
    %lo32 = arith.constant 4294967295 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bdf = layout.load %s, @hp_slot::@bdf : !llvm.ptr -> i64
    %sec8 = llvm.call @pci_read8(%bdf, %c25) : (i64, i64) -> i8
    %sub8 = llvm.call @pci_read8(%bdf, %c26) : (i64, i64) -> i8
    %sec = arith.extui %sec8 : i8 to i64
    %sub = arith.extui %sub8 : i8 to i64
    %snz = arith.cmpi ne, %sec, %c0 : i64
    %sok = arith.cmpi uge, %sub, %sec : i64
    %numbered = arith.andi %snz, %sok : i1
    %f0 = llvm.call @pci_bdf(%sec, %c0, %c0) : (i64, i64, i64) -> i64
    %id0 = llvm.call @pci_read32(%f0, %c0) : (i64, i64) -> i32
    %id0x = arith.extui %id0 : i32 to i64
    %v0 = arith.andi %id0x, %ffff : i64
    %there = arith.cmpi ne, %v0, %ffff : i64
    %go = arith.andi %numbered, %there : i1
    scf.if %numbered {
    } else {
      %m = llvm.mlir.addressof @m_nobus : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %r = scf.if %go -> (i64) {
      // Memory window (0x20) and prefetchable window (0x24; 64-bit when
      // its low nibble is 1, upper halves at 0x28 / 0x2C).
      %mw32 = llvm.call @pci_read32(%bdf, %c32) : (i64, i64) -> i32
      %mw = arith.extui %mw32 : i32 to i64
      %mb0 = arith.andi %mw, %wb : i64
      %mbase = arith.shli %mb0, %c16 : i64
      %ml0 = arith.andi %mw, %wl : i64
      %mlimit = arith.ori %ml0, %wlo : i64
      %mvalid = arith.cmpi ule, %mbase, %mlimit : i64
      %pw32 = llvm.call @pci_read32(%bdf, %c36) : (i64, i64) -> i32
      %pw = arith.extui %pw32 : i32 to i64
      %pty = arith.andi %pw, %c15 : i64
      %p64 = arith.cmpi eq, %pty, %c1 : i64
      %pb0 = arith.andi %pw, %wb : i64
      %pbl = arith.shli %pb0, %c16 : i64
      %pl0 = arith.andi %pw, %wl : i64
      %pll = arith.ori %pl0, %wlo : i64
      %pbase, %plimit = scf.if %p64 -> (i64, i64) {
        %bu32 = llvm.call @pci_read32(%bdf, %c40) : (i64, i64) -> i32
        %lu32 = llvm.call @pci_read32(%bdf, %c44) : (i64, i64) -> i32
        %bu = arith.extui %bu32 : i32 to i64
        %lu = arith.extui %lu32 : i32 to i64
        %bh = arith.shli %bu, %c32 : i64
        %lh = arith.shli %lu, %c32 : i64
        %b = arith.ori %pbl, %bh : i64
        %l = arith.ori %pll, %lh : i64
        scf.yield %b, %l : i64, i64
      } else {
        scf.yield %pbl, %pll : i64, i64
      }
      %pvalid = arith.cmpi ule, %pbase, %plimit : i64
      %plow = arith.cmpi ult, %plimit, %g4 : i64
      %h8 = llvm.call @pci_read8(%f0, %c14) : (i64, i64) -> i8
      %h0 = arith.extui %h8 : i8 to i64
      %mf0 = arith.andi %h0, %c128 : i64
      %multi = arith.cmpi ne, %mf0, %c0 : i64
      %nfn = arith.select %multi, %c8, %c1 : i64
      %tab = llvm.alloca %c48 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      // Functions answering, rows of BARs.
      %cnt:2 = scf.for %fn = %c0 to %nfn step %c1 iter_args(%nf = %c0, %nb = %c0) -> (i64, i64) : i64 {
        %fb = llvm.call @pci_bdf(%sec, %c0, %fn) : (i64, i64, i64) -> i64
        %id = llvm.call @pci_read32(%fb, %c0) : (i64, i64) -> i32
        %idx = arith.extui %id : i32 to i64
        %ven = arith.andi %idx, %ffff : i64
        %here = arith.cmpi ne, %ven, %ffff : i64
        %o:2 = scf.if %here -> (i64, i64) {
          %nf1 = arith.addi %nf, %c1 : i64
          %hb = llvm.call @pci_read8(%fb, %c14) : (i64, i64) -> i8
          %hx = arith.extui %hb : i8 to i64
          %ht = arith.andi %hx, %c127 : i64
          %t0 = arith.cmpi eq, %ht, %c0 : i64
          %nb1 = scf.if %t0 -> (i64) {
            %x = func.call @size_bars(%fb, %tab, %nb) : (i64, !llvm.ptr, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %nb : i64
          }
          scf.yield %nf1, %nb1 : i64, i64
        } else {
          scf.yield %nf, %nb : i64, i64
        }
        scf.yield %o#0, %o#1 : i64, i64
      }
      func.call @sort_bars(%tab, %cnt#1) : (!llvm.ptr, i64) -> ()
      // Placement; `bad` collects the functions (bit fn) with a BAR left
      // out.
      %pl:3 = scf.for %k = %c0 to %cnt#1 step %c1 iter_args(%mc = %mbase, %pc = %pbase, %bad = %c0) -> (i64, i64, i64) : i64 {
        %r0 = llvm.getelementptr %tab[%k, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
        %r1 = llvm.getelementptr %tab[%k, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
        %r2 = llvm.getelementptr %tab[%k, 2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
        %r3 = llvm.getelementptr %tab[%k, 3] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
        %fb = llvm.load %r0 : !llvm.ptr -> i64
        %off = llvm.load %r1 : !llvm.ptr -> i64
        %size = llvm.load %r2 : !llvm.ptr -> i64
        %fl = llvm.load %r3 : !llvm.ptr -> i64
        %f64 = arith.andi %fl, %c1 : i64
        %is64 = arith.cmpi ne, %f64, %c0 : i64
        %fpf = arith.andi %fl, %c2 : i64
        %pref = arith.cmpi ne, %fpf, %c0 : i64
        %width = arith.ori %is64, %plow : i1
        %pw0 = arith.andi %pref, %pvalid : i1
        %usep = arith.andi %pw0, %width : i1
        %pa, %pfits = func.call @fit(%pc, %plimit, %size, %usep) : (i64, i64, i64, i1) -> (i64, i1)
        %ma, %mfits = func.call @fit(%mc, %mlimit, %size, %mvalid) : (i64, i64, i64, i1) -> (i64, i1)
        %np = arith.addi %pa, %size : i64
        %nm = arith.addi %ma, %size : i64
        %placed = arith.ori %pfits, %mfits : i1
        %addr = arith.select %pfits, %pa, %ma : i64
        %pc2 = arith.select %pfits, %np, %pc : i64
        %mtake = arith.xori %pfits, %placed : i1
        %mc2 = arith.select %mtake, %nm, %mc : i64
        scf.if %placed {
          %a32 = arith.andi %addr, %lo32 : i64
          %a32t = arith.trunci %a32 : i64 to i32
          llvm.call @pci_write32(%fb, %off, %a32t) : (i64, i64, i32) -> ()
          scf.if %is64 {
            %hi = arith.shrui %addr, %c32 : i64
            %hit = arith.trunci %hi : i64 to i32
            %ho = arith.addi %off, %c4 : i64
            llvm.call @pci_write32(%fb, %ho, %hit) : (i64, i64, i32) -> ()
          }
          %end = arith.addi %addr, %size : i64
          %high = arith.cmpi ugt, %end, %g4 : i64
          scf.if %high {
            %uc = layout.constant @MEMTYPE_UC
            %pm = llvm.call @paging_map(%addr, %size, %uc) : (i64, i64, i64) -> i64
          }
        }
        %c7 = arith.constant 7 : i64
        %c8b = arith.constant 8 : i64
        %fsh = arith.shrui %fb, %c8b : i64
        %fno = arith.andi %fsh, %c7 : i64
        %bit = arith.shli %c1, %fno : i64
        %nbad = arith.ori %bad, %bit : i64
        %bad2 = arith.select %placed, %bad, %nbad : i64
        scf.yield %mc2, %pc2, %bad2 : i64, i64, i64
      }
      // Records and driver probes.
      scf.for %fn = %c0 to %nfn step %c1 : i64 {
        %fb = llvm.call @pci_bdf(%sec, %c0, %fn) : (i64, i64, i64) -> i64
        %id = llvm.call @pci_read32(%fb, %c0) : (i64, i64) -> i32
        %idx = arith.extui %id : i32 to i64
        %ven = arith.andi %idx, %ffff : i64
        %here = arith.cmpi ne, %ven, %ffff : i64
        %hb = llvm.call @pci_read8(%fb, %c14) : (i64, i64) -> i8
        %hx = arith.extui %hb : i8 to i64
        %ht = arith.andi %hx, %c127 : i64
        %t0 = arith.cmpi eq, %ht, %c0 : i64
        %bsh = arith.shrui %pl#2, %fn : i64
        %bb = arith.andi %bsh, %c1 : i64
        %clean = arith.cmpi eq, %bb, %c0 : i64
        %e0 = arith.andi %here, %t0 : i1
        %eligible = arith.andi %e0, %clean : i1
        %nobar = arith.xori %clean, %e0 : i1
        %skipped = arith.andi %nobar, %e0 : i1
        scf.if %skipped {
          %m = llvm.mlir.addressof @m_nobar : !llvm.ptr
          func.call @say_fn(%s, %fb, %m) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        }
        scf.if %eligible {
          %rec = llvm.call @pci_add_function(%fb, %bdf) : (i64, i64) -> !llvm.ptr
          %got = llvm.icmp "ne" %rec, %null : !llvm.ptr
          scf.if %got {
            %ap = layout.addr %s, @hp_slot::@adds : !llvm.ptr
            %o = llvm.atomicrmw add %ap, %c1 acq_rel : !llvm.ptr, i64
            %m = llvm.mlir.addressof @m_added : !llvm.ptr
            func.call @say_fn(%s, %fb, %m) : (!llvm.ptr, i64, !llvm.ptr) -> ()
            %pr = llvm.call @device_probe(%rec) : (!llvm.ptr) -> i64
          }
        }
      }
      scf.yield %cnt#0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func private @enable(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c26 = arith.constant 26 : i64
    %pcp = arith.constant 2 : i64
    %pip = arith.constant 16 : i64
    %pcc = arith.constant 1024 : i64
    %pim = arith.constant 768 : i64
    %piblink = arith.constant 512 : i64
    %enodev = arith.constant -19 : i64
    %on = layout.constant @HP_ON
    %off = layout.constant @HP_OFF
    %ta = layout.load %s, @hp_slot::@teardown_at : !llvm.ptr -> i64
    %pend = arith.cmpi ne, %ta, %c0 : i64
    scf.if %pend {
      layout.store %c0, %s, @hp_slot::@teardown_at : i64, !llvm.ptr
      func.call @teardown(%s) : (!llvm.ptr) -> ()
    }
    %hc = func.call @has(%s, %pcp) : (!llvm.ptr, i64) -> i1
    %hp = func.call @has(%s, %pip) : (!llvm.ptr, i64) -> i1
    scf.if %hc {
      %st = func.call @rd16(%s, %c26) : (!llvm.ptr, i64) -> i64
      %pfd = arith.andi %st, %c2 : i64
      %fault = arith.cmpi ne, %pfd, %c0 : i64
      scf.if %fault {
        func.call @wr16(%s, %c26, %c2) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %val = arith.select %hp, %piblink, %c0 : i64
    %m1 = arith.select %hc, %pcc, %c0 : i64
    %m2 = arith.select %hp, %pim, %c0 : i64
    %mask = arith.ori %m1, %m2 : i64
    %any = arith.cmpi ne, %mask, %c0 : i64
    scf.if %any {
      func.call @slot_cmd(%s, %val, %mask) : (!llvm.ptr, i64, i64) -> ()
    }
    %w = func.call @wait_link(%s) : (!llvm.ptr) -> i64
    %wok = arith.cmpi eq, %w, %c0 : i64
    %r = scf.if %wok -> (i64) {
      %x = func.call @configure(%s) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %w : i64
    }
    %good = arith.cmpi sgt, %r, %c0 : i64
    scf.if %good {
      func.call @indicators(%s, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
      layout.store %on, %s, @hp_slot::@state : i64, !llvm.ptr
      // Presence and link changes up to here were the enable's own.
      %ep = layout.addr %s, @hp_slot::@events : !llvm.ptr
      %keep = arith.constant -265 : i64
      %o = llvm.atomicrmw _and %ep, %keep acq_rel : !llvm.ptr, i64
      %m = llvm.mlir.addressof @m_slot_on : !llvm.ptr
      func.call @say_n(%s, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @post_slot(%s, %r) : (!llvm.ptr, i64) -> ()
    } else {
      func.call @power_off(%s) : (!llvm.ptr) -> ()
      layout.store %off, %s, @hp_slot::@state : i64, !llvm.ptr
      %zero = arith.cmpi eq, %r, %c0 : i64
      %e = arith.select %zero, %enodev, %r : i64
      %pos = arith.subi %c0, %e : i64
      %m = llvm.mlir.addressof @m_enfail : !llvm.ptr
      func.call @say_n(%s, %m, %pos) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- events ----------------------------------------------------------===//

  func.func private @on_button(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %five = arith.constant 5000000000 : i64
    %off = layout.constant @HP_OFF
    %on = layout.constant @HP_ON
    %boff = layout.constant @HP_BLINK_OFF
    %bon = layout.constant @HP_BLINK_ON
    %st = layout.load %s, @hp_slot::@state : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %at = arith.addi %now, %five : i64
    %i = arith.index_cast %st : i64 to index
    scf.index_switch %i
    case 0 {
      layout.store %bon, %s, @hp_slot::@state : i64, !llvm.ptr
      layout.store %at, %s, @hp_slot::@button_at : i64, !llvm.ptr
      func.call @indicators(%s, %c2, %c3) : (!llvm.ptr, i64, i64) -> ()
      %m = llvm.mlir.addressof @m_btn_on : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 1 {
      layout.store %boff, %s, @hp_slot::@state : i64, !llvm.ptr
      layout.store %at, %s, @hp_slot::@button_at : i64, !llvm.ptr
      func.call @indicators(%s, %c2, %c3) : (!llvm.ptr, i64, i64) -> ()
      %m = llvm.mlir.addressof @m_btn_off : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 2 {
      layout.store %on, %s, @hp_slot::@state : i64, !llvm.ptr
      layout.store %c0, %s, @hp_slot::@button_at : i64, !llvm.ptr
      func.call @indicators(%s, %c1, %c3) : (!llvm.ptr, i64, i64) -> ()
      %m = llvm.mlir.addressof @m_btn_cancel : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 3 {
      layout.store %off, %s, @hp_slot::@state : i64, !llvm.ptr
      layout.store %c0, %s, @hp_slot::@button_at : i64, !llvm.ptr
      func.call @indicators(%s, %c3, %c3) : (!llvm.ptr, i64, i64) -> ()
      %m = llvm.mlir.addressof @m_btn_cancel : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    default {
    }
    return
  }

  // Presence Detect Changed or Data Link Layer State Changed.
  func.func private @on_change(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %off = layout.constant @HP_OFF
    %on = layout.constant @HP_ON
    %boff = layout.constant @HP_BLINK_OFF
    %bon = layout.constant @HP_BLINK_ON
    %st = layout.load %s, @hp_slot::@state : !llvm.ptr -> i64
    %ison = arith.cmpi eq, %st, %on : i64
    %isbo = arith.cmpi eq, %st, %boff : i64
    %live = arith.ori %ison, %isbo : i1
    scf.if %live {
      %m = llvm.mlir.addressof @m_changed : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @disable(%s) : (!llvm.ptr) -> ()
    }
    %occ = func.call @occupied(%s) : (!llvm.ptr) -> i1
    %st2 = layout.load %s, @hp_slot::@state : !llvm.ptr -> i64
    %isbon = arith.cmpi eq, %st2, %bon : i64
    %isoff = arith.cmpi eq, %st2, %off : i64
    scf.if %occ {
      %idle = arith.ori %isoff, %isbon : i1
      scf.if %idle {
        layout.store %c0, %s, @hp_slot::@button_at : i64, !llvm.ptr
        func.call @enable(%s) : (!llvm.ptr) -> ()
      }
    } else {
      scf.if %isbon {
        layout.store %c0, %s, @hp_slot::@button_at : i64, !llvm.ptr
        layout.store %off, %s, @hp_slot::@state : i64, !llvm.ptr
        func.call @indicators(%s, %c3, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // pci_slot_power_off's request: power off now, close the functions 1 s
  // later, answer the caller.
  func.func private @on_eject(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %sec = arith.constant 1000000000 : i64
    %off = layout.constant @HP_OFF
    layout.store %c0, %s, @hp_slot::@button_at : i64, !llvm.ptr
    func.call @power_off(%s) : (!llvm.ptr) -> ()
    layout.store %off, %s, @hp_slot::@state : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %at = arith.addi %now, %sec : i64
    layout.store %at, %s, @hp_slot::@teardown_at : i64, !llvm.ptr
    %m = llvm.mlir.addressof @m_eject : !llvm.ptr
    func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @post_slot(%s, %c0) : (!llvm.ptr, i64) -> ()
    %ack = layout.addr %s, @hp_slot::@ack : !llvm.ptr
    work.wake %ack, %c0
    return
  }

  // One slot's latched events and expired deadlines.
  func.func private @process(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %hw = arith.constant 265 : i64
    %chg = arith.constant 264 : i64
    %ffff = arith.constant 65535 : i64
    %ej = layout.constant @HP_EV_EJECT
    %boff = layout.constant @HP_BLINK_OFF
    %bon = layout.constant @HP_BLINK_ON
    %ep = layout.addr %s, @hp_slot::@events : !llvm.ptr
    %ev = llvm.atomicrmw xchg %ep, %c0 acq_rel : !llvm.ptr, i64
    %hwev = arith.andi %ev, %hw : i64
    %anyhw = arith.cmpi ne, %hwev, %c0 : i64
    scf.if %anyhw {
      %m = llvm.mlir.addressof @m_events : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      %c8 = arith.constant 8 : i64
      %hi = arith.shrui %hwev, %c8 : i64
      func.call @put_hex2(%hi) : (i64) -> ()
      func.call @put_hex2(%hwev) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %e0 = arith.andi %ev, %ej : i64
    %eject = arith.cmpi ne, %e0, %c0 : i64
    scf.if %eject {
      func.call @on_eject(%s) : (!llvm.ptr) -> ()
    }
    %b0 = arith.andi %ev, %c1 : i64
    %button = arith.cmpi ne, %b0, %c0 : i64
    scf.if %button {
      func.call @on_button(%s) : (!llvm.ptr) -> ()
    }
    %p0 = arith.andi %ev, %chg : i64
    %change = arith.cmpi ne, %p0, %c0 : i64
    scf.if %change {
      func.call @on_change(%s) : (!llvm.ptr) -> ()
    }
    %now = llvm.call @monotonic_ns() : () -> i64
    %ba = layout.load %s, @hp_slot::@button_at : !llvm.ptr -> i64
    %bset = arith.cmpi ne, %ba, %c0 : i64
    %bdue = arith.cmpi uge, %now, %ba : i64
    %bfire = arith.andi %bset, %bdue : i1
    scf.if %bfire {
      layout.store %c0, %s, @hp_slot::@button_at : i64, !llvm.ptr
      %st = layout.load %s, @hp_slot::@state : !llvm.ptr -> i64
      %isoff = arith.cmpi eq, %st, %boff : i64
      %ison = arith.cmpi eq, %st, %bon : i64
      scf.if %isoff {
        func.call @disable(%s) : (!llvm.ptr) -> ()
      }
      scf.if %ison {
        func.call @enable(%s) : (!llvm.ptr) -> ()
      }
    }
    %now2 = llvm.call @monotonic_ns() : () -> i64
    %ta = layout.load %s, @hp_slot::@teardown_at : !llvm.ptr -> i64
    %tset = arith.cmpi ne, %ta, %c0 : i64
    %tdue = arith.cmpi uge, %now2, %ta : i64
    %tfire = arith.andi %tset, %tdue : i1
    scf.if %tfire {
      layout.store %c0, %s, @hp_slot::@teardown_at : i64, !llvm.ptr
      func.call @teardown(%s) : (!llvm.ptr) -> ()
    }
    return
  }

  // Earliest of the slot's deadlines, 0 none.
  func.func private @deadline_of(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ba = layout.load %s, @hp_slot::@button_at : !llvm.ptr -> i64
    %ta = layout.load %s, @hp_slot::@teardown_at : !llvm.ptr -> i64
    %r = func.call @min_set(%ba, %ta) : (i64, i64) -> i64
    return %r : i64
  }

  // Smaller of two deadlines where 0 means none.
  func.func private @min_set(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %az = arith.cmpi eq, %a, %c0 : i64
    %bz = arith.cmpi eq, %b, %c0 : i64
    %m = arith.minui %a, %b : i64
    %x = arith.select %bz, %a, %m : i64
    %r = arith.select %az, %b, %x : i64
    return %r : i64
  }

  //===-- interrupt and worker --------------------------------------------===//

  // Hot-plug interrupt (interrupt context): acknowledge and latch.
  func.func private @hp_irq(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c26 = arith.constant 26 : i64
    %hw = arith.constant 265 : i64
    %ffff = arith.constant 65535 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ip = layout.addr %s, @hp_slot::@irqs : !llvm.ptr
    %o = llvm.atomicrmw add %ip, %c1 acq_rel : !llvm.ptr, i64
    %ep = layout.addr %s, @hp_slot::@events : !llvm.ptr
    %last = scf.for %k = %c0 to %c8 step %c1 iter_args(%go = %true) -> (i1) : i64 {
      %more = scf.if %go -> (i1) {
        %st = func.call @rd16(%s, %c26) : (!llvm.ptr, i64) -> i64
        %ev = arith.andi %st, %hw : i64
        %some = arith.cmpi ne, %ev, %c0 : i64
        %gone = arith.cmpi eq, %st, %ffff : i64
        %ngone = arith.xori %gone, %true : i1
        %take = arith.andi %some, %ngone : i1
        scf.if %take {
          func.call @wr16(%s, %c26, %ev) : (!llvm.ptr, i64, i64) -> ()
          %x = llvm.atomicrmw _or %ep, %ev acq_rel : !llvm.ptr, i64
        }
        scf.yield %take : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %more : i1
    }
    %w = layout.addr %s, @hp_slot::@wake : !llvm.ptr
    work.wake %w, %c1
    return
  }

  func.func private @hp_timer_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // The task of slot `s`: process its events, then sleep until the next
  // one or its deadline.  Reset, process, wait: an event latched after the
  // reset leaves the object signalled, so none is lost.
  func.func private @hp_slot_main(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %w = layout.addr %s, @hp_slot::@wake : !llvm.ptr
    %t = layout.addr %s, @hp_slot::@timer : !llvm.ptr
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      func.call @process(%s) : (!llvm.ptr) -> ()
      %ev = layout.load %s, @hp_slot::@events atomic acquire : !llvm.ptr -> i64
      %more = arith.cmpi ne, %ev, %c0 : i64
      scf.if %more {
      } else {
        %d = func.call @deadline_of(%s) : (!llvm.ptr) -> i64
        %has = arith.cmpi ne, %d, %c0 : i64
        %armed = scf.if %has -> (i1) {
          %ok = llvm.call @timer_add(%t, %d) : (!llvm.ptr, i64) -> i1
          scf.yield %ok : i1
        } else {
          scf.yield %false : i1
        }
        %v = work.wait %w
        scf.if %armed {
          %c = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
        }
      }
      scf.yield
    }
    return %c0 : i64
  }

  //===-- set-up ----------------------------------------------------------===//

  func.func @pciehp_add_port(%rec: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c20 = arith.constant 20 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @PCIEHP_SLOTS
    %n = func.call @slot_count() : () -> i64
    %room = arith.cmpi ult, %n, %max : i64
    %r = scf.if %room -> (i64) {
      %sz = layout.size @hp_slot
      %s = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %s, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        %b32 = layout.load %rec, @pci::@bdf : !llvm.ptr -> i32
        %bdf = arith.extui %b32 : i32 to i64
        layout.store %rec, %s, @hp_slot::@port : !llvm.ptr, !llvm.ptr
        layout.store %bdf, %s, @hp_slot::@bdf : i64, !llvm.ptr
        layout.store %cap, %s, @hp_slot::@cap : i64, !llvm.ptr
        %so = arith.addi %cap, %c20 : i64
        %lo = arith.addi %cap, %c12 : i64
        %sc = llvm.call @pci_read32(%bdf, %so) : (i64, i64) -> i32
        %lc = llvm.call @pci_read32(%bdf, %lo) : (i64, i64) -> i32
        %scx = arith.extui %sc : i32 to i64
        %lcx = arith.extui %lc : i32 to i64
        layout.store %scx, %s, @hp_slot::@sltcap : i64, !llvm.ptr
        layout.store %lcx, %s, @hp_slot::@lnkcap : i64, !llvm.ptr
        %ack = layout.addr %s, @hp_slot::@ack : !llvm.ptr
        llvm.call @wait_init(%ack) : (!llvm.ptr) -> ()
        %g = llvm.mlir.addressof @hp_slots : !llvm.ptr
        %p = llvm.getelementptr %g[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %s, %p atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %gc = llvm.mlir.addressof @hp_count : !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        llvm.store %n1, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %enospc : i64
    }
    return %r : i64
  }

  // Interrupt, initial state and event enables of one slot (see the
  // header): 0, or the errno that leaves it unmanaged.
  func.func private @setup(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %c31 = arith.constant 31 : i64
    %true = arith.constant true
    %false = arith.constant false
    %einval = arith.constant -22 : i64
    %pcc = arith.constant 1024 : i64
    %pcp = arith.constant 2 : i64
    %abp = arith.constant 1 : i64
    %pdc = arith.constant 8 : i64
    %stale = arith.constant 271 : i64
    %port = layout.load %s, @hp_slot::@port : !llvm.ptr -> !llvm.ptr
    %cpu = llvm.call @cpu_id() : () -> i64
    %vec = llvm.call @irq_vector_alloc(%cpu) : (i64) -> i64
    %vok = arith.cmpi sge, %vec, %c0 : i64
    %nmx = llvm.call @pci_msix_count(%port) : (!llvm.ptr) -> i64
    %usex = arith.cmpi ne, %nmx, %c0 : i64
    %r = scf.if %vok -> (i64) {
      %h = work.fn_addr @hp_irq
      %reg = llvm.call @irq_register(%cpu, %vec, %h, %s) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @pci_enable(%port) : (!llvm.ptr) -> ()
      llvm.call @pci_bus_master(%port, %true) : (!llvm.ptr, i1) -> ()
      %apic = llvm.call @cpu_apic_id(%cpu) : (i64) -> i64
      %fl = func.call @rd16(%s, %c2) : (!llvm.ptr, i64) -> i64
      %mn0 = arith.shrui %fl, %c9 : i64
      %msgn = arith.andi %mn0, %c31 : i64
      %x = scf.if %usex -> (i64) {
        %fits = arith.cmpi ult, %msgn, %nmx : i64
        %y = scf.if %fits -> (i64) {
          llvm.call @pci_msix_enable(%port, %true) : (!llvm.ptr, i1) -> ()
          %z = llvm.call @pci_msix_set(%port, %msgn, %apic, %vec) : (!llvm.ptr, i64, i64, i64) -> i64
          llvm.call @pci_msix_enable(%port, %false) : (!llvm.ptr, i1) -> ()
          scf.yield %z : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %y : i64
      } else {
        %z = llvm.call @pci_msi_set(%port, %apic, %vec) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %z : i64
      }
      %bad = arith.cmpi ne, %x, %c0 : i64
      scf.if %bad {
        llvm.call @irq_vector_free(%cpu, %vec) : (i64, i64) -> ()
      } else {
        layout.store %cpu, %s, @hp_slot::@cpu : i64, !llvm.ptr
        layout.store %vec, %s, @hp_slot::@vector : i64, !llvm.ptr
      }
      scf.yield %x : i64
    } else {
      scf.yield %vec : i64
    }
    %fail = arith.cmpi ne, %r, %c0 : i64
    scf.if %fail {
      %m = llvm.mlir.addressof @m_noirq : !llvm.ptr
      %pos = arith.subi %c0, %r : i64
      func.call @say_n(%s, %m, %pos) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      %ctl = func.call @rd16(%s, %c24) : (!llvm.ptr, i64) -> i64
      %hc = func.call @has(%s, %pcp) : (!llvm.ptr, i64) -> i1
      %pc0 = arith.andi %ctl, %pcc : i64
      %pwr = arith.cmpi eq, %pc0, %c0 : i64
      %nhc = arith.xori %hc, %true : i1
      %powered = arith.ori %nhc, %pwr : i1
      %occ = func.call @occupied(%s) : (!llvm.ptr) -> i1
      %on = arith.andi %occ, %powered : i1
      %son = layout.constant @HP_ON
      %soff = layout.constant @HP_OFF
      %state = arith.select %on, %son, %soff : i64
      layout.store %state, %s, @hp_slot::@state : i64, !llvm.ptr
      // An empty slot left powered is powered off.
      %nocc = arith.xori %occ, %true : i1
      %e0 = arith.andi %nocc, %hc : i1
      %empty_on = arith.andi %e0, %pwr : i1
      scf.if %empty_on {
        func.call @power_off(%s) : (!llvm.ptr) -> ()
      }
      %hb = func.call @has(%s, %abp) : (!llvm.ptr, i64) -> i1
      %rep = func.call @link_reporting(%s) : (!llvm.ptr) -> i1
      %dlls = arith.constant 4096 : i64
      %hpie = arith.constant 32 : i64
      %b1 = arith.select %hb, %abp, %c0 : i64
      %b2 = arith.select %rep, %dlls, %c0 : i64
      %en0 = arith.ori %pdc, %hpie : i64
      %en1 = arith.ori %en0, %b1 : i64
      %en = arith.ori %en1, %b2 : i64
      %mask = arith.constant 4159 : i64
      func.call @slot_cmd(%s, %en, %mask) : (!llvm.ptr, i64, i64) -> ()
      %st = func.call @rd16(%s, %c26) : (!llvm.ptr, i64) -> i64
      %old = arith.andi %st, %stale : i64
      %any = arith.cmpi ne, %old, %c0 : i64
      scf.if %any {
        func.call @wr16(%s, %c26, %old) : (!llvm.ptr, i64, i64) -> ()
      }
      %occ2 = func.call @occupied(%s) : (!llvm.ptr) -> i1
      %mism = arith.xori %occ2, %on : i1
      scf.if %mism {
        %ep = layout.addr %s, @hp_slot::@events : !llvm.ptr
        %o = llvm.atomicrmw _or %ep, %pdc acq_rel : !llvm.ptr, i64
      }
      %mi = llvm.mlir.addressof @m_irq : !llvm.ptr
      func.call @say(%s, %mi) : (!llvm.ptr, !llvm.ptr) -> ()
      %vn = layout.load %s, @hp_slot::@vector : !llvm.ptr -> i64
      llvm.call @putu64(%vn) : (i64) -> ()
      %mx = llvm.mlir.addressof @m_msix : !llvm.ptr
      %ms = llvm.mlir.addressof @m_msi : !llvm.ptr
      %mk = arith.select %usex, %mx, %ms : !llvm.ptr
      llvm.call @puts(%mk) : (!llvm.ptr) -> ()
      %mon = llvm.mlir.addressof @m_on : !llvm.ptr
      %moff = llvm.mlir.addressof @m_off : !llvm.ptr
      %ms2 = arith.select %on, %mon, %moff : !llvm.ptr
      llvm.call @puts(%ms2) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Group child: one slot's set-up (its Slot Control commands may each
  // wait up to 1 s for Command Completed).
  func.func private @hp_setup_child(%s: !llvm.ptr) -> i64 {
    %e = func.call @setup(%s) : (!llvm.ptr) -> i64
    return %e : i64
  }

  // Sets every slot up in parallel (a work.group child each), then starts
  // a task for each managed one.
  func.func @pciehp_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @slot_count() : () -> i64
    %tf = work.fn_addr @hp_timer_fire
    %g = work.group_new
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @slot_at(%i) : (i64) -> !llvm.ptr
      %w = layout.addr %s, @hp_slot::@wake : !llvm.ptr
      %t = layout.addr %s, @hp_slot::@timer : !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      llvm.call @timer_init(%t, %tf, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      work.group_spawn %g, @hp_setup_child(%s) io
    }
    work.group_wait %g
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = func.call @slot_at(%i) : (i64) -> !llvm.ptr
      %vec = layout.load %s, @hp_slot::@vector : !llvm.ptr -> i64
      %managed = arith.cmpi ne, %vec, %c0 : i64
      %got = scf.if %managed -> (i64) {
        %task = work.spawn @hp_slot_main(%s) io
        %ok = llvm.icmp "ne" %task, %null : !llvm.ptr
        scf.if %ok {
        } else {
          %mt = llvm.mlir.addressof @m_notask : !llvm.ptr
          func.call @say(%s, %mt) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %inc = arith.extui %ok : i1 to i64
        scf.yield %inc : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.addi %acc, %got : i64
      scf.yield %a : i64
    }
    return %m : i64
  }

  //===-- slot calls ------------------------------------------------------===//

  // The slot whose port is the bridge above record d, null none.
  func.func private @slot_of(%d: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = layout.load %d, @pci::@bridge : !llvm.ptr -> i64
    %port = arith.subi %b, %c1 : i64
    %n = func.call @slot_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %s = func.call @slot_at(%i) : (i64) -> !llvm.ptr
      %sb = layout.load %s, @hp_slot::@bdf : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %sb, %port : i64
      %x = llvm.select %hit, %s, %acc : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @pci_slot_status(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c26 = arith.constant 26 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %boff = layout.constant @HP_BLINK_OFF
    %bon = layout.constant @HP_BLINK_ON
    %s = func.call @slot_of(%d) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %st = func.call @rd16(%s, %c26) : (!llvm.ptr, i64) -> i64
      %ev = layout.load %s, @hp_slot::@events atomic acquire : !llvm.ptr -> i64
      %pend = arith.andi %ev, %c9 : i64
      %state = layout.load %s, @hp_slot::@state : !llvm.ptr -> i64
      %b1 = arith.cmpi eq, %state, %boff : i64
      %b2 = arith.cmpi eq, %state, %bon : i64
      %blink = arith.ori %b1, %b2 : i1
      %bb = arith.select %blink, %c1, %c0 : i64
      %x0 = arith.ori %st, %pend : i64
      %x = arith.ori %x0, %bb : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @pci_slot_power_off(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c26 = arith.constant 26 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ej = layout.constant @HP_EV_EJECT
    %s = func.call @slot_of(%d) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %vec = layout.load %s, @hp_slot::@vector : !llvm.ptr -> i64
      %managed = arith.cmpi ne, %vec, %c0 : i64
      scf.if %managed {
        %ack = layout.addr %s, @hp_slot::@ack : !llvm.ptr
        llvm.call @wait_reset(%ack) : (!llvm.ptr) -> ()
        %ep = layout.addr %s, @hp_slot::@events : !llvm.ptr
        %o = llvm.atomicrmw _or %ep, %ej acq_rel : !llvm.ptr, i64
        %w = layout.addr %s, @hp_slot::@wake : !llvm.ptr
        work.wake %w, %c1
        %v = work.wait %ack
      } else {
        %st = func.call @rd16(%s, %c26) : (!llvm.ptr, i64) -> i64
        %ev = arith.andi %st, %c9 : i64
        %any = arith.cmpi ne, %ev, %c0 : i64
        scf.if %any {
          func.call @wr16(%s, %c26, %ev) : (!llvm.ptr, i64, i64) -> ()
        }
        func.call @power_off(%s) : (!llvm.ptr) -> ()
      }
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
