// Native PCIe hot-plug of new devices (verify.sh hotplug; io/pciehp.mlir,
// PCIe 6.0 §6.7).  The case boots with an empty pcie-root-port (MSI-X) and
// an empty ioh3420 root port (MSI), both with native hot-plug, behind VT-d
// with interrupt remapping.  The test prints "hotplug: ready";
// tools/hotplug_ctl.py then device_adds a translated virtio-rng into the
// MSI port and a translated virtio-blk disk (serial "r0hotplug", sector 8
// holding the helper's pattern) into the MSI-X port.  Only the slots'
// hot-plug interrupts tell the kernel: its worker powers the slot on,
// waits for the link, places the BARs in the port's windows and probes
// the function through device_probe, so the disk appears without the test
// doing anything.  The test reads the helper's pattern, writes its own to
// sector 16 and reads it back, and reads entropy from the hot-added
// virtio-rng.  On "hotplug: remove" the helper device_dels the disk and
// the rng: after the attention buttons' 5 s abort interval the worker
// closes each driver's device (FAILED, later disk requests fail), lets the
// driver release it (device_remove: virtio-rng unbinds, so reads answer
// -ENODEV) and powers the slots off, marking the records gone.  On
// "hotplug: removed" the helper checks the guest's pattern in the image
// and adds both again: the single-instance virtio-rng driver binds the new
// rng (entropy again), and the disk gets a new record in the gone
// record's index, the same bdf, with both patterns read back.
// With them the helper adds, each into its own pcie-root-port (MSI-X), a
// translated virtio-net on QEMU's user network, a virtio-serial with a
// virtconsole "org.ring0.hot" writing to a host file, a virtio-scsi with
// a 1 MiB scsi-hd at target 2, LUN 0, and a virtio-sound: the test binds
// and uses each ("RING0 hot console 1" written to the port; READ CAPACITY
// 2048 blocks; PCM_INFO of stream 0).  The case boots without a NIC, so
// the IP stack attaches the hot-added one (net/stack.mlir net_attach):
// DHCP binds a lease and configures its address, the gateway from the
// lease answers ICMP echo and UDP datagrams to it reach the helper's echo
// service on the host (QEMU's user network maps the gateway to the host's
// loopback; port "echo" of the case) and come back.  The test checks
// after the removal that each driver released its device (device_remove:
// no pairs, ports, SCSI host or sound device; net_xmit -ENODEV), that the
// stack dropped the lease and its address (net_detach), and after the
// re-add that each binds and works again ("RING0 hot console 2"; a new
// DHCP exchange binds a lease, then ping and UDP echo again).  Before the
// removal it adds static IPv6 configuration (fd00:1::5/64, 2001:db8::/32
// via fd00:1::1) and joins two source-specific groups (IPv4 and IPv6,
// INCLUDE mode); the detach must drop the link-local address
// autoconfiguration assigned and keep the static address and routes, and
// the re-add must bring a link-local address back and report both groups
// on the new link (TO_IN records, which only that re-report sends:
// net/igmp.mlir mc_link_up).
// Two more single-instance drivers, each in its own MSI-X root port too,
// go through the same cycle: a virtio-9p export (its hot.txt, 4 KiB of byte
// i = 11 i + 5, is walked, opened and read) and a virtio-rtc (its wall
// clock read; QEMU's has no MSI-X, its queue is polled).  Each is used
// after the hot-add, answers -ENODEV once its driver released it
// (p9_remove, rtc_remove: the RTC's resync task joined) and is used again
// after the re-add.
// Failures print "hotplug: BAD step N got X".
module {
  llvm.func @blk_count() -> i64
  llvm.func @blk_at(i64) -> !llvm.ptr
  llvm.func @blk_serial(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @blk_dev_flush(!llvm.ptr) -> i64
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @virtio_failed(!llvm.ptr) -> i1
  llvm.func @pci_present(!llvm.ptr) -> i1
  llvm.func @pci_slot_status(!llvm.ptr) -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @p9_present() -> i1
  llvm.func @p9_walk(!llvm.ptr) -> i64
  llvm.func @p9_open(i64, i64) -> i64
  llvm.func @p9_read(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @p9_clunk(i64) -> i64
  llvm.func @rtc_clocks() -> i64
  llvm.func @rtc_wall_clock() -> i64
  llvm.func @rtc_read(i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @net_mac(!llvm.ptr)
  llvm.func @net_xmit(!llvm.ptr) -> i64
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @dhcp_lease(!llvm.ptr) -> i64
  llvm.func @dhcp_stat(i64) -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @icmp4_ping(i64, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @net_addr_add(!llvm.ptr, i64) -> i64
  llvm.func @net_addr_del(!llvm.ptr) -> i64
  llvm.func @net_addr_at(i64, !llvm.ptr) -> i64
  llvm.func @route_add(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @route_del(!llvm.ptr, i64) -> i64
  llvm.func @route_at(i64, !llvm.ptr) -> i64
  llvm.func @udp_join_group(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mc_stat(i64) -> i64
  func.func private @t_port(!llvm.ptr, i64) -> i64
  llvm.func @cons_ports() -> i64
  llvm.func @cons_port_wait(!llvm.ptr, i64, i64) -> i64
  llvm.func @cons_port_write(i64, !llvm.ptr, i64) -> i64
  llvm.func @scsi_present() -> i1
  llvm.func @scsi_capacity(i64, !llvm.ptr) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @snd_pcm_info(i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_serial("r0hotplug\00")
  llvm.mlir.global internal constant @m_ready("hotplug: ready\0A\00")
  llvm.mlir.global internal constant @m_remove("hotplug: remove\0A\00")
  llvm.mlir.global internal constant @m_removed("hotplug: removed\0A\00")
  llvm.mlir.global internal constant @m_done("hotplug: done\0A\00")
  llvm.mlir.global internal constant @m_step("hotplug: BAD step \00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_p9file("hot.txt\00")
  llvm.mlir.global internal constant @m_hotcon("org.ring0.hot")
  llvm.mlir.global internal constant @m_con1("RING0 hot console 1\0A")
  llvm.mlir.global internal constant @m_con2("RING0 hot console 2\0A")
  llvm.mlir.global internal constant @m_echo("echo")
  // Static IPv6 configuration kept across the removal: fd00:1::5/64 and
  // 2001:db8::/32 via fd00:1::1; source-specific groups (INCLUDE mode)
  // ff35::8000:1234 from fd00:1::1 and 232.1.2.3 from 10.0.2.2.
  llvm.mlir.global internal constant @k_static6("\FD\00\00\01\00\00\00\00\00\00\00\00\00\00\00\05")
  llvm.mlir.global internal constant @k_onlink6("\FD\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @k_gw6("\FD\00\00\01\00\00\00\00\00\00\00\00\00\00\00\01")
  llvm.mlir.global internal constant @k_rt6("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @k_grp6("\FF\35\00\00\00\00\00\00\00\00\00\00\80\00\12\34")

  func.func private @report(%step: i64, %got: i64) {
    %nl = arith.constant 10 : i8
    %m = llvm.mlir.addressof @m_step : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%step) : (i64) -> ()
    %g = llvm.mlir.addressof @m_got : !llvm.ptr
    llvm.call @puts(%g) : (!llvm.ptr) -> ()
    llvm.call @puthex(%got) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // First failing step wins (t_expect_eq); a new failure is reported.
  func.func private @step_eq(%acc: i64, %step: i64, %got: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @t_expect_eq(%acc, %got, %want, %step) : (i64, i64, i64, i64) -> i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %fresh = arith.andi %clean, %bad : i1
    scf.if %fresh {
      func.call @report(%step, %got) : (i64, i64) -> ()
    }
    return %r : i64
  }

  func.func private @step_true(%acc: i64, %step: i64, %ok: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %ok : i1 to i64
    %r = func.call @step_eq(%acc, %step, %v, %c1) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // The live hot-added disk other than `old`: a blk device with serial
  // r0hotplug whose virtio device has not failed, on a record behind a
  // bridge that its slot has not dropped; null when there is none.
  func.func private @find_disk(%old: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %tag = llvm.mlir.addressof @m_serial : !llvm.ptr
    %n = llvm.call @blk_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %bd = llvm.call @blk_at(%i) : (i64) -> !llvm.ptr
      %ser = llvm.call @blk_serial(%bd) : (!llvm.ptr) -> !llvm.ptr
      %d = llvm.call @memcmp(%ser, %tag, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %named = arith.cmpi eq, %d, %z32 : i32
      %x = scf.if %named -> (!llvm.ptr) {
        %vd = layout.load %bd, @blk_dev::@vdev : !llvm.ptr -> !llvm.ptr
        %f = llvm.call @virtio_failed(%vd) : (!llvm.ptr) -> i1
        %pci = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
        %br = layout.load %pci, @pci::@bridge : !llvm.ptr -> i64
        %g = layout.load %pci, @pci::@gone : !llvm.ptr -> i64
        %behind = arith.cmpi ne, %br, %c0 : i64
        %kept = arith.cmpi eq, %g, %c0 : i64
        %fresh = llvm.icmp "ne" %bd, %old : !llvm.ptr
        %true = arith.constant true
        %live = arith.xori %f, %true : i1
        %ok0 = arith.andi %behind, %kept : i1
        %ok1 = arith.andi %ok0, %fresh : i1
        %ok = arith.andi %ok1, %live : i1
        %y = llvm.select %ok, %bd, %acc : i1, !llvm.ptr
        scf.yield %y : !llvm.ptr
      } else {
        scf.yield %acc : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // find_disk(old), retried every 10 ms for up to 30 s.
  func.func private @await_disk(%old: !llvm.ptr) -> !llvm.ptr {
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %first = func.call @find_disk(%old) : (!llvm.ptr) -> !llvm.ptr
    %r = scf.while (%d = %first) : (!llvm.ptr) -> !llvm.ptr {
      %none = llvm.icmp "eq" %d, %null : !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %go = arith.andi %none, %left : i1
      scf.condition(%go) %d : !llvm.ptr
    } do {
    ^bb0(%d2: !llvm.ptr):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      %d3 = func.call @find_disk(%old) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %d3 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Slot Status of the slot above pci once no event is pending (bits 0
  // and 3 clear), waited for up to 10 s.  The slot task probes the
  // functions inside the slot's enable, before the Power Indicator goes on
  // and the slot leaves its blinking state (pciehp.mlir @enable, as Linux
  // pciehp_enable_slot), and pci_slot_status reports Attention Button
  // Pressed while it blinks: a driver can bind before the slot settles.
  func.func private @await_settled(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 10000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %first = llvm.call @pci_slot_status(%pci) : (!llvm.ptr) -> i64
    %r = scf.while (%st = %first) : (i64) -> i64 {
      %ev = arith.andi %st, %c9 : i64
      %busy = arith.cmpi ne, %ev, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %go = arith.andi %busy, %left : i1
      scf.condition(%go) %st : i64
    } do {
    ^bb0(%x: i64):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      %st2 = llvm.call @pci_slot_status(%pci) : (!llvm.ptr) -> i64
      scf.yield %st2 : i64
    }
    return %r : i64
  }

  // The removal of disk bd finished (its record gone, its device FAILED),
  // waited for up to 30 s.
  func.func private @await_removed(%bd: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %vd = layout.load %bd, @blk_dev::@vdev : !llvm.ptr -> !llvm.ptr
    %pci = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = scf.while : () -> i1 {
      %g = layout.load %pci, @pci::@gone atomic acquire : !llvm.ptr -> i64
      %gone = arith.cmpi ne, %g, %c0 : i64
      %f = llvm.call @virtio_failed(%vd) : (!llvm.ptr) -> i1
      %done = arith.andi %gone, %f : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %wait = arith.xori %done, %true : i1
      %go = arith.andi %wait, %left : i1
      scf.condition(%go) %done : i1
    } do {
    ^bb0(%x: i1):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      scf.yield
    }
    return %r : i1
  }

  // Byte i of a 4 KiB pattern: (i * mul + add) mod 256.
  func.func private @fill(%buf: !llvm.ptr, %mul: i64, %add: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    scf.for %i = %c0 to %c4096 step %c1 : i64 {
      %m = arith.muli %i, %mul : i64
      %v = arith.addi %m, %add : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    return
  }

  // Reads 4 KiB at `sector` of bd and compares them with the pattern
  // (mul, add): steps `step` (bytes read) and step + 1 (contents).
  func.func private @check_read(%acc: i64, %step: i64, %bd: !llvm.ptr, %sector: i64, %mul: i64, %add: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %z32 = arith.constant 0 : i32
    %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    func.call @fill(%want, %mul, %add) : (!llvm.ptr, i64, i64) -> ()
    %rd = llvm.call @blk_dev_rw(%bd, %c0, %sector, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @step_eq(%acc, %step, %rd, %c4096) : (i64, i64, i64, i64) -> i64
    %d = llvm.call @memcmp(%buf, %want, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %s2 = arith.addi %step, %c1 : i64
    %a2 = func.call @step_true(%a1, %s2, %same) : (i64, i64, i1) -> i64
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  // rng_dev_read until it gives entropy (gone false) or answers -ENODEV
  // (gone true), retried every 10 ms for up to 30 s: the last result.
  func.func private @await_rng(%gone: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %enodev = arith.constant -19 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %buf = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %first = llvm.call @rng_dev_read(%buf, %c32) : (!llvm.ptr, i64) -> i64
    %r = scf.while (%x = %first) : (i64) -> i64 {
      %some = arith.cmpi sgt, %x, %c0 : i64
      %absent = arith.cmpi eq, %x, %enodev : i64
      %reached = arith.select %gone, %absent, %some : i1
      %true = arith.constant true
      %none = arith.xori %reached, %true : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %go = arith.andi %none, %left : i1
      scf.condition(%go) %x : i64
    } do {
    ^bb0(%x2: i64):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      %x3 = llvm.call @rng_dev_read(%buf, %c32) : (!llvm.ptr, i64) -> i64
      scf.yield %x3 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // 4 KiB of the 9P export's hot.txt compared with the helper's pattern
  // (byte i = 11 i + 5): 1 when they match, 0 when not, or the error.
  func.func private @p9_use() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c4096 = arith.constant 4096 : i64
    %path = llvm.mlir.addressof @m_p9file : !llvm.ptr
    %fid = llvm.call @p9_walk(%path) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %fid, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %fid : i64
    } else {
      %o = llvm.call @p9_open(%fid, %c0) : (i64, i64) -> i64
      %obad = arith.cmpi slt, %o, %c0 : i64
      %x = scf.if %obad -> (i64) {
        scf.yield %o : i64
      } else {
        %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
        %want = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
        func.call @fill(%want, %c11, %c5) : (!llvm.ptr, i64, i64) -> ()
        %got = llvm.call @p9_read(%fid, %c0, %buf, %c4096) : (i64, i64, !llvm.ptr, i64) -> i64
        %d = llvm.call @memcmp(%buf, %want, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z32 = arith.constant 0 : i32
        %same = arith.cmpi eq, %d, %z32 : i32
        %full = arith.cmpi eq, %got, %c4096 : i64
        %ok = arith.andi %same, %full : i1
        %v0 = arith.extui %ok : i1 to i64
        %rerr = arith.cmpi slt, %got, %c0 : i64
        %v = arith.select %rerr, %got, %v0 : i64
        llvm.call @free(%want) : (!llvm.ptr) -> ()
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %v : i64
      }
      %cl = llvm.call @p9_clunk(%fid) : (i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // A read of the RTC's wall clock (ns) or the error.
  func.func private @rtc_use() -> i64 {
    %id = llvm.call @rtc_wall_clock() : () -> i64
    %r = llvm.call @rtc_read(%id) : (i64) -> i64
    return %r : i64
  }

  // Device k's use (0 p9_use, 1 rtc_use) until it succeeds (gone false:
  // p9 1, rtc > 0) or answers -ENODEV (gone true), retried every 10 ms for
  // up to 30 s: the last result.
  func.func private @use(%k: i64) -> i64 {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = func.call @p9_use() : () -> i64
      scf.yield %x : i64
    }
    default {
      %x = func.call @rtc_use() : () -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @await_use(%k: i64, %gone: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %first = func.call @use(%k) : (i64) -> i64
    %r = scf.while (%x = %first) : (i64) -> i64 {
      %some = arith.cmpi sgt, %x, %c0 : i64
      %absent = arith.cmpi eq, %x, %enodev : i64
      %reached = arith.select %gone, %absent, %some : i1
      %true = arith.constant true
      %none = arith.xori %reached, %true : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %go = arith.andi %none, %left : i1
      scf.condition(%go) %x : i64
    } do {
    ^bb0(%x2: i64):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      %x3 = func.call @use(%k) : (i64) -> i64
      scf.yield %x3 : i64
    }
    return %r : i64
  }

  // Steps step, step + 1: the 9P and RTC devices in use (gone false) or
  // answering -ENODEV (gone true).
  func.func private @check_more(%acc: i64, %step: i64, %gone: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %r:2 = scf.for %k = %c0 to %c2 step %c1 iter_args(%a = %acc, %s = %step) -> (i64, i64) : i64 {
      %x = func.call @await_use(%k, %gone) : (i64, i1) -> i64
      %p9 = arith.cmpi eq, %k, %c0 : i64
      %pos = arith.cmpi sgt, %x, %c0 : i64
      %one = arith.cmpi eq, %x, %c1 : i64
      %used = arith.select %p9, %one, %pos : i1
      %absent = arith.cmpi eq, %x, %enodev : i64
      %ok = arith.select %gone, %absent, %used : i1
      %a1 = func.call @step_true(%a, %s, %ok) : (i64, i64, i1) -> i64
      %s1 = arith.addi %s, %c1 : i64
      scf.yield %a1, %s1 : i64, i64
    }
    return %r#0 : i64
  }

  // Whether hot-added device `kind` is bound: 0 virtio-net (pairs),
  // 1 virtio-serial (ports), 2 virtio-scsi, 3 virtio-sound.
  func.func private @bound(%kind: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %ki = arith.index_cast %kind : i64 to index
    %r = scf.index_switch %ki -> i1
    case 0 {
      %n = llvm.call @net_pairs() : () -> i64
      %b = arith.cmpi sgt, %n, %c0 : i64
      scf.yield %b : i1
    }
    case 1 {
      %n = llvm.call @cons_ports() : () -> i64
      %b = arith.cmpi sgt, %n, %c0 : i64
      scf.yield %b : i1
    }
    case 2 {
      %b = llvm.call @scsi_present() : () -> i1
      scf.yield %b : i1
    }
    default {
      %b = llvm.call @snd_available() : () -> i1
      scf.yield %b : i1
    }
    return %r : i1
  }

  // bound(kind) == want, retried every 10 ms for up to 30 s.
  func.func private @await_bound(%kind: i64, %want: i1) -> i1 {
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = scf.while : () -> i1 {
      %b = func.call @bound(%kind) : (i64) -> i1
      %ok = arith.cmpi eq, %b, %want : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %miss = arith.xori %ok, %true : i1
      %go = arith.andi %miss, %left : i1
      scf.condition(%go) %ok : i1
    } do {
    ^bb0(%x: i1):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      scf.yield
    }
    return %r : i1
  }

  func.func private @st8(%p: !llvm.ptr, %off: i64, %v: i64) {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }

  // Sends an ARP request for the user network's gateway 10.0.2.2 from
  // 10.0.2.15 straight through the driver (net_xmit); its result.
  func.func private @arp_send() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c42 = arith.constant 42 : i64
    %c255 = arith.constant 255 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %nop = llvm.icmp "eq" %p, %null : !llvm.ptr
    %r = scf.if %nop -> (i64) {
      scf.yield %enomem : i64
    } else {
      %f = llvm.call @pkt_put(%p, %c42) : (!llvm.ptr, i64) -> !llvm.ptr
      %z = arith.constant 0 : i8
      "llvm.intr.memset"(%f, %z, %c42) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      scf.for %i = %c0 to %c6 step %c1 : i64 {
        func.call @st8(%f, %i, %c255) : (!llvm.ptr, i64, i64) -> ()
      }
      %src = llvm.getelementptr %f[6] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @net_mac(%src) : (!llvm.ptr) -> ()
      %sha = llvm.getelementptr %f[22] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @net_mac(%sha) : (!llvm.ptr) -> ()
      %o12 = arith.constant 12 : i64
      %o13 = arith.constant 13 : i64
      func.call @st8(%f, %o12, %c8) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o13, %c6) : (!llvm.ptr, i64, i64) -> ()
      // htype 1, ptype 0x0800, hlen 6, plen 4, op 1 (request).
      %o15 = arith.constant 15 : i64
      %o16 = arith.constant 16 : i64
      %o18 = arith.constant 18 : i64
      %o19 = arith.constant 19 : i64
      %o21 = arith.constant 21 : i64
      func.call @st8(%f, %o15, %c1) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o16, %c8) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o18, %c6) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o19, %c4) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o21, %c1) : (!llvm.ptr, i64, i64) -> ()
      // spa 10.0.2.15 at 28, tpa 10.0.2.2 at 38.
      %o28 = arith.constant 28 : i64
      %o30 = arith.constant 30 : i64
      %o31 = arith.constant 31 : i64
      %o38 = arith.constant 38 : i64
      %o40 = arith.constant 40 : i64
      %o41 = arith.constant 41 : i64
      func.call @st8(%f, %o28, %c10) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o30, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o31, %c15) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o38, %c10) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o40, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%f, %o41, %c2) : (!llvm.ptr, i64, i64) -> ()
      %x = llvm.call @net_xmit(%p) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // The DHCP lease's router (0 when no lease is bound).
  func.func private @lease_router() -> i64 {
    %c0 = arith.constant 0 : i64
    %lsz = layout.size @dhcp_lease
    %l = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
    %g = llvm.call @dhcp_lease(%l) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %g, %c0 : i64
    %rt = layout.load %l, @dhcp_lease::@router : !llvm.ptr -> i64
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %rt, %c0 : i64
    return %r : i64
  }

  // ICMP echo to gw (56 bytes, up to 3 attempts of 2 s: the first may
  // wait for ARP): the round-trip time or the last error.
  func.func private @ping(%gw: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %id = arith.constant 21041 : i64
    %t = arith.constant 2000000000 : i64
    %c4096 = arith.constant 4096 : i64
    %data = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    func.call @fill(%data, %c3, %c1) : (!llvm.ptr, i64, i64) -> ()
    %rtt = scf.for %k = %c0 to %c3 step %c1 iter_args(%res = %c0) -> (i64) : i64 {
      %need = arith.cmpi sle, %res, %c0 : i64
      %v = scf.if %need -> (i64) {
        %seq = arith.addi %k, %c1 : i64
        %x = llvm.call @icmp4_ping(%gw, %id, %seq, %data, %c56, %t) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %res : i64
      }
      scf.yield %v : i64
    }
    llvm.call @free(%data) : (!llvm.ptr) -> ()
    return %rtt : i64
  }

  // A 100-byte datagram (byte i = 5 i + tag) to the helper's echo service
  // behind gw comes back unchanged (up to 5 attempts, 2 s each): 1, 0
  // when no matching echo came, or the port lookup's error.
  func.func private @udp_echo(%gw: i64, %tag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %c4096 = arith.constant 4096 : i64
    %z32 = arith.constant 0 : i32
    %t = arith.constant 2000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.mlir.addressof @m_echo : !llvm.ptr
    %port = func.call @t_port(%key, %c4) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi sgt, %port, %c0 : i64
    %r = scf.if %has -> (i64) {
      %out = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %in = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      func.call @fill(%out, %c5, %tag) : (!llvm.ptr, i64, i64) -> ()
      %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      llvm.call @ipa_set4(%d16, %gw) : (!llvm.ptr, i64) -> ()
      %s = llvm.call @udp_open() : () -> !llvm.ptr
      %ok = scf.for %k = %c0 to %c5 step %c1 iter_args(%got = %c0) -> (i64) : i64 {
        %need = arith.cmpi eq, %got, %c0 : i64
        %v = scf.if %need -> (i64) {
          %x = llvm.call @udp_sendto(%s, %d16, %port, %out, %c100) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %n = llvm.call @udp_recvfrom(%s, %in, %c4096, %null, %null, %t) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          %len = arith.cmpi eq, %n, %c100 : i64
          %d = llvm.call @memcmp(%in, %out, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %same = arith.cmpi eq, %d, %z32 : i32
          %match = arith.andi %len, %same : i1
          %m = arith.extui %match : i1 to i64
          scf.yield %m : i64
        } else {
          scf.yield %got : i64
        }
        scf.yield %v : i64
      }
      llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
      llvm.call @free(%in) : (!llvm.ptr) -> ()
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      scf.yield %ok : i64
    } else {
      scf.yield %port : i64
    }
    return %r : i64
  }

  // The stack on the hot-added NIC: steps base + 1 (a DHCP lease bound
  // within 30 s), base + 8 (its address configured), base + 9 (the
  // lease's router answers ICMP echo), base + 10 (UDP echo through it,
  // datagrams tagged `tag`).
  func.func private @use_net(%acc: i64, %base: i64, %tag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %lsz = layout.size @dhcp_lease
    %t = arith.constant 30000000000 : i64
    %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
    %s1 = arith.addi %base, %c1 : i64
    %a1 = func.call @step_eq(%acc, %s1, %w, %c0) : (i64, i64, i64, i64) -> i64
    %l = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
    %g = llvm.call @dhcp_lease(%l) : (!llvm.ptr) -> i64
    %addr = layout.load %l, @dhcp_lease::@addr : !llvm.ptr -> i64
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    %a4 = llvm.call @net_addr4() : () -> i64
    %leased = arith.cmpi eq, %g, %c0 : i64
    %some = arith.cmpi ne, %addr, %c0 : i64
    %same = arith.cmpi eq, %a4, %addr : i64
    %o0 = arith.andi %leased, %some : i1
    %o1 = arith.andi %o0, %same : i1
    %s8 = arith.addi %base, %c8 : i64
    %a8 = func.call @step_true(%a1, %s8, %o1) : (i64, i64, i1) -> i64
    %gw = func.call @lease_router() : () -> i64
    %rtt = func.call @ping(%gw) : (i64) -> i64
    %pinged = arith.cmpi sgt, %rtt, %c0 : i64
    %s9 = arith.addi %base, %c9 : i64
    %a9 = func.call @step_true(%a8, %s9, %pinged) : (i64, i64, i1) -> i64
    %e = func.call @udp_echo(%gw, %tag) : (i64, i64) -> i64
    %s10 = arith.addi %base, %c10 : i64
    %a10 = func.call @step_eq(%a9, %s10, %e, %c1) : (i64, i64, i64, i64) -> i64
    return %a10 : i64
  }

  // Writes msg (len bytes) to the hot-added console port; bytes written
  // or the error.
  func.func private @use_cons(%msg: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c13 = arith.constant 13 : i64
    %ms = arith.constant 30000 : i64
    %nm = llvm.mlir.addressof @m_hotcon : !llvm.ptr
    %id = llvm.call @cons_port_wait(%nm, %c13, %ms) : (!llvm.ptr, i64, i64) -> i64
    %found = arith.cmpi sge, %id, %c0 : i64
    %r = scf.if %found -> (i64) {
      %w = llvm.call @cons_port_write(%id, %msg, %len) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %w : i64
    } else {
      scf.yield %id : i64
    }
    return %r : i64
  }

  // READ CAPACITY of the hot-added LUN (target 2, LUN 0): its block count
  // or the error.
  func.func private @use_scsi() -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %addr = arith.constant 131072 : i64
    %out = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @scsi_capacity(%addr, %out) : (i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %blocks = llvm.load %out : !llvm.ptr -> i64
    %r = arith.select %ok, %blocks, %e : i64
    return %r : i64
  }

  // PCM_INFO of stream 0 of the hot-added sound device.
  func.func private @use_snd() -> i64 {
    %c4 = arith.constant 4 : i64
    %c0 = arith.constant 0 : i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @snd_pcm_info(%c0, %out) : (i64, !llvm.ptr) -> i64
    return %e : i64
  }

  // Binds and uses the four devices added with the disk; steps from
  // `base`: base bound net, +1 DHCP bound (+8 .. +10: use_net), +2 bound
  // console, +3 console write (msg), +4 bound scsi, +5 capacity 2048
  // blocks, +6 bound sound, +7 PCM_INFO.
  func.func private @use_all(%acc: i64, %base: i64, %msg: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c2048 = arith.constant 2048 : i64
    %true = arith.constant true
    %b0 = func.call @await_bound(%c0, %true) : (i64, i1) -> i1
    %a0 = func.call @step_true(%acc, %base, %b0) : (i64, i64, i1) -> i64
    %a1 = func.call @use_net(%a0, %base, %base) : (i64, i64, i64) -> i64
    %s1 = arith.addi %base, %c1 : i64
    %b1 = func.call @await_bound(%c1, %true) : (i64, i1) -> i1
    %s2 = arith.addi %s1, %c1 : i64
    %a2 = func.call @step_true(%a1, %s2, %b1) : (i64, i64, i1) -> i64
    %w = func.call @use_cons(%msg, %len) : (!llvm.ptr, i64) -> i64
    %s3 = arith.addi %s2, %c1 : i64
    %a3 = func.call @step_eq(%a2, %s3, %w, %len) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @await_bound(%c2, %true) : (i64, i1) -> i1
    %s4 = arith.addi %s3, %c1 : i64
    %a4 = func.call @step_true(%a3, %s4, %b2) : (i64, i64, i1) -> i64
    %cap = func.call @use_scsi() : () -> i64
    %s5 = arith.addi %s4, %c1 : i64
    %a5 = func.call @step_eq(%a4, %s5, %cap, %c2048) : (i64, i64, i64, i64) -> i64
    %b3 = func.call @await_bound(%c3, %true) : (i64, i1) -> i1
    %s6 = arith.addi %s5, %c1 : i64
    %a6 = func.call @step_true(%a5, %s6, %b3) : (i64, i64, i1) -> i64
    %pi = func.call @use_snd() : () -> i64
    %s7 = arith.addi %s6, %c1 : i64
    %a7 = func.call @step_eq(%a6, %s7, %pi, %c0) : (i64, i64, i64, i64) -> i64
    return %a7 : i64
  }

  // After the removal every one of the four drivers let its device go:
  // steps base .. base + 3; then net_xmit answers -ENODEV (base + 4), the
  // stack dropped the address within 30 s (base + 5) and the lease
  // (base + 6).
  func.func private @gone_all(%acc: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %enodev = arith.constant -19 : i64
    %false = arith.constant false
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %g = func.call @await_bound(%k, %false) : (i64, i1) -> i1
      %s = arith.addi %base, %k : i64
      %a2 = func.call @step_true(%a, %s, %g) : (i64, i64, i1) -> i64
      scf.yield %a2 : i64
    }
    %x = func.call @arp_send() : () -> i64
    %s4 = arith.addi %base, %c4 : i64
    %r2 = func.call @step_eq(%r, %s4, %x, %enodev) : (i64, i64, i64, i64) -> i64
    %nolink = func.call @await_unaddressed() : () -> i1
    %c5 = arith.constant 5 : i64
    %s5 = arith.addi %base, %c5 : i64
    %r3 = func.call @step_true(%r2, %s5, %nolink) : (i64, i64, i1) -> i64
    %lsz = layout.size @dhcp_lease
    %l = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
    %g = llvm.call @dhcp_lease(%l) : (!llvm.ptr) -> i64
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    %enoent = arith.constant -2 : i64
    %c6 = arith.constant 6 : i64
    %s6 = arith.addi %base, %c6 : i64
    %r4 = func.call @step_eq(%r3, %s6, %g, %enoent) : (i64, i64, i64, i64) -> i64
    return %r4 : i64
  }

  // No IPv4 address any more (net_addr4 0), retried every 10 ms for up to
  // 30 s.
  func.func private @await_unaddressed() -> i1 {
    %c0 = arith.constant 0 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = scf.while : () -> i1 {
      %a = llvm.call @net_addr4() : () -> i64
      %none = arith.cmpi eq, %a, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %miss = arith.xori %none, %true : i1
      %go = arith.andi %miss, %left : i1
      scf.condition(%go) %none : i1
    } do {
    ^bb0(%x: i1):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      scf.yield
    }
    return %r : i1
  }

  //===-- what the stack learned on the link vs. static configuration ---===//

  // Some IPv6 address is link-local (fe80::/10: autoconfiguration's).
  func.func private @has_ll() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %fe = arith.constant 254 : i8
    %mc0 = arith.constant -64 : i8
    %m80 = arith.constant -128 : i8
    %false = arith.constant false
    %a = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%f = %false) -> (i1) : i64 {
      %pl = llvm.call @net_addr_at(%i, %a) : (i64, !llvm.ptr) -> i64
      %have = arith.cmpi sge, %pl, %c0 : i64
      %b0 = llvm.load %a : !llvm.ptr -> i8
      %p1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %b1 = llvm.load %p1 : !llvm.ptr -> i8
      %e0 = arith.cmpi eq, %b0, %fe : i8
      %h1 = arith.andi %b1, %mc0 : i8
      %e1 = arith.cmpi eq, %h1, %m80 : i8
      %ll0 = arith.andi %e0, %e1 : i1
      %ll = arith.andi %have, %ll0 : i1
      %f1 = arith.ori %f, %ll : i1
      scf.yield %f1 : i1
    }
    return %r : i1
  }

  // has_ll() == want, retried every 10 ms for up to 30 s.
  func.func private @await_ll(%want: i1) -> i1 {
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = scf.while : () -> i1 {
      %h = func.call @has_ll() : () -> i1
      %ok = arith.cmpi eq, %h, %want : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %miss = arith.xori %ok, %true : i1
      %go = arith.andi %miss, %left : i1
      scf.condition(%go) %ok : i1
    } do {
    ^bb0(%x: i1):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      scf.yield
    }
    return %r : i1
  }

  // The static address is the only IPv6 address.
  func.func private @only_static6() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %st = llvm.mlir.addressof @k_static6 : !llvm.ptr
    %a = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%ok = %true, %seen = %c0) -> (i1, i64) : i64 {
      %pl = llvm.call @net_addr_at(%i, %a) : (i64, !llvm.ptr) -> i64
      %have = arith.cmpi sge, %pl, %c0 : i64
      %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
      %v6n = arith.xori %v4, %true : i1
      %v6 = arith.andi %have, %v6n : i1
      %same = llvm.call @ipa_eq(%a, %st) : (!llvm.ptr, !llvm.ptr) -> i1
      %other0 = arith.xori %same, %true : i1
      %other = arith.andi %v6, %other0 : i1
      %nother = arith.xori %other, %true : i1
      %ok1 = arith.andi %ok, %nother : i1
      %hit = arith.andi %v6, %same : i1
      %hi = arith.extui %hit : i1 to i64
      %seen1 = arith.addi %seen, %hi : i64
      scf.yield %ok1, %seen1 : i1, i64
    }
    %one = arith.cmpi eq, %r#1, %c1 : i64
    %res = arith.andi %r#0, %one : i1
    return %res : i1
  }

  // A route to dst/plen exists.
  func.func private @route_has(%dst: !llvm.ptr, %plen: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %rt = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
    %r:2 = scf.while (%i = %c0, %f = %false) : (i64, i1) -> (i64, i1) {
      %e = llvm.call @route_at(%i, %rt) : (i64, !llvm.ptr) -> i64
      %more = arith.cmpi eq, %e, %c0 : i64
      %true = arith.constant true
      %nf = arith.xori %f, %true : i1
      %go = arith.andi %more, %nf : i1
      scf.condition(%go) %i, %f : i64, i1
    } do {
    ^bb0(%i: i64, %f: i1):
      %plp = llvm.getelementptr %rt[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %pl = llvm.load %plp : !llvm.ptr -> i64
      %d = llvm.call @ipa_eq(%rt, %dst) : (!llvm.ptr, !llvm.ptr) -> i1
      %p = arith.cmpi eq, %pl, %plen : i64
      %hit = arith.andi %d, %p : i1
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %hit : i64, i1
    }
    return %r#1 : i1
  }

  // The static route and the static address's on-link route.
  func.func private @static_routes() -> i1 {
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %rt6 = llvm.mlir.addressof @k_rt6 : !llvm.ptr
    %on6 = llvm.mlir.addressof @k_onlink6 : !llvm.ptr
    %a = func.call @route_has(%rt6, %c32) : (!llvm.ptr, i64) -> i1
    %b = func.call @route_has(%on6, %c64) : (!llvm.ptr, i64) -> i1
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // Static configuration and source-specific joins on socket s: steps
  // base (address and route added), base + 1 (both groups joined).
  func.func private @static_setup(%acc: i64, %base: i64, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %st = llvm.mlir.addressof @k_static6 : !llvm.ptr
    %rt6 = llvm.mlir.addressof @k_rt6 : !llvm.ptr
    %gw6 = llvm.mlir.addressof @k_gw6 : !llvm.ptr
    %g6 = llvm.mlir.addressof @k_grp6 : !llvm.ptr
    %x = llvm.call @net_addr_add(%st, %c64) : (!llvm.ptr, i64) -> i64
    %y = llvm.call @route_add(%rt6, %c32, %gw6, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %xy = arith.ori %x, %y : i64
    %a0 = func.call @step_eq(%acc, %base, %xy, %c0) : (i64, i64, i64, i64) -> i64
    %g4 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %s4 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %grp4 = arith.constant 3892380163 : i64
    %src4 = arith.constant 167772674 : i64
    llvm.call @ipa_set4(%g4, %grp4) : (!llvm.ptr, i64) -> ()
    llvm.call @ipa_set4(%s4, %src4) : (!llvm.ptr, i64) -> ()
    %j4 = llvm.call @udp_join_group(%s, %g4, %s4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %j6 = llvm.call @udp_join_group(%s, %g6, %gw6) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %j = arith.ori %j4, %j6 : i64
    %s1 = arith.addi %base, %c1 : i64
    %a1 = func.call @step_eq(%a0, %s1, %j, %c0) : (i64, i64, i64, i64) -> i64
    return %a1 : i64
  }

  // After a NIC attach: TO_IN records (mc_stat 13: only mc_link_up's
  // reports of the two INCLUDE groups) at least to_in0 + 4 (two groups,
  // robustness 2) and IGMPv3 reports (mc_stat 4) at least igmp0 + 2,
  // waited for up to 10 s: steps base, base + 1.
  func.func private @await_rereport(%acc: i64, %base: i64, %to_in0: i64, %igmp0: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 10000000000 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %wt = arith.addi %to_in0, %c4 : i64
    %wi = arith.addi %igmp0, %c2 : i64
    %r:2 = scf.while : () -> (i64, i64) {
      %ti = llvm.call @mc_stat(%c13) : (i64) -> i64
      %ig = llvm.call @mc_stat(%c4) : (i64) -> i64
      %a = arith.cmpi sge, %ti, %wt : i64
      %b = arith.cmpi sge, %ig, %wi : i64
      %ok = arith.andi %a, %b : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %miss = arith.xori %ok, %true : i1
      %go = arith.andi %miss, %left : i1
      scf.condition(%go) %ti, %ig : i64, i64
    } do {
    ^bb0(%x: i64, %y: i64):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      scf.yield
    }
    %ta = arith.cmpi sge, %r#0, %wt : i64
    %a0 = func.call @step_true(%acc, %base, %ta) : (i64, i64, i1) -> i64
    %ib = arith.cmpi sge, %r#1, %wi : i64
    %s1 = arith.addi %base, %c1 : i64
    %a1 = func.call @step_true(%a0, %s1, %ib) : (i64, i64, i1) -> i64
    return %a1 : i64
  }

  func.func @test_pciehp_hot_add() -> i64 attributes {test.cases = "hotplug", test.timeout_ms = 240000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c73 = arith.constant 73 : i64
    %c4096 = arith.constant 4096 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    // No entropy device before the hot-add.
    %rb = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %r0 = llvm.call @rng_dev_read(%rb, %c32) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%rb) : (!llvm.ptr) -> ()
    %s1 = arith.constant 1 : i64
    %a1 = func.call @step_eq(%c0, %s1, %r0, %enodev) : (i64, i64, i64, i64) -> i64
    %mr = llvm.mlir.addressof @m_ready : !llvm.ptr
    llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    // The disk appears behind its port; once the slot's enable finished,
    // the slot is occupied with no event pending.
    %bd = func.call @await_disk(%null) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %bd, %null : !llvm.ptr
    %s2 = arith.constant 2 : i64
    %a2 = func.call @step_true(%a1, %s2, %has) : (i64, i64, i1) -> i64
    %r = scf.if %has -> (i64) {
      %vd = layout.load %bd, @blk_dev::@vdev : !llvm.ptr -> !llvm.ptr
      %pci = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
      %b32 = layout.load %pci, @pci::@bdf : !llvm.ptr -> i32
      %bdf = arith.extui %b32 : i32 to i64
      %here = llvm.call @pci_present(%pci) : (!llvm.ptr) -> i1
      %s3 = arith.constant 3 : i64
      %a3 = func.call @step_true(%a2, %s3, %here) : (i64, i64, i1) -> i64
      %st = func.call @await_settled(%pci) : (!llvm.ptr) -> i64
      %stm = arith.andi %st, %c73 : i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @step_eq(%a3, %s4, %stm, %c64) : (i64, i64, i64, i64) -> i64
      // Real I/O: the helper's pattern at sector 8; this test's at 16,
      // written, flushed and read back.
      %s5 = arith.constant 5 : i64
      %a6 = func.call @check_read(%a4, %s5, %bd, %c8, %c7, %c3) : (i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      %wb = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      func.call @fill(%wb, %c13, %c5) : (!llvm.ptr, i64, i64) -> ()
      %wr = llvm.call @blk_dev_rw(%bd, %c1, %c16, %wb, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%wb) : (!llvm.ptr) -> ()
      %s7 = arith.constant 7 : i64
      %a7 = func.call @step_eq(%a6, %s7, %wr, %c0) : (i64, i64, i64, i64) -> i64
      %fl = llvm.call @blk_dev_flush(%bd) : (!llvm.ptr) -> i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @step_eq(%a7, %s8, %fl, %c0) : (i64, i64, i64, i64) -> i64
      %s9 = arith.constant 9 : i64
      %a10 = func.call @check_read(%a8, %s9, %bd, %c16, %c13, %c5) : (i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      // The hot-added virtio-rng (MSI port) gives entropy.
      %false = arith.constant false
      %rn = func.call @await_rng(%false) : (i1) -> i64
      %rok = arith.cmpi sgt, %rn, %c0 : i64
      %s11 = arith.constant 11 : i64
      %a11r = func.call @step_true(%a10, %s11, %rok) : (i64, i64, i1) -> i64
      // The network, serial, SCSI and sound devices added with them.
      %c20 = arith.constant 20 : i64
      %s30 = arith.constant 30 : i64
      %msg1 = llvm.mlir.addressof @m_con1 : !llvm.ptr
      %a11u = func.call @use_all(%a11r, %s30, %msg1, %c20) : (i64, i64, !llvm.ptr, i64) -> i64
      // The hot-added 9P export and RTC in use (steps 70, 71).
      %s70 = arith.constant 70 : i64
      %a11 = func.call @check_more(%a11u, %s70, %false) : (i64, i64, i1) -> i64
      %n0 = llvm.call @pci_dev_count() : () -> i64
      %c2 = arith.constant 2 : i64
      %acks0 = llvm.call @dhcp_stat(%c2) : (i64) -> i64
      // Autoconfiguration assigned a link-local address (step 80); static
      // IPv6 configuration and two source-specific groups (81, 82).
      %ll1 = func.call @await_ll(%true) : (i1) -> i1
      %s80 = arith.constant 80 : i64
      %a11l = func.call @step_true(%a11, %s80, %ll1) : (i64, i64, i1) -> i64
      %msock = llvm.call @udp_open() : () -> !llvm.ptr
      %s81 = arith.constant 81 : i64
      %a11s = func.call @static_setup(%a11l, %s81, %msock) : (i64, i64, !llvm.ptr) -> i64
      // Removal through the attention button.
      %mrm = llvm.mlir.addressof @m_remove : !llvm.ptr
      llvm.call @puts(%mrm) : (!llvm.ptr) -> ()
      %gone = func.call @await_removed(%bd) : (!llvm.ptr) -> i1
      %s12 = arith.constant 12 : i64
      %a12 = func.call @step_true(%a11s, %s12, %gone) : (i64, i64, i1) -> i64
      %still = llvm.call @pci_present(%pci) : (!llvm.ptr) -> i1
      %absent = arith.xori %still, %true : i1
      %s13 = arith.constant 13 : i64
      %a13 = func.call @step_true(%a12, %s13, %absent) : (i64, i64, i1) -> i64
      %ob = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %orr = llvm.call @blk_dev_rw(%bd, %c0, %c8, %ob, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%ob) : (!llvm.ptr) -> ()
      %ofail = arith.cmpi slt, %orr, %c0 : i64
      %s14 = arith.constant 14 : i64
      %a14a = func.call @step_true(%a13, %s14, %ofail) : (i64, i64, i1) -> i64
      // The rng's driver let it go: no entropy device.
      %rg = func.call @await_rng(%true) : (i1) -> i64
      %s22 = arith.constant 22 : i64
      %a14r = func.call @step_eq(%a14a, %s22, %rg, %enodev) : (i64, i64, i64, i64) -> i64
      %s40 = arith.constant 40 : i64
      %a14g = func.call @gone_all(%a14r, %s40) : (i64, i64) -> i64
      // Their drivers let them go too (steps 72, 73).
      %s72 = arith.constant 72 : i64
      %a14m = func.call @check_more(%a14g, %s72, %true) : (i64, i64, i1) -> i64
      // The detach dropped what was learned on the link (no link-local
      // address, step 83) and kept the static configuration (84, 85).
      %llgone = func.call @await_ll(%false) : (i1) -> i1
      %s83 = arith.constant 83 : i64
      %a14x = func.call @step_true(%a14m, %s83, %llgone) : (i64, i64, i1) -> i64
      %only = func.call @only_static6() : () -> i1
      %s84 = arith.constant 84 : i64
      %a14y = func.call @step_true(%a14x, %s84, %only) : (i64, i64, i1) -> i64
      %kept = func.call @static_routes() : () -> i1
      %s85 = arith.constant 85 : i64
      %a14 = func.call @step_true(%a14y, %s85, %kept) : (i64, i64, i1) -> i64
      %c13m = arith.constant 13 : i64
      %c4m = arith.constant 4 : i64
      %toin0 = llvm.call @mc_stat(%c13m) : (i64) -> i64
      %igmp0 = llvm.call @mc_stat(%c4m) : (i64) -> i64
      %mrd = llvm.mlir.addressof @m_removed : !llvm.ptr
      llvm.call @puts(%mrd) : (!llvm.ptr) -> ()
      // Re-added into the same slot: a new record in the gone record's
      // index (same bdf), and both patterns on the disk.
      %bd2 = func.call @await_disk(%bd) : (!llvm.ptr) -> !llvm.ptr
      %has2 = llvm.icmp "ne" %bd2, %null : !llvm.ptr
      %s15 = arith.constant 15 : i64
      %a15 = func.call @step_true(%a14, %s15, %has2) : (i64, i64, i1) -> i64
      %a20 = scf.if %has2 -> (i64) {
        %vd2 = layout.load %bd2, @blk_dev::@vdev : !llvm.ptr -> !llvm.ptr
        %pci2 = llvm.call @virtio_pci(%vd2) : (!llvm.ptr) -> !llvm.ptr
        %newrec = llvm.icmp "ne" %pci2, %pci : !llvm.ptr
        %b2 = layout.load %pci2, @pci::@bdf : !llvm.ptr -> i32
        %bdf2 = arith.extui %b2 : i32 to i64
        %samebdf = arith.cmpi eq, %bdf2, %bdf : i64
        %both = arith.andi %newrec, %samebdf : i1
        %s16 = arith.constant 16 : i64
        %y16 = func.call @step_true(%a15, %s16, %both) : (i64, i64, i1) -> i64
        %n1 = llvm.call @pci_dev_count() : () -> i64
        %s17 = arith.constant 17 : i64
        %y17 = func.call @step_eq(%y16, %s17, %n1, %n0) : (i64, i64, i64, i64) -> i64
        %s18 = arith.constant 18 : i64
        %y19 = func.call @check_read(%y17, %s18, %bd2, %c8, %c7, %c3) : (i64, i64, !llvm.ptr, i64, i64, i64) -> i64
        %s20 = arith.constant 20 : i64
        %y21 = func.call @check_read(%y19, %s20, %bd2, %c16, %c13, %c5) : (i64, i64, !llvm.ptr, i64, i64, i64) -> i64
        // The re-added rng is bound again and gives entropy.
        %rn2 = func.call @await_rng(%false) : (i1) -> i64
        %rok2 = arith.cmpi sgt, %rn2, %c0 : i64
        %s23 = arith.constant 23 : i64
        %y23r = func.call @step_true(%y21, %s23, %rok2) : (i64, i64, i1) -> i64
        // And the other four, bound again by their drivers.
        %s50 = arith.constant 50 : i64
        %msg2 = llvm.mlir.addressof @m_con2 : !llvm.ptr
        %y23v = func.call @use_all(%y23r, %s50, %msg2, %c20) : (i64, i64, !llvm.ptr, i64) -> i64
        // The re-added NIC's lease came from a new DHCP exchange (step 24).
        %acks1 = llvm.call @dhcp_stat(%c2) : (i64) -> i64
        %more = arith.cmpi ugt, %acks1, %acks0 : i64
        %s24 = arith.constant 24 : i64
        %y23u = func.call @step_true(%y23v, %s24, %more) : (i64, i64, i1) -> i64
        // And the re-added 9P export and RTC (steps 74, 75).
        %s74 = arith.constant 74 : i64
        %y23c = func.call @check_more(%y23u, %s74, %false) : (i64, i64, i1) -> i64
        // The new link: a link-local address again (step 86), the static
        // configuration still there (87), and both groups reported on it
        // (88, 89).
        %ll2 = func.call @await_ll(%true) : (i1) -> i1
        %s86 = arith.constant 86 : i64
        %y86 = func.call @step_true(%y23c, %s86, %ll2) : (i64, i64, i1) -> i64
        %st2 = func.call @static_routes() : () -> i1
        %s87 = arith.constant 87 : i64
        %y87 = func.call @step_true(%y86, %s87, %st2) : (i64, i64, i1) -> i64
        %s88 = arith.constant 88 : i64
        %y23 = func.call @await_rereport(%y87, %s88, %toin0, %igmp0) : (i64, i64, i64, i64) -> i64
        scf.yield %y23 : i64
      } else {
        scf.yield %a15 : i64
      }
      // The static configuration and the groups go again.
      llvm.call @udp_close(%msock) : (!llvm.ptr) -> ()
      %st6 = llvm.mlir.addressof @k_static6 : !llvm.ptr
      %rt6 = llvm.mlir.addressof @k_rt6 : !llvm.ptr
      %ud = llvm.call @net_addr_del(%st6) : (!llvm.ptr) -> i64
      %ur = llvm.call @route_del(%rt6, %c32) : (!llvm.ptr, i64) -> i64
      %md = llvm.mlir.addressof @m_done : !llvm.ptr
      llvm.call @puts(%md) : (!llvm.ptr) -> ()
      scf.yield %a20 : i64
    } else {
      scf.yield %a2 : i64
    }
    return %r : i64
  }
}
