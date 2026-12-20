// System bring-up shared by the production image (kmain) and the test image
// (kmain_test in guest/test/runner.mlir), in two parts.
//
// system_init, on the boot CPU before any task exists, with interrupts
// disabled until its end: console and per-CPU state; firmware tables, the
// memory map and the boot command line (core/cmdline.mlir); the page
// allocator; descriptor tables and interrupts; time and the LAPIC; the I/O
// APICs and the serial receive interrupt; the PCI functions; then every
// application processor at once (core/cpu.mlir, parallel bring-up), the
// topology and the boot CPU's tick; interrupts on; RCU.
//
// system_start, in the image's main task with every CPU online: the UART
// output task; devices, probed in parallel lanes (io/device.mlir); the
// entropy pool; then four concurrent lanes (children of one work.group):
// the store, the resource controller, the NMI watchdog (core/nmiwd.mlir;
// a failure is reported) and the network stack (DHCP, IPv6
// autoconfiguration, SNTP; the bound NIC's receive tasks, or a hot-added
// one's later; a failure is reported); after them the IPv6 stable-address
// secret, which is a stored object (ip6_secret_load: the ND task waits for
// it before forming an address).  Probing after the APs are up lets the
// probes block and run on every CPU instead of polling one after another
// on the boot CPU with interrupts off.  Measured (production image, case
// shell, 12 boots, 4 vCPUs pinned to host E-cores 16-19 under SCHED_RR;
// the console line "boot: services up in"): the lanes take store 4.4-22.7
// ms, net 0.2-8.3 ms, nmiwd 0.1-0.2 ms and resctl at most 0.03 ms, so
// the group ends with its longest lane where the lanes one after another
// would take their sum: 0.35-8.5 ms less, median 0.8 ms (the printed
// wall time also covers ip6_secret_load after the group).
// The production kmain_task then starts the HTTP (port 80) and HTTPS (port
// 443) servers (net/httpd.mlir), HTTP/3, the desktop settings (desktop/
// settings.mlir: the stored scheme and reduced motion applied before the
// first frame), the compositor (layers over the ground), the wallpaper
// (desktop/wallpaper.mlir; no display: nothing), the desktop statistics
// sampler (desktop/sysstat.mlir, parked until subscribed), the
// notification service (desktop/notify.mlir), the desktop
// (desktop/desktop.mlir: the hub, then its components: the launcher and
// image viewer, the lock screen, the system monitor, the shell window and
// the chrome (bar, dock, notification cards, OSD), then desktop_ready; the
// boot argument desktop=off leaves it out), the boot chime through the SDF
// audio graph (media_boot, media/mediasched.mlir) and the metrics sampler
// one after another, and becomes the shell.  They stay serial on measurement: as children of one
// work.group (5 interleaved boots of each form, as above) the
// compositor's start was 95-99.9% of the starts' wall time (2.5-224 ms,
// host-dependent) and the other four together 0.01-0.4 ms, so the group
// can save at most those 0.4 ms; the starts took median 3.1 ms serial
// against 14.5 ms grouped, and the shell started at median 32 ms serial
// against 81 ms grouped, within the boot's host noise.
module {
  llvm.mlir.global internal constant @msg_boot("RING0: long mode ok\0A\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal constant @msg_cpus("cpus: \00") : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @msg_rx("serial: no receive interrupt, error -\00")
  llvm.mlir.global internal constant @msg_tx("serial: no output task, error -\00")
  llvm.mlir.global internal constant @msg_net("net: start incomplete, error -\00")
  llvm.mlir.global internal constant @msg_httpd("httpd: not started, error -\00")
  llvm.mlir.global internal constant @msg_h3("h3: not started, error -\00")
  llvm.mlir.global internal constant @msg_metrics("metrics: not started, error -\00")
  llvm.mlir.global internal constant @msg_sysstat("sysstat: not started, error -\00")
  llvm.mlir.global internal constant @msg_monitor("monitor: not started, error -\00")
  llvm.mlir.global internal constant @msg_notify("notify: not started, error -\00")
  llvm.mlir.global internal constant @msg_chrome("chrome: not started, error -\00")
  llvm.mlir.global internal constant @msg_settings("settings: defaults in effect, error -\00")
  llvm.mlir.global internal constant @msg_lock("lock: not started, error -\00")
  llvm.mlir.global internal constant @msg_wallpaper("wallpaper: not started, error -\00")
  llvm.mlir.global internal constant @msg_launcher("launcher: not started, error -\00")
  llvm.mlir.global internal constant @msg_viewer("viewer: not started, error -\00")
  llvm.mlir.global internal constant @msg_nmiwd("nmiwd: not started, error -\00")
  llvm.mlir.global internal constant @msg_shellwin("shellwin: not started, error -\00")

  llvm.func @serial_init()
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @xstate_init()
  llvm.func @percpu_bsp_init()
  llvm.func @resctl_start()
  llvm.func @gdt_cpu_init()
  llvm.func @idt_init()
  llvm.func @cpu_bsp_numa()
  llvm.func @phys_init()
  llvm.func @phys_init_deferred()
  llvm.func @boot_info_parse(i64)
  llvm.func @boot_cmdline_init(i64)
  llvm.func @paging_init()
  llvm.func @acpi_init() -> i64
  llvm.func @clock_init()
  llvm.func @lapic_init(i32)
  llvm.func @lapic_timer_init()
  llvm.func @pci_init() -> i64
  llvm.func @ioapic_init() -> i64
  llvm.func @serial_rx_start() -> i64
  llvm.func @serial_tx_start() -> i64
  llvm.func @cpufeat_init()
  llvm.func @device_init() -> i64
  llvm.func @rng_init() -> i64
  llvm.func @cpu_init() -> i64
  llvm.func @store_boot() -> i64
  llvm.func @timer_cpu_start()
  llvm.func @topology_init()
  llvm.func @slab_init()
  llvm.func @pat_cpu_init()
  llvm.func @rcu_init()
  llvm.func @net_init() -> i64
  llvm.func @metrics_start() -> i64
  llvm.func @sysstat_start() -> i64
  llvm.func @notify_start() -> i64
  llvm.func @chrome_start() -> i64
  llvm.func @nmiwd_start() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @ip6_secret_load()
  llvm.func @sched_idle()
  llvm.func @sched_cpu_up_self()
  llvm.func @shell_run(!llvm.ptr) -> i64
  llvm.func @compositor_boot()
  llvm.func @desktop_boot() -> i64
  llvm.func @desktop_ready()
  llvm.func @launcher_start() -> i64
  llvm.func @viewer_start() -> i64
  llvm.func @lock_start() -> i64
  llvm.func @monitor_start() -> i64
  llvm.func @shellwin_start() -> i64
  llvm.func @settings_start() -> i64
  llvm.func @wallpaper_start() -> i64
  llvm.func @media_boot()
  llvm.func @httpd_start(i64, i64) -> i64
  func.func private @h3_start(i64, !llvm.ptr) -> i64

  func.func @system_init(%start_info: i64) {
    llvm.call @percpu_bsp_init() : () -> ()
    // The boot CPU is online from here (sched/hotplug.mlir): boot code
    // spawns tasks pinned to it (net_init's receive task of pair 0) before
    // it enters its idle loop.
    llvm.call @sched_cpu_up_self() : () -> ()
    llvm.call @serial_init() : () -> ()
    %mb = llvm.mlir.addressof @msg_boot : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @xstate_init() : () -> ()
    llvm.call @cpufeat_init() : () -> ()
    llvm.call @boot_info_parse(%start_info) : (i64) -> ()
    llvm.call @boot_cmdline_init(%start_info) : (i64) -> ()
    llvm.call @pat_cpu_init() : () -> ()
    llvm.call @paging_init() : () -> ()
    %acpi = llvm.call @acpi_init() : () -> i64
    llvm.call @cpu_bsp_numa() : () -> ()
    llvm.call @phys_init() : () -> ()
    llvm.call @slab_init() : () -> ()
    llvm.call @gdt_cpu_init() : () -> ()
    llvm.call @idt_init() : () -> ()
    llvm.call @clock_init() : () -> ()
    %spurious = arith.constant 255 : i32
    llvm.call @lapic_init(%spurious) : (i32) -> ()
    llvm.call @lapic_timer_init() : () -> ()
    %ioapics = llvm.call @ioapic_init() : () -> i64
    %rx = llvm.call @serial_rx_start() : () -> i64
    %c0 = arith.constant 0 : i64
    %rxbad = arith.cmpi slt, %rx, %c0 : i64
    scf.if %rxbad {
      %m = llvm.mlir.addressof @msg_rx : !llvm.ptr
      func.call @report(%m, %rx) : (!llvm.ptr, i64) -> ()
    }
    %pci = llvm.call @pci_init() : () -> i64
    %n = llvm.call @cpu_init() : () -> i64
    %mc = llvm.mlir.addressof @msg_cpus : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @topology_init() : () -> ()
    llvm.call @timer_cpu_start() : () -> ()
    native.sti
    llvm.call @rcu_init() : () -> ()
    return
  }

  // Wall time (ns) of each bring-up lane of system_start: store, resctl,
  // nmiwd, net.
  llvm.mlir.global internal @lane_ns(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @msg_lanes("boot: services up in \00")
  llvm.mlir.global internal constant @msg_lane_store(" us (lanes: store \00")
  llvm.mlir.global internal constant @msg_lane_resctl(" us, resctl \00")
  llvm.mlir.global internal constant @msg_lane_nmiwd(" us, nmiwd \00")
  llvm.mlir.global internal constant @msg_lane_net(" us, net \00")
  llvm.mlir.global internal constant @msg_lane_end(" us)\0A\00")

  // Records lane k's wall time since t0.
  func.func private @lane_done(%k: i64, %t0: i64) {
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %g = llvm.mlir.addressof @lane_ns : !llvm.ptr
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
    llvm.store %dt, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Prints msg, then -err and a newline (a failed start).
  func.func private @report(%m: !llvm.ptr, %err: i64) {
    %c0 = arith.constant 0 : i64
    %nl = arith.constant 10 : i8
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %e = arith.subi %c0, %err : i64
    llvm.call @putu64(%e) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  func.func private @lane_store(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %store = llvm.call @store_boot() : () -> i64
    func.call @lane_done(%c0, %t0) : (i64, i64) -> ()
    return %c0 : i64
  }

  // The joint CPU/memory/I/O controller (core/resctl.mlir).
  func.func private @lane_resctl(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @resctl_start() : () -> ()
    func.call @lane_done(%c1, %t0) : (i64, i64) -> ()
    return %c0 : i64
  }

  func.func private @lane_nmiwd(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %wd = llvm.call @nmiwd_start() : () -> i64
    %wdbad = arith.cmpi slt, %wd, %c0 : i64
    scf.if %wdbad {
      %m = llvm.mlir.addressof @msg_nmiwd : !llvm.ptr
      func.call @report(%m, %wd) : (!llvm.ptr, i64) -> ()
    }
    func.call @lane_done(%c2, %t0) : (i64, i64) -> ()
    return %c0 : i64
  }

  func.func private @lane_net(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %net = llvm.call @net_init() : () -> i64
    %netbad = arith.cmpi slt, %net, %c0 : i64
    scf.if %netbad {
      %m = llvm.mlir.addressof @msg_net : !llvm.ptr
      func.call @report(%m, %net) : (!llvm.ptr, i64) -> ()
    }
    func.call @lane_done(%c3, %t0) : (i64, i64) -> ()
    return %c0 : i64
  }

  // The rest of the bring-up, in a task (it blocks: device probes run in
  // parallel lanes, store mount, network configuration).  After the
  // entropy pool (the store's keys and the network's ISNs, DHCP xids and
  // QUIC secrets draw from it), the store, the resource controller, the
  // NMI watchdog and the network start as children of one work.group:
  // mounting (and recovering) the store and configuring the network
  // (DHCP, SLAAC, SNTP) mostly wait on devices and the network, and
  // nothing in one needs the other except the IPv6 stable-address secret,
  // loaded after the group (ip6_secret_load).  The line
  //   boot: services up in <wall> us (lanes: store <a> us, resctl <b> us,
  //   nmiwd <c> us, net <d> us)
  // gives the group's wall time against the lanes' (one after another
  // they took the sum).
  func.func @system_start() {
    %c0 = arith.constant 0 : i64
    // Boot RAM beyond phys_init's first chunks (mm/phys.mlir), in parallel.
    llvm.call @phys_init_deferred() : () -> ()
    // Console output through per-CPU rings and the UART task from here on.
    %tx = llvm.call @serial_tx_start() : () -> i64
    %txbad = arith.cmpi slt, %tx, %c0 : i64
    scf.if %txbad {
      %m = llvm.mlir.addressof @msg_tx : !llvm.ptr
      func.call @report(%m, %tx) : (!llvm.ptr, i64) -> ()
    }
    %devs = llvm.call @device_init() : () -> i64
    %rng = llvm.call @rng_init() : () -> i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %g = work.group_new
    work.group_spawn %g, @lane_store(%z) io
    work.group_spawn %g, @lane_net(%z) io
    work.group_spawn %g, @lane_resctl(%z) io
    work.group_spawn %g, @lane_nmiwd(%z) io
    work.group_wait %g
    // The one dependency between the lanes: the IPv6 stable-address secret
    // is a stored object, so it is loaded (or created and stored) once the
    // store lane is done; the ND task waits for it before it forms an
    // address, while IPv4, DHCP and the receive tasks went ahead at once.
    llvm.call @ip6_secret_load() : () -> ()
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %k1000 = arith.constant 1000 : i64
    %wall = arith.subi %t1, %t0 : i64
    %wus = arith.divui %wall, %k1000 : i64
    %ml = llvm.mlir.addressof @msg_lanes : !llvm.ptr
    llvm.call @puts(%ml) : (!llvm.ptr) -> ()
    llvm.call @putu64(%wus) : (i64) -> ()
    %gl = llvm.mlir.addressof @lane_ns : !llvm.ptr
    %m0 = llvm.mlir.addressof @msg_lane_store : !llvm.ptr
    %m1 = llvm.mlir.addressof @msg_lane_resctl : !llvm.ptr
    %m2 = llvm.mlir.addressof @msg_lane_nmiwd : !llvm.ptr
    %m3 = llvm.mlir.addressof @msg_lane_net : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    func.call @print_lane(%m0, %gl, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @print_lane(%m1, %gl, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @print_lane(%m2, %gl, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @print_lane(%m3, %gl, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %me = llvm.mlir.addressof @msg_lane_end : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    return
  }

  func.func private @print_lane(%m: !llvm.ptr, %g: !llvm.ptr, %k: i64) {
    %k1000 = arith.constant 1000 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i64>
    %ns = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %us = arith.divui %ns, %k1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    return
  }

  func.func @kmain(%start_info: i64) {
    func.call @system_init(%start_info) : (i64) -> ()
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @kmain_task(%z) interactive
    llvm.call @sched_idle() : () -> ()
    return
  }

  // The production image's main task: the rest of the bring-up, the
  // servers, the compositor, the desktop, the boot chime, the metrics
  // sampler and the notification service, then the shell.
  func.func private @kmain_task(%arg: !llvm.ptr) -> i64 {
    func.call @system_start() : () -> ()
    %http = arith.constant 80 : i64
    %https = arith.constant 443 : i64
    %hr = llvm.call @httpd_start(%http, %https) : (i64, i64) -> i64
    %c0 = arith.constant 0 : i64
    %hbad = arith.cmpi slt, %hr, %c0 : i64
    scf.if %hbad {
      %m = llvm.mlir.addressof @msg_httpd : !llvm.ptr
      func.call @report(%m, %hr) : (!llvm.ptr, i64) -> ()
    }
    // HTTP/3 (net/quic/h3.mlir) on UDP 443 next to HTTPS on TCP 443.
    // Null: the persistent TLS identity (net/tls/identity.mlir).
    %idcfg = llvm.mlir.zero : !llvm.ptr
    %h3r = func.call @h3_start(%https, %idcfg) : (i64, !llvm.ptr) -> i64
    %h3bad = arith.cmpi slt, %h3r, %c0 : i64
    scf.if %h3bad {
      %m = llvm.mlir.addressof @msg_h3 : !llvm.ptr
      func.call @report(%m, %h3r) : (!llvm.ptr, i64) -> ()
    }
    %setr = llvm.call @settings_start() : () -> i64
    %setbad = arith.cmpi slt, %setr, %c0 : i64
    scf.if %setbad {
      %m = llvm.mlir.addressof @msg_settings : !llvm.ptr
      func.call @report(%m, %setr) : (!llvm.ptr, i64) -> ()
    }
    llvm.call @compositor_boot() : () -> ()
    // Without a display (-ENODEV) there is no wallpaper to show.
    %wr = llvm.call @wallpaper_start() : () -> i64
    %enodev = arith.constant -19 : i64
    %wneg = arith.cmpi slt, %wr, %c0 : i64
    %wdisp = arith.cmpi ne, %wr, %enodev : i64
    %wbad = arith.andi %wneg, %wdisp : i1
    scf.if %wbad {
      %m = llvm.mlir.addressof @msg_wallpaper : !llvm.ptr
      func.call @report(%m, %wr) : (!llvm.ptr, i64) -> ()
    }
    // Desktop statistics (desktop/sysstat.mlir): parked until subscribed.
    %sr = llvm.call @sysstat_start() : () -> i64
    %sbad = arith.cmpi slt, %sr, %c0 : i64
    scf.if %sbad {
      %m = llvm.mlir.addressof @msg_sysstat : !llvm.ptr
      func.call @report(%m, %sr) : (!llvm.ptr, i64) -> ()
    }
    // Notifications from system events (desktop/notify.mlir).
    %nr = llvm.call @notify_start() : () -> i64
    %nbad = arith.cmpi slt, %nr, %c0 : i64
    scf.if %nbad {
      %m = llvm.mlir.addressof @msg_notify : !llvm.ptr
      func.call @report(%m, %nr) : (!llvm.ptr, i64) -> ()
    }
    // The desktop (desktop/desktop.mlir): the hub, then its components,
    // then the "desktop" report; not with desktop=off or no compositor.
    // The statistics sampler and the notification store above come first:
    // the bar subscribes and the cards listen when they start.
    %dr = llvm.call @desktop_boot() : () -> i64
    %dup = arith.cmpi eq, %dr, %c0 : i64
    scf.if %dup {
      // The launcher (Super + Space) and the image viewer app.
      %launcher_r = llvm.call @launcher_start() : () -> i64
      %launcher_bad = arith.cmpi ne, %launcher_r, %c0 : i64
      scf.if %launcher_bad {
        %launcher_m = llvm.mlir.addressof @msg_launcher : !llvm.ptr
        func.call @report(%launcher_m, %launcher_r) : (!llvm.ptr, i64) -> ()
      }
      %viewer_r = llvm.call @viewer_start() : () -> i64
      %viewer_bad = arith.cmpi ne, %viewer_r, %c0 : i64
      scf.if %viewer_bad {
        %viewer_m = llvm.mlir.addressof @msg_viewer : !llvm.ptr
        func.call @report(%viewer_m, %viewer_r) : (!llvm.ptr, i64) -> ()
      }
      // The lock screen: the boot greeter, Super+L (desktop/lock.mlir).
      %lockr = llvm.call @lock_start() : () -> i64
      %lockbad = arith.cmpi slt, %lockr, %c0 : i64
      scf.if %lockbad {
        %lockm = llvm.mlir.addressof @msg_lock : !llvm.ptr
        func.call @report(%lockm, %lockr) : (!llvm.ptr, i64) -> ()
      }
      // The system monitor (desktop/monitor.mlir): app, Super + M.
      %monitor_r = llvm.call @monitor_start() : () -> i64
      %monitor_bad = arith.cmpi slt, %monitor_r, %c0 : i64
      scf.if %monitor_bad {
        %monitor_m = llvm.mlir.addressof @msg_monitor : !llvm.ptr
        func.call @report(%monitor_m, %monitor_r) : (!llvm.ptr, i64) -> ()
      }
      // The shell window app (desktop/shellwin.mlir: Super + Return).
      %shw_r = llvm.call @shellwin_start() : () -> i64
      %shw_bad = arith.cmpi slt, %shw_r, %c0 : i64
      scf.if %shw_bad {
        %shw_m = llvm.mlir.addressof @msg_shellwin : !llvm.ptr
        func.call @report(%shw_m, %shw_r) : (!llvm.ptr, i64) -> ()
      }
      // The bar, the dock, the notification cards and the OSD
      // (desktop/chrome.mlir).
      %chrome_r = llvm.call @chrome_start() : () -> i64
      %chrome_bad = arith.cmpi slt, %chrome_r, %c0 : i64
      scf.if %chrome_bad {
        %chrome_m = llvm.mlir.addressof @msg_chrome : !llvm.ptr
        func.call @report(%chrome_m, %chrome_r) : (!llvm.ptr, i64) -> ()
      }
      llvm.call @desktop_ready() : () -> ()
    }
    llvm.call @media_boot() : () -> ()
    // Per-second metrics history (core/metrics.mlir, shell stats --history).
    %mr = llvm.call @metrics_start() : () -> i64
    %mbad = arith.cmpi slt, %mr, %c0 : i64
    scf.if %mbad {
      %m = llvm.mlir.addressof @msg_metrics : !llvm.ptr
      func.call @report(%m, %mr) : (!llvm.ptr, i64) -> ()
    }
    %z = llvm.mlir.zero : !llvm.ptr
    %r = llvm.call @shell_run(%z) : (!llvm.ptr) -> i64
    return %r : i64
  }
}
