// System shell commands (guest/apps/commands.txt): help, info, time, stats,
// ps, rng, echo, sleep, poweroff, reboot.  Each is `fn(stage context) -> status`
// over the shell's output API (apps/shell.mlir).
//
// info prints the boot command line (core/cmdline.mlir boot_cmdline) and
// adds the TSC rate in GHz, the compositor's present counters, renderer
// and cursor
// (floats in shortest round-trip form, lib/format/float).  stats --history
// [n] prints core/metrics.mlir's per-second series (see @stats_history);
// plain stats also prints the memory-pressure monitor's reclaim rounds
// (pressure_events) and the default store's commit-queue flat-combining
// counters (store_stat 18/19, core/delegate.mlir fc_stat).
// sleep takes decimal seconds (lib/parse/decbin f64_parse).  poweroff and
// reboot quiesce alike: they send the HTTP/3 GOAWAYs (net_shutdown) and
// unmount the default object store (sync and checkpoint).  Then, when the
// SCMI platform lists the system power protocol, poweroff and a plain
// reboot ask it first (virtio/scmi_ext.mlir scmi_system_power: a forceful
// shutdown / cold reset, "poweroff: via scmi" / "reboot: via scmi"),
// falling through to ACPI when the machine is still up: poweroff enters
// S5 (acpi/acpi.mlir q35_shutdown) and reboot resets the machine
// (q35_reboot: the FADT reset register, CF9, the 8042 pulse, a triple
// fault; `reboot acpi|cf9|kbd|triple` forces one, SCMI skipped), printing
// the FADT reset register it found.  A graceful request from the SCMI
// platform runs these same commands (scmi_ext.mlir's power task).
//
// time prints civil time as YYYY-MM-DD HH:MM:SS.mmm UTC (lib/time: tz_utc,
// tz_local, time_fmt "%F %T", H. Hinnant's civil_from_days), O(1).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global external constant @sh_cmd_count() : i64
  llvm.mlir.global external constant @sh_cmd_table() : !llvm.array<0 x struct<(ptr, i64, ptr, ptr)>>
  llvm.mlir.global external constant @sh_cmd_order() : !llvm.array<0 x i8>

  llvm.mlir.global internal constant @s_civil_fmt("%F %T\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @hexdig("0123456789abcdef")
  llvm.mlir.global internal constant @s_cpus("cpus: \00")
  llvm.mlir.global internal constant @s_mem("memory: \00")
  llvm.mlir.global internal constant @s_memof(" MiB free of \00")
  llvm.mlir.global internal constant @s_mib(" MiB\0A\00")
  llvm.mlir.global internal constant @s_uptime("uptime: \00")
  llvm.mlir.global internal constant @s_sec(" s\0A\00")
  llvm.mlir.global internal constant @s_tsc("tsc: \00")
  llvm.mlir.global internal constant @s_switches("context switches: \00")
  llvm.mlir.global internal constant @s_timer("timer interrupts: \00")
  llvm.mlir.global internal constant @s_utc("utc: \00")
  llvm.mlir.global internal constant @s_unavail("unavailable (\00")
  llvm.mlir.global internal constant @s_sntp(" (sntp)\0A\00")
  llvm.mlir.global internal constant @s_rtc(" (rtc)\0A\00")
  llvm.mlir.global internal constant @s_close(")\0A\00")
  llvm.mlir.global internal constant @s_sched("sched: switches=\00")
  llvm.mlir.global internal constant @s_tasks(" tasks=\00")
  llvm.mlir.global internal constant @s_irqs(" interrupts=\00")
  llvm.mlir.global internal constant @s_net("net: rx=\00")
  llvm.mlir.global internal constant @s_tx(" tx=\00")
  llvm.mlir.global internal constant @s_rxdrop(" rx_dropped=\00")
  llvm.mlir.global internal constant @s_txerr(" tx_errors=\00")
  llvm.mlir.global internal constant @s_txdrop(" tx_dropped=\00")
  llvm.mlir.global internal constant @s_rxbytes(" rx_bytes=\00")
  llvm.mlir.global internal constant @s_txbytes(" tx_bytes=\00")
  llvm.mlir.global internal constant @s_link(" link=\00")
  llvm.mlir.global internal constant @s_ip4("ip4: rx=\00")
  llvm.mlir.global internal constant @s_bad(" bad=\00")
  llvm.mlir.global internal constant @s_sent(" sent=\00")
  llvm.mlir.global internal constant @s_noroute(" no_route=\00")
  llvm.mlir.global internal constant @s_icmp4("icmp4: rx=\00")
  llvm.mlir.global internal constant @s_echo(" echo_replies=\00")
  llvm.mlir.global internal constant @s_udp("udp: rx=\00")
  llvm.mlir.global internal constant @s_nosock(" no_socket=\00")
  llvm.mlir.global internal constant @s_input("input: dropped=\00")
  llvm.mlir.global internal constant @s_pressure("pressure: reclaims=\00")
  llvm.mlir.global internal constant @s_fc("store: fc_passes=\00")
  llvm.mlir.global internal constant @s_fcserved(" fc_served=\00")
  llvm.mlir.global internal constant @s_cmdline("cmdline: \00")
  llvm.mlir.global internal constant @s_pshead("   ID CLASS       STATE      CPU  RUNTIME ms\0A\00")
  llvm.mlir.global internal constant @s_ntasks(" tasks\0A\00")
  llvm.mlir.global internal constant @c_interactive("interactive\00")
  llvm.mlir.global internal constant @c_io("io\00")
  llvm.mlir.global internal constant @c_batch("batch\00")
  llvm.mlir.global internal constant @c_deadline("deadline\00")
  llvm.mlir.global internal constant @st_runnable("runnable\00")
  llvm.mlir.global internal constant @st_running("running\00")
  llvm.mlir.global internal constant @st_blocked("blocked\00")
  llvm.mlir.global internal constant @st_dead("dead\00")
  llvm.mlir.global internal constant @s_poweroff("poweroff\00")
  llvm.mlir.global external constant @sh_usage_stats() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_history("--history\00")
  llvm.mlir.global internal constant @s_hist("stats --history\00")
  llvm.mlir.global internal constant @s_hhead("history: \00")
  llvm.mlir.global internal constant @s_hsamples(" samples, 1 s apart\0A    t   sw/s    irq/s    rxB/s    txB/s  busy% free% dfree(0.01%)\0A\00")
  llvm.mlir.global internal constant @s_avg("avg: rxB/s \00")
  llvm.mlir.global internal constant @s_avgtx(" txB/s \00")
  llvm.mlir.global internal constant @s_avgbusy(" busy% \00")
  llvm.mlir.global internal constant @s_avgfree(" free% \00")
  llvm.mlir.global internal constant @s_irqs_tot("interrupts: \00")
  llvm.mlir.global internal constant @s_over(" over \00")
  llvm.mlir.global internal constant @s_busy(" s, busy seconds (>= 1000/s) \00")
  llvm.mlir.global internal constant @s_late("sampler lateness: p50 < \00")
  llvm.mlir.global internal constant @s_p99(" us, p99 < \00")
  llvm.mlir.global internal constant @s_late1ms(" us, over 1 ms \00")
  llvm.mlir.global internal constant @s_since("since boot: \00")
  llvm.mlir.global internal constant @s_rates(" rates, per second p50 / p99 / max\0A\00")
  llvm.mlir.global internal constant @s_rsw("  switches \00")
  llvm.mlir.global internal constant @s_rirq("  interrupts \00")
  llvm.mlir.global internal constant @s_rrx("  rx bytes \00")
  llvm.mlir.global internal constant @s_rtx("  tx bytes \00")
  llvm.mlir.global internal constant @s_slash(" / \00")
  llvm.mlir.global internal constant @s_ghz(" Hz (\00")
  llvm.mlir.global internal constant @s_ghz2(" GHz)\0A\00")
  llvm.mlir.global internal constant @s_disp("display: presents \00")
  llvm.mlir.global internal constant @s_dint(" interval ms min \00")
  llvm.mlir.global internal constant @s_dmax(" max \00")
  llvm.mlir.global internal constant @s_dfail(" failures \00")
  llvm.mlir.global internal constant @s_dfull(" fullscreen \00")
  llvm.mlir.global internal constant @s_nodisp("display: none\0A\00")
  llvm.mlir.global internal constant @s_rgpu(" renderer gpu frames \00")
  llvm.mlir.global internal constant @s_rdraws(" draws \00")
  llvm.mlir.global internal constant @s_rcount(" build count_us \00")
  llvm.mlir.global internal constant @s_rfill(" fill_us \00")
  llvm.mlir.global internal constant @s_rcpu(" renderer cpu\00")
  llvm.mlir.global internal constant @s_cursor(" cursor \00")
  llvm.mlir.global internal constant @s_comma(",\00")
  llvm.mlir.global external constant @sh_usage_rng() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_sleep() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_pstore("poweroff: store\00")
  llvm.mlir.global internal constant @s_rstore("reboot: store\00")
  llvm.mlir.global internal constant @s_reboot("reboot\00")
  llvm.mlir.global internal constant @s_rebooting("rebooting\0A\00")
  llvm.mlir.global internal constant @s_rreg("reboot: reset register space \00")
  llvm.mlir.global internal constant @s_raddr(" address 0x\00")
  llvm.mlir.global internal constant @s_rval(" value 0x\00")
  // reboot's methods, NUL-separated, in q35_reboot's numbering from 1.
  llvm.mlir.global internal constant @w_reboot("acpi\00cf9\00kbd\00triple\00\00")
  llvm.mlir.global external constant @sh_usage_reboot() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_bye("powering off\0A\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_flush(!llvm.ptr) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_putpad(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @sh_puts_pad(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putfrac(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_errname(i64) -> !llvm.ptr
  llvm.func @phys_free_pages() -> i64
  llvm.func @phys_total_pages() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @civil_ns() -> i64
  llvm.func @sntp_stat(i64) -> i64
  llvm.func @sched_switch_count() -> i64
  llvm.func @sched_tasks(!llvm.ptr, i64) -> i64
  llvm.func @sched_task_count() -> i64
  llvm.func @irq_count_get(i64) -> i64
  llvm.func @isr_entry_count_get() -> i64
  llvm.func @net_stat(i64) -> i64
  llvm.func @net_link_up() -> i64
  llvm.func @ip4_stat(i64) -> i64
  llvm.func @icmp4_stat(i64) -> i64
  llvm.func @udp_stat(i64) -> i64
  llvm.func @input_dropped() -> i64
  llvm.func @pressure_events() -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @boot_cmdline(!llvm.ptr) -> !llvm.ptr
  llvm.func @rng_bytes(!llvm.ptr, i64)
  func.func private @rng_stats(!llvm.ptr)
  llvm.mlir.global internal constant @w_stats("stats\00")
  llvm.mlir.global internal constant @s_rngname("rng\00")
  llvm.mlir.global internal constant @s_psname("ps\00")
  llvm.mlir.global internal constant @m_rng_reseeds("rng: reseeds \00")
  llvm.mlir.global internal constant @m_rng_gen(", vm generation changes \00")
  llvm.mlir.global internal constant @m_rng_resume(", resumes \00")
  llvm.func @q35_shutdown() -> i64
  llvm.func @r0_prof_dump()
  llvm.func @q35_reboot(i64) -> i64
  llvm.func @acpi_reset_reg(!llvm.ptr) -> i1
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @metrics_history(!llvm.ptr, i64) -> i64
  llvm.func @metrics_late_quantile(i64) -> i64
  llvm.func @metrics_late_over(i64) -> i64
  llvm.func @metrics_rate_summary(i64, !llvm.ptr) -> i64
  llvm.func @f64_to_shortest(!llvm.ptr, f64) -> i64
  llvm.func @kahan_sum_f64(!llvm.ptr, i64) -> f64
  llvm.func @integral_image(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @integral_rect_sum(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @run_total(!llvm.ptr, i64) -> i64
  llvm.func @run_sum(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @run_range_count(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_puti(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @compositor_stats(!llvm.ptr) -> i64
  llvm.func @compositor_renderer(!llvm.ptr) -> i64
  llvm.func @compositor_cursor(!llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @tz_utc(!llvm.ptr)
  llvm.func @tz_local(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @time_fmt(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @f64_parse(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @sh_sleep(!llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @net_shutdown()
  llvm.func @scmi_system_power(i64) -> i64

  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @num(%ctx: !llvm.ptr, %v: i64) {
    %r = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  // label value (no newline)
  func.func private @field(%ctx: !llvm.ptr, %label: !llvm.ptr, %v: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- help ------------------------------------------------------------===//

  func.func @sh_cmd_help(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %cg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    // commands.txt order; the table itself is in perfect hash order.
    %ord = llvm.mlir.addressof @sh_cmd_order : !llvm.ptr
    scf.for %j = %c0 to %n step %c1 : i64 {
      %op = llvm.getelementptr %ord[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o8 = llvm.load %op : !llvm.ptr -> i8
      %i = arith.extui %o8 : i8 to i64
      %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %hp = llvm.getelementptr %tbl[%i, 3] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
      %help = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %a = llvm.call @sh_puts_pad(%ctx, %name, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @str(%ctx, %help) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  //===-- info ------------------------------------------------------------===//

  func.func @sh_cmd_info(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %c1000 = arith.constant 1000 : i64
    %c1000000 = arith.constant 1000000 : i64
    %timer = arith.constant 240 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    %l0 = llvm.mlir.addressof @s_cpus : !llvm.ptr
    func.call @field(%ctx, %l0, %cpus) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %free = llvm.call @phys_free_pages() : () -> i64
    %total = llvm.call @phys_total_pages() : () -> i64
    %fm = arith.divui %free, %c256 : i64
    %tm = arith.divui %total, %c256 : i64
    %l1 = llvm.mlir.addressof @s_mem : !llvm.ptr
    func.call @field(%ctx, %l1, %fm) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %l2 = llvm.mlir.addressof @s_memof : !llvm.ptr
    func.call @field(%ctx, %l2, %tm) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %l3 = llvm.mlir.addressof @s_mib : !llvm.ptr
    func.call @str(%ctx, %l3) : (!llvm.ptr, !llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %ms = arith.divui %now, %c1000000 : i64
    %l4 = llvm.mlir.addressof @s_uptime : !llvm.ptr
    func.call @str(%ctx, %l4) : (!llvm.ptr, !llvm.ptr) -> ()
    %a = llvm.call @sh_putfrac(%ctx, %ms, %c1000, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %l5 = llvm.mlir.addressof @s_sec : !llvm.ptr
    func.call @str(%ctx, %l5) : (!llvm.ptr, !llvm.ptr) -> ()
    %hz = llvm.call @clock_tsc_hz() : () -> i64
    %l6 = llvm.mlir.addressof @s_tsc : !llvm.ptr
    func.call @field(%ctx, %l6, %hz) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %l7 = llvm.mlir.addressof @s_ghz : !llvm.ptr
    func.call @str(%ctx, %l7) : (!llvm.ptr, !llvm.ptr) -> ()
    %hzf = arith.uitofp %hz : i64 to f64
    %e9 = arith.constant 1.0e9 : f64
    %ghz = arith.divf %hzf, %e9 : f64
    func.call @putf(%ctx, %ghz) : (!llvm.ptr, f64) -> ()
    %l7b = llvm.mlir.addressof @s_ghz2 : !llvm.ptr
    func.call @str(%ctx, %l7b) : (!llvm.ptr, !llvm.ptr) -> ()
    %sw = llvm.call @sched_switch_count() : () -> i64
    %l8 = llvm.mlir.addressof @s_switches : !llvm.ptr
    func.call @field(%ctx, %l8, %sw) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %ti = llvm.call @irq_count_get(%timer) : (i64) -> i64
    %l9 = llvm.mlir.addressof @s_timer : !llvm.ptr
    func.call @field(%ctx, %l9, %ti) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    func.call @display_info(%ctx) : (!llvm.ptr) -> ()
    %c1c = arith.constant 1 : i64
    %clen = llvm.alloca %c1c x i64 : (i64) -> !llvm.ptr
    %cl = llvm.call @boot_cmdline(%clen) : (!llvm.ptr) -> !llvm.ptr
    %cn = llvm.load %clen : !llvm.ptr -> i64
    %lc = llvm.mlir.addressof @s_cmdline : !llvm.ptr
    func.call @str(%ctx, %lc) : (!llvm.ptr, !llvm.ptr) -> ()
    %cw = llvm.call @sh_write(%ctx, %cl, %cn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- time ------------------------------------------------------------===//

  func.func @sh_cmd_time(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c1000 = arith.constant 1000 : i64
    %c1000000 = arith.constant 1000000 : i64
    %c1e9 = arith.constant 1000000000 : i64
    %dot = arith.constant 46 : i8
    %zero = arith.constant 48 : i8
    %now = llvm.call @monotonic_ns() : () -> i64
    %us = arith.divui %now, %c1000 : i64
    %l0 = llvm.mlir.addressof @s_uptime : !llvm.ptr
    func.call @str(%ctx, %l0) : (!llvm.ptr, !llvm.ptr) -> ()
    %a = llvm.call @sh_putfrac(%ctx, %us, %c1000000, %c6) : (!llvm.ptr, i64, i64, i64) -> i64
    %l1 = llvm.mlir.addressof @s_sec : !llvm.ptr
    func.call @str(%ctx, %l1) : (!llvm.ptr, !llvm.ptr) -> ()
    %l2 = llvm.mlir.addressof @s_utc : !llvm.ptr
    func.call @str(%ctx, %l2) : (!llvm.ptr, !llvm.ptr) -> ()
    %civ = llvm.call @civil_ns() : () -> i64
    %bad = arith.cmpi slt, %civ, %c0 : i64
    scf.if %bad {
      %u = llvm.mlir.addressof @s_unavail : !llvm.ptr
      func.call @str(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> ()
      %name = llvm.call @sh_errname(%civ) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %known = llvm.icmp "ne" %name, %null : !llvm.ptr
      scf.if %known {
        func.call @str(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %m = arith.subi %c0, %civ : i64
        func.call @num(%ctx, %m) : (!llvm.ptr, i64) -> ()
      }
      %cl = llvm.mlir.addressof @s_close : !llvm.ptr
      func.call @str(%ctx, %cl) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      // "%F %T" in UTC (lib/time; civil_ns >= 0 is far inside tz_local's
      // range and the text fits the buffer, so neither fails).
      %secs = arith.divui %civ, %c1e9 : i64
      %nsr = arith.remui %civ, %c1e9 : i64
      %msr = arith.divui %nsr, %c1000000 : i64
      %c32 = arith.constant 32 : i64
      %tzsz = layout.size @tz
      %tmsz = layout.size @tm_local
      %tz = llvm.alloca %tzsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      llvm.call @tz_utc(%tz) : (!llvm.ptr) -> ()
      %e = llvm.call @tz_local(%tz, %secs, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %f = llvm.mlir.addressof @s_civil_fmt : !llvm.ptr
      %n = llvm.call @time_fmt(%buf, %c32, %f, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b5 = llvm.call @sh_putc(%ctx, %dot) : (!llvm.ptr, i8) -> i64
      %b6 = llvm.call @sh_putpad(%ctx, %msr, %c3, %zero) : (!llvm.ptr, i64, i64, i8) -> i64
      %synced = llvm.call @sntp_stat(%c2) : (i64) -> i64
      %viasntp = arith.cmpi sgt, %synced, %c0 : i64
      %s1 = llvm.mlir.addressof @s_sntp : !llvm.ptr
      %s2 = llvm.mlir.addressof @s_rtc : !llvm.ptr
      %src = arith.select %viasntp, %s1, %s2 : !llvm.ptr
      func.call @str(%ctx, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  //===-- stats ------------------------------------------------------------===//

  func.func @sh_cmd_stats(%ctx: !llvm.ptr) -> i64 {
    %c1h = arith.constant 1 : i64
    %c3h = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %plain = arith.cmpi eq, %argc, %c1h : i64
    %hs = llvm.mlir.addressof @s_history : !llvm.ptr
    %ishist = llvm.call @sh_arg_is(%ctx, %c1h, %hs) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %fits = arith.cmpi ule, %argc, %c3h : i64
    %hist = arith.andi %ishist, %fits : i1
    %r = scf.if %plain -> (i64) {
      %v = func.call @stats_now(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %r2 = scf.if %hist -> (i64) {
        %v = func.call @stats_history(%ctx) : (!llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        %u = llvm.mlir.addressof @sh_usage_stats : !llvm.ptr
        %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func private @stats_now(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    // Scheduler: switches, live tasks, interrupts taken.
    %nt = llvm.call @sched_task_count() : () -> i64
    %sw = llvm.call @sched_switch_count() : () -> i64
    %irqs = llvm.call @isr_entry_count_get() : () -> i64
    %m0 = llvm.mlir.addressof @s_sched : !llvm.ptr
    func.call @field(%ctx, %m0, %sw) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %m1 = llvm.mlir.addressof @s_tasks : !llvm.ptr
    func.call @field(%ctx, %m1, %nt) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %m2 = llvm.mlir.addressof @s_irqs : !llvm.ptr
    func.call @field(%ctx, %m2, %irqs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Network.
    %n0 = llvm.call @net_stat(%c0) : (i64) -> i64
    %n1 = llvm.call @net_stat(%c1) : (i64) -> i64
    %n2 = llvm.call @net_stat(%c2) : (i64) -> i64
    %n3 = llvm.call @net_stat(%c3) : (i64) -> i64
    %n4 = llvm.call @net_stat(%c4) : (i64) -> i64
    %k0 = llvm.mlir.addressof @s_net : !llvm.ptr
    func.call @field(%ctx, %k0, %n0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k1 = llvm.mlir.addressof @s_tx : !llvm.ptr
    func.call @field(%ctx, %k1, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k2 = llvm.mlir.addressof @s_rxdrop : !llvm.ptr
    func.call @field(%ctx, %k2, %n2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k3 = llvm.mlir.addressof @s_txerr : !llvm.ptr
    func.call @field(%ctx, %k3, %n3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k4 = llvm.mlir.addressof @s_txdrop : !llvm.ptr
    func.call @field(%ctx, %k4, %n4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %nb0 = llvm.call @net_stat(%c12) : (i64) -> i64
    %nb1 = llvm.call @net_stat(%c13) : (i64) -> i64
    %lnk = llvm.call @net_link_up() : () -> i64
    %k5 = llvm.mlir.addressof @s_rxbytes : !llvm.ptr
    func.call @field(%ctx, %k5, %nb0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k6 = llvm.mlir.addressof @s_txbytes : !llvm.ptr
    func.call @field(%ctx, %k6, %nb1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k7 = llvm.mlir.addressof @s_link : !llvm.ptr
    func.call @field(%ctx, %k7, %lnk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %i0 = llvm.call @ip4_stat(%c0) : (i64) -> i64
    %i1 = llvm.call @ip4_stat(%c1) : (i64) -> i64
    %i5 = llvm.call @ip4_stat(%c5) : (i64) -> i64
    %i7 = llvm.call @ip4_stat(%c7) : (i64) -> i64
    %j0 = llvm.mlir.addressof @s_ip4 : !llvm.ptr
    func.call @field(%ctx, %j0, %i0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %j1 = llvm.mlir.addressof @s_bad : !llvm.ptr
    func.call @field(%ctx, %j1, %i1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %j2 = llvm.mlir.addressof @s_sent : !llvm.ptr
    func.call @field(%ctx, %j2, %i5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %j3 = llvm.mlir.addressof @s_noroute : !llvm.ptr
    func.call @field(%ctx, %j3, %i7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %ic0 = llvm.call @icmp4_stat(%c0) : (i64) -> i64
    %ic2 = llvm.call @icmp4_stat(%c2) : (i64) -> i64
    %h0 = llvm.mlir.addressof @s_icmp4 : !llvm.ptr
    func.call @field(%ctx, %h0, %ic0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %h1 = llvm.mlir.addressof @s_echo : !llvm.ptr
    func.call @field(%ctx, %h1, %ic2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %u0 = llvm.call @udp_stat(%c0) : (i64) -> i64
    %u1 = llvm.call @udp_stat(%c1) : (i64) -> i64
    %u2 = llvm.call @udp_stat(%c2) : (i64) -> i64
    %u4 = llvm.call @udp_stat(%c4) : (i64) -> i64
    %g0 = llvm.mlir.addressof @s_udp : !llvm.ptr
    func.call @field(%ctx, %g0, %u0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @field(%ctx, %j1, %u1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %g2 = llvm.mlir.addressof @s_nosock : !llvm.ptr
    func.call @field(%ctx, %g2, %u2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @field(%ctx, %j2, %u4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %dr = llvm.call @input_dropped() : () -> i64
    %f0 = llvm.mlir.addressof @s_input : !llvm.ptr
    func.call @field(%ctx, %f0, %dr) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %pe = llvm.call @pressure_events() : () -> i64
    %pl = llvm.mlir.addressof @s_pressure : !llvm.ptr
    func.call @field(%ctx, %pl, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "ne" %st, %nost : !llvm.ptr
    scf.if %have {
      %c18 = arith.constant 18 : i64
      %c19 = arith.constant 19 : i64
      %fp = llvm.call @store_stat(%st, %c18) : (!llvm.ptr, i64) -> i64
      %fs = llvm.call @store_stat(%st, %c19) : (!llvm.ptr, i64) -> i64
      %fl = llvm.mlir.addressof @s_fc : !llvm.ptr
      func.call @field(%ctx, %fl, %fp) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %fl2 = llvm.mlir.addressof @s_fcserved : !llvm.ptr
      func.call @field(%ctx, %fl2, %fs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  //===-- ps ------------------------------------------------------------------===//

  func.func private @class_name(%c: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %a = llvm.mlir.addressof @c_interactive : !llvm.ptr
    %b = llvm.mlir.addressof @c_io : !llvm.ptr
    %d = llvm.mlir.addressof @c_batch : !llvm.ptr
    %e = llvm.mlir.addressof @c_deadline : !llvm.ptr
    %is0 = arith.cmpi eq, %c, %c0 : i64
    %is1 = arith.cmpi eq, %c, %c1 : i64
    %is2 = arith.cmpi eq, %c, %c2 : i64
    %r2 = arith.select %is2, %d, %e : !llvm.ptr
    %r1 = arith.select %is1, %b, %r2 : !llvm.ptr
    %r0 = arith.select %is0, %a, %r1 : !llvm.ptr
    return %r0 : !llvm.ptr
  }

  func.func private @state_name(%s: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %a = llvm.mlir.addressof @st_runnable : !llvm.ptr
    %b = llvm.mlir.addressof @st_running : !llvm.ptr
    %d = llvm.mlir.addressof @st_blocked : !llvm.ptr
    %e = llvm.mlir.addressof @st_dead : !llvm.ptr
    %is0 = arith.cmpi eq, %s, %c0 : i64
    %is1 = arith.cmpi eq, %s, %c1 : i64
    %is2 = arith.cmpi eq, %s, %c2 : i64
    %r2 = arith.select %is2, %d, %e : !llvm.ptr
    %r1 = arith.select %is1, %b, %r2 : !llvm.ptr
    %r0 = arith.select %is0, %a, %r1 : !llvm.ptr
    return %r0 : !llvm.ptr
  }

  func.func @sh_cmd_ps(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c48 = arith.constant 48 : i64
    %c1000 = arith.constant 1000 : i64
    %max = arith.constant 1024 : i64
    %sp = arith.constant 32 : i8
    %zero = arith.constant 48 : i8
    %dot = arith.constant 46 : i8
    %bytes = arith.muli %max, %c48 : i64
    %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %nullb = llvm.mlir.zero : !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %nullb : !llvm.ptr
    cf.cond_br %oom, ^oom, ^list
  ^oom:
    %psn = llvm.mlir.addressof @s_psname : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %fo = llvm.call @sh_fail(%ctx, %psn, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %fo : i64
  ^list:
    %n = llvm.call @sched_tasks(%buf, %max) : (!llvm.ptr, i64) -> i64
    %h = llvm.mlir.addressof @s_pshead : !llvm.ptr
    func.call @str(%ctx, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %c6 : i64
      %rec = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %rec : !llvm.ptr -> i64
      %p1 = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %cls = llvm.load %p1 : !llvm.ptr -> i64
      %p2 = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %st = llvm.load %p2 : !llvm.ptr -> i64
      %p3 = llvm.getelementptr %rec[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %cpu = llvm.load %p3 : !llvm.ptr -> i64
      %p4 = llvm.getelementptr %rec[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %rt = llvm.load %p4 : !llvm.ptr -> i64
      %a = llvm.call @sh_putpad(%ctx, %id, %c5, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %b = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      %cn = func.call @class_name(%cls) : (i64) -> !llvm.ptr
      %d = llvm.call @sh_puts_pad(%ctx, %cn, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      %sn = func.call @state_name(%st) : (i64) -> !llvm.ptr
      %f = llvm.call @sh_puts_pad(%ctx, %sn, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %g = llvm.call @sh_putpad(%ctx, %cpu, %c5, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %us = arith.divui %rt, %c1000 : i64
      %ms = arith.divui %us, %c1000 : i64
      %frac = arith.remui %us, %c1000 : i64
      %k = llvm.call @sh_putpad(%ctx, %ms, %c9, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %l = llvm.call @sh_putc(%ctx, %dot) : (!llvm.ptr, i8) -> i64
      %m = llvm.call @sh_putpad(%ctx, %frac, %c3, %zero) : (!llvm.ptr, i64, i64, i8) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    func.call @num(%ctx, %n) : (!llvm.ptr, i64) -> ()
    %t = llvm.mlir.addressof @s_ntasks : !llvm.ptr
    func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- rng --------------------------------------------------------------------===//

  // rng stats: the generator's reseed and VM-event counts (crypto/rng.mlir).
  func.func private @rng_stats_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %st = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    func.call @rng_stats(%st) : (!llvm.ptr) -> ()
    %s1 = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %s2 = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %re = llvm.load %st : !llvm.ptr -> i64
    %vg = llvm.load %s1 : !llvm.ptr -> i64
    %rs = llvm.load %s2 : !llvm.ptr -> i64
    %m1 = llvm.mlir.addressof @m_rng_reseeds : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_rng_gen : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_rng_resume : !llvm.ptr
    %a = llvm.call @sh_puts(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> i64
    %b = llvm.call @sh_putu(%ctx, %re) : (!llvm.ptr, i64) -> i64
    %c = llvm.call @sh_puts(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> i64
    %d = llvm.call @sh_putu(%ctx, %vg) : (!llvm.ptr, i64) -> i64
    %e = llvm.call @sh_puts(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> i64
    %f = llvm.call @sh_putu(%ctx, %rs) : (!llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @sh_cmd_rng(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c4096 = arith.constant 4096 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c16, %v : i64, !llvm.ptr
    %given = arith.cmpi uge, %argc, %c2 : i64
    %ws = llvm.mlir.addressof @w_stats : !llvm.ptr
    %isst = scf.if %given -> (i1) {
      %x = llvm.call @sh_arg_is(%ctx, %c1, %ws) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %x : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    cf.cond_br %isst, ^stats, ^bytes
  ^stats:
    %sr = func.call @rng_stats_cmd(%ctx) : (!llvm.ptr) -> i64
    return %sr : i64
  ^bytes:
    %perr = scf.if %given -> (i64) {
      %a = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
      %e = llvm.call @sh_parse_u64(%a, %al, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %n = llvm.load %v : !llvm.ptr -> i64
    %zero = arith.cmpi eq, %n, %c0 : i64
    %big = arith.cmpi ugt, %n, %c4096 : i64
    %range = arith.ori %zero, %big : i1
    %badp = arith.cmpi ne, %perr, %c0 : i64
    %extra = arith.cmpi ugt, %argc, %c2 : i64
    %bad0 = arith.ori %range, %badp : i1
    %bad = arith.ori %bad0, %extra : i1
    cf.cond_br %bad, ^usage, ^alloc
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_rng : !llvm.ptr
    %f = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %f : i64
  ^alloc:
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %oom, ^oom, ^fill
  ^oom:
    %rn = llvm.mlir.addressof @s_rngname : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %fo = llvm.call @sh_fail(%ctx, %rn, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %fo : i64
  ^fill:
    llvm.call @rng_bytes(%buf, %n) : (!llvm.ptr, i64) -> ()
    // 32 bytes per line: 64 hex digits and a newline, one write.
    %hex = llvm.mlir.addressof @hexdig : !llvm.ptr
    %c32 = arith.constant 32 : i64
    %c65 = arith.constant 65 : i64
    %nl = arith.constant 10 : i8
    %line = llvm.alloca %c65 x i8 : (i64) -> !llvm.ptr
    scf.for %at = %c0 to %n step %c32 : i64 {
      %left = arith.subi %n, %at : i64
      %k = arith.minui %left, %c32 : i64
      scf.for %j = %c0 to %k step %c1 : i64 {
        %i = arith.addi %at, %j : i64
        %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %bw = arith.extui %b : i8 to i64
        %hi = arith.shrui %bw, %c4 : i64
        %lo = arith.andi %bw, %c15 : i64
        %hp = llvm.getelementptr %hex[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lp = llvm.getelementptr %hex[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %hc = llvm.load %hp : !llvm.ptr -> i8
        %lc = llvm.load %lp : !llvm.ptr -> i8
        %o = arith.muli %j, %c2 : i64
        %dh = llvm.getelementptr %line[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %hc, %dh : i8, !llvm.ptr
        %dl = llvm.getelementptr %dh[1] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %lc, %dl : i8, !llvm.ptr
      }
      %k2 = arith.muli %k, %c2 : i64
      %ep = llvm.getelementptr %line[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nl, %ep : i8, !llvm.ptr
      %len = arith.addi %k2, %c1 : i64
      %w = llvm.call @sh_write(%ctx, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- echo, poweroff ------------------------------------------------------------===//

  func.func @sh_cmd_echo(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sp = arith.constant 32 : i8
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    scf.for %i = %c1 to %argc step %c1 : i64 {
      %later = arith.cmpi ugt, %i, %c1 : i64
      scf.if %later {
        %x = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      }
      %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %w = llvm.call @sh_write(%ctx, %a, %al) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Orderly quiesce before poweroff and reboot; a store failure is
  // reported as `what` but does not stop the caller.
  func.func private @quiesce(%ctx: !llvm.ptr, %what: !llvm.ptr) {
    %f = llvm.call @sh_flush(%ctx) : (!llvm.ptr) -> i64
    // HTTP/3 GOAWAY to every peer and the client pool closed (net/stack).
    llvm.call @net_shutdown() : () -> ()
    // Clean shutdown of the object store: every shard synced and
    // checkpointed.
    %store = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "ne" %store, %nost : !llvm.ptr
    scf.if %have {
      %t = arith.constant true
      %u = llvm.call @store_unmount(%store, %t) : (!llvm.ptr, i1) -> i64
      %c0u = arith.constant 0 : i64
      %bad = arith.cmpi slt, %u, %c0u : i64
      scf.if %bad {
        %x = llvm.call @sh_fail(%ctx, %what, %u) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
    }
    return
  }

  // SCMI system shutdown when the platform lists the protocol, then ACPI
  // S5; QEMU exits when the guest writes SLP_EN.  Returns only when the
  // firmware tables gave no PM1a control port.
  func.func @sh_cmd_poweroff(%ctx: !llvm.ptr) -> i64 {
    %enodev = arith.constant -19 : i64
    %bye = llvm.mlir.addressof @s_bye : !llvm.ptr
    func.call @str(%ctx, %bye) : (!llvm.ptr, !llvm.ptr) -> ()
    %sn = llvm.mlir.addressof @s_pstore : !llvm.ptr
    func.call @quiesce(%ctx, %sn) : (!llvm.ptr, !llvm.ptr) -> ()
    // PGO-instrumented images print their profile counters (build.sh pgo).
    llvm.call @r0_prof_dump() : () -> ()
    %c0 = arith.constant 0 : i64
    %s = llvm.call @scmi_system_power(%c0) : (i64) -> i64
    %r = llvm.call @q35_shutdown() : () -> i64
    %name = llvm.mlir.addressof @s_poweroff : !llvm.ptr
    %st = llvm.call @sh_fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st : i64
  }

  //===-- reboot --------------------------------------------------------------===//

  // reboot [acpi|cf9|kbd|triple]: the method's number (1..4) from the
  // NUL-separated @w_reboot, 0 without an argument, -1 for another word.
  func.func private @reboot_method(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %none = arith.cmpi eq, %argc, %c1 : i64
    %one = arith.cmpi eq, %argc, %c2 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %r2 = scf.if %one -> (i64) {
        %w = llvm.mlir.addressof @w_reboot : !llvm.ptr
        // (offset of the next word, its number, the match so far)
        %s:3 = scf.while (%off = %c0, %k = %c1, %m = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
          %p = llvm.getelementptr %w[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %z = arith.constant 0 : i8
          %more = arith.cmpi ne, %b, %z : i8
          scf.condition(%more) %off, %k, %m : i64, i64, i64
        } do {
        ^bb0(%off: i64, %k: i64, %m: i64):
          %p = llvm.getelementptr %w[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %is = llvm.call @sh_arg_is(%ctx, %c1, %p) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          %m2 = arith.select %is, %k, %m : i64
          %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
          %o1 = arith.addi %off, %l : i64
          %o2 = arith.addi %o1, %c1 : i64
          %k2 = arith.addi %k, %c1 : i64
          scf.yield %o2, %k2, %m2 : i64, i64, i64
        }
        scf.yield %s#2 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Prints the FADT reset register (when there is one), quiesces like
  // poweroff and resets; returns only when a forced method failed.
  func.func @sh_cmd_reboot(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m = func.call @reboot_method(%ctx) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %m, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %u = llvm.mlir.addressof @sh_usage_reboot : !llvm.ptr
      %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %reg = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %has = llvm.call @acpi_reset_reg(%reg) : (!llvm.ptr) -> i1
      scf.if %has {
        %space = llvm.load %reg : !llvm.ptr -> i64
        %ap = llvm.getelementptr %reg[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %addr = llvm.load %ap : !llvm.ptr -> i64
        %vp = llvm.getelementptr %reg[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %val = llvm.load %vp : !llvm.ptr -> i64
        %l1 = llvm.mlir.addressof @s_rreg : !llvm.ptr
        func.call @field(%ctx, %l1, %space) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %l2 = llvm.mlir.addressof @s_raddr : !llvm.ptr
        func.call @str(%ctx, %l2) : (!llvm.ptr, !llvm.ptr) -> ()
        %x1 = llvm.call @sh_puthex(%ctx, %addr) : (!llvm.ptr, i64) -> i64
        %l3 = llvm.mlir.addressof @s_rval : !llvm.ptr
        func.call @str(%ctx, %l3) : (!llvm.ptr, !llvm.ptr) -> ()
        %x2 = llvm.call @sh_puthex(%ctx, %val) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      %bye = llvm.mlir.addressof @s_rebooting : !llvm.ptr
      func.call @str(%ctx, %bye) : (!llvm.ptr, !llvm.ptr) -> ()
      %sn = llvm.mlir.addressof @s_rstore : !llvm.ptr
      func.call @quiesce(%ctx, %sn) : (!llvm.ptr, !llvm.ptr) -> ()
      %auto = arith.cmpi eq, %m, %c0 : i64
      scf.if %auto {
        %s = llvm.call @scmi_system_power(%c1) : (i64) -> i64
      }
      %e = llvm.call @q35_reboot(%m) : (i64) -> i64
      %name = llvm.mlir.addressof @s_reboot : !llvm.ptr
      %st = llvm.call @sh_fail(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %st : i64
    }
    return %r : i64
  }

  //===-- sleep ---------------------------------------------------------------===//

  // sleep <seconds>: a decimal number of seconds, optionally with a
  // fraction and an exponent (lib/parse/decbin f64_parse, correctly
  // rounded), waited as round(seconds * 10^9) ns; a malformed, negative
  // or too large (>= 2^63 ns) argument prints the usage.
  func.func @sh_cmd_sleep(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %e9 = arith.constant 1.0e9 : f64
    %zero = arith.constant 0.0 : f64
    %half = arith.constant 0.5 : f64
    %lim = arith.constant 9.2233720368547758e18 : f64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    %vp = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
    %nsp = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
    %parsed = scf.if %two -> (i1) {
      %a = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
      %e = llvm.call @f64_parse(%a, %al, %c0, %vp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %inr = scf.if %ok -> (i1) {
        %v = llvm.load %vp : !llvm.ptr -> f64
        %nsf = arith.mulf %v, %e9 : f64
        %nsr = arith.addf %nsf, %half : f64
        llvm.store %nsr, %nsp : f64, !llvm.ptr
        %ge = arith.cmpf oge, %nsf, %zero : f64
        %lt = arith.cmpf olt, %nsr, %lim : f64
        %in = arith.andi %ge, %lt : i1
        scf.yield %in : i1
      } else {
        scf.yield %ok : i1
      }
      scf.yield %inr : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %parsed -> (i64) {
      %nsr = llvm.load %nsp : !llvm.ptr -> f64
      %ns = arith.fptoui %nsr : f64 to i64
      // Interruptible: a stopped job holds the sleep, a cancel ends it.
      %x = llvm.call @sh_sleep(%ctx, %ns) : (!llvm.ptr, i64) -> i64
      %cancelled = arith.cmpi ne, %x, %c0 : i64
      %c130 = arith.constant 130 : i64
      %st = arith.select %cancelled, %c130, %c0 : i64
      scf.yield %st : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_sleep : !llvm.ptr
      %s2 = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %s2 : i64
    }
    return %r : i64
  }

  //===-- floats, display, history ---------------------------------------------===//

  // v as the shortest round-trip decimal (lib/format/float, Ryu).
  func.func private @putf(%ctx: !llvm.ptr, %v: f64) {
    %c26 = arith.constant 26 : i64
    %buf = llvm.alloca %c26 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @f64_to_shortest(%buf, %v) : (!llvm.ptr, f64) -> i64
    %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // "display: presents N interval ms min A max B failures F fullscreen S
  // renderer gpu frames G draws D | renderer cpu [cursor X,Y]" from the
  // compositor's counters (S: frames a fullscreen producer presented
  // without composition), or "display: none".
  func.func private @display_info(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %e6 = arith.constant 1.0e6 : f64
    %st = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @compositor_stats(%st) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %p0 = llvm.getelementptr %st[0] : (!llvm.ptr) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %st[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %presents = llvm.load %p0 : !llvm.ptr -> i64
      %mn = llvm.load %p1 : !llvm.ptr -> i64
      %mx = llvm.load %p2 : !llvm.ptr -> i64
      %fails = llvm.load %p3 : !llvm.ptr -> i64
      %l0 = llvm.mlir.addressof @s_disp : !llvm.ptr
      func.call @field(%ctx, %l0, %presents) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l1 = llvm.mlir.addressof @s_dint : !llvm.ptr
      func.call @str(%ctx, %l1) : (!llvm.ptr, !llvm.ptr) -> ()
      %mnf = arith.uitofp %mn : i64 to f64
      %mnm = arith.divf %mnf, %e6 : f64
      func.call @putf(%ctx, %mnm) : (!llvm.ptr, f64) -> ()
      %l2 = llvm.mlir.addressof @s_dmax : !llvm.ptr
      func.call @str(%ctx, %l2) : (!llvm.ptr, !llvm.ptr) -> ()
      %mxf = arith.uitofp %mx : i64 to f64
      %mxm = arith.divf %mxf, %e6 : f64
      func.call @putf(%ctx, %mxm) : (!llvm.ptr, f64) -> ()
      %l3 = llvm.mlir.addressof @s_dfail : !llvm.ptr
      func.call @field(%ctx, %l3, %fails) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %p5 = llvm.getelementptr %st[5] : (!llvm.ptr) -> !llvm.ptr, i64
      %bypassed = llvm.load %p5 : !llvm.ptr -> i64
      %l4 = llvm.mlir.addressof @s_dfull : !llvm.ptr
      func.call @field(%ctx, %l4, %bypassed) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      // The renderer (GPU: frames submitted, draw calls) and the hardware
      // cursor's position once shown.
      %rs = llvm.call @compositor_renderer(%st) : (!llvm.ptr) -> i64
      %isg = arith.cmpi eq, %rs, %c1 : i64
      scf.if %isg {
        %fr = llvm.load %p0 : !llvm.ptr -> i64
        %dc = llvm.load %p1 : !llvm.ptr -> i64
        %lg = llvm.mlir.addressof @s_rgpu : !llvm.ptr
        func.call @field(%ctx, %lg, %fr) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %ld = llvm.mlir.addressof @s_rdraws : !llvm.ptr
        func.call @field(%ctx, %ld, %dc) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        // The last frame build: count pass and fill pass, microseconds.
        %k1000 = arith.constant 1000 : i64
        %p5b = llvm.getelementptr %st[5] : (!llvm.ptr) -> !llvm.ptr, i64
        %p6b = llvm.getelementptr %st[6] : (!llvm.ptr) -> !llvm.ptr, i64
        %cns = llvm.load %p5b : !llvm.ptr -> i64
        %fns = llvm.load %p6b : !llvm.ptr -> i64
        %cus = arith.divui %cns, %k1000 : i64
        %fus = arith.divui %fns, %k1000 : i64
        %lbc = llvm.mlir.addressof @s_rcount : !llvm.ptr
        func.call @field(%ctx, %lbc, %cus) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %lbf = llvm.mlir.addressof @s_rfill : !llvm.ptr
        func.call @field(%ctx, %lbf, %fus) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        %lc = llvm.mlir.addressof @s_rcpu : !llvm.ptr
        func.call @str(%ctx, %lc) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %cs = llvm.call @compositor_cursor(%st) : (!llvm.ptr) -> i64
      %shown = arith.cmpi eq, %cs, %c1 : i64
      scf.if %shown {
        %cx = llvm.load %p0 : !llvm.ptr -> i64
        %cy = llvm.load %p1 : !llvm.ptr -> i64
        %lk = llvm.mlir.addressof @s_cursor : !llvm.ptr
        func.call @field(%ctx, %lk, %cx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %lm = llvm.mlir.addressof @s_comma : !llvm.ptr
        func.call @field(%ctx, %lm, %cy) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    } else {
      %l = llvm.mlir.addressof @s_nodisp : !llvm.ptr
      func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @at(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // stats --history [n]: the newest n (default 10) per-second samples of
  // core/metrics.mlir as rates (switches, interrupts, NIC bytes received
  // and sent) with the CPU busy percentage and free memory, then averages
  // (rates summed with Kahan-Neumaier compensation, lib/algo/reduce; free
  // memory as the area under its curve over whole percents,
  // lib/math/integral), interrupt totals aggregated on the run-length form of the per-second increases (lib/compress/runagg) and
  // the sampler's lateness quantiles, then the rates' p50 / p99 / maximum
  // since boot (@since_boot).  O(n) plus metrics_history.
  func.func private @stats_history(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c100 = arith.constant 100 : i64
    %c500 = arith.constant 500 : i64
    %c990 = arith.constant 990 : i64
    %c1000 = arith.constant 1000 : i64
    %maxrows = arith.constant 1088 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %c1e9 = arith.constant 1000000000 : i64
    %e9f = arith.constant 1.0e9 : f64
    %f100 = arith.constant 100.0 : f64
    %sp = arith.constant 32 : i8
    %name = llvm.mlir.addressof @s_hist : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c10, %np : i64, !llvm.ptr
    %given = arith.cmpi eq, %argc, %c3 : i64
    %perr = scf.if %given -> (i64) {
      %a = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %e = llvm.call @sh_parse_u64(%a, %al, %np) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %badn = arith.cmpi ne, %perr, %c0 : i64
    %r = scf.if %badn -> (i64) {
      %u = llvm.mlir.addressof @sh_usage_stats : !llvm.ptr
      %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %n0 = llvm.load %np : !llvm.ptr -> i64
      %n1 = arith.maxui %n0, %c2 : i64
      %n = arith.minui %n1, %maxrows : i64
      // out (METRICS_COLS = 7 n) | rx rates (n) | tx rates (n) | run vals
      // (n) | run counts (n) | integral (n) | free % bytes (n)
      %c12w = arith.constant 12 : i64
      %words = arith.muli %n, %c12w : i64
      %wb = arith.muli %words, %c8 : i64
      %bytes = arith.addi %wb, %n : i64
      %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %r2 = scf.if %oom -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %name, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %rows = llvm.call @metrics_history(%buf, %n) : (!llvm.ptr, i64) -> i64
        %failed = arith.cmpi slt, %rows, %c0 : i64
        %r3 = scf.if %failed -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %name, %rows) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %ct = llvm.getelementptr %buf[0] : (!llvm.ptr) -> !llvm.ptr, i64
          %csw = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %cirq = llvm.getelementptr %csw[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %crx = llvm.getelementptr %cirq[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %ctx2 = llvm.getelementptr %crx[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %cmem = llvm.getelementptr %ctx2[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %ccpu = llvm.getelementptr %cmem[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %rxr = llvm.getelementptr %ccpu[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %txr = llvm.getelementptr %rxr[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %rvals = llvm.getelementptr %txr[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %rcnts = llvm.getelementptr %rvals[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %ii = llvm.getelementptr %rcnts[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pct = llvm.getelementptr %ii[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %h0 = llvm.mlir.addressof @s_hhead : !llvm.ptr
          func.call @field(%ctx, %h0, %rows) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %h1 = llvm.mlir.addressof @s_hsamples : !llvm.ptr
          func.call @str(%ctx, %h1) : (!llvm.ptr, !llvm.ptr) -> ()
          %t0 = func.call @at(%ct, %c0) : (!llvm.ptr, i64) -> i64
          %m0 = func.call @at(%cmem, %c0) : (!llvm.ptr, i64) -> i64
          %c50 = arith.constant 50 : i64
          %m0r = arith.addi %m0, %c50 : i64
          %p0 = arith.divui %m0r, %c100 : i64
          %p0b = arith.trunci %p0 : i64 to i8
          llvm.store %p0b, %pct : i8, !llvm.ptr
          %acc:2 = scf.for %i = %c1 to %rows step %c1 iter_args(%nr = %c0, %bsum = %c0) -> (i64, i64) : i64 {
            %im1 = arith.subi %i, %c1 : i64
            %t = func.call @at(%ct, %i) : (!llvm.ptr, i64) -> i64
            %tp = func.call @at(%ct, %im1) : (!llvm.ptr, i64) -> i64
            %dt0 = arith.subi %t, %tp : i64
            %dt = arith.maxsi %dt0, %c1 : i64
            %el = arith.subi %t, %t0 : i64
            %half = arith.constant 500000000 : i64
            %elr = arith.addi %el, %half : i64
            %secs = arith.divui %elr, %c1e9 : i64
            %a = llvm.call @sh_putpad(%ctx, %secs, %c5, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
            %rates:4 = func.call @rates(%csw, %cirq, %crx, %ctx2, %i, %dt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
            %b0s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %b0 = llvm.call @sh_putpad(%ctx, %rates#0, %c6, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
            %b1s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %b1 = llvm.call @sh_putpad(%ctx, %rates#1, %c7, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
            %b2s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %b2 = llvm.call @sh_putpad(%ctx, %rates#2, %c8, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
            %b3s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %b3 = llvm.call @sh_putpad(%ctx, %rates#3, %c8, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
            // CPU busy permille as a percentage with one decimal.
            %bz = func.call @at(%ccpu, %i) : (!llvm.ptr, i64) -> i64
            %bzi = arith.divui %bz, %c10 : i64
            %bzf = arith.remui %bz, %c10 : i64
            %b3c = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %b3d = llvm.call @sh_putpad(%ctx, %bzi, %c4, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
            %dot = arith.constant 46 : i8
            %b3e = llvm.call @sh_putc(%ctx, %dot) : (!llvm.ptr, i8) -> i64
            %b3f = llvm.call @sh_putpad(%ctx, %bzf, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
            %bsum1 = arith.addi %bsum, %bz : i64
            %b4 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %m = func.call @at(%cmem, %i) : (!llvm.ptr, i64) -> i64
            %mp = func.call @at(%cmem, %im1) : (!llvm.ptr, i64) -> i64
            %mf = arith.sitofp %m : i64 to f64
            %mpct = arith.divf %mf, %f100 : f64
            func.call @putf(%ctx, %mpct) : (!llvm.ptr, f64) -> ()
            %b5 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %dm = arith.subi %m, %mp : i64
            %b6 = llvm.call @sh_puti(%ctx, %dm) : (!llvm.ptr, i64) -> i64
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
            // Summary inputs.
            %rxf = arith.uitofp %rates#2 : i64 to f64
            %txf = arith.uitofp %rates#3 : i64 to f64
            %rxp = llvm.getelementptr %rxr[%im1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
            llvm.store %rxf, %rxp : f64, !llvm.ptr
            %txp = llvm.getelementptr %txr[%im1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
            llvm.store %txf, %txp : f64, !llvm.ptr
            %mr = arith.addi %m, %c50 : i64
            %pw = arith.divui %mr, %c100 : i64
            %pb = arith.trunci %pw : i64 to i8
            %pp = llvm.getelementptr %pct[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %pb, %pp : i8, !llvm.ptr
            %iq = func.call @at(%cirq, %i) : (!llvm.ptr, i64) -> i64
            %iqp = func.call @at(%cirq, %im1) : (!llvm.ptr, i64) -> i64
            %inc = arith.subi %iq, %iqp : i64
            %first = arith.cmpi eq, %nr, %c0 : i64
            %nrm1 = arith.subi %nr, %c1 : i64
            %lastk = arith.select %first, %c0, %nrm1 : i64
            %lv = func.call @at(%rvals, %lastk) : (!llvm.ptr, i64) -> i64
            %same0 = arith.cmpi eq, %lv, %inc : i64
            %t1 = arith.constant true
            %notfirst = arith.xori %first, %t1 : i1
            %same = arith.andi %same0, %notfirst : i1
            %nr2 = scf.if %same -> (i64) {
              %lc = func.call @at(%rcnts, %lastk) : (!llvm.ptr, i64) -> i64
              %lc1 = arith.addi %lc, %c1 : i64
              %q = llvm.getelementptr %rcnts[%lastk] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              llvm.store %lc1, %q : i64, !llvm.ptr
              scf.yield %nr : i64
            } else {
              %qv = llvm.getelementptr %rvals[%nr] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              llvm.store %inc, %qv : i64, !llvm.ptr
              %qc = llvm.getelementptr %rcnts[%nr] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              llvm.store %c1, %qc : i64, !llvm.ptr
              %nr1 = arith.addi %nr, %c1 : i64
              scf.yield %nr1 : i64
            }
            scf.yield %nr2, %bsum1 : i64, i64
          }
          %enough = arith.cmpi uge, %rows, %c2 : i64
          scf.if %enough {
            %m = arith.subi %rows, %c1 : i64
            %mf = arith.uitofp %m : i64 to f64
            %srx = llvm.call @kahan_sum_f64(%rxr, %m) : (!llvm.ptr, i64) -> f64
            %stx = llvm.call @kahan_sum_f64(%txr, %m) : (!llvm.ptr, i64) -> f64
            %arx = arith.divf %srx, %mf : f64
            %atx = arith.divf %stx, %mf : f64
            %e = llvm.call @integral_image(%pct, %ii, %rows, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %rm1 = arith.subi %rows, %c1 : i64
            %area = llvm.call @integral_rect_sum(%ii, %rows, %c1, %c0, %c0, %rm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
            %areaf = arith.sitofp %area : i64 to f64
            %rowsf = arith.uitofp %rows : i64 to f64
            %afree = arith.divf %areaf, %rowsf : f64
            %l0 = llvm.mlir.addressof @s_avg : !llvm.ptr
            func.call @str(%ctx, %l0) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @putf(%ctx, %arx) : (!llvm.ptr, f64) -> ()
            %l1 = llvm.mlir.addressof @s_avgtx : !llvm.ptr
            func.call @str(%ctx, %l1) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @putf(%ctx, %atx) : (!llvm.ptr, f64) -> ()
            %bsf = arith.uitofp %acc#1 : i64 to f64
            %f10 = arith.constant 10.0 : f64
            %bden = arith.mulf %mf, %f10 : f64
            %abusy = arith.divf %bsf, %bden : f64
            %l1b = llvm.mlir.addressof @s_avgbusy : !llvm.ptr
            func.call @str(%ctx, %l1b) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @putf(%ctx, %abusy) : (!llvm.ptr, f64) -> ()
            %l2 = llvm.mlir.addressof @s_avgfree : !llvm.ptr
            func.call @str(%ctx, %l2) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @putf(%ctx, %afree) : (!llvm.ptr, f64) -> ()
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
            %secs = llvm.call @run_total(%rcnts, %acc#0) : (!llvm.ptr, i64) -> i64
            %irqs = llvm.call @run_sum(%rvals, %rcnts, %acc#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %busy = llvm.call @run_range_count(%rvals, %rcnts, %acc#0, %c1000, %imax) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
            %l3 = llvm.mlir.addressof @s_irqs_tot : !llvm.ptr
            func.call @field(%ctx, %l3, %irqs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %l4 = llvm.mlir.addressof @s_over : !llvm.ptr
            func.call @field(%ctx, %l4, %secs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %l5 = llvm.mlir.addressof @s_busy : !llvm.ptr
            func.call @str(%ctx, %l5) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @num(%ctx, %busy) : (!llvm.ptr, i64) -> ()
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          %p50 = llvm.call @metrics_late_quantile(%c500) : (i64) -> i64
          %have = arith.cmpi sge, %p50, %c0 : i64
          scf.if %have {
            %p99 = llvm.call @metrics_late_quantile(%c990) : (i64) -> i64
            %over = llvm.call @metrics_late_over(%c1000) : (i64) -> i64
            %l6 = llvm.mlir.addressof @s_late : !llvm.ptr
            func.call @field(%ctx, %l6, %p50) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %l7 = llvm.mlir.addressof @s_p99 : !llvm.ptr
            func.call @field(%ctx, %l7, %p99) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %l8 = llvm.mlir.addressof @s_late1ms : !llvm.ptr
            func.call @field(%ctx, %l8, %over) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          func.call @since_boot(%ctx) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // One rate column's KLL summary since boot: "<label><p50> / <p99> /
  // <max>"; false when it has no samples yet.
  func.func private @rate_line(%ctx: !llvm.ptr, %col: i64, %label: !llvm.ptr, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = llvm.call @metrics_rate_summary(%col, %q) : (i64, !llvm.ptr) -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    scf.if %some {
      %q1 = llvm.getelementptr %q[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %q2 = llvm.getelementptr %q[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %a = llvm.load %q : !llvm.ptr -> i64
      %b = llvm.load %q1 : !llvm.ptr -> i64
      %m = llvm.load %q2 : !llvm.ptr -> i64
      %sl = llvm.mlir.addressof @s_slash : !llvm.ptr
      func.call @field(%ctx, %label, %a) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @field(%ctx, %sl, %b) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @field(%ctx, %sl, %m) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %n : i64
  }

  // The per-second rates since boot (core/metrics.mlir's KLL sketches,
  // quantiles within 1.3% of rank, maximum exact): "since boot: <n> rates,
  // per second p50 / p99 / max", then one line per counter.  Nothing before
  // the second sample.
  func.func private @since_boot(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %q = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @metrics_rate_summary(%c0, %q) : (i64, !llvm.ptr) -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    scf.if %some {
      %h = llvm.mlir.addressof @s_since : !llvm.ptr
      func.call @field(%ctx, %h, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %h2 = llvm.mlir.addressof @s_rates : !llvm.ptr
      func.call @str(%ctx, %h2) : (!llvm.ptr, !llvm.ptr) -> ()
      %l0 = llvm.mlir.addressof @s_rsw : !llvm.ptr
      %l1 = llvm.mlir.addressof @s_rirq : !llvm.ptr
      %l2 = llvm.mlir.addressof @s_rrx : !llvm.ptr
      %l3 = llvm.mlir.addressof @s_rtx : !llvm.ptr
      %x0 = func.call @rate_line(%ctx, %c0, %l0, %q) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %x1 = func.call @rate_line(%ctx, %c1, %l1, %q) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %x2 = func.call @rate_line(%ctx, %c2, %l2, %q) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %x3 = func.call @rate_line(%ctx, %c3, %l3, %q) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    }
    return
  }

  // Per-second rates of row i over the interval dt (ns) for four counters.
  func.func private @rates(%a: !llvm.ptr, %b: !llvm.ptr, %c: !llvm.ptr, %d: !llvm.ptr, %i: i64, %dt: i64) -> (i64, i64, i64, i64) {
    %ra = func.call @rate(%a, %i, %dt) : (!llvm.ptr, i64, i64) -> i64
    %rb = func.call @rate(%b, %i, %dt) : (!llvm.ptr, i64, i64) -> i64
    %rc = func.call @rate(%c, %i, %dt) : (!llvm.ptr, i64, i64) -> i64
    %rd = func.call @rate(%d, %i, %dt) : (!llvm.ptr, i64, i64) -> i64
    return %ra, %rb, %rc, %rd : i64, i64, i64, i64
  }
  func.func private @rate(%col: !llvm.ptr, %i: i64, %dt: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c1e9 = arith.constant 1000000000 : i64
    %im1 = arith.subi %i, %c1 : i64
    %v = func.call @at(%col, %i) : (!llvm.ptr, i64) -> i64
    %p = func.call @at(%col, %im1) : (!llvm.ptr, i64) -> i64
    %d = arith.subi %v, %p : i64
    %dw = arith.muli %d, %c1e9 : i64
    %r = arith.divui %dw, %dt : i64
    return %r : i64
  }
}
