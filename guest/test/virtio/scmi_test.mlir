// SCMI message headers, status mapping and the notification ring, the
// SYSTEM_POWER_STATE_NOTIFIER decoding, and (verify scmi:
// tools/vhost/scmi_backend.py on QEMU's vhost-user-test-device-pci) the
// Base, Power domain, System power, Sensor, Performance, Clock, Reset,
// Voltage, Power capping and Pin control protocols of Arm DEN0056E against
// the device: discovery, commands, status codes, token wrap-around and
// notifications on the eventq.  Without a device the device tests skip
// with "scmi: none".
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @m_none("scmi: none\0A\00")
  llvm.mlir.global internal constant @m_base("scmi: base ok\0A\00")
  llvm.mlir.global internal constant @m_power("scmi: power ok\0A\00")
  llvm.mlir.global internal constant @m_sensor("scmi: sensor ok\0A\00")
  llvm.mlir.global internal constant @m_clock("scmi: clock ok\0A\00")
  llvm.mlir.global internal constant @m_perf("scmi: perf ok\0A\00")
  llvm.mlir.global internal constant @m_reset("scmi: reset ok\0A\00")
  llvm.mlir.global internal constant @m_voltage("scmi: voltage ok\0A\00")
  llvm.mlir.global internal constant @m_powercap("scmi: powercap ok\0A\00")
  llvm.mlir.global internal constant @m_system("scmi: system ok\0A\00")
  llvm.mlir.global internal constant @m_pinctrl("scmi: pinctrl ok\0A\00")
  llvm.mlir.global internal constant @s_pin_tx("pin_uart_tx\00")
  llvm.mlir.global internal constant @s_pin_ext("pin_gpio_expander_irq\00")
  llvm.mlir.global internal constant @s_f_gpio("f_gpio\00")
  llvm.mlir.global internal constant @s_cpu_clk("cpu_clk\00")
  llvm.mlir.global internal constant @s_cpu("cpu\00")
  llvm.mlir.global internal constant @s_eth0("eth0\00")
  llvm.mlir.global internal constant @s_vdd_cpu("vdd_cpu\00")
  llvm.mlir.global internal constant @s_soc_cap("soc\00")
  llvm.mlir.global internal constant @s_vendor("Ring0\00")
  llvm.mlir.global internal constant @s_sub("vhost-user\00")
  llvm.mlir.global internal constant @s_gpu("gpu\00")
  llvm.mlir.global internal constant @s_soc("soc_temp\00")
  llvm.mlir.global internal constant @s_fan("fan0\00")
  llvm.mlir.global internal constant @s_outdoor("outdoor\00")
  // Parameters and return values of the raw commands below.
  llvm.mlir.global internal @prm(dense<0> : tensor<4xi32>) {alignment = 8 : i64} : !llvm.array<4 x i32>
  llvm.mlir.global internal @rbuf(dense<0> : tensor<30xi32>) {alignment = 8 : i64} : !llvm.array<30 x i32>
  llvm.func @scmi_hdr(i64, i64, i64, i64) -> i64
  llvm.func @scmi_hdr_msg(i64) -> i64
  llvm.func @scmi_hdr_type(i64) -> i64
  llvm.func @scmi_hdr_proto(i64) -> i64
  llvm.func @scmi_status_errno(i64) -> i64
  llvm.func @scmi_call(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_protocol_version(i64) -> i64
  llvm.func @scmi_message_supported(i64, i64) -> i64
  llvm.func @scmi_vendor(i64, !llvm.ptr) -> i64
  llvm.func @scmi_protocols(!llvm.ptr, i64) -> i64
  llvm.func @scmi_power_state_set(i64, i64, i64) -> i64
  llvm.func @scmi_power_state_get(i64) -> i64
  llvm.func @scmi_power_notify(i64, i64) -> i64
  llvm.func @scmi_sensor_list(!llvm.ptr, i64) -> i64
  llvm.func @scmi_sensor_read(i64, !llvm.ptr) -> i64
  llvm.func @scmi_sensor_config_set(i64, i64) -> i64
  llvm.func @scmi_sensor_trip_notify(i64, i64) -> i64
  llvm.func @scmi_sensor_trip_config(i64, i64, i64, i64) -> i64
  llvm.func @scmi_event_record(!llvm.ptr, i64) -> i64
  llvm.func @scmi_event_pop(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @scmi_event_wait(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @scmi_present() -> i1
  llvm.func @scmi_advertised(i64) -> i1
  llvm.func @scmi_proto_attributes(i64) -> i64
  llvm.func @scmi_domain_attributes(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_describe(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scmi_clock_rate_get(i64) -> i64
  llvm.func @scmi_clock_rate_set(i64, i64, i64) -> i64
  llvm.func @scmi_clock_enable(i64, i64) -> i64
  llvm.func @scmi_clock_config_get(i64) -> i64
  llvm.func @scmi_clock_notify(i64, i64) -> i64
  llvm.func @scmi_perf_level_get(i64) -> i64
  llvm.func @scmi_perf_level_set(i64, i64) -> i64
  llvm.func @scmi_perf_limits_get(i64, !llvm.ptr) -> i64
  llvm.func @scmi_perf_limits_set(i64, i64, i64) -> i64
  llvm.func @scmi_perf_notify(i64, i64, i64) -> i64
  llvm.func @scmi_reset(i64, i64, i64) -> i64
  llvm.func @scmi_reset_notify(i64, i64) -> i64
  llvm.func @scmi_voltage_config_get(i64) -> i64
  llvm.func @scmi_voltage_config_set(i64, i64) -> i64
  llvm.func @scmi_voltage_level_get(i64, !llvm.ptr) -> i64
  llvm.func @scmi_voltage_level_set(i64, i64) -> i64
  llvm.func @scmi_powercap_cap_get(i64) -> i64
  llvm.func @scmi_powercap_cap_set(i64, i64) -> i64
  llvm.func @scmi_powercap_pai_get(i64) -> i64
  llvm.func @scmi_powercap_pai_set(i64, i64) -> i64
  llvm.func @scmi_powercap_measure(i64, !llvm.ptr) -> i64
  llvm.func @scmi_powercap_notify(i64, i64) -> i64
  llvm.func @scmi_powercap_measure_notify(i64, i64, i64, i64) -> i64
  llvm.mlir.global external @scmi_events_lost() : i64
  llvm.func @scmi_system_power_set(i64, i64) -> i64
  llvm.func @scmi_system_power_get() -> i64
  llvm.func @scmi_system_power_notify(i64) -> i64
  llvm.func @scmi_sys_request(!llvm.ptr, i64) -> i64
  llvm.func @scmi_pinctrl_counts() -> i64
  llvm.func @scmi_pinctrl_describe(i64, i64, !llvm.ptr) -> i64
  llvm.func @scmi_pinctrl_list(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_pinctrl_settings(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scmi_pinctrl_configure(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_pinctrl_request(i64, i64) -> i64
  llvm.func @scmi_pinctrl_release(i64, i64) -> i64

  func.func @test_scmi_hdr() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %h = llvm.call @scmi_hdr(%c16, %c0, %c16, %c18) : (i64, i64, i64, i64) -> i64
    %want = arith.constant 4734992 : i64
    %a0 = func.call @t_expect_eq(%c0, %h, %want, %c1) : (i64, i64, i64, i64) -> i64
    %m = llvm.call @scmi_hdr_msg(%h) : (i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %m, %c16, %c2) : (i64, i64, i64, i64) -> i64
    %t = llvm.call @scmi_hdr_type(%h) : (i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %t, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %p = llvm.call @scmi_hdr_proto(%h) : (i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %p, %c16, %c4) : (i64, i64, i64, i64) -> i64
    // Fields are masked to their widths.
    %ff = arith.constant 511 : i64
    %tk = arith.constant 2047 : i64
    %h2 = llvm.call @scmi_hdr(%ff, %c3, %ff, %tk) : (i64, i64, i64, i64) -> i64
    %w2 = arith.constant 268435455 : i64
    %a5 = func.call @t_expect_eq(%a3, %h2, %w2, %c6) : (i64, i64, i64, i64) -> i64
    return %a5 : i64
  }

  func.func @test_scmi_status() -> i64 attributes {test.pure} {
    %a0 = arith.constant 0 : i64
    %s1 = arith.constant 0 : i64
    %e1 = llvm.call @scmi_status_errno(%s1) : (i64) -> i64
    %w1 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%a0, %e1, %w1, %k1) : (i64, i64, i64, i64) -> i64
    %s2 = arith.constant -1 : i64
    %e2 = llvm.call @scmi_status_errno(%s2) : (i64) -> i64
    %w2 = arith.constant -95 : i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %e2, %w2, %k2) : (i64, i64, i64, i64) -> i64
    %s3 = arith.constant -2 : i64
    %e3 = llvm.call @scmi_status_errno(%s3) : (i64) -> i64
    %w3 = arith.constant -22 : i64
    %k3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %e3, %w3, %k3) : (i64, i64, i64, i64) -> i64
    %s4 = arith.constant -3 : i64
    %e4 = llvm.call @scmi_status_errno(%s4) : (i64) -> i64
    %w4 = arith.constant -13 : i64
    %k4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %e4, %w4, %k4) : (i64, i64, i64, i64) -> i64
    %s5 = arith.constant -4 : i64
    %e5 = llvm.call @scmi_status_errno(%s5) : (i64) -> i64
    %w5 = arith.constant -2 : i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %e5, %w5, %k5) : (i64, i64, i64, i64) -> i64
    %s6 = arith.constant -5 : i64
    %e6 = llvm.call @scmi_status_errno(%s6) : (i64) -> i64
    %w6 = arith.constant -34 : i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %e6, %w6, %k6) : (i64, i64, i64, i64) -> i64
    %s7 = arith.constant -6 : i64
    %e7 = llvm.call @scmi_status_errno(%s7) : (i64) -> i64
    %w7 = arith.constant -16 : i64
    %k7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %e7, %w7, %k7) : (i64, i64, i64, i64) -> i64
    %s8 = arith.constant -7 : i64
    %e8 = llvm.call @scmi_status_errno(%s8) : (i64) -> i64
    %w8 = arith.constant -5 : i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %e8, %w8, %k8) : (i64, i64, i64, i64) -> i64
    %s9 = arith.constant -8 : i64
    %e9 = llvm.call @scmi_status_errno(%s9) : (i64) -> i64
    %w9 = arith.constant -5 : i64
    %k9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %e9, %w9, %k9) : (i64, i64, i64, i64) -> i64
    %s10 = arith.constant -9 : i64
    %e10 = llvm.call @scmi_status_errno(%s10) : (i64) -> i64
    %w10 = arith.constant -5 : i64
    %k10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %e10, %w10, %k10) : (i64, i64, i64, i64) -> i64
    %s11 = arith.constant -10 : i64
    %e11 = llvm.call @scmi_status_errno(%s11) : (i64) -> i64
    %w11 = arith.constant -71 : i64
    %k11 = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %e11, %w11, %k11) : (i64, i64, i64, i64) -> i64
    %s12 = arith.constant -11 : i64
    %e12 = llvm.call @scmi_status_errno(%s12) : (i64) -> i64
    %w12 = arith.constant -16 : i64
    %k12 = arith.constant 12 : i64
    %a12 = func.call @t_expect_eq(%a11, %e12, %w12, %k12) : (i64, i64, i64, i64) -> i64
    %s13 = arith.constant 5 : i64
    %e13 = llvm.call @scmi_status_errno(%s13) : (i64) -> i64
    %w13 = arith.constant -5 : i64
    %k13 = arith.constant 13 : i64
    %a13 = func.call @t_expect_eq(%a12, %e13, %w13, %k13) : (i64, i64, i64, i64) -> i64
    %s14 = arith.constant -12 : i64
    %e14 = llvm.call @scmi_status_errno(%s14) : (i64) -> i64
    %k14 = arith.constant 14 : i64
    %a14 = func.call @t_expect_eq(%a13, %e14, %w13, %k14) : (i64, i64, i64, i64) -> i64
    return %a14 : i64
  }

  // 32-bit word i of an SCMI parameter / return / payload word array.
  func.func private @put_word(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }
  func.func private @word(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  // Raw command with up to three parameter words (n of them) from @prm and
  // rcap bytes of return values into @rbuf.
  func.func private @raw(%proto: i64, %msg: i64, %n: i64, %a: i64, %b: i64, %c: i64, %rcap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %p = llvm.mlir.addressof @prm : !llvm.ptr
    %rb = llvm.mlir.addressof @rbuf : !llvm.ptr
    func.call @put_word(%p, %c0, %a) : (!llvm.ptr, i64, i64) -> ()
    func.call @put_word(%p, %c1, %b) : (!llvm.ptr, i64, i64) -> ()
    func.call @put_word(%p, %c2, %c) : (!llvm.ptr, i64, i64) -> ()
    %plen = arith.muli %n, %c4 : i64
    %r = llvm.call @scmi_call(%proto, %msg, %p, %plen, %rb, %rcap) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Return word i of the last raw command.
  func.func private @rb(%i: i64) -> i64 {
    %rb = llvm.mlir.addressof @rbuf : !llvm.ptr
    %v = func.call @word(%rb, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func private @none() -> i1 {
    %p = llvm.call @scmi_present() : () -> i1
    %t = arith.constant true
    %r = arith.xori %p, %t : i1
    return %r : i1
  }
  func.func private @drain() {
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c1 = arith.constant 1 : i64
    %isz = layout.size @scmi_event_info
    %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pl = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %d = scf.while (%k = %c1) : (i64) -> i64 {
      %more = arith.cmpi eq, %k, %c1 : i64
      scf.condition(%more) %k : i64
    } do {
    ^bb0(%k2: i64):
      %x = llvm.call @scmi_event_pop(%out, %pl, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return
  }
  // Drains until no notification arrives for 200 ms (pending device-side
  // notifications go out as reaped buffers are reposted).
  func.func private @settle() {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %w = arith.constant 200000000 : i64
    %isz = layout.size @scmi_event_info
    %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pl = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %d = scf.while (%k = %c1) : (i64) -> i64 {
      %more = arith.cmpi eq, %k, %c1 : i64
      scf.condition(%more) %k : i64
    } do {
    ^bb0(%k2: i64):
      %x = llvm.call @scmi_event_wait(%out, %pl, %c16, %w) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return
  }

  // Notifications (type 3) enter the ring in order with their payloads;
  // other messages and short buffers do not; a full ring drops and counts.
  func.func @test_scmi_events() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %buf = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %bpl = layout.addr %buf, @scmi_notif::@payload : !llvm.ptr
    %isz = layout.size @scmi_event_info
    %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pl = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %lostg = llvm.mlir.addressof @scmi_events_lost : !llvm.ptr
    %lost0 = llvm.load %lostg : !llvm.ptr -> i64
    func.call @drain() : () -> ()
    // proto 0x14 (clock) message 0, notification, payload 7, 8, 9
    %h1 = llvm.call @scmi_hdr(%c0, %c3, %c20, %c0) : (i64, i64, i64, i64) -> i64
    %h1w = arith.trunci %h1 : i64 to i32
    layout.store %h1w, %buf, @scmi_notif::@hdr : i32, !llvm.ptr
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    func.call @put_word(%bpl, %c0, %c7) : (!llvm.ptr, i64, i64) -> ()
    func.call @put_word(%bpl, %c1, %c8) : (!llvm.ptr, i64, i64) -> ()
    func.call @put_word(%bpl, %c2, %c9) : (!llvm.ptr, i64, i64) -> ()
    %r1 = llvm.call @scmi_event_record(%buf, %c16) : (!llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r1, %c1, %c1) : (i64, i64, i64, i64) -> i64
    // a command response is not an event
    %h2 = llvm.call @scmi_hdr(%c1, %c0, %c16, %c0) : (i64, i64, i64, i64) -> i64
    %h2w = arith.trunci %h2 : i64 to i32
    layout.store %h2w, %buf, @scmi_notif::@hdr : i32, !llvm.ptr
    %r2 = llvm.call @scmi_event_record(%buf, %c16) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %r3 = llvm.call @scmi_event_record(%buf, %c2) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %p1 = llvm.call @scmi_event_pop(%out, %pl, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %p1, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %v0 = layout.load %out, @scmi_event_info::@proto : !llvm.ptr -> i64
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %v0, %c20, %c5) : (i64, i64, i64, i64) -> i64
    %v2 = layout.load %out, @scmi_event_info::@len : !llvm.ptr -> i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %v2, %c12, %c6) : (i64, i64, i64, i64) -> i64
    %w1 = func.call @word(%pl, %c1) : (!llvm.ptr, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %w1, %c8, %c7) : (i64, i64, i64, i64) -> i64
    %p2 = llvm.call @scmi_event_pop(%out, %pl, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %p2, %c0, %c8) : (i64, i64, i64, i64) -> i64
    // 17 notifications into 16 slots
    layout.store %h1w, %buf, @scmi_notif::@hdr : i32, !llvm.ptr
    %c17 = arith.constant 17 : i64
    scf.for %i = %c0 to %c17 step %c1 : i64 {
      %x = llvm.call @scmi_event_record(%buf, %c16) : (!llvm.ptr, i64) -> i64
    }
    %lost1 = llvm.load %lostg : !llvm.ptr -> i64
    %dl = arith.subi %lost1, %lost0 : i64
    %a8 = func.call @t_expect_eq(%a7, %dl, %c1, %c9) : (i64, i64, i64, i64) -> i64
    %n = scf.for %i = %c0 to %c17 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = llvm.call @scmi_event_pop(%out, %pl, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %y = arith.addi %acc, %x : i64
      scf.yield %y : i64
    }
    %c10 = arith.constant 10 : i64
    %a9 = func.call @t_expect_eq(%a8, %n, %c16, %c10) : (i64, i64, i64, i64) -> i64
    return %a9 : i64
  }

  func.func @test_scmi_call_args() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c121 = arith.constant 121 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %buf = llvm.alloca %c121 x i8 : (i64) -> !llvm.ptr
    %r0 = llvm.call @scmi_call(%c16, %c0, %buf, %c121, %buf, %c4) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %r1 = llvm.call @scmi_call(%c16, %c0, %buf, %c0, %buf, %c121) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %e2 = llvm.call @scmi_sensor_trip_config(%c0, %c0, %c4, %c0) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %e2, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %p = llvm.call @scmi_present() : () -> i1
    %v = llvm.call @scmi_protocol_version(%c16) : (i64) -> i64
    // DEN0056E Base protocol 2.1 with a device; -ENODEV without.
    %base = arith.constant 131073 : i64
    %want = arith.select %p, %base, %enodev : i64
    %a3 = func.call @t_expect_eq(%a2, %v, %want, %c4) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }

  // Base protocol: versions, vendor strings, protocol discovery with skip,
  // message attributes, NEGOTIATE_PROTOCOL_VERSION, error statuses, and
  // 1100 commands so the 10-bit token wraps (every response must echo the
  // header, token included).
  func.func @test_scmi_base() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %pbase = arith.constant 16 : i64
    %ppower = arith.constant 17 : i64
    %psensor = arith.constant 21 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %eproto = arith.constant -71 : i64
    %v21 = arith.constant 131073 : i64
    %v31 = arith.constant 196609 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %str = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %ids = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
      %vb = llvm.call @scmi_protocol_version(%pbase) : (i64) -> i64
      %a1 = func.call @t_expect_eq(%c0, %vb, %v21, %c1) : (i64, i64, i64, i64) -> i64
      %vp = llvm.call @scmi_protocol_version(%ppower) : (i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %vp, %v31, %c2) : (i64, i64, i64, i64) -> i64
      %vs = llvm.call @scmi_protocol_version(%psensor) : (i64) -> i64
      %a3 = func.call @t_expect_eq(%a2, %vs, %v31, %c3) : (i64, i64, i64, i64) -> i64
      %e4 = llvm.call @scmi_vendor(%c0, %str) : (i64, !llvm.ptr) -> i64
      %a4 = func.call @t_expect_eq(%a3, %e4, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %sv = llvm.mlir.addressof @s_vendor : !llvm.ptr
      %m5_eq = func.call @t_memeq(%str, %sv, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %m5 = arith.extui %m5_eq : i1 to i64
      %a5 = func.call @t_expect_eq(%a4, %m5, %c1, %c5) : (i64, i64, i64, i64) -> i64
      %e6 = llvm.call @scmi_vendor(%c1, %str) : (i64, !llvm.ptr) -> i64
      %a6 = func.call @t_expect_eq(%a5, %e6, %c0, %c6) : (i64, i64, i64, i64) -> i64
      %ss = llvm.mlir.addressof @s_sub : !llvm.ptr
      %c11 = arith.constant 11 : i64
      %m7_eq = func.call @t_memeq(%str, %ss, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %m7 = arith.extui %m7_eq : i1 to i64
      %a7 = func.call @t_expect_eq(%a6, %m7, %c1, %c7) : (i64, i64, i64, i64) -> i64
      // BASE_DISCOVER_IMPLEMENTATION_VERSION
      %n8 = func.call @raw(%pbase, %c5, %c0, %c0, %c0, %c0, %c4) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %a8 = func.call @t_expect_eq(%a7, %n8, %c4, %c8) : (i64, i64, i64, i64) -> i64
      %wi1 = arith.constant 0 : i64
      %iv = func.call @rb(%wi1) : (i64) -> i64
      %v10 = arith.constant 65536 : i64
      %c9 = arith.constant 9 : i64
      %a9 = func.call @t_expect_eq(%a8, %iv, %v10, %c9) : (i64, i64, i64, i64) -> i64
      // PROTOCOL_ATTRIBUTES: no agent discovery, nine protocols
      %n10 = func.call @raw(%pbase, %c1, %c0, %c0, %c0, %c0, %c4) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %wi2 = arith.constant 0 : i64
      %at = func.call @rb(%wi2) : (i64) -> i64
      %c10 = arith.constant 10 : i64
      %a10 = func.call @t_expect_eq(%a9, %at, %c9, %c10) : (i64, i64, i64, i64) -> i64
      %np = llvm.call @scmi_protocols(%ids, %c8) : (!llvm.ptr, i64) -> i64
      %c11s = arith.constant 11 : i64
      %a11 = func.call @t_expect_eq(%a10, %np, %c9, %c11s) : (i64, i64, i64, i64) -> i64
      %id0p = llvm.load %ids : !llvm.ptr -> i8
      %id0 = arith.extui %id0p : i8 to i64
      %c12 = arith.constant 12 : i64
      %a12 = func.call @t_expect_eq(%a11, %id0, %ppower, %c12) : (i64, i64, i64, i64) -> i64
      %id1q = llvm.getelementptr %ids[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %id1p = llvm.load %id1q : !llvm.ptr -> i8
      %id1 = arith.extui %id1p : i8 to i64
      %c13 = arith.constant 13 : i64
      %psys = arith.constant 18 : i64
      %a13 = func.call @t_expect_eq(%a12, %id1, %psys, %c13) : (i64, i64, i64, i64) -> i64
      // BASE_DISCOVER_LIST_PROTOCOLS skip 1: {8, 0x12 0x13 0x14 0x15,
      // 0x16 0x17 0x18 0x19}; skip 10: invalid.
      %c120 = arith.constant 120 : i64
      %n14 = func.call @raw(%pbase, %c6, %c1, %c1, %c0, %c0, %c120) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c14 = arith.constant 14 : i64
      %c12b = arith.constant 12 : i64
      %a14 = func.call @t_expect_eq(%a13, %n14, %c12b, %c14) : (i64, i64, i64, i64) -> i64
      %wi3 = arith.constant 0 : i64
      %num = func.call @rb(%wi3) : (i64) -> i64
      %c15 = arith.constant 15 : i64
      %a15 = func.call @t_expect_eq(%a14, %num, %c8, %c15) : (i64, i64, i64, i64) -> i64
      %wi4 = arith.constant 1 : i64
      %w = func.call @rb(%wi4) : (i64) -> i64
      %c16s = arith.constant 16 : i64
      %ids4 = arith.constant 353637138 : i64
      %a16 = func.call @t_expect_eq(%a15, %w, %ids4, %c16s) : (i64, i64, i64, i64) -> i64
      %skip10 = arith.constant 10 : i64
      %n17 = func.call @raw(%pbase, %c6, %c1, %skip10, %c0, %c0, %c120) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c17 = arith.constant 17 : i64
      %a17 = func.call @t_expect_eq(%a16, %n17, %einval, %c17) : (i64, i64, i64, i64) -> i64
      // PROTOCOL_MESSAGE_ATTRIBUTES: LIST_PROTOCOLS yes, DISCOVER_AGENT no.
      %s18 = llvm.call @scmi_message_supported(%pbase, %c6) : (i64, i64) -> i64
      %c18 = arith.constant 18 : i64
      %a18 = func.call @t_expect_eq(%a17, %s18, %c1, %c18) : (i64, i64, i64, i64) -> i64
      %s19 = llvm.call @scmi_message_supported(%pbase, %c7) : (i64, i64) -> i64
      %c19 = arith.constant 19 : i64
      %a19 = func.call @t_expect_eq(%a18, %s19, %c0, %c19) : (i64, i64, i64, i64) -> i64
      // A protocol the platform does not list (vendor 0x80) is not sent;
      // an unknown message: NOT_SUPPORTED.
      %c20 = arith.constant 20 : i64
      %c18p = arith.constant 128 : i64
      %u20 = llvm.call @scmi_protocol_version(%c18p) : (i64) -> i64
      %a20 = func.call @t_expect_eq(%a19, %u20, %eopnotsupp, %c20) : (i64, i64, i64, i64) -> i64
      %m63 = arith.constant 63 : i64
      %u21 = func.call @raw(%pbase, %m63, %c0, %c0, %c0, %c0, %c4) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c21 = arith.constant 21 : i64
      %a21 = func.call @t_expect_eq(%a20, %u21, %eopnotsupp, %c21) : (i64, i64, i64, i64) -> i64
      // NEGOTIATE_PROTOCOL_VERSION: own version yes, 1.0 no.
      %u22 = func.call @raw(%pbase, %c16, %c1, %v21, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c22 = arith.constant 22 : i64
      %a22 = func.call @t_expect_eq(%a21, %u22, %c0, %c22) : (i64, i64, i64, i64) -> i64
      %u23 = func.call @raw(%pbase, %c16, %c1, %v10, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c23 = arith.constant 23 : i64
      %a23 = func.call @t_expect_eq(%a22, %u23, %eopnotsupp, %c23) : (i64, i64, i64, i64) -> i64
      // Parameters shorter than the message defines: PROTOCOL_ERROR.
      %u24 = func.call @raw(%pbase, %c6, %c0, %c0, %c0, %c0, %c120) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c24 = arith.constant 24 : i64
      %a24 = func.call @t_expect_eq(%a23, %u24, %eproto, %c24) : (i64, i64, i64, i64) -> i64
      %u25 = llvm.call @scmi_message_supported(%pbase, %c16) : (i64, i64) -> i64
      %c25 = arith.constant 25 : i64
      %a25 = func.call @t_expect_eq(%a24, %u25, %c1, %c25) : (i64, i64, i64, i64) -> i64
      // Token wrap-around.
      %n1100 = arith.constant 1100 : i64
      %bad = scf.for %i = %c0 to %n1100 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %x = llvm.call @scmi_protocol_version(%pbase) : (i64) -> i64
        %ok = arith.cmpi eq, %x, %v21 : i64
        %k1 = arith.addi %k, %c1 : i64
        %k2 = arith.select %ok, %k, %k1 : i64
        scf.yield %k2 : i64
      }
      %c26 = arith.constant 26 : i64
      %a26 = func.call @t_expect_eq(%a25, %bad, %c0, %c26) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %a26, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_base : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %a26 : i64
    }
    return %r : i64
  }

  // Checks the next notification: protocol, message 0, 12-byte payload
  // {agent 0, id, word}.  Steps base .. base+5.
  func.func private @expect_event(%acc: i64, %base: i64, %proto: i64, %id: i64, %word: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %tmo = arith.constant 1000000000 : i64
    %isz = layout.size @scmi_event_info
    %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pl = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %got = llvm.call @scmi_event_wait(%out, %pl, %c16, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%acc, %got, %c1, %base) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %got, %c1 : i64
    %r = scf.if %ok -> (i64) {
      %pr = layout.load %out, @scmi_event_info::@proto : !llvm.ptr -> i64
      %t1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect_eq(%a0, %pr, %proto, %t1) : (i64, i64, i64, i64) -> i64
      %mg = layout.load %out, @scmi_event_info::@msg : !llvm.ptr -> i64
      %ln = layout.load %out, @scmi_event_info::@len : !llvm.ptr -> i64
      %mgs = arith.shli %mg, %c8 : i64
      %ml = arith.ori %mgs, %ln : i64
      %t2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect_eq(%a1, %ml, %c12, %t2) : (i64, i64, i64, i64) -> i64
      %ag_i = arith.constant 0 : i64
      %ag = func.call @word(%pl, %ag_i) : (!llvm.ptr, i64) -> i64
      %t3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect_eq(%a2, %ag, %c0, %t3) : (i64, i64, i64, i64) -> i64
      %iv_i = arith.constant 1 : i64
      %iv = func.call @word(%pl, %iv_i) : (!llvm.ptr, i64) -> i64
      %t4 = arith.addi %base, %c4 : i64
      %a4 = func.call @t_expect_eq(%a3, %iv, %id, %t4) : (i64, i64, i64, i64) -> i64
      %wv_i = arith.constant 2 : i64
      %wv = func.call @word(%pl, %wv_i) : (!llvm.ptr, i64) -> i64
      %t5 = arith.addi %base, %c5 : i64
      %a5 = func.call @t_expect_eq(%a4, %wv, %word, %t5) : (i64, i64, i64, i64) -> i64
      scf.yield %a5 : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  // Power domains: attributes, synchronous and asynchronous POWER_STATE_SET
  // with POWER_STATE_CHANGED notifications, POWER_STATE_GET and the
  // statuses for bad requests.
  func.func @test_scmi_power() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %pp = arith.constant 17 : i64
    %off = arith.constant 1073741824 : i64
    %enoent = arith.constant -2 : i64
    %eacces = arith.constant -13 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %eproto = arith.constant -71 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      func.call @settle() : () -> ()
      // PROTOCOL_ATTRIBUTES: 3 domains, no statistics region.
      %n1 = func.call @raw(%pp, %c1, %c0, %c0, %c0, %c0, %c16) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %a1 = func.call @t_expect_eq(%c0, %n1, %c16, %c1) : (i64, i64, i64, i64) -> i64
      %wi5 = arith.constant 0 : i64
      %nd0 = func.call @rb(%wi5) : (i64) -> i64
      %m16 = arith.constant 65535 : i64
      %nd = arith.andi %nd0, %m16 : i64
      %a2 = func.call @t_expect_eq(%a1, %nd, %c3, %c2) : (i64, i64, i64, i64) -> i64
      %wi6 = arith.constant 3 : i64
      %sl = func.call @rb(%wi6) : (i64) -> i64
      %a3 = func.call @t_expect_eq(%a2, %sl, %c0, %c3) : (i64, i64, i64, i64) -> i64
      // POWER_DOMAIN_ATTRIBUTES of domain 0 (upper 16 id bits ignored).
      %d0x = arith.constant 65536 : i64
      %n4 = func.call @raw(%pp, %c3, %c1, %d0x, %c0, %c0, %c20) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %a4 = func.call @t_expect_eq(%a3, %n4, %c20, %c4) : (i64, i64, i64, i64) -> i64
      %wi7 = arith.constant 0 : i64
      %at = func.call @rb(%wi7) : (i64) -> i64
      %want = arith.constant 3758096384 : i64
      %a5 = func.call @t_expect_eq(%a4, %at, %want, %c5) : (i64, i64, i64, i64) -> i64
      %rbuf = llvm.mlir.addressof @rbuf : !llvm.ptr
      %nm = llvm.getelementptr %rbuf[1] : (!llvm.ptr) -> !llvm.ptr, i32
      %sg = llvm.mlir.addressof @s_gpu : !llvm.ptr
      %m6_eq = func.call @t_memeq(%nm, %sg, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %m6 = arith.extui %m6_eq : i1 to i64
      %a6 = func.call @t_expect_eq(%a5, %m6, %c1, %c6) : (i64, i64, i64, i64) -> i64
      %n7 = func.call @raw(%pp, %c3, %c1, %c3, %c0, %c0, %c20) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c7 = arith.constant 7 : i64
      %a7 = func.call @t_expect_eq(%a6, %n7, %enoent, %c7) : (i64, i64, i64, i64) -> i64
      %s8 = llvm.call @scmi_message_supported(%pp, %c6) : (i64, i64) -> i64
      %c8 = arith.constant 8 : i64
      %a8 = func.call @t_expect_eq(%a7, %s8, %c1, %c8) : (i64, i64, i64, i64) -> i64
      // Synchronous OFF with notifications on.
      %e9 = llvm.call @scmi_power_notify(%c0, %c1) : (i64, i64) -> i64
      %c9 = arith.constant 9 : i64
      %a9 = func.call @t_expect_eq(%a8, %e9, %c0, %c9) : (i64, i64, i64, i64) -> i64
      %e10 = llvm.call @scmi_power_state_set(%c0, %off, %c0) : (i64, i64, i64) -> i64
      %c10 = arith.constant 10 : i64
      %a10 = func.call @t_expect_eq(%a9, %e10, %c0, %c10) : (i64, i64, i64, i64) -> i64
      %b11 = arith.constant 11 : i64
      %a11 = func.call @expect_event(%a10, %b11, %pp, %c0, %off) : (i64, i64, i64, i64, i64) -> i64
      %g17 = llvm.call @scmi_power_state_get(%c0) : (i64) -> i64
      %c17 = arith.constant 17 : i64
      %a17 = func.call @t_expect_eq(%a11, %g17, %off, %c17) : (i64, i64, i64, i64) -> i64
      // Setting the current state again changes nothing (no notification;
      // the next one must be the asynchronous ON below).
      %e18 = llvm.call @scmi_power_state_set(%c0, %off, %c0) : (i64, i64, i64) -> i64
      %c18 = arith.constant 18 : i64
      %a18 = func.call @t_expect_eq(%a17, %e18, %c0, %c18) : (i64, i64, i64, i64) -> i64
      %e19 = llvm.call @scmi_power_state_set(%c0, %c0, %c1) : (i64, i64, i64) -> i64
      %c19 = arith.constant 19 : i64
      %a19 = func.call @t_expect_eq(%a18, %e19, %c0, %c19) : (i64, i64, i64, i64) -> i64
      %b20 = arith.constant 20 : i64
      %a20 = func.call @expect_event(%a19, %b20, %pp, %c0, %c0) : (i64, i64, i64, i64, i64) -> i64
      %g26 = llvm.call @scmi_power_state_get(%c0) : (i64) -> i64
      %c26 = arith.constant 26 : i64
      %a26 = func.call @t_expect_eq(%a20, %g26, %c0, %c26) : (i64, i64, i64, i64) -> i64
      // Retention (context preserved, StateID 1), then ON again.
      %e27 = llvm.call @scmi_power_state_set(%c0, %c1, %c0) : (i64, i64, i64) -> i64
      %c27 = arith.constant 27 : i64
      %a27 = func.call @t_expect_eq(%a26, %e27, %c0, %c27) : (i64, i64, i64, i64) -> i64
      %b28 = arith.constant 28 : i64
      %a28 = func.call @expect_event(%a27, %b28, %pp, %c0, %c1) : (i64, i64, i64, i64, i64) -> i64
      %e34 = llvm.call @scmi_power_state_set(%c0, %c0, %c0) : (i64, i64, i64) -> i64
      %c34 = arith.constant 34 : i64
      %a34 = func.call @t_expect_eq(%a28, %e34, %c0, %c34) : (i64, i64, i64, i64) -> i64
      %b35 = arith.constant 35 : i64
      %a35 = func.call @expect_event(%a34, %b35, %pp, %c0, %c0) : (i64, i64, i64, i64, i64) -> i64
      // Statuses: unknown domain, reserved state bit, async on a
      // synchronous domain, a domain owned by another agent, a state the
      // domain lacks, notifications where unsupported, reserved notify
      // bits, short parameters.
      %d9 = arith.constant 9 : i64
      %x41 = llvm.call @scmi_power_state_set(%d9, %c0, %c0) : (i64, i64, i64) -> i64
      %c41 = arith.constant 41 : i64
      %a41 = func.call @t_expect_eq(%a35, %x41, %enoent, %c41) : (i64, i64, i64, i64) -> i64
      %bit31 = arith.constant 2147483648 : i64
      %x42 = llvm.call @scmi_power_state_set(%c0, %bit31, %c0) : (i64, i64, i64) -> i64
      %c42 = arith.constant 42 : i64
      %a42 = func.call @t_expect_eq(%a41, %x42, %einval, %c42) : (i64, i64, i64, i64) -> i64
      %x43 = llvm.call @scmi_power_state_set(%c1, %off, %c1) : (i64, i64, i64) -> i64
      %c43 = arith.constant 43 : i64
      %a43 = func.call @t_expect_eq(%a42, %x43, %eopnotsupp, %c43) : (i64, i64, i64, i64) -> i64
      %x44 = llvm.call @scmi_power_state_set(%c2, %off, %c0) : (i64, i64, i64) -> i64
      %c44 = arith.constant 44 : i64
      %a44 = func.call @t_expect_eq(%a43, %x44, %eacces, %c44) : (i64, i64, i64, i64) -> i64
      %x45 = llvm.call @scmi_power_state_set(%c1, %c1, %c0) : (i64, i64, i64) -> i64
      %c45 = arith.constant 45 : i64
      %a45 = func.call @t_expect_eq(%a44, %x45, %einval, %c45) : (i64, i64, i64, i64) -> i64
      %x46 = llvm.call @scmi_power_notify(%c2, %c1) : (i64, i64) -> i64
      %c46 = arith.constant 46 : i64
      %a46 = func.call @t_expect_eq(%a45, %x46, %eopnotsupp, %c46) : (i64, i64, i64, i64) -> i64
      %x47 = llvm.call @scmi_power_notify(%c0, %c2) : (i64, i64) -> i64
      %c47 = arith.constant 47 : i64
      %a47 = func.call @t_expect_eq(%a46, %x47, %einval, %c47) : (i64, i64, i64, i64) -> i64
      %x48 = llvm.call @scmi_power_state_get(%d9) : (i64) -> i64
      %c48 = arith.constant 48 : i64
      %a48 = func.call @t_expect_eq(%a47, %x48, %enoent, %c48) : (i64, i64, i64, i64) -> i64
      %x49 = func.call @raw(%pp, %c4, %c2, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c49 = arith.constant 49 : i64
      %a49 = func.call @t_expect_eq(%a48, %x49, %eproto, %c49) : (i64, i64, i64, i64) -> i64
      // Domain 1 changes without its notifications on, then domain 0's
      // notifications off: nothing arrives.
      %e50 = llvm.call @scmi_power_state_set(%c1, %off, %c0) : (i64, i64, i64) -> i64
      %c50 = arith.constant 50 : i64
      %a50 = func.call @t_expect_eq(%a49, %e50, %c0, %c50) : (i64, i64, i64, i64) -> i64
      %e51 = llvm.call @scmi_power_notify(%c0, %c0) : (i64, i64) -> i64
      %c51 = arith.constant 51 : i64
      %a51 = func.call @t_expect_eq(%a50, %e51, %c0, %c51) : (i64, i64, i64, i64) -> i64
      %e52 = llvm.call @scmi_power_state_set(%c0, %off, %c0) : (i64, i64, i64) -> i64
      %c52 = arith.constant 52 : i64
      %a52 = func.call @t_expect_eq(%a51, %e52, %c0, %c52) : (i64, i64, i64, i64) -> i64
      %isz = layout.size @scmi_event_info
      %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %pl = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %w = arith.constant 200000000 : i64
      %q53 = llvm.call @scmi_event_wait(%out, %pl, %c16, %w) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %c53 = arith.constant 53 : i64
      %a53 = func.call @t_expect_eq(%a52, %q53, %c0, %c53) : (i64, i64, i64, i64) -> i64
      %e54 = llvm.call @scmi_power_state_set(%c0, %c0, %c0) : (i64, i64, i64) -> i64
      %e55 = llvm.call @scmi_power_state_set(%c1, %c0, %c0) : (i64, i64, i64) -> i64
      %both = arith.ori %e54, %e55 : i64
      %c54 = arith.constant 54 : i64
      %a54 = func.call @t_expect_eq(%a53, %both, %c0, %c54) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %a54, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_power : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %a54 : i64
    }
    return %r : i64
  }

  // Sensors: discovery across SENSOR_DESCRIPTION_GET pages, readings
  // (signed values, timestamps), SENSOR_CONFIG_GET/SET, statuses, and
  // SENSOR_TRIP_POINT_EVENTs while the simulated soc_temp (a 1 s triangle
  // between 25000 and 65000 m°C) crosses trip points at 45000 (both
  // directions) and 60000 (rising only).
  func.func @test_scmi_sensor() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c28 = arith.constant 28 : i64
    %ps = arith.constant 21 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %eproto = arith.constant -71 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %dlen = layout.size @scmi_sensor_desc
      %dsz = arith.muli %dlen, %c8 : i64
      %descs = llvm.alloca %dsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %d4o = arith.muli %dlen, %c4 : i64
      %d5o = arith.muli %dlen, %c5 : i64
      %desc4 = llvm.getelementptr %descs[%d4o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %desc5 = llvm.getelementptr %descs[%d5o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rdsz = layout.size @scmi_sensor_reading
      %rd = llvm.alloca %rdsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      // PROTOCOL_ATTRIBUTES: 6 sensors.
      %n1 = func.call @raw(%ps, %c1, %c0, %c0, %c0, %c0, %c16) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %a1 = func.call @t_expect_eq(%c0, %n1, %c16, %c1) : (i64, i64, i64, i64) -> i64
      %wi8 = arith.constant 0 : i64
      %at = func.call @rb(%wi8) : (i64) -> i64
      %m16 = arith.constant 65535 : i64
      %ns = arith.andi %at, %m16 : i64
      %a2 = func.call @t_expect_eq(%a1, %ns, %c6, %c2) : (i64, i64, i64, i64) -> i64
      %nl = llvm.call @scmi_sensor_list(%descs, %c8) : (!llvm.ptr, i64) -> i64
      %a3 = func.call @t_expect_eq(%a2, %nl, %c6, %c3) : (i64, i64, i64, i64) -> i64
      // Descriptor 0: id 0, two trip points, timestamps (bit 9),
      // degrees C (2), "soc_temp"; 4: RPM (19), "fan0"; 5: "outdoor".
      %v4w = layout.load %desc5, @scmi_sensor_desc::@id : !llvm.ptr -> i32
      %v4 = arith.extui %v4w : i32 to i64
      %a4 = func.call @t_expect_eq(%a3, %v4, %c5, %c4) : (i64, i64, i64, i64) -> i64
      %lo0w = layout.load %descs, @scmi_sensor_desc::@attributes_low : !llvm.ptr -> i32
      %lo0 = arith.extui %lo0w : i32 to i64
      %m767 = arith.constant 767 : i64
      %lo0m = arith.andi %lo0, %m767 : i64
      %w5 = arith.constant 514 : i64
      %a5 = func.call @t_expect_eq(%a4, %lo0m, %w5, %c5) : (i64, i64, i64, i64) -> i64
      %hi0w = layout.load %descs, @scmi_sensor_desc::@attributes_high : !llvm.ptr -> i32
      %hi0 = arith.extui %hi0w : i32 to i64
      %m255 = arith.constant 255 : i64
      %ty0 = arith.andi %hi0, %m255 : i64
      %a6 = func.call @t_expect_eq(%a5, %ty0, %c2, %c6) : (i64, i64, i64, i64) -> i64
      %nm0 = layout.addr %descs, @scmi_sensor_desc::@name : !llvm.ptr
      %ssoc = llvm.mlir.addressof @s_soc : !llvm.ptr
      %e7_eq = func.call @t_memeq(%nm0, %ssoc, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %e7 = arith.extui %e7_eq : i1 to i64
      %c7 = arith.constant 7 : i64
      %a7 = func.call @t_expect_eq(%a6, %e7, %c1, %c7) : (i64, i64, i64, i64) -> i64
      %hi4w = layout.load %desc4, @scmi_sensor_desc::@attributes_high : !llvm.ptr -> i32
      %hi4 = arith.extui %hi4w : i32 to i64
      %ty4 = arith.andi %hi4, %m255 : i64
      %rpm = arith.constant 19 : i64
      %a8 = func.call @t_expect_eq(%a7, %ty4, %rpm, %c8) : (i64, i64, i64, i64) -> i64
      %nm4 = layout.addr %desc4, @scmi_sensor_desc::@name : !llvm.ptr
      %sfan = llvm.mlir.addressof @s_fan : !llvm.ptr
      %e9_eq = func.call @t_memeq(%nm4, %sfan, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %e9 = arith.extui %e9_eq : i1 to i64
      %a9 = func.call @t_expect_eq(%a8, %e9, %c1, %c9) : (i64, i64, i64, i64) -> i64
      %nm5 = layout.addr %desc5, @scmi_sensor_desc::@name : !llvm.ptr
      %sout = llvm.mlir.addressof @s_outdoor : !llvm.ptr
      %e10_eq = func.call @t_memeq(%nm5, %sout, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %e10 = arith.extui %e10_eq : i1 to i64
      %a10 = func.call @t_expect_eq(%a9, %e10, %c1, %c10) : (i64, i64, i64, i64) -> i64
      // The pages a 120-byte return buffer gets: 4 + 2 descriptors.
      %c120 = arith.constant 120 : i64
      %n11 = func.call @raw(%ps, %c3, %c1, %c0, %c0, %c0, %c120) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %w11 = arith.constant 116 : i64
      %c11 = arith.constant 11 : i64
      %a11 = func.call @t_expect_eq(%a10, %n11, %w11, %c11) : (i64, i64, i64, i64) -> i64
      %wi9 = arith.constant 0 : i64
      %f12 = func.call @rb(%wi9) : (i64) -> i64
      %w12 = arith.constant 131076 : i64
      %a12 = func.call @t_expect_eq(%a11, %f12, %w12, %c12) : (i64, i64, i64, i64) -> i64
      %n13 = func.call @raw(%ps, %c3, %c1, %c4, %c0, %c0, %c120) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %wi10 = arith.constant 0 : i64
      %f13 = func.call @rb(%wi10) : (i64) -> i64
      %w13 = arith.constant 60 : i64
      %c13 = arith.constant 13 : i64
      %a13 = func.call @t_expect_eq(%a12, %n13, %w13, %c13) : (i64, i64, i64, i64) -> i64
      %c14 = arith.constant 14 : i64
      %a14 = func.call @t_expect_eq(%a13, %f13, %c2, %c14) : (i64, i64, i64, i64) -> i64
      %n15 = func.call @raw(%ps, %c3, %c1, %c6, %c0, %c0, %c120) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c15 = arith.constant 15 : i64
      %a15 = func.call @t_expect_eq(%a14, %n15, %einval, %c15) : (i64, i64, i64, i64) -> i64
      // Readings: vdd_cpu 900 mV, fan0 2400 RPM, outdoor -12500 m°C.
      %e16 = llvm.call @scmi_sensor_read(%c2, %rd) : (i64, !llvm.ptr) -> i64
      %v16 = layout.load %rd, @scmi_sensor_reading::@value : !llvm.ptr -> i64
      %a16 = func.call @t_expect_eq(%a15, %e16, %c0, %c16) : (i64, i64, i64, i64) -> i64
      %n900 = arith.constant 900 : i64
      %c17 = arith.constant 17 : i64
      %a17 = func.call @t_expect_eq(%a16, %v16, %n900, %c17) : (i64, i64, i64, i64) -> i64
      %e18 = llvm.call @scmi_sensor_read(%c4, %rd) : (i64, !llvm.ptr) -> i64
      %v18 = layout.load %rd, @scmi_sensor_reading::@value : !llvm.ptr -> i64
      %n2400 = arith.constant 2400 : i64
      %c18 = arith.constant 18 : i64
      %a18 = func.call @t_expect_eq(%a17, %v18, %n2400, %c18) : (i64, i64, i64, i64) -> i64
      %e19 = llvm.call @scmi_sensor_read(%c5, %rd) : (i64, !llvm.ptr) -> i64
      %v19 = layout.load %rd, @scmi_sensor_reading::@value : !llvm.ptr -> i64
      %neg = arith.constant -12500 : i64
      %c19 = arith.constant 19 : i64
      %a19 = func.call @t_expect_eq(%a18, %v19, %neg, %c19) : (i64, i64, i64, i64) -> i64
      %ts19 = layout.load %rd, @scmi_sensor_reading::@timestamp : !llvm.ptr -> i64
      %c20 = arith.constant 20 : i64
      %a20 = func.call @t_expect_eq(%a19, %ts19, %c0, %c20) : (i64, i64, i64, i64) -> i64
      %e1819 = arith.ori %e18, %e19 : i64
      %c21 = arith.constant 21 : i64
      %a21 = func.call @t_expect_eq(%a20, %e1819, %c0, %c21) : (i64, i64, i64, i64) -> i64
      // soc_temp with timestamps (10^-6 s): in range, time advancing.
      %e22 = llvm.call @scmi_sensor_config_set(%c0, %c3) : (i64, i64) -> i64
      %c22 = arith.constant 22 : i64
      %a22 = func.call @t_expect_eq(%a21, %e22, %c0, %c22) : (i64, i64, i64, i64) -> i64
      %n23 = func.call @raw(%ps, %c9, %c1, %c0, %c0, %c0, %c4) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %wi11 = arith.constant 0 : i64
      %cfg = func.call @rb(%wi11) : (i64) -> i64
      %cfg3 = arith.andi %cfg, %c3 : i64
      %c23 = arith.constant 23 : i64
      %a23 = func.call @t_expect_eq(%a22, %cfg3, %c3, %c23) : (i64, i64, i64, i64) -> i64
      %e24 = llvm.call @scmi_sensor_read(%c0, %rd) : (i64, !llvm.ptr) -> i64
      %t1 = layout.load %rd, @scmi_sensor_reading::@timestamp : !llvm.ptr -> i64
      %v24 = layout.load %rd, @scmi_sensor_reading::@value : !llvm.ptr -> i64
      %lo = arith.constant 25000 : i64
      %hi = arith.constant 65000 : i64
      %ge = arith.cmpi sge, %v24, %lo : i64
      %le = arith.cmpi sle, %v24, %hi : i64
      %inr = arith.andi %ge, %le : i1
      %inr64 = arith.extui %inr : i1 to i64
      %c24 = arith.constant 24 : i64
      %a24 = func.call @t_expect_eq(%a23, %inr64, %c1, %c24) : (i64, i64, i64, i64) -> i64
      %ms2 = arith.constant 2000000 : i64
      %sl = llvm.call @sleep_ns(%ms2) : (i64) -> i1
      %e25 = llvm.call @scmi_sensor_read(%c0, %rd) : (i64, !llvm.ptr) -> i64
      %t2 = layout.load %rd, @scmi_sensor_reading::@timestamp : !llvm.ptr -> i64
      %pos = arith.cmpi sgt, %t1, %c0 : i64
      %adv = arith.cmpi ugt, %t2, %t1 : i64
      %tsok = arith.andi %pos, %adv : i1
      %e2425 = arith.ori %e24, %e25 : i64
      %tsg = arith.select %tsok, %e2425, %c1 : i64
      %c25 = arith.constant 25 : i64
      %a25 = func.call @t_expect_eq(%a24, %tsg, %c0, %c25) : (i64, i64, i64, i64) -> i64
      // A disabled sensor is not read (PROTOCOL_ERROR) until re-enabled.
      %e26 = llvm.call @scmi_sensor_config_set(%c2, %c0) : (i64, i64) -> i64
      %x26 = llvm.call @scmi_sensor_read(%c2, %rd) : (i64, !llvm.ptr) -> i64
      %c26 = arith.constant 26 : i64
      %a26 = func.call @t_expect_eq(%a25, %x26, %eproto, %c26) : (i64, i64, i64, i64) -> i64
      %e27 = llvm.call @scmi_sensor_config_set(%c2, %c1) : (i64, i64) -> i64
      %x27 = llvm.call @scmi_sensor_read(%c2, %rd) : (i64, !llvm.ptr) -> i64
      %e2627 = arith.ori %e26, %e27 : i64
      %x27b = arith.ori %x27, %e2627 : i64
      %c27 = arith.constant 27 : i64
      %a27 = func.call @t_expect_eq(%a26, %x27b, %c0, %c27) : (i64, i64, i64, i64) -> i64
      // Statuses: timestamps on a sensor without them, reserved config
      // bits, unknown sensor, asynchronous read of a synchronous sensor,
      // trip points on a sensor without any, a trip point id beyond the
      // sensor's, reserved notify bits, unknown sensor for notify.
      %x28 = llvm.call @scmi_sensor_config_set(%c2, %c3) : (i64, i64) -> i64
      %c28s = arith.constant 28 : i64
      %a28 = func.call @t_expect_eq(%a27, %x28, %eopnotsupp, %c28s) : (i64, i64, i64, i64) -> i64
      %x29 = llvm.call @scmi_sensor_config_set(%c0, %c5) : (i64, i64) -> i64
      %c29 = arith.constant 29 : i64
      %a29 = func.call @t_expect_eq(%a28, %x29, %einval, %c29) : (i64, i64, i64, i64) -> i64
      %x30 = llvm.call @scmi_sensor_read(%c9, %rd) : (i64, !llvm.ptr) -> i64
      %c30 = arith.constant 30 : i64
      %a30 = func.call @t_expect_eq(%a29, %x30, %enoent, %c30) : (i64, i64, i64, i64) -> i64
      %x31 = func.call @raw(%ps, %c6, %c2, %c0, %c1, %c0, %c16) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %c31 = arith.constant 31 : i64
      %a31 = func.call @t_expect_eq(%a30, %x31, %eopnotsupp, %c31) : (i64, i64, i64, i64) -> i64
      %x32 = llvm.call @scmi_sensor_trip_config(%c2, %c0, %c3, %c0) : (i64, i64, i64, i64) -> i64
      %c32 = arith.constant 32 : i64
      %a32 = func.call @t_expect_eq(%a31, %x32, %eopnotsupp, %c32) : (i64, i64, i64, i64) -> i64
      %x33 = llvm.call @scmi_sensor_trip_config(%c0, %c2, %c3, %c0) : (i64, i64, i64, i64) -> i64
      %c33 = arith.constant 33 : i64
      %a33 = func.call @t_expect_eq(%a32, %x33, %einval, %c33) : (i64, i64, i64, i64) -> i64
      %x34 = llvm.call @scmi_sensor_trip_notify(%c0, %c2) : (i64, i64) -> i64
      %c34 = arith.constant 34 : i64
      %a34 = func.call @t_expect_eq(%a33, %x34, %einval, %c34) : (i64, i64, i64, i64) -> i64
      %x35 = llvm.call @scmi_sensor_trip_notify(%c9, %c1) : (i64, i64) -> i64
      %c35 = arith.constant 35 : i64
      %a35 = func.call @t_expect_eq(%a34, %x35, %enoent, %c35) : (i64, i64, i64, i64) -> i64
      // Trip points: 45000 both directions, 60000 rising.
      func.call @settle() : () -> ()
      %l45 = arith.constant 45000 : i64
      %l60 = arith.constant 60000 : i64
      %e36 = llvm.call @scmi_sensor_trip_config(%c0, %c0, %c3, %l45) : (i64, i64, i64, i64) -> i64
      %e37 = llvm.call @scmi_sensor_trip_config(%c0, %c1, %c1, %l60) : (i64, i64, i64, i64) -> i64
      %e38 = llvm.call @scmi_sensor_trip_notify(%c0, %c1) : (i64, i64) -> i64
      %e3637 = arith.ori %e36, %e37 : i64
      %e363738 = arith.ori %e3637, %e38 : i64
      %c36 = arith.constant 36 : i64
      %a36 = func.call @t_expect_eq(%a35, %e363738, %c0, %c36) : (i64, i64, i64, i64) -> i64
      // Seen: bit 0 tp0 up, 1 tp0 down, 2 tp1 up; bit 3 anything else
      // (tp1 down, another sensor, a malformed event).
      %isz = layout.size @scmi_event_info
      %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %pl = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %span = arith.constant 4000000000 : i64
      %deadline = arith.addi %t0, %span : i64
      %c7m = arith.constant 7 : i64
      %seen = scf.while (%m = %c0) : (i64) -> i64 {
        %now = llvm.call @monotonic_ns() : () -> i64
        %early = arith.cmpi slt, %now, %deadline : i64
        %all = arith.andi %m, %c7m : i64
        %notall = arith.cmpi ne, %all, %c7m : i64
        %more = arith.andi %early, %notall : i1
        scf.condition(%more) %m : i64
      } do {
      ^bb0(%m2: i64):
        %w = arith.constant 100000000 : i64
        %got = llvm.call @scmi_event_wait(%out, %pl, %c16, %w) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %have = arith.cmpi eq, %got, %c1 : i64
        %m3 = scf.if %have -> (i64) {
          %pr = layout.load %out, @scmi_event_info::@proto : !llvm.ptr -> i64
          %mg = layout.load %out, @scmi_event_info::@msg : !llvm.ptr -> i64
          %ln = layout.load %out, @scmi_event_info::@len : !llvm.ptr -> i64
          %ag_i = arith.constant 0 : i64
          %ag = func.call @word(%pl, %ag_i) : (!llvm.ptr, i64) -> i64
          %sid_i = arith.constant 1 : i64
          %sid = func.call @word(%pl, %sid_i) : (!llvm.ptr, i64) -> i64
          %desc_i = arith.constant 2 : i64
          %desc = func.call @word(%pl, %desc_i) : (!llvm.ptr, i64) -> i64
          %k1 = arith.cmpi eq, %pr, %ps : i64
          %k2 = arith.cmpi eq, %mg, %c0 : i64
          %k3 = arith.cmpi eq, %ln, %c12 : i64
          %k4 = arith.cmpi eq, %ag, %c0 : i64
          %k5 = arith.cmpi eq, %sid, %c0 : i64
          %k12 = arith.andi %k1, %k2 : i1
          %k34 = arith.andi %k3, %k4 : i1
          %k1234 = arith.andi %k12, %k34 : i1
          %wellformed = arith.andi %k1234, %k5 : i1
          %up0 = arith.constant 65536 : i64
          %up1 = arith.constant 65537 : i64
          %isup0 = arith.cmpi eq, %desc, %up0 : i64
          %isdown0 = arith.cmpi eq, %desc, %c0 : i64
          %isup1 = arith.cmpi eq, %desc, %up1 : i64
          %b0 = arith.select %isup0, %c1, %c0 : i64
          %b1 = arith.select %isdown0, %c2, %b0 : i64
          %b2 = arith.select %isup1, %c4, %b1 : i64
          %known = arith.cmpi ne, %b2, %c0 : i64
          %good = arith.andi %known, %wellformed : i1
          %bit = arith.select %good, %b2, %c8 : i64
          %m4 = arith.ori %m2, %bit : i64
          scf.yield %m4 : i64
        } else {
          scf.yield %m2 : i64
        }
        scf.yield %m3 : i64
      }
      %c37 = arith.constant 37 : i64
      %a37 = func.call @t_expect_eq(%a36, %seen, %c7m, %c37) : (i64, i64, i64, i64) -> i64
      // Notifications off: once the in-flight ones are drained nothing
      // arrives for a full period.
      %e38b = llvm.call @scmi_sensor_trip_notify(%c0, %c0) : (i64, i64) -> i64
      %c38 = arith.constant 38 : i64
      %a38 = func.call @t_expect_eq(%a37, %e38b, %c0, %c38) : (i64, i64, i64, i64) -> i64
      func.call @settle() : () -> ()
      %period = arith.constant 1200000000 : i64
      %sl2 = llvm.call @sleep_ns(%period) : (i64) -> i1
      %q39 = llvm.call @scmi_event_pop(%out, %pl, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %c39 = arith.constant 39 : i64
      %a39 = func.call @t_expect_eq(%a38, %q39, %c0, %c39) : (i64, i64, i64, i64) -> i64
      %e40 = llvm.call @scmi_sensor_trip_config(%c0, %c0, %c0, %c0) : (i64, i64, i64, i64) -> i64
      %e41 = llvm.call @scmi_sensor_trip_config(%c0, %c1, %c0, %c0) : (i64, i64, i64, i64) -> i64
      %e42 = llvm.call @scmi_sensor_config_set(%c0, %c1) : (i64, i64) -> i64
      %e4041 = arith.ori %e40, %e41 : i64
      %e404142 = arith.ori %e4041, %e42 : i64
      %c40 = arith.constant 40 : i64
      %a40 = func.call @t_expect_eq(%a39, %e404142, %c0, %c40) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %a40, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_sensor : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %a40 : i64
    }
    return %r : i64
  }

  // Checks the next notification (within 1 s): protocol, message, n
  // payload words equal to w0..w3 (the first n).  Steps base .. base+4.
  func.func private @expect_ev(%acc: i64, %base: i64, %proto: i64, %msg: i64, %n: i64, %w0: i64, %w1: i64, %w2: i64, %w3: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %tmo = arith.constant 1000000000 : i64
    %isz = layout.size @scmi_event_info
    %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pl = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %got = llvm.call @scmi_event_wait(%out, %pl, %c16, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%acc, %got, %c1, %base) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %got, %c1 : i64
    %r = scf.if %ok -> (i64) {
      %pr = layout.load %out, @scmi_event_info::@proto : !llvm.ptr -> i64
      %t1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect_eq(%a0, %pr, %proto, %t1) : (i64, i64, i64, i64) -> i64
      %mg = layout.load %out, @scmi_event_info::@msg : !llvm.ptr -> i64
      %t2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect_eq(%a1, %mg, %msg, %t2) : (i64, i64, i64, i64) -> i64
      %ln = layout.load %out, @scmi_event_info::@len : !llvm.ptr -> i64
      %want = arith.muli %n, %c4 : i64
      %t3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect_eq(%a2, %ln, %want, %t3) : (i64, i64, i64, i64) -> i64
      %ws = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %p1 = llvm.getelementptr %ws[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %ws[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %ws[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %w0, %ws : i64, !llvm.ptr
      llvm.store %w1, %p1 : i64, !llvm.ptr
      llvm.store %w2, %p2 : i64, !llvm.ptr
      llvm.store %w3, %p3 : i64, !llvm.ptr
      %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %v = func.call @word(%pl, %i) : (!llvm.ptr, i64) -> i64
        %wp = llvm.getelementptr %ws[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %w = llvm.load %wp : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %v, %w : i64
        %x = arith.extui %ne : i1 to i64
        %b1 = arith.addi %b, %x : i64
        scf.yield %b1 : i64
      }
      %t4 = arith.addi %base, %c4 : i64
      %a4 = func.call @t_expect_eq(%a3, %bad, %c0, %t4) : (i64, i64, i64, i64) -> i64
      scf.yield %a4 : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  // No notification arrives within 200 ms.
  func.func private @expect_quiet(%acc: i64, %step: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %tmo = arith.constant 200000000 : i64
    %isz = layout.size @scmi_event_info
    %out = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pl = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %got = llvm.call @scmi_event_wait(%out, %pl, %c16, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r = func.call @t_expect_eq(%acc, %got, %c0, %step) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }


  // Clock protocol (0x14): attributes, paged discrete rates and a segment, rate set with rounding, a restricted clock, enable/disable, and CLOCK_RATE_CHANGED for the platform's change of cpu_clk (none for the agent's own CLOCK_RATE_SET).
  func.func @test_scmi_clock() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %b = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %seg = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @settle() : () -> ()
      %t1 = arith.constant 20 : i64
      %t2 = llvm.call @scmi_advertised(%t1) : (i64) -> i1
      %t3 = arith.extui %t2 : i1 to i64
      %t4 = arith.constant 1 : i64
      %t5 = arith.constant 1 : i64
      %t6 = func.call @t_expect_eq(%c0, %t3, %t4, %t5) : (i64, i64, i64, i64) -> i64
      %t7 = arith.constant 20 : i64
      %t8 = llvm.call @scmi_protocol_version(%t7) : (i64) -> i64
      %t9 = arith.constant 196608 : i64
      %t10 = arith.constant 2 : i64
      %t11 = func.call @t_expect_eq(%t6, %t8, %t9, %t10) : (i64, i64, i64, i64) -> i64
      %t12 = arith.constant 20 : i64
      %t13 = llvm.call @scmi_proto_attributes(%t12) : (i64) -> i64
      %t14 = arith.constant 3 : i64
      %t15 = arith.constant 3 : i64
      %t16 = func.call @t_expect_eq(%t11, %t13, %t14, %t15) : (i64, i64, i64, i64) -> i64
      %t17 = arith.constant 20 : i64
      %t18 = arith.constant 0 : i64
      %t19 = arith.constant 120 : i64
      %t20 = llvm.call @scmi_domain_attributes(%t17, %t18, %b, %t19) : (i64, i64, !llvm.ptr, i64) -> i64
      %t21 = arith.constant 24 : i64
      %t22 = arith.constant 4 : i64
      %t23 = func.call @t_expect_eq(%t16, %t20, %t21, %t22) : (i64, i64, i64, i64) -> i64
      %t24 = arith.constant 0 : i64
      %t25 = llvm.getelementptr %b[%t24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t26 = llvm.load %t25 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t27 = arith.extui %t26 : i32 to i64
      %t28 = arith.constant 2147483651 : i64
      %t29 = arith.constant 5 : i64
      %t30 = func.call @t_expect_eq(%t23, %t27, %t28, %t29) : (i64, i64, i64, i64) -> i64
      %t31 = arith.constant 4 : i64
      %t32 = llvm.getelementptr %b[%t31] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t33 = llvm.mlir.addressof @s_cpu_clk : !llvm.ptr
      %t34 = arith.constant 8 : i64
      %t35 = func.call @t_memeq(%t32, %t33, %t34) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %t36 = arith.extui %t35 : i1 to i64
      %t37 = arith.constant 1 : i64
      %t38 = arith.constant 6 : i64
      %t39 = func.call @t_expect_eq(%t30, %t36, %t37, %t38) : (i64, i64, i64, i64) -> i64
      %t40 = arith.constant 20 : i64
      %t41 = arith.constant 2 : i64
      %t42 = arith.constant 32 : i64
      %t43 = llvm.call @scmi_describe(%t40, %t41, %b, %t42, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t44 = arith.constant 20 : i64
      %t45 = arith.constant 7 : i64
      %t46 = func.call @t_expect_eq(%t39, %t43, %t44, %t45) : (i64, i64, i64, i64) -> i64
      %t47 = arith.constant 0 : i64
      %t48 = llvm.getelementptr %seg[%t47] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t49 = llvm.load %t48 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t50 = arith.constant 0 : i64
      %t51 = arith.constant 8 : i64
      %t52 = func.call @t_expect_eq(%t46, %t49, %t50, %t51) : (i64, i64, i64, i64) -> i64
      %t53 = arith.constant 0 : i64
      %t54 = llvm.getelementptr %b[%t53] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t55 = llvm.load %t54 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t56 = arith.constant 100000000 : i64
      %t57 = arith.constant 9 : i64
      %t58 = func.call @t_expect_eq(%t52, %t55, %t56, %t57) : (i64, i64, i64, i64) -> i64
      %t59 = arith.constant 152 : i64
      %t60 = llvm.getelementptr %b[%t59] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t61 = llvm.load %t60 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t62 = arith.constant 2000000000 : i64
      %t63 = arith.constant 10 : i64
      %t64 = func.call @t_expect_eq(%t58, %t61, %t62, %t63) : (i64, i64, i64, i64) -> i64
      %t65 = arith.constant 20 : i64
      %t66 = arith.constant 1 : i64
      %t67 = arith.constant 32 : i64
      %t68 = llvm.call @scmi_describe(%t65, %t66, %b, %t67, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t69 = arith.constant 3 : i64
      %t70 = arith.constant 11 : i64
      %t71 = func.call @t_expect_eq(%t64, %t68, %t69, %t70) : (i64, i64, i64, i64) -> i64
      %t72 = arith.constant 0 : i64
      %t73 = llvm.getelementptr %seg[%t72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t74 = llvm.load %t73 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t75 = arith.constant 1 : i64
      %t76 = arith.constant 12 : i64
      %t77 = func.call @t_expect_eq(%t71, %t74, %t75, %t76) : (i64, i64, i64, i64) -> i64
      %t78 = arith.constant 0 : i64
      %t79 = llvm.getelementptr %b[%t78] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t80 = llvm.load %t79 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t81 = arith.constant 1000000 : i64
      %t82 = arith.constant 13 : i64
      %t83 = func.call @t_expect_eq(%t77, %t80, %t81, %t82) : (i64, i64, i64, i64) -> i64
      %t84 = arith.constant 8 : i64
      %t85 = llvm.getelementptr %b[%t84] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t86 = llvm.load %t85 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t87 = arith.constant 100000000 : i64
      %t88 = arith.constant 14 : i64
      %t89 = func.call @t_expect_eq(%t83, %t86, %t87, %t88) : (i64, i64, i64, i64) -> i64
      %t90 = arith.constant 16 : i64
      %t91 = llvm.getelementptr %b[%t90] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t92 = llvm.load %t91 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t93 = arith.constant 1000000 : i64
      %t94 = arith.constant 15 : i64
      %t95 = func.call @t_expect_eq(%t89, %t92, %t93, %t94) : (i64, i64, i64, i64) -> i64
      %t96 = arith.constant 1 : i64
      %t97 = llvm.call @scmi_clock_rate_get(%t96) : (i64) -> i64
      %t98 = arith.constant 48000000 : i64
      %t99 = arith.constant 16 : i64
      %t100 = func.call @t_expect_eq(%t95, %t97, %t98, %t99) : (i64, i64, i64, i64) -> i64
      %t101 = arith.constant 1 : i64
      %t102 = arith.constant 48500000 : i64
      %t103 = arith.constant 1 : i64
      %t104 = llvm.call @scmi_clock_rate_set(%t101, %t102, %t103) : (i64, i64, i64) -> i64
      %t105 = arith.constant 0 : i64
      %t106 = arith.constant 17 : i64
      %t107 = func.call @t_expect_eq(%t100, %t104, %t105, %t106) : (i64, i64, i64, i64) -> i64
      %t108 = arith.constant 1 : i64
      %t109 = llvm.call @scmi_clock_rate_get(%t108) : (i64) -> i64
      %t110 = arith.constant 49000000 : i64
      %t111 = arith.constant 18 : i64
      %t112 = func.call @t_expect_eq(%t107, %t109, %t110, %t111) : (i64, i64, i64, i64) -> i64
      %t113 = arith.constant 1 : i64
      %t114 = arith.constant 48500000 : i64
      %t115 = arith.constant 0 : i64
      %t116 = llvm.call @scmi_clock_rate_set(%t113, %t114, %t115) : (i64, i64, i64) -> i64
      %t117 = arith.constant 0 : i64
      %t118 = arith.constant 19 : i64
      %t119 = func.call @t_expect_eq(%t112, %t116, %t117, %t118) : (i64, i64, i64, i64) -> i64
      %t120 = arith.constant 1 : i64
      %t121 = llvm.call @scmi_clock_rate_get(%t120) : (i64) -> i64
      %t122 = arith.constant 48000000 : i64
      %t123 = arith.constant 20 : i64
      %t124 = func.call @t_expect_eq(%t119, %t121, %t122, %t123) : (i64, i64, i64, i64) -> i64
      %t125 = arith.constant 1 : i64
      %t126 = arith.constant 200000000 : i64
      %t127 = arith.constant 2 : i64
      %t128 = llvm.call @scmi_clock_rate_set(%t125, %t126, %t127) : (i64, i64, i64) -> i64
      %t129 = arith.constant 0 : i64
      %t130 = arith.constant 21 : i64
      %t131 = func.call @t_expect_eq(%t124, %t128, %t129, %t130) : (i64, i64, i64, i64) -> i64
      %t132 = arith.constant 1 : i64
      %t133 = llvm.call @scmi_clock_rate_get(%t132) : (i64) -> i64
      %t134 = arith.constant 100000000 : i64
      %t135 = arith.constant 22 : i64
      %t136 = func.call @t_expect_eq(%t131, %t133, %t134, %t135) : (i64, i64, i64, i64) -> i64
      %t137 = arith.constant 1 : i64
      %t138 = arith.constant 48000000 : i64
      %t139 = arith.constant 0 : i64
      %t140 = llvm.call @scmi_clock_rate_set(%t137, %t138, %t139) : (i64, i64, i64) -> i64
      %t141 = arith.constant 0 : i64
      %t142 = arith.constant 23 : i64
      %t143 = func.call @t_expect_eq(%t136, %t140, %t141, %t142) : (i64, i64, i64, i64) -> i64
      %t144 = arith.constant 0 : i64
      %t145 = arith.constant 800000000 : i64
      %t146 = arith.constant 0 : i64
      %t147 = llvm.call @scmi_clock_rate_set(%t144, %t145, %t146) : (i64, i64, i64) -> i64
      %t148 = arith.constant -13 : i64
      %t149 = arith.constant 24 : i64
      %t150 = func.call @t_expect_eq(%t143, %t147, %t148, %t149) : (i64, i64, i64, i64) -> i64
      %t151 = arith.constant 2 : i64
      %t152 = arith.constant 150000000 : i64
      %t153 = arith.constant 3 : i64
      %t154 = llvm.call @scmi_clock_rate_set(%t151, %t152, %t153) : (i64, i64, i64) -> i64
      %t155 = arith.constant -22 : i64
      %t156 = arith.constant 25 : i64
      %t157 = func.call @t_expect_eq(%t150, %t154, %t155, %t156) : (i64, i64, i64, i64) -> i64
      %t158 = arith.constant 1 : i64
      %t159 = arith.constant 0 : i64
      %t160 = llvm.call @scmi_clock_enable(%t158, %t159) : (i64, i64) -> i64
      %t161 = arith.constant 0 : i64
      %t162 = arith.constant 26 : i64
      %t163 = func.call @t_expect_eq(%t157, %t160, %t161, %t162) : (i64, i64, i64, i64) -> i64
      %t164 = arith.constant 1 : i64
      %t165 = llvm.call @scmi_clock_config_get(%t164) : (i64) -> i64
      %t166 = arith.constant 0 : i64
      %t167 = arith.constant 27 : i64
      %t168 = func.call @t_expect_eq(%t163, %t165, %t166, %t167) : (i64, i64, i64, i64) -> i64
      %t169 = arith.constant 1 : i64
      %t170 = arith.constant 1 : i64
      %t171 = llvm.call @scmi_clock_enable(%t169, %t170) : (i64, i64) -> i64
      %t172 = arith.constant 0 : i64
      %t173 = arith.constant 28 : i64
      %t174 = func.call @t_expect_eq(%t168, %t171, %t172, %t173) : (i64, i64, i64, i64) -> i64
      %t175 = arith.constant 1 : i64
      %t176 = llvm.call @scmi_clock_config_get(%t175) : (i64) -> i64
      %t177 = arith.constant 1 : i64
      %t178 = arith.constant 29 : i64
      %t179 = func.call @t_expect_eq(%t174, %t176, %t177, %t178) : (i64, i64, i64, i64) -> i64
      %t180 = arith.constant 2 : i64
      %t181 = arith.constant 1 : i64
      %t182 = llvm.call @scmi_clock_notify(%t180, %t181) : (i64, i64) -> i64
      %t183 = arith.constant -95 : i64
      %t184 = arith.constant 30 : i64
      %t185 = func.call @t_expect_eq(%t179, %t182, %t183, %t184) : (i64, i64, i64, i64) -> i64
      %t186 = arith.constant 0 : i64
      %t187 = arith.constant 1 : i64
      %t188 = llvm.call @scmi_clock_notify(%t186, %t187) : (i64, i64) -> i64
      %t189 = arith.constant 0 : i64
      %t190 = arith.constant 31 : i64
      %t191 = func.call @t_expect_eq(%t185, %t188, %t189, %t190) : (i64, i64, i64, i64) -> i64
      %t192 = arith.constant 1 : i64
      %t193 = arith.constant 1 : i64
      %t194 = llvm.call @scmi_clock_notify(%t192, %t193) : (i64, i64) -> i64
      %t195 = arith.constant 0 : i64
      %t196 = arith.constant 32 : i64
      %t197 = func.call @t_expect_eq(%t191, %t194, %t195, %t196) : (i64, i64, i64, i64) -> i64
      %t198 = arith.constant 0 : i64
      %t199 = arith.constant 400 : i64
      %t200 = llvm.call @scmi_perf_level_set(%t198, %t199) : (i64, i64) -> i64
      %t201 = arith.constant 0 : i64
      %t202 = arith.constant 33 : i64
      %t203 = func.call @t_expect_eq(%t197, %t200, %t201, %t202) : (i64, i64, i64, i64) -> i64
      %t204 = arith.constant 0 : i64
      %t205 = arith.constant 0 : i64
      %t206 = arith.constant 1600000000 : i64
      %t207 = arith.constant 0 : i64
      %t208 = arith.constant 0 : i64
      %t210 = arith.constant 34 : i64
      %t211 = arith.constant 20 : i64
      %t212 = arith.constant 0 : i64
      %t213 = arith.constant 4 : i64
      %t209 = func.call @expect_ev(%t203, %t210, %t211, %t212, %t213, %t204, %t205, %t206, %t207) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t214 = arith.constant 0 : i64
      %t215 = llvm.call @scmi_clock_rate_get(%t214) : (i64) -> i64
      %t216 = arith.constant 1600000000 : i64
      %t217 = arith.constant 41 : i64
      %t218 = func.call @t_expect_eq(%t209, %t215, %t216, %t217) : (i64, i64, i64, i64) -> i64
      %t219 = arith.constant 0 : i64
      %t220 = arith.constant 300 : i64
      %t221 = llvm.call @scmi_perf_level_set(%t219, %t220) : (i64, i64) -> i64
      %t222 = arith.constant 0 : i64
      %t223 = arith.constant 42 : i64
      %t224 = func.call @t_expect_eq(%t218, %t221, %t222, %t223) : (i64, i64, i64, i64) -> i64
      %t225 = arith.constant 0 : i64
      %t226 = arith.constant 0 : i64
      %t227 = arith.constant 1200000000 : i64
      %t228 = arith.constant 0 : i64
      %t229 = arith.constant 0 : i64
      %t231 = arith.constant 43 : i64
      %t232 = arith.constant 20 : i64
      %t233 = arith.constant 0 : i64
      %t234 = arith.constant 4 : i64
      %t230 = func.call @expect_ev(%t224, %t231, %t232, %t233, %t234, %t225, %t226, %t227, %t228) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t235 = arith.constant 1 : i64
      %t236 = arith.constant 50000000 : i64
      %t237 = arith.constant 0 : i64
      %t238 = llvm.call @scmi_clock_rate_set(%t235, %t236, %t237) : (i64, i64, i64) -> i64
      %t239 = arith.constant 0 : i64
      %t240 = arith.constant 50 : i64
      %t241 = func.call @t_expect_eq(%t230, %t238, %t239, %t240) : (i64, i64, i64, i64) -> i64
      %t242 = arith.constant 51 : i64
      %t243 = func.call @expect_quiet(%t241, %t242) : (i64, i64) -> i64
      %t244 = arith.constant 1 : i64
      %t245 = arith.constant 48000000 : i64
      %t246 = arith.constant 0 : i64
      %t247 = llvm.call @scmi_clock_rate_set(%t244, %t245, %t246) : (i64, i64, i64) -> i64
      %t248 = arith.constant 0 : i64
      %t249 = arith.constant 52 : i64
      %t250 = func.call @t_expect_eq(%t243, %t247, %t248, %t249) : (i64, i64, i64, i64) -> i64
      %t251 = arith.constant 0 : i64
      %t252 = arith.constant 0 : i64
      %t253 = llvm.call @scmi_clock_notify(%t251, %t252) : (i64, i64) -> i64
      %t254 = arith.constant 0 : i64
      %t255 = arith.constant 53 : i64
      %t256 = func.call @t_expect_eq(%t250, %t253, %t254, %t255) : (i64, i64, i64, i64) -> i64
      %t257 = arith.constant 1 : i64
      %t258 = arith.constant 0 : i64
      %t259 = llvm.call @scmi_clock_notify(%t257, %t258) : (i64, i64) -> i64
      %t260 = arith.constant 0 : i64
      %t261 = arith.constant 54 : i64
      %t262 = func.call @t_expect_eq(%t256, %t259, %t260, %t261) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %t262, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_clock : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %t262 : i64
    }
    return %r : i64
  }

  // Performance protocol (0x13): attributes, two pages of levels, level and limits set / get with PERFORMANCE_LEVEL_CHANGED and PERFORMANCE_LIMITS_CHANGED, OUT_OF_RANGE, INVALID_PARAMETERS and DENIED.
  func.func @test_scmi_perf() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %b = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %seg = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @settle() : () -> ()
      %t1 = arith.constant 19 : i64
      %t2 = llvm.call @scmi_advertised(%t1) : (i64) -> i1
      %t3 = arith.extui %t2 : i1 to i64
      %t4 = arith.constant 1 : i64
      %t5 = arith.constant 1 : i64
      %t6 = func.call @t_expect_eq(%c0, %t3, %t4, %t5) : (i64, i64, i64, i64) -> i64
      %t7 = arith.constant 19 : i64
      %t8 = llvm.call @scmi_protocol_version(%t7) : (i64) -> i64
      %t9 = arith.constant 262144 : i64
      %t10 = arith.constant 2 : i64
      %t11 = func.call @t_expect_eq(%t6, %t8, %t9, %t10) : (i64, i64, i64, i64) -> i64
      %t12 = arith.constant 19 : i64
      %t13 = llvm.call @scmi_proto_attributes(%t12) : (i64) -> i64
      %t14 = arith.constant 65538 : i64
      %t15 = arith.constant 3 : i64
      %t16 = func.call @t_expect_eq(%t11, %t13, %t14, %t15) : (i64, i64, i64, i64) -> i64
      %t17 = arith.constant 19 : i64
      %t18 = arith.constant 0 : i64
      %t19 = arith.constant 120 : i64
      %t20 = llvm.call @scmi_domain_attributes(%t17, %t18, %b, %t19) : (i64, i64, !llvm.ptr, i64) -> i64
      %t21 = arith.constant 32 : i64
      %t22 = arith.constant 4 : i64
      %t23 = func.call @t_expect_eq(%t16, %t20, %t21, %t22) : (i64, i64, i64, i64) -> i64
      %t24 = arith.constant 0 : i64
      %t25 = llvm.getelementptr %b[%t24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t26 = llvm.load %t25 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t27 = arith.extui %t26 : i32 to i64
      %t28 = arith.constant 4026531840 : i64
      %t29 = arith.constant 5 : i64
      %t30 = func.call @t_expect_eq(%t23, %t27, %t28, %t29) : (i64, i64, i64, i64) -> i64
      %t31 = arith.constant 12 : i64
      %t32 = llvm.getelementptr %b[%t31] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t33 = llvm.load %t32 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t34 = arith.extui %t33 : i32 to i64
      %t35 = arith.constant 300 : i64
      %t36 = arith.constant 6 : i64
      %t37 = func.call @t_expect_eq(%t30, %t34, %t35, %t36) : (i64, i64, i64, i64) -> i64
      %t38 = arith.constant 16 : i64
      %t39 = llvm.getelementptr %b[%t38] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t40 = llvm.mlir.addressof @s_cpu : !llvm.ptr
      %t41 = arith.constant 4 : i64
      %t42 = func.call @t_memeq(%t39, %t40, %t41) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %t43 = arith.extui %t42 : i1 to i64
      %t44 = arith.constant 1 : i64
      %t45 = arith.constant 7 : i64
      %t46 = func.call @t_expect_eq(%t37, %t43, %t44, %t45) : (i64, i64, i64, i64) -> i64
      %t47 = arith.constant 19 : i64
      %t48 = arith.constant 1 : i64
      %t49 = arith.constant 120 : i64
      %t50 = llvm.call @scmi_domain_attributes(%t47, %t48, %b, %t49) : (i64, i64, !llvm.ptr, i64) -> i64
      %t51 = arith.constant 32 : i64
      %t52 = arith.constant 8 : i64
      %t53 = func.call @t_expect_eq(%t46, %t50, %t51, %t52) : (i64, i64, i64, i64) -> i64
      %t54 = arith.constant 0 : i64
      %t55 = llvm.getelementptr %b[%t54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t56 = llvm.load %t55 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t57 = arith.extui %t56 : i32 to i64
      %t58 = arith.constant 1879048192 : i64
      %t59 = arith.constant 9 : i64
      %t60 = func.call @t_expect_eq(%t53, %t57, %t58, %t59) : (i64, i64, i64, i64) -> i64
      %t61 = arith.constant 19 : i64
      %t62 = arith.constant 1 : i64
      %t63 = arith.constant 12 : i64
      %t64 = llvm.call @scmi_describe(%t61, %t62, %b, %t63, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t65 = arith.constant 8 : i64
      %t66 = arith.constant 10 : i64
      %t67 = func.call @t_expect_eq(%t60, %t64, %t65, %t66) : (i64, i64, i64, i64) -> i64
      %t68 = arith.constant 0 : i64
      %t69 = llvm.getelementptr %seg[%t68] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t70 = llvm.load %t69 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t71 = arith.constant 0 : i64
      %t72 = arith.constant 11 : i64
      %t73 = func.call @t_expect_eq(%t67, %t70, %t71, %t72) : (i64, i64, i64, i64) -> i64
      %t74 = arith.constant 140 : i64
      %t75 = llvm.getelementptr %b[%t74] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t76 = llvm.load %t75 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t77 = arith.extui %t76 : i32 to i64
      %t78 = arith.constant 800 : i64
      %t79 = arith.constant 12 : i64
      %t80 = func.call @t_expect_eq(%t73, %t77, %t78, %t79) : (i64, i64, i64, i64) -> i64
      %t81 = arith.constant 152 : i64
      %t82 = llvm.getelementptr %b[%t81] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t83 = llvm.load %t82 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t84 = arith.extui %t83 : i32 to i64
      %t85 = arith.constant 1600000 : i64
      %t86 = arith.constant 13 : i64
      %t87 = func.call @t_expect_eq(%t80, %t84, %t85, %t86) : (i64, i64, i64, i64) -> i64
      %t88 = arith.constant 156 : i64
      %t89 = llvm.getelementptr %b[%t88] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t90 = llvm.load %t89 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t91 = arith.extui %t90 : i32 to i64
      %t92 = arith.constant 7 : i64
      %t93 = arith.constant 14 : i64
      %t94 = func.call @t_expect_eq(%t87, %t91, %t92, %t93) : (i64, i64, i64, i64) -> i64
      %t95 = arith.constant 0 : i64
      %t96 = llvm.call @scmi_perf_level_get(%t95) : (i64) -> i64
      %t97 = arith.constant 300 : i64
      %t98 = arith.constant 15 : i64
      %t99 = func.call @t_expect_eq(%t94, %t96, %t97, %t98) : (i64, i64, i64, i64) -> i64
      %t100 = arith.constant 0 : i64
      %t101 = arith.constant 1 : i64
      %t102 = arith.constant 1 : i64
      %t103 = llvm.call @scmi_perf_notify(%t100, %t101, %t102) : (i64, i64, i64) -> i64
      %t104 = arith.constant 0 : i64
      %t105 = arith.constant 16 : i64
      %t106 = func.call @t_expect_eq(%t99, %t103, %t104, %t105) : (i64, i64, i64, i64) -> i64
      %t107 = arith.constant 0 : i64
      %t108 = arith.constant 0 : i64
      %t109 = arith.constant 1 : i64
      %t110 = llvm.call @scmi_perf_notify(%t107, %t108, %t109) : (i64, i64, i64) -> i64
      %t111 = arith.constant 0 : i64
      %t112 = arith.constant 17 : i64
      %t113 = func.call @t_expect_eq(%t106, %t110, %t111, %t112) : (i64, i64, i64, i64) -> i64
      %t114 = arith.constant 0 : i64
      %t115 = arith.constant 200 : i64
      %t116 = llvm.call @scmi_perf_level_set(%t114, %t115) : (i64, i64) -> i64
      %t117 = arith.constant 0 : i64
      %t118 = arith.constant 18 : i64
      %t119 = func.call @t_expect_eq(%t113, %t116, %t117, %t118) : (i64, i64, i64, i64) -> i64
      %t120 = arith.constant 1 : i64
      %t121 = arith.constant 0 : i64
      %t122 = arith.constant 200 : i64
      %t123 = arith.constant 0 : i64
      %t125 = arith.constant 19 : i64
      %t126 = arith.constant 19 : i64
      %t127 = arith.constant 1 : i64
      %t128 = arith.constant 3 : i64
      %t124 = func.call @expect_ev(%t119, %t125, %t126, %t127, %t128, %t120, %t121, %t122, %t123) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t129 = arith.constant 0 : i64
      %t130 = arith.constant 300 : i64
      %t131 = arith.constant 200 : i64
      %t132 = llvm.call @scmi_perf_limits_set(%t129, %t130, %t131) : (i64, i64, i64) -> i64
      %t133 = arith.constant 0 : i64
      %t134 = arith.constant 26 : i64
      %t135 = func.call @t_expect_eq(%t124, %t132, %t133, %t134) : (i64, i64, i64, i64) -> i64
      %t136 = arith.constant 1 : i64
      %t137 = arith.constant 0 : i64
      %t138 = arith.constant 300 : i64
      %t139 = arith.constant 200 : i64
      %t140 = arith.constant 0 : i64
      %t142 = arith.constant 27 : i64
      %t143 = arith.constant 19 : i64
      %t144 = arith.constant 0 : i64
      %t145 = arith.constant 4 : i64
      %t141 = func.call @expect_ev(%t135, %t142, %t143, %t144, %t145, %t136, %t137, %t138, %t139) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t146 = arith.constant 0 : i64
      %t147 = llvm.call @scmi_perf_limits_get(%t146, %b) : (i64, !llvm.ptr) -> i64
      %t148 = arith.constant 0 : i64
      %t149 = arith.constant 34 : i64
      %t150 = func.call @t_expect_eq(%t141, %t147, %t148, %t149) : (i64, i64, i64, i64) -> i64
      %t151 = arith.constant 0 : i64
      %t152 = llvm.getelementptr %b[%t151] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t153 = llvm.load %t152 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t154 = arith.extui %t153 : i32 to i64
      %t155 = arith.constant 300 : i64
      %t156 = arith.constant 35 : i64
      %t157 = func.call @t_expect_eq(%t150, %t154, %t155, %t156) : (i64, i64, i64, i64) -> i64
      %t158 = arith.constant 4 : i64
      %t159 = llvm.getelementptr %b[%t158] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t160 = llvm.load %t159 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t161 = arith.extui %t160 : i32 to i64
      %t162 = arith.constant 200 : i64
      %t163 = arith.constant 36 : i64
      %t164 = func.call @t_expect_eq(%t157, %t161, %t162, %t163) : (i64, i64, i64, i64) -> i64
      %t165 = arith.constant 0 : i64
      %t166 = arith.constant 400 : i64
      %t167 = llvm.call @scmi_perf_level_set(%t165, %t166) : (i64, i64) -> i64
      %t168 = arith.constant -34 : i64
      %t169 = arith.constant 37 : i64
      %t170 = func.call @t_expect_eq(%t164, %t167, %t168, %t169) : (i64, i64, i64, i64) -> i64
      %t171 = arith.constant 0 : i64
      %t172 = arith.constant 250 : i64
      %t173 = llvm.call @scmi_perf_level_set(%t171, %t172) : (i64, i64) -> i64
      %t174 = arith.constant -22 : i64
      %t175 = arith.constant 38 : i64
      %t176 = func.call @t_expect_eq(%t170, %t173, %t174, %t175) : (i64, i64, i64, i64) -> i64
      %t177 = arith.constant 1 : i64
      %t178 = arith.constant 800 : i64
      %t179 = arith.constant 100 : i64
      %t180 = llvm.call @scmi_perf_limits_set(%t177, %t178, %t179) : (i64, i64, i64) -> i64
      %t181 = arith.constant -13 : i64
      %t182 = arith.constant 39 : i64
      %t183 = func.call @t_expect_eq(%t176, %t180, %t181, %t182) : (i64, i64, i64, i64) -> i64
      %t184 = arith.constant 0 : i64
      %t185 = arith.constant 0 : i64
      %t186 = arith.constant 0 : i64
      %t187 = llvm.call @scmi_perf_limits_set(%t184, %t185, %t186) : (i64, i64, i64) -> i64
      %t188 = arith.constant -34 : i64
      %t189 = arith.constant 40 : i64
      %t190 = func.call @t_expect_eq(%t183, %t187, %t188, %t189) : (i64, i64, i64, i64) -> i64
      %t191 = arith.constant 0 : i64
      %t192 = arith.constant 400 : i64
      %t193 = arith.constant 100 : i64
      %t194 = llvm.call @scmi_perf_limits_set(%t191, %t192, %t193) : (i64, i64, i64) -> i64
      %t195 = arith.constant 0 : i64
      %t196 = arith.constant 41 : i64
      %t197 = func.call @t_expect_eq(%t190, %t194, %t195, %t196) : (i64, i64, i64, i64) -> i64
      %t198 = arith.constant 1 : i64
      %t199 = arith.constant 0 : i64
      %t200 = arith.constant 400 : i64
      %t201 = arith.constant 100 : i64
      %t202 = arith.constant 0 : i64
      %t204 = arith.constant 42 : i64
      %t205 = arith.constant 19 : i64
      %t206 = arith.constant 0 : i64
      %t207 = arith.constant 4 : i64
      %t203 = func.call @expect_ev(%t197, %t204, %t205, %t206, %t207, %t198, %t199, %t200, %t201) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t208 = arith.constant 0 : i64
      %t209 = arith.constant 300 : i64
      %t210 = llvm.call @scmi_perf_level_set(%t208, %t209) : (i64, i64) -> i64
      %t211 = arith.constant 0 : i64
      %t212 = arith.constant 49 : i64
      %t213 = func.call @t_expect_eq(%t203, %t210, %t211, %t212) : (i64, i64, i64, i64) -> i64
      %t214 = arith.constant 1 : i64
      %t215 = arith.constant 0 : i64
      %t216 = arith.constant 300 : i64
      %t217 = arith.constant 0 : i64
      %t219 = arith.constant 50 : i64
      %t220 = arith.constant 19 : i64
      %t221 = arith.constant 1 : i64
      %t222 = arith.constant 3 : i64
      %t218 = func.call @expect_ev(%t213, %t219, %t220, %t221, %t222, %t214, %t215, %t216, %t217) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t223 = arith.constant 0 : i64
      %t224 = arith.constant 1 : i64
      %t225 = arith.constant 0 : i64
      %t226 = llvm.call @scmi_perf_notify(%t223, %t224, %t225) : (i64, i64, i64) -> i64
      %t227 = arith.constant 0 : i64
      %t228 = arith.constant 57 : i64
      %t229 = func.call @t_expect_eq(%t218, %t226, %t227, %t228) : (i64, i64, i64, i64) -> i64
      %t230 = arith.constant 0 : i64
      %t231 = arith.constant 0 : i64
      %t232 = arith.constant 0 : i64
      %t233 = llvm.call @scmi_perf_notify(%t230, %t231, %t232) : (i64, i64, i64) -> i64
      %t234 = arith.constant 0 : i64
      %t235 = arith.constant 58 : i64
      %t236 = func.call @t_expect_eq(%t229, %t233, %t234, %t235) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %t236, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_perf : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %t236 : i64
    }
    return %r : i64
  }

  // Reset protocol (0x16): attributes, autonomous and explicit resets with RESET_ISSUED, DENIED, async NOT_SUPPORTED and a bad reset state.
  func.func @test_scmi_reset() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %b = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %seg = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @settle() : () -> ()
      %t1 = arith.constant 22 : i64
      %t2 = llvm.call @scmi_advertised(%t1) : (i64) -> i1
      %t3 = arith.extui %t2 : i1 to i64
      %t4 = arith.constant 1 : i64
      %t5 = arith.constant 1 : i64
      %t6 = func.call @t_expect_eq(%c0, %t3, %t4, %t5) : (i64, i64, i64, i64) -> i64
      %t7 = arith.constant 22 : i64
      %t8 = llvm.call @scmi_protocol_version(%t7) : (i64) -> i64
      %t9 = arith.constant 196609 : i64
      %t10 = arith.constant 2 : i64
      %t11 = func.call @t_expect_eq(%t6, %t8, %t9, %t10) : (i64, i64, i64, i64) -> i64
      %t12 = arith.constant 22 : i64
      %t13 = llvm.call @scmi_proto_attributes(%t12) : (i64) -> i64
      %t14 = arith.constant 3 : i64
      %t15 = arith.constant 3 : i64
      %t16 = func.call @t_expect_eq(%t11, %t13, %t14, %t15) : (i64, i64, i64, i64) -> i64
      %t17 = arith.constant 22 : i64
      %t18 = arith.constant 0 : i64
      %t19 = arith.constant 120 : i64
      %t20 = llvm.call @scmi_domain_attributes(%t17, %t18, %b, %t19) : (i64, i64, !llvm.ptr, i64) -> i64
      %t21 = arith.constant 24 : i64
      %t22 = arith.constant 4 : i64
      %t23 = func.call @t_expect_eq(%t16, %t20, %t21, %t22) : (i64, i64, i64, i64) -> i64
      %t24 = arith.constant 0 : i64
      %t25 = llvm.getelementptr %b[%t24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t26 = llvm.load %t25 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t27 = arith.extui %t26 : i32 to i64
      %t28 = arith.constant 1073741824 : i64
      %t29 = arith.constant 5 : i64
      %t30 = func.call @t_expect_eq(%t23, %t27, %t28, %t29) : (i64, i64, i64, i64) -> i64
      %t31 = arith.constant 4 : i64
      %t32 = llvm.getelementptr %b[%t31] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t33 = llvm.load %t32 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t34 = arith.extui %t33 : i32 to i64
      %t35 = arith.constant 100 : i64
      %t36 = arith.constant 6 : i64
      %t37 = func.call @t_expect_eq(%t30, %t34, %t35, %t36) : (i64, i64, i64, i64) -> i64
      %t38 = arith.constant 8 : i64
      %t39 = llvm.getelementptr %b[%t38] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t40 = llvm.mlir.addressof @s_eth0 : !llvm.ptr
      %t41 = arith.constant 5 : i64
      %t42 = func.call @t_memeq(%t39, %t40, %t41) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %t43 = arith.extui %t42 : i1 to i64
      %t44 = arith.constant 1 : i64
      %t45 = arith.constant 7 : i64
      %t46 = func.call @t_expect_eq(%t37, %t43, %t44, %t45) : (i64, i64, i64, i64) -> i64
      %t47 = arith.constant 22 : i64
      %t48 = arith.constant 2 : i64
      %t49 = arith.constant 120 : i64
      %t50 = llvm.call @scmi_domain_attributes(%t47, %t48, %b, %t49) : (i64, i64, !llvm.ptr, i64) -> i64
      %t51 = arith.constant 24 : i64
      %t52 = arith.constant 8 : i64
      %t53 = func.call @t_expect_eq(%t46, %t50, %t51, %t52) : (i64, i64, i64, i64) -> i64
      %t54 = arith.constant 0 : i64
      %t55 = llvm.getelementptr %b[%t54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t56 = llvm.load %t55 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t57 = arith.extui %t56 : i32 to i64
      %t58 = arith.constant 0 : i64
      %t59 = arith.constant 9 : i64
      %t60 = func.call @t_expect_eq(%t53, %t57, %t58, %t59) : (i64, i64, i64, i64) -> i64
      %t61 = arith.constant 4 : i64
      %t62 = llvm.getelementptr %b[%t61] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t63 = llvm.load %t62 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t64 = arith.extui %t63 : i32 to i64
      %t65 = arith.constant 4294967295 : i64
      %t66 = arith.constant 10 : i64
      %t67 = func.call @t_expect_eq(%t60, %t64, %t65, %t66) : (i64, i64, i64, i64) -> i64
      %t68 = arith.constant 2 : i64
      %t69 = arith.constant 1 : i64
      %t70 = llvm.call @scmi_reset_notify(%t68, %t69) : (i64, i64) -> i64
      %t71 = arith.constant -95 : i64
      %t72 = arith.constant 11 : i64
      %t73 = func.call @t_expect_eq(%t67, %t70, %t71, %t72) : (i64, i64, i64, i64) -> i64
      %t74 = arith.constant 0 : i64
      %t75 = arith.constant 1 : i64
      %t76 = llvm.call @scmi_reset_notify(%t74, %t75) : (i64, i64) -> i64
      %t77 = arith.constant 0 : i64
      %t78 = arith.constant 12 : i64
      %t79 = func.call @t_expect_eq(%t73, %t76, %t77, %t78) : (i64, i64, i64, i64) -> i64
      %t80 = arith.constant 0 : i64
      %t81 = arith.constant 1 : i64
      %t82 = arith.constant 0 : i64
      %t83 = llvm.call @scmi_reset(%t80, %t81, %t82) : (i64, i64, i64) -> i64
      %t84 = arith.constant 0 : i64
      %t85 = arith.constant 13 : i64
      %t86 = func.call @t_expect_eq(%t79, %t83, %t84, %t85) : (i64, i64, i64, i64) -> i64
      %t87 = arith.constant 1 : i64
      %t88 = arith.constant 0 : i64
      %t89 = arith.constant 0 : i64
      %t90 = arith.constant 0 : i64
      %t92 = arith.constant 14 : i64
      %t93 = arith.constant 22 : i64
      %t94 = arith.constant 0 : i64
      %t95 = arith.constant 3 : i64
      %t91 = func.call @expect_ev(%t86, %t92, %t93, %t94, %t95, %t87, %t88, %t89, %t90) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t96 = arith.constant 2 : i64
      %t97 = arith.constant 1 : i64
      %t98 = arith.constant 0 : i64
      %t99 = llvm.call @scmi_reset(%t96, %t97, %t98) : (i64, i64, i64) -> i64
      %t100 = arith.constant -13 : i64
      %t101 = arith.constant 21 : i64
      %t102 = func.call @t_expect_eq(%t91, %t99, %t100, %t101) : (i64, i64, i64, i64) -> i64
      %t103 = arith.constant 0 : i64
      %t104 = arith.constant 5 : i64
      %t105 = arith.constant 0 : i64
      %t106 = llvm.call @scmi_reset(%t103, %t104, %t105) : (i64, i64, i64) -> i64
      %t107 = arith.constant -95 : i64
      %t108 = arith.constant 22 : i64
      %t109 = func.call @t_expect_eq(%t102, %t106, %t107, %t108) : (i64, i64, i64, i64) -> i64
      %t110 = arith.constant 0 : i64
      %t111 = arith.constant 1 : i64
      %t112 = arith.constant 5 : i64
      %t113 = llvm.call @scmi_reset(%t110, %t111, %t112) : (i64, i64, i64) -> i64
      %t114 = arith.constant -22 : i64
      %t115 = arith.constant 23 : i64
      %t116 = func.call @t_expect_eq(%t109, %t113, %t114, %t115) : (i64, i64, i64, i64) -> i64
      %t117 = arith.constant 0 : i64
      %t118 = arith.constant 2 : i64
      %t119 = arith.constant 0 : i64
      %t120 = llvm.call @scmi_reset(%t117, %t118, %t119) : (i64, i64, i64) -> i64
      %t121 = arith.constant 0 : i64
      %t122 = arith.constant 24 : i64
      %t123 = func.call @t_expect_eq(%t116, %t120, %t121, %t122) : (i64, i64, i64, i64) -> i64
      %t124 = arith.constant 1 : i64
      %t125 = arith.constant 0 : i64
      %t126 = arith.constant 0 : i64
      %t127 = arith.constant 0 : i64
      %t129 = arith.constant 25 : i64
      %t130 = arith.constant 22 : i64
      %t131 = arith.constant 0 : i64
      %t132 = arith.constant 3 : i64
      %t128 = func.call @expect_ev(%t123, %t129, %t130, %t131, %t132, %t124, %t125, %t126, %t127) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t133 = arith.constant 0 : i64
      %t134 = arith.constant 0 : i64
      %t135 = arith.constant 0 : i64
      %t136 = llvm.call @scmi_reset(%t133, %t134, %t135) : (i64, i64, i64) -> i64
      %t137 = arith.constant 0 : i64
      %t138 = arith.constant 32 : i64
      %t139 = func.call @t_expect_eq(%t128, %t136, %t137, %t138) : (i64, i64, i64, i64) -> i64
      %t140 = arith.constant 33 : i64
      %t141 = func.call @expect_quiet(%t139, %t140) : (i64, i64) -> i64
      %t142 = arith.constant 0 : i64
      %t143 = arith.constant 0 : i64
      %t144 = llvm.call @scmi_reset_notify(%t142, %t143) : (i64, i64) -> i64
      %t145 = arith.constant 0 : i64
      %t146 = arith.constant 34 : i64
      %t147 = func.call @t_expect_eq(%t141, %t144, %t145, %t146) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %t147, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_reset : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %t147 : i64
    }
    return %r : i64
  }

  // Voltage protocol (0x17): attributes, discrete levels and a segment, level and mode set / get, unsupported levels and modes.
  func.func @test_scmi_voltage() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %b = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %seg = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @settle() : () -> ()
      %t1 = arith.constant 23 : i64
      %t2 = llvm.call @scmi_advertised(%t1) : (i64) -> i1
      %t3 = arith.extui %t2 : i1 to i64
      %t4 = arith.constant 1 : i64
      %t5 = arith.constant 1 : i64
      %t6 = func.call @t_expect_eq(%c0, %t3, %t4, %t5) : (i64, i64, i64, i64) -> i64
      %t7 = arith.constant 23 : i64
      %t8 = llvm.call @scmi_protocol_version(%t7) : (i64) -> i64
      %t9 = arith.constant 131073 : i64
      %t10 = arith.constant 2 : i64
      %t11 = func.call @t_expect_eq(%t6, %t8, %t9, %t10) : (i64, i64, i64, i64) -> i64
      %t12 = arith.constant 23 : i64
      %t13 = llvm.call @scmi_proto_attributes(%t12) : (i64) -> i64
      %t14 = arith.constant 2 : i64
      %t15 = arith.constant 3 : i64
      %t16 = func.call @t_expect_eq(%t11, %t13, %t14, %t15) : (i64, i64, i64, i64) -> i64
      %t17 = arith.constant 23 : i64
      %t18 = arith.constant 0 : i64
      %t19 = arith.constant 120 : i64
      %t20 = llvm.call @scmi_domain_attributes(%t17, %t18, %b, %t19) : (i64, i64, !llvm.ptr, i64) -> i64
      %t21 = arith.constant 20 : i64
      %t22 = arith.constant 4 : i64
      %t23 = func.call @t_expect_eq(%t16, %t20, %t21, %t22) : (i64, i64, i64, i64) -> i64
      %t24 = arith.constant 0 : i64
      %t25 = llvm.getelementptr %b[%t24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t26 = llvm.load %t25 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t27 = arith.extui %t26 : i32 to i64
      %t28 = arith.constant 0 : i64
      %t29 = arith.constant 5 : i64
      %t30 = func.call @t_expect_eq(%t23, %t27, %t28, %t29) : (i64, i64, i64, i64) -> i64
      %t31 = arith.constant 4 : i64
      %t32 = llvm.getelementptr %b[%t31] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t33 = llvm.mlir.addressof @s_vdd_cpu : !llvm.ptr
      %t34 = arith.constant 8 : i64
      %t35 = func.call @t_memeq(%t32, %t33, %t34) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %t36 = arith.extui %t35 : i1 to i64
      %t37 = arith.constant 1 : i64
      %t38 = arith.constant 6 : i64
      %t39 = func.call @t_expect_eq(%t30, %t36, %t37, %t38) : (i64, i64, i64, i64) -> i64
      %t40 = arith.constant 23 : i64
      %t41 = arith.constant 0 : i64
      %t42 = arith.constant 64 : i64
      %t43 = llvm.call @scmi_describe(%t40, %t41, %b, %t42, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t44 = arith.constant 5 : i64
      %t45 = arith.constant 7 : i64
      %t46 = func.call @t_expect_eq(%t39, %t43, %t44, %t45) : (i64, i64, i64, i64) -> i64
      %t47 = arith.constant 0 : i64
      %t48 = llvm.getelementptr %seg[%t47] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t49 = llvm.load %t48 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t50 = arith.constant 0 : i64
      %t51 = arith.constant 8 : i64
      %t52 = func.call @t_expect_eq(%t46, %t49, %t50, %t51) : (i64, i64, i64, i64) -> i64
      %t53 = arith.constant 16 : i64
      %t54 = llvm.getelementptr %b[%t53] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t55 = llvm.load %t54 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t56 = arith.extsi %t55 : i32 to i64
      %t57 = arith.constant 1000000 : i64
      %t58 = arith.constant 9 : i64
      %t59 = func.call @t_expect_eq(%t52, %t56, %t57, %t58) : (i64, i64, i64, i64) -> i64
      %t60 = arith.constant 23 : i64
      %t61 = arith.constant 1 : i64
      %t62 = arith.constant 64 : i64
      %t63 = llvm.call @scmi_describe(%t60, %t61, %b, %t62, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t64 = arith.constant 3 : i64
      %t65 = arith.constant 10 : i64
      %t66 = func.call @t_expect_eq(%t59, %t63, %t64, %t65) : (i64, i64, i64, i64) -> i64
      %t67 = arith.constant 0 : i64
      %t68 = llvm.getelementptr %seg[%t67] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t69 = llvm.load %t68 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t70 = arith.constant 1 : i64
      %t71 = arith.constant 11 : i64
      %t72 = func.call @t_expect_eq(%t66, %t69, %t70, %t71) : (i64, i64, i64, i64) -> i64
      %t73 = arith.constant 0 : i64
      %t74 = llvm.getelementptr %b[%t73] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t75 = llvm.load %t74 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t76 = arith.extsi %t75 : i32 to i64
      %t77 = arith.constant 1700000 : i64
      %t78 = arith.constant 12 : i64
      %t79 = func.call @t_expect_eq(%t72, %t76, %t77, %t78) : (i64, i64, i64, i64) -> i64
      %t80 = arith.constant 8 : i64
      %t81 = llvm.getelementptr %b[%t80] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t82 = llvm.load %t81 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t83 = arith.extsi %t82 : i32 to i64
      %t84 = arith.constant 100000 : i64
      %t85 = arith.constant 13 : i64
      %t86 = func.call @t_expect_eq(%t79, %t83, %t84, %t85) : (i64, i64, i64, i64) -> i64
      %t87 = arith.constant 0 : i64
      %t88 = llvm.call @scmi_voltage_level_get(%t87, %seg) : (i64, !llvm.ptr) -> i64
      %t89 = arith.constant 0 : i64
      %t90 = arith.constant 14 : i64
      %t91 = func.call @t_expect_eq(%t86, %t88, %t89, %t90) : (i64, i64, i64, i64) -> i64
      %t92 = arith.constant 0 : i64
      %t93 = llvm.getelementptr %seg[%t92] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t94 = llvm.load %t93 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t95 = arith.constant 900000 : i64
      %t96 = arith.constant 15 : i64
      %t97 = func.call @t_expect_eq(%t91, %t94, %t95, %t96) : (i64, i64, i64, i64) -> i64
      %t98 = arith.constant 0 : i64
      %t99 = arith.constant 950000 : i64
      %t100 = llvm.call @scmi_voltage_level_set(%t98, %t99) : (i64, i64) -> i64
      %t101 = arith.constant 0 : i64
      %t102 = arith.constant 16 : i64
      %t103 = func.call @t_expect_eq(%t97, %t100, %t101, %t102) : (i64, i64, i64, i64) -> i64
      %t104 = arith.constant 0 : i64
      %t105 = llvm.call @scmi_voltage_level_get(%t104, %seg) : (i64, !llvm.ptr) -> i64
      %t106 = arith.constant 0 : i64
      %t107 = arith.constant 17 : i64
      %t108 = func.call @t_expect_eq(%t103, %t105, %t106, %t107) : (i64, i64, i64, i64) -> i64
      %t109 = arith.constant 0 : i64
      %t110 = llvm.getelementptr %seg[%t109] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t111 = llvm.load %t110 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t112 = arith.constant 950000 : i64
      %t113 = arith.constant 18 : i64
      %t114 = func.call @t_expect_eq(%t108, %t111, %t112, %t113) : (i64, i64, i64, i64) -> i64
      %t115 = arith.constant 0 : i64
      %t116 = arith.constant 925000 : i64
      %t117 = llvm.call @scmi_voltage_level_set(%t115, %t116) : (i64, i64) -> i64
      %t118 = arith.constant -22 : i64
      %t119 = arith.constant 19 : i64
      %t120 = func.call @t_expect_eq(%t114, %t117, %t118, %t119) : (i64, i64, i64, i64) -> i64
      %t121 = arith.constant 0 : i64
      %t122 = arith.constant 900000 : i64
      %t123 = llvm.call @scmi_voltage_level_set(%t121, %t122) : (i64, i64) -> i64
      %t124 = arith.constant 0 : i64
      %t125 = arith.constant 20 : i64
      %t126 = func.call @t_expect_eq(%t120, %t123, %t124, %t125) : (i64, i64, i64, i64) -> i64
      %t127 = arith.constant 1 : i64
      %t128 = arith.constant 1800000 : i64
      %t129 = llvm.call @scmi_voltage_level_set(%t127, %t128) : (i64, i64) -> i64
      %t130 = arith.constant 0 : i64
      %t131 = arith.constant 21 : i64
      %t132 = func.call @t_expect_eq(%t126, %t129, %t130, %t131) : (i64, i64, i64, i64) -> i64
      %t133 = arith.constant 1 : i64
      %t134 = llvm.call @scmi_voltage_level_get(%t133, %seg) : (i64, !llvm.ptr) -> i64
      %t135 = arith.constant 0 : i64
      %t136 = arith.constant 22 : i64
      %t137 = func.call @t_expect_eq(%t132, %t134, %t135, %t136) : (i64, i64, i64, i64) -> i64
      %t138 = arith.constant 0 : i64
      %t139 = llvm.getelementptr %seg[%t138] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t140 = llvm.load %t139 {alignment = 1 : i64} : !llvm.ptr -> i64
      %t141 = arith.constant 1800000 : i64
      %t142 = arith.constant 23 : i64
      %t143 = func.call @t_expect_eq(%t137, %t140, %t141, %t142) : (i64, i64, i64, i64) -> i64
      %t144 = arith.constant 1 : i64
      %t145 = arith.constant 3300000 : i64
      %t146 = llvm.call @scmi_voltage_level_set(%t144, %t145) : (i64, i64) -> i64
      %t147 = arith.constant 0 : i64
      %t148 = arith.constant 24 : i64
      %t149 = func.call @t_expect_eq(%t143, %t146, %t147, %t148) : (i64, i64, i64, i64) -> i64
      %t150 = arith.constant 0 : i64
      %t151 = llvm.call @scmi_voltage_config_get(%t150) : (i64) -> i64
      %t152 = arith.constant 7 : i64
      %t153 = arith.constant 25 : i64
      %t154 = func.call @t_expect_eq(%t149, %t151, %t152, %t153) : (i64, i64, i64, i64) -> i64
      %t155 = arith.constant 0 : i64
      %t156 = arith.constant 0 : i64
      %t157 = llvm.call @scmi_voltage_config_set(%t155, %t156) : (i64, i64) -> i64
      %t158 = arith.constant 0 : i64
      %t159 = arith.constant 26 : i64
      %t160 = func.call @t_expect_eq(%t154, %t157, %t158, %t159) : (i64, i64, i64, i64) -> i64
      %t161 = arith.constant 0 : i64
      %t162 = llvm.call @scmi_voltage_config_get(%t161) : (i64) -> i64
      %t163 = arith.constant 0 : i64
      %t164 = arith.constant 27 : i64
      %t165 = func.call @t_expect_eq(%t160, %t162, %t163, %t164) : (i64, i64, i64, i64) -> i64
      %t166 = arith.constant 0 : i64
      %t167 = arith.constant 3 : i64
      %t168 = llvm.call @scmi_voltage_config_set(%t166, %t167) : (i64, i64) -> i64
      %t169 = arith.constant -22 : i64
      %t170 = arith.constant 28 : i64
      %t171 = func.call @t_expect_eq(%t165, %t168, %t169, %t170) : (i64, i64, i64, i64) -> i64
      %t172 = arith.constant 0 : i64
      %t173 = arith.constant 7 : i64
      %t174 = llvm.call @scmi_voltage_config_set(%t172, %t173) : (i64, i64) -> i64
      %t175 = arith.constant 0 : i64
      %t176 = arith.constant 29 : i64
      %t177 = func.call @t_expect_eq(%t171, %t174, %t175, %t176) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %t177, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_voltage : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %t177 : i64
    }
    return %r : i64
  }

  // Power capping protocol (0x18): attributes, caps, PAI and measurements; the platform lowering a child cap below its parent's (POWERCAP_CAP_CHANGED) and the cpu performance limit under the cpu cap (PERFORMANCE_LIMITS_CHANGED from agent 0), and POWERCAP_MEASUREMENTS_CHANGED outside the band.
  func.func @test_scmi_powercap() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %b = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %seg = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @settle() : () -> ()
      %t1 = arith.constant 24 : i64
      %t2 = llvm.call @scmi_advertised(%t1) : (i64) -> i1
      %t3 = arith.extui %t2 : i1 to i64
      %t4 = arith.constant 1 : i64
      %t5 = arith.constant 1 : i64
      %t6 = func.call @t_expect_eq(%c0, %t3, %t4, %t5) : (i64, i64, i64, i64) -> i64
      %t7 = arith.constant 24 : i64
      %t8 = llvm.call @scmi_protocol_version(%t7) : (i64) -> i64
      %t9 = arith.constant 131072 : i64
      %t10 = arith.constant 2 : i64
      %t11 = func.call @t_expect_eq(%t6, %t8, %t9, %t10) : (i64, i64, i64, i64) -> i64
      %t12 = arith.constant 24 : i64
      %t13 = llvm.call @scmi_proto_attributes(%t12) : (i64) -> i64
      %t14 = arith.constant 2 : i64
      %t15 = arith.constant 3 : i64
      %t16 = func.call @t_expect_eq(%t11, %t13, %t14, %t15) : (i64, i64, i64, i64) -> i64
      %t17 = arith.constant 24 : i64
      %t18 = arith.constant 0 : i64
      %t19 = arith.constant 120 : i64
      %t20 = llvm.call @scmi_domain_attributes(%t17, %t18, %b, %t19) : (i64, i64, !llvm.ptr, i64) -> i64
      %t21 = arith.constant 56 : i64
      %t22 = arith.constant 4 : i64
      %t23 = func.call @t_expect_eq(%t16, %t20, %t21, %t22) : (i64, i64, i64, i64) -> i64
      %t24 = arith.constant 0 : i64
      %t25 = llvm.getelementptr %b[%t24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t26 = llvm.load %t25 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t27 = arith.extui %t26 : i32 to i64
      %t28 = arith.constant 3472883712 : i64
      %t29 = arith.constant 5 : i64
      %t30 = func.call @t_expect_eq(%t23, %t27, %t28, %t29) : (i64, i64, i64, i64) -> i64
      %t31 = arith.constant 4 : i64
      %t32 = llvm.getelementptr %b[%t31] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t33 = llvm.mlir.addressof @s_soc_cap : !llvm.ptr
      %t34 = arith.constant 4 : i64
      %t35 = func.call @t_memeq(%t32, %t33, %t34) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %t36 = arith.extui %t35 : i1 to i64
      %t37 = arith.constant 1 : i64
      %t38 = arith.constant 6 : i64
      %t39 = func.call @t_expect_eq(%t30, %t36, %t37, %t38) : (i64, i64, i64, i64) -> i64
      %t40 = arith.constant 32 : i64
      %t41 = llvm.getelementptr %b[%t40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t42 = llvm.load %t41 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t43 = arith.extui %t42 : i32 to i64
      %t44 = arith.constant 1000 : i64
      %t45 = arith.constant 7 : i64
      %t46 = func.call @t_expect_eq(%t39, %t43, %t44, %t45) : (i64, i64, i64, i64) -> i64
      %t47 = arith.constant 36 : i64
      %t48 = llvm.getelementptr %b[%t47] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t49 = llvm.load %t48 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t50 = arith.extui %t49 : i32 to i64
      %t51 = arith.constant 10000 : i64
      %t52 = arith.constant 8 : i64
      %t53 = func.call @t_expect_eq(%t46, %t50, %t51, %t52) : (i64, i64, i64, i64) -> i64
      %t54 = arith.constant 52 : i64
      %t55 = llvm.getelementptr %b[%t54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t56 = llvm.load %t55 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t57 = arith.extui %t56 : i32 to i64
      %t58 = arith.constant 4294967295 : i64
      %t59 = arith.constant 9 : i64
      %t60 = func.call @t_expect_eq(%t53, %t57, %t58, %t59) : (i64, i64, i64, i64) -> i64
      %t61 = arith.constant 24 : i64
      %t62 = arith.constant 1 : i64
      %t63 = arith.constant 120 : i64
      %t64 = llvm.call @scmi_domain_attributes(%t61, %t62, %b, %t63) : (i64, i64, !llvm.ptr, i64) -> i64
      %t65 = arith.constant 56 : i64
      %t66 = arith.constant 10 : i64
      %t67 = func.call @t_expect_eq(%t60, %t64, %t65, %t66) : (i64, i64, i64, i64) -> i64
      %t68 = arith.constant 52 : i64
      %t69 = llvm.getelementptr %b[%t68] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t70 = llvm.load %t69 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t71 = arith.extui %t70 : i32 to i64
      %t72 = arith.constant 0 : i64
      %t73 = arith.constant 11 : i64
      %t74 = func.call @t_expect_eq(%t67, %t71, %t72, %t73) : (i64, i64, i64, i64) -> i64
      %t75 = arith.constant 0 : i64
      %t76 = llvm.call @scmi_powercap_cap_get(%t75) : (i64) -> i64
      %t77 = arith.constant 8000 : i64
      %t78 = arith.constant 12 : i64
      %t79 = func.call @t_expect_eq(%t74, %t76, %t77, %t78) : (i64, i64, i64, i64) -> i64
      %t80 = arith.constant 0 : i64
      %t81 = llvm.call @scmi_powercap_pai_get(%t80) : (i64) -> i64
      %t82 = arith.constant 10000 : i64
      %t83 = arith.constant 13 : i64
      %t84 = func.call @t_expect_eq(%t79, %t81, %t82, %t83) : (i64, i64, i64, i64) -> i64
      %t85 = arith.constant 1 : i64
      %t86 = llvm.call @scmi_powercap_measure(%t85, %b) : (i64, !llvm.ptr) -> i64
      %t87 = arith.constant 0 : i64
      %t88 = arith.constant 14 : i64
      %t89 = func.call @t_expect_eq(%t84, %t86, %t87, %t88) : (i64, i64, i64, i64) -> i64
      %t90 = arith.constant 0 : i64
      %t91 = llvm.getelementptr %b[%t90] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t92 = llvm.load %t91 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t93 = arith.extui %t92 : i32 to i64
      %t94 = arith.constant 900 : i64
      %t95 = arith.constant 15 : i64
      %t96 = func.call @t_expect_eq(%t89, %t93, %t94, %t95) : (i64, i64, i64, i64) -> i64
      %t97 = arith.constant 4 : i64
      %t98 = llvm.getelementptr %b[%t97] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t99 = llvm.load %t98 {alignment = 1 : i64} : !llvm.ptr -> i32
      %t100 = arith.extui %t99 : i32 to i64
      %t101 = arith.constant 10000 : i64
      %t102 = arith.constant 16 : i64
      %t103 = func.call @t_expect_eq(%t96, %t100, %t101, %t102) : (i64, i64, i64, i64) -> i64
      %t104 = arith.constant 1 : i64
      %t105 = arith.constant 1 : i64
      %t106 = llvm.call @scmi_powercap_notify(%t104, %t105) : (i64, i64) -> i64
      %t107 = arith.constant 0 : i64
      %t108 = arith.constant 17 : i64
      %t109 = func.call @t_expect_eq(%t103, %t106, %t107, %t108) : (i64, i64, i64, i64) -> i64
      %t110 = arith.constant 0 : i64
      %t111 = arith.constant 0 : i64
      %t112 = arith.constant 1 : i64
      %t113 = llvm.call @scmi_perf_notify(%t110, %t111, %t112) : (i64, i64, i64) -> i64
      %t114 = arith.constant 0 : i64
      %t115 = arith.constant 18 : i64
      %t116 = func.call @t_expect_eq(%t109, %t113, %t114, %t115) : (i64, i64, i64, i64) -> i64
      %t117 = arith.constant 0 : i64
      %t118 = arith.constant 3000 : i64
      %t119 = llvm.call @scmi_powercap_cap_set(%t117, %t118) : (i64, i64) -> i64
      %t120 = arith.constant 0 : i64
      %t121 = arith.constant 19 : i64
      %t122 = func.call @t_expect_eq(%t116, %t119, %t120, %t121) : (i64, i64, i64, i64) -> i64
      %t123 = arith.constant 0 : i64
      %t124 = arith.constant 1 : i64
      %t125 = arith.constant 3000 : i64
      %t126 = arith.constant 10000 : i64
      %t127 = arith.constant 0 : i64
      %t129 = arith.constant 20 : i64
      %t130 = arith.constant 24 : i64
      %t131 = arith.constant 0 : i64
      %t132 = arith.constant 4 : i64
      %t128 = func.call @expect_ev(%t122, %t129, %t130, %t131, %t132, %t123, %t124, %t125, %t126) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t133 = arith.constant 1 : i64
      %t134 = llvm.call @scmi_powercap_cap_get(%t133) : (i64) -> i64
      %t135 = arith.constant 3000 : i64
      %t136 = arith.constant 27 : i64
      %t137 = func.call @t_expect_eq(%t128, %t134, %t135, %t136) : (i64, i64, i64, i64) -> i64
      %t138 = arith.constant 1 : i64
      %t139 = arith.constant 850 : i64
      %t140 = llvm.call @scmi_powercap_cap_set(%t138, %t139) : (i64, i64) -> i64
      %t141 = arith.constant 0 : i64
      %t142 = arith.constant 28 : i64
      %t143 = func.call @t_expect_eq(%t137, %t140, %t141, %t142) : (i64, i64, i64, i64) -> i64
      %t144 = arith.constant 0 : i64
      %t145 = arith.constant 0 : i64
      %t146 = arith.constant 200 : i64
      %t147 = arith.constant 100 : i64
      %t148 = arith.constant 0 : i64
      %t150 = arith.constant 29 : i64
      %t151 = arith.constant 19 : i64
      %t152 = arith.constant 0 : i64
      %t153 = arith.constant 4 : i64
      %t149 = func.call @expect_ev(%t143, %t150, %t151, %t152, %t153, %t144, %t145, %t146, %t147) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t154 = arith.constant 0 : i64
      %t155 = llvm.call @scmi_perf_level_get(%t154) : (i64) -> i64
      %t156 = arith.constant 200 : i64
      %t157 = arith.constant 36 : i64
      %t158 = func.call @t_expect_eq(%t149, %t155, %t156, %t157) : (i64, i64, i64, i64) -> i64
      %t159 = arith.constant 1 : i64
      %t160 = arith.constant 1 : i64
      %t161 = arith.constant 400 : i64
      %t162 = arith.constant 1000 : i64
      %t163 = llvm.call @scmi_powercap_measure_notify(%t159, %t160, %t161, %t162) : (i64, i64, i64, i64) -> i64
      %t164 = arith.constant 0 : i64
      %t165 = arith.constant 37 : i64
      %t166 = func.call @t_expect_eq(%t158, %t163, %t164, %t165) : (i64, i64, i64, i64) -> i64
      %t167 = arith.constant 0 : i64
      %t168 = arith.constant 100 : i64
      %t169 = llvm.call @scmi_perf_level_set(%t167, %t168) : (i64, i64) -> i64
      %t170 = arith.constant 0 : i64
      %t171 = arith.constant 38 : i64
      %t172 = func.call @t_expect_eq(%t166, %t169, %t170, %t171) : (i64, i64, i64, i64) -> i64
      %t173 = arith.constant 0 : i64
      %t174 = arith.constant 1 : i64
      %t175 = arith.constant 300 : i64
      %t176 = arith.constant 0 : i64
      %t178 = arith.constant 39 : i64
      %t179 = arith.constant 24 : i64
      %t180 = arith.constant 1 : i64
      %t181 = arith.constant 3 : i64
      %t177 = func.call @expect_ev(%t172, %t178, %t179, %t180, %t181, %t173, %t174, %t175, %t176) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t182 = arith.constant 1 : i64
      %t183 = arith.constant 20000 : i64
      %t184 = llvm.call @scmi_powercap_cap_set(%t182, %t183) : (i64, i64) -> i64
      %t185 = arith.constant -22 : i64
      %t186 = arith.constant 46 : i64
      %t187 = func.call @t_expect_eq(%t177, %t184, %t185, %t186) : (i64, i64, i64, i64) -> i64
      %t188 = arith.constant 1 : i64
      %t189 = arith.constant 875 : i64
      %t190 = llvm.call @scmi_powercap_cap_set(%t188, %t189) : (i64, i64) -> i64
      %t191 = arith.constant -22 : i64
      %t192 = arith.constant 47 : i64
      %t193 = func.call @t_expect_eq(%t187, %t190, %t191, %t192) : (i64, i64, i64, i64) -> i64
      %t194 = arith.constant 1 : i64
      %t195 = arith.constant 1 : i64
      %t196 = arith.constant 1000 : i64
      %t197 = arith.constant 400 : i64
      %t198 = llvm.call @scmi_powercap_measure_notify(%t194, %t195, %t196, %t197) : (i64, i64, i64, i64) -> i64
      %t199 = arith.constant -22 : i64
      %t200 = arith.constant 48 : i64
      %t201 = func.call @t_expect_eq(%t193, %t198, %t199, %t200) : (i64, i64, i64, i64) -> i64
      %t202 = arith.constant 1 : i64
      %t203 = arith.constant 20000 : i64
      %t204 = llvm.call @scmi_powercap_pai_set(%t202, %t203) : (i64, i64) -> i64
      %t205 = arith.constant 0 : i64
      %t206 = arith.constant 49 : i64
      %t207 = func.call @t_expect_eq(%t201, %t204, %t205, %t206) : (i64, i64, i64, i64) -> i64
      %t208 = arith.constant 1 : i64
      %t209 = llvm.call @scmi_powercap_pai_get(%t208) : (i64) -> i64
      %t210 = arith.constant 20000 : i64
      %t211 = arith.constant 50 : i64
      %t212 = func.call @t_expect_eq(%t207, %t209, %t210, %t211) : (i64, i64, i64, i64) -> i64
      %t213 = arith.constant 1 : i64
      %t214 = arith.constant 500 : i64
      %t215 = llvm.call @scmi_powercap_pai_set(%t213, %t214) : (i64, i64) -> i64
      %t216 = arith.constant -22 : i64
      %t217 = arith.constant 51 : i64
      %t218 = func.call @t_expect_eq(%t212, %t215, %t216, %t217) : (i64, i64, i64, i64) -> i64
      %t219 = arith.constant 1 : i64
      %t220 = arith.constant 10000 : i64
      %t221 = llvm.call @scmi_powercap_pai_set(%t219, %t220) : (i64, i64) -> i64
      %t222 = arith.constant 0 : i64
      %t223 = arith.constant 52 : i64
      %t224 = func.call @t_expect_eq(%t218, %t221, %t222, %t223) : (i64, i64, i64, i64) -> i64
      %t225 = arith.constant 1 : i64
      %t226 = arith.constant 0 : i64
      %t227 = arith.constant 0 : i64
      %t228 = arith.constant 0 : i64
      %t229 = llvm.call @scmi_powercap_measure_notify(%t225, %t226, %t227, %t228) : (i64, i64, i64, i64) -> i64
      %t230 = arith.constant 0 : i64
      %t231 = arith.constant 53 : i64
      %t232 = func.call @t_expect_eq(%t224, %t229, %t230, %t231) : (i64, i64, i64, i64) -> i64
      %t233 = arith.constant 1 : i64
      %t234 = arith.constant 0 : i64
      %t235 = llvm.call @scmi_powercap_notify(%t233, %t234) : (i64, i64) -> i64
      %t236 = arith.constant 0 : i64
      %t237 = arith.constant 54 : i64
      %t238 = func.call @t_expect_eq(%t232, %t235, %t236, %t237) : (i64, i64, i64, i64) -> i64
      %t239 = arith.constant 0 : i64
      %t240 = arith.constant 8000 : i64
      %t241 = llvm.call @scmi_powercap_cap_set(%t239, %t240) : (i64, i64) -> i64
      %t242 = arith.constant 0 : i64
      %t243 = arith.constant 55 : i64
      %t244 = func.call @t_expect_eq(%t238, %t241, %t242, %t243) : (i64, i64, i64, i64) -> i64
      %t245 = arith.constant 1 : i64
      %t246 = arith.constant 4000 : i64
      %t247 = llvm.call @scmi_powercap_cap_set(%t245, %t246) : (i64, i64) -> i64
      %t248 = arith.constant 0 : i64
      %t249 = arith.constant 56 : i64
      %t250 = func.call @t_expect_eq(%t244, %t247, %t248, %t249) : (i64, i64, i64, i64) -> i64
      %t251 = arith.constant 0 : i64
      %t252 = arith.constant 0 : i64
      %t253 = arith.constant 400 : i64
      %t254 = arith.constant 100 : i64
      %t255 = arith.constant 0 : i64
      %t257 = arith.constant 57 : i64
      %t258 = arith.constant 19 : i64
      %t259 = arith.constant 0 : i64
      %t260 = arith.constant 4 : i64
      %t256 = func.call @expect_ev(%t250, %t257, %t258, %t259, %t260, %t251, %t252, %t253, %t254) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t261 = arith.constant 0 : i64
      %t262 = arith.constant 0 : i64
      %t263 = arith.constant 0 : i64
      %t264 = llvm.call @scmi_perf_notify(%t261, %t262, %t263) : (i64, i64, i64) -> i64
      %t265 = arith.constant 0 : i64
      %t266 = arith.constant 64 : i64
      %t267 = func.call @t_expect_eq(%t256, %t264, %t265, %t266) : (i64, i64, i64, i64) -> i64
      %t268 = arith.constant 0 : i64
      %t269 = arith.constant 300 : i64
      %t270 = llvm.call @scmi_perf_level_set(%t268, %t269) : (i64, i64) -> i64
      %t271 = arith.constant 0 : i64
      %t272 = arith.constant 65 : i64
      %t273 = func.call @t_expect_eq(%t267, %t270, %t271, %t272) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %t273, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_powercap : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %t273 : i64
    }
    return %r : i64
  }

  // u16 i of an id array; the function scmi_pinctrl_settings stored; config
  // pair i {type, value} of a configure block.
  func.func private @u16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %q : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @fnsel(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @set_cfg(%cs: !llvm.ptr, %i: i64, %t: i64, %v: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %k = arith.muli %i, %c2 : i64
    %kv = arith.addi %k, %c1 : i64
    func.call @put_word(%cs, %k, %t) : (!llvm.ptr, i64, i64) -> ()
    func.call @put_word(%cs, %kv, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // System power management (0x12): version, attributes (warm reset yes,
  // suspend no), SYSTEM_POWER_STATE_SET of the states the agent may ask
  // for (logged by the back-end; nothing powers off) and the refused ones,
  // SYSTEM_POWER_STATE_GET and SYSTEM_POWER_STATE_NOTIFY (left on, as the
  // probe set it).
  func.func @test_scmi_system() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %v1 = arith.constant 18 : i64
      %v2 = llvm.call @scmi_protocol_version(%v1) : (i64) -> i64
      %v3 = arith.constant 131073 : i64
      %v4 = arith.constant 1 : i64
      %v5 = func.call @t_expect_eq(%c0, %v2, %v3, %v4) : (i64, i64, i64, i64) -> i64
      %v6 = arith.constant 18 : i64
      %v7 = arith.constant 1 : i64
      %v8 = arith.constant 0 : i64
      %v9 = arith.constant 0 : i64
      %v10 = arith.constant 0 : i64
      %v11 = arith.constant 0 : i64
      %v12 = arith.constant 4 : i64
      %v13 = func.call @raw(%v6, %v7, %v8, %v9, %v10, %v11, %v12) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %v14 = arith.constant 4 : i64
      %v15 = arith.constant 2 : i64
      %v16 = func.call @t_expect_eq(%v5, %v13, %v14, %v15) : (i64, i64, i64, i64) -> i64
      %v17 = arith.constant 0 : i64
      %v18 = func.call @rb(%v17) : (i64) -> i64
      %v19 = arith.constant 0 : i64
      %v20 = arith.constant 3 : i64
      %v21 = func.call @t_expect_eq(%v16, %v18, %v19, %v20) : (i64, i64, i64, i64) -> i64
      %v22 = arith.constant 18 : i64
      %v23 = arith.constant 2 : i64
      %v24 = arith.constant 1 : i64
      %v25 = arith.constant 3 : i64
      %v26 = arith.constant 0 : i64
      %v27 = arith.constant 0 : i64
      %v28 = arith.constant 4 : i64
      %v29 = func.call @raw(%v22, %v23, %v24, %v25, %v26, %v27, %v28) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %v30 = arith.constant 4 : i64
      %v31 = arith.constant 4 : i64
      %v32 = func.call @t_expect_eq(%v21, %v29, %v30, %v31) : (i64, i64, i64, i64) -> i64
      %v33 = arith.constant 0 : i64
      %v34 = func.call @rb(%v33) : (i64) -> i64
      %v35 = arith.constant 2147483648 : i64
      %v36 = arith.constant 5 : i64
      %v37 = func.call @t_expect_eq(%v32, %v34, %v35, %v36) : (i64, i64, i64, i64) -> i64
      %v38 = arith.constant 18 : i64
      %v39 = arith.constant 5 : i64
      %v40 = llvm.call @scmi_message_supported(%v38, %v39) : (i64, i64) -> i64
      %v41 = arith.constant 1 : i64
      %v42 = arith.constant 6 : i64
      %v43 = func.call @t_expect_eq(%v37, %v40, %v41, %v42) : (i64, i64, i64, i64) -> i64
      %v44 = arith.constant 18 : i64
      %v45 = arith.constant 6 : i64
      %v46 = llvm.call @scmi_message_supported(%v44, %v45) : (i64, i64) -> i64
      %v47 = arith.constant 0 : i64
      %v48 = arith.constant 7 : i64
      %v49 = func.call @t_expect_eq(%v43, %v46, %v47, %v48) : (i64, i64, i64, i64) -> i64
      %v50 = llvm.call @scmi_system_power_get() : () -> i64
      %v51 = arith.constant 3 : i64
      %v52 = arith.constant 8 : i64
      %v53 = func.call @t_expect_eq(%v49, %v50, %v51, %v52) : (i64, i64, i64, i64) -> i64
      %v54 = arith.constant 2 : i64
      %v55 = arith.constant 0 : i64
      %v56 = llvm.call @scmi_system_power_set(%v54, %v55) : (i64, i64) -> i64
      %v57 = arith.constant 0 : i64
      %v58 = arith.constant 9 : i64
      %v59 = func.call @t_expect_eq(%v53, %v56, %v57, %v58) : (i64, i64, i64, i64) -> i64
      %v60 = arith.constant 0 : i64
      %v61 = arith.constant 1 : i64
      %v62 = llvm.call @scmi_system_power_set(%v60, %v61) : (i64, i64) -> i64
      %v63 = arith.constant 0 : i64
      %v64 = arith.constant 10 : i64
      %v65 = func.call @t_expect_eq(%v59, %v62, %v63, %v64) : (i64, i64, i64, i64) -> i64
      %v66 = llvm.call @scmi_system_power_get() : () -> i64
      %v67 = arith.constant 3 : i64
      %v68 = arith.constant 11 : i64
      %v69 = func.call @t_expect_eq(%v65, %v66, %v67, %v68) : (i64, i64, i64, i64) -> i64
      %v70 = arith.constant 4 : i64
      %v71 = arith.constant 0 : i64
      %v72 = llvm.call @scmi_system_power_set(%v70, %v71) : (i64, i64) -> i64
      %v73 = arith.constant -95 : i64
      %v74 = arith.constant 12 : i64
      %v75 = func.call @t_expect_eq(%v69, %v72, %v73, %v74) : (i64, i64, i64, i64) -> i64
      %v76 = arith.constant 3 : i64
      %v77 = arith.constant 0 : i64
      %v78 = llvm.call @scmi_system_power_set(%v76, %v77) : (i64, i64) -> i64
      %v79 = arith.constant -95 : i64
      %v80 = arith.constant 13 : i64
      %v81 = func.call @t_expect_eq(%v75, %v78, %v79, %v80) : (i64, i64, i64, i64) -> i64
      %v82 = arith.constant 5 : i64
      %v83 = arith.constant 0 : i64
      %v84 = llvm.call @scmi_system_power_set(%v82, %v83) : (i64, i64) -> i64
      %v85 = arith.constant -22 : i64
      %v86 = arith.constant 14 : i64
      %v87 = func.call @t_expect_eq(%v81, %v84, %v85, %v86) : (i64, i64, i64, i64) -> i64
      %v88 = arith.constant 18 : i64
      %v89 = arith.constant 3 : i64
      %v90 = arith.constant 2 : i64
      %v91 = arith.constant 2 : i64
      %v92 = arith.constant 0 : i64
      %v93 = arith.constant 0 : i64
      %v94 = arith.constant 0 : i64
      %v95 = func.call @raw(%v88, %v89, %v90, %v91, %v92, %v93, %v94) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %v96 = arith.constant -22 : i64
      %v97 = arith.constant 15 : i64
      %v98 = func.call @t_expect_eq(%v87, %v95, %v96, %v97) : (i64, i64, i64, i64) -> i64
      %v99 = arith.constant 18 : i64
      %v100 = arith.constant 3 : i64
      %v101 = arith.constant 1 : i64
      %v102 = arith.constant 0 : i64
      %v103 = arith.constant 0 : i64
      %v104 = arith.constant 0 : i64
      %v105 = arith.constant 0 : i64
      %v106 = func.call @raw(%v99, %v100, %v101, %v102, %v103, %v104, %v105) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %v107 = arith.constant -71 : i64
      %v108 = arith.constant 16 : i64
      %v109 = func.call @t_expect_eq(%v98, %v106, %v107, %v108) : (i64, i64, i64, i64) -> i64
      %v110 = arith.constant 0 : i64
      %v111 = llvm.call @scmi_system_power_notify(%v110) : (i64) -> i64
      %v112 = arith.constant 0 : i64
      %v113 = arith.constant 17 : i64
      %v114 = func.call @t_expect_eq(%v109, %v111, %v112, %v113) : (i64, i64, i64, i64) -> i64
      %v115 = arith.constant 18 : i64
      %v116 = arith.constant 5 : i64
      %v117 = arith.constant 1 : i64
      %v118 = arith.constant 2 : i64
      %v119 = arith.constant 0 : i64
      %v120 = arith.constant 0 : i64
      %v121 = arith.constant 0 : i64
      %v122 = func.call @raw(%v115, %v116, %v117, %v118, %v119, %v120, %v121) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %v123 = arith.constant -22 : i64
      %v124 = arith.constant 18 : i64
      %v125 = func.call @t_expect_eq(%v114, %v122, %v123, %v124) : (i64, i64, i64, i64) -> i64
      %v126 = arith.constant 1 : i64
      %v127 = llvm.call @scmi_system_power_notify(%v126) : (i64) -> i64
      %v128 = arith.constant 0 : i64
      %v129 = arith.constant 19 : i64
      %v130 = func.call @t_expect_eq(%v125, %v127, %v128, %v129) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %v130, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_system : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %v130 : i64
    }
    return %r : i64
  }

  // SYSTEM_POWER_STATE_NOTIFIER payloads: graceful shutdown -> power-off,
  // graceful cold / warm reset -> reboot (12 bytes suffice); forceful,
  // power-up, suspend, vendor states and short payloads are ignored.
  func.func @test_scmi_sys_request() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,scmi,smt,viommu", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %pl = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %v1 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v1) : (!llvm.ptr, i64, i64) -> ()
    %v2 = arith.constant 1 : i64
    func.call @put_word(%pl, %c1, %v2) : (!llvm.ptr, i64, i64) -> ()
    %v3 = arith.constant 0 : i64
    func.call @put_word(%pl, %c2, %v3) : (!llvm.ptr, i64, i64) -> ()
    %v4 = arith.constant 10000 : i64
    func.call @put_word(%pl, %c3, %v4) : (!llvm.ptr, i64, i64) -> ()
    %v5 = arith.constant 16 : i64
    %v6 = llvm.call @scmi_sys_request(%pl, %v5) : (!llvm.ptr, i64) -> i64
    %v7 = arith.constant 1 : i64
    %v8 = arith.constant 1 : i64
    %v9 = func.call @t_expect_eq(%c0, %v6, %v7, %v8) : (i64, i64, i64, i64) -> i64
    %v10 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v10) : (!llvm.ptr, i64, i64) -> ()
    %v11 = arith.constant 1 : i64
    func.call @put_word(%pl, %c1, %v11) : (!llvm.ptr, i64, i64) -> ()
    %v12 = arith.constant 1 : i64
    func.call @put_word(%pl, %c2, %v12) : (!llvm.ptr, i64, i64) -> ()
    %v13 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v13) : (!llvm.ptr, i64, i64) -> ()
    %v14 = arith.constant 16 : i64
    %v15 = llvm.call @scmi_sys_request(%pl, %v14) : (!llvm.ptr, i64) -> i64
    %v16 = arith.constant 2 : i64
    %v17 = arith.constant 2 : i64
    %v18 = func.call @t_expect_eq(%v9, %v15, %v16, %v17) : (i64, i64, i64, i64) -> i64
    %v19 = arith.constant 7 : i64
    func.call @put_word(%pl, %c0, %v19) : (!llvm.ptr, i64, i64) -> ()
    %v20 = arith.constant 1 : i64
    func.call @put_word(%pl, %c1, %v20) : (!llvm.ptr, i64, i64) -> ()
    %v21 = arith.constant 2 : i64
    func.call @put_word(%pl, %c2, %v21) : (!llvm.ptr, i64, i64) -> ()
    %v22 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v22) : (!llvm.ptr, i64, i64) -> ()
    %v23 = arith.constant 12 : i64
    %v24 = llvm.call @scmi_sys_request(%pl, %v23) : (!llvm.ptr, i64) -> i64
    %v25 = arith.constant 2 : i64
    %v26 = arith.constant 3 : i64
    %v27 = func.call @t_expect_eq(%v18, %v24, %v25, %v26) : (i64, i64, i64, i64) -> i64
    %v28 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v28) : (!llvm.ptr, i64, i64) -> ()
    %v29 = arith.constant 0 : i64
    func.call @put_word(%pl, %c1, %v29) : (!llvm.ptr, i64, i64) -> ()
    %v30 = arith.constant 0 : i64
    func.call @put_word(%pl, %c2, %v30) : (!llvm.ptr, i64, i64) -> ()
    %v31 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v31) : (!llvm.ptr, i64, i64) -> ()
    %v32 = arith.constant 16 : i64
    %v33 = llvm.call @scmi_sys_request(%pl, %v32) : (!llvm.ptr, i64) -> i64
    %v34 = arith.constant 0 : i64
    %v35 = arith.constant 4 : i64
    %v36 = func.call @t_expect_eq(%v27, %v33, %v34, %v35) : (i64, i64, i64, i64) -> i64
    %v37 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v37) : (!llvm.ptr, i64, i64) -> ()
    %v38 = arith.constant 1 : i64
    func.call @put_word(%pl, %c1, %v38) : (!llvm.ptr, i64, i64) -> ()
    %v39 = arith.constant 3 : i64
    func.call @put_word(%pl, %c2, %v39) : (!llvm.ptr, i64, i64) -> ()
    %v40 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v40) : (!llvm.ptr, i64, i64) -> ()
    %v41 = arith.constant 16 : i64
    %v42 = llvm.call @scmi_sys_request(%pl, %v41) : (!llvm.ptr, i64) -> i64
    %v43 = arith.constant 0 : i64
    %v44 = arith.constant 5 : i64
    %v45 = func.call @t_expect_eq(%v36, %v42, %v43, %v44) : (i64, i64, i64, i64) -> i64
    %v46 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v46) : (!llvm.ptr, i64, i64) -> ()
    %v47 = arith.constant 1 : i64
    func.call @put_word(%pl, %c1, %v47) : (!llvm.ptr, i64, i64) -> ()
    %v48 = arith.constant 4 : i64
    func.call @put_word(%pl, %c2, %v48) : (!llvm.ptr, i64, i64) -> ()
    %v49 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v49) : (!llvm.ptr, i64, i64) -> ()
    %v50 = arith.constant 16 : i64
    %v51 = llvm.call @scmi_sys_request(%pl, %v50) : (!llvm.ptr, i64) -> i64
    %v52 = arith.constant 0 : i64
    %v53 = arith.constant 6 : i64
    %v54 = func.call @t_expect_eq(%v45, %v51, %v52, %v53) : (i64, i64, i64, i64) -> i64
    %v55 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v55) : (!llvm.ptr, i64, i64) -> ()
    %v56 = arith.constant 3 : i64
    func.call @put_word(%pl, %c1, %v56) : (!llvm.ptr, i64, i64) -> ()
    %v57 = arith.constant 0 : i64
    func.call @put_word(%pl, %c2, %v57) : (!llvm.ptr, i64, i64) -> ()
    %v58 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v58) : (!llvm.ptr, i64, i64) -> ()
    %v59 = arith.constant 16 : i64
    %v60 = llvm.call @scmi_sys_request(%pl, %v59) : (!llvm.ptr, i64) -> i64
    %v61 = arith.constant 1 : i64
    %v62 = arith.constant 7 : i64
    %v63 = func.call @t_expect_eq(%v54, %v60, %v61, %v62) : (i64, i64, i64, i64) -> i64
    %v64 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v64) : (!llvm.ptr, i64, i64) -> ()
    %v65 = arith.constant 1 : i64
    func.call @put_word(%pl, %c1, %v65) : (!llvm.ptr, i64, i64) -> ()
    %v66 = arith.constant 2147483648 : i64
    func.call @put_word(%pl, %c2, %v66) : (!llvm.ptr, i64, i64) -> ()
    %v67 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v67) : (!llvm.ptr, i64, i64) -> ()
    %v68 = arith.constant 16 : i64
    %v69 = llvm.call @scmi_sys_request(%pl, %v68) : (!llvm.ptr, i64) -> i64
    %v70 = arith.constant 0 : i64
    %v71 = arith.constant 8 : i64
    %v72 = func.call @t_expect_eq(%v63, %v69, %v70, %v71) : (i64, i64, i64, i64) -> i64
    %v73 = arith.constant 0 : i64
    func.call @put_word(%pl, %c0, %v73) : (!llvm.ptr, i64, i64) -> ()
    %v74 = arith.constant 1 : i64
    func.call @put_word(%pl, %c1, %v74) : (!llvm.ptr, i64, i64) -> ()
    %v75 = arith.constant 0 : i64
    func.call @put_word(%pl, %c2, %v75) : (!llvm.ptr, i64, i64) -> ()
    %v76 = arith.constant 0 : i64
    func.call @put_word(%pl, %c3, %v76) : (!llvm.ptr, i64, i64) -> ()
    %v77 = arith.constant 8 : i64
    %v78 = llvm.call @scmi_sys_request(%pl, %v77) : (!llvm.ptr, i64) -> i64
    %v79 = arith.constant 0 : i64
    %v80 = arith.constant 9 : i64
    %v81 = func.call @t_expect_eq(%v72, %v78, %v79, %v80) : (i64, i64, i64, i64) -> i64
    return %v81 : i64
  }

  // Pin control (0x19): version, counts, attributes (an extended name
  // through PINCTRL_NAME_GET, upper id bits ignored), associations over
  // pages, settings over skip_configs pages, configure and read back
  // (exclusive pulls, function selection on a pin and on a group), the
  // refusals, request / release; the state is restored for test_scmi_shell.
  func.func @test_scmi_pinctrl() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %absent = func.call @none() : () -> i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %dsz = layout.size @scmi_pinctrl_desc
      %d = llvm.alloca %dsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %dn = layout.addr %d, @scmi_pinctrl_desc::@name : !llvm.ptr
      %ids = llvm.alloca %c16 x i16 : (i64) -> !llvm.ptr
      %cf = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      %cs = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
      %fp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %v1 = arith.constant 25 : i64
      %v2 = llvm.call @scmi_protocol_version(%v1) : (i64) -> i64
      %v3 = arith.constant 65536 : i64
      %v4 = arith.constant 1 : i64
      %v5 = func.call @t_expect_eq(%c0, %v2, %v3, %v4) : (i64, i64, i64, i64) -> i64
      %v6 = llvm.call @scmi_pinctrl_counts() : () -> i64
      %v7 = arith.constant 12885032966 : i64
      %v8 = arith.constant 2 : i64
      %v9 = func.call @t_expect_eq(%v5, %v6, %v7, %v8) : (i64, i64, i64, i64) -> i64
      %v10 = arith.constant 25 : i64
      %v11 = arith.constant 7 : i64
      %v12 = llvm.call @scmi_message_supported(%v10, %v11) : (i64, i64) -> i64
      %v13 = arith.constant 1 : i64
      %v14 = arith.constant 3 : i64
      %v15 = func.call @t_expect_eq(%v9, %v12, %v13, %v14) : (i64, i64, i64, i64) -> i64
      %v16 = arith.constant 25 : i64
      %v17 = arith.constant 9 : i64
      %v18 = llvm.call @scmi_message_supported(%v16, %v17) : (i64, i64) -> i64
      %v19 = arith.constant 1 : i64
      %v20 = arith.constant 4 : i64
      %v21 = func.call @t_expect_eq(%v15, %v18, %v19, %v20) : (i64, i64, i64, i64) -> i64
      %v22 = arith.constant 25 : i64
      %v23 = arith.constant 10 : i64
      %v24 = llvm.call @scmi_message_supported(%v22, %v23) : (i64, i64) -> i64
      %v25 = arith.constant 0 : i64
      %v26 = arith.constant 5 : i64
      %v27 = func.call @t_expect_eq(%v21, %v24, %v25, %v26) : (i64, i64, i64, i64) -> i64
      %v28 = arith.constant 0 : i64
      %v29 = arith.constant 0 : i64
      %v30 = llvm.call @scmi_pinctrl_describe(%v28, %v29, %d) : (i64, i64, !llvm.ptr) -> i64
      %v31 = arith.constant 0 : i64
      %v32 = arith.constant 6 : i64
      %v33 = func.call @t_expect_eq(%v27, %v30, %v31, %v32) : (i64, i64, i64, i64) -> i64
      %v34 = arith.constant 0 : i64
      %v35 = func.call @word(%d, %v34) : (!llvm.ptr, i64) -> i64
      %v36 = arith.constant 1 : i64
      %v37 = arith.constant 7 : i64
      %v38 = func.call @t_expect_eq(%v33, %v35, %v36, %v37) : (i64, i64, i64, i64) -> i64
      %v39 = llvm.mlir.addressof @s_pin_tx : !llvm.ptr
      %v40 = arith.constant 12 : i64
      %v41 = func.call @t_memeq(%dn, %v39, %v40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v42 = arith.extui %v41 : i1 to i64
      %v43 = arith.constant 1 : i64
      %v44 = arith.constant 8 : i64
      %v45 = func.call @t_expect_eq(%v38, %v42, %v43, %v44) : (i64, i64, i64, i64) -> i64
      %v46 = arith.constant 4 : i64
      %v47 = arith.constant 0 : i64
      %v48 = llvm.call @scmi_pinctrl_describe(%v46, %v47, %d) : (i64, i64, !llvm.ptr) -> i64
      %v49 = arith.constant 0 : i64
      %v50 = arith.constant 9 : i64
      %v51 = func.call @t_expect_eq(%v45, %v48, %v49, %v50) : (i64, i64, i64, i64) -> i64
      %v52 = arith.constant 0 : i64
      %v53 = func.call @word(%d, %v52) : (!llvm.ptr, i64) -> i64
      %v54 = arith.constant 2147483649 : i64
      %v55 = arith.constant 10 : i64
      %v56 = func.call @t_expect_eq(%v51, %v53, %v54, %v55) : (i64, i64, i64, i64) -> i64
      %v57 = llvm.mlir.addressof @s_pin_ext : !llvm.ptr
      %v58 = arith.constant 22 : i64
      %v59 = func.call @t_memeq(%dn, %v57, %v58) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v60 = arith.extui %v59 : i1 to i64
      %v61 = arith.constant 1 : i64
      %v62 = arith.constant 11 : i64
      %v63 = func.call @t_expect_eq(%v56, %v60, %v61, %v62) : (i64, i64, i64, i64) -> i64
      %v64 = arith.constant 65538 : i64
      %v65 = arith.constant 2 : i64
      %v66 = llvm.call @scmi_pinctrl_describe(%v64, %v65, %d) : (i64, i64, !llvm.ptr) -> i64
      %v67 = arith.constant 0 : i64
      %v68 = arith.constant 12 : i64
      %v69 = func.call @t_expect_eq(%v63, %v66, %v67, %v68) : (i64, i64, i64, i64) -> i64
      %v70 = arith.constant 0 : i64
      %v71 = func.call @word(%d, %v70) : (!llvm.ptr, i64) -> i64
      %v72 = arith.constant 196613 : i64
      %v73 = arith.constant 13 : i64
      %v74 = func.call @t_expect_eq(%v69, %v71, %v72, %v73) : (i64, i64, i64, i64) -> i64
      %v75 = llvm.mlir.addressof @s_f_gpio : !llvm.ptr
      %v76 = arith.constant 7 : i64
      %v77 = func.call @t_memeq(%dn, %v75, %v76) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v78 = arith.extui %v77 : i1 to i64
      %v79 = arith.constant 1 : i64
      %v80 = arith.constant 14 : i64
      %v81 = func.call @t_expect_eq(%v74, %v78, %v79, %v80) : (i64, i64, i64, i64) -> i64
      %v82 = arith.constant 1 : i64
      %v83 = arith.constant 1 : i64
      %v84 = llvm.call @scmi_pinctrl_describe(%v82, %v83, %d) : (i64, i64, !llvm.ptr) -> i64
      %v85 = arith.constant 0 : i64
      %v86 = arith.constant 15 : i64
      %v87 = func.call @t_expect_eq(%v81, %v84, %v85, %v86) : (i64, i64, i64, i64) -> i64
      %v88 = arith.constant 0 : i64
      %v89 = func.call @word(%d, %v88) : (!llvm.ptr, i64) -> i64
      %v90 = arith.constant 2 : i64
      %v91 = arith.constant 16 : i64
      %v92 = func.call @t_expect_eq(%v87, %v89, %v90, %v91) : (i64, i64, i64, i64) -> i64
      %v93 = arith.constant 9 : i64
      %v94 = arith.constant 0 : i64
      %v95 = llvm.call @scmi_pinctrl_describe(%v93, %v94, %d) : (i64, i64, !llvm.ptr) -> i64
      %v96 = arith.constant -2 : i64
      %v97 = arith.constant 17 : i64
      %v98 = func.call @t_expect_eq(%v92, %v95, %v96, %v97) : (i64, i64, i64, i64) -> i64
      %v99 = arith.constant 0 : i64
      %v100 = arith.constant 3 : i64
      %v101 = llvm.call @scmi_pinctrl_describe(%v99, %v100, %d) : (i64, i64, !llvm.ptr) -> i64
      %v102 = arith.constant -22 : i64
      %v103 = arith.constant 18 : i64
      %v104 = func.call @t_expect_eq(%v98, %v101, %v102, %v103) : (i64, i64, i64, i64) -> i64
      %v105 = arith.constant 2 : i64
      %v106 = arith.constant 2 : i64
      %v107 = arith.constant 8 : i64
      %v108 = llvm.call @scmi_pinctrl_list(%v105, %v106, %ids, %v107) : (i64, i64, !llvm.ptr, i64) -> i64
      %v109 = arith.constant 5 : i64
      %v110 = arith.constant 19 : i64
      %v111 = func.call @t_expect_eq(%v104, %v108, %v109, %v110) : (i64, i64, i64, i64) -> i64
      %v112 = arith.constant 2 : i64
      %v113 = func.call @u16(%ids, %v112) : (!llvm.ptr, i64) -> i64
      %v114 = arith.constant 2 : i64
      %v115 = arith.constant 20 : i64
      %v116 = func.call @t_expect_eq(%v111, %v113, %v114, %v115) : (i64, i64, i64, i64) -> i64
      %v117 = arith.constant 4 : i64
      %v118 = func.call @u16(%ids, %v117) : (!llvm.ptr, i64) -> i64
      %v119 = arith.constant 4 : i64
      %v120 = arith.constant 21 : i64
      %v121 = func.call @t_expect_eq(%v116, %v118, %v119, %v120) : (i64, i64, i64, i64) -> i64
      %v122 = arith.constant 0 : i64
      %v123 = arith.constant 1 : i64
      %v124 = arith.constant 8 : i64
      %v125 = llvm.call @scmi_pinctrl_list(%v122, %v123, %ids, %v124) : (i64, i64, !llvm.ptr, i64) -> i64
      %v126 = arith.constant 2 : i64
      %v127 = arith.constant 22 : i64
      %v128 = func.call @t_expect_eq(%v121, %v125, %v126, %v127) : (i64, i64, i64, i64) -> i64
      %v129 = arith.constant 1 : i64
      %v130 = func.call @u16(%ids, %v129) : (!llvm.ptr, i64) -> i64
      %v131 = arith.constant 1 : i64
      %v132 = arith.constant 23 : i64
      %v133 = func.call @t_expect_eq(%v128, %v130, %v131, %v132) : (i64, i64, i64, i64) -> i64
      %v134 = arith.constant 0 : i64
      %v135 = arith.constant 2 : i64
      %v136 = arith.constant 8 : i64
      %v137 = llvm.call @scmi_pinctrl_list(%v134, %v135, %ids, %v136) : (i64, i64, !llvm.ptr, i64) -> i64
      %v138 = arith.constant 1 : i64
      %v139 = arith.constant 24 : i64
      %v140 = func.call @t_expect_eq(%v133, %v137, %v138, %v139) : (i64, i64, i64, i64) -> i64
      %v141 = arith.constant 0 : i64
      %v142 = func.call @u16(%ids, %v141) : (!llvm.ptr, i64) -> i64
      %v143 = arith.constant 0 : i64
      %v144 = arith.constant 25 : i64
      %v145 = func.call @t_expect_eq(%v140, %v142, %v143, %v144) : (i64, i64, i64, i64) -> i64
      %v146 = arith.constant 7 : i64
      %v147 = arith.constant 1 : i64
      %v148 = arith.constant 8 : i64
      %v149 = llvm.call @scmi_pinctrl_list(%v146, %v147, %ids, %v148) : (i64, i64, !llvm.ptr, i64) -> i64
      %v150 = arith.constant -2 : i64
      %v151 = arith.constant 26 : i64
      %v152 = func.call @t_expect_eq(%v145, %v149, %v150, %v151) : (i64, i64, i64, i64) -> i64
      %v153 = arith.constant 0 : i64
      %v154 = arith.constant 0 : i64
      %v155 = arith.constant 8 : i64
      %v156 = llvm.call @scmi_pinctrl_list(%v153, %v154, %ids, %v155) : (i64, i64, !llvm.ptr, i64) -> i64
      %v157 = arith.constant -22 : i64
      %v158 = arith.constant 27 : i64
      %v159 = func.call @t_expect_eq(%v152, %v156, %v157, %v158) : (i64, i64, i64, i64) -> i64
      %v160 = arith.constant 0 : i64
      %v161 = arith.constant 0 : i64
      %v162 = arith.constant 16 : i64
      %v163 = llvm.call @scmi_pinctrl_settings(%v160, %v161, %cf, %v162, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v164 = arith.constant 8 : i64
      %v165 = arith.constant 28 : i64
      %v166 = func.call @t_expect_eq(%v159, %v163, %v164, %v165) : (i64, i64, i64, i64) -> i64
      %v167 = func.call @fnsel(%fp) : (!llvm.ptr) -> i64
      %v168 = arith.constant 0 : i64
      %v169 = arith.constant 29 : i64
      %v170 = func.call @t_expect_eq(%v166, %v167, %v168, %v169) : (i64, i64, i64, i64) -> i64
      %v171 = arith.constant 0 : i64
      %v172 = func.call @word(%cf, %v171) : (!llvm.ptr, i64) -> i64
      %v173 = arith.constant 2 : i64
      %v174 = arith.constant 30 : i64
      %v175 = func.call @t_expect_eq(%v170, %v172, %v173, %v174) : (i64, i64, i64, i64) -> i64
      %v176 = arith.constant 10 : i64
      %v177 = func.call @word(%cf, %v176) : (!llvm.ptr, i64) -> i64
      %v178 = arith.constant 14 : i64
      %v179 = arith.constant 31 : i64
      %v180 = func.call @t_expect_eq(%v175, %v177, %v178, %v179) : (i64, i64, i64, i64) -> i64
      %v181 = arith.constant 11 : i64
      %v182 = func.call @word(%cf, %v181) : (!llvm.ptr, i64) -> i64
      %v183 = arith.constant 1 : i64
      %v184 = arith.constant 32 : i64
      %v185 = func.call @t_expect_eq(%v180, %v182, %v183, %v184) : (i64, i64, i64, i64) -> i64
      %v186 = arith.constant 14 : i64
      %v187 = func.call @word(%cf, %v186) : (!llvm.ptr, i64) -> i64
      %v188 = arith.constant 18 : i64
      %v189 = arith.constant 33 : i64
      %v190 = func.call @t_expect_eq(%v185, %v187, %v188, %v189) : (i64, i64, i64, i64) -> i64
      %v191 = arith.constant 15 : i64
      %v192 = func.call @word(%cf, %v191) : (!llvm.ptr, i64) -> i64
      %v193 = arith.constant 1 : i64
      %v194 = arith.constant 34 : i64
      %v195 = func.call @t_expect_eq(%v190, %v192, %v193, %v194) : (i64, i64, i64, i64) -> i64
      %v196 = arith.constant 1 : i64
      %v197 = arith.constant 1 : i64
      %v198 = arith.constant 16 : i64
      %v199 = llvm.call @scmi_pinctrl_settings(%v196, %v197, %cf, %v198, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v200 = arith.constant 8 : i64
      %v201 = arith.constant 35 : i64
      %v202 = func.call @t_expect_eq(%v195, %v199, %v200, %v201) : (i64, i64, i64, i64) -> i64
      %v203 = func.call @fnsel(%fp) : (!llvm.ptr) -> i64
      %v204 = arith.constant 4294967295 : i64
      %v205 = arith.constant 36 : i64
      %v206 = func.call @t_expect_eq(%v202, %v203, %v204, %v205) : (i64, i64, i64, i64) -> i64
      %v207 = arith.constant 2 : i64
      %v208 = arith.constant 2 : i64
      %v209 = arith.constant 16 : i64
      %v210 = llvm.call @scmi_pinctrl_settings(%v207, %v208, %cf, %v209, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v211 = arith.constant -22 : i64
      %v212 = arith.constant 37 : i64
      %v213 = func.call @t_expect_eq(%v206, %v210, %v211, %v212) : (i64, i64, i64, i64) -> i64
      %v214 = arith.constant 4 : i64
      %v215 = arith.constant 10000 : i64
      func.call @set_cfg(%cs, %c0, %v214, %v215) : (!llvm.ptr, i64, i64, i64) -> ()
      %v216 = arith.constant 10 : i64
      %v217 = arith.constant 8000 : i64
      func.call @set_cfg(%cs, %c1, %v216, %v217) : (!llvm.ptr, i64, i64, i64) -> ()
      %v218 = arith.constant 2 : i64
      %v219 = arith.constant 0 : i64
      %v220 = arith.constant -1 : i64
      %v221 = arith.constant 2 : i64
      %v222 = llvm.call @scmi_pinctrl_configure(%v218, %v219, %v220, %cs, %v221) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v223 = arith.constant 0 : i64
      %v224 = arith.constant 38 : i64
      %v225 = func.call @t_expect_eq(%v213, %v222, %v223, %v224) : (i64, i64, i64, i64) -> i64
      %v226 = arith.constant 2 : i64
      %v227 = arith.constant 0 : i64
      %v228 = arith.constant 16 : i64
      %v229 = llvm.call @scmi_pinctrl_settings(%v226, %v227, %cf, %v228, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v230 = arith.constant 8 : i64
      %v231 = arith.constant 39 : i64
      %v232 = func.call @t_expect_eq(%v225, %v229, %v230, %v231) : (i64, i64, i64, i64) -> i64
      %v233 = arith.constant 3 : i64
      %v234 = func.call @word(%cf, %v233) : (!llvm.ptr, i64) -> i64
      %v235 = arith.constant 10000 : i64
      %v236 = arith.constant 40 : i64
      %v237 = func.call @t_expect_eq(%v232, %v234, %v235, %v236) : (i64, i64, i64, i64) -> i64
      %v238 = arith.constant 7 : i64
      %v239 = func.call @word(%cf, %v238) : (!llvm.ptr, i64) -> i64
      %v240 = arith.constant 8000 : i64
      %v241 = arith.constant 41 : i64
      %v242 = func.call @t_expect_eq(%v237, %v239, %v240, %v241) : (i64, i64, i64, i64) -> i64
      %v243 = arith.constant 6 : i64
      %v244 = arith.constant 20000 : i64
      func.call @set_cfg(%cs, %c0, %v243, %v244) : (!llvm.ptr, i64, i64, i64) -> ()
      %v245 = arith.constant 2 : i64
      %v246 = arith.constant 0 : i64
      %v247 = arith.constant -1 : i64
      %v248 = arith.constant 1 : i64
      %v249 = llvm.call @scmi_pinctrl_configure(%v245, %v246, %v247, %cs, %v248) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v250 = arith.constant 0 : i64
      %v251 = arith.constant 42 : i64
      %v252 = func.call @t_expect_eq(%v242, %v249, %v250, %v251) : (i64, i64, i64, i64) -> i64
      %v253 = arith.constant 2 : i64
      %v254 = arith.constant 0 : i64
      %v255 = arith.constant 16 : i64
      %v256 = llvm.call @scmi_pinctrl_settings(%v253, %v254, %cf, %v255, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v257 = arith.constant 8 : i64
      %v258 = arith.constant 43 : i64
      %v259 = func.call @t_expect_eq(%v252, %v256, %v257, %v258) : (i64, i64, i64, i64) -> i64
      %v260 = arith.constant 3 : i64
      %v261 = func.call @word(%cf, %v260) : (!llvm.ptr, i64) -> i64
      %v262 = arith.constant 0 : i64
      %v263 = arith.constant 44 : i64
      %v264 = func.call @t_expect_eq(%v259, %v261, %v262, %v263) : (i64, i64, i64, i64) -> i64
      %v265 = arith.constant 5 : i64
      %v266 = func.call @word(%cf, %v265) : (!llvm.ptr, i64) -> i64
      %v267 = arith.constant 20000 : i64
      %v268 = arith.constant 45 : i64
      %v269 = func.call @t_expect_eq(%v264, %v266, %v267, %v268) : (i64, i64, i64, i64) -> i64
      %v270 = arith.constant 2 : i64
      %v271 = arith.constant 0 : i64
      %v272 = arith.constant 2 : i64
      %v273 = arith.constant 0 : i64
      %v274 = llvm.call @scmi_pinctrl_configure(%v270, %v271, %v272, %cs, %v273) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v275 = arith.constant 0 : i64
      %v276 = arith.constant 46 : i64
      %v277 = func.call @t_expect_eq(%v269, %v274, %v275, %v276) : (i64, i64, i64, i64) -> i64
      %v278 = arith.constant 2 : i64
      %v279 = arith.constant 0 : i64
      %v280 = arith.constant 16 : i64
      %v281 = llvm.call @scmi_pinctrl_settings(%v278, %v279, %cf, %v280, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v282 = arith.constant 8 : i64
      %v283 = arith.constant 47 : i64
      %v284 = func.call @t_expect_eq(%v277, %v281, %v282, %v283) : (i64, i64, i64, i64) -> i64
      %v285 = func.call @fnsel(%fp) : (!llvm.ptr) -> i64
      %v286 = arith.constant 2 : i64
      %v287 = arith.constant 48 : i64
      %v288 = func.call @t_expect_eq(%v284, %v285, %v286, %v287) : (i64, i64, i64, i64) -> i64
      %v289 = arith.constant 1 : i64
      %v290 = arith.constant 1 : i64
      %v291 = arith.constant 1 : i64
      %v292 = arith.constant 0 : i64
      %v293 = llvm.call @scmi_pinctrl_configure(%v289, %v290, %v291, %cs, %v292) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v294 = arith.constant 0 : i64
      %v295 = arith.constant 49 : i64
      %v296 = func.call @t_expect_eq(%v288, %v293, %v294, %v295) : (i64, i64, i64, i64) -> i64
      %v297 = arith.constant 3 : i64
      %v298 = arith.constant 0 : i64
      %v299 = arith.constant 16 : i64
      %v300 = llvm.call @scmi_pinctrl_settings(%v297, %v298, %cf, %v299, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v301 = arith.constant 8 : i64
      %v302 = arith.constant 50 : i64
      %v303 = func.call @t_expect_eq(%v296, %v300, %v301, %v302) : (i64, i64, i64, i64) -> i64
      %v304 = func.call @fnsel(%fp) : (!llvm.ptr) -> i64
      %v305 = arith.constant 1 : i64
      %v306 = arith.constant 51 : i64
      %v307 = func.call @t_expect_eq(%v303, %v304, %v305, %v306) : (i64, i64, i64, i64) -> i64
      %v308 = arith.constant 1 : i64
      %v309 = arith.constant 1 : i64
      %v310 = arith.constant 16 : i64
      %v311 = llvm.call @scmi_pinctrl_settings(%v308, %v309, %cf, %v310, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v312 = arith.constant 4 : i64
      %v313 = arith.constant 52 : i64
      %v314 = func.call @t_expect_eq(%v307, %v311, %v312, %v313) : (i64, i64, i64, i64) -> i64
      %v315 = func.call @fnsel(%fp) : (!llvm.ptr) -> i64
      %v316 = arith.constant 1 : i64
      %v317 = arith.constant 53 : i64
      %v318 = func.call @t_expect_eq(%v314, %v315, %v316, %v317) : (i64, i64, i64, i64) -> i64
      %v319 = arith.constant 2 : i64
      %v320 = arith.constant 0 : i64
      %v321 = arith.constant 0 : i64
      %v322 = arith.constant 0 : i64
      %v323 = llvm.call @scmi_pinctrl_configure(%v319, %v320, %v321, %cs, %v322) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v324 = arith.constant -22 : i64
      %v325 = arith.constant 54 : i64
      %v326 = func.call @t_expect_eq(%v318, %v323, %v324, %v325) : (i64, i64, i64, i64) -> i64
      %v327 = arith.constant 14 : i64
      %v328 = arith.constant 1 : i64
      func.call @set_cfg(%cs, %c0, %v327, %v328) : (!llvm.ptr, i64, i64, i64) -> ()
      %v329 = arith.constant 2 : i64
      %v330 = arith.constant 0 : i64
      %v331 = arith.constant -1 : i64
      %v332 = arith.constant 1 : i64
      %v333 = llvm.call @scmi_pinctrl_configure(%v329, %v330, %v331, %cs, %v332) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v334 = arith.constant -22 : i64
      %v335 = arith.constant 55 : i64
      %v336 = func.call @t_expect_eq(%v326, %v333, %v334, %v335) : (i64, i64, i64, i64) -> i64
      %v337 = arith.constant 19 : i64
      %v338 = arith.constant 1 : i64
      func.call @set_cfg(%cs, %c0, %v337, %v338) : (!llvm.ptr, i64, i64, i64) -> ()
      %v339 = arith.constant 2 : i64
      %v340 = arith.constant 0 : i64
      %v341 = arith.constant -1 : i64
      %v342 = arith.constant 1 : i64
      %v343 = llvm.call @scmi_pinctrl_configure(%v339, %v340, %v341, %cs, %v342) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v344 = arith.constant -95 : i64
      %v345 = arith.constant 56 : i64
      %v346 = func.call @t_expect_eq(%v336, %v343, %v344, %v345) : (i64, i64, i64, i64) -> i64
      %v347 = arith.constant 10 : i64
      %v348 = arith.constant 5000 : i64
      func.call @set_cfg(%cs, %c0, %v347, %v348) : (!llvm.ptr, i64, i64, i64) -> ()
      %v349 = arith.constant 2 : i64
      %v350 = arith.constant 0 : i64
      %v351 = arith.constant -1 : i64
      %v352 = arith.constant 1 : i64
      %v353 = llvm.call @scmi_pinctrl_configure(%v349, %v350, %v351, %cs, %v352) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v354 = arith.constant -22 : i64
      %v355 = arith.constant 57 : i64
      %v356 = func.call @t_expect_eq(%v346, %v353, %v354, %v355) : (i64, i64, i64, i64) -> i64
      %v357 = arith.constant 18 : i64
      %v358 = arith.constant 1 : i64
      func.call @set_cfg(%cs, %c0, %v357, %v358) : (!llvm.ptr, i64, i64, i64) -> ()
      %v359 = arith.constant 12 : i64
      %v360 = arith.constant 0 : i64
      func.call @set_cfg(%cs, %c1, %v359, %v360) : (!llvm.ptr, i64, i64, i64) -> ()
      %v361 = arith.constant 2 : i64
      %v362 = arith.constant 0 : i64
      %v363 = arith.constant -1 : i64
      %v364 = arith.constant 2 : i64
      %v365 = llvm.call @scmi_pinctrl_configure(%v361, %v362, %v363, %cs, %v364) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v366 = arith.constant -22 : i64
      %v367 = arith.constant 58 : i64
      %v368 = func.call @t_expect_eq(%v356, %v365, %v366, %v367) : (i64, i64, i64, i64) -> i64
      %v369 = arith.constant 5 : i64
      %v370 = arith.constant 0 : i64
      %v371 = arith.constant -1 : i64
      %v372 = arith.constant 1 : i64
      %v373 = llvm.call @scmi_pinctrl_configure(%v369, %v370, %v371, %cs, %v372) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v374 = arith.constant -16 : i64
      %v375 = arith.constant 59 : i64
      %v376 = func.call @t_expect_eq(%v368, %v373, %v374, %v375) : (i64, i64, i64, i64) -> i64
      %v377 = arith.constant 9 : i64
      %v378 = arith.constant 0 : i64
      %v379 = arith.constant -1 : i64
      %v380 = arith.constant 1 : i64
      %v381 = llvm.call @scmi_pinctrl_configure(%v377, %v378, %v379, %cs, %v380) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v382 = arith.constant -2 : i64
      %v383 = arith.constant 60 : i64
      %v384 = func.call @t_expect_eq(%v376, %v381, %v382, %v383) : (i64, i64, i64, i64) -> i64
      %v385 = arith.constant 2 : i64
      %v386 = arith.constant 2 : i64
      %v387 = arith.constant -1 : i64
      %v388 = arith.constant 1 : i64
      %v389 = llvm.call @scmi_pinctrl_configure(%v385, %v386, %v387, %cs, %v388) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v390 = arith.constant -22 : i64
      %v391 = arith.constant 61 : i64
      %v392 = func.call @t_expect_eq(%v384, %v389, %v390, %v391) : (i64, i64, i64, i64) -> i64
      %v393 = arith.constant 2 : i64
      %v394 = arith.constant 0 : i64
      %v395 = arith.constant -1 : i64
      %v396 = arith.constant 0 : i64
      %v397 = llvm.call @scmi_pinctrl_configure(%v393, %v394, %v395, %cs, %v396) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v398 = arith.constant -22 : i64
      %v399 = arith.constant 62 : i64
      %v400 = func.call @t_expect_eq(%v392, %v397, %v398, %v399) : (i64, i64, i64, i64) -> i64
      %v401 = arith.constant 2 : i64
      %v402 = arith.constant 0 : i64
      %v403 = llvm.call @scmi_pinctrl_request(%v401, %v402) : (i64, i64) -> i64
      %v404 = arith.constant 0 : i64
      %v405 = arith.constant 63 : i64
      %v406 = func.call @t_expect_eq(%v400, %v403, %v404, %v405) : (i64, i64, i64, i64) -> i64
      %v407 = arith.constant 2 : i64
      %v408 = arith.constant 0 : i64
      %v409 = llvm.call @scmi_pinctrl_request(%v407, %v408) : (i64, i64) -> i64
      %v410 = arith.constant 0 : i64
      %v411 = arith.constant 64 : i64
      %v412 = func.call @t_expect_eq(%v406, %v409, %v410, %v411) : (i64, i64, i64, i64) -> i64
      %v413 = arith.constant 2 : i64
      %v414 = arith.constant 0 : i64
      %v415 = llvm.call @scmi_pinctrl_release(%v413, %v414) : (i64, i64) -> i64
      %v416 = arith.constant 0 : i64
      %v417 = arith.constant 65 : i64
      %v418 = func.call @t_expect_eq(%v412, %v415, %v416, %v417) : (i64, i64, i64, i64) -> i64
      %v419 = arith.constant 2 : i64
      %v420 = arith.constant 0 : i64
      %v421 = llvm.call @scmi_pinctrl_release(%v419, %v420) : (i64, i64) -> i64
      %v422 = arith.constant -22 : i64
      %v423 = arith.constant 66 : i64
      %v424 = func.call @t_expect_eq(%v418, %v421, %v422, %v423) : (i64, i64, i64, i64) -> i64
      %v425 = arith.constant 5 : i64
      %v426 = arith.constant 0 : i64
      %v427 = llvm.call @scmi_pinctrl_request(%v425, %v426) : (i64, i64) -> i64
      %v428 = arith.constant -16 : i64
      %v429 = arith.constant 67 : i64
      %v430 = func.call @t_expect_eq(%v424, %v427, %v428, %v429) : (i64, i64, i64, i64) -> i64
      %v431 = arith.constant 0 : i64
      %v432 = arith.constant 1 : i64
      %v433 = llvm.call @scmi_pinctrl_request(%v431, %v432) : (i64, i64) -> i64
      %v434 = arith.constant 0 : i64
      %v435 = arith.constant 68 : i64
      %v436 = func.call @t_expect_eq(%v430, %v433, %v434, %v435) : (i64, i64, i64, i64) -> i64
      %v437 = arith.constant 0 : i64
      %v438 = arith.constant 1 : i64
      %v439 = llvm.call @scmi_pinctrl_release(%v437, %v438) : (i64, i64) -> i64
      %v440 = arith.constant 0 : i64
      %v441 = arith.constant 69 : i64
      %v442 = func.call @t_expect_eq(%v436, %v439, %v440, %v441) : (i64, i64, i64, i64) -> i64
      %v443 = arith.constant 1 : i64
      %v444 = arith.constant 2 : i64
      %v445 = llvm.call @scmi_pinctrl_request(%v443, %v444) : (i64, i64) -> i64
      %v446 = arith.constant -22 : i64
      %v447 = arith.constant 70 : i64
      %v448 = func.call @t_expect_eq(%v442, %v445, %v446, %v447) : (i64, i64, i64, i64) -> i64
      %v449 = arith.constant 1 : i64
      %v450 = arith.constant 1 : i64
      %v451 = arith.constant 4294967295 : i64
      %v452 = arith.constant 0 : i64
      %v453 = llvm.call @scmi_pinctrl_configure(%v449, %v450, %v451, %cs, %v452) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v454 = arith.constant 0 : i64
      %v455 = arith.constant 71 : i64
      %v456 = func.call @t_expect_eq(%v448, %v453, %v454, %v455) : (i64, i64, i64, i64) -> i64
      %v457 = arith.constant 4 : i64
      %v458 = arith.constant 4700 : i64
      func.call @set_cfg(%cs, %c0, %v457, %v458) : (!llvm.ptr, i64, i64, i64) -> ()
      %v459 = arith.constant 10 : i64
      %v460 = arith.constant 4000 : i64
      func.call @set_cfg(%cs, %c1, %v459, %v460) : (!llvm.ptr, i64, i64, i64) -> ()
      %v461 = arith.constant 2 : i64
      %v462 = arith.constant 0 : i64
      %v463 = arith.constant -1 : i64
      %v464 = arith.constant 2 : i64
      %v465 = llvm.call @scmi_pinctrl_configure(%v461, %v462, %v463, %cs, %v464) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %v466 = arith.constant 0 : i64
      %v467 = arith.constant 72 : i64
      %v468 = func.call @t_expect_eq(%v456, %v465, %v466, %v467) : (i64, i64, i64, i64) -> i64
      %v469 = arith.constant 1 : i64
      %v470 = arith.constant 1 : i64
      %v471 = arith.constant 16 : i64
      %v472 = llvm.call @scmi_pinctrl_settings(%v469, %v470, %cf, %v471, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v473 = arith.constant 8 : i64
      %v474 = arith.constant 73 : i64
      %v475 = func.call @t_expect_eq(%v468, %v472, %v473, %v474) : (i64, i64, i64, i64) -> i64
      %fine = arith.cmpi eq, %v475, %c0 : i64
      scf.if %fine {
        %m = llvm.mlir.addressof @m_pinctrl : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %v475 : i64
    }
    return %r : i64
  }
}
