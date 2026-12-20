// virtio-scmi driver (virtio 1.2 §5.17) carrying Arm SCMI messages
// (Arm DEN0056E, SCMI v3.2).  cmdq (0) carries commands: the
// device-readable part is the 32-bit message header and the parameters,
// the device-writable part the header, a signed 32-bit status and the
// return values.  With VIRTIO_SCMI_F_P2A_CHANNELS (0, negotiated when
// offered) eventq (1) carries notifications into eight driver-posted
// 128-byte buffers, reposted as they complete; each notification is
// recorded with its payload in a 16-entry ring read by scmi_event_pop.
// The eventq's completions arrive by interrupt (a one-vector function
// serves both queues on its one MSI-X entry, io/virtio.mlir); recording a
// notification signals @scmi_ev_wait, on which scmi_event_wait sleeps.
// VIRTIO_SCMI_F_SHARED_MEMORY is not negotiated.
//
// Discovery: at probe the Base protocol's version and
// BASE_DISCOVER_LIST_PROTOCOLS (scmi_protocols) are read; the listed ids
// (up to 32) are kept and every helper below except the raw scmi_call
// refuses a protocol other than Base that was not listed (-EOPNOTSUPP)
// without sending it.  Protocols (DEN0056E versions): Power domain 0x11
// v3.1, Performance 0x13 v4.0, Clock 0x14 v3.0, Sensor 0x15 v3.1, Reset
// domain 0x16 v3.1, Voltage domain 0x17 v2.1, Power capping 0x18 v2.0;
// System power 0x12 v2.1 and Pin control 0x19 v1.0 are in
// virtio/scmi_ext.mlir (probe calls its scmi_sys_attach, and
// scmi_event_record hands it every SYSTEM_POWER_STATE_NOTIFIER);
// their notifications arrive through the event ring below.  Every
// command is synchronous (async flags are never set).  Paged descriptions
// (sensor descriptors, clock rates, performance and voltage levels)
// follow DEN0056E §4.5.3.6: index += returned until none remain, one
// request per page, O(entries).
//
// Records (message buffers, parameter and return blocks, the event ring
// slot) are in layout/scmi.mlir.
// Header: message_id bits 7:0, message_type 9:8 (0 command, 3
// notification), protocol_id 17:10, token 27:18.  Each command gets the
// next token (mod 1024); the response must echo id, type, protocol and
// token (-EPROTO otherwise).  Status: SUCCESS 0, NOT_SUPPORTED -1
// (-EOPNOTSUPP), INVALID_PARAMETERS -2 (-EINVAL), DENIED -3 (-EACCES),
// NOT_FOUND -4 (-ENOENT), OUT_OF_RANGE -5 (-ERANGE), BUSY -6 (-EBUSY),
// PROTOCOL_ERROR -10 (-EPROTO), IN_USE -11 (-EBUSY), others -EIO.
//
//   scmi_probe(pci) -> 0|err             bind the first device (device_init);
//                                        -EBUSY for a second one
//   scmi_remove(pci) -> 0|-ENODEV        release the bound device pci
//       (device_remove, io/device.mlir): closed (the posted event buffers
//       complete with an error and are freed), unpublished (later commands
//       answer -ENODEV, scmi_event_wait sleepers are woken and return),
//       the commands inside drained, the protocol list forgotten and the
//       device unbound, so a later one binds and is discovered afresh;
//       notifications already in the ring stay poppable; -ENODEV when pci
//       is not the bound device
//   scmi_present() -> i1
//   scmi_hdr(msg, type, proto, token) -> header
//   scmi_hdr_msg / scmi_hdr_type / scmi_hdr_proto(hdr)
//   scmi_status_errno(status) -> errno
//   scmi_call(proto, msg, params, plen, ret, rcap) -> bytes of return
//       values | err   -ENODEV without a device, -EINVAL for plen above
//       120 or rcap above 120
//   scmi_protocol_version(proto) -> version (major << 16 | minor) | err
//   scmi_message_supported(proto, msg) -> 1 | 0 (NOT_FOUND) | err
//       PROTOCOL_MESSAGE_ATTRIBUTES
//   Base (0x10):
//   scmi_vendor(sub, out) -> 0|err       BASE_DISCOVER_VENDOR (sub 0) or
//       _SUB_VENDOR (sub 1): 16-byte NUL-terminated string
//   scmi_protocols(out, cap) -> count|err   PROTOCOL_ATTRIBUTES, then
//       BASE_DISCOVER_LIST_PROTOCOLS with skip until every id is listed;
//       the first cap ids are stored one per byte
//   Power domain (0x11):
//   scmi_power_state_set(domain, state, async) -> 0|err
//   scmi_power_state_get(domain) -> state|err
//   scmi_power_notify(domain, on) -> 0|err   POWER_STATE_CHANGED events
//   Sensor (0x15):
//   scmi_sensor_list(out, cap) -> count|err  SENSOR_DESCRIPTION_GET pages
//       until none remain; the first cap @scmi_sensor_desc are stored
//   scmi_sensor_read(id, out) -> 0|err   out = @scmi_sensor_reading
//   scmi_sensor_config_set(id, config) -> 0|err   bit 0 enable, bit 1
//       timestamps
//   scmi_sensor_trip_notify(id, on) -> 0|err   SENSOR_TRIP_POINT_EVENTs
//   scmi_sensor_trip_config(id, tp, ctrl, value) -> 0|err   ctrl 0 off,
//       1 rising, 2 falling, 3 both; -EINVAL for tp > 255 or ctrl > 3
//   Any protocol:
//   scmi_advertised(proto) -> i1         listed at probe (Base: always)
//   scmi_proto_attributes(proto) -> attributes | err   PROTOCOL_ATTRIBUTES
//       (bits 15:0: the number of domains, clocks or zones)
//   scmi_domain_attributes(proto, id, out, cap) -> bytes | err   message 3
//       (CLOCK_ATTRIBUTES, <protocol>_DOMAIN_ATTRIBUTES): out =
//       @scmi_clock_attrs / @scmi_perf_attrs / @scmi_reset_attrs /
//       @scmi_voltage_attrs / @scmi_powercap_attrs
//   scmi_describe(proto, id, out, cap, &seg) -> entries | err
//       CLOCK_DESCRIBE_RATES (u64 Hz), PERFORMANCE_DESCRIBE_LEVELS
//       (@scmi_perf_level), VOLTAGE_DESCRIBE_LEVELS (s32 uV) pages; the
//       first cap entries go to out; seg = 1 for a {low, high, step}
//       segment
//   Clock (0x14):
//   scmi_clock_rate_get(id) -> Hz | err
//   scmi_clock_rate_set(id, hz, round) -> 0|err   round 0 down, 1 up, 2
//       closest
//   scmi_clock_enable(id, on) -> 0|err   CLOCK_CONFIG_SET
//   scmi_clock_config_get(id) -> config (bit 0 enabled) | err
//   scmi_clock_notify(id, on) -> 0|err   CLOCK_RATE_CHANGED events
//   Performance (0x13):
//   scmi_perf_level_get(d) -> level | err, scmi_perf_level_set(d, level)
//   scmi_perf_limits_get(d, out) -> 0|err   out = @scmi_pair_p {max, min}
//   scmi_perf_limits_set(d, max, min) -> 0|err
//   scmi_perf_notify(d, level, on) -> 0|err   PERFORMANCE_LIMITS_CHANGED
//       (level 0) or PERFORMANCE_LEVEL_CHANGED (level 1) events
//   Reset (0x16):
//   scmi_reset(d, flags, state) -> 0|err   flags 0 autonomous, 1 explicit
//       assert; state 0 COLD_RESET
//   scmi_reset_notify(d, on) -> 0|err   RESET_ISSUED events
//   Voltage (0x17):
//   scmi_voltage_config_get(d) -> mode | err, scmi_voltage_config_set(d,
//       mode)   0x0 OFF, 0x7 ON
//   scmi_voltage_level_get(d, &uv) -> 0|err, scmi_voltage_level_set(d, uv)
//   Power capping (0x18):
//   scmi_powercap_cap_get(d) -> cap | err, scmi_powercap_cap_set(d, cap)
//   scmi_powercap_pai_get(d) -> us | err, scmi_powercap_pai_set(d, us)
//   scmi_powercap_measure(d, out) -> 0|err   out = @scmi_pair_p {power,
//       pai}
//   scmi_powercap_notify(d, on) -> 0|err   POWERCAP_CAP_CHANGED events
//   scmi_powercap_measure_notify(d, on, low, high) -> 0|err
//       POWERCAP_MEASUREMENTS_CHANGED when the power leaves [low, high]
//   Notifications:
//   scmi_event_record(buf, len) -> 1 when buf held a notification (ring
//       full: dropped, counted in scmi_events_lost), else 0
//   scmi_event_pop(out, payload, cap) -> 1 and out = @scmi_event_info
//       {protocol, message id, payload length}, the first cap payload
//       bytes copied to
//       payload; 0 when the ring is empty
//   scmi_event_wait(out, payload, cap, timeout_ns) -> scmi_event_pop,
//       sleeping until a notification is recorded or timeout_ns passes
//       (task context)
// Operator interface: the shell's `scmi` command (apps/cmd_dev.mlir).
module {
  llvm.mlir.global internal @scmi_claimed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @scmi_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scmi_evq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scmi_token(0 : i64) {alignment = 8 : i64} : i64
  // The bound device and the commands inside scmi_call (io/drvusers.mlir).
  llvm.mlir.global internal @scmi_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scmi_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_gone("scmi: removed\0A\00")
  // Protocols BASE_DISCOVER_LIST_PROTOCOLS listed at probe (the first
  // SCMI_PROTO_MAX ids) and their count.
  llvm.mlir.global internal @scmi_plist(dense<0> : tensor<32xi8>) {alignment = 8 : i64} : !llvm.array<32 x i8>
  llvm.mlir.global internal @scmi_nplist(0 : i64) {alignment = 8 : i64} : i64
  // Event ring: SCMI_RING_SLOTS (16) @scmi_slot of 152 bytes, head
  // (consumer), tail (producer).
  llvm.mlir.global internal @scmi_ring(dense<0> : tensor<304xi64>) {alignment = 8 : i64} : !llvm.array<304 x i64>
  llvm.mlir.global internal @scmi_head(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @scmi_tail(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @scmi_events_lost(0 : i64) {alignment = 8 : i64} : i64
  // Wait object signalled by every recorded notification (sched/wait.mlir).
  llvm.mlir.global internal @scmi_ev_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // -status -> errno: SUCCESS, NOT_SUPPORTED, INVALID_PARAMETERS, DENIED,
  // NOT_FOUND, OUT_OF_RANGE, BUSY, (-7..-9 -EIO), PROTOCOL_ERROR, IN_USE.
  llvm.mlir.global internal constant @scmi_errnos(dense<[0, -95, -22, -13, -2, -34, -16, -5, -5, -5, -71, -16]> : tensor<12xi64>) : !llvm.array<12 x i64>
  llvm.mlir.global internal constant @msg_ready("scmi: ready, base protocol version \00")
  llvm.mlir.global internal constant @msg_protos(", protocols \00")
  llvm.mlir.global internal constant @msg_bad("scmi: setup failed \00")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @virtio_status_errno(i64, !llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @puthex(i64)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @scmi_sys_attach()
  func.func private @scmi_sys_notified(!llvm.ptr, i64)

  func.func @scmi_present() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @scmi_q : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.icmp "ne" %q, %null : !llvm.ptr
    return %r : i1
  }

  func.func @scmi_hdr(%msg: i64, %type: i64, %proto: i64, %token: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c18 = arith.constant 18 : i64
    %m255 = arith.constant 255 : i64
    %m1023 = arith.constant 1023 : i64
    %a = arith.andi %msg, %m255 : i64
    %t0 = arith.andi %type, %c3 : i64
    %t = arith.shli %t0, %c8 : i64
    %p0 = arith.andi %proto, %m255 : i64
    %p = arith.shli %p0, %c10 : i64
    %k0 = arith.andi %token, %m1023 : i64
    %k = arith.shli %k0, %c18 : i64
    %x = arith.ori %a, %t : i64
    %y = arith.ori %x, %p : i64
    %r = arith.ori %y, %k : i64
    return %r : i64
  }
  func.func @scmi_hdr_msg(%h: i64) -> i64 {
    %m = arith.constant 255 : i64
    %r = arith.andi %h, %m : i64
    return %r : i64
  }
  func.func @scmi_hdr_type(%h: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c3 = arith.constant 3 : i64
    %s = arith.shrui %h, %c8 : i64
    %r = arith.andi %s, %c3 : i64
    return %r : i64
  }
  func.func @scmi_hdr_proto(%h: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %m = arith.constant 255 : i64
    %s = arith.shrui %h, %c10 : i64
    %r = arith.andi %s, %m : i64
    return %r : i64
  }

  // Status s indexes @scmi_errnos negated (SCMI codes are 0 or negative).
  func.func @scmi_status_errno(%s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = arith.constant 12 : i64
    %m = arith.subi %c0, %s : i64
    %t = llvm.mlir.addressof @scmi_errnos : !llvm.ptr
    %r = func.call @virtio_status_errno(%m, %t, %n) : (i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @scmi_call(%proto: i64, %msg: i64, %params: !llvm.ptr, %plen: i64, %ret: !llvm.ptr, %rcap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = layout.offset @scmi_cmd::@params
    %c8 = layout.offset @scmi_resp::@ret
    %c120 = layout.constant @SCMI_MSG_MAX
    %qsz = layout.size @scmi_cmd
    %rsz = layout.size @scmi_resp
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %eproto = arith.constant -71 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %req = llvm.alloca %qsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %resp = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pok = arith.cmpi ule, %plen, %c120 : i64
    %rok = arith.cmpi ule, %rcap, %c120 : i64
    %ok = arith.andi %pok, %rok : i1
    %gu = llvm.mlir.addressof @scmi_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @scmi_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %rr = scf.if %noq -> (i64) {
        scf.yield %enodev : i64
      } else {
        %gt = llvm.mlir.addressof @scmi_token : !llvm.ptr
        %tok = llvm.atomicrmw add %gt, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %hdr = func.call @scmi_hdr(%msg, %c0, %proto, %tok) : (i64, i64, i64, i64) -> i64
        %h32 = arith.trunci %hdr : i64 to i32
        layout.store %h32, %req, @scmi_cmd::@hdr : i32, !llvm.ptr
        %pp = layout.addr %req, @scmi_cmd::@params : !llvm.ptr
        "llvm.intr.memcpy"(%pp, %params, %plen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %olen = arith.addi %plen, %c4 : i64
        %ilen = arith.addi %rcap, %c8 : i64
        %tmo = arith.constant 1000000000 : i64
        %got = func.call @vq_request(%q, %req, %olen, %resp, %ilen, %c0, %tmo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        %failed = arith.cmpi slt, %got, %c0 : i64
        %v = scf.if %failed -> (i64) {
          scf.yield %got : i64
        } else {
          %enough = arith.cmpi uge, %got, %c8 : i64
          %v2 = scf.if %enough -> (i64) {
            %rh32 = layout.load %resp, @scmi_resp::@hdr : !llvm.ptr -> i32
            %rh = arith.extui %rh32 : i32 to i64
            %same = arith.cmpi eq, %rh, %hdr : i64
            %sv = layout.load %resp, @scmi_resp::@status : !llvm.ptr -> i32
            %s = arith.extsi %sv : i32 to i64
            %e = func.call @scmi_status_errno(%s) : (i64) -> i64
            %good = arith.cmpi eq, %e, %c0 : i64
            %n = arith.subi %got, %c8 : i64
            scf.if %good {
              %src = layout.addr %resp, @scmi_resp::@ret : !llvm.ptr
              "llvm.intr.memcpy"(%ret, %src, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
            }
            %res = arith.select %good, %n, %e : i64
            %out = arith.select %same, %res, %eproto : i64
            scf.yield %out : i64
          } else {
            scf.yield %eproto : i64
          }
          scf.yield %v2 : i64
        }
        scf.yield %v : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Command whose return values are one 32-bit word: the word | err.
  func.func private @call_u32(%proto: i64, %msg: i64, %params: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %eproto = arith.constant -71 : i64
    %ret = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %n = func.call @gcall(%proto, %msg, %params, %plen, %ret, %c4) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %failed -> (i64) {
      scf.yield %n : i64
    } else {
      %full = arith.cmpi eq, %n, %c4 : i64
      %v = func.call @word(%ret) : (!llvm.ptr) -> i64
      %x = arith.select %full, %v, %eproto : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Command without return values beyond the status: 0 | err.
  func.func private @call_status(%proto: i64, %msg: i64, %params: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @gcall(%proto, %msg, %params, %plen, %null, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %r = arith.select %failed, %n, %c0 : i64
    return %r : i64
  }

  // Single 32-bit parameter or return word.
  func.func private @put_word(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %p : i32, !llvm.ptr
    return
  }
  func.func private @word(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // PROTOCOL_VERSION (message 0) of any protocol.
  func.func @scmi_protocol_version(%proto: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v = func.call @call_u32(%proto, %c0, %null, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
    return %v : i64
  }

  // PROTOCOL_MESSAGE_ATTRIBUTES (message 2): 1 implemented, 0 NOT_FOUND.
  func.func @scmi_message_supported(%proto: i64, %msg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %enoent = arith.constant -2 : i64
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_word(%p, %msg) : (!llvm.ptr, i64) -> ()
    %v = func.call @call_u32(%proto, %c2, %p, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
    %absent = arith.cmpi eq, %v, %enoent : i64
    %failed = arith.cmpi slt, %v, %c0 : i64
    %e = arith.select %absent, %c0, %v : i64
    %r = arith.select %failed, %e, %c1 : i64
    return %r : i64
  }

  // BASE_DISCOVER_VENDOR (sub = 0) / BASE_DISCOVER_SUB_VENDOR (sub = 1):
  // the 16-byte string into out, NUL-terminated.
  func.func @scmi_vendor(%sub: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %eproto = arith.constant -71 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %issub = arith.cmpi ne, %sub, %c0 : i64
    %msg = arith.select %issub, %c4, %c3 : i64
    %n = func.call @scmi_call(%c16, %msg, %null, %c0, %out, %c16) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %full = arith.cmpi eq, %n, %c16 : i64
    %z = arith.constant 0 : i8
    %end = llvm.getelementptr %out[%c15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %z, %end : i8, !llvm.ptr
    %bad = arith.select %full, %c0, %eproto : i64
    %r = arith.select %failed, %n, %bad : i64
    return %r : i64
  }

  // Protocols other than Base: PROTOCOL_ATTRIBUTES for the count, then
  // BASE_DISCOVER_LIST_PROTOCOLS with skip until all are listed.  The first
  // cap ids go to out (one byte each); returns the count.
  func.func @scmi_protocols(%out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c120 = layout.size @scmi_proto_list
    %m255 = arith.constant 255 : i64
    %eproto = arith.constant -71 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c120 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %attrs = func.call @call_u32(%c16, %c1, %null, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
    %afail = arith.cmpi slt, %attrs, %c0 : i64
    %r = scf.if %afail -> (i64) {
      scf.yield %attrs : i64
    } else {
      %total = arith.andi %attrs, %m255 : i64
      %res:2 = scf.while (%skip = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
        %less = arith.cmpi ult, %skip, %total : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %more = arith.andi %less, %clean : i1
        scf.condition(%more) %skip, %err : i64, i64
      } do {
      ^bb0(%sk: i64, %er: i64):
        func.call @put_word(%p, %sk) : (!llvm.ptr, i64) -> ()
        %n = func.call @scmi_call(%c16, %c6, %p, %c4, %buf, %c120) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %failed = arith.cmpi slt, %n, %c0 : i64
        %step:2 = scf.if %failed -> (i64, i64) {
          scf.yield %sk, %n : i64, i64
        } else {
          %num32 = layout.load %buf, @scmi_proto_list::@num_protocols : !llvm.ptr -> i32
          %num = arith.extui %num32 : i32 to i64
          // ids from @ids, padded to whole words: 4 + 4 * ceil(num / 4)
          // bytes, at least one id, at most the rest.
          %w0 = arith.addi %num, %c3 : i64
          %w = arith.shrui %w0, %c1 : i64
          %words = arith.shrui %w, %c1 : i64
          %wb = arith.muli %words, %c4 : i64
          %oids = layout.offset @scmi_proto_list::@ids
          %need = arith.addi %wb, %oids : i64
          %fits = arith.cmpi uge, %n, %need : i64
          %some = arith.cmpi ne, %num, %c0 : i64
          %left = arith.subi %total, %sk : i64
          %inr = arith.cmpi ule, %num, %left : i64
          %g0 = arith.andi %fits, %some : i1
          %good = arith.andi %g0, %inr : i1
          %rr:2 = scf.if %good -> (i64, i64) {
            scf.for %i = %c0 to %num step %c1 : i64 {
              %k = arith.addi %sk, %i : i64
              %room = arith.cmpi ult, %k, %cap : i64
              scf.if %room {
                %src = layout.addr %buf, @scmi_proto_list::@ids[%i] : !llvm.ptr
                %b = llvm.load %src : !llvm.ptr -> i8
                %dst = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                llvm.store %b, %dst : i8, !llvm.ptr
              }
            }
            %nsk = arith.addi %sk, %num : i64
            scf.yield %nsk, %c0 : i64, i64
          } else {
            scf.yield %sk, %eproto : i64, i64
          }
          scf.yield %rr#0, %rr#1 : i64, i64
        }
        scf.yield %step#0, %step#1 : i64, i64
      }
      %bad = arith.cmpi ne, %res#1, %c0 : i64
      %x = arith.select %bad, %res#1, %total : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // POWER_STATE_SET (flags bit 0 = async).
  func.func @scmi_power_state_set(%domain: i64, %state: i64, %async: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c12 = layout.size @scmi_power_state_set_p
    %c17 = arith.constant 17 : i64
    %p = llvm.alloca %c12 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %fl = arith.andi %async, %c1 : i64
    %fl32 = arith.trunci %fl : i64 to i32
    %dom32 = arith.trunci %domain : i64 to i32
    %st32 = arith.trunci %state : i64 to i32
    layout.store %fl32, %p, @scmi_power_state_set_p::@flags : i32, !llvm.ptr
    layout.store %dom32, %p, @scmi_power_state_set_p::@domain : i32, !llvm.ptr
    layout.store %st32, %p, @scmi_power_state_set_p::@state : i32, !llvm.ptr
    %r = func.call @call_status(%c17, %c4, %p, %c12) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // POWER_STATE_GET: the domain's power state | err.
  func.func @scmi_power_state_get(%domain: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c17 = arith.constant 17 : i64
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_word(%p, %domain) : (!llvm.ptr, i64) -> ()
    %r = func.call @call_u32(%c17, %c5, %p, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Fills a two-word parameter block {a, b}.
  func.func private @put_pair(%p: !llvm.ptr, %a: i64, %b: i64) {
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    layout.store %a32, %p, @scmi_pair_p::@a : i32, !llvm.ptr
    layout.store %b32, %p, @scmi_pair_p::@b : i32, !llvm.ptr
    return
  }

  // Two-word status-only command {a, b} of protocol proto.
  func.func private @call_pair(%proto: i64, %msg: i64, %a: i64, %b: i64) -> i64 {
    %c8 = layout.size @scmi_pair_p
    %p = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_pair(%p, %a, %b) : (!llvm.ptr, i64, i64) -> ()
    %r = func.call @call_status(%proto, %msg, %p, %c8) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // POWER_STATE_NOTIFY: POWER_STATE_CHANGED notifications for the domain
  // on (1) or off (0).
  func.func @scmi_power_notify(%domain: i64, %on: i64) -> i64 {
    %c17 = arith.constant 17 : i64
    %c6 = arith.constant 6 : i64
    %r = func.call @call_pair(%c17, %c6, %domain, %on) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // SENSOR_DESCRIPTION_GET from index 0 until no descriptor remains; the
  // first cap @scmi_sensor_desc go to out; returns the sensor count.
  func.func @scmi_sensor_list(%out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %c28 = layout.size @scmi_sensor_desc
    %c120 = layout.constant @SCMI_MSG_MAX
    %odesc = layout.offset @scmi_sensor_desc_ret::@desc
    %m12 = arith.constant 4095 : i64
    %eproto = arith.constant -71 : i64
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c120 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    // (next index, descriptors remaining (1 before the first call), error)
    %res:3 = scf.while (%idx = %c0, %rem = %c1, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %some = arith.cmpi ne, %rem, %c0 : i64
      %clean = arith.cmpi eq, %err, %c0 : i64
      %more = arith.andi %some, %clean : i1
      scf.condition(%more) %idx, %rem, %err : i64, i64, i64
    } do {
    ^bb0(%ix: i64, %rm: i64, %er: i64):
      func.call @put_word(%p, %ix) : (!llvm.ptr, i64) -> ()
      %n = func.call @gcall(%c21, %c3, %p, %c4, %buf, %c120) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %failed = arith.cmpi slt, %n, %c0 : i64
      %step:3 = scf.if %failed -> (i64, i64, i64) {
        scf.yield %ix, %rm, %n : i64, i64, i64
      } else {
        %flags32 = layout.load %buf, @scmi_sensor_desc_ret::@num_flags : !llvm.ptr -> i32
        %flags = arith.extui %flags32 : i32 to i64
        %got = arith.andi %flags, %m12 : i64
        %left = arith.shrui %flags, %c16 : i64
        %db = arith.muli %got, %c28 : i64
        %need = arith.addi %db, %odesc : i64
        %fits = arith.cmpi uge, %n, %need : i64
        %stuck0 = arith.cmpi eq, %got, %c0 : i64
        %stuck1 = arith.cmpi ne, %left, %c0 : i64
        %stuck = arith.andi %stuck0, %stuck1 : i1
        %t = arith.constant true
        %moving = arith.xori %stuck, %t : i1
        %good = arith.andi %fits, %moving : i1
        %rr:3 = scf.if %good -> (i64, i64, i64) {
          scf.for %i = %c0 to %got step %c1 : i64 {
            %k = arith.addi %ix, %i : i64
            %room = arith.cmpi ult, %k, %cap : i64
            scf.if %room {
              %so0 = arith.muli %i, %c28 : i64
              %so = arith.addi %so0, %odesc : i64
              %src = llvm.getelementptr %buf[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %do = arith.muli %k, %c28 : i64
              %dst = llvm.getelementptr %out[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              "llvm.intr.memcpy"(%dst, %src, %c28) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
            }
          }
          %nix = arith.addi %ix, %got : i64
          scf.yield %nix, %left, %c0 : i64, i64, i64
        } else {
          scf.yield %ix, %rm, %eproto : i64, i64, i64
        }
        scf.yield %rr#0, %rr#1, %rr#2 : i64, i64, i64
      }
      scf.yield %step#0, %step#1, %step#2 : i64, i64, i64
    }
    %bad = arith.cmpi ne, %res#2, %c0 : i64
    %r = arith.select %bad, %res#2, %res#0 : i64
    return %r : i64
  }

  // SENSOR_READING_GET (synchronous, parameters {sensor_id, flags 0}):
  // out = @scmi_sensor_reading.
  func.func @scmi_sensor_read(%id: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c8 = layout.size @scmi_pair_p
    %c16 = layout.size @scmi_sensor_reading
    %c21 = arith.constant 21 : i64
    %eproto = arith.constant -71 : i64
    %p = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @put_pair(%p, %id, %c0) : (!llvm.ptr, i64, i64) -> ()
    %n = func.call @gcall(%c21, %c6, %p, %c8, %buf, %c16) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %full = arith.cmpi eq, %n, %c16 : i64
    scf.if %full {
      %v = layout.load %buf, @scmi_sensor_reading::@value : !llvm.ptr -> i64
      layout.store %v, %out, @scmi_sensor_reading::@value : i64, !llvm.ptr
      %ts = layout.load %buf, @scmi_sensor_reading::@timestamp : !llvm.ptr -> i64
      layout.store %ts, %out, @scmi_sensor_reading::@timestamp : i64, !llvm.ptr
    }
    %bad = arith.select %full, %c0, %eproto : i64
    %r = arith.select %failed, %n, %bad : i64
    return %r : i64
  }

  // SENSOR_CONFIG_SET: bit 0 enable, bit 1 timestamps, bits 31:11 update
  // interval (0 keeps it).
  func.func @scmi_sensor_config_set(%id: i64, %config: i64) -> i64 {
    %c21 = arith.constant 21 : i64
    %c10 = arith.constant 10 : i64
    %r = func.call @call_pair(%c21, %c10, %id, %config) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // SENSOR_TRIP_POINT_NOTIFY: SENSOR_TRIP_POINT_EVENT notifications for the
  // sensor on (1) or off (0).
  func.func @scmi_sensor_trip_notify(%id: i64, %on: i64) -> i64 {
    %c21 = arith.constant 21 : i64
    %c4 = arith.constant 4 : i64
    %r = func.call @call_pair(%c21, %c4, %id, %on) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // SENSOR_TRIP_POINT_CONFIG: trip point tp (< 256) at value, armed for
  // ctrl 0 off, 1 rising, 2 falling, 3 both (-EINVAL otherwise).
  func.func @scmi_sensor_trip_config(%id: i64, %tp: i64, %ctrl: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = layout.size @scmi_trip_config_p
    %c21 = arith.constant 21 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %tpok = arith.cmpi ule, %tp, %c255 : i64
    %cok = arith.cmpi ule, %ctrl, %c3 : i64
    %ok = arith.andi %tpok, %cok : i1
    %r = scf.if %ok -> (i64) {
      %p = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %ts = arith.shli %tp, %c4 : i64
      %ev = arith.ori %ts, %ctrl : i64
      %hi = arith.shrui %value, %c32 : i64
      %id32 = arith.trunci %id : i64 to i32
      %ev32 = arith.trunci %ev : i64 to i32
      %lo32 = arith.trunci %value : i64 to i32
      %hi32 = arith.trunci %hi : i64 to i32
      layout.store %id32, %p, @scmi_trip_config_p::@sensor_id : i32, !llvm.ptr
      layout.store %ev32, %p, @scmi_trip_config_p::@event_control : i32, !llvm.ptr
      layout.store %lo32, %p, @scmi_trip_config_p::@value_low : i32, !llvm.ptr
      layout.store %hi32, %p, @scmi_trip_config_p::@value_high : i32, !llvm.ptr
      %x = func.call @call_status(%c21, %c5, %p, %c16) : (i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- protocol discovery ----------------------------------------------===//

  // Protocol proto was listed by BASE_DISCOVER_LIST_PROTOCOLS at probe
  // (Base always).  O(listed protocols).
  func.func @scmi_advertised(%proto: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %base = layout.constant @SCMI_BASE
    %isbase = arith.cmpi eq, %proto, %base : i64
    %gn = llvm.mlir.addressof @scmi_nplist : !llvm.ptr
    %n = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %gl = llvm.mlir.addressof @scmi_plist : !llvm.ptr
    %hits = scf.for %i = %c0 to %n step %c1 iter_args(%h = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %gl[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %id = arith.extui %b : i8 to i64
      %eq = arith.cmpi eq, %id, %proto : i64
      %x = arith.extui %eq : i1 to i64
      %h1 = arith.ori %h, %x : i64
      scf.yield %h1 : i64
    }
    %listed = arith.cmpi ne, %hits, %c0 : i64
    %r = arith.ori %isbase, %listed : i1
    return %r : i1
  }

  // scmi_call for an advertised protocol, else -EOPNOTSUPP.
  func.func private @gcall(%proto: i64, %msg: i64, %params: !llvm.ptr, %plen: i64, %ret: !llvm.ptr, %rcap: i64) -> i64 {
    %eopnotsupp = arith.constant -95 : i64
    %adv = func.call @scmi_advertised(%proto) : (i64) -> i1
    %r = scf.if %adv -> (i64) {
      %x = func.call @scmi_call(%proto, %msg, %params, %plen, %ret, %rcap) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %eopnotsupp : i64
    }
    return %r : i64
  }

  // PROTOCOL_ATTRIBUTES (message 1): the attributes word (bits 15:0 the
  // domain, clock or zone count of protocols 0x11..0x18) | err.
  func.func @scmi_proto_attributes(%proto: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v = func.call @call_u32(%proto, %c1, %null, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
    return %v : i64
  }

  // Domain attributes (message 3 of every domain protocol, parameter the
  // domain id): the return values (@scmi_clock_attrs, @scmi_perf_attrs,
  // @scmi_reset_attrs, @scmi_voltage_attrs, @scmi_powercap_attrs) into out
  // (cap bytes); returns their length | err.
  func.func @scmi_domain_attributes(%proto: i64, %id: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_word(%p, %id) : (!llvm.ptr, i64) -> ()
    %n = func.call @gcall(%proto, %c3, %p, %c4, %out, %cap) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %n : i64
  }

  // Entry bytes of the describe command (message 4): clock rates 8,
  // performance levels 20 (@scmi_perf_level), voltage levels 4; 0 for
  // other protocols.
  func.func private @describe_size(%proto: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c20 = layout.size @scmi_perf_level
    %pclk = layout.constant @SCMI_CLOCK
    %pperf = layout.constant @SCMI_PERF
    %pvolt = layout.constant @SCMI_VOLTAGE
    %isc = arith.cmpi eq, %proto, %pclk : i64
    %isp = arith.cmpi eq, %proto, %pperf : i64
    %isv = arith.cmpi eq, %proto, %pvolt : i64
    %a = arith.select %isv, %c4, %c0 : i64
    %b = arith.select %isp, %c20, %a : i64
    %r = arith.select %isc, %c8, %b : i64
    return %r : i64
  }

  // CLOCK_DESCRIBE_RATES / PERFORMANCE_DESCRIBE_LEVELS /
  // VOLTAGE_DESCRIBE_LEVELS ({id, index}) from index 0 until none remain
  // (DEN0056E §4.5.3.6 pseudocode): the first cap entries (rates as u64 Hz,
  // @scmi_perf_level, voltages as s32 uV) into out; *seg = 1 when the
  // reply is one {lowest, highest, step} segment (clock, voltage: 3
  // entries), else 0.  Returns the entry count | err (-EINVAL for other
  // protocols).  O(entries) bytes, one request per page.
  func.func @scmi_describe(%proto: i64, %id: i64, %out: !llvm.ptr, %cap: i64, %seg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %m12 = arith.constant 4095 : i64
    %c120 = layout.constant @SCMI_MSG_MAX
    %c8p = layout.size @scmi_pair_p
    %oent = layout.offset @scmi_describe_ret::@entries
    %pperf = layout.constant @SCMI_PERF
    %einval = arith.constant -22 : i64
    %eproto = arith.constant -71 : i64
    %true = arith.constant true
    llvm.store %c0, %seg : i64, !llvm.ptr
    %esz = func.call @describe_size(%proto) : (i64) -> i64
    %known = arith.cmpi ne, %esz, %c0 : i64
    %segfmt = arith.cmpi ne, %proto, %pperf : i64
    %r = scf.if %known -> (i64) {
      %p = llvm.alloca %c8p x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %buf = llvm.alloca %c120 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %c4m = arith.constant 4 : i64
      // (next index, entries remaining (1 before the first call), error)
      %res:3 = scf.while (%idx = %c0, %rem = %c1, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %some = arith.cmpi ne, %rem, %c0 : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %more = arith.andi %some, %clean : i1
        scf.condition(%more) %idx, %rem, %err : i64, i64, i64
      } do {
      ^bb0(%ix: i64, %rm: i64, %er: i64):
        func.call @put_pair(%p, %id, %ix) : (!llvm.ptr, i64, i64) -> ()
        %n = func.call @gcall(%proto, %c4m, %p, %c8p, %buf, %c120) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %failed = arith.cmpi slt, %n, %c0 : i64
        %step:3 = scf.if %failed -> (i64, i64, i64) {
          scf.yield %ix, %rm, %n : i64, i64, i64
        } else {
          %f32 = layout.load %buf, @scmi_describe_ret::@num_flags : !llvm.ptr -> i32
          %flags = arith.extui %f32 : i32 to i64
          %got = arith.andi %flags, %m12 : i64
          %left0 = arith.shrui %flags, %c16 : i64
          %sb0 = arith.shrui %flags, %c12 : i64
          %sb = arith.andi %sb0, %c1 : i64
          %issegb = arith.cmpi ne, %sb, %c0 : i64
          %isseg = arith.andi %issegb, %segfmt : i1
          %left = arith.select %isseg, %c0, %left0 : i64
          %eb = arith.muli %got, %esz : i64
          %need = arith.addi %eb, %oent : i64
          %fits = arith.cmpi uge, %n, %need : i64
          %stuck0 = arith.cmpi eq, %got, %c0 : i64
          %stuck1 = arith.cmpi ne, %left, %c0 : i64
          %stuck = arith.andi %stuck0, %stuck1 : i1
          %moving = arith.xori %stuck, %true : i1
          %good = arith.andi %fits, %moving : i1
          %rr:3 = scf.if %good -> (i64, i64, i64) {
            scf.if %isseg {
              llvm.store %c1, %seg : i64, !llvm.ptr
            }
            scf.for %i = %c0 to %got step %c1 : i64 {
              %k = arith.addi %ix, %i : i64
              %room = arith.cmpi ult, %k, %cap : i64
              scf.if %room {
                %so0 = arith.muli %i, %esz : i64
                %so = arith.addi %so0, %oent : i64
                %src = llvm.getelementptr %buf[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %do = arith.muli %k, %esz : i64
                %dst = llvm.getelementptr %out[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                "llvm.intr.memcpy"(%dst, %src, %esz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
              }
            }
            %nix = arith.addi %ix, %got : i64
            scf.yield %nix, %left, %c0 : i64, i64, i64
          } else {
            scf.yield %ix, %rm, %eproto : i64, i64, i64
          }
          scf.yield %rr#0, %rr#1, %rr#2 : i64, i64, i64
        }
        scf.yield %step#0, %step#1, %step#2 : i64, i64, i64
      }
      %bad = arith.cmpi ne, %res#2, %c0 : i64
      %x = arith.select %bad, %res#2, %res#0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Status-only commands of three and four words.
  func.func private @call_triple(%proto: i64, %msg: i64, %a: i64, %b: i64, %c: i64) -> i64 {
    %c12 = layout.size @scmi_triple_p
    %p = llvm.alloca %c12 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    %c32 = arith.trunci %c : i64 to i32
    layout.store %a32, %p, @scmi_triple_p::@a : i32, !llvm.ptr
    layout.store %b32, %p, @scmi_triple_p::@b : i32, !llvm.ptr
    layout.store %c32, %p, @scmi_triple_p::@c : i32, !llvm.ptr
    %r = func.call @call_status(%proto, %msg, %p, %c12) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @call_quad(%proto: i64, %msg: i64, %a: i64, %b: i64, %c: i64, %d: i64) -> i64 {
    %c16 = layout.size @scmi_quad_p
    %p = llvm.alloca %c16 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    %c32 = arith.trunci %c : i64 to i32
    %d32 = arith.trunci %d : i64 to i32
    layout.store %a32, %p, @scmi_quad_p::@a : i32, !llvm.ptr
    layout.store %b32, %p, @scmi_quad_p::@b : i32, !llvm.ptr
    layout.store %c32, %p, @scmi_quad_p::@c : i32, !llvm.ptr
    layout.store %d32, %p, @scmi_quad_p::@d : i32, !llvm.ptr
    %r = func.call @call_status(%proto, %msg, %p, %c16) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Command {id} (or {id, 0} with two) returning exactly n bytes into out:
  // 0 | err.
  func.func private @call_ret(%proto: i64, %msg: i64, %id: i64, %words: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = layout.size @scmi_pair_p
    %eproto = arith.constant -71 : i64
    %p = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_pair(%p, %id, %c0) : (!llvm.ptr, i64, i64) -> ()
    %plen = arith.muli %words, %c4 : i64
    %got = func.call @gcall(%proto, %msg, %p, %plen, %out, %n) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi slt, %got, %c0 : i64
    %full = arith.cmpi eq, %got, %n : i64
    %bad = arith.select %full, %c0, %eproto : i64
    %r = arith.select %failed, %got, %bad : i64
    return %r : i64
  }

  //===-- clock (0x14, §4.6) ----------------------------------------------===//

  // CLOCK_RATE_GET: the rate in Hz | err.
  func.func @scmi_clock_rate_get(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c8 = layout.size @scmi_pair_p
    %pc = layout.constant @SCMI_CLOCK
    %ret = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %e = func.call @call_ret(%pc, %c6, %id, %c1, %ret, %c8) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %lo32 = layout.load %ret, @scmi_pair_p::@a : !llvm.ptr -> i32
    %hi32 = layout.load %ret, @scmi_pair_p::@b : !llvm.ptr -> i32
    %lo = arith.extui %lo32 : i32 to i64
    %hi = arith.extui %hi32 : i32 to i64
    %h = arith.shli %hi, %c32 : i64
    %rate = arith.ori %h, %lo : i64
    %failed = arith.cmpi slt, %e, %c0 : i64
    %r = arith.select %failed, %e, %rate : i64
    return %r : i64
  }

  // CLOCK_RATE_SET (synchronous) of rate Hz; round 0 down, 1 up, 2 to the
  // closest physical rate (flags bits 3:2), -EINVAL otherwise.
  func.func @scmi_clock_rate_set(%id: i64, %rate: i64, %round: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %pc = layout.constant @SCMI_CLOCK
    %ok = arith.cmpi ule, %round, %c2 : i64
    %r = scf.if %ok -> (i64) {
      %down = arith.cmpi eq, %round, %c0 : i64
      %auto = arith.cmpi eq, %round, %c2 : i64
      %f0 = arith.select %down, %c0, %c4 : i64
      %fl = arith.select %auto, %c8, %f0 : i64
      %hi = arith.shrui %rate, %c32 : i64
      %x = func.call @call_quad(%pc, %c5, %fl, %id, %rate, %hi) : (i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // CLOCK_CONFIG_SET {id, enable (bits 1:0), extended value 0}.
  func.func @scmi_clock_enable(%id: i64, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %pc = layout.constant @SCMI_CLOCK
    %en = arith.andi %on, %c1 : i64
    %r = func.call @call_triple(%pc, %c7, %id, %en, %c0) : (i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // CLOCK_CONFIG_GET {id, flags 0}: the config word (bit 0 enabled) | err.
  func.func @scmi_clock_config_get(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %c12 = layout.size @scmi_triple_p
    %pc = layout.constant @SCMI_CLOCK
    %ret = llvm.alloca %c12 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %e = func.call @call_ret(%pc, %c11, %id, %c2, %ret, %c12) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %cfg32 = layout.load %ret, @scmi_triple_p::@b : !llvm.ptr -> i32
    %cfg = arith.extui %cfg32 : i32 to i64
    %failed = arith.cmpi slt, %e, %c0 : i64
    %r = arith.select %failed, %e, %cfg : i64
    return %r : i64
  }

  // CLOCK_RATE_NOTIFY: CLOCK_RATE_CHANGED notifications on (1) / off (0).
  func.func @scmi_clock_notify(%id: i64, %on: i64) -> i64 {
    %c9 = arith.constant 9 : i64
    %pc = layout.constant @SCMI_CLOCK
    %r = func.call @call_pair(%pc, %c9, %id, %on) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  //===-- performance (0x13, §4.5) ----------------------------------------===//

  // PERFORMANCE_LEVEL_GET: the level | err.
  func.func @scmi_perf_level_get(%d: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %pp = layout.constant @SCMI_PERF
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_word(%p, %d) : (!llvm.ptr, i64) -> ()
    %r = func.call @call_u32(%pp, %c8, %p, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // PERFORMANCE_LEVEL_SET.
  func.func @scmi_perf_level_set(%d: i64, %level: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %pp = layout.constant @SCMI_PERF
    %r = func.call @call_pair(%pp, %c7, %d, %level) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // PERFORMANCE_LIMITS_GET: out = @scmi_pair_p {range_max, range_min}.
  func.func @scmi_perf_limits_get(%d: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = layout.size @scmi_pair_p
    %pp = layout.constant @SCMI_PERF
    %r = func.call @call_ret(%pp, %c6, %d, %c1, %out, %c8) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // PERFORMANCE_LIMITS_SET {domain, range_max, range_min} (0 keeps one).
  func.func @scmi_perf_limits_set(%d: i64, %max: i64, %min: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %pp = layout.constant @SCMI_PERF
    %r = func.call @call_triple(%pp, %c5, %d, %max, %min) : (i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // PERFORMANCE_NOTIFY_LIMITS (level 0) / PERFORMANCE_NOTIFY_LEVEL (level
  // 1): PERFORMANCE_LIMITS_CHANGED / _LEVEL_CHANGED on (1) / off (0).
  func.func @scmi_perf_notify(%d: i64, %level: i64, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %pp = layout.constant @SCMI_PERF
    %lv = arith.cmpi ne, %level, %c0 : i64
    %msg = arith.select %lv, %c10, %c9 : i64
    %r = func.call @call_pair(%pp, %msg, %d, %on) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  //===-- reset (0x16, §4.8) ----------------------------------------------===//

  // RESET {domain, flags (0 autonomous, 1 explicit assert, 2 async),
  // reset_state (31 IMPLEMENTATION defined, 30:0 id; 0 COLD_RESET)}.
  func.func @scmi_reset(%d: i64, %flags: i64, %state: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %pr = layout.constant @SCMI_RESET
    %r = func.call @call_triple(%pr, %c4, %d, %flags, %state) : (i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // RESET_NOTIFY: RESET_ISSUED notifications on (1) / off (0).
  func.func @scmi_reset_notify(%d: i64, %on: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %pr = layout.constant @SCMI_RESET
    %r = func.call @call_pair(%pr, %c5, %d, %on) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  //===-- voltage (0x17, §4.9) --------------------------------------------===//

  // VOLTAGE_CONFIG_GET: the mode (Table 22: 0x0 OFF, 0x7 ON) | err.
  func.func @scmi_voltage_config_get(%d: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %pv = layout.constant @SCMI_VOLTAGE
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_word(%p, %d) : (!llvm.ptr, i64) -> ()
    %r = func.call @call_u32(%pv, %c6, %p, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // VOLTAGE_CONFIG_SET {domain, mode}.
  func.func @scmi_voltage_config_set(%d: i64, %mode: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %pv = layout.constant @SCMI_VOLTAGE
    %r = func.call @call_pair(%pv, %c5, %d, %mode) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // VOLTAGE_LEVEL_GET: *out = the level in uV (signed); 0 | err.
  func.func @scmi_voltage_level_get(%d: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %pv = layout.constant @SCMI_VOLTAGE
    %ret = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %e = func.call @call_ret(%pv, %c8, %d, %c1, %ret, %c4) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    scf.if %ok {
      %v32 = llvm.load %ret : !llvm.ptr -> i32
      %v = arith.extsi %v32 : i32 to i64
      llvm.store %v, %out : i64, !llvm.ptr
    }
    return %e : i64
  }

  // VOLTAGE_LEVEL_SET (synchronous) to uv microvolts.
  func.func @scmi_voltage_level_set(%d: i64, %uv: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %pv = layout.constant @SCMI_VOLTAGE
    %r = func.call @call_triple(%pv, %c7, %d, %c0, %uv) : (i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  //===-- power capping (0x18, §4.10) -------------------------------------===//

  func.func private @pc_get(%msg: i64, %d: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %pp = layout.constant @SCMI_POWERCAP
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_word(%p, %d) : (!llvm.ptr, i64) -> ()
    %r = func.call @call_u32(%pp, %msg, %p, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // POWERCAP_CAP_GET: the enforced cap (0: capping off) | err.
  func.func @scmi_powercap_cap_get(%d: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %r = func.call @pc_get(%c4, %d) : (i64, i64) -> i64
    return %r : i64
  }

  // POWERCAP_CAP_SET (synchronous) {domain, flags 0, cap}.
  func.func @scmi_powercap_cap_set(%d: i64, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %pp = layout.constant @SCMI_POWERCAP
    %r = func.call @call_triple(%pp, %c5, %d, %c0, %cap) : (i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // POWERCAP_PAI_GET: the power averaging interval in us | err.
  func.func @scmi_powercap_pai_get(%d: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %r = func.call @pc_get(%c6, %d) : (i64, i64) -> i64
    return %r : i64
  }

  // POWERCAP_PAI_SET {domain, flags 0, pai}.
  func.func @scmi_powercap_pai_set(%d: i64, %pai: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %pp = layout.constant @SCMI_POWERCAP
    %r = func.call @call_triple(%pp, %c7, %d, %c0, %pai) : (i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // POWERCAP_MEASUREMENTS_GET: out = @scmi_pair_p {power, pai}.
  func.func @scmi_powercap_measure(%d: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c8 = layout.size @scmi_pair_p
    %pp = layout.constant @SCMI_POWERCAP
    %r = func.call @call_ret(%pp, %c9, %d, %c1, %out, %c8) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // POWERCAP_CAP_NOTIFY: POWERCAP_CAP_CHANGED notifications on / off.
  func.func @scmi_powercap_notify(%d: i64, %on: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %pp = layout.constant @SCMI_POWERCAP
    %r = func.call @call_pair(%pp, %c10, %d, %on) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // POWERCAP_MEASUREMENTS_NOTIFY {domain, on, low, high}:
  // POWERCAP_MEASUREMENTS_CHANGED when the power leaves [low, high].
  func.func @scmi_powercap_measure_notify(%d: i64, %on: i64, %low: i64, %high: i64) -> i64 {
    %c11 = arith.constant 11 : i64
    %pp = layout.constant @SCMI_POWERCAP
    %r = func.call @call_quad(%pp, %c11, %d, %on, %low, %high) : (i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // Ring slot of position i.
  func.func private @slot(%i: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %n = layout.constant @SCMI_RING_SLOTS
    %c15 = arith.subi %n, %c1 : i64
    %c152 = layout.size @scmi_slot
    %s = arith.andi %i, %c15 : i64
    %o = arith.muli %s, %c152 : i64
    %ring = llvm.mlir.addressof @scmi_ring : !llvm.ptr
    %p = llvm.getelementptr %ring[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @scmi_event_record(%buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = layout.offset @scmi_notif::@payload
    %c16 = layout.constant @SCMI_RING_SLOTS
    %nsz = layout.size @scmi_notif
    %c124 = arith.subi %nsz, %c4 : i64
    %big = arith.cmpi uge, %len, %c4 : i64
    %r = scf.if %big -> (i64) {
      %h32 = layout.load %buf, @scmi_notif::@hdr : !llvm.ptr -> i32
      %h = arith.extui %h32 : i32 to i64
      %t = func.call @scmi_hdr_type(%h) : (i64) -> i64
      %notif = arith.cmpi eq, %t, %c3 : i64
      %rr = scf.if %notif -> (i64) {
        // SYSTEM_POWER_STATE_NOTIFIER (protocol 0x12, message 0) also goes
        // to the power task (virtio/scmi_ext.mlir), ring full or not.
        %sp = func.call @scmi_hdr_proto(%h) : (i64) -> i64
        %sm = func.call @scmi_hdr_msg(%h) : (i64) -> i64
        %psys = layout.constant @SCMI_SYSTEM
        %issys = arith.cmpi eq, %sp, %psys : i64
        %msg0 = arith.cmpi eq, %sm, %c0 : i64
        %sysn = arith.andi %issys, %msg0 : i1
        scf.if %sysn {
          %spl = layout.addr %buf, @scmi_notif::@payload : !llvm.ptr
          %slen = arith.subi %len, %c4 : i64
          func.call @scmi_sys_notified(%spl, %slen) : (!llvm.ptr, i64) -> ()
        }
        %gh = llvm.mlir.addressof @scmi_head : !llvm.ptr
        %gt = llvm.mlir.addressof @scmi_tail : !llvm.ptr
        %head = llvm.load %gh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %tail = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %used = arith.subi %tail, %head : i64
        %full = arith.cmpi uge, %used, %c16 : i64
        scf.if %full {
          %gl = llvm.mlir.addressof @scmi_events_lost : !llvm.ptr
          %o = llvm.atomicrmw add %gl, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        } else {
          %p0 = func.call @slot(%tail) : (i64) -> !llvm.ptr
          %proto = func.call @scmi_hdr_proto(%h) : (i64) -> i64
          %msg = func.call @scmi_hdr_msg(%h) : (i64) -> i64
          %pl0 = arith.subi %len, %c4 : i64
          %pl = arith.minui %pl0, %c124 : i64
          layout.store %proto, %p0, @scmi_slot::@proto : i64, !llvm.ptr
          layout.store %msg, %p0, @scmi_slot::@msg : i64, !llvm.ptr
          layout.store %pl, %p0, @scmi_slot::@len : i64, !llvm.ptr
          %p3 = layout.addr %p0, @scmi_slot::@payload : !llvm.ptr
          %src = layout.addr %buf, @scmi_notif::@payload : !llvm.ptr
          "llvm.intr.memcpy"(%p3, %src, %pl) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %nt = arith.addi %tail, %c1 : i64
          llvm.store %nt, %gt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %ew = llvm.mlir.addressof @scmi_ev_wait : !llvm.ptr
          work.wake %ew, %c1
        }
        scf.yield %c1 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @scmi_event_pop(%out: !llvm.ptr, %payload: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gh = llvm.mlir.addressof @scmi_head : !llvm.ptr
    %gt = llvm.mlir.addressof @scmi_tail : !llvm.ptr
    %head = llvm.load %gh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %tail = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %some = arith.cmpi ult, %head, %tail : i64
    scf.if %some {
      %p0 = func.call @slot(%head) : (i64) -> !llvm.ptr
      %v0 = layout.load %p0, @scmi_slot::@proto : !llvm.ptr -> i64
      layout.store %v0, %out, @scmi_event_info::@proto : i64, !llvm.ptr
      %v1 = layout.load %p0, @scmi_slot::@msg : !llvm.ptr -> i64
      layout.store %v1, %out, @scmi_event_info::@msg : i64, !llvm.ptr
      %v2 = layout.load %p0, @scmi_slot::@len : !llvm.ptr -> i64
      layout.store %v2, %out, @scmi_event_info::@len : i64, !llvm.ptr
      %n = arith.minui %v2, %cap : i64
      %p3 = layout.addr %p0, @scmi_slot::@payload : !llvm.ptr
      "llvm.intr.memcpy"(%payload, %p3, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %nh = arith.addi %head, %c1 : i64
      llvm.store %nh, %gh atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %r = arith.extui %some : i1 to i64
    return %r : i64
  }

  func.func private @ev_timeout(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // scmi_event_pop until it finds a notification or timeout_ns passes,
  // asleep on @scmi_ev_wait (re-armed before each look, so a notification
  // recorded after the look wakes the sleep) with a timer at the deadline.
  func.func @scmi_event_wait(%out: !llvm.ptr, %payload: !llvm.ptr, %cap: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %deadline = arith.addi %t0, %timeout : i64
    %w = llvm.mlir.addressof @scmi_ev_wait : !llvm.ptr
    %tm = llvm.alloca %c1 x !llvm.array<6 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tf = work.fn_addr @ev_timeout
    llvm.call @timer_init(%tm, %tf, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %armed = llvm.call @timer_add(%tm, %deadline) : (!llvm.ptr, i64) -> i1
    %gq = llvm.mlir.addressof @scmi_q : !llvm.ptr
    %got = scf.while (%k = %c0) : (i64) -> i64 {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %x = func.call @scmi_event_pop(%out, %payload, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sge, %now, %deadline : i64
      %have = arith.cmpi eq, %x, %c1 : i64
      // No device (scmi_remove): nothing more will arrive.
      %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %qz = llvm.mlir.zero : !llvm.ptr
      %gone = llvm.icmp "eq" %q, %qz : !llvm.ptr
      %stop0 = arith.ori %have, %late : i1
      %stop = arith.ori %stop0, %gone : i1
      %go = arith.xori %stop, %true : i1
      // Without the timer (out of memory) one look is all it gets.
      %more = arith.andi %go, %armed : i1
      scf.condition(%more) %x : i64
    } do {
    ^bb0(%k2: i64):
      %v = work.wait %w
      scf.yield %k2 : i64
    }
    %cancelled = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    return %got : i64
  }

  // Posts a @scmi_notif buffer (token = buffer).
  func.func private @ev_post(%q: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c128 = layout.size @scmi_notif
    %r = func.call @vq_post_in(%q, %buf, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  func.func private @ev_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %got = arith.cmpi sge, %len, %c0 : i64
    scf.if %got {
      %x = func.call @scmi_event_record(%buf, %len) : (!llvm.ptr, i64) -> i64
    }
    %gq = llvm.mlir.addressof @scmi_evq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    // Null: scmi_remove unpublished the queue; the buffer goes.
    %null = llvm.mlir.zero : !llvm.ptr
    %gone = llvm.icmp "eq" %q, %null : !llvm.ptr
    scf.if %gone {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    } else {
      %p = func.call @ev_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return
  }

  func.func @scmi_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = layout.size @scmi_notif
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @scmi_claimed : !llvm.ptr
    %prev = llvm.atomicrmw xchg %gc, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %bound = arith.cmpi ne, %prev, %c0 : i64
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      // VIRTIO_SCMI_F_P2A_CHANNELS
      %o = llvm.call @virtio_open(%pci, %c1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %p2ab = arith.andi %f, %c1 : i64
        %p2a = arith.cmpi ne, %p2ab, %c0 : i64
        %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %evq = scf.if %p2a -> (!llvm.ptr) {
          %cb = work.fn_addr @ev_done
          %x = llvm.call @vq_create(%dev, %c1, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %x : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %evnull = llvm.icmp "eq" %evq, %null : !llvm.ptr
        %evbad = arith.andi %p2a, %evnull : i1
        %t = arith.constant true
        %evok = arith.xori %evbad, %t : i1
        %allok = arith.andi %qok, %evok : i1
        %r3 = scf.if %allok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          %r4 = scf.if %dok -> (i64) {
            %gev = llvm.mlir.addressof @scmi_evq : !llvm.ptr
            llvm.store %evq, %gev atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %gd = llvm.mlir.addressof @scmi_dev : !llvm.ptr
            llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %gq = llvm.mlir.addressof @scmi_q : !llvm.ptr
            llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %posted = scf.if %p2a -> (i64) {
              %e = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
                %buf = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
                %nb = llvm.icmp "eq" %buf, %null : !llvm.ptr
                %pe = scf.if %nb -> (i64) {
                  scf.yield %enomem : i64
                } else {
                  %x = func.call @ev_post(%evq, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
                  scf.yield %x : i64
                }
                %first = arith.cmpi eq, %acc, %c0 : i64
                %acc1 = arith.select %first, %pe, %acc : i64
                scf.yield %acc1 : i64
              }
              scf.yield %e : i64
            } else {
              scf.yield %c0 : i64
            }
            %pok = arith.cmpi eq, %posted, %c0 : i64
            %r5 = scf.if %pok -> (i64) {
              // Base protocol (0x10) version, then the protocols the
              // platform advertises (the only ones used).
              %v = func.call @scmi_protocol_version(%c16) : (i64) -> i64
              %vok = arith.cmpi sge, %v, %c0 : i64
              %np = scf.if %vok -> (i64) {
                %gl = llvm.mlir.addressof @scmi_plist : !llvm.ptr
                %cap = layout.constant @SCMI_PROTO_MAX
                %x = func.call @scmi_protocols(%gl, %cap) : (!llvm.ptr, i64) -> i64
                %kept = arith.minsi %x, %cap : i64
                %gn = llvm.mlir.addressof @scmi_nplist : !llvm.ptr
                %lok = arith.cmpi sge, %x, %c0 : i64
                scf.if %lok {
                  llvm.store %kept, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
                }
                scf.yield %x : i64
              } else {
                scf.yield %v : i64
              }
              %listed = arith.cmpi sge, %np, %c0 : i64
              scf.if %listed {
                %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
                llvm.call @puts(%m) : (!llvm.ptr) -> ()
                llvm.call @puthex(%v) : (i64) -> ()
                %m2 = llvm.mlir.addressof @msg_protos : !llvm.ptr
                llvm.call @puts(%m2) : (!llvm.ptr) -> ()
                llvm.call @putu64(%np) : (i64) -> ()
                %nl = arith.constant 10 : i8
                llvm.call @putc(%nl) : (i8) -> ()
                func.call @scmi_sys_attach() : () -> ()
              }
              %res = arith.select %listed, %c0, %np : i64
              scf.yield %res : i64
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
        %closefail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %closefail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
          // Unbound: what the set-up published goes.
          %gq = llvm.mlir.addressof @scmi_q : !llvm.ptr
          %gev = llvm.mlir.addressof @scmi_evq : !llvm.ptr
          %gd = llvm.mlir.addressof @scmi_dev : !llvm.ptr
          llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          llvm.store %null, %gev atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        // Unclaimed again: a later device may bind.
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

  func.func @scmi_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @scmi_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @scmi_q : !llvm.ptr
      %gev = llvm.mlir.addressof @scmi_evq : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gev atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      // Event waiters look again and leave.
      %w = llvm.mlir.addressof @scmi_ev_wait : !llvm.ptr
      work.wake %w, %c0
      %gu = llvm.mlir.addressof @scmi_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      %gn = llvm.mlir.addressof @scmi_nplist : !llvm.ptr
      llvm.store %c0, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gc = llvm.mlir.addressof @scmi_claimed : !llvm.ptr
      llvm.store %c0, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %m = llvm.mlir.addressof @msg_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
