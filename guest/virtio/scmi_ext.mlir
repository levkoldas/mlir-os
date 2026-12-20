// SCMI system power management (0x12, v2.1, Arm DEN0056E §4.4) and pin
// control (0x19, v1.0, §4.11) over the virtio-scmi transport of
// virtio/scmi.mlir: every command goes through scmi_call once
// scmi_advertised says the platform listed the protocol (else
// -EOPNOTSUPP without sending it); statuses map as there (IN_USE ->
// -EBUSY).  Records are in layout/scmi.mlir.
//
// System power, the agent being the OSPM of a non-PSCI system (Table 10):
//   scmi_system_power_set(state, graceful) -> 0|err   SYSTEM_POWER_STATE_SET
//       {flags bit 0 graceful, system_state: 0 shutdown, 1 cold reset,
//       2 warm reset, 3 power-up, 4 suspend}
//   scmi_system_power_get() -> state | err   SYSTEM_POWER_STATE_GET
//   scmi_system_power_notify(on) -> 0|err    SYSTEM_POWER_STATE_NOTIFY
//   scmi_system_power(state) -> err   the OS's power-off (0) / reboot (1):
//       when the platform lists 0x12, "poweroff: via scmi" / "reboot: via
//       scmi" on the console, a forceful SYSTEM_POWER_STATE_SET, then
//       100 ms for the platform to act (the settle q35_reboot allows each
//       method, doubled for a platform behind a transport).  Returns only
//       while the machine is still up: -EOPNOTSUPP when the platform does
//       not list the protocol (nothing printed or sent), the request's
//       error, or -EIO once it was accepted without effect; the callers
//       (apps/cmd_sys.mlir poweroff, reboot) then use ACPI.  Task context.
//   scmi_sys_attach()   at probe (scmi_probe, task context) when the
//       platform lists 0x12: starts the power task (once per boot) and
//       enables SYSTEM_POWER_STATE_NOTIFIER (off after every device reset,
//       §4.4.2.7), printing "scmi: system power notifications on"; a
//       platform without notifications (-EOPNOTSUPP) is left alone, another
//       failure prints "scmi: system power notify <errno>"
//   scmi_sys_request(payload, len) -> action   decodes a
//       SYSTEM_POWER_STATE_NOTIFIER payload (@scmi_sys_notifier): 1 a
//       graceful shutdown, 2 a graceful cold or warm reset; 0 for a
//       forceful notification (informational: the platform performs it),
//       any other state or fewer than 12 bytes.  O(1)
//   scmi_sys_notified(payload, len)   scmi_event_record's hook for
//       protocol 0x12 message 0 (reaping context, no allocation): an action
//       is posted to the power task unless one is pending or running.
// The power task follows Linux drivers/firmware/arm_scmi/
// scmi_power_control.c: graceful requests only, shutdown -> orderly
// power-off, either reset -> orderly reboot, a request while one runs is
// ignored.  Like orderly_poweroff it runs the operator's command
// ("poweroff" / "reboot" in a SCRIPT shell session printing on the
// console, apps/shell.mlir sh_session_run; apps/cmd_sys.mlir: quiesce, then
// scmi_system_power, then ACPI) after printing "scmi: platform requests
// graceful <shutdown|reboot> (agent <id>, timeout <ms> ms)"; a command that
// returns (the machine stayed up) re-arms the mailbox.
//
// Pin control (selectors: 0 pin, 1 group, 2 function; ids keep 16 bits):
//   scmi_pinctrl_counts() -> pins | groups << 16 | functions << 32 | err
//       PROTOCOL_ATTRIBUTES
//   scmi_pinctrl_describe(id, sel, out) -> 0|err   PINCTRL_ATTRIBUTES into
//       out = @scmi_pinctrl_desc, an extended name (attributes bit 31) in
//       full from PINCTRL_NAME_GET; the name NUL-terminated; -EINVAL for
//       sel > 2
//   scmi_pinctrl_list(id, sel, out, cap) -> count|err
//       PINCTRL_LIST_ASSOCIATIONS of a group (sel 1: its pins) or a
//       function (sel 2: its groups, or its pins when pin-only) from index
//       0 until none remain (the §4.5.3.6 pattern): the first cap ids into
//       out as u16
//   scmi_pinctrl_settings(id, sel, out, cap, &func) -> configs|err
//       PINCTRL_SETTINGS_GET of every config type (config flag 1) with
//       skip_configs until none remain: the first cap {type, value}
//       (@scmi_pair_p, ascending type, Table 24) into out, *func = the
//       function selected (0xFFFFFFFF none); -EINVAL for sel > 1
//   scmi_pinctrl_configure(id, sel, func, cfgs, n) -> 0|err
//       PINCTRL_SETTINGS_CONFIGURE of the n {type, value} pairs of cfgs
//       (ascending type) in calls of up to SCMI_PINCTRL_SETS (13, what a
//       120-byte message holds), the function selection with the first
//       (func: a function id, 0xFFFFFFFF none, -1 unchanged); stops at the
//       first failing call (earlier calls stay applied); -EINVAL for
//       sel > 1 or nothing to do
//   scmi_pinctrl_request(id, sel) / scmi_pinctrl_release(id, sel) -> 0|err
//       PINCTRL_REQUEST / PINCTRL_RELEASE (exclusive control)
// Paged commands cost one request per page, O(entries) in total.
// Operator interface: the shell's `scmi pins`, `scmi pin` (apps/cmd_dev.mlir).
module {
  llvm.func @scmi_call(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_advertised(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @serial_flush()
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @sh_session_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sh_session_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_free(!llvm.ptr) -> i64

  // Power task mailbox: 0 empty, -1 being posted, 1 power-off, 2 reboot;
  // the requesting agent and the platform's timeout (ms) of the posted
  // request; the task's wait object (sched/wait.mlir) and whether it runs.
  llvm.mlir.global internal @scmi_sys_req(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @scmi_sys_agent(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @scmi_sys_tmo(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @scmi_sys_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @scmi_sys_task(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_sys_on("scmi: system power notifications on\0A\00")
  llvm.mlir.global internal constant @msg_sys_bad("scmi: system power notify \00")
  llvm.mlir.global internal constant @msg_sys_task("scmi: system power task: out of memory\0A\00")
  llvm.mlir.global internal constant @msg_sys_shell("scmi: system power request: no shell session (out of memory)\0A\00")
  llvm.mlir.global internal constant @msg_req("scmi: platform requests graceful \00")
  llvm.mlir.global internal constant @msg_agent(" (agent \00")
  llvm.mlir.global internal constant @msg_tmo(", timeout \00")
  llvm.mlir.global internal constant @msg_ms(" ms)\0A\00")
  llvm.mlir.global internal constant @w_shutdown("shutdown\00")
  llvm.mlir.global internal constant @w_reboot("reboot\00")
  llvm.mlir.global internal constant @cmd_poweroff("poweroff")
  llvm.mlir.global internal constant @cmd_reboot("reboot")
  llvm.mlir.global internal constant @via_off("poweroff: via scmi\0A\00")
  llvm.mlir.global internal constant @via_reboot("reboot: via scmi\0A\00")

  //===-- transport helpers -------------------------------------------------===//

  // scmi_call for a listed protocol, else -EOPNOTSUPP.
  func.func private @call(%proto: i64, %msg: i64, %params: !llvm.ptr, %plen: i64, %ret: !llvm.ptr, %rcap: i64) -> i64 {
    %eopnotsupp = arith.constant -95 : i64
    %adv = llvm.call @scmi_advertised(%proto) : (i64) -> i1
    %r = scf.if %adv -> (i64) {
      %x = llvm.call @scmi_call(%proto, %msg, %params, %plen, %ret, %rcap) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %eopnotsupp : i64
    }
    return %r : i64
  }

  // A command without return values beyond the status: 0 | err.
  func.func private @call_status(%proto: i64, %msg: i64, %params: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @call(%proto, %msg, %params, %plen, %null, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %r = arith.select %failed, %n, %c0 : i64
    return %r : i64
  }

  // Fills a two- or three-word parameter block.
  func.func private @put_pair(%p: !llvm.ptr, %a: i64, %b: i64) {
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    layout.store %a32, %p, @scmi_pair_p::@a : i32, !llvm.ptr
    layout.store %b32, %p, @scmi_pair_p::@b : i32, !llvm.ptr
    return
  }
  func.func private @put_triple(%p: !llvm.ptr, %a: i64, %b: i64, %c: i64) {
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    %c32 = arith.trunci %c : i64 to i32
    layout.store %a32, %p, @scmi_triple_p::@a : i32, !llvm.ptr
    layout.store %b32, %p, @scmi_triple_p::@b : i32, !llvm.ptr
    layout.store %c32, %p, @scmi_triple_p::@c : i32, !llvm.ptr
    return
  }

  // Two-word status-only command {a, b}.
  func.func private @call_pair(%proto: i64, %msg: i64, %a: i64, %b: i64) -> i64 {
    %c8 = layout.size @scmi_pair_p
    %p = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @put_pair(%p, %a, %b) : (!llvm.ptr, i64, i64) -> ()
    %r = func.call @call_status(%proto, %msg, %p, %c8) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  //===-- system power management (0x12, §4.4) -----------------------------===//

  func.func @scmi_system_power_set(%state: i64, %graceful: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = layout.size @scmi_pair_p
    %ps = layout.constant @SCMI_SYSTEM
    %p = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %g = arith.andi %graceful, %c1 : i64
    func.call @put_pair(%p, %g, %state) : (!llvm.ptr, i64, i64) -> ()
    %r = func.call @call_status(%ps, %c3, %p, %c8) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @scmi_system_power_get() -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %eproto = arith.constant -71 : i64
    %ps = layout.constant @SCMI_SYSTEM
    %null = llvm.mlir.zero : !llvm.ptr
    %ret = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %n = func.call @call(%ps, %c4, %null, %c0, %ret, %c4) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %v32 = llvm.load %ret : !llvm.ptr -> i32
    %v = arith.extui %v32 : i32 to i64
    %full = arith.cmpi eq, %n, %c4 : i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %x = arith.select %full, %v, %eproto : i64
    %r = arith.select %failed, %n, %x : i64
    return %r : i64
  }

  func.func @scmi_system_power_notify(%on: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %ps = layout.constant @SCMI_SYSTEM
    %p = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %en = arith.andi %on, %c1 : i64
    %e32 = arith.trunci %en : i64 to i32
    llvm.store %e32, %p : i32, !llvm.ptr
    %r = func.call @call_status(%ps, %c5, %p, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @scmi_system_power(%state: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eopnotsupp = arith.constant -95 : i64
    %eio = arith.constant -5 : i64
    %settle = arith.constant 100000000 : i64
    %ps = layout.constant @SCMI_SYSTEM
    %adv = llvm.call @scmi_advertised(%ps) : (i64) -> i1
    %r = scf.if %adv -> (i64) {
      %off = arith.cmpi eq, %state, %c0 : i64
      %m0 = llvm.mlir.addressof @via_off : !llvm.ptr
      %m1 = llvm.mlir.addressof @via_reboot : !llvm.ptr
      %m = llvm.select %off, %m0, %m1 : i1, !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @serial_flush() : () -> ()
      %e = func.call @scmi_system_power_set(%state, %c0) : (i64, i64) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      scf.if %ok {
        %s = llvm.call @sleep_ns(%settle) : (i64) -> i1
      }
      %x = arith.select %ok, %eio, %e : i64
      scf.yield %x : i64
    } else {
      scf.yield %eopnotsupp : i64
    }
    return %r : i64
  }

  func.func @scmi_sys_request(%pl: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %need = layout.offset @scmi_sys_notifier::@timeout
    %long = arith.cmpi uge, %len, %need : i64
    %r = scf.if %long -> (i64) {
      %f32 = layout.load %pl, @scmi_sys_notifier::@flags : !llvm.ptr -> i32
      %s32 = layout.load %pl, @scmi_sys_notifier::@system_state : !llvm.ptr -> i32
      %f = arith.extui %f32 : i32 to i64
      %s = arith.extui %s32 : i32 to i64
      %gb = arith.andi %f, %c1 : i64
      %graceful = arith.cmpi ne, %gb, %c0 : i64
      %down = arith.cmpi eq, %s, %c0 : i64
      %cold = arith.cmpi eq, %s, %c1 : i64
      %warm = arith.cmpi eq, %s, %c2 : i64
      %reset = arith.ori %cold, %warm : i1
      %a0 = arith.select %reset, %c2, %c0 : i64
      %a1 = arith.select %down, %c1, %a0 : i64
      %a = arith.select %graceful, %a1, %c0 : i64
      scf.yield %a : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @scmi_sys_notified(%pl: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %a = func.call @scmi_sys_request(%pl, %len) : (!llvm.ptr, i64) -> i64
    %act = arith.cmpi ne, %a, %c0 : i64
    scf.if %act {
      %gr = llvm.mlir.addressof @scmi_sys_req : !llvm.ptr
      %x = llvm.cmpxchg %gr, %c0, %cm1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        %ag32 = layout.load %pl, @scmi_sys_notifier::@agent_id : !llvm.ptr -> i32
        %ag = arith.extui %ag32 : i32 to i64
        %full = layout.size @scmi_sys_notifier
        %hast = arith.cmpi uge, %len, %full : i64
        %t = scf.if %hast -> (i64) {
          %t32 = layout.load %pl, @scmi_sys_notifier::@timeout : !llvm.ptr -> i32
          %tv = arith.extui %t32 : i32 to i64
          scf.yield %tv : i64
        } else {
          scf.yield %c0 : i64
        }
        %gag = llvm.mlir.addressof @scmi_sys_agent : !llvm.ptr
        %gtm = llvm.mlir.addressof @scmi_sys_tmo : !llvm.ptr
        llvm.store %ag, %gag {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.store %t, %gtm {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.store %a, %gr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %w = llvm.mlir.addressof @scmi_sys_wait : !llvm.ptr
        work.wake %w, %c1
      }
    }
    return
  }

  // Announces and runs the posted request (1 power-off, 2 reboot).
  func.func private @sys_act(%a: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %off = arith.cmpi eq, %a, %c1 : i64
    %gag = llvm.mlir.addressof @scmi_sys_agent : !llvm.ptr
    %gtm = llvm.mlir.addressof @scmi_sys_tmo : !llvm.ptr
    %ag = llvm.load %gag {alignment = 8 : i64} : !llvm.ptr -> i64
    %tm = llvm.load %gtm {alignment = 8 : i64} : !llvm.ptr -> i64
    %m0 = llvm.mlir.addressof @msg_req : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    %ws = llvm.mlir.addressof @w_shutdown : !llvm.ptr
    %wr = llvm.mlir.addressof @w_reboot : !llvm.ptr
    %what = llvm.select %off, %ws, %wr : i1, !llvm.ptr
    llvm.call @puts(%what) : (!llvm.ptr) -> ()
    %m1 = llvm.mlir.addressof @msg_agent : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ag) : (i64) -> ()
    %m2 = llvm.mlir.addressof @msg_tmo : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%tm) : (i64) -> ()
    %m3 = llvm.mlir.addressof @msg_ms : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %lo = llvm.mlir.addressof @cmd_poweroff : !llvm.ptr
    %lr = llvm.mlir.addressof @cmd_reboot : !llvm.ptr
    %line = llvm.select %off, %lo, %lr : i1, !llvm.ptr
    %len = arith.select %off, %c8, %c6 : i64
    %ks = layout.constant @SH_SESSION_SCRIPT
    %sess = llvm.call @sh_session_new(%ks, %null) : (i64, !llvm.ptr) -> !llvm.ptr
    %nosess = llvm.icmp "eq" %sess, %null : !llvm.ptr
    scf.if %nosess {
      %ms = llvm.mlir.addressof @msg_sys_shell : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    } else {
      %st = llvm.call @sh_session_run(%sess, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %fr = llvm.call @sh_session_free(%sess) : (!llvm.ptr) -> i64
    }
    return
  }

  // The power task: one posted request at a time, asleep on
  // @scmi_sys_wait (re-armed before each look) otherwise.
  func.func private @sys_main(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %gr = llvm.mlir.addressof @scmi_sys_req : !llvm.ptr
    %w = llvm.mlir.addressof @scmi_sys_wait : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %a = llvm.load %gr atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %posted = arith.cmpi sgt, %a, %c0 : i64
      scf.if %posted {
        func.call @sys_act(%a) : (i64) -> ()
        llvm.store %c0, %gr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        %v = work.wait %w
      }
      scf.condition(%t)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  func.func @scmi_sys_attach() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eopnotsupp = arith.constant -95 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ps = layout.constant @SCMI_SYSTEM
    %adv = llvm.call @scmi_advertised(%ps) : (i64) -> i1
    scf.if %adv {
      %gt = llvm.mlir.addressof @scmi_sys_task : !llvm.ptr
      %started = llvm.load %gt {alignment = 8 : i64} : !llvm.ptr -> i64
      %fresh = arith.cmpi eq, %started, %c0 : i64
      %running = scf.if %fresh -> (i1) {
        %task = work.spawn @sys_main(%null) interactive
        %ok = llvm.icmp "ne" %task, %null : !llvm.ptr
        scf.if %ok {
          llvm.call @sched_detach(%task) : (!llvm.ptr) -> ()
          llvm.store %c1, %gt {alignment = 8 : i64} : i64, !llvm.ptr
        }
        scf.yield %ok : i1
      } else {
        scf.yield %true : i1
      }
      scf.if %running {
        %e = func.call @scmi_system_power_notify(%c1) : (i64) -> i64
        %on = arith.cmpi eq, %e, %c0 : i64
        %absent = arith.cmpi eq, %e, %eopnotsupp : i64
        scf.if %on {
          %m = llvm.mlir.addressof @msg_sys_on : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        } else {
          scf.if %absent {
          } else {
            %m = llvm.mlir.addressof @msg_sys_bad : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
            %pos = arith.subi %c0, %e : i64
            llvm.call @putu64(%pos) : (i64) -> ()
            %nl = arith.constant 10 : i8
            llvm.call @putc(%nl) : (i8) -> ()
          }
        }
      } else {
        %m = llvm.mlir.addressof @msg_sys_task : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- pin control (0x19, §4.11) ----------------------------------------===//

  func.func @scmi_pinctrl_counts() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m16 = arith.constant 65535 : i64
    %eproto = arith.constant -71 : i64
    %c8 = layout.size @scmi_pair_p
    %pp = layout.constant @SCMI_PINCTRL
    %null = llvm.mlir.zero : !llvm.ptr
    %ret = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %n = func.call @call(%pp, %c1, %null, %c0, %ret, %c8) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %lo32 = layout.load %ret, @scmi_pair_p::@a : !llvm.ptr -> i32
    %hi32 = layout.load %ret, @scmi_pair_p::@b : !llvm.ptr -> i32
    %lo = arith.extui %lo32 : i32 to i64
    %hi = arith.extui %hi32 : i32 to i64
    %pins = arith.andi %lo, %m16 : i64
    %groups = arith.shrui %lo, %c16 : i64
    %fns = arith.andi %hi, %m16 : i64
    %g = arith.shli %groups, %c16 : i64
    %f = arith.shli %fns, %c32 : i64
    %pg = arith.ori %pins, %g : i64
    %v = arith.ori %pg, %f : i64
    %full = arith.cmpi eq, %n, %c8 : i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %x = arith.select %full, %v, %eproto : i64
    %r = arith.select %failed, %n, %x : i64
    return %r : i64
  }

  func.func @scmi_pinctrl_describe(%id: i64, %sel: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c63 = arith.constant 63 : i64
    %z8 = arith.constant 0 : i8
    %einval = arith.constant -22 : i64
    %eproto = arith.constant -71 : i64
    %c8 = layout.size @scmi_pair_p
    %asz = layout.size @scmi_pinctrl_attrs_ret
    %nsz = layout.size @scmi_pinctrl_name_ret
    %nmax = layout.constant @SCMI_PINCTRL_NAME
    %pp = layout.constant @SCMI_PINCTRL
    %selok = arith.cmpi ule, %sel, %c2 : i64
    %r = scf.if %selok -> (i64) {
      %p = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %ret = llvm.alloca %nsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      func.call @put_pair(%p, %id, %sel) : (!llvm.ptr, i64, i64) -> ()
      %n = func.call @call(%pp, %c3, %p, %c8, %ret, %asz) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %failed = arith.cmpi slt, %n, %c0 : i64
      %full = arith.cmpi eq, %n, %asz : i64
      %rr = scf.if %full -> (i64) {
        %a32 = layout.load %ret, @scmi_pinctrl_attrs_ret::@attributes : !llvm.ptr -> i32
        layout.store %a32, %out, @scmi_pinctrl_desc::@attributes : i32, !llvm.ptr
        %dst = layout.addr %out, @scmi_pinctrl_desc::@name : !llvm.ptr
        %src = layout.addr %ret, @scmi_pinctrl_attrs_ret::@name : !llvm.ptr
        "llvm.intr.memcpy"(%dst, %src, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %e15 = llvm.getelementptr %dst[%c15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %z8, %e15 : i8, !llvm.ptr
        %a = arith.extui %a32 : i32 to i64
        %xb = arith.shrui %a, %c31 : i64
        %ext = arith.cmpi ne, %xb, %c0 : i64
        %rx = scf.if %ext -> (i64) {
          %m = func.call @call(%pp, %c9, %p, %c8, %ret, %nsz) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %mbad = arith.cmpi slt, %m, %c0 : i64
          %mfull = arith.cmpi eq, %m, %nsz : i64
          scf.if %mfull {
            %nsrc = layout.addr %ret, @scmi_pinctrl_name_ret::@name : !llvm.ptr
            "llvm.intr.memcpy"(%dst, %nsrc, %nmax) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %e63 = llvm.getelementptr %dst[%c63] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %z8, %e63 : i8, !llvm.ptr
          }
          %y = arith.select %mfull, %c0, %eproto : i64
          %y2 = arith.select %mbad, %m, %y : i64
          scf.yield %y2 : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %rx : i64
      } else {
        %y = arith.select %failed, %n, %eproto : i64
        scf.yield %y : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @scmi_pinctrl_list(%id: i64, %sel: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %m12 = arith.constant 4095 : i64
    %true = arith.constant true
    %eproto = arith.constant -71 : i64
    %c12 = layout.size @scmi_triple_p
    %c120 = layout.size @scmi_pinctrl_assoc_ret
    %oids = layout.offset @scmi_pinctrl_assoc_ret::@ids
    %pp = layout.constant @SCMI_PINCTRL
    %p = llvm.alloca %c12 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c120 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    // (next index, ids remaining (1 before the first call), error)
    %res:3 = scf.while (%idx = %c0, %rem = %c1, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %some = arith.cmpi ne, %rem, %c0 : i64
      %clean = arith.cmpi eq, %err, %c0 : i64
      %more = arith.andi %some, %clean : i1
      scf.condition(%more) %idx, %rem, %err : i64, i64, i64
    } do {
    ^bb0(%ix: i64, %rm: i64, %er: i64):
      func.call @put_triple(%p, %id, %sel, %ix) : (!llvm.ptr, i64, i64, i64) -> ()
      %n = func.call @call(%pp, %c4, %p, %c12, %buf, %c120) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %failed = arith.cmpi slt, %n, %c0 : i64
      %step:3 = scf.if %failed -> (i64, i64, i64) {
        scf.yield %ix, %rm, %n : i64, i64, i64
      } else {
        %f32 = layout.load %buf, @scmi_pinctrl_assoc_ret::@num_flags : !llvm.ptr -> i32
        %flags = arith.extui %f32 : i32 to i64
        %got = arith.andi %flags, %m12 : i64
        %left = arith.shrui %flags, %c16 : i64
        %b = arith.muli %got, %c2 : i64
        %need = arith.addi %b, %oids : i64
        %fits = arith.cmpi uge, %n, %need : i64
        %stuck0 = arith.cmpi eq, %got, %c0 : i64
        %stuck1 = arith.cmpi ne, %left, %c0 : i64
        %stuck = arith.andi %stuck0, %stuck1 : i1
        %moving = arith.xori %stuck, %true : i1
        %good = arith.andi %fits, %moving : i1
        %rr:3 = scf.if %good -> (i64, i64, i64) {
          scf.for %i = %c0 to %got step %c1 : i64 {
            %k = arith.addi %ix, %i : i64
            %room = arith.cmpi ult, %k, %cap : i64
            scf.if %room {
              %v = layout.load %buf, @scmi_pinctrl_assoc_ret::@ids[%i] : !llvm.ptr -> i16
              %dst = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i16
              llvm.store %v, %dst : i16, !llvm.ptr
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

  func.func @scmi_pinctrl_settings(%id: i64, %sel: i64, %out: !llvm.ptr, %cap: i64, %fn: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %m8 = arith.constant 255 : i64
    %true = arith.constant true
    %all = arith.constant 262144 : i64
    %einval = arith.constant -22 : i64
    %eproto = arith.constant -71 : i64
    %psz = layout.size @scmi_pair_p
    %c120 = layout.size @scmi_pinctrl_settings_ret
    %ocfg = layout.offset @scmi_pinctrl_settings_ret::@configs
    %pp = layout.constant @SCMI_PINCTRL
    %selok = arith.cmpi ule, %sel, %c1 : i64
    %r = scf.if %selok -> (i64) {
      %p = llvm.alloca %psz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %buf = llvm.alloca %c120 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %s16 = arith.shli %sel, %c16 : i64
      %base = arith.ori %all, %s16 : i64
      // (configs skipped so far, remaining (1 before the first call), error)
      %res:3 = scf.while (%skip = %c0, %rem = %c1, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %some = arith.cmpi ne, %rem, %c0 : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %more = arith.andi %some, %clean : i1
        scf.condition(%more) %skip, %rem, %err : i64, i64, i64
      } do {
      ^bb0(%sk: i64, %rm: i64, %er: i64):
        // skip_configs is 8 bits wide.
        %fitsk = arith.cmpi ule, %sk, %m8 : i64
        %sks = arith.shli %sk, %c8 : i64
        %attrs = arith.ori %base, %sks : i64
        func.call @put_pair(%p, %id, %attrs) : (!llvm.ptr, i64, i64) -> ()
        %n = scf.if %fitsk -> (i64) {
          %x = func.call @call(%pp, %c5, %p, %psz, %buf, %c120) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %eproto : i64
        }
        %failed = arith.cmpi slt, %n, %c0 : i64
        %step:3 = scf.if %failed -> (i64, i64, i64) {
          scf.yield %sk, %rm, %n : i64, i64, i64
        } else {
          %f32 = layout.load %buf, @scmi_pinctrl_settings_ret::@function : !llvm.ptr -> i32
          %f = arith.extui %f32 : i32 to i64
          llvm.store %f, %fn : i64, !llvm.ptr
          %nc32 = layout.load %buf, @scmi_pinctrl_settings_ret::@num_configs : !llvm.ptr -> i32
          %nc = arith.extui %nc32 : i32 to i64
          %got = arith.andi %nc, %m8 : i64
          %left = arith.shrui %nc, %c24 : i64
          %b = arith.muli %got, %psz : i64
          %need = arith.addi %b, %ocfg : i64
          %fits = arith.cmpi uge, %n, %need : i64
          %stuck0 = arith.cmpi eq, %got, %c0 : i64
          %stuck1 = arith.cmpi ne, %left, %c0 : i64
          %stuck = arith.andi %stuck0, %stuck1 : i1
          %moving = arith.xori %stuck, %true : i1
          %good = arith.andi %fits, %moving : i1
          %rr:3 = scf.if %good -> (i64, i64, i64) {
            scf.for %i = %c0 to %got step %c1 : i64 {
              %k = arith.addi %sk, %i : i64
              %room = arith.cmpi ult, %k, %cap : i64
              scf.if %room {
                %src = layout.addr %buf, @scmi_pinctrl_settings_ret::@configs[%i] : !llvm.ptr
                %do = arith.muli %k, %psz : i64
                %dst = llvm.getelementptr %out[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                "llvm.intr.memcpy"(%dst, %src, %psz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
              }
            }
            %nsk = arith.addi %sk, %got : i64
            scf.yield %nsk, %left, %c0 : i64, i64, i64
          } else {
            scf.yield %sk, %rm, %eproto : i64, i64, i64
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

  func.func @scmi_pinctrl_configure(%id: i64, %sel: i64, %func: i64, %cfgs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %fvalid = arith.constant 1024 : i64
    %einval = arith.constant -22 : i64
    %psz = layout.size @scmi_pair_p
    %csz = layout.size @scmi_pinctrl_configure_p
    %ocfg = layout.offset @scmi_pinctrl_configure_p::@configs
    %per = layout.constant @SCMI_PINCTRL_SETS
    %pp = layout.constant @SCMI_PINCTRL
    %keep = arith.cmpi eq, %func, %cm1 : i64
    %none = arith.cmpi eq, %n, %c0 : i64
    %idle = arith.andi %keep, %none : i1
    %selbad = arith.cmpi ugt, %sel, %c1 : i64
    %bad = arith.ori %idle, %selbad : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %p = llvm.alloca %csz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
      %id32 = arith.trunci %id : i64 to i32
      layout.store %id32, %p, @scmi_pinctrl_configure_p::@identifier : i32, !llvm.ptr
      // (configs sent so far, first call, error)
      %t = arith.constant true
      %res:3 = scf.while (%done = %c0, %first = %t, %err = %c0) : (i64, i1, i64) -> (i64, i1, i64) {
        %left = arith.cmpi ult, %done, %n : i64
        %go0 = arith.ori %left, %first : i1
        %clean = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %go0, %clean : i1
        scf.condition(%go) %done, %first, %err : i64, i1, i64
      } do {
      ^bb0(%dn: i64, %fi: i1, %er: i64):
        %rest = arith.subi %n, %dn : i64
        %k = arith.minui %rest, %per : i64
        // The function goes with the first call only.
        %sendf0 = arith.xori %keep, %t : i1
        %sendf = arith.andi %sendf0, %fi : i1
        %fv = arith.select %sendf, %fvalid, %c0 : i64
        %ks = arith.shli %k, %c2 : i64
        %a0 = arith.ori %fv, %ks : i64
        %attrs = arith.ori %a0, %sel : i64
        %f = arith.select %sendf, %func, %c0 : i64
        %f32 = arith.trunci %f : i64 to i32
        %at32 = arith.trunci %attrs : i64 to i32
        layout.store %f32, %p, @scmi_pinctrl_configure_p::@function_id : i32, !llvm.ptr
        layout.store %at32, %p, @scmi_pinctrl_configure_p::@attributes : i32, !llvm.ptr
        %dst = layout.addr %p, @scmi_pinctrl_configure_p::@configs : !llvm.ptr
        %so = arith.muli %dn, %psz : i64
        %src = llvm.getelementptr %cfgs[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bytes = arith.muli %k, %psz : i64
        "llvm.intr.memcpy"(%dst, %src, %bytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %plen = arith.addi %ocfg, %bytes : i64
        %e = func.call @call_status(%pp, %c6, %p, %plen) : (i64, i64, !llvm.ptr, i64) -> i64
        %ndn = arith.addi %dn, %k : i64
        %f2 = arith.constant false
        scf.yield %ndn, %f2, %e : i64, i1, i64
      }
      scf.yield %res#2 : i64
    }
    return %r : i64
  }

  func.func @scmi_pinctrl_request(%id: i64, %sel: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %pp = layout.constant @SCMI_PINCTRL
    %r = func.call @call_pair(%pp, %c7, %id, %sel) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @scmi_pinctrl_release(%id: i64, %sel: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %pp = layout.constant @SCMI_PINCTRL
    %r = func.call @call_pair(%pp, %c8, %id, %sel) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
}
