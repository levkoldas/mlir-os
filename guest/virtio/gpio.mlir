// virtio-gpio driver (virtio 1.2 §5.18).  Request queue 0; with
// VIRTIO_GPIO_F_IRQ (0, negotiated when offered) the interrupt queue 1.
// Records in layout/gpio.mlir.  Configuration (§5.18.4):
// @virtio_gpio_config.  Requests (§5.18.6): @gpio_request device-readable,
// then @gpio_response device-writable (GET_NAMES: status then
// gpio_names_size bytes of NUL-terminated names).  Types: GET_NAMES 1, GET_DIRECTION 2,
// SET_DIRECTION 3, GET_VALUE 4, SET_VALUE 5, IRQ_TYPE 6; status OK 0 /
// ERR 1 (-EIO).  Directions NONE 0, OUT 1, IN 2; IRQ types NONE 0,
// EDGE_RISING 1, EDGE_FALLING 2, EDGE_BOTH 3, LEVEL_HIGH 4, LEVEL_LOW 8.
//
// Interrupts (§5.18.6.1, §5.18.6.2): gpio_irq_type enables a trigger at
// the device (or disables it: NONE, after which the device returns the
// line's posted buffer INVALID; the call waits for that).  gpio_irq_arm
// unmasks a line by posting its @gpio_irq_buf (gpio, then status) on the
// interrupt queue; the device returns it VALID (1) when the line fires, which masks
// the line again.  The queue callback counts VALID returns per line
// (gpio_irq_count) and re-arms edge-triggered lines at once (the device
// latches an edge while the line is masked); a level-triggered line stays
// masked until the caller handled its source and calls gpio_irq_arm.
// QEMU's vhost-user-gpio-pci has one MSI-X vector: both queues are served
// on that entry (io/virtio.mlir).  Every interrupt-queue completion
// signals @gpio_irq_ev, on which gpio_irq_wait and gpio_irq_type sleep
// (with a timer at their deadline) instead of polling.
//
// Debouncing: gpio_debounce(state, sample, stable) is a per-line software
// debouncer over a @gpio_debounce_state {output, candidate, run}: the
// output takes a new level after `stable` consecutive equal samples;
// returns 1 when the output changed, else 0.
//
//   gpio_probe(pci) -> 0|err             bind the first controller
//                                        (device_init); -EBUSY for a second
//   gpio_remove(pci) -> 0|-ENODEV        release the bound controller pci
//       (device_remove, io/device.mlir): closed (the posted interrupt
//       buffers complete with an error and disarm their lines), unpublished
//       (later calls answer -ENODEV; gpio_irq_wait sleepers are woken and
//       answer -ENODEV), the calls inside drained, the per-line interrupt
//       state cleared and the controller unbound, so a later one binds and
//       starts with every line disarmed; -ENODEV when pci is not the bound
//       controller
//   gpio_lines() -> ngpio (0 without a controller)
//   gpio_req(req, type, line, value) -> request size   encodes a request
//   gpio_resp(resp, len, out_value) -> 0|-EIO   decodes a 2-byte response
//   gpio_get_direction(line) / gpio_get(line) -> value|err
//   gpio_set_direction(line, dir) / gpio_set(line, value) -> 0|err
//   gpio_get_names(buf, cap) -> gpio_names_size|err   (-ENOSPC if cap is
//                                        smaller)
//   gpio_irq_type(line, type) -> 0|err   -EOPNOTSUPP without F_IRQ,
//                                        -ETIMEDOUT when a disabled line's
//                                        buffer does not come back in 1 s
//   gpio_irq_arm(line) -> 0|err          -EBUSY while its buffer is posted
//   gpio_irq_count(line) -> fires        gpio_irq_armed(line) -> 0|1
//   gpio_irq_wait(line, count, timeout_ns) -> fires|-ETIMEDOUT   sleeps
//                                        until count fires (task context)
//   gpio_debounce(state, sample, stable) -> 1 if the output changed
// Line numbers at or above ngpio, unknown directions/values/types:
// -EINVAL; no controller: -ENODEV.  Line state for interrupts is kept for
// the first 64 lines (-EINVAL above for gpio_irq_arm).
// Operator interface: the shell's `gpio` command (apps/cmd_dev.mlir).
module {
  llvm.mlir.global internal @gpio_claimed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpio_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpio_iq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpio_n(0 : i64) {alignment = 8 : i64} : i64
  // The bound device and the calls inside the API (io/drvusers.mlir).
  llvm.mlir.global internal @gpio_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpio_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_gone("gpio: controller removed\0A\00")
  llvm.mlir.global internal @gpio_names_size(0 : i64) {alignment = 8 : i64} : i64
  // Per line (64): fire count, armed buffer (@gpio_irq_buf, 4 bytes).
  llvm.mlir.global internal @gpio_fires(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @gpio_irqbuf(dense<0> : tensor<256xi8>) {alignment = 8 : i64} : !llvm.array<256 x i8>
  // Per line (64): trigger type set at the device, buffer posted (0/1);
  // count of posted buffers.
  llvm.mlir.global internal @gpio_irqtype(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @gpio_armed(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  // Wait object signalled by every interrupt-queue completion.
  llvm.mlir.global internal @gpio_irq_ev(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @msg_ready("gpio: controller ready, lines \00")
  llvm.mlir.global internal constant @msg_bad("gpio: setup failed \00")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read16(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func private @gget(%g: !llvm.ptr) -> i64 {
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @gpio_lines() -> i64 {
    %g = llvm.mlir.addressof @gpio_n : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func @gpio_req(%req: !llvm.ptr, %type: i64, %line: i64, %value: i64) -> i64 {
    %c8 = layout.size @gpio_request
    %t = arith.trunci %type : i64 to i16
    layout.store %t, %req, @gpio_request::@type : i16, !llvm.ptr
    %l = arith.trunci %line : i64 to i16
    layout.store %l, %req, @gpio_request::@gpio : i16, !llvm.ptr
    %v = arith.trunci %value : i64 to i32
    layout.store %v, %req, @gpio_request::@value : i32, !llvm.ptr
    return %c8 : i64
  }

  func.func @gpio_resp(%resp: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = layout.size @gpio_response
    %eio = arith.constant -5 : i64
    %full = arith.cmpi eq, %len, %c2 : i64
    %s8 = layout.load %resp, @gpio_response::@status : !llvm.ptr -> i8
    %z = arith.constant 0 : i8
    %ok = arith.cmpi eq, %s8, %z : i8
    %good = arith.andi %full, %ok : i1
    scf.if %good {
      %v8 = layout.load %resp, @gpio_response::@value : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      llvm.store %v, %out : i64, !llvm.ptr
    }
    %r = arith.select %good, %c0, %eio : i64
    return %r : i64
  }

  // One request with a 2-byte response; value via *out.
  func.func private @call(%type: i64, %line: i64, %value: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = layout.size @gpio_request
    %rsz = layout.size @gpio_response
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %req = llvm.alloca %c8 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %resp = llvm.alloca %rsz x i8 : (i64) -> !llvm.ptr
    %gu = llvm.mlir.addressof @gpio_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @gpio_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %n = func.call @gpio_lines() : () -> i64
    %inrange = arith.cmpi ult, %line, %n : i64
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %rr = scf.if %inrange -> (i64) {
        %l = func.call @gpio_req(%req, %type, %line, %value) : (!llvm.ptr, i64, i64, i64) -> i64
        %unset = arith.constant -1 : i8
        layout.store %unset, %resp, @gpio_response::@status : i8, !llvm.ptr
        %tmo = arith.constant 1000000000 : i64
        %got = func.call @vq_request(%q, %req, %c8, %resp, %rsz, %c0, %tmo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        %failed = arith.cmpi slt, %got, %c0 : i64
        %v = scf.if %failed -> (i64) {
          scf.yield %got : i64
        } else {
          %x = func.call @gpio_resp(%resp, %got, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %x : i64
        }
        scf.yield %v : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // A value-returning request: the value or an errno.
  func.func private @query(%type: i64, %line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = func.call @call(%type, %line, %c0, %out) : (i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %v = scf.if %ok -> (i64) {
      %x = llvm.load %out : !llvm.ptr -> i64
      scf.yield %x : i64
    } else {
      scf.yield %r : i64
    }
    return %v : i64
  }

  func.func @gpio_get_direction(%line: i64) -> i64 {
    %t = arith.constant 2 : i64
    %r = func.call @query(%t, %line) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @gpio_get(%line: i64) -> i64 {
    %t = arith.constant 4 : i64
    %r = func.call @query(%t, %line) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @gpio_set_direction(%line: i64, %dir: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ok = arith.cmpi ule, %dir, %c2 : i64
    %r = scf.if %ok -> (i64) {
      %x = func.call @call(%c3, %line, %dir, %out) : (i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func @gpio_set(%line: i64, %value: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ok = arith.cmpi ule, %value, %c1 : i64
    %r = scf.if %ok -> (i64) {
      %x = func.call @call(%c5, %line, %value, %out) : (i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @gpio_get_names(%buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = layout.size @gpio_request
    %enodev = arith.constant -19 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %req = llvm.alloca %c8 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gu = llvm.mlir.addressof @gpio_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @gpio_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %gs = llvm.mlir.addressof @gpio_names_size : !llvm.ptr
    %size = func.call @gget(%gs) : (!llvm.ptr) -> i64
    %fits = arith.cmpi ule, %size, %cap : i64
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %rr = scf.if %fits -> (i64) {
        // status byte + names, device-writable
        %total = arith.addi %size, %c1 : i64
        %resp = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
        %nomem = llvm.icmp "eq" %resp, %null : !llvm.ptr
        %r3 = scf.if %nomem -> (i64) {
          scf.yield %enomem : i64
        } else {
          %l = func.call @gpio_req(%req, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          %unset = arith.constant -1 : i8
          layout.store %unset, %resp, @gpio_response::@status : i8, !llvm.ptr
          %tmo = arith.constant 1000000000 : i64
          %got = func.call @vq_request(%q, %req, %c8, %resp, %total, %c0, %tmo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
          %failed = arith.cmpi slt, %got, %c0 : i64
          %v = scf.if %failed -> (i64) {
            scf.yield %got : i64
          } else {
            %s8 = layout.load %resp, @gpio_response::@status : !llvm.ptr -> i8
            %z = arith.constant 0 : i8
            %ok = arith.cmpi eq, %s8, %z : i8
            %exact = arith.cmpi eq, %got, %total : i64
            %good = arith.andi %ok, %exact : i1
            scf.if %good {
              %src = layout.addr %resp, @gpio_response::@value : !llvm.ptr
              "llvm.intr.memcpy"(%buf, %src, %size) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
            }
            %x = arith.select %good, %size, %eio : i64
            scf.yield %x : i64
          }
          llvm.call @free(%resp) : (!llvm.ptr) -> ()
          scf.yield %v : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %enospc : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Per-line interrupt state (lines 0..63): slot address in `g`.
  func.func private @slot(%g: !llvm.ptr, %line: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %g[%line] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @ev_timeout(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // Sleeps on @gpio_irq_ev (re-armed by the caller before it looked)
  // until the next interrupt-queue completion or `deadline`.
  func.func private @ev_sleep(%deadline: i64) {
    %c1 = arith.constant 1 : i64
    %w = llvm.mlir.addressof @gpio_irq_ev : !llvm.ptr
    %tm = llvm.alloca %c1 x !llvm.array<6 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tf = work.fn_addr @ev_timeout
    llvm.call @timer_init(%tm, %tf, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %armed = llvm.call @timer_add(%tm, %deadline) : (!llvm.ptr, i64) -> i1
    scf.if %armed {
      %v = work.wait %w
      %c = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    }
    return
  }

  // Waits until line's buffer is back; 0 or -ETIMEDOUT after 1 s.
  func.func private @irq_drain(%line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %limit = arith.constant 1000000000 : i64
    %etimedout = arith.constant -110 : i64
    %t = arith.constant true
    %w = llvm.mlir.addressof @gpio_irq_ev : !llvm.ptr
    %ga = llvm.mlir.addressof @gpio_armed : !llvm.ptr
    %ap = func.call @slot(%ga, %line) : (!llvm.ptr, i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %deadline = arith.addi %t0, %limit : i64
    %left = scf.while : () -> i1 {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %a = func.call @gget(%ap) : (!llvm.ptr) -> i64
      %armed = arith.cmpi ne, %a, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %over = arith.cmpi sgt, %now, %deadline : i64
      %nover = arith.xori %over, %t : i1
      %go = arith.andi %armed, %nover : i1
      scf.condition(%go) %armed : i1
    } do {
    ^bb0(%x: i1):
      func.call @ev_sleep(%deadline) : (i64) -> ()
      scf.yield
    }
    %r = arith.select %left, %etimedout, %c0 : i64
    return %r : i64
  }

  // Enables (EDGE_*/LEVEL_*) or disables (NONE) the line's interrupt.  On
  // NONE the type is recorded first, so the callback stops re-arming, and
  // the call returns once the device gave the line's buffer back
  // (INVALID, §5.18.6.2).
  func.func @gpio_irq_type(%line: i64, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %edge = arith.cmpi ule, %type, %c3 : i64
    %lh = arith.cmpi eq, %type, %c4 : i64
    %ll = arith.cmpi eq, %type, %c8 : i64
    %a = arith.ori %edge, %lh : i1
    %known = arith.ori %a, %ll : i1
    %tracked = arith.cmpi ult, %line, %c64 : i64
    %gu = llvm.mlir.addressof @gpio_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gi = llvm.mlir.addressof @gpio_iq : !llvm.ptr
    %iq = llvm.load %gi atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noirq = llvm.icmp "eq" %iq, %null : !llvm.ptr
    %gt = llvm.mlir.addressof @gpio_irqtype : !llvm.ptr
    %r = scf.if %known -> (i64) {
      %rr = scf.if %noirq -> (i64) {
        scf.yield %eopnotsupp : i64
      } else {
        %off = arith.cmpi eq, %type, %c0 : i64
        %prev = scf.if %tracked -> (i64) {
          %tp = func.call @slot(%gt, %line) : (!llvm.ptr, i64) -> !llvm.ptr
          %old = func.call @gget(%tp) : (!llvm.ptr) -> i64
          scf.if %off {
            llvm.store %c0, %tp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          scf.yield %old : i64
        } else {
          scf.yield %c0 : i64
        }
        %x = func.call @call(%c6, %line, %type, %out) : (i64, i64, i64, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %x, %c0 : i64
        %res = scf.if %tracked -> (i64) {
          %tp = func.call @slot(%gt, %line) : (!llvm.ptr, i64) -> !llvm.ptr
          %now = arith.select %ok, %type, %prev : i64
          llvm.store %now, %tp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %drain = arith.andi %ok, %off : i1
          %d = scf.if %drain -> (i64) {
            %w = func.call @irq_drain(%line) : (i64) -> i64
            scf.yield %w : i64
          } else {
            scf.yield %x : i64
          }
          scf.yield %d : i64
        } else {
          scf.yield %x : i64
        }
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Line's @gpio_irq_buf in @gpio_irqbuf.
  func.func private @irq_buf(%line: i64) -> !llvm.ptr {
    %gb = llvm.mlir.addressof @gpio_irqbuf : !llvm.ptr
    %sz = layout.size @gpio_irq_buf
    %o = arith.muli %line, %sz : i64
    %b = llvm.getelementptr %gb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %b : !llvm.ptr
  }

  // Posts the interrupt buffer of `line` (token = line).
  func.func private @irq_post(%q: !llvm.ptr, %line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sgsz = layout.size @sg
    %sgb = arith.muli %c2, %sgsz : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %b = func.call @irq_buf(%line) : (i64) -> !llvm.ptr
    %l16 = arith.trunci %line : i64 to i16
    layout.store %l16, %b, @gpio_irq_buf::@gpio : i16, !llvm.ptr
    %st = layout.addr %b, @gpio_irq_buf::@status : !llvm.ptr
    %z = arith.constant -1 : i8
    llvm.store %z, %st : i8, !llvm.ptr
    %glen = layout.offset @gpio_irq_buf::@status
    func.call @sg_set(%sg, %c0, %b, %glen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c1, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %r = llvm.call @vq_submit(%q, %sg, %c1, %c1, %line) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Interrupt queue callback.  VALID counts a fire; an edge line is
  // re-armed at once (the device latches edges meanwhile), a level line
  // stays masked until gpio_irq_arm (its source must be handled first).
  // INVALID or a reset (len < 0) disarms.  The armed flag only drops when
  // the line ends up without a posted buffer.
  func.func private @irq_done(%ctx: !llvm.ptr, %line: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %b = func.call @irq_buf(%line) : (i64) -> !llvm.ptr
    %s8 = layout.load %b, @gpio_irq_buf::@status : !llvm.ptr -> i8
    %one = arith.constant 1 : i8
    %valid = arith.cmpi eq, %s8, %one : i8
    %full = arith.cmpi eq, %len, %c1 : i64
    %fired = arith.andi %valid, %full : i1
    %gt = llvm.mlir.addressof @gpio_irqtype : !llvm.ptr
    %tp = func.call @slot(%gt, %line) : (!llvm.ptr, i64) -> !llvm.ptr
    %type = func.call @gget(%tp) : (!llvm.ptr) -> i64
    %nz = arith.cmpi ne, %type, %c0 : i64
    %le3 = arith.cmpi ule, %type, %c3 : i64
    %edge = arith.andi %nz, %le3 : i1
    scf.if %fired {
      %gf = llvm.mlir.addressof @gpio_fires : !llvm.ptr
      %fp = func.call @slot(%gf, %line) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = llvm.atomicrmw add %fp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    %again = arith.andi %fired, %edge : i1
    %reposted = scf.if %again -> (i1) {
      %gi = llvm.mlir.addressof @gpio_iq : !llvm.ptr
      %q = llvm.load %gi atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      // Null: gpio_remove unpublished the queue; the line stays disarmed.
      %qz = llvm.mlir.zero : !llvm.ptr
      %live = llvm.icmp "ne" %q, %qz : !llvm.ptr
      %pok = scf.if %live -> (i1) {
        %p = func.call @irq_post(%q, %line) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %p, %c0 : i64
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %pok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %t = arith.constant true
    %drop = arith.xori %reposted, %t : i1
    scf.if %drop {
      %ga = llvm.mlir.addressof @gpio_armed : !llvm.ptr
      %ap = func.call @slot(%ga, %line) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c0, %ap atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %ev = llvm.mlir.addressof @gpio_irq_ev : !llvm.ptr
    work.wake %ev, %c1
    return
  }

  // Unmasks the line: posts its buffer.  -EBUSY while one is posted
  // (§5.18.6.2: one buffer pair per line).
  func.func @gpio_irq_arm(%line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ebusy = arith.constant -16 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @gpio_lines() : () -> i64
    %lim = arith.minui %n, %c64 : i64
    %inrange = arith.cmpi ult, %line, %lim : i64
    %gu = llvm.mlir.addressof @gpio_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gi = llvm.mlir.addressof @gpio_iq : !llvm.ptr
    %iq = llvm.load %gi atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noirq = llvm.icmp "eq" %iq, %null : !llvm.ptr
    %r = scf.if %noirq -> (i64) {
      scf.yield %eopnotsupp : i64
    } else {
      %rr = scf.if %inrange -> (i64) {
        %ga = llvm.mlir.addressof @gpio_armed : !llvm.ptr
        %ap = func.call @slot(%ga, %line) : (!llvm.ptr, i64) -> !llvm.ptr
        %cx = llvm.cmpxchg %ap, %c0, %c1 acq_rel monotonic : !llvm.ptr, i64
        %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
        %x = scf.if %won -> (i64) {
          %p = func.call @irq_post(%iq, %line) : (!llvm.ptr, i64) -> i64
          %failed = arith.cmpi ne, %p, %c0 : i64
          scf.if %failed {
            llvm.store %c0, %ap atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          scf.yield %p : i64
        } else {
          scf.yield %ebusy : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @gpio_irq_armed(%line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %in = arith.cmpi ult, %line, %c64 : i64
    %r = scf.if %in -> (i64) {
      %ga = llvm.mlir.addressof @gpio_armed : !llvm.ptr
      %ap = func.call @slot(%ga, %line) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = func.call @gget(%ap) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Waits until `count` fires of the line were seen, asleep on
  // @gpio_irq_ev (signalled by every interrupt-queue completion) with a
  // timer at the deadline (task context): the fire count, or -ETIMEDOUT,
  // -ENODEV once gpio_remove unpublished the queue, -EOPNOTSUPP without
  // interrupts, -EINVAL above line 63.
  func.func @gpio_irq_wait(%line: i64, %count: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %etimedout = arith.constant -110 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %enodev = arith.constant -19 : i64
    %gu = llvm.mlir.addressof @gpio_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gi = llvm.mlir.addressof @gpio_iq : !llvm.ptr
    %iq = llvm.load %gi atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noirq = llvm.icmp "eq" %iq, %null : !llvm.ptr
    %in = arith.cmpi ult, %line, %c64 : i64
    %r = scf.if %noirq -> (i64) {
      scf.yield %eopnotsupp : i64
    } else {
      %rr = scf.if %in -> (i64) {
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %deadline = arith.addi %t0, %timeout : i64
        %ev = llvm.mlir.addressof @gpio_irq_ev : !llvm.ptr
        // Ends early (-ENODEV) when gpio_remove unpublishes the queue.
        %res:3 = scf.while : () -> (i64, i1, i1) {
          llvm.call @wait_reset(%ev) : (!llvm.ptr) -> ()
          %f = func.call @gpio_irq_count(%line) : (i64) -> i64
          %short = arith.cmpi ult, %f, %count : i64
          %now = llvm.call @monotonic_ns() : () -> i64
          %over = arith.cmpi sgt, %now, %deadline : i64
          %nover = arith.xori %over, %t : i1
          %cur = llvm.load %gi atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
          %gone = llvm.icmp "eq" %cur, %null : !llvm.ptr
          %here = arith.xori %gone, %t : i1
          %go0 = arith.andi %short, %nover : i1
          %go = arith.andi %go0, %here : i1
          scf.condition(%go) %f, %short, %gone : i64, i1, i1
        } do {
        ^bb0(%f2: i64, %s2: i1, %g2: i1):
          func.call @ev_sleep(%deadline) : (i64) -> ()
          scf.yield
        }
        %v0 = arith.select %res#1, %etimedout, %res#0 : i64
        %v = arith.select %res#2, %enodev, %v0 : i64
        scf.yield %v : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @gpio_irq_count(%line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %in = arith.cmpi ult, %line, %c64 : i64
    %r = scf.if %in -> (i64) {
      %gf = llvm.mlir.addressof @gpio_fires : !llvm.ptr
      %fp = llvm.getelementptr %gf[%line] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %fp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @gpio_debounce(%state: !llvm.ptr, %sample: i64, %stable: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %out = layout.load %state, @gpio_debounce_state::@output : !llvm.ptr -> i64
    %c32 = layout.load %state, @gpio_debounce_state::@candidate : !llvm.ptr -> i32
    %cand = arith.extui %c32 : i32 to i64
    %r32 = layout.load %state, @gpio_debounce_state::@run : !llvm.ptr -> i32
    %run0 = arith.extui %r32 : i32 to i64
    %same = arith.cmpi eq, %sample, %cand : i64
    %inc = arith.addi %run0, %c1 : i64
    %run = arith.select %same, %inc, %c1 : i64
    %cap = arith.constant 4294967295 : i64
    %runc = arith.minui %run, %cap : i64
    %s32 = arith.trunci %sample : i64 to i32
    layout.store %s32, %state, @gpio_debounce_state::@candidate : i32, !llvm.ptr
    %rn = arith.trunci %runc : i64 to i32
    layout.store %rn, %state, @gpio_debounce_state::@run : i32, !llvm.ptr
    %long = arith.cmpi uge, %runc, %stable : i64
    %differs = arith.cmpi ne, %sample, %out : i64
    %change = arith.andi %long, %differs : i1
    scf.if %change {
      layout.store %sample, %state, @gpio_debounce_state::@output : i64, !llvm.ptr
    }
    %r = arith.extui %change : i1 to i64
    return %r : i64
  }

  func.func @gpio_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @gpio_claimed : !llvm.ptr
    %prev = llvm.atomicrmw xchg %gc, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %bound = arith.cmpi ne, %prev, %c0 : i64
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      // VIRTIO_GPIO_F_IRQ
      %o = llvm.call @virtio_open(%pci, %c1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %irqb = arith.andi %f, %c1 : i64
        %hasirq = arith.cmpi ne, %irqb, %c0 : i64
        %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %iq = scf.if %hasirq -> (!llvm.ptr) {
          %cb = work.fn_addr @irq_done
          %x = llvm.call @vq_create(%dev, %c1, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %x : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %iqnull = llvm.icmp "eq" %iq, %null : !llvm.ptr
        %t = arith.constant true
        %noirq = arith.xori %hasirq, %t : i1
        %iqok0 = arith.xori %iqnull, %t : i1
        %iqok = arith.ori %noirq, %iqok0 : i1
        %allok = arith.andi %qok, %iqok : i1
        %r3 = scf.if %allok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          scf.if %dok {
            %ong = layout.offset @virtio_gpio_config::@ngpio
            %ons = layout.offset @virtio_gpio_config::@gpio_names_size
            %ng = llvm.call @virtio_cfg_read16(%dev, %ong) : (!llvm.ptr, i64) -> i64
            %ns = llvm.call @virtio_cfg_read32(%dev, %ons) : (!llvm.ptr, i64) -> i64
            %gn = llvm.mlir.addressof @gpio_n : !llvm.ptr
            llvm.store %ng, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %gs = llvm.mlir.addressof @gpio_names_size : !llvm.ptr
            llvm.store %ns, %gs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %gi = llvm.mlir.addressof @gpio_iq : !llvm.ptr
            llvm.store %iq, %gi atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %gd = llvm.mlir.addressof @gpio_dev : !llvm.ptr
            llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %gq = llvm.mlir.addressof @gpio_q : !llvm.ptr
            llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
            llvm.call @putu64(%ng) : (i64) -> ()
            %nl = arith.constant 10 : i8
            llvm.call @putc(%nl) : (i8) -> ()
          }
          scf.yield %d : i64
        } else {
          scf.yield %enomem : i64
        }
        %fail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %fail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        // Unclaimed again: a later controller may bind.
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

  func.func @gpio_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @gpio_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @gpio_q : !llvm.ptr
      %gi = llvm.mlir.addressof @gpio_iq : !llvm.ptr
      %gn = llvm.mlir.addressof @gpio_n : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gi atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %c0, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      // Interrupt waiters look again and leave.
      %ev = llvm.mlir.addressof @gpio_irq_ev : !llvm.ptr
      %c1 = arith.constant 1 : i64
      work.wake %ev, %c1
      %gu = llvm.mlir.addressof @gpio_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      %z8 = arith.constant 0 : i8
      %b512 = arith.constant 512 : i64
      %b256 = arith.constant 256 : i64
      %gf = llvm.mlir.addressof @gpio_fires : !llvm.ptr
      %gt = llvm.mlir.addressof @gpio_irqtype : !llvm.ptr
      %ga = llvm.mlir.addressof @gpio_armed : !llvm.ptr
      %gb = llvm.mlir.addressof @gpio_irqbuf : !llvm.ptr
      "llvm.intr.memset"(%gf, %z8, %b512) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      "llvm.intr.memset"(%gt, %z8, %b512) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      "llvm.intr.memset"(%ga, %z8, %b512) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      "llvm.intr.memset"(%gb, %z8, %b256) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gc = llvm.mlir.addressof @gpio_claimed : !llvm.ptr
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
