// virtio-input driver (virtio 1.2 §5.8): keyboards, relative pointers
// (mice) and absolute pointers (tablets), up to MAXDEV = 4 devices, from
// QEMU's built-in models or a vhost-user back-end (vhost-user-input-pci,
// whose configuration space the back-end serves).  No feature bits exist
// for this device type.
//
// Per device: eventq 0 keeps VIN_NBUF = 64 eight-byte buffers posted (at
// most the queue size: a vhost-user back-end may offer a small eventq;
// virtio_input_event {le16 type, le16 code, le32 value}, §5.8.6); statusq
// 1 carries LED state to the device (EV_LED + EV_SYN, §5.8.6.2).  Probe
// reads the configuration (§5.8.5, select/subsel at 0/1, size at 2, union
// at 8): ID_NAME (1), ID_SERIAL (2), ID_DEVIDS (3) {le16 bustype, vendor,
// product, version}, PROP_BITS (0x10, the first 64 property bits), EV_BITS
// (0x11) for EV_KEY, EV_REL, EV_ABS and EV_LED, ABS_INFO (0x12) of ABS_X
// and ABS_Y {le32 min, max, fuzz, flat, res}.  A device whose EV_KEY
// bitmap has KEY_A is a keyboard (VIN_KBD), one with EV_ABS an absolute
// pointer (VIN_ABS), one with REL_X in its EV_REL bitmap a relative
// pointer (VIN_REL: REL_X, REL_Y, REL_WHEEL, REL_HWHEEL and its BTN_LEFT /
// RIGHT / MIDDLE keys; a tablet's wheel is EV_REL too),
// one with EV_LED has LEDs (VIN_LED).
//
// Pointer snapshot (input_pointer): after every EV_SYN event the eventq
// callback copies a pointer's evdev state (ABS_X / ABS_Y values, REL_X /
// REL_Y / REL_WHEEL / REL_HWHEEL totals, BTN_LEFT..BTN_TASK, frames
// applied) into @ptr under a sequence lock (H.-J. Boehm, "Can seqlocks get
// along with programming language memory models?", MSPC 2012: writer odd
// count, release fence, data, even count with release; reader acquire
// count, data, acquire fence, count again), so a reader on any CPU sees
// the state of one whole frame, never half of one.  O(1) per EV_SYN and
// per reading.
//
// The eventq callback (interrupt or poller context) hands every event to
// the device's evdev state (io/uidev.mlir: frames applied at SYN_REPORT,
// SYN_DROPPED resynchronization, key bitmap, axis values and totals,
// held keys), which turns frames into UI events (io/ui.mlir: the seat's
// modifiers and locks, key repeat, focus, text, pointer, coalescing; the
// console's text reaches the unified character queue).  When a frame
// toggles caps lock or num lock (a seat state), the callback reports the
// lock's new state as LED_CAPSL / LED_NUML on the statusq of every device
// with LEDs (asynchronous, freed on completion).  Buffers returned
// with a negative errno (device reset) are reposted; the first repost
// failure is kept per device and reported by input_dev_stats.
//
// Device object (@vin_dev) and configuration layouts:
// guest/layout/vinput.mlir.
//
//   input_probe(pci) -> 0|err          bind an input device (device_init);
//                                      -EBUSY beyond MAXDEV; boot probes
//                                      run at once and number the devices
//                                      in PCI order (device_turn)
//   input_devices() -> n
//   input_dev_kind(i) -> VIN_* bits|-EINVAL
//   input_dev_name(i, dst, max), input_dev_serial(i, dst, max) -> len|err
//   input_abs_range(i, axis, out) -> 0|err   out = {min, max} (i64) of
//       ABS_X (axis 0) or ABS_Y (axis 1); -EINVAL without that axis
//   input_dev_ids(i, out) -> 0|-EINVAL  out = @vin_devids (ID_DEVIDS; zero
//       when the device has none)
//   input_dev_props(i) -> PROP_BITS bits 0..63|-EINVAL
//   input_pointer(i, out) -> 0|-EINVAL  out = @vin_ptr, the state after the
//       last SYN_REPORT; -EINVAL for a device that is no pointer
//   input_set_led(i, led, on) -> 0|err  EV_LED report on the statusq
//       (vq_call, 1 s); -EINVAL without LEDs
//   input_key_down(i, code) -> 1 held | 0 | -EINVAL   key/button state
//   input_axis(i, type, code, out) -> 0|-EINVAL   EV_ABS value or EV_REL
//       total of an axis (uidev_axis) into out (i64)
//   input_dev_stats(i, out) -> 0|-EINVAL   out = {frames applied, frames
//       lost, first repost error (0 none)} (i64)
module {
  llvm.mlir.global internal @input_devs() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<4 x ptr> {
    %0 = llvm.mlir.zero : !llvm.array<4 x ptr>
    llvm.return %0 : !llvm.array<4 x ptr>
  }
  llvm.mlir.global internal @input_ndev(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @input_msg("virtio-input: \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @input_msg_kind(" kind \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @input_bad("virtio-input: setup failed \00") {addr_space = 0 : i32}
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @device_turn(!llvm.ptr)
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read8(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read16(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_write8(!llvm.ptr, i64, i64)
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @vq_post_out(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @uidev_event(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @uidev_key(!llvm.ptr, i64) -> i64
  llvm.func @uidev_axis(!llvm.ptr, i64, i64, !llvm.ptr) -> i64

  //===-- helpers -------------------------------------------------------===//

  // Device i (null when out of range).
  func.func private @dev(%i: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gn = llvm.mlir.addressof @input_ndev : !llvm.ptr
    %n = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %neg = arith.cmpi slt, %i, %c0 : i64
    %big = arith.cmpi sge, %i, %n : i64
    %bad = arith.ori %neg, %big : i1
    %r = scf.if %bad -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %g = llvm.mlir.addressof @input_devs : !llvm.ptr
      %p = llvm.getelementptr %g[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x ptr>
      %d = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      scf.yield %d : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @kind_of(%d: !llvm.ptr) -> i64 {
    %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
    %k = layout.load %st, @uidev::@kind atomic acquire : !llvm.ptr -> i64
    return %k : i64
  }

  //===-- statusq -------------------------------------------------------===//

  // Builds {EV_LED led on, EV_SYN 0 0} in a fresh @vin_led_report.
  func.func private @led_report(%led: i64, %on: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %ev_led = arith.constant 17 : i16
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @vin_led_report
    %b = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %have = llvm.icmp "ne" %b, %null : !llvm.ptr
    scf.if %have {
      %e = layout.addr %b, @vin_led_report::@ev[%c0] : !llvm.ptr
      %l16 = arith.trunci %led : i64 to i16
      %v32 = arith.trunci %on : i64 to i32
      layout.store %ev_led, %e, @vin_event::@type : i16, !llvm.ptr
      layout.store %l16, %e, @vin_event::@code : i16, !llvm.ptr
      layout.store %v32, %e, @vin_event::@value : i32, !llvm.ptr
    }
    return %b : !llvm.ptr
  }

  func.func private @status_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %b = llvm.inttoptr %tok : i64 to !llvm.ptr
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return
  }

  // Asynchronous LED report (callback context).
  func.func private @led_async(%d: !llvm.ptr, %led: i64, %on: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %q = layout.load %d, @vin_dev::@statusq atomic acquire : !llvm.ptr -> !llvm.ptr
    %b = func.call @led_report(%led, %on) : (i64, i64) -> !llvm.ptr
    %hq = llvm.icmp "ne" %q, %null : !llvm.ptr
    %hb = llvm.icmp "ne" %b, %null : !llvm.ptr
    %go = arith.andi %hq, %hb : i1
    scf.if %go {
      %sz = layout.size @vin_led_report
      %s = func.call @vq_post_out(%q, %b, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi ne, %s, %c0 : i64
      scf.if %bad {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
    } else {
      scf.if %hb {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Lock report r (uidev_event) to the LEDs of every device that has them:
  // the new state of each lock the frame toggled.
  func.func private @leds_all(%r: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vled = layout.constant @VIN_LED
    %mcaps = layout.constant @UI_MOD_CAPS
    %mnum = layout.constant @UI_MOD_NUM
    %sh = layout.constant @UI_LOCK_SHIFT
    %lcaps = layout.constant @LED_CAPSL
    %lnum = layout.constant @LED_NUML
    %state = arith.shrui %r, %sh : i64
    %tc = arith.andi %r, %mcaps : i64
    %tn = arith.andi %r, %mnum : i64
    %sc = arith.andi %state, %mcaps : i64
    %sn = arith.andi %state, %mnum : i64
    %caps = arith.cmpi ne, %tc, %c0 : i64
    %num = arith.cmpi ne, %tn, %c0 : i64
    %con = arith.cmpi ne, %sc, %c0 : i64
    %non = arith.cmpi ne, %sn, %c0 : i64
    %cv = arith.extui %con : i1 to i64
    %nv = arith.extui %non : i1 to i64
    %gn = llvm.mlir.addressof @input_ndev : !llvm.ptr
    %n = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %d = func.call @dev(%i) : (i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %d, %null : !llvm.ptr
      scf.if %has {
        %kind = func.call @kind_of(%d) : (!llvm.ptr) -> i64
        %lb = arith.andi %kind, %vled : i64
        %leds = arith.cmpi ne, %lb, %c0 : i64
        %sc2 = arith.andi %leds, %caps : i1
        %sn2 = arith.andi %leds, %num : i1
        scf.if %sc2 {
          func.call @led_async(%d, %lcaps, %cv) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.if %sn2 {
          func.call @led_async(%d, %lnum, %nv) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  func.func @input_set_led(%i: i64, %led: i64, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %kind = func.call @kind_of(%d) : (!llvm.ptr) -> i64
      %lb = arith.andi %kind, %c4 : i64
      %leds = arith.cmpi ne, %lb, %c0 : i64
      %rr = scf.if %leds -> (i64) {
        %b = func.call @led_report(%led, %on) : (i64, i64) -> !llvm.ptr
        %nob = llvm.icmp "eq" %b, %null : !llvm.ptr
        %r3 = scf.if %nob -> (i64) {
          scf.yield %enomem : i64
        } else {
          %q = layout.load %d, @vin_dev::@statusq atomic acquire : !llvm.ptr -> !llvm.ptr
          %sz = layout.size @vin_led_report
          %second = arith.constant 1000000000 : i64
          %got = func.call @vq_request(%q, %b, %sz, %null, %c0, %c0, %second) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
          llvm.call @free(%b) : (!llvm.ptr) -> ()
          %bad = arith.cmpi slt, %got, %c0 : i64
          %v = arith.select %bad, %got, %c0 : i64
          scf.yield %v : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- pointer snapshot ----------------------------------------------===//

  // Publishes device d's pointer state (@uidev, as of its last applied
  // frame) as @ptr; eventq callback only (one writer per device).
  func.func private @ptr_publish(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
    %ax32 = layout.load %st, @uidev::@abs[%c0] : !llvm.ptr -> i32
    %ay32 = layout.load %st, @uidev::@abs[%c1] : !llvm.ptr -> i32
    %ax = arith.extsi %ax32 : i32 to i64
    %ay = arith.extsi %ay32 : i32 to i64
    %rx = layout.load %st, @uidev::@rel[%c0] : !llvm.ptr -> i64
    %ry = layout.load %st, @uidev::@rel[%c1] : !llvm.ptr -> i64
    %hwc = layout.constant @REL_HWHEEL
    %whc = layout.constant @REL_WHEEL
    %hw = layout.load %st, @uidev::@rel[%hwc] : !llvm.ptr -> i64
    %wh = layout.load %st, @uidev::@rel[%whc] : !llvm.ptr -> i64
    // BTN_MOUSE (0x110) .. BTN_TASK (0x117): bits 16..23 of key word 4.
    %kw = layout.load %st, @uidev::@keys[%c4] : !llvm.ptr -> i64
    %kb = arith.shrui %kw, %c16 : i64
    %bt = arith.andi %kb, %c255 : i64
    %fr = layout.load %st, @uidev::@frames : !llvm.ptr -> i64
    %sp = layout.addr %d, @vin_dev::@ptr_seq : !llvm.ptr
    %s0 = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %s1 = arith.addi %s0, %c1 : i64
    llvm.store %s1, %sp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.fence release
    %p = layout.addr %d, @vin_dev::@ptr : !llvm.ptr
    layout.store %ax, %p, @vin_ptr::@x atomic monotonic : i64, !llvm.ptr
    layout.store %ay, %p, @vin_ptr::@y atomic monotonic : i64, !llvm.ptr
    layout.store %rx, %p, @vin_ptr::@rx atomic monotonic : i64, !llvm.ptr
    layout.store %ry, %p, @vin_ptr::@ry atomic monotonic : i64, !llvm.ptr
    layout.store %wh, %p, @vin_ptr::@wheel atomic monotonic : i64, !llvm.ptr
    layout.store %hw, %p, @vin_ptr::@hwheel atomic monotonic : i64, !llvm.ptr
    layout.store %bt, %p, @vin_ptr::@buttons atomic monotonic : i64, !llvm.ptr
    layout.store %fr, %p, @vin_ptr::@packets atomic monotonic : i64, !llvm.ptr
    %s2 = arith.addi %s0, %c2 : i64
    llvm.store %s2, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Copies the eight @vin_ptr words from src to dst (atomic monotonic; the
  // sequence lock orders them).
  func.func private @ptr_copy(%dst: !llvm.ptr, %src: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %s = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %s atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      llvm.store %v, %t atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  func.func @input_pointer(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ptrkinds = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %stk = layout.addr %d, @vin_dev::@st : !llvm.ptr
      %k = layout.load %stk, @uidev::@kind atomic acquire : !llvm.ptr -> i64
      %pb = arith.andi %k, %ptrkinds : i64
      %isptr = arith.cmpi ne, %pb, %c0 : i64
      %rr = scf.if %isptr -> (i64) {
        %sp = layout.addr %d, @vin_dev::@ptr_seq : !llvm.ptr
        %p = layout.addr %d, @vin_dev::@ptr : !llvm.ptr
        scf.while : () -> () {
          %s0 = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          func.call @ptr_copy(%out, %p) : (!llvm.ptr, !llvm.ptr) -> ()
          llvm.fence acquire
          %s1 = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %odd0 = arith.andi %s0, %c1 : i64
          %busy = arith.cmpi ne, %odd0, %c0 : i64
          %moved = arith.cmpi ne, %s0, %s1 : i64
          %again = arith.ori %busy, %moved : i1
          scf.if %again {
            native.pause
          }
          scf.condition(%again)
        } do {
          scf.yield
        }
        scf.yield %c0 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- eventq --------------------------------------------------------===//

  // Posts event buffer ev of device d (device-writable @vin_event; token
  // the buffer's address) and kicks.
  func.func private @ev_post(%d: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %q = layout.load %d, @vin_dev::@eventq atomic acquire : !llvm.ptr -> !llvm.ptr
    %esz = layout.size @vin_event
    %r = func.call @vq_post_in(%q, %ev, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // eventq callback; ctx is the device, token the buffer's address.
  func.func private @event_done(%d: !llvm.ptr, %token: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %esz = layout.size @vin_event
    %full = arith.cmpi eq, %len, %esz : i64
    %ev = llvm.inttoptr %token : i64 to !llvm.ptr
    scf.if %full {
      %t16 = layout.load %ev, @vin_event::@type : !llvm.ptr -> i16
      %c16v = layout.load %ev, @vin_event::@code : !llvm.ptr -> i16
      %v32 = layout.load %ev, @vin_event::@value : !llvm.ptr -> i32
      %type = arith.extui %t16 : i16 to i64
      %code = arith.extui %c16v : i16 to i64
      %value = arith.extsi %v32 : i32 to i64
      %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
      %locks = llvm.call @uidev_event(%st, %type, %code, %value) : (!llvm.ptr, i64, i64, i64) -> i64
      %toggle = arith.cmpi ne, %locks, %c0 : i64
      scf.if %toggle {
        func.call @leds_all(%locks) : (i64) -> ()
      }
      %issyn = arith.cmpi eq, %type, %c0 : i64
      scf.if %issyn {
        func.call @ptr_publish(%d) : (!llvm.ptr) -> ()
      }
    }
    %r = func.call @ev_post(%d, %ev) : (!llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      %ep = layout.addr %d, @vin_dev::@err : !llvm.ptr
      %none = llvm.cmpxchg %ep, %c0, %r acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    }
    return
  }

  //===-- configuration -------------------------------------------------===//

  // select/subsel; returns the size byte.
  func.func private @cfg_select(%v: !llvm.ptr, %sel: i64, %sub: i64) -> i64 {
    %osel = layout.offset @vin_cfg::@select
    %osub = layout.offset @vin_cfg::@subsel
    %osize = layout.offset @vin_cfg::@size
    llvm.call @virtio_cfg_write8(%v, %osel, %sel) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @virtio_cfg_write8(%v, %osub, %sub) : (!llvm.ptr, i64, i64) -> ()
    %n = llvm.call @virtio_cfg_read8(%v, %osize) : (!llvm.ptr, i64) -> i64
    return %n : i64
  }

  // Copies the string of `sel` (at most 63 bytes) to the @vin_str str.
  func.func private @cfg_string(%v: !llvm.ptr, %str: !llvm.ptr, %sel: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %u = layout.offset @vin_cfg::@u
    %n0 = func.call @cfg_select(%v, %sel, %c0) : (!llvm.ptr, i64, i64) -> i64
    %n = arith.minui %n0, %c63 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.addi %i, %u : i64
      %b = llvm.call @virtio_cfg_read8(%v, %o) : (!llvm.ptr, i64) -> i64
      %b8 = arith.trunci %b : i64 to i8
      layout.store %b8, %str, @vin_str::@bytes[%i] : i8, !llvm.ptr
    }
    layout.store %n, %str, @vin_str::@len atomic release : i64, !llvm.ptr
    return
  }

  // Bit `bit` of the EV_BITS bitmap for event type `type`.
  func.func private @ev_bit(%v: !llvm.ptr, %type: i64, %bit: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %u = layout.offset @vin_cfg::@u
    %sel = arith.constant 17 : i64
    %false = arith.constant false
    %n = func.call @cfg_select(%v, %sel, %type) : (!llvm.ptr, i64, i64) -> i64
    %byte = arith.shrui %bit, %c3 : i64
    %in = arith.cmpi ult, %byte, %n : i64
    %r = scf.if %in -> (i1) {
      %o = arith.addi %byte, %u : i64
      %b = llvm.call @virtio_cfg_read8(%v, %o) : (!llvm.ptr, i64) -> i64
      %sh = arith.andi %bit, %c7 : i64
      %x = arith.shrui %b, %sh : i64
      %y = arith.andi %x, %c1 : i64
      %set = arith.cmpi ne, %y, %c0 : i64
      scf.yield %set : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // EV_BITS of `type` is not empty.
  func.func private @ev_any(%v: !llvm.ptr, %type: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %sel = arith.constant 17 : i64
    %n = func.call @cfg_select(%v, %sel, %type) : (!llvm.ptr, i64, i64) -> i64
    %r = arith.cmpi ne, %n, %c0 : i64
    return %r : i1
  }

  // ABS_INFO of axis -> the axis range of device d.
  func.func private @abs_info(%v: !llvm.ptr, %d: !llvm.ptr, %axis: i64) {
    %sel = arith.constant 18 : i64
    %u = layout.offset @vin_cfg::@u
    %omin = layout.offset @vin_absinfo::@min
    %omax = layout.offset @vin_absinfo::@max
    %cmin = arith.addi %u, %omin : i64
    %cmax = arith.addi %u, %omax : i64
    %n = func.call @cfg_select(%v, %sel, %axis) : (!llvm.ptr, i64, i64) -> i64
    // Size 0: the device has no such axis (virtio 1.2 §5.8.5.1); the range
    // stays unknown rather than reading the union's leftovers.
    %need = layout.offset @vin_absinfo::@fuzz
    %has = arith.cmpi uge, %n, %need : i64
    scf.if %has {
      %mn = llvm.call @virtio_cfg_read32(%v, %cmin) : (!llvm.ptr, i64) -> i64
      %mx = llvm.call @virtio_cfg_read32(%v, %cmax) : (!llvm.ptr, i64) -> i64
      %mn32 = arith.trunci %mn : i64 to i32
      %mx32 = arith.trunci %mx : i64 to i32
      %smn = arith.extsi %mn32 : i32 to i64
      %smx = arith.extsi %mx32 : i32 to i64
      %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
      %a = layout.addr %st, @uidev::@absr[%axis] : !llvm.ptr
      layout.store %smn, %a, @vin_abs::@min atomic release : i64, !llvm.ptr
      layout.store %smx, %a, @vin_abs::@max atomic release : i64, !llvm.ptr
    }
    return
  }

  // ID_DEVIDS (four le16, kept only when the device returns all 8 bytes)
  // and the first 8 bytes of PROP_BITS of d.
  func.func private @read_ids(%v: !llvm.ptr, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %sel_props = arith.constant 16 : i64
    %u = layout.offset @vin_cfg::@u
    %ids = layout.addr %d, @vin_dev::@ids : !llvm.ptr
    %n = func.call @cfg_select(%v, %c3, %c0) : (!llvm.ptr, i64, i64) -> i64
    %full = arith.cmpi uge, %n, %c8 : i64
    scf.if %full {
      scf.for %i = %c0 to %c8 step %c2 : i64 {
        %o = arith.addi %u, %i : i64
        %x = llvm.call @virtio_cfg_read16(%v, %o) : (!llvm.ptr, i64) -> i64
        %x16 = arith.trunci %x : i64 to i16
        %p = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %x16, %p : i16, !llvm.ptr
      }
    }
    %pn = func.call @cfg_select(%v, %sel_props, %c0) : (!llvm.ptr, i64, i64) -> i64
    %pk = arith.minui %pn, %c8 : i64
    %props = scf.for %i = %c0 to %pk step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.addi %u, %i : i64
      %b = llvm.call @virtio_cfg_read8(%v, %o) : (!llvm.ptr, i64) -> i64
      %sh = arith.muli %i, %c8 : i64
      %bs = arith.shli %b, %sh : i64
      %a = arith.ori %acc, %bs : i64
      scf.yield %a : i64
    }
    layout.store %props, %d, @vin_dev::@props atomic release : i64, !llvm.ptr
    return
  }

  // Fills name, serial, ids, kind and axis ranges of d from the
  // configuration.
  func.func private @read_config(%v: !llvm.ptr, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c30 = arith.constant 30 : i64
    %c17 = arith.constant 17 : i64
    %name = layout.addr %d, @vin_dev::@name : !llvm.ptr
    %serial = layout.addr %d, @vin_dev::@serial : !llvm.ptr
    func.call @cfg_string(%v, %name, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @cfg_string(%v, %serial, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @read_ids(%v, %d) : (!llvm.ptr, !llvm.ptr) -> ()
    %kbd = func.call @ev_bit(%v, %c1, %c30) : (!llvm.ptr, i64, i64) -> i1
    %abs = func.call @ev_any(%v, %c3) : (!llvm.ptr, i64) -> i1
    %led = func.call @ev_any(%v, %c17) : (!llvm.ptr, i64) -> i1
    %k0 = arith.extui %kbd : i1 to i64
    %a0 = arith.extui %abs : i1 to i64
    %l0 = arith.extui %led : i1 to i64
    %a1 = arith.shli %a0, %c1 : i64
    %l1 = arith.shli %l0, %c2 : i64
    %k1 = arith.ori %k0, %a1 : i64
    %k2 = arith.ori %k1, %l1 : i64
    // A tablet reports its wheel as EV_REL too: REL_X makes a mouse.
    %rel = func.call @ev_bit(%v, %c2, %c0) : (!llvm.ptr, i64, i64) -> i1
    %vrel = layout.constant @VIN_REL
    %r0 = arith.select %rel, %vrel, %c0 : i64
    %kind = arith.ori %k2, %r0 : i64
    %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
    layout.store %kind, %st, @uidev::@kind atomic release : i64, !llvm.ptr
    scf.if %abs {
      func.call @abs_info(%v, %d, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @abs_info(%v, %d, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %z = func.call @cfg_select(%v, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    return
  }

  //===-- probe ---------------------------------------------------------===//

  func.func @input_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %nbuf = layout.constant @VIN_NBUF
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %gn = llvm.mlir.addressof @input_ndev : !llvm.ptr
    %idx = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %full = arith.cmpi uge, %idx, %c4 : i64
    %r = scf.if %full -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %dsz = layout.size @vin_dev
      %d = llvm.call @alloc_zeroed(%dsz) : (i64) -> !llvm.ptr
      %esz = layout.size @vin_event
      %bytes = arith.muli %nbuf, %esz : i64
      %bufs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
      %nob = llvm.icmp "eq" %bufs, %null : !llvm.ptr
      %nomem = arith.ori %nod, %nob : i1
      %rr = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        layout.store %bufs, %d, @vin_dev::@bufs atomic release : !llvm.ptr, !llvm.ptr
        %stp = layout.addr %d, @vin_dev::@st : !llvm.ptr
        %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %o = llvm.call @virtio_open(%pci, %c0, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %opened = arith.cmpi eq, %o, %c0 : i64
        %r2 = scf.if %opened -> (i64) {
          %v = llvm.load %out : !llvm.ptr -> !llvm.ptr
          layout.store %v, %d, @vin_dev::@vdev atomic release : !llvm.ptr, !llvm.ptr
          func.call @read_config(%v, %d) : (!llvm.ptr, !llvm.ptr) -> ()
          %cb = work.fn_addr @event_done
          %sb = work.fn_addr @status_done
          %eq = llvm.call @vq_create(%v, %c0, %c0, %cb, %d) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %sq = llvm.call @vq_create(%v, %c1, %c0, %sb, %d) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          layout.store %eq, %d, @vin_dev::@eventq atomic release : !llvm.ptr, !llvm.ptr
          layout.store %sq, %d, @vin_dev::@statusq atomic release : !llvm.ptr, !llvm.ptr
          %eok = llvm.icmp "ne" %eq, %null : !llvm.ptr
          %sok = llvm.icmp "ne" %sq, %null : !llvm.ptr
          %qok = arith.andi %eok, %sok : i1
          %r3 = scf.if %qok -> (i64) {
            %dr = llvm.call @virtio_driver_ok(%v) : (!llvm.ptr) -> i64
            %dok = arith.cmpi eq, %dr, %c0 : i64
            // Numbered in PCI order: boot probes of several input
            // devices run at once and publish in turn (io/device.mlir).
            %ix = scf.if %dok -> (i64) {
              llvm.call @device_turn(%pci) : (!llvm.ptr) -> ()
              %i = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
              scf.yield %i : i64
            } else {
              scf.yield %c4 : i64
            }
            %room = arith.cmpi ult, %ix, %c4 : i64
            %fit = arith.select %room, %dr, %ebusy : i64
            %pubok = arith.andi %dok, %room : i1
            %r4 = scf.if %pubok -> (i64) {
              // Published before the first post: queries see it.
              layout.store %ix, %stp, @uidev::@index atomic release : i64, !llvm.ptr
              %g = llvm.mlir.addressof @input_devs : !llvm.ptr
              %slot = llvm.getelementptr %g[0, %ix] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x ptr>
              llvm.store %d, %slot atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %idx1 = arith.addi %ix, %c1 : i64
              llvm.store %idx1, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %qsz = layout.load %eq, @vq::@size : !llvm.ptr -> i64
              %npost = arith.minui %nbuf, %qsz : i64
              %p = scf.for %i = %c0 to %npost step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
                %prev = arith.cmpi eq, %acc, %c0 : i64
                %x = scf.if %prev -> (i64) {
                  %esz2 = layout.size @vin_event
                  %bo = arith.muli %i, %esz2 : i64
                  %b = llvm.getelementptr %bufs[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %s = func.call @ev_post(%d, %b) : (!llvm.ptr, !llvm.ptr) -> i64
                  scf.yield %s : i64
                } else {
                  scf.yield %acc : i64
                }
                scf.yield %x : i64
              }
              scf.yield %p : i64
            } else {
              %fe = arith.select %dok, %fit, %dr : i64
              scf.yield %fe : i64
            }
            scf.yield %r4 : i64
          } else {
            scf.yield %enomem : i64
          }
          %closefail = arith.cmpi ne, %r3, %c0 : i64
          scf.if %closefail {
            llvm.call @virtio_close(%v) : (!llvm.ptr) -> ()
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %o : i64
        }
        scf.yield %r2 : i64
      }
      %ok = arith.cmpi eq, %rr, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @input_msg : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %ns = layout.addr %d, @vin_dev::@name : !llvm.ptr
        %nm = layout.addr %ns, @vin_str::@bytes[%c0] : !llvm.ptr
        llvm.call @puts(%nm) : (!llvm.ptr) -> ()
        %mk = llvm.mlir.addressof @input_msg_kind : !llvm.ptr
        llvm.call @puts(%mk) : (!llvm.ptr) -> ()
        %kind = func.call @kind_of(%d) : (!llvm.ptr) -> i64
        llvm.call @putu64(%kind) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      } else {
        %m = llvm.mlir.addressof @input_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- queries -------------------------------------------------------===//

  func.func @input_devices() -> i64 {
    %gn = llvm.mlir.addressof @input_ndev : !llvm.ptr
    %n = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @input_dev_kind(%i: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %k = func.call @kind_of(%d) : (!llvm.ptr) -> i64
      scf.yield %k : i64
    }
    return %r : i64
  }

  func.func @input_dev_ids(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %ids = layout.addr %d, @vin_dev::@ids : !llvm.ptr
      %sz = layout.size @vin_devids
      "llvm.intr.memcpy"(%out, %ids, %sz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @input_dev_props(%i: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %p = layout.load %d, @vin_dev::@props atomic acquire : !llvm.ptr -> i64
      scf.yield %p : i64
    }
    return %r : i64
  }

  // Name (serial = false) or serial string of device i.
  func.func private @copy_str(%i: i64, %serial: i1, %dst: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %pn = layout.addr %d, @vin_dev::@name : !llvm.ptr
      %ps = layout.addr %d, @vin_dev::@serial : !llvm.ptr
      %str = arith.select %serial, %ps, %pn : !llvm.ptr
      %n = layout.load %str, @vin_str::@len atomic acquire : !llvm.ptr -> i64
      %m0 = arith.maxsi %max, %c0 : i64
      %k = arith.minui %n, %m0 : i64
      %src = layout.addr %str, @vin_str::@bytes[%c0] : !llvm.ptr
      "llvm.intr.memcpy"(%dst, %src, %k) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @input_dev_name(%i: i64, %dst: !llvm.ptr, %max: i64) -> i64 {
    %false = arith.constant false
    %r = func.call @copy_str(%i, %false, %dst, %max) : (i64, i1, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @input_dev_serial(%i: i64, %dst: !llvm.ptr, %max: i64) -> i64 {
    %true = arith.constant true
    %r = func.call @copy_str(%i, %true, %dst, %max) : (i64, i1, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @input_abs_range(%i: i64, %axis: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %k = func.call @kind_of(%d) : (!llvm.ptr) -> i64
      %ab = arith.andi %k, %c2 : i64
      %hasabs = arith.cmpi ne, %ab, %c0 : i64
      %axok = arith.cmpi ule, %axis, %c1 : i64
      %go = arith.andi %hasabs, %axok : i1
      %rr = scf.if %go -> (i64) {
        %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
        %a = layout.addr %st, @uidev::@absr[%axis] : !llvm.ptr
        %mn = layout.load %a, @vin_abs::@min atomic acquire : !llvm.ptr -> i64
        %mx = layout.load %a, @vin_abs::@max atomic acquire : !llvm.ptr -> i64
        llvm.store %mn, %out : i64, !llvm.ptr
        %op = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %mx, %op : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- state -------------------------------------------------------===//

  func.func @input_key_down(%i: i64, %code: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %cnt = layout.constant @KEY_CNT
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %d, %null : !llvm.ptr
    %in = arith.cmpi ult, %code, %cnt : i64
    %ok = arith.andi %has, %in : i1
    %r = scf.if %ok -> (i64) {
      %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
      %k = llvm.call @uidev_key(%st, %code) : (!llvm.ptr, i64) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @input_axis(%i: i64, %type: i64, %code: i64, %out: !llvm.ptr) -> i64 {
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
      %x = llvm.call @uidev_axis(%st, %type, %code, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @input_dev_stats(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev(%i) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %einval : i64
    } else {
      %st = layout.addr %d, @vin_dev::@st : !llvm.ptr
      %f = layout.load %st, @uidev::@frames atomic monotonic : !llvm.ptr -> i64
      %l = layout.load %st, @uidev::@drops atomic monotonic : !llvm.ptr -> i64
      %e = layout.load %d, @vin_dev::@err atomic acquire : !llvm.ptr -> i64
      llvm.store %f, %out : i64, !llvm.ptr
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %l, %o1 : i64, !llvm.ptr
      %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %e, %o2 : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
