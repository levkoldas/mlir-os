// Per-device evdev state and frame assembly (spec §17.3), between a
// virtio-input device (virtio/vinputio.mlir) and the UI layer (io/ui.mlir).
//
// Protocol: the Linux input event protocol (Documentation/input/
// event-codes.rst, which virtio-input §5.8 adopts): a device reports
// changes as EV_KEY / EV_REL / EV_ABS events and closes each frame with
// EV_SYN SYN_REPORT; the changes of a frame happen at once.  So events are
// collected (at most UIDEV_PEND = 32 per frame) and applied together at
// SYN_REPORT, in this order: absolute axes, relative axes (the pointer
// moves once per frame, ui_pointer_abs / ui_pointer_rel), key and button
// transitions in arrival order (ui_key / ui_button), then the wheel
// (ui_wheel, REL_WHEEL vertical and REL_HWHEEL horizontal).  Modifiers,
// locks and key repeat are the seat's (io/ui.mlir), so a modifier held on
// one keyboard applies to the keys of every other.
//
// State (@uidev, guest/layout/vinput.mlir), as of the last applied frame:
//   keys      bitmap of every key and button code 0..KEY_MAX (0x2ff), as
//             EV_BITS advertises them; only transitions reach the UI, as
//             in the Linux input core (input_get_disposition): a press or
//             an autorepeat (value 2) of a held key and a release of a
//             released one are dropped, an autorepeat of a key not held is
//             a press.  Repeats come from the seat's own timer (io/ui.mlir)
//             at one rate whatever the device: QEMU's virtio keyboard
//             (hw/input/virtio-input-hid.c) advertises EV_REP with an
//             empty bitmap, i.e. leaves autorepeat to the driver as Linux
//             does (input_enable_softrepeat), and reports a host
//             autorepeat as another press (value 1) of the held key
//   abs       the value of every absolute axis 0..ABS_MAX; ABS_X / ABS_Y
//             normalized by their ABS_INFO range to 0..65535 for the UI
//   rel       running totals of every relative axis 0..REL_MAX
//   frames, drops   frames applied and frames lost
//
// SYN_DROPPED (the device's buffer overflowed: events were lost) and a
// frame longer than UIDEV_PEND: the frame being collected is discarded
// and everything up to and including the next SYN_REPORT is ignored, as
// the protocol requires.  The device cannot be asked for its state
// (virtio-input has no state query, unlike EVIOCGKEY), so the state is
// resynchronized to the one state that cannot leave a key stuck: every
// held key and button is released, each with an up event to the UI (a
// modifier key releases its modifier); a key still held comes back with
// the host's next autorepeat press.  Axis values and totals are kept.
//
//   uidev_event(st, type, code, value) -> the lock report of a frame's
//       SYN_REPORT (0 otherwise): the locks its keys toggled (UI_MOD_CAPS,
//       UI_MOD_NUM) | the seat's locks after the frame << UI_LOCK_SHIFT,
//       0 when no lock toggled (the caller sets the LEDs)
//   uidev_key(st, code) -> 1 held, 0 not (code < KEY_CNT)
//   uidev_axis(st, type, code, out) -> 0 | -EINVAL: abs value (EV_ABS) or
//       relative total (EV_REL) of axis code into out (i64)
// The caller sets @index, @kind and @absr and serializes calls per device
// (its eventq callback).  O(1) per event; SYN_REPORT is O(frame events),
// a resync O(KEY_CNT / 64) plus O(1) per held key.
module {
  llvm.func @ui_key(i64, i64, i64) -> i64
  llvm.func @ui_button(i64, i64, i64)
  llvm.func @ui_pointer_rel(i64, i64, i64)
  llvm.func @ui_pointer_abs(i64, i64, i64)
  llvm.func @ui_wheel(i64, i64, i64)

  // Word address and bit of key code in the bitmap.
  func.func private @key_word(%st: !llvm.ptr, %code: i64) -> (!llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %wi = arith.shrui %code, %c6 : i64
    %bi = arith.andi %code, %c63 : i64
    %w = layout.addr %st, @uidev::@keys[%wi] : !llvm.ptr
    %bit = arith.shli %c1, %bi : i64
    return %w, %bit : !llvm.ptr, i64
  }

  func.func @uidev_key(%st: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cnt = layout.constant @KEY_CNT
    %in = arith.cmpi ult, %code, %cnt : i64
    %r = scf.if %in -> (i64) {
      %w, %bit = func.call @key_word(%st, %code) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %v = llvm.load %w atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %m = arith.andi %v, %bit : i64
      %held = arith.cmpi ne, %m, %c0 : i64
      %x = arith.select %held, %c1, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @uidev_axis(%st: !llvm.ptr, %type: i64, %code: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %evabs = layout.constant @EV_ABS
    %evrel = layout.constant @EV_REL
    %acnt = layout.constant @ABS_CNT
    %rcnt = layout.constant @REL_CNT
    %isabs = arith.cmpi eq, %type, %evabs : i64
    %isrel = arith.cmpi eq, %type, %evrel : i64
    %ain = arith.cmpi ult, %code, %acnt : i64
    %rin = arith.cmpi ult, %code, %rcnt : i64
    %aok = arith.andi %isabs, %ain : i1
    %rok = arith.andi %isrel, %rin : i1
    scf.if %aok {
      %p = layout.addr %st, @uidev::@abs[%code] : !llvm.ptr
      %v = llvm.load %p atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
      %v64 = arith.extsi %v : i32 to i64
      llvm.store %v64, %out : i64, !llvm.ptr
    }
    scf.if %rok {
      %p = layout.addr %st, @uidev::@rel[%code] : !llvm.ptr
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      llvm.store %v, %out : i64, !llvm.ptr
    }
    %ok = arith.ori %aok, %rok : i1
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  // ABS_X (axis 0) or ABS_Y (1) normalized to 0..65535 by its range.
  func.func private @norm(%st: !llvm.ptr, %axis: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %full = arith.constant 65535 : i64
    %p = layout.addr %st, @uidev::@abs[%axis] : !llvm.ptr
    %v32 = llvm.load %p : !llvm.ptr -> i32
    %v = arith.extsi %v32 : i32 to i64
    %r = layout.addr %st, @uidev::@absr[%axis] : !llvm.ptr
    %mn = layout.load %r, @vin_abs::@min : !llvm.ptr -> i64
    %mx = layout.load %r, @vin_abs::@max : !llvm.ptr -> i64
    %span = arith.subi %mx, %mn : i64
    %ok = arith.cmpi sgt, %span, %c0 : i64
    %n = scf.if %ok -> (i64) {
      %a = arith.maxsi %v, %mn : i64
      %b = arith.minsi %a, %mx : i64
      %o = arith.subi %b, %mn : i64
      %s = arith.muli %o, %full : i64
      %q = arith.divui %s, %span : i64
      scf.yield %q : i64
    } else {
      scf.yield %c0 : i64
    }
    return %n : i64
  }

  // A key or button transition to the UI; returns ui_key's lock report
  // (0 for a button).
  func.func private @emit_key(%st: !llvm.ptr, %code: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %bm = layout.constant @BTN_MOUSE
    %idx = layout.load %st, @uidev::@index : !llvm.ptr -> i64
    %k = arith.subi %code, %bm : i64
    %btn = arith.cmpi ult, %k, %c8 : i64
    %r = scf.if %btn -> (i64) {
      llvm.call @ui_button(%idx, %code, %value) : (i64, i64, i64) -> ()
      scf.yield %c0 : i64
    } else {
      %l = llvm.call @ui_key(%idx, %code, %value) : (i64, i64, i64) -> i64
      scf.yield %l : i64
    }
    return %r : i64
  }

  // Applies key event (code, value); returns ui_key's lock report.
  func.func private @apply_key(%st: !llvm.ptr, %code: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %cnt = layout.constant @KEY_CNT
    %in = arith.cmpi ult, %code, %cnt : i64
    %r = scf.if %in -> (i64) {
      %w, %bit = func.call @key_word(%st, %code) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %v = llvm.load %w : !llvm.ptr -> i64
      %m = arith.andi %v, %bit : i64
      %held = arith.cmpi ne, %m, %c0 : i64
      %isup = arith.cmpi eq, %value, %c0 : i64
      %isdown = arith.cmpi eq, %value, %c1 : i64
      %isrep = arith.cmpi eq, %value, %c2 : i64
      %true = arith.constant true
      %free = arith.xori %held, %true : i1
      // Transitions: release of a held key, press (or repeat) of a free
      // key.
      %rel = arith.andi %isup, %held : i1
      %pd = arith.ori %isdown, %isrep : i1
      %press = arith.andi %pd, %free : i1
      %nbit = arith.xori %bit, %m1 : i64
      %set = arith.ori %v, %bit : i64
      %clr = arith.andi %v, %nbit : i64
      %v1 = arith.select %press, %set, %v : i64
      %v2 = arith.select %rel, %clr, %v1 : i64
      llvm.store %v2, %w atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      %tr = arith.ori %press, %rel : i1
      %ev = arith.select %press, %c1, %c0 : i64
      %l = scf.if %tr -> (i64) {
        %x = func.call @emit_key(%st, %code, %ev) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Applies the collected frame (SYN_REPORT).
  func.func private @apply(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %evkey = layout.constant @EV_KEY
    %evrel = layout.constant @EV_REL
    %evabs = layout.constant @EV_ABS
    %acnt = layout.constant @ABS_CNT
    %rcnt = layout.constant @REL_CNT
    %rwheel = layout.constant @REL_WHEEL
    %rhwheel = layout.constant @REL_HWHEEL
    %n = layout.load %st, @uidev::@npend : !llvm.ptr -> i64
    // Axes: (abs moved, rx, ry, wheel, hwheel).
    %ax:5 = scf.for %i = %c0 to %n step %c1 iter_args(%am = %false, %rx = %c0, %ry = %c0, %wh = %c0, %hw = %c0) -> (i1, i64, i64, i64, i64) : i64 {
      %e = layout.addr %st, @uidev::@pend[%i] : !llvm.ptr
      %t16 = layout.load %e, @vin_event::@type : !llvm.ptr -> i16
      %c16 = layout.load %e, @vin_event::@code : !llvm.ptr -> i16
      %v32 = layout.load %e, @vin_event::@value : !llvm.ptr -> i32
      %type = arith.extui %t16 : i16 to i64
      %code = arith.extui %c16 : i16 to i64
      %value = arith.extsi %v32 : i32 to i64
      %isabs = arith.cmpi eq, %type, %evabs : i64
      %ain = arith.cmpi ult, %code, %acnt : i64
      %doabs = arith.andi %isabs, %ain : i1
      scf.if %doabs {
        %p = layout.addr %st, @uidev::@abs[%code] : !llvm.ptr
        llvm.store %v32, %p atomic monotonic {alignment = 4 : i64} : i32, !llvm.ptr
      }
      %c2 = arith.constant 2 : i64
      %xy = arith.cmpi ult, %code, %c2 : i64
      %absxy = arith.andi %doabs, %xy : i1
      %am1 = arith.ori %am, %absxy : i1
      %isrel = arith.cmpi eq, %type, %evrel : i64
      %rin = arith.cmpi ult, %code, %rcnt : i64
      %dorel = arith.andi %isrel, %rin : i1
      scf.if %dorel {
        %p = layout.addr %st, @uidev::@rel[%code] : !llvm.ptr
        %old = llvm.load %p : !llvm.ptr -> i64
        %new = arith.addi %old, %value : i64
        llvm.store %new, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %isx = arith.cmpi eq, %code, %c0 : i64
      %isy = arith.cmpi eq, %code, %c1 : i64
      %isw = arith.cmpi eq, %code, %rwheel : i64
      %ish = arith.cmpi eq, %code, %rhwheel : i64
      %ax0 = arith.andi %dorel, %isx : i1
      %ay0 = arith.andi %dorel, %isy : i1
      %aw0 = arith.andi %dorel, %isw : i1
      %ah0 = arith.andi %dorel, %ish : i1
      %dx = arith.select %ax0, %value, %c0 : i64
      %dy = arith.select %ay0, %value, %c0 : i64
      %dw = arith.select %aw0, %value, %c0 : i64
      %dh = arith.select %ah0, %value, %c0 : i64
      %rx1 = arith.addi %rx, %dx : i64
      %ry1 = arith.addi %ry, %dy : i64
      %wh1 = arith.addi %wh, %dw : i64
      %hw1 = arith.addi %hw, %dh : i64
      scf.yield %am1, %rx1, %ry1, %wh1, %hw1 : i1, i64, i64, i64, i64
    }
    %idx = layout.load %st, @uidev::@index : !llvm.ptr -> i64
    scf.if %ax#0 {
      %nx = func.call @norm(%st, %c0) : (!llvm.ptr, i64) -> i64
      %ny = func.call @norm(%st, %c1) : (!llvm.ptr, i64) -> i64
      llvm.call @ui_pointer_abs(%idx, %nx, %ny) : (i64, i64, i64) -> ()
    }
    %mx = arith.cmpi ne, %ax#1, %c0 : i64
    %my = arith.cmpi ne, %ax#2, %c0 : i64
    %moved = arith.ori %mx, %my : i1
    scf.if %moved {
      llvm.call @ui_pointer_rel(%idx, %ax#1, %ax#2) : (i64, i64, i64) -> ()
    }
    %led = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = layout.addr %st, @uidev::@pend[%i] : !llvm.ptr
      %t16 = layout.load %e, @vin_event::@type : !llvm.ptr -> i16
      %c16 = layout.load %e, @vin_event::@code : !llvm.ptr -> i16
      %v32 = layout.load %e, @vin_event::@value : !llvm.ptr -> i32
      %type = arith.extui %t16 : i16 to i64
      %code = arith.extui %c16 : i16 to i64
      %value = arith.extui %v32 : i32 to i64
      %iskey = arith.cmpi eq, %type, %evkey : i64
      %l = scf.if %iskey -> (i64) {
        %x = func.call @apply_key(%st, %code, %value) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      // Toggled locks accumulate; the seat's locks after the last toggle.
      %has = arith.cmpi ne, %l, %c0 : i64
      %locks = layout.constant @UI_MOD_LOCKS
      %tog0 = arith.andi %acc, %locks : i64
      %tog1 = arith.andi %l, %locks : i64
      %tog = arith.ori %tog0, %tog1 : i64
      %lsh = layout.constant @UI_LOCK_SHIFT
      %now = arith.shrui %l, %lsh : i64
      %nows = arith.shli %now, %lsh : i64
      %merged = arith.ori %tog, %nows : i64
      %a = arith.select %has, %merged, %acc : i64
      scf.yield %a : i64
    }
    %wv = arith.cmpi ne, %ax#3, %c0 : i64
    %wh = arith.cmpi ne, %ax#4, %c0 : i64
    %wheel = arith.ori %wv, %wh : i1
    scf.if %wheel {
      llvm.call @ui_wheel(%idx, %ax#4, %ax#3) : (i64, i64, i64) -> ()
    }
    return %led : i64
  }

  // SYN_DROPPED or overflow: discard until SYN_REPORT, release every held
  // key and button.
  func.func private @resync(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %m1 = arith.constant -1 : i64
    layout.store %c0, %st, @uidev::@npend : i64, !llvm.ptr
    layout.store %c1, %st, @uidev::@dropping : i64, !llvm.ptr
    %d = layout.load %st, @uidev::@drops : !llvm.ptr -> i64
    %d1 = arith.addi %d, %c1 : i64
    layout.store %d1, %st, @uidev::@drops atomic monotonic : i64, !llvm.ptr
    scf.for %wi = %c0 to %c12 step %c1 : i64 {
      %w = layout.addr %st, @uidev::@keys[%wi] : !llvm.ptr
      %v0 = llvm.load %w : !llvm.ptr -> i64
      %base = arith.shli %wi, %c6 : i64
      %left = scf.while (%v = %v0) : (i64) -> i64 {
        %more = arith.cmpi ne, %v, %c0 : i64
        scf.condition(%more) %v : i64
      } do {
      ^bb0(%v: i64):
        %b = math.cttz %v : i64
        %code = arith.addi %base, %b : i64
        %bit = arith.shli %c1, %b : i64
        %nb = arith.xori %bit, %m1 : i64
        %rest = arith.andi %v, %nb : i64
        llvm.store %rest, %w atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        // A release toggles no lock: its lock report is 0.
        %none = func.call @emit_key(%st, %code, %c0) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %rest : i64
      }
    }
    return
  }

  func.func @uidev_event(%st: !llvm.ptr, %type: i64, %code: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %evsyn = layout.constant @EV_SYN
    %report = layout.constant @SYN_REPORT
    %dropped = layout.constant @SYN_DROPPED
    %cap = layout.constant @UIDEV_PEND
    %drop = layout.load %st, @uidev::@dropping : !llvm.ptr -> i64
    %dropping = arith.cmpi ne, %drop, %c0 : i64
    %issyn = arith.cmpi eq, %type, %evsyn : i64
    %r = scf.if %issyn -> (i64) {
      %isrep = arith.cmpi eq, %code, %report : i64
      %isdrop = arith.cmpi eq, %code, %dropped : i64
      %x = scf.if %isrep -> (i64) {
        %led = scf.if %dropping -> (i64) {
          layout.store %c0, %st, @uidev::@dropping : i64, !llvm.ptr
          scf.yield %c0 : i64
        } else {
          %l = func.call @apply(%st) : (!llvm.ptr) -> i64
          %f = layout.load %st, @uidev::@frames : !llvm.ptr -> i64
          %f1 = arith.addi %f, %c1 : i64
          layout.store %f1, %st, @uidev::@frames atomic monotonic : i64, !llvm.ptr
          scf.yield %l : i64
        }
        layout.store %c0, %st, @uidev::@npend : i64, !llvm.ptr
        scf.yield %led : i64
      } else {
        scf.if %isdrop {
          func.call @resync(%st) : (!llvm.ptr) -> ()
        }
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.if %dropping {
      } else {
        %n = layout.load %st, @uidev::@npend : !llvm.ptr -> i64
        %full = arith.cmpi uge, %n, %cap : i64
        scf.if %full {
          func.call @resync(%st) : (!llvm.ptr) -> ()
        } else {
          %e = layout.addr %st, @uidev::@pend[%n] : !llvm.ptr
          %t16 = arith.trunci %type : i64 to i16
          %c16 = arith.trunci %code : i64 to i16
          %v32 = arith.trunci %value : i64 to i32
          layout.store %t16, %e, @vin_event::@type : i16, !llvm.ptr
          layout.store %c16, %e, @vin_event::@code : i16, !llvm.ptr
          layout.store %v32, %e, @vin_event::@value : i32, !llvm.ptr
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %st, @uidev::@npend : i64, !llvm.ptr
        }
      }
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
