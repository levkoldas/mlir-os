// Native UI events (spec §17.3): keyboard focus, text input, the pointer
// and per-target event queues, fed by the per-device evdev frames of
// io/uidev.mlir.
//
// Events (@ui_event, guest/layout/vinput.mlir): key down / up / repeat
// with the evdev key code and the seat's modifiers; text (the UTF-8 of
// one code point); pointer motion (the position after it in display
// pixels and the pixels moved); button down / up; wheel (vertical and
// horizontal detents); wake (ui_wake: another task asks the target's
// reader to look at its own state; no payload, merged like motion).
// Every event carries the pointer position and the seat's modifiers.  A
// key event of a keypad key pressed while NumLock xor Shift is clear
// carries the code of the navigation key it acts as
// (ui_key_nav: KP_4 is KEY_LEFT), its release too whatever the modifiers
// are by then; its mods still show Shift when Shift is held.
//
// Seat (one, all keyboards): the modifiers are UI_MOD_* bits tracked from
// key transitions (uidev delivers only transitions): Shift, Control, Alt
// (Alt_L), AltGr (Alt_R), Meta (Super_L / Super_R, KEY_LEFTMETA /
// KEY_RIGHTMETA), each left and right apart, a bit set while any keyboard
// holds one of its keys (a count per bit, as an xkb seat's keyboard group
// merges its keyboards); CapsLock and NumLock toggle on their key's press
// (off at ui_init, as in the Linux console and xkb) and ui_key reports the
// toggle so the driver sets every keyboard's LEDs.  The mods of a key
// event are those after its transition (a Shift press carries Shift).
//
// Key repeat: QEMU's virtio keyboard sends no autorepeat events (it
// advertises EV_REP with an empty bitmap, leaving repeat to the driver as
// Linux's input core does with its 250 ms / 33 ms software repeat), and
// uidev drops device repeats, so the seat repeats in software with one
// timer: the last pressed key that is no modifier or lock repeats after
// UI_REPEAT_DELAY_NS (600 ms), then every UI_REPEAT_PERIOD_NS (40 ms, 25
// per second): the X server's 660 ms / 25 Hz default as KDE Plasma (600 ms
// / 25/s), Hyprland and niri (repeat_delay 600, repeat_rate 25) set it;
// GNOME uses 500 ms / 30 ms, macOS 375 ms / 90 ms.  The repeats follow a
// fixed grid from the press (a late timer skips to one period from now
// rather than bursting).  Each repeat is a key event with value 2 and the
// key's text with the seat's current modifiers, to the focused target
// (the console gets the text).  Releasing that key, pressing another
// (which repeats instead, as Wayland clients and GTK do) or moving the
// focus ends it; releasing another key does not.
//
// Focus: events go to the focused target.  Target 0 is the console: it
// has no event queue, its text enters the unified character queue
// (io/input.mlir, source 1) as whole UTF-8 sequences, which the shell
// reads.  ui_target_open makes another target (UI_TARGETS = 4 in all) with
// a queue of 64 events; ui_focus moves the focus; closing the focused
// target returns the focus to the console.  Text input is a per-target
// flag (on when opened): with it off, key events reach the target but no
// text is produced from them.  The console is focused at ui_init.
//
// Text: key presses and repeats of the focused target with text input on
// go through the keymap (io/uikeymap.mlir) with the seat's modifiers.  A
// dead key is held pending (one per seat); the next character composes
// with it (ui_compose), and a character that does not compose is
// preceded by the accent's spacing character (Windows US-International
// behaviour); a second dead key emits
// the first one's spacing character and becomes pending; a control
// character (below 0x20, or 0x7F) cancels the pending dead key and is
// delivered.  Keys that type nothing (modifiers, function keys) leave it
// pending, so AltGr + ' then Shift + e gives É.  Moving the focus or
// turning text input off for the focused target drops a pending dead key.
//
// Pointer: one position for all pointing devices.  Relative motion is
// added and clamped to the display (0..w-1, 0..h-1); absolute devices
// report positions normalized to 0..65535 by uidev, scaled to the
// display.  The display is 640x480 until ui_display (the compositor) sets
// it; the pointer starts at its center.  A pointer listener (the
// compositor's cursor) is called after every position change, outside the
// lock, and reads the latest position with ui_pointer: it sees positions
// coalesced to the latest one per frame it renders.
//
// Coalescing (latest-state, spec §17.3): when the newest unread event of a
// target is a motion and another motion arrives, the two merge (latest
// position, summed pixel deltas); likewise wheel events sum.  Every other
// event is queued in order, so key order, button transitions and text are
// preserved, and wheel and motion totals stay exact.  A full queue refuses
// the new event and counts it.
//
// Gesture history (spec §17.3: coalescing must not lose what gives a
// gesture its meaning): every pointer position change and button
// transition also appends a timestamped sample (position, buttons,
// device) to a ring of the last UI_GESTURE_SAMPLES (64), whatever the
// event queues merged, so a reader that got one coalesced motion can
// still follow the path a drag took and how fast it ended.  A press
// counts clicks: a press of the button pressed last, within UI_CLICK_NS
// (400 ms) of it and UI_CLICK_PX (5 px) of where it was, continues the
// series (2 double click, 3 triple click; GTK's gtk-double-click-time
// and -distance), any other press starts at 1; button events carry the
// count of their press in dx.  ui_gesture summarises the pointer since
// the last press: its displacement and duration, and the release
// velocity as the least-squares slope of x(t) and y(t) over the samples
// of the last UI_FLING_NS (100 ms) after the press (the LSQ strategy
// and horizon of Android's VelocityTracker, which a fling uses).
//
// Routing for a client that owns the focus (the desktop): open a target,
// focus it and read every key, text, motion, button and wheel event from
// it; it routes them on itself.  Text events duplicate what printable key
// presses mean (they carry the layout and the dead keys), key events carry
// every key including the ones that type nothing; control characters
// (Backspace 0x08, Tab 0x09, Return 0x0A, Ctrl + letter) come as text too.
// Clicks are counted here (button events, dx).  Closing the target gives
// the focus back to the console, whose text then reaches the shell again.
//
// Producers run in interrupt context (virtio-input callbacks and the
// repeat timer); all state is guarded by one spin_lock_irqsave lock (the
// repeat timer is queued under it: timer_add never waits).  One reader
// per target.
//
//   ui_init()                           once, from input_init
//   ui_target_open() -> id | -EBUSY
//   ui_target_close(id) -> 0 | -EINVAL (console or not open)
//   ui_focus(id) -> previously focused id | -EINVAL
//   ui_text_input(id, on) -> 0 | -EINVAL
//   ui_wake(id) -> 0 | -EINVAL (console or not open): queues a
//       UI_EV_WAKE event for target id whether or not it is focused (any
//       task or interrupt); a full queue refuses it like any event
//   ui_event_next(id, out, timeout_ns) -> 0 | -ETIMEDOUT | -EINVAL
//       (console or not open): the oldest event into out (32 bytes);
//       timeout_ns < 0 waits forever, 0 only takes a queued event
//   ui_key(dev, code, value) -> lock report: a key transition (value 1
//       press, 0 release); the locks it toggled (UI_MOD_CAPS / UI_MOD_NUM)
//       | the seat's locks after it << UI_LOCK_SHIFT, 0 when none toggled
//   ui_button(dev, code, value), ui_pointer_rel(dev, dx, dy),
//   ui_pointer_abs(dev, nx, ny), ui_wheel(dev, dx, dy)
//                                       producers (io/uidev.mlir)
//   ui_mods() -> the seat's UI_MOD_* bits
//   ui_display(w, h)                    display size (w, h > 0)
//   ui_pointer(out) -> changes: out = {x, y, buttons} (i64)
//   ui_pointer_listen(fn, ctx)          fn(ctx) after position changes
//   ui_gesture_history(out, max) -> n   the newest n <= max samples, oldest
//       first, as @ui_sample (24 bytes each)
//   ui_gesture(out) -> samples since the last press (0: none):
//       out = {dx, dy, duration ns, vx, vy (px/s), clicks} (i64)
// Every operation is O(1) (a 32-byte copy; a key press may queue the
// repeat timer, O(log timers)) besides the reader's wait;
// ui_gesture_history O(max), ui_gesture O(UI_GESTURE_SAMPLES).
module {
  llvm.mlir.global internal @ui_state(dense<0> : tensor<1286xi64>) {alignment = 64 : i64} : !llvm.array<1286 x i64>
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @sched_may_block() -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @input_push_text(!llvm.ptr, i64, i64) -> i1
  llvm.func @ui_keymap(i64, i64) -> i64
  llvm.func @ui_key_nav(i64, i64) -> i64
  llvm.func @ui_key_mod(i64) -> i64
  llvm.func @ui_compose(i64, i64) -> i64
  llvm.func @ui_accent_char(i64) -> i64
  func.func private @utf8_encode(i64, !llvm.ptr) -> i64

  func.func private @st() -> !llvm.ptr {
    %s = llvm.mlir.addressof @ui_state : !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @lock() -> i64 {
    %s = func.call @st() : () -> !llvm.ptr
    %l = layout.addr %s, @ui::@lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %fl : i64
  }

  func.func private @unlock(%fl: i64) {
    %s = func.call @st() : () -> !llvm.ptr
    %l = layout.addr %s, @ui::@lock : !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @target(%id: i64) -> !llvm.ptr {
    %s = func.call @st() : () -> !llvm.ptr
    %t = layout.addr %s, @ui::@targets[%id] : !llvm.ptr
    return %t : !llvm.ptr
  }

  // Flags of target id, 0 when out of range.
  func.func private @flags(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = layout.constant @UI_TARGETS
    %in = arith.cmpi ult, %id, %n : i64
    %r = scf.if %in -> (i64) {
      %t = func.call @target(%id) : (i64) -> !llvm.ptr
      %f = layout.load %t, @ui_target::@flags atomic acquire : !llvm.ptr -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func private @is_open(%id: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %open = layout.constant @UI_T_OPEN
    %f = func.call @flags(%id) : (i64) -> i64
    %o = arith.andi %f, %open : i64
    %r = arith.cmpi ne, %o, %c0 : i64
    return %r : i1
  }

  func.func @ui_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w = arith.constant 640 : i64
    %h = arith.constant 480 : i64
    %cx = arith.constant 320 : i64
    %cy = arith.constant 240 : i64
    %n = layout.constant @UI_TARGETS
    %open = layout.constant @UI_T_OPEN
    %cons = layout.constant @UI_T_CONSOLE
    %s = func.call @st() : () -> !llvm.ptr
    layout.store %w, %s, @ui::@dw : i64, !llvm.ptr
    layout.store %h, %s, @ui::@dh : i64, !llvm.ptr
    layout.store %cx, %s, @ui::@px : i64, !llvm.ptr
    layout.store %cy, %s, @ui::@py : i64, !llvm.ptr
    layout.store %c0, %s, @ui::@focus : i64, !llvm.ptr
    %none = arith.constant -1 : i64
    layout.store %none, %s, @ui::@rep_key : i64, !llvm.ptr
    %rt = layout.addr %s, @ui::@rep_timer : !llvm.ptr
    %rfn = work.fn_addr @repeat_fire
    %nullp = llvm.mlir.zero : !llvm.ptr
    llvm.call @timer_init(%rt, %rfn, %nullp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = func.call @target(%i) : (i64) -> !llvm.ptr
      %wt = layout.addr %t, @ui_target::@wait : !llvm.ptr
      llvm.call @wait_init(%wt) : (!llvm.ptr) -> ()
    }
    %t0 = func.call @target(%c0) : (i64) -> !llvm.ptr
    %f0 = arith.ori %open, %cons : i64
    layout.store %f0, %t0, @ui_target::@flags atomic release : i64, !llvm.ptr
    return
  }

  //===-- targets and focus -------------------------------------------------===//

  func.func @ui_target_open() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %n = layout.constant @UI_TARGETS
    %open = layout.constant @UI_T_OPEN
    %fl = func.call @lock() : () -> i64
    %r = scf.for %i = %c1 to %n step %c1 iter_args(%found = %ebusy) -> (i64) : i64 {
      %free = arith.cmpi slt, %found, %c0 : i64
      %f = func.call @flags(%i) : (i64) -> i64
      %unused = arith.cmpi eq, %f, %c0 : i64
      %take = arith.andi %free, %unused : i1
      %x = arith.select %take, %i, %found : i64
      scf.yield %x : i64
    }
    %ok = arith.cmpi sge, %r, %c0 : i64
    scf.if %ok {
      %t = func.call @target(%r) : (i64) -> !llvm.ptr
      layout.store %c0, %t, @ui_target::@head : i64, !llvm.ptr
      layout.store %c0, %t, @ui_target::@tail : i64, !llvm.ptr
      layout.store %c0, %t, @ui_target::@dropped : i64, !llvm.ptr
      layout.store %open, %t, @ui_target::@flags atomic release : i64, !llvm.ptr
    }
    func.call @unlock(%fl) : (i64) -> ()
    return %r : i64
  }

  func.func @ui_target_close(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %fl = func.call @lock() : () -> i64
    %open = func.call @is_open(%id) : (i64) -> i1
    %notcons = arith.cmpi ne, %id, %c0 : i64
    %ok = arith.andi %open, %notcons : i1
    scf.if %ok {
      %t = func.call @target(%id) : (i64) -> !llvm.ptr
      layout.store %c0, %t, @ui_target::@flags atomic release : i64, !llvm.ptr
      %s = func.call @st() : () -> !llvm.ptr
      %f = layout.load %s, @ui::@focus : !llvm.ptr -> i64
      %had = arith.cmpi eq, %f, %id : i64
      scf.if %had {
        layout.store %c0, %s, @ui::@focus : i64, !llvm.ptr
        layout.store %c0, %s, @ui::@dead : i64, !llvm.ptr
        func.call @stop_repeat() : () -> ()
      }
    }
    func.call @unlock(%fl) : (i64) -> ()
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  func.func @ui_focus(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %fl = func.call @lock() : () -> i64
    %open = func.call @is_open(%id) : (i64) -> i1
    %r = scf.if %open -> (i64) {
      %s = func.call @st() : () -> !llvm.ptr
      %prev = layout.load %s, @ui::@focus : !llvm.ptr -> i64
      layout.store %id, %s, @ui::@focus : i64, !llvm.ptr
      %moved = arith.cmpi ne, %prev, %id : i64
      scf.if %moved {
        layout.store %c0, %s, @ui::@dead : i64, !llvm.ptr
        func.call @stop_repeat() : () -> ()
      }
      scf.yield %prev : i64
    } else {
      scf.yield %einval : i64
    }
    func.call @unlock(%fl) : (i64) -> ()
    return %r : i64
  }

  func.func @ui_text_input(%id: i64, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %notext = layout.constant @UI_T_NOTEXT
    %fl = func.call @lock() : () -> i64
    %open = func.call @is_open(%id) : (i64) -> i1
    scf.if %open {
      %t = func.call @target(%id) : (i64) -> !llvm.ptr
      %f = layout.load %t, @ui_target::@flags : !llvm.ptr -> i64
      %inv = arith.xori %notext, %m1 : i64
      %fon = arith.andi %f, %inv : i64
      %foff = arith.ori %f, %notext : i64
      %enable = arith.cmpi ne, %on, %c0 : i64
      %nf = arith.select %enable, %fon, %foff : i64
      layout.store %nf, %t, @ui_target::@flags atomic release : i64, !llvm.ptr
      %s = func.call @st() : () -> !llvm.ptr
      %focus = layout.load %s, @ui::@focus : !llvm.ptr -> i64
      %isf = arith.cmpi eq, %focus, %id : i64
      %true = arith.constant true
      %off = arith.xori %enable, %true : i1
      %drop = arith.andi %isf, %off : i1
      scf.if %drop {
        layout.store %c0, %s, @ui::@dead : i64, !llvm.ptr
      }
    }
    func.call @unlock(%fl) : (i64) -> ()
    %r = arith.select %open, %c0, %einval : i64
    return %r : i64
  }

  func.func @ui_wake(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %twake = layout.constant @UI_EV_WAKE
    %cons = layout.constant @UI_T_CONSOLE
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fl = func.call @lock() : () -> i64
    %open = func.call @is_open(%id) : (i64) -> i1
    %f = func.call @flags(%id) : (i64) -> i64
    %fc = arith.andi %f, %cons : i64
    %notcons = arith.cmpi eq, %fc, %c0 : i64
    %ok = arith.andi %open, %notcons : i1
    scf.if %ok {
      %s = func.call @st() : () -> !llvm.ptr
      %mods = layout.load %s, @ui::@mods : !llvm.ptr -> i64
      func.call @fill(%ev, %twake, %c0, %mods, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      %t = func.call @target(%id) : (i64) -> !llvm.ptr
      func.call @push(%t, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @unlock(%fl) : (i64) -> ()
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  //===-- queues ------------------------------------------------------------===//

  // Queues ev on target t (lock held), merging a motion, wheel or wake
  // event into the newest unread event of the same type.
  func.func private @push(%t: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %n = layout.constant @UI_TARGET_EVENTS
    %tmot = layout.constant @UI_EV_MOTION
    %twh = layout.constant @UI_EV_WHEEL
    %twk = layout.constant @UI_EV_WAKE
    %esz = layout.size @ui_event
    %mask = arith.subi %n, %c1 : i64
    %head = layout.load %t, @ui_target::@head : !llvm.ptr -> i64
    %tail = layout.load %t, @ui_target::@tail : !llvm.ptr -> i64
    %used = arith.subi %head, %tail : i64
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %type = arith.extui %t8 : i8 to i64
    %some = arith.cmpi ne, %used, %c0 : i64
    %merged = scf.if %some -> (i1) {
      %h1 = arith.subi %head, %c1 : i64
      %li = arith.andi %h1, %mask : i64
      %last = layout.addr %t, @ui_target::@ev[%li] : !llvm.ptr
      %l8 = layout.load %last, @ui_event::@type : !llvm.ptr -> i8
      %ltype = arith.extui %l8 : i8 to i64
      %same = arith.cmpi eq, %ltype, %type : i64
      %ismot = arith.cmpi eq, %type, %tmot : i64
      %iswh = arith.cmpi eq, %type, %twh : i64
      %iswk = arith.cmpi eq, %type, %twk : i64
      %kind0 = arith.ori %ismot, %iswh : i1
      %kind = arith.ori %kind0, %iswk : i1
      %coal = arith.andi %same, %kind : i1
      scf.if %coal {
        %ldx = layout.load %last, @ui_event::@dx : !llvm.ptr -> i32
        %ldy = layout.load %last, @ui_event::@dy : !llvm.ptr -> i32
        %edx = layout.load %ev, @ui_event::@dx : !llvm.ptr -> i32
        %edy = layout.load %ev, @ui_event::@dy : !llvm.ptr -> i32
        %sdx = arith.addi %ldx, %edx : i32
        %sdy = arith.addi %ldy, %edy : i32
        "llvm.intr.memcpy"(%last, %ev, %esz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        layout.store %sdx, %last, @ui_event::@dx : i32, !llvm.ptr
        layout.store %sdy, %last, @ui_event::@dy : i32, !llvm.ptr
      }
      scf.yield %coal : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %merged {
    } else {
      %full = arith.cmpi uge, %used, %n : i64
      scf.if %full {
        %d = layout.load %t, @ui_target::@dropped : !llvm.ptr -> i64
        %d1 = arith.addi %d, %c1 : i64
        layout.store %d1, %t, @ui_target::@dropped : i64, !llvm.ptr
      } else {
        %hi = arith.andi %head, %mask : i64
        %slot = layout.addr %t, @ui_target::@ev[%hi] : !llvm.ptr
        "llvm.intr.memcpy"(%slot, %ev, %esz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %head1 = arith.addi %head, %c1 : i64
        layout.store %head1, %t, @ui_target::@head atomic release : i64, !llvm.ptr
        %w = layout.addr %t, @ui_target::@wait : !llvm.ptr
        work.wake %w, %c0
      }
    }
    return
  }

  // Delivers ev to the focused target (lock held); the console has no
  // event queue.
  func.func private @deliver(%ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cons = layout.constant @UI_T_CONSOLE
    %s = func.call @st() : () -> !llvm.ptr
    %f = layout.load %s, @ui::@focus : !llvm.ptr -> i64
    %fl = func.call @flags(%f) : (i64) -> i64
    %cb = arith.andi %fl, %cons : i64
    %queue = arith.cmpi eq, %cb, %c0 : i64
    scf.if %queue {
      %t = func.call @target(%f) : (i64) -> !llvm.ptr
      func.call @push(%t, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // Fills event ev (lock held); x, y are the pointer position.
  func.func private @fill(%ev: !llvm.ptr, %type: i64, %dev: i64, %mods: i64, %code: i64, %value: i64, %dx: i64, %dy: i64) {
    %z = arith.constant 0 : i8
    %esz = layout.size @ui_event
    "llvm.intr.memset"(%ev, %z, %esz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %s = func.call @st() : () -> !llvm.ptr
    %px = layout.load %s, @ui::@px : !llvm.ptr -> i64
    %py = layout.load %s, @ui::@py : !llvm.ptr -> i64
    %t8 = arith.trunci %type : i64 to i8
    %d8 = arith.trunci %dev : i64 to i8
    %m16 = arith.trunci %mods : i64 to i16
    %c32 = arith.trunci %code : i64 to i32
    %v32 = arith.trunci %value : i64 to i32
    %x32 = arith.trunci %px : i64 to i32
    %y32 = arith.trunci %py : i64 to i32
    %dx32 = arith.trunci %dx : i64 to i32
    %dy32 = arith.trunci %dy : i64 to i32
    layout.store %t8, %ev, @ui_event::@type : i8, !llvm.ptr
    layout.store %d8, %ev, @ui_event::@device : i8, !llvm.ptr
    layout.store %m16, %ev, @ui_event::@mods : i16, !llvm.ptr
    layout.store %c32, %ev, @ui_event::@code : i32, !llvm.ptr
    layout.store %v32, %ev, @ui_event::@value : i32, !llvm.ptr
    layout.store %x32, %ev, @ui_event::@x : i32, !llvm.ptr
    layout.store %y32, %ev, @ui_event::@y : i32, !llvm.ptr
    layout.store %dx32, %ev, @ui_event::@dx : i32, !llvm.ptr
    layout.store %dy32, %ev, @ui_event::@dy : i32, !llvm.ptr
    return
  }

  func.func private @pop(%t: !llvm.ptr, %out: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %n = layout.constant @UI_TARGET_EVENTS
    %esz = layout.size @ui_event
    %mask = arith.subi %n, %c1 : i64
    %fl = func.call @lock() : () -> i64
    %head = layout.load %t, @ui_target::@head : !llvm.ptr -> i64
    %tail = layout.load %t, @ui_target::@tail : !llvm.ptr -> i64
    %some = arith.cmpi ne, %head, %tail : i64
    scf.if %some {
      %ti = arith.andi %tail, %mask : i64
      %slot = layout.addr %t, @ui_target::@ev[%ti] : !llvm.ptr
      "llvm.intr.memcpy"(%out, %slot, %esz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %tail1 = arith.addi %tail, %c1 : i64
      layout.store %tail1, %t, @ui_target::@tail : i64, !llvm.ptr
    }
    func.call @unlock(%fl) : (i64) -> ()
    return %some : i1
  }

  func.func private @timeout_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // Sleeps on w until it is signalled or the deadline (INT64_MAX: none)
  // passes; polls once when no timer can be armed.
  func.func private @sleep_until(%w: !llvm.ptr, %deadline: i64) {
    %forever = arith.constant 9223372036854775807 : i64
    %timed = arith.cmpi ne, %deadline, %forever : i64
    scf.if %timed {
      %tsz = layout.size @timer
      %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %fp = work.fn_addr @timeout_fire
      llvm.call @timer_init(%t, %fp, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %armed = llvm.call @timer_add(%t, %deadline) : (!llvm.ptr, i64) -> i1
      scf.if %armed {
        %v = work.wait %w
        %c = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
      } else {
        native.pause
      }
    } else {
      %v = work.wait %w
    }
    return
  }

  func.func @ui_event_next(%id: i64, %out: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %forever = arith.constant 9223372036854775807 : i64
    %open = layout.constant @UI_T_OPEN
    %cons = layout.constant @UI_T_CONSOLE
    %f = func.call @flags(%id) : (i64) -> i64
    %fo = arith.andi %f, %open : i64
    %fc = arith.andi %f, %cons : i64
    %isopen = arith.cmpi ne, %fo, %c0 : i64
    %notcons = arith.cmpi eq, %fc, %c0 : i64
    %ok = arith.andi %isopen, %notcons : i1
    %r = scf.if %ok -> (i64) {
      %now0 = llvm.call @monotonic_ns() : () -> i64
      %d0 = arith.addi %now0, %timeout : i64
      %neg = arith.cmpi slt, %timeout, %c0 : i64
      %ovf = arith.cmpi slt, %d0, %now0 : i64
      %inf = arith.ori %neg, %ovf : i1
      %deadline = arith.select %inf, %forever, %d0 : i64
      %t = func.call @target(%id) : (i64) -> !llvm.ptr
      %w = layout.addr %t, @ui_target::@wait : !llvm.ptr
      %res = scf.while (%s = %pending) : (i64) -> i64 {
        %go = arith.cmpi eq, %s, %pending : i64
        scf.condition(%go) %s : i64
      } do {
      ^bb0(%s2: i64):
        // Re-armed before the check: a push after it signals w.
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
        %got = func.call @pop(%t, %out) : (!llvm.ptr, !llvm.ptr) -> i1
        %nx = scf.if %got -> (i64) {
          scf.yield %c0 : i64
        } else {
          %now = llvm.call @monotonic_ns() : () -> i64
          %late = arith.cmpi sge, %now, %deadline : i64
          %v = scf.if %late -> (i64) {
            scf.yield %etimedout : i64
          } else {
            %blk = llvm.call @sched_may_block() : () -> i1
            scf.if %blk {
              func.call @sleep_until(%w, %deadline) : (!llvm.ptr, i64) -> ()
            } else {
              native.pause
            }
            scf.yield %pending : i64
          }
          scf.yield %v : i64
        }
        scf.yield %nx : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- keys and text -----------------------------------------------------===//

  // Text cp for the focused target (lock held): a text event, or for the
  // console its UTF-8 in the character queue.
  func.func private @emit(%cp: i64, %dev: i64, %mods: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ttext = layout.constant @UI_EV_TEXT
    %cons = layout.constant @UI_T_CONSOLE
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @fill(%ev, %ttext, %dev, %mods, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %tp = layout.addr %ev, @ui_event::@text[%c0] : !llvm.ptr
    %n = func.call @utf8_encode(%cp, %tp) : (i64, !llvm.ptr) -> i64
    %n32 = arith.trunci %n : i64 to i32
    layout.store %n32, %ev, @ui_event::@code : i32, !llvm.ptr
    %s = func.call @st() : () -> !llvm.ptr
    %f = layout.load %s, @ui::@focus : !llvm.ptr -> i64
    %fl = func.call @flags(%f) : (i64) -> i64
    %cb = arith.andi %fl, %cons : i64
    %isc = arith.cmpi ne, %cb, %c0 : i64
    scf.if %isc {
      %ok = llvm.call @input_push_text(%tp, %n, %c1) : (!llvm.ptr, i64, i64) -> i1
    } else {
      %t = func.call @target(%f) : (i64) -> !llvm.ptr
      func.call @push(%t, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // Keymap result r (> 0) through the dead-key state (lock held).
  func.func private @text_step(%r: i64, %dev: i64, %mods: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c127 = arith.constant 127 : i64
    %base = layout.constant @UI_DEAD_BASE
    %s = func.call @st() : () -> !llvm.ptr
    %dead = layout.load %s, @ui::@dead : !llvm.ptr -> i64
    %pending = arith.cmpi ne, %dead, %c0 : i64
    %isdead = arith.cmpi uge, %r, %base : i64
    scf.if %isdead {
      scf.if %pending {
        %sp = llvm.call @ui_accent_char(%dead) : (i64) -> i64
        func.call @emit(%sp, %dev, %mods) : (i64, i64, i64) -> ()
      }
      %acc = arith.subi %r, %base : i64
      layout.store %acc, %s, @ui::@dead : i64, !llvm.ptr
    } else {
      scf.if %pending {
        layout.store %c0, %s, @ui::@dead : i64, !llvm.ptr
        %lo = arith.cmpi ult, %r, %c32 : i64
        %del = arith.cmpi eq, %r, %c127 : i64
        %ctl = arith.ori %lo, %del : i1
        scf.if %ctl {
          func.call @emit(%r, %dev, %mods) : (i64, i64, i64) -> ()
        } else {
          %c = llvm.call @ui_compose(%dead, %r) : (i64, i64) -> i64
          %composed = arith.cmpi ne, %c, %c0 : i64
          scf.if %composed {
            func.call @emit(%c, %dev, %mods) : (i64, i64, i64) -> ()
          } else {
            %sp = llvm.call @ui_accent_char(%dead) : (i64) -> i64
            func.call @emit(%sp, %dev, %mods) : (i64, i64, i64) -> ()
            func.call @emit(%r, %dev, %mods) : (i64, i64, i64) -> ()
          }
        }
      } else {
        func.call @emit(%r, %dev, %mods) : (i64, i64, i64) -> ()
      }
    }
    return
  }

  // Text of key code for the focused target when its text input is on
  // (lock held).
  func.func private @key_text(%code: i64, %dev: i64, %mods: i64) {
    %c0 = arith.constant 0 : i64
    %notext = layout.constant @UI_T_NOTEXT
    %s = func.call @st() : () -> !llvm.ptr
    %f = layout.load %s, @ui::@focus : !llvm.ptr -> i64
    %tf = func.call @flags(%f) : (i64) -> i64
    %nt = arith.andi %tf, %notext : i64
    %text = arith.cmpi eq, %nt, %c0 : i64
    scf.if %text {
      %r = llvm.call @ui_keymap(%code, %mods) : (i64, i64) -> i64
      %some = arith.cmpi ne, %r, %c0 : i64
      scf.if %some {
        func.call @text_step(%r, %dev, %mods) : (i64, i64, i64) -> ()
      }
    }
    return
  }

  // The seat's modifiers after key code went down (press) or up (lock
  // held): a modifier bit stays set while any of its keys is held (a
  // count per bit), a lock bit toggles on its key's press.  Returns the
  // key's modifier bit and its lock report (ui_key).
  func.func private @track(%code: i64, %press: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %o32 = arith.constant 1 : i32
    %locks = layout.constant @UI_MOD_LOCKS
    %sh = layout.constant @UI_LOCK_SHIFT
    %s = func.call @st() : () -> !llvm.ptr
    %mb = llvm.call @ui_key_mod(%code) : (i64) -> i64
    %mods = layout.load %s, @ui::@mods : !llvm.ptr -> i64
    %lb = arith.andi %mb, %locks : i64
    %islock = arith.cmpi ne, %lb, %c0 : i64
    %ismod0 = arith.cmpi ne, %mb, %c0 : i64
    %true = arith.constant true
    %notlock = arith.xori %islock, %true : i1
    %ismod = arith.andi %ismod0, %notlock : i1
    %toggle = arith.andi %islock, %press : i1
    %flip = arith.xori %mods, %mb : i64
    %mods1 = arith.select %toggle, %flip, %mods : i64
    %mods2 = scf.if %ismod -> (i64) {
      %k = math.cttz %mb : i64
      %hp = layout.addr %s, @ui::@held[%k] : !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> i32
      %up = arith.addi %h, %o32 : i32
      %pos = arith.cmpi ugt, %h, %z32 : i32
      %dn0 = arith.subi %h, %o32 : i32
      %dn = arith.select %pos, %dn0, %z32 : i32
      %n = arith.select %press, %up, %dn : i32
      llvm.store %n, %hp : i32, !llvm.ptr
      %any = arith.cmpi ne, %n, %z32 : i32
      %nmb = arith.xori %mb, %m1 : i64
      %set = arith.ori %mods1, %mb : i64
      %clr = arith.andi %mods1, %nmb : i64
      %m = arith.select %any, %set, %clr : i64
      scf.yield %m : i64
    } else {
      scf.yield %mods1 : i64
    }
    layout.store %mods2, %s, @ui::@mods : i64, !llvm.ptr
    %now = arith.andi %mods2, %locks : i64
    %nows = arith.shli %now, %sh : i64
    %rep0 = arith.ori %mb, %nows : i64
    %rep = arith.select %toggle, %rep0, %c0 : i64
    return %mb, %rep : i64, i64
  }

  // Ends key repeat (lock held).  A queued repeat timer is left to fire
  // once and find nothing to repeat: cancelling it here could wait for its
  // callback, which takes this lock.
  func.func private @stop_repeat() {
    %none = arith.constant -1 : i64
    %s = func.call @st() : () -> !llvm.ptr
    layout.store %none, %s, @ui::@rep_key : i64, !llvm.ptr
    return
  }

  // Makes key code (events carry ecode) the repeating key, its first
  // repeat UI_REPEAT_DELAY_NS from now (lock held).  The timer, unless
  // queued already, is queued for it; a queued timer is due no later
  // (every deadline it was given was at most a delay away) and re-queues
  // itself.  Without memory for the timer heap the key does not repeat.
  func.func private @start_repeat(%code: i64, %ecode: i64, %dev: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %delay = layout.constant @UI_REPEAT_DELAY_NS
    %s = func.call @st() : () -> !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %due = arith.addi %now, %delay : i64
    layout.store %code, %s, @ui::@rep_key : i64, !llvm.ptr
    layout.store %ecode, %s, @ui::@rep_code : i64, !llvm.ptr
    layout.store %dev, %s, @ui::@rep_dev : i64, !llvm.ptr
    layout.store %due, %s, @ui::@rep_due : i64, !llvm.ptr
    %armed = layout.load %s, @ui::@rep_armed : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %armed, %c0 : i64
    scf.if %idle {
      %t = layout.addr %s, @ui::@rep_timer : !llvm.ptr
      %ok = llvm.call @timer_add(%t, %due) : (!llvm.ptr, i64) -> i1
      %a = arith.extui %ok : i1 to i64
      layout.store %a, %s, @ui::@rep_armed : i64, !llvm.ptr
      scf.if %ok {
      } else {
        func.call @stop_repeat() : () -> ()
      }
    }
    return
  }

  // Repeat timer callback (interrupt context): when the repeat is due, a
  // key event with value 2 and the key's text for the focused target, the
  // next one UI_REPEAT_PERIOD_NS later (after a late callback, one period
  // from now: missed repeats are not caught up); re-queued while a key
  // repeats.
  func.func private @repeat_fire(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %tkey = layout.constant @UI_EV_KEY
    %period = layout.constant @UI_REPEAT_PERIOD_NS
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %key = layout.load %s, @ui::@rep_key : !llvm.ptr -> i64
    %active = arith.cmpi sge, %key, %c0 : i64
    scf.if %active {
      %now = llvm.call @monotonic_ns() : () -> i64
      %due = layout.load %s, @ui::@rep_due : !llvm.ptr -> i64
      %ripe = arith.cmpi sge, %now, %due : i64
      scf.if %ripe {
        %code = layout.load %s, @ui::@rep_code : !llvm.ptr -> i64
        %dev = layout.load %s, @ui::@rep_dev : !llvm.ptr -> i64
        %mods = layout.load %s, @ui::@mods : !llvm.ptr -> i64
        func.call @fill(%ev, %tkey, %dev, %mods, %code, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
        func.call @deliver(%ev) : (!llvm.ptr) -> ()
        func.call @key_text(%key, %dev, %mods) : (i64, i64, i64) -> ()
        %next = arith.addi %due, %period : i64
        %behind = arith.cmpi sle, %next, %now : i64
        %fresh = arith.addi %now, %period : i64
        %nd = arith.select %behind, %fresh, %next : i64
        layout.store %nd, %s, @ui::@rep_due : i64, !llvm.ptr
      }
      %at = layout.load %s, @ui::@rep_due : !llvm.ptr -> i64
      %t = layout.addr %s, @ui::@rep_timer : !llvm.ptr
      %ok = llvm.call @timer_add(%t, %at) : (!llvm.ptr, i64) -> i1
      scf.if %ok {
      } else {
        layout.store %c0, %s, @ui::@rep_armed : i64, !llvm.ptr
        func.call @stop_repeat() : () -> ()
      }
    } else {
      layout.store %c0, %s, @ui::@rep_armed : i64, !llvm.ptr
    }
    func.call @unlock(%fl) : (i64) -> ()
    return
  }

  func.func @ui_key(%dev: i64, %code: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %c71 = arith.constant 71 : i64
    %m1 = arith.constant -1 : i64
    %tkey = layout.constant @UI_EV_KEY
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %press = arith.cmpi ne, %value, %c0 : i64
    %mb, %report = func.call @track(%code, %press) : (i64, i1) -> (i64, i64)
    %mods = layout.load %s, @ui::@mods : !llvm.ptr -> i64
    // A keypad key pressed as its navigation key is released as it.
    %k = arith.subi %code, %c71 : i64
    %inkp = arith.cmpi ult, %k, %c13 : i64
    %c63 = arith.constant 63 : i64
    %ks = arith.andi %k, %c63 : i64
    %kb = arith.shli %c1, %ks : i64
    %bit = arith.select %inkp, %kb, %c0 : i64
    %kpn = layout.load %s, @ui::@kpnav : !llvm.ptr -> i64
    %wb = arith.andi %kpn, %bit : i64
    %wasnav = arith.cmpi ne, %wb, %c0 : i64
    %enow = llvm.call @ui_key_nav(%code, %mods) : (i64, i64) -> i64
    %enav = llvm.call @ui_key_nav(%code, %c0) : (i64, i64) -> i64
    %erel = arith.select %wasnav, %enav, %code : i64
    %ecode = arith.select %press, %enow, %erel : i64
    %asnav = arith.cmpi ne, %enow, %code : i64
    %keep = arith.andi %press, %asnav : i1
    %nbit = arith.xori %bit, %m1 : i64
    %set = arith.ori %kpn, %bit : i64
    %clr = arith.andi %kpn, %nbit : i64
    %kpn1 = arith.select %keep, %set, %clr : i64
    layout.store %kpn1, %s, @ui::@kpnav : i64, !llvm.ptr
    %ev1 = arith.select %press, %c1, %c0 : i64
    func.call @fill(%ev, %tkey, %dev, %mods, %ecode, %ev1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    func.call @deliver(%ev) : (!llvm.ptr) -> ()
    scf.if %press {
      func.call @key_text(%code, %dev, %mods) : (i64, i64, i64) -> ()
      %repeats = arith.cmpi eq, %mb, %c0 : i64
      scf.if %repeats {
        func.call @start_repeat(%code, %ecode, %dev) : (i64, i64, i64) -> ()
      }
    } else {
      %rk = layout.load %s, @ui::@rep_key : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %rk, %code : i64
      scf.if %mine {
        func.call @stop_repeat() : () -> ()
      }
    }
    func.call @unlock(%fl) : (i64) -> ()
    return %report : i64
  }

  func.func @ui_mods() -> i64 {
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %m = layout.load %s, @ui::@mods : !llvm.ptr -> i64
    func.call @unlock(%fl) : (i64) -> ()
    return %m : i64
  }

  //===-- pointer -----------------------------------------------------------===//

  // Appends the current pointer state to the gesture history (lock held).
  func.func private @record(%dev: i64) {
    %c1 = arith.constant 1 : i64
    %n = layout.constant @UI_GESTURE_SAMPLES
    %s = func.call @st() : () -> !llvm.ptr
    %h = layout.load %s, @ui::@ghead : !llvm.ptr -> i64
    %mask = arith.subi %n, %c1 : i64
    %i = arith.andi %h, %mask : i64
    %g = layout.addr %s, @ui::@gs[%i] : !llvm.ptr
    %t = llvm.call @monotonic_ns() : () -> i64
    %px = layout.load %s, @ui::@px : !llvm.ptr -> i64
    %py = layout.load %s, @ui::@py : !llvm.ptr -> i64
    %b = layout.load %s, @ui::@buttons : !llvm.ptr -> i64
    %x32 = arith.trunci %px : i64 to i32
    %y32 = arith.trunci %py : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    %d32 = arith.trunci %dev : i64 to i32
    layout.store %t, %g, @ui_sample::@t : i64, !llvm.ptr
    layout.store %x32, %g, @ui_sample::@x : i32, !llvm.ptr
    layout.store %y32, %g, @ui_sample::@y : i32, !llvm.ptr
    layout.store %b32, %g, @ui_sample::@buttons : i32, !llvm.ptr
    layout.store %d32, %g, @ui_sample::@device : i32, !llvm.ptr
    %h1 = arith.addi %h, %c1 : i64
    layout.store %h1, %s, @ui::@ghead : i64, !llvm.ptr
    return
  }

  // Click count of a press of `code` now at the pointer (lock held): one
  // more than the last press's when it was the same button, recent and
  // near, else 1.  Records the press.
  func.func private @click(%code: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %win = layout.constant @UI_CLICK_NS
    %px_max = layout.constant @UI_CLICK_PX
    %s = func.call @st() : () -> !llvm.ptr
    %t = llvm.call @monotonic_ns() : () -> i64
    %px = layout.load %s, @ui::@px : !llvm.ptr -> i64
    %py = layout.load %s, @ui::@py : !llvm.ptr -> i64
    %lt = layout.load %s, @ui::@click_t : !llvm.ptr -> i64
    %lc = layout.load %s, @ui::@click_code : !llvm.ptr -> i64
    %lx = layout.load %s, @ui::@click_x : !llvm.ptr -> i64
    %ly = layout.load %s, @ui::@click_y : !llvm.ptr -> i64
    %ln = layout.load %s, @ui::@clicks : !llvm.ptr -> i64
    %dt = arith.subi %t, %lt : i64
    %dx0 = arith.subi %px, %lx : i64
    %dy0 = arith.subi %py, %ly : i64
    %adx = math.absi %dx0 : i64
    %ady = math.absi %dy0 : i64
    %same = arith.cmpi eq, %code, %lc : i64
    %soon = arith.cmpi ule, %dt, %win : i64
    %nx = arith.cmpi sle, %adx, %px_max : i64
    %ny = arith.cmpi sle, %ady, %px_max : i64
    %k0 = arith.andi %same, %soon : i1
    %k1 = arith.andi %nx, %ny : i1
    %cont = arith.andi %k0, %k1 : i1
    %ln1 = arith.addi %ln, %c1 : i64
    %n = arith.select %cont, %ln1, %c1 : i64
    layout.store %t, %s, @ui::@click_t : i64, !llvm.ptr
    layout.store %code, %s, @ui::@click_code : i64, !llvm.ptr
    layout.store %px, %s, @ui::@click_x : i64, !llvm.ptr
    layout.store %py, %s, @ui::@click_y : i64, !llvm.ptr
    layout.store %n, %s, @ui::@clicks : i64, !llvm.ptr
    return %n : i64
  }

  // Moves the pointer to (x, y) (lock held, inside the display): a motion
  // event when it moved.  Returns whether it moved.
  func.func private @move(%dev: i64, %x: i64, %y: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tmot = layout.constant @UI_EV_MOTION
    %s = func.call @st() : () -> !llvm.ptr
    %px = layout.load %s, @ui::@px : !llvm.ptr -> i64
    %py = layout.load %s, @ui::@py : !llvm.ptr -> i64
    %dx = arith.subi %x, %px : i64
    %dy = arith.subi %y, %py : i64
    %mx = arith.cmpi ne, %dx, %c0 : i64
    %my = arith.cmpi ne, %dy, %c0 : i64
    %moved = arith.ori %mx, %my : i1
    scf.if %moved {
      layout.store %x, %s, @ui::@px : i64, !llvm.ptr
      layout.store %y, %s, @ui::@py : i64, !llvm.ptr
      %g = layout.load %s, @ui::@pgen : !llvm.ptr -> i64
      %g1 = arith.addi %g, %c1 : i64
      layout.store %g1, %s, @ui::@pgen : i64, !llvm.ptr
      func.call @record(%dev) : (i64) -> ()
      %mods = layout.load %s, @ui::@mods : !llvm.ptr -> i64
      %esz = layout.size @ui_event
      %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @fill(%ev, %tmot, %dev, %mods, %c0, %c0, %dx, %dy) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      func.call @deliver(%ev) : (!llvm.ptr) -> ()
    }
    return %moved : i1
  }

  func.func private @clamp(%v: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %a = arith.maxsi %v, %c0 : i64
    %b = arith.minsi %a, %hi : i64
    return %b : i64
  }

  // Moves the pointer by (a, b) (rel) or to the normalized position
  // (a, b) in 0..65535 scaled to the display, clamped to the display, and
  // calls the listener after a change, outside the lock.
  func.func private @move_to(%dev: i64, %rel: i1, %a: i64, %b: i64) {
    %c1 = arith.constant 1 : i64
    %full = arith.constant 65535 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %dw = layout.load %s, @ui::@dw : !llvm.ptr -> i64
    %dh = layout.load %s, @ui::@dh : !llvm.ptr -> i64
    %px = layout.load %s, @ui::@px : !llvm.ptr -> i64
    %py = layout.load %s, @ui::@py : !llvm.ptr -> i64
    %wm = arith.subi %dw, %c1 : i64
    %hm = arith.subi %dh, %c1 : i64
    %rx = arith.addi %px, %a : i64
    %ry = arith.addi %py, %b : i64
    %na = func.call @clamp(%a, %full) : (i64, i64) -> i64
    %nb = func.call @clamp(%b, %full) : (i64, i64) -> i64
    %sa = arith.muli %na, %wm : i64
    %sb = arith.muli %nb, %hm : i64
    %ax = arith.divui %sa, %full : i64
    %ay = arith.divui %sb, %full : i64
    %x = arith.select %rel, %rx, %ax : i64
    %y = arith.select %rel, %ry, %ay : i64
    %cx = func.call @clamp(%x, %wm) : (i64, i64) -> i64
    %cy = func.call @clamp(%y, %hm) : (i64, i64) -> i64
    %moved = func.call @move(%dev, %cx, %cy) : (i64, i64, i64) -> i1
    %fn = layout.load %s, @ui::@listen_fn : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %s, @ui::@listen_ctx : !llvm.ptr -> !llvm.ptr
    func.call @unlock(%fl) : (i64) -> ()
    %has = llvm.icmp "ne" %fn, %null : !llvm.ptr
    %call = arith.andi %moved, %has : i1
    scf.if %call {
      llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
    }
    return
  }

  func.func @ui_pointer_rel(%dev: i64, %dx: i64, %dy: i64) {
    %true = arith.constant true
    func.call @move_to(%dev, %true, %dx, %dy) : (i64, i1, i64, i64) -> ()
    return
  }

  func.func @ui_pointer_abs(%dev: i64, %nx: i64, %ny: i64) {
    %false = arith.constant false
    func.call @move_to(%dev, %false, %nx, %ny) : (i64, i1, i64, i64) -> ()
    return
  }

  func.func @ui_button(%dev: i64, %code: i64, %value: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %tbtn = layout.constant @UI_EV_BUTTON
    %bmouse = layout.constant @BTN_MOUSE
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %k = arith.subi %code, %bmouse : i64
    %mine = arith.cmpi ult, %k, %c8 : i64
    scf.if %mine {
      %bit = arith.shli %c1, %k : i64
      %b = layout.load %s, @ui::@buttons : !llvm.ptr -> i64
      %set = arith.ori %b, %bit : i64
      %nbit = arith.xori %bit, %m1 : i64
      %clr = arith.andi %b, %nbit : i64
      %down = arith.cmpi ne, %value, %c0 : i64
      %nb = arith.select %down, %set, %clr : i64
      layout.store %nb, %s, @ui::@buttons : i64, !llvm.ptr
    }
    // The press sample is the next one recorded.
    %pressed = arith.cmpi ne, %value, %c0 : i64
    %clicks = scf.if %pressed -> (i64) {
      %h = layout.load %s, @ui::@ghead : !llvm.ptr -> i64
      layout.store %h, %s, @ui::@press : i64, !llvm.ptr
      %n = func.call @click(%code) : (i64) -> i64
      scf.yield %n : i64
    } else {
      %lc = layout.load %s, @ui::@click_code : !llvm.ptr -> i64
      %ln = layout.load %s, @ui::@clicks : !llvm.ptr -> i64
      %same = arith.cmpi eq, %lc, %code : i64
      %n = arith.select %same, %ln, %c1 : i64
      scf.yield %n : i64
    }
    func.call @record(%dev) : (i64) -> ()
    %mods = layout.load %s, @ui::@mods : !llvm.ptr -> i64
    func.call @fill(%ev, %tbtn, %dev, %mods, %code, %value, %clicks, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    func.call @deliver(%ev) : (!llvm.ptr) -> ()
    func.call @unlock(%fl) : (i64) -> ()
    return
  }

  func.func @ui_wheel(%dev: i64, %dx: i64, %dy: i64) {
    %c0 = arith.constant 0 : i64
    %twh = layout.constant @UI_EV_WHEEL
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %mods = layout.load %s, @ui::@mods : !llvm.ptr -> i64
    func.call @fill(%ev, %twh, %dev, %mods, %c0, %c0, %dx, %dy) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    func.call @deliver(%ev) : (!llvm.ptr) -> ()
    func.call @unlock(%fl) : (i64) -> ()
    return
  }

  func.func @ui_display(%w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true_rel = arith.constant true
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %ok = arith.andi %wp, %hp : i1
    scf.if %ok {
      %fl = func.call @lock() : () -> i64
      %s = func.call @st() : () -> !llvm.ptr
      layout.store %w, %s, @ui::@dw : i64, !llvm.ptr
      layout.store %h, %s, @ui::@dh : i64, !llvm.ptr
      func.call @unlock(%fl) : (i64) -> ()
      // Back inside the new bounds (a relative move by 0 clamps).
      func.call @move_to(%c0, %true_rel, %c0, %c0) : (i64, i1, i64, i64) -> ()
    }
    return
  }

  func.func @ui_pointer(%out: !llvm.ptr) -> i64 {
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %px = layout.load %s, @ui::@px : !llvm.ptr -> i64
    %py = layout.load %s, @ui::@py : !llvm.ptr -> i64
    %b = layout.load %s, @ui::@buttons : !llvm.ptr -> i64
    %g = layout.load %s, @ui::@pgen : !llvm.ptr -> i64
    func.call @unlock(%fl) : (i64) -> ()
    llvm.store %px, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %py, %o1 : i64, !llvm.ptr
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %b, %o2 : i64, !llvm.ptr
    return %g : i64
  }

  func.func @ui_pointer_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) {
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    layout.store %fn, %s, @ui::@listen_fn : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %s, @ui::@listen_ctx : !llvm.ptr, !llvm.ptr
    func.call @unlock(%fl) : (i64) -> ()
    return
  }
  //===-- gesture history ---------------------------------------------------===//

  func.func @ui_gesture_history(%out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @UI_GESTURE_SAMPLES
    %ssz = layout.size @ui_sample
    %mask = arith.subi %n, %c1 : i64
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %h = layout.load %s, @ui::@ghead : !llvm.ptr -> i64
    %have = arith.minui %h, %n : i64
    %k = arith.minui %have, %max : i64
    %first = arith.subi %h, %k : i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %j = arith.addi %first, %i : i64
      %ji = arith.andi %j, %mask : i64
      %g = layout.addr %s, @ui::@gs[%ji] : !llvm.ptr
      %o = arith.muli %i, %ssz : i64
      %d = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%d, %g, %ssz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @unlock(%fl) : (i64) -> ()
    return %k : i64
  }

  func.func @ui_gesture(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @UI_GESTURE_SAMPLES
    %horizon = layout.constant @UI_FLING_NS
    %mask = arith.subi %n, %c1 : i64
    %zf = arith.constant 0.0 : f64
    %oneg = arith.constant 1.0e9 : f64
    %zb = arith.constant 0 : i8
    %osz = arith.constant 48 : i64
    "llvm.intr.memset"(%out, %zb, %osz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %fl = func.call @lock() : () -> i64
    %s = func.call @st() : () -> !llvm.ptr
    %h = layout.load %s, @ui::@ghead : !llvm.ptr -> i64
    %p0 = layout.load %s, @ui::@press : !llvm.ptr -> i64
    %clicks = layout.load %s, @ui::@clicks : !llvm.ptr -> i64
    // The press sample, or the oldest one kept when it was overwritten.
    %oldest0 = arith.subi %h, %n : i64
    %wrapped = arith.cmpi ugt, %h, %n : i64
    %oldest = arith.select %wrapped, %oldest0, %c0 : i64
    %p = arith.maxui %p0, %oldest : i64
    %cnt = arith.subi %h, %p : i64
    %any = arith.cmpi ugt, %h, %p : i64
    %clk = arith.cmpi ne, %clicks, %c0 : i64
    %ok = arith.andi %any, %clk : i1
    scf.if %ok {
      %pi = arith.andi %p, %mask : i64
      %h1 = arith.subi %h, %c1 : i64
      %li = arith.andi %h1, %mask : i64
      %gp = layout.addr %s, @ui::@gs[%pi] : !llvm.ptr
      %gl = layout.addr %s, @ui::@gs[%li] : !llvm.ptr
      %tp = layout.load %gp, @ui_sample::@t : !llvm.ptr -> i64
      %tl = layout.load %gl, @ui_sample::@t : !llvm.ptr -> i64
      %xp = layout.load %gp, @ui_sample::@x : !llvm.ptr -> i32
      %yp = layout.load %gp, @ui_sample::@y : !llvm.ptr -> i32
      %xl = layout.load %gl, @ui_sample::@x : !llvm.ptr -> i32
      %yl = layout.load %gl, @ui_sample::@y : !llvm.ptr -> i32
      %dx32 = arith.subi %xl, %xp : i32
      %dy32 = arith.subi %yl, %yp : i32
      %dx = arith.extsi %dx32 : i32 to i64
      %dy = arith.extsi %dy32 : i32 to i64
      %dur = arith.subi %tl, %tp : i64
      // Least squares over the samples within the horizon, newest back to
      // the press: t in seconds relative to the newest sample.
      %since = arith.subi %tl, %horizon : i64
      %sums:7 = scf.for %k = %c0 to %cnt step %c1
          iter_args(%m = %zf, %st = %zf, %sx = %zf, %sy = %zf, %stt = %zf, %stx = %zf, %sty = %zf)
          -> (f64, f64, f64, f64, f64, f64, f64) : i64 {
        %j = arith.subi %h1, %k : i64
        %ji = arith.andi %j, %mask : i64
        %g = layout.addr %s, @ui::@gs[%ji] : !llvm.ptr
        %t = layout.load %g, @ui_sample::@t : !llvm.ptr -> i64
        %in = arith.cmpi sge, %t, %since : i64
        %r:7 = scf.if %in -> (f64, f64, f64, f64, f64, f64, f64) {
          %rel = arith.subi %t, %tl : i64
          %rf = arith.sitofp %rel : i64 to f64
          %tf = arith.divf %rf, %oneg : f64
          %x32 = layout.load %g, @ui_sample::@x : !llvm.ptr -> i32
          %y32 = layout.load %g, @ui_sample::@y : !llvm.ptr -> i32
          %xf = arith.sitofp %x32 : i32 to f64
          %yf = arith.sitofp %y32 : i32 to f64
          %one = arith.constant 1.0 : f64
          %m1 = arith.addf %m, %one : f64
          %st1 = arith.addf %st, %tf : f64
          %sx1 = arith.addf %sx, %xf : f64
          %sy1 = arith.addf %sy, %yf : f64
          %tt = arith.mulf %tf, %tf : f64
          %stt1 = arith.addf %stt, %tt : f64
          %tx = arith.mulf %tf, %xf : f64
          %stx1 = arith.addf %stx, %tx : f64
          %ty = arith.mulf %tf, %yf : f64
          %sty1 = arith.addf %sty, %ty : f64
          scf.yield %m1, %st1, %sx1, %sy1, %stt1, %stx1, %sty1 : f64, f64, f64, f64, f64, f64, f64
        } else {
          scf.yield %m, %st, %sx, %sy, %stt, %stx, %sty : f64, f64, f64, f64, f64, f64, f64
        }
        scf.yield %r#0, %r#1, %r#2, %r#3, %r#4, %r#5, %r#6 : f64, f64, f64, f64, f64, f64, f64
      }
      %mst = arith.mulf %sums#0, %sums#4 : f64
      %stst = arith.mulf %sums#1, %sums#1 : f64
      %den = arith.subf %mst, %stst : f64
      %mtx = arith.mulf %sums#0, %sums#5 : f64
      %tsx = arith.mulf %sums#1, %sums#2 : f64
      %nx = arith.subf %mtx, %tsx : f64
      %mty = arith.mulf %sums#0, %sums#6 : f64
      %tsy = arith.mulf %sums#1, %sums#3 : f64
      %ny = arith.subf %mty, %tsy : f64
      %pos = arith.cmpf ogt, %den, %zf : f64
      %vxf = arith.divf %nx, %den : f64
      %vyf = arith.divf %ny, %den : f64
      %vx0 = arith.fptosi %vxf : f64 to i64
      %vy0 = arith.fptosi %vyf : f64 to i64
      %vx = arith.select %pos, %vx0, %c0 : i64
      %vy = arith.select %pos, %vy0, %c0 : i64
      llvm.store %dx, %out : i64, !llvm.ptr
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %dy, %o1 : i64, !llvm.ptr
      %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %dur, %o2 : i64, !llvm.ptr
      %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %vx, %o3 : i64, !llvm.ptr
      %o4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %vy, %o4 : i64, !llvm.ptr
      %o5 = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %clicks, %o5 : i64, !llvm.ptr
    }
    func.call @unlock(%fl) : (i64) -> ()
    %r = arith.select %ok, %cnt, %c0 : i64
    return %r : i64
  }
}
