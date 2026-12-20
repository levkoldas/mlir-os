// virtio-input driver (guest/virtio/vinputio.mlir) with its evdev state
// (io/uidev.mlir) and the UI event model (io/ui.mlir).  The device tests
// use the verify `vinput` case: keyboard serial RING0VINPUT, tablet
// RING0TABLET, mouse RING0MOUSE and a virtio-gpu; each test prints
// "VINPUT STEP <name>" and tools/qmp_input.py answers with that step's
// frames through QMP input-send-event, one SYN_REPORT frame per command.
// A test waits until the devices have applied that many more frames
// (input_dev_stats, summed over the devices: QEMU may route buttons and
// the wheel to the tablet or the mouse) before it reads, so motion that
// arrived meanwhile is coalesced.  The `devices` case attaches an
// untagged keyboard and tablet (configuration and status queue checks
// only).
//
//   test_vinputio_devices  every device: name, kind, ranges, LEDs
//   test_vinputio_keys     'a', shift+'a' reach the character queue
//   test_vinputio_tablet   two absolute frames: one coalesced motion to
//                          the scaled position, ABS_X / ABS_Y state
//   test_vinputio_mouse    5 motion frames, left down, 3 motion frames,
//                          left up, 2 wheel frames, motion, wheel: 7
//                          events (motion 15 10, left down, motion 12 0,
//                          left up, wheel 2, motion -1, wheel 1); REL_X,
//                          REL_Y, wheel totals; `input` lists the mouse
//   test_vinputio_compose  AltGr dead keys typed on the keyboard: é, ü, `
//                          as UTF-8 in the character queue
//   test_vinputio_focus    'q' with a test target focused reaches only it
//                          (key, text, key), 'z' after the focus went back
//                          only the console
//   test_vinputio_state    right shift and F1 held: key bitmap, the seat's
//                          modifiers and `input state`; released again
//   test_vinputio_repeat   'a' held 0.9 s with a test target focused: the
//                          keyboard applies two frames (QEMU sends no
//                          autorepeat), the target gets down, text, at
//                          least three seat repeats with their text, up
//   test_vinputio_cursor   ten mouse frames of (7, 5): the pointer moves
//                          by (70, 50) and the compositor shows the cursor
//                          there (the helper checks a screendump)
//
// Case `vinput-vhost`: a virtio-mouse tagged RING0RELPTR, fed relative
// motion, buttons and wheel steps by tools/qmp_rel.py once
// test_vinputio_relptr prints "VINPUT REL READY", and a vhost-user input
// device tagged RING0VHOSTI (tools/vhost/input_backend.py) whose
// configuration comes from the back-end and which sends a scripted run of
// packets (absolute, relative, buttons, a SYN_DROPPED packet) after an
// LED_SCROLLL report.  Both tests check the exact pointer snapshot
// (input_pointer) and the shell's `input pointer` / `input` lines.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_ui_check(i64, !llvm.ptr, i64) -> i64
  func.func private @t_ui_chars(!llvm.ptr, i64, i64) -> i64
  func.func private @t_ui_drain()
  llvm.func @input_devices() -> i64
  llvm.func @input_dev_kind(i64) -> i64
  llvm.func @input_dev_name(i64, !llvm.ptr, i64) -> i64
  llvm.func @input_dev_serial(i64, !llvm.ptr, i64) -> i64
  llvm.func @input_abs_range(i64, i64, !llvm.ptr) -> i64
  llvm.func @input_set_led(i64, i64, i64) -> i64
  llvm.func @input_key_down(i64, i64) -> i64
  llvm.func @input_axis(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @input_dev_stats(i64, !llvm.ptr) -> i64
  llvm.func @ui_target_open() -> i64
  llvm.func @ui_target_close(i64) -> i64
  llvm.func @ui_focus(i64) -> i64
  llvm.func @ui_mods() -> i64
  llvm.func @ui_event_next(i64, !llvm.ptr, i64) -> i64
  llvm.func @ui_pointer(!llvm.ptr) -> i64
  llvm.func @ui_pointer_abs(i64, i64, i64)
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_stats(!llvm.ptr) -> i64
  llvm.func @compositor_cursor(!llvm.ptr) -> i64
  llvm.func @input_pointer(i64, !llvm.ptr) -> i64
  llvm.func @input_dev_ids(i64, !llvm.ptr) -> i64
  llvm.func @input_dev_props(i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @tag_rel("RING0RELPTR") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag_vh("RING0VHOSTI") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @name_vh("RING0 vhost-user input") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_rel_ready("VINPUT REL READY\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_pointer("input pointer\00") {addr_space = 0 : i32}
  // "D" (byte 6) is replaced by the device index.
  llvm.mlir.global internal constant @o_relptr("input D: x 0 y 0 rel -8 7 wheel 1 hwheel 0 buttons 0x4 packets 10\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o_vhost("input D: x 100 y -50 rel -30 20 wheel -2 hwheel 3 buttons 0x8 packets 4\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o_vhlist("input D: RING0 vhost-user input, serial RING0VHOSTI, leds pointer x 0..1919 y -100..1079 mouse, ids 0006:5230:0001:0102, props 0x2\0A\00") {addr_space = 0 : i32}
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @serial_flush()
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @tag_kbd("RING0VINPUT") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag_tab("RING0TABLET") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag_mouse("RING0MOUSE") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @skip_nodev("vinputio: no device\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_step("VINPUT STEP \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_cursor("VINPUT CURSOR \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_sp(" \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_nl("\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_keys("keys\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_tablet("tablet\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_mouse("mouse\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_compose("compose\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_focus1("focus1\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_focus2("focus2\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_hold("hold\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_release("release\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_cursor("cursor\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_input("input\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_state("input state\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o_mouse(", serial RING0MOUSE, mouse, ids \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o_held(", keys 54 59\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o_seat("seat: mods 0x2\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_repeat("repeat\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @mouse_want(dense<[3, 0, 0, 15, 10, 0, 4, 272, 1, 1, 0, 0, 3, 0, 0, 12, 0, 0, 4, 272, 0, 1, 0, 0, 5, 0, 0, 0, 2, 0, 3, 0, 0, -1, 0, 0, 5, 0, 0, 0, 1, 0]> : tensor<42xi32>) {addr_space = 0 : i32} : !llvm.array<42 x i32>
  llvm.mlir.global internal constant @focus_want(dense<[1, 16, 1, 0, 0, 0, 2, 1, 113, 0, 0, 0, 1, 16, 0, 0, 0, 0]> : tensor<18xi32>) {addr_space = 0 : i32} : !llvm.array<18 x i32>
  llvm.mlir.global internal constant @compose_want(dense<[-61, -87, -61, -68, 96]> : tensor<5xi8>) {addr_space = 0 : i32} : !llvm.array<5 x i8>
  llvm.mlir.global internal constant @keys_want(dense<[97, 65]> : tensor<2xi8>) {addr_space = 0 : i32} : !llvm.array<2 x i8>
  llvm.mlir.global internal constant @z_want(dense<[122]> : tensor<1xi8>) {addr_space = 0 : i32} : !llvm.array<1 x i8>
  //===-- helpers ---------------------------------------------------------===//

  // Index of the device whose serial is the n-byte tag, or -1.
  func.func private @find_tagged(%tag: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %neg = arith.constant -1 : i64
    %cnt = llvm.call @input_devices() : () -> i64
    %sb = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %cnt step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %len = llvm.call @input_dev_serial(%i, %sb, %c64) : (i64, !llvm.ptr, i64) -> i64
      %ln = arith.cmpi eq, %len, %n : i64
      %hit = scf.if %ln -> (i1) {
        %d = llvm.call @memcmp(%sb, %tag, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z = arith.constant 0 : i32
        %e = arith.cmpi eq, %d, %z : i32
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %x = arith.select %hit, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Frames applied by every device together.
  func.func private @frames() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %st = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @input_devices() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = llvm.call @input_dev_stats(%i, %st) : (i64, !llvm.ptr) -> i64
      %f = llvm.load %st : !llvm.ptr -> i64
      %a = arith.addi %acc, %f : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  // Prints "VINPUT STEP <name>" for the helper and waits (20 s at most)
  // until the devices applied k more frames.  True when they did.
  func.func private @step(%name: !llvm.ptr, %k: i64) -> i1 {
    %ms10 = arith.constant 10000000 : i64
    %span = arith.constant 20000000000 : i64
    %f0 = func.call @frames() : () -> i64
    %want = arith.addi %f0, %k : i64
    %m = llvm.mlir.addressof @m_step : !llvm.ptr
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    llvm.call @serial_flush() : () -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %span : i64
    %ok = scf.while : () -> i1 {
      %f = func.call @frames() : () -> i64
      %done = arith.cmpi sge, %f, %want : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %dl : i64
      %stop = arith.ori %done, %late : i1
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %done : i1
    } do {
    ^bb0(%d: i1):
      %s = llvm.call @sleep_ns(%ms10) : (i64) -> i1
      scf.yield
    }
    return %ok : i1
  }

  // Runs shell line `line`; true when its output contains `want`.
  func.func private @sh_has(%line: !llvm.ptr, %want: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 4096 : i64
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %res:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %wl = llvm.call @strlen(%want) : (!llvm.ptr) -> i64
    %last = arith.subi %res#1, %wl : i64
    %end = arith.addi %last, %c1 : i64
    %fls = arith.constant false
    %found = scf.for %i = %c0 to %end step %c1 iter_args(%f = %fls) -> (i1) : i64 {
      %at = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @memcmp(%at, %want, %wl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %e = arith.cmpi eq, %d, %z : i32
      %x = arith.ori %f, %e : i1
      scf.yield %x : i1
    }
    %ok0 = arith.cmpi eq, %res#0, %c0 : i64
    %r = arith.andi %ok0, %found : i1
    return %r : i1
  }

  // The display size: the compositor's surfaces, else the UI's default
  // 640x480.
  func.func private @display() -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w0 = arith.constant 640 : i64
    %h0 = arith.constant 480 : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %w1 = llvm.load %wp : !llvm.ptr -> i64
    %h1 = llvm.load %hp : !llvm.ptr -> i64
    %w = arith.select %ok, %w1, %w0 : i64
    %h = arith.select %ok, %h1, %h0 : i64
    return %w, %h : i64, i64
  }

  // (x, y) of the pointer.
  func.func private @pointer() -> (i64, i64) {
    %c3 = arith.constant 3 : i64
    %p = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = llvm.call @ui_pointer(%p) : (!llvm.ptr) -> i64
    %x = llvm.load %p : !llvm.ptr -> i64
    %yp = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %y = llvm.load %yp : !llvm.ptr -> i64
    return %x, %y : i64, i64
  }

  // Display coordinate of device value v on an axis of range lo..hi
  // (uidev's normalization, then ui's scaling to size pixels).
  func.func private @scale(%v: i64, %lo: i64, %hi: i64, %size: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %full = arith.constant 65535 : i64
    %o = arith.subi %v, %lo : i64
    %span = arith.subi %hi, %lo : i64
    %m = arith.muli %o, %full : i64
    %n = arith.divui %m, %span : i64
    %s1 = arith.subi %size, %c1 : i64
    %p = arith.muli %n, %s1 : i64
    %r = arith.divui %p, %full : i64
    return %r : i64
  }

  //===-- tests -----------------------------------------------------------===//
  // Every bound device has a name and a kind; pointers report ABS_X and
  // ABS_Y ranges; devices with LEDs accept an LED report on the statusq,
  // the others refuse it.
  func.func @test_vinputio_devices() -> i64 attributes {test.cases = "desktop,devices,iommu,iommu-fs,uart-input,vinput,vinput-vhost,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %n = llvm.call @input_devices() : () -> i64
    %nb = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %rg = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %len = llvm.call @input_dev_name(%i, %nb, %c64) : (i64, !llvm.ptr, i64) -> i64
      %named = arith.cmpi sgt, %len, %c0 : i64
      %kind = llvm.call @input_dev_kind(%i) : (i64) -> i64
      %kinded = arith.cmpi sgt, %kind, %c0 : i64
      %ab = arith.andi %kind, %c2 : i64
      %isabs = arith.cmpi ne, %ab, %c0 : i64
      %absok = scf.if %isabs -> (i1) {
        %rx = llvm.call @input_abs_range(%i, %c0, %rg) : (i64, i64, !llvm.ptr) -> i64
        %mnx = llvm.load %rg : !llvm.ptr -> i64
        %mxp = llvm.getelementptr %rg[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %mxx = llvm.load %mxp : !llvm.ptr -> i64
        %ry = llvm.call @input_abs_range(%i, %c1, %rg) : (i64, i64, !llvm.ptr) -> i64
        %mny = llvm.load %rg : !llvm.ptr -> i64
        %mxy = llvm.load %mxp : !llvm.ptr -> i64
        %k1 = arith.cmpi eq, %rx, %c0 : i64
        %k2 = arith.cmpi eq, %ry, %c0 : i64
        %k3 = arith.cmpi slt, %mnx, %mxx : i64
        %k4 = arith.cmpi slt, %mny, %mxy : i64
        %k12 = arith.andi %k1, %k2 : i1
        %k34 = arith.andi %k3, %k4 : i1
        %k = arith.andi %k12, %k34 : i1
        scf.yield %k : i1
      } else {
        %rx = llvm.call @input_abs_range(%i, %c0, %rg) : (i64, i64, !llvm.ptr) -> i64
        %k = arith.cmpi eq, %rx, %einval : i64
        scf.yield %k : i1
      }
      %lb = arith.andi %kind, %c4 : i64
      %hasled = arith.cmpi ne, %lb, %c0 : i64
      // LED_CAPSL (1) off.
      %l = llvm.call @input_set_led(%i, %c1, %c0) : (i64, i64, i64) -> i64
      %lok0 = arith.cmpi eq, %l, %c0 : i64
      %lno = arith.cmpi eq, %l, %einval : i64
      %ledok = arith.select %hasled, %lok0, %lno : i1
      %a1 = arith.andi %named, %kinded : i1
      %a2 = arith.andi %a1, %absok : i1
      %a3 = arith.andi %a2, %ledok : i1
      %one = arith.constant 1 : i64
      %x = arith.select %a3, %acc, %one : i64
      scf.yield %x : i64
    }
    %nodev = arith.cmpi sle, %n, %c0 : i64
    %r = scf.if %nodev -> (i64) {
      %why = llvm.mlir.addressof @skip_nodev : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      scf.yield %bad : i64
    }
    return %r : i64
  }

  // 'a' and shift+'a' typed on the tagged keyboard arrive in the character
  // queue from source 1 (the console has the focus); the keyboard accepts
  // a caps lock LED report.
  func.func @test_vinputio_keys() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %acc0 = arith.constant 0 : i64
    %tag = llvm.mlir.addressof @tag_kbd : !llvm.ptr
    %k = func.call @find_tagged(%tag, %c11) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %k, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %found, %c1) : (i64, i1, i64) -> i64
    %led = llvm.call @input_set_led(%k, %c1, %c0) : (i64, i64, i64) -> i64
    %ledok = arith.cmpi eq, %led, %c0 : i64
    %acc2 = func.call @t_expect(%acc1, %ledok, %c2) : (i64, i1, i64) -> i64
    %pf = llvm.call @ui_focus(%c0) : (i64) -> i64
    func.call @t_ui_drain() : () -> ()
    %s = llvm.mlir.addressof @s_keys : !llvm.ptr
    %got = func.call @step(%s, %c6) : (!llvm.ptr, i64) -> i1
    %c3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %got, %c3) : (i64, i1, i64) -> i64
    %w = llvm.mlir.addressof @keys_want : !llvm.ptr
    %r = func.call @t_ui_chars(%w, %c2, %c1) : (!llvm.ptr, i64, i64) -> i64
    %rok = arith.cmpi eq, %r, %c0 : i64
    %c10 = arith.constant 10 : i64
    %rc = arith.addi %c10, %r : i64
    %acc4 = func.call @t_expect(%acc3, %rok, %rc) : (i64, i1, i64) -> i64
    return %acc4 : i64
  }

  // Two absolute frames, (100, 200) then (3000, 500), while a test target
  // has the focus: one coalesced motion event to the second position
  // scaled to the display, by the distance from where the pointer was;
  // the tablet's ABS_X / ABS_Y state holds 3000 / 500.
  func.func @test_vinputio_tablet() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %acc0 = arith.constant 0 : i64
    %tag = llvm.mlir.addressof @tag_tab : !llvm.ptr
    %tb = func.call @find_tagged(%tag, %c11) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %tb, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %found, %c1) : (i64, i1, i64) -> i64
    %rg = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rgy = llvm.getelementptr %rg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %e0 = llvm.call @input_abs_range(%tb, %c0, %rg) : (i64, i64, !llvm.ptr) -> i64
    %e1 = llvm.call @input_abs_range(%tb, %c1, %rgy) : (i64, i64, !llvm.ptr) -> i64
    %eo = arith.ori %e0, %e1 : i64
    %rok = arith.cmpi eq, %eo, %c0 : i64
    %acc2 = func.call @t_expect(%acc1, %rok, %c2) : (i64, i1, i64) -> i64
    %xlo = llvm.load %rg : !llvm.ptr -> i64
    %xhp = llvm.getelementptr %rg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %xhi = llvm.load %xhp : !llvm.ptr -> i64
    %ylo = llvm.load %rgy : !llvm.ptr -> i64
    %yhp = llvm.getelementptr %rg[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %yhi = llvm.load %yhp : !llvm.ptr -> i64
    %w, %h = func.call @display() : () -> (i64, i64)
    %v3000 = arith.constant 3000 : i64
    %v500 = arith.constant 500 : i64
    %ex = func.call @scale(%v3000, %xlo, %xhi, %w) : (i64, i64, i64, i64) -> i64
    %ey = func.call @scale(%v500, %ylo, %yhi, %h) : (i64, i64, i64, i64) -> i64
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %x0, %y0 = func.call @pointer() : () -> (i64, i64)
    %s = llvm.mlir.addressof @s_tablet : !llvm.ptr
    %got = func.call @step(%s, %c2) : (!llvm.ptr, i64) -> i1
    %acc3 = func.call @t_expect(%acc2, %got, %c3) : (i64, i1, i64) -> i64
    %want = llvm.alloca %c6 x i32 : (i64) -> !llvm.ptr
    %dx = arith.subi %ex, %x0 : i64
    %dy = arith.subi %ey, %y0 : i64
    %z32 = arith.constant 0 : i32
    %mot = arith.constant 3 : i32
    %dx32 = arith.trunci %dx : i64 to i32
    %dy32 = arith.trunci %dy : i64 to i32
    %w1 = llvm.getelementptr %want[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %w2 = llvm.getelementptr %want[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %w3 = llvm.getelementptr %want[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %w4 = llvm.getelementptr %want[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %w5 = llvm.getelementptr %want[5] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %mot, %want : i32, !llvm.ptr
    llvm.store %z32, %w1 : i32, !llvm.ptr
    llvm.store %z32, %w2 : i32, !llvm.ptr
    llvm.store %dx32, %w3 : i32, !llvm.ptr
    llvm.store %dy32, %w4 : i32, !llvm.ptr
    llvm.store %z32, %w5 : i32, !llvm.ptr
    %r = func.call @t_ui_check(%t, %want, %c1) : (i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %c10 = arith.constant 10 : i64
    %rc = arith.addi %c10, %r : i64
    %acc4 = func.call @t_expect(%acc3, %ok, %rc) : (i64, i1, i64) -> i64
    %x1, %y1 = func.call @pointer() : () -> (i64, i64)
    %px = arith.cmpi eq, %x1, %ex : i64
    %py = arith.cmpi eq, %y1, %ey : i64
    %pok = arith.andi %px, %py : i1
    %c20 = arith.constant 20 : i64
    %acc5 = func.call @t_expect(%acc4, %pok, %c20) : (i64, i1, i64) -> i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %evabs = arith.constant 3 : i64
    %a0 = llvm.call @input_axis(%tb, %evabs, %c0, %v) : (i64, i64, i64, !llvm.ptr) -> i64
    %ax = llvm.load %v : !llvm.ptr -> i64
    %a1 = llvm.call @input_axis(%tb, %evabs, %c1, %v) : (i64, i64, i64, !llvm.ptr) -> i64
    %ay = llvm.load %v : !llvm.ptr -> i64
    %k0 = arith.cmpi eq, %ax, %v3000 : i64
    %k1 = arith.cmpi eq, %ay, %v500 : i64
    %a01 = arith.ori %a0, %a1 : i64
    %k2 = arith.cmpi eq, %a01, %c0 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %kok = arith.andi %k01, %k2 : i1
    %c21 = arith.constant 21 : i64
    %acc6 = func.call @t_expect(%acc5, %kok, %c21) : (i64, i1, i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    return %acc6 : i64
  }

  // Mouse coalescing (header) with a test target focused, starting at
  // the display's center; then the mouse's REL_X / REL_Y totals grew by
  // 26 / 10, the wheel totals of all devices by 3, BTN_LEFT is up, and
  // `input` lists the mouse.
  func.func @test_vinputio_mouse() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %mid = arith.constant 32767 : i64
    %acc0 = arith.constant 0 : i64
    %tag = llvm.mlir.addressof @tag_mouse : !llvm.ptr
    %m = func.call @find_tagged(%tag, %c10) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %m, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %found, %c1) : (i64, i1, i64) -> i64
    %kind = llvm.call @input_dev_kind(%m) : (i64) -> i64
    %isrel = arith.cmpi eq, %kind, %c8 : i64
    %acc2 = func.call @t_expect(%acc1, %isrel, %c2) : (i64, i1, i64) -> i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %evrel = arith.constant 2 : i64
    %e0 = llvm.call @input_axis(%m, %evrel, %c0, %v) : (i64, i64, i64, !llvm.ptr) -> i64
    %rx0 = llvm.load %v : !llvm.ptr -> i64
    %e1 = llvm.call @input_axis(%m, %evrel, %c1, %v) : (i64, i64, i64, !llvm.ptr) -> i64
    %ry0 = llvm.load %v : !llvm.ptr -> i64
    %wh0 = func.call @wheel_total() : () -> i64
    llvm.call @ui_pointer_abs(%m, %mid, %mid) : (i64, i64, i64) -> ()
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %s = llvm.mlir.addressof @s_mouse : !llvm.ptr
    %got = func.call @step(%s, %c14) : (!llvm.ptr, i64) -> i1
    %acc3 = func.call @t_expect(%acc2, %got, %c3) : (i64, i1, i64) -> i64
    %want = llvm.mlir.addressof @mouse_want : !llvm.ptr
    %r = func.call @t_ui_check(%t, %want, %c7) : (i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %rc = arith.addi %c10, %r : i64
    %acc4 = func.call @t_expect(%acc3, %ok, %rc) : (i64, i1, i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    %f0 = llvm.call @input_axis(%m, %evrel, %c0, %v) : (i64, i64, i64, !llvm.ptr) -> i64
    %rx1 = llvm.load %v : !llvm.ptr -> i64
    %f1 = llvm.call @input_axis(%m, %evrel, %c1, %v) : (i64, i64, i64, !llvm.ptr) -> i64
    %ry1 = llvm.load %v : !llvm.ptr -> i64
    %wh1 = func.call @wheel_total() : () -> i64
    %dxr = arith.subi %rx1, %rx0 : i64
    %dyr = arith.subi %ry1, %ry0 : i64
    %dwh = arith.subi %wh1, %wh0 : i64
    %c26 = arith.constant 26 : i64
    %kx = arith.cmpi eq, %dxr, %c26 : i64
    %ky = arith.cmpi eq, %dyr, %c10 : i64
    %kw = arith.cmpi eq, %dwh, %c3 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %acc5 = func.call @t_expect(%acc4, %kx, %c30) : (i64, i1, i64) -> i64
    %acc6 = func.call @t_expect(%acc5, %ky, %c31) : (i64, i1, i64) -> i64
    %acc7 = func.call @t_expect(%acc6, %kw, %c32) : (i64, i1, i64) -> i64
    %bl = arith.constant 272 : i64
    %up = llvm.call @input_key_down(%m, %bl) : (i64, i64) -> i64
    %kup = arith.cmpi eq, %up, %c0 : i64
    %c33 = arith.constant 33 : i64
    %acc8 = func.call @t_expect(%acc7, %kup, %c33) : (i64, i1, i64) -> i64
    %ln = llvm.mlir.addressof @l_input : !llvm.ptr
    %om = llvm.mlir.addressof @o_mouse : !llvm.ptr
    %listed = func.call @sh_has(%ln, %om) : (!llvm.ptr, !llvm.ptr) -> i1
    %c34 = arith.constant 34 : i64
    %acc9 = func.call @t_expect(%acc8, %listed, %c34) : (i64, i1, i64) -> i64
    return %acc9 : i64
  }

  // REL_WHEEL totals of every device.
  func.func private @wheel_total() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %evrel = arith.constant 2 : i64
    %wheel = arith.constant 8 : i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @input_devices() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      llvm.store %c0, %v : i64, !llvm.ptr
      %e = llvm.call @input_axis(%i, %evrel, %wheel, %v) : (i64, i64, i64, !llvm.ptr) -> i64
      %w = llvm.load %v : !llvm.ptr -> i64
      %a = arith.addi %acc, %w : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  //===-- pointer state (case vinput-vhost) -----------------------------===//

  // Copy of template t (below 160 bytes) in dst with byte 6 set to the
  // digit of device i.
  func.func private @with_dev(%dst: !llvm.ptr, %t: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c48 = arith.constant 48 : i64
    %n = llvm.call @strlen(%t) : (!llvm.ptr) -> i64
    %n1 = arith.addi %n, %c1 : i64
    "llvm.intr.memcpy"(%dst, %t, %n1) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d = arith.addi %i, %c48 : i64
    %d8 = arith.trunci %d : i64 to i8
    %p = llvm.getelementptr %dst[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %d8, %p : i8, !llvm.ptr
    return
  }

  // The shell line exits 0 and its output contains the NUL-terminated
  // needle.  O(output * needle).
  func.func private @shell_has(%line: !llvm.ptr, %needle: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %cap = arith.constant 8192 : i64
    %false = arith.constant false
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %m = llvm.call @strlen(%needle) : (!llvm.ptr) -> i64
    %last0 = arith.subi %r#1, %m : i64
    %last = arith.addi %last0, %c1 : i64
    %pos = arith.maxsi %last, %c0 : i64
    %found = scf.for %i = %c0 to %pos step %c1 iter_args(%f = %false) -> (i1) : i64 {
      %hit = scf.if %f -> (i1) {
        scf.yield %f : i1
      } else {
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.call @memcmp(%p, %needle, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %d, %z32 : i32
        scf.yield %eq : i1
      }
      scf.yield %hit : i1
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %st0 = arith.cmpi eq, %r#0, %c0 : i64
    %ok = arith.andi %st0, %found : i1
    scf.if %ok {
    } else {
      llvm.call @puts(%needle) : (!llvm.ptr) -> ()
    }
    return %ok : i1
  }

  // Polls input_pointer(i) every 10 ms (at most 20 s) until `packets`
  // packets were applied; the state is left in out.  0 or the error.
  func.func private @wait_packets(%i: i64, %packets: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %nap = arith.constant 10000000 : i64
    %span = arith.constant 20000000000 : i64
    %etimedout = arith.constant -110 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %span : i64
    %r = scf.while (%x = %c0) : (i64) -> i64 {
      %e = llvm.call @input_pointer(%i, %out) : (i64, !llvm.ptr) -> i64
      %pk = layout.load %out, @vin_ptr::@packets : !llvm.ptr -> i64
      %enough = arith.cmpi sge, %pk, %packets : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %dl : i64
      %err = arith.cmpi ne, %e, %c0 : i64
      %s0 = arith.ori %enough, %late : i1
      %stop = arith.ori %s0, %err : i1
      %t1 = arith.select %late, %etimedout, %c0 : i64
      %t2 = arith.select %enough, %c0, %t1 : i64
      %res = arith.select %err, %e, %t2 : i64
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.if %go {
        %sl = llvm.call @sleep_ns(%nap) : (i64) -> i1
      }
      scf.condition(%go) %res : i64
    } do {
    ^bb0(%y: i64):
      scf.yield %y : i64
    }
    return %r : i64
  }

  // Accumulates the comparison of snapshot st with the expected fields;
  // codes base .. base + 7.
  func.func private @ptr_expect(%acc: i64, %st: !llvm.ptr, %x: i64, %y: i64, %rx: i64, %ry: i64, %wh: i64, %hw: i64, %bt: i64, %pk: i64, %base: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %gx = layout.load %st, @vin_ptr::@x : !llvm.ptr -> i64
    %gy = layout.load %st, @vin_ptr::@y : !llvm.ptr -> i64
    %grx = layout.load %st, @vin_ptr::@rx : !llvm.ptr -> i64
    %gry = layout.load %st, @vin_ptr::@ry : !llvm.ptr -> i64
    %gw = layout.load %st, @vin_ptr::@wheel : !llvm.ptr -> i64
    %gh = layout.load %st, @vin_ptr::@hwheel : !llvm.ptr -> i64
    %gb = layout.load %st, @vin_ptr::@buttons : !llvm.ptr -> i64
    %gp = layout.load %st, @vin_ptr::@packets : !llvm.ptr -> i64
    %k1 = arith.addi %base, %c1 : i64
    %k2 = arith.addi %base, %c2 : i64
    %k3 = arith.addi %base, %c3 : i64
    %k4 = arith.addi %base, %c4 : i64
    %k5 = arith.addi %base, %c5 : i64
    %k6 = arith.addi %base, %c6 : i64
    %k7 = arith.addi %base, %c7 : i64
    %a0 = func.call @t_expect_eq(%acc, %gx, %x, %base) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %gy, %y, %k1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %grx, %rx, %k2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %gry, %ry, %k3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %gw, %wh, %k4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %gh, %hw, %k5) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %gb, %bt, %k6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %gp, %pk, %k7) : (i64, i64, i64, i64) -> i64
    return %a7 : i64
  }

  // QEMU's virtio-mouse: a relative pointer (kind bit 3, no absolute
  // axes); after the ten QMP packets of tools/qmp_rel.py the coalesced
  // state is exact, and `input pointer` prints it.
  func.func @test_vinputio_relptr() -> i64 attributes {test.cases = "vinput-vhost"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %tag = llvm.mlir.addressof @tag_rel : !llvm.ptr
    %tn = arith.constant 11 : i64
    %i = func.call @find_tagged(%tag, %tn) : (!llvm.ptr, i64) -> i64
    %none = arith.cmpi slt, %i, %c0 : i64
    cf.cond_br %none, ^ret(%c1 : i64), ^go
  ^go:
    %kind = llvm.call @input_dev_kind(%i) : (i64) -> i64
    %relb = arith.andi %kind, %c8 : i64
    %absb = arith.andi %kind, %c2 : i64
    %isrel = arith.cmpi ne, %relb, %c0 : i64
    %noabs = arith.cmpi eq, %absb, %c0 : i64
    %kok = arith.andi %isrel, %noabs : i1
    %a0 = func.call @t_expect(%c0, %kok, %c2) : (i64, i1, i64) -> i64
    %m = llvm.mlir.addressof @msg_rel_ready : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @serial_flush() : () -> ()
    %st = llvm.alloca %c1 x !llvm.array<8 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %w = func.call @wait_packets(%i, %c10, %st) : (i64, i64, !llvm.ptr) -> i64
    %c3 = arith.constant 3 : i64
    %a1 = func.call @t_expect_eq(%a0, %w, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %rx = arith.constant -8 : i64
    %ry = arith.constant 7 : i64
    %base = arith.constant 10 : i64
    %a2 = func.call @ptr_expect(%a1, %st, %c0, %c0, %rx, %ry, %c1, %c0, %c4, %c10, %base) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %want = llvm.alloca %c1 x !llvm.array<160 x i8> : (i64) -> !llvm.ptr
    %tw = llvm.mlir.addressof @o_relptr : !llvm.ptr
    func.call @with_dev(%want, %tw, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lp = llvm.mlir.addressof @l_pointer : !llvm.ptr
    %sh = func.call @shell_has(%lp, %want) : (!llvm.ptr, !llvm.ptr) -> i1
    %c20 = arith.constant 20 : i64
    %a3 = func.call @t_expect(%a2, %sh, %c20) : (i64, i1, i64) -> i64
    cf.br ^ret(%a3 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The vhost-user device: configuration from the back-end (name, ids,
  // properties, kind, axis ranges, as listed by `input`), LED reports on
  // the statusq, and the scripted packets' exact coalesced state (the
  // SYN_DROPPED packet discarded).
  func.func @test_vinputio_vhost() -> i64 attributes {test.cases = "vinput-vhost"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %tag = llvm.mlir.addressof @tag_vh : !llvm.ptr
    %tn = arith.constant 11 : i64
    %i = func.call @find_tagged(%tag, %tn) : (!llvm.ptr, i64) -> i64
    %none = arith.cmpi slt, %i, %c0 : i64
    cf.cond_br %none, ^ret(%c1 : i64), ^go
  ^go:
    %nb = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %nl = llvm.call @input_dev_name(%i, %nb, %c64) : (i64, !llvm.ptr, i64) -> i64
    %c22 = arith.constant 22 : i64
    %nm = llvm.mlir.addressof @name_vh : !llvm.ptr
    %nd = llvm.call @memcmp(%nb, %nm, %c22) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %neq = arith.cmpi eq, %nd, %z32 : i32
    %nlen = arith.cmpi eq, %nl, %c22 : i64
    %nok = arith.andi %neq, %nlen : i1
    %a0 = func.call @t_expect(%c0, %nok, %c2) : (i64, i1, i64) -> i64
    %ids = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ie = llvm.call @input_dev_ids(%i, %ids) : (i64, !llvm.ptr) -> i64
    %idv = llvm.load %ids : !llvm.ptr -> i64
    // bustype 6, vendor 0x5230, product 1, version 0x0102 (le16 each).
    %wids = arith.constant 72620549665193990 : i64
    %a1 = func.call @t_expect_eq(%a0, %idv, %wids, %c3) : (i64, i64, i64, i64) -> i64
    %a1e = func.call @t_expect_eq(%a1, %ie, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %props = llvm.call @input_dev_props(%i) : (i64) -> i64
    %a2 = func.call @t_expect_eq(%a1e, %props, %c2, %c4) : (i64, i64, i64, i64) -> i64
    %kind = llvm.call @input_dev_kind(%i) : (i64) -> i64
    %c14 = arith.constant 14 : i64
    %c5 = arith.constant 5 : i64
    %a3 = func.call @t_expect_eq(%a2, %kind, %c14, %c5) : (i64, i64, i64, i64) -> i64
    %rg = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rgy = llvm.getelementptr %rg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %e0 = llvm.call @input_abs_range(%i, %c0, %rg) : (i64, i64, !llvm.ptr) -> i64
    %e1 = llvm.call @input_abs_range(%i, %c1, %rgy) : (i64, i64, !llvm.ptr) -> i64
    %xmn = llvm.load %rg : !llvm.ptr -> i64
    %xmxp = llvm.getelementptr %rg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %xmx = llvm.load %xmxp : !llvm.ptr -> i64
    %ymn = llvm.load %rgy : !llvm.ptr -> i64
    %ymxp = llvm.getelementptr %rg[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ymx = llvm.load %ymxp : !llvm.ptr -> i64
    %c6 = arith.constant 6 : i64
    %c1919 = arith.constant 1919 : i64
    %cm100 = arith.constant -100 : i64
    %c1079 = arith.constant 1079 : i64
    %b0 = func.call @t_expect_eq(%a3, %e0, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %b1 = func.call @t_expect_eq(%b0, %e1, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @t_expect_eq(%b1, %xmn, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %b3 = func.call @t_expect_eq(%b2, %xmx, %c1919, %c6) : (i64, i64, i64, i64) -> i64
    %b4 = func.call @t_expect_eq(%b3, %ymn, %cm100, %c6) : (i64, i64, i64, i64) -> i64
    %b5 = func.call @t_expect_eq(%b4, %ymx, %c1079, %c6) : (i64, i64, i64, i64) -> i64
    // LED_NUML on (logged), then LED_SCROLLL on: the back-end's script.
    %l0 = llvm.call @input_set_led(%i, %c0, %c1) : (i64, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %b6 = func.call @t_expect_eq(%b5, %l0, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %l2 = llvm.call @input_set_led(%i, %c2, %c1) : (i64, i64, i64) -> i64
    %b7 = func.call @t_expect_eq(%b6, %l2, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %st = llvm.alloca %c1 x !llvm.array<8 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %w = func.call @wait_packets(%i, %c4, %st) : (i64, i64, !llvm.ptr) -> i64
    %c9 = arith.constant 9 : i64
    %b8 = func.call @t_expect_eq(%b7, %w, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %x = arith.constant 100 : i64
    %y = arith.constant -50 : i64
    %rx = arith.constant -30 : i64
    %ry = arith.constant 20 : i64
    %wh = arith.constant -2 : i64
    %base = arith.constant 10 : i64
    %b9 = func.call @ptr_expect(%b8, %st, %x, %y, %rx, %ry, %wh, %c3, %c8, %c4, %base) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %want = llvm.alloca %c1 x !llvm.array<160 x i8> : (i64) -> !llvm.ptr
    %tw = llvm.mlir.addressof @o_vhost : !llvm.ptr
    func.call @with_dev(%want, %tw, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lp = llvm.mlir.addressof @l_pointer : !llvm.ptr
    %sh = func.call @shell_has(%lp, %want) : (!llvm.ptr, !llvm.ptr) -> i1
    %c20 = arith.constant 20 : i64
    %b10 = func.call @t_expect(%b9, %sh, %c20) : (i64, i1, i64) -> i64
    %tl = llvm.mlir.addressof @o_vhlist : !llvm.ptr
    func.call @with_dev(%want, %tl, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %li = llvm.mlir.addressof @l_input : !llvm.ptr
    %sl = func.call @shell_has(%li, %want) : (!llvm.ptr, !llvm.ptr) -> i1
    %c21 = arith.constant 21 : i64
    %b11 = func.call @t_expect(%b10, %sl, %c21) : (i64, i1, i64) -> i64
    cf.br ^ret(%b11 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // AltGr+' e, AltGr+Shift+' u, AltGr+` space typed on the keyboard with
  // the console focused: the character queue holds C3 A9, C3 BC, 60.
  func.func @test_vinputio_compose() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %acc0 = arith.constant 0 : i64
    %pf = llvm.call @ui_focus(%c0) : (i64) -> i64
    func.call @t_ui_drain() : () -> ()
    %s = llvm.mlir.addressof @s_compose : !llvm.ptr
    %got = func.call @step(%s, %c20) : (!llvm.ptr, i64) -> i1
    %acc1 = func.call @t_expect(%acc0, %got, %c1) : (i64, i1, i64) -> i64
    %w = llvm.mlir.addressof @compose_want : !llvm.ptr
    %r = func.call @t_ui_chars(%w, %c5, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %c10 = arith.constant 10 : i64
    %rc = arith.addi %c10, %r : i64
    %acc2 = func.call @t_expect(%acc1, %ok, %rc) : (i64, i1, i64) -> i64
    return %acc2 : i64
  }

  // 'q' typed while a test target has the focus: the target gets key
  // down, text "q", key up and the character queue nothing; after the
  // focus went back to the console, 'z' reaches only the character queue.
  func.func @test_vinputio_focus() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @t_ui_drain() : () -> ()
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %s1 = llvm.mlir.addressof @s_focus1 : !llvm.ptr
    %g1 = func.call @step(%s1, %c2) : (!llvm.ptr, i64) -> i1
    %acc1 = func.call @t_expect(%acc0, %g1, %c1) : (i64, i1, i64) -> i64
    %w1 = llvm.mlir.addressof @focus_want : !llvm.ptr
    %r1 = func.call @t_ui_check(%t, %w1, %c3) : (i64, !llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %c10 = arith.constant 10 : i64
    %rc1 = arith.addi %c10, %r1 : i64
    %acc2 = func.call @t_expect(%acc1, %ok1, %rc1) : (i64, i1, i64) -> i64
    %q1 = func.call @t_ui_chars(%null, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %qok = arith.cmpi eq, %q1, %c0 : i64
    %c20 = arith.constant 20 : i64
    %acc3 = func.call @t_expect(%acc2, %qok, %c20) : (i64, i1, i64) -> i64
    %back = llvm.call @ui_focus(%c0) : (i64) -> i64
    %s2 = llvm.mlir.addressof @s_focus2 : !llvm.ptr
    %g2 = func.call @step(%s2, %c2) : (!llvm.ptr, i64) -> i1
    %c30 = arith.constant 30 : i64
    %acc4 = func.call @t_expect(%acc3, %g2, %c30) : (i64, i1, i64) -> i64
    %wz = llvm.mlir.addressof @z_want : !llvm.ptr
    %r2 = func.call @t_ui_chars(%wz, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %c0 : i64
    %c40 = arith.constant 40 : i64
    %rc2 = arith.addi %c40, %r2 : i64
    %acc5 = func.call @t_expect(%acc4, %ok2, %rc2) : (i64, i1, i64) -> i64
    %r3 = func.call @t_ui_check(%t, %null, %c0) : (i64, !llvm.ptr, i64) -> i64
    %ok3 = arith.cmpi eq, %r3, %c0 : i64
    %c50 = arith.constant 50 : i64
    %acc6 = func.call @t_expect(%acc5, %ok3, %c50) : (i64, i1, i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    return %acc6 : i64
  }

  // Right shift (54) and F1 (59) pressed and held: the keyboard's key
  // bitmap has both, the seat's modifiers right shift (0x2), and `input
  // state` prints them; after the release neither is held and no
  // modifier is set.  Neither key types a character.
  func.func @test_vinputio_state() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c11 = arith.constant 11 : i64
    %k54 = arith.constant 54 : i64
    %k59 = arith.constant 59 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tag = llvm.mlir.addressof @tag_kbd : !llvm.ptr
    %k = func.call @find_tagged(%tag, %c11) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %k, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %found, %c1) : (i64, i1, i64) -> i64
    %pf = llvm.call @ui_focus(%c0) : (i64) -> i64
    func.call @t_ui_drain() : () -> ()
    %sh = llvm.mlir.addressof @s_hold : !llvm.ptr
    %g1 = func.call @step(%sh, %c2) : (!llvm.ptr, i64) -> i1
    %acc2 = func.call @t_expect(%acc1, %g1, %c2) : (i64, i1, i64) -> i64
    %d54 = llvm.call @input_key_down(%k, %k54) : (i64, i64) -> i64
    %d59 = llvm.call @input_key_down(%k, %k59) : (i64, i64) -> i64
    %m1 = llvm.call @ui_mods() : () -> i64
    %h54 = arith.cmpi eq, %d54, %c1 : i64
    %h59 = arith.cmpi eq, %d59, %c1 : i64
    %hm = arith.cmpi eq, %m1, %c2 : i64
    %c10 = arith.constant 10 : i64
    %c11b = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %acc3 = func.call @t_expect(%acc2, %h54, %c10) : (i64, i1, i64) -> i64
    %acc4 = func.call @t_expect(%acc3, %h59, %c11b) : (i64, i1, i64) -> i64
    %acc5 = func.call @t_expect(%acc4, %hm, %c12) : (i64, i1, i64) -> i64
    %ls = llvm.mlir.addressof @l_state : !llvm.ptr
    %oh = llvm.mlir.addressof @o_held : !llvm.ptr
    %shown0 = func.call @sh_has(%ls, %oh) : (!llvm.ptr, !llvm.ptr) -> i1
    %os = llvm.mlir.addressof @o_seat : !llvm.ptr
    %shown1 = func.call @sh_has(%ls, %os) : (!llvm.ptr, !llvm.ptr) -> i1
    %shown = arith.andi %shown0, %shown1 : i1
    %c13 = arith.constant 13 : i64
    %acc6 = func.call @t_expect(%acc5, %shown, %c13) : (i64, i1, i64) -> i64
    %sr = llvm.mlir.addressof @s_release : !llvm.ptr
    %g2 = func.call @step(%sr, %c2) : (!llvm.ptr, i64) -> i1
    %c20 = arith.constant 20 : i64
    %acc7 = func.call @t_expect(%acc6, %g2, %c20) : (i64, i1, i64) -> i64
    %u54 = llvm.call @input_key_down(%k, %k54) : (i64, i64) -> i64
    %u59 = llvm.call @input_key_down(%k, %k59) : (i64, i64) -> i64
    %m2 = llvm.call @ui_mods() : () -> i64
    %us = arith.ori %u54, %u59 : i64
    %us2 = arith.ori %us, %m2 : i64
    %clear = arith.cmpi eq, %us2, %c0 : i64
    %c21 = arith.constant 21 : i64
    %acc8 = func.call @t_expect(%acc7, %clear, %c21) : (i64, i1, i64) -> i64
    %none = func.call @t_ui_chars(%null, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %nok = arith.cmpi eq, %none, %c0 : i64
    %c22 = arith.constant 22 : i64
    %acc9 = func.call @t_expect(%acc8, %nok, %c22) : (i64, i1, i64) -> i64
    return %acc9 : i64
  }

  // Ten mouse frames of (7, 5) from the display's center: the pointer is
  // at center + (70, 50) and the compositor moves the hardware cursor
  // there (compositor_cursor reports it within 2 s); "VINPUT CURSOR x y"
  // asks the helper to check that the device's last cursor command
  // (QEMU's virtio_gpu_update_cursor trace) put a cursor resource at
  // (x, y); the cursor is held 3 s for it.
  func.func @test_vinputio_cursor() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %mid = arith.constant 32767 : i64
    %acc0 = arith.constant 0 : i64
    %st = llvm.alloca %c6 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ce = llvm.call @compositor_stats(%st) : (!llvm.ptr) -> i64
    %running = arith.cmpi eq, %ce, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %running, %c1) : (i64, i1, i64) -> i64
    %tag = llvm.mlir.addressof @tag_mouse : !llvm.ptr
    %m = func.call @find_tagged(%tag, %c10) : (!llvm.ptr, i64) -> i64
    llvm.call @ui_pointer_abs(%m, %mid, %mid) : (i64, i64, i64) -> ()
    %x0, %y0 = func.call @pointer() : () -> (i64, i64)
    %s = llvm.mlir.addressof @s_cursor : !llvm.ptr
    %got = func.call @step(%s, %c10) : (!llvm.ptr, i64) -> i1
    %acc2 = func.call @t_expect(%acc1, %got, %c2) : (i64, i1, i64) -> i64
    %x1, %y1 = func.call @pointer() : () -> (i64, i64)
    %dx = arith.subi %x1, %x0 : i64
    %dy = arith.subi %y1, %y0 : i64
    %c70 = arith.constant 70 : i64
    %c50 = arith.constant 50 : i64
    %kx = arith.cmpi eq, %dx, %c70 : i64
    %ky = arith.cmpi eq, %dy, %c50 : i64
    %kxy = arith.andi %kx, %ky : i1
    %acc3 = func.call @t_expect(%acc2, %kxy, %c3) : (i64, i1, i64) -> i64
    // The cursor reaches (x1, y1).
    %pos = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %ms20 = arith.constant 20000000 : i64
    %c100 = arith.constant 100 : i64
    %at = scf.for %i = %c0 to %c100 step %c1 iter_args(%seen = %c0) -> (i64) : i64 {
      %more = arith.cmpi eq, %seen, %c0 : i64
      %x = scf.if %more -> (i64) {
        %sl = llvm.call @sleep_ns(%ms20) : (i64) -> i1
        %on = llvm.call @compositor_cursor(%pos) : (!llvm.ptr) -> i64
        %cx = llvm.load %pos : !llvm.ptr -> i64
        %pyp = llvm.getelementptr %pos[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %cy = llvm.load %pyp : !llvm.ptr -> i64
        %shown0 = arith.cmpi eq, %on, %c1 : i64
        %ex = arith.cmpi eq, %cx, %x1 : i64
        %ey = arith.cmpi eq, %cy, %y1 : i64
        %exy = arith.andi %ex, %ey : i1
        %hit = arith.andi %shown0, %exy : i1
        %v = arith.select %hit, %c1, %c0 : i64
        scf.yield %v : i64
      } else {
        scf.yield %seen : i64
      }
      scf.yield %x : i64
    }
    %shown = arith.cmpi eq, %at, %c1 : i64
    %c4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %shown, %c4) : (i64, i1, i64) -> i64
    %ms200 = arith.constant 200000000 : i64
    %sl1 = llvm.call @sleep_ns(%ms200) : (i64) -> i1
    %mc = llvm.mlir.addressof @m_cursor : !llvm.ptr
    %msp = llvm.mlir.addressof @m_sp : !llvm.ptr
    %mnl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%x1) : (i64) -> ()
    llvm.call @puts(%msp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%y1) : (i64) -> ()
    llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
    llvm.call @serial_flush() : () -> ()
    %hold = arith.constant 3000000000 : i64
    %sl2 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    return %acc4 : i64
  }

  // Frames the device k applied.
  func.func private @dev_frames(%k: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %st = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @input_dev_stats(%k, %st) : (i64, !llvm.ptr) -> i64
    %f = llvm.load %st : !llvm.ptr -> i64
    return %f : i64
  }

  // 'a' held 0.9 s on the keyboard (QMP: press, pause, release) with a
  // test target focused.  The keyboard applies exactly two frames: QEMU's
  // virtio keyboard reports a held key once, it sends no autorepeat.  The
  // target gets key down and text a, then the seat's software repeats
  // (key value 2, each with its text a; 3..15 of them: 600 ms delay, then
  // one per 40 ms), then key up; the character queue nothing.
  func.func @test_vinputio_repeat() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %ka = arith.constant 30 : i64
    %ta = arith.constant 97 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tkey = layout.constant @UI_EV_KEY
    %ttext = layout.constant @UI_EV_TEXT
    %tag = llvm.mlir.addressof @tag_kbd : !llvm.ptr
    %k = func.call @find_tagged(%tag, %c11) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %k, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %found, %c1) : (i64, i1, i64) -> i64
    func.call @t_ui_drain() : () -> ()
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %f0 = func.call @dev_frames(%k) : (i64) -> i64
    %s = llvm.mlir.addressof @s_repeat : !llvm.ptr
    %got = func.call @step(%s, %c2) : (!llvm.ptr, i64) -> i1
    %acc2 = func.call @t_expect(%acc1, %got, %c2) : (i64, i1, i64) -> i64
    %f1 = func.call @dev_frames(%k) : (i64) -> i64
    %df = arith.subi %f1, %f0 : i64
    %acc3 = func.call @t_expect_eq(%acc2, %df, %c2, %c3) : (i64, i64, i64, i64) -> i64
    // Events: rows {type, code, value} in order, counted by kind.
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // (state, repeats): state 0 want down, 1 want text, 2 want repeat or
    // up, 3 want the repeat's text, 4 done, 5 wrong event.
    %r:2 = scf.while (%st = %c0, %n = %c0) : (i64, i64) -> (i64, i64) {
      %c4w = arith.constant 4 : i64
      %more = arith.cmpi ult, %st, %c4w : i64
      scf.condition(%more) %st, %n : i64, i64
    } do {
    ^bb0(%st2: i64, %n2: i64):
      %c5 = arith.constant 5 : i64
      %e = llvm.call @ui_event_next(%t, %ev, %c0) : (i64, !llvm.ptr, i64) -> i64
      %have = arith.cmpi eq, %e, %c0 : i64
      %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
      %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
      %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
      %tp = layout.addr %ev, @ui_event::@text[%c0] : !llvm.ptr
      %b8 = llvm.load %tp : !llvm.ptr -> i8
      %ty = arith.extui %t8 : i8 to i64
      %cd = arith.extui %c32 : i32 to i64
      %va = arith.extui %v32 : i32 to i64
      %tb = arith.extui %b8 : i8 to i64
      %iskey = arith.cmpi eq, %ty, %tkey : i64
      %isa = arith.cmpi eq, %cd, %ka : i64
      %keya = arith.andi %iskey, %isa : i1
      %istext = arith.cmpi eq, %ty, %ttext : i64
      %tisa = arith.cmpi eq, %tb, %ta : i64
      %texta = arith.andi %istext, %tisa : i1
      %down = arith.cmpi eq, %va, %c1 : i64
      %rep = arith.cmpi eq, %va, %c2 : i64
      %up = arith.cmpi eq, %va, %c0 : i64
      %kdown = arith.andi %keya, %down : i1
      %krep = arith.andi %keya, %rep : i1
      %kup = arith.andi %keya, %up : i1
      %si = arith.index_cast %st2 : i64 to index
      %nx:2 = scf.index_switch %si -> i64, i64
      case 0 {
        %x = arith.select %kdown, %c1, %c5 : i64
        scf.yield %x, %n2 : i64, i64
      }
      case 1 {
        %x = arith.select %texta, %c2, %c5 : i64
        scf.yield %x, %n2 : i64, i64
      }
      case 2 {
        %c4x = arith.constant 4 : i64
        %x0 = arith.select %kup, %c4x, %c5 : i64
        %x = arith.select %krep, %c3, %x0 : i64
        %n3 = arith.addi %n2, %c1 : i64
        %nn = arith.select %krep, %n3, %n2 : i64
        scf.yield %x, %nn : i64, i64
      }
      default {
        %x = arith.select %texta, %c2, %c5 : i64
        scf.yield %x, %n2 : i64, i64
      }
      %fin = arith.select %have, %nx#0, %c5 : i64
      scf.yield %fin, %nx#1 : i64, i64
    }
    %c4b = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %sc = arith.addi %c10, %r#0 : i64
    %acc4 = func.call @t_expect_eq(%acc3, %r#0, %c4b, %sc) : (i64, i64, i64, i64) -> i64
    %lo = arith.cmpi uge, %r#1, %c3 : i64
    %hi = arith.cmpi ule, %r#1, %c15 : i64
    %inb = arith.andi %lo, %hi : i1
    %nc = arith.addi %c100, %r#1 : i64
    %acc5 = func.call @t_expect(%acc4, %inb, %nc) : (i64, i1, i64) -> i64
    %q = func.call @t_ui_chars(%null, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %qok = arith.cmpi eq, %q, %c0 : i64
    %c20 = arith.constant 20 : i64
    %acc6 = func.call @t_expect(%acc5, %qok, %c20) : (i64, i1, i64) -> i64
    %back = llvm.call @ui_focus(%prev) : (i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    return %acc6 : i64
  }
}
