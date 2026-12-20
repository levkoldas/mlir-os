// The launcher overlay and the viewer window on the real desktop (case
// desktop: virtio-gpu, keyboard and tablet; tools/desktop_input.py answers
// "DESKTOP KEYS <combo>" and "DESKTOP TYPE <text>" over QMP and checks the
// held frames by screendump).
//   test_launcher_input  registers an action "zz-test", then: Super + Space
//                        opens the overlay (layer settled), typing "zebra"
//                        finds the action first; the frame is reported
//                        ("launcher: presented ...") and held ("launcher:
//                        held") for the screendump; Enter runs the action
//                        (its fn counted once) and closes; Super + Space
//                        again, Escape closes.
//   test_viewer_window   opens the JPEG fixture (64 x 48) as a viewer window
//                        (viewer_window_open_buf, what `view <id>` calls
//                        under the desktop): format and size reported,
//                        the window drawn and settled, its frame reported
//                        ("viewer: presented ...") and held ("viewer:
//                        held"); then f / 1 change the zoom through the
//                        window's keys and closing frees it.
// Each returns 0, a skip without a GPU, or the number of the first failed
// check.
module {
  llvm.func @gpu_available() -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @compositor_start() -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @desktop_boot() -> i64
  llvm.func @desk_window_close(i64) -> i64
  func.func private @launcher_start() -> i64
  func.func private @launcher_ui_info(!llvm.ptr) -> i64
  func.func private @launcher_action_add(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @viewer_start() -> i64
  func.func private @viewer_window_open_buf(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @viewer_window_info(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global external constant @jpeg_fixture_test() : !llvm.array<1449 x i8>

  llvm.mlir.global internal @zz_runs(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_nogpu("launcher ui: no gpu\00")
  llvm.mlir.global internal constant @msg_keys("DESKTOP KEYS \00")
  llvm.mlir.global internal constant @msg_type("DESKTOP TYPE \00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")
  llvm.mlir.global internal constant @msg_lheld("launcher: held\0A\00")
  llvm.mlir.global internal constant @msg_vheld("viewer: held\0A\00")
  llvm.mlir.global internal constant @tag_launcher("launcher\00")
  llvm.mlir.global internal constant @tag_viewer("viewer\00")
  llvm.mlir.global internal constant @combo_super_space("super_space\00")
  llvm.mlir.global internal constant @combo_ret("ret\00")
  llvm.mlir.global internal constant @combo_esc("esc\00")
  llvm.mlir.global internal constant @combo_f("f\00")
  llvm.mlir.global internal constant @combo_1("1\00")
  llvm.mlir.global internal constant @text_zebra("zebra\00")
  llvm.mlir.global internal constant @act_id("zz-test\00")
  llvm.mlir.global internal constant @act_label("Zebra Test Action\00")
  llvm.mlir.global internal constant @act_syn("test\00")
  llvm.mlir.global internal constant @title("fixture")

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @zz_fn(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @zz_runs : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
    return %c0 : i64
  }

  // Compositor, desktop, launcher and viewer up (or running): 0, 1 no
  // GPU, else a failure code.
  func.func private @up() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %eexist = arith.constant -17 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^start, ^out(%c1 : i64)
  ^start:
    %r = llvm.call @compositor_start() : () -> i64
    %d = llvm.call @desktop_boot() : () -> i64
    %l = func.call @launcher_start() : () -> i64
    %v = func.call @viewer_start() : () -> i64
    %r0 = arith.cmpi eq, %r, %c0 : i64
    %r1 = arith.cmpi eq, %r, %ebusy : i64
    %d0 = arith.cmpi eq, %d, %c0 : i64
    %d1 = arith.cmpi eq, %d, %ebusy : i64
    %l0 = arith.cmpi eq, %l, %c0 : i64
    %l1 = arith.cmpi eq, %l, %ebusy : i64
    %v0 = arith.cmpi eq, %v, %c0 : i64
    %v1 = arith.cmpi eq, %v, %eexist : i64
    %rok = arith.ori %r0, %r1 : i1
    %dok = arith.ori %d0, %d1 : i1
    %lok = arith.ori %l0, %l1 : i1
    %vok = arith.ori %v0, %v1 : i1
    %a0 = func.call @t_expect(%c0, %rok, %c2) : (i64, i1, i64) -> i64
    %a1 = func.call @t_expect(%a0, %dok, %c3) : (i64, i1, i64) -> i64
    %a2 = func.call @t_expect(%a1, %lok, %c4) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect(%a2, %vok, %c5) : (i64, i1, i64) -> i64
    cf.br ^out(%a3 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func private @ask(%m: !llvm.ptr, %what: !llvm.ptr) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%what) : (!llvm.ptr) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Polls launcher_ui_info until field i equals v and the layer is not
  // animating (10 s at most).
  func.func private @wait_ui(%i: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %tries = arith.constant 1000 : i64
    %ns = arith.constant 10000000 : i64
    %false = arith.constant false
    %out = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %r = scf.for %t = %c0 to %tries step %c1 iter_args(%ok = %false) -> (i1) : i64 {
      %got = scf.if %ok -> (i1) {
        scf.yield %ok : i1
      } else {
        %e = func.call @launcher_ui_info(%out) : (!llvm.ptr) -> i64
        %x = func.call @ld(%out, %i) : (!llvm.ptr, i64) -> i64
        %a = func.call @ld(%out, %c4) : (!llvm.ptr, i64) -> i64
        %e0 = arith.cmpi eq, %e, %c0 : i64
        %x0 = arith.cmpi eq, %x, %v : i64
        %a0 = arith.cmpi eq, %a, %c0 : i64
        %b0 = arith.andi %e0, %x0 : i1
        %b = arith.andi %b0, %a0 : i1
        scf.if %b {
        } else {
          %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
        }
        scf.yield %b : i1
      }
      scf.yield %got : i1
    }
    return %r : i1
  }

  // Polls until the zz-test action ran n times.
  func.func private @wait_runs(%n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tries = arith.constant 1000 : i64
    %ns = arith.constant 10000000 : i64
    %false = arith.constant false
    %g = llvm.mlir.addressof @zz_runs : !llvm.ptr
    %r = scf.for %t = %c0 to %tries step %c1 iter_args(%ok = %false) -> (i1) : i64 {
      %got = scf.if %ok -> (i1) {
        scf.yield %ok : i1
      } else {
        %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %b = arith.cmpi eq, %v, %n : i64
        scf.if %b {
        } else {
          %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
        }
        scf.yield %b : i1
      }
      scf.yield %got : i1
    }
    return %r : i1
  }

  // Reports tag's next settled frame (one that latched every commit made
  // before the report: render/compositor.mlir compositor_report), then
  // holds it 3 s after printing held (the helper's screendump).
  func.func private @hold(%tag: !llvm.ptr, %held: !llvm.ptr) -> i64 {
    %settle = arith.constant 300000000 : i64
    %hold = arith.constant 3000000000 : i64
    %r = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %s0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    llvm.call @puts(%held) : (!llvm.ptr) -> ()
    %s1 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    return %r : i64
  }

  func.func @test_launcher_input() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %id = llvm.mlir.addressof @act_id : !llvm.ptr
    %lb = llvm.mlir.addressof @act_label : !llvm.ptr
    %sy = llvm.mlir.addressof @act_syn : !llvm.ptr
    %fn = work.fn_addr @zz_fn
    %ar = func.call @launcher_action_add(%id, %lb, %sy, %fn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%e0, %ar, %c0, %c6) : (i64, i64, i64, i64) -> i64
    // Open: shown and settled.
    %keys = llvm.mlir.addressof @msg_keys : !llvm.ptr
    %ss = llvm.mlir.addressof @combo_super_space : !llvm.ptr
    func.call @ask(%keys, %ss) : (!llvm.ptr, !llvm.ptr) -> ()
    %w0 = func.call @wait_ui(%c0, %c1) : (i64, i64) -> i1
    %e2 = func.call @t_expect(%e1, %w0, %c7) : (i64, i1, i64) -> i64
    // Type: the query is "zebra", the action the first row.
    %ty = llvm.mlir.addressof @msg_type : !llvm.ptr
    %zb = llvm.mlir.addressof @text_zebra : !llvm.ptr
    func.call @ask(%ty, %zb) : (!llvm.ptr, !llvm.ptr) -> ()
    %w1 = func.call @wait_ui(%c3, %c5) : (i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %w1, %c8) : (i64, i1, i64) -> i64
    %info = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %ir = func.call @launcher_ui_info(%info) : (!llvm.ptr) -> i64
    %n = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %some = arith.cmpi sge, %n, %c1 : i64
    %e4 = func.call @t_expect(%e3, %some, %c8) : (i64, i1, i64) -> i64
    // The overlay's frame for the screendump.
    %tag = llvm.mlir.addressof @tag_launcher : !llvm.ptr
    %held = llvm.mlir.addressof @msg_lheld : !llvm.ptr
    %hr = func.call @hold(%tag, %held) : (!llvm.ptr, !llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %hr, %c0, %c9) : (i64, i64, i64, i64) -> i64
    // Enter runs the action and closes.
    %ret = llvm.mlir.addressof @combo_ret : !llvm.ptr
    func.call @ask(%keys, %ret) : (!llvm.ptr, !llvm.ptr) -> ()
    %w2 = func.call @wait_runs(%c1) : (i64) -> i1
    %w3 = func.call @wait_ui(%c0, %c0) : (i64, i64) -> i1
    %ok3 = arith.andi %w2, %w3 : i1
    %e6 = func.call @t_expect(%e5, %ok3, %c10) : (i64, i1, i64) -> i64
    // Open again; Escape closes without running anything.
    func.call @ask(%keys, %ss) : (!llvm.ptr, !llvm.ptr) -> ()
    %w4 = func.call @wait_ui(%c0, %c1) : (i64, i64) -> i1
    %esc = llvm.mlir.addressof @combo_esc : !llvm.ptr
    func.call @ask(%keys, %esc) : (!llvm.ptr, !llvm.ptr) -> ()
    %w5 = func.call @wait_ui(%c0, %c0) : (i64, i64) -> i1
    %g = llvm.mlir.addressof @zz_runs : !llvm.ptr
    %runs = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %one = arith.cmpi eq, %runs, %c1 : i64
    %ok5a = arith.andi %w4, %w5 : i1
    %ok5 = arith.andi %ok5a, %one : i1
    %e7 = func.call @t_expect(%e6, %ok5, %c11) : (i64, i1, i64) -> i64
    cf.br ^out(%e7 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Polls viewer_window_info until nothing is pending and the layer is
  // still, with zoom z (10 s at most); -1 for z: no window left.
  func.func private @wait_viewer(%z: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %tries = arith.constant 1000 : i64
    %ns = arith.constant 10000000 : i64
    %false = arith.constant false
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %gone = arith.cmpi eq, %z, %cm1 : i64
    %r = scf.for %t = %c0 to %tries step %c1 iter_args(%ok = %false) -> (i1) : i64 {
      %got = scf.if %ok -> (i1) {
        scf.yield %ok : i1
      } else {
        %e = func.call @viewer_window_info(%out) : (!llvm.ptr) -> i64
        %pend = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
        %zz = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
        %an = func.call @ld(%out, %c5) : (!llvm.ptr, i64) -> i64
        %e0 = arith.cmpi eq, %e, %c0 : i64
        %p0 = arith.cmpi eq, %pend, %c0 : i64
        %z0 = arith.cmpi eq, %zz, %z : i64
        %a0 = arith.cmpi eq, %an, %c0 : i64
        %b0 = arith.andi %e0, %p0 : i1
        %b1 = arith.andi %z0, %a0 : i1
        %drawn = arith.andi %b0, %b1 : i1
        %none = arith.cmpi eq, %e, %enoent : i64
        %b = arith.select %gone, %none, %drawn : i1
        scf.if %b {
        } else {
          %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
        }
        scf.yield %b : i1
      }
      scf.yield %got : i1
    }
    return %r : i1
  }

  func.func @test_viewer_window() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %jpg = llvm.mlir.addressof @jpeg_fixture_test : !llvm.ptr
    %jl = arith.constant 1449 : i64
    %ti = llvm.mlir.addressof @title : !llvm.ptr
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %win = func.call @viewer_window_open_buf(%jpg, %jl, %ti, %c7, %info) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %opened = arith.cmpi sge, %win, %c0 : i64
    %e1 = func.call @t_expect(%e0, %opened, %c6) : (i64, i1, i64) -> i64
    %f = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %w = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %f, %c3, %c7) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %w, %c64, %c7) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %h, %c48, %c7) : (i64, i64, i64, i64) -> i64
    %fitm = layout.constant @VIEWER_FIT
    %act = layout.constant @VIEWER_ACTUAL
    %w0 = func.call @wait_viewer(%fitm) : (i64) -> i1
    %e5 = func.call @t_expect(%e4, %w0, %c8) : (i64, i1, i64) -> i64
    %tag = llvm.mlir.addressof @tag_viewer : !llvm.ptr
    %held = llvm.mlir.addressof @msg_vheld : !llvm.ptr
    %hr = func.call @hold(%tag, %held) : (!llvm.ptr, !llvm.ptr) -> i64
    %e6 = func.call @t_expect_eq(%e5, %hr, %c0, %c9) : (i64, i64, i64, i64) -> i64
    // The window's keys: 1 actual size, f back to fit.
    %keys = llvm.mlir.addressof @msg_keys : !llvm.ptr
    %k1 = llvm.mlir.addressof @combo_1 : !llvm.ptr
    func.call @ask(%keys, %k1) : (!llvm.ptr, !llvm.ptr) -> ()
    %w1 = func.call @wait_viewer(%act) : (i64) -> i1
    %kf = llvm.mlir.addressof @combo_f : !llvm.ptr
    func.call @ask(%keys, %kf) : (!llvm.ptr, !llvm.ptr) -> ()
    %w2 = func.call @wait_viewer(%fitm) : (i64) -> i1
    %ok12 = arith.andi %w1, %w2 : i1
    %e7 = func.call @t_expect(%e6, %ok12, %c10) : (i64, i1, i64) -> i64
    // Closing frees the window.
    %cr = llvm.call @desk_window_close(%win) : (i64) -> i64
    %w3 = func.call @wait_viewer(%cm1) : (i64) -> i1
    %e8a = func.call @t_expect_eq(%e7, %cr, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect(%e8a, %w3, %c11) : (i64, i1, i64) -> i64
    cf.br ^out(%e8 : i64)
  ^out(%res: i64):
    return %res : i64
  }
}
