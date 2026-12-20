// Gesture history and click counting (io/ui.mlir), driven through the UI
// producers with a test device index (verify case `base`: no input device
// feeds the UI meanwhile).
//
// test_ui_gesture: a press, ten 4-pixel moves 2 ms apart and a release
// reach the focused target as button down, ONE coalesced motion of 40
// pixels and button up, while ui_gesture_history still holds all twelve
// samples (press, each move, release) in order with their positions,
// buttons and nondecreasing times, and ui_gesture reports a 40-pixel
// drag with a positive horizontal release velocity, the least-squares
// slope of the recorded samples of the last UI_FLING_NS (computed here
// from the history, within 1 px/s plus 1/1000: the samples carry the
// times the host actually gave the moves, so a host stall in one 2 ms
// sleep moves the reference with it), and no vertical one.  Click
// counting:
// presses of the left button at one place give 1 (the pointer moved since
// the drag's press), 2, 3; after 450 ms the next one is 1 again, and the
// right button's press is 1.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @ui_target_open() -> i64
  llvm.func @ui_target_close(i64) -> i64
  llvm.func @ui_focus(i64) -> i64
  llvm.func @ui_event_next(i64, !llvm.ptr, i64) -> i64
  llvm.func @ui_pointer_abs(i64, i64, i64)
  llvm.func @ui_pointer_rel(i64, i64, i64)
  llvm.func @ui_button(i64, i64, i64)
  llvm.func @ui_pointer(!llvm.ptr) -> i64
  llvm.func @ui_gesture_history(!llvm.ptr, i64) -> i64
  llvm.func @ui_gesture(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1

  // Reads every queued event of t: (motions, motion dx sum, button
  // events, clicks of the button-down events packed 4 bits each, newest
  // lowest).
  func.func private @drain(%t: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tmot = layout.constant @UI_EV_MOTION
    %tbtn = layout.constant @UI_EV_BUTTON
    %r:5 = scf.while (%go = %c1, %m = %c0, %sx = %c0, %b = %c0, %cl = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %more = arith.cmpi ne, %go, %c0 : i64
      scf.condition(%more) %go, %m, %sx, %b, %cl : i64, i64, i64, i64, i64
    } do {
    ^bb0(%go: i64, %m: i64, %sx: i64, %b: i64, %cl: i64):
      %got = llvm.call @ui_event_next(%t, %ev, %c0) : (i64, !llvm.ptr, i64) -> i64
      %have = arith.cmpi eq, %got, %c0 : i64
      %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
      %ty = arith.extui %t8 : i8 to i64
      %dx32 = layout.load %ev, @ui_event::@dx : !llvm.ptr -> i32
      %dx = arith.extsi %dx32 : i32 to i64
      %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
      %v = arith.extui %v32 : i32 to i64
      %ism = arith.cmpi eq, %ty, %tmot : i64
      %isb = arith.cmpi eq, %ty, %tbtn : i64
      %hm = arith.andi %have, %ism : i1
      %hb = arith.andi %have, %isb : i1
      %down = arith.cmpi ne, %v, %c0 : i64
      %hd = arith.andi %hb, %down : i1
      %m1 = arith.addi %m, %c1 : i64
      %sx1 = arith.addi %sx, %dx : i64
      %b1 = arith.addi %b, %c1 : i64
      %cs = arith.shli %cl, %c4 : i64
      %cl1 = arith.ori %cs, %dx : i64
      %nm = arith.select %hm, %m1, %m : i64
      %nsx = arith.select %hm, %sx1, %sx : i64
      %nb = arith.select %hb, %b1, %b : i64
      %ncl = arith.select %hd, %cl1, %cl : i64
      %ngo = arith.extui %have : i1 to i64
      scf.yield %ngo, %nm, %nsx, %nb, %ncl : i64, i64, i64, i64, i64
    }
    return %r#1, %r#2, %r#3, %r#4 : i64, i64, i64, i64
  }

  // Reference release velocity (px/s, truncated): the least-squares slope
  // of x over t (seconds before the newest sample) of the n history
  // samples (oldest first) no older than UI_FLING_NS before the newest.
  func.func private @lsq_vx(%hist: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zf = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %oneg = arith.constant 1.0e9 : f64
    %ssz = layout.size @ui_sample
    %horizon = layout.constant @UI_FLING_NS
    %n1 = arith.subi %n, %c1 : i64
    %lo = arith.muli %n1, %ssz : i64
    %lp = llvm.getelementptr %hist[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tl = layout.load %lp, @ui_sample::@t : !llvm.ptr -> i64
    %since = arith.subi %tl, %horizon : i64
    %s:5 = scf.for %i = %c0 to %n step %c1 iter_args(%m = %zf, %st = %zf, %sx = %zf, %stt = %zf, %stx = %zf) -> (f64, f64, f64, f64, f64) : i64 {
      %o = arith.muli %i, %ssz : i64
      %sp = llvm.getelementptr %hist[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = layout.load %sp, @ui_sample::@t : !llvm.ptr -> i64
      %in = arith.cmpi sge, %t, %since : i64
      %rel = arith.subi %t, %tl : i64
      %rf = arith.sitofp %rel : i64 to f64
      %tf = arith.divf %rf, %oneg : f64
      %x32 = layout.load %sp, @ui_sample::@x : !llvm.ptr -> i32
      %xf = arith.sitofp %x32 : i32 to f64
      %w = arith.select %in, %one, %zf : f64
      %m1 = arith.addf %m, %w : f64
      %wt = arith.mulf %w, %tf : f64
      %st1 = arith.addf %st, %wt : f64
      %wx = arith.mulf %w, %xf : f64
      %sx1 = arith.addf %sx, %wx : f64
      %wtt = arith.mulf %wt, %tf : f64
      %stt1 = arith.addf %stt, %wtt : f64
      %wtx = arith.mulf %wt, %xf : f64
      %stx1 = arith.addf %stx, %wtx : f64
      scf.yield %m1, %st1, %sx1, %stt1, %stx1 : f64, f64, f64, f64, f64
    }
    %mst = arith.mulf %s#0, %s#3 : f64
    %stst = arith.mulf %s#1, %s#1 : f64
    %den = arith.subf %mst, %stst : f64
    %mtx = arith.mulf %s#0, %s#4 : f64
    %tsx = arith.mulf %s#1, %s#2 : f64
    %num = arith.subf %mtx, %tsx : f64
    %pos = arith.cmpf ogt, %den, %zf : f64
    %v = scf.if %pos -> (i64) {
      %vf = arith.divf %num, %den : f64
      %v0 = arith.fptosi %vf : f64 to i64
      scf.yield %v0 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %v : i64
  }

  func.func private @click(%dev: i64, %code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    llvm.call @ui_button(%dev, %code, %c1) : (i64, i64, i64) -> ()
    llvm.call @ui_button(%dev, %code, %c0) : (i64, i64, i64) -> ()
    return
  }

  func.func @test_ui_gesture() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %dev = arith.constant 7 : i64
    %left = arith.constant 272 : i64
    %right = arith.constant 273 : i64
    %mid = arith.constant 16384 : i64
    %ms2 = arith.constant 2000000 : i64
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    llvm.call @ui_pointer_abs(%dev, %mid, %mid) : (i64, i64, i64) -> ()
    %pos = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %g0 = llvm.call @ui_pointer(%pos) : (!llvm.ptr) -> i64
    %x0 = llvm.load %pos : !llvm.ptr -> i64
    %e0:4 = func.call @drain(%t) : (i64) -> (i64, i64, i64, i64)
    // The drag.
    llvm.call @ui_button(%dev, %left, %c1) : (i64, i64, i64) -> ()
    scf.for %i = %c0 to %c10 step %c1 : i64 {
      llvm.call @ui_pointer_rel(%dev, %c4, %c0) : (i64, i64, i64) -> ()
      %s = llvm.call @sleep_ns(%ms2) : (i64) -> i1
    }
    llvm.call @ui_button(%dev, %left, %c0) : (i64, i64, i64) -> ()
    %e1:4 = func.call @drain(%t) : (i64) -> (i64, i64, i64, i64)
    %k0 = arith.cmpi eq, %e1#0, %c1 : i64
    %k1 = arith.cmpi eq, %e1#1, %c40 : i64
    %k2 = arith.cmpi eq, %e1#2, %c2 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %coal = arith.andi %k01, %k2 : i1
    %a0 = func.call @t_expect(%c0, %coal, %c1) : (i64, i1, i64) -> i64
    // The history: press, ten moves, release.
    %ssz = layout.size @ui_sample
    %hb = arith.muli %ssz, %c64 : i64
    %hist = llvm.alloca %hb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @ui_gesture_history(%hist, %c12) : (!llvm.ptr, i64) -> i64
    %nok = arith.cmpi eq, %n, %c12 : i64
    %a1 = func.call @t_expect(%a0, %nok, %c2) : (i64, i1, i64) -> i64
    %path:2 = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %nok, %tp = %c0) -> (i1, i64) : i64 {
      %o = arith.muli %i, %ssz : i64
      %sp = llvm.getelementptr %hist[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = layout.load %sp, @ui_sample::@t : !llvm.ptr -> i64
      %sx32 = layout.load %sp, @ui_sample::@x : !llvm.ptr -> i32
      %sb32 = layout.load %sp, @ui_sample::@buttons : !llvm.ptr -> i32
      %sx = arith.extsi %sx32 : i32 to i64
      %sb = arith.extui %sb32 : i32 to i64
      // Sample i: x0 + 4 min(i, 10); buttons 1 but on the release.
      %mv = arith.minui %i, %c10 : i64
      %off = arith.muli %mv, %c4 : i64
      %wx = arith.addi %x0, %off : i64
      %c11 = arith.constant 11 : i64
      %rel = arith.cmpi eq, %i, %c11 : i64
      %wb = arith.select %rel, %c0, %c1 : i64
      %xok = arith.cmpi eq, %sx, %wx : i64
      %bok = arith.cmpi eq, %sb, %wb : i64
      %tok = arith.cmpi uge, %st, %tp : i64
      %o1 = arith.andi %xok, %bok : i1
      %o2 = arith.andi %o1, %tok : i1
      %o3 = arith.andi %ok, %o2 : i1
      scf.yield %o3, %st : i1, i64
    }
    %a2 = func.call @t_expect(%a1, %path#0, %c3) : (i64, i1, i64) -> i64
    // The summary.
    %gs = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %gn = llvm.call @ui_gesture(%gs) : (!llvm.ptr) -> i64
    %g1p = llvm.getelementptr %gs[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %g2p = llvm.getelementptr %gs[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %g3p = llvm.getelementptr %gs[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %g4p = llvm.getelementptr %gs[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %g5p = llvm.getelementptr %gs[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %gdx = llvm.load %gs : !llvm.ptr -> i64
    %gdy = llvm.load %g1p : !llvm.ptr -> i64
    %gdur = llvm.load %g2p : !llvm.ptr -> i64
    %gvx = llvm.load %g3p : !llvm.ptr -> i64
    %gvy = llvm.load %g4p : !llvm.ptr -> i64
    %gcl = llvm.load %g5p : !llvm.ptr -> i64
    %s0 = arith.cmpi eq, %gn, %c12 : i64
    %s1 = arith.cmpi eq, %gdx, %c40 : i64
    %s2 = arith.cmpi eq, %gdy, %c0 : i64
    %s3 = arith.cmpi sgt, %gdur, %c0 : i64
    %s4 = arith.cmpi eq, %gvy, %c0 : i64
    %s5 = arith.cmpi eq, %gcl, %c1 : i64
    // vx is the least-squares slope of x(t) over the recorded samples of
    // the last UI_FLING_NS before the release (computed here from the
    // history: the samples carry the times the host actually gave the
    // moves, so a stall in one 2 ms sleep moves the reference with it),
    // within 1 px/s plus 1/1000 (summation order).
    %ref = scf.if %nok -> (i64) {
      %vx = func.call @lsq_vx(%hist, %n) : (!llvm.ptr, i64) -> i64
      scf.yield %vx : i64
    } else {
      scf.yield %c0 : i64
    }
    %dv0 = arith.subi %gvx, %ref : i64
    %ndv = arith.subi %c0, %dv0 : i64
    %dv = arith.maxsi %dv0, %ndv : i64
    %k1000 = arith.constant 1000 : i64
    %tol0 = arith.divsi %ref, %k1000 : i64
    %tol = arith.addi %tol0, %c1 : i64
    %s6 = arith.cmpi sle, %dv, %tol : i64
    %s7 = arith.cmpi sgt, %ref, %c0 : i64
    %s8 = arith.cmpi sgt, %gvx, %c0 : i64
    %u0 = arith.andi %s0, %s1 : i1
    %u1 = arith.andi %s2, %s3 : i1
    %u2 = arith.andi %s4, %s5 : i1
    %u3 = arith.andi %s6, %s7 : i1
    %u4 = arith.andi %u0, %u1 : i1
    %u5 = arith.andi %u2, %u3 : i1
    %u6 = arith.andi %u4, %u5 : i1
    %sum = arith.andi %u6, %s8 : i1
    %a3 = func.call @t_expect(%a2, %sum, %c4) : (i64, i1, i64) -> i64
    // Clicks: 1 (moved since the last press), 2, 3; after 450 ms, 1; the
    // right button, 1.
    func.call @click(%dev, %left) : (i64, i64) -> ()
    func.call @click(%dev, %left) : (i64, i64) -> ()
    func.call @click(%dev, %left) : (i64, i64) -> ()
    %ms450 = arith.constant 450000000 : i64
    %sl = llvm.call @sleep_ns(%ms450) : (i64) -> i1
    func.call @click(%dev, %left) : (i64, i64) -> ()
    func.call @click(%dev, %right) : (i64, i64) -> ()
    %e2:4 = func.call @drain(%t) : (i64) -> (i64, i64, i64, i64)
    // Packed newest lowest: 1, 2, 3, 1, 1 -> 0x12311.
    %want = arith.constant 74513 : i64
    %c5 = arith.constant 5 : i64
    %ck0 = arith.cmpi eq, %e2#3, %want : i64
    %ck1 = arith.cmpi eq, %e2#2, %c10 : i64
    %ck = arith.andi %ck0, %ck1 : i1
    %a4 = func.call @t_expect(%a3, %ck, %c5) : (i64, i1, i64) -> i64
    %back = llvm.call @ui_focus(%prev) : (i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    return %a4 : i64
  }
}
