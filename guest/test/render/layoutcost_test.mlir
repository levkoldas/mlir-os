// What run-time layout costs the display (spec §37.1): the showcase scene
// (test/render/showcase.mlir showcase_scene: its fixed geometry is
// straight-line IR over the display's centre, its five text commands are
// laid out by render/textlayout.mlir) on a 640 x 480 scene, against the
// frame that shows it.
// test_layout_cost: medians of 7 rounds, each round
//   build   showcase_scene into a fresh scene: every command
//           placed and every paragraph laid out (shaping cache warm after
//           the first round)
//   relayout  scene_set_text of the display line ("display 1024x768" and
//           back alternately): the only layout a display change does
//   frame   render_frame of the whole 640 x 480 showcase on one CPU (pool
//           of 1), into an opaque canvas
// printed as
//   layout: build <us> relayout <us> frame <us> us
// A frame of an unchanged scene lays nothing out (the scene keeps each
// text command's layout); the test checks that every build and edit
// succeeds and that the frame rendered all 80 tiles.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @showcase_scene(!llvm.ptr) -> i64
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)

  llvm.mlir.global internal constant @s_big("display 1024x768")
  llvm.mlir.global internal constant @s_small("display 640x480")
  llvm.mlir.global internal constant @m_head("layout: build \00")
  llvm.mlir.global internal constant @m_relayout(" relayout \00")
  llvm.mlir.global internal constant @m_frame(" frame \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")

  // Median of the n (odd) words at t (sorted in place, insertion sort).
  func.func private @median(%t: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    scf.for %i = %c1 to %n step %c1 : i64 {
      %pi = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %pi : !llvm.ptr -> i64
      %j = scf.while (%j = %i) : (i64) -> i64 {
        %pos = arith.cmpi sgt, %j, %c0 : i64
        %more = scf.if %pos -> (i1) {
          %jm = arith.subi %j, %c1 : i64
          %pp = llvm.getelementptr %t[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %u = llvm.load %pp : !llvm.ptr -> i64
          %gt = arith.cmpi ugt, %u, %v : i64
          scf.yield %gt : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%more) %j : i64
      } do {
      ^bb0(%j: i64):
        %jm = arith.subi %j, %c1 : i64
        %pp = llvm.getelementptr %t[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %u = llvm.load %pp : !llvm.ptr -> i64
        %pj = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %u, %pj : i64, !llvm.ptr
        scf.yield %jm : i64
      }
      %pj = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %pj : i64, !llvm.ptr
    }
    %mid = arith.divui %n, %c2 : i64
    %pm = llvm.getelementptr %t[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %m = llvm.load %pm : !llvm.ptr -> i64
    return %m : i64
  }

  func.func @test_layout_cost() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c80 = arith.constant 80 : i64
    %c128 = arith.constant 128 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %c1000 = arith.constant 1000 : i64
    %stride = arith.constant 2560 : i64
    %size = arith.constant 1228800 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %fill = arith.constant -1 : i8
    %px = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %ms = llvm.call @memset(%px, %fill, %size) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %cv_sz = layout.size @canvas
    %cv = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c640, %c480, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %r1 = llvm.getelementptr %rect[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %r2 = llvm.getelementptr %rect[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %r3 = llvm.getelementptr %rect[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %rect : i64, !llvm.ptr
    llvm.store %c0, %r1 : i64, !llvm.ptr
    llvm.store %c640, %r2 : i64, !llvm.ptr
    llvm.store %c480, %r3 : i64, !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %tb = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %tr = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %tf = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %big = llvm.mlir.addressof @s_big : !llvm.ptr
    %small = llvm.mlir.addressof @s_small : !llvm.ptr
    %acc = scf.for %i = %c0 to %c7 step %c1 iter_args(%a0 = %c0) -> (i64) : i64 {
      %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %rb = llvm.call @showcase_scene(%s) : (!llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %odd = arith.andi %i, %c1 : i64
      %even = arith.cmpi eq, %odd, %c0 : i64
      %str = llvm.select %even, %big, %small : i1, !llvm.ptr
      %len = arith.select %even, %c16, %c15 : i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %rt = llvm.call @scene_set_text(%s, %c13, %str, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %nt = llvm.call @render_frame(%pool, %s, %cv, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %t4 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
      %db = arith.subi %t1, %t0 : i64
      %dr = arith.subi %t3, %t2 : i64
      %df = arith.subi %t4, %t3 : i64
      %pb = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pr = llvm.getelementptr %tr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pf = llvm.getelementptr %tf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %db, %pb : i64, !llvm.ptr
      llvm.store %dr, %pr : i64, !llvm.ptr
      llvm.store %df, %pf : i64, !llvm.ptr
      %okb = arith.cmpi eq, %rb, %c0 : i64
      %okr = arith.cmpi eq, %rt, %c0 : i64
      %okf = arith.cmpi eq, %nt, %c80 : i64
      %a1 = func.call @t_expect(%a0, %okb, %c1) : (i64, i1, i64) -> i64
      %a2 = func.call @t_expect(%a1, %okr, %c2) : (i64, i1, i64) -> i64
      %a3 = func.call @t_expect(%a2, %okf, %c3) : (i64, i1, i64) -> i64
      scf.yield %a3 : i64
    }
    %mb = func.call @median(%tb, %c7) : (!llvm.ptr, i64) -> i64
    %mr = func.call @median(%tr, %c7) : (!llvm.ptr, i64) -> i64
    %mf = func.call @median(%tf, %c7) : (!llvm.ptr, i64) -> i64
    %ub = arith.divui %mb, %c1000 : i64
    %ur = arith.divui %mr, %c1000 : i64
    %uf = arith.divui %mf, %c1000 : i64
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ub) : (i64) -> ()
    %ml = llvm.mlir.addressof @m_relayout : !llvm.ptr
    llvm.call @puts(%ml) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ur) : (i64) -> ()
    %mfm = llvm.mlir.addressof @m_frame : !llvm.ptr
    llvm.call @puts(%mfm) : (!llvm.ptr) -> ()
    llvm.call @putu64(%uf) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %acc : i64
  }
}
