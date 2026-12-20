// media/scale: scale_fit's aspect-preserving sizes and scale_area's exact
// area averaging (2x2 -> 1x1 mean with rounding, 1x2 -> 2x4 replication,
// 3x1 -> 2x1 weights 2:1, 2x1 -> 3x1 blending of the straddled pair; all
// four channels).  The expected words come from a Python model of the same
// integer arithmetic.  test_scale_stream: the streaming scaler split at
// every source row (scale_area_rows gives the destination rows each part
// determines alone, one scaler per part, the rows between the parts from
// a scaler of their own) equals one scale_area call, shrinking and
// enlarging.  test_scale_stride: scaling into a sub-rectangle of a larger
// surface (rows dstride bytes apart) writes exactly the words a
// contiguous destination gets and nothing outside the rectangle.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @scale_fit(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scale_area(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scale_area_rows(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scale_area_new(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scale_area_need(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scale_area_push(!llvm.ptr, !llvm.ptr)
  llvm.func @scale_area_free(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @sc_down(dense<[-16777216, -16776961, -16711936, -1]> : tensor<4xi32>) : !llvm.array<4 x i32>
  llvm.mlir.global internal constant @sc_down_want(dense<[-12550016]> : tensor<1xi32>) : !llvm.array<1 x i32>
  llvm.mlir.global internal constant @sc_up(dense<[-15720400, -2130706433]> : tensor<2xi32>) : !llvm.array<2 x i32>
  llvm.mlir.global internal constant @sc_up_want(dense<[-15720400, -15720400, -15720400, -15720400, -2130706433, -2130706433, -2130706433, -2130706433]> : tensor<8xi32>) : !llvm.array<8 x i32>
  llvm.mlir.global internal constant @sc_third(dense<[-16777216, -16777216, -1]> : tensor<3xi32>) : !llvm.array<3 x i32>
  llvm.mlir.global internal constant @sc_third_want(dense<[-16777216, -5592406]> : tensor<2xi32>) : !llvm.array<2 x i32>
  llvm.mlir.global internal constant @sc_blend(dense<[-16777216, -1]> : tensor<2xi32>) : !llvm.array<2 x i32>
  llvm.mlir.global internal constant @sc_blend_want(dense<[-16777216, -8355712, -1]> : tensor<3xi32>) : !llvm.array<3 x i32>

  // Scales src (sw x sh) to dw x dh and compares with want; codes k, k + 1.
  func.func private @case(%acc: i64, %src: !llvm.ptr, %sw: i64, %sh: i64, %dw: i64, %dh: i64, %want: !llvm.ptr, %k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %dst = llvm.alloca %c1 x !llvm.array<8 x i32> : (i64) -> !llvm.ptr
    %c4_row = arith.constant 4 : i64
    %row_bytes = arith.muli %dw, %c4_row : i64
    %n = llvm.call @scale_area(%src, %sw, %sh, %dst, %row_bytes, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %dn = arith.muli %dw, %dh : i64
    %a1 = func.call @t_expect_eq(%acc, %n, %dn, %k) : (i64, i64, i64, i64) -> i64
    %bytes = arith.muli %dn, %c4 : i64
    %same = func.call @t_memeq(%dst, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k1 = arith.addi %k, %c1 : i64
    %a2 = func.call @t_expect(%a1, %same, %k1) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  func.func @test_scale() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %down = llvm.mlir.addressof @sc_down : !llvm.ptr
    %downw = llvm.mlir.addressof @sc_down_want : !llvm.ptr
    %a1 = func.call @case(%c0, %down, %c2, %c2, %c1, %c1, %downw, %c1) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %up = llvm.mlir.addressof @sc_up : !llvm.ptr
    %upw = llvm.mlir.addressof @sc_up_want : !llvm.ptr
    %a2 = func.call @case(%a1, %up, %c1, %c2, %c2, %c4, %upw, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %th = llvm.mlir.addressof @sc_third : !llvm.ptr
    %thw = llvm.mlir.addressof @sc_third_want : !llvm.ptr
    %a3 = func.call @case(%a2, %th, %c3, %c1, %c2, %c1, %thw, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %bl = llvm.mlir.addressof @sc_blend : !llvm.ptr
    %blw = llvm.mlir.addressof @sc_blend_want : !llvm.ptr
    %a4 = func.call @case(%a3, %bl, %c2, %c1, %c3, %c1, %blw, %c7) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    // 64x48 into 1280x800: height-limited 1067x800; 100x10 into 50x50:
    // width-limited 50x5; a zero dimension fails.
    %fit = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %fit[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %w64 = arith.constant 64 : i64
    %h48 = arith.constant 48 : i64
    %w1280 = arith.constant 1280 : i64
    %h800 = arith.constant 800 : i64
    %r1 = llvm.call @scale_fit(%w64, %h48, %w1280, %h800, %fit) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %fw1 = llvm.load %fit : !llvm.ptr -> i64
    %fh1 = llvm.load %p1 : !llvm.ptr -> i64
    %w1067 = arith.constant 1067 : i64
    %b1 = func.call @t_expect_eq(%a4, %r1, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @t_expect_eq(%b1, %fw1, %w1067, %c9) : (i64, i64, i64, i64) -> i64
    %b3 = func.call @t_expect_eq(%b2, %fh1, %h800, %c9) : (i64, i64, i64, i64) -> i64
    %w100 = arith.constant 100 : i64
    %h10 = arith.constant 10 : i64
    %w50 = arith.constant 50 : i64
    %r2 = llvm.call @scale_fit(%w100, %h10, %w50, %w50, %fit) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %fw2 = llvm.load %fit : !llvm.ptr -> i64
    %fh2 = llvm.load %p1 : !llvm.ptr -> i64
    %c10 = arith.constant 10 : i64
    %b4 = func.call @t_expect_eq(%b3, %fw2, %w50, %c10) : (i64, i64, i64, i64) -> i64
    %b5 = func.call @t_expect_eq(%b4, %fh2, %c5, %c10) : (i64, i64, i64, i64) -> i64
    %cm1 = arith.constant -1 : i64
    %r3 = llvm.call @scale_fit(%c0, %h10, %w50, %w50, %fit) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %b6 = func.call @t_expect_eq(%b5, %r3, %cm1, %c11) : (i64, i64, i64, i64) -> i64
    return %b6 : i64
  }

  // Destination rows [y0, y1) of src (sw x sh) scaled to dw x dh into dst
  // through one streaming scaler; 1 when its source rows lie in [a, b).
  func.func private @stream(%src: !llvm.ptr, %sw: i64, %sh: i64, %dst: !llvm.ptr, %dw: i64, %dh: i64,
                            %y0: i64, %y1: i64, %a: i64, %b: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %some = arith.cmpi slt, %y0, %y1 : i64
    %r = scf.if %some -> (i1) {
      %c4_row = arith.constant 4 : i64
      %row_bytes = arith.muli %dw, %c4_row : i64
      %st = llvm.call @scale_area_new(%dst, %row_bytes, %sw, %sh, %dw, %dh, %y0, %y1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %need = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %rows = llvm.call @scale_area_need(%st, %need) : (!llvm.ptr, !llvm.ptr) -> i64
      %p1 = llvm.getelementptr %need[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %first = llvm.load %need : !llvm.ptr -> i64
      %end = llvm.load %p1 : !llvm.ptr -> i64
      scf.for %sy = %first to %end step %c1 : i64 {
        %off = arith.muli %sy, %sw : i64
        %row = llvm.getelementptr %src[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.call @scale_area_push(%st, %row) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      llvm.call @scale_area_free(%st) : (!llvm.ptr) -> ()
      %lo = arith.cmpi sge, %first, %a : i64
      %hi = arith.cmpi sle, %end, %b : i64
      %n = arith.subi %y1, %y0 : i64
      %cnt = arith.cmpi eq, %rows, %n : i64
      %in = arith.andi %lo, %hi : i1
      %ok = arith.andi %in, %cnt : i1
      scf.yield %ok : i1
    } else {
      scf.yield %true : i1
    }
    return %r : i1
  }

  // src split at source row s: [0, s) and [s, sh) each make the
  // destination rows they determine alone, the rows between come from a
  // third scaler; the result must equal scale_area's.  Codes k, k + 1.
  func.func private @split(%acc: i64, %src: !llvm.ptr, %sw: i64, %sh: i64, %dw: i64, %dh: i64, %s: i64,
                           %want: !llvm.ptr, %got: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %z = arith.constant 0 : i8
    %dn = arith.muli %dw, %dh : i64
    %bytes = arith.muli %dn, %c4 : i64
    %m = llvm.call @memset(%got, %z, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %ra = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %rb = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %x1 = llvm.call @scale_area_rows(%sh, %dh, %c0, %s, %ra) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %x2 = llvm.call @scale_area_rows(%sh, %dh, %s, %sh, %rb) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %pa1 = llvm.getelementptr %ra[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %pb1 = llvm.getelementptr %rb[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %a0 = llvm.load %ra : !llvm.ptr -> i64
    %a1 = llvm.load %pa1 : !llvm.ptr -> i64
    %b0 = llvm.load %rb : !llvm.ptr -> i64
    %b1 = llvm.load %pb1 : !llvm.ptr -> i64
    // [0, s) determines rows from 0, [s, sh) rows up to dh.
    %e0 = arith.cmpi eq, %a0, %c0 : i64
    %e1 = arith.cmpi eq, %b1, %dh : i64
    %ends = arith.andi %e0, %e1 : i1
    %o1 = func.call @stream(%src, %sw, %sh, %got, %dw, %dh, %a0, %a1, %c0, %s) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    %o2 = func.call @stream(%src, %sw, %sh, %got, %dw, %dh, %b0, %b1, %s, %sh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    %gl = arith.maxsi %a1, %c0 : i64
    %o3 = func.call @stream(%src, %sw, %sh, %got, %dw, %dh, %gl, %b0, %c0, %sh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    %ok1 = arith.andi %o1, %o2 : i1
    %ok2 = arith.andi %ok1, %o3 : i1
    %ok = arith.andi %ok2, %ends : i1
    %r1 = func.call @t_expect(%acc, %ok, %k) : (i64, i1, i64) -> i64
    %same = func.call @t_memeq(%got, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k1 = arith.addi %k, %c1 : i64
    %r2 = func.call @t_expect(%r1, %same, %k1) : (i64, i1, i64) -> i64
    return %r2 : i64
  }

  // One source image (pseudo-random words) to dw x dh, split at every row.
  func.func private @stream_case(%acc: i64, %sw: i64, %sh: i64, %dw: i64, %dh: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %mul = arith.constant 2654435761 : i64
    %sn = arith.muli %sw, %sh : i64
    %sb = arith.muli %sn, %c4 : i64
    %dn = arith.muli %dw, %dh : i64
    %db = arith.muli %dn, %c4 : i64
    %src = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    %got = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %sn step %c1 : i64 {
      %v = arith.muli %i, %mul : i64
      %v32 = arith.trunci %v : i64 to i32
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v32, %p : i32, !llvm.ptr
    }
    %c4_row = arith.constant 4 : i64
    %row_bytes = arith.muli %dw, %c4_row : i64
    %n = llvm.call @scale_area(%src, %sw, %sh, %want, %row_bytes, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%acc, %n, %dn, %k) : (i64, i64, i64, i64) -> i64
    %sh1 = arith.addi %sh, %c1 : i64
    %r = scf.for %s = %c0 to %sh1 step %c1 iter_args(%a = %a0) -> (i64) : i64 {
      %x = func.call @split(%a, %src, %sw, %sh, %dw, %dh, %s, %want, %got, %k) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%got) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_scale_stream() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %k3 = arith.constant 3 : i64
    %k5 = arith.constant 5 : i64
    %w37 = arith.constant 37 : i64
    %h23 = arith.constant 23 : i64
    %w11 = arith.constant 11 : i64
    %h29 = arith.constant 29 : i64
    %w50 = arith.constant 50 : i64
    %h7 = arith.constant 7 : i64
    %w5 = arith.constant 5 : i64
    %h60 = arith.constant 60 : i64
    %r1 = func.call @stream_case(%c0, %w37, %h23, %w11, %h29, %k1) : (i64, i64, i64, i64, i64, i64) -> i64
    %r2 = func.call @stream_case(%r1, %w37, %h23, %w50, %h7, %k3) : (i64, i64, i64, i64, i64, i64) -> i64
    %r3 = func.call @stream_case(%r2, %w5, %h7, %w37, %h60, %k5) : (i64, i64, i64, i64, i64, i64) -> i64
    return %r3 : i64
  }

  func.func @test_scale_stride() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %sw = arith.constant 37 : i64
    %sh = arith.constant 23 : i64
    %dw = arith.constant 11 : i64
    %dh = arith.constant 29 : i64
    %mul = arith.constant 2654435761 : i64
    %sentinel = arith.constant 1515870810 : i32
    %sn = arith.muli %sw, %sh : i64
    %sb = arith.muli %sn, %c4 : i64
    %dn = arith.muli %dw, %dh : i64
    %db = arith.muli %dn, %c4 : i64
    // The surface: dw + 3 words wide, dh + 2 rows; the rectangle at (2, 1).
    %fw = arith.addi %dw, %c3 : i64
    %fh = arith.addi %dh, %c2 : i64
    %fn = arith.muli %fw, %fh : i64
    %fb = arith.muli %fn, %c4 : i64
    %stride = arith.muli %fw, %c4 : i64
    %src = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    %surf = llvm.call @alloc(%fb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %sn step %c1 : i64 {
      %v = arith.muli %i, %mul : i64
      %v32 = arith.trunci %v : i64 to i32
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v32, %p : i32, !llvm.ptr
    }
    scf.for %i = %c0 to %fn step %c1 : i64 {
      %p = llvm.getelementptr %surf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %sentinel, %p : i32, !llvm.ptr
    }
    %wb = arith.muli %dw, %c4 : i64
    %n1 = llvm.call @scale_area(%src, %sw, %sh, %want, %wb, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %o0 = arith.addi %fw, %c2 : i64
    %origin = llvm.getelementptr %surf[%o0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %n2 = llvm.call @scale_area(%src, %sw, %sh, %origin, %stride, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %n2, %dn, %c1) : (i64, i64, i64, i64) -> i64
    // Inside: the contiguous result; outside: the sentinel.
    %bad = scf.for %y = %c0 to %fh step %c1 iter_args(%nb = %c0) -> (i64) : i64 {
      %r = scf.for %x = %c0 to %fw step %c1 iter_args(%nb2 = %nb) -> (i64) : i64 {
        %row = arith.muli %y, %fw : i64
        %i = arith.addi %row, %x : i64
        %p = llvm.getelementptr %surf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p : !llvm.ptr -> i32
        %ix = arith.cmpi sge, %x, %c2 : i64
        %xe = arith.addi %dw, %c2 : i64
        %ix2 = arith.cmpi slt, %x, %xe : i64
        %iy = arith.cmpi sge, %y, %c1 : i64
        %ye = arith.addi %dh, %c1 : i64
        %iy2 = arith.cmpi slt, %y, %ye : i64
        %a = arith.andi %ix, %ix2 : i1
        %b = arith.andi %iy, %iy2 : i1
        %in = arith.andi %a, %b : i1
        %wx = arith.subi %x, %c2 : i64
        %wy = arith.subi %y, %c1 : i64
        %wrow = arith.muli %wy, %dw : i64
        %wi0 = arith.addi %wrow, %wx : i64
        %wi = arith.select %in, %wi0, %c0 : i64
        %wp = llvm.getelementptr %want[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %wv = llvm.load %wp : !llvm.ptr -> i32
        %exp = arith.select %in, %wv, %sentinel : i32
        %ne = arith.cmpi ne, %v, %exp : i32
        %ne64 = arith.extui %ne : i1 to i64
        %nb3 = arith.addi %nb2, %ne64 : i64
        scf.yield %nb3 : i64
      }
      scf.yield %r : i64
    }
    %a1 = func.call @t_expect_eq(%a0, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %n1, %dn, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%surf) : (!llvm.ptr) -> ()
    return %a2 : i64
  }
}
