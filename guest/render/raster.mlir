// Triangle setup and anti-aliased edge evaluation for canvas_fill_triangle
// (render/canvas.mlir).
//
// Edge functions (J. Pineda, "A Parallel Algorithm for Polygon
// Rasterization", SIGGRAPH 1988) in homogeneous form (J. Blinn, "Calculating
// Screen Coverage", IEEE CG&A 1996; M. Olano, T. Greer, "Triangle Scan
// Conversion using 2D Homogeneous Coordinates", Graphics Hardware 1997):
// with vertices v_i = (2 x_i, 2 y_i, 1) in half-pixel units,
//   - twice the signed area (times 4) is det[v0; v1; v2] (mat3_det);
//   - edge i, from v_i to v_(i+1 mod 3), is the line l_i = v_i x v_(i+1)
//     (vec3_cross): E_i(p) = l_i . (p_x, p_y, 1) = A_i p_x + B_i p_y + C_i,
//     which equals det[v_i; v_(i+1); p], so E_i is positive inside exactly
//     when the determinant is; a negative determinant negates every l_i.
// The rows (A_i, B_i, C_i, L_i), L_i = |(A_i, B_i)| * 256 = isqrt((A_i^2 +
// B_i^2) << 16), and a padding row (0, 0, 1, 1) form a 4x4 matrix that
// mat4_transpose turns into the per-coefficient vectors A, B, C, L of
// @tri_edges (guest/layout/raster.mlir): the three edges are then evaluated
// at once in the lanes of vector<4xi64>.
//
// Coverage of a pixel is the minimum over the edges of the one-pixel
// box-filter ramp of the signed distance d = E / |(A, B)| at the pixel
// centre p = (2 px + 1, 2 py + 1):
//   clamp(E * 32768 / L + 128, 0, 255)   (truncating division)
// which is 255 from d >= 1/2 pixel and 0 from d <= -1/2 pixel; the padding
// lane is always 255.  A pixel inside every edge's band or outside one of
// them takes its coverage from one vector compare, without dividing; the
// ramp formula gives the same 255 / 0 there.  Coordinates are signed pixel-corner coordinates
// within +-16384, so every product fits in i64.
//
//   rast_tri_setup(e, x0, y0, x1, y1, x2, y2) -> det[v0; v1; v2] (4 times
//       twice the signed area); 0 for a degenerate triangle, when e is left
//       untouched
//   rast_tri_coverage(e, px, py) -> coverage 0..255 of pixel (px, py)
// Setup is O(1); coverage is O(1) per pixel; no allocation.
module {
  func.func private @mat3_det(!llvm.ptr) -> i64
  func.func private @mat4_transpose(!llvm.ptr)
  func.func private @vec3_cross(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @isqrt(i64) -> i64

  // Row r of the 4x4 matrix at m (row-major i64): edge v_a x v_b, negated
  // when neg, and its length word.
  func.func private @edge_row(%m: !llvm.ptr, %r: i64, %va: !llvm.ptr, %vb: !llvm.ptr, %neg: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %row = arith.muli %r, %c4 : i64
    %l = llvm.getelementptr %m[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    func.call @vec3_cross(%va, %vb, %l) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    scf.for %k = %c0 to %c3 step %c1 : i64 {
      %p = llvm.getelementptr %l[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %nv = arith.subi %c0, %v : i64
      %s = arith.select %neg, %nv, %v : i64
      llvm.store %s, %p : i64, !llvm.ptr
    }
    %a = llvm.load %l : !llvm.ptr -> i64
    %bp = llvm.getelementptr %l[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %b = llvm.load %bp : !llvm.ptr -> i64
    %aa = arith.muli %a, %a : i64
    %bb = arith.muli %b, %b : i64
    %q = arith.addi %aa, %bb : i64
    %q16 = arith.shli %q, %c16 : i64
    %len = func.call @isqrt(%q16) : (i64) -> i64
    %lp = llvm.getelementptr %l[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %len, %lp : i64, !llvm.ptr
    return
  }

  // Homogeneous half-pixel vertex (2x, 2y, 1) at v.
  func.func private @vertex(%v: !llvm.ptr, %x: i64, %y: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %x2 = arith.muli %x, %c2 : i64
    %y2 = arith.muli %y, %c2 : i64
    %p1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x2, %v : i64, !llvm.ptr
    llvm.store %y2, %p1 : i64, !llvm.ptr
    llvm.store %c1, %p2 : i64, !llvm.ptr
    return
  }

  func.func @rast_tri_setup(%e: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %x2: i64, %y2: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    // The vertex matrix: rows v0, v1, v2 (contiguous, 3 x i64 each).
    %vm = llvm.alloca %c1 x !llvm.array<9 x i64> : (i64) -> !llvm.ptr
    %v1 = llvm.getelementptr %vm[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %v2 = llvm.getelementptr %vm[6] : (!llvm.ptr) -> !llvm.ptr, i64
    func.call @vertex(%vm, %x0, %y0) : (!llvm.ptr, i64, i64) -> ()
    func.call @vertex(%v1, %x1, %y1) : (!llvm.ptr, i64, i64) -> ()
    func.call @vertex(%v2, %x2, %y2) : (!llvm.ptr, i64, i64) -> ()
    %det = func.call @mat3_det(%vm) : (!llvm.ptr) -> i64
    %flat = arith.cmpi eq, %det, %c0 : i64
    scf.if %flat {
    } else {
      %neg = arith.cmpi slt, %det, %c0 : i64
      func.call @edge_row(%e, %c0, %vm, %v1, %neg) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1) -> ()
      func.call @edge_row(%e, %c1, %v1, %v2, %neg) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1) -> ()
      func.call @edge_row(%e, %c2, %v2, %vm, %neg) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1) -> ()
      %p12 = llvm.getelementptr %e[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p13 = llvm.getelementptr %e[13] : (!llvm.ptr) -> !llvm.ptr, i64
      %p14 = llvm.getelementptr %e[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p15 = llvm.getelementptr %e[%c15] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p12 : i64, !llvm.ptr
      llvm.store %c0, %p13 : i64, !llvm.ptr
      llvm.store %c1, %p14 : i64, !llvm.ptr
      llvm.store %c1, %p15 : i64, !llvm.ptr
      func.call @mat4_transpose(%e) : (!llvm.ptr) -> ()
    }
    return %det : i64
  }

  func.func @rast_tri_coverage(%e: !llvm.ptr, %px: i64, %py: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %k256 = arith.constant dense<256> : vector<4xi64>
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %k = arith.constant dense<32768> : vector<4xi64>
    %half = arith.constant dense<128> : vector<4xi64>
    %zero = arith.constant dense<0> : vector<4xi64>
    %full = arith.constant dense<255> : vector<4xi64>
    %pa = layout.addr %e, @tri_edges::@a : !llvm.ptr
    %pb = layout.addr %e, @tri_edges::@b : !llvm.ptr
    %pc = layout.addr %e, @tri_edges::@c : !llvm.ptr
    %pl = layout.addr %e, @tri_edges::@len : !llvm.ptr
    %a = llvm.load %pa {alignment = 8 : i64} : !llvm.ptr -> vector<4xi64>
    %b = llvm.load %pb {alignment = 8 : i64} : !llvm.ptr -> vector<4xi64>
    %c = llvm.load %pc {alignment = 8 : i64} : !llvm.ptr -> vector<4xi64>
    %l = llvm.load %pl {alignment = 8 : i64} : !llvm.ptr -> vector<4xi64>
    %x2 = arith.muli %px, %c2 : i64
    %y2 = arith.muli %py, %c2 : i64
    %xc = arith.addi %x2, %c1 : i64
    %yc = arith.addi %y2, %c1 : i64
    %xv = vector.broadcast %xc : i64 to vector<4xi64>
    %yv = vector.broadcast %yc : i64 to vector<4xi64>
    %ax = arith.muli %a, %xv : vector<4xi64>
    %by = arith.muli %b, %yv : vector<4xi64>
    %s = arith.addi %ax, %by : vector<4xi64>
    %ev = arith.addi %s, %c : vector<4xi64>
    // Inside every edge band (E * 256 >= L in all lanes): 255; outside
    // some edge (E * 256 <= -L): 0; only the band pays the divisions.
    %e256 = arith.muli %ev, %k256 : vector<4xi64>
    %nl = arith.subi %zero, %l : vector<4xi64>
    %in = arith.cmpi sge, %e256, %l : vector<4xi64>
    %out = arith.cmpi sle, %e256, %nl : vector<4xi64>
    %allin = vector.reduction <and>, %in : vector<4xi1> into i1
    %anyout = vector.reduction <or>, %out : vector<4xi1> into i1
    %cov = scf.if %allin -> (i64) {
      scf.yield %c255 : i64
    } else {
      %r = scf.if %anyout -> (i64) {
        scf.yield %c0 : i64
      } else {
        %ek = arith.muli %ev, %k : vector<4xi64>
        %d = arith.divsi %ek, %l : vector<4xi64>
        %v = arith.addi %d, %half : vector<4xi64>
        %v0 = arith.maxsi %v, %zero : vector<4xi64>
        %v1 = arith.minsi %v0, %full : vector<4xi64>
        %m = vector.reduction <minsi>, %v1 : vector<4xi64> into i64
        scf.yield %m : i64
      }
      scf.yield %r : i64
    }
    return %cov : i64
  }
}
