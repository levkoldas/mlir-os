// MPEG-1 video signal kernels (ISO/IEC 11172-2:1993 2.4.4; used by
// media/codec/mpeg1mb.mlir): the 8x8 inverse DCT with reconstruction and
// half-pel motion-compensated prediction, all in vector registers.
//
// Inverse DCT (2.4.4.1 / Annex A):
//   f(y, x) = sum_{v,u} C(v, y) C(u, x) F(v, u),
//   C(k, n) = c(k) / 2 cos((2n + 1) k pi / 16), c(0) = 1/sqrt 2, c(k>0) = 1
// computed separably as two 8x8 matrix products in single precision with
// vector<8xf32> rows: pass 1 forms T = C^T F one output row at a time as
// eight scalar-times-row fused multiply-adds per non-zero input row (rows
// whose coefficients are all zero are skipped by the caller's row mask);
// pass 2 forms f = T C as eight broadcast-times-row FMAs per output row.
// Each output is the exact transform plus at most a few f32 ulps, so the
// rounded result is the reference transform's (the double-precision
// IDCT of IEEE Std 1180-1990) except where it lies within ~1e-4 of a
// half-integer; that is orders of magnitude inside 1180's limits (peak
// error 1, mean square error 0.06 per pixel, 0.02 overall), which the
// fixed-point fast transforms (Loeffler et al. 1989, Arai-Agui-Nakajima
// 1988) meet only with tuned 13-bit constants.  Results round to nearest
// (ties to even, by adding and subtracting 1.5 * 2^23).  A block whose
// only coefficient is the DC term reconstructs as (F00 + 4) >> 3 without
// a transform (F00 / 8 is never a tie: intra DC is a multiple of 8,
// non-intra values are odd).  Cost: <= 64 + 64 vector FMAs per block.
//
//   m1v_idct(blk, rows, dconly, dst, stride, add): blk holds 64 i32
//   coefficients in natural order (overwritten as scratch); bit r of rows
//   is set when row r may be non-zero.  The 8x8 result is stored at dst
//   clamped to [0, 255] (intra), or added to the prediction there and
//   clamped (add != 0; adding first and clamping once equals 1180's
//   [-256, 255] clamp followed by the sum's clamp since predictions lie
//   in [0, 255]).
//
// Motion-compensated prediction (2.4.4.2, 2.4.4.3): a block at (x, y)
// with a vector (vx, vy) in half-pels reads the reference at
// (x + (vx >> 1), y + (vy >> 1)) with half-pel flags hx = vx & 1,
// hy = vy & 1 and predicts p = (A + B + C + D + 2) >> 2 from the four
// samples A = s[r][c], B = s[r][c + hx], C = s[r + hy][c],
// D = s[r + hy][c + hx]: with no half-pel step that is A, with one it is
// the rounded two-sample mean (A + B + 1) >> 1 and with two the rounded
// four-sample mean the standard specifies (its "//" rounds halves away
// from zero; samples are non-negative), branch-free.  Bidirectional
// prediction (B pictures) averages the forward and backward predictions
// as (p_f + p_b + 1) >> 1: the second prediction is formed with avg = 1,
// which folds it into the first already stored at the destination.
// Rows are vector<16xi8> (luma) or vector<8xi8> (chroma) widened to i16.
//   m1v_mc(patch, ref, stride, w, h, x, y, n, vx, vy, dst, avg)
// predicts the n x n block (n = 16 or 8) at (x, y) of a w x h plane into
// dst + y * stride + x.  The standard forbids vectors that reach outside
// the reference picture; for those (only damaged or non-conforming
// streams) the n+1 x n+1 source window is first gathered into patch with
// coordinates clamped to the picture, which is the edge extension the
// common decoders apply, so no read leaves the reference plane.
// Cost O(n^2) per block.
module {
  // C(k, n) at [k * 8 + n] (f32).
  llvm.mlir.global internal constant @m1_idct_c(dense<[0.3535533845424652, 0.3535533845424652, 0.3535533845424652, 0.3535533845424652, 0.3535533845424652, 0.3535533845424652, 0.3535533845424652, 0.3535533845424652, 0.49039262533187866, 0.41573479771614075, 0.27778512239456177, 0.09754516184329987, -0.09754516184329987, -0.27778512239456177, -0.41573479771614075, -0.49039262533187866, 0.4619397521018982, 0.19134171307086945, -0.19134171307086945, -0.4619397521018982, -0.4619397521018982, -0.19134171307086945, 0.19134171307086945, 0.4619397521018982, 0.41573479771614075, -0.09754516184329987, -0.49039262533187866, -0.27778512239456177, 0.27778512239456177, 0.49039262533187866, 0.09754516184329987, -0.41573479771614075, 0.3535533845424652, -0.3535533845424652, -0.3535533845424652, 0.3535533845424652, 0.3535533845424652, -0.3535533845424652, -0.3535533845424652, 0.3535533845424652, 0.27778512239456177, -0.49039262533187866, 0.09754516184329987, 0.41573479771614075, -0.41573479771614075, -0.09754516184329987, 0.49039262533187866, -0.27778512239456177, 0.19134171307086945, -0.4619397521018982, 0.4619397521018982, -0.19134171307086945, -0.19134171307086945, 0.4619397521018982, -0.4619397521018982, 0.19134171307086945, 0.09754516184329987, -0.27778512239456177, 0.41573479771614075, -0.49039262533187866, 0.49039262533187866, -0.41573479771614075, 0.27778512239456177, -0.09754516184329987]> : tensor<64xf32>) {alignment = 32 : i64} : !llvm.array<64 x f32>

  func.func @m1v_idct(%blk: !llvm.ptr, %rows: i64, %dconly: i1, %dst: !llvm.ptr, %ds: i64, %add: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %i4 = arith.constant 4 : i32
    %i3 = arith.constant 3 : i32
    %e8 = arith.constant 8 : i64
    %c0i = arith.constant 0 : i64
    %zi8 = arith.constant 0 : i8
    %zi32 = arith.constant 0 : i32
    %zf = arith.constant 0.0 : f32
    %vlo = arith.constant dense<0> : vector<8xi32>
    %vhi = arith.constant dense<255> : vector<8xi32>
    %dv = layout.view %dst sizes(%e8, %e8) strides(%ds, %one) : memref<?x?xi8, strided<[?, 1]>>
    scf.if %dconly {
      %d0 = llvm.load %blk : !llvm.ptr -> i32
      %d1 = arith.addi %d0, %i4 : i32
      %d2 = arith.shrsi %d1, %i3 : i32
      %res = vector.broadcast %d2 : i32 to vector<8xi32>
      scf.for %r = %c0 to %c8 step %c1 {
        %v = scf.if %add -> (vector<8xi32>) {
          %p8 = vector.transfer_read %dv[%r, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
          %p32 = arith.extui %p8 : vector<8xi8> to vector<8xi32>
          %s = arith.addi %p32, %res : vector<8xi32>
          scf.yield %s : vector<8xi32>
        } else {
          scf.yield %res : vector<8xi32>
        }
        %lo = arith.maxsi %v, %vlo : vector<8xi32>
        %cl = arith.minsi %lo, %vhi : vector<8xi32>
        %b = arith.trunci %cl : vector<8xi32> to vector<8xi8>
        vector.transfer_write %b, %dv[%r, %c0] {in_bounds = [true]} : vector<8xi8>, memref<?x?xi8, strided<[?, 1]>>
      }
    } else {
      %cp = llvm.mlir.addressof @m1_idct_c : !llvm.ptr
      %cv = layout.view %cp sizes(%e8, %e8) strides(%e8, %one) : memref<?x?xf32, strided<[?, 1]>>
      %bi = layout.view %blk sizes(%e8, %e8) strides(%e8, %one) : memref<?x?xi32, strided<[?, 1]>>
      %bf = layout.view %blk sizes(%e8, %e8) strides(%e8, %one) : memref<?x?xf32, strided<[?, 1]>>
      %z = arith.constant dense<0.0> : vector<8xf32>
      // Pass 1: T[n] = sum_k C(k, n) F[k] over the rows k that may be non-zero.
      %t:8 = scf.for %k = %c0 to %c8 step %c1 iter_args(%t0 = %z, %t1 = %z, %t2 = %z, %t3 = %z, %t4 = %z, %t5 = %z, %t6 = %z, %t7 = %z)
          -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {
        %k64 = arith.index_cast %k : index to i64
        %bit = arith.shrui %rows, %k64 : i64
        %b1 = arith.andi %bit, %one : i64
        %nz = arith.cmpi ne, %b1, %c0i : i64
        %o:8 = scf.if %nz -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {
          %xi = vector.transfer_read %bi[%k, %c0], %zi32 {in_bounds = [true]} : memref<?x?xi32, strided<[?, 1]>>, vector<8xi32>
          %x = arith.sitofp %xi : vector<8xi32> to vector<8xf32>
          %ck = vector.transfer_read %cv[%k, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
          %a0 = vector.extract %ck[0] : f32 from vector<8xf32>
          %a1 = vector.extract %ck[1] : f32 from vector<8xf32>
          %a2 = vector.extract %ck[2] : f32 from vector<8xf32>
          %a3 = vector.extract %ck[3] : f32 from vector<8xf32>
          %a4 = vector.extract %ck[4] : f32 from vector<8xf32>
          %a5 = vector.extract %ck[5] : f32 from vector<8xf32>
          %a6 = vector.extract %ck[6] : f32 from vector<8xf32>
          %a7 = vector.extract %ck[7] : f32 from vector<8xf32>
          %w0 = vector.broadcast %a0 : f32 to vector<8xf32>
          %w1 = vector.broadcast %a1 : f32 to vector<8xf32>
          %w2 = vector.broadcast %a2 : f32 to vector<8xf32>
          %w3 = vector.broadcast %a3 : f32 to vector<8xf32>
          %w4 = vector.broadcast %a4 : f32 to vector<8xf32>
          %w5 = vector.broadcast %a5 : f32 to vector<8xf32>
          %w6 = vector.broadcast %a6 : f32 to vector<8xf32>
          %w7 = vector.broadcast %a7 : f32 to vector<8xf32>
          %u0 = vector.fma %w0, %x, %t0 : vector<8xf32>
          %u1 = vector.fma %w1, %x, %t1 : vector<8xf32>
          %u2 = vector.fma %w2, %x, %t2 : vector<8xf32>
          %u3 = vector.fma %w3, %x, %t3 : vector<8xf32>
          %u4 = vector.fma %w4, %x, %t4 : vector<8xf32>
          %u5 = vector.fma %w5, %x, %t5 : vector<8xf32>
          %u6 = vector.fma %w6, %x, %t6 : vector<8xf32>
          %u7 = vector.fma %w7, %x, %t7 : vector<8xf32>
          scf.yield %u0, %u1, %u2, %u3, %u4, %u5, %u6, %u7 : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
        } else {
          scf.yield %t0, %t1, %t2, %t3, %t4, %t5, %t6, %t7 : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
        }
        scf.yield %o#0, %o#1, %o#2, %o#3, %o#4, %o#5, %o#6, %o#7 : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
      }
      // T replaces the coefficients (as f32 rows).
      %i0 = arith.constant 0 : index
      %i1 = arith.constant 1 : index
      %i2 = arith.constant 2 : index
      %i3x = arith.constant 3 : index
      %i4x = arith.constant 4 : index
      %i5 = arith.constant 5 : index
      %i6 = arith.constant 6 : index
      %i7 = arith.constant 7 : index
      vector.transfer_write %t#0, %bf[%i0, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      vector.transfer_write %t#1, %bf[%i1, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      vector.transfer_write %t#2, %bf[%i2, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      vector.transfer_write %t#3, %bf[%i3x, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      vector.transfer_write %t#4, %bf[%i4x, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      vector.transfer_write %t#5, %bf[%i5, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      vector.transfer_write %t#6, %bf[%i6, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      vector.transfer_write %t#7, %bf[%i7, %c0] {in_bounds = [true]} : vector<8xf32>, memref<?x?xf32, strided<[?, 1]>>
      %k0 = vector.transfer_read %cv[%i0, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %k1 = vector.transfer_read %cv[%i1, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %k2 = vector.transfer_read %cv[%i2, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %k3 = vector.transfer_read %cv[%i3x, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %k4 = vector.transfer_read %cv[%i4x, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %k5 = vector.transfer_read %cv[%i5, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %k6 = vector.transfer_read %cv[%i6, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %k7 = vector.transfer_read %cv[%i7, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
      %magic = arith.constant dense<12582912.0> : vector<8xf32>
      // Pass 2: f[n] = sum_k T[n][k] C(k, .), rounded and reconstructed.
      scf.for %n = %c0 to %c8 step %c1 {
        %tn = vector.transfer_read %bf[%n, %c0], %zf {in_bounds = [true]} : memref<?x?xf32, strided<[?, 1]>>, vector<8xf32>
        %s0 = vector.extract %tn[0] : f32 from vector<8xf32>
        %s1 = vector.extract %tn[1] : f32 from vector<8xf32>
        %s2 = vector.extract %tn[2] : f32 from vector<8xf32>
        %s3 = vector.extract %tn[3] : f32 from vector<8xf32>
        %s4 = vector.extract %tn[4] : f32 from vector<8xf32>
        %s5 = vector.extract %tn[5] : f32 from vector<8xf32>
        %s6 = vector.extract %tn[6] : f32 from vector<8xf32>
        %s7 = vector.extract %tn[7] : f32 from vector<8xf32>
        %b0 = vector.broadcast %s0 : f32 to vector<8xf32>
        %b1 = vector.broadcast %s1 : f32 to vector<8xf32>
        %b2 = vector.broadcast %s2 : f32 to vector<8xf32>
        %b3 = vector.broadcast %s3 : f32 to vector<8xf32>
        %b4 = vector.broadcast %s4 : f32 to vector<8xf32>
        %b5 = vector.broadcast %s5 : f32 to vector<8xf32>
        %b6 = vector.broadcast %s6 : f32 to vector<8xf32>
        %b7 = vector.broadcast %s7 : f32 to vector<8xf32>
        %f0 = arith.mulf %b0, %k0 : vector<8xf32>
        %f1 = vector.fma %b1, %k1, %f0 : vector<8xf32>
        %f2 = vector.fma %b2, %k2, %f1 : vector<8xf32>
        %f3 = vector.fma %b3, %k3, %f2 : vector<8xf32>
        %f4 = vector.fma %b4, %k4, %f3 : vector<8xf32>
        %f5 = vector.fma %b5, %k5, %f4 : vector<8xf32>
        %f6 = vector.fma %b6, %k6, %f5 : vector<8xf32>
        %f7 = vector.fma %b7, %k7, %f6 : vector<8xf32>
        %r1 = arith.addf %f7, %magic : vector<8xf32>
        %r2 = arith.subf %r1, %magic : vector<8xf32>
        %ri = arith.fptosi %r2 : vector<8xf32> to vector<8xi32>
        %v = scf.if %add -> (vector<8xi32>) {
          %p8 = vector.transfer_read %dv[%n, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
          %p32 = arith.extui %p8 : vector<8xi8> to vector<8xi32>
          %s = arith.addi %p32, %ri : vector<8xi32>
          scf.yield %s : vector<8xi32>
        } else {
          scf.yield %ri : vector<8xi32>
        }
        %lo = arith.maxsi %v, %vlo : vector<8xi32>
        %cl = arith.minsi %lo, %vhi : vector<8xi32>
        %b = arith.trunci %cl : vector<8xi32> to vector<8xi8>
        vector.transfer_write %b, %dv[%n, %c0] {in_bounds = [true]} : vector<8xi8>, memref<?x?xi8, strided<[?, 1]>>
      }
    }
    return
  }

  // Predicts the 16x16 block at dst (row stride ds) from src (row stride
  // ss, the block's top-left integer sample) with half-pel flags hx, hy;
  // avg averages it with the prediction already at dst.
  func.func private @mc16(%dst: !llvm.ptr, %ds: i64, %src: !llvm.ptr, %ss: i64, %hx: i64, %hy: i64, %avg: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 16 : index
    %one = arith.constant 1 : i64
    %rows = arith.constant 17 : i64
    %zi8 = arith.constant 0 : i8
    %k1 = arith.constant dense<1> : vector<16xi16>
    %k2 = arith.constant dense<2> : vector<16xi16>
    %sv = layout.view %src sizes(%rows, %rows) strides(%ss, %one) : memref<?x?xi8, strided<[?, 1]>>
    %dv = layout.view %dst sizes(%rows, %rows) strides(%ds, %one) : memref<?x?xi8, strided<[?, 1]>>
    %hxi = arith.index_cast %hx : i64 to index
    %hyi = arith.index_cast %hy : i64 to index
    scf.for %r = %c0 to %cn step %c1 {
      %r2 = arith.addi %r, %hyi : index
      %a8 = vector.transfer_read %sv[%r, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<16xi8>
      %b8 = vector.transfer_read %sv[%r, %hxi], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<16xi8>
      %c8 = vector.transfer_read %sv[%r2, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<16xi8>
      %d8 = vector.transfer_read %sv[%r2, %hxi], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<16xi8>
      %a = arith.extui %a8 : vector<16xi8> to vector<16xi16>
      %b = arith.extui %b8 : vector<16xi8> to vector<16xi16>
      %c = arith.extui %c8 : vector<16xi8> to vector<16xi16>
      %d = arith.extui %d8 : vector<16xi8> to vector<16xi16>
      %ab = arith.addi %a, %b : vector<16xi16>
      %cd = arith.addi %c, %d : vector<16xi16>
      %s = arith.addi %ab, %cd : vector<16xi16>
      %s2 = arith.addi %s, %k2 : vector<16xi16>
      %p = arith.shrui %s2, %k2 : vector<16xi16>
      %q = scf.if %avg -> (vector<16xi16>) {
        %o8 = vector.transfer_read %dv[%r, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<16xi8>
        %o = arith.extui %o8 : vector<16xi8> to vector<16xi16>
        %po = arith.addi %p, %o : vector<16xi16>
        %po1 = arith.addi %po, %k1 : vector<16xi16>
        %m = arith.shrui %po1, %k1 : vector<16xi16>
        scf.yield %m : vector<16xi16>
      } else {
        scf.yield %p : vector<16xi16>
      }
      %out = arith.trunci %q : vector<16xi16> to vector<16xi8>
      vector.transfer_write %out, %dv[%r, %c0] {in_bounds = [true]} : vector<16xi8>, memref<?x?xi8, strided<[?, 1]>>
    }
    return
  }

  // Predicts the 8x8 block at dst (row stride ds) from src (row stride
  // ss, the block's top-left integer sample) with half-pel flags hx, hy;
  // avg averages it with the prediction already at dst.
  func.func private @mc8(%dst: !llvm.ptr, %ds: i64, %src: !llvm.ptr, %ss: i64, %hx: i64, %hy: i64, %avg: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %rows = arith.constant 9 : i64
    %zi8 = arith.constant 0 : i8
    %k1 = arith.constant dense<1> : vector<8xi16>
    %k2 = arith.constant dense<2> : vector<8xi16>
    %sv = layout.view %src sizes(%rows, %rows) strides(%ss, %one) : memref<?x?xi8, strided<[?, 1]>>
    %dv = layout.view %dst sizes(%rows, %rows) strides(%ds, %one) : memref<?x?xi8, strided<[?, 1]>>
    %hxi = arith.index_cast %hx : i64 to index
    %hyi = arith.index_cast %hy : i64 to index
    scf.for %r = %c0 to %cn step %c1 {
      %r2 = arith.addi %r, %hyi : index
      %a8 = vector.transfer_read %sv[%r, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
      %b8 = vector.transfer_read %sv[%r, %hxi], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
      %c8 = vector.transfer_read %sv[%r2, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
      %d8 = vector.transfer_read %sv[%r2, %hxi], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
      %a = arith.extui %a8 : vector<8xi8> to vector<8xi16>
      %b = arith.extui %b8 : vector<8xi8> to vector<8xi16>
      %c = arith.extui %c8 : vector<8xi8> to vector<8xi16>
      %d = arith.extui %d8 : vector<8xi8> to vector<8xi16>
      %ab = arith.addi %a, %b : vector<8xi16>
      %cd = arith.addi %c, %d : vector<8xi16>
      %s = arith.addi %ab, %cd : vector<8xi16>
      %s2 = arith.addi %s, %k2 : vector<8xi16>
      %p = arith.shrui %s2, %k2 : vector<8xi16>
      %q = scf.if %avg -> (vector<8xi16>) {
        %o8 = vector.transfer_read %dv[%r, %c0], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
        %o = arith.extui %o8 : vector<8xi8> to vector<8xi16>
        %po = arith.addi %p, %o : vector<8xi16>
        %po1 = arith.addi %po, %k1 : vector<8xi16>
        %m = arith.shrui %po1, %k1 : vector<8xi16>
        scf.yield %m : vector<8xi16>
      } else {
        scf.yield %p : vector<8xi16>
      }
      %out = arith.trunci %q : vector<8xi16> to vector<8xi8>
      vector.transfer_write %out, %dv[%r, %c0] {in_bounds = [true]} : vector<8xi8>, memref<?x?xi8, strided<[?, 1]>>
    }
    return
  }

  func.func private @clampi(%v: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %a = arith.maxsi %v, %c0 : i64
    %b = arith.minsi %a, %hi : i64
    return %b : i64
  }

  func.func @m1v_mc(%patch: !llvm.ptr, %ref: !llvm.ptr, %rs: i64, %pw: i64, %ph: i64, %x: i64, %y: i64, %n: i64,
                    %vx: i64, %vy: i64, %dst: !llvm.ptr, %avg: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %fx = arith.shrsi %vx, %c1 : i64
    %fy = arith.shrsi %vy, %c1 : i64
    %hx = arith.andi %vx, %c1 : i64
    %hy = arith.andi %vy, %c1 : i64
    %x0 = arith.addi %x, %fx : i64
    %y0 = arith.addi %y, %fy : i64
    %xn = arith.addi %x0, %n : i64
    %xe = arith.addi %xn, %hx : i64
    %yn = arith.addi %y0, %n : i64
    %ye = arith.addi %yn, %hy : i64
    %g0 = arith.cmpi sge, %x0, %c0 : i64
    %g1 = arith.cmpi sge, %y0, %c0 : i64
    %g2 = arith.cmpi sle, %xe, %pw : i64
    %g3 = arith.cmpi sle, %ye, %ph : i64
    %g01 = arith.andi %g0, %g1 : i1
    %g23 = arith.andi %g2, %g3 : i1
    %inb = arith.andi %g01, %g23 : i1
    %src:2 = scf.if %inb -> (!llvm.ptr, i64) {
      %row = arith.muli %y0, %rs : i64
      %o = arith.addi %row, %x0 : i64
      %p = llvm.getelementptr %ref[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %p, %rs : !llvm.ptr, i64
    } else {
      %n1 = arith.addi %n, %c1 : i64
      %wm = arith.subi %pw, %c1 : i64
      %hm = arith.subi %ph, %c1 : i64
      scf.for %r = %c0 to %n1 step %c1 : i64 {
        %yy0 = arith.addi %y0, %r : i64
        %yy = func.call @clampi(%yy0, %hm) : (i64, i64) -> i64
        %rowo = arith.muli %yy, %rs : i64
        %po = arith.muli %r, %c17 : i64
        scf.for %c = %c0 to %n1 step %c1 : i64 {
          %xx0 = arith.addi %x0, %c : i64
          %xx = func.call @clampi(%xx0, %wm) : (i64, i64) -> i64
          %so = arith.addi %rowo, %xx : i64
          %sp = llvm.getelementptr %ref[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %sp : !llvm.ptr -> i8
          %pi = arith.addi %po, %c : i64
          %pp = llvm.getelementptr %patch[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %v, %pp : i8, !llvm.ptr
        }
      }
      scf.yield %patch, %c17 : !llvm.ptr, i64
    }
    %drow = arith.muli %y, %rs : i64
    %doff = arith.addi %drow, %x : i64
    %dp = llvm.getelementptr %dst[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %big = arith.cmpi eq, %n, %c16 : i64
    scf.if %big {
      func.call @mc16(%dp, %rs, %src#0, %src#1, %hx, %hy, %avg) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1) -> ()
    } else {
      func.call @mc8(%dp, %rs, %src#0, %src#1, %hx, %hy, %avg) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1) -> ()
    }
    return
  }
}
