// Vector pixel kernels shared by the image codecs (spec 18.3, 21.6): the
// 8x8 integer inverse DCT, the "fancy" chroma upsampling rows and a byte
// swizzle.  Each runs 8 lanes per step on vector<8xi32> / vector<8xi16> /
// vector<32xi8> and is bit-exact with the scalar arithmetic it replaces.
//
// idct8x8_islow(coef, quant, out, stride)        (algo.block_transform
//     idct8x8_islow): dequantisation (64 i16 coefficients, natural order, by
//     64 i32 steps) and the separable inverse DCT of IJG libjpeg's
//     jidctint.c "islow" (Loeffler, Ligtenberg and Moschytz, "Practical fast
//     1-D DCT algorithms with 11 multiplications", ICASSP 1989: 12
//     multiplies per 1-D transform with 13-bit constants FIX(c) =
//     round(c 2^13), 2 extra fraction bits between the passes).  The column
//     pass runs on the 8 coefficient rows as vectors (lane = column), the
//     block is transposed with 24 two-input shuffles (three butterfly
//     stages of the recursive block transpose), the row pass runs the same
//     transform (lane = row), and a second transpose turns the results back
//     into rows: the scheme of libjpeg-turbo's jidctint-sse2/avx2.  Column
//     outputs are descaled by 11 bits, row outputs by 18, then +128 and
//     clamped to 0..255 (A.3.1).  Lanes are 32-bit: this is jidctint.c with
//     a 32-bit INT32, as IJG libjpeg on ILP32 targets.  It equals the
//     64-bit evaluation whenever no intermediate leaves i32, which holds
//     for every block whose dequantised coefficients are within +-1024 (the
//     largest gain of any intermediate is 61214 in either pass, so both
//     passes stay below 2^31) and for every block coded from 8-bit samples
//     (jidctint.c's design bound: the column outputs need
//     BITS_IN_JSAMPLE + PASS1_BITS + 3 = 13 bits and the row pass
//     BITS_IN_JSAMPLE + CONST_BITS + PASS1_BITS = 23 <= 26 bits).
//     Overflowing lanes wrap (defined), they never trap.  O(1): 2 x 8 vector
//     1-D transforms and 48 shuffles per block.
//
// Fancy upsampling (IJG libjpeg jdsample.c, the triangle filters; out-of-
// range neighbours replicate the edge sample, which yields libjpeg's
// special edge cases exactly).  cw input samples -> 2 cw output samples
// for the horizontal filters, cw for h1v2; out must hold that many bytes:
//   up_h2v1_row(in, cw, out)     out[2c] = (3 in[c] + in[c-1] + 1) >> 2,
//                                out[2c+1] = (3 in[c] + in[c+1] + 2) >> 2
//   up_h2v2_row(in0, in1, cw, out)  with s[c] = 3 in0[c] + in1[c] (in0 the
//                                nearer row, in1 the other neighbour):
//                                out[2c] = (3 s[c] + s[c-1] + 8) >> 4,
//                                out[2c+1] = (3 s[c] + s[c+1] + 7) >> 4
//   up_h1v2_row(in0, in1, cw, bias, out)
//                                out[c] = (3 in0[c] + in1[c] + bias) >> 2
//                                (bias 1 for the upper, 2 for the lower
//                                output row)
// Each processes 8 input samples per step (16-bit lanes; the previous and
// next 8-sample chunks supply the neighbours through shuffles), O(cw).
//
// swizzle_rgba_to_bgra(src, dst, n)              (algo.swizzle
//     rgba_to_bgra): exchanges bytes 0 and 2 of n 4-byte pixels, 8 pixels
//     (32 bytes) per vector.shuffle step; src may equal dst.  O(n).
module {
  //===-- 8x8 inverse DCT -------------------------------------------------===//

  // One 8-point 1-D inverse DCT on 8 lanes (jidctint.c), outputs descaled:
  // (x + bias) >> shift with bias = 2^(shift - 1).
  func.func private @idct8v(%z0: vector<8xi32>, %z1: vector<8xi32>, %z2: vector<8xi32>, %z3: vector<8xi32>,
                            %z4: vector<8xi32>, %z5: vector<8xi32>, %z6: vector<8xi32>, %z7: vector<8xi32>,
                            %bias: vector<8xi32>, %shift: vector<8xi32>)
      -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    %c13 = arith.constant dense<13> : vector<8xi32>
    %f0298 = arith.constant dense<2446> : vector<8xi32>
    %f0390 = arith.constant dense<3196> : vector<8xi32>
    %f0541 = arith.constant dense<4433> : vector<8xi32>
    %f0765 = arith.constant dense<6270> : vector<8xi32>
    %f0899 = arith.constant dense<7373> : vector<8xi32>
    %f1175 = arith.constant dense<9633> : vector<8xi32>
    %f1501 = arith.constant dense<12299> : vector<8xi32>
    %f1847 = arith.constant dense<15137> : vector<8xi32>
    %f1961 = arith.constant dense<16069> : vector<8xi32>
    %f2053 = arith.constant dense<16819> : vector<8xi32>
    %f2562 = arith.constant dense<20995> : vector<8xi32>
    %f3072 = arith.constant dense<25172> : vector<8xi32>
    // Even part.
    %s26 = arith.addi %z2, %z6 : vector<8xi32>
    %e1 = arith.muli %s26, %f0541 : vector<8xi32>
    %m6 = arith.muli %z6, %f1847 : vector<8xi32>
    %t2 = arith.subi %e1, %m6 : vector<8xi32>
    %m2 = arith.muli %z2, %f0765 : vector<8xi32>
    %t3 = arith.addi %e1, %m2 : vector<8xi32>
    %s04 = arith.addi %z0, %z4 : vector<8xi32>
    %d04 = arith.subi %z0, %z4 : vector<8xi32>
    %t0 = arith.shli %s04, %c13 : vector<8xi32>
    %t1 = arith.shli %d04, %c13 : vector<8xi32>
    %t10 = arith.addi %t0, %t3 : vector<8xi32>
    %t13 = arith.subi %t0, %t3 : vector<8xi32>
    %t11 = arith.addi %t1, %t2 : vector<8xi32>
    %t12 = arith.subi %t1, %t2 : vector<8xi32>
    // Odd part: tmp0..3 = z7, z5, z3, z1.
    %o1 = arith.addi %z7, %z1 : vector<8xi32>
    %o2 = arith.addi %z5, %z3 : vector<8xi32>
    %o3 = arith.addi %z7, %z3 : vector<8xi32>
    %o4 = arith.addi %z5, %z1 : vector<8xi32>
    %o34 = arith.addi %o3, %o4 : vector<8xi32>
    %o5 = arith.muli %o34, %f1175 : vector<8xi32>
    %a0 = arith.muli %z7, %f0298 : vector<8xi32>
    %a1 = arith.muli %z5, %f2053 : vector<8xi32>
    %a2 = arith.muli %z3, %f3072 : vector<8xi32>
    %a3 = arith.muli %z1, %f1501 : vector<8xi32>
    %q1 = arith.muli %o1, %f0899 : vector<8xi32>
    %q2 = arith.muli %o2, %f2562 : vector<8xi32>
    %q3 = arith.muli %o3, %f1961 : vector<8xi32>
    %q4 = arith.muli %o4, %f0390 : vector<8xi32>
    %r3 = arith.subi %o5, %q3 : vector<8xi32>
    %r4 = arith.subi %o5, %q4 : vector<8xi32>
    %b0a = arith.subi %a0, %q1 : vector<8xi32>
    %b0 = arith.addi %b0a, %r3 : vector<8xi32>
    %b1a = arith.subi %a1, %q2 : vector<8xi32>
    %b1 = arith.addi %b1a, %r4 : vector<8xi32>
    %b2a = arith.subi %a2, %q2 : vector<8xi32>
    %b2 = arith.addi %b2a, %r3 : vector<8xi32>
    %b3a = arith.subi %a3, %q1 : vector<8xi32>
    %b3 = arith.addi %b3a, %r4 : vector<8xi32>
    %y0a = arith.addi %t10, %b3 : vector<8xi32>
    %y7a = arith.subi %t10, %b3 : vector<8xi32>
    %y1a = arith.addi %t11, %b2 : vector<8xi32>
    %y6a = arith.subi %t11, %b2 : vector<8xi32>
    %y2a = arith.addi %t12, %b1 : vector<8xi32>
    %y5a = arith.subi %t12, %b1 : vector<8xi32>
    %y3a = arith.addi %t13, %b0 : vector<8xi32>
    %y4a = arith.subi %t13, %b0 : vector<8xi32>
    %y0b = arith.addi %y0a, %bias : vector<8xi32>
    %y1b = arith.addi %y1a, %bias : vector<8xi32>
    %y2b = arith.addi %y2a, %bias : vector<8xi32>
    %y3b = arith.addi %y3a, %bias : vector<8xi32>
    %y4b = arith.addi %y4a, %bias : vector<8xi32>
    %y5b = arith.addi %y5a, %bias : vector<8xi32>
    %y6b = arith.addi %y6a, %bias : vector<8xi32>
    %y7b = arith.addi %y7a, %bias : vector<8xi32>
    %y0 = arith.shrsi %y0b, %shift : vector<8xi32>
    %y1 = arith.shrsi %y1b, %shift : vector<8xi32>
    %y2 = arith.shrsi %y2b, %shift : vector<8xi32>
    %y3 = arith.shrsi %y3b, %shift : vector<8xi32>
    %y4 = arith.shrsi %y4b, %shift : vector<8xi32>
    %y5 = arith.shrsi %y5b, %shift : vector<8xi32>
    %y6 = arith.shrsi %y6b, %shift : vector<8xi32>
    %y7 = arith.shrsi %y7b, %shift : vector<8xi32>
    return %y0, %y1, %y2, %y3, %y4, %y5, %y6, %y7
        : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // Transpose of the 8x8 matrix whose rows are a0..a7: swap the
  // off-diagonal 4x4 blocks, then the 2x2 blocks inside each, then the
  // single elements (each stage one shuffle pair per row pair).
  func.func private @tr8(%a0: vector<8xi32>, %a1: vector<8xi32>, %a2: vector<8xi32>, %a3: vector<8xi32>,
                         %a4: vector<8xi32>, %a5: vector<8xi32>, %a6: vector<8xi32>, %a7: vector<8xi32>)
      -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    %b0 = vector.shuffle %a0, %a4 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %b4 = vector.shuffle %a0, %a4 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>
    %b1 = vector.shuffle %a1, %a5 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %b5 = vector.shuffle %a1, %a5 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>
    %b2 = vector.shuffle %a2, %a6 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %b6 = vector.shuffle %a2, %a6 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>
    %b3 = vector.shuffle %a3, %a7 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %b7 = vector.shuffle %a3, %a7 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>
    %c0 = vector.shuffle %b0, %b2 [0, 1, 8, 9, 4, 5, 12, 13] : vector<8xi32>, vector<8xi32>
    %c2 = vector.shuffle %b0, %b2 [2, 3, 10, 11, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>
    %c1 = vector.shuffle %b1, %b3 [0, 1, 8, 9, 4, 5, 12, 13] : vector<8xi32>, vector<8xi32>
    %c3 = vector.shuffle %b1, %b3 [2, 3, 10, 11, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>
    %c4 = vector.shuffle %b4, %b6 [0, 1, 8, 9, 4, 5, 12, 13] : vector<8xi32>, vector<8xi32>
    %c6 = vector.shuffle %b4, %b6 [2, 3, 10, 11, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>
    %c5 = vector.shuffle %b5, %b7 [0, 1, 8, 9, 4, 5, 12, 13] : vector<8xi32>, vector<8xi32>
    %c7 = vector.shuffle %b5, %b7 [2, 3, 10, 11, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>
    %d0 = vector.shuffle %c0, %c1 [0, 8, 2, 10, 4, 12, 6, 14] : vector<8xi32>, vector<8xi32>
    %d1 = vector.shuffle %c0, %c1 [1, 9, 3, 11, 5, 13, 7, 15] : vector<8xi32>, vector<8xi32>
    %d2 = vector.shuffle %c2, %c3 [0, 8, 2, 10, 4, 12, 6, 14] : vector<8xi32>, vector<8xi32>
    %d3 = vector.shuffle %c2, %c3 [1, 9, 3, 11, 5, 13, 7, 15] : vector<8xi32>, vector<8xi32>
    %d4 = vector.shuffle %c4, %c5 [0, 8, 2, 10, 4, 12, 6, 14] : vector<8xi32>, vector<8xi32>
    %d5 = vector.shuffle %c4, %c5 [1, 9, 3, 11, 5, 13, 7, 15] : vector<8xi32>, vector<8xi32>
    %d6 = vector.shuffle %c6, %c7 [0, 8, 2, 10, 4, 12, 6, 14] : vector<8xi32>, vector<8xi32>
    %d7 = vector.shuffle %c6, %c7 [1, 9, 3, 11, 5, 13, 7, 15] : vector<8xi32>, vector<8xi32>
    return %d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7
        : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // Dequantised coefficient row k.
  func.func private @dq_row(%cv: memref<?xi16>, %qv: memref<?xi32>, %k: index) -> vector<8xi32> {
    %c8 = arith.constant 8 : index
    %p16 = arith.constant 0 : i16
    %p32 = arith.constant 0 : i32
    %i = arith.muli %k, %c8 : index
    %c = vector.transfer_read %cv[%i], %p16 {in_bounds = [true]} : memref<?xi16>, vector<8xi16>
    %q = vector.transfer_read %qv[%i], %p32 {in_bounds = [true]} : memref<?xi32>, vector<8xi32>
    %c32 = arith.extsi %c : vector<8xi16> to vector<8xi32>
    %r = arith.muli %c32, %q : vector<8xi32>
    return %r : vector<8xi32>
  }

  // Row y of the result: +128, clamped, stored as 8 bytes.
  func.func private @put_row(%ov: memref<?x?xi8, strided<[?, 1]>>, %y: index, %v: vector<8xi32>) {
    %c0 = arith.constant 0 : index
    %lo = arith.constant dense<0> : vector<8xi32>
    %hi = arith.constant dense<255> : vector<8xi32>
    %k128 = arith.constant dense<128> : vector<8xi32>
    %s = arith.addi %v, %k128 : vector<8xi32>
    %a = arith.maxsi %s, %lo : vector<8xi32>
    %b = arith.minsi %a, %hi : vector<8xi32>
    %t = arith.trunci %b : vector<8xi32> to vector<8xi8>
    vector.transfer_write %t, %ov[%y, %c0] {in_bounds = [true]} : vector<8xi8>, memref<?x?xi8, strided<[?, 1]>>
    return
  }

  func.func @idct8x8_islow(%coef: !llvm.ptr, %quant: !llvm.ptr, %out: !llvm.ptr, %stride: i64) {
    %one = arith.constant 1 : i64
    %n8 = arith.constant 8 : i64
    %n64 = arith.constant 64 : i64
    %i0 = arith.constant 0 : index
    %i1 = arith.constant 1 : index
    %i2 = arith.constant 2 : index
    %i3 = arith.constant 3 : index
    %i4 = arith.constant 4 : index
    %i5 = arith.constant 5 : index
    %i6 = arith.constant 6 : index
    %i7 = arith.constant 7 : index
    %bias1 = arith.constant dense<1024> : vector<8xi32>
    %sh1 = arith.constant dense<11> : vector<8xi32>
    %bias2 = arith.constant dense<131072> : vector<8xi32>
    %sh2 = arith.constant dense<18> : vector<8xi32>
    %cv = layout.view %coef sizes(%n64) strides(%one) : memref<?xi16>
    %qv = layout.view %quant sizes(%n64) strides(%one) : memref<?xi32>
    %ov = layout.view %out sizes(%n8, %n8) strides(%stride, %one) : memref<?x?xi8, strided<[?, 1]>>
    %z0 = func.call @dq_row(%cv, %qv, %i0) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    %z1 = func.call @dq_row(%cv, %qv, %i1) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    %z2 = func.call @dq_row(%cv, %qv, %i2) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    %z3 = func.call @dq_row(%cv, %qv, %i3) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    %z4 = func.call @dq_row(%cv, %qv, %i4) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    %z5 = func.call @dq_row(%cv, %qv, %i5) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    %z6 = func.call @dq_row(%cv, %qv, %i6) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    %z7 = func.call @dq_row(%cv, %qv, %i7) : (memref<?xi16>, memref<?xi32>, index) -> vector<8xi32>
    // Columns: lane x of output j is workspace element (j, x).
    %w:8 = func.call @idct8v(%z0, %z1, %z2, %z3, %z4, %z5, %z6, %z7, %bias1, %sh1)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
        -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %t:8 = func.call @tr8(%w#0, %w#1, %w#2, %w#3, %w#4, %w#5, %w#6, %w#7)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
        -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    // Rows: lane y of output j is sample (y, j).
    %s:8 = func.call @idct8v(%t#0, %t#1, %t#2, %t#3, %t#4, %t#5, %t#6, %t#7, %bias2, %sh2)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
        -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %r:8 = func.call @tr8(%s#0, %s#1, %s#2, %s#3, %s#4, %s#5, %s#6, %s#7)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
        -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    func.call @put_row(%ov, %i0, %r#0) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    func.call @put_row(%ov, %i1, %r#1) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    func.call @put_row(%ov, %i2, %r#2) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    func.call @put_row(%ov, %i3, %r#3) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    func.call @put_row(%ov, %i4, %r#4) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    func.call @put_row(%ov, %i5, %r#5) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    func.call @put_row(%ov, %i6, %r#6) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    func.call @put_row(%ov, %i7, %r#7) : (memref<?x?xi8, strided<[?, 1]>>, index, vector<8xi32>) -> ()
    return
  }

  //===-- fancy upsampling ------------------------------------------------===//

  // Lanes c .. c + 7 of a row of n samples as i16 (lanes past n read 0).
  func.func private @ld8(%v: memref<?xi8>, %c: index) -> vector<8xi16> {
    %pad = arith.constant 0 : i8
    %x = vector.transfer_read %v[%c], %pad : memref<?xi8>, vector<8xi8>
    %w = arith.extui %x : vector<8xi8> to vector<8xi16>
    return %w : vector<8xi16>
  }

  // The left and right neighbours of chunk `cur` (input samples c .. c + 7)
  // from the previous and next chunks; right neighbours at or past the row's
  // last sample (lane positions >= n - 1) replicate that sample `last`.
  func.func private @neighbours(%prev: vector<8xi16>, %cur: vector<8xi16>, %next: vector<8xi16>,
                                %c: index, %n: index, %last: vector<8xi16>)
      -> (vector<8xi16>, vector<8xi16>) {
    %one = arith.constant 1 : index
    %lanes = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xi64>
    %left = vector.shuffle %prev, %cur [7, 8, 9, 10, 11, 12, 13, 14] : vector<8xi16>, vector<8xi16>
    %right0 = vector.shuffle %cur, %next [1, 2, 3, 4, 5, 6, 7, 8] : vector<8xi16>, vector<8xi16>
    %n1 = arith.subi %n, %one : index
    %c64 = arith.index_cast %c : index to i64
    %n164 = arith.index_cast %n1 : index to i64
    %cv = vector.broadcast %c64 : i64 to vector<8xi64>
    %pos = arith.addi %cv, %lanes : vector<8xi64>
    %n1v = vector.broadcast %n164 : i64 to vector<8xi64>
    %edge = arith.cmpi sge, %pos, %n1v : vector<8xi64>
    %right = arith.select %edge, %last, %right0 : vector<8xi1>, vector<8xi16>
    return %left, %right : vector<8xi16>, vector<8xi16>
  }

  // Stores the even outputs ev and odd outputs od of input chunk c as 16
  // interleaved bytes at out[2c].
  func.func private @st16(%ov: memref<?xi8>, %c: index, %ev: vector<8xi16>, %od: vector<8xi16>) {
    %two = arith.constant 2 : index
    %w = vector.shuffle %ev, %od [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
    %b = arith.trunci %w : vector<16xi16> to vector<16xi8>
    %o = arith.muli %c, %two : index
    vector.transfer_write %b, %ov[%o] : vector<16xi8>, memref<?xi8>
    return
  }

  // Horizontal 2x triangle filter over s[0 .. cw) (16-bit lanes): out[2c] =
  // (3 s[c] + s[c-1] + be) >> sh, out[2c+1] = (3 s[c] + s[c+1] + bo) >> sh,
  // where s is the samples of v0 (h2v1) or the column sums 3 v0 + v1
  // (h2v2, vertical set).
  func.func private @h2_pass(%v0: memref<?xi8>, %v1: memref<?xi8>, %cw: i64, %out: !llvm.ptr,
                             %vertical: i1, %be: vector<8xi16>, %bo: vector<8xi16>, %sh: vector<8xi16>) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %two = arith.constant 2 : i64
    %one = arith.constant 1 : i64
    %k3 = arith.constant dense<3> : vector<8xi16>
    %n = arith.index_cast %cw : i64 to index
    %ow = arith.muli %cw, %two : i64
    %ov = layout.view %out sizes(%ow) strides(%one) : memref<?xi8>
    %first = func.call @colsum(%v0, %v1, %c0, %vertical) : (memref<?xi8>, memref<?xi8>, index, i1) -> vector<8xi16>
    %s0 = vector.extract %first[0] : i16 from vector<8xi16>
    %prev0 = vector.broadcast %s0 : i16 to vector<8xi16>
    %n1 = arith.subi %cw, %one : i64
    %n1i = arith.index_cast %n1 : i64 to index
    %lastc = func.call @colsum(%v0, %v1, %n1i, %vertical) : (memref<?xi8>, memref<?xi8>, index, i1) -> vector<8xi16>
    %sl = vector.extract %lastc[0] : i16 from vector<8xi16>
    %last = vector.broadcast %sl : i16 to vector<8xi16>
    %r:2 = scf.for %c = %c0 to %n step %c8 iter_args(%prev = %prev0, %cur = %first) -> (vector<8xi16>, vector<8xi16>) {
      %cn = arith.addi %c, %c8 : index
      %next = func.call @colsum(%v0, %v1, %cn, %vertical) : (memref<?xi8>, memref<?xi8>, index, i1) -> vector<8xi16>
      %lr:2 = func.call @neighbours(%prev, %cur, %next, %c, %n, %last)
          : (vector<8xi16>, vector<8xi16>, vector<8xi16>, index, index, vector<8xi16>) -> (vector<8xi16>, vector<8xi16>)
      %c3 = arith.muli %cur, %k3 : vector<8xi16>
      %el = arith.addi %c3, %lr#0 : vector<8xi16>
      %eb = arith.addi %el, %be : vector<8xi16>
      %ev = arith.shrui %eb, %sh : vector<8xi16>
      %orr = arith.addi %c3, %lr#1 : vector<8xi16>
      %ob = arith.addi %orr, %bo : vector<8xi16>
      %od = arith.shrui %ob, %sh : vector<8xi16>
      func.call @st16(%ov, %c, %ev, %od) : (memref<?xi8>, index, vector<8xi16>, vector<8xi16>) -> ()
      scf.yield %cur, %next : vector<8xi16>, vector<8xi16>
    }
    return
  }

  // Chunk c of the samples (vertical false) or of the column sums
  // 3 in0 + in1 (vertical true).
  func.func private @colsum(%v0: memref<?xi8>, %v1: memref<?xi8>, %c: index, %vertical: i1) -> vector<8xi16> {
    %k3 = arith.constant dense<3> : vector<8xi16>
    %a = func.call @ld8(%v0, %c) : (memref<?xi8>, index) -> vector<8xi16>
    %r = scf.if %vertical -> (vector<8xi16>) {
      %b = func.call @ld8(%v1, %c) : (memref<?xi8>, index) -> vector<8xi16>
      %a3 = arith.muli %a, %k3 : vector<8xi16>
      %s = arith.addi %a3, %b : vector<8xi16>
      scf.yield %s : vector<8xi16>
    } else {
      scf.yield %a : vector<8xi16>
    }
    return %r : vector<8xi16>
  }

  func.func @up_h2v1_row(%in: !llvm.ptr, %cw: i64, %out: !llvm.ptr) {
    %one = arith.constant 1 : i64
    %false = arith.constant false
    %be = arith.constant dense<1> : vector<8xi16>
    %bo = arith.constant dense<2> : vector<8xi16>
    %sh = arith.constant dense<2> : vector<8xi16>
    %v = layout.view %in sizes(%cw) strides(%one) : memref<?xi8>
    func.call @h2_pass(%v, %v, %cw, %out, %false, %be, %bo, %sh)
        : (memref<?xi8>, memref<?xi8>, i64, !llvm.ptr, i1, vector<8xi16>, vector<8xi16>, vector<8xi16>) -> ()
    return
  }

  func.func @up_h2v2_row(%in0: !llvm.ptr, %in1: !llvm.ptr, %cw: i64, %out: !llvm.ptr) {
    %one = arith.constant 1 : i64
    %true = arith.constant true
    %be = arith.constant dense<8> : vector<8xi16>
    %bo = arith.constant dense<7> : vector<8xi16>
    %sh = arith.constant dense<4> : vector<8xi16>
    %v0 = layout.view %in0 sizes(%cw) strides(%one) : memref<?xi8>
    %v1 = layout.view %in1 sizes(%cw) strides(%one) : memref<?xi8>
    func.call @h2_pass(%v0, %v1, %cw, %out, %true, %be, %bo, %sh)
        : (memref<?xi8>, memref<?xi8>, i64, !llvm.ptr, i1, vector<8xi16>, vector<8xi16>, vector<8xi16>) -> ()
    return
  }

  func.func @up_h1v2_row(%in0: !llvm.ptr, %in1: !llvm.ptr, %cw: i64, %bias: i64, %out: !llvm.ptr) {
    %one = arith.constant 1 : i64
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %true = arith.constant true
    %sh = arith.constant dense<2> : vector<8xi16>
    %b16 = arith.trunci %bias : i64 to i16
    %bv = vector.broadcast %b16 : i16 to vector<8xi16>
    %v0 = layout.view %in0 sizes(%cw) strides(%one) : memref<?xi8>
    %v1 = layout.view %in1 sizes(%cw) strides(%one) : memref<?xi8>
    %ov = layout.view %out sizes(%cw) strides(%one) : memref<?xi8>
    %n = arith.index_cast %cw : i64 to index
    scf.for %c = %c0 to %n step %c8 {
      %s = func.call @colsum(%v0, %v1, %c, %true) : (memref<?xi8>, memref<?xi8>, index, i1) -> vector<8xi16>
      %sb = arith.addi %s, %bv : vector<8xi16>
      %r = arith.shrui %sb, %sh : vector<8xi16>
      %b = arith.trunci %r : vector<8xi16> to vector<8xi8>
      vector.transfer_write %b, %ov[%c] : vector<8xi8>, memref<?xi8>
    }
    return
  }

  //===-- swizzle ---------------------------------------------------------===//

  func.func @swizzle_rgba_to_bgra(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) {
    %one = arith.constant 1 : i64
    %four = arith.constant 4 : i64
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %pad = arith.constant 0 : i8
    %bytes = arith.muli %n, %four : i64
    %sv = layout.view %src sizes(%bytes) strides(%one) : memref<?xi8>
    %dv = layout.view %dst sizes(%bytes) strides(%one) : memref<?xi8>
    %nb = arith.index_cast %bytes : i64 to index
    scf.for %i = %c0 to %nb step %c32 {
      %x = vector.transfer_read %sv[%i], %pad : memref<?xi8>, vector<32xi8>
      %y = vector.shuffle %x, %x [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                                  18, 17, 16, 19, 22, 21, 20, 23, 26, 25, 24, 27, 30, 29, 28, 31]
          : vector<32xi8>, vector<32xi8>
      vector.transfer_write %y, %dv[%i] : vector<32xi8>, memref<?xi8>
    }
    return
  }
}
