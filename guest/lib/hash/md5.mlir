// MD5 message digest (RFC 1321).  Streaming API over an md5_ctx
// (guest/layout/md5.mlir) plus a one-shot helper; the digest is RFC 1321's
// 16-byte string (A, B, C, D as little-endian words).
//
//   md5_init(ctx)
//   md5_update(ctx, data, len)
//   md5_final(ctx, out16)     pads, writes the digest, wipes ctx
//   md5_digest(out16, data, len)
//
// MD5 is broken for collision resistance; it is here because FLAC
// (RFC 9639 section 8.2) stores the MD5 of the decoded PCM in STREAMINFO as
// an integrity check, which the FLAC decoder and encoder (media/codec/
// flac.mlir, flacenc.mlir) compute.  Not for any security purpose.
//
// The 64 steps of a block run as one loop whose round function, message
// index g and rotation are selected per step (step i < 16: F, g = i;
// < 32: G, g = 5i + 1; < 48: H, g = 3i + 5; else I, g = 7i, all mod 16); the
// trip count is constant, so the optimizer unrolls it and folds the
// selections into the four straight-line rounds of the RFC.
// Time O(n) (64 steps per 64-byte block), space O(1).  Sequential by
// definition (Merkle-Damgard: block i's compression takes block i - 1's
// chaining value; no combine of split inputs); its large-input callers
// overlap it with their other work instead (media/codec/flacenc.mlir runs
// the PCM digest as a task beside the frame encoders).
module {
  llvm.mlir.global internal constant @md5_k(dense<[-680876936, -389564586, 606105819, -1044525330, -176418897, 1200080426, -1473231341, -45705983, 1770035416, -1958414417, -42063, -1990404162, 1804603682, -40341101, -1502002290, 1236535329, -165796510, -1069501632, 643717713, -373897302, -701558691, 38016083, -660478335, -405537848, 568446438, -1019803690, -187363961, 1163531501, -1444681467, -51403784, 1735328473, -1926607734, -378558, -2022574463, 1839030562, -35309556, -1530992060, 1272893353, -155497632, -1094730640, 681279174, -358537222, -722521979, 76029189, -640364487, -421815835, 530742520, -995338651, -198630844, 1126891415, -1416354905, -57434055, 1700485571, -1894986606, -1051523, -2054922799, 1873313359, -30611744, -1560198380, 1309151649, -145523070, -1120210379, 718787259, -343485551]> : tensor<64xi32>) : !llvm.array<64 x i32>
  // Rotation amounts: four per round, repeated.
  llvm.mlir.global internal constant @md5_s(dense<[7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21]> : tensor<16xi32>) : !llvm.array<16 x i32>
  llvm.mlir.global internal constant @md5_iv(dense<[1732584193, -271733879, -1732584194, 271733878]> : tensor<4xi32>) : !llvm.array<4 x i32>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  // Compresses nblk consecutive 64-byte blocks at p into ctx's state.
  func.func private @md5_blocks(%ctx: !llvm.ptr, %p: !llvm.ptr, %nblk: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i32
    %kt = llvm.mlir.addressof @md5_k : !llvm.ptr
    %st = llvm.mlir.addressof @md5_s : !llvm.ptr
    scf.for %b = %c0 to %nblk step %c1 : i64 {
      %boff = arith.shli %b, %c6 : i64
      %m = llvm.getelementptr %p[%boff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a0 = layout.load %ctx, @md5_ctx::@h[%c0] : !llvm.ptr -> i32
      %b0 = layout.load %ctx, @md5_ctx::@h[%c1] : !llvm.ptr -> i32
      %cc0 = layout.load %ctx, @md5_ctx::@h[%c2] : !llvm.ptr -> i32
      %d0 = layout.load %ctx, @md5_ctx::@h[%c3] : !llvm.ptr -> i32
      %r:4 = scf.for %i = %c0 to %c64 step %c1 iter_args(%a = %a0, %bb = %b0, %c = %cc0, %d = %d0) -> (i32, i32, i32, i32) : i64 {
        %q = arith.shrui %i, %c4 : i64
        %nb = arith.xori %bb, %m1 : i32
        %nd = arith.xori %d, %m1 : i32
        %f0a = arith.andi %bb, %c : i32
        %f0b = arith.andi %nb, %d : i32
        %f0 = arith.ori %f0a, %f0b : i32
        %f1a = arith.andi %d, %bb : i32
        %f1b = arith.andi %nd, %c : i32
        %f1 = arith.ori %f1a, %f1b : i32
        %f2a = arith.xori %bb, %c : i32
        %f2 = arith.xori %f2a, %d : i32
        %f3a = arith.ori %bb, %nd : i32
        %f3 = arith.xori %c, %f3a : i32
        %g1a = arith.muli %i, %c5 : i64
        %g1 = arith.addi %g1a, %c1 : i64
        %g2a = arith.muli %i, %c3 : i64
        %g2 = arith.addi %g2a, %c5 : i64
        %g3 = arith.muli %i, %c7 : i64
        %is0 = arith.cmpi eq, %q, %c0 : i64
        %is1 = arith.cmpi eq, %q, %c1 : i64
        %is2 = arith.cmpi eq, %q, %c2 : i64
        %f23 = arith.select %is2, %f2, %f3 : i32
        %f123 = arith.select %is1, %f1, %f23 : i32
        %f = arith.select %is0, %f0, %f123 : i32
        %g23 = arith.select %is2, %g2, %g3 : i64
        %g123 = arith.select %is1, %g1, %g23 : i64
        %graw = arith.select %is0, %i, %g123 : i64
        %g = arith.andi %graw, %c15 : i64
        %wp = llvm.getelementptr %m[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %w = llvm.load %wp {alignment = 1 : i64} : !llvm.ptr -> i32
        %kp = llvm.getelementptr %kt[%c0, %i] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<64 x i32>
        %k = llvm.load %kp : !llvm.ptr -> i32
        %qs = arith.shli %q, %c2 : i64
        %il = arith.andi %i, %c3 : i64
        %si = arith.addi %qs, %il : i64
        %sp = llvm.getelementptr %st[%c0, %si] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<16 x i32>
        %s = llvm.load %sp : !llvm.ptr -> i32
        %t0 = arith.addi %f, %a : i32
        %t1 = arith.addi %t0, %k : i32
        %t2 = arith.addi %t1, %w : i32
        %rot = llvm.intr.fshl(%t2, %t2, %s) : (i32, i32, i32) -> i32
        %nbb = arith.addi %bb, %rot : i32
        scf.yield %d, %nbb, %bb, %c : i32, i32, i32, i32
      }
      %a1 = arith.addi %a0, %r#0 : i32
      %b1 = arith.addi %b0, %r#1 : i32
      %cc1 = arith.addi %cc0, %r#2 : i32
      %d1 = arith.addi %d0, %r#3 : i32
      layout.store %a1, %ctx, @md5_ctx::@h[%c0] : i32, !llvm.ptr
      layout.store %b1, %ctx, @md5_ctx::@h[%c1] : i32, !llvm.ptr
      layout.store %cc1, %ctx, @md5_ctx::@h[%c2] : i32, !llvm.ptr
      layout.store %d1, %ctx, @md5_ctx::@h[%c3] : i32, !llvm.ptr
    }
    return
  }

  func.func @md5_init(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %iv = llvm.mlir.addressof @md5_iv : !llvm.ptr
    %r = llvm.call @memcpy(%ctx, %iv, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c0, %ctx, @md5_ctx::@total : i64, !llvm.ptr
    layout.store %c0, %ctx, @md5_ctx::@have : i64, !llvm.ptr
    return
  }

  func.func @md5_update(%ctx: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %buf = layout.addr %ctx, @md5_ctx::@block[%c0] : !llvm.ptr
    %total = layout.load %ctx, @md5_ctx::@total : !llvm.ptr -> i64
    %total1 = arith.addi %total, %n : i64
    layout.store %total1, %ctx, @md5_ctx::@total : i64, !llvm.ptr
    %have = layout.load %ctx, @md5_ctx::@have : !llvm.ptr -> i64
    // Top up a partial block first; %mid is the buffered count afterwards.
    %partial = arith.cmpi ne, %have, %c0 : i64
    %room = arith.subi %c64, %have : i64
    %fill = arith.minui %room, %n : i64
    %take = arith.select %partial, %fill, %c0 : i64
    %mid = scf.if %partial -> (i64) {
      %dst = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @memcpy(%dst, %data, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %now = arith.addi %have, %take : i64
      %full = arith.cmpi eq, %now, %c64 : i64
      %left = scf.if %full -> (i64) {
        func.call @md5_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %now : i64
      }
      scf.yield %left : i64
    } else {
      scf.yield %c0 : i64
    }
    %rest = arith.subi %n, %take : i64
    %src = llvm.getelementptr %data[%take] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nblk = arith.shrui %rest, %c6 : i64
    func.call @md5_blocks(%ctx, %src, %nblk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tail = arith.andi %rest, %c63 : i64
    %done = arith.subi %rest, %tail : i64
    %tsrc = llvm.getelementptr %src[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tdst = llvm.getelementptr %buf[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.call @memcpy(%tdst, %tsrc, %tail) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %left2 = arith.addi %mid, %tail : i64
    layout.store %left2, %ctx, @md5_ctx::@have : i64, !llvm.ptr
    return
  }

  func.func @md5_final(%ctx: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %z = arith.constant 0 : i8
    %x80 = arith.constant -128 : i8
    %buf = layout.addr %ctx, @md5_ctx::@block[%c0] : !llvm.ptr
    %total = layout.load %ctx, @md5_ctx::@total : !llvm.ptr -> i64
    %have = layout.load %ctx, @md5_ctx::@have : !llvm.ptr -> i64
    %mp = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %x80, %mp : i8, !llvm.ptr
    %pos = arith.addi %have, %c1 : i64
    %spill = arith.cmpi ugt, %pos, %c56 : i64
    %start = scf.if %spill -> (i64) {
      %zp = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %zn = arith.subi %c64, %pos : i64
      %r = llvm.call @memset(%zp, %z, %zn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      func.call @md5_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %pos : i64
    }
    %zp2 = llvm.getelementptr %buf[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %zn2 = arith.subi %c56, %start : i64
    %r2 = llvm.call @memset(%zp2, %z, %zn2) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    // Message length in bits, little-endian (RFC 1321 section 3.2).
    %bits = arith.shli %total, %c3 : i64
    %lenp = llvm.getelementptr %buf[56] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %bits, %lenp {alignment = 1 : i64} : i64, !llvm.ptr
    func.call @md5_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r3 = llvm.call @memcpy(%out, %ctx, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %sz = layout.size @md5_ctx
    %r4 = llvm.call @memset(%ctx, %z, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  func.func @md5_digest(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %sz = layout.size @md5_ctx
    %ctx = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @md5_init(%ctx) : (!llvm.ptr) -> ()
    func.call @md5_update(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @md5_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
}
