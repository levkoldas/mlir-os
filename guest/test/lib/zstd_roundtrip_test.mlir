// Zstandard encoder against decoder (guest/lib/compress/zstdenc.mlir and
// zstd.mlir): every frame the encoder writes, at every strategy's levels,
// decodes to the input; the frame fits ZSTD_compressBound (zstd
// lib/zstd.h: n + n / 256 + (n < 128 KiB ? (128 KiB - n) >> 11 : 0) plus
// the frame header and checksum); compressible inputs shrink.
//
// test_zstd_roundtrip: inputs from an xorshift64 generator: text built
//   from a 32-word vocabulary (compressible), random bytes, zeros, a block
//   of random bytes repeated three times 100 KiB apart (matches beyond the
//   128 KiB block, so across blocks), alternating 4 KiB random and
//   repeated runs (statistics change inside a block), and 40 short inputs
//   of 0..300 bytes; levels 1, 2, 3, 4, 6, 9, 13, 16, 19 and 22 (fast,
//   dfast, greedy, lazy, lazy2, btlazy2, btopt, btultra, btultra2).
//   Error codes: level * 1000 + input * 10 + step.
module {
  llvm.mlir.global internal constant @words("the store of object log segment chunk extent writes reads zstd frame block literal sequence offset match table huffman entropy window history cleaner snapshot version tree node page cache commit record ")
  llvm.mlir.global internal constant @m_fail("zstd roundtrip: failed \00")
  llvm.mlir.global internal constant @levels(dense<[1, 2, 3, 4, 6, 9, 13, 16, 19, 22]> : tensor<10xi64>) {alignment = 8 : i64} : !llvm.array<10 x i64>
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @zstd_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_compress_dict(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_decompress_dict(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64

  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }
  func.func private @sb(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }
  // Random bytes [off, off + n) of p from seed.
  func.func private @fill_random(%p: !llvm.ptr, %off: i64, %n: i64, %seed: i64) {
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %end = arith.addi %off, %n : i64
    %s0 = arith.ori %seed, %c1 : i64
    %r = scf.for %i = %off to %end step %c1 iter_args(%x = %s0) -> (i64) : i64 {
      %x2 = func.call @xs(%x) : (i64) -> i64
      %b = arith.shrui %x2, %c56 : i64
      func.call @sb(%p, %i, %b) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %x2 : i64
    }
    return
  }
  // Text: words of the vocabulary picked by the generator.
  func.func private @fill_text(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %sp = arith.constant 32 : i8
    %w = llvm.mlir.addressof @words : !llvm.ptr
    %wlen = arith.constant 202 : i64
    %s0 = arith.ori %seed, %c1 : i64
    // (position, generator, word start, word left)
    %res:4 = scf.while (%i = %c0, %x = %s0, %ws = %c0, %left = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      scf.condition(%more) %i, %x, %ws, %left : i64, i64, i64, i64
    } do {
    ^bb0(%i2: i64, %x2: i64, %ws2: i64, %l2: i64):
      %need = arith.cmpi eq, %l2, %c0 : i64
      %st:3 = scf.if %need -> (i64, i64, i64) {
        // Pick a word start: scan from a random offset to the next space.
        %x3 = func.call @xs(%x2) : (i64) -> i64
        %r = arith.shrui %x3, %c33 : i64
        %o = arith.remui %r, %wlen : i64
        %s = scf.while (%j = %o) : (i64) -> i64 {
          %q = llvm.getelementptr %w[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %q : !llvm.ptr -> i8
          %notsp = arith.cmpi ne, %b, %sp : i8
          %inr = arith.cmpi ult, %j, %wlen : i64
          %go = arith.andi %notsp, %inr : i1
          scf.condition(%go) %j : i64
        } do {
        ^bb0(%j2: i64):
          %j3 = arith.addi %j2, %c1 : i64
          scf.yield %j3 : i64
        }
        %s1 = arith.addi %s, %c1 : i64
        %wrap = arith.cmpi uge, %s1, %wlen : i64
        %start = arith.select %wrap, %c0, %s1 : i64
        %len = scf.while (%k = %start) : (i64) -> i64 {
          %q = llvm.getelementptr %w[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %q : !llvm.ptr -> i8
          %notsp = arith.cmpi ne, %b, %sp : i8
          scf.condition(%notsp) %k : i64
        } do {
        ^bb0(%k2: i64):
          %k3 = arith.addi %k2, %c1 : i64
          scf.yield %k3 : i64
        }
        %wl = arith.subi %len, %start : i64
        %wl1 = arith.addi %wl, %c1 : i64
        scf.yield %x3, %start, %wl1 : i64, i64, i64
      } else {
        scf.yield %x2, %ws2, %l2 : i64, i64, i64
      }
      %q = llvm.getelementptr %w[%st#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %d = llvm.getelementptr %p[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %d : i8, !llvm.ptr
      %i3 = arith.addi %i2, %c1 : i64
      %ws3 = arith.addi %st#1, %c1 : i64
      %l3 = arith.subi %st#2, %c1 : i64
      scf.yield %i3, %st#0, %ws3, %l3 : i64, i64, i64, i64
    }
    return
  }
  // Input k (0..4) of n bytes into p.
  func.func private @make_input(%p: !llvm.ptr, %k: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4096 = arith.constant 4096 : i64
    %c8192 = arith.constant 8192 : i64
    %gap = arith.constant 102400 : i64
    %z8 = arith.constant 0 : i8
    %ki = arith.index_cast %k : i64 to index
    scf.index_switch %ki
    case 0 {
      %s = arith.constant 7001 : i64
      func.call @fill_text(%p, %n, %s) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    case 1 {
      %s = arith.constant 7002 : i64
      func.call @fill_random(%p, %c0, %n, %s) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield
    }
    case 2 {
      %m = llvm.call @memset(%p, %z8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      scf.yield
    }
    case 3 {
      // A random block repeated every 100 KiB.
      %s = arith.constant 7003 : i64
      %blk = arith.minui %n, %gap : i64
      func.call @fill_random(%p, %c0, %blk, %s) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.for %o = %gap to %n step %gap : i64 {
        %left = arith.subi %n, %o : i64
        %cnt = arith.minui %left, %gap : i64
        %d = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%d, %p, %cnt) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      scf.yield
    }
    default {
      // 4 KiB random, 4 KiB of one repeated 64-byte pattern, alternating.
      %s = arith.constant 7004 : i64
      func.call @fill_random(%p, %c0, %n, %s) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.for %o = %c4096 to %n step %c8192 : i64 {
        %left = arith.subi %n, %o : i64
        %cnt = arith.minui %left, %c4096 : i64
        %c64 = arith.constant 64 : i64
        scf.for %j = %c0 to %cnt step %c1 : i64 {
          %jm = arith.remui %j, %c64 : i64
          %v = arith.muli %jm, %c3 : i64
          %at = arith.addi %o, %j : i64
          func.call @sb(%p, %at, %v) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      scf.yield
    }
    return
  }
  func.func private @bound(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %k128 = arith.constant 131072 : i64
    %a = arith.shrui %n, %c8 : i64
    %small = arith.cmpi ult, %n, %k128 : i64
    %d = arith.subi %k128, %n : i64
    %e = arith.shrui %d, %c11 : i64
    %f = arith.select %small, %e, %c0 : i64
    %b0 = arith.addi %n, %a : i64
    %b1 = arith.addi %b0, %f : i64
    // Frame header (at most 18 bytes) and the 4-byte checksum.
    %r = arith.addi %b1, %c32 : i64
    return %r : i64
  }
  // Encode at level, decode, compare.  0 or a step code 1..5:
  // 1 encode failed, 2 beyond the bound, 3 decode failed, 4 bytes differ,
  // 5 compressible input did not shrink.
  func.func private @trip(%src: !llvm.ptr, %n: i64, %level: i64, %enc: !llvm.ptr, %dec: !llvm.ptr, %shrink: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %cap = func.call @bound(%n) : (i64) -> i64
    %capx = arith.addi %cap, %c64 : i64
    %e = llvm.call @zstd_encode(%enc, %capx, %src, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %eok = arith.cmpi sgt, %e, %c0 : i64
    %r = scf.if %eok -> (i64) {
      %inb = arith.cmpi ule, %e, %cap : i64
      %d = llvm.call @zstd_decode(%dec, %n, %enc, %e) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dok = arith.cmpi eq, %d, %n : i64
      %same = func.call @t_memeq(%dec, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %smaller = arith.cmpi ult, %e, %n : i64
      %t = arith.constant true
      %noshrink = arith.xori %shrink, %t : i1
      %shrok = arith.ori %noshrink, %smaller : i1
      %v4 = arith.select %same, %c0, %c4 : i64
      %v5 = arith.select %shrok, %v4, %c5 : i64
      %v3 = arith.select %dok, %v5, %c3 : i64
      %v2 = arith.select %inb, %v3, %c2 : i64
      scf.yield %v2 : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }
  func.func @test_zstd_encode_dict_boundary() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 16384 : i64
    %small = arith.constant 49152 : i64
    %wide = arith.constant 81920 : i64
    %seed = arith.constant 7005 : i64
    %cap = func.call @bound(%n) : (i64) -> i64
    %dict = llvm.call @alloc(%wide) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    func.call @fill_random(%dict, %c0, %wide, %seed) : (!llvm.ptr, i64, i64, i64) -> ()
    %fail = scf.for %level = %c1 to %c4 step %c2 iter_args(%err = %c0) -> (i64) : i64 {
      %result = scf.for %k = %c0 to %c2 step %c1 iter_args(%bad = %err) -> (i64) : i64 {
        %first = arith.cmpi eq, %k, %c0 : i64
        %dlen = arith.select %first, %small, %wide : i64
        %off = arith.subi %dlen, %n : i64
        %src = llvm.getelementptr %dict[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %size = llvm.call @zstd_compress_dict(%enc, %cap, %src, %n, %level, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi sgt, %size, %c0 : i64
        %shrunk = arith.cmpi ult, %size, %n : i64
        %compressed = arith.andi %ok, %shrunk : i1
        %pass = scf.if %compressed -> (i1) {
          %got = llvm.call @zstd_decompress_dict(%dec, %n, %enc, %size, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %lenok = arith.cmpi eq, %got, %n : i64
          %same = func.call @t_memeq(%src, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %valid = arith.andi %lenok, %same : i1
          scf.yield %valid : i1
        } else {
          %false = arith.constant false
          scf.yield %false : i1
        }
        %code = arith.addi %level, %k : i64
        %next = arith.select %pass, %bad, %code : i64
        scf.yield %next : i64
      }
      scf.yield %result : i64
    }
    llvm.call @free(%dict) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %fail : i64
  }

  func.func @test_zstd_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c301 = arith.constant 301 : i64
    %c1000 = arith.constant 1000 : i64
    %big = arith.constant 307200 : i64
    %mid = arith.constant 98304 : i64
    %encsz = arith.constant 327680 : i64
    %src = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%encsz) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    %levels = llvm.mlir.addressof @levels : !llvm.ptr
    %t = arith.constant true
    %f = arith.constant false
    // Inputs 0..4 at every level: the big multi-block inputs at levels
    // below 16 and at 19, 96 KiB at the optimal-parser levels.
    %e1 = scf.for %li = %c0 to %c10 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %lp = llvm.getelementptr %levels[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %level = llvm.load %lp : !llvm.ptr -> i64
      %opt = arith.cmpi uge, %level, %c16 : i64
      %c19 = arith.constant 19 : i64
      %l19 = arith.cmpi eq, %level, %c19 : i64
      %n0 = arith.select %opt, %mid, %big : i64
      %n = arith.select %l19, %big, %n0 : i64
      %e2 = scf.for %k = %c0 to %c5 step %c1 iter_args(%err2 = %err) -> (i64) : i64 {
        %ok = arith.cmpi eq, %err2, %c0 : i64
        %e3 = scf.if %ok -> (i64) {
          func.call @make_input(%src, %k, %n) : (!llvm.ptr, i64, i64) -> ()
          // Random bytes, and the repeated block when it does not repeat
          // within n, need not shrink.
          %isrand = arith.cmpi eq, %k, %c1 : i64
          %isrep = arith.cmpi eq, %k, %c3 : i64
          %gap = arith.constant 102400 : i64
          %once = arith.cmpi ule, %n, %gap : i64
          %single = arith.andi %isrep, %once : i1
          %noshr = arith.ori %isrand, %single : i1
          %shrink = arith.xori %noshr, %t : i1
          %x = func.call @trip(%src, %n, %level, %enc, %dec, %shrink) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i1) -> i64
          %bad = arith.cmpi ne, %x, %c0 : i64
          %lk = arith.muli %level, %c1000 : i64
          %kk = arith.muli %k, %c10 : i64
          %code0 = arith.addi %lk, %kk : i64
          %code = arith.addi %code0, %x : i64
          %y = arith.select %bad, %code, %c0 : i64
          scf.yield %y : i64
        } else {
          scf.yield %err2 : i64
        }
        scf.yield %e3 : i64
      }
      scf.yield %e2 : i64
    }
    // Short inputs: 0, 1, 2, ... text and random alternately, at level 3
    // and 19.
    %e4 = scf.for %i = %c0 to %c40 step %c1 iter_args(%err = %e1) -> (i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %e5 = scf.if %ok -> (i64) {
        %i2 = arith.muli %i, %i : i64
        %len = arith.remui %i2, %c301 : i64
        %odd = arith.andi %i, %c1 : i64
        %isodd = arith.cmpi ne, %odd, %c0 : i64
        %kind = arith.select %isodd, %c1, %c0 : i64
        func.call @make_input(%src, %kind, %len) : (!llvm.ptr, i64, i64) -> ()
        %a = func.call @trip(%src, %len, %c3, %enc, %dec, %f) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i1) -> i64
        %c19 = arith.constant 19 : i64
        %b = func.call @trip(%src, %len, %c19, %enc, %dec, %f) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i1) -> i64
        %ab = arith.ori %a, %b : i64
        %bad = arith.cmpi ne, %ab, %c0 : i64
        %base = arith.constant 900000 : i64
        %ci = arith.muli %i, %c10 : i64
        %code0 = arith.addi %base, %ci : i64
        %code = arith.addi %code0, %ab : i64
        %y = arith.select %bad, %code, %c0 : i64
        scf.yield %y : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %e5 : i64
    }
    %fail = arith.cmpi ne, %e4, %c0 : i64
    scf.if %fail {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%e4) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %e4 : i64
  }
}
