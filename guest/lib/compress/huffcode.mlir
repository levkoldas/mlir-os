// Length-limited Huffman code construction shared by the encoders
// (lib/compress/deflate_enc.mlir, media/codec/jpegenc.mlir).
//
//   huff_lengths(freq, n, maxbits, lens) -> used symbols | -EINVAL
//       freq: n u32 counts; lens: n bytes out.  Code lengths <= maxbits
//       (1..16) minimising sum(freq * length) over all prefix codes with
//       that limit: the package-merge algorithm of Larmore and Hirschberg
//       ("A fast algorithm for optimal length-limited Huffman codes",
//       JACM 37(3), 1990) in its list form.  The used symbols, sorted by
//       (frequency, symbol), are the leaves of maxbits lists; list d + 1
//       merges the leaves with the pairwise packages of list d (a leaf before
//       an equal-weight package), the 2u - 2 lightest items of the last list
//       are selected, and expanding the selected packages downwards a leaf's
//       length is the number of lists in which it is selected.  Because
//       every list holds its leaves in order, a list's selection is "the
//       first k leaves plus p packages", so the expansion costs O(maxbits)
//       counting passes.  Ties go to the lower symbol, which gets the longer
//       (or equal) code, so the result is a pure function of the input.
//       Unused symbols get length 0.  A single used symbol gets length 1
//       and so does symbol 0 (symbol 1 when the used one is 0, needs n >= 2)
//       so that the code stays complete for strict decoders.  -EINVAL when
//       more than 2^maxbits symbols are used, n > 65536 or maxbits is not
//       1..16.
//   huff_canon(lens, n, codes)
//       canonical codes (RFC 1951 3.2.2, the same assignment as T.81 C.2
//       when symbols are listed in ascending order within a length): codes
//       of one length are consecutive in symbol order, shorter codes first;
//       written as n u16 values, most significant code bit first.
//
// Complexity: huff_lengths O(u log u + u * maxbits) time (one sort of the u
// used symbols, then maxbits merge passes over at most 2u items) and
// O(u * maxbits) space; huff_canon O(n) time, O(1) space.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sort_u64(!llvm.ptr, i64)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }

  func.func private @take(%keys: !llvm.ptr, %queue: !llvm.ptr, %i: i64, %j: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %a = func.call @ld64(%keys, %i) : (!llvm.ptr, i64) -> i64
    %b = func.call @ld64(%queue, %j) : (!llvm.ptr, i64) -> i64
    %lw = arith.shrui %a, %c16 : i64
    %pw = arith.shrui %b, %c16 : i64
    %leaf = arith.cmpi ule, %lw, %pw : i64
    %w = arith.minui %lw, %pw : i64
    %i1 = arith.addi %i, %c1 : i64
    %j1 = arith.addi %j, %c1 : i64
    %ni = arith.select %leaf, %i1, %i : i64
    %nj = arith.select %leaf, %j, %j1 : i64
    return %w, %ni, %nj : i64, i64, i64
  }

  func.func private @package_pairs(%keys: !llvm.ptr, %queue: !llvm.ptr, %out: !llvm.ptr, %count: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %inf = arith.constant -1 : i64
    func.call @st64(%out, %c0, %inf) : (!llvm.ptr, i64, i64) -> ()
    %end:2 = scf.for %k = %c0 to %count step %c1 iter_args(%i = %c0, %j = %c0) -> (i64, i64) : i64 {
      %a:3 = func.call @take(%keys, %queue, %i, %j) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64, i64)
      %b:3 = func.call @take(%keys, %queue, %a#1, %a#2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64, i64)
      %sum = arith.addi %a#0, %b#0 : i64
      %weight = arith.shli %sum, %c16 : i64
      %item = arith.ori %weight, %b#2 : i64
      func.call @st64(%out, %k, %item) : (!llvm.ptr, i64, i64) -> ()
      %k1 = arith.addi %k, %c1 : i64
      func.call @st64(%out, %k1, %inf) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %b#1, %b#2 : i64, i64
    }
    return
  }

  func.func private @expand(%keys: !llvm.ptr, %m: i64, %maxbits: i64, %lens: !llvm.ptr, %last: !llvm.ptr, %stride: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mask = arith.constant 65535 : i64
    %root = arith.subi %m, %c1 : i64
    cf.br ^level(%last, %root, %m, %c0 : !llvm.ptr, i64, i64, i64)
  ^level(%queue: !llvm.ptr, %pairs: i64, %end: i64, %depth: i64):
    %none = arith.cmpi eq, %pairs, %c0 : i64
    %beyond = arith.cmpi eq, %depth, %maxbits : i64
    %stop = arith.ori %none, %beyond : i1
    cf.cond_br %stop, ^stop, ^read
  ^read:
    %at = arith.subi %pairs, %c1 : i64
    %item = func.call @ld64(%queue, %at) : (!llvm.ptr, i64) -> i64
    %packages = arith.andi %item, %mask : i64
    %selected = arith.addi %pairs, %pairs : i64
    %leaves = arith.subi %selected, %packages : i64
    cf.br ^assign(%leaves, %packages : i64, i64)
  ^stop:
    cf.cond_br %none, ^assign(%c0, %c0 : i64, i64), ^ret
  ^assign(%start: i64, %next: i64):
    scf.for %i = %start to %end step %c1 : i64 {
      %key = func.call @ld64(%keys, %i) : (!llvm.ptr, i64) -> i64
      %sym = arith.andi %key, %mask : i64
      func.call @st8(%lens, %sym, %depth) : (!llvm.ptr, i64, i64) -> ()
    }
    %up = llvm.getelementptr %queue[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %d1 = arith.addi %depth, %c1 : i64
    cf.cond_br %none, ^ret, ^level(%up, %next, %start, %d1 : !llvm.ptr, i64, i64, i64)
  ^ret:
    return %none : i1
  }

  func.func private @package_merge(%keys: !llvm.ptr, %m: i64, %maxbits: i64, %lens: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %inf = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %root = arith.subi %m, %c1 : i64
    %queue = llvm.getelementptr %keys[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q = llvm.getelementptr %queue[1] : (!llvm.ptr) -> !llvm.ptr, i64
    func.call @st64(%keys, %m, %inf) : (!llvm.ptr, i64, i64) -> ()
    func.call @package_pairs(%keys, %q, %q, %root) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %fits = func.call @expand(%keys, %m, %maxbits, %lens, %q, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    cf.cond_br %fits, ^ret(%m : i64), ^limited
  ^limited:
    %size = arith.muli %m, %maxbits : i64
    %bytes = arith.muli %size, %c8 : i64
    %lists = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %lists, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^build
  ^build:
    func.call @st64(%q, %c0, %inf) : (!llvm.ptr, i64, i64) -> ()
    %rows:2 = scf.for %d = %c0 to %maxbits step %c1 iter_args(%prev = %q, %count = %c0) -> (!llvm.ptr, i64) : i64 {
      %off = arith.muli %m, %d : i64
      %out = llvm.getelementptr %lists[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %items = arith.addi %m, %count : i64
      %pairs = arith.shrui %items, %c1 : i64
      func.call @package_pairs(%keys, %prev, %out, %pairs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %out, %pairs : !llvm.ptr, i64
    }
    %stride = arith.subi %c0, %m : i64
    %ok = func.call @expand(%keys, %m, %maxbits, %lens, %rows#0, %stride) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    llvm.call @free(%lists) : (!llvm.ptr) -> ()
    cf.br ^ret(%m : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @huff_lengths(%freq: !llvm.ptr, %n: i64, %maxbits: i64, %lens: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c286 = arith.constant 286 : i64
    %c573 = arith.constant 573 : i64
    %c65536 = arith.constant 65536 : i64
    %cffff = arith.constant 65535 : i64
    %z8 = arith.constant 0 : i8
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %local = llvm.alloca %c573 x i64 : (i64) -> !llvm.ptr
    %nbad = arith.cmpi ugt, %n, %c65536 : i64
    %mlo = arith.cmpi ult, %maxbits, %c1 : i64
    %mhi = arith.cmpi ugt, %maxbits, %c16 : i64
    %mbad = arith.ori %mlo, %mhi : i1
    %bad = arith.ori %nbad, %mbad : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^start
  ^start:
    %u0 = llvm.call @memset(%lens, %z8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %small = arith.cmpi ule, %n, %c286 : i64
    cf.cond_br %small, ^count(%local : !llvm.ptr), ^large
  ^large:
    %n2 = arith.addi %n, %n : i64
    %slots = arith.addi %n2, %c1 : i64
    %kb = arith.muli %slots, %c8 : i64
    %buf = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^count(%buf : !llvm.ptr)
  ^count(%keys: !llvm.ptr):
    %m = scf.for %s = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %f = func.call @ld32(%freq, %s) : (!llvm.ptr, i64) -> i64
      %nz = arith.cmpi ne, %f, %c0 : i64
      %k1 = scf.if %nz -> (i64) {
        %fs = arith.shli %f, %c16 : i64
        %key = arith.ori %fs, %s : i64
        func.call @st64(%keys, %k, %key) : (!llvm.ptr, i64, i64) -> ()
        %kk = arith.addi %k, %c1 : i64
        scf.yield %kk : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %k1 : i64
    }
    %cap = arith.shli %c1, %maxbits : i64
    %toomany = arith.cmpi ugt, %m, %cap : i64
    cf.cond_br %toomany, ^done(%einval : i64), ^small
  ^small:
    %le1 = arith.cmpi ule, %m, %c1 : i64
    cf.cond_br %le1, ^tiny, ^merge
  ^tiny:
    %none = arith.cmpi eq, %m, %c0 : i64
    cf.cond_br %none, ^done(%c0 : i64), ^single
  ^single:
    %k0 = func.call @ld64(%keys, %c0) : (!llvm.ptr, i64) -> i64
    %sym = arith.andi %k0, %cffff : i64
    func.call @st8(%lens, %sym, %c1) : (!llvm.ptr, i64, i64) -> ()
    %is0 = arith.cmpi eq, %sym, %c0 : i64
    %other = arith.select %is0, %c1, %c0 : i64
    %fits = arith.cmpi ult, %other, %n : i64
    scf.if %fits {
      func.call @st8(%lens, %other, %c1) : (!llvm.ptr, i64, i64) -> ()
    }
    cf.br ^done(%c1 : i64)
  ^merge:
    llvm.call @sort_u64(%keys, %m) : (!llvm.ptr, i64) -> ()
    %pm = func.call @package_merge(%keys, %m, %maxbits, %lens) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^done(%pm : i64)
  ^done(%d: i64):
    cf.cond_br %small, ^ret(%d : i64), ^release
  ^release:
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    cf.br ^ret(%d : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @huff_canon(%lens: !llvm.ptr, %n: i64, %codes: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c17 = arith.constant 17 : i64
    %c136 = arith.constant 136 : i64
    %z8 = arith.constant 0 : i8
    %count = llvm.alloca %c17 x i64 : (i64) -> !llvm.ptr
    %next = llvm.alloca %c17 x i64 : (i64) -> !llvm.ptr
    %u0 = llvm.call @memset(%count, %z8, %c136) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    scf.for %s = %c0 to %n step %c1 : i64 {
      %l = func.call @ld8(%lens, %s) : (!llvm.ptr, i64) -> i64
      %k = func.call @ld64(%count, %l) : (!llvm.ptr, i64) -> i64
      %k1 = arith.addi %k, %c1 : i64
      func.call @st64(%count, %l, %k1) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @st64(%count, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    %u1 = scf.for %b = %c1 to %c17 step %c1 iter_args(%code = %c0) -> (i64) : i64 {
      %bm1 = arith.subi %b, %c1 : i64
      %k = func.call @ld64(%count, %bm1) : (!llvm.ptr, i64) -> i64
      %s = arith.addi %code, %k : i64
      %c = arith.shli %s, %c1 : i64
      func.call @st64(%next, %b, %c) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c : i64
    }
    scf.for %s = %c0 to %n step %c1 : i64 {
      %l = func.call @ld8(%lens, %s) : (!llvm.ptr, i64) -> i64
      %used = arith.cmpi ne, %l, %c0 : i64
      scf.if %used {
        %c = func.call @ld64(%next, %l) : (!llvm.ptr, i64) -> i64
        %c1n = arith.addi %c, %c1 : i64
        func.call @st64(%next, %l, %c1n) : (!llvm.ptr, i64, i64) -> ()
        %a = llvm.getelementptr %codes[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %t = arith.trunci %c : i64 to i16
        llvm.store %t, %a : i16, !llvm.ptr
      }
    }
    return
  }
}
