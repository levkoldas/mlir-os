// DEFLATE / zlib compressor tests (guest/lib/compress/deflate_enc.mlir,
// zlib_encode in zlib.mlir): round trips through the guest decoders.
//
// test_deflate_encode_roundtrip: six generated inputs (text-like lines, 70000
// xorshift bytes, 200000 zeros, a random 32768-byte block twice, random runs
// of 4 symbols, one byte) at levels 0, 1, 3, 4, 6 and 9: zlib_encode must
// succeed, zlib_decode must give the input back, deflate_encode's raw stream
// must inflate to it, and a second encoding must be byte-identical.  Sizes:
// incompressible data costs at most 5 bytes per block of 16383 symbols plus
// the 6-byte zlib frame and 5 spare bytes, zeros at level 9 fit in 300 bytes,
// the doubled block compresses below 33300 bytes at every level >= 1 (so a
// match at distance exactly 32768 was used), and level 9 beats level 1 on
// the text.  Empty input must be the 8 bytes CPython's zlib.compress(b'', 6)
// writes: 78 9C 03 00 00 00 00 01.
// test_deflate_encode_errors: level 10 -> -10, a too small cap -> -1 (both
// entry points), every cap below the encoded size of the text -> -1.
// test_zlib_segments: the text input as five segments of uneven sizes, one
// of them empty (zlib_encode's parallel independent segments, level 6):
// the last segment's @zend is the stream size; the stream inflates whole
// (zlib_decode with nseg 0) and segment by segment in parallel to the
// input; a second encoding is byte-identical; a segment end moved by one
// byte -> -8; a flipped trailer bit -> -9; descending segment ends -> -10.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @huff_lengths(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @zlib_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @zlib_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @deflate_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @inflate_stream(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @LEVELS(dense<[0, 1, 3, 4, 6, 9]> : tensor<6xi8>) : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @EMPTY6("\78\9C\03\00\00\00\00\01")
  llvm.mlir.global internal constant @PHRASE("pixel row 0000: the quick brown fox jumps over the lazy dog; ")

  llvm.mlir.global internal constant @weights(dense<[0, 1, 1, 2, 2, 2, 4, 4, 8, 8]> : tensor<10xi32>) : !llvm.array<10 x i32>
  llvm.mlir.global internal constant @unrestricted(dense<[0, 5, 5, 4, 4, 4, 3, 3, 2, 2]> : tensor<10xi8>) : !llvm.array<10 x i8>
  llvm.mlir.global internal constant @limited(dense<[0, 4, 4, 4, 4, 4, 4, 3, 2, 2]> : tensor<10xi8>) : !llvm.array<10 x i8>

  func.func @test_huff_lengths() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %w = llvm.mlir.addressof @weights : !llvm.ptr
    %lens = llvm.alloca %c10 x i8 : (i64) -> !llvm.ptr
    %a = llvm.mlir.addressof @unrestricted : !llvm.ptr
    %b = llvm.mlir.addressof @limited : !llvm.ptr
    %n1 = llvm.call @huff_lengths(%w, %c10, %c16, %lens) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %len1 = arith.cmpi eq, %n1, %c9 : i64
    %eq1 = func.call @t_memeq(%lens, %a, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok1 = arith.andi %len1, %eq1 : i1
    %r1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %n2 = llvm.call @huff_lengths(%w, %c10, %c4, %lens) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %len2 = arith.cmpi eq, %n2, %c9 : i64
    %eq2 = func.call @t_memeq(%lens, %b, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok2 = arith.andi %len2, %eq2 : i1
    %r2 = func.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
    %n3 = llvm.call @huff_lengths(%w, %c10, %c3, %lens) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi eq, %n3, %einval : i64
    %r3 = func.call @t_expect(%r2, %bad, %c3) : (i64, i1, i64) -> i64
    return %r3 : i64
  }

  // zlib_encode as one segment.
  func.func private @zenc(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %seg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %dp = llvm.getelementptr %seg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i64>
    llvm.store %n, %dp : i64, !llvm.ptr
    %r = llvm.call @zlib_encode(%dst, %cap, %src, %n, %level, %seg, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // zlib_decode of a whole stream.
  func.func private @zdec(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r = llvm.call @zlib_decode(%dst, %cap, %src, %n, %z, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // deflate_encode of a whole stream (last = 1).
  func.func private @denc(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = llvm.call @deflate_encode(%dst, %cap, %src, %n, %level, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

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
  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %t1 = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %t1 : i64
    %t2 = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %t2 : i64
    %t3 = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %t3 : i64
    return %x3 : i64
  }

  // Input kind k into a fresh buffer; returns (buffer, length).
  func.func private @gen(%k: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c48 = arith.constant 48 : i64
    %c61 = arith.constant 61 : i64
    %c255 = arith.constant 255 : i64
    %c511 = arith.constant 511 : i64
    %c32768 = arith.constant 32768 : i64
    %seed = arith.constant 88172645463325252 : i64
    %lens = arith.constant 200000 : i64
    %c70000 = arith.constant 70000 : i64
    %c65536 = arith.constant 65536 : i64
    %c40000 = arith.constant 40000 : i64
    %c24 = arith.constant 24 : i64
    %c1000 = arith.constant 1000 : i64
    %buf = llvm.call @alloc(%lens) : (i64) -> !llvm.ptr
    %phrase = llvm.mlir.addressof @PHRASE : !llvm.ptr
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %is1 = arith.cmpi eq, %k, %c1 : i64
    %is2 = arith.cmpi eq, %k, %c2 : i64
    %is3 = arith.cmpi eq, %k, %c3 : i64
    %is4 = arith.cmpi eq, %k, %c4 : i64
    %n = scf.if %is0 -> (i64) {
      // 40000 bytes of 61-byte lines with a 4-digit line number.
      scf.for %i = %c0 to %c40000 step %c1 : i64 {
        %line = arith.divui %i, %c61 : i64
        %col = arith.remui %i, %c61 : i64
        %ch = func.call @ld8(%phrase, %col) : (!llvm.ptr, i64) -> i64
        %c14 = arith.constant 14 : i64
        %dig = arith.cmpi ult, %col, %c14 : i64
        %c10b = arith.cmpi uge, %col, %c10 : i64
        %isd = arith.andi %dig, %c10b : i1
        %pw = arith.subi %c14, %col : i64
        %p1 = arith.subi %pw, %c1 : i64
        %div = scf.for %t = %c0 to %p1 step %c1 iter_args(%d = %c1) -> (i64) : i64 {
          %d10 = arith.muli %d, %c10 : i64
          scf.yield %d10 : i64
        }
        %q = arith.divui %line, %div : i64
        %dd = arith.remui %q, %c10 : i64
        %dc = arith.addi %dd, %c48 : i64
        %v = arith.select %isd, %dc, %ch : i64
        func.call @st8(%buf, %i, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %c40000 : i64
    } else {
      %n1 = scf.if %is1 -> (i64) {
        %u = scf.for %i = %c0 to %c70000 step %c1 iter_args(%x = %seed) -> (i64) : i64 {
          %x1 = func.call @xs(%x) : (i64) -> i64
          %b = arith.shrui %x1, %c24 : i64
          func.call @st8(%buf, %i, %b) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %x1 : i64
        }
        scf.yield %c70000 : i64
      } else {
        %n2 = scf.if %is2 -> (i64) {
          scf.for %i = %c0 to %lens step %c1 : i64 {
            func.call @st8(%buf, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
          }
          scf.yield %lens : i64
        } else {
          %n3 = scf.if %is3 -> (i64) {
            %u = scf.for %i = %c0 to %c32768 step %c1 iter_args(%x = %seed) -> (i64) : i64 {
              %x1 = func.call @xs(%x) : (i64) -> i64
              %b = arith.shrui %x1, %c24 : i64
              func.call @st8(%buf, %i, %b) : (!llvm.ptr, i64, i64) -> ()
              %j = arith.addi %i, %c32768 : i64
              func.call @st8(%buf, %j, %b) : (!llvm.ptr, i64, i64) -> ()
              scf.yield %x1 : i64
            }
            scf.yield %c65536 : i64
          } else {
            %n4 = scf.if %is4 -> (i64) {
              // Runs of 1..512 copies of one of 4 symbols.
              %r:2 = scf.while (%pos = %c0, %x = %seed) : (i64, i64) -> (i64, i64) {
                %lim = arith.constant 150000 : i64
                %m2 = arith.cmpi ult, %pos, %lim : i64
                scf.condition(%m2) %pos, %x : i64, i64
              } do {
              ^bb0(%pos: i64, %x: i64):
                %x1 = func.call @xs(%x) : (i64) -> i64
                %sym = arith.andi %x1, %c3 : i64
                %r9 = arith.shrui %x1, %c11 : i64
                %rl0 = arith.andi %r9, %c511 : i64
                %rl = arith.addi %rl0, %c1 : i64
                %end = arith.addi %pos, %rl : i64
                scf.for %i = %pos to %end step %c1 : i64 {
                  func.call @st8(%buf, %i, %sym) : (!llvm.ptr, i64, i64) -> ()
                }
                scf.yield %end, %x1 : i64, i64
              }
              scf.yield %r#0 : i64
            } else {
              %c65 = arith.constant 65 : i64
              func.call @st8(%buf, %c0, %c65) : (!llvm.ptr, i64, i64) -> ()
              scf.yield %c1 : i64
            }
            scf.yield %n4 : i64
          }
          scf.yield %n3 : i64
        }
        scf.yield %n2 : i64
      }
      scf.yield %n1 : i64
    }
    return %buf, %n : !llvm.ptr, i64
  }

  // Round trip of src[0, n) at level; returns the zlib stream size, or a
  // negative step number on failure.
  func.func private @roundtrip(%src: !llvm.ptr, %n: i64, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c1024 = arith.constant 1024 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %cm4 = arith.constant -4 : i64
    %c8 = arith.constant 8 : i64
    %over = arith.shrui %n, %c3 : i64
    %cap0 = arith.addi %n, %over : i64
    %cap = arith.addi %cap0, %c1024 : i64
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %z = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %z2 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %dcap = arith.addi %n, %c8 : i64
    %out = llvm.call @alloc(%dcap) : (i64) -> !llvm.ptr
    %zn = func.call @zenc(%z, %cap, %src, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok1 = arith.cmpi sgt, %zn, %c0 : i64
    %r = scf.if %ok1 -> (i64) {
      %dn = func.call @zdec(%out, %dcap, %z, %zn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %same_n = arith.cmpi eq, %dn, %n : i64
      %same = func.call @t_memeq(%out, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %ok2 = arith.andi %same_n, %same : i1
      %r2 = scf.if %ok2 -> (i64) {
        %zn2 = func.call @zenc(%z2, %cap, %src, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %eqn = arith.cmpi eq, %zn2, %zn : i64
        %eqb = func.call @t_memeq(%z, %z2, %zn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %det = arith.andi %eqn, %eqb : i1
        %r3 = scf.if %det -> (i64) {
          %rn = func.call @denc(%z2, %cap, %src, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %in = llvm.call @inflate_stream(%out, %dcap, %z2, %rn, %used, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %rawn = arith.cmpi eq, %in, %n : i64
          %raws = func.call @t_memeq(%out, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %rawok = arith.andi %rawn, %raws : i1
          %v = arith.select %rawok, %zn, %cm4 : i64
          scf.yield %v : i64
        } else {
          scf.yield %cm3 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %cm2 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    llvm.call @free(%z) : (!llvm.ptr) -> ()
    llvm.call @free(%z2) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_deflate_encode_roundtrip() -> i64 attributes {test.timeout_ms = 180000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c300 = arith.constant 300 : i64
    %c33300 = arith.constant 33300 : i64
    %c16382 = arith.constant 16382 : i64
    %c16383 = arith.constant 16383 : i64
    %true = arith.constant true
    %levels = llvm.mlir.addressof @LEVELS : !llvm.ptr
    %acc = scf.for %k = %c0 to %c6 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %g:2 = func.call @gen(%k) : (i64) -> (!llvm.ptr, i64)
      %res:3 = scf.for %li = %c0 to %c6 step %c1 iter_args(%b = %a, %s1 = %c0, %s9 = %c0) -> (i64, i64, i64) : i64 {
        %lv = func.call @ld8(%levels, %li) : (!llvm.ptr, i64) -> i64
        %sz = func.call @roundtrip(%g#0, %g#1, %lv) : (!llvm.ptr, i64, i64) -> i64
        %code0 = arith.muli %k, %c10 : i64
        %code1 = arith.addi %code0, %li : i64
        %code = arith.addi %code1, %c1 : i64
        %ok = arith.cmpi sgt, %sz, %c0 : i64
        %b1 = func.call @t_expect(%b, %ok, %code) : (i64, i1, i64) -> i64
        // Size bounds per kind.
        %is1 = arith.cmpi eq, %k, %c1 : i64
        %blocks0 = arith.addi %g#1, %c16382 : i64
        %blocks = arith.divui %blocks0, %c16383 : i64
        %ovh0 = arith.muli %blocks, %c5 : i64
        %ovh = arith.addi %ovh0, %c11 : i64
        %bound = arith.addi %g#1, %ovh : i64
        %inb = arith.cmpi ule, %sz, %bound : i64
        %nis1 = arith.xori %is1, %true : i1
        %okb = arith.ori %inb, %nis1 : i1
        %b2 = func.call @t_expect(%b1, %okb, %code) : (i64, i1, i64) -> i64
        %is2 = arith.cmpi eq, %k, %c2 : i64
        %l9 = arith.cmpi eq, %lv, %c9 : i64
        %z9 = arith.andi %is2, %l9 : i1
        %small = arith.cmpi ule, %sz, %c300 : i64
        %nz9 = arith.xori %z9, %true : i1
        %okz = arith.ori %small, %nz9 : i1
        %b3 = func.call @t_expect(%b2, %okz, %code) : (i64, i1, i64) -> i64
        %is3 = arith.cmpi eq, %k, %c3 : i64
        %lpos = arith.cmpi ne, %lv, %c0 : i64
        %w = arith.andi %is3, %lpos : i1
        %wsmall = arith.cmpi ult, %sz, %c33300 : i64
        %nw = arith.xori %w, %true : i1
        %okw = arith.ori %wsmall, %nw : i1
        %b4 = func.call @t_expect(%b3, %okw, %code) : (i64, i1, i64) -> i64
        %l1 = arith.cmpi eq, %lv, %c1 : i64
        %ns1 = arith.select %l1, %sz, %s1 : i64
        %ns9 = arith.select %l9, %sz, %s9 : i64
        scf.yield %b4, %ns1, %ns9 : i64, i64, i64
      }
      %is0 = arith.cmpi eq, %k, %c0 : i64
      %better = arith.cmpi ult, %res#2, %res#1 : i64
      %n0 = arith.xori %is0, %true : i1
      %okt = arith.ori %better, %n0 : i1
      %c90 = arith.constant 90 : i64
      %b5 = func.call @t_expect(%res#0, %okt, %c90) : (i64, i1, i64) -> i64
      llvm.call @free(%g#0) : (!llvm.ptr) -> ()
      scf.yield %b5 : i64
    }
    // Empty input, level 6.
    %c16 = arith.constant 16 : i64
    %c8 = arith.constant 8 : i64
    %c91 = arith.constant 91 : i64
    %buf = llvm.call @alloc(%c16) : (i64) -> !llvm.ptr
    %en = func.call @zenc(%buf, %c16, %buf, %c0, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %want = llvm.mlir.addressof @EMPTY6 : !llvm.ptr
    %elen = arith.cmpi eq, %en, %c8 : i64
    %eeq = func.call @t_memeq(%buf, %want, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %eok = arith.andi %elen, %eeq : i1
    %acc2 = func.call @t_expect(%acc, %eok, %c91) : (i64, i1, i64) -> i64
    %rt = func.call @roundtrip(%buf, %c0, %c9) : (!llvm.ptr, i64, i64) -> i64
    %c92 = arith.constant 92 : i64
    %rtok = arith.cmpi eq, %rt, %c8 : i64
    %acc3 = func.call @t_expect(%acc2, %rtok, %c92) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %acc3 : i64
  }

  func.func @test_deflate_encode_errors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %cm10 = arith.constant -10 : i64
    %cap = arith.constant 65536 : i64
    %g:2 = func.call @gen(%c0) : (i64) -> (!llvm.ptr, i64)
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %r1 = func.call @zenc(%out, %cap, %g#0, %g#1, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a1 = arith.cmpi eq, %r1, %cm10 : i64
    %acc1 = func.call @t_expect(%c0, %a1, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @denc(%out, %cap, %g#0, %g#1, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a2 = arith.cmpi eq, %r2, %cm10 : i64
    %acc2 = func.call @t_expect(%acc1, %a2, %c2) : (i64, i1, i64) -> i64
    %r3 = func.call @zenc(%out, %c5, %g#0, %g#1, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a3 = arith.cmpi eq, %r3, %cm1 : i64
    %acc3 = func.call @t_expect(%acc2, %a3, %c3) : (i64, i1, i64) -> i64
    %full = func.call @zenc(%out, %cap, %g#0, %g#1, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %fok = arith.cmpi sgt, %full, %c0 : i64
    %acc4 = func.call @t_expect(%acc3, %fok, %c4) : (i64, i1, i64) -> i64
    // Every cap below the stream size fails with -1 (sampled every 97 bytes
    // and the size - 1 itself).
    %c97 = arith.constant 97 : i64
    %acc5 = scf.for %k = %c0 to %full step %c97 iter_args(%a = %acc4) -> (i64) : i64 {
      %r = func.call @zenc(%out, %k, %g#0, %g#1, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %r, %cm1 : i64
      %an = func.call @t_expect(%a, %ok, %c5) : (i64, i1, i64) -> i64
      scf.yield %an : i64
    }
    %fm1 = arith.subi %full, %c1 : i64
    %r6 = func.call @zenc(%out, %fm1, %g#0, %g#1, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a6 = arith.cmpi eq, %r6, %cm1 : i64
    %acc6 = func.call @t_expect(%acc5, %a6, %c6) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%g#0) : (!llvm.ptr) -> ()
    return %acc6 : i64
  }

  // Stores segment k's data end.
  func.func private @set_dend(%segs: !llvm.ptr, %k: i64, %d: i64) {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %i0 = arith.muli %k, %c2 : i64
    %i = arith.addi %i0, %c1 : i64
    %p = llvm.getelementptr %segs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %d, %p : i64, !llvm.ptr
    return
  }

  func.func @test_zlib_segments() -> i64 attributes {test.timeout_ms = 120000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c1024 = arith.constant 1024 : i64
    %cm8 = arith.constant -8 : i64
    %cm9 = arith.constant -9 : i64
    %cm10 = arith.constant -10 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %g:2 = func.call @gen(%c0) : (i64) -> (!llvm.ptr, i64)
    %n = arith.addi %g#1, %c0 : i64
    %segs = llvm.alloca %c5 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %d0 = arith.divui %n, %c7 : i64
    %d2 = arith.divui %n, %c2 : i64
    %n3 = arith.muli %n, %c3 : i64
    %d3 = arith.divui %n3, %c4 : i64
    func.call @set_dend(%segs, %c0, %d0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_dend(%segs, %c1, %d0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_dend(%segs, %c2, %d2) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_dend(%segs, %c3, %d3) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_dend(%segs, %c4, %n) : (!llvm.ptr, i64, i64) -> ()
    %over = arith.shrui %n, %c3 : i64
    %cap0 = arith.addi %n, %over : i64
    %cap = arith.addi %cap0, %c1024 : i64
    %z = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %z2 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %dcap = arith.addi %n, %c8 : i64
    %out = llvm.call @alloc(%dcap) : (i64) -> !llvm.ptr
    %zn = llvm.call @zlib_encode(%z, %cap, %g#0, %n, %c6, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi sgt, %zn, %c0 : i64
    %a1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %lz = llvm.getelementptr %segs[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %lastz = llvm.load %lz : !llvm.ptr -> i64
    %ok2 = arith.cmpi eq, %lastz, %zn : i64
    %a2 = func.call @t_expect(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Whole, then by segments.
    %w = llvm.call @zlib_decode(%out, %dcap, %z, %zn, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %wn = arith.cmpi eq, %w, %n : i64
    %we = func.call @t_memeq(%out, %g#0, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %wok = arith.andi %wn, %we : i1
    %a3 = func.call @t_expect(%a2, %wok, %c3) : (i64, i1, i64) -> i64
    %u0 = llvm.call @memset(%out, %z8, %dcap) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %sd = llvm.call @zlib_decode(%out, %dcap, %z, %zn, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sn = arith.cmpi eq, %sd, %n : i64
    %se = func.call @t_memeq(%out, %g#0, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %sok = arith.andi %sn, %se : i1
    %a4 = func.call @t_expect(%a3, %sok, %c4) : (i64, i1, i64) -> i64
    // Deterministic.
    %zn2 = llvm.call @zlib_encode(%z2, %cap, %g#0, %n, %c6, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %dn = arith.cmpi eq, %zn2, %zn : i64
    %db = func.call @t_memeq(%z, %z2, %zn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %dok = arith.andi %dn, %db : i1
    %a5 = func.call @t_expect(%a4, %dok, %c5) : (i64, i1, i64) -> i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %exact = llvm.call @zlib_encode(%z2, %zn, %g#0, %n, %c6, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %fit = arith.cmpi eq, %exact, %zn : i64
    %same = func.call @t_memeq(%z, %z2, %zn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %okfit = arith.andi %fit, %same : i1
    %a9 = func.call @t_expect(%a5, %okfit, %c9) : (i64, i1, i64) -> i64
    // A segment end one byte off.
    %d2p = arith.addi %d2, %c1 : i64
    func.call @set_dend(%segs, %c2, %d2p) : (!llvm.ptr, i64, i64) -> ()
    %bad1 = llvm.call @zlib_decode(%out, %dcap, %z, %zn, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @set_dend(%segs, %c2, %d2) : (!llvm.ptr, i64, i64) -> ()
    %b1ok = arith.cmpi eq, %bad1, %cm8 : i64
    %a6 = func.call @t_expect(%a9, %b1ok, %c6) : (i64, i1, i64) -> i64
    // A flipped trailer bit.
    %tl = arith.subi %zn, %c1 : i64
    %tb = func.call @ld8(%z, %tl) : (!llvm.ptr, i64) -> i64
    %tf = arith.xori %tb, %c1 : i64
    func.call @st8(%z, %tl, %tf) : (!llvm.ptr, i64, i64) -> ()
    %bad2 = llvm.call @zlib_decode(%out, %dcap, %z, %zn, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %b2ok = arith.cmpi eq, %bad2, %cm9 : i64
    %a7 = func.call @t_expect(%a6, %b2ok, %c7) : (i64, i1, i64) -> i64
    %short = arith.subi %zn, %c1 : i64
    %overcap = llvm.call @zlib_encode(%z2, %short, %g#0, %n, %c6, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %fail = arith.cmpi eq, %overcap, %cm1 : i64
    %a10 = func.call @t_expect(%a7, %fail, %c10) : (i64, i1, i64) -> i64
    // Descending ends.
    func.call @set_dend(%segs, %c3, %d0) : (!llvm.ptr, i64, i64) -> ()
    %bad3 = llvm.call @zlib_encode(%z2, %cap, %g#0, %n, %c6, %segs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %b3ok = arith.cmpi eq, %bad3, %cm10 : i64
    %a8 = func.call @t_expect(%a10, %b3ok, %c8) : (i64, i1, i64) -> i64
    llvm.call @free(%z) : (!llvm.ptr) -> ()
    llvm.call @free(%z2) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%g#0) : (!llvm.ptr) -> ()
    return %a8 : i64
  }
}
