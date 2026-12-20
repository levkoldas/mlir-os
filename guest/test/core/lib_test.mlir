// Memory primitives (guest/core/lib.mlir).
//
// test_lib_memcpy_paths: memcpy and memset at every length 0..300 and
// around the REP and streaming thresholds, with aligned and unaligned
// buffers, against byte loops with destination guards.
// test_lib_memcpy_rate prints "bench: memcpy|memset|memmove <n> <cycles/byte
// x 100>" (best of 20, warm; memmove of non-overlapping buffers) for each
// size class.
// test_lib_memmove: every shift -9..9 and length 0..140 inside a 256-byte
// buffer (the memcpy paths up to 64 bytes, the overlapping word loops
// above), against a copy through a separate buffer.
// test_lib_memcmp: equal ranges compare 0; a single difference at every
// position 0..39 of 40 bytes gives the unsigned byte difference (0x01 vs
// 0xF0 both ways).
// test_lib_strlen: lengths 0..24 at every start alignment 0..7.
// test_lib_bench: cycles per byte of memmove, memcmp and strlen over 64 KiB
// against byte loops (best of 5), printed as
// "bench: <op> <byte loop> -> <word> cycles/byte".  LLVM vectorises the
// byte copy loop (no early exit), so memmove's reference is already wide;
// the early-exit loops of memcmp and strlen stay byte-wise.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.mlir.global external @mem_nt_threshold() : i64
  llvm.mlir.global internal constant @m_cpy("bench: memcpy \00")
  llvm.mlir.global internal constant @m_set("bench: memset \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @sizes(dense<[2047, 2048, 2049, 4095, 4096, 4097, 65543]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @rsizes(dense<[64, 256, 1024, 2048, 4096, 8192, 65536, 1048576]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_move("bench: memmove \00")
  llvm.mlir.global internal constant @m_cmp("bench: memcmp \00")
  llvm.mlir.global internal constant @m_len("bench: strlen \00")
  llvm.mlir.global internal constant @m_arrow(" -> \00")
  llvm.mlir.global internal constant @m_unit(" cycles/byte\0A\00")

  // Byte i of the test pattern.
  func.func private @pat(%i: i64) -> i8 {
    %m = arith.constant 131 : i64
    %a = arith.constant 7 : i64
    %x = arith.muli %i, %m : i64
    %y = arith.addi %x, %a : i64
    %c8 = arith.constant 8 : i64
    %hi = arith.shrui %i, %c8 : i64
    %mix = arith.xori %y, %hi : i64
    %b = arith.trunci %mix : i64 to i8
    return %b : i8
  }
  func.func private @fill(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = func.call @pat(%i) : (i64) -> i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    return
  }

  // Byte-loop references, kept as loops and out of line.
  func.func private @ref_copy(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) attributes {llvm.passthrough = ["no-builtins", "noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ps = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pd = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %ps : !llvm.ptr -> i8
      llvm.store %v, %pd : i8, !llvm.ptr
    }
    return
  }
  func.func private @ref_cmp(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i64 attributes {llvm.passthrough = ["no-builtins", "noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %n : i64
      %same = scf.if %more -> (i1) {
        %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %va = llvm.load %pa : !llvm.ptr -> i8
        %vb = llvm.load %pb : !llvm.ptr -> i8
        %eq = arith.cmpi eq, %va, %vb : i8
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %r : i64
  }
  func.func private @ref_len(%s: !llvm.ptr) -> i64 attributes {llvm.passthrough = ["no-builtins", "noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i8
    %n = scf.while (%i = %c0) : (i64) -> i64 {
      %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p : !llvm.ptr -> i8
      %more = arith.cmpi ne, %v, %z : i8
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %n : i64
  }

  func.func @test_lib_memmove() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c141 = arith.constant 141 : i64
    %c64 = arith.constant 64 : i64
    %size = arith.constant 256 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %tmp = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %m9 = arith.constant -9 : i64
    %c10 = arith.constant 10 : i64
    %err = scf.for %sh = %m9 to %c10 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = scf.for %n = %c0 to %c141 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        func.call @fill(%buf, %size) : (!llvm.ptr, i64) -> ()
        func.call @fill(%want, %size) : (!llvm.ptr, i64) -> ()
        %do = arith.addi %c64, %sh : i64
        %s = llvm.getelementptr %buf[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %buf[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ws = llvm.getelementptr %want[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %wd = llvm.getelementptr %want[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @ref_copy(%tmp, %ws, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @ref_copy(%wd, %tmp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %r = llvm.call @memmove(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %diff = func.call @ref_cmp(%buf, %want, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %diff, %size : i64
        %ret = llvm.icmp "eq" %r, %d : !llvm.ptr
        %ok = arith.andi %same, %ret : i1
        %a = llvm.call @t_expect(%acc2, %ok, %c1) : (i64, i1, i64) -> i64
        scf.yield %a : i64
      }
      scf.yield %e : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    return %err : i64
  }

  func.func @test_lib_memcmp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 40 : i64
    %a = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    func.call @fill(%a, %n) : (!llvm.ptr, i64) -> ()
    func.call @fill(%b, %n) : (!llvm.ptr, i64) -> ()
    %eq0 = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq = arith.extsi %eq0 : i32 to i64
    %r0 = llvm.call @t_expect_eq(%c0, %eq, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %lo = arith.constant 1 : i8
    %hi = arith.constant -16 : i8
    %want = arith.constant -239 : i64      // 0x01 - 0xF0
    %wantr = arith.constant 239 : i64
    %r = scf.for %p = %c0 to %n step %c1 iter_args(%acc = %r0) -> (i64) : i64 {
      func.call @fill(%a, %n) : (!llvm.ptr, i64) -> ()
      func.call @fill(%b, %n) : (!llvm.ptr, i64) -> ()
      %pa = llvm.getelementptr %a[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %b[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %lo, %pa : i8, !llvm.ptr
      llvm.store %hi, %pb : i8, !llvm.ptr
      %d0 = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %d1 = llvm.call @memcmp(%b, %a, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      // Only the bytes before p: equal.
      %d2 = llvm.call @memcmp(%a, %b, %p) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %x0 = arith.extsi %d0 : i32 to i64
      %x1 = arith.extsi %d1 : i32 to i64
      %x2 = arith.extsi %d2 : i32 to i64
      %a1 = llvm.call @t_expect_eq(%acc, %x0, %want, %c2) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %x1, %wantr, %c3) : (i64, i64, i64, i64) -> i64
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %x2, %c0, %c4) : (i64, i64, i64, i64) -> i64
      scf.yield %a3 : i64
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_lib_strlen() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c25 = arith.constant 25 : i64
    %size = arith.constant 64 : i64
    %x = arith.constant 120 : i8
    %z = arith.constant 0 : i8
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %r = scf.for %al = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = scf.for %len = %c0 to %c25 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %f = llvm.call @memset(%buf, %x, %size) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %s = llvm.getelementptr %buf[%al] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %t = llvm.getelementptr %s[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %z, %t : i8, !llvm.ptr
        %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
        %a = llvm.call @t_expect_eq(%acc2, %n, %len, %c1) : (i64, i64, i64, i64) -> i64
        scf.yield %a : i64
      }
      scf.yield %e : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // v / 100 with two decimals.
  func.func private @put_cents(%v: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %q = arith.divui %v, %c100 : i64
    %r = arith.remui %v, %c100 : i64
    llvm.call @putu64(%q) : (i64) -> ()
    %dot = arith.constant 46 : i8
    llvm.call @putc(%dot) : (i8) -> ()
    %t = arith.divui %r, %c10 : i64
    %o = arith.remui %r, %c10 : i64
    %t48 = arith.addi %t, %c48 : i64
    %o48 = arith.addi %o, %c48 : i64
    %t8 = arith.trunci %t48 : i64 to i8
    %o8 = arith.trunci %o48 : i64 to i8
    llvm.call @putc(%t8) : (i8) -> ()
    llvm.call @putc(%o8) : (i8) -> ()
    return
  }
  func.func private @report(%msg: !llvm.ptr, %ref: i64, %word: i64, %n: i64) {
    %c100 = arith.constant 100 : i64
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r100 = arith.muli %ref, %c100 : i64
    %rc = arith.divui %r100, %n : i64
    func.call @put_cents(%rc) : (i64) -> ()
    %ma = llvm.mlir.addressof @m_arrow : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    %w100 = arith.muli %word, %c100 : i64
    %wc = arith.divui %w100, %n : i64
    func.call @put_cents(%wc) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_lib_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %n = arith.constant 65536 : i64
    %max = arith.constant 9223372036854775807 : i64
    %nb = arith.constant 65544 : i64
    %a = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @fill(%a, %n) : (!llvm.ptr, i64) -> ()
    // Destination one byte off, so the word loops run unaligned.
    %b1 = llvm.getelementptr %b[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // The results feed a checksum, so no timed call is dead code.
    %t:7 = scf.for %i = %c0 to %c5 step %c1 iter_args(%m0 = %max, %m1 = %max, %c0r = %max, %c1r = %max, %l0 = %max, %l1 = %max, %chk = %c0) -> (i64, i64, i64, i64, i64, i64, i64) : i64 {
      %s0 = native.rdtsc
      func.call @ref_copy(%b1, %a, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s1 = native.rdtsc
      %mv = llvm.call @memmove(%b1, %a, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %s2 = native.rdtsc
      %rc = func.call @ref_cmp(%a, %b1, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %s3 = native.rdtsc
      %wc = llvm.call @memcmp(%a, %b1, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %s4 = native.rdtsc
      // A 64 KiB string: 'x' bytes then the terminator.
      %xb = arith.constant 120 : i8
      %f = llvm.call @memset(%b, %xb, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %zb = arith.constant 0 : i8
      %tp = llvm.getelementptr %b[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %zb, %tp : i8, !llvm.ptr
      %s5 = native.rdtsc
      %rl = func.call @ref_len(%b) : (!llvm.ptr) -> i64
      %s6 = native.rdtsc
      %wl = llvm.call @strlen(%b) : (!llvm.ptr) -> i64
      %s7 = native.rdtsc
      %d0 = arith.subi %s1, %s0 : i64
      %d1 = arith.subi %s2, %s1 : i64
      %d2 = arith.subi %s3, %s2 : i64
      %d3 = arith.subi %s4, %s3 : i64
      %d4 = arith.subi %s6, %s5 : i64
      %d5 = arith.subi %s7, %s6 : i64
      %n0 = arith.minui %m0, %d0 : i64
      %n1 = arith.minui %m1, %d1 : i64
      %n2 = arith.minui %c0r, %d2 : i64
      %n3 = arith.minui %c1r, %d3 : i64
      %n4 = arith.minui %l0, %d4 : i64
      %n5 = arith.minui %l1, %d5 : i64
      %wc64 = arith.extsi %wc : i32 to i64
      %k0 = arith.addi %chk, %rc : i64
      %k1 = arith.addi %k0, %wc64 : i64
      %k2 = arith.addi %k1, %rl : i64
      %k3 = arith.addi %k2, %wl : i64
      scf.yield %n0, %n1, %n2, %n3, %n4, %n5, %k3 : i64, i64, i64, i64, i64, i64, i64
    }
    // Per round: ref_cmp n (no difference), memcmp 0, both lengths n.
    %c15 = arith.constant 15 : i64
    %want = arith.muli %n, %c15 : i64
    %c3 = arith.constant 3 : i64
    %rk = llvm.call @t_expect_eq(%c0, %t#6, %want, %c3) : (i64, i64, i64, i64) -> i64
    // The last round's results: memcmp of a copy is 0, strlen is n.
    func.call @fill(%a, %n) : (!llvm.ptr, i64) -> ()
    %mv = llvm.call @memmove(%b1, %a, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %wc = llvm.call @memcmp(%a, %b1, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %wc64 = arith.extsi %wc : i32 to i64
    %r0 = llvm.call @t_expect_eq(%rk, %wc64, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %xb = arith.constant 120 : i8
    %f = llvm.call @memset(%b, %xb, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %zb = arith.constant 0 : i8
    %tp = llvm.getelementptr %b[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %zb, %tp : i8, !llvm.ptr
    %wl = llvm.call @strlen(%b) : (!llvm.ptr) -> i64
    %c2 = arith.constant 2 : i64
    %r1 = llvm.call @t_expect_eq(%r0, %wl, %n, %c2) : (i64, i64, i64, i64) -> i64
    %mm = llvm.mlir.addressof @m_move : !llvm.ptr
    func.call @report(%mm, %t#0, %t#1, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    %mc = llvm.mlir.addressof @m_cmp : !llvm.ptr
    func.call @report(%mc, %t#2, %t#3, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    %ml = llvm.mlir.addressof @m_len : !llvm.ptr
    func.call @report(%ml, %t#4, %t#5, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %r1 : i64
  }

  // memcpy and memset of n bytes into b + off (b has n + 64 bytes, guards
  // of 0xEE around the destination) against byte loops: 0 or the failing
  // check (1 copy, 2 set, 3 guard).
  func.func private @check_one(%src: !llvm.ptr, %b: !llvm.ptr, %n: i64, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %g = arith.constant -18 : i8
    %all = arith.addi %n, %c64 : i64
    "llvm.intr.memset"(%b, %g, %all) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %d = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = llvm.call @memcpy(%d, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ret = llvm.icmp "eq" %r, %d : !llvm.ptr
    %badret = arith.select %ret, %c0, %c1 : i64
    %bad1 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %badret) -> (i64) : i64 {
      %x = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %y = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xv = llvm.load %x : !llvm.ptr -> i8
      %yv = llvm.load %y : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %xv, %yv : i8
      %e2 = arith.select %ne, %c1, %e : i64
      scf.yield %e2 : i64
    }
    %v = arith.constant 90 : i8
    %r2 = llvm.call @memset(%d, %v, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %bad2 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %x = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xv = llvm.load %x : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %xv, %v : i8
      %e2 = arith.select %ne, %c2, %e : i64
      scf.yield %e2 : i64
    }
    // Guards: [0, off) and [off + n, n + 64).
    %end = arith.addi %off, %n : i64
    %bad3a = scf.for %i = %c0 to %off step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %x = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xv = llvm.load %x : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %xv, %g : i8
      %e2 = arith.select %ne, %c3, %e : i64
      scf.yield %e2 : i64
    }
    %bad3 = scf.for %i = %end to %all step %c1 iter_args(%e = %bad3a) -> (i64) : i64 {
      %x = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xv = llvm.load %x : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %xv, %g : i8
      %e2 = arith.select %ne, %c3, %e : i64
      scf.yield %e2 : i64
    }
    %s1 = arith.maxui %bad1, %bad2 : i64
    %s = arith.maxui %s1, %bad3 : i64
    return %s : i64
  }

  func.func private @check_sizes(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %src = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %r = scf.for %off = %c0 to %c5 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %x = func.call @check_one(%src, %b, %n, %off) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %m = arith.maxui %e, %x : i64
      scf.yield %m : i64
    }
    return %r : i64
  }

  func.func @test_lib_memcpy_paths() -> i64 attributes {test.cases = "base,cpu-novex,cpu-legacy"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c301 = arith.constant 301 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %big = arith.constant 70000 : i64
    %a = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    func.call @fill(%a, %big) : (!llvm.ptr, i64) -> ()
    %r1 = scf.for %n = %c0 to %c301 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %x = func.call @check_sizes(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m = arith.maxui %e, %x : i64
      scf.yield %m : i64
    }
    %sz = llvm.mlir.addressof @sizes : !llvm.ptr
    %r2 = scf.for %i = %c0 to %c7 step %c1 iter_args(%e = %r1) -> (i64) : i64 {
      %p = llvm.getelementptr %sz[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %p : !llvm.ptr -> i64
      %x = func.call @check_sizes(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m = arith.maxui %e, %x : i64
      scf.yield %m : i64
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    // Streaming: threshold + 4099 bytes when the threshold is known.
    %tp = llvm.mlir.addressof @mem_nt_threshold : !llvm.ptr
    %t = llvm.load %tp : !llvm.ptr -> i64
    %lim = arith.constant 268435456 : i64
    %known = arith.cmpi ult, %t, %lim : i64
    %r3 = scf.if %known -> (i64) {
      %extra = arith.constant 4099 : i64
      %n = arith.addi %t, %extra : i64
      %n2 = arith.addi %n, %c64 : i64
      %a2 = llvm.call @alloc(%n2) : (i64) -> !llvm.ptr
      %b2 = llvm.call @alloc(%n2) : (i64) -> !llvm.ptr
      func.call @fill(%a2, %n2) : (!llvm.ptr, i64) -> ()
      %src = llvm.getelementptr %a2[3] : (!llvm.ptr) -> !llvm.ptr, i8
      %full = func.call @check_one(%src, %b2, %n, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %half = arith.shrui %t, %c1 : i64
      %aligned = func.call @check_one(%a2, %b2, %half, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %plus = arith.addi %half, %c1 : i64
      %c63 = arith.constant 63 : i64
      %shifted = func.call @check_one(%a2, %b2, %plus, %c63) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %pair = arith.maxui %aligned, %shifted : i64
      %x = arith.maxui %full, %pair : i64
      llvm.call @free(%a2) : (!llvm.ptr) -> ()
      llvm.call @free(%b2) : (!llvm.ptr) -> ()
      %x10 = arith.addi %x, %c10 : i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      %v = arith.select %ok, %c0, %x10 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %r = arith.maxui %r2, %r3 : i64
    return %r : i64
  }

  func.func private @rate_line(%m: !llvm.ptr, %n: i64, %cyc: i64) {
    %c100 = arith.constant 100 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    %c = arith.muli %cyc, %c100 : i64
    %r = arith.divui %c, %n : i64
    llvm.call @putu64(%r) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_lib_memcpy_rate() -> i64 attributes {test.cases = "base,cpu-legacy"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant 9223372036854775807 : i64
    %tp = llvm.mlir.addressof @mem_nt_threshold : !llvm.ptr
    %t = llvm.load %tp : !llvm.ptr -> i64
    %lim = arith.constant 268435456 : i64
    %known = arith.cmpi ult, %t, %lim : i64
    %mb = arith.constant 1048576 : i64
    %ntn0 = arith.addi %t, %mb : i64
    %ntn = arith.select %known, %ntn0, %mb : i64
    %a = llvm.call @alloc(%ntn) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%ntn) : (i64) -> !llvm.ptr
    func.call @fill(%a, %ntn) : (!llvm.ptr, i64) -> ()
    %rs = llvm.mlir.addressof @rsizes : !llvm.ptr
    %c9 = arith.constant 9 : i64
    %mc = llvm.mlir.addressof @m_cpy : !llvm.ptr
    %msx = llvm.mlir.addressof @m_set : !llvm.ptr
    scf.for %i = %c0 to %c9 step %c1 : i64 {
      %last = arith.cmpi eq, %i, %c8 : i64
      %n = scf.if %last -> (i64) {
        scf.yield %ntn : i64
      } else {
        %p = llvm.getelementptr %rs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      %c20 = arith.constant 20 : i64
      %best:3 = scf.for %k = %c0 to %c20 step %c1 iter_args(%bc = %max, %bs = %max, %bm = %max) -> (i64, i64, i64) : i64 {
        %t0 = native.rdtsc
        %r = llvm.call @memcpy(%b, %a, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %t1 = native.rdtsc
        %v = arith.constant 7 : i8
        %r2 = llvm.call @memset(%b, %v, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %t2 = native.rdtsc
        %r3 = llvm.call @memmove(%b, %a, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %t3 = native.rdtsc
        %d1 = arith.subi %t1, %t0 : i64
        %d2 = arith.subi %t2, %t1 : i64
        %d3 = arith.subi %t3, %t2 : i64
        %n1 = arith.minui %bc, %d1 : i64
        %n2 = arith.minui %bs, %d2 : i64
        %n3 = arith.minui %bm, %d3 : i64
        scf.yield %n1, %n2, %n3 : i64, i64, i64
      }
      func.call @rate_line(%mc, %n, %best#0) : (!llvm.ptr, i64, i64) -> ()
      func.call @rate_line(%msx, %n, %best#1) : (!llvm.ptr, i64, i64) -> ()
      %mm = llvm.mlir.addressof @m_move : !llvm.ptr
      func.call @rate_line(%mm, %n, %best#2) : (!llvm.ptr, i64, i64) -> ()
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
