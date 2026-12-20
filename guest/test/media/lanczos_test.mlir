// Lanczos-3 cover scaling (media/lanczos.mlir).  test_lanczos_cover
// checks: a uniform image stays exactly uniform when shrunk (the taps sum
// to one exactly); a 400 x 100 image covering 100 x 100 is its centre
// 100 columns, pixel for pixel (scale 1: integer-aligned taps are the
// identity); a one-pixel checkerboard shrunk 4x is a flat mid grey (the
// stretched kernel removes what bilinear sampling would alias into a
// pattern); a 1 x 1 image fills a 3 x 2 one; sides outside
// 1..LZ_MAX_SIDE are -EINVAL.  test_lanczos_digest pins the output of
// the pattern shrunk (333 x 211 to cover 130 x 77: rows of 16 vector
// steps and a scalar rest of 2) and enlarged (37 x 23 to cover 101 x 67)
// by its FNV-1a 64 hash, the values of the scalar implementation the
// vector passes replaced (bit-exact integer sums).  test_lanczos_bench scales a 4000 x 3000
// image to cover 1920 x 1080 three times and prints the fastest, then a
// 640 x 480 image to cover 320 x 180 fifty times (short runs: the fastest
// is one the host did not preempt):
//   lanczos: 4000x3000 -> 1920x1080 <us> us
//   lanczos: 640x480 -> 320x180 best of 50 <us> us
// Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @lanczos_cover(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.mlir.global internal constant @m_bench("lanczos: 4000x3000 -> 1920x1080 \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_us(" us\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_bench_small("lanczos: 640x480 -> 320x180 best of 50 \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_digest("lanczos: digest \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_sp(" \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_nl("\0A\00") {alignment = 1 : i64}

  // A test pattern pixel.
  func.func private @pat(%x: i64, %y: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %op = arith.constant 4278190080 : i64
    %r = arith.andi %x, %c255 : i64
    %g = arith.andi %y, %c255 : i64
    %b0 = arith.muli %x, %c7 : i64
    %b1 = arith.muli %y, %c3 : i64
    %b2 = arith.addi %b0, %b1 : i64
    %b = arith.andi %b2, %c255 : i64
    %rs = arith.shli %r, %c16 : i64
    %gs = arith.shli %g, %c8 : i64
    %v0 = arith.ori %op, %rs : i64
    %v1 = arith.ori %v0, %gs : i64
    %v = arith.ori %v1, %b : i64
    return %v : i64
  }

  // A w x h image of words from kind: 0 uniform 0xFF336699, 1 the
  // pattern, 2 a one-pixel black / white checkerboard.
  func.func private @image(%w: i64, %h: i64, %kind: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.muli %w, %h : i64
    %b = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    %flat = arith.constant 4281558681 : i64
    %white = arith.constant 4294967295 : i64
    %black = arith.constant 4278190080 : i64
    scf.for %y = %c0 to %h step %c1 : i64 {
      scf.for %x = %c0 to %w step %c1 : i64 {
        %p = func.call @pat(%x, %y) : (i64, i64) -> i64
        %s = arith.addi %x, %y : i64
        %odd = arith.andi %s, %c1 : i64
        %isodd = arith.cmpi ne, %odd, %c0 : i64
        %chk = arith.select %isodd, %white, %black : i64
        %is0 = arith.cmpi eq, %kind, %c0 : i64
        %is1 = arith.cmpi eq, %kind, %c1 : i64
        %v1 = arith.select %is1, %p, %chk : i64
        %v = arith.select %is0, %flat, %v1 : i64
        %row = arith.muli %y, %w : i64
        %i = arith.addi %row, %x : i64
        %q = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v32 = arith.trunci %v : i64 to i32
        llvm.store %v32, %q : i32, !llvm.ptr
      }
    }
    return %px : !llvm.ptr
  }

  func.func private @word(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v32 = llvm.load %q : !llvm.ptr -> i32
    %v = arith.extui %v32 : i32 to i64
    return %v : i64
  }

  func.func @test_lanczos_cover() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c200 = arith.constant 200 : i64
    %c256 = arith.constant 256 : i64
    %c300 = arith.constant 300 : i64
    %c400 = arith.constant 400 : i64
    %true = arith.constant true
    %flat = arith.constant 4281558681 : i64
    %dst = llvm.call @alloc(%c400) : (i64) -> !llvm.ptr
    %big = arith.constant 40000 : i64
    %dst2 = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    // Uniform, shrunk to 64 x 48.
    %u = func.call @image(%c300, %c200, %c0) : (i64, i64, i64) -> !llvm.ptr
    %ub = arith.constant 12288 : i64
    %ud = llvm.call @alloc(%ub) : (i64) -> !llvm.ptr
    %e0 = llvm.call @lanczos_cover(%u, %c300, %c200, %ud, %c64, %c48) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %e0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %un = arith.constant 3072 : i64
    %uf = scf.for %i = %c0 to %un step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %v = func.call @word(%ud, %i) : (!llvm.ptr, i64) -> i64
      %eq = arith.cmpi eq, %v, %flat : i64
      %ok1 = arith.andi %ok, %eq : i1
      scf.yield %ok1 : i1
    }
    %a1 = func.call @t_expect(%a0, %uf, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%u) : (!llvm.ptr) -> ()
    llvm.call @free(%ud) : (!llvm.ptr) -> ()
    // Cover crop at scale 1: the centre 100 columns of 400 x 100.
    %p = func.call @image(%c400, %c100, %c1) : (i64, i64, i64) -> !llvm.ptr
    %e1 = llvm.call @lanczos_cover(%p, %c400, %c100, %dst2, %c100, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %e1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %cf = scf.for %y = %c0 to %c100 step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %r = scf.for %x = %c0 to %c100 step %c1 iter_args(%ok2 = %ok) -> (i1) : i64 {
        %row = arith.muli %y, %c100 : i64
        %i = arith.addi %row, %x : i64
        %v = func.call @word(%dst2, %i) : (!llvm.ptr, i64) -> i64
        %sx = arith.addi %x, %c150 : i64
        %w = func.call @pat(%sx, %y) : (i64, i64) -> i64
        %eq = arith.cmpi eq, %v, %w : i64
        %ok3 = arith.andi %ok2, %eq : i1
        scf.yield %ok3 : i1
      }
      scf.yield %r : i1
    }
    %a3 = func.call @t_expect(%a2, %cf, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    // Checkerboard 256 x 256 shrunk to 64 x 64: every channel 124..131.
    %ck = func.call @image(%c256, %c256, %c2) : (i64, i64, i64) -> !llvm.ptr
    %ckb = arith.constant 16384 : i64
    %ckd = llvm.call @alloc(%ckb) : (i64) -> !llvm.ptr
    %e2 = llvm.call @lanczos_cover(%ck, %c256, %c256, %ckd, %c64, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %e2, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %ckn = arith.constant 4096 : i64
    %lo = arith.constant 124 : i64
    %hi = arith.constant 131 : i64
    %c255 = arith.constant 255 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %gf = scf.for %i = %c0 to %ckn step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %v = func.call @word(%ckd, %i) : (!llvm.ptr, i64) -> i64
      %r = scf.for %k = %c0 to %c24 step %c8 iter_args(%ok2 = %ok) -> (i1) : i64 {
        %s = arith.shrui %v, %k : i64
        %ch = arith.andi %s, %c255 : i64
        %a = arith.cmpi sge, %ch, %lo : i64
        %b = arith.cmpi sle, %ch, %hi : i64
        %in = arith.andi %a, %b : i1
        %ok3 = arith.andi %ok2, %in : i1
        scf.yield %ok3 : i1
      }
      scf.yield %r : i1
    }
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect(%a4, %gf, %c6) : (i64, i1, i64) -> i64
    llvm.call @free(%ck) : (!llvm.ptr) -> ()
    llvm.call @free(%ckd) : (!llvm.ptr) -> ()
    // 1 x 1 to 3 x 2.
    %one = func.call @image(%c1, %c1, %c1) : (i64, i64, i64) -> !llvm.ptr
    %e3 = llvm.call @lanczos_cover(%one, %c1, %c1, %dst, %c3, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %e3, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %p00 = func.call @pat(%c0, %c0) : (i64, i64) -> i64
    %c6n = arith.constant 6 : i64
    %of = scf.for %i = %c0 to %c6n step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %v = func.call @word(%dst, %i) : (!llvm.ptr, i64) -> i64
      %eq = arith.cmpi eq, %v, %p00 : i64
      %ok1 = arith.andi %ok, %eq : i1
      scf.yield %ok1 : i1
    }
    %c9 = arith.constant 9 : i64
    %a7 = func.call @t_expect(%a6, %of, %c9) : (i64, i1, i64) -> i64
    // Bad sides.
    %einval = arith.constant -22 : i64
    %e4 = llvm.call @lanczos_cover(%one, %c0, %c1, %dst, %c3, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %huge = arith.constant 32769 : i64
    %e5 = llvm.call @lanczos_cover(%one, %c1, %c1, %dst, %huge, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %a8 = func.call @t_expect_eq(%a7, %e4, %einval, %c10) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %e5, %einval, %c11) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%one) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%dst2) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  // FNV-1a 64 over n words.
  func.func private @fnv(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %basis = arith.constant -3750763034362895579 : i64
    %prime = arith.constant 1099511628211 : i64
    %h = scf.for %i = %c0 to %n step %c1 iter_args(%a = %basis) -> (i64) : i64 {
      %v = func.call @word(%p, %i) : (!llvm.ptr, i64) -> i64
      %x = arith.xori %a, %v : i64
      %m = arith.muli %x, %prime : i64
      scf.yield %m : i64
    }
    return %h : i64
  }

  // The FNV-1a hash of the pattern sw x sh covering dw x dh.
  func.func private @cover_hash(%sw: i64, %sh: i64, %dw: i64, %dh: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %src = func.call @image(%sw, %sh, %c1) : (i64, i64, i64) -> !llvm.ptr
    %n = arith.muli %dw, %dh : i64
    %b = arith.muli %n, %c4 : i64
    %dst = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    %e = llvm.call @lanczos_cover(%src, %sw, %sh, %dst, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %h = func.call @fnv(%dst, %n) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %h : i64
  }

  func.func @test_lanczos_digest() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c23 = arith.constant 23 : i64
    %c37 = arith.constant 37 : i64
    %c67 = arith.constant 67 : i64
    %c77 = arith.constant 77 : i64
    %c101 = arith.constant 101 : i64
    %c130 = arith.constant 130 : i64
    %c211 = arith.constant 211 : i64
    %c333 = arith.constant 333 : i64
    %h1 = func.call @cover_hash(%c333, %c211, %c130, %c77) : (i64, i64, i64, i64) -> i64
    %h2 = func.call @cover_hash(%c37, %c23, %c101, %c67) : (i64, i64, i64, i64) -> i64
    %m = llvm.mlir.addressof @m_digest : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puthex(%h1) : (i64) -> ()
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @puthex(%h2) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    // 0xf93a112a7f6ff938, 0xea1f1ff0ad010d16.
    %w1 = arith.constant -488058735391934152 : i64
    %w2 = arith.constant -1576506226001244906 : i64
    %a0 = func.call @t_expect_eq(%c0, %h1, %w1, %c1) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %h2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    return %a1 : i64
  }

  func.func @test_lanczos_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c1000 = arith.constant 1000 : i64
    %sw = arith.constant 4000 : i64
    %sh = arith.constant 3000 : i64
    %dw = arith.constant 1920 : i64
    %dh = arith.constant 1080 : i64
    %big = arith.constant 9223372036854775807 : i64
    %src = func.call @image(%sw, %sh, %c1) : (i64, i64, i64) -> !llvm.ptr
    %n = arith.muli %dw, %dh : i64
    %b = arith.muli %n, %c4 : i64
    %dst = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%best = %big, %e = %c0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %x = llvm.call @lanczos_cover(%src, %sw, %sh, %dst, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %best, %dt : i64
      %e1 = func.call @t_expect_eq(%e, %x, %c0, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %b1, %e1 : i64, i64
    }
    %m = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %us = arith.divui %r#0, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    // A small cover, best of 50: short runs, so the minimum is a run the
    // host did not preempt (wall times of the large one vary 5x on a
    // loaded host).
    %c50 = arith.constant 50 : i64
    %c2 = arith.constant 2 : i64
    %ssw = arith.constant 640 : i64
    %ssh = arith.constant 480 : i64
    %sdw = arith.constant 320 : i64
    %sdh = arith.constant 180 : i64
    %ssrc = func.call @image(%ssw, %ssh, %c1) : (i64, i64, i64) -> !llvm.ptr
    %sn = arith.muli %sdw, %sdh : i64
    %sb = arith.muli %sn, %c4 : i64
    %sdst = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %q:2 = scf.for %i = %c0 to %c50 step %c1 iter_args(%best = %big, %e = %r#1) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %x = llvm.call @lanczos_cover(%ssrc, %ssw, %ssh, %sdst, %sdw, %sdh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %best, %dt : i64
      %e1 = func.call @t_expect_eq(%e, %x, %c0, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %b1, %e1 : i64, i64
    }
    %ms = llvm.mlir.addressof @m_bench_small : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    %sus = arith.divui %q#0, %c1000 : i64
    llvm.call @putu64(%sus) : (i64) -> ()
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @free(%ssrc) : (!llvm.ptr) -> ()
    llvm.call @free(%sdst) : (!llvm.ptr) -> ()
    return %q#1 : i64
  }
}
