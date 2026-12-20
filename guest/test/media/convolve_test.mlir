// Long FIR filters through au_fir_new / au_fir_run (media/audio.mlir),
// which hands taps from B on to partitioned FFT convolution
// (media/convolve.mlir).  Failure codes name the step.
//   test_convolve_long  4800 taps (exponentially decaying pseudo-random),
//       stereo, 19200 pseudo-random frames fed in calls of 1, 333, 4800,
//       77 and 2000 frames: B = 128 (1); every 7th output frame against
//       the direct convolution in f64 has a relative RMS error below 1e-6
//       (2), the documented tolerance (the direct f32 form itself is about
//       1.5e-6 here: it sums 4800 products sequentially)
//   test_convolve_latency  an impulse through a 4800-tap mono filter: no
//       added delay; outputs 0 .. B - 1 (the direct head) equal the taps
//       exactly and the rest is within 1e-6 of the peak tap (3); the
//       direct form is chosen below 256 taps and the partitioned one from
//       256 (4)
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @au_fir_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @au_fir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_conv_block(i64) -> i64

  llvm.mlir.global internal constant @splits(dense<[1, 333, 4800, 77, 2000]> : tensor<5xi64>) : !llvm.array<5 x i64>

  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }

  // count values in [-1, 1) x exp(-3 i / decay) (decay 0: no decay).
  func.func private @fill(%p: !llvm.ptr, %count: i64, %seed: i64, %decay: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %scale = arith.constant 1.1920928955078125e-07 : f32
    %one = arith.constant 1.0 : f32
    %m3 = arith.constant -3.0 : f64
    %onef = arith.constant 1.0 : f64
    %has = arith.cmpi sgt, %decay, %c0 : i64
    %df = arith.sitofp %decay : i64 to f64
    %end = scf.for %i = %c0 to %count step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %m = arith.muli %s, %mul : i64
      %s2 = arith.addi %m, %inc : i64
      %top = arith.shrui %s2, %c40 : i64
      %f = arith.uitofp %top : i64 to f32
      %u = arith.mulf %f, %scale : f32
      %v = arith.subf %u, %one : f32
      %if = arith.sitofp %i : i64 to f64
      %x0 = arith.mulf %m3, %if : f64
      %x = arith.divf %x0, %df : f64
      %ex = math.exp %x : f64
      %g = arith.select %has, %ex, %onef : f64
      %g32 = arith.truncf %g : f64 to f32
      %w = arith.mulf %v, %g32 : f32
      func.call @stf(%p, %i, %w) : (!llvm.ptr, i64, f32) -> ()
      scf.yield %s2 : i64
    }
    return
  }

  func.func @test_convolve_long() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c128 = arith.constant 128 : i64
    %nt = arith.constant 4800 : i64
    %n = arith.constant 19200 : i64
    %zero = arith.constant 0.0 : f64
    %tb = arith.muli %nt, %c4 : i64
    %h = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %s1 = arith.constant 5 : i64
    func.call @fill(%h, %nt, %s1, %nt) : (!llvm.ptr, i64, i64, i64) -> ()
    %samples = arith.muli %n, %c2 : i64
    %xb = arith.muli %samples, %c4 : i64
    %x = llvm.call @alloc_zeroed(%xb) : (i64) -> !llvm.ptr
    %y = llvm.call @alloc_zeroed(%xb) : (i64) -> !llvm.ptr
    %s2 = arith.constant 9 : i64
    func.call @fill(%x, %samples, %s2, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %blk = llvm.call @au_conv_block(%nt) : (i64) -> i64
    %bok = arith.cmpi eq, %blk, %c128 : i64
    %e1 = func.call @t_expect(%c0, %bok, %c1) : (i64, i1, i64) -> i64
    %f = llvm.call @au_fir_new(%h, %nt, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %sg = llvm.mlir.addressof @splits : !llvm.ptr
    %end:2 = scf.while (%pos = %c0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %pos, %n : i64
      scf.condition(%more) %pos, %k : i64, i64
    } do {
    ^bb0(%p1: i64, %k1: i64):
      %ki = arith.remui %k1, %c5 : i64
      %sp = llvm.getelementptr %sg[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %want = llvm.load %sp : !llvm.ptr -> i64
      %left = arith.subi %n, %p1 : i64
      %cnt = arith.minsi %want, %left : i64
      %o = arith.muli %p1, %c2 : i64
      %xp = llvm.getelementptr %x[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %yp = llvm.getelementptr %y[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.call @au_fir_run(%f, %xp, %yp, %cnt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %p2 = arith.addi %p1, %cnt : i64
      %k2 = arith.addi %k1, %c1 : i64
      scf.yield %p2, %k2 : i64, i64
    }
    // Direct convolution in f64 at every 7th frame, both channels.
    %acc:2 = scf.for %t = %c0 to %n step %c7 iter_args(%e = %zero, %r = %zero) -> (f64, f64) : i64 {
      %t1 = arith.addi %t, %c1 : i64
      %taps = arith.minsi %nt, %t1 : i64
      %out:2 = scf.for %c = %c0 to %c2 step %c1 iter_args(%e1a = %e, %r1a = %r) -> (f64, f64) : i64 {
        %ref = scf.for %i = %c0 to %taps step %c1 iter_args(%sum = %zero) -> (f64) : i64 {
          %hv = func.call @ldf(%h, %i) : (!llvm.ptr, i64) -> f32
          %ti = arith.subi %t, %i : i64
          %xi0 = arith.muli %ti, %c2 : i64
          %xi = arith.addi %xi0, %c : i64
          %xv = func.call @ldf(%x, %xi) : (!llvm.ptr, i64) -> f32
          %hd = arith.extf %hv : f32 to f64
          %xd = arith.extf %xv : f32 to f64
          %p = arith.mulf %hd, %xd : f64
          %s = arith.addf %sum, %p : f64
          scf.yield %s : f64
        }
        %yi0 = arith.muli %t, %c2 : i64
        %yi = arith.addi %yi0, %c : i64
        %yv = func.call @ldf(%y, %yi) : (!llvm.ptr, i64) -> f32
        %yd = arith.extf %yv : f32 to f64
        %d = arith.subf %yd, %ref : f64
        %d2 = arith.mulf %d, %d : f64
        %r2 = arith.mulf %ref, %ref : f64
        %e2 = arith.addf %e1a, %d2 : f64
        %r3 = arith.addf %r1a, %r2 : f64
        scf.yield %e2, %r3 : f64, f64
      }
      scf.yield %out#0, %out#1 : f64, f64
    }
    %q = arith.divf %acc#0, %acc#1 : f64
    %rel = math.sqrt %q : f64
    %tol = arith.constant 1.0e-6 : f64
    %ok = arith.cmpf olt, %rel, %tol : f64
    %e2 = func.call @t_expect(%e1, %ok, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  func.func @test_convolve_latency() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %nt = arith.constant 4800 : i64
    %n = arith.constant 5000 : i64
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %tb = arith.muli %nt, %c4 : i64
    %h = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %s1 = arith.constant 31 : i64
    func.call @fill(%h, %nt, %s1, %nt) : (!llvm.ptr, i64, i64, i64) -> ()
    %xb = arith.muli %n, %c4 : i64
    %x = llvm.call @alloc_zeroed(%xb) : (i64) -> !llvm.ptr
    %y = llvm.call @alloc_zeroed(%xb) : (i64) -> !llvm.ptr
    llvm.store %one, %x : f32, !llvm.ptr
    %f = llvm.call @au_fir_new(%h, %nt, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @au_fir_run(%f, %x, %y, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %blk = llvm.call @au_conv_block(%nt) : (i64) -> i64
    %tol = arith.constant 1.0e-6 : f32
    %bad = scf.for %t = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %yv = func.call @ldf(%y, %t) : (!llvm.ptr, i64) -> f32
      %inside = arith.cmpi slt, %t, %nt : i64
      %hv = scf.if %inside -> (f32) {
        %v = func.call @ldf(%h, %t) : (!llvm.ptr, i64) -> f32
        scf.yield %v : f32
      } else {
        scf.yield %zero : f32
      }
      %head = arith.cmpi slt, %t, %blk : i64
      %exact = arith.cmpf oeq, %yv, %hv : f32
      %d = arith.subf %yv, %hv : f32
      %ad = math.absf %d : f32
      %near = arith.cmpf ole, %ad, %tol : f32
      %ok = arith.select %head, %exact, %near : i1
      %inc = arith.select %ok, %c0, %c1 : i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    %bok = arith.cmpi eq, %bad, %c0 : i64
    %e1 = func.call @t_expect(%c0, %bok, %c3) : (i64, i1, i64) -> i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %b255 = llvm.call @au_conv_block(%c255) : (i64) -> i64
    %b256 = llvm.call @au_conv_block(%c256) : (i64) -> i64
    %d255 = arith.cmpi eq, %b255, %c0 : i64
    %p256 = arith.cmpi sgt, %b256, %c0 : i64
    %thr = arith.andi %d255, %p256 : i1
    %e2 = func.call @t_expect(%e1, %thr, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
