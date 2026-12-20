// Sparse FIR filters through au_fir_new / au_fir_run (media/audio.mlir),
// which hands filters whose non-zero taps are few to the sparse form
// (media/sparsefir.mlir: a sparse tensor kernel compiled by ring0-sparsify).
// Failure codes name the step.
//   test_fir_sparse  a 100 ms stereo echo (4801 taps, 4 non-zero: 1, 0.5
//       at 25 ms, -0.25 at 50 ms, 0.125 at 100 ms) takes the sparse form
//       (1); 12000 pseudo-random frames fed in calls of 1, 7, 333, 4096,
//       5000 and the rest match the direct convolution in f64 within 1e-6
//       per sample (2: four f32 products); a mono 2400-tap filter with taps
//       0.5 at 0 and 0.25 at 2399 too (3: chunk 4096 samples, so the window
//       shifts several times);
//       a filter whose taps are all non-zero keeps the dense form (4)
//   test_fir_sparse_bench  a 1 s stereo echo (48001 taps, 6 non-zero),
//       48000 frames in 960-frame calls, sparse against the same filter with
//       every zero tap replaced by 1e-30 (dense: direct head plus
//       partitioned FFT); prints TSC cycles per frame (x 100), best of 3:
//         bench: fir 48001 taps 6 nz dense X.XX -> sparse Y.YY cycles/frame (x100)
//       and checks the outputs agree within 1e-5.
//   test_fir_sparse_cost  measures the constants of au_fir_new's cost model
//       in direct-form taps: the direct form at 32 and 224 taps (all
//       non-zero, both below the partitioning threshold) gives the cycles
//       per tap and frame; the sparse form of a 48001-tap stereo filter
//       with 4 and 48 evenly spaced non-zero taps gives the cycles per
//       non-zero tap and the fixed cycles per frame.  Prints, x100:
//         bench: fir cost direct D/tap, sparse S/nz + F/frame: ktap K kcopy C
//       and checks each filter took the form the measurement assumes (1).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @au_fir_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @au_fir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)

  llvm.mlir.global internal constant @splits(dense<[1, 7, 333, 4096, 5000, 1099511627776]> : tensor<6xi64>) : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @m_bench("bench: fir 48001 taps 6 nz dense \00")
  llvm.mlir.global internal constant @m_arrow(" -> sparse \00")
  llvm.mlir.global internal constant @m_unit(" cycles/frame (x100)\0A\00")
  llvm.mlir.global internal constant @m_cost("bench: fir cost direct \00")
  llvm.mlir.global internal constant @m_ctap("/tap, sparse \00")
  llvm.mlir.global internal constant @m_cnz("/nz + \00")
  llvm.mlir.global internal constant @m_cframe("/frame: ktap \00")
  llvm.mlir.global internal constant @m_ccopy(" kcopy \00")
  llvm.mlir.global internal constant @m_cend(" (x100)\0A\00")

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
  func.func private @fa(%b: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    return %p : !llvm.ptr
  }

  // count values in [-1, 1) (64-bit LCG, Knuth MMIX constants).
  func.func private @noise(%p: !llvm.ptr, %count: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %scale = arith.constant 1.1920928955078125e-07 : f32
    %one = arith.constant 1.0 : f32
    %end = scf.for %i = %c0 to %count step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %m = arith.muli %s, %mul : i64
      %s2 = arith.addi %m, %inc : i64
      %top = arith.shrui %s2, %c40 : i64
      %f = arith.uitofp %top : i64 to f32
      %u = arith.mulf %f, %scale : f32
      %v = arith.subf %u, %one : f32
      func.call @stf(%p, %i, %v) : (!llvm.ptr, i64, f32) -> ()
      scf.yield %s2 : i64
    }
    return
  }

  // Largest |y[s] - sum_k h[k] x[s - k ch]| (f64) over n samples.
  func.func private @max_err(%h: !llvm.ptr, %nt: i64, %x: !llvm.ptr, %y: !llvm.ptr, %n: i64, %ch: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0.0 : f64
    %zf = arith.constant 0.0 : f32
    %m = scf.for %s = %c0 to %n step %c1 iter_args(%worst = %z) -> (f64) : i64 {
      %ref = scf.for %k = %c0 to %nt step %c1 iter_args(%a = %z) -> (f64) : i64 {
        %t = func.call @ldf(%h, %k) : (!llvm.ptr, i64) -> f32
        %nz = arith.cmpf une, %t, %zf : f32
        %kc = arith.muli %k, %ch : i64
        %src = arith.subi %s, %kc : i64
        %in = arith.cmpi sge, %src, %c0 : i64
        %use = arith.andi %nz, %in : i1
        %a1 = scf.if %use -> (f64) {
          %xv = func.call @ldf(%x, %src) : (!llvm.ptr, i64) -> f32
          %td = arith.extf %t : f32 to f64
          %xd = arith.extf %xv : f32 to f64
          %p = arith.mulf %td, %xd : f64
          %r = arith.addf %a, %p : f64
          scf.yield %r : f64
        } else {
          scf.yield %a : f64
        }
        scf.yield %a1 : f64
      }
      %yv = func.call @ldf(%y, %s) : (!llvm.ptr, i64) -> f32
      %yd = arith.extf %yv : f32 to f64
      %d = arith.subf %yd, %ref : f64
      %ad = math.absf %d : f64
      %w = arith.maximumf %worst, %ad : f64
      scf.yield %w : f64
    }
    return %m : f64
  }

  // Runs f over frames of x into y in the calls of @splits (the last one
  // takes the rest).
  func.func private @run_split(%f: !llvm.ptr, %x: !llvm.ptr, %y: !llvm.ptr, %frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %sp = llvm.mlir.addressof @splits : !llvm.ptr
    %done = scf.for %i = %c0 to %c6 step %c1 iter_args(%at = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %sp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k0 = llvm.load %p : !llvm.ptr -> i64
      %left = arith.subi %frames, %at : i64
      %k = arith.minsi %k0, %left : i64
      %o = arith.muli %at, %ch : i64
      %xp = func.call @fa(%x, %o) : (!llvm.ptr, i64) -> !llvm.ptr
      %yp = func.call @fa(%y, %o) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @au_fir_run(%f, %xp, %yp, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %n = arith.addi %at, %k : i64
      scf.yield %n : i64
    }
    return
  }

  func.func private @is_sparse(%f: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %s = layout.load %f, @au_fir::@sparse : !llvm.ptr -> i64
    %r = arith.cmpi ne, %s, %c0 : i64
    return %r : i1
  }

  func.func @test_fir_sparse() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %ntaps = arith.constant 4801 : i64
    %frames = arith.constant 12000 : i64
    %tol = arith.constant 1.0e-6 : f64
    %hb = arith.muli %ntaps, %c4 : i64
    %h = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    %k1200 = arith.constant 1200 : i64
    %k2400 = arith.constant 2400 : i64
    %k4800 = arith.constant 4800 : i64
    %one = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    %mq = arith.constant -0.25 : f32
    %eighth = arith.constant 0.125 : f32
    func.call @stf(%h, %c0, %one) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%h, %k1200, %half) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%h, %k2400, %mq) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%h, %k4800, %eighth) : (!llvm.ptr, i64, f32) -> ()
    %f = llvm.call @au_fir_new(%h, %ntaps, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %sparse = func.call @is_sparse(%f) : (!llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %sparse, %c1) : (i64, i1, i64) -> i64
    %n = arith.muli %frames, %c2 : i64
    %nb = arith.muli %n, %c4 : i64
    %x = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %y = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %seed = arith.constant 12345 : i64
    func.call @noise(%x, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    func.call @run_split(%f, %x, %y, %frames, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %err = func.call @max_err(%h, %ntaps, %x, %y, %n, %c2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> f64
    %ok2 = arith.cmpf ole, %err, %tol : f64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    // Mono, 0.5 at 0 and 0.25 at 2399.
    %n3 = arith.constant 2400 : i64
    %l3 = arith.constant 2399 : i64
    %h3b = arith.muli %n3, %c4 : i64
    %h3p = llvm.call @alloc_zeroed(%h3b) : (i64) -> !llvm.ptr
    %quarter = arith.constant 0.25 : f32
    func.call @stf(%h3p, %c0, %half) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%h3p, %l3, %quarter) : (!llvm.ptr, i64, f32) -> ()
    %f3 = llvm.call @au_fir_new(%h3p, %n3, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %sp3 = func.call @is_sparse(%f3) : (!llvm.ptr) -> i1
    %y3 = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    func.call @run_split(%f3, %x, %y3, %n, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %err3 = func.call @max_err(%h3p, %n3, %x, %y3, %n, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> f64
    %ok3a = arith.cmpf ole, %err3, %tol : f64
    %ok3 = arith.andi %ok3a, %sp3 : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%f3) : (!llvm.ptr) -> ()
    // Every tap non-zero: dense.
    %d = arith.constant 64 : i64
    %db = arith.muli %d, %c4 : i64
    %hd = llvm.call @alloc_zeroed(%db) : (i64) -> !llvm.ptr
    %seed2 = arith.constant 777 : i64
    func.call @noise(%hd, %d, %seed2) : (!llvm.ptr, i64, i64) -> ()
    %fd = llvm.call @au_fir_new(%hd, %d, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %spd = func.call @is_sparse(%fd) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %dense = arith.xori %spd, %true : i1
    %e4 = func.call @t_expect(%e3, %dense, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%fd) : (!llvm.ptr) -> ()
    llvm.call @free(%hd) : (!llvm.ptr) -> ()
    llvm.call @free(%h3p) : (!llvm.ptr) -> ()
    llvm.call @free(%y3) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  func.func private @put_cents(%v: i64) {
    %c100 = arith.constant 100 : i64
    %c10 = arith.constant 10 : i64
    %dot = arith.constant 46 : i8
    %zero = arith.constant 48 : i8
    %w = arith.divui %v, %c100 : i64
    %r = arith.remui %v, %c100 : i64
    llvm.call @putu64(%w) : (i64) -> ()
    llvm.call @putc(%dot) : (i8) -> ()
    %small = arith.cmpi ult, %r, %c10 : i64
    scf.if %small {
      llvm.call @putc(%zero) : (i8) -> ()
    }
    llvm.call @putu64(%r) : (i64) -> ()
    return
  }

  // Best of 3 TSC cycles to run f over frames in 960-frame calls (state
  // carries; every run continues the same stream).
  func.func private @time_fir(%f: !llvm.ptr, %x: !llvm.ptr, %y: !llvm.ptr, %frames: i64, %ch: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %blk = arith.constant 960 : i64
    %max = arith.constant -1 : i64
    %best = scf.for %r = %c0 to %c3 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %t0 = native.rdtsc
      scf.for %at = %c0 to %frames step %blk : i64 {
        %o = arith.muli %at, %ch : i64
        %xp = func.call @fa(%x, %o) : (!llvm.ptr, i64) -> !llvm.ptr
        %yp = func.call @fa(%y, %o) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @au_fir_run(%f, %xp, %yp, %blk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %t1 = native.rdtsc
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %b, %d : i64
      scf.yield %b1 : i64
    }
    return %best : i64
  }

  func.func @test_fir_sparse_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %ntaps = arith.constant 48001 : i64
    %frames = arith.constant 48000 : i64
    %hb = arith.muli %ntaps, %c4 : i64
    %hs = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    %hd = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    // Echoes at 0, 50, 120, 250, 500 and 1000 ms.
    %tiny = arith.constant 1.0e-30 : f32
    scf.for %k = %c0 to %ntaps step %c1 : i64 {
      func.call @stf(%hd, %k, %tiny) : (!llvm.ptr, i64, f32) -> ()
    }
    %pos = arith.constant dense<[0, 2400, 5760, 12000, 24000, 48000]> : vector<6xi64>
    %val = arith.constant dense<[1.0, 0.6, 0.4, 0.3, 0.2, 0.1]> : vector<6xf32>
    %i0 = arith.constant 0 : index
    %i1 = arith.constant 1 : index
    %i6 = arith.constant 6 : index
    scf.for %i = %i0 to %i6 step %i1 {
      %p = vector.extract %pos[%i] : i64 from vector<6xi64>
      %v = vector.extract %val[%i] : f32 from vector<6xf32>
      func.call @stf(%hs, %p, %v) : (!llvm.ptr, i64, f32) -> ()
      func.call @stf(%hd, %p, %v) : (!llvm.ptr, i64, f32) -> ()
    }
    %fs = llvm.call @au_fir_new(%hs, %ntaps, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %fd = llvm.call @au_fir_new(%hd, %ntaps, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %ss = func.call @is_sparse(%fs) : (!llvm.ptr) -> i1
    %sd = func.call @is_sparse(%fd) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %dd = arith.xori %sd, %true : i1
    %forms = arith.andi %ss, %dd : i1
    %e1 = func.call @t_expect(%c0, %forms, %c1) : (i64, i1, i64) -> i64
    %n = arith.muli %frames, %c2 : i64
    %nb = arith.muli %n, %c4 : i64
    %x = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %ys = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %yd = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %seed = arith.constant 4242 : i64
    func.call @noise(%x, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %td = func.call @time_fir(%fd, %x, %yd, %frames, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ts = func.call @time_fir(%fs, %x, %ys, %frames, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %d100 = arith.muli %td, %c100 : i64
    %dpf = arith.divui %d100, %frames : i64
    func.call @put_cents(%dpf) : (i64) -> ()
    %ma = llvm.mlir.addressof @m_arrow : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    %s100 = arith.muli %ts, %c100 : i64
    %spf = arith.divui %s100, %frames : i64
    func.call @put_cents(%spf) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    // Both ran the same three passes over the stream: same outputs.
    %tol = arith.constant 1.0e-5 : f32
    %zf = arith.constant 0.0 : f32
    %worst = scf.for %s = %c0 to %n step %c1 iter_args(%w = %zf) -> (f32) : i64 {
      %a = func.call @ldf(%ys, %s) : (!llvm.ptr, i64) -> f32
      %b = func.call @ldf(%yd, %s) : (!llvm.ptr, i64) -> f32
      %d = arith.subf %a, %b : f32
      %ad = math.absf %d : f32
      %m = arith.maximumf %w, %ad : f32
      scf.yield %m : f32
    }
    %agree = arith.cmpf ole, %worst, %tol : f32
    %e2 = func.call @t_expect(%e1, %agree, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%fs) : (!llvm.ptr) -> ()
    llvm.call @free(%fd) : (!llvm.ptr) -> ()
    llvm.call @free(%hs) : (!llvm.ptr) -> ()
    llvm.call @free(%hd) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%ys) : (!llvm.ptr) -> ()
    llvm.call @free(%yd) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  // Best-of-3 TSC cycles per frame x 100 of an ntaps-tap stereo filter over
  // `frames` frames of x; the filter's taps are `h`; `want` is the form
  // (sparse or not) the caller expects, folded into ok.
  func.func private @cost_of(%h: !llvm.ptr, %ntaps: i64, %x: !llvm.ptr, %frames: i64, %want: i1, %ok0: i1) -> (i64, i1) {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %f = llvm.call @au_fir_new(%h, %ntaps, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %sp = func.call @is_sparse(%f) : (!llvm.ptr) -> i1
    %same = arith.cmpi eq, %sp, %want : i1
    %ok = arith.andi %ok0, %same : i1
    %n = arith.muli %frames, %c2 : i64
    %nb = arith.muli %n, %c4 : i64
    %y = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %t = func.call @time_fir(%f, %x, %y, %frames, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %t100 = arith.muli %t, %c100 : i64
    %cpf = arith.divui %t100, %frames : i64
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    return %cpf, %ok : i64, i1
  }

  // ntaps taps, nz of them 0.5 at multiples of (ntaps - 1) / (nz - 1)
  // (the first and the last tap among them), the rest zero.
  func.func private @spread_taps(%ntaps: i64, %nz: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %half = arith.constant 0.5 : f32
    %b = arith.muli %ntaps, %c4 : i64
    %h = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
    %last = arith.subi %ntaps, %c1 : i64
    %gaps = arith.subi %nz, %c1 : i64
    %step = arith.divui %last, %gaps : i64
    scf.for %k = %c0 to %gaps step %c1 : i64 {
      %at = arith.muli %k, %step : i64
      func.call @stf(%h, %at, %half) : (!llvm.ptr, i64, f32) -> ()
    }
    func.call @stf(%h, %last, %half) : (!llvm.ptr, i64, f32) -> ()
    return %h : !llvm.ptr
  }

  func.func @test_fir_sparse_cost() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %true = arith.constant true
    %false = arith.constant false
    %frames = arith.constant 48000 : i64
    %n = arith.muli %frames, %c2 : i64
    %nb = arith.muli %n, %c4 : i64
    %x = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %seed = arith.constant 99 : i64
    func.call @noise(%x, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    // Direct form: all taps non-zero.
    %n32 = arith.constant 32 : i64
    %n224 = arith.constant 224 : i64
    %b224 = arith.muli %n224, %c4 : i64
    %hd = llvm.call @alloc_zeroed(%b224) : (i64) -> !llvm.ptr
    %seed2 = arith.constant 5 : i64
    func.call @noise(%hd, %n224, %seed2) : (!llvm.ptr, i64, i64) -> ()
    %d32, %ok1 = func.call @cost_of(%hd, %n32, %x, %frames, %false, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i1) -> (i64, i1)
    %d224, %ok2 = func.call @cost_of(%hd, %n224, %x, %frames, %false, %ok1) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i1) -> (i64, i1)
    // Sparse form: 48001 taps, 4 and 48 non-zero.
    %nt = arith.constant 48001 : i64
    %nz4 = arith.constant 4 : i64
    %nz48 = arith.constant 48 : i64
    %h4 = func.call @spread_taps(%nt, %nz4) : (i64, i64) -> !llvm.ptr
    %h48 = func.call @spread_taps(%nt, %nz48) : (i64, i64) -> !llvm.ptr
    %s4, %ok3 = func.call @cost_of(%h4, %nt, %x, %frames, %true, %ok2) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i1) -> (i64, i1)
    %s48, %ok4 = func.call @cost_of(%h48, %nt, %x, %frames, %true, %ok3) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i1) -> (i64, i1)
    // Per direct tap, per non-zero tap and fixed, all x100 cycles/frame
    // (differences clamped at 1 so the ratios stay defined on a noisy run).
    %ddiff = arith.subi %d224, %d32 : i64
    %c192 = arith.constant 192 : i64
    %pertap0 = arith.divsi %ddiff, %c192 : i64
    %pertap = arith.maxsi %pertap0, %c1 : i64
    %sdiff = arith.subi %s48, %s4 : i64
    %c44 = arith.constant 44 : i64
    %pernz0 = arith.divsi %sdiff, %c44 : i64
    %pernz = arith.maxsi %pernz0, %c0 : i64
    %nzpart = arith.muli %pernz, %nz4 : i64
    %fixed0 = arith.subi %s4, %nzpart : i64
    %fixed = arith.maxsi %fixed0, %c0 : i64
    %kt100 = arith.muli %pernz, %c100 : i64
    %ktap = arith.divui %kt100, %pertap : i64
    %kc100 = arith.muli %fixed, %c100 : i64
    %kcopy = arith.divui %kc100, %pertap : i64
    %m0 = llvm.mlir.addressof @m_cost : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    func.call @put_cents(%pertap) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_ctap : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    func.call @put_cents(%pernz) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_cnz : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    func.call @put_cents(%fixed) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_cframe : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    func.call @put_cents(%ktap) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_ccopy : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    func.call @put_cents(%kcopy) : (i64) -> ()
    %m5 = llvm.mlir.addressof @m_cend : !llvm.ptr
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    %r = func.call @t_expect(%c0, %ok4, %c1) : (i64, i1, i64) -> i64
    llvm.call @free(%h48) : (!llvm.ptr) -> ()
    llvm.call @free(%h4) : (!llvm.ptr) -> ()
    llvm.call @free(%hd) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
