// Parallel dictionary training (guest/lib/compress/zdict.mlir: d-mer
// counting in private tables merged from @ZDICT_PAR_MIN training bytes on,
// one task per (d, k) candidate of the parameter search) and its timings.
//
// test_zdict_par: max(64, 2 @ZDICT_PAR_MIN / 1000) samples of 1000 bytes
//   (five 200-byte JSON-like records each, the @tmpl of zdict_test.mlir)
//   train a 16 KiB dictionary identical byte for byte with preemption
//   disabled (counting and candidates in loops); zdict_id reads its id;
//   32 held-out records compress smaller in total with it than without and
//   decode with it.  One 1000-byte sample (tested on itself) trains a
//   1 KiB dictionary; cap 255 and zero samples are -22.
// test_zdict_par_bench: 16 KiB .. 4 MiB of such samples into 16 KiB,
//   serial (preemption disabled) against parallel.
module {
  llvm.mlir.global internal constant @tmpl("{\22id\22:#####,\22user\22:\22@@@@@@##\22,\22email\22:\22@@@@@@##@example.org\22,\22role\22:\22member\22,\22active\22:true,\22score\22:####,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-#\22,\22note\22:\22@@@@@ @@@@ @@@@@@ @@@@@@@\22}")
  llvm.mlir.global internal constant @n_train("zdict_train\00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @zstd_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_compress_dict(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_decompress_dict(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @zdict_train(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zdict_id(!llvm.ptr, i64) -> i64
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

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

  // n records of 200 bytes at p: @tmpl with each '#' replaced by a digit
  // and each '@' by a lowercase letter.
  func.func private @gen_records(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c26 = arith.constant 26 : i64
    %c33 = arith.constant 33 : i64
    %c200 = arith.constant 200 : i64
    %hash = arith.constant 35 : i8
    %at = arith.constant 64 : i8
    %zero = arith.constant 48 : i64
    %a = arith.constant 97 : i64
    %t = llvm.mlir.addressof @tmpl : !llvm.ptr
    %s0 = arith.ori %seed, %c1 : i64
    %total = arith.muli %n, %c200 : i64
    %fin = scf.for %i = %c0 to %total step %c1 iter_args(%x = %s0) -> (i64) : i64 {
      %j = arith.remui %i, %c200 : i64
      %ta = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tc = llvm.load %ta : !llvm.ptr -> i8
      %isd = arith.cmpi eq, %tc, %hash : i8
      %isl = arith.cmpi eq, %tc, %at : i8
      %x2 = func.call @xs(%x) : (i64) -> i64
      %r = arith.shrui %x2, %c33 : i64
      %dg = arith.remui %r, %c10 : i64
      %dv = arith.addi %dg, %zero : i64
      %lt = arith.remui %r, %c26 : i64
      %lv = arith.addi %lt, %a : i64
      %d8 = arith.trunci %dv : i64 to i8
      %l8 = arith.trunci %lv : i64 to i8
      %v1 = arith.select %isl, %l8, %tc : i8
      %v = arith.select %isd, %d8, %v1 : i8
      %oa = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %oa : i8, !llvm.ptr
      scf.yield %x2 : i64
    }
    return
  }

  // ns samples of 1000 bytes (five records each) at p, sizes filled.
  func.func private @mk_samples(%p: !llvm.ptr, %sizes: !llvm.ptr, %ns: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c1000 = arith.constant 1000 : i64
    %nr = arith.muli %ns, %c5 : i64
    func.call @gen_records(%p, %nr, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %a = llvm.getelementptr %sizes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c1000, %a : i64, !llvm.ptr
    }
    return
  }

  func.func @test_zdict_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c148 = arith.constant 148 : i64
    %c200 = arith.constant 200 : i64
    %c255 = arith.constant 255 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %c4096 = arith.constant 4096 : i64
    %cap = arith.constant 16384 : i64
    %cm22 = arith.constant -22 : i64
    %id = arith.constant 7340033 : i64
    %seed = arith.constant 6364136223846793005 : i64
    %seed2 = arith.constant 1442695040888963407 : i64
    %min = layout.constant @ZDICT_PAR_MIN
    %m2 = arith.muli %min, %c2 : i64
    %ns0 = arith.divui %m2, %c1000 : i64
    %ns = arith.maxui %ns0, %c64 : i64
    %tot = arith.muli %ns, %c1000 : i64
    %sb = arith.muli %ns, %c8 : i64
    %smp = llvm.call @alloc(%tot) : (i64) -> !llvm.ptr
    %sizes = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %da = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %db = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @mk_samples(%smp, %sizes, %ns, %seed) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %la = llvm.call @zdict_train(%smp, %sizes, %ns, %da, %cap, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @preempt_disable() : () -> ()
    %lb = llvm.call @zdict_train(%smp, %sizes, %ns, %db, %cap, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    %big = arith.cmpi sgt, %la, %c148 : i64
    %x1 = func.call @t_expect(%c0, %big, %c1) : (i64, i1, i64) -> i64
    %x2 = func.call @t_expect_eq(%x1, %lb, %la, %c2) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%da, %db, %la) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x3 = func.call @t_expect(%x2, %same, %c3) : (i64, i1, i64) -> i64
    %gid = llvm.call @zdict_id(%da, %la) : (!llvm.ptr, i64) -> i64
    %x4 = func.call @t_expect_eq(%x3, %gid, %id, %c4) : (i64, i64, i64, i64) -> i64
    // 32 held-out records.
    %rb = arith.muli %c32, %c200 : i64
    %rec = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    func.call @gen_records(%rec, %c32, %seed2) : (!llvm.ptr, i64, i64) -> ()
    %s:3 = scf.for %i = %c0 to %c32 step %c1 iter_args(%sd = %c0, %sp = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %o = arith.muli %i, %c200 : i64
      %r = llvm.getelementptr %rec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.call @zstd_encode(%out, %c4096, %r, %c200, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %ld = llvm.call @zstd_compress_dict(%out, %c4096, %r, %c200, %c3, %da, %la) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %dd = llvm.call @zstd_decompress_dict(%back, %c4096, %out, %ld, %da, %la) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %okl = arith.cmpi eq, %dd, %c200 : i64
      %okb = func.call @t_memeq(%back, %r, %c200) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %ok = arith.andi %okl, %okb : i1
      %one = arith.constant 1 : i64
      %b1 = arith.select %ok, %bad, %one : i64
      %sd1 = arith.addi %sd, %ld : i64
      %sp1 = arith.addi %sp, %lp : i64
      scf.yield %sd1, %sp1, %b1 : i64, i64, i64
    }
    %x5 = func.call @t_expect_eq(%x4, %s#2, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %smaller = arith.cmpi slt, %s#0, %s#1 : i64
    %x6 = func.call @t_expect(%x5, %smaller, %c6) : (i64, i1, i64) -> i64
    // One sample, tested on itself.
    %l1 = llvm.call @zdict_train(%smp, %sizes, %c1, %db, %c1024, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %one_ok = arith.cmpi sgt, %l1, %c148 : i64
    %x7 = func.call @t_expect(%x6, %one_ok, %c7) : (i64, i1, i64) -> i64
    %le = llvm.call @zdict_train(%smp, %sizes, %ns, %db, %c255, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x8 = func.call @t_expect_eq(%x7, %le, %cm22, %c8) : (i64, i64, i64, i64) -> i64
    %lz = llvm.call @zdict_train(%smp, %sizes, %c0, %db, %cap, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x9 = func.call @t_expect_eq(%x8, %lz, %cm22, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%smp) : (!llvm.ptr) -> ()
    llvm.call @free(%sizes) : (!llvm.ptr) -> ()
    llvm.call @free(%da) : (!llvm.ptr) -> ()
    llvm.call @free(%db) : (!llvm.ptr) -> ()
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %x9 : i64
  }

  // ctx = {samples, sizes, nsamples, dict}
  func.func private @b_train(%ctx: !llvm.ptr) {
    %cap = arith.constant 16384 : i64
    %id = arith.constant 7340033 : i64
    %smp = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %zp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sizes = llvm.load %zp : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ns = llvm.load %np : !llvm.ptr -> i64
    %dp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
    %l = llvm.call @zdict_train(%smp, %sizes, %ns, %d, %cap, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return
  }

  func.func @test_zdict_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c1000 = arith.constant 1000 : i64
    %cap = arith.constant 16384 : i64
    %lo = arith.constant 16384 : i64
    %top = arith.constant 4194304 : i64
    %seed = arith.constant 6364136223846793005 : i64
    %nmax = arith.divui %top, %c1000 : i64
    %tb = arith.muli %nmax, %c1000 : i64
    %sb = arith.muli %nmax, %c8 : i64
    %smp = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %sizes = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %d = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @mk_samples(%smp, %sizes, %nmax, %seed) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %smp, %ctx : !llvm.ptr, !llvm.ptr
    %zp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %sizes, %zp : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %dp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %d, %dp : !llvm.ptr, !llvm.ptr
    %ft = work.fn_addr @b_train
    %nt = llvm.mlir.addressof @n_train : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      %ns = arith.divui %n, %c1000 : i64
      llvm.store %ns, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%ft, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%ft, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%nt, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @free(%smp) : (!llvm.ptr) -> ()
    llvm.call @free(%sizes) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
