// render/textcache (sharded LRU cache) under concurrency.
// test_text_cache_shards: 512 keys put from the iterations of a parallel
// loop (each value a 16-byte block holding its key), then 131072 gets
// spread over the CPUs: every get hits and returns the value holding its
// own key (the shard of a key never changes, slot handles decode back to
// their shard), pinned values are released, and a put of an existing key
// returns the first value.  Bench (best of 3, all hits):
//   bench: text_cache hits 131072 us <t>
// Returns 0 or the number of the first failed check.
module {
  func.func private @text_cache_new(i64, i64) -> !llvm.ptr
  func.func private @text_cache_get(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_cache_put(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_cache_release(!llvm.ptr, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_bench("bench: text_cache hits 131072 us \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")

  func.func private @hash(%k: i64) -> i64 {
    %m = arith.constant -7046029254386353131 : i64
    %h = arith.muli %k, %m : i64
    return %h : i64
  }

  // Gets key k; 0 when the hit's value holds k, else 1.
  func.func private @check(%c: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %kp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %k, %kp : i64, !llvm.ptr
    %vo = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %h = func.call @hash(%k) : (i64) -> i64
    %s = func.call @text_cache_get(%c, %h, %kp, %c8, %vo) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi sge, %s, %c0 : i64
    %r = scf.if %hit -> (i64) {
      %v = llvm.load %vo : !llvm.ptr -> !llvm.ptr
      %w = llvm.load %v : !llvm.ptr -> i64
      func.call @text_cache_release(%c, %s) : (!llvm.ptr, i64) -> ()
      %ok = arith.cmpi eq, %w, %k : i64
      %e = arith.select %ok, %c0, %c1 : i64
      scf.yield %e : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  // Puts key k with a fresh value; 0 when the returned value holds k.
  func.func private @insert(%c: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %kp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %k, %kp : i64, !llvm.ptr
    %vo = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %v = llvm.call @alloc(%c16) : (i64) -> !llvm.ptr
    llvm.store %k, %v : i64, !llvm.ptr
    %h = func.call @hash(%k) : (i64) -> i64
    %s = func.call @text_cache_put(%c, %h, %kp, %c8, %v, %c16, %vo) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %s, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %got = llvm.load %vo : !llvm.ptr -> !llvm.ptr
      %w = llvm.load %got : !llvm.ptr -> i64
      func.call @text_cache_release(%c, %s) : (!llvm.ptr, i64) -> ()
      %same = arith.cmpi eq, %w, %k : i64
      %e = arith.select %same, %c0, %c1 : i64
      scf.yield %e : i64
    } else {
      llvm.call @free(%v) : (!llvm.ptr) -> ()
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func @test_text_cache_shards() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c1000 = arith.constant 1000 : i64
    %nk = arith.constant 512 : i64
    %ng = arith.constant 131072 : i64
    %cap = arith.constant 1024 : i64
    %bytes = arith.constant 1048576 : i64
    %c = func.call @text_cache_new(%cap, %bytes) : (i64, i64) -> !llvm.ptr
    %errs = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %errs : i64, !llvm.ptr
    work.parallel_for %c0 to %nk {
    ^bb0(%k: i64):
      %e = func.call @insert(%c, %k) : (!llvm.ptr, i64) -> i64
      %o = llvm.atomicrmw add %errs, %e monotonic : !llvm.ptr, i64
      work.parallel_yield
    }
    %e0 = llvm.load %errs : !llvm.ptr -> i64
    %r1 = func.call @t_expect_eq(%c0, %e0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // A second put of every key returns the first value.
    llvm.store %c0, %errs : i64, !llvm.ptr
    work.parallel_for %c0 to %nk {
    ^bb0(%k: i64):
      %e = func.call @insert(%c, %k) : (!llvm.ptr, i64) -> i64
      %o = llvm.atomicrmw add %errs, %e monotonic : !llvm.ptr, i64
      work.parallel_yield
    }
    %e1 = llvm.load %errs : !llvm.ptr -> i64
    %r2 = func.call @t_expect_eq(%r1, %e1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Concurrent hits.
    %best = scf.for %rep = %c0 to %c3 step %c1 iter_args(%bt = %c0) -> (i64) : i64 {
      llvm.store %c0, %errs : i64, !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      work.parallel_for %c0 to %ng {
      ^bb0(%i: i64):
        %k = arith.remui %i, %nk : i64
        %e = func.call @check(%c, %k) : (!llvm.ptr, i64) -> i64
        %ne = arith.cmpi ne, %e, %c0 : i64
        scf.if %ne {
          %o = llvm.atomicrmw add %errs, %e monotonic : !llvm.ptr, i64
        }
        work.parallel_yield
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %first = arith.cmpi eq, %rep, %c0 : i64
      %mn = arith.minui %bt, %dt : i64
      %nb = arith.select %first, %dt, %mn : i64
      scf.yield %nb : i64
    }
    %e2 = llvm.load %errs : !llvm.ptr -> i64
    %r3 = func.call @t_expect_eq(%r2, %e2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %us = arith.divui %best, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    return %r3 : i64
  }
}
