// Sorting tests (guest/lib/sort): sort16_u64 (network), radix_sort_u64,
// sort_u64 (network / pdqsort / radix by size), sort_u64_par_width (IPS4o
// with its top level split 4 ways) and `algo.sort` (IPS4o at the parallel
// width of the moment, with its sequential base case).  Every correctness case sorts a generated array
// and compares it word for word with a copy sorted by a test-local
// heapsort (the reference).  Patterns: 0 sorted, 1 reverse, 2 all equal,
// 3 organ pipe, 4 random, 5 random with 16 distinct values, 6 sorted with
// 1% random swaps, 7 random below 2^16 (radix sort skips six digits).
// Failure codes: n * 1000 + pattern * 10 + 1 (wrong order or contents),
// 2 out of memory.
// test_sort_median: median_u64 of 9 1 7 3 5 is 5, of 8 2 6 4 the mean of
// the middle two, 5, of one key that key, and of 2^64 - 2 and 2^64 - 4
// their mean 2^64 - 3 (no overflow); each array is left sorted.
//
// Benchmarks (random keys, best of 3 runs):
//   bench: sort n <n> sort_u64 <ns> radix <ns>      (64 .. 64 Ki keys)
//   bench: sort_par n <n> seq <us> par <us> speedup <x100> adaptive <us>
//          aspeedup <x100> steal <per mille>        (128 Ki .. 4 Mi keys)
//     seq sort_u64, par IPS4o split 4 ways, adaptive algo.sort (the width
//     of the moment, sched/width.mlir), steal the host's steal time over
//     the three timings as a share of the vCPUs' wall time.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @sort_u64(!llvm.ptr, i64)
  llvm.func @sort_u64_par_width(!llvm.ptr, i64, i64)
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @sort16_u64(!llvm.ptr, i64)
  llvm.func @radix_sort_u64(!llvm.ptr, i64) -> i1
  llvm.func @median_u64(!llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @m_sort("bench: sort n \00")
  llvm.mlir.global internal constant @m_seq(" sort_u64 \00")
  llvm.mlir.global internal constant @m_radix(" radix \00")
  llvm.mlir.global internal constant @m_par_n("bench: sort_par n \00")
  llvm.mlir.global internal constant @m_par_seq(" seq \00")
  llvm.mlir.global internal constant @m_par_par(" par \00")
  llvm.mlir.global internal constant @m_speedup(" speedup \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_adaptive(" adaptive \00")
  llvm.mlir.global internal constant @m_aspeedup(" aspeedup \00")
  llvm.mlir.global internal constant @m_steal(" steal \00")

  func.func private @xorshift(%s: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %s, %c13 : i64
    %s1 = arith.xori %s, %a : i64
    %b = arith.shrui %s1, %c7 : i64
    %s2 = arith.xori %s1, %b : i64
    %c = arith.shli %s2, %c17 : i64
    %s3 = arith.xori %s2, %c : i64
    return %s3 : i64
  }

  func.func private @fill(%a: !llvm.ptr, %n: i64, %kind: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c65535 = arith.constant 65535 : i64
    %c100 = arith.constant 100 : i64
    %c42 = arith.constant 42 : i64
    %seed0 = arith.constant 88172645463325252 : i64
    %seed = arith.addi %seed0, %n : i64
    %half = arith.divui %n, %c2 : i64
    %last = scf.for %i = %c0 to %n step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %s1 = func.call @xorshift(%s) : (i64) -> i64
      %rev = arith.subi %n, %i : i64
      %lo = arith.cmpi ult, %i, %half : i64
      %pipe = arith.select %lo, %i, %rev : i64
      %few = arith.andi %s1, %c15 : i64
      %small = arith.andi %s1, %c65535 : i64
      %is1 = arith.cmpi eq, %kind, %c1 : i64
      %is2 = arith.cmpi eq, %kind, %c2 : i64
      %is3 = arith.cmpi eq, %kind, %c3 : i64
      %is5 = arith.cmpi eq, %kind, %c5 : i64
      %is7 = arith.cmpi eq, %kind, %c7 : i64
      %is0 = arith.cmpi eq, %kind, %c0 : i64
      %is6 = arith.cmpi eq, %kind, %c6 : i64
      %v7 = arith.select %is7, %small, %s1 : i64
      %v5 = arith.select %is5, %few, %v7 : i64
      %v3 = arith.select %is3, %pipe, %v5 : i64
      %v2 = arith.select %is2, %c42, %v3 : i64
      %v1 = arith.select %is1, %rev, %v2 : i64
      %sorted = arith.ori %is0, %is6 : i1
      %v0 = arith.select %sorted, %i, %v1 : i64
      %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v0, %p : i64, !llvm.ptr
      scf.yield %s1 : i64
    }
    %perturb = arith.cmpi eq, %kind, %c6 : i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    %go = arith.andi %perturb, %some : i1
    scf.if %go {
      %swaps = arith.divui %n, %c100 : i64
      %unused = scf.for %j = %c0 to %swaps step %c1 iter_args(%s = %last) -> (i64) : i64 {
        %s1 = func.call @xorshift(%s) : (i64) -> i64
        %s2 = func.call @xorshift(%s1) : (i64) -> i64
        %x = arith.remui %s1, %n : i64
        %y = arith.remui %s2, %n : i64
        %px = llvm.getelementptr %a[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %py = llvm.getelementptr %a[%y] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %vx = llvm.load %px : !llvm.ptr -> i64
        %vy = llvm.load %py : !llvm.ptr -> i64
        llvm.store %vy, %px : i64, !llvm.ptr
        llvm.store %vx, %py : i64, !llvm.ptr
        scf.yield %s2 : i64
      }
    }
    return
  }

  // Reference: heapsort (Williams 1964) with a sift-down loop.
  func.func private @ref_sift(%q: !llvm.ptr, %i0: i64, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %r = scf.while (%i = %i0) : (i64) -> i64 {
      %l2 = arith.muli %i, %c2 : i64
      %child = arith.addi %l2, %c1 : i64
      %has = arith.cmpi slt, %child, %n : i64
      %s:2 = scf.if %has -> (i1, i64) {
        %right = arith.addi %child, %c1 : i64
        %hasr = arith.cmpi slt, %right, %n : i64
        %lv_p = llvm.getelementptr %q[%child] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %lv = llvm.load %lv_p : !llvm.ptr -> i64
        %pick = scf.if %hasr -> (i64) {
          %rv_p = llvm.getelementptr %q[%right] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %rv = llvm.load %rv_p : !llvm.ptr -> i64
          %rb = arith.cmpi ult, %lv, %rv : i64
          %c = arith.select %rb, %right, %child : i64
          scf.yield %c : i64
        } else {
          scf.yield %child : i64
        }
        %iv_p = llvm.getelementptr %q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %iv = llvm.load %iv_p : !llvm.ptr -> i64
        %cv_p = llvm.getelementptr %q[%pick] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cv = llvm.load %cv_p : !llvm.ptr -> i64
        %down = arith.cmpi ult, %iv, %cv : i64
        scf.if %down {
          llvm.store %cv, %iv_p : i64, !llvm.ptr
          llvm.store %iv, %cv_p : i64, !llvm.ptr
        }
        scf.yield %down, %pick : i1, i64
      } else {
        scf.yield %false, %i : i1, i64
      }
      scf.condition(%s#0) %s#1 : i64
    } do {
    ^bb0(%i1: i64):
      scf.yield %i1 : i64
    }
    return
  }
  func.func private @ref_sort(%q: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %half = arith.divui %n, %c2 : i64
    scf.for %j = %c0 to %half step %c1 : i64 {
      %jr = arith.subi %half, %j : i64
      %i = arith.subi %jr, %c1 : i64
      func.call @ref_sift(%q, %i, %n) : (!llvm.ptr, i64, i64) -> ()
    }
    %two = arith.cmpi uge, %n, %c2 : i64
    scf.if %two {
      %nm = arith.subi %n, %c1 : i64
      scf.for %j = %c0 to %nm step %c1 : i64 {
        %end = arith.subi %nm, %j : i64
        %p0 = llvm.getelementptr %q[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pe = llvm.getelementptr %q[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %p0 : !llvm.ptr -> i64
        %y = llvm.load %pe : !llvm.ptr -> i64
        llvm.store %y, %p0 : i64, !llvm.ptr
        llvm.store %x, %pe : i64, !llvm.ptr
        func.call @ref_sift(%q, %c0, %end) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Sorts a[0, n) with sorter 0 sort_u64, 1 sort_u64_par_width with width
  // 4 (IPS4o splits its top level into up to 4 tasks whatever the CPUs'
  // load, so the parallel paths are tested on a busy host too), 2
  // radix_sort_u64 (false: no memory), 3 sort16_u64, 4 algo.sort
  // (sort_u64_par: the width read at call time).
  func.func private @sort_with(%which: i64, %a: !llvm.ptr, %n: i64) -> i1 {
    %true = arith.constant true
    %wi = arith.index_cast %which : i64 to index
    %ok = scf.index_switch %wi -> i1
    case 0 {
      llvm.call @sort_u64(%a, %n) : (!llvm.ptr, i64) -> ()
      scf.yield %true : i1
    }
    case 1 {
      %w4 = arith.constant 4 : i64
      llvm.call @sort_u64_par_width(%a, %n, %w4) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %true : i1
    }
    case 2 {
      %r = llvm.call @radix_sort_u64(%a, %n) : (!llvm.ptr, i64) -> i1
      scf.yield %r : i1
    }
    case 3 {
      llvm.call @sort16_u64(%a, %n) : (!llvm.ptr, i64) -> ()
      scf.yield %true : i1
    }
    default {
      algo.sort %a, %n
      scf.yield %true : i1
    }
    return %ok : i1
  }

  // One case: 0 ok, else n * 1000 + kind * 10 + (1 mismatch, 2 no memory).
  func.func private @run(%which: i64, %n: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c1000 = arith.constant 1000 : i64
    %bytes0 = arith.muli %n, %c8 : i64
    %bytes = arith.maxui %bytes0, %c8 : i64
    %a = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %na = llvm.icmp "eq" %a, %null : !llvm.ptr
    %nbp = llvm.icmp "eq" %b, %null : !llvm.ptr
    %oom = arith.ori %na, %nbp : i1
    %code = scf.if %oom -> (i64) {
      scf.yield %c2 : i64
    } else {
      func.call @fill(%a, %n, %kind) : (!llvm.ptr, i64, i64) -> ()
      %cp = llvm.call @memcpy(%b, %a, %bytes0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ok = func.call @sort_with(%which, %a, %n) : (i64, !llvm.ptr, i64) -> i1
      func.call @ref_sort(%b, %n) : (!llvm.ptr, i64) -> ()
      %d = llvm.call @memcmp(%a, %b, %bytes0) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %same = arith.cmpi eq, %d, %z : i32
      %r1 = arith.select %same, %c0, %c1 : i64
      %r = arith.select %ok, %r1, %c2 : i64
      scf.yield %r : i64
    }
    scf.if %na {
    } else {
      llvm.call @free(%a) : (!llvm.ptr) -> ()
    }
    scf.if %nbp {
    } else {
      llvm.call @free(%b) : (!llvm.ptr) -> ()
    }
    %bad = arith.cmpi ne, %code, %c0 : i64
    %hi = arith.muli %n, %c1000 : i64
    %mid = arith.muli %kind, %c10 : i64
    %hm = arith.addi %hi, %mid : i64
    %full = arith.addi %hm, %code : i64
    %out = arith.select %bad, %full, %c0 : i64
    return %out : i64
  }

  // Every pattern at sizes [lo, hi) with the given step; first failure.
  func.func private @sweep(%which: i64, %lo: i64, %hi: i64, %step: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.for %n = %lo to %hi step %step iter_args(%acc = %c0) -> (i64) : i64 {
      %rk = scf.for %kind = %c0 to %c8 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %ok = arith.cmpi eq, %acc2, %c0 : i64
        %v = scf.if %ok -> (i64) {
          %code = func.call @run(%which, %n, %kind) : (i64, i64, i64) -> i64
          scf.yield %code : i64
        } else {
          scf.yield %acc2 : i64
        }
        scf.yield %v : i64
      }
      scf.yield %rk : i64
    }
    return %r : i64
  }

  // The network sorts all 2^16 0-1 inputs (0-1 principle: then it sorts
  // every input), and every n <= 16 of every pattern.
  func.func @test_sort_network() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c65536 = arith.constant 65536 : i64
    %c99 = arith.constant 99 : i64
    %buf = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %bad01 = scf.for %m = %c0 to %c65536 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ones = math.ctpop %m : i64
      scf.for %i = %c0 to %c16 step %c1 : i64 {
        %sh = arith.shrui %m, %i : i64
        %bit = arith.andi %sh, %c1 : i64
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %bit, %p : i64, !llvm.ptr
      }
      llvm.call @sort16_u64(%buf, %c16) : (!llvm.ptr, i64) -> ()
      // Sorted 0-1 vector: zeros then exactly `ones` ones.
      %wrong = scf.for %i = %c0 to %c16 step %c1 iter_args(%w = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        %zeros = arith.subi %c16, %ones : i64
        %want1 = arith.cmpi uge, %i, %zeros : i64
        %want = arith.extui %want1 : i1 to i64
        %ne = arith.cmpi ne, %v, %want : i64
        %ni = arith.extui %ne : i1 to i64
        %w1 = arith.addi %w, %ni : i64
        scf.yield %w1 : i64
      }
      %fail = arith.cmpi ne, %wrong, %c0 : i64
      %acc1 = arith.select %fail, %c99, %acc : i64
      scf.yield %acc1 : i64
    }
    %r = func.call @sweep(%c3, %c0, %c17, %c1) : (i64, i64, i64, i64) -> i64
    %ok01 = arith.cmpi eq, %bad01, %c0 : i64
    %out = arith.select %ok01, %r, %bad01 : i64
    return %out : i64
  }

  // sort_u64 at every size 0..300 (network, its 16/17 boundary and
  // pdqsort's insertion and ninther thresholds) and around the radix
  // crossover.
  func.func @test_sort_u64_sizes() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c301 = arith.constant 301 : i64
    %rmin = layout.constant @SORT_RADIX_MIN
    %r1 = func.call @sweep(%c0, %c0, %c301, %c1) : (i64, i64, i64, i64) -> i64
    %lo = arith.subi %rmin, %c2 : i64
    %hi = arith.addi %rmin, %c3 : i64
    %r2 = func.call @sweep(%c0, %lo, %hi, %c1) : (i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %r = arith.select %ok1, %r2, %r1 : i64
    return %r : i64
  }

  // sort_u64 at 100k keys (the radix path) and radix_sort_u64 itself.
  func.func @test_sort_u64_large() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.constant 100000 : i64
    %n1 = arith.constant 100001 : i64
    %c4097 = arith.constant 4097 : i64
    %c4098 = arith.constant 4098 : i64
    %r1 = func.call @sweep(%c0, %n, %n1, %c1) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @sweep(%c2, %n, %n1, %c1) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @sweep(%c2, %c1, %c4098, %c4097) : (i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %ok2 = arith.cmpi eq, %r2, %c0 : i64
    %x = arith.select %ok2, %r3, %r2 : i64
    %r = arith.select %ok1, %x, %r1 : i64
    return %r : i64
  }

  // sort_u64_par around its threshold (2 stripes), at an odd size and at
  // 1 Mi keys, every pattern.
  func.func @test_sort_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 180000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %smin = layout.constant @IPS_STRIPE_MIN
    %t2 = arith.muli %smin, %c2 : i64
    %lo = arith.subi %t2, %c1 : i64
    %hi = arith.addi %t2, %c2 : i64
    %r1 = func.call @sweep(%c1, %lo, %hi, %c1) : (i64, i64, i64, i64) -> i64
    %odd = arith.constant 700001 : i64
    %odd1 = arith.constant 700002 : i64
    %r2 = func.call @sweep(%c1, %odd, %odd1, %c1) : (i64, i64, i64, i64) -> i64
    %mi = arith.constant 1048576 : i64
    %mi1 = arith.constant 1048577 : i64
    %r3 = func.call @sweep(%c1, %mi, %mi1, %c1) : (i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %ok2 = arith.cmpi eq, %r2, %c0 : i64
    %x = arith.select %ok2, %r3, %r2 : i64
    %r = arith.select %ok1, %x, %r1 : i64
    return %r : i64
  }

  // algo.sort sorts below IPS4o's threshold (its sequential base case) and
  // above it (parallel samplesort).
  func.func @test_sort_algo_op() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %n1 = arith.constant 5000 : i64
    %n2 = arith.constant 300000 : i64
    %r1 = func.call @run(%c4, %n1, %c4) : (i64, i64, i64) -> i64
    %r2 = func.call @run(%c4, %n2, %c4) : (i64, i64, i64) -> i64
    %r3 = func.call @run(%c4, %n2, %c7) : (i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %ok2 = arith.cmpi eq, %r2, %c0 : i64
    %x = arith.select %ok2, %r3, %r2 : i64
    %r = arith.select %ok1, %x, %r1 : i64
    return %r : i64
  }

  // Best of 3 times (ns) of sorter `which` on fresh random copies of src.
  func.func private @time_sort(%which: i64, %src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant 9223372036854775807 : i64
    %bytes = arith.muli %n, %c8 : i64
    %best = scf.for %i = %c0 to %c3 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %cp = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %ok = func.call @sort_with(%which, %dst, %n) : (i64, !llvm.ptr, i64) -> i1
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %b, %d : i64
      scf.yield %b1 : i64
    }
    return %best : i64
  }

  // Number of adjacent pairs out of order.
  func.func private @inversions(%a: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c1 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %im = arith.subi %i, %c1 : i64
      %p0 = llvm.getelementptr %a[%im] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %p0 : !llvm.ptr -> i64
      %y = llvm.load %p1 : !llvm.ptr -> i64
      %bad = arith.cmpi ugt, %x, %y : i64
      %b = arith.extui %bad : i1 to i64
      %k1 = arith.addi %k, %b : i64
      scf.yield %k1 : i64
    }
    return %r : i64
  }

  // sort_u64 against radix_sort_u64 on random keys, 64 .. 64 Ki: the
  // radix crossover (@SORT_RADIX_MIN) is where radix starts winning.
  func.func @test_sort_radix_crossover() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %top = arith.constant 65536 : i64
    %bytes = arith.muli %top, %c8 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %fin:2 = scf.while (%n = %c64, %acc = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n, %acc : i64, i64
    } do {
    ^bb0(%n: i64, %acc: i64):
      func.call @fill(%src, %n, %c4) : (!llvm.ptr, i64, i64) -> ()
      %ts = func.call @time_sort(%c0, %src, %dst, %n) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %inv1 = func.call @inversions(%dst, %n) : (!llvm.ptr, i64) -> i64
      %tr = func.call @time_sort(%c2, %src, %dst, %n) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %inv2 = func.call @inversions(%dst, %n) : (!llvm.ptr, i64) -> i64
      %m = llvm.mlir.addressof @m_sort : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%n) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_seq : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ts) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_radix : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%tr) : (i64) -> ()
      %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @puts(%mn) : (!llvm.ptr) -> ()
      %inv = arith.addi %inv1, %inv2 : i64
      %acc1 = arith.addi %acc, %inv : i64
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2, %acc1 : i64, i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %fin#1 : i64
  }

  // Host steal time of every CPU so far (0 without KVM steal time).
  func.func private @steal_all() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %s = scf.for %cpu = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %v = llvm.call @sched_cpu_stat(%cpu, %c1) : (i64, i64) -> i64
      %v0 = arith.maxsi %v, %c0 : i64
      %a = arith.addi %acc, %v0 : i64
      scf.yield %a : i64
    }
    return %s : i64
  }

  // sort_u64 against IPS4o split 4 ways and algo.sort on random keys,
  // 128 Ki .. 4 Mi.
  func.func @test_sort_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %lo = arith.constant 131072 : i64
    %top = arith.constant 4194304 : i64
    %bytes = arith.muli %top, %c8 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %n1 = llvm.icmp "eq" %src, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %dst, %null : !llvm.ptr
    %oom = arith.ori %n1, %n2 : i1
    %r = scf.if %oom -> (i64) {
      scf.yield %c2 : i64
    } else {
      %fin:2 = scf.while (%n = %lo, %acc = %c0) : (i64, i64) -> (i64, i64) {
        %go = arith.cmpi ule, %n, %top : i64
        scf.condition(%go) %n, %acc : i64, i64
      } do {
      ^bb0(%n: i64, %acc: i64):
        func.call @fill(%src, %n, %c4) : (!llvm.ptr, i64, i64) -> ()
        %s0 = func.call @steal_all() : () -> i64
        %w0 = llvm.call @monotonic_ns() : () -> i64
        %ts = func.call @time_sort(%c0, %src, %dst, %n) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %tp = func.call @time_sort(%c1, %src, %dst, %n) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %inv0 = func.call @inversions(%dst, %n) : (!llvm.ptr, i64) -> i64
        %ta = func.call @time_sort(%c4, %src, %dst, %n) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %inv1 = func.call @inversions(%dst, %n) : (!llvm.ptr, i64) -> i64
        %inv = arith.addi %inv0, %inv1 : i64
        %s1 = func.call @steal_all() : () -> i64
        %w1 = llvm.call @monotonic_ns() : () -> i64
        %m = llvm.mlir.addressof @m_par_n : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%n) : (i64) -> ()
        %m1 = llvm.mlir.addressof @m_par_seq : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        %us = arith.divui %ts, %c1000 : i64
        llvm.call @putu64(%us) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_par_par : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %up = arith.divui %tp, %c1000 : i64
        llvm.call @putu64(%up) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_speedup : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        %t100 = arith.muli %ts, %c100 : i64
        %tp1 = arith.maxui %tp, %c1 : i64
        %sp = arith.divui %t100, %tp1 : i64
        llvm.call @putu64(%sp) : (i64) -> ()
        %ma = llvm.mlir.addressof @m_adaptive : !llvm.ptr
        llvm.call @puts(%ma) : (!llvm.ptr) -> ()
        %ua = arith.divui %ta, %c1000 : i64
        llvm.call @putu64(%ua) : (i64) -> ()
        %mas = llvm.mlir.addressof @m_aspeedup : !llvm.ptr
        llvm.call @puts(%mas) : (!llvm.ptr) -> ()
        %ta1 = arith.maxui %ta, %c1 : i64
        %asp = arith.divui %t100, %ta1 : i64
        llvm.call @putu64(%asp) : (i64) -> ()
        %mst = llvm.mlir.addressof @m_steal : !llvm.ptr
        llvm.call @puts(%mst) : (!llvm.ptr) -> ()
        %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %ncpu = llvm.load %cg : !llvm.ptr -> i64
        %dw = arith.subi %w1, %w0 : i64
        %wall = arith.muli %dw, %ncpu : i64
        %wall1 = arith.maxui %wall, %c1 : i64
        %ds = arith.subi %s1, %s0 : i64
        %ds1000 = arith.muli %ds, %c1000 : i64
        %pm = arith.divui %ds1000, %wall1 : i64
        llvm.call @putu64(%pm) : (i64) -> ()
        %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
        llvm.call @puts(%mn) : (!llvm.ptr) -> ()
        %acc1 = arith.addi %acc, %inv : i64
        %n2x = arith.muli %n, %c2 : i64
        scf.yield %n2x, %acc1 : i64, i64
      }
      scf.yield %fin#1 : i64
    }
    scf.if %n1 {
    } else {
      llvm.call @free(%src) : (!llvm.ptr) -> ()
    }
    scf.if %n2 {
    } else {
      llvm.call @free(%dst) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // median_u64 of the n keys v (stored to a), and whether a is then sorted.
  func.func private @median_of(%a: !llvm.ptr, %v: !llvm.ptr, %n: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %bytes = arith.muli %n, %c8 : i64
    %cp = llvm.call @memcpy(%a, %v, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %m = llvm.call @median_u64(%a, %n) : (!llvm.ptr, i64) -> i64
    %true = arith.constant true
    %nm = arith.subi %n, %c1 : i64
    %ok = scf.for %i = %c0 to %nm step %c1 iter_args(%o = %true) -> (i1) : i64 {
      %j = arith.addi %i, %c1 : i64
      %pi = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pj = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %pi : !llvm.ptr -> i64
      %y = llvm.load %pj : !llvm.ptr -> i64
      %le = arith.cmpi ule, %x, %y : i64
      %o1 = arith.andi %o, %le : i1
      scf.yield %o1 : i1
    }
    return %m, %ok : i64, i1
  }

  llvm.mlir.global internal constant @med5(dense<[9, 1, 7, 3, 5]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @med4(dense<[8, 2, 6, 4]> : tensor<4xi64>) : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @med1(dense<[42]> : tensor<1xi64>) : !llvm.array<1 x i64>
  llvm.mlir.global internal constant @med2(dense<[-2, -4]> : tensor<2xi64>) : !llvm.array<2 x i64>

  func.func @test_sort_median() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c42 = arith.constant 42 : i64
    %top = arith.constant -3 : i64
    %a = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %v5 = llvm.mlir.addressof @med5 : !llvm.ptr
    %v4 = llvm.mlir.addressof @med4 : !llvm.ptr
    %v1 = llvm.mlir.addressof @med1 : !llvm.ptr
    %v2 = llvm.mlir.addressof @med2 : !llvm.ptr
    %m5:2 = func.call @median_of(%a, %v5, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
    %r0 = func.call @t_expect_eq(%c0, %m5#0, %c5, %c1) : (i64, i64, i64, i64) -> i64
    %r1 = func.call @t_expect(%r0, %m5#1, %c2) : (i64, i1, i64) -> i64
    %m4:2 = func.call @median_of(%a, %v4, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
    %r2 = func.call @t_expect_eq(%r1, %m4#0, %c5, %c3) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect(%r2, %m4#1, %c4) : (i64, i1, i64) -> i64
    %m1:2 = func.call @median_of(%a, %v1, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
    %r4 = func.call @t_expect_eq(%r3, %m1#0, %c42, %c5) : (i64, i64, i64, i64) -> i64
    %m2:2 = func.call @median_of(%a, %v2, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
    %r5 = func.call @t_expect_eq(%r4, %m2#0, %top, %c6) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @t_expect(%r5, %m2#1, %c7) : (i64, i1, i64) -> i64
    return %r6 : i64
  }
}
