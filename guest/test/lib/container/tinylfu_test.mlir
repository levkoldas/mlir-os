// tinylfu tests (lib/container/tinylfu.mlir): bad capacities, the
// doorkeeper (a key's first access only sets its bits, estimate 1), counts
// up to saturation (15 + 1), admission by estimate, and aging after W =
// 10 capacity accesses (counters halved, doorkeeper cleared, one reset).
// test_tinylfu_bench prints ns per tlfu_record and per tlfu_estimate (x100,
// best of 3 runs of 1M random keys over a capacity of 2^20 keys: a table
// and doorkeeper far beyond the caches, so the figure is cache misses per
// access).
module {
  llvm.func @tlfu_create(i64) -> !llvm.ptr
  llvm.func @tlfu_destroy(!llvm.ptr)
  llvm.func @tlfu_record(!llvm.ptr, i64)
  llvm.func @tlfu_estimate(!llvm.ptr, i64) -> i64
  llvm.func @tlfu_admit(!llvm.ptr, i64, i64) -> i1
  llvm.func @tlfu_resets(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @tb_head("bench tinylfu record ns_x100 \00")
  llvm.mlir.global internal constant @tb_est(" estimate ns_x100 \00")
  llvm.mlir.global internal constant @tb_nl("\0A\00")

  func.func private @tt_record(%t: !llvm.ptr, %k: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      llvm.call @tlfu_record(%t, %k) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @test_tinylfu_counts() -> i64 attributes {test.pure} {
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
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c100 = arith.constant 100 : i64
    %c990 = arith.constant 990 : i64
    %ka = arith.constant 1000001 : i64
    %kb = arith.constant 2000003 : i64
    %kc = arith.constant 3000007 : i64
    %kd = arith.constant 4000037 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad = llvm.call @tlfu_create(%c0) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %bad, %null : !llvm.ptr
    %e0 = func.call @t_expect(%c0, %isnull, %c1) : (i64, i1, i64) -> i64
    %t = llvm.call @tlfu_create(%c100) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    %e1 = func.call @t_expect(%e0, %ok, %c2) : (i64, i1, i64) -> i64
    // Never seen: 0; once: 1 (doorkeeper only); five times: 5.
    %z = llvm.call @tlfu_estimate(%t, %ka) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %z, %c0, %c3) : (i64, i64, i64, i64) -> i64
    func.call @tt_record(%t, %ka, %c1) : (!llvm.ptr, i64, i64) -> ()
    %one = llvm.call @tlfu_estimate(%t, %ka) : (!llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %one, %c1, %c4) : (i64, i64, i64, i64) -> i64
    func.call @tt_record(%t, %ka, %c4) : (!llvm.ptr, i64, i64) -> ()
    %five = llvm.call @tlfu_estimate(%t, %ka) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %five, %c5, %c5) : (i64, i64, i64, i64) -> i64
    // Saturation at 15 counted + 1 doorkeeper.
    func.call @tt_record(%t, %kb, %c20) : (!llvm.ptr, i64, i64) -> ()
    %sat = llvm.call @tlfu_estimate(%t, %kb) : (!llvm.ptr, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %sat, %c16, %c6) : (i64, i64, i64, i64) -> i64
    // Admission: 5 beats 2, 2 does not beat 5, equal does not win.
    func.call @tt_record(%t, %kc, %c2) : (!llvm.ptr, i64, i64) -> ()
    %a1 = llvm.call @tlfu_admit(%t, %ka, %kc) : (!llvm.ptr, i64, i64) -> i1
    %e6 = func.call @t_expect(%e5, %a1, %c7) : (i64, i1, i64) -> i64
    %a2 = llvm.call @tlfu_admit(%t, %kc, %ka) : (!llvm.ptr, i64, i64) -> i1
    %true = arith.constant true
    %na2 = arith.xori %a2, %true : i1
    %e7 = func.call @t_expect(%e6, %na2, %c8) : (i64, i1, i64) -> i64
    %a3 = llvm.call @tlfu_admit(%t, %ka, %ka) : (!llvm.ptr, i64, i64) -> i1
    %na3 = arith.xori %a3, %true : i1
    %e8 = func.call @t_expect(%e7, %na3, %c9) : (i64, i1, i64) -> i64
    // 1 + 4 + 20 + 2 = 27 accesses so far; key D 10 times (estimate 10:
    // 9 counted), then distinct keys once each up to W = 1000 accesses:
    // the aging halves D's 9 to 4 and clears the doorkeeper.
    func.call @tt_record(%t, %kd, %c10) : (!llvm.ptr, i64, i64) -> ()
    %d10 = llvm.call @tlfu_estimate(%t, %kd) : (!llvm.ptr, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %d10, %c10, %c10) : (i64, i64, i64, i64) -> i64
    %r0 = llvm.call @tlfu_resets(%t) : (!llvm.ptr) -> i64
    %e10 = func.call @t_expect_eq(%e9, %r0, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %rest = arith.constant 963 : i64
    %kbase = arith.constant 7000000 : i64
    scf.for %i = %c0 to %rest step %c1 : i64 {
      %k = arith.addi %kbase, %i : i64
      llvm.call @tlfu_record(%t, %k) : (!llvm.ptr, i64) -> ()
    }
    %r1 = llvm.call @tlfu_resets(%t) : (!llvm.ptr) -> i64
    %e11 = func.call @t_expect_eq(%e10, %r1, %c1, %c12) : (i64, i64, i64, i64) -> i64
    %d4 = llvm.call @tlfu_estimate(%t, %kd) : (!llvm.ptr, i64) -> i64
    %c13 = arith.constant 13 : i64
    %e12 = func.call @t_expect_eq(%e11, %d4, %c4, %c13) : (i64, i64, i64, i64) -> i64
    llvm.call @tlfu_destroy(%t) : (!llvm.ptr) -> ()
    return %e12 : i64
  }

  func.func private @tt_xs(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // ns x100 per call over 1M random keys, best of 3; est selects
  // tlfu_estimate, else tlfu_record.  Also returns the sum of the
  // estimates (0 for records), which the caller checks.
  func.func private @tt_bench(%t: !llvm.ptr, %est: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c100 = arith.constant 100 : i64
    %c4095 = arith.constant 4095 : i64
    %n = arith.constant 1000000 : i64
    %max = arith.constant 9223372036854775807 : i64
    %seed = arith.constant 88172645463325252 : i64
    %best:2 = scf.for %rep = %c0 to %c3 step %c1 iter_args(%bst = %max, %sink = %c0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %f:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed, %acc = %sink) -> (i64, i64) : i64 {
        %x1 = func.call @tt_xs(%x) : (i64) -> i64
        // A working set of 4096 hot keys among cold ones.
        %hot = arith.andi %x1, %c4095 : i64
        %k = arith.select %est, %hot, %x1 : i64
        %a = scf.if %est -> (i64) {
          %v = llvm.call @tlfu_estimate(%t, %k) : (!llvm.ptr, i64) -> i64
          %s = arith.addi %acc, %v : i64
          scf.yield %s : i64
        } else {
          llvm.call @tlfu_record(%t, %k) : (!llvm.ptr, i64) -> ()
          scf.yield %acc : i64
        }
        scf.yield %x1, %a : i64, i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %bst, %d : i64
      scf.yield %b1, %f#1 : i64, i64
    }
    %x100 = arith.muli %best#0, %c100 : i64
    %per = arith.divui %x100, %n : i64
    return %per, %best#1 : i64, i64
  }

  func.func @test_tinylfu_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 1048576 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @tlfu_create(%cap) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %false = arith.constant false
      %true = arith.constant true
      %rec:2 = func.call @tt_bench(%t, %false) : (!llvm.ptr, i1) -> (i64, i64)
      %est:2 = func.call @tt_bench(%t, %true) : (!llvm.ptr, i1) -> (i64, i64)
      %h = llvm.mlir.addressof @tb_head : !llvm.ptr
      %l = llvm.mlir.addressof @tb_est : !llvm.ptr
      %nl = llvm.mlir.addressof @tb_nl : !llvm.ptr
      llvm.call @puts(%h) : (!llvm.ptr) -> ()
      llvm.call @putu64(%rec#0) : (i64) -> ()
      llvm.call @puts(%l) : (!llvm.ptr) -> ()
      llvm.call @putu64(%est#0) : (i64) -> ()
      llvm.call @puts(%nl) : (!llvm.ptr) -> ()
      llvm.call @tlfu_destroy(%t) : (!llvm.ptr) -> ()
      // The hot keys were recorded: their estimates cannot all be 0.
      %seen = arith.cmpi ne, %est#1, %c0 : i64
      %rr = arith.select %seen, %c0, %c1 : i64
      scf.yield %rr : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }
}
