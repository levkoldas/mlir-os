// Strike register (net/tls/config.mlir tls_strike_use): lock-free
// insert-if-absent under concurrency, lazy expiry, full windows, and the
// cost per insert from one task against tasks on every CPU.
//
// Ids: id n has k0 = (n / 4) * 64 + 65536 n (home slot (n / 4) * 64, so
// four ids share every home and probe past each other) and k1 = n + salt.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @tls_strike_use(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_online_count() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_head("strike: ns per insert, 1 task \00")
  llvm.mlir.global internal constant @m_par(", all CPUs (\00")
  llvm.mlir.global internal constant @m_tail(" CPUs) \00")

  // Writes the ids n = 0..cnt-1 (16 bytes each) with k1 = n + salt.
  func.func private @make_ids(%ids: !llvm.ptr, %cnt: i64, %salt: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    scf.for %n = %c0 to %cnt step %c1 : i64 {
      %q = arith.divui %n, %c4 : i64
      %home = arith.shli %q, %c6 : i64
      %hi = arith.shli %n, %c16 : i64
      %k0 = arith.addi %home, %hi : i64
      %k1 = arith.addi %n, %salt : i64
      %w = arith.muli %n, %c2 : i64
      %p0 = llvm.getelementptr %ids[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w1 = arith.addi %w, %c1 : i64
      %p1 = llvm.getelementptr %ids[%w1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k0, %p0 : i64, !llvm.ptr
      llvm.store %k1, %p1 : i64, !llvm.ptr
    }
    return
  }

  // Slots whose state is not 0 (never used).
  func.func private @used_slots(%reg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 4096 : i64
    %u = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %w = arith.muli %i, %c3 : i64
      %w2 = arith.addi %w, %c3 : i64
      %w3 = arith.subi %w2, %c1 : i64
      %p = llvm.getelementptr %reg[%w3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %st = llvm.load %p : !llvm.ptr -> i64
      %nz = arith.cmpi ne, %st, %c0 : i64
      %b = arith.extui %nz : i1 to i64
      %a2 = arith.addi %a, %b : i64
      scf.yield %a2 : i64
    }
    return %u : i64
  }

  // Every id inserted `rep` times by iterations t = 0..cnt*rep-1 (id t mod
  // cnt, so the halves lazy splitting hands to other CPUs reach the same
  // ids at about the same time); accepts[n] counts results 0, the last
  // word results 2.  Returns the elapsed ns.
  func.func private @insert_all(%reg: !llvm.ptr, %ids: !llvm.ptr, %cnt: i64, %rep: i64, %acc: !llvm.ptr, %expiry: i64, %now: i64, %par: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %total = arith.muli %cnt, %rep : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.if %par {
      work.parallel_for %c0 to %total grain %c16 {
      ^bb0(%t: i64):
        %n = arith.remui %t, %cnt : i64
        %w = arith.muli %n, %c2 : i64
        %idp = llvm.getelementptr %ids[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r = func.call @tls_strike_use(%reg, %idp, %expiry, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %fresh = arith.cmpi eq, %r, %c0 : i64
        %full = arith.cmpi eq, %r, %c2 : i64
        %slot = arith.select %full, %cnt, %n : i64
        %count = arith.ori %fresh, %full : i1
        scf.if %count {
          %ap = llvm.getelementptr %acc[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.atomicrmw add %ap, %c1 seq_cst : !llvm.ptr, i64
        }
        work.parallel_yield
      }
    } else {
      scf.for %t = %c0 to %total step %c1 : i64 {
        %n = arith.remui %t, %cnt : i64
        %w = arith.muli %n, %c2 : i64
        %idp = llvm.getelementptr %ids[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r = func.call @tls_strike_use(%reg, %idp, %expiry, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %fresh = arith.cmpi eq, %r, %c0 : i64
        %full = arith.cmpi eq, %r, %c2 : i64
        %slot = arith.select %full, %cnt, %n : i64
        %count = arith.ori %fresh, %full : i1
        scf.if %count {
          %ap = llvm.getelementptr %acc[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.atomicrmw add %ap, %c1 seq_cst : !llvm.ptr, i64
        }
      }
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    return %dt : i64
  }

  // accepts[0..cnt) all equal `want` and no full window: acc' or code.
  func.func private @check_acc(%e: i64, %acc: !llvm.ptr, %cnt: i64, %want: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ok = scf.for %n = %c0 to %cnt step %c1 iter_args(%a = %e) -> (i64) : i64 {
      %ap = llvm.getelementptr %acc[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %ap : !llvm.ptr -> i64
      %a2 = func.call @t_expect_eq(%a, %v, %want, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a2 : i64
    }
    %fp = llvm.getelementptr %acc[%cnt] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %f = llvm.load %fp : !llvm.ptr -> i64
    %c100 = arith.constant 100 : i64
    %fc = arith.addi %code, %c100 : i64
    %r = func.call @t_expect_eq(%ok, %f, %c0, %fc) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_tls_strike_concurrent() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c33 = arith.constant 33 : i64
    %true = arith.constant true
    %false = arith.constant false
    %z8 = arith.constant 0 : i8
    %cnt = arith.constant 512 : i64
    %rep = arith.constant 8 : i64
    %regsz = arith.constant 98304 : i64
    %now = arith.constant 1000000 : i64
    %live = arith.constant 1000000000000 : i64
    %later = arith.constant 2000000000000 : i64
    %much = arith.constant 3000000000000 : i64
    %idsz = arith.muli %cnt, %c16 : i64
    %cnt1 = arith.addi %cnt, %c1 : i64
    %accsz = arith.muli %cnt1, %c8 : i64
    %reg = llvm.call @alloc_zeroed(%regsz) : (i64) -> !llvm.ptr
    %ids = llvm.call @alloc_zeroed(%idsz) : (i64) -> !llvm.ptr
    %acc = llvm.call @alloc_zeroed(%accsz) : (i64) -> !llvm.ptr
    // 1. Every id from tasks on every CPU, 8 times each: one accept per id.
    %salt1 = arith.constant 7 : i64
    func.call @make_ids(%ids, %cnt, %salt1) : (!llvm.ptr, i64, i64) -> ()
    %tpar = func.call @insert_all(%reg, %ids, %cnt, %rep, %acc, %live, %now, %true) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i1) -> i64
    %e1 = func.call @check_acc(%c0, %acc, %cnt, %c1, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %u1 = func.call @used_slots(%reg) : (!llvm.ptr) -> i64
    %e2 = func.call @t_expect_eq(%e1, %u1, %cnt, %c2) : (i64, i64, i64, i64) -> i64
    // 2. Lazy expiry: once the first ids expired, new ids with the same
    // homes reuse their slots (no slot newly used), concurrently again,
    // and are then replays.
    "llvm.intr.memset"(%acc, %z8, %accsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %salt2 = arith.constant 100000 : i64
    func.call @make_ids(%ids, %cnt, %salt2) : (!llvm.ptr, i64, i64) -> ()
    %tl = func.call @insert_all(%reg, %ids, %cnt, %rep, %acc, %much, %later, %true) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i1) -> i64
    %c3 = arith.constant 3 : i64
    %e3 = func.call @check_acc(%e2, %acc, %cnt, %c1, %c3) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %u2 = func.call @used_slots(%reg) : (!llvm.ptr) -> i64
    %c4 = arith.constant 4 : i64
    %e4 = func.call @t_expect_eq(%e3, %u2, %cnt, %c4) : (i64, i64, i64, i64) -> i64
    // 3. A full window: 33 live ids with one home; the 33rd finds no slot.
    %one = llvm.call @alloc_zeroed(%regsz) : (i64) -> !llvm.ptr
    %idb = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %idb1 = llvm.getelementptr %idb[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %home = arith.constant 4090 : i64
    %e5 = scf.for %k = %c0 to %c33 step %c1 iter_args(%a = %e4) -> (i64) : i64 {
      llvm.store %home, %idb : i64, !llvm.ptr
      llvm.store %k, %idb1 : i64, !llvm.ptr
      %r = func.call @tls_strike_use(%one, %idb, %live, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %c32 = arith.constant 32 : i64
      %is32 = arith.cmpi eq, %k, %c32 : i64
      %want = arith.select %is32, %c2, %c0 : i64
      %c5 = arith.constant 5 : i64
      %a2 = func.call @t_expect_eq(%a, %r, %want, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %a2 : i64
    }
    // 4. Cost: the same workload (fresh register) from one task.
    "llvm.intr.memset"(%acc, %z8, %accsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%one, %z8, %regsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    func.call @make_ids(%ids, %cnt, %salt1) : (!llvm.ptr, i64, i64) -> ()
    %tser = func.call @insert_all(%one, %ids, %cnt, %rep, %acc, %live, %now, %false) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i1) -> i64
    %c6 = arith.constant 6 : i64
    %e6 = func.call @check_acc(%e5, %acc, %cnt, %c1, %c6) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %ops = arith.muli %cnt, %rep : i64
    %ns1 = arith.divui %tser, %ops : i64
    %nsp = arith.divui %tpar, %ops : i64
    %p = llvm.call @sched_online_count() : () -> i64
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    %mp = llvm.mlir.addressof @m_par : !llvm.ptr
    %mt = llvm.mlir.addressof @m_tail : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ns1) : (i64) -> ()
    llvm.call @puts(%mp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%p) : (i64) -> ()
    llvm.call @puts(%mt) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nsp) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @free(%idb) : (!llvm.ptr) -> ()
    llvm.call @free(%one) : (!llvm.ptr) -> ()
    llvm.call @free(%acc) : (!llvm.ptr) -> ()
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    llvm.call @free(%reg) : (!llvm.ptr) -> ()
    return %e6 : i64
  }
}
