// Allocator benches (case base): nanoseconds per operation of the page
// and object allocator paths, each the best of BENCH_ROUNDS rounds,
// printed as "bench: <name> <ns> ns/op" lines.
//
// test_phys_bench: phys_alloc + phys_free of one order-0 block and of one
//   order-3 block on this CPU's node (the buddy path itself, without the
//   per-CPU page cache: every pair takes the node lock twice and merges
//   the block back into its buddies), of one order-9 block (2 MiB, tail
//   descriptors included), phys_alloc_batch + phys_free_batch of 32 pages,
//   per page, and phys_block_of of an order-9 block's last page (which must
//   name the block: code 8).
// test_slab_bench: 4096 alloc(64), then their frees, per pair (the
//   magazines hold 30 objects, so most pairs exchange magazines with the
//   depot and refill from or spill to the slab layer); then the same on
//   every CPU at once (one pinned batch task per CPU, released together),
//   wall time per pair.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @phys_alloc_batch(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @phys_free_batch(i64, !llvm.ptr, i64)
  llvm.func @phys_block_of(i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_bench("bench: \00")
  llvm.mlir.global internal constant @m_unit(" ns/op\0A\00")
  llvm.mlir.global internal constant @m_o0("phys order0 pair \00")
  llvm.mlir.global internal constant @m_o3("phys order3 pair \00")
  llvm.mlir.global internal constant @m_batch("phys batch32 page \00")
  llvm.mlir.global internal constant @m_o9("phys order9 pair \00")
  llvm.mlir.global internal constant @m_blockof("phys block_of tail \00")
  llvm.mlir.global internal constant @m_slab1("slab 64B pair, one cpu \00")
  llvm.mlir.global internal constant @m_slabn("slab 64B pair, every cpu \00")
  // Released workers of the every-CPU slab bench (0 until the start).
  llvm.mlir.global internal @go(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @ready(0 : i64) {alignment = 64 : i64} : i64

  // Prints "bench: <name><ns with two decimals> ns/op" for `cycles` over
  // `ops` operations.
  func.func private @report(%name: !llvm.ptr, %cycles: i64, %ops: i64) {
    %c100 = arith.constant 100 : i64
    %c10 = arith.constant 10 : i64
    %k5 = arith.constant 100000 : i64
    %k6 = arith.constant 1000000 : i64
    %hz = llvm.call @clock_tsc_hz() : () -> i64
    %x = arith.muli %cycles, %k5 : i64
    %per = arith.divui %x, %ops : i64
    %y = arith.muli %per, %k6 : i64
    %cents = arith.divui %y, %hz : i64
    %ip = arith.divui %cents, %c100 : i64
    %fp = arith.remui %cents, %c100 : i64
    %d1 = arith.divui %fp, %c10 : i64
    %d2 = arith.remui %fp, %c10 : i64
    %zero = arith.constant 48 : i64
    %a1 = arith.addi %d1, %zero : i64
    %a2 = arith.addi %d2, %zero : i64
    %b1 = arith.trunci %a1 : i64 to i8
    %b2 = arith.trunci %a2 : i64 to i8
    %dot = arith.constant 46 : i8
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ip) : (i64) -> ()
    llvm.call @putc(%dot) : (i8) -> ()
    llvm.call @putc(%b1) : (i8) -> ()
    llvm.call @putc(%b2) : (i8) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    return
  }

  // Cycles of n phys_alloc(order) + phys_free pairs, best of 7 rounds;
  // false in the second result when an allocation failed.
  func.func private @pairs(%order: i64, %n: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %max = arith.constant -1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %np = work.percpu_ref @percpu::@node
    %node = llvm.load %np : !llvm.ptr -> i64
    %r:2 = scf.for %k = %c0 to %c7 step %c1 iter_args(%best = %max, %ok = %true) -> (i64, i1) : i64 {
      %t0 = native.rdtsc
      %good = scf.for %i = %c0 to %n step %c1 iter_args(%g = %ok) -> (i1) : i64 {
        %p = llvm.call @phys_alloc(%order, %node) : (i64, i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %p, %z : !llvm.ptr
        scf.if %got {
          llvm.call @phys_free(%p) : (!llvm.ptr) -> ()
        }
        %g1 = arith.andi %g, %got : i1
        scf.yield %g1 : i1
      }
      %t1 = native.rdtsc
      %d = arith.subi %t1, %t0 : i64
      %b = arith.minui %best, %d : i64
      scf.yield %b, %good : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  func.func @test_phys_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %n = arith.constant 4096 : i64
    %max = arith.constant -1 : i64
    %true = arith.constant true
    %o0, %ok0 = func.call @pairs(%c0, %n) : (i64, i64) -> (i64, i1)
    %o3, %ok3 = func.call @pairs(%c3, %n) : (i64, i64) -> (i64, i1)
    %np = work.percpu_ref @percpu::@node
    %node = llvm.load %np : !llvm.ptr -> i64
    %buf = llvm.alloca %c32 x !llvm.ptr : (i64) -> !llvm.ptr
    %rounds = arith.constant 128 : i64
    %b:2 = scf.for %k = %c0 to %c7 step %c1 iter_args(%best = %max, %ok = %true) -> (i64, i1) : i64 {
      %t0 = native.rdtsc
      %good = scf.for %i = %c0 to %rounds step %c1 iter_args(%g = %ok) -> (i1) : i64 {
        %got = llvm.call @phys_alloc_batch(%node, %c0, %buf, %c32) : (i64, i64, !llvm.ptr, i64) -> i64
        llvm.call @phys_free_batch(%node, %buf, %got) : (i64, !llvm.ptr, i64) -> ()
        %all = arith.cmpi eq, %got, %c32 : i64
        %g1 = arith.andi %g, %all : i1
        scf.yield %g1 : i1
      }
      %t1 = native.rdtsc
      %d = arith.subi %t1, %t0 : i64
      %bb = arith.minui %best, %d : i64
      scf.yield %bb, %good : i64, i1
    }
    // An order-9 pair (its tail descriptors), then phys_block_of of the
    // block's last page, which must name the block.
    %c9 = arith.constant 9 : i64
    %c512 = arith.constant 512 : i64
    %o9, %ok9 = func.call @pairs(%c9, %c512) : (i64, i64) -> (i64, i1)
    %blk = llvm.call @phys_alloc(%c9, %node) : (i64, i64) -> !llvm.ptr
    %bi = llvm.ptrtoint %blk : !llvm.ptr to i64
    %lastoff = arith.constant 2093056 : i64
    %last = arith.addi %bi, %lastoff : i64
    %c12 = arith.constant 12 : i64
    %c5 = arith.constant 5 : i64
    %hpfn = arith.shrui %bi, %c12 : i64
    %hsh = arith.shli %hpfn, %c5 : i64
    %want = arith.ori %hsh, %c9 : i64
    %lk:2 = scf.for %k = %c0 to %c7 step %c1 iter_args(%best = %max, %ok = %true) -> (i64, i1) : i64 {
      %t0 = native.rdtsc
      %good = scf.for %i = %c0 to %n step %c1 iter_args(%g = %ok) -> (i1) : i64 {
        %v = llvm.call @phys_block_of(%last) : (i64) -> i64
        %same = arith.cmpi eq, %v, %want : i64
        %g1 = arith.andi %g, %same : i1
        scf.yield %g1 : i1
      }
      %t1 = native.rdtsc
      %d = arith.subi %t1, %t0 : i64
      %bb = arith.minui %best, %d : i64
      scf.yield %bb, %good : i64, i1
    }
    llvm.call @phys_free(%blk) : (!llvm.ptr) -> ()
    %m9 = llvm.mlir.addressof @m_o9 : !llvm.ptr
    func.call @report(%m9, %o9, %c512) : (!llvm.ptr, i64, i64) -> ()
    %mk = llvm.mlir.addressof @m_blockof : !llvm.ptr
    func.call @report(%mk, %lk#0, %n) : (!llvm.ptr, i64, i64) -> ()
    %m0 = llvm.mlir.addressof @m_o0 : !llvm.ptr
    func.call @report(%m0, %o0, %n) : (!llvm.ptr, i64, i64) -> ()
    %m3 = llvm.mlir.addressof @m_o3 : !llvm.ptr
    func.call @report(%m3, %o3, %n) : (!llvm.ptr, i64, i64) -> ()
    %pages = arith.muli %rounds, %c32 : i64
    %mb = llvm.mlir.addressof @m_batch : !llvm.ptr
    func.call @report(%mb, %b#0, %pages) : (!llvm.ptr, i64, i64) -> ()
    %r1 = llvm.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    %r2 = llvm.call @t_expect(%r1, %ok3, %c2) : (i64, i1, i64) -> i64
    %r3 = llvm.call @t_expect(%r2, %b#1, %c4) : (i64, i1, i64) -> i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %r4 = llvm.call @t_expect(%r3, %lk#1, %c8) : (i64, i1, i64) -> i64
    %r5 = llvm.call @t_expect(%r4, %ok9, %c16) : (i64, i1, i64) -> i64
    return %r5 : i64
  }

  // n alloc(64) into objs, then n frees, `rounds` times; cycles of the
  // best round, 0 when an allocation failed.
  func.func private @slab_rounds(%objs: !llvm.ptr, %n: i64, %rounds: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %max = arith.constant -1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %r:2 = scf.for %k = %c0 to %rounds step %c1 iter_args(%best = %max, %ok = %true) -> (i64, i1) : i64 {
      %t0 = native.rdtsc
      %good = scf.for %i = %c0 to %n step %c1 iter_args(%g = %ok) -> (i1) : i64 {
        %p = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %sp : !llvm.ptr, !llvm.ptr
        %got = llvm.icmp "ne" %p, %z : !llvm.ptr
        %g1 = arith.andi %g, %got : i1
        scf.yield %g1 : i1
      }
      scf.for %i = %c0 to %n step %c1 : i64 {
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%p) : (!llvm.ptr) -> ()
      }
      %t1 = native.rdtsc
      %d = arith.subi %t1, %t0 : i64
      %b = arith.minui %best, %d : i64
      scf.yield %b, %good : i64, i1
    }
    %v = arith.select %r#1, %r#0, %c0 : i64
    return %v : i64
  }

  // Every-CPU worker: waits for the start, runs its rounds, returns 1 when
  // every allocation succeeded.
  func.func private @slab_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 4096 : i64
    %objb = arith.constant 32768 : i64
    %ob = llvm.call @alloc(%objb) : (i64) -> !llvm.ptr
    %rg = llvm.mlir.addressof @ready : !llvm.ptr
    %o = llvm.atomicrmw add %rg, %c1 acq_rel : !llvm.ptr, i64
    %gg = llvm.mlir.addressof @go : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %wait = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%wait)
    } do {
      native.pause
      scf.yield
    }
    %cy = func.call @slab_rounds(%ob, %n, %c3) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    %ok = arith.cmpi ne, %cy, %c0 : i64
    %r = arith.extui %ok : i1 to i64
    return %r : i64
  }

  func.func @test_slab_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %n = arith.constant 4096 : i64
    %objb = arith.constant 32768 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %objs = llvm.call @alloc(%objb) : (i64) -> !llvm.ptr
    %one = func.call @slab_rounds(%objs, %n, %c7) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @free(%objs) : (!llvm.ptr) -> ()
    %m1 = llvm.mlir.addressof @m_slab1 : !llvm.ptr
    func.call @report(%m1, %one, %n) : (!llvm.ptr, i64, i64) -> ()
    %ok1 = arith.cmpi ne, %one, %c0 : i64
    %r1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Every CPU at once: workers pinned one per CPU, released together.
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %gg = llvm.mlir.addressof @go : !llvm.ptr
    %rg = llvm.mlir.addressof @ready : !llvm.ptr
    llvm.store %c0, %gg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %rg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %tasks = llvm.alloca %ncpu x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
      %t = work.spawn @slab_worker(%z) batch on %cpu
      %tp = llvm.getelementptr %tasks[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.while : () -> () {
      %v = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %short = arith.cmpi ult, %v, %ncpu : i64
      scf.if %short {
        work.yield
      }
      scf.condition(%short)
    } do {
      scf.yield
    }
    %t0 = native.rdtsc
    llvm.store %c1, %gg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %good = scf.for %cpu = %c0 to %ncpu step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %v = work.join %t
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    %t1 = native.rdtsc
    %wall = arith.subi %t1, %t0 : i64
    %pairs = arith.muli %n, %c3 : i64
    %mn = llvm.mlir.addressof @m_slabn : !llvm.ptr
    func.call @report(%mn, %wall, %pairs) : (!llvm.ptr, i64, i64) -> ()
    %all = arith.cmpi eq, %good, %ncpu : i64
    %r2 = llvm.call @t_expect(%r1, %all, %c2) : (i64, i1, i64) -> i64
    return %r2 : i64
  }
}
