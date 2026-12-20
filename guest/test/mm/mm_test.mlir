// Memory management tests.
//
// test_mm_buddy: a block of every order up to 10 is non-null, naturally
// aligned and an allocated head of its order (LARGE|order), and the free
// lists pass the allocator's audit (phys_check: every listed block a free
// head of its list's order with no free buddy left unmerged, each node's
// listed pages equal to its free count) before, after the allocations and
// after the frees.  The audit takes each node's lock, so it holds whatever
// the other CPUs allocate meanwhile; the whole system's free count, which
// this test compared before and after, moves with every allocation
// anywhere (network buffers, the balloon's free page reporting, a
// previous test's tasks retiring) and failed it in a fraction of the
// cases with devices.  Codes: 1 a block null, misaligned or not an
// allocated head of its order; 8, 4, 2 the audit failed before, after
// the allocations, after the frees.
// test_mm_stress: after a warm-up round of 8192 iterations per worker (it
// creates the workload's one-time structures: size-class caches and
// magazines, per-CPU stack and free caches), one worker per CPU performs
// 125000 random alloc/free of
// 8 B to 64 KiB (log-uniform), tagging every block and verifying the tag
// before freeing; afterwards every CPU returns its caches and the free page
// count must return to the baseline.  Every count follows heap_drain_all,
// which also returns retired tasks and cached stacks, so no count includes
// memory that is only waiting to be reclaimed.  The baseline is taken only
// once the system has quiesced: three drain-measure rounds 20 ms apart in a
// row give the same count (boot-time work such as RCU callbacks, retired
// tasks and network set-up still frees and allocates pages right after the
// runner starts, so the test does not depend on running late); the final
// count must settle back to it the same way.  Codes: 1 a corrupted block,
// 2 a leak (the count settled elsewhere, or never settled within 5 s),
// 4 the baseline never settled within 5 s, 8 the workers stopped making
// progress.  Progress, not wall time, decides a stall: the workers publish
// their iteration counts and the test fails only when none advanced for
// 15 s (it prints the counts and every CPU's KVM steal time); slow progress
// on an overcommitted host (steal) is waited out up to the 300 s watchdog.
// Workers are batch tasks; idle CPUs steal them.
// The count is the whole system's, so nothing else may allocate or free
// while the test runs: it runs in the cases without a network device
// (base, smt, numa; test.cases).  In a case with one the network stack
// does, driven by the host: in the http case a page census around the
// test, with every allocated page and slab object attributed by stack
// walk, found the ICMP and ARP per-CPU counter blocks created on first
// use by the port-unreachable replies to the host's UDP prober (-2
// pages), an IPv6 SLAAC address added by the ND task (net_addr_add) and
// slab objects of the 48 .. 2048-byte classes held at the end and not at
// the start, moving the count by -5 .. +1 pages; a full run failed it
// once by +537 in one of the http and net-rss boots.  The same census in
// base found one allocation: a
// CPU's first scheduler deque array, allocated by a timer wake-up during
// the run, now reserved at CPU bring-up (sched/idle.mlir sched_idle).
// test_mm_remote_node (numa): with this CPU's node drained through
// phys_alloc (largest orders first), a 4 KiB alloc comes from another node.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @mm_prog(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @mm_done(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @mm_iters(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_leak("mm_stress: free pages before \00")
  llvm.mlir.global internal constant @m_after(" after \00")
  llvm.mlir.global internal constant @m_stall("mm_stress: no progress for 15 s; iterations\00")
  llvm.mlir.global internal constant @m_steal(" steal ns\00")
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @phys_check(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @phys_desc_get(i64) -> i64
  llvm.func @phys_block_of(i64) -> i64
  llvm.func @phys_free_pages() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @slab_alloc(i64) -> !llvm.ptr
  llvm.func @slab_reclaim()
  llvm.func @page_cache_drain()
  llvm.func @heap_drain_all()
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.mlir.global external @acpi_numa_nodes() : i64
  llvm.func @phys_node_of(i64) -> i64
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()

  // The free-list audit: `code` when it found an inconsistency, else 0.
  func.func private @audit(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bad = llvm.call @phys_check(%bp, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %bad, %c0 : i64
    %r = arith.select %ok, %c0, %code : i64
    return %r : i64
  }

  func.func @test_mm_buddy() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %large = arith.constant 64 : i64
    // Order, FREE, LARGE and SLAB descriptor bits.
    %headmask = arith.constant 255 : i64
    %a0 = func.call @audit(%c8) : (i64) -> i64
    %blocks = llvm.alloca %c11 x !llvm.ptr : (i64) -> !llvm.ptr
    %bad = scf.for %o = %c0 to %c11 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %p = llvm.call @phys_alloc(%o, %c0) : (i64, i64) -> !llvm.ptr
      %slot = llvm.getelementptr %blocks[%o] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
      %pi = llvm.ptrtoint %p : !llvm.ptr to i64
      // Non-null, naturally aligned to its size and (the block is this
      // test's) recorded as an allocated head of its order.
      %sz0 = arith.shli %c1, %o : i64
      %sz = arith.shli %sz0, %c12 : i64
      %m = arith.subi %sz, %c1 : i64
      %mis = arith.andi %pi, %m : i64
      %null = arith.cmpi eq, %pi, %c0 : i64
      %unal = arith.cmpi ne, %mis, %c0 : i64
      %b0 = arith.ori %null, %unal : i1
      %b = scf.if %null -> (i1) {
        scf.yield %b0 : i1
      } else {
        %pfn = arith.shrui %pi, %c12 : i64
        %d = llvm.call @phys_desc_get(%pfn) : (i64) -> i64
        %dh = arith.andi %d, %headmask : i64
        %want = arith.ori %o, %large : i64
        %nothead = arith.cmpi ne, %dh, %want : i64
        %b1 = arith.ori %b0, %nothead : i1
        %c5 = arith.constant 5 : i64
        %head = arith.shli %pfn, %c5 : i64
        %expected = arith.ori %head, %o : i64
        %wrong = scf.for %j = %c0 to %sz0 step %c1 iter_args(%badpage = %b1) -> (i1) : i64 {
          %off = arith.shli %j, %c12 : i64
          %addr = arith.addi %pi, %off : i64
          %block = llvm.call @phys_block_of(%addr) : (i64) -> i64
          %miss = arith.cmpi ne, %block, %expected : i64
          %failed = arith.ori %badpage, %miss : i1
          scf.yield %failed : i1
        }
        scf.yield %wrong : i1
      }
      %e = arith.select %b, %c1, %err : i64
      scf.yield %e : i64
    }
    %a1 = func.call @audit(%c4) : (i64) -> i64
    scf.for %o = %c0 to %c11 step %c1 : i64 {
      %slot = llvm.getelementptr %blocks[%o] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %p, %z : !llvm.ptr
      scf.if %has {
        llvm.call @phys_free(%p) : (!llvm.ptr) -> ()
      }
    }
    %a2 = func.call @audit(%c2) : (i64) -> i64
    %r0 = arith.ori %bad, %a0 : i64
    %r1 = arith.ori %r0, %a1 : i64
    %r = arith.ori %r1, %a2 : i64
    return %r : i64
  }

  // xorshift64 step.
  func.func private @rnd(%x: i64) -> i64 {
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

  // Fills (check = false) or verifies (check = true) the tag at every
  // 8-byte word whose offset is a multiple of 512, plus the last word unless
  // it partially overlaps one of those (the overlap would mix two copies).
  func.func private @tag_block(%p: !llvm.ptr, %size: i64, %tag: i64, %check: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c512 = arith.constant 512 : i64
    %t = arith.constant true
    %last = arith.subi %size, %c8 : i64
    %c7 = arith.constant 7 : i64
    %lim = arith.subi %size, %c7 : i64
    %ok = scf.for %off = %c0 to %lim step %c512 iter_args(%acc = %t) -> (i1) : i64 {
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = scf.if %check -> (i1) {
        %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %v, %tag : i64
        scf.yield %eq : i1
      } else {
        llvm.store %tag, %q {alignment = 1 : i64} : i64, !llvm.ptr
        scf.yield %t : i1
      }
      %a = arith.andi %acc, %r : i1
      scf.yield %a : i1
    }
    %q = llvm.getelementptr %p[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rem = arith.remui %last, %c512 : i64
    %aligned = arith.cmpi eq, %rem, %c0 : i64
    %clear = arith.cmpi uge, %rem, %c8 : i64
    %separate = arith.ori %aligned, %clear : i1
    %r2 = scf.if %separate -> (i1) {
      %r3 = scf.if %check -> (i1) {
        %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %v, %tag : i64
        scf.yield %eq : i1
      } else {
        llvm.store %tag, %q {alignment = 1 : i64} : i64, !llvm.ptr
        scf.yield %t : i1
      }
      scf.yield %r3 : i1
    } else {
      scf.yield %t : i1
    }
    %all = arith.andi %ok, %r2 : i1
    return %all : i1
  }

  // One stress worker; `arg` is its index w (seed (w + 1) * golden); it
  // publishes its iteration count in @mm_prog[w] every 1024 iterations and
  // sets @mm_done[w] at the end.  Slots: {ptr, size, tag} x 256.  Returns
  // the number of corrupted blocks seen.
  func.func private @mm_worker(%arg: !llvm.ptr) -> i64 {
    %w = llvm.ptrtoint %arg : !llvm.ptr to i64
    %golden = arith.constant -7046029254386353131 : i64
    %c1w = arith.constant 1 : i64
    %w1 = arith.addi %w, %c1w : i64
    %seed0 = arith.muli %w1, %golden : i64
    %progp0 = llvm.mlir.addressof @mm_prog : !llvm.ptr
    %progp = llvm.getelementptr %progp0[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %c1023 = arith.constant 1023 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c768 = arith.constant 768 : i64
    %slots = llvm.alloca %c768 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c768 step %c1 : i64 {
      %s = llvm.getelementptr %slots[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %s : i64, !llvm.ptr
    }
    %itg = llvm.mlir.addressof @mm_iters : !llvm.ptr
    %iters = llvm.load %itg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %t = arith.constant true
    %f = arith.constant false
    %res:2 = scf.for %it = %c0 to %iters step %c1 iter_args(%x = %seed0, %errs = %c0) -> (i64, i64) : i64 {
      %lowbits = arith.andi %it, %c1023 : i64
      %mark = arith.cmpi eq, %lowbits, %c0 : i64
      scf.if %mark {
        llvm.store %it, %progp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %x1 = func.call @rnd(%x) : (i64) -> i64
      %k = arith.andi %x1, %c255 : i64
      %b = arith.muli %k, %c3 : i64
      %pp = llvm.getelementptr %slots[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %b1 = arith.addi %b, %c1 : i64
      %sp = llvm.getelementptr %slots[%b1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %c2 = arith.constant 2 : i64
      %b2 = arith.addi %b, %c2 : i64
      %tp = llvm.getelementptr %slots[%b2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pv = llvm.load %pp : !llvm.ptr -> i64
      %live = arith.cmpi ne, %pv, %c0 : i64
      %e = scf.if %live -> (i64) {
        %p = llvm.inttoptr %pv : i64 to !llvm.ptr
        %size = llvm.load %sp : !llvm.ptr -> i64
        %tag = llvm.load %tp : !llvm.ptr -> i64
        %ok = func.call @tag_block(%p, %size, %tag, %t) : (!llvm.ptr, i64, i64, i1) -> i1
        llvm.call @free(%p) : (!llvm.ptr) -> ()
        llvm.store %c0, %pp : i64, !llvm.ptr
        %bad = arith.select %ok, %c0, %c1 : i64
        scf.yield %bad : i64
      } else {
        // Size 8 B .. 64 KiB, log-uniform: 2^(3 + r % 14) + r' % that.
        %c14 = arith.constant 14 : i64
        %c20 = arith.constant 20 : i64
        %sh0 = arith.shrui %x1, %c8 : i64
        %e0 = arith.remui %sh0, %c14 : i64
        %ex = arith.addi %e0, %c3 : i64
        %base = arith.shli %c1, %ex : i64
        %sh1 = arith.shrui %x1, %c20 : i64
        %extra = arith.remui %sh1, %base : i64
        %sz0 = arith.addi %base, %extra : i64
        %max = arith.constant 65536 : i64
        %size = arith.minui %sz0, %max : i64
        %p = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        %pi = llvm.ptrtoint %p : !llvm.ptr to i64
        %null = arith.cmpi eq, %pi, %c0 : i64
        %bad = scf.if %null -> (i64) {
          scf.yield %c1 : i64
        } else {
          %tag = arith.xori %x1, %pi : i64
          %ok = func.call @tag_block(%p, %size, %tag, %f) : (!llvm.ptr, i64, i64, i1) -> i1
          llvm.store %pi, %pp : i64, !llvm.ptr
          llvm.store %size, %sp : i64, !llvm.ptr
          llvm.store %tag, %tp : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %bad : i64
      }
      %errs1 = arith.addi %errs, %e : i64
      scf.yield %x1, %errs1 : i64, i64
    }
    // Release survivors (verifying them) and this CPU's caches.
    %c256 = arith.constant 256 : i64
    %errs2 = scf.for %k = %c0 to %c256 step %c1 iter_args(%acc = %res#1) -> (i64) : i64 {
      %b = arith.muli %k, %c3 : i64
      %pp = llvm.getelementptr %slots[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pv = llvm.load %pp : !llvm.ptr -> i64
      %live = arith.cmpi ne, %pv, %c0 : i64
      %e = scf.if %live -> (i64) {
        %b1 = arith.addi %b, %c1 : i64
        %sp = llvm.getelementptr %slots[%b1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %c2 = arith.constant 2 : i64
        %b2 = arith.addi %b, %c2 : i64
        %tp = llvm.getelementptr %slots[%b2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %size = llvm.load %sp : !llvm.ptr -> i64
        %tag = llvm.load %tp : !llvm.ptr -> i64
        %p = llvm.inttoptr %pv : i64 to !llvm.ptr
        %ok = func.call @tag_block(%p, %size, %tag, %t) : (!llvm.ptr, i64, i64, i1) -> i1
        llvm.call @free(%p) : (!llvm.ptr) -> ()
        %bad = arith.select %ok, %c0, %c1 : i64
        scf.yield %bad : i64
      } else {
        scf.yield %c0 : i64
      }
      %s = arith.addi %acc, %e : i64
      scf.yield %s : i64
    }
    llvm.store %iters, %progp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    %donep0 = llvm.mlir.addressof @mm_done : !llvm.ptr
    %donep = llvm.getelementptr %donep0[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %c1, %donep atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %errs2 : i64
  }

  // The free page count once it is stable: drain, count, 20 ms later
  // drain and count again, until three rounds in a row agree or 5 s pass.
  // (count, settled)
  func.func private @settled_free() -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ms20 = arith.constant 20000000 : i64
    %sec5 = arith.constant 5000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %sec5 : i64
    llvm.call @heap_drain_all() : () -> ()
    %first = llvm.call @phys_free_pages() : () -> i64
    // (last count, rounds in a row that agreed)
    %r:2 = scf.while (%last = %first, %agree = %c0) : (i64, i64) -> (i64, i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %short = arith.cmpi ult, %agree, %c3 : i64
      %go = arith.andi %early, %short : i1
      scf.condition(%go) %last, %agree : i64, i64
    } do {
    ^bb0(%last: i64, %agree: i64):
      %s = llvm.call @sleep_ns(%ms20) : (i64) -> i1
      llvm.call @heap_drain_all() : () -> ()
      %n = llvm.call @phys_free_pages() : () -> i64
      %same = arith.cmpi eq, %n, %last : i64
      %a1 = arith.addi %agree, %c1 : i64
      %a = arith.select %same, %a1, %c0 : i64
      scf.yield %n, %a : i64, i64
    }
    %ok = arith.cmpi uge, %r#1, %c3 : i64
    return %r#0, %ok : i64, i1
  }

  // Waits until every worker of n is done; false when no worker's
  // iteration count advanced for 15 s (then the counts and every CPU's
  // steal time are printed).  Polls every 100 ms.
  func.func private @await_progress(%n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms100 = arith.constant 100000000 : i64
    %sec15 = arith.constant 15000000000 : i64
    %t = arith.constant true
    %prog = llvm.mlir.addressof @mm_prog : !llvm.ptr
    %done = llvm.mlir.addressof @mm_done : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    // (sum of iterations last seen, time it last changed, all done, stalled)
    %r:4 = scf.while (%seen = %c0, %at = %t0, %all = %t, %st = %t) : (i64, i64, i1, i1) -> (i64, i64, i1, i1) {
      %sum = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %prog[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %a1 = arith.addi %a, %v : i64
        scf.yield %a1 : i64
      }
      %fin = scf.for %i = %c0 to %n step %c1 iter_args(%a = %t) -> (i1) : i64 {
        %p = llvm.getelementptr %done[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %d = arith.cmpi ne, %v, %c0 : i64
        %a1 = arith.andi %a, %d : i1
        scf.yield %a1 : i1
      }
      %now = llvm.call @monotonic_ns() : () -> i64
      %moved = arith.cmpi ne, %sum, %seen : i64
      %at1 = arith.select %moved, %now, %at : i64
      %idle = arith.subi %now, %at1 : i64
      %stalled = arith.cmpi sgt, %idle, %sec15 : i64
      %stop = arith.ori %fin, %stalled : i1
      %go = arith.xori %stop, %t : i1
      scf.condition(%go) %sum, %at1, %fin, %stalled : i64, i64, i1, i1
    } do {
    ^bb0(%seen: i64, %at: i64, %all: i1, %st: i1):
      %s = llvm.call @sleep_ns(%ms100) : (i64) -> i1
      scf.yield %seen, %at, %all, %st : i64, i64, i1, i1
    }
    scf.if %r#3 {
      %sp = arith.constant 32 : i8
      %nl = arith.constant 10 : i8
      %m = llvm.mlir.addressof @m_stall : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %prog[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        llvm.call @putc(%sp) : (i8) -> ()
        llvm.call @putu64(%v) : (i64) -> ()
      }
      %ms = llvm.mlir.addressof @m_steal : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      scf.for %i = %c0 to %n step %c1 : i64 {
        %v = llvm.call @kvm_steal_ns(%i) : (i64) -> i64
        llvm.call @putc(%sp) : (i8) -> ()
        llvm.call @putu64(%v) : (i64) -> ()
      }
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r#2 : i1
  }

  // One round of n workers of `iters` iterations each: (corrupted blocks,
  // finished).  Not finished: no progress for 15 s (await_progress); the
  // workers are left running.
  func.func private @mm_round(%n: i64, %iters: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %itg = llvm.mlir.addressof @mm_iters : !llvm.ptr
    llvm.store %iters, %itg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %prog = llvm.mlir.addressof @mm_prog : !llvm.ptr
    %done = llvm.mlir.addressof @mm_done : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %prog[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      %d = llvm.getelementptr %done[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %d atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %tasks = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %wp = llvm.inttoptr %i : i64 to !llvm.ptr
      %t = work.spawn @mm_worker(%wp) batch
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
    }
    %fin = func.call @await_progress(%n) : (i64) -> i1
    %errs = scf.if %fin -> (i64) {
      %e = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %x = work.join %t
        %a = arith.addi %acc, %x : i64
        scf.yield %a : i64
      }
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    return %errs, %fin : i64, i1
  }

  func.func @test_mm_stress() -> i64 attributes {test.cases = "base,smt,numa", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    // Warm-up round: the workload's one-time structures (slab caches and
    // magazines of every size class, per-CPU stack and IOVA-free caches,
    // task records) exist before the baseline, so the measured round
    // returns to it exactly.
    %warm = arith.constant 8192 : i64
    %w:2 = func.call @mm_round(%n, %warm) : (i64, i64) -> (i64, i1)
    %r = scf.if %w#1 -> (i64) {
      %base:2 = func.call @settled_free() : () -> (i64, i1)
      %iters = arith.constant 125000 : i64
      %m:2 = func.call @mm_round(%n, %iters) : (i64, i64) -> (i64, i1)
      %x = scf.if %m#1 -> (i64) {
        %after:2 = func.call @settled_free() : () -> (i64, i1)
        %same = arith.cmpi eq, %after#0, %base#0 : i64
        %kept = arith.andi %same, %after#1 : i1
        %leak = arith.select %kept, %c0, %c2 : i64
        scf.if %kept {
        } else {
          %ml = llvm.mlir.addressof @m_leak : !llvm.ptr
          llvm.call @puts(%ml) : (!llvm.ptr) -> ()
          llvm.call @putu64(%base#0) : (i64) -> ()
          %ma = llvm.mlir.addressof @m_after : !llvm.ptr
          llvm.call @puts(%ma) : (!llvm.ptr) -> ()
          llvm.call @putu64(%after#0) : (i64) -> ()
          %nl = arith.constant 10 : i8
          llvm.call @putc(%nl) : (i8) -> ()
        }
        %errs = arith.addi %w#0, %m#0 : i64
        %e0 = arith.cmpi ne, %errs, %c0 : i64
        %ebit = arith.select %e0, %c1, %c0 : i64
        %unsettled = arith.select %base#1, %c0, %c4 : i64
        %r0 = arith.ori %leak, %ebit : i64
        %r1 = arith.ori %r0, %unsettled : i64
        scf.yield %r1 : i64
      } else {
        scf.yield %c8 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c8 : i64
    }
    return %r : i64
  }



  // Takes every free block of `node` through phys_alloc, largest orders
  // first.  phys_alloc tries `node` before the others, so a block from
  // another node (or none) means `node` has no free block of that order or
  // larger: it goes back and the order drops.  Returns the blocks chained
  // through their first word.
  func.func private @drain_node(%node: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %top = arith.constant 18 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r:2 = scf.while (%o = %top, %ch = %z) : (i64, !llvm.ptr) -> (i64, !llvm.ptr) {
      %more = arith.cmpi sge, %o, %c0 : i64
      scf.condition(%more) %o, %ch : i64, !llvm.ptr
    } do {
    ^bb0(%o: i64, %ch: !llvm.ptr):
      %p = llvm.call @phys_alloc(%o, %node) : (i64, i64) -> !llvm.ptr
      %pi = llvm.ptrtoint %p : !llvm.ptr to i64
      %got = arith.cmpi ne, %pi, %c0 : i64
      %mine = scf.if %got -> (i1) {
        %n = llvm.call @phys_node_of(%pi) : (i64) -> i64
        %same = arith.cmpi eq, %n, %node : i64
        scf.if %same {
          llvm.store %ch, %p : !llvm.ptr, !llvm.ptr
        } else {
          llvm.call @phys_free(%p) : (!llvm.ptr) -> ()
        }
        scf.yield %same : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %o1 = arith.subi %o, %c1 : i64
      %no = arith.select %mine, %o, %o1 : i64
      %nch = arith.select %mine, %p, %ch : !llvm.ptr
      scf.yield %no, %nch : i64, !llvm.ptr
    }
    return %r#1 : !llvm.ptr
  }

  // Frees every block of a drain_node chain.
  func.func private @release_chain(%chain: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %end = scf.while (%blk = %chain) : (!llvm.ptr) -> !llvm.ptr {
      %bi = llvm.ptrtoint %blk : !llvm.ptr to i64
      %more = arith.cmpi ne, %bi, %c0 : i64
      scf.condition(%more) %blk : !llvm.ptr
    } do {
    ^bb0(%blk: !llvm.ptr):
      %next = llvm.load %blk : !llvm.ptr -> !llvm.ptr
      llvm.call @phys_free(%blk) : (!llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  func.func private @slab_fallback(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %tcp = layout.constant @SLAB_TCP_CONN
    %hsh = layout.constant @DESC_SLAB_HOME_SHIFT
    %csh = layout.constant @DESC_CLASS_SHIFT
    %slab = arith.constant 128 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fl = native.irq_save
    %np = work.percpu_ref @percpu::@node
    %node = llvm.load %np : !llvm.ptr -> i64
    %chain = func.call @drain_node(%node) : (i64) -> !llvm.ptr
    %p = llvm.call @slab_alloc(%tcp) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %p, %z : !llvm.ptr
    %err = scf.if %got -> (i64) {
      %a = llvm.ptrtoint %p : !llvm.ptr to i64
      %pn = llvm.call @phys_node_of(%a) : (i64) -> i64
      %remote = arith.cmpi ne, %pn, %node : i64
      %e = arith.select %remote, %c0, %c2 : i64
      %pfn = arith.shrui %a, %c12 : i64
      %d = llvm.call @phys_desc_get(%pfn) : (i64) -> i64
      %omask = arith.constant 31 : i64
      %order = arith.andi %d, %omask : i64
      %pages = arith.shli %c1, %order : i64
      %mask = arith.subi %c0, %pages : i64
      %first = arith.andi %pfn, %mask : i64
      %end = arith.addi %first, %pages : i64
      %home = arith.shli %node, %hsh : i64
      %class = arith.shli %tcp, %csh : i64
      %who = arith.ori %home, %class : i64
      %kind = arith.ori %slab, %order : i64
      %expect = arith.ori %who, %kind : i64
      %before = scf.for %i = %first to %end step %c1 iter_args(%acc = %e) -> (i64) : i64 {
        %desc = llvm.call @phys_desc_get(%i) : (i64) -> i64
        %match = arith.cmpi eq, %desc, %expect : i64
        %v = arith.select %match, %acc, %c4 : i64
        scf.yield %v : i64
      }
      llvm.call @free(%p) : (!llvm.ptr) -> ()
      llvm.call @slab_reclaim() : () -> ()
      %after = scf.for %i = %first to %end step %c1 iter_args(%acc = %before) -> (i64) : i64 {
        %desc = llvm.call @phys_desc_get(%i) : (i64) -> i64
        %stale = arith.cmpi eq, %desc, %d : i64
        %v = arith.select %stale, %c8, %acc : i64
        scf.yield %v : i64
      }
      scf.yield %after : i64
    } else {
      scf.yield %c1 : i64
    }
    func.call @release_chain(%chain) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return %err : i64
  }

  func.func @test_slab_fallback() -> i64 attributes {test.cases = "numa"} {
    %one = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.call @heap_drain_all() : () -> ()
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %last = arith.subi %ncpu, %one : i64
    %job = work.spawn @slab_fallback(%z) io on %last
    %err = work.join %job
    return %err : i64
  }

  // With every free block of this CPU's node taken and its page cache
  // drained, a 4 KiB alloc still succeeds, from another node.  Preemption
  // and interrupts stay off so the task keeps its CPU and nothing refills
  // the cache meanwhile.  Needs two nodes (numa case).
  func.func @test_mm_remote_node() -> i64 attributes {test.cases = "numa"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nodes = llvm.load %ng : !llvm.ptr -> i64
    %multi = arith.cmpi uge, %nodes, %c2 : i64
    %r = scf.if %multi -> (i64) {
      llvm.call @preempt_disable() : () -> ()
      %fl = native.irq_save
      llvm.call @page_cache_drain() : () -> ()
      %np = work.percpu_ref @percpu::@node
      %node = llvm.load %np : !llvm.ptr -> i64
      %chain = func.call @drain_node(%node) : (i64) -> !llvm.ptr
      %c4096 = arith.constant 4096 : i64
      %p = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %pi = llvm.ptrtoint %p : !llvm.ptr to i64
      %got = arith.cmpi ne, %pi, %c0 : i64
      %pn = scf.if %got -> (i64) {
        %n = llvm.call @phys_node_of(%pi) : (i64) -> i64
        scf.yield %n : i64
      } else {
        scf.yield %node : i64
      }
      %remote = arith.cmpi ne, %pn, %node : i64
      llvm.call @free(%p) : (!llvm.ptr) -> ()
      func.call @release_chain(%chain) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      llvm.call @preempt_enable() : () -> ()
      %e = arith.select %remote, %c0, %c2 : i64
      %v = arith.select %got, %e, %c1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
