// Pool-local era reclamation (sync/crystal.mlir) and the SCOT hash set
// built on it (lib/container/lfhash.mlir).
//
// test_cr_pools: two domains A and B.  A reader in A protects object X and
// stalls; X is unlinked and retired on A together with 300 objects born
// after it, and 300 objects are retired on B.  B frees all 300 (A's reader
// is no concern of B's), A frees every object born after the reader's era
// (all but at most the CR_ERA_FREQ born in its era) and keeps X; once the
// reader releases its record, X and the rest go too.  The retirements are
// `sync.retire` ops: the loop's go to each domain through ring0-lower-sync's
// 16-entry buffers, batched cr_retire calls.
// test_lfh_concurrent: four tasks on different CPUs insert, remove and
// find random keys of 0..127 in one set (3000 operations each); a found
// node always carries the key searched for (released nodes are poisoned
// before free), and after the tasks removed every key and each CPU
// flushed its batch, every inserted node has been released exactly once.
// test_cr_bench: cycles per node of a hand-over-hand traversal of a
// 256-node list protected by hazard pointers (sync/hazard.mlir), by era
// reservations and unprotected, best of 5 rounds of 50 traversals,
// printed as "bench: protect hp H era E plain P cycles/node"; the era
// reservation must be cheaper than the hazard pointer.  Then the cost of
// retiring 256 nodes one cr_retire call each (what a lone sync.retire
// lowers to) and through sync.retire in a loop (ring0-lower-sync's
// 16-entry buffer, one call per 16 nodes), best of 5 rounds, printed as
// "bench: retire single S batched B cycles/node"; once every CPU sent its
// batch, every node is freed, and the batched retirement is the cheaper.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @src(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @freed_a(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @freed_b(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @freed_x(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @released(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @inserted(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @bad(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @the_set(0 : i64) {alignment = 8 : i64} : i64
  // Wait objects: 0 protected, 1 release.
  llvm.mlir.global internal @objs(dense<0> : tensor<8xi64>) {alignment = 16 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @m_bench("bench: protect hp \00")
  llvm.mlir.global internal constant @m_era(" era \00")
  llvm.mlir.global internal constant @m_plain(" plain \00")
  llvm.mlir.global internal constant @m_unit(" cycles/node\0A\00")
  llvm.mlir.global internal constant @m_retire("bench: retire single \00")
  llvm.mlir.global internal constant @m_batched(" batched \00")
  llvm.mlir.global internal @bench_freed(0 : i64) {alignment = 8 : i64} : i64
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @cr_new() -> !llvm.ptr
  llvm.func @cr_acquire(!llvm.ptr) -> !llvm.ptr
  llvm.func @cr_protect(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @cr_release(!llvm.ptr, !llvm.ptr)
  llvm.func @cr_birth(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @cr_retire(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  llvm.func @cr_flush(!llvm.ptr) -> i64
  llvm.func @cr_stat(!llvm.ptr, i64) -> i64
  llvm.func @hp_acquire() -> !llvm.ptr
  llvm.func @hp_protect(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @hp_release(!llvm.ptr)
  llvm.func @lfh_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @lfh_dom(!llvm.ptr) -> !llvm.ptr
  llvm.func @lfh_insert(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @lfh_find(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @lfh_remove(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @lfh_count(!llvm.ptr) -> i64

  func.func private @obj(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @objs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Objects: a @cr_node, then a tag word (1: X; 2: domain B).
  func.func private @tag_of(%o: !llvm.ptr) -> !llvm.ptr {
    %p = llvm.getelementptr %o[7] : (!llvm.ptr) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @obj_free(%o: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %tp = func.call @tag_of(%o) : (!llvm.ptr) -> !llvm.ptr
    %tag = llvm.load %tp : !llvm.ptr -> i64
    %isx = arith.cmpi eq, %tag, %c1 : i64
    %isb = arith.cmpi eq, %tag, %c2 : i64
    %ga = llvm.mlir.addressof @freed_a : !llvm.ptr
    %gb = llvm.mlir.addressof @freed_b : !llvm.ptr
    %gx = llvm.mlir.addressof @freed_x : !llvm.ptr
    %w0 = llvm.select %isb, %gb, %ga : i1, !llvm.ptr
    %w = llvm.select %isx, %gx, %w0 : i1, !llvm.ptr
    %old = llvm.atomicrmw add %w, %c1 seq_cst : !llvm.ptr, i64
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return
  }

  func.func private @new_obj(%d: !llvm.ptr, %tag: i64) -> !llvm.ptr {
    %sz = arith.constant 64 : i64
    %o = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %tp = func.call @tag_of(%o) : (!llvm.ptr) -> !llvm.ptr
    llvm.store %tag, %tp : i64, !llvm.ptr
    llvm.call @cr_birth(%d, %o, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %o : !llvm.ptr
  }

  func.func private @reader(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rec = llvm.call @cr_acquire(%d) : (!llvm.ptr) -> !llvm.ptr
    %sg = llvm.mlir.addressof @src : !llvm.ptr
    %p = llvm.call @cr_protect(%d, %rec, %c0, %sg) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    work.wake %o0, %c0
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    %v = work.wait %o1
    // X is still intact here.
    %tp = func.call @tag_of(%p) : (!llvm.ptr) -> !llvm.ptr
    %tag = llvm.load %tp : !llvm.ptr -> i64
    llvm.call @cr_release(%d, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    return %tag : i64
  }

  func.func private @pools_driver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c300 = arith.constant 300 : i64
    %c301 = arith.constant 301 : i64
    %ga = llvm.mlir.addressof @freed_a : !llvm.ptr
    %gb = llvm.mlir.addressof @freed_b : !llvm.ptr
    %gx = llvm.mlir.addressof @freed_x : !llvm.ptr
    llvm.store %c0, %ga : i64, !llvm.ptr
    llvm.store %c0, %gb : i64, !llvm.ptr
    llvm.store %c0, %gx : i64, !llvm.ptr
    %da = llvm.call @cr_new() : () -> !llvm.ptr
    %db = llvm.call @cr_new() : () -> !llvm.ptr
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    llvm.call @wait_init(%o0) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%o1) : (!llvm.ptr) -> ()
    %x = func.call @new_obj(%da, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %sg = llvm.mlir.addressof @src : !llvm.ptr
    llvm.store %x, %sg atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %t = work.spawn @reader(%da) batch
    %w = work.wait %o0
    // Unlink and retire X, then 300 newer objects on A and 300 on B.
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.store %z, %sg atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @obj_free
    sync.retire crystal(%da) %x fn %fp
    scf.for %i = %c0 to %c300 step %c1 : i64 {
      %a = func.call @new_obj(%da, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      sync.retire crystal(%da) %a fn %fp
      %b = func.call @new_obj(%db, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      sync.retire crystal(%db) %b fn %fp
    }
    %fa0 = llvm.call @cr_flush(%da) : (!llvm.ptr) -> i64
    %fb0 = llvm.call @cr_flush(%db) : (!llvm.ptr) -> i64
    %fb = llvm.load %gb atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fa = llvm.load %ga atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fx = llvm.load %gx atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %allb = arith.cmpi eq, %fb, %c300 : i64
    %acc0 = func.call @t_expect(%c0, %allb, %c1) : (i64, i1, i64) -> i64
    %freq = layout.constant @CR_ERA_FREQ
    %lo = arith.subi %c300, %freq : i64
    %most = arith.cmpi sge, %fa, %lo : i64
    %acc1 = func.call @t_expect(%acc0, %most, %c2) : (i64, i1, i64) -> i64
    %kept = arith.cmpi eq, %fx, %c0 : i64
    %acc2 = func.call @t_expect(%acc1, %kept, %c3) : (i64, i1, i64) -> i64
    work.wake %o1, %c0
    %tag = work.join %t
    %intact = arith.cmpi eq, %tag, %c1 : i64
    %acc3 = func.call @t_expect(%acc2, %intact, %c4) : (i64, i1, i64) -> i64
    %fa1 = llvm.load %ga atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fx1 = llvm.load %gx atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fall = arith.addi %fa1, %fx1 : i64
    %gone = arith.cmpi eq, %fall, %c301 : i64
    %acc4 = func.call @t_expect(%acc3, %gone, %c5) : (i64, i1, i64) -> i64
    return %acc4 : i64
  }

  func.func @test_cr_pools() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @pools_driver(%z) interactive on %c0
    %r = work.join %t
    return %r : i64
  }

  //===-- the hash set ------------------------------------------------------===//

  // Members: an @lfh_node.
  func.func private @member_free(%o: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %poison = arith.constant -559038737 : i64
    layout.store %poison, %o, @lfh_node::@key : i64, !llvm.ptr
    %g = llvm.mlir.addressof @released : !llvm.ptr
    %old = llvm.atomicrmw add %g, %c1 seq_cst : !llvm.ptr, i64
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return
  }

  func.func private @set_worker(%sp: !llvm.ptr) -> i64 {
    %seed = llvm.ptrtoint %sp : !llvm.ptr to i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c127 = arith.constant 127 : i64
    %n = arith.constant 3000 : i64
    %sg = llvm.mlir.addressof @the_set : !llvm.ptr
    %s = llvm.load %sg : !llvm.ptr -> !llvm.ptr
    %d = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %rec = llvm.call @cr_acquire(%d) : (!llvm.ptr) -> !llvm.ptr
    %ig = llvm.mlir.addressof @inserted : !llvm.ptr
    %bg = llvm.mlir.addressof @bad : !llvm.ptr
    %nsz = layout.size @lfh_node
    %fin = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %a = arith.shli %x, %c7 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c9 : i64
      %x2 = arith.xori %x1, %b : i64
      %key = arith.andi %x2, %c127 : i64
      %op0 = arith.shrui %x2, %c7 : i64
      %op = arith.remui %op0, %c3 : i64
      %oi = arith.index_cast %op : i64 to index
      scf.index_switch %oi
      case 0 {
        %m = llvm.call @alloc_zeroed(%nsz) : (i64) -> !llvm.ptr
        layout.store %key, %m, @lfh_node::@key : i64, !llvm.ptr
        %r = llvm.call @lfh_insert(%s, %rec, %m, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %r, %c0 : i64
        scf.if %ok {
          %o = llvm.atomicrmw add %ig, %c1 seq_cst : !llvm.ptr, i64
        } else {
          llvm.call @free(%m) : (!llvm.ptr) -> ()
        }
        scf.yield
      }
      case 1 {
        %r = llvm.call @lfh_remove(%s, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield
      }
      default {
        %f = llvm.call @lfh_find(%s, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %z = llvm.mlir.zero : !llvm.ptr
        %has = llvm.icmp "ne" %f, %z : !llvm.ptr
        scf.if %has {
          %k = layout.load %f, @lfh_node::@key : !llvm.ptr -> i64
          %wrong = arith.cmpi ne, %k, %key : i64
          scf.if %wrong {
            %o = llvm.atomicrmw add %bg, %c1 seq_cst : !llvm.ptr, i64
          }
        }
        scf.yield
      }
      scf.yield %x2 : i64
    }
    llvm.call @cr_release(%d, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func private @flusher(%d: !llvm.ptr) -> i64 {
    %r = llvm.call @cr_flush(%d) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_lfh_concurrent() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c128 = arith.constant 128 : i64
    %ig = llvm.mlir.addressof @inserted : !llvm.ptr
    %rg = llvm.mlir.addressof @released : !llvm.ptr
    %bg = llvm.mlir.addressof @bad : !llvm.ptr
    llvm.store %c0, %ig : i64, !llvm.ptr
    llvm.store %c0, %rg : i64, !llvm.ptr
    llvm.store %c0, %bg : i64, !llvm.ptr
    %fp = work.fn_addr @member_free
    %s = llvm.call @lfh_new(%c6, %fp) : (i64, !llvm.ptr) -> !llvm.ptr
    %sg = llvm.mlir.addressof @the_set : !llvm.ptr
    llvm.store %s, %sg : !llvm.ptr, !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %ts = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %cpu = arith.remui %i, %ncpu : i64
      %seed0 = arith.constant 2463534242 : i64
      %seed = arith.addi %seed0, %i : i64
      %sp = llvm.inttoptr %seed : i64 to !llvm.ptr
      %t = work.spawn @set_worker(%sp) batch on %cpu
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    // Remove what is left, then send every CPU's batch.
    %d = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %rec = llvm.call @cr_acquire(%d) : (!llvm.ptr) -> !llvm.ptr
    scf.for %k = %c0 to %c128 step %c1 : i64 {
      %r = llvm.call @lfh_remove(%s, %rec, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    }
    llvm.call @cr_release(%d, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    %left = llvm.call @lfh_count(%s) : (!llvm.ptr) -> i64
    scf.for %i = %c0 to %ncpu step %c1 : i64 {
      %t = work.spawn @flusher(%d) interactive on %i
      %r = work.join %t
    }
    %ins = llvm.load %ig atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %rel = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %bad = llvm.load %bg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %k0 = arith.cmpi eq, %bad, %c0 : i64
    %a0 = func.call @t_expect(%c0, %k0, %c1) : (i64, i1, i64) -> i64
    %k1 = arith.cmpi eq, %left, %c0 : i64
    %a1 = func.call @t_expect(%a0, %k1, %c2) : (i64, i1, i64) -> i64
    %k2 = arith.cmpi eq, %rel, %ins : i64
    %k3 = arith.cmpi ugt, %ins, %c128 : i64
    %k23 = arith.andi %k2, %k3 : i1
    %a2 = func.call @t_expect(%a1, %k23, %c3) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  //===-- protection cost ---------------------------------------------------===//

  // A list of n nodes linked through word 0; returns the head link.
  func.func private @make_list(%n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %sz = arith.constant 64 : i64
    %head = llvm.call @alloc_zeroed(%c8) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %last = scf.for %i = %c0 to %n step %c1 iter_args(%l = %head) -> (!llvm.ptr) : i64 {
      %node = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      llvm.store %node, %l : !llvm.ptr, !llvm.ptr
      scf.yield %node : !llvm.ptr
    }
    return %head : !llvm.ptr
  }

  // kind 0: hazard pointers, 1: era reservations, 2: plain loads.  Best of
  // 5 rounds of 50 traversals, cycles x 100 per node.
  func.func private @walk_cost(%head: !llvm.ptr, %n: i64, %kind: i64, %d: !llvm.ptr, %crec: !llvm.ptr, %hrec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c50 = arith.constant 50 : i64
    %max = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %best = scf.for %r = %c0 to %c5 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %t0 = native.rdtsc
      scf.for %k = %c0 to %c50 step %c1 : i64 {
        %e:2 = scf.while (%l = %head, %slot = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
          %ki = arith.index_cast %kind : i64 to index
          %p = scf.index_switch %ki -> !llvm.ptr
          case 0 {
            %q = llvm.call @hp_protect(%hrec, %slot, %l) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
            scf.yield %q : !llvm.ptr
          }
          case 1 {
            %q = llvm.call @cr_protect(%d, %crec, %slot, %l) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
            scf.yield %q : !llvm.ptr
          }
          default {
            %q = llvm.load %l atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            scf.yield %q : !llvm.ptr
          }
          %more = llvm.icmp "ne" %p, %z : !llvm.ptr
          %ns = arith.xori %slot, %c1 : i64
          scf.condition(%more) %p, %ns : !llvm.ptr, i64
        } do {
        ^bb0(%p: !llvm.ptr, %ns: i64):
          scf.yield %p, %ns : !llvm.ptr, i64
        }
      }
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %b2 = arith.minui %b, %dt : i64
      scf.yield %b2 : i64
    }
    %hundred = arith.constant 100 : i64
    %steps = arith.muli %n, %c50 : i64
    %s = arith.muli %best, %hundred : i64
    %per = arith.divui %s, %steps : i64
    return %per : i64
  }

  func.func private @put_cents(%v: i64) {
    %c100 = arith.constant 100 : i64
    %c10 = arith.constant 10 : i64
    %w = arith.divui %v, %c100 : i64
    %f = arith.remui %v, %c100 : i64
    llvm.call @putu64(%w) : (i64) -> ()
    %buf = llvm.alloca %c10 x i8 : (i64) -> !llvm.ptr
    %dot = arith.constant 46 : i8
    %zc = arith.constant 48 : i64
    %nul = arith.constant 0 : i8
    llvm.store %dot, %buf : i8, !llvm.ptr
    %d1 = arith.divui %f, %c10 : i64
    %d2 = arith.remui %f, %c10 : i64
    %a1 = arith.addi %d1, %zc : i64
    %a2 = arith.addi %d2, %zc : i64
    %b1 = arith.trunci %a1 : i64 to i8
    %b2 = arith.trunci %a2 : i64 to i8
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %buf[3] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b1, %p1 : i8, !llvm.ptr
    llvm.store %b2, %p2 : i8, !llvm.ptr
    llvm.store %nul, %p3 : i8, !llvm.ptr
    llvm.call @puts(%buf) : (!llvm.ptr) -> ()
    return
  }

  func.func private @bench_free(%o: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @bench_freed : !llvm.ptr
    %old = llvm.atomicrmw add %g, %c1 seq_cst : !llvm.ptr, i64
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return
  }

  // Cycles x 100 per node of retiring n born nodes; best of 5 rounds.
  func.func private @retire_cost(%d: !llvm.ptr, %n: i64, %batched: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %sz = arith.constant 64 : i64
    %max = arith.constant -1 : i64
    %fp = work.fn_addr @bench_free
    %buf = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %best = scf.for %r = %c0 to %c5 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
        llvm.call @cr_birth(%d, %o, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %o, %p : !llvm.ptr, !llvm.ptr
      }
      %t0 = native.rdtsc
      scf.if %batched {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %o = llvm.load %p : !llvm.ptr -> !llvm.ptr
          sync.retire crystal(%d) %o fn %fp
        }
      } else {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.call @cr_retire(%d, %p, %c1, %fp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
        }
      }
      %t1 = native.rdtsc
      %f = llvm.call @cr_flush(%d) : (!llvm.ptr) -> i64
      %dt = arith.subi %t1, %t0 : i64
      %b2 = arith.minui %b, %dt : i64
      scf.yield %b2 : i64
    }
    %hundred = arith.constant 100 : i64
    %s = arith.muli %best, %hundred : i64
    %per = arith.divui %s, %n : i64
    return %per : i64
  }

  func.func @test_cr_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.constant 256 : i64
    %head = func.call @make_list(%n) : (i64) -> !llvm.ptr
    %d = llvm.call @cr_new() : () -> !llvm.ptr
    %crec = llvm.call @cr_acquire(%d) : (!llvm.ptr) -> !llvm.ptr
    %hrec = llvm.call @hp_acquire() : () -> !llvm.ptr
    %hp = func.call @walk_cost(%head, %n, %c0, %d, %crec, %hrec) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %era = func.call @walk_cost(%head, %n, %c1, %d, %crec, %hrec) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %plain = func.call @walk_cost(%head, %n, %c2, %d, %crec, %hrec) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @hp_release(%hrec) : (!llvm.ptr) -> ()
    llvm.call @cr_release(%d, %crec) : (!llvm.ptr, !llvm.ptr) -> ()
    %m0 = llvm.mlir.addressof @m_bench : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_era : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_plain : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    func.call @put_cents(%hp) : (i64) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    func.call @put_cents(%era) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    func.call @put_cents(%plain) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    // Free the list.
    %first = llvm.load %head : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %e = scf.while (%p = %first) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %p, %z : !llvm.ptr
      scf.condition(%more) %p : !llvm.ptr
    } do {
    ^bb0(%p: !llvm.ptr):
      %nx = llvm.load %p : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
      scf.yield %nx : !llvm.ptr
    }
    llvm.call @free(%head) : (!llvm.ptr) -> ()
    %cheaper = arith.cmpi ult, %era, %hp : i64
    %r = func.call @t_expect(%c0, %cheaper, %c1) : (i64, i1, i64) -> i64
    // Retirement: a fresh domain without readers, so every flush frees.
    %rd = llvm.call @cr_new() : () -> !llvm.ptr
    %fg = llvm.mlir.addressof @bench_freed : !llvm.ptr
    llvm.store %c0, %fg : i64, !llvm.ptr
    %false = arith.constant false
    %true = arith.constant true
    %single = func.call @retire_cost(%rd, %n, %false) : (!llvm.ptr, i64, i1) -> i64
    %batch = func.call @retire_cost(%rd, %n, %true) : (!llvm.ptr, i64, i1) -> i64
    %m4 = llvm.mlir.addressof @m_retire : !llvm.ptr
    %m5 = llvm.mlir.addressof @m_batched : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    func.call @put_cents(%single) : (i64) -> ()
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    func.call @put_cents(%batch) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    // The task may have moved between CPUs: send every CPU's batch.
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    scf.for %i = %c0 to %ncpu step %c1 : i64 {
      %t = work.spawn @flusher(%rd) interactive on %i
      %fr = work.join %t
    }
    %nfreed = llvm.load %fg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ten = arith.constant 10 : i64
    %all = arith.muli %n, %ten : i64
    %allfreed = arith.cmpi eq, %nfreed, %all : i64
    %r2 = func.call @t_expect(%r, %allfreed, %c2) : (i64, i1, i64) -> i64
    %fewer = arith.cmpi ult, %batch, %single : i64
    %c3 = arith.constant 3 : i64
    %r3 = func.call @t_expect(%r2, %fewer, %c3) : (i64, i1, i64) -> i64
    return %r3 : i64
  }
}
