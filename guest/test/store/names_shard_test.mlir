// Folder namespace sharded by directory (store/view.mlir, store/names.mlir)
// on the scratch disk "r0store" (case store), and the cross-shard rename
// part of the crash case (case store-crash, test_store_crash in
// recovery_test.mlir calls the stn_crash_* helpers).
//
// test_store_names_shard: T = min(max(CPUs, 2), 8) shards; T directories
//   made in the root land on shards 0..T-1 (the rotor).  One task per
//   directory (per CPU) links, looks up and unlinks names in its own
//   directory concurrently: every shard's commit sequence advances, each
//   entry sits in its directory's shard's name tree and in no other, each
//   directory lists exactly its task's survivors.  Then every task makes 4
//   subdirectories concurrently (mkdir: object on the rotor's shard, name
//   in the parent's; one transaction), links a name in each and finds
//   both: the subdirectories spread evenly, 4 per shard.  The whole
//   namespace (every directory's listing: count and a digest of (directory,
//   name, object)) is equal after a remount, whose preloaded mirrors answer
//   every lookup without a miss (store_stat 43), and after a simulated
//   power loss (every update had committed).
// test_store_names_xshard: directories "a" and "b" on different shards of
//   a 4-shard volume, N names in "a"; one task per CPU renames its own
//   names between them (two-phase commit) for 4 rounds while every task
//   also moves one shared name back and forth (0, -ENOENT or -EEXIST, never
//   anything else); each name is then in exactly one directory, its own
//   names where their last rename put them, with the same object, before
//   and after a simulated power loss.
// test_store_names_bench: one task per CPU, each in its own directory,
//   links, looks up 4 names and unlinks (each update a durable commit),
//   then only looks up names; on a 1-shard volume (the whole namespace on
//   one shard lock and one commit stream, the former layout) and on a
//   T-shard volume; 3 rounds, prints ns per operation of each and the
//   medians ("names bench:").
// test_store_names_policy: the mirror's replacement policy on a 1-shard
//   volume whose mirror cap is lowered to 2048 entries: 256 directories of
//   32 names each (put straight into the name tree), 100000 lookups of a
//   random name in a directory of Zipf (exponent 1) rank, alone and with a
//   pass over 16 consecutive directories after every 256 lookups; prints
//   directory misses (loads) per 10000 lookups, deterministic for a policy.
//
// Crash helpers (volume of test_store_crash, 4 shards):
//   stn_crash_setup(st) -> 0 | err   directories "xa", "xb" in the root on
//       different shards and names "r000".."r063" (object 7000 + i) in
//       "xa", made by the first writer before its start marker (the host
//       kills only after it); later writers find them
//   stn_crash_step(st, it) -> 0 | err   renames name it mod 64 to the other
//       directory
//   stn_crash_verify(st) -> names | -1: every name in exactly one of the
//       two directories, naming its object (a killed rename left it moved
//       or not, never both or neither)
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("names shard test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("names shard test: failed check \00")
  llvm.mlir.global internal constant @m_pz("names policy: misses per 10000, zipf: \00")
  llvm.mlir.global internal constant @m_ps("names policy: misses per 10000, zipf with scans: \00")
  llvm.mlir.global internal constant @m_adv("names shard: commits of shard \00")
  llvm.mlir.global internal constant @m_by(" advanced by \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_bench("names bench: tasks \00")
  llvm.mlir.global internal constant @m_sh(" shards \00")
  llvm.mlir.global internal constant @m_upd(" update ns/op \00")
  llvm.mlir.global internal constant @m_look(" lookup ns/op \00")
  llvm.mlir.global internal constant @m_med("names bench: median\00")
  llvm.mlir.global internal constant @m_cbad("store crash: name in both or neither directory \00")
  llvm.mlir.global internal constant @m_cok("STORE CRASH NAMES verified=\00")
  llvm.mlir.global internal constant @w_x("x")
  llvm.mlir.global internal constant @w_a("a")
  llvm.mlir.global internal constant @w_b("b")
  llvm.mlir.global internal constant @w_xa("xa")
  llvm.mlir.global internal constant @w_xb("xb")
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @mix64(i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @bpt_vget(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_vput(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_names_stat(!llvm.ptr, i64) -> i64
  llvm.func @view_mkdir(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_link(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @view_unlink(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_rename(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_lookup(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_list(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64

  // ---- helpers ----------------------------------------------------------------
  // Fresh volume of `shards` shards on r0store into *out: (true, 0), else
  // (false, skip or failure status).
  func.func private @fresh(%shards: i64, %out: !llvm.ptr) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r:2 = scf.if %none -> (i1, i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      %f = arith.constant false
      scf.yield %f, %skipped : i1, i64
    } else {
      %fr = llvm.call @stt_fresh(%dev, %shards, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %fr, %c0 : i64
      %st = arith.select %ok, %c0, %c1 : i64
      scf.yield %ok, %st : i1, i64
    }
    return %r#0, %r#1 : i1, i64
  }
  func.func private @done(%st: !llvm.ptr, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
    %bad = arith.cmpi ne, %acc, %c0 : i64
    scf.if %bad {
      %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%mf, %acc) : (!llvm.ptr, i64) -> ()
    }
    return %acc : i64
  }
  // min(max(CPUs, 2), 8): tasks, and shards of the concurrency tests.
  func.func private @tasks() -> i64 {
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    %a = arith.maxui %cpus, %c2 : i64
    %n = arith.minui %a, %c8 : i64
    return %n : i64
  }
  // The name ch || three decimal digits of i into buf; its length 4.
  func.func private @nm(%buf: !llvm.ptr, %ch: i8, %i: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %c4 = arith.constant 4 : i64
    llvm.store %ch, %buf : i8, !llvm.ptr
    %d0 = arith.divui %i, %c100 : i64
    %r0 = arith.remui %i, %c100 : i64
    %d1 = arith.divui %r0, %c10 : i64
    %d2 = arith.remui %r0, %c10 : i64
    %a0 = arith.addi %d0, %c48 : i64
    %a1 = arith.addi %d1, %c48 : i64
    %a2 = arith.addi %d2, %c48 : i64
    %b0 = arith.trunci %a0 : i64 to i8
    %b1 = arith.trunci %a1 : i64 to i8
    %b2 = arith.trunci %a2 : i64 to i8
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %buf[3] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b0, %p1 : i8, !llvm.ptr
    llvm.store %b1, %p2 : i8, !llvm.ptr
    llvm.store %b2, %p3 : i8, !llvm.ptr
    return %c4 : i64
  }
  func.func private @slot(%cx: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %cx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @get(%cx: !llvm.ptr, %k: i64) -> i64 {
    %p = func.call @slot(%cx, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @put(%cx: !llvm.ptr, %k: i64, %v: i64) {
    %p = func.call @slot(%cx, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  // Task context i of the array (32 words each): 0 store, 1 directory, 2
  // index, 3 iterations, 4 second directory, 5 mode, 6 tasks, 7 names,
  // 8..11 subdirectories made (mode 1).
  func.func private @ctx(%cxs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c32 = arith.constant 32 : i64
    %o = arith.muli %i, %c32 : i64
    %p = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @ctx_st(%cx: !llvm.ptr) -> !llvm.ptr {
    %st = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    return %st : !llvm.ptr
  }
  // Contexts for n tasks: store, directory dirs[i], index i, iterations,
  // mode; null when out of memory.
  func.func private @contexts(%st: !llvm.ptr, %dirs: !llvm.ptr, %n: i64, %iters: i64, %mode: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %b = arith.muli %n, %c256 : i64
    %cxs = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %cx = func.call @ctx(%cxs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %st, %cx : !llvm.ptr, !llvm.ptr
      %dp = llvm.getelementptr %dirs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = llvm.load %dp : !llvm.ptr -> i64
      %k1 = arith.constant 1 : i64
      %k2 = arith.constant 2 : i64
      %k3 = arith.constant 3 : i64
      %k5 = arith.constant 5 : i64
      %k6 = arith.constant 6 : i64
      func.call @put(%cx, %k1, %d) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%cx, %k2, %i) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%cx, %k3, %iters) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%cx, %k5, %mode) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%cx, %k6, %n) : (!llvm.ptr, i64, i64) -> ()
    }
    return %cxs : !llvm.ptr
  }
  // Sets every context's mode.
  func.func private @set_mode(%cxs: !llvm.ptr, %n: i64, %mode: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k5 = arith.constant 5 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %cx = func.call @ctx(%cxs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @put(%cx, %k5, %mode) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  // Runs one @worker per context; (first nonzero result, elapsed ns).
  func.func private @run(%cxs: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %tb = arith.muli %n, %c8 : i64
    %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %w = %c0 to %n step %c1 : i64 {
      %cx = func.call @ctx(%cxs, %w) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = work.spawn @worker(%cx) io
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %e = scf.for %w = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %x = work.join %t
      %none = arith.cmpi eq, %err, %c0 : i64
      %e2 = arith.select %none, %x, %err : i64
      scf.yield %e2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    return %e, %dt : i64, i64
  }
  // Mode 0..4 by context word 5.
  func.func private @worker(%cx: !llvm.ptr) -> i64 {
    %k5 = arith.constant 5 : i64
    %mode = func.call @get(%cx, %k5) : (!llvm.ptr, i64) -> i64
    %mi = arith.index_cast %mode : i64 to index
    %r = scf.index_switch %mi -> i64
    case 0 {
      %x = func.call @w_names(%cx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 1 {
      %x = func.call @w_mkdirs(%cx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %x = func.call @w_rename(%cx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 3 {
      %x = func.call @w_bench_upd(%cx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    default {
      %x = func.call @w_bench_look(%cx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Object of name j of task i.
  func.func private @oid_of(%i: i64, %j: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %i1 = arith.addi %i, %c1 : i64
    %b = arith.muli %i1, %c1000 : i64
    %o = arith.addi %b, %j : i64
    return %o : i64
  }
  // Mode 0: for j < iterations: link "f<j>", look it up; even j: unlink
  // it and miss it.  0 | 100 j + step.
  func.func private @w_names(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c100 = arith.constant 100 : i64
    %enoent = arith.constant -2 : i64
    %chf = arith.constant 102 : i8
    %st = func.call @ctx_st(%cx) : (!llvm.ptr) -> !llvm.ptr
    %dir = func.call @get(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %i = func.call @get(%cx, %c2) : (!llvm.ptr, i64) -> i64
    %k3 = arith.constant 3 : i64
    %n = func.call @get(%cx, %k3) : (!llvm.ptr, i64) -> i64
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %l = func.call @nm(%buf, %chf, %j) : (!llvm.ptr, i8, i64) -> i64
      %oid = func.call @oid_of(%i, %j) : (i64, i64) -> i64
      %code = arith.muli %j, %c100 : i64
      %k1 = arith.addi %code, %c1 : i64
      %lk = llvm.call @view_link(%st, %dir, %buf, %l, %oid) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %a1 = llvm.call @t_expect_eq(%acc, %lk, %c0, %k1) : (i64, i64, i64, i64) -> i64
      %k2 = arith.addi %code, %c2 : i64
      %g = llvm.call @view_lookup(%st, %dir, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %g, %oid, %k2) : (i64, i64, i64, i64) -> i64
      %odd = arith.andi %j, %c1 : i64
      %even = arith.cmpi eq, %odd, %c0 : i64
      %a4 = scf.if %even -> (i64) {
        %u = llvm.call @view_unlink(%st, %dir, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %k3b = arith.addi %code, %k3 : i64
        %b1 = llvm.call @t_expect_eq(%a2, %u, %oid, %k3b) : (i64, i64, i64, i64) -> i64
        %g2 = llvm.call @view_lookup(%st, %dir, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %k4 = arith.constant 4 : i64
        %k4b = arith.addi %code, %k4 : i64
        %b2 = llvm.call @t_expect_eq(%b1, %g2, %enoent, %k4b) : (i64, i64, i64, i64) -> i64
        scf.yield %b2 : i64
      } else {
        scf.yield %a2 : i64
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }
  // Mode 1: 4 subdirectories "s<j>" (ids into words 8..11), "x" linked in
  // each (object = subdirectory + 1), both found.  0 | 100 j + step.
  func.func private @w_mkdirs(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %chs = arith.constant 115 : i8
    %st = func.call @ctx_st(%cx) : (!llvm.ptr) -> !llvm.ptr
    %dir = func.call @get(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %wx = llvm.mlir.addressof @w_x : !llvm.ptr
    %r = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %l = func.call @nm(%buf, %chs, %j) : (!llvm.ptr, i8, i64) -> i64
      %code = arith.muli %j, %c100 : i64
      %sd = llvm.call @view_mkdir(%st, %dir, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %w = arith.addi %j, %c8 : i64
      func.call @put(%cx, %w, %sd) : (!llvm.ptr, i64, i64) -> ()
      %ok = arith.cmpi sgt, %sd, %c0 : i64
      %k1 = arith.addi %code, %c1 : i64
      %a1 = llvm.call @t_expect(%acc, %ok, %k1) : (i64, i1, i64) -> i64
      %a4 = scf.if %ok -> (i64) {
        %o = arith.addi %sd, %c1 : i64
        %lk = llvm.call @view_link(%st, %sd, %wx, %c1, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %k2 = arith.constant 2 : i64
        %k2b = arith.addi %code, %k2 : i64
        %a2 = llvm.call @t_expect_eq(%a1, %lk, %c0, %k2b) : (i64, i64, i64, i64) -> i64
        %g = llvm.call @view_lookup(%st, %dir, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %k3 = arith.constant 3 : i64
        %k3b = arith.addi %code, %k3 : i64
        %a3 = llvm.call @t_expect_eq(%a2, %g, %sd, %k3b) : (i64, i64, i64, i64) -> i64
        %gx = llvm.call @view_lookup(%st, %sd, %wx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %k4b = arith.addi %code, %c4 : i64
        %a5 = llvm.call @t_expect_eq(%a3, %gx, %o, %k4b) : (i64, i64, i64, i64) -> i64
        scf.yield %a5 : i64
      } else {
        scf.yield %a1 : i64
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }
  // Mode 2 (dir "a" in word 1, "b" in word 4, names in word 7): for each of
  // `iterations` rounds, renames this task's names r<i> (i = index + k
  // tasks, i > 0) from a to b in even rounds, back in odd ones (each must
  // succeed), and moves the shared name r000 away from the directory the
  // round and index pick (0, -ENOENT or -EEXIST).  0 | 1000 round + 100
  // step + ...
  func.func private @w_rename(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c1000 = arith.constant 1000 : i64
    %enoent = arith.constant -2 : i64
    %eexist = arith.constant -17 : i64
    %chr = arith.constant 114 : i8
    %st = func.call @ctx_st(%cx) : (!llvm.ptr) -> !llvm.ptr
    %da = func.call @get(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %idx = func.call @get(%cx, %c2) : (!llvm.ptr, i64) -> i64
    %k3 = arith.constant 3 : i64
    %rounds = func.call @get(%cx, %k3) : (!llvm.ptr, i64) -> i64
    %k4 = arith.constant 4 : i64
    %db = func.call @get(%cx, %k4) : (!llvm.ptr, i64) -> i64
    %k6 = arith.constant 6 : i64
    %nt = func.call @get(%cx, %k6) : (!llvm.ptr, i64) -> i64
    %k7 = arith.constant 7 : i64
    %nn = func.call @get(%cx, %k7) : (!llvm.ptr, i64) -> i64
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %rd = %c0 to %rounds step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %par = arith.andi %rd, %c1 : i64
      %fwd = arith.cmpi eq, %par, %c0 : i64
      %src = arith.select %fwd, %da, %db : i64
      %dst = arith.select %fwd, %db, %da : i64
      %code = arith.muli %rd, %c1000 : i64
      %first = arith.cmpi eq, %idx, %c0 : i64
      %start = arith.select %first, %nt, %idx : i64
      %a1 = scf.for %i = %start to %nn step %nt iter_args(%a = %acc) -> (i64) : i64 {
        %l = func.call @nm(%buf, %chr, %i) : (!llvm.ptr, i8, i64) -> i64
        %x = llvm.call @view_rename(%st, %src, %buf, %l, %dst, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %k = arith.addi %code, %i : i64
        %k1 = arith.addi %k, %c1 : i64
        %b = llvm.call @t_expect_eq(%a, %x, %c0, %k1) : (i64, i64, i64, i64) -> i64
        scf.yield %b : i64
      }
      // The shared name.
      %sel0 = arith.addi %rd, %idx : i64
      %sel = arith.andi %sel0, %c1 : i64
      %toa = arith.cmpi eq, %sel, %c0 : i64
      %ssrc = arith.select %toa, %db, %da : i64
      %sdst = arith.select %toa, %da, %db : i64
      %l0 = func.call @nm(%buf, %chr, %c0) : (!llvm.ptr, i8, i64) -> i64
      %y = llvm.call @view_rename(%st, %ssrc, %buf, %l0, %sdst, %buf, %l0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %y0 = arith.cmpi eq, %y, %c0 : i64
      %y1 = arith.cmpi eq, %y, %enoent : i64
      %y2 = arith.cmpi eq, %y, %eexist : i64
      %y01 = arith.ori %y0, %y1 : i1
      %yok = arith.ori %y01, %y2 : i1
      %c999 = arith.constant 999 : i64
      %ky = arith.addi %code, %c999 : i64
      %a2 = llvm.call @t_expect(%a1, %yok, %ky) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }
  // Mode 3 (bench): `iterations` times link "g<j>", look up 4 of the 16
  // prelinked "f<k>", unlink "g<j>".
  func.func private @w_bench_upd(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %chg = arith.constant 103 : i8
    %chf = arith.constant 102 : i8
    %st = func.call @ctx_st(%cx) : (!llvm.ptr) -> !llvm.ptr
    %dir = func.call @get(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %k3 = arith.constant 3 : i64
    %n = func.call @get(%cx, %k3) : (!llvm.ptr, i64) -> i64
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %fb = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %l = func.call @nm(%buf, %chg, %j) : (!llvm.ptr, i8, i64) -> i64
      %lk = llvm.call @view_link(%st, %dir, %buf, %l, %j) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %a1 = llvm.call @t_expect_eq(%acc, %lk, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = scf.for %q = %c0 to %c4 step %c1 iter_args(%a = %a1) -> (i64) : i64 {
        %jq = arith.addi %j, %q : i64
        %k = arith.andi %jq, %c15 : i64
        %fl = func.call @nm(%fb, %chf, %k) : (!llvm.ptr, i8, i64) -> i64
        %g = llvm.call @view_lookup(%st, %dir, %fb, %fl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi sge, %g, %c0 : i64
        %k2 = arith.constant 2 : i64
        %b = llvm.call @t_expect(%a, %ok, %k2) : (i64, i1, i64) -> i64
        scf.yield %b : i64
      }
      %u = llvm.call @view_unlink(%st, %dir, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %u, %j, %k3) : (i64, i64, i64, i64) -> i64
      scf.yield %a3 : i64
    }
    return %r : i64
  }
  // Mode 4 (bench): `iterations` lookups of the 16 prelinked names.
  func.func private @w_bench_look(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %chf = arith.constant 102 : i8
    %st = func.call @ctx_st(%cx) : (!llvm.ptr) -> !llvm.ptr
    %dir = func.call @get(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %k3 = arith.constant 3 : i64
    %n = func.call @get(%cx, %k3) : (!llvm.ptr, i64) -> i64
    %fb = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k = arith.andi %j, %c15 : i64
      %fl = func.call @nm(%fb, %chf, %k) : (!llvm.ptr, i8, i64) -> i64
      %g = llvm.call @view_lookup(%st, %dir, %fb, %fl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %g, %c0 : i64
      %b = llvm.call @t_expect(%acc, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %b : i64
    }
    return %r : i64
  }

  // n directories "w<i>" in the root into dirs: acc, or code when one
  // fails or (check) does not land on shard i.
  func.func private @mkdirs(%acc: i64, %st: !llvm.ptr, %dirs: !llvm.ptr, %n: i64, %check: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %chw = arith.constant 119 : i8
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %l = func.call @nm(%buf, %chw, %i) : (!llvm.ptr, i8, i64) -> i64
      %d = llvm.call @view_mkdir(%st, %c0, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dp = llvm.getelementptr %dirs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d, %dp : i64, !llvm.ptr
      %ok0 = arith.cmpi sgt, %d, %c0 : i64
      %sh = arith.shrui %d, %c56 : i64
      %onit = arith.cmpi eq, %sh, %i : i64
      %t = arith.constant true
      %want = arith.select %check, %onit, %t : i1
      %ok = arith.andi %ok0, %want : i1
      %b = llvm.call @t_expect(%a, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %b : i64
    }
    return %r : i64
  }
  // Shard i's commit record sequence.
  func.func private @rec_seq(%st: !llvm.ptr, %i: i64) -> i64 {
    %sh = layout.load %st, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
    %q = layout.load %ws, @shard_state::@rec_seq : !llvm.ptr -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return %q : i64
  }
  // 1 when shard i's name tree holds dir || name, 0 when not, else err.
  func.func private @in_tree(%st: !llvm.ptr, %i: i64, %dir: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %kb = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %be = llvm.intr.bswap(%dir) : (i64) -> i64
    llvm.store %be, %kb {alignment = 1 : i64} : i64, !llvm.ptr
    %p = llvm.getelementptr %kb[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %mc = llvm.call @memcpy(%p, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %kl = arith.addi %n, %c8 : i64
    %vb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sh = layout.load %st, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    %ti = layout.constant @TREE_NAME
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %g = llvm.call @bpt_vget(%t, %kb, %kl, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return %g : i64
  }
  // view_list callback: cx words 0 entries, 1 digest, 2 the directory.
  func.func private @cb_digest(%cx: !llvm.ptr, %oid: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %fnv0 = arith.constant -3750763034362895579 : i64
    %prime = arith.constant 1099511628211 : i64
    %h = scf.for %i = %c0 to %n step %c1 iter_args(%a = %fnv0) -> (i64) : i64 {
      %p = llvm.getelementptr %name[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %b64 = arith.extui %b : i8 to i64
      %x = arith.xori %a, %b64 : i64
      %y = arith.muli %x, %prime : i64
      scf.yield %y : i64
    }
    %dir = func.call @get(%cx, %c2) : (!llvm.ptr, i64) -> i64
    %dm = llvm.call @mix64(%dir) : (i64) -> i64
    %om = llvm.call @mix64(%oid) : (i64) -> i64
    %k0 = arith.xori %h, %dm : i64
    %k1 = arith.addi %k0, %om : i64
    %k = llvm.call @mix64(%k1) : (i64) -> i64
    %cnt = func.call @get(%cx, %c0) : (!llvm.ptr, i64) -> i64
    %cnt1 = arith.addi %cnt, %c1 : i64
    func.call @put(%cx, %c0, %cnt1) : (!llvm.ptr, i64, i64) -> ()
    %d = func.call @get(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %d1 = arith.addi %d, %k : i64
    func.call @put(%cx, %c1, %d1) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }
  // Lists dir into the digest context; the listing's result.
  func.func private @dlist(%st: !llvm.ptr, %dir: i64, %dcx: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    func.call @put(%dcx, %c2, %dir) : (!llvm.ptr, i64, i64) -> ()
    %fp = work.fn_addr @cb_digest
    %r = llvm.call @view_list(%st, %dir, %fp, %dcx) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // (entries, digest) of the whole namespace of test_store_names_shard:
  // the root, every "w<i>" and every subdirectory the contexts recorded;
  // entries -1 when a listing fails.
  func.func private @digest(%st: !llvm.ptr, %dirs: !llvm.ptr, %cxs: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %dcx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    func.call @put(%dcx, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%dcx, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    %r0 = func.call @dlist(%st, %c0, %dcx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %r0) -> (i64) : i64 {
      %dp = llvm.getelementptr %dirs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = llvm.load %dp : !llvm.ptr -> i64
      %r1 = func.call @dlist(%st, %d, %dcx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %cx = func.call @ctx(%cxs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %e2 = scf.for %j = %c0 to %c4 step %c1 iter_args(%e1 = %r1) -> (i64) : i64 {
        %w = arith.addi %j, %c8 : i64
        %sd = func.call @get(%cx, %w) : (!llvm.ptr, i64) -> i64
        %r2 = func.call @dlist(%st, %sd, %dcx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %m = arith.minsi %e1, %r2 : i64
        scf.yield %m : i64
      }
      %m = arith.minsi %err, %e2 : i64
      scf.yield %m : i64
    }
    %bad = arith.cmpi slt, %e, %c0 : i64
    %cnt = func.call @get(%dcx, %c0) : (!llvm.ptr, i64) -> i64
    %dg = func.call @get(%dcx, %c1) : (!llvm.ptr, i64) -> i64
    %n2 = arith.select %bad, %cm1, %cnt : i64
    return %n2, %dg : i64, i64
  }
  // Looks up every surviving "f<j>" (odd j < k) of every directory: acc,
  // or code on a wrong answer.
  func.func private @look_all(%acc: i64, %st: !llvm.ptr, %dirs: !llvm.ptr, %n: i64, %k: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %chf = arith.constant 102 : i8
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %dp = llvm.getelementptr %dirs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = llvm.load %dp : !llvm.ptr -> i64
      %b = scf.for %j = %c1 to %k step %c2 iter_args(%a2 = %a) -> (i64) : i64 {
        %l = func.call @nm(%buf, %chf, %j) : (!llvm.ptr, i8, i64) -> i64
        %g = llvm.call @view_lookup(%st, %d, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %w = func.call @oid_of(%i, %j) : (i64, i64) -> i64
        %x = llvm.call @t_expect_eq(%a2, %g, %w, %code) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %b : i64
    }
    return %r : i64
  }

  // ---- test_store_names_shard ---------------------------------------------
  func.func private @shard_body(%st0: !llvm.ptr, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %k16 = arith.constant 16 : i64
    %t = arith.constant true
    %f = arith.constant false
    %wb = arith.muli %n, %c8 : i64
    %dirs = llvm.call @alloc_zeroed(%wb) : (i64) -> !llvm.ptr
    %seq0 = llvm.call @alloc_zeroed(%wb) : (i64) -> !llvm.ptr
    %a0 = func.call @mkdirs(%c0, %st0, %dirs, %n, %t, %c1) : (i64, !llvm.ptr, !llvm.ptr, i64, i1, i64) -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = func.call @rec_seq(%st0, %i) : (!llvm.ptr, i64) -> i64
      func.call @put(%seq0, %i, %q) : (!llvm.ptr, i64, i64) -> ()
    }
    // Concurrent names, one task per directory.
    %cxs = func.call @contexts(%st0, %dirs, %n, %k16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ra:2 = func.call @run(%cxs, %n) : (!llvm.ptr, i64) -> (i64, i64)
    %c2k = arith.constant 2000 : i64
    %a1 = llvm.call @t_expect_eq(%a0, %ra#0, %c0, %c2k) : (i64, i64, i64, i64) -> i64
    %a2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %a1) -> (i64) : i64 {
      %q = func.call @rec_seq(%st0, %i) : (!llvm.ptr, i64) -> i64
      %q0 = func.call @get(%seq0, %i) : (!llvm.ptr, i64) -> i64
      %adv = arith.subi %q, %q0 : i64
      %ma = llvm.mlir.addressof @m_adv : !llvm.ptr
      llvm.call @puts(%ma) : (!llvm.ptr) -> ()
      llvm.call @putu64(%i) : (i64) -> ()
      %mb = llvm.mlir.addressof @m_by : !llvm.ptr
      llvm.call @stt_say(%mb, %adv) : (!llvm.ptr, i64) -> ()
      %moved = arith.cmpi sge, %adv, %c1 : i64
      %c3 = arith.constant 3 : i64
      %b = llvm.call @t_expect(%a, %moved, %c3) : (i64, i1, i64) -> i64
      scf.yield %b : i64
    }
    // Placement: "f001" of directory i in shard i's tree and nowhere else.
    %chf = arith.constant 102 : i8
    %fb = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %fl = func.call @nm(%fb, %chf, %c1) : (!llvm.ptr, i8, i64) -> i64
    %a3 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %a2) -> (i64) : i64 {
      %dp = llvm.getelementptr %dirs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = llvm.load %dp : !llvm.ptr -> i64
      %b = scf.for %k = %c0 to %n step %c1 iter_args(%ak = %a) -> (i64) : i64 {
        %g = func.call @in_tree(%st0, %k, %d, %fb, %fl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %own = arith.cmpi eq, %k, %i : i64
        %w = arith.extui %own : i1 to i64
        %c4b = arith.constant 4 : i64
        %x = llvm.call @t_expect_eq(%ak, %g, %w, %c4b) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      // The listing: the 8 odd names.
      %dcx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      func.call @put(%dcx, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %ln = func.call @dlist(%st0, %d, %dcx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %k8 = arith.constant 8 : i64
      %c5 = arith.constant 5 : i64
      %y = llvm.call @t_expect_eq(%b, %ln, %k8, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %y : i64
    }
    // Concurrent mkdir: 4 subdirectories per task, spread 4 per shard.
    func.call @set_mode(%cxs, %n, %c1) : (!llvm.ptr, i64, i64) -> ()
    %rb:2 = func.call @run(%cxs, %n) : (!llvm.ptr, i64) -> (i64, i64)
    %c3k = arith.constant 3000 : i64
    %a4 = llvm.call @t_expect_eq(%a3, %rb#0, %c0, %c3k) : (i64, i64, i64, i64) -> i64
    %per = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      func.call @put(%per, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %cx = func.call @ctx(%cxs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.for %j = %c0 to %c4 step %c1 : i64 {
        %w = arith.addi %j, %c8 : i64
        %sd = func.call @get(%cx, %w) : (!llvm.ptr, i64) -> i64
        %sh0 = arith.shrui %sd, %c56 : i64
        %c7m = arith.constant 7 : i64
        %sh = arith.andi %sh0, %c7m : i64
        %v = func.call @get(%per, %sh) : (!llvm.ptr, i64) -> i64
        %v1 = arith.addi %v, %c1 : i64
        func.call @put(%per, %sh, %v1) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %a5 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %a4) -> (i64) : i64 {
      %v = func.call @get(%per, %i) : (!llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %x = llvm.call @t_expect_eq(%a, %v, %c4, %c6) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    // The namespace, then after a remount (preloaded: no misses) and after
    // a simulated power loss.
    %d0:2 = func.call @digest(%st0, %dirs, %cxs, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    // Root n, each w<i> 8 + 4, each subdirectory 1 ("x"): 17 n.
    %k17 = arith.constant 17 : i64
    %ntot = arith.muli %n, %k17 : i64
    %k8b = arith.constant 8 : i64
    %c7 = arith.constant 7 : i64
    %a6 = llvm.call @t_expect_eq(%a5, %d0#0, %ntot, %c7) : (i64, i64, i64, i64) -> i64
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %c8e = arith.constant 8 : i64
    %a7 = llvm.call @t_expect_eq(%a6, %rm, %c0, %c8e) : (i64, i64, i64, i64) -> i64
    %rmok = arith.cmpi eq, %rm, %c0 : i64
    %res = scf.if %rmok -> (i64) {
      %st1 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %k43 = arith.constant 43 : i64
      %k42 = arith.constant 42 : i64
      %m0 = llvm.call @store_stat(%st1, %k43) : (!llvm.ptr, i64) -> i64
      %h0 = llvm.call @store_stat(%st1, %k42) : (!llvm.ptr, i64) -> i64
      %c9 = arith.constant 9 : i64
      %b0 = func.call @look_all(%a7, %st1, %dirs, %n, %k16, %c9) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %m1 = llvm.call @store_stat(%st1, %k43) : (!llvm.ptr, i64) -> i64
      %h1 = llvm.call @store_stat(%st1, %k42) : (!llvm.ptr, i64) -> i64
      %c10 = arith.constant 10 : i64
      %b1 = llvm.call @t_expect_eq(%b0, %m1, %m0, %c10) : (i64, i64, i64, i64) -> i64
      %hits = arith.subi %h1, %h0 : i64
      %nl = arith.muli %n, %k8b : i64
      %c11 = arith.constant 11 : i64
      %b2 = llvm.call @t_expect_eq(%b1, %hits, %nl, %c11) : (i64, i64, i64, i64) -> i64
      %d1:2 = func.call @digest(%st1, %dirs, %cxs, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %c12 = arith.constant 12 : i64
      %b3 = llvm.call @t_expect_eq(%b2, %d1#0, %d0#0, %c12) : (i64, i64, i64, i64) -> i64
      %c13 = arith.constant 13 : i64
      %b4 = llvm.call @t_expect_eq(%b3, %d1#1, %d0#1, %c13) : (i64, i64, i64, i64) -> i64
      %rp = llvm.call @stt_remount(%st1, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %c14 = arith.constant 14 : i64
      %b5 = llvm.call @t_expect_eq(%b4, %rp, %c0, %c14) : (i64, i64, i64, i64) -> i64
      %rpok = arith.cmpi eq, %rp, %c0 : i64
      %fin = scf.if %rpok -> (i64) {
        %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %d2:2 = func.call @digest(%st2, %dirs, %cxs, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
        %c15 = arith.constant 15 : i64
        %e1 = llvm.call @t_expect_eq(%b5, %d2#0, %d0#0, %c15) : (i64, i64, i64, i64) -> i64
        %c16 = arith.constant 16 : i64
        %e2 = llvm.call @t_expect_eq(%e1, %d2#1, %d0#1, %c16) : (i64, i64, i64, i64) -> i64
        %x = func.call @done(%st2, %e2) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %b5 : i64
      }
      scf.yield %fin : i64
    } else {
      scf.yield %a7 : i64
    }
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%dirs) : (!llvm.ptr) -> ()
    llvm.call @free(%seq0) : (!llvm.ptr) -> ()
    return %res : i64
  }
  func.func @test_store_names_shard() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 300000 : i64} {
    %c1 = arith.constant 1 : i64
    %n = func.call @tasks() : () -> i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %s0 = func.call @fresh(%n, %out) : (i64, !llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %x = func.call @shard_body(%st, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %s0 : i64
    }
    return %r : i64
  }

  // ---- test_store_names_xshard --------------------------------------------
  // Every r<i> (i < nn) in exactly one of a and b, naming 5000 + i; for
  // i > 0 in a when `ina`, else b.  acc, or code + (0 both or neither, 1
  // object, 2 side).
  func.func private @xcheck(%acc: i64, %st: !llvm.ptr, %da: i64, %db: i64, %nn: i64, %ina: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5000 = arith.constant 5000 : i64
    %chr = arith.constant 114 : i8
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %nn step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %l = func.call @nm(%buf, %chr, %i) : (!llvm.ptr, i8, i64) -> i64
      %ga = llvm.call @view_lookup(%st, %da, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %gb = llvm.call @view_lookup(%st, %db, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ia = arith.cmpi sge, %ga, %c0 : i64
      %ib = arith.cmpi sge, %gb, %c0 : i64
      %one = arith.xori %ia, %ib : i1
      %a1 = llvm.call @t_expect(%a, %one, %code) : (i64, i1, i64) -> i64
      %g = arith.select %ia, %ga, %gb : i64
      %w = arith.addi %i, %c5000 : i64
      %k1 = arith.addi %code, %c1 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %g, %w, %k1) : (i64, i64, i64, i64) -> i64
      %shared = arith.cmpi eq, %i, %c0 : i64
      %side = arith.cmpi eq, %ia, %ina : i1
      %sok = arith.ori %shared, %side : i1
      %k2 = arith.addi %code, %c2 : i64
      %a3 = llvm.call @t_expect(%a2, %sok, %k2) : (i64, i1, i64) -> i64
      scf.yield %a3 : i64
    }
    return %r : i64
  }
  func.func private @xshard_body(%st0: !llvm.ptr, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c5000 = arith.constant 5000 : i64
    %f = arith.constant false
    %chr = arith.constant 114 : i8
    %wa = llvm.mlir.addressof @w_a : !llvm.ptr
    %wbn = llvm.mlir.addressof @w_b : !llvm.ptr
    %da = llvm.call @view_mkdir(%st0, %c0, %wa, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %db = llvm.call @view_mkdir(%st0, %c0, %wbn, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sa = arith.shrui %da, %c56 : i64
    %sb = arith.shrui %db, %c56 : i64
    %pa = arith.cmpi sgt, %da, %c0 : i64
    %pb = arith.cmpi sgt, %db, %c0 : i64
    %ps = arith.cmpi ne, %sa, %sb : i64
    %p1 = arith.andi %pa, %pb : i1
    %p = arith.andi %p1, %ps : i1
    %a0 = llvm.call @t_expect(%c0, %p, %c1) : (i64, i1, i64) -> i64
    // 4 names per task, all in a.
    %nn = arith.muli %n, %c4 : i64
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %a1 = scf.for %i = %c0 to %nn step %c1 iter_args(%a = %a0) -> (i64) : i64 {
      %l = func.call @nm(%buf, %chr, %i) : (!llvm.ptr, i8, i64) -> i64
      %o = arith.addi %i, %c5000 : i64
      %lk = llvm.call @view_link(%st0, %da, %buf, %l, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %x = llvm.call @t_expect_eq(%a, %lk, %c0, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %wb = arith.muli %n, %c8 : i64
    %dirs = llvm.call @alloc_zeroed(%wb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %dp = llvm.getelementptr %dirs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %da, %dp : i64, !llvm.ptr
    }
    %c2m = arith.constant 2 : i64
    %cxs = func.call @contexts(%st0, %dirs, %n, %c4, %c2m) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %cx = func.call @ctx(%cxs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %k4 = arith.constant 4 : i64
      %k7 = arith.constant 7 : i64
      func.call @put(%cx, %k4, %db) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%cx, %k7, %nn) : (!llvm.ptr, i64, i64) -> ()
    }
    %rr:2 = func.call @run(%cxs, %n) : (!llvm.ptr, i64) -> (i64, i64)
    %c3 = arith.constant 3 : i64
    %a2 = llvm.call @t_expect_eq(%a1, %rr#0, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // 4 rounds: every task's names back in a.
    %t = arith.constant true
    %c10 = arith.constant 10 : i64
    %a3 = func.call @xcheck(%a2, %st0, %da, %db, %nn, %t, %c10) : (i64, !llvm.ptr, i64, i64, i64, i1, i64) -> i64
    %rm = llvm.call @stt_remount(%st0, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %a4 = llvm.call @t_expect_eq(%a3, %rm, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %rmok = arith.cmpi eq, %rm, %c0 : i64
    %res = scf.if %rmok -> (i64) {
      %st1 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %c20 = arith.constant 20 : i64
      %b0 = func.call @xcheck(%a4, %st1, %da, %db, %nn, %t, %c20) : (i64, !llvm.ptr, i64, i64, i64, i1, i64) -> i64
      // Listings: a and b hold every name between them.
      %dcx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      func.call @put(%dcx, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %la = func.call @dlist(%st1, %da, %dcx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %lb = func.call @dlist(%st1, %db, %dcx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %lab = arith.addi %la, %lb : i64
      %c5 = arith.constant 5 : i64
      %b1 = llvm.call @t_expect_eq(%b0, %lab, %nn, %c5) : (i64, i64, i64, i64) -> i64
      %x = func.call @done(%st1, %b1) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %a4 : i64
    }
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%dirs) : (!llvm.ptr) -> ()
    return %res : i64
  }
  func.func @test_store_names_xshard() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 300000 : i64} {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %n = func.call @tasks() : () -> i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %s0 = func.call @fresh(%c4, %out) : (i64, !llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %x = func.call @xshard_body(%st, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %s0 : i64
    }
    return %r : i64
  }

  // ---- test_store_names_bench ---------------------------------------------
  // One measurement on a fresh volume of `shards` shards: (status, update
  // ns/op, lookup ns/op); status is a skip/failure status when not 0.
  func.func private @bench_once(%shards: i64, %n: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %iters = arith.constant 8 : i64
    %looks = arith.constant 4000 : i64
    %f = arith.constant false
    %chf = arith.constant 102 : i8
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %s0 = func.call @fresh(%shards, %out) : (i64, !llvm.ptr) -> (i1, i64)
    %r:3 = scf.if %ok -> (i64, i64, i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %wb = arith.muli %n, %c8 : i64
      %dirs = llvm.call @alloc_zeroed(%wb) : (i64) -> !llvm.ptr
      %a0 = func.call @mkdirs(%c0, %st, %dirs, %n, %f, %c1) : (i64, !llvm.ptr, !llvm.ptr, i64, i1, i64) -> i64
      %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
      %a1 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %a0) -> (i64) : i64 {
        %dp = llvm.getelementptr %dirs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %d = llvm.load %dp : !llvm.ptr -> i64
        %b = scf.for %k = %c0 to %c16 step %c1 iter_args(%a2 = %a) -> (i64) : i64 {
          %l = func.call @nm(%buf, %chf, %k) : (!llvm.ptr, i8, i64) -> i64
          %o = arith.addi %k, %c1 : i64
          %lk = llvm.call @view_link(%st, %d, %buf, %l, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %c2 = arith.constant 2 : i64
          %x = llvm.call @t_expect_eq(%a2, %lk, %c0, %c2) : (i64, i64, i64, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %b : i64
      }
      %c3m = arith.constant 3 : i64
      %cxs = func.call @contexts(%st, %dirs, %n, %iters, %c3m) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> !llvm.ptr
      %ru:2 = func.call @run(%cxs, %n) : (!llvm.ptr, i64) -> (i64, i64)
      %a2 = llvm.call @t_expect_eq(%a1, %ru#0, %c0, %c3) : (i64, i64, i64, i64) -> i64
      // Per task per iteration: link, 4 lookups, unlink.
      %opsu0 = arith.muli %n, %iters : i64
      %opsu = arith.muli %opsu0, %c6 : i64
      %nsu = arith.divui %ru#1, %opsu : i64
      func.call @set_mode(%cxs, %n, %c4) : (!llvm.ptr, i64, i64) -> ()
      %k3 = arith.constant 3 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %cx = func.call @ctx(%cxs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @put(%cx, %k3, %looks) : (!llvm.ptr, i64, i64) -> ()
      }
      %rl:2 = func.call @run(%cxs, %n) : (!llvm.ptr, i64) -> (i64, i64)
      %a3 = llvm.call @t_expect_eq(%a2, %rl#0, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %opsl = arith.muli %n, %looks : i64
      %nsl = arith.divui %rl#1, %opsl : i64
      llvm.call @free(%cxs) : (!llvm.ptr) -> ()
      llvm.call @free(%dirs) : (!llvm.ptr) -> ()
      %x = func.call @done(%st, %a3) : (!llvm.ptr, i64) -> i64
      scf.yield %x, %nsu, %nsl : i64, i64, i64
    } else {
      scf.yield %s0, %c0, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }
  func.func private @say_bench(%n: i64, %shards: i64, %u: i64, %l: i64) {
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_sh : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%shards) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_upd : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @putu64(%u) : (i64) -> ()
    %ml = llvm.mlir.addressof @m_look : !llvm.ptr
    llvm.call @stt_say(%ml, %l) : (!llvm.ptr, i64) -> ()
    return
  }
  // Median of three words at p.
  func.func private @med3(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %a = func.call @get(%p, %c0) : (!llvm.ptr, i64) -> i64
    %b = func.call @get(%p, %c1) : (!llvm.ptr, i64) -> i64
    %c = func.call @get(%p, %c2) : (!llvm.ptr, i64) -> i64
    %lo = arith.minui %a, %b : i64
    %hi = arith.maxui %a, %b : i64
    %m0 = arith.minui %hi, %c : i64
    %m = arith.maxui %lo, %m0 : i64
    return %m : i64
  }
  func.func @test_store_names_bench() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %n = func.call @tasks() : () -> i64
    // Rows: one-shard update, one-shard lookup, n-shard update, n-shard
    // lookup; 3 rounds each.
    %tab = llvm.alloca %c12 x i64 : (i64) -> !llvm.ptr
    %r = scf.for %rd = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %go = arith.cmpi eq, %acc, %c0 : i64
      %x = scf.if %go -> (i64) {
        %s1:3 = func.call @bench_once(%c1, %n) : (i64, i64) -> (i64, i64, i64)
        %sn:3 = func.call @bench_once(%n, %n) : (i64, i64) -> (i64, i64, i64)
        func.call @say_bench(%n, %c1, %s1#1, %s1#2) : (i64, i64, i64, i64) -> ()
        func.call @say_bench(%n, %n, %sn#1, %sn#2) : (i64, i64, i64, i64) -> ()
        %i1 = arith.addi %rd, %c3 : i64
        %c6 = arith.constant 6 : i64
        %i2 = arith.addi %rd, %c6 : i64
        %c9 = arith.constant 9 : i64
        %i3 = arith.addi %rd, %c9 : i64
        func.call @put(%tab, %rd, %s1#1) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%tab, %i1, %s1#2) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%tab, %i2, %sn#1) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%tab, %i3, %sn#2) : (!llvm.ptr, i64, i64) -> ()
        %e = arith.cmpi eq, %s1#0, %c0 : i64
        %y = arith.select %e, %sn#0, %s1#0 : i64
        scf.yield %y : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %p1 = llvm.getelementptr %tab[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %tab[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %tab[9] : (!llvm.ptr) -> !llvm.ptr, i64
      %u1 = func.call @med3(%tab) : (!llvm.ptr) -> i64
      %l1 = func.call @med3(%p1) : (!llvm.ptr) -> i64
      %un = func.call @med3(%p2) : (!llvm.ptr) -> i64
      %ln = func.call @med3(%p3) : (!llvm.ptr) -> i64
      %mm = llvm.mlir.addressof @m_med : !llvm.ptr
      llvm.call @puts(%mm) : (!llvm.ptr) -> ()
      %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @puts(%nl) : (!llvm.ptr) -> ()
      func.call @say_bench(%n, %c1, %u1, %l1) : (i64, i64, i64, i64) -> ()
      func.call @say_bench(%n, %n, %un, %ln) : (i64, i64, i64, i64) -> ()
    }
    return %r : i64
  }

  // ---- crash case helpers (test_store_crash) ---------------------------------
  // (a, b): "xa" and "xb" of the root, made with the 64 names on first use.
  func.func private @crash_dirs(%st: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %wa = llvm.mlir.addressof @w_xa : !llvm.ptr
    %wb = llvm.mlir.addressof @w_xb : !llvm.ptr
    %a = llvm.call @view_lookup(%st, %c0, %wa, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %b = llvm.call @view_lookup(%st, %c0, %wb, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %a, %b : i64, i64
  }
  func.func @stn_crash_setup(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c7000 = arith.constant 7000 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %chr = arith.constant 114 : i8
    %d:2 = func.call @crash_dirs(%st) : (!llvm.ptr) -> (i64, i64)
    %new = arith.cmpi eq, %d#0, %enoent : i64
    %r = scf.if %new -> (i64) {
      // First writer (before its start marker, so never killed part way).
      %wa = llvm.mlir.addressof @w_xa : !llvm.ptr
      %wb = llvm.mlir.addressof @w_xb : !llvm.ptr
      %a = llvm.call @view_mkdir(%st, %c0, %wa, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %b = llvm.call @view_mkdir(%st, %c0, %wb, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %sa = arith.shrui %a, %c56 : i64
      %sb = arith.shrui %b, %c56 : i64
      %pa = arith.cmpi sgt, %a, %c0 : i64
      %pb = arith.cmpi sgt, %b, %c0 : i64
      %ps = arith.cmpi ne, %sa, %sb : i64
      %p1 = arith.andi %pa, %pb : i1
      %p = arith.andi %p1, %ps : i1
      %x = scf.if %p -> (i64) {
        %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
        %e = scf.for %i = %c0 to %c64 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %l = func.call @nm(%buf, %chr, %i) : (!llvm.ptr, i8, i64) -> i64
          %o = arith.addi %i, %c7000 : i64
          %lk = llvm.call @view_link(%st, %a, %buf, %l, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %m = arith.minsi %err, %lk : i64
          scf.yield %m : i64
        }
        scf.yield %e : i64
      } else {
        %m = arith.minsi %a, %b : i64
        %bad = arith.cmpi slt, %m, %c0 : i64
        %y = arith.select %bad, %m, %einval : i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %m = arith.minsi %d#0, %d#1 : i64
      %bad = arith.cmpi slt, %m, %c0 : i64
      %y = arith.select %bad, %m, %c0 : i64
      scf.yield %y : i64
    }
    return %r : i64
  }
  func.func @stn_crash_step(%st: !llvm.ptr, %it: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %chr = arith.constant 114 : i8
    %c1 = arith.constant 1 : i64
    %d:2 = func.call @crash_dirs(%st) : (!llvm.ptr) -> (i64, i64)
    %i = arith.andi %it, %c63 : i64
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %l = func.call @nm(%buf, %chr, %i) : (!llvm.ptr, i8, i64) -> i64
    %ga = llvm.call @view_lookup(%st, %d#0, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ina = arith.cmpi sge, %ga, %c0 : i64
    %src = arith.select %ina, %d#0, %d#1 : i64
    %dst = arith.select %ina, %d#1, %d#0 : i64
    %r = llvm.call @view_rename(%st, %src, %buf, %l, %dst, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func @stn_crash_verify(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c7000 = arith.constant 7000 : i64
    %cm1 = arith.constant -1 : i64
    %chr = arith.constant 114 : i8
    %d:2 = func.call @crash_dirs(%st) : (!llvm.ptr) -> (i64, i64)
    %buf = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
    %bad = scf.for %i = %c0 to %c64 step %c1 iter_args(%nb = %c0) -> (i64) : i64 {
      %l = func.call @nm(%buf, %chr, %i) : (!llvm.ptr, i8, i64) -> i64
      %ga = llvm.call @view_lookup(%st, %d#0, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %gb = llvm.call @view_lookup(%st, %d#1, %buf, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ia = arith.cmpi sge, %ga, %c0 : i64
      %ib = arith.cmpi sge, %gb, %c0 : i64
      %one = arith.xori %ia, %ib : i1
      %g = arith.select %ia, %ga, %gb : i64
      %w = arith.addi %i, %c7000 : i64
      %right = arith.cmpi eq, %g, %w : i64
      %ok = arith.andi %one, %right : i1
      scf.if %ok {
      } else {
        %mb = llvm.mlir.addressof @m_cbad : !llvm.ptr
        llvm.call @stt_say(%mb, %i) : (!llvm.ptr, i64) -> ()
      }
      %inc = arith.select %ok, %c0, %c1 : i64
      %nb2 = arith.addi %nb, %inc : i64
      scf.yield %nb2 : i64
    }
    %good = arith.cmpi eq, %bad, %c0 : i64
    %r = arith.select %good, %c64, %cm1 : i64
    scf.if %good {
      %mo = llvm.mlir.addressof @m_cok : !llvm.ptr
      llvm.call @stt_say(%mo, %c64) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }
  // Name k (2 letters) of the policy bench into nb.
  func.func private @np_name(%nb: !llvm.ptr, %k: i64) {
    %c26 = arith.constant 26 : i64
    %ca = arith.constant 97 : i64
    %lo = arith.remui %k, %c26 : i64
    %hi = arith.divui %k, %c26 : i64
    %l = arith.addi %lo, %ca : i64
    %h = arith.addi %hi, %ca : i64
    %l8 = arith.trunci %l : i64 to i8
    %h8 = arith.trunci %h : i64 to i8
    llvm.store %h8, %nb : i8, !llvm.ptr
    %p1 = llvm.getelementptr %nb[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %l8, %p1 : i8, !llvm.ptr
    return
  }
  // Directory misses per 10000 lookups of one policy-bench workload.
  func.func private @np_run(%st: !llvm.ptr, %nd: i64, %ne: i64, %scan: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %c7919 = arith.constant 7919 : i64
    %c10000 = arith.constant 10000 : i64
    %acc = arith.constant 100000 : i64
    %two53 = arith.constant 1.1102230246251565e-16 : f64
    %nb = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %fn = arith.uitofp %nd : i64 to f64
    %lnn = math.log %fn : f64
    %h0 = llvm.call @st_names_stat(%st, %c0) : (!llvm.ptr, i64) -> i64
    %m0 = llvm.call @st_names_stat(%st, %c1) : (!llvm.ptr, i64) -> i64
    %sc = scf.for %j = %c0 to %acc step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
      %x = llvm.call @mix64(%j) : (i64) -> i64
      %x53 = arith.shrui %x, %c11 : i64
      %fx = arith.uitofp %x53 : i64 to f64
      %u = arith.mulf %fx, %two53 : f64
      %e = arith.mulf %u, %lnn : f64
      %p = math.exp %e : f64
      %ri = arith.fptoui %p : f64 to i64
      %r1 = arith.subi %ri, %c1 : i64
      %r = arith.remui %r1, %nd : i64
      %perm = arith.muli %r, %c7919 : i64
      %d0 = arith.remui %perm, %nd : i64
      %dir = arith.addi %d0, %c1 : i64
      %k = arith.remui %x, %ne : i64
      func.call @np_name(%nb, %k) : (!llvm.ptr, i64) -> ()
      %o = llvm.call @view_lookup(%st, %dir, %nb, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %low = arith.andi %j, %c255 : i64
      %edge = arith.cmpi eq, %low, %c255 : i64
      %doscan = arith.andi %edge, %scan : i1
      %pos2 = scf.if %doscan -> (i64) {
        %q = scf.for %i = %c0 to %c16 step %c1 iter_args(%a = %pos) -> (i64) : i64 {
          %sd = arith.addi %a, %c1 : i64
          %so = llvm.call @view_lookup(%st, %sd, %nb, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %a1 = arith.addi %a, %c1 : i64
          %a2 = arith.remui %a1, %nd : i64
          scf.yield %a2 : i64
        }
        scf.yield %q : i64
      } else {
        scf.yield %pos : i64
      }
      scf.yield %pos2 : i64
    }
    %h1 = llvm.call @st_names_stat(%st, %c0) : (!llvm.ptr, i64) -> i64
    %m1 = llvm.call @st_names_stat(%st, %c1) : (!llvm.ptr, i64) -> i64
    %dh = arith.subi %h1, %h0 : i64
    %dm = arith.subi %m1, %m0 : i64
    %all = arith.addi %dh, %dm : i64
    %all1 = arith.maxui %all, %c1 : i64
    %mk = arith.muli %dm, %c10000 : i64
    %per = arith.divui %mk, %all1 : i64
    return %per : i64
  }
  func.func @test_store_names_policy() -> i64 attributes {test.cases = "store", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %nd = arith.constant 256 : i64
    %ne = arith.constant 32 : i64
    %cap = arith.constant 2048 : i64
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %rs = layout.load %st, @store::@resid : !llvm.ptr -> !llvm.ptr
        %m = layout.addr %rs, @resid::@names[%c0] : !llvm.ptr
        layout.store %cap, %m, @nmirror::@cap : i64, !llvm.ptr
        %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
        %ti = layout.constant @TREE_NAME
        %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
        %kb = llvm.alloca %c10 x i8 : (i64) -> !llvm.ptr
        %vb = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %kn = llvm.getelementptr %kb[8] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %bad = scf.for %d = %c1 to %nd step %c1 iter_args(%b0 = %c0) -> (i64) : i64 {
          %be = llvm.intr.bswap(%d) : (i64) -> i64
          llvm.store %be, %kb {alignment = 1 : i64} : i64, !llvm.ptr
          %b1 = scf.for %k = %c0 to %ne step %c1 iter_args(%b = %b0) -> (i64) : i64 {
            func.call @np_name(%kn, %k) : (!llvm.ptr, i64) -> ()
            %ov = arith.addi %d, %k : i64
            llvm.store %ov, %vb : i64, !llvm.ptr
            %p = llvm.call @bpt_vput(%t, %kb, %c10, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
            %neg = arith.cmpi slt, %p, %c0 : i64
            %one = arith.extui %neg : i1 to i64
            %b2 = arith.addi %b, %one : i64
            scf.yield %b2 : i64
          }
          scf.yield %b1 : i64
        }
        // Directory nd too (the loop above stops below it).
        %be = llvm.intr.bswap(%nd) : (i64) -> i64
        llvm.store %be, %kb {alignment = 1 : i64} : i64, !llvm.ptr
        %bad2 = scf.for %k = %c0 to %ne step %c1 iter_args(%b = %bad) -> (i64) : i64 {
          func.call @np_name(%kn, %k) : (!llvm.ptr, i64) -> ()
          llvm.store %k, %vb : i64, !llvm.ptr
          %p = llvm.call @bpt_vput(%t, %kb, %c10, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %neg = arith.cmpi slt, %p, %c0 : i64
          %one = arith.extui %neg : i1 to i64
          %b2 = arith.addi %b, %one : i64
          scf.yield %b2 : i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        %f0 = arith.constant false
        %t0 = arith.constant true
        %mz = func.call @np_run(%st, %nd, %ne, %f0) : (!llvm.ptr, i64, i64, i1) -> i64
        %ms = func.call @np_run(%st, %nd, %ne, %t0) : (!llvm.ptr, i64, i64, i1) -> i64
        %pz = llvm.mlir.addressof @m_pz : !llvm.ptr
        llvm.call @stt_say(%pz, %mz) : (!llvm.ptr, i64) -> ()
        %ps = llvm.mlir.addressof @m_ps : !llvm.ptr
        llvm.call @stt_say(%ps, %ms) : (!llvm.ptr, i64) -> ()
        %u = llvm.call @store_unmount(%st, %f0) : (!llvm.ptr, i1) -> i64
        %e1 = llvm.call @t_expect_eq(%c0, %bad2, %c0, %c1) : (i64, i64, i64, i64) -> i64
        %okz = arith.cmpi sgt, %mz, %c0 : i64
        %e2 = llvm.call @t_expect(%e1, %okz, %c2) : (i64, i1, i64) -> i64
        scf.yield %e2 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
