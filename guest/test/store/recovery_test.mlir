// Store recovery across reboots (tools/verify.sh cases store-recovery and
// store-crash boot the test image several times on the same disk).  The
// phase is read from the disk itself: a blank disk is the first boot.
//
// test_store_recovery (disk serial "r0recov", 256 MiB):
//   blank disk  -> format, create 10000 objects (shard i mod 4; sizes
//                  16 B..197 KiB, random / compressible / sparse content),
//                  record id i in collection 1 under key i, sync at every
//                  1000; then a shard snapshot of shard 0 (id in collection
//                  2 under key 0) and, for every i = 100 j, an object
//                  snapshot (collection 2, key i + 1) followed by a full
//                  overwrite with content seed i + 1000000; unmount; prints
//                  "STORE RECOVERY PHASE1 n=10000" and
//                  "STORE RECOVERY SNAPSHOTS taken=101"
//   store found -> every key's id is shard << 56 | (i / 4 + 1) (identities
//                  are stable and allocated in order), every object has its
//                  size and bytes (the overwritten ones the new bytes);
//                  prints "STORE RECOVERY PHASE2 verified=N"; every object
//                  snapshot and the shard snapshot still read the original
//                  bytes (the shard snapshot its collection entries too),
//                  extent refcounts match the trees, then every snapshot is
//                  deleted and swept: refcounts still match and the objects
//                  keep their bytes; prints "STORE RECOVERY SNAPSHOTS
//                  verified=101 refs=ok"
// test_store_crash (disk serial "r0crash", 128 MiB; formatted with its
// metadata on virtio-pmem when a pmem device of >= 2 MiB is present):
//   without disk "r0acks" (writer): prints "STORE CRASH WRITER START",
//     registers a new transaction group (three objects on shards 0..2 and
//     their common version in a shard-3 collection, see group_new), then
//     for 30 s creates and rewrites versioned objects (single-shard
//     commits, two-shard transactions and four-shard transactions moving
//     its group to the next version), takes object snapshots and
//     deletes some of them, printing "ACK <id> <version>" after each
//     acknowledged commit, "SNAP <snap> <id> <version>" after a committed
//     snapshot, "SNAPDROP <snap>" before a deletion starts and
//     "SNAPDEL <snap>" once it is committed, and every other iteration
//     moves one of the names "r000".."r063" between the folders "xa" and
//     "xb" (on two shards: a two-phase commit; names_shard_test.mlir
//     stn_crash_*); the host kills QEMU at a random moment (SIGKILL)
//   with disk "r0acks" (verifier): the host wrote the acknowledged
//     {id, version} pairs (u64 count at 0, u64 snapshot count at 8, pairs
//     from 16) and then {snap, id, version, state} snapshot records
//     (state 0 kept, 1 deletion started, 2 deletion committed); the store
//     must mount, every pair's object must hold one complete version >=
//     the acknowledged one, every kept snapshot exactly its version, a
//     started deletion either that version or nothing, a committed one
//     nothing; every registered group's three objects must hold the
//     group's recorded version (all or nothing per transaction); extent
//     refcounts must match the trees before and after a sweep; every name
//     "r<i>" must be in exactly one of "xa" and "xb" (prints "STORE CRASH
//     NAMES verified=64"); prints
//     "STORE CRASH VERIFIED acks=N snaps=M groups=G"
// Object content of version v: u64 v, u64 id, then content
// (id * 131 + v, kind id mod 3) up to the size 64 + mix64(id) mod 30000.
module {
  llvm.mlir.global internal constant @s_recov("r0recov\00")
  llvm.mlir.global internal constant @s_crash("r0crash\00")
  llvm.mlir.global internal constant @s_acks("r0acks\00")
  llvm.mlir.global internal constant @m_norecov("store recovery: no r0recov disk\0A\00")
  llvm.mlir.global internal constant @m_nocrash("store crash: no r0crash disk\0A\00")
  llvm.mlir.global internal constant @m_p1("STORE RECOVERY PHASE1 n=\00")
  llvm.mlir.global internal constant @m_logical("store recovery: logical bytes \00")
  llvm.mlir.global internal constant @m_stored("store recovery: stored bytes \00")
  llvm.mlir.global internal constant @m_p2("STORE RECOVERY PHASE2 verified=\00")
  llvm.mlir.global internal constant @m_fail("store recovery: failed object \00")
  llvm.mlir.global internal constant @m_snaps1("STORE RECOVERY SNAPSHOTS taken=\00")
  llvm.mlir.global internal constant @m_snaps2("STORE RECOVERY SNAPSHOTS verified=\00")
  llvm.mlir.global internal constant @m_refsok(" refs=ok\0A\00")
  llvm.mlir.global internal constant @m_snapfail("store recovery: failed snapshot check \00")
  llvm.mlir.global internal constant @m_start("STORE CRASH WRITER START\0A\00")
  llvm.mlir.global internal constant @m_ack("ACK \00")
  llvm.mlir.global internal constant @m_snap("SNAP \00")
  llvm.mlir.global internal constant @m_snapdrop("SNAPDROP \00")
  llvm.mlir.global internal constant @m_snapdel("SNAPDEL \00")
  llvm.mlir.global internal constant @m_snaps(" snaps=\00")
  llvm.mlir.global internal constant @m_badsnap("store crash: wrong snapshot \00")
  llvm.mlir.global internal constant @m_writes("store crash: commits \00")
  llvm.mlir.global internal constant @m_verified("STORE CRASH VERIFIED acks=\00")
  llvm.mlir.global internal constant @m_badrefs("store crash: extent refcount mismatches \00")
  llvm.mlir.global internal constant @m_badack("store crash: lost or torn object \00")
  llvm.mlir.global internal constant @m_badgroup("store crash: transaction group not atomic \00")
  llvm.mlir.global internal constant @m_groups(" groups=\00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @mix64(i64) -> i64
  llvm.func @stn_crash_setup(!llvm.ptr) -> i64
  llvm.func @stn_crash_step(!llvm.ptr, i64) -> i64
  llvm.func @stn_crash_verify(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_format(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @store_mount(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_objects(!llvm.ptr) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @txn_coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @pmem_size() -> i64
  llvm.func @store_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @store_reclaim(!llvm.ptr) -> i64
  llvm.func @obj_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_delete(!llvm.ptr, i64) -> i64
  llvm.func @snap_read(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @snap_coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @stt_refcheck(!llvm.ptr, !llvm.ptr) -> i64

  // Entry i of a table of `@S` records (size sz).
  func.func private @rt_at(%tab: !llvm.ptr, %i: i64, %sz: i64) -> !llvm.ptr {
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Mounts the disk, formatting it with four shards when it is blank; the
  // metadata goes to the window [8 KiB, end) of a virtio-pmem device of at
  // least 2 MiB when there is one (store-crash rounds with pmem metadata;
  // test_pmem_region owns the first 8 KiB).
  func.func private @mount_or_format(%dev: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %mib = arith.constant 8192 : i64
    %c2mib = arith.constant 2097152 : i64
    %enoent = arith.constant -2 : i64
    %m = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %blank = arith.cmpi eq, %m, %enoent : i64
    %r = scf.if %blank -> (i64) {
      %pms = llvm.call @pmem_size() : () -> i64
      %haspm = arith.cmpi uge, %pms, %c2mib : i64
      %pmlen = arith.subi %pms, %mib : i64
      %off = arith.select %haspm, %mib, %c0 : i64
      %len = arith.select %haspm, %pmlen, %c0 : i64
      %f = llvm.call @store_format(%dev, %c4, %off, %len) : (!llvm.ptr, i64, i64, i64) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %m2 = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %m2 : i64
      } else {
        scf.yield %f : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %m : i64
    }
    return %r : i64
  }

  // ---- recovery -----------------------------------------------------------------
  // Size and content kind of object i.
  func.func private @shape(%i: i64) -> (i64, i64) {
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c80 = arith.constant 80 : i64
    %c98 = arith.constant 98 : i64
    %c100 = arith.constant 100 : i64
    %c4080 = arith.constant 4080 : i64
    %c4096 = arith.constant 4096 : i64
    %c61440 = arith.constant 61440 : i64
    %c65536 = arith.constant 65536 : i64
    %c136000 = arith.constant 136000 : i64
    %salt = arith.constant 20817 : i64
    %x = arith.addi %i, %salt : i64
    %h = llvm.call @mix64(%x) : (i64) -> i64
    %cls = arith.remui %h, %c100 : i64
    %hh = arith.shrui %h, %c8 : i64
    %small = arith.cmpi ult, %cls, %c80 : i64
    %mid = arith.cmpi ult, %cls, %c98 : i64
    %s0 = arith.remui %hh, %c4080 : i64
    %s1 = arith.addi %s0, %c16 : i64
    %m0 = arith.remui %hh, %c61440 : i64
    %m1 = arith.addi %m0, %c4096 : i64
    %l0 = arith.remui %hh, %c136000 : i64
    %l1 = arith.addi %l0, %c65536 : i64
    %sz0 = arith.select %mid, %m1, %l1 : i64
    %sz = arith.select %small, %s1, %sz0 : i64
    %hk = arith.shrui %h, %c32 : i64
    %kind = arith.remui %hk, %c3 : i64
    return %sz, %kind : i64, i64
  }
  // Phase 1 snapshots (codes 30..): the shard snapshot of shard 0, then an
  // object snapshot and a full overwrite of every object i = 100 j.
  func.func private @snapshots_take(%st: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %mil = arith.constant 1000000 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %ss = llvm.call @store_snapshot(%st, %c0) : (!llvm.ptr, i64) -> i64
    %p0 = llvm.call @coll_put(%st, %c0, %c2, %c0, %ss) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok0a = arith.cmpi sgt, %ss, %c0 : i64
    %ok0b = arith.cmpi sge, %p0, %c0 : i64
    %ok0 = arith.andi %ok0a, %ok0b : i1
    %e0 = llvm.call @t_expect(%c0, %ok0, %c30) : (i64, i1, i64) -> i64
    %nj = arith.divui %n, %c100 : i64
    %e = scf.for %j = %c0 to %nj step %c1 iter_args(%err = %e0) -> (i64) : i64 {
      %i = arith.muli %j, %c100 : i64
      %q = arith.divui %i, %c4 : i64
      %id = arith.addi %q, %c1 : i64
      %snap = llvm.call @obj_snapshot(%st, %id) : (!llvm.ptr, i64) -> i64
      %key = arith.addi %i, %c1 : i64
      %p = llvm.call @coll_put(%st, %c0, %c2, %key, %snap) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %sh:2 = func.call @shape(%i) : (i64) -> (i64, i64)
      %seed = arith.addi %i, %mil : i64
      llvm.call @stt_fill(%buf, %c0, %sh#0, %seed, %sh#1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %w = llvm.call @obj_write(%st, %id, %c0, %buf, %sh#0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %oks = arith.cmpi sgt, %snap, %id : i64
      %okp = arith.cmpi sge, %p, %c0 : i64
      %okw = arith.cmpi eq, %w, %sh#0 : i64
      %e1 = llvm.call @t_expect(%err, %oks, %c31) : (i64, i1, i64) -> i64
      %e2 = llvm.call @t_expect(%e1, %okp, %c32) : (i64, i1, i64) -> i64
      %c33 = arith.constant 33 : i64
      %e3 = llvm.call @t_expect(%e2, %okw, %c33) : (i64, i1, i64) -> i64
      scf.yield %e3 : i64
    }
    return %e : i64
  }
  // Phase 2 snapshot checks (codes 40..), then deletion of every snapshot
  // and a sweep.
  func.func private @snapshots_verify(%st: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %mil = arith.constant 1000000 : i64
    %ss = llvm.call @coll_get(%st, %c0, %c2, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %nj = arith.divui %n, %c100 : i64
    %res:2 = scf.for %j = %c0 to %nj step %c1 iter_args(%err = %c0, %good = %c0) -> (i64, i64) : i64 {
      %i = arith.muli %j, %c100 : i64
      %q = arith.divui %i, %c4 : i64
      %id = arith.addi %q, %c1 : i64
      %key = arith.addi %i, %c1 : i64
      %snap = llvm.call @coll_get(%st, %c0, %c2, %key) : (!llvm.ptr, i64, i64, i64) -> i64
      %sh:2 = func.call @shape(%i) : (i64) -> (i64, i64)
      %r1 = llvm.call @obj_snapshot_read(%st, %snap, %c0, %buf, %sh#0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k1 = llvm.call @stt_check(%buf, %c0, %sh#0, %i, %sh#1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %r2 = llvm.call @snap_read(%st, %ss, %id, %c0, %buf, %sh#0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      %k2 = llvm.call @stt_check(%buf, %c0, %sh#0, %i, %sh#1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %cg = llvm.call @snap_coll_get(%st, %ss, %c1, %i) : (!llvm.ptr, i64, i64, i64) -> i64
      %a1 = arith.cmpi eq, %r1, %sh#0 : i64
      %a2 = arith.cmpi eq, %k1, %c0 : i64
      %a3 = arith.cmpi eq, %r2, %sh#0 : i64
      %a4 = arith.cmpi eq, %k2, %c0 : i64
      %a5 = arith.cmpi eq, %cg, %id : i64
      %a12 = arith.andi %a1, %a2 : i1
      %a123 = arith.andi %a12, %a3 : i1
      %a1234 = arith.andi %a123, %a4 : i1
      %ok = arith.andi %a1234, %a5 : i1
      scf.if %ok {
      } else {
        %mf = llvm.mlir.addressof @m_snapfail : !llvm.ptr
        llvm.call @stt_say(%mf, %i) : (!llvm.ptr, i64) -> ()
      }
      %c40 = arith.constant 40 : i64
      %e = llvm.call @t_expect(%err, %ok, %c40) : (i64, i1, i64) -> i64
      %g1 = arith.addi %good, %c1 : i64
      %g = arith.select %ok, %g1, %good : i64
      scf.yield %e, %g : i64, i64
    }
    %nx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %m1 = llvm.call @stt_refcheck(%st, %nx) : (!llvm.ptr, !llvm.ptr) -> i64
    %okm1 = arith.cmpi eq, %m1, %c0 : i64
    %c41 = arith.constant 41 : i64
    %e1 = llvm.call @t_expect(%res#0, %okm1, %c41) : (i64, i1, i64) -> i64
    // Delete every snapshot, sweep, and check again.
    %de = scf.for %j = %c0 to %nj step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %i = arith.muli %j, %c100 : i64
      %key = arith.addi %i, %c1 : i64
      %snap = llvm.call @coll_get(%st, %c0, %c2, %key) : (!llvm.ptr, i64, i64, i64) -> i64
      %d = llvm.call @obj_snapshot_delete(%st, %snap) : (!llvm.ptr, i64) -> i64
      %e = arith.minsi %err, %d : i64
      scf.yield %e : i64
    }
    %ds = llvm.call @obj_snapshot_delete(%st, %ss) : (!llvm.ptr, i64) -> i64
    %rc = llvm.call @store_reclaim(%st) : (!llvm.ptr) -> i64
    %m2 = llvm.call @stt_refcheck(%st, %nx) : (!llvm.ptr, !llvm.ptr) -> i64
    %b1 = arith.cmpi eq, %de, %c0 : i64
    %b2 = arith.cmpi eq, %ds, %c0 : i64
    %b3 = arith.cmpi eq, %rc, %c0 : i64
    %b4 = arith.cmpi eq, %m2, %c0 : i64
    %b12 = arith.andi %b1, %b2 : i1
    %b123 = arith.andi %b12, %b3 : i1
    %b = arith.andi %b123, %b4 : i1
    %c42 = arith.constant 42 : i64
    %e2 = llvm.call @t_expect(%e1, %b, %c42) : (i64, i1, i64) -> i64
    // The overwritten objects keep their new bytes after the sweep.
    %ce = scf.for %j = %c0 to %nj step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %i = arith.muli %j, %c100 : i64
      %q = arith.divui %i, %c4 : i64
      %id = arith.addi %q, %c1 : i64
      %sh:2 = func.call @shape(%i) : (i64) -> (i64, i64)
      %rd = llvm.call @obj_read(%st, %id, %c0, %buf, %sh#0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %seed = arith.addi %i, %mil : i64
      %k = llvm.call @stt_check(%buf, %c0, %sh#0, %seed, %sh#1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %o1 = arith.cmpi eq, %rd, %sh#0 : i64
      %o2 = arith.cmpi eq, %k, %c0 : i64
      %o = arith.andi %o1, %o2 : i1
      %c43 = arith.constant 43 : i64
      %e = llvm.call @t_expect(%err, %o, %c43) : (i64, i1, i64) -> i64
      scf.yield %e : i64
    }
    %okce = arith.cmpi eq, %ce, %c0 : i64
    %e3 = arith.select %okce, %e2, %ce : i64
    %all = arith.cmpi eq, %e3, %c0 : i64
    scf.if %all {
      %ms = llvm.mlir.addressof @m_snaps2 : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      %g1 = arith.addi %res#1, %c1 : i64
      llvm.call @putu64(%g1) : (i64) -> ()
      %mr = llvm.mlir.addressof @m_refsok : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    }
    return %e3 : i64
  }
  func.func private @recovery_phase1(%dev: !llvm.ptr, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c1000 = arith.constant 1000 : i64
    %c999 = arith.constant 999 : i64
    %maxsz = arith.constant 210000 : i64
    %f = llvm.call @store_format(%dev, %c4, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %fok = arith.cmpi eq, %f, %c0 : i64
    %r = scf.if %fok -> (i64) {
      %m = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %mok = arith.cmpi eq, %m, %c0 : i64
      %r2 = scf.if %mok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %buf = llvm.call @alloc(%maxsz) : (i64) -> !llvm.ptr
        %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %ok = arith.cmpi eq, %err, %c0 : i64
          %e2 = scf.if %ok -> (i64) {
            %sh:2 = func.call @shape(%i) : (i64) -> (i64, i64)
            llvm.call @stt_fill(%buf, %c0, %sh#0, %i, %sh#1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
            %shard = arith.remui %i, %c4 : i64
            %id = llvm.call @obj_create(%st, %shard, %buf, %sh#0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %q = arith.divui %i, %c4 : i64
            %seq = arith.addi %q, %c1 : i64
            %hi = arith.shli %shard, %c56 : i64
            %want = arith.ori %hi, %seq : i64
            %okid = arith.cmpi eq, %id, %want : i64
            %p = llvm.call @coll_put(%st, %c0, %c1, %i, %id) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            %okp = arith.cmpi sge, %p, %c0 : i64
            %m1000 = arith.remui %i, %c1000 : i64
            %tick = arith.cmpi eq, %m1000, %c999 : i64
            %sy = scf.if %tick -> (i64) {
              %x = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %c0 : i64
            }
            %oksy = arith.cmpi eq, %sy, %c0 : i64
            %e3 = llvm.call @t_expect(%c0, %okid, %c2) : (i64, i1, i64) -> i64
            %e4 = llvm.call @t_expect(%e3, %okp, %c3) : (i64, i1, i64) -> i64
            %e5 = llvm.call @t_expect(%e4, %oksy, %c4) : (i64, i1, i64) -> i64
            scf.yield %e5 : i64
          } else {
            scf.yield %err : i64
          }
          scf.yield %e2 : i64
        }
        %se = func.call @snapshots_take(%st, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %ok0 = arith.cmpi eq, %e, %c0 : i64
        %e1 = arith.select %ok0, %se, %e : i64
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %ml = llvm.mlir.addressof @m_logical : !llvm.ptr
        %c7s = arith.constant 7 : i64
        %lg = llvm.call @store_stat(%st, %c7s) : (!llvm.ptr, i64) -> i64
        llvm.call @stt_say(%ml, %lg) : (!llvm.ptr, i64) -> ()
        %ms = llvm.mlir.addressof @m_stored : !llvm.ptr
        %sd = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
        llvm.call @stt_say(%ms, %sd) : (!llvm.ptr, i64) -> ()
        %t = arith.constant true
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        %oksy = arith.cmpi eq, %sy, %c0 : i64
        %oku = arith.cmpi eq, %u, %c0 : i64
        // Compression happened: fewer bytes stored than written.
        %okc = arith.cmpi ult, %sd, %lg : i64
        %c5 = arith.constant 5 : i64
        %c6 = arith.constant 6 : i64
        %e6 = llvm.call @t_expect(%e1, %oksy, %c5) : (i64, i1, i64) -> i64
        %e7 = llvm.call @t_expect(%e6, %oku, %c6) : (i64, i1, i64) -> i64
        %e8 = llvm.call @t_expect(%e7, %okc, %c7) : (i64, i1, i64) -> i64
        %ok8 = arith.cmpi eq, %e8, %c0 : i64
        scf.if %ok8 {
          %mp = llvm.mlir.addressof @m_p1 : !llvm.ptr
          llvm.call @stt_say(%mp, %n) : (!llvm.ptr, i64) -> ()
          %ms1 = llvm.mlir.addressof @m_snaps1 : !llvm.ptr
          %c101 = arith.constant 101 : i64
          llvm.call @stt_say(%ms1, %c101) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %e8 : i64
      } else {
        scf.yield %c8 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }
  func.func private @recovery_phase2(%st: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c56 = arith.constant 56 : i64
    %maxsz = arith.constant 210000 : i64
    %buf = llvm.call @alloc(%maxsz) : (i64) -> !llvm.ptr
    %objs = llvm.call @store_objects(%st) : (!llvm.ptr) -> i64
    %okn = arith.cmpi eq, %objs, %n : i64
    %c10 = arith.constant 10 : i64
    %e0 = llvm.call @t_expect(%c0, %okn, %c10) : (i64, i1, i64) -> i64
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %e0, %good = %c0) -> (i64, i64) : i64 {
      %sh:2 = func.call @shape(%i) : (i64) -> (i64, i64)
      %shard = arith.remui %i, %c4 : i64
      %q = arith.divui %i, %c4 : i64
      %seq = arith.addi %q, %c1 : i64
      %hi = arith.shli %shard, %c56 : i64
      %want = arith.ori %hi, %seq : i64
      %id = llvm.call @coll_get(%st, %c0, %c1, %i) : (!llvm.ptr, i64, i64, i64) -> i64
      %okid = arith.cmpi eq, %id, %want : i64
      %sz = llvm.call @obj_size(%st, %want) : (!llvm.ptr, i64) -> i64
      %oksz = arith.cmpi eq, %sz, %sh#0 : i64
      %rd = llvm.call @obj_read(%st, %want, %c0, %buf, %sh#0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %okrd = arith.cmpi eq, %rd, %sh#0 : i64
      %c100 = arith.constant 100 : i64
      %mil = arith.constant 1000000 : i64
      %i100 = arith.remui %i, %c100 : i64
      %over = arith.cmpi eq, %i100, %c0 : i64
      %newseed = arith.addi %i, %mil : i64
      %seed = arith.select %over, %newseed, %i : i64
      %ck = llvm.call @stt_check(%buf, %c0, %sh#0, %seed, %sh#1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %okck = arith.cmpi eq, %ck, %c0 : i64
      %a = arith.andi %okid, %oksz : i1
      %b = arith.andi %okrd, %okck : i1
      %ok = arith.andi %a, %b : i1
      scf.if %ok {
      } else {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %i) : (!llvm.ptr, i64) -> ()
      }
      %c11 = arith.constant 11 : i64
      %e = llvm.call @t_expect(%err, %ok, %c11) : (i64, i1, i64) -> i64
      %g1 = arith.addi %good, %c1 : i64
      %g = arith.select %ok, %g1, %good : i64
      scf.yield %e, %g : i64, i64
    }
    %mp = llvm.mlir.addressof @m_p2 : !llvm.ptr
    llvm.call @stt_say(%mp, %res#1) : (!llvm.ptr, i64) -> ()
    %sv = func.call @snapshots_verify(%st, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %okr = arith.cmpi eq, %res#0, %c0 : i64
    %r = arith.select %okr, %sv, %res#0 : i64
    return %r : i64
  }
  func.func @test_store_recovery() -> i64 attributes {test.cases = "store-recovery", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 10000 : i64
    %enoent = arith.constant -2 : i64
    %s = llvm.mlir.addressof @s_recov : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_norecov : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %m = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %blank = arith.cmpi eq, %m, %enoent : i64
      %r2 = scf.if %blank -> (i64) {
        %x = func.call @recovery_phase1(%dev, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %x = func.call @recovery_phase2(%st, %n) : (!llvm.ptr, i64) -> i64
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
          scf.yield %x : i64
        } else {
          %c20 = arith.constant 20 : i64
          scf.yield %c20 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ---- crash loop ---------------------------------------------------------------
  func.func private @csize(%id: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %c30000 = arith.constant 30000 : i64
    %h = llvm.call @mix64(%id) : (i64) -> i64
    %m = arith.remui %h, %c30000 : i64
    %s = arith.addi %m, %c64 : i64
    return %s : i64
  }
  func.func private @cfill(%buf: !llvm.ptr, %id: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c131 = arith.constant 131 : i64
    %size = func.call @csize(%id) : (i64) -> i64
    layout.store %v, %buf, @rt_payload::@version : i64, !llvm.ptr
    layout.store %id, %buf, @rt_payload::@id : i64, !llvm.ptr
    %p = llvm.getelementptr %buf[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rest = arith.subi %size, %c16 : i64
    %i131 = arith.muli %id, %c131 : i64
    %seed = arith.addi %i131, %v : i64
    %kind = arith.remui %id, %c3 : i64
    llvm.call @stt_fill(%p, %c0, %rest, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return %size : i64
  }
  // The complete version an object holds, or -1.
  func.func private @cversion(%st: !llvm.ptr, %id: i64, %buf: !llvm.ptr) -> i64 {
    %cm1 = arith.constant -1 : i64
    %r = func.call @cversion_of(%st, %id, %cm1, %buf) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  // The complete version object id holds, read live (snap = -1) or from an
  // object snapshot of it; -1 when torn or wrong, -2 when the snapshot is
  // gone.
  func.func private @cversion_of(%st: !llvm.ptr, %id: i64, %snap: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c131 = arith.constant 131 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %size = func.call @csize(%id) : (i64) -> i64
    %live = arith.cmpi eq, %snap, %cm1 : i64
    %szrd:2 = scf.if %live -> (i64, i64) {
      %a = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
      %b = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %a, %b : i64, i64
    } else {
      %a = llvm.call @obj_snapshot_size(%st, %snap) : (!llvm.ptr, i64) -> i64
      %b = llvm.call @obj_snapshot_read(%st, %snap, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %a, %b : i64, i64
    }
    %sz = arith.addi %szrd#0, %c0 : i64
    %rd = arith.addi %szrd#1, %c0 : i64
    %ok0 = arith.cmpi eq, %sz, %size : i64
    %ok1 = arith.cmpi eq, %rd, %size : i64
    %ok = arith.andi %ok0, %ok1 : i1
    %gone0 = arith.cmpi eq, %sz, %enoent : i64
    %t = arith.constant true
    %notlive = arith.xori %live, %t : i1
    %gone = arith.andi %gone0, %notlive : i1
    %r0 = scf.if %ok -> (i64) {
      %v = layout.load %buf, @rt_payload::@version : !llvm.ptr -> i64
      %hid = layout.load %buf, @rt_payload::@id : !llvm.ptr -> i64
      %p = llvm.getelementptr %buf[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rest = arith.subi %size, %c16 : i64
      %i131 = arith.muli %id, %c131 : i64
      %seed = arith.addi %i131, %v : i64
      %kind = arith.remui %id, %c3 : i64
      %ck = llvm.call @stt_check(%p, %c0, %rest, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %g0 = arith.cmpi eq, %ck, %c0 : i64
      %g1 = arith.cmpi eq, %hid, %id : i64
      %g = arith.andi %g0, %g1 : i1
      %x = arith.select %g, %v, %cm1 : i64
      scf.yield %x : i64
    } else {
      scf.yield %cm1 : i64
    }
    %r = arith.select %gone, %enoent, %r0 : i64
    return %r : i64
  }
  func.func private @say_ack(%id: i64, %v: i64) {
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %m = llvm.mlir.addressof @m_ack : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%id) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }
  func.func private @say_snap(%msg: !llvm.ptr, %snap: i64, %id: i64, %v: i64, %full: i1) {
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    llvm.call @putu64(%snap) : (i64) -> ()
    scf.if %full {
      llvm.call @putc(%sp) : (i8) -> ()
      llvm.call @putu64(%id) : (i64) -> ()
      llvm.call @putc(%sp) : (i8) -> ()
      llvm.call @putu64(%v) : (i64) -> ()
    }
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }
  // Snapshot operations of the writer on its table of up to 1024 live
  // snapshots {snap, id, version} (24 B each).  op 7 snapshots object
  // (id, v); op 8 deletes a random entry.  Returns (snapshot count, error).
  func.func private @crash_snap_op(%st: !llvm.ptr, %stab: !llvm.ptr, %ns: i64, %take: i1, %id: i64, %v: i64, %r: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %c1024 = arith.constant 1024 : i64
    %ssz = layout.size @rt_snap
    %res:2 = scf.if %take -> (i64, i64) {
      %full = arith.cmpi uge, %ns, %c1024 : i64
      %x:2 = scf.if %full -> (i64, i64) {
        scf.yield %ns, %c0 : i64, i64
      } else {
        %snap = llvm.call @obj_snapshot(%st, %id) : (!llvm.ptr, i64) -> i64
        %shard = arith.shrui %id, %c56 : i64
        %cm = data.cow_commit %st, %shard
        %oks = arith.cmpi sgt, %snap, %c0 : i64
        %okc = arith.cmpi eq, %cm, %c0 : i64
        %ok = arith.andi %oks, %okc : i1
        %y:2 = scf.if %ok -> (i64, i64) {
          %m = llvm.mlir.addressof @m_snap : !llvm.ptr
          %t = arith.constant true
          func.call @say_snap(%m, %snap, %id, %v, %t) : (!llvm.ptr, i64, i64, i64, i1) -> ()
          %e = func.call @rt_at(%stab, %ns, %ssz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          layout.store %snap, %e, @rt_snap::@snap : i64, !llvm.ptr
          layout.store %id, %e, @rt_snap::@id : i64, !llvm.ptr
          layout.store %v, %e, @rt_snap::@version : i64, !llvm.ptr
          %ns1 = arith.addi %ns, %c1 : i64
          scf.yield %ns1, %c0 : i64, i64
        } else {
          %c6e = arith.constant 6 : i64
          scf.yield %ns, %c6e : i64, i64
        }
        scf.yield %y#0, %y#1 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      %rs = arith.shrui %r, %c40 : i64
      %k = arith.remui %rs, %ns : i64
      %ek = func.call @rt_at(%stab, %k, %ssz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %snap = layout.load %ek, @rt_snap::@snap : !llvm.ptr -> i64
      %m0 = llvm.mlir.addressof @m_snapdrop : !llvm.ptr
      %f = arith.constant false
      func.call @say_snap(%m0, %snap, %c0, %c0, %f) : (!llvm.ptr, i64, i64, i64, i1) -> ()
      %d = llvm.call @obj_snapshot_delete(%st, %snap) : (!llvm.ptr, i64) -> i64
      %shard = arith.shrui %snap, %c56 : i64
      %cm = data.cow_commit %st, %shard
      %okd = arith.cmpi eq, %d, %c0 : i64
      %okc = arith.cmpi eq, %cm, %c0 : i64
      %ok = arith.andi %okd, %okc : i1
      %y:2 = scf.if %ok -> (i64, i64) {
        %m1 = llvm.mlir.addressof @m_snapdel : !llvm.ptr
        func.call @say_snap(%m1, %snap, %c0, %c0, %f) : (!llvm.ptr, i64, i64, i64, i1) -> ()
        // The last entry takes the deleted one's place.
        %last = arith.subi %ns, %c1 : i64
        %el = func.call @rt_at(%stab, %last, %ssz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %mv = llvm.call @memcpy(%ek, %el, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %last, %c0 : i64, i64
      } else {
        %c7e = arith.constant 7 : i64
        scf.yield %ns, %c7e : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    }
    return %res#0, %res#1 : i64, i64
  }
  // ---- transaction groups -------------------------------------------------------
  // A group is three objects on shards 0..2 that only transactions write,
  // all to the same version, plus that version in a collection of shard 3:
  // after any crash the four must agree (two-phase commit over four
  // shards).  Collections of shard 3: 10 {0 -> group count}, 11/12/13
  // {k -> the object on shard 0/1/2}, 14 {k -> version}.
  // New group at version 1 (ids into gids); its index | -1.
  func.func private @group_new(%st: !llvm.ptr, %buf: !llvm.ptr, %gids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c14 = arith.constant 14 : i64
    %cm1 = arith.constant -1 : i64
    %made = scf.for %i = %c0 to %c3 step %c1 iter_args(%ok = %c0) -> (i64) : i64 {
      %id = llvm.call @obj_create(%st, %i, %buf, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %size = func.call @cfill(%buf, %id, %c1) : (!llvm.ptr, i64, i64) -> i64
      %w = llvm.call @obj_write(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %cm = data.cow_commit %st, %i
      %gp = llvm.getelementptr %gids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %gp : i64, !llvm.ptr
      %okid = arith.cmpi sge, %id, %c0 : i64
      %okw = arith.cmpi eq, %w, %size : i64
      %okc = arith.cmpi eq, %cm, %c0 : i64
      %a = arith.andi %okid, %okw : i1
      %b = arith.andi %a, %okc : i1
      %x = arith.select %b, %ok, %cm1 : i64
      scf.yield %x : i64
    }
    %g0 = llvm.call @coll_get(%st, %c3, %c10, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %enoent = arith.constant -2 : i64
    %none = arith.cmpi eq, %g0, %enoent : i64
    %g = arith.select %none, %c0, %g0 : i64
    %gok = arith.cmpi sge, %g, %c0 : i64
    %madeok = arith.cmpi eq, %made, %c0 : i64
    %go = arith.andi %gok, %madeok : i1
    %r = scf.if %go -> (i64) {
      %tx = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
      %g1 = arith.addi %g, %c1 : i64
      %p0 = llvm.call @txn_coll_put(%tx, %c3, %c10, %c0, %g1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.for %i = %c0 to %c3 step %c1 : i64 {
        %coll = arith.addi %c11, %i : i64
        %gp = llvm.getelementptr %gids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %gp : !llvm.ptr -> i64
        %p = llvm.call @txn_coll_put(%tx, %c3, %coll, %g, %id) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      }
      %pv = llvm.call @txn_coll_put(%tx, %c3, %c14, %g, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %cm = llvm.call @txn_commit(%tx) : (!llvm.ptr) -> i64
      %okc = arith.cmpi eq, %cm, %c0 : i64
      scf.if %okc {
        scf.for %i = %c0 to %c3 step %c1 : i64 {
          %gp = llvm.getelementptr %gids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %id = llvm.load %gp : !llvm.ptr -> i64
          func.call @say_ack(%id, %c1) : (i64, i64) -> ()
        }
      }
      %x = arith.select %okc, %g, %cm1 : i64
      scf.yield %x : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
  // Group k to version v in one transaction; acknowledged objects are
  // printed.  0 | 12.
  func.func private @group_write(%st: !llvm.ptr, %buf: !llvm.ptr, %gids: !llvm.ptr, %k: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %tx = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %gp = llvm.getelementptr %gids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %gp : !llvm.ptr -> i64
      %size = func.call @cfill(%buf, %id, %v) : (!llvm.ptr, i64, i64) -> i64
      %w = llvm.call @txn_write(%tx, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    }
    %pv = llvm.call @txn_coll_put(%tx, %c3, %c14, %k, %v) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %cm = llvm.call @txn_commit(%tx) : (!llvm.ptr) -> i64
    %okc = arith.cmpi eq, %cm, %c0 : i64
    scf.if %okc {
      scf.for %i = %c0 to %c3 step %c1 : i64 {
        %gp = llvm.getelementptr %gids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %gp : !llvm.ptr -> i64
        func.call @say_ack(%id, %v) : (i64, i64) -> ()
      }
    }
    %r = arith.select %okc, %c0, %c12 : i64
    return %r : i64
  }
  // Verifier: (groups found, groups whose objects and version disagree).
  func.func private @groups_check(%st: !llvm.ptr, %buf: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c14 = arith.constant 14 : i64
    %enoent = arith.constant -2 : i64
    %g0 = llvm.call @coll_get(%st, %c3, %c10, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %none = arith.cmpi eq, %g0, %enoent : i64
    %g = arith.select %none, %c0, %g0 : i64
    %gbad = arith.cmpi slt, %g, %c0 : i64
    %n = arith.select %gbad, %c0, %g : i64
    %bad0 = arith.extui %gbad : i1 to i64
    %bad = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %bad0) -> (i64) : i64 {
      %v = llvm.call @coll_get(%st, %c3, %c14, %k) : (!llvm.ptr, i64, i64, i64) -> i64
      %v1 = arith.cmpi sge, %v, %c1 : i64
      %all = scf.for %i = %c0 to %c3 step %c1 iter_args(%ok = %v1) -> (i1) : i64 {
        %coll = arith.addi %c11, %i : i64
        %id = llvm.call @coll_get(%st, %c3, %coll, %k) : (!llvm.ptr, i64, i64, i64) -> i64
        %have = func.call @cversion(%st, %id, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %same = arith.cmpi eq, %have, %v : i64
        %ok2 = arith.andi %ok, %same : i1
        scf.yield %ok2 : i1
      }
      %t = arith.constant true
      %nok = arith.xori %all, %t : i1
      scf.if %nok {
        %mb = llvm.mlir.addressof @m_badgroup : !llvm.ptr
        llvm.call @stt_say(%mb, %k) : (!llvm.ptr, i64) -> ()
      }
      %x = arith.extui %nok : i1 to i64
      %acc2 = arith.addi %acc, %x : i64
      scf.yield %acc2 : i64
    }
    return %n, %bad : i64, i64
  }
  // Writer: 30 s of creates, rewrites, two-shard transactions, writes of
  // its transaction group and object snapshots.  The ids and versions it made live in a table of up to 4096
  // {id, version}, its snapshots in a table of up to 1024.
  func.func private @crash_writer(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %c65536 = arith.constant 65536 : i64
    %limit = arith.constant 30000000000 : i64
    // The folder directories of the cross-shard renames
    // (names_shard_test.mlir), complete before the start marker.
    %ns0 = llvm.call @stn_crash_setup(%st) : (!llvm.ptr) -> i64
    %ms = llvm.mlir.addressof @m_start : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    %tab = llvm.call @alloc_zeroed(%c65536) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %buf2 = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %empty = llvm.call @alloc(%c16) : (i64) -> !llvm.ptr
    %stabsz = arith.constant 24576 : i64
    %stab = llvm.call @alloc(%stabsz) : (i64) -> !llvm.ptr
    %gids = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %gk = func.call @group_new(%st, %buf, %gids) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %gvp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c1, %gvp : i64, !llvm.ptr
    %gok0 = arith.cmpi sge, %gk, %c0 : i64
    %nsok = arith.cmpi eq, %ns0, %c0 : i64
    %gok = arith.andi %gok0, %nsok : i1
    %c11e = arith.constant 11 : i64
    %err0 = arith.select %gok, %c0, %c11e : i64
    %res:4 = scf.while (%it = %c0, %n = %c0, %err = %err0, %ns = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %more = arith.cmpi ult, %el, %limit : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %it, %n, %err, %ns : i64, i64, i64, i64
    } do {
    ^bb0(%it2: i64, %n2: i64, %e2: i64, %ns2: i64):
      %salt = arith.constant 7777 : i64
      %x = arith.addi %it2, %salt : i64
      %r = llvm.call @mix64(%x) : (i64) -> i64
      %op = arith.remui %r, %c10 : i64
      %shard = arith.remui %r, %c4 : i64
      %have = arith.cmpi uge, %n2, %c2 : i64
      %c6 = arith.constant 6 : i64
      %wantnew = arith.cmpi ult, %op, %c6 : i64
      %full = arith.cmpi uge, %n2, %c4096 : i64
      %t = arith.constant true
      %notfull = arith.xori %full, %t : i1
      %fewer = arith.xori %have, %t : i1
      %create0 = arith.ori %wantnew, %fewer : i1
      %create = arith.andi %create0, %notfull : i1
      %step:3 = scf.if %create -> (i64, i64, i64) {
        // New object: id first (empty), then version 1, then commit.
        %id = llvm.call @obj_create(%st, %shard, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %idok = arith.cmpi sge, %id, %c0 : i64
        %rr:2 = scf.if %idok -> (i64, i64) {
          %size = func.call @cfill(%buf, %id, %c1) : (!llvm.ptr, i64, i64) -> i64
          %w = llvm.call @obj_write(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %cm = data.cow_commit %st, %shard
          %okw = arith.cmpi eq, %w, %size : i64
          %okc = arith.cmpi eq, %cm, %c0 : i64
          %okall = arith.andi %okw, %okc : i1
          scf.if %okall {
            func.call @say_ack(%id, %c1) : (i64, i64) -> ()
          }
          %asz = layout.size @rt_ack
          %te = func.call @rt_at(%tab, %n2, %asz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          layout.store %id, %te, @rt_ack::@id : i64, !llvm.ptr
          layout.store %c1, %te, @rt_ack::@version : i64, !llvm.ptr
          %n3 = arith.addi %n2, %c1 : i64
          %c3e = arith.constant 3 : i64
          %e3 = arith.select %okall, %c0, %c3e : i64
          scf.yield %n3, %e3 : i64, i64
        } else {
          %c2e = arith.constant 2 : i64
          scf.yield %n2, %c2e : i64, i64
        }
        scf.yield %rr#0, %rr#1, %ns2 : i64, i64, i64
      } else {
        %c8s = arith.constant 8 : i64
        %rs = arith.shrui %r, %c8s : i64
        %ia = arith.remui %rs, %n2 : i64
        %c24s = arith.constant 24 : i64
        %rs2 = arith.shrui %r, %c24s : i64
        %ib = arith.remui %rs2, %n2 : i64
        %asz = layout.size @rt_ack
        %ea = func.call @rt_at(%tab, %ia, %asz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %eb = func.call @rt_at(%tab, %ib, %asz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %ida = layout.load %ea, @rt_ack::@id : !llvm.ptr -> i64
        %idb = layout.load %eb, @rt_ack::@id : !llvm.ptr -> i64
        %va = layout.load %ea, @rt_ack::@version : !llvm.ptr -> i64
        %vb = layout.load %eb, @rt_ack::@version : !llvm.ptr -> i64
        %va1 = arith.addi %va, %c1 : i64
        %vb1 = arith.addi %vb, %c1 : i64
        %c56 = arith.constant 56 : i64
        %sa = arith.shrui %ida, %c56 : i64
        %sb = arith.shrui %idb, %c56 : i64
        %c9 = arith.constant 9 : i64
        %istxn0 = arith.cmpi eq, %op, %c9 : i64
        %diff = arith.cmpi ne, %sa, %sb : i64
        %c16g = arith.constant 16 : i64
        %rg = arith.shrui %r, %c16g : i64
        %rg1 = arith.andi %rg, %c1 : i64
        %grp = arith.cmpi eq, %rg1, %c1 : i64
        %isgroup = arith.andi %istxn0, %grp : i1
        %pair = arith.andi %istxn0, %diff : i1
        %t1g = arith.constant true
        %notgroup = arith.xori %isgroup, %t1g : i1
        %istxn = arith.andi %pair, %notgroup : i1
        %c7o = arith.constant 7 : i64
        %c8o = arith.constant 8 : i64
        %issnap = arith.cmpi eq, %op, %c7o : i64
        %isdel0 = arith.cmpi eq, %op, %c8o : i64
        %hassnap = arith.cmpi ugt, %ns2, %c0 : i64
        %isdel = arith.andi %isdel0, %hassnap : i1
        %snapop = arith.ori %issnap, %isdel : i1
        %sres:2 = scf.if %snapop -> (i64, i64) {
          %so:2 = func.call @crash_snap_op(%st, %stab, %ns2, %issnap, %ida, %va, %r) : (!llvm.ptr, !llvm.ptr, i64, i1, i64, i64, i64) -> (i64, i64)
          scf.yield %so#1, %so#0 : i64, i64
        } else {
          %rr0 = scf.if %isgroup -> (i64) {
            %gv = llvm.load %gvp : !llvm.ptr -> i64
            %gv1 = arith.addi %gv, %c1 : i64
            %gw = func.call @group_write(%st, %buf, %gids, %gk, %gv1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
            llvm.store %gv1, %gvp : i64, !llvm.ptr
            scf.yield %gw : i64
          } else {
          %rr = scf.if %istxn -> (i64) {
            // Two objects on different shards, atomically.
            %tx = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
            %sza = func.call @cfill(%buf, %ida, %va1) : (!llvm.ptr, i64, i64) -> i64
            %w1 = llvm.call @txn_write(%tx, %ida, %c0, %buf, %sza) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %szb = func.call @cfill(%buf2, %idb, %vb1) : (!llvm.ptr, i64, i64) -> i64
            %w2 = llvm.call @txn_write(%tx, %idb, %c0, %buf2, %szb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %cm = llvm.call @txn_commit(%tx) : (!llvm.ptr) -> i64
            %okc = arith.cmpi eq, %cm, %c0 : i64
            scf.if %okc {
              func.call @say_ack(%ida, %va1) : (i64, i64) -> ()
              func.call @say_ack(%idb, %vb1) : (i64, i64) -> ()
              layout.store %va1, %ea, @rt_ack::@version : i64, !llvm.ptr
              layout.store %vb1, %eb, @rt_ack::@version : i64, !llvm.ptr
            }
            %c4e = arith.constant 4 : i64
            %e3 = arith.select %okc, %c0, %c4e : i64
            scf.yield %e3 : i64
          } else {
            %sza = func.call @cfill(%buf, %ida, %va1) : (!llvm.ptr, i64, i64) -> i64
            %w = llvm.call @obj_write(%st, %ida, %c0, %buf, %sza) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %cm = data.cow_commit %st, %sa
            %okw = arith.cmpi eq, %w, %sza : i64
            %okc = arith.cmpi eq, %cm, %c0 : i64
            %okall = arith.andi %okw, %okc : i1
            scf.if %okall {
              func.call @say_ack(%ida, %va1) : (i64, i64) -> ()
              layout.store %va1, %ea, @rt_ack::@version : i64, !llvm.ptr
            }
            %c5e = arith.constant 5 : i64
            %e3 = arith.select %okall, %c0, %c5e : i64
            scf.yield %e3 : i64
          }
          scf.yield %rr : i64
          }
          scf.yield %rr0, %ns2 : i64, i64
        }
        scf.yield %n2, %sres#0, %sres#1 : i64, i64, i64
      }
      // Every other iteration moves a name between the two directories
      // (a two-phase commit across their shards).
      %odd = arith.andi %it2, %c1 : i64
      %even = arith.cmpi eq, %odd, %c0 : i64
      %stepok = arith.cmpi eq, %step#1, %c0 : i64
      %mv = arith.andi %even, %stepok : i1
      %e4 = scf.if %mv -> (i64) {
        %half = arith.shrui %it2, %c1 : i64
        %rn = llvm.call @stn_crash_step(%st, %half) : (!llvm.ptr, i64) -> i64
        %rnok = arith.cmpi eq, %rn, %c0 : i64
        %c12e = arith.constant 12 : i64
        %e5 = arith.select %rnok, %c0, %c12e : i64
        scf.yield %e5 : i64
      } else {
        scf.yield %step#1 : i64
      }
      %it3 = arith.addi %it2, %c1 : i64
      scf.yield %it3, %step#0, %e4, %step#2 : i64, i64, i64, i64
    }
    %mw = llvm.mlir.addressof @m_writes : !llvm.ptr
    llvm.call @stt_say(%mw, %res#0) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%tab) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%buf2) : (!llvm.ptr) -> ()
    llvm.call @free(%empty) : (!llvm.ptr) -> ()
    llvm.call @free(%stab) : (!llvm.ptr) -> ()
    return %res#2 : i64
  }
  // Snapshot records {snap, id, version, state} (32 B) at tab + off: the
  // number of mismatches (state 0 must hold the version, 1 the version or
  // nothing, 2 nothing).
  func.func private @snaps_check(%st: !llvm.ptr, %tab: !llvm.ptr, %off: i64, %ns: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %gone = arith.constant -2 : i64
    %bad = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %base = llvm.getelementptr %tab[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %csz = layout.size @rt_snapck
      %e = func.call @rt_at(%base, %i, %csz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %snap = layout.load %e, @rt_snapck::@snap : !llvm.ptr -> i64
      %id = layout.load %e, @rt_snapck::@id : !llvm.ptr -> i64
      %want = layout.load %e, @rt_snapck::@version : !llvm.ptr -> i64
      %state = layout.load %e, @rt_snapck::@state : !llvm.ptr -> i64
      %v = func.call @cversion_of(%st, %id, %snap, %buf) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %isv = arith.cmpi eq, %v, %want : i64
      %isg = arith.cmpi eq, %v, %gone : i64
      %either = arith.ori %isv, %isg : i1
      %k0 = arith.cmpi eq, %state, %c0 : i64
      %k1 = arith.cmpi eq, %state, %c1 : i64
      %ok12 = arith.select %k1, %either, %isg : i1
      %ok = arith.select %k0, %isv, %ok12 : i1
      scf.if %ok {
      } else {
        %mb = llvm.mlir.addressof @m_badsnap : !llvm.ptr
        llvm.call @stt_say(%mb, %snap) : (!llvm.ptr, i64) -> ()
      }
      %t = arith.constant true
      %nok = arith.xori %ok, %t : i1
      %x = arith.extui %nok : i1 to i64
      %acc2 = arith.addi %acc, %x : i64
      scf.yield %acc2 : i64
    }
    return %bad : i64
  }
  // Extent refcounts against the trees (0 when consistent).
  func.func private @refs_say(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %m = llvm.call @stt_refcheck(%st, %nx) : (!llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %m, %c0 : i64
    scf.if %bad {
      %mb = llvm.mlir.addressof @m_badrefs : !llvm.ptr
      llvm.call @stt_say(%mb, %m) : (!llvm.ptr, i64) -> ()
    }
    return %m : i64
  }
  // Verifier: every acknowledged {id, version} and snapshot record from the
  // acks disk; refcounts before and after a sweep.
  func.func private @crash_verify(%st: !llvm.ptr, %acks: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c511 = arith.constant 511 : i64
    %cm512 = arith.constant -512 : i64
    %c512 = arith.constant 512 : i64
    %c65536 = arith.constant 65536 : i64
    %hdr = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %h = llvm.call @blk_dev_rw(%acks, %c0, %c0, %hdr, %c512) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %n = layout.load %hdr, @rt_acks::@n : !llvm.ptr -> i64
    %ns = layout.load %hdr, @rt_acks::@nsnaps : !llvm.ptr -> i64
    llvm.call @free(%hdr) : (!llvm.ptr) -> ()
    %asz = layout.size @rt_ack
    %hsz = layout.size @rt_acks
    %csz = layout.size @rt_snapck
    %pairs = arith.muli %n, %asz : i64
    %snapoff = arith.addi %pairs, %hsz : i64
    %snapb = arith.muli %ns, %csz : i64
    %bytes0 = arith.addi %snapoff, %snapb : i64
    %bu = arith.addi %bytes0, %c511 : i64
    %bytes = arith.andi %bu, %cm512 : i64
    %tab = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %rd = llvm.call @blk_dev_rw(%acks, %c0, %c0, %tab, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %buf = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %okrd = arith.cmpi sge, %rd, %c0 : i64
    %c2 = arith.constant 2 : i64
    %e0 = llvm.call @t_expect(%c0, %okrd, %c2) : (i64, i1, i64) -> i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %e0) -> (i64) : i64 {
      %recs = llvm.getelementptr %tab[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = func.call @rt_at(%recs, %i, %asz) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %id = layout.load %e, @rt_ack::@id : !llvm.ptr -> i64
      %want = layout.load %e, @rt_ack::@version : !llvm.ptr -> i64
      %v = func.call @cversion(%st, %id, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi sge, %v, %want : i64
      scf.if %ok {
      } else {
        %mb = llvm.mlir.addressof @m_badack : !llvm.ptr
        llvm.call @stt_say(%mb, %id) : (!llvm.ptr, i64) -> ()
      }
      %c3 = arith.constant 3 : i64
      %x = llvm.call @t_expect(%err, %ok, %c3) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    // Transaction groups: all or nothing.
    %grp:2 = func.call @groups_check(%st, %buf) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
    %grpok = arith.cmpi eq, %grp#1, %c0 : i64
    %c11 = arith.constant 11 : i64
    %eg = llvm.call @t_expect(%e, %grpok, %c11) : (i64, i1, i64) -> i64
    // Snapshots, refcounts; then a sweep and both again.
    %s1 = func.call @snaps_check(%st, %tab, %snapoff, %ns, %buf) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %f1 = func.call @refs_say(%st) : (!llvm.ptr) -> i64
    %rc = llvm.call @store_reclaim(%st) : (!llvm.ptr) -> i64
    %s2 = func.call @snaps_check(%st, %tab, %snapoff, %ns, %buf) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %f2 = func.call @refs_say(%st) : (!llvm.ptr) -> i64
    %g1 = arith.cmpi eq, %s1, %c0 : i64
    %g2 = arith.cmpi eq, %f1, %c0 : i64
    %g3 = arith.cmpi eq, %rc, %c0 : i64
    %g4 = arith.cmpi eq, %s2, %c0 : i64
    %g5 = arith.cmpi eq, %f2, %c0 : i64
    %g12 = arith.andi %g1, %g2 : i1
    %g123 = arith.andi %g12, %g3 : i1
    %g1234 = arith.andi %g123, %g4 : i1
    %g = arith.andi %g1234, %g5 : i1
    %c10 = arith.constant 10 : i64
    %e1n = llvm.call @t_expect(%eg, %g, %c10) : (i64, i1, i64) -> i64
    // Folder names moved across shards: each in exactly one directory.
    %nv = llvm.call @stn_crash_verify(%st) : (!llvm.ptr) -> i64
    %nvok = arith.cmpi sge, %nv, %c0 : i64
    %c12 = arith.constant 12 : i64
    %e2 = llvm.call @t_expect(%e1n, %nvok, %c12) : (i64, i1, i64) -> i64
    llvm.call @free(%tab) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %okall = arith.cmpi eq, %e2, %c0 : i64
    scf.if %okall {
      %mv = llvm.mlir.addressof @m_verified : !llvm.ptr
      llvm.call @puts(%mv) : (!llvm.ptr) -> ()
      llvm.call @putu64(%n) : (i64) -> ()
      %msn = llvm.mlir.addressof @m_snaps : !llvm.ptr
      llvm.call @puts(%msn) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ns) : (i64) -> ()
      %mgr = llvm.mlir.addressof @m_groups : !llvm.ptr
      llvm.call @stt_say(%mgr, %grp#0) : (!llvm.ptr, i64) -> ()
    }
    return %e2 : i64
  }
  func.func @test_store_crash() -> i64 attributes {test.cases = "store-crash"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = llvm.mlir.addressof @s_crash : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_nocrash : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %sa = llvm.mlir.addressof @s_acks : !llvm.ptr
      %acks = llvm.call @stt_disk(%sa) : (!llvm.ptr) -> !llvm.ptr
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %m = func.call @mount_or_format(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %mok = arith.cmpi eq, %m, %c0 : i64
      %r2 = scf.if %mok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %writer = llvm.icmp "eq" %acks, %z : !llvm.ptr
        %x = scf.if %writer -> (i64) {
          %w = func.call @crash_writer(%st) : (!llvm.ptr) -> i64
          scf.yield %w : i64
        } else {
          %v = func.call @crash_verify(%st, %acks) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        %t = arith.constant true
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        %oku = arith.cmpi eq, %u, %c0 : i64
        %c9 = arith.constant 9 : i64
        %y = llvm.call @t_expect(%x, %oku, %c9) : (i64, i1, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
