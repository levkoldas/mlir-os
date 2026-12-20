// Parallel background and scan paths of the store (spec §29.5) against the
// scratch disk "r0store" (tools/cases/store.sh); without it the tests
// skip.  Results equal the serial algorithm's; the benches print the time
// of each parallel operation (the serial reference is the same test built
// with the operation's grain at its whole range, which runs it in the
// caller: the cutoffs in guest/layout/store.mlir and tcol.mlir record both).
//
//   cdc_par        an object made of one 100 KiB random run repeated four
//                  times (7 chunks, so the copies sit at different chunk
//                  offsets): store_cdc_dedup plans all chunks in parallel
//                  and shares at least 96 KiB of the 300 KiB of copies,
//                  which needs the pieces a chunk of the same round
//                  created (no copy existed before the call); the object
//                  reads back, every extent's reference count is right,
//                  also after a remount; two
//                  queued objects on different shards with cold age 0 are
//                  both converted by st_cdc_maint (shard tasks)
//   cdc_par_bench  store_cdc_dedup of a 16-chunk object of that kind (one
//                  round of chunk tasks) against 16 one-chunk objects of
//                  the same kind deduplicated in turn (the serial cutoff),
//                  median of 3 rounds; the shared bytes of the first
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("cdcpar test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("cdcpar test: failed check \00")
  llvm.mlir.global internal constant @m_cdc("store cdc par: chunks 16 serial_us \00")
  llvm.mlir.global internal constant @m_par(" par_us \00")
  llvm.mlir.global internal constant @m_sp(" speedup_x100 \00")
  llvm.mlir.global internal constant @m_sh(" shared \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_refcheck(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_set_cold_age(!llvm.ptr, i64)
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_cdc_mark(!llvm.ptr, i64) -> i64
  llvm.func @store_cdc_dedup(!llvm.ptr, i64) -> i64
  llvm.func @st_cdc_maint(!llvm.ptr)
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  // ---- helpers -------------------------------------------------------------
  // A fresh store of `shards` on the scratch disk in *out: 0 | 1 (no disk) |
  // err.
  func.func private @pm_open(%shards: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c1 : i64
    } else {
      %f = llvm.call @stt_fresh(%dev, %shards, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }
  func.func private @pm_skip() -> i64 {
    %why = llvm.mlir.addressof @m_none : !llvm.ptr
    %r = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %r : i64
  }
  func.func private @pm_done(%st: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
    %bad = arith.cmpi ne, %code, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%m, %code) : (!llvm.ptr, i64) -> ()
    }
    return %code : i64
  }
  // Drops every chunk of the mount from the chunk cache.
  func.func private @pm_drop(%st: !llvm.ptr) {
    %c52 = arith.constant 52 : i64
    %mask = arith.constant -4503599627370496 : i64
    %mid = layout.load %st, @store::@mount_id : !llvm.ptr -> i64
    %pre = arith.shli %mid, %c52 : i64
    %d = llvm.call @cache_drop_prefix(%mask, %pre) : (i64, i64) -> i64
    return
  }
  // ---- cdc -----------------------------------------------------------------
  // `copies` copies of a 100 KiB random run (seed) in a fresh buffer.
  func.func private @rep_buf(%seed: i64, %copies: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %run = arith.constant 102400 : i64
    %n = arith.muli %run, %copies : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %run, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    scf.for %i = %c1 to %copies step %c1 : i64 {
      %o = arith.muli %i, %run : i64
      %d = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%d, %buf, %run) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %buf : !llvm.ptr
  }
  // True when object id (read with an empty cache) equals exp[0, n).
  func.func private @same(%st: !llvm.ptr, %id: i64, %exp: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    func.call @pm_drop(%st) : (!llvm.ptr) -> ()
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %id, %c0, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %mc = llvm.call @memcmp(%buf, %exp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %a = arith.cmpi eq, %rd, %n : i64
    %b = arith.cmpi eq, %mc, %z32 : i32
    %r = arith.andi %a, %b : i1
    return %r : i1
  }
  // True when chunk c of object oid is a composite extent.
  func.func private @composite(%st: !llvm.ptr, %oid: i64, %c: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %sh = layout.load %st, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
    %to = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%to] : !llvm.ptr
    %vsz = layout.size @chunk_val
    %val = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %esz = layout.size @extent
    %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %k1 = arith.addi %c, %c1 : i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %g = llvm.call @bpt_get(%t, %oid, %k1, %live, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %base = layout.load %val, @chunk_val::@base : !llvm.ptr -> i64
    %x = llvm.call @st_ext_get(%sh, %base, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
    %km = layout.constant @EXT_CODEC_MASK
    %id = arith.andi %cc, %km : i64
    %kc = layout.constant @CODEC_COMPOSITE
    %c0 = arith.constant 0 : i64
    %e = arith.cmpi eq, %id, %kc : i64
    %f = arith.cmpi sgt, %x, %c0 : i64
    %r = arith.andi %e, %f : i1
    return %r : i1
  }
  func.func private @refs_ok(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bad = llvm.call @stt_refcheck(%st, %np) : (!llvm.ptr, !llvm.ptr) -> i64
    %r = arith.cmpi eq, %bad, %c0 : i64
    return %r : i1
  }
  func.func private @cdc_body(%st0: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c96k = arith.constant 98304 : i64
    %s80 = arith.constant 80 : i64
    %s81 = arith.constant 81 : i64
    %t = arith.constant true
    %n = arith.constant 409600 : i64
    %buf = func.call @rep_buf(%s80, %c4) : (i64, i64) -> !llvm.ptr
    %id = llvm.call @obj_create(%st0, %c0, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sh = llvm.call @store_cdc_dedup(%st0, %id) : (!llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi sge, %sh, %c96k : i64
    %a1 = llvm.call @t_expect(%c0, %ok1, %c2) : (i64, i1, i64) -> i64
    %rd = func.call @same(%st0, %id, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %rf = func.call @refs_ok(%st0) : (!llvm.ptr) -> i1
    %q = arith.andi %rd, %rf : i1
    %a2 = llvm.call @t_expect(%a1, %q, %c3) : (i64, i1, i64) -> i64
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %rd2 = func.call @same(%st, %id, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %rf2 = func.call @refs_ok(%st) : (!llvm.ptr) -> i1
    %rmok = arith.cmpi eq, %rm, %c0 : i64
    %q2a = arith.andi %rd2, %rf2 : i1
    %q2 = arith.andi %q2a, %rmok : i1
    %a3 = llvm.call @t_expect(%a2, %q2, %c4) : (i64, i1, i64) -> i64
    // st_cdc_maint: one queued object per shard.
    %buf2 = func.call @rep_buf(%s81, %c4) : (i64, i64) -> !llvm.ptr
    %d0 = llvm.call @obj_create(%st, %c0, %buf2, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d1 = llvm.call @obj_create(%st, %c1, %buf2, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m0 = llvm.call @obj_cdc_mark(%st, %d0) : (!llvm.ptr, i64) -> i64
    %m1 = llvm.call @obj_cdc_mark(%st, %d1) : (!llvm.ptr, i64) -> i64
    llvm.call @store_set_cold_age(%st, %c0) : (!llvm.ptr, i64) -> ()
    llvm.call @st_cdc_maint(%st) : (!llvm.ptr) -> ()
    %k0 = func.call @composite(%st, %d0, %c3) : (!llvm.ptr, i64, i64) -> i1
    %k1 = func.call @composite(%st, %d1, %c3) : (!llvm.ptr, i64, i64) -> i1
    %r0 = func.call @same(%st, %d0, %buf2, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %r1 = func.call @same(%st, %d1, %buf2, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %rf3 = func.call @refs_ok(%st) : (!llvm.ptr) -> i1
    %m01 = arith.ori %m0, %m1 : i64
    %mok = arith.cmpi eq, %m01, %c0 : i64
    %u0 = arith.andi %k0, %k1 : i1
    %u1 = arith.andi %r0, %r1 : i1
    %u2 = arith.andi %u0, %u1 : i1
    %u3 = arith.andi %u2, %rf3 : i1
    %u = arith.andi %u3, %mok : i1
    %a4 = llvm.call @t_expect(%a3, %u, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%buf2) : (!llvm.ptr) -> ()
    %r = func.call @pm_done(%st, %a4) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func @test_store_cdc_par() -> i64 attributes {test.cases = "store", test.timeout_ms = 240000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pm_open(%c2, %out) : (i64, !llvm.ptr) -> i64
    %none = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %none -> (i64) {
      %s = func.call @pm_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %y = func.call @cdc_body(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        %c9 = arith.constant 9 : i64
        scf.yield %c9 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  // One round: 1000 KiB of 10 copies of a 100 KiB run (seed) as one
  // 16-chunk object deduplicated by one call (a round of chunk tasks),
  // and the same bytes of another run (seed + 1) as 16 one-chunk objects
  // deduplicated in turn (one chunk per call: the serial cutoff).
  // (serial ns, parallel ns, shared bytes of the object, 0 | 1 when the
  // object does not read back).
  func.func private @cdc_round(%st: !llvm.ptr, %seed: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c64k = arith.constant 65536 : i64
    %n = arith.constant 1024000 : i64
    %buf = func.call @rep_buf(%seed, %c10) : (i64, i64) -> !llvm.ptr
    %id = llvm.call @obj_create(%st, %c0, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %sh = llvm.call @store_cdc_dedup(%st, %id) : (!llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %rd = func.call @same(%st, %id, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %s2 = arith.addi %seed, %c1 : i64
    %buf2 = func.call @rep_buf(%s2, %c10) : (i64, i64) -> !llvm.ptr
    %ids = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %c16 step %c1 : i64 {
      %o = arith.muli %k, %c64k : i64
      %left = arith.subi %n, %o : i64
      %len = arith.minui %left, %c64k : i64
      %src = llvm.getelementptr %buf2[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ik = llvm.call @obj_create(%st, %c0, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %ik, %ip : i64, !llvm.ptr
    }
    llvm.call @free(%buf2) : (!llvm.ptr) -> ()
    %t2 = llvm.call @monotonic_ns() : () -> i64
    scf.for %k = %c0 to %c16 step %c1 : i64 {
      %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ik = llvm.load %ip : !llvm.ptr -> i64
      %x = llvm.call @store_cdc_dedup(%st, %ik) : (!llvm.ptr, i64) -> i64
    }
    %t3 = llvm.call @monotonic_ns() : () -> i64
    %par = arith.subi %t1, %t0 : i64
    %ser = arith.subi %t3, %t2 : i64
    %tru = arith.constant true
    %bad = arith.xori %rd, %tru : i1
    %bv = arith.extui %bad : i1 to i64
    return %ser, %par, %sh, %bv : i64, i64, i64, i64
  }
  func.func private @median3(%a: i64, %b: i64, %c: i64) -> i64 {
    %lo = arith.minui %a, %b : i64
    %hi = arith.maxui %a, %b : i64
    %m0 = arith.minui %hi, %c : i64
    %m = arith.maxui %lo, %m0 : i64
    return %m : i64
  }
  func.func @test_store_cdc_par_bench() -> i64 attributes {test.cases = "store", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %nl = arith.constant 10 : i8
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pm_open(%c1, %out) : (i64, !llvm.ptr) -> i64
    %none = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %none -> (i64) {
      %s = func.call @pm_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %s82 = arith.constant 82 : i64
        %s84 = arith.constant 84 : i64
        %s86 = arith.constant 86 : i64
        %a:4 = func.call @cdc_round(%st, %s82) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %b:4 = func.call @cdc_round(%st, %s84) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %c:4 = func.call @cdc_round(%st, %s86) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %ms = func.call @median3(%a#0, %b#0, %c#0) : (i64, i64, i64) -> i64
        %mp = func.call @median3(%a#1, %b#1, %c#1) : (i64, i64, i64) -> i64
        %m = llvm.mlir.addressof @m_cdc : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %us = arith.divui %ms, %c1000 : i64
        llvm.call @putu64(%us) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_par : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %up = arith.divui %mp, %c1000 : i64
        llvm.call @putu64(%up) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_sp : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        %t100 = arith.muli %ms, %c100 : i64
        %mp1 = arith.maxui %mp, %c1 : i64
        %sp = arith.divui %t100, %mp1 : i64
        llvm.call @putu64(%sp) : (i64) -> ()
        %m4 = llvm.mlir.addressof @m_sh : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        llvm.call @putu64(%a#2) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
        %c256k = arith.constant 262144 : i64
        %k1 = arith.cmpi sge, %a#2, %c256k : i64
        %k2 = arith.cmpi sge, %b#2, %c256k : i64
        %k3 = arith.cmpi sge, %c#2, %c256k : i64
        %k12 = arith.andi %k1, %k2 : i1
        %shok = arith.andi %k12, %k3 : i1
        %rb0 = arith.ori %a#3, %b#3 : i64
        %rb = arith.ori %rb0, %c#3 : i64
        %rdok = arith.cmpi eq, %rb, %c0 : i64
        %a1 = llvm.call @t_expect(%c0, %shok, %c2) : (i64, i1, i64) -> i64
        %a2 = llvm.call @t_expect(%a1, %rdok, %c3) : (i64, i1, i64) -> i64
        %y = func.call @pm_done(%st, %a2) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %c9 = arith.constant 9 : i64
        scf.yield %c9 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
}
