// Parallel background and scan paths of the store (spec §29.5) against the
// scratch disk "r0store" (tools/cases/store.sh); without it the tests
// skip.  Results equal the serial algorithm's; the benches print the time
// of each parallel operation (the serial reference is the same test built
// with the operation's grain at its whole range, which runs it in the
// caller: the cutoffs in guest/layout/store.mlir and tcol.mlir record both).
//
//   tcol_par       an i64 column of 40 chunks, an f64 column of 20 and a
//                  3-column table of 44 chunks: scans (selective, all,
//                  none, and with max far below the matches: the first
//                  max positions, the full count) and sums equal brute
//                  force; the f64 sum is bit-exact in position order
//   tcol_par_bench op 0 i64 scan, 1 i64 sum, 2 f64 sum, 3 table scan (k =
//                  2) of 32 chunks as one object (one CPU window: chunk
//                  tasks) against 32 one-chunk objects in turn (each a
//                  one-chunk window, the serial cutoff), median of 5
//                  rounds each, the cache emptied before every call
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("tcolpar test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("tcolpar test: failed check \00")
  llvm.mlir.global internal constant @m_tcol("store tcol par: chunks 32 op \00")
  llvm.mlir.global internal constant @m_ser(" serial_us \00")
  llvm.mlir.global internal constant @m_par(" par_us \00")
  llvm.mlir.global internal constant @m_sp(" speedup_x100 \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_create_table(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_col_scan(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_col_sum(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_tab_scan(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_tab_sum(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @cache_drop_prefix(i64, i64) -> i64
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
  func.func private @pm_xs(%x: i64) -> i64 {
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
  func.func private @at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %q : !llvm.ptr
  }
  // ---- tcol ----------------------------------------------------------------
  // n i64 values: chunk c's pattern c mod 3 (narrow, spread, multiples of
  // 5) from xorshift seed.
  func.func private @gen_i64(%buf: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c13 = arith.constant 13 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %y = func.call @pm_xs(%x) : (i64) -> i64
      %ch = arith.shrui %i, %c13 : i64
      %k = arith.remui %ch, %c3 : i64
      %ki = arith.index_cast %k : i64 to index
      %v = scf.index_switch %ki -> i64
      case 0 {
        %m = arith.constant 1000 : i64
        %b = arith.constant -500 : i64
        %r0 = arith.remui %y, %m : i64
        %v0 = arith.addi %b, %r0 : i64
        scf.yield %v0 : i64
      }
      case 1 {
        %m40 = arith.constant 1099511627775 : i64
        %h = arith.constant 549755813888 : i64
        %r0 = arith.andi %y, %m40 : i64
        %v0 = arith.subi %r0, %h : i64
        scf.yield %v0 : i64
      }
      default {
        %m = arith.constant 100000 : i64
        %c5 = arith.constant 5 : i64
        %r0 = arith.remui %y, %m : i64
        %v0 = arith.muli %r0, %c5 : i64
        scf.yield %v0 : i64
      }
      %p = func.call @at(%buf, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %p : i64, !llvm.ptr
      scf.yield %y : i64
    }
    return
  }
  // n f64 decimals (cents in [-5000, 5000)) as bit patterns.
  func.func private @gen_f64(%buf: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = arith.constant 1000000 : i64
    %h = arith.constant 500000 : i64
    %hundred = arith.constant 100.0 : f64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %y = func.call @pm_xs(%x) : (i64) -> i64
      %r0 = arith.remui %y, %m : i64
      %v0 = arith.subi %r0, %h : i64
      %vf = arith.sitofp %v0 : i64 to f64
      %d = arith.divf %vf, %hundred : f64
      %b = arith.bitcast %d : f64 to i64
      %p = func.call @at(%buf, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %b, %p : i64, !llvm.ptr
      scf.yield %y : i64
    }
    return
  }
  func.func private @inr(%isf: i1, %v: i64, %lo: i64, %hi: i64) -> i1 {
    %r = scf.if %isf -> (i1) {
      %vf = arith.bitcast %v : i64 to f64
      %lf = arith.bitcast %lo : i64 to f64
      %hf = arith.bitcast %hi : i64 to f64
      %a = arith.cmpf oge, %vf, %lf : f64
      %b = arith.cmpf ole, %vf, %hf : f64
      %x = arith.andi %a, %b : i1
      scf.yield %x : i1
    } else {
      %a = arith.cmpi sge, %v, %lo : i64
      %b = arith.cmpi sle, %v, %hi : i64
      %x = arith.andi %a, %b : i1
      scf.yield %x : i1
    }
    return %r : i1
  }
  // Scan of [lo, hi] keeping at most max positions equals brute force over
  // ref (n values, stride k from column col; k = 1 for a column): the
  // full count, the first max positions.  tab: a table scan.
  func.func private @scan_ok(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %n: i64, %k: i64, %col: i64, %tab: i1, %isf: i1, %lo: i64, %hi: i64, %max: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %m1 = arith.addi %max, %c1 : i64
    %nb = arith.muli %m1, %c8 : i64
    %sel = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %got = scf.if %tab -> (i64) {
      %x = llvm.call @obj_tab_scan(%st, %id, %col, %lo, %hi, %sel, %max) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @obj_col_scan(%st, %id, %lo, %hi, %sel, %max) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    %rows = arith.divui %n, %k : i64
    %r:2 = scf.for %i = %c0 to %rows step %c1 iter_args(%j = %c0, %good = %true) -> (i64, i1) : i64 {
      %ik = arith.muli %i, %k : i64
      %ix = arith.addi %ik, %col : i64
      %p = func.call @at(%ref, %ix) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %in = func.call @inr(%isf, %v, %lo, %hi) : (i1, i64, i64, i64) -> i1
      %y:2 = scf.if %in -> (i64, i1) {
        %kept = arith.cmpi slt, %j, %max : i64
        %ok = scf.if %kept -> (i1) {
          %q = func.call @at(%sel, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %g = llvm.load %q : !llvm.ptr -> i64
          %e = arith.cmpi eq, %g, %i : i64
          scf.yield %e : i1
        } else {
          scf.yield %true : i1
        }
        %g2 = arith.andi %good, %ok : i1
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1, %g2 : i64, i1
      } else {
        scf.yield %j, %good : i64, i1
      }
      scf.yield %y#0, %y#1 : i64, i1
    }
    llvm.call @free(%sel) : (!llvm.ptr) -> ()
    %e1 = arith.cmpi eq, %r#0, %got : i64
    %res = arith.andi %e1, %r#1 : i1
    return %res : i1
  }
  // Sum (column or table column) equals the wrapping i64 sum, or the f64
  // sum from -0.0 in position order (bit pattern).
  func.func private @sum_ok(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %n: i64, %k: i64, %col: i64, %tab: i1, %isf: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nz = arith.constant -9223372036854775808 : i64
    %acc0 = arith.select %isf, %nz, %c0 : i64
    %rows = arith.divui %n, %k : i64
    %s = scf.for %i = %c0 to %rows step %c1 iter_args(%a = %acc0) -> (i64) : i64 {
      %ik = arith.muli %i, %k : i64
      %ix = arith.addi %ik, %col : i64
      %p = func.call @at(%ref, %ix) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %af = arith.bitcast %a : i64 to f64
      %vf = arith.bitcast %v : i64 to f64
      %sf = arith.addf %af, %vf : f64
      %sb = arith.bitcast %sf : f64 to i64
      %si = arith.addi %a, %v : i64
      %r = arith.select %isf, %sb, %si : i64
      scf.yield %r : i64
    }
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %got = scf.if %tab -> (i64) {
      %x = llvm.call @obj_tab_sum(%st, %id, %col, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @obj_col_sum(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %v = llvm.load %out : !llvm.ptr -> i64
    %e1 = arith.cmpi eq, %got, %rows : i64
    %e2 = arith.cmpi eq, %v, %s : i64
    %r = arith.andi %e1, %e2 : i1
    return %r : i1
  }
  func.func private @tcol_body(%st0: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %t = arith.constant true
    %f = arith.constant false
    %imin = arith.constant -9223372036854775808 : i64
    %imax = arith.constant 9223372036854775807 : i64
    // 40 chunks minus 1000 values (a short last chunk).
    %ni = arith.constant 326680 : i64
    %nf = arith.constant 163000 : i64
    %rows = arith.constant 120000 : i64
    %ki = layout.constant @ASSET_COL_I64
    %kf = layout.constant @ASSET_COL_F64
    %nib = arith.muli %ni, %c8 : i64
    %iref = llvm.call @alloc(%nib) : (i64) -> !llvm.ptr
    %s1 = arith.constant 77777 : i64
    func.call @gen_i64(%iref, %ni, %s1) : (!llvm.ptr, i64, i64) -> ()
    %iid = llvm.call @obj_create_kind(%st0, %c0, %ki, %iref, %nib) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %nfb = arith.muli %nf, %c8 : i64
    %fref = llvm.call @alloc(%nfb) : (i64) -> !llvm.ptr
    %s2 = arith.constant 88888 : i64
    func.call @gen_f64(%fref, %nf, %s2) : (!llvm.ptr, i64, i64) -> ()
    %fid = llvm.call @obj_create_kind(%st0, %c1, %kf, %fref, %nfb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %nt = arith.muli %rows, %c3 : i64
    %ntb = arith.muli %nt, %c8 : i64
    %tref = llvm.call @alloc(%ntb) : (i64) -> !llvm.ptr
    %s3 = arith.constant 99999 : i64
    func.call @gen_i64(%tref, %nt, %s3) : (!llvm.ptr, i64, i64) -> ()
    %tid = llvm.call @obj_create_table(%st0, %c0, %c3, %tref, %ntb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %sy = llvm.call @store_sync(%st0) : (!llvm.ptr) -> i64
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %i0 = arith.cmpi sge, %iid, %c0 : i64
    %f0 = arith.cmpi sge, %fid, %c0 : i64
    %t0 = arith.cmpi sge, %tid, %c0 : i64
    %r0 = arith.cmpi eq, %rm, %c0 : i64
    %q0a = arith.andi %i0, %f0 : i1
    %q0b = arith.andi %t0, %r0 : i1
    %q0 = arith.andi %q0a, %q0b : i1
    %a1 = llvm.call @t_expect(%c0, %q0, %c2) : (i64, i1, i64) -> i64
    // i64 column: selective (narrow chunks), all, none, truncated.
    %lo1 = arith.constant -100 : i64
    %hi1 = arith.constant 100 : i64
    %e1 = func.call @scan_ok(%st, %iid, %iref, %ni, %c1, %c0, %f, %f, %lo1, %hi1, %ni) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
    %e2 = func.call @scan_ok(%st, %iid, %iref, %ni, %c1, %c0, %f, %f, %imin, %imax, %ni) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
    %e3 = func.call @scan_ok(%st, %iid, %iref, %ni, %c1, %c0, %f, %f, %hi1, %lo1, %ni) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
    %e4 = func.call @scan_ok(%st, %iid, %iref, %ni, %c1, %c0, %f, %f, %imin, %imax, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
    %c10000 = arith.constant 10000 : i64
    %e5 = func.call @scan_ok(%st, %iid, %iref, %ni, %c1, %c0, %f, %f, %lo1, %hi1, %c10000) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
    %e6 = func.call @sum_ok(%st, %iid, %iref, %ni, %c1, %c0, %f, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1) -> i1
    %x1 = arith.andi %e1, %e2 : i1
    %x2 = arith.andi %e3, %e4 : i1
    %x3 = arith.andi %e5, %e6 : i1
    %x12 = arith.andi %x1, %x2 : i1
    %xi = arith.andi %x12, %x3 : i1
    %a2 = llvm.call @t_expect(%a1, %xi, %c3) : (i64, i1, i64) -> i64
    // f64 column: [-1.0, 1.0], truncated, the bit-exact sum.
    %flo = arith.constant -1.0 : f64
    %fhi = arith.constant 1.0 : f64
    %blo = arith.bitcast %flo : f64 to i64
    %bhi = arith.bitcast %fhi : f64 to i64
    %g1 = func.call @scan_ok(%st, %fid, %fref, %nf, %c1, %c0, %f, %t, %blo, %bhi, %nf) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
    %g2 = func.call @scan_ok(%st, %fid, %fref, %nf, %c1, %c0, %f, %t, %blo, %bhi, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
    %g3 = func.call @sum_ok(%st, %fid, %fref, %nf, %c1, %c0, %f, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1) -> i1
    %y1 = arith.andi %g1, %g2 : i1
    %xf = arith.andi %y1, %g3 : i1
    %a3 = llvm.call @t_expect(%a2, %xf, %c4) : (i64, i1, i64) -> i64
    // Table: every column scanned (selective, truncated) and summed.
    %tb = scf.for %col = %c0 to %c3 step %c1 iter_args(%ok = %t) -> (i1) : i64 {
      %h1 = func.call @scan_ok(%st, %tid, %tref, %nt, %c3, %col, %t, %f, %lo1, %hi1, %rows) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
      %h2 = func.call @scan_ok(%st, %tid, %tref, %nt, %c3, %col, %t, %f, %imin, %imax, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1, i64, i64, i64) -> i1
      %h3 = func.call @sum_ok(%st, %tid, %tref, %nt, %c3, %col, %t, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i1) -> i1
      %z1 = arith.andi %h1, %h2 : i1
      %z2 = arith.andi %z1, %h3 : i1
      %ok2 = arith.andi %ok, %z2 : i1
      scf.yield %ok2 : i1
    }
    %a4 = llvm.call @t_expect(%a3, %tb, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%iref) : (!llvm.ptr) -> ()
    llvm.call @free(%fref) : (!llvm.ptr) -> ()
    llvm.call @free(%tref) : (!llvm.ptr) -> ()
    %r = func.call @pm_done(%st, %a4) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func @test_store_tcol_par() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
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
        %y = func.call @tcol_body(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        %c9 = arith.constant 9 : i64
        scf.yield %c9 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Median of 5 sorted-in-place samples.
  func.func private @median5(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    scf.for %i = %c1 to %c5 step %c1 : i64 {
      scf.for %j = %c0 to %i step %c1 : i64 {
        %k = arith.subi %i, %j : i64
        %km = arith.subi %k, %c1 : i64
        %pa = func.call @at(%v, %km) : (!llvm.ptr, i64) -> !llvm.ptr
        %pb = func.call @at(%v, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %a = llvm.load %pa : !llvm.ptr -> i64
        %b = llvm.load %pb : !llvm.ptr -> i64
        %sw = arith.cmpi ugt, %a, %b : i64
        scf.if %sw {
          llvm.store %b, %pa : i64, !llvm.ptr
          llvm.store %a, %pb : i64, !llvm.ptr
        }
      }
    }
    %pm = func.call @at(%v, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = llvm.load %pm : !llvm.ptr -> i64
    return %m : i64
  }
  // ns of op (0 i64 scan, 1 i64 sum, 2 f64 sum, 3 table scan of column 1)
  // on object id with the cache emptied first.
  func.func private @tcol_op(%st: !llvm.ptr, %op: i64, %id: i64, %sel: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %lo = arith.constant -100 : i64
    %hi = arith.constant 100 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    func.call @pm_drop(%st) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %oi = arith.index_cast %op : i64 to index
    %x = scf.index_switch %oi -> i64
    case 0 {
      %y = llvm.call @obj_col_scan(%st, %id, %lo, %hi, %sel, %n) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %y : i64
    }
    case 3 {
      %y = llvm.call @obj_tab_scan(%st, %id, %c1, %lo, %hi, %sel, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %y : i64
    }
    default {
      %y = llvm.call @obj_col_sum(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %y : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    return %dt : i64
  }
  // Objects of op's kind over n values of ref: one of every chunk
  // (ids[0, chunks)) and one of all of them (ids[chunks]).  Errors ored.
  func.func private @tcol_objs(%st: !llvm.ptr, %op: i64, %ref: !llvm.ptr, %n: i64, %ids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %kc = layout.constant @TCOL_CHUNK
    %ki = layout.constant @ASSET_COL_I64
    %kf = layout.constant @ASSET_COL_F64
    %isf = arith.cmpi eq, %op, %c2 : i64
    %istab = arith.cmpi eq, %op, %c3 : i64
    %kind = arith.select %isf, %kf, %ki : i64
    %chunks = arith.divui %n, %kc : i64
    %cb = arith.muli %kc, %c8 : i64
    %e = scf.for %j = %c0 to %chunks step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %j, %kc : i64
      %src = func.call @at(%ref, %o) : (!llvm.ptr, i64) -> !llvm.ptr
      %id = scf.if %istab -> (i64) {
        %y = llvm.call @obj_create_table(%st, %c0, %c2, %src, %cb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = llvm.call @obj_create_kind(%st, %c0, %kind, %src, %cb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      %ip = func.call @at(%ids, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %id, %ip : i64, !llvm.ptr
      %bad = arith.cmpi slt, %id, %c0 : i64
      %a2 = arith.select %bad, %id, %acc : i64
      scf.yield %a2 : i64
    }
    %nb = arith.muli %n, %c8 : i64
    %big = scf.if %istab -> (i64) {
      %y = llvm.call @obj_create_table(%st, %c0, %c2, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %y : i64
    } else {
      %y = llvm.call @obj_create_kind(%st, %c0, %kind, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %y : i64
    }
    %bp = func.call @at(%ids, %chunks) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %big, %bp : i64, !llvm.ptr
    %bb = arith.cmpi slt, %big, %c0 : i64
    %r = arith.select %bb, %big, %e : i64
    return %r : i64
  }
  // Op over the n values one chunk object at a time (the serial cutoff:
  // a one-chunk window runs in the caller) against the whole object, 5
  // rounds each: (median serial ns, median parallel ns).
  func.func private @tcol_cmp(%st: !llvm.ptr, %op: i64, %ids: !llvm.ptr, %n: i64, %sel: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %kc = layout.constant @TCOL_CHUNK
    %chunks = arith.divui %n, %kc : i64
    %ts = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %tp = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    scf.for %r = %c0 to %c5 step %c1 : i64 {
      %ser = scf.for %j = %c0 to %chunks step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %ip = func.call @at(%ids, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %id = llvm.load %ip : !llvm.ptr -> i64
        %dt = func.call @tcol_op(%st, %op, %id, %sel, %kc) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %a1 = arith.addi %acc, %dt : i64
        scf.yield %a1 : i64
      }
      %bp = func.call @at(%ids, %chunks) : (!llvm.ptr, i64) -> !llvm.ptr
      %big = llvm.load %bp : !llvm.ptr -> i64
      %par = func.call @tcol_op(%st, %op, %big, %sel, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %sp = func.call @at(%ts, %r) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %ser, %sp : i64, !llvm.ptr
      %pp = func.call @at(%tp, %r) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %par, %pp : i64, !llvm.ptr
    }
    %ms = func.call @median5(%ts) : (!llvm.ptr) -> i64
    %mp = func.call @median5(%tp) : (!llvm.ptr) -> i64
    return %ms, %mp : i64, i64
  }
  func.func @test_store_tcol_par_bench() -> i64 attributes {test.cases = "store", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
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
        // 32 chunks (one CPU window) of each kind.
        %n = arith.constant 262144 : i64
        %nb = arith.muli %n, %c8 : i64
        %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
        %sel = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
        %c33 = arith.constant 33 : i64
        %idb = arith.muli %c33, %c8 : i64
        %ids = llvm.call @alloc(%idb) : (i64) -> !llvm.ptr
        %bad = scf.for %op = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %isf = arith.cmpi eq, %op, %c2 : i64
          %s1 = arith.constant 4242 : i64
          scf.if %isf {
            func.call @gen_f64(%ref, %n, %s1) : (!llvm.ptr, i64, i64) -> ()
          } else {
            func.call @gen_i64(%ref, %n, %s1) : (!llvm.ptr, i64, i64) -> ()
          }
          %e = func.call @tcol_objs(%st, %op, %ref, %n, %ids) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %t:2 = func.call @tcol_cmp(%st, %op, %ids, %n, %sel) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
          %m0 = llvm.mlir.addressof @m_tcol : !llvm.ptr
          llvm.call @puts(%m0) : (!llvm.ptr) -> ()
          llvm.call @putu64(%op) : (i64) -> ()
          %m1 = llvm.mlir.addressof @m_ser : !llvm.ptr
          llvm.call @puts(%m1) : (!llvm.ptr) -> ()
          %us = arith.divui %t#0, %c1000 : i64
          llvm.call @putu64(%us) : (i64) -> ()
          %m2 = llvm.mlir.addressof @m_par : !llvm.ptr
          llvm.call @puts(%m2) : (!llvm.ptr) -> ()
          %up = arith.divui %t#1, %c1000 : i64
          llvm.call @putu64(%up) : (i64) -> ()
          %m3 = llvm.mlir.addressof @m_sp : !llvm.ptr
          llvm.call @puts(%m3) : (!llvm.ptr) -> ()
          %t100 = arith.muli %t#0, %c100 : i64
          %tp1 = arith.maxui %t#1, %c1 : i64
          %sp = arith.divui %t100, %tp1 : i64
          llvm.call @putu64(%sp) : (i64) -> ()
          llvm.call @putc(%nl) : (i8) -> ()
          %bad1 = arith.cmpi slt, %e, %c0 : i64
          %a1 = arith.select %bad1, %e, %acc : i64
          scf.yield %a1 : i64
        }
        llvm.call @free(%ref) : (!llvm.ptr) -> ()
        llvm.call @free(%sel) : (!llvm.ptr) -> ()
        llvm.call @free(%ids) : (!llvm.ptr) -> ()
        %okb = arith.cmpi eq, %bad, %c0 : i64
        %a1 = llvm.call @t_expect(%c0, %okb, %c2) : (i64, i1, i64) -> i64
        %y = func.call @pm_done(%st, %a1) : (!llvm.ptr, i64) -> i64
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
