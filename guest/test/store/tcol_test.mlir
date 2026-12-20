// Typed column tests (store/tcol.mlir) on the scratch disk "r0store" (case
// store); test_store_tcol_shell on the default store.
//
// test_store_tcol_roundtrip: an i64 column of 20000 values (a narrow
//   negative chunk, a chunk of random 64-bit values that is stored raw, a
//   constant chunk, a partial chunk) and an f64 column of 9000 decimals
//   with the bit-exact specials of alpf_test (signed zeros, NaN payloads,
//   infinities, subnormals) read back exactly through obj_read before and
//   after a remount; unaligned writes, cuts and asset descriptors are
//   -EINVAL; an append extends the column; obj_col_sum equals the wrapping
//   i64 sum and the f64 sum in position order (bit patterns).
// test_store_tcol_scan: after a remount (nothing cached) an i64 column of
//   27 blocks in 4 typed chunks: a range below every value rejects all 27
//   blocks from their summaries (store_stat 38) with no chunk load
//   (extent_stat 0) and no decoded chunk (store_stat 41); the full range
//   accepts all 27 whole (39); selective ranges compare packed codes (40);
//   every result equals a brute-force scan.  After obj_read caches the
//   chunks, a scan takes the decoded path for all 4 (41) with the same
//   result.
// test_store_tcol_f64: an f64 column with specials in its first block:
//   ranges (selective, everything, zeros of both signs, a NaN bound, an
//   empty range rejecting at least every block but the first) equal a
//   brute-force IEEE comparison; sums are bit-exact.
// test_store_tcol_overwrite: overwriting single values inside a column
//   takes no delta record (store_stat 5) and later scans see the new
//   values, before and after a remount; a truncation shortens the scans.
// test_store_tcol_crypt: on an encrypted volume the column chunks are
//   sealed typed extents; scans open them and stay on the encoded path
//   (store_stat 41 unchanged) with exact results.
// test_store_tcol_clean: cold cleaning relocates the segments holding
//   typed extents without recompressing any (store_stat 12 unchanged,
//   bytes relocated, 11, grow); the surviving columns still scan in
//   encoded form and read back exactly.
// test_tcol_alprd: tcol_encode/tcol_decode without a disk: a chunk of
//   8192 doubles with random mantissas (no decimal form) plus the specials
//   stores every block as ALP-RD (@TCOL_RD set; under ALP alone all but
//   the specials' block would be exceptions and the chunk stored raw)
//   smaller than the raw bytes and decodes bit for bit; a decimal chunk keeps ALP blocks and
//   decodes bit for bit; a dictionary size above 8 is -EBADMSG.  Prints
//   both chunks' stored sizes against a single scheme fixed per type (ALP
//   alone: the first chunk raw; ALP-RD alone: its sampled size on the
//   decimals), the measurement behind spec 41.5.
// test_store_tcol_shell: `obj col create|append|scan|sum` on i64 and f64
//   columns print the expected lines; a malformed command prints the usage.
// test_store_tab_roundtrip: a 3-column table (start times, end times a
//   few ticks later, random words) of 7000 rows over three chunks of
//   phases 0, 2, 1 on a slow device: every chunk stores one time column
//   as a difference from the other (store_stat 80, 81); after a remount
//   scans of every column (rejected, accepted, compared ranges) and sums
//   equal brute force, selective scans of the time columns decode the
//   reference (82); obj_read returns the rows; partial rows, column scans
//   of a table, table scans of a column and a column past k are -EINVAL;
//   appended rows are scanned and summed.  tcol_tab_encode/decode round
//   trip k = 2..16 at every phase, and a corrupt k is -EBADMSG.
// test_store_tab_cost: a correlated 2-column table on a fixed fast device
//   keeps both columns plain; the same rows shifted by one (so no chunk is
//   deduplicated) on a fixed slow device store one time column as
//   differences (store_stat 81) in fewer bytes; prints the stored bytes.
// test_store_tab_tail: 300 appends of 32 values to a column are mostly
//   delta records on the tail chunk (store_stat 79 >= 150; a full 2 KiB
//   chain is rewritten); chunk 0, filled by an append, is a typed group;
//   the same 256-byte writes through obj_write at the end rewrite and
//   encode the chunk every time (79 unchanged) and store more bytes.
//   Scans see the merged tail before and after a remount, where a scan
//   rejects chunk 0's 8 blocks from their summaries and reads the tail
//   chunk decoded; scans, sums and reads of both columns are exact.
//   Prints the writer's CPU time and the stored bytes per write for both.
// test_store_tab_shell: `obj col table|scan|sum|append` on a table.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @alprd_sample(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_clean(!llvm.ptr, i64) -> i64
  llvm.func @store_set_cold_age(!llvm.ptr, i64)
  llvm.func @store_crypt_enable(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @extent_stat(i64) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_truncate(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @obj_class(!llvm.ptr, i64) -> i64
  llvm.func @obj_asset_set(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_col_scan(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_col_sum(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @tcol_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @tcol_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @tcol_tab_encode(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @tcol_tab_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_create_table(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_tab_scan(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_tab_sum(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @store_set_codec_dev(!llvm.ptr, i64)
  llvm.func @st_cpu_ns() -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1

  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("tcol test: failed check \00")
  llvm.mlir.global internal constant @m_rd("tcol: 8192 f64 without a decimal form: per-block choice \00")
  llvm.mlir.global internal constant @m_rd2(" B (ALP-RD), ALP alone raw \00")
  llvm.mlir.global internal constant @m_dec(" B; 8192 decimals: per-block choice \00")
  llvm.mlir.global internal constant @m_dec2(" B (ALP), ALP-RD alone about \00")
  llvm.mlir.global internal constant @m_b(" B\0A\00")
  llvm.mlir.global internal constant @m_nostore("tcol shell test: no default store\0A\00")
  llvm.mlir.global internal constant @pw("correct horse battery staple")
  // f64 specials (alpf_test.mlir): -0.0, +0.0, NaN payload 0x1234,
  // signalling NaN, -NaN, +inf, -inf, smallest and largest subnormal,
  // 0.1, 3.14159, 1e300, -1e-300, DBL_MAX, DBL_MIN, 2^63, 1.5, -2.25,
  // 100.0, -0.5.
  llvm.mlir.global internal constant @specials(dense<[-9223372036854775808, 0, 9221120237041095220, 9218868437227405313, -2251799813685248, 9218868437227405312, -4503599627370496, 1, 4503599627370495, 4591870180066957722, 4614256650576692846, 9094988921128908188, -9104749988965452967, 9218868437227405311, 4503599627370496, 4890909195324358656, 4609434218613702656, -4611123068473966592, 4636737291354636288, -4620693217682128896]> : tensor<20xi64>) {alignment = 8 : i64} : !llvm.array<20 x i64>
  // Shell lines and expected output.
  llvm.mlir.global internal constant @l_create("obj col create i64 5 -3 7 100 0x10\00")
  llvm.mlir.global internal constant @l_createf("obj col create f64 1.5 -0.25 2.75\00")
  llvm.mlir.global internal constant @l_scan("obj col scan \00")
  llvm.mlir.global internal constant @l_append("obj col append \00")
  llvm.mlir.global internal constant @l_sum("obj col sum \00")
  llvm.mlir.global internal constant @l_bad("obj col scan\00")
  llvm.mlir.global internal constant @a_scan(" 0 10\00")
  llvm.mlir.global internal constant @a_append(" 9 -1\00")
  llvm.mlir.global internal constant @a_scanf(" 0 2\00")
  llvm.mlir.global internal constant @a_none("\00")
  llvm.mlir.global internal constant @o_scan("matches 2 at 0 2\0A\00")
  llvm.mlir.global internal constant @o_append("appended 2 values, 7 total\0A\00")
  llvm.mlir.global internal constant @o_sum("sum 133 (7 values)\0A\00")
  llvm.mlir.global internal constant @o_scan2("matches 3 at 0 2 5\0A\00")
  llvm.mlir.global internal constant @o_sumf("sum 4 (3 values)\0A\00")
  llvm.mlir.global internal constant @o_scanf("matches 1 at 0\0A\00")
  llvm.mlir.global internal constant @p_created("created \00")
  llvm.mlir.global internal constant @l_table("obj col table 2 1 10 2 20 3 30\00")
  llvm.mlir.global internal constant @a_tscan(" 15 25 1\00")
  llvm.mlir.global internal constant @a_tsum1(" 1\00")
  llvm.mlir.global internal constant @a_tsum0(" 0\00")
  llvm.mlir.global internal constant @a_tappend(" 4 40\00")
  llvm.mlir.global internal constant @o_tscan("matches 1 at 1\0A\00")
  llvm.mlir.global internal constant @o_tsum1("sum 60 (3 rows)\0A\00")
  llvm.mlir.global internal constant @o_tappend("appended 2 values, 8 total\0A\00")
  llvm.mlir.global internal constant @o_tsum0("sum 10 (4 rows)\0A\00")
  llvm.mlir.global internal constant @m_tcost_plain("tab cost: fast device, stored bytes \00")
  llvm.mlir.global internal constant @m_tcost_diff("tab cost: slow device, stored bytes \00")
  llvm.mlir.global internal constant @m_tail_cpu("tab tail: delta-record appends, CPU ns each \00")
  llvm.mlir.global internal constant @m_tail_bytes("tab tail: delta-record appends, stored bytes each \00")
  llvm.mlir.global internal constant @m_rw_cpu("tab tail: re-encoding writes, CPU ns each \00")
  llvm.mlir.global internal constant @m_rw_bytes("tab tail: re-encoding writes, stored bytes each \00")

  // ---- helpers ----------------------------------------------------------------
  func.func private @fresh(%out: !llvm.ptr) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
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
      %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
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
  func.func private @xs(%x: i64) -> i64 {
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
  // n i64 values by chunk (8192 values) pattern c mod 4: 0 narrow
  // negatives, 1 a 40-bit spread (wild: random 64-bit values), 2 the
  // constant 42, 3 multiples of -7.
  func.func private @gen_i64(%buf: !llvm.ptr, %n: i64, %seed: i64, %wild: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %y = func.call @xs(%x) : (i64) -> i64
      %ch = arith.shrui %i, %c13 : i64
      %k = arith.remui %ch, %c4 : i64
      %ki = arith.index_cast %k : i64 to index
      %v = scf.index_switch %ki -> i64
      case 0 {
        %m = arith.constant 500 : i64
        %b = arith.constant -1000 : i64
        %r0 = arith.remui %y, %m : i64
        %v0 = arith.addi %b, %r0 : i64
        scf.yield %v0 : i64
      }
      case 1 {
        %m40 = arith.constant 1099511627775 : i64
        %h = arith.constant 549755813888 : i64
        %r0 = arith.andi %y, %m40 : i64
        %v0 = arith.subi %r0, %h : i64
        %v1 = arith.select %wild, %y, %v0 : i64
        scf.yield %v1 : i64
      }
      case 2 {
        %v0 = arith.constant 42 : i64
        scf.yield %v0 : i64
      }
      default {
        %m = arith.constant 1000000 : i64
        %m7 = arith.constant -7 : i64
        %r0 = arith.remui %y, %m : i64
        %v0 = arith.muli %r0, %m7 : i64
        scf.yield %v0 : i64
      }
      %p = func.call @at(%buf, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %p : i64, !llvm.ptr
      scf.yield %y : i64
    }
    return
  }
  // n f64 values: two-decimal numbers in [-5000, 5000), with the specials
  // copied to positions 0..19 when `special`.
  func.func private @gen_f64(%buf: !llvm.ptr, %n: i64, %seed: i64, %special: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hundred = arith.constant 100.0 : f64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %y = func.call @xs(%x) : (i64) -> i64
      %m = arith.constant 1000000 : i64
      %h = arith.constant 500000 : i64
      %r0 = arith.remui %y, %m : i64
      %r1 = arith.subi %r0, %h : i64
      %rf = arith.sitofp %r1 : i64 to f64
      %v = arith.divf %rf, %hundred : f64
      %p = func.call @at(%buf, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %p : f64, !llvm.ptr
      scf.yield %y : i64
    }
    scf.if %special {
      %sp = llvm.mlir.addressof @specials : !llvm.ptr
      %c160 = arith.constant 160 : i64
      %m = llvm.call @memcpy(%buf, %sp, %c160) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }
  // obj_read of the whole column equals ref (n values).
  func.func private @same(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %nb = arith.muli %n, %c8 : i64
    %b = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %r = llvm.call @obj_read(%st, %id, %c0, %b, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %mc = llvm.call @memcmp(%b, %ref, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    %z32 = arith.constant 0 : i32
    %e1 = arith.cmpi eq, %r, %nb : i64
    %e2 = arith.cmpi eq, %mc, %z32 : i32
    %ok = arith.andi %e1, %e2 : i1
    return %ok : i1
  }
  func.func private @match(%isf: i1, %v: i64, %lo: i64, %hi: i64) -> i1 {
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
  // obj_col_scan on [lo, hi] returns exactly the brute-force positions of
  // ref (n values).
  func.func private @scan_ok(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %n: i64, %isf: i1, %lo: i64, %hi: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %n1 = arith.addi %n, %c1 : i64
    %nb = arith.muli %n1, %c8 : i64
    %sel = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %k = llvm.call @obj_col_scan(%st, %id, %lo, %hi, %sel, %n) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%j = %c0, %bad = %c0) -> (i64, i64) : i64 {
      %p = func.call @at(%ref, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %in = func.call @match(%isf, %v, %lo, %hi) : (i1, i64, i64, i64) -> i1
      %y:2 = scf.if %in -> (i64, i64) {
        %ok = arith.cmpi slt, %j, %k : i64
        %got = scf.if %ok -> (i64) {
          %q = func.call @at(%sel, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %g = llvm.load %q : !llvm.ptr -> i64
          scf.yield %g : i64
        } else {
          scf.yield %cm1 : i64
        }
        %same = arith.cmpi eq, %got, %i : i64
        %b1 = arith.addi %bad, %c1 : i64
        %b2 = arith.select %same, %bad, %b1 : i64
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1, %b2 : i64, i64
      } else {
        scf.yield %j, %bad : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    }
    llvm.call @free(%sel) : (!llvm.ptr) -> ()
    %e1 = arith.cmpi eq, %r#0, %k : i64
    %e2 = arith.cmpi eq, %r#1, %c0 : i64
    %ok = arith.andi %e1, %e2 : i1
    return %ok : i1
  }
  // obj_col_sum equals the wrapping i64 sum or the f64 sum in position
  // order from -0.0 (bit patterns), with the value count.
  func.func private @sum_ok(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %n: i64, %isf: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nz = arith.constant -9223372036854775808 : i64
    %acc0 = arith.select %isf, %nz, %c0 : i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %acc0) -> (i64) : i64 {
      %p = func.call @at(%ref, %i) : (!llvm.ptr, i64) -> !llvm.ptr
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
    %k = llvm.call @obj_col_sum(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %got = llvm.load %out : !llvm.ptr -> i64
    %e1 = arith.cmpi eq, %k, %n : i64
    %e2 = arith.cmpi eq, %got, %s : i64
    %ok = arith.andi %e1, %e2 : i1
    return %ok : i1
  }
  // dst[i] = src[i] + k for n values.
  func.func private @offset(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = func.call @at(%src, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %q = func.call @at(%dst, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %w = arith.addi %v, %k : i64
      llvm.store %w, %q : i64, !llvm.ptr
    }
    return
  }
  // Smallest of n i64 values.
  func.func private @vmin(%ref: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%m = %imax) -> (i64) : i64 {
      %p = func.call @at(%ref, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %m2 = arith.minsi %m, %v : i64
      scf.yield %m2 : i64
    }
    return %r : i64
  }
  // store_stat 38..41.
  func.func private @stats(%st: !llvm.ptr) -> (i64, i64, i64, i64) {
    %c38 = arith.constant 38 : i64
    %c39 = arith.constant 39 : i64
    %c40 = arith.constant 40 : i64
    %c41 = arith.constant 41 : i64
    %a = llvm.call @store_stat(%st, %c38) : (!llvm.ptr, i64) -> i64
    %b = llvm.call @store_stat(%st, %c39) : (!llvm.ptr, i64) -> i64
    %c = llvm.call @store_stat(%st, %c40) : (!llvm.ptr, i64) -> i64
    %d = llvm.call @store_stat(%st, %c41) : (!llvm.ptr, i64) -> i64
    return %a, %b, %c, %d : i64, i64, i64, i64
  }

  // ---- tests ----------------------------------------------------------------------
  func.func @test_store_tcol_roundtrip() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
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
    %c100 = arith.constant 100 : i64
    %einval = arith.constant -22 : i64
    %t = arith.constant true
    %f = arith.constant false
    %n = arith.constant 20000 : i64
    %nf = arith.constant 9000 : i64
    %cap = arith.constant 161600 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %ref = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %fref = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %s1 = arith.constant 1234567 : i64
      func.call @gen_i64(%ref, %n, %s1, %t) : (!llvm.ptr, i64, i64, i1) -> ()
      func.call @gen_f64(%fref, %nf, %s1, %t) : (!llvm.ptr, i64, i64, i1) -> ()
      %ki = layout.constant @ASSET_COL_I64
      %kf = layout.constant @ASSET_COL_F64
      %nb = arith.muli %n, %c8 : i64
      %nfb = arith.muli %nf, %c8 : i64
      %id = llvm.call @obj_create_kind(%st, %c0, %ki, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %fid = llvm.call @obj_create_kind(%st, %c1, %kf, %fref, %nfb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %cl = llvm.call @obj_class(%st, %id) : (!llvm.ptr, i64) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %cl, %ki, %c1) : (i64, i64, i64, i64) -> i64
      %q1 = func.call @same(%st, %id, %ref, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %q2 = func.call @same(%st, %fid, %fref, %nf) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %q12 = arith.andi %q1, %q2 : i1
      %a1 = llvm.call @t_expect(%a0, %q12, %c2) : (i64, i1, i64) -> i64
      // Whole values only; no media descriptor.
      %w1 = llvm.call @obj_write(%st, %id, %c4, %ref, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %w2 = llvm.call @obj_write(%st, %id, %c8, %ref, %c5) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %w3 = llvm.call @obj_truncate(%st, %id, %c12) : (!llvm.ptr, i64, i64) -> i64
      %dsz = layout.size @asset_desc
      %desc = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        %p = func.call @at(%desc, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %c1, %p : i64, !llvm.ptr
      }
      %w4 = llvm.call @obj_asset_set(%st, %id, %desc) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %w1, %einval, %c3) : (i64, i64, i64, i64) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %w2, %einval, %c4) : (i64, i64, i64, i64) -> i64
      %a4 = llvm.call @t_expect_eq(%a3, %w3, %einval, %c5) : (i64, i64, i64, i64) -> i64
      %a5 = llvm.call @t_expect_eq(%a4, %w4, %einval, %c6) : (i64, i64, i64, i64) -> i64
      // Append 100 values (taken from the start).
      %tail = func.call @at(%ref, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %c800 = arith.constant 800 : i64
      %mc = llvm.call @memcpy(%tail, %ref, %c800) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ap = llvm.call @obj_append(%st, %id, %ref, %c800) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n2 = arith.addi %n, %c100 : i64
      %nb2 = arith.muli %n2, %c8 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %ap, %nb2, %c7) : (i64, i64, i64, i64) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %a7 = llvm.call @t_expect_eq(%a6, %rm, %c0, %c8) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %q3 = func.call @same(%st2, %id, %ref, %n2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %q4 = func.call @same(%st2, %fid, %fref, %nf) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %q34 = arith.andi %q3, %q4 : i1
      %a8 = llvm.call @t_expect(%a7, %q34, %c9) : (i64, i1, i64) -> i64
      %cl2 = llvm.call @obj_class(%st2, %fid) : (!llvm.ptr, i64) -> i64
      %a9 = llvm.call @t_expect_eq(%a8, %cl2, %kf, %c10) : (i64, i64, i64, i64) -> i64
      %u1 = func.call @sum_ok(%st2, %id, %ref, %n2, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i1
      %u2 = func.call @sum_ok(%st2, %fid, %fref, %nf, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i1
      %u12 = arith.andi %u1, %u2 : i1
      %a10 = llvm.call @t_expect(%a9, %u12, %c11) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      llvm.call @free(%fref) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a10) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_tcol_scan() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c27 = arith.constant 27 : i64
    %c42 = arith.constant 42 : i64
    %imin = arith.constant -9223372036854775808 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %t = arith.constant true
    %f = arith.constant false
    %n = arith.constant 27576 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %nb = arith.muli %n, %c8 : i64
      %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %s1 = arith.constant 99991 : i64
      func.call @gen_i64(%ref, %n, %s1, %f) : (!llvm.ptr, i64, i64, i1) -> ()
      %ki = layout.constant @ASSET_COL_I64
      %id = llvm.call @obj_create_kind(%st, %c1, %ki, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %rm, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // Below every value: every block rejected, nothing loaded.
      %mn = func.call @vmin(%ref, %n) : (!llvm.ptr, i64) -> i64
      %mnm1 = arith.subi %mn, %c1 : i64
      %b0:4 = func.call @stats(%st2) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %l0 = llvm.call @extent_stat(%c0) : (i64) -> i64
      %e1 = func.call @scan_ok(%st2, %id, %ref, %n, %f, %imin, %mnm1) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %l1 = llvm.call @extent_stat(%c0) : (i64) -> i64
      %b1:4 = func.call @stats(%st2) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %d38 = arith.subi %b1#0, %b0#0 : i64
      %d39 = arith.subi %b1#1, %b0#1 : i64
      %d40 = arith.subi %b1#2, %b0#2 : i64
      %d41 = arith.subi %b1#3, %b0#3 : i64
      %dl = arith.subi %l1, %l0 : i64
      %p1 = arith.cmpi eq, %d38, %c27 : i64
      %o39 = arith.ori %d39, %d40 : i64
      %o41 = arith.ori %d41, %dl : i64
      %o = arith.ori %o39, %o41 : i64
      %p2 = arith.cmpi eq, %o, %c0 : i64
      %p12 = arith.andi %p1, %p2 : i1
      %p = arith.andi %p12, %e1 : i1
      %a1 = llvm.call @t_expect(%a0, %p, %c2) : (i64, i1, i64) -> i64
      // Everything: every block accepted whole.
      %e2 = func.call @scan_ok(%st2, %id, %ref, %n, %f, %imin, %imax) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %b2:4 = func.call @stats(%st2) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %e39 = arith.subi %b2#1, %b1#1 : i64
      %e41 = arith.subi %b2#3, %b1#3 : i64
      %v1 = arith.cmpi eq, %e39, %c27 : i64
      %v2 = arith.cmpi eq, %e41, %c0 : i64
      %v12 = arith.andi %v1, %v2 : i1
      %v = arith.andi %v12, %e2 : i1
      %a2 = llvm.call @t_expect(%a1, %v, %c3) : (i64, i1, i64) -> i64
      // Selective ranges: the constant 42, chunk 0's narrow range, random
      // ranges between two values.
      %g1 = func.call @scan_ok(%st2, %id, %ref, %n, %f, %c42, %c42) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %lo2 = arith.constant -900 : i64
      %hi2 = arith.constant -800 : i64
      %g2 = func.call @scan_ok(%st2, %id, %ref, %n, %f, %lo2, %hi2) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %c12v = arith.constant 12 : i64
      %s2 = arith.constant 424242 : i64
      %g3:2 = scf.for %k = %c0 to %c12v step %c1 iter_args(%all = %t, %x = %s2) -> (i1, i64) : i64 {
        %y1 = func.call @xs(%x) : (i64) -> i64
        %y2 = func.call @xs(%y1) : (i64) -> i64
        %i1 = arith.remui %y1, %n : i64
        %i2 = arith.remui %y2, %n : i64
        %pa = func.call @at(%ref, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
        %pb = func.call @at(%ref, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
        %va = llvm.load %pa : !llvm.ptr -> i64
        %vb = llvm.load %pb : !llvm.ptr -> i64
        %lo = arith.minsi %va, %vb : i64
        %hi = arith.maxsi %va, %vb : i64
        %e = func.call @scan_ok(%st2, %id, %ref, %n, %f, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
        %a = arith.andi %all, %e : i1
        scf.yield %a, %y2 : i1, i64
      }
      %b3:4 = func.call @stats(%st2) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %f40 = arith.subi %b3#2, %b2#2 : i64
      %f41 = arith.subi %b3#3, %b2#3 : i64
      %h1 = arith.cmpi sgt, %f40, %c0 : i64
      %h2 = arith.cmpi eq, %f41, %c0 : i64
      %g12 = arith.andi %g1, %g2 : i1
      %g123 = arith.andi %g12, %g3#0 : i1
      %h12 = arith.andi %h1, %h2 : i1
      %h = arith.andi %g123, %h12 : i1
      %a3 = llvm.call @t_expect(%a2, %h, %c4) : (i64, i1, i64) -> i64
      %u = func.call @sum_ok(%st2, %id, %ref, %n, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i1
      %a4 = llvm.call @t_expect(%a3, %u, %c5) : (i64, i1, i64) -> i64
      // Cached chunks are scanned decoded.
      %rd = func.call @same(%st2, %id, %ref, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %e3 = func.call @scan_ok(%st2, %id, %ref, %n, %f, %lo2, %hi2) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %b4:4 = func.call @stats(%st2) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %j41 = arith.subi %b4#3, %b3#3 : i64
      %k1 = arith.cmpi eq, %j41, %c4 : i64
      %k2 = arith.andi %k1, %rd : i1
      %k3 = arith.andi %k2, %e3 : i1
      %a5 = llvm.call @t_expect(%a4, %k3, %c6) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a5) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_tcol_f64() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    %n = arith.constant 17000 : i64
    %nblk = arith.constant 17 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %nb = arith.muli %n, %c8 : i64
      %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %s1 = arith.constant 777 : i64
      func.call @gen_f64(%ref, %n, %s1, %t) : (!llvm.ptr, i64, i64, i1) -> ()
      %kf = layout.constant @ASSET_COL_F64
      %id = llvm.call @obj_create_kind(%st, %c0, %kf, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %rm, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // Empty: [1e30, 1e31] misses every block but the first (specials);
      // nothing is cached yet, so no chunk is scanned decoded.
      %e30 = arith.constant 1.0e30 : f64
      %e31 = arith.constant 1.0e31 : f64
      %lo1 = arith.bitcast %e30 : f64 to i64
      %hi1 = arith.bitcast %e31 : f64 to i64
      %b0:4 = func.call @stats(%st2) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %g1 = func.call @scan_ok(%st2, %id, %ref, %n, %t, %lo1, %hi1) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %b1:4 = func.call @stats(%st2) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %d38 = arith.subi %b1#0, %b0#0 : i64
      %d41 = arith.subi %b1#3, %b0#3 : i64
      %nb1 = arith.subi %nblk, %c1 : i64
      %p1 = arith.cmpi uge, %d38, %nb1 : i64
      %p2 = arith.cmpi eq, %d41, %c0 : i64
      %p12 = arith.andi %p1, %p2 : i1
      %p = arith.andi %p12, %g1 : i1
      %a2 = llvm.call @t_expect(%a0, %p, %c3) : (i64, i1, i64) -> i64
      // Selective, everything (NaN never matches), both zeros, NaN bound.
      %one = arith.constant 1.0 : f64
      %two = arith.constant 25.5 : f64
      %lo2 = arith.bitcast %one : f64 to i64
      %hi2 = arith.bitcast %two : f64 to i64
      %g2 = func.call @scan_ok(%st2, %id, %ref, %n, %t, %lo2, %hi2) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %ninf = arith.constant -4503599627370496 : i64
      %pinf = arith.constant 9218868437227405312 : i64
      %g3 = func.call @scan_ok(%st2, %id, %ref, %n, %t, %ninf, %pinf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %g4 = func.call @scan_ok(%st2, %id, %ref, %n, %t, %c0, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %nan = arith.constant 9221120237041090560 : i64
      %g5 = func.call @scan_ok(%st2, %id, %ref, %n, %t, %nan, %pinf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %g23 = arith.andi %g2, %g3 : i1
      %g45 = arith.andi %g4, %g5 : i1
      %g = arith.andi %g23, %g45 : i1
      %a3 = llvm.call @t_expect(%a2, %g, %c4) : (i64, i1, i64) -> i64
      %u = func.call @sum_ok(%st2, %id, %ref, %n, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i1
      %a4 = llvm.call @t_expect(%a3, %u, %c5) : (i64, i1, i64) -> i64
      %q = func.call @same(%st2, %id, %ref, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %a5 = llvm.call @t_expect(%a4, %q, %c2) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a5) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_tcol_overwrite() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %t = arith.constant true
    %f = arith.constant false
    %n = arith.constant 16384 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %nb = arith.muli %n, %c8 : i64
      %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %s1 = arith.constant 31337 : i64
      func.call @gen_i64(%ref, %n, %s1, %f) : (!llvm.ptr, i64, i64, i1) -> ()
      %ki = layout.constant @ASSET_COL_I64
      %id = llvm.call @obj_create_kind(%st, %c0, %ki, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %del0 = llvm.call @store_stat(%st, %c5) : (!llvm.ptr, i64) -> i64
      // One value inside chunk 0 and three across the chunk boundary.
      %big = arith.constant 123456789 : i64
      %pos = arith.constant 5000 : i64
      %pp = func.call @at(%ref, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %big, %pp : i64, !llvm.ptr
      %off = arith.muli %pos, %c8 : i64
      %w1 = llvm.call @obj_write(%st, %id, %off, %pp, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %pos2 = arith.constant 8191 : i64
      %pq = func.call @at(%ref, %pos2) : (!llvm.ptr, i64) -> !llvm.ptr
      %neg = arith.constant -5555555 : i64
      scf.for %i = %c0 to %c3 step %c1 : i64 {
        %p = func.call @at(%pq, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %neg, %p : i64, !llvm.ptr
      }
      %off2 = arith.muli %pos2, %c8 : i64
      %w2 = llvm.call @obj_write(%st, %id, %off2, %pq, %c24) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %del1 = llvm.call @store_stat(%st, %c5) : (!llvm.ptr, i64) -> i64
      %q1 = arith.cmpi eq, %w1, %c8 : i64
      %q2 = arith.cmpi eq, %w2, %c24 : i64
      %q3 = arith.cmpi eq, %del1, %del0 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q = arith.andi %q12, %q3 : i1
      %a0 = llvm.call @t_expect(%c0, %q, %c1) : (i64, i1, i64) -> i64
      %e1 = func.call @scan_ok(%st, %id, %ref, %n, %f, %big, %big) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %e2 = func.call @scan_ok(%st, %id, %ref, %n, %f, %neg, %neg) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %s = func.call @same(%st, %id, %ref, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %e12 = arith.andi %e1, %e2 : i1
      %e = arith.andi %e12, %s : i1
      %a1 = llvm.call @t_expect(%a0, %e, %c2) : (i64, i1, i64) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %e3 = func.call @scan_ok(%st2, %id, %ref, %n, %f, %big, %big) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %e4 = func.call @scan_ok(%st2, %id, %ref, %n, %f, %neg, %neg) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %s2 = func.call @same(%st2, %id, %ref, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %e34 = arith.andi %e3, %e4 : i1
      %ee = arith.andi %e34, %s2 : i1
      %rmok = arith.cmpi eq, %rm, %c0 : i64
      %ee2 = arith.andi %ee, %rmok : i1
      %a2 = llvm.call @t_expect(%a1, %ee2, %c3) : (i64, i1, i64) -> i64
      // Cut 100 values: scans see the shorter column.
      %c100 = arith.constant 100 : i64
      %nt = arith.subi %n, %c100 : i64
      %ntb = arith.muli %nt, %c8 : i64
      %tr = llvm.call @obj_truncate(%st2, %id, %ntb) : (!llvm.ptr, i64, i64) -> i64
      %imin = arith.constant -9223372036854775808 : i64
      %imax = arith.constant 9223372036854775807 : i64
      %e5 = func.call @scan_ok(%st2, %id, %ref, %nt, %f, %imin, %imax) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %e6 = func.call @scan_ok(%st2, %id, %ref, %nt, %f, %neg, %neg) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %trok = arith.cmpi eq, %tr, %c0 : i64
      %e56 = arith.andi %e5, %e6 : i1
      %e7 = arith.andi %e56, %trok : i1
      %a3 = llvm.call @t_expect(%a2, %e7, %c4) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a3) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_tcol_crypt() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c28 = arith.constant 28 : i64
    %t = arith.constant true
    %f = arith.constant false
    %n = arith.constant 20000 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %pw = llvm.mlir.addressof @pw : !llvm.ptr
      %en = llvm.call @store_crypt_enable(%st, %pw, %c28) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %en, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %nb = arith.muli %n, %c8 : i64
      %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %fref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %s1 = arith.constant 4242 : i64
      func.call @gen_i64(%ref, %n, %s1, %f) : (!llvm.ptr, i64, i64, i1) -> ()
      func.call @gen_f64(%fref, %n, %s1, %t) : (!llvm.ptr, i64, i64, i1) -> ()
      %ki = layout.constant @ASSET_COL_I64
      %kf = layout.constant @ASSET_COL_F64
      %id = llvm.call @obj_create_kind(%st, %c0, %ki, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %fid = llvm.call @obj_create_kind(%st, %c1, %kf, %fref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b0:4 = func.call @stats(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %lo = arith.constant -950 : i64
      %hi = arith.constant 100000 : i64
      %e1 = func.call @scan_ok(%st, %id, %ref, %n, %f, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %flo = arith.constant -10.0 : f64
      %fhi = arith.constant 300.25 : f64
      %flob = arith.bitcast %flo : f64 to i64
      %fhib = arith.bitcast %fhi : f64 to i64
      %e2 = func.call @scan_ok(%st, %fid, %fref, %n, %t, %flob, %fhib) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %b1:4 = func.call @stats(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %d41 = arith.subi %b1#3, %b0#3 : i64
      %s38 = arith.subi %b1#0, %b0#0 : i64
      %s39 = arith.subi %b1#1, %b0#1 : i64
      %s40 = arith.subi %b1#2, %b0#2 : i64
      %s0 = arith.addi %s38, %s39 : i64
      %sall = arith.addi %s0, %s40 : i64
      // 20 blocks per column.
      %c40 = arith.constant 40 : i64
      %p1 = arith.cmpi eq, %d41, %c0 : i64
      %p2 = arith.cmpi eq, %sall, %c40 : i64
      %e12 = arith.andi %e1, %e2 : i1
      %p12 = arith.andi %p1, %p2 : i1
      %p = arith.andi %e12, %p12 : i1
      %a1 = llvm.call @t_expect(%a0, %p, %c2) : (i64, i1, i64) -> i64
      %q1 = func.call @same(%st, %id, %ref, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %q2 = func.call @same(%st, %fid, %fref, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %q = arith.andi %q1, %q2 : i1
      %a2 = llvm.call @t_expect(%a1, %q, %c3) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      llvm.call @free(%fref) : (!llvm.ptr) -> ()
      %x = func.call @done(%st, %a2) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_tcol_clean() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 240000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c96 = arith.constant 96 : i64
    %t = arith.constant true
    %f = arith.constant false
    %n = arith.constant 8192 : i64
    %imin = arith.constant -9223372036854775808 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %nb = arith.muli %n, %c8 : i64
      %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %junk = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      // Pattern 1 (40-bit spread) for every chunk: 8192 values of chunk 1.
      %ki = layout.constant @ASSET_COL_I64
      %gb = arith.constant 16384 : i64
      %tmp8 = arith.muli %gb, %c8 : i64
      %big = llvm.call @alloc(%tmp8) : (i64) -> !llvm.ptr
      %s1 = arith.constant 5150 : i64
      func.call @gen_i64(%big, %gb, %s1, %f) : (!llvm.ptr, i64, i64, i1) -> ()
      %src = func.call @at(%big, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %mc = llvm.call @memcpy(%ref, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %s2 = arith.constant 6160 : i64
      func.call @gen_i64(%big, %gb, %s2, %f) : (!llvm.ptr, i64, i64, i1) -> ()
      %mc2 = llvm.call @memcpy(%junk, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      // Kept columns interleaved with deleted ones, every column's values
      // distinct (offset by its round), so none is deduplicated.
      %first = scf.for %k = %c0 to %c96 step %c1 iter_args(%fid = %c0) -> (i64) : i64 {
        func.call @offset(%big, %ref, %n, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %keep = llvm.call @obj_create_kind(%st, %c0, %ki, %big, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        func.call @offset(%big, %junk, %n, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %j = llvm.call @obj_create_kind(%st, %c0, %ki, %big, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %d = llvm.call @obj_delete(%st, %j) : (!llvm.ptr, i64) -> i64
        %isfirst = arith.cmpi eq, %k, %c0 : i64
        %nf = arith.select %isfirst, %keep, %fid : i64
        scf.yield %nf : i64
      }
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      llvm.call @store_set_cold_age(%st, %c0) : (!llvm.ptr, i64) -> ()
      %rc0 = llvm.call @store_stat(%st, %c12) : (!llvm.ptr, i64) -> i64
      %rl0 = llvm.call @store_stat(%st, %c11) : (!llvm.ptr, i64) -> i64
      %cl = llvm.call @store_clean(%st, %c8) : (!llvm.ptr, i64) -> i64
      %rc1 = llvm.call @store_stat(%st, %c12) : (!llvm.ptr, i64) -> i64
      %rl1 = llvm.call @store_stat(%st, %c11) : (!llvm.ptr, i64) -> i64
      %w1 = arith.cmpi sgt, %cl, %c0 : i64
      %w2 = arith.cmpi eq, %rc1, %rc0 : i64
      %w3 = arith.cmpi sgt, %rl1, %rl0 : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w = arith.andi %w12, %w3 : i1
      %a0 = llvm.call @t_expect(%c0, %w, %c1) : (i64, i1, i64) -> i64
      // The kept columns: still typed (encoded scans), still exact.
      %b0:4 = func.call @stats(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %e1 = func.call @scan_ok(%st, %first, %ref, %n, %f, %imin, %imax) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %b1:4 = func.call @stats(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %d39 = arith.subi %b1#1, %b0#1 : i64
      %d41 = arith.subi %b1#3, %b0#3 : i64
      %p1 = arith.cmpi eq, %d39, %c8 : i64
      %p2 = arith.cmpi eq, %d41, %c0 : i64
      %p12 = arith.andi %p1, %p2 : i1
      %p = arith.andi %p12, %e1 : i1
      %a1 = llvm.call @t_expect(%a0, %p, %c2) : (i64, i1, i64) -> i64
      %all = scf.for %k = %c0 to %c96 step %c1 iter_args(%acc = %t) -> (i1) : i64 {
        %k2 = arith.muli %k, %c2 : i64
        %oid = arith.addi %first, %k2 : i64
        func.call @offset(%big, %ref, %n, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %s = func.call @same(%st, %oid, %big, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %a = arith.andi %acc, %s : i1
        scf.yield %a : i1
      }
      %a2 = llvm.call @t_expect(%a1, %all, %c3) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      llvm.call @free(%junk) : (!llvm.ptr) -> ()
      llvm.call @free(%big) : (!llvm.ptr) -> ()
      %x = func.call @done(%st, %a2) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  // Builds prefix || word || suffix (NUL-terminated) into buf.
  // n doubles 1 + u x 7.3 for uniform u in [0, 1) (full random mantissas).
  func.func private @gen_real(%buf: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %ulp = arith.constant 1.1102230246251565e-16 : f64
    %span = arith.constant 7.3 : f64
    %one = arith.constant 1.0 : f64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %y = func.call @xs(%x) : (i64) -> i64
      %m = arith.shrui %y, %c11 : i64
      %mf = arith.uitofp %m : i64 to f64
      %u = arith.mulf %mf, %ulp : f64
      %s = arith.mulf %u, %span : f64
      %v = arith.addf %s, %one : f64
      %p = func.call @at(%buf, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %p : f64, !llvm.ptr
      scf.yield %y : i64
    }
    return
  }
  // Blocks of the typed extent at enc (nblk) whose @ef has @TCOL_RD.
  func.func private @rd_blocks(%enc: !llvm.ptr, %nblk: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hs = layout.size @tcol_hdr
    %bs = layout.size @tcol_blk
    %krd = layout.constant @TCOL_RD
    %r = scf.for %b = %c0 to %nblk step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %o0 = arith.muli %b, %bs : i64
      %o = arith.addi %o0, %hs : i64
      %bp = llvm.getelementptr %enc[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ef16 = layout.load %bp, @tcol_blk::@ef : !llvm.ptr -> i16
      %ef = arith.extui %ef16 : i16 to i64
      %f = arith.andi %ef, %krd : i64
      %is = arith.cmpi ne, %f, %c0 : i64
      %k1 = arith.addi %k, %c1 : i64
      %k2 = arith.select %is, %k1, %k : i64
      scf.yield %k2 : i64
    }
    return %r : i64
  }
  func.func @test_tcol_alprd() -> i64 attributes {test.pure} {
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
    %c160 = arith.constant 160 : i64
    %ebad = arith.constant -74 : i64
    %z32 = arith.constant 0 : i32
    %n = layout.constant @TCOL_CHUNK
    %nblk = arith.constant 8 : i64
    %kf = layout.constant @TCOL_F64
    %nb = arith.muli %n, %c8 : i64
    %src = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    // Values without a decimal form, the specials in front.
    %s1 = arith.constant 987654321 : i64
    func.call @gen_real(%src, %n, %s1) : (!llvm.ptr, i64, i64) -> ()
    %sp = llvm.mlir.addressof @specials : !llvm.ptr
    %m0 = llvm.call @memcpy(%src, %sp, %c160) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %len = llvm.call @tcol_encode(%src, %nb, %kf, %enc, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %pos = arith.cmpi sgt, %len, %c0 : i64
    %small = arith.cmpi slt, %len, %nb : i64
    %sz = arith.andi %pos, %small : i1
    %a0 = llvm.call @t_expect(%c0, %sz, %c1) : (i64, i1, i64) -> i64
    %nrd = func.call @rd_blocks(%enc, %nblk) : (!llvm.ptr, i64) -> i64
    %a1 = llvm.call @t_expect_eq(%a0, %nrd, %nblk, %c2) : (i64, i64, i64, i64) -> i64
    %d = llvm.call @tcol_decode(%enc, %len, %dec, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = llvm.call @t_expect_eq(%a1, %d, %nb, %c3) : (i64, i64, i64, i64) -> i64
    %mc = llvm.call @memcmp(%dec, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq = arith.cmpi eq, %mc, %z32 : i32
    %a3 = llvm.call @t_expect(%a2, %eq, %c4) : (i64, i1, i64) -> i64
    // A dictionary size of 9 in block 0 is rejected.
    %hs = layout.size @tcol_hdr
    %bp = llvm.getelementptr %enc[%hs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ef16 = layout.load %bp, @tcol_blk::@ef : !llvm.ptr -> i16
    %mask = arith.constant -3841 : i16
    %nine = arith.constant 2304 : i16
    %efm = arith.andi %ef16, %mask : i16
    %efb = arith.ori %efm, %nine : i16
    layout.store %efb, %bp, @tcol_blk::@ef : i16, !llvm.ptr
    %d2 = llvm.call @tcol_decode(%enc, %len, %dec, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a4 = llvm.call @t_expect_eq(%a3, %d2, %ebad, %c5) : (i64, i64, i64, i64) -> i64
    // Decimals stay ALP.
    %f = arith.constant false
    func.call @gen_f64(%src, %n, %s1, %f) : (!llvm.ptr, i64, i64, i1) -> ()
    %len2 = llvm.call @tcol_encode(%src, %nb, %kf, %enc, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %pos2 = arith.cmpi sgt, %len2, %c0 : i64
    %a5 = llvm.call @t_expect(%a4, %pos2, %c6) : (i64, i1, i64) -> i64
    %nrd2 = func.call @rd_blocks(%enc, %nblk) : (!llvm.ptr, i64) -> i64
    %a6 = llvm.call @t_expect_eq(%a5, %nrd2, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %d3 = llvm.call @tcol_decode(%enc, %len2, %dec, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %mc2 = llvm.call @memcmp(%dec, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq2 = arith.cmpi eq, %mc2, %z32 : i32
    %ok3 = arith.cmpi eq, %d3, %nb : i64
    %both = arith.andi %eq2, %ok3 : i1
    %a7 = llvm.call @t_expect(%a6, %both, %c8) : (i64, i1, i64) -> i64
    // What a choice fixed per column type would store (spec 41.5): ALP
    // alone leaves the first chunk raw; ALP-RD alone on the decimals costs
    // the sampled bits per 1024 values, eight blocks.
    %params = llvm.call @alloc(%c160) : (i64) -> !llvm.ptr
    %k1024 = arith.constant 1024 : i64
    %rdbits = llvm.call @alprd_sample(%src, %k1024, %params) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rdbytes = arith.divsi %rdbits, %c8 : i64
    %rdall = arith.muli %rdbytes, %nblk : i64
    llvm.call @free(%params) : (!llvm.ptr) -> ()
    %mrd = llvm.mlir.addressof @m_rd : !llvm.ptr
    llvm.call @puts(%mrd) : (!llvm.ptr) -> ()
    llvm.call @putu64(%len) : (i64) -> ()
    %mrd2 = llvm.mlir.addressof @m_rd2 : !llvm.ptr
    llvm.call @puts(%mrd2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nb) : (i64) -> ()
    %mdec = llvm.mlir.addressof @m_dec : !llvm.ptr
    llvm.call @puts(%mdec) : (!llvm.ptr) -> ()
    llvm.call @putu64(%len2) : (i64) -> ()
    %mdec2 = llvm.mlir.addressof @m_dec2 : !llvm.ptr
    llvm.call @puts(%mdec2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%rdall) : (i64) -> ()
    %mb = llvm.mlir.addressof @m_b : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %a7 : i64
  }
  func.func private @line(%buf: !llvm.ptr, %prefix: !llvm.ptr, %word: !llvm.ptr, %wl: i64, %suffix: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %pl = llvm.call @strlen(%prefix) : (!llvm.ptr) -> i64
    %sl = llvm.call @strlen(%suffix) : (!llvm.ptr) -> i64
    %m1 = llvm.call @memcpy(%buf, %prefix, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p2 = llvm.getelementptr %buf[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%p2, %word, %wl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p3 = llvm.getelementptr %p2[%wl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sl1 = arith.addi %sl, %c1 : i64
    %m3 = llvm.call @memcpy(%p3, %suffix, %sl1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %buf : !llvm.ptr
  }
  // Runs a `create` line: (status, id word, its length) from
  // `created 0x<id> (...`.
  func.func private @create(%l: !llvm.ptr, %outb: !llvm.ptr) -> (i64, !llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %sp = arith.constant 32 : i8
    %r:2 = func.call @t_sh_capture(%l, %outb, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %w = llvm.getelementptr %outb[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %rest = arith.subi %r#1, %c8 : i64
    %len = scf.while (%i = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %rest : i64
      %go = scf.if %in -> (i1) {
        %p = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %p : !llvm.ptr -> i8
        %ne = arith.cmpi ne, %ch, %sp : i8
        scf.yield %ne : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    // The output starts with "created ".
    %pc = llvm.mlir.addressof @p_created : !llvm.ptr
    %mc = llvm.call @memcmp(%outb, %pc, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %pre = arith.cmpi eq, %mc, %z32 : i32
    %some = arith.cmpi sgt, %len, %c0 : i64
    %good = arith.andi %pre, %some : i1
    %st = arith.select %good, %r#0, %c1 : i64
    return %st, %w, %len : i64, !llvm.ptr, i64
  }

  func.func @test_store_tcol_shell() -> i64 attributes {test.cases = "store"} {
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
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %nost -> (i64) {
      %m = llvm.mlir.addressof @m_nostore : !llvm.ptr
      llvm.call @stt_say(%m, %c0) : (!llvm.ptr, i64) -> ()
      scf.yield %c1 : i64
    } else {
      %o1 = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %o2 = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %lb = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %lc = llvm.mlir.addressof @l_create : !llvm.ptr
      %ci:3 = func.call @create(%lc, %o1) : (!llvm.ptr, !llvm.ptr) -> (i64, !llvm.ptr, i64)
      %a0 = llvm.call @t_expect_eq(%c0, %ci#0, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %ls = llvm.mlir.addressof @l_scan : !llvm.ptr
      %la = llvm.mlir.addressof @l_append : !llvm.ptr
      %lu = llvm.mlir.addressof @l_sum : !llvm.ptr
      %as = llvm.mlir.addressof @a_scan : !llvm.ptr
      %aa = llvm.mlir.addressof @a_append : !llvm.ptr
      %an = llvm.mlir.addressof @a_none : !llvm.ptr
      %os = llvm.mlir.addressof @o_scan : !llvm.ptr
      %oa = llvm.mlir.addressof @o_append : !llvm.ptr
      %ou = llvm.mlir.addressof @o_sum : !llvm.ptr
      %os2 = llvm.mlir.addressof @o_scan2 : !llvm.ptr
      %l1 = func.call @line(%lb, %ls, %ci#1, %ci#2, %as) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e1 = func.call @t_sh_expect(%l1, %c0, %os) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a1 = llvm.call @t_expect(%a0, %e1, %c3) : (i64, i1, i64) -> i64
      %l2 = func.call @line(%lb, %la, %ci#1, %ci#2, %aa) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e2 = func.call @t_sh_expect(%l2, %c0, %oa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a2 = llvm.call @t_expect(%a1, %e2, %c4) : (i64, i1, i64) -> i64
      %l3 = func.call @line(%lb, %lu, %ci#1, %ci#2, %an) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e3 = func.call @t_sh_expect(%l3, %c0, %ou) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a3 = llvm.call @t_expect(%a2, %e3, %c5) : (i64, i1, i64) -> i64
      %l4 = func.call @line(%lb, %ls, %ci#1, %ci#2, %as) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e4 = func.call @t_sh_expect(%l4, %c0, %os2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a4 = llvm.call @t_expect(%a3, %e4, %c6) : (i64, i1, i64) -> i64
      // f64.
      %lcf = llvm.mlir.addressof @l_createf : !llvm.ptr
      %cf:3 = func.call @create(%lcf, %o2) : (!llvm.ptr, !llvm.ptr) -> (i64, !llvm.ptr, i64)
      %a5 = llvm.call @t_expect_eq(%a4, %cf#0, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %ouf = llvm.mlir.addressof @o_sumf : !llvm.ptr
      %l5 = func.call @line(%lb, %lu, %cf#1, %cf#2, %an) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e5 = func.call @t_sh_expect(%l5, %c0, %ouf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a6 = llvm.call @t_expect(%a5, %e5, %c8) : (i64, i1, i64) -> i64
      %asf = llvm.mlir.addressof @a_scanf : !llvm.ptr
      %osf = llvm.mlir.addressof @o_scanf : !llvm.ptr
      %l6 = func.call @line(%lb, %ls, %cf#1, %cf#2, %asf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e6 = func.call @t_sh_expect(%l6, %c0, %osf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a7 = llvm.call @t_expect(%a6, %e6, %c9) : (i64, i1, i64) -> i64
      // Malformed: the usage, a failure status.
      %lbad = llvm.mlir.addressof @l_bad : !llvm.ptr
      %bad:2 = func.call @t_sh_capture(%lbad, %o2, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %failed = arith.cmpi ne, %bad#0, %c0 : i64
      %a8 = llvm.call @t_expect(%a7, %failed, %c10) : (i64, i1, i64) -> i64
      llvm.call @free(%o1) : (!llvm.ptr) -> ()
      llvm.call @free(%o2) : (!llvm.ptr) -> ()
      llvm.call @free(%lb) : (!llvm.ptr) -> ()
      %bd = arith.cmpi ne, %a8, %c0 : i64
      scf.if %bd {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a8) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a8 : i64
    }
    return %r : i64
  }
  // ---- typed tables (store/tcoltab.mlir) ---------------------------------------
  // rows rows of k columns: c0 increasing times, c1 = c0 + a byte, the
  // others random words and `mask`.
  func.func private @gen_tab(%buf: !llvm.ptr, %rows: i64, %k: i64, %seed: i64, %mask: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %c1023 = arith.constant 1023 : i64
    %base = arith.constant 1000000000000 : i64
    %r:2 = scf.for %i = %c0 to %rows step %c1 iter_args(%t = %base, %x = %seed) -> (i64, i64) : i64 {
      %x1 = func.call @xs(%x) : (i64) -> i64
      %dt = arith.andi %x1, %c1023 : i64
      %t2 = arith.addi %t, %dt : i64
      %x2 = func.call @xs(%x1) : (i64) -> i64
      %dd = arith.andi %x2, %c255 : i64
      %e = arith.addi %t2, %dd : i64
      %row = arith.muli %i, %k : i64
      %p0 = func.call @at(%buf, %row) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %t2, %p0 : i64, !llvm.ptr
      %r1 = arith.addi %row, %c1 : i64
      %p1 = func.call @at(%buf, %r1) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %e, %p1 : i64, !llvm.ptr
      %xl = scf.for %j = %c2 to %k step %c1 iter_args(%y = %x2) -> (i64) : i64 {
        %y1 = func.call @xs(%y) : (i64) -> i64
        %rj = arith.addi %row, %j : i64
        %pj = func.call @at(%buf, %rj) : (!llvm.ptr, i64) -> !llvm.ptr
        %ym = arith.andi %y1, %mask : i64
        llvm.store %ym, %pj : i64, !llvm.ptr
        scf.yield %y1 : i64
      }
      scf.yield %t2, %xl : i64, i64
    }
    return
  }
  // obj_tab_scan of column col equals brute force over ref (rows x k).
  func.func private @tab_scan_ok(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %rows: i64, %k: i64, %col: i64, %lo: i64, %hi: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %rows1 = arith.addi %rows, %c1 : i64
    %sb = arith.muli %rows1, %c8 : i64
    %sel = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %got = llvm.call @obj_tab_scan(%st, %id, %col, %lo, %hi, %sel, %rows) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %true_c = arith.constant true
    %ok:2 = scf.for %r = %c0 to %rows step %c1 iter_args(%n = %c0, %good = %true_c) -> (i64, i1) : i64 {
      %rk = arith.muli %r, %k : i64
      %i = arith.addi %rk, %col : i64
      %p = func.call @at(%ref, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %f = arith.constant false
      %in = func.call @match(%f, %v, %lo, %hi) : (i1, i64, i64, i64) -> i1
      %y:2 = scf.if %in -> (i64, i1) {
        %inside = arith.cmpi slt, %n, %got : i64
        %same = scf.if %inside -> (i1) {
          %q = func.call @at(%sel, %n) : (!llvm.ptr, i64) -> !llvm.ptr
          %w = llvm.load %q : !llvm.ptr -> i64
          %e = arith.cmpi eq, %w, %r : i64
          scf.yield %e : i1
        } else {
          %ff = arith.constant false
          scf.yield %ff : i1
        }
        %g2 = arith.andi %good, %same : i1
        %n2 = arith.addi %n, %c1 : i64
        scf.yield %n2, %g2 : i64, i1
      } else {
        scf.yield %n, %good : i64, i1
      }
      scf.yield %y#0, %y#1 : i64, i1
    }
    llvm.call @free(%sel) : (!llvm.ptr) -> ()
    %cnt = arith.cmpi eq, %ok#0, %got : i64
    %r = arith.andi %cnt, %ok#1 : i1
    return %r : i1
  }
  func.func private @tab_sum_ok(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %rows: i64, %k: i64, %col: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @obj_tab_sum(%st, %id, %col, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %want = scf.for %r = %c0 to %rows step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %rk = arith.muli %r, %k : i64
      %i = arith.addi %rk, %col : i64
      %p = func.call @at(%ref, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    %got = llvm.load %out : !llvm.ptr -> i64
    %okn = arith.cmpi eq, %n, %rows : i64
    %oks = arith.cmpi eq, %got, %want : i64
    %r = arith.andi %okn, %oks : i1
    return %r : i1
  }
  // Value of column col at row r of ref.
  func.func private @tval(%ref: !llvm.ptr, %k: i64, %r: i64, %col: i64) -> i64 {
    %rk = arith.muli %r, %k : i64
    %i = arith.addi %rk, %col : i64
    %p = func.call @at(%ref, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  // tcol_tab_encode / tcol_tab_decode of n values for every k and phase:
  // the number of failures.
  func.func private @tab_codec(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c65536 = arith.constant 65536 : i64
    %ktab = arith.constant 3 : i64
    %src = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %bad = scf.for %k = %c2 to %c17 step %c1 iter_args(%fails = %c0) -> (i64) : i64 {
      %f2 = scf.for %ph = %c0 to %k step %c1 iter_args(%fl = %fails) -> (i64) : i64 {
        // n values: a short chunk whose length is not whole rows.
        %c8192 = arith.constant 8192 : i64
        %c97 = arith.constant 97 : i64
        %kp = arith.muli %k, %c97 : i64
        %kp2 = arith.addi %kp, %ph : i64
        %n = arith.subi %c8192, %kp2 : i64
        %rows0 = arith.divui %n, %k : i64
        %rows = arith.addi %rows0, %c1 : i64
        %seed = arith.addi %kp2, %c17 : i64
        // Narrow other columns: a column's last block in a chunk packs a
        // whole block's words, so random words would not store smaller
        // than raw at large k.
        %narrow = arith.constant 65535 : i64
        func.call @gen_tab(%src, %rows, %k, %seed, %narrow) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %llen = arith.muli %n, %c8 : i64
        %k8 = arith.shli %k, %c8 : i64
        %ct = arith.ori %ktab, %k8 : i64
        // chunk index with (chunk x 8192) mod k == ph: chunk ph x inverse
        // is not needed; search the first.
        %ch = scf.for %c = %c0 to %c17 step %c1 iter_args(%f = %c17) -> (i64) : i64 {
          %pc = arith.muli %c, %c8192 : i64
          %m = arith.remui %pc, %k : i64
          %hit = arith.cmpi eq, %m, %ph : i64
          %none = arith.cmpi eq, %f, %c17 : i64
          %take = arith.andi %hit, %none : i1
          %f2 = arith.select %take, %c, %f : i64
          scf.yield %f2 : i64
        }
        %found = arith.cmpi ne, %ch, %c17 : i64
        %one = scf.if %found -> (i64) {
          %sl = llvm.call @tcol_tab_encode(%st, %src, %llen, %ct, %ch, %enc, %llen) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
          %eok = arith.cmpi sgt, %sl, %c0 : i64
          %x = scf.if %eok -> (i64) {
            %d = llvm.call @tcol_tab_decode(%enc, %sl, %dec, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %dok = arith.cmpi eq, %d, %llen : i64
            %mc = llvm.call @memcmp(%dec, %src, %llen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
            %z32 = arith.constant 0 : i32
            %same = arith.cmpi eq, %mc, %z32 : i32
            %good = arith.andi %dok, %same : i1
            // A corrupt column count is rejected.
            %kp16 = llvm.getelementptr %enc[16] : (!llvm.ptr) -> !llvm.ptr, i8
            %k16 = llvm.load %kp16 : !llvm.ptr -> i16
            %big = arith.constant 99 : i16
            llvm.store %big, %kp16 : i16, !llvm.ptr
            %d2 = llvm.call @tcol_tab_decode(%enc, %sl, %dec, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            llvm.store %k16, %kp16 : i16, !llvm.ptr
            %ebad = arith.constant -74 : i64
            %rej = arith.cmpi eq, %d2, %ebad : i64
            %all = arith.andi %good, %rej : i1
            %v = arith.select %all, %c0, %c1 : i64
            scf.yield %v : i64
          } else {
            scf.yield %c1 : i64
          }
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %fl2 = arith.addi %fl, %one : i64
        scf.yield %fl2 : i64
      }
      scf.yield %f2 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %bad : i64
  }

  func.func @test_store_tab_roundtrip() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 240000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c38 = arith.constant 38 : i64
    %c39 = arith.constant 39 : i64
    %c40 = arith.constant 40 : i64
    %c80 = arith.constant 80 : i64
    %c81 = arith.constant 81 : i64
    %c82 = arith.constant 82 : i64
    %slow = arith.constant 100000 : i64
    %rows = arith.constant 7000 : i64
    %einval = arith.constant -22 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %skip = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      llvm.call @store_set_codec_dev(%st0, %slow) : (!llvm.ptr, i64) -> ()
      %rows2 = arith.addi %rows, %c2 : i64
      %nv = arith.muli %rows2, %c3 : i64
      %bytes = arith.muli %nv, %c8 : i64
      %ref = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %c5 = arith.constant 5 : i64
      %all = arith.constant -1 : i64
      func.call @gen_tab(%ref, %rows2, %c3, %c5, %all) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %len = arith.muli %rows, %c24 : i64
      %id = llvm.call @obj_create_table(%st0, %c0, %c3, %ref, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %idok = arith.cmpi sge, %id, %c0 : i64
      %a1 = llvm.call @t_expect(%c0, %idok, %c2) : (i64, i1, i64) -> i64
      // Three chunks, each with the end column as differences.
      %tch = llvm.call @store_stat(%st0, %c80) : (!llvm.ptr, i64) -> i64
      %xc = llvm.call @store_stat(%st0, %c81) : (!llvm.ptr, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %tch, %c3, %c3) : (i64, i64, i64, i64) -> i64
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %xc, %c3, %c4) : (i64, i64, i64, i64) -> i64
      %sy = llvm.call @store_sync(%st0) : (!llvm.ptr) -> i64
      %t = arith.constant true
      %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %rmok = arith.cmpi eq, %rm, %c0 : i64
      %a4 = llvm.call @t_expect(%a3, %rmok, %c5) : (i64, i1, i64) -> i64
      // Scans in encoded form.
      %c100r = arith.constant 100 : i64
      %c2000 = arith.constant 2000 : i64
      %lo = func.call @tval(%ref, %c3, %c100r, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %hi = func.call @tval(%ref, %c3, %c2000, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      // Selective ranges of both time columns: one of them is the
      // difference column, whose compared blocks decode the reference.
      %s1a = func.call @tab_scan_ok(%st, %id, %ref, %rows, %c3, %c1, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %s1b = func.call @tab_scan_ok(%st, %id, %ref, %rows, %c3, %c0, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %s1 = arith.andi %s1a, %s1b : i1
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %s1, %c6) : (i64, i1, i64) -> i64
      %rd = llvm.call @store_stat(%st, %c82) : (!llvm.ptr, i64) -> i64
      %rdok = arith.cmpi sgt, %rd, %c0 : i64
      %c7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect(%a5, %rdok, %c7) : (i64, i1, i64) -> i64
      %rj0 = llvm.call @store_stat(%st, %c38) : (!llvm.ptr, i64) -> i64
      %neg = arith.constant -5 : i64
      %s2 = func.call @tab_scan_ok(%st, %id, %ref, %rows, %c3, %c0, %neg, %neg) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %c9 = arith.constant 9 : i64
      %a7 = llvm.call @t_expect(%a6, %s2, %c9) : (i64, i1, i64) -> i64
      %rj1 = llvm.call @store_stat(%st, %c38) : (!llvm.ptr, i64) -> i64
      %rjd = arith.subi %rj1, %rj0 : i64
      // 7000 rows: column 0 has 7 blocks in the three chunks (2731, 2731,
      // 1538 values: 3 + 3 + 2 blocks).
      %c10 = arith.constant 10 : i64
      %a8 = llvm.call @t_expect_eq(%a7, %rjd, %c8, %c10) : (i64, i64, i64, i64) -> i64
      %ac0 = llvm.call @store_stat(%st, %c39) : (!llvm.ptr, i64) -> i64
      %imin = arith.constant -9223372036854775808 : i64
      %imax = arith.constant 9223372036854775807 : i64
      %s3 = func.call @tab_scan_ok(%st, %id, %ref, %rows, %c3, %c1, %imin, %imax) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %c11 = arith.constant 11 : i64
      %a9 = llvm.call @t_expect(%a8, %s3, %c11) : (i64, i1, i64) -> i64
      %ac1 = llvm.call @store_stat(%st, %c39) : (!llvm.ptr, i64) -> i64
      %acd = arith.subi %ac1, %ac0 : i64
      %c12 = arith.constant 12 : i64
      %a10 = llvm.call @t_expect_eq(%a9, %acd, %c8, %c12) : (i64, i64, i64, i64) -> i64
      %q = arith.constant 4611686018427387904 : i64
      %s4 = func.call @tab_scan_ok(%st, %id, %ref, %rows, %c3, %c2, %c0, %q) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %c13 = arith.constant 13 : i64
      %a11 = llvm.call @t_expect(%a10, %s4, %c13) : (i64, i1, i64) -> i64
      %u0 = func.call @tab_sum_ok(%st, %id, %ref, %rows, %c3, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
      %u1 = func.call @tab_sum_ok(%st, %id, %ref, %rows, %c3, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
      %u2 = func.call @tab_sum_ok(%st, %id, %ref, %rows, %c3, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
      %u01 = arith.andi %u0, %u1 : i1
      %u = arith.andi %u01, %u2 : i1
      %c14 = arith.constant 14 : i64
      %a12 = llvm.call @t_expect(%a11, %u, %c14) : (i64, i1, i64) -> i64
      // The rows read back; then scans take the decoded (cached) path.
      %back = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      %rn = llvm.call @obj_read(%st, %id, %c0, %back, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %mc = llvm.call @memcmp(%back, %ref, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %same = arith.cmpi eq, %mc, %z32 : i32
      %rnok = arith.cmpi eq, %rn, %len : i64
      %rb = arith.andi %same, %rnok : i1
      %c15 = arith.constant 15 : i64
      %a13 = llvm.call @t_expect(%a12, %rb, %c15) : (i64, i1, i64) -> i64
      %s5 = func.call @tab_scan_ok(%st, %id, %ref, %rows, %c3, %c1, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %c16 = arith.constant 16 : i64
      %a14 = llvm.call @t_expect(%a13, %s5, %c16) : (i64, i1, i64) -> i64
      // Misuse.
      %sel = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
      %e1 = llvm.call @obj_col_scan(%st, %id, %c0, %c1, %sel, %c1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @obj_tab_scan(%st, %id, %c3, %c0, %c1, %sel, %c1) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %e3 = llvm.call @obj_append(%st, %id, %ref, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %c17 = arith.constant 17 : i64
      %c18 = arith.constant 18 : i64
      %c19 = arith.constant 19 : i64
      %a15 = llvm.call @t_expect_eq(%a14, %e1, %einval, %c17) : (i64, i64, i64, i64) -> i64
      %a16 = llvm.call @t_expect_eq(%a15, %e2, %einval, %c18) : (i64, i64, i64, i64) -> i64
      %a17 = llvm.call @t_expect_eq(%a16, %e3, %einval, %c19) : (i64, i64, i64, i64) -> i64
      %kci = layout.constant @ASSET_COL_I64
      %cid = llvm.call @obj_create_kind(%st, %c0, %kci, %ref, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %e4 = llvm.call @obj_tab_scan(%st, %cid, %c0, %c0, %c1, %sel, %c1) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %c20 = arith.constant 20 : i64
      %a18 = llvm.call @t_expect_eq(%a17, %e4, %einval, %c20) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%sel) : (!llvm.ptr) -> ()
      // Two appended rows: a raw tail, scanned and summed.
      %refend = arith.muli %rows, %c3 : i64
      %tailp = func.call @at(%ref, %refend) : (!llvm.ptr, i64) -> !llvm.ptr
      %c48 = arith.constant 48 : i64
      %ns = llvm.call @obj_append(%st, %id, %tailp, %c48) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %len2 = arith.addi %len, %c48 : i64
      %c21 = arith.constant 21 : i64
      %a19 = llvm.call @t_expect_eq(%a18, %ns, %len2, %c21) : (i64, i64, i64, i64) -> i64
      %u3 = func.call @tab_sum_ok(%st, %id, %ref, %rows2, %c3, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
      %s6 = func.call @tab_scan_ok(%st, %id, %ref, %rows2, %c3, %c2, %c0, %q) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %us = arith.andi %u3, %s6 : i1
      %c22 = arith.constant 22 : i64
      %a20 = llvm.call @t_expect(%a19, %us, %c22) : (i64, i1, i64) -> i64
      // Encoder and decoder alone: every k and phase.
      %cf = func.call @tab_codec(%st) : (!llvm.ptr) -> i64
      %c23 = arith.constant 23 : i64
      %a21 = llvm.call @t_expect_eq(%a20, %cf, %c0, %c23) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%back) : (!llvm.ptr) -> ()
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %d = func.call @done(%st, %a21) : (!llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %skip : i64
    }
    return %r : i64
  }

  func.func @test_store_tab_cost() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c81 = arith.constant 81 : i64
    %slow = arith.constant 100000 : i64
    %rows = arith.constant 6000 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %skip = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %len = arith.muli %rows, %c16 : i64
      %ref = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      %c9 = arith.constant 9 : i64
      %all = arith.constant -1 : i64
      func.call @gen_tab(%ref, %rows, %c2, %c9, %all) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      // Fast device: the dependency costs more than the bytes it saves.
      llvm.call @store_set_codec_dev(%st, %c1) : (!llvm.ptr, i64) -> ()
      %b0 = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
      %x0 = llvm.call @store_stat(%st, %c81) : (!llvm.ptr, i64) -> i64
      %ida = llvm.call @obj_create_table(%st, %c0, %c2, %ref, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ca = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
      %b1 = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
      %x1 = llvm.call @store_stat(%st, %c81) : (!llvm.ptr, i64) -> i64
      %xa = arith.subi %x1, %x0 : i64
      %a0 = llvm.call @t_expect_eq(%c0, %xa, %c0, %c1) : (i64, i64, i64, i64) -> i64
      // Slow device: one time column becomes differences in both chunks.
      // The rows shifted by one, so the chunks are not deduplicated with
      // the first table's.
      %nvals = arith.muli %rows, %c2 : i64
      %refb = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %nvals step %c1 : i64 {
        %pa = func.call @at(%ref, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %pa : !llvm.ptr -> i64
        %v1 = arith.addi %v, %c1 : i64
        %pb = func.call @at(%refb, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %v1, %pb : i64, !llvm.ptr
      }
      llvm.call @store_set_codec_dev(%st, %slow) : (!llvm.ptr, i64) -> ()
      %idb = llvm.call @obj_create_table(%st, %c0, %c2, %refb, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %cb = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
      %b2 = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
      %x2 = llvm.call @store_stat(%st, %c81) : (!llvm.ptr, i64) -> i64
      %xb = arith.subi %x2, %x1 : i64
      %a1 = llvm.call @t_expect_eq(%a0, %xb, %c2, %c2) : (i64, i64, i64, i64) -> i64
      %okid0 = arith.cmpi sge, %ida, %c0 : i64
      %okid1 = arith.cmpi sge, %idb, %c0 : i64
      %okid = arith.andi %okid0, %okid1 : i1
      %a2 = llvm.call @t_expect(%a1, %okid, %c3) : (i64, i1, i64) -> i64
      %ba = arith.subi %b1, %b0 : i64
      %bb = arith.subi %b2, %b1 : i64
      %smaller = arith.cmpi ult, %bb, %ba : i64
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %smaller, %c4) : (i64, i1, i64) -> i64
      %mp = llvm.mlir.addressof @m_tcost_plain : !llvm.ptr
      llvm.call @stt_say(%mp, %ba) : (!llvm.ptr, i64) -> ()
      %md = llvm.mlir.addressof @m_tcost_diff : !llvm.ptr
      llvm.call @stt_say(%md, %bb) : (!llvm.ptr, i64) -> ()
      // Both read back the same rows.
      %s1 = func.call @tab_sum_ok(%st, %ida, %ref, %rows, %c2, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
      %s2a = func.call @tab_sum_ok(%st, %idb, %refb, %rows, %c2, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
      %s2b = func.call @tab_sum_ok(%st, %idb, %refb, %rows, %c2, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
      %s2 = arith.andi %s2a, %s2b : i1
      %s12 = arith.andi %s1, %s2 : i1
      %c5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %s12, %c5) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      llvm.call @free(%refb) : (!llvm.ptr) -> ()
      %d = func.call @done(%st, %a4) : (!llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %skip : i64
    }
    return %r : i64
  }

  // 300 appends of 32 values (256 bytes) after values[0] of ref to a new
  // i64 column, through obj_append (app) or as obj_write at the end:
  // (CPU ns | err, stored bytes, appended tails) they took.
  func.func private @tail_run(%st: !llvm.ptr, %ref: !llvm.ptr, %idp: !llvm.ptr, %app: i1) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c79 = arith.constant 79 : i64
    %c256 = arith.constant 256 : i64
    %c300 = arith.constant 300 : i64
    %kci = layout.constant @ASSET_COL_I64
    %id = llvm.call @obj_create_kind(%st, %c0, %kci, %ref, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.store %id, %idp : i64, !llvm.ptr
    %tl0 = llvm.call @store_stat(%st, %c79) : (!llvm.ptr, i64) -> i64
    %b0 = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
    %t0 = llvm.call @st_cpu_ns() : () -> i64
    %err = scf.for %i = %c0 to %c300 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %v0 = arith.muli %i, %c32 : i64
      %v = arith.addi %v0, %c1 : i64
      %p = func.call @at(%ref, %v) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = scf.if %app -> (i64) {
        %x = llvm.call @obj_append(%st, %id, %p, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %off = arith.muli %v, %c8 : i64
        %x = llvm.call @obj_write(%st, %id, %off, %p, %c256) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      %bad = arith.cmpi slt, %n, %c0 : i64
      %e2 = arith.select %bad, %n, %e : i64
      scf.yield %e2 : i64
    }
    %t1 = llvm.call @st_cpu_ns() : () -> i64
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
    %tl1 = llvm.call @store_stat(%st, %c79) : (!llvm.ptr, i64) -> i64
    %dt = arith.subi %t1, %t0 : i64
    %db = arith.subi %b1, %b0 : i64
    %dtl = arith.subi %tl1, %tl0 : i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %r = arith.select %ok, %dt, %err : i64
    return %r, %db, %dtl : i64, i64, i64
  }

  func.func @test_store_tab_tail() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 240000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c38 = arith.constant 38 : i64
    %c41 = arith.constant 41 : i64
    %c150 = arith.constant 150 : i64
    %c300 = arith.constant 300 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %skip = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // 1 + 300 x 32 values: chunk 0 fills, chunk 1 is the tail.
      %nv0 = arith.muli %c300, %c32 : i64
      %nv = arith.addi %nv0, %c1 : i64
      %bytes = arith.muli %nv, %c8 : i64
      %ref = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %f = arith.constant false
      %t = arith.constant true
      %c11 = arith.constant 11 : i64
      func.call @gen_i64(%ref, %nv, %c11, %f) : (!llvm.ptr, i64, i64, i1) -> ()
      %idp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %fa:3 = func.call @tail_run(%st0, %ref, %idp, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> (i64, i64, i64)
      %id = llvm.load %idp : !llvm.ptr -> i64
      %okf = arith.cmpi sge, %fa#0, %c0 : i64
      %a0 = llvm.call @t_expect(%c0, %okf, %c1) : (i64, i1, i64) -> i64
      // Most appends are delta records (each 2 KiB chain is rewritten).
      %many = arith.cmpi sge, %fa#2, %c150 : i64
      %a1 = llvm.call @t_expect(%a0, %many, %c2) : (i64, i1, i64) -> i64
      %sb:3 = func.call @tail_run(%st0, %ref, %idp, %f) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> (i64, i64, i64)
      %idb = llvm.load %idp : !llvm.ptr -> i64
      %oks = arith.cmpi sge, %sb#0, %c0 : i64
      %a2 = llvm.call @t_expect(%a1, %oks, %c3) : (i64, i1, i64) -> i64
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %sb#2, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %fewer = arith.cmpi ult, %fa#1, %sb#1 : i64
      %c5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %fewer, %c5) : (i64, i1, i64) -> i64
      %pa = arith.divui %fa#0, %c300 : i64
      %pb = arith.divui %fa#1, %c300 : i64
      %qa = arith.divui %sb#0, %c300 : i64
      %qb = arith.divui %sb#1, %c300 : i64
      %ma = llvm.mlir.addressof @m_tail_cpu : !llvm.ptr
      llvm.call @stt_say(%ma, %pa) : (!llvm.ptr, i64) -> ()
      %mab = llvm.mlir.addressof @m_tail_bytes : !llvm.ptr
      llvm.call @stt_say(%mab, %pb) : (!llvm.ptr, i64) -> ()
      %me = llvm.mlir.addressof @m_rw_cpu : !llvm.ptr
      llvm.call @stt_say(%me, %qa) : (!llvm.ptr, i64) -> ()
      %meb = llvm.mlir.addressof @m_rw_bytes : !llvm.ptr
      llvm.call @stt_say(%meb, %qb) : (!llvm.ptr, i64) -> ()
      // Before the remount: the tail is read merged.
      %f2 = arith.constant false
      %lo = arith.constant -1000 : i64
      %hi = arith.constant 1000 : i64
      %s0 = func.call @scan_ok(%st0, %id, %ref, %nv, %f2, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %s0, %c6) : (i64, i1, i64) -> i64
      %sy = llvm.call @store_sync(%st0) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %rmok = arith.cmpi eq, %rm, %c0 : i64
      %c7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect(%a5, %rmok, %c7) : (i64, i1, i64) -> i64
      // Chunk 0 is a typed group (8 blocks rejected), chunk 1 the tail
      // with its delta records (scanned decoded).
      %rj0 = llvm.call @store_stat(%st, %c38) : (!llvm.ptr, i64) -> i64
      %dc0 = llvm.call @store_stat(%st, %c41) : (!llvm.ptr, i64) -> i64
      %imin = arith.constant -9223372036854775808 : i64
      %sel = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
      %k = llvm.call @obj_col_scan(%st, %id, %imin, %imin, %sel, %c1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%sel) : (!llvm.ptr) -> ()
      %rj1 = llvm.call @store_stat(%st, %c38) : (!llvm.ptr, i64) -> i64
      %dc1 = llvm.call @store_stat(%st, %c41) : (!llvm.ptr, i64) -> i64
      %rjd = arith.subi %rj1, %rj0 : i64
      %dcd = arith.subi %dc1, %dc0 : i64
      %c9 = arith.constant 9 : i64
      %c10 = arith.constant 10 : i64
      %a7 = llvm.call @t_expect_eq(%a6, %k, %c0, %c8) : (i64, i64, i64, i64) -> i64
      %a8 = llvm.call @t_expect_eq(%a7, %rjd, %c8, %c9) : (i64, i64, i64, i64) -> i64
      %a9 = llvm.call @t_expect_eq(%a8, %dcd, %c1, %c10) : (i64, i64, i64, i64) -> i64
      // Exact scans, sums and reads of both columns.
      %s1 = func.call @scan_ok(%st, %id, %ref, %nv, %f2, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %s2 = func.call @sum_ok(%st, %id, %ref, %nv, %f2) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i1
      %s3 = func.call @scan_ok(%st, %idb, %ref, %nv, %f2, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, i64) -> i1
      %s4 = func.call @sum_ok(%st, %idb, %ref, %nv, %f2) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i1
      %s12 = arith.andi %s1, %s2 : i1
      %s34 = arith.andi %s3, %s4 : i1
      %sall = arith.andi %s12, %s34 : i1
      %a10 = llvm.call @t_expect(%a9, %sall, %c11) : (i64, i1, i64) -> i64
      %same1 = func.call @same(%st, %id, %ref, %nv) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %same2 = func.call @same(%st, %idb, %ref, %nv) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %same = arith.andi %same1, %same2 : i1
      %c12 = arith.constant 12 : i64
      %a11 = llvm.call @t_expect(%a10, %same, %c12) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %d = func.call @done(%st, %a11) : (!llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %skip : i64
    }
    return %r : i64
  }

  func.func @test_store_tab_shell() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %nost -> (i64) {
      %m = llvm.mlir.addressof @m_nostore : !llvm.ptr
      llvm.call @stt_say(%m, %c0) : (!llvm.ptr, i64) -> ()
      scf.yield %c1 : i64
    } else {
      %o1 = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %lb = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %lt = llvm.mlir.addressof @l_table : !llvm.ptr
      %ci:3 = func.call @create(%lt, %o1) : (!llvm.ptr, !llvm.ptr) -> (i64, !llvm.ptr, i64)
      %a0 = llvm.call @t_expect_eq(%c0, %ci#0, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %ls = llvm.mlir.addressof @l_scan : !llvm.ptr
      %lu = llvm.mlir.addressof @l_sum : !llvm.ptr
      %la = llvm.mlir.addressof @l_append : !llvm.ptr
      %as = llvm.mlir.addressof @a_tscan : !llvm.ptr
      %os = llvm.mlir.addressof @o_tscan : !llvm.ptr
      %l1 = func.call @line(%lb, %ls, %ci#1, %ci#2, %as) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e1 = func.call @t_sh_expect(%l1, %c0, %os) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a1 = llvm.call @t_expect(%a0, %e1, %c3) : (i64, i1, i64) -> i64
      %au1 = llvm.mlir.addressof @a_tsum1 : !llvm.ptr
      %ou1 = llvm.mlir.addressof @o_tsum1 : !llvm.ptr
      %l2 = func.call @line(%lb, %lu, %ci#1, %ci#2, %au1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e2 = func.call @t_sh_expect(%l2, %c0, %ou1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a2 = llvm.call @t_expect(%a1, %e2, %c4) : (i64, i1, i64) -> i64
      %aa = llvm.mlir.addressof @a_tappend : !llvm.ptr
      %oa = llvm.mlir.addressof @o_tappend : !llvm.ptr
      %l3 = func.call @line(%lb, %la, %ci#1, %ci#2, %aa) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e3 = func.call @t_sh_expect(%l3, %c0, %oa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a3 = llvm.call @t_expect(%a2, %e3, %c5) : (i64, i1, i64) -> i64
      %au0 = llvm.mlir.addressof @a_tsum0 : !llvm.ptr
      %ou0 = llvm.mlir.addressof @o_tsum0 : !llvm.ptr
      %l4 = func.call @line(%lb, %lu, %ci#1, %ci#2, %au0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %e4 = func.call @t_sh_expect(%l4, %c0, %ou0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a4 = llvm.call @t_expect(%a3, %e4, %c6) : (i64, i1, i64) -> i64
      llvm.call @free(%o1) : (!llvm.ptr) -> ()
      llvm.call @free(%lb) : (!llvm.ptr) -> ()
      %bd = arith.cmpi ne, %a4, %c0 : i64
      scf.if %bd {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a4) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }
}
