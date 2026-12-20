// Tiny map tests (container/tinymap.mlir).  Each returns 0 on success or
// the code of the first failed check.
//
// test_tinymap_ops    300 keys through inline storage, heap growth and the
//                     Swiss index; updates, deletion by key, deletion at a
//                     position while iterating, the index dropped again
//                     at TM_SCAN / 2 entries, tm_clear and reuse.
// test_tinymap_bench  ns per lookup in TMB_CONNS (64) connections of 1..256
//                     streams each, a random connection and a random
//                     present stream per lookup (a server's working set,
//                     not one map hot in L1), for: the dense pointer table
//                     scanned with a load of each record's key and no
//                     early exit (the QUIC stream table it replaced), a
//                     linked list walked to the key (the HTTP/3 stream
//                     list it replaced), the Swiss table alone, and the
//                     tiny map (scan up to TM_SCAN, index above).  Records are
//                     separate 256-byte heap objects allocated round robin
//                     over the connections; every variant is one call per
//                     lookup.  Each figure is the fastest of 15 rounds of
//                     20000 lookups.  Fails only when a lookup misses.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tm_len(!llvm.ptr) -> i64
  llvm.func @tm_val(!llvm.ptr, i64) -> i64
  llvm.func @tm_get(!llvm.ptr, i64, i64) -> i64
  llvm.func @tm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @tm_del_at(!llvm.ptr, i64)
  llvm.func @tm_del(!llvm.ptr, i64) -> i64
  llvm.func @tm_clear(!llvm.ptr)
  llvm.func @mix64(i64) -> i64
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @tmb_head("bench: tinymap n \00")
  llvm.mlir.global internal constant @tmb_lptr(" ptrscan \00")
  llvm.mlir.global internal constant @tmb_llist(" list \00")
  llvm.mlir.global internal constant @tmb_lswiss(" swiss \00")
  llvm.mlir.global internal constant @tmb_ltm(" tinymap \00")
  llvm.mlir.global internal constant @tmb_tail(" (ns/lookup x10)\0A\00")
  llvm.mlir.global internal constant @tmb_sizes(dense<[1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 128, 256]> : tensor<14xi64>) : !llvm.array<14 x i64>

  // Number of keys 4 i + 1 (i in [0, n), step s from first) whose value
  // is not 3 i, or which are missing.
  func.func private @tmt_bad(%m: !llvm.ptr, %first: i64, %n: i64, %s: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %r = scf.for %i = %first to %n step %s iter_args(%b = %c0) -> (i64) : i64 {
      %k0 = arith.muli %i, %c4 : i64
      %k = arith.addi %k0, %c1 : i64
      %v = llvm.call @tm_get(%m, %k, %cm1) : (!llvm.ptr, i64, i64) -> i64
      %w = arith.muli %i, %c3 : i64
      %ok = arith.cmpi eq, %v, %w : i64
      %t = arith.constant true
      %nok = arith.xori %ok, %t : i1
      %x = arith.extui %nok : i1 to i64
      %b2 = arith.addi %b, %x : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  // Number of keys 4 i + 1 (i in [first, n) step s) that are present.
  func.func private @tmt_present(%m: !llvm.ptr, %first: i64, %n: i64, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %r = scf.for %i = %first to %n step %s iter_args(%b = %c0) -> (i64) : i64 {
      %k0 = arith.muli %i, %c4 : i64
      %k = arith.addi %k0, %c1 : i64
      %cm1 = arith.constant -1 : i64
      %v = llvm.call @tm_get(%m, %k, %cm1) : (!llvm.ptr, i64, i64) -> i64
      %have = arith.cmpi ne, %v, %cm1 : i64
      %x = arith.extui %have : i1 to i64
      %b2 = arith.addi %b, %x : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  func.func @test_tinymap_ops() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c99 = arith.constant 99 : i64
    %c300 = arith.constant 300 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @tinymap
    %m = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    // Empty map.
    %l0 = llvm.call @tm_len(%m) : (!llvm.ptr) -> i64
    %a0 = llvm.call @t_expect_eq(%c0, %l0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %m1 = arith.constant -1 : i64
    %f0 = llvm.call @tm_get(%m, %c1, %m1) : (!llvm.ptr, i64, i64) -> i64
    %a1 = llvm.call @t_expect_eq(%a0, %f0, %m1, %c2) : (i64, i64, i64, i64) -> i64
    // 300 inserts: inline, then heap arrays, then the index.
    %ins = scf.for %i = %c0 to %c300 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %k0 = arith.muli %i, %c4 : i64
      %k = arith.addi %k0, %c1 : i64
      %v = arith.muli %i, %c3 : i64
      %r = llvm.call @tm_put(%m, %k, %v) : (!llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      %x = arith.extui %bad : i1 to i64
      %b2 = arith.addi %b, %x : i64
      // Every key so far is found after each insert (the index is built
      // at TM_SCAN + 1 entries).
      %i1 = arith.addi %i, %c1 : i64
      %miss = func.call @tmt_bad(%m, %c0, %i1, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %b3 = arith.addi %b2, %miss : i64
      scf.yield %b3 : i64
    }
    %a2 = llvm.call @t_expect_eq(%a1, %ins, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %l1 = llvm.call @tm_len(%m) : (!llvm.ptr) -> i64
    %a3 = llvm.call @t_expect_eq(%a2, %l1, %c300, %c4) : (i64, i64, i64, i64) -> i64
    %ix1 = layout.load %m, @tinymap::@index : !llvm.ptr -> !llvm.ptr
    %hasix = llvm.icmp "ne" %ix1, %null : !llvm.ptr
    %c5 = arith.constant 5 : i64
    %a4 = llvm.call @t_expect(%a3, %hasix, %c5) : (i64, i1, i64) -> i64
    // Absent keys: below, between and above the inserted ones.
    %k1200 = arith.constant 1201 : i64
    %fa = llvm.call @tm_get(%m, %c0, %m1) : (!llvm.ptr, i64, i64) -> i64
    %fb = llvm.call @tm_get(%m, %c2, %m1) : (!llvm.ptr, i64, i64) -> i64
    %fc = llvm.call @tm_get(%m, %k1200, %m1) : (!llvm.ptr, i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a5 = llvm.call @t_expect_eq(%a4, %fa, %m1, %c6) : (i64, i64, i64, i64) -> i64
    %a6 = llvm.call @t_expect_eq(%a5, %fb, %m1, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = llvm.call @t_expect_eq(%a6, %fc, %m1, %c6) : (i64, i64, i64, i64) -> i64
    // Update keeps the length.
    %u = llvm.call @tm_put(%m, %c1, %c99) : (!llvm.ptr, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a8 = llvm.call @t_expect_eq(%a7, %u, %c1, %c7) : (i64, i64, i64, i64) -> i64
    %vu = llvm.call @tm_get(%m, %c1, %m1) : (!llvm.ptr, i64, i64) -> i64
    %a9 = llvm.call @t_expect_eq(%a8, %vu, %c99, %c7) : (i64, i64, i64, i64) -> i64
    %back = llvm.call @tm_put(%m, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %l2 = llvm.call @tm_len(%m) : (!llvm.ptr) -> i64
    %a10 = llvm.call @t_expect_eq(%a9, %l2, %c300, %c7) : (i64, i64, i64, i64) -> i64
    // Delete the odd i by key (twice: the second finds nothing).
    %dels = scf.for %i = %c1 to %c300 step %c2 iter_args(%b = %c0) -> (i64) : i64 {
      %k0 = arith.muli %i, %c4 : i64
      %k = arith.addi %k0, %c1 : i64
      %d1 = llvm.call @tm_del(%m, %k) : (!llvm.ptr, i64) -> i64
      %d2 = llvm.call @tm_del(%m, %k) : (!llvm.ptr, i64) -> i64
      %e = arith.subi %d1, %d2 : i64
      %b2 = arith.addi %b, %e : i64
      scf.yield %b2 : i64
    }
    %c150 = arith.constant 150 : i64
    %c8 = arith.constant 8 : i64
    %a11 = llvm.call @t_expect_eq(%a10, %dels, %c150, %c8) : (i64, i64, i64, i64) -> i64
    %even = func.call @tmt_bad(%m, %c0, %c300, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %odd = func.call @tmt_present(%m, %c1, %c300, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %a12 = llvm.call @t_expect_eq(%a11, %even, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %a13 = llvm.call @t_expect_eq(%a12, %odd, %c0, %c9) : (i64, i64, i64, i64) -> i64
    // While iterating, delete the entries whose i is a multiple of 4 at
    // their position, revisiting the position.
    %fin = scf.while (%p = %c0) : (i64) -> i64 {
      %n = llvm.call @tm_len(%m) : (!llvm.ptr) -> i64
      %more = arith.cmpi slt, %p, %n : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%p: i64):
      // The value is 3 i: i is a multiple of 4 when it is one of 12.
      %v = llvm.call @tm_val(%m, %p) : (!llvm.ptr, i64) -> i64
      %c12v = arith.constant 12 : i64
      %r = arith.remui %v, %c12v : i64
      %hit = arith.cmpi eq, %r, %c0 : i64
      %np = scf.if %hit -> (i64) {
        llvm.call @tm_del_at(%m, %p) : (!llvm.ptr, i64) -> ()
        scf.yield %p : i64
      } else {
        %p1 = arith.addi %p, %c1 : i64
        scf.yield %p1 : i64
      }
      scf.yield %np : i64
    }
    %c75 = arith.constant 75 : i64
    %l3 = llvm.call @tm_len(%m) : (!llvm.ptr) -> i64
    %c10 = arith.constant 10 : i64
    %a14 = llvm.call @t_expect_eq(%a13, %l3, %c75, %c10) : (i64, i64, i64, i64) -> i64
    %keep = func.call @tmt_bad(%m, %c2, %c300, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
    %gone = func.call @tmt_present(%m, %c0, %c300, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
    %c11 = arith.constant 11 : i64
    %a15 = llvm.call @t_expect_eq(%a14, %keep, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %a16 = llvm.call @t_expect_eq(%a15, %gone, %c0, %c11) : (i64, i64, i64, i64) -> i64
    // Shrink to 3 entries: the index goes at TM_SCAN / 2 and the scan
    // still finds the rest.
    %c290 = arith.constant 290 : i64
    %shr = scf.for %i = %c2 to %c290 step %c4 iter_args(%b = %c0) -> (i64) : i64 {
      %k0 = arith.muli %i, %c4 : i64
      %k = arith.addi %k0, %c1 : i64
      %d = llvm.call @tm_del(%m, %k) : (!llvm.ptr, i64) -> i64
      %b2 = arith.addi %b, %d : i64
      scf.yield %b2 : i64
    }
    %c72 = arith.constant 72 : i64
    %c12 = arith.constant 12 : i64
    %a17 = llvm.call @t_expect_eq(%a16, %shr, %c72, %c12) : (i64, i64, i64, i64) -> i64
    %ix2 = layout.load %m, @tinymap::@index : !llvm.ptr -> !llvm.ptr
    %noix = llvm.icmp "eq" %ix2, %null : !llvm.ptr
    %c13 = arith.constant 13 : i64
    %a18 = llvm.call @t_expect(%a17, %noix, %c13) : (i64, i1, i64) -> i64
    %rest = func.call @tmt_bad(%m, %c290, %c300, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
    %c14 = arith.constant 14 : i64
    %a19 = llvm.call @t_expect_eq(%a18, %rest, %c0, %c14) : (i64, i64, i64, i64) -> i64
    // Clear, then reuse.
    llvm.call @tm_clear(%m) : (!llvm.ptr) -> ()
    %l4 = llvm.call @tm_len(%m) : (!llvm.ptr) -> i64
    %a20 = llvm.call @t_expect_eq(%a19, %l4, %c0, %c15) : (i64, i64, i64, i64) -> i64
    %k9 = arith.constant 1161 : i64
    %f9 = llvm.call @tm_get(%m, %k9, %m1) : (!llvm.ptr, i64, i64) -> i64
    %a21 = llvm.call @t_expect_eq(%a20, %f9, %m1, %c15) : (i64, i64, i64, i64) -> i64
    %p9 = llvm.call @tm_put(%m, %k9, %c99) : (!llvm.ptr, i64, i64) -> i64
    %g9 = llvm.call @tm_get(%m, %k9, %m1) : (!llvm.ptr, i64, i64) -> i64
    %a22 = llvm.call @t_expect_eq(%a21, %g9, %c99, %c16) : (i64, i64, i64, i64) -> i64
    llvm.call @tm_clear(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return %a22 : i64
  }

  // The replaced QUIC lookup: every record's key loaded through its
  // pointer, the last match kept (no early exit).  Not inlined, as
  // qc_stream_find was called from other modules.
  func.func private @ref_ptrscan(%tab: !llvm.ptr, %n: i64, %key: i64) -> !llvm.ptr attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %pp = llvm.getelementptr %tab[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %s = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %id = layout.load %s, @lkb_rec::@id : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %id, %key : i64
      %a2 = llvm.select %hit, %s, %acc : i1, !llvm.ptr
      scf.yield %a2 : !llvm.ptr
    }
    return %f : !llvm.ptr
  }

  // The replaced HTTP/3 lookup: the list walked to the key.
  func.func private @ref_list(%head: !llvm.ptr, %key: i64) -> !llvm.ptr attributes {llvm.passthrough = ["noinline"]} {
    %null = llvm.mlir.zero : !llvm.ptr
    %f = scf.while (%s = %head) : (!llvm.ptr) -> !llvm.ptr {
      %end = llvm.icmp "eq" %s, %null : !llvm.ptr
      %go = scf.if %end -> (i1) {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      } else {
        %id = layout.load %s, @lkb_rec::@id : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %id, %key : i64
        scf.yield %ne : i1
      }
      scf.condition(%go) %s : !llvm.ptr
    } do {
    ^bb0(%s: !llvm.ptr):
      %nx = layout.load %s, @lkb_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    return %f : !llvm.ptr
  }

  // Lookup r's connection and key: keys[2 (r mod 4096)], keys[... + 1].
  func.func private @tmb_key(%keys: !llvm.ptr, %r: i64) -> (i64, i64) {
    %c2 = arith.constant 2 : i64
    %c4095 = arith.constant 4095 : i64
    %i = arith.andi %r, %c4095 : i64
    %j = arith.muli %i, %c2 : i64
    %p = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %c = llvm.load %p : !llvm.ptr -> i64
    %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k = llvm.load %q : !llvm.ptr -> i64
    return %c, %k : i64, i64
  }

  // Times ops lookups of one variant (0 pointer table, 1 list, 2 Swiss
  // table, 3 tiny map) over the connections of b (@tmb_bed): (cycles,
  // misses).
  func.func private @tmb_run(%b: !llvm.ptr, %v: i64, %keys: !llvm.ptr, %n: i64, %ops: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @tinymap
    %recs = layout.load %b, @tmb_bed::@recs : !llvm.ptr -> !llvm.ptr
    %heads = layout.load %b, @tmb_bed::@heads : !llvm.ptr -> !llvm.ptr
    %tms = layout.load %b, @tmb_bed::@tms : !llvm.ptr -> !llvm.ptr
    %hms = layout.load %b, @tmb_bed::@hms : !llvm.ptr -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %t0 = native.rdtsc
    %miss = scf.for %r = %c0 to %ops step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %c, %key = func.call @tmb_key(%keys, %r) : (!llvm.ptr, i64) -> (i64, i64)
      %is0 = arith.cmpi eq, %v, %c0 : i64
      %is1 = arith.cmpi eq, %v, %c1 : i64
      %is2 = arith.cmpi eq, %v, %c2 : i64
      %found = scf.if %is0 -> (i1) {
        %o = arith.muli %c, %n : i64
        %tab = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %f = func.call @ref_ptrscan(%tab, %n, %key) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %h = llvm.icmp "ne" %f, %null : !llvm.ptr
        scf.yield %h : i1
      } else {
        %x = scf.if %is1 -> (i1) {
          %hp = llvm.getelementptr %heads[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %hd = llvm.load %hp : !llvm.ptr -> !llvm.ptr
          %f = func.call @ref_list(%hd, %key) : (!llvm.ptr, i64) -> !llvm.ptr
          %h = llvm.icmp "ne" %f, %null : !llvm.ptr
          scf.yield %h : i1
        } else {
          %y = scf.if %is2 -> (i1) {
            %hp = llvm.getelementptr %hms[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
            %g = llvm.call @hm_get(%h, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            %hit = arith.cmpi eq, %g, %c1 : i64
            scf.yield %hit : i1
          } else {
            %o = arith.muli %c, %tsz : i64
            %tm = llvm.getelementptr %tms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %g = llvm.call @tm_get(%tm, %key, %c0) : (!llvm.ptr, i64, i64) -> i64
            %hit = arith.cmpi ne, %g, %c0 : i64
            scf.yield %hit : i1
          }
          scf.yield %y : i1
        }
        scf.yield %x : i1
      }
      %t = arith.constant true
      %no = arith.xori %found, %t : i1
      %xm = arith.extui %no : i1 to i64
      %m2 = arith.addi %m, %xm : i64
      scf.yield %m2 : i64
    }
    %t1 = native.rdtsc
    %cy = arith.subi %t1, %t0 : i64
    return %cy, %miss : i64, i64
  }

  // Prints label and cycles as tenths of a nanosecond per lookup.
  func.func private @tmb_print(%label: !llvm.ptr, %cy: i64, %ops: i64, %hz: i64) {
    %e10 = arith.constant 10000000000 : i64
    %a = arith.muli %cy, %e10 : i64
    %b = arith.divui %a, %hz : i64
    %v = arith.divui %b, %ops : i64
    llvm.call @puts(%label) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }

  // One size: TMB_CONNS connections of n records each, in the four
  // structures; 15 rounds of every variant over the same lookups (random
  // connection, random present key), the fastest round printed.  Returns
  // the misses.
  func.func private @tmb_size(%n: i64, %hz: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %ops = arith.constant 20000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nc = layout.constant @TMB_CONNS
    %rsz = layout.size @lkb_rec
    %tsz = layout.size @tinymap
    %bsz = layout.size @tmb_bed
    %b = llvm.call @alloc_zeroed(%bsz) : (i64) -> !llvm.ptr
    %all = arith.muli %nc, %n : i64
    %rb = arith.muli %all, %c8 : i64
    %recs = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %hb = arith.muli %nc, %c8 : i64
    %heads = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    %hms = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    %tb = arith.muli %nc, %tsz : i64
    %tms = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    layout.store %recs, %b, @tmb_bed::@recs : !llvm.ptr, !llvm.ptr
    layout.store %heads, %b, @tmb_bed::@heads : !llvm.ptr, !llvm.ptr
    layout.store %tms, %b, @tmb_bed::@tms : !llvm.ptr, !llvm.ptr
    layout.store %hms, %b, @tmb_bed::@hms : !llvm.ptr, !llvm.ptr
    // Records are allocated round robin over the connections, as streams
    // of concurrent connections are.
    scf.for %c = %c0 to %nc step %c1 : i64 {
      %h = llvm.call @hm_create(%n) : (i64) -> !llvm.ptr
      %hp = llvm.getelementptr %hms[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      scf.for %c = %c0 to %nc step %c1 : i64 {
        %r = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
        %k = arith.muli %i, %c4 : i64
        %hp = llvm.getelementptr %heads[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %hd = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        layout.store %k, %r, @lkb_rec::@id : i64, !llvm.ptr
        layout.store %hd, %r, @lkb_rec::@next : !llvm.ptr, !llvm.ptr
        llvm.store %r, %hp : !llvm.ptr, !llvm.ptr
        %o = arith.muli %c, %n : i64
        %oi = arith.addi %o, %i : i64
        %pp = llvm.getelementptr %recs[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %r, %pp : !llvm.ptr, !llvm.ptr
        %ri = llvm.ptrtoint %r : !llvm.ptr to i64
        %to = arith.muli %c, %tsz : i64
        %tm = llvm.getelementptr %tms[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a = llvm.call @tm_put(%tm, %k, %ri) : (!llvm.ptr, i64, i64) -> i64
        %hq = llvm.getelementptr %hms[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %h = llvm.load %hq : !llvm.ptr -> !llvm.ptr
        %a3 = llvm.call @hm_put(%h, %k, %ri) : (!llvm.ptr, i64, i64) -> i64
      }
    }
    %c4096 = arith.constant 4096 : i64
    %c64k = arith.constant 65536 : i64
    %keys = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
    %k7919 = arith.constant 7919 : i64
    scf.for %i = %c0 to %c4096 step %c1 : i64 {
      %hsh = llvm.call @mix64(%i) : (i64) -> i64
      %c = arith.remui %hsh, %nc : i64
      %x = arith.muli %i, %k7919 : i64
      %j = arith.remui %x, %n : i64
      %k = arith.muli %j, %c4 : i64
      %e = arith.muli %i, %c2 : i64
      %kp = llvm.getelementptr %keys[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c, %kp : i64, !llvm.ptr
      %kq = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %k, %kq : i64, !llvm.ptr
    }
    %rounds = arith.constant 15 : i64
    %big = arith.constant -1 : i64
    %best = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %misses = scf.for %v = %c0 to %c4 step %c1 iter_args(%mv = %c0) -> (i64) : i64 {
      %bm:2 = scf.for %rd = %c0 to %rounds step %c1 iter_args(%bc = %big, %mc = %c0) -> (i64, i64) : i64 {
        %t:2 = func.call @tmb_run(%b, %v, %keys, %n, %ops) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> (i64, i64)
        %bc2 = arith.minui %bc, %t#0 : i64
        %mc2 = arith.addi %mc, %t#1 : i64
        scf.yield %bc2, %mc2 : i64, i64
      }
      %bp = llvm.getelementptr %best[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %bm#0, %bp : i64, !llvm.ptr
      %mv2 = arith.addi %mv, %bm#1 : i64
      scf.yield %mv2 : i64
    }
    %g0 = llvm.mlir.addressof @tmb_head : !llvm.ptr
    llvm.call @puts(%g0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %labels = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %g1 = llvm.mlir.addressof @tmb_lptr : !llvm.ptr
    %g2 = llvm.mlir.addressof @tmb_llist : !llvm.ptr
    %g4 = llvm.mlir.addressof @tmb_lswiss : !llvm.ptr
    %g5 = llvm.mlir.addressof @tmb_ltm : !llvm.ptr
    %l1 = llvm.getelementptr %labels[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %l2 = llvm.getelementptr %labels[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %l3 = llvm.getelementptr %labels[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %g1, %labels : !llvm.ptr, !llvm.ptr
    llvm.store %g2, %l1 : !llvm.ptr, !llvm.ptr
    llvm.store %g4, %l2 : !llvm.ptr, !llvm.ptr
    llvm.store %g5, %l3 : !llvm.ptr, !llvm.ptr
    scf.for %v = %c0 to %c4 step %c1 : i64 {
      %lp = llvm.getelementptr %labels[%v] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %l = llvm.load %lp : !llvm.ptr -> !llvm.ptr
      %bp = llvm.getelementptr %best[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cy = llvm.load %bp : !llvm.ptr -> i64
      func.call @tmb_print(%l, %cy, %ops, %hz) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %g6 = llvm.mlir.addressof @tmb_tail : !llvm.ptr
    llvm.call @puts(%g6) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %all step %c1 : i64 {
      %pp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %r = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%r) : (!llvm.ptr) -> ()
    }
    scf.for %c = %c0 to %nc step %c1 : i64 {
      %to = arith.muli %c, %tsz : i64
      %tm = llvm.getelementptr %tms[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @tm_clear(%tm) : (!llvm.ptr) -> ()
      %hp = llvm.getelementptr %hms[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      llvm.call @hm_destroy(%h) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    llvm.call @free(%heads) : (!llvm.ptr) -> ()
    llvm.call @free(%hms) : (!llvm.ptr) -> ()
    llvm.call @free(%tms) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %misses : i64
  }

  func.func @test_tinymap_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %hz = llvm.call @clock_tsc_hz() : () -> i64
    %g = llvm.mlir.addressof @tmb_sizes : !llvm.ptr
    %miss = scf.for %i = %c0 to %c14 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %p : !llvm.ptr -> i64
      %x = func.call @tmb_size(%n, %hz) : (i64, i64) -> i64
      %m2 = arith.addi %m, %x : i64
      scf.yield %m2 : i64
    }
    %r = llvm.call @t_expect_eq(%c0, %miss, %c0, %c1) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
}
