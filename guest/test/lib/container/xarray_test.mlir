// XArray tests (container/xarray.mlir).  Each returns 0 on success or the
// code of the first failed check.
//
// test_xarray_ops    entries at 0, 1, 63, 64, 4095, 4096, 2^20, 2^40,
//                    2^63 + 5 and 2^64 - 1: load, replace, absent indices,
//                    xa_find in index order, erase with the root lowered
//                    back to shift 0 and freed when the last entry goes.
// test_xarray_random 40000 random store / erase / load operations over
//                    the indices [0, 16384) checked against a direct-indexed
//                    reference array, then a full xa_find walk.
// test_xarray_bench  ns per lookup of n live ids (5000 + i, the virtio-gpu
//                    resource-id pattern: increasing, never reused) in a
//                    newest-first linked list of records (the GPU
//                    backing list it replaced), the Swiss table and the
//                    XArray; fastest of 15 rounds of 50000 lookups
//                    (50000 / (1 + n / 16) for the list).  Fails only when
//                    a lookup misses.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @xa_load(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @xa_store(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @xa_erase(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @xa_find(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @xa_destroy(!llvm.ptr)
  llvm.func @mix64(i64) -> i64
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @xab_head("bench: xarray n \00")
  llvm.mlir.global internal constant @xab_llist(" list \00")
  llvm.mlir.global internal constant @xab_lswiss(" swiss \00")
  llvm.mlir.global internal constant @xab_lxa(" xarray \00")
  llvm.mlir.global internal constant @xab_tail(" (ns/lookup x10)\0A\00")
  llvm.mlir.global internal constant @xat_idx(dense<[0, 1, 63, 64, 4095, 4096, 1048576, 1099511627776, -9223372036854775803, -1]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @xab_sizes(dense<[1, 4, 16, 64, 256, 1024, 4096]> : tensor<7xi64>) : !llvm.array<7 x i64>

  // Entry stored for index i (any non-null pointer value works).
  func.func private @xat_val(%i: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %a = arith.muli %i, %c3 : i64
    %b = arith.ori %a, %c1 : i64
    %p = llvm.inttoptr %b : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @xat_ldidx(%k: i64) -> i64 {
    %g = llvm.mlir.addressof @xat_idx : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @test_xarray_ops() -> i64 attributes {test.cases = "base", test.pure} {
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
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @xarray
    %xa = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %l0 = llvm.call @xa_load(%xa, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %e0 = llvm.icmp "eq" %l0, %null : !llvm.ptr
    %a0 = llvm.call @t_expect(%c0, %e0, %c1) : (i64, i1, i64) -> i64
    // Store all ten (each store keeps the earlier ones).
    %bad = scf.for %k = %c0 to %c10 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %i = func.call @xat_ldidx(%k) : (i64) -> i64
      %v = func.call @xat_val(%i) : (i64) -> !llvm.ptr
      %r = llvm.call @xa_store(%xa, %i, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %rb = arith.cmpi ne, %r, %c0 : i64
      %k1 = arith.addi %k, %c1 : i64
      %miss = scf.for %j = %c0 to %k1 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %ij = func.call @xat_ldidx(%j) : (i64) -> i64
        %vj = func.call @xat_val(%ij) : (i64) -> !llvm.ptr
        %g = llvm.call @xa_load(%xa, %ij) : (!llvm.ptr, i64) -> !llvm.ptr
        %ne = llvm.icmp "ne" %g, %vj : !llvm.ptr
        %x = arith.extui %ne : i1 to i64
        %m2 = arith.addi %m, %x : i64
        scf.yield %m2 : i64
      }
      %x = arith.extui %rb : i1 to i64
      %b2 = arith.addi %b, %x : i64
      %b3 = arith.addi %b2, %miss : i64
      scf.yield %b3 : i64
    }
    %a1 = llvm.call @t_expect_eq(%a0, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %sh = layout.load %xa, @xarray::@shift : !llvm.ptr -> i64
    %c60 = arith.constant 60 : i64
    %a2 = llvm.call @t_expect_eq(%a1, %sh, %c60, %c3) : (i64, i64, i64, i64) -> i64
    // Absent neighbours.
    %c62 = arith.constant 62 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c4097 = arith.constant 4097 : i64
    %n1 = llvm.call @xa_load(%xa, %c62) : (!llvm.ptr, i64) -> !llvm.ptr
    %n2 = llvm.call @xa_load(%xa, %c65) : (!llvm.ptr, i64) -> !llvm.ptr
    %n3 = llvm.call @xa_load(%xa, %c4097) : (!llvm.ptr, i64) -> !llvm.ptr
    %z12 = llvm.icmp "eq" %n1, %n2 : !llvm.ptr
    %z3 = llvm.icmp "eq" %n3, %null : !llvm.ptr
    %z1 = llvm.icmp "eq" %n1, %null : !llvm.ptr
    %za = arith.andi %z12, %z3 : i1
    %zall = arith.andi %za, %z1 : i1
    %a3 = llvm.call @t_expect(%a2, %zall, %c4) : (i64, i1, i64) -> i64
    // Replace keeps one entry.
    %v99 = func.call @xat_val(%c62) : (i64) -> !llvm.ptr
    %rp = llvm.call @xa_store(%xa, %c64, %v99) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %g64 = llvm.call @xa_load(%xa, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    %okr = llvm.icmp "eq" %g64, %v99 : !llvm.ptr
    %a4 = llvm.call @t_expect(%a3, %okr, %c5) : (i64, i1, i64) -> i64
    %v64 = func.call @xat_val(%c64) : (i64) -> !llvm.ptr
    %rp2 = llvm.call @xa_store(%xa, %c64, %v64) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    // xa_find visits the ten in index order (unsigned).
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %walk:3 = scf.for %k = %c0 to %c10 step %c1 iter_args(%from = %c0, %b = %c0, %stop = %c0) -> (i64, i64, i64) : i64 {
      %i = func.call @xat_ldidx(%k) : (i64) -> i64
      %f = llvm.call @xa_find(%xa, %from, %out) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %at = llvm.load %out : !llvm.ptr -> i64
      %v = func.call @xat_val(%i) : (i64) -> !llvm.ptr
      %okv = llvm.icmp "eq" %f, %v : !llvm.ptr
      %oki = arith.cmpi eq, %at, %i : i64
      %ok = arith.andi %okv, %oki : i1
      %x = arith.extui %ok : i1 to i64
      %bad1 = arith.subi %c1, %x : i64
      %b2 = arith.addi %b, %bad1 : i64
      %nf = arith.addi %at, %c1 : i64
      scf.yield %nf, %b2, %at : i64, i64, i64
    }
    %a5 = llvm.call @t_expect_eq(%a4, %walk#1, %c0, %c6) : (i64, i64, i64, i64) -> i64
    // Erase the large indices: the root comes back down to shift 6.
    %er = scf.for %k = %c4 to %c10 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %i = func.call @xat_ldidx(%k) : (i64) -> i64
      %v = func.call @xat_val(%i) : (i64) -> !llvm.ptr
      %e = llvm.call @xa_erase(%xa, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %again = llvm.call @xa_erase(%xa, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok1 = llvm.icmp "eq" %e, %v : !llvm.ptr
      %ok2 = llvm.icmp "eq" %again, %null : !llvm.ptr
      %ok = arith.andi %ok1, %ok2 : i1
      %x = arith.extui %ok : i1 to i64
      %bad1 = arith.subi %c1, %x : i64
      %b2 = arith.addi %b, %bad1 : i64
      scf.yield %b2 : i64
    }
    %a6 = llvm.call @t_expect_eq(%a5, %er, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %sh2 = layout.load %xa, @xarray::@shift : !llvm.ptr -> i64
    %c6s = arith.constant 6 : i64
    %a7 = llvm.call @t_expect_eq(%a6, %sh2, %c6s, %c8) : (i64, i64, i64, i64) -> i64
    %left = scf.for %k = %c0 to %c4 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %i = func.call @xat_ldidx(%k) : (i64) -> i64
      %v = func.call @xat_val(%i) : (i64) -> !llvm.ptr
      %g = llvm.call @xa_load(%xa, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ne = llvm.icmp "ne" %g, %v : !llvm.ptr
      %x = arith.extui %ne : i1 to i64
      %b2 = arith.addi %b, %x : i64
      scf.yield %b2 : i64
    }
    %a8 = llvm.call @t_expect_eq(%a7, %left, %c0, %c9) : (i64, i64, i64, i64) -> i64
    // 64 goes: one level holds 0, 1, 63.
    %e64 = llvm.call @xa_erase(%xa, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    %sh3 = layout.load %xa, @xarray::@shift : !llvm.ptr -> i64
    %a9 = llvm.call @t_expect_eq(%a8, %sh3, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %c63 = arith.constant 63 : i64
    %e1 = llvm.call @xa_erase(%xa, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %e2 = llvm.call @xa_erase(%xa, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %e3 = llvm.call @xa_erase(%xa, %c63) : (!llvm.ptr, i64) -> !llvm.ptr
    %hd = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %gone = llvm.icmp "eq" %hd, %null : !llvm.ptr
    %c11 = arith.constant 11 : i64
    %a10 = llvm.call @t_expect(%a9, %gone, %c11) : (i64, i1, i64) -> i64
    %fz = llvm.call @xa_find(%xa, %c0, %out) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %fzn = llvm.icmp "eq" %fz, %null : !llvm.ptr
    %c12 = arith.constant 12 : i64
    %a11 = llvm.call @t_expect(%a10, %fzn, %c12) : (i64, i1, i64) -> i64
    llvm.call @xa_destroy(%xa) : (!llvm.ptr) -> ()
    llvm.call @free(%xa) : (!llvm.ptr) -> ()
    return %a11 : i64
  }

  func.func @test_xarray_random() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %mask = arith.constant 16383 : i64
    %ops = arith.constant 40000 : i64
    %c16k = arith.constant 16384 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @xarray
    %xa = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %rb = arith.muli %c16k, %c8 : i64
    %ref = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %bad = scf.for %r = %c0 to %ops step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %h = llvm.call @mix64(%r) : (i64) -> i64
      %i = arith.andi %h, %mask : i64
      %hi = arith.shrui %h, %c16 : i64
      %op = arith.remui %hi, %c3 : i64
      %rp = llvm.getelementptr %ref[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %want = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %isst = arith.cmpi eq, %op, %c0 : i64
      %iser = arith.cmpi eq, %op, %c1 : i64
      %x = scf.if %isst -> (i64) {
        %salt = arith.shrui %h, %c2 : i64
        %one = arith.ori %salt, %c1 : i64
        %v = llvm.inttoptr %one : i64 to !llvm.ptr
        %s = llvm.call @xa_store(%xa, %i, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        llvm.store %v, %rp : !llvm.ptr, !llvm.ptr
        %e = arith.cmpi ne, %s, %c0 : i64
        %ei = arith.extui %e : i1 to i64
        scf.yield %ei : i64
      } else {
        %y = scf.if %iser -> (i64) {
          %e = llvm.call @xa_erase(%xa, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %null, %rp : !llvm.ptr, !llvm.ptr
          %ne = llvm.icmp "ne" %e, %want : !llvm.ptr
          %ni = arith.extui %ne : i1 to i64
          scf.yield %ni : i64
        } else {
          %g = llvm.call @xa_load(%xa, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %ne = llvm.icmp "ne" %g, %want : !llvm.ptr
          %ni = arith.extui %ne : i1 to i64
          scf.yield %ni : i64
        }
        scf.yield %y : i64
      }
      %b2 = arith.addi %b, %x : i64
      scf.yield %b2 : i64
    }
    %a0 = llvm.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Walk: xa_find yields exactly the reference's entries, in order.
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %wb = scf.for %i = %c0 to %c16k step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %rp = llvm.getelementptr %ref[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %want = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %f = llvm.call @xa_find(%xa, %i, %out) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %at = llvm.load %out : !llvm.ptr -> i64
      %has = llvm.icmp "ne" %want, %null : !llvm.ptr
      %ok = scf.if %has -> (i1) {
        %e1 = llvm.icmp "eq" %f, %want : !llvm.ptr
        %e2 = arith.cmpi eq, %at, %i : i64
        %e = arith.andi %e1, %e2 : i1
        scf.yield %e : i1
      } else {
        // The next entry, if any, is above i.
        %none = llvm.icmp "eq" %f, %null : !llvm.ptr
        %above = arith.cmpi ugt, %at, %i : i64
        %e = arith.ori %none, %above : i1
        scf.yield %e : i1
      }
      %t = arith.constant true
      %nok = arith.xori %ok, %t : i1
      %x = arith.extui %nok : i1 to i64
      %b2 = arith.addi %b, %x : i64
      scf.yield %b2 : i64
    }
    %a1 = llvm.call @t_expect_eq(%a0, %wb, %c0, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @xa_destroy(%xa) : (!llvm.ptr) -> ()
    %hd = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %gone = llvm.icmp "eq" %hd, %null : !llvm.ptr
    %a2 = llvm.call @t_expect(%a1, %gone, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%xa) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  func.func private @xab_key(%keys: !llvm.ptr, %r: i64) -> i64 {
    %c4095 = arith.constant 4095 : i64
    %i = arith.andi %r, %c4095 : i64
    %p = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k = llvm.load %p : !llvm.ptr -> i64
    return %k : i64
  }

  func.func private @xab_list(%head: !llvm.ptr, %keys: !llvm.ptr, %ops: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t0 = native.rdtsc
    %miss = scf.for %r = %c0 to %ops step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %key = func.call @xab_key(%keys, %r) : (!llvm.ptr, i64) -> i64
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
      %no = llvm.icmp "eq" %f, %null : !llvm.ptr
      %x = arith.extui %no : i1 to i64
      %m2 = arith.addi %m, %x : i64
      scf.yield %m2 : i64
    }
    %t1 = native.rdtsc
    %cy = arith.subi %t1, %t0 : i64
    return %cy, %miss : i64, i64
  }

  func.func private @xab_swiss(%h: !llvm.ptr, %keys: !llvm.ptr, %ops: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %t0 = native.rdtsc
    %miss = scf.for %r = %c0 to %ops step %c1 iter_args(%mm = %c0) -> (i64) : i64 {
      %key = func.call @xab_key(%keys, %r) : (!llvm.ptr, i64) -> i64
      %g = llvm.call @hm_get(%h, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %x = arith.subi %c1, %g : i64
      %m2 = arith.addi %mm, %x : i64
      scf.yield %m2 : i64
    }
    %t1 = native.rdtsc
    %cy = arith.subi %t1, %t0 : i64
    return %cy, %miss : i64, i64
  }

  func.func private @xab_xa(%xa: !llvm.ptr, %keys: !llvm.ptr, %ops: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t0 = native.rdtsc
    %miss = scf.for %r = %c0 to %ops step %c1 iter_args(%mm = %c0) -> (i64) : i64 {
      %key = func.call @xab_key(%keys, %r) : (!llvm.ptr, i64) -> i64
      %g = llvm.call @xa_load(%xa, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      %no = llvm.icmp "eq" %g, %null : !llvm.ptr
      %x = arith.extui %no : i1 to i64
      %m2 = arith.addi %mm, %x : i64
      scf.yield %m2 : i64
    }
    %t1 = native.rdtsc
    %cy = arith.subi %t1, %t0 : i64
    return %cy, %miss : i64, i64
  }

  func.func private @xab_print(%label: !llvm.ptr, %cy: i64, %ops: i64, %hz: i64) {
    %e10 = arith.constant 10000000000 : i64
    %a = arith.muli %cy, %e10 : i64
    %b = arith.divui %a, %hz : i64
    %v = arith.divui %b, %ops : i64
    llvm.call @puts(%label) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }

  func.func private @xab_size(%n: i64, %hz: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %c32k = arith.constant 32768 : i64
    %base = arith.constant 5000 : i64
    %ops = arith.constant 50000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @lkb_rec
    %xsz = layout.size @xarray
    %xa = llvm.call @alloc_zeroed(%xsz) : (i64) -> !llvm.ptr
    %h = llvm.call @hm_create(%n) : (i64) -> !llvm.ptr
    %head = scf.for %i = %c0 to %n step %c1 iter_args(%hd = %null) -> (!llvm.ptr) : i64 {
      %r = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
      %k = arith.addi %base, %i : i64
      layout.store %k, %r, @lkb_rec::@id : i64, !llvm.ptr
      layout.store %hd, %r, @lkb_rec::@next : !llvm.ptr, !llvm.ptr
      %ri = llvm.ptrtoint %r : !llvm.ptr to i64
      %a = llvm.call @xa_store(%xa, %k, %r) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %b = llvm.call @hm_put(%h, %k, %ri) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %r : !llvm.ptr
    }
    %keys = llvm.call @alloc(%c32k) : (i64) -> !llvm.ptr
    %k7919 = arith.constant 7919 : i64
    scf.for %i = %c0 to %c4096 step %c1 : i64 {
      %x = arith.muli %i, %k7919 : i64
      %j = arith.remui %x, %n : i64
      %k = arith.addi %base, %j : i64
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k, %kp : i64, !llvm.ptr
    }
    // The list walks n / 2 records per lookup: fewer lookups keep its
    // rounds short.
    %c16 = arith.constant 16 : i64
    %q = arith.divui %n, %c16 : i64
    %q1 = arith.addi %q, %c1 : i64
    %lops = arith.divui %ops, %q1 : i64
    %rounds = arith.constant 15 : i64
    %big = arith.constant -1 : i64
    %best:6 = scf.for %rd = %c0 to %rounds step %c1 iter_args(%bl = %big, %ml = %c0, %bw = %big, %mw = %c0, %bx = %big, %mx = %c0) -> (i64, i64, i64, i64, i64, i64) : i64 {
      %l:2 = func.call @xab_list(%head, %keys, %lops) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %w:2 = func.call @xab_swiss(%h, %keys, %ops) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %x:2 = func.call @xab_xa(%xa, %keys, %ops) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %bl2 = arith.minui %bl, %l#0 : i64
      %bw2 = arith.minui %bw, %w#0 : i64
      %bx2 = arith.minui %bx, %x#0 : i64
      %ml2 = arith.addi %ml, %l#1 : i64
      %mw2 = arith.addi %mw, %w#1 : i64
      %mx2 = arith.addi %mx, %x#1 : i64
      scf.yield %bl2, %ml2, %bw2, %mw2, %bx2, %mx2 : i64, i64, i64, i64, i64, i64
    }
    %g0 = llvm.mlir.addressof @xab_head : !llvm.ptr
    llvm.call @puts(%g0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %g1 = llvm.mlir.addressof @xab_llist : !llvm.ptr
    func.call @xab_print(%g1, %best#0, %lops, %hz) : (!llvm.ptr, i64, i64, i64) -> ()
    %g2 = llvm.mlir.addressof @xab_lswiss : !llvm.ptr
    func.call @xab_print(%g2, %best#2, %ops, %hz) : (!llvm.ptr, i64, i64, i64) -> ()
    %g3 = llvm.mlir.addressof @xab_lxa : !llvm.ptr
    func.call @xab_print(%g3, %best#4, %ops, %hz) : (!llvm.ptr, i64, i64, i64) -> ()
    %g4 = llvm.mlir.addressof @xab_tail : !llvm.ptr
    llvm.call @puts(%g4) : (!llvm.ptr) -> ()
    %fin = scf.while (%r = %head) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %null : !llvm.ptr
      scf.condition(%more) %r : !llvm.ptr
    } do {
    ^bb0(%r: !llvm.ptr):
      %nx = layout.load %r, @lkb_rec::@next : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%r) : (!llvm.ptr) -> ()
      scf.yield %nx : !llvm.ptr
    }
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    llvm.call @xa_destroy(%xa) : (!llvm.ptr) -> ()
    llvm.call @free(%xa) : (!llvm.ptr) -> ()
    llvm.call @hm_destroy(%h) : (!llvm.ptr) -> ()
    %m1 = arith.addi %best#1, %best#3 : i64
    %m2 = arith.addi %m1, %best#5 : i64
    return %m2 : i64
  }

  func.func @test_xarray_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %hz = llvm.call @clock_tsc_hz() : () -> i64
    %g = llvm.mlir.addressof @xab_sizes : !llvm.ptr
    %miss = scf.for %i = %c0 to %c7 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %p : !llvm.ptr -> i64
      %x = func.call @xab_size(%n, %hz) : (i64, i64) -> i64
      %m2 = arith.addi %m, %x : i64
      scf.yield %m2 : i64
    }
    %r = llvm.call @t_expect_eq(%c0, %miss, %c0, %c1) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
}
