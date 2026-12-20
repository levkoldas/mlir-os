// Object attribute tests (store/attr.mlir) on the scratch disk "r0store"
// (tools/verify.sh cases store and store-pmem; skipped without it):
//   values      string, negative integer and decimal attributes read back
//               exactly; a decimal given as 3.0 reads as 3 with scale 0
//   column      70 decimals on one object (two ALP vectors, mixed scales)
//               read back exactly
//   find        exact integer and string matches, a numeric range across
//               integers and decimals of two objects, any value; after a
//               delete the old string no longer matches
//   durability  everything again after a remount
//   snapshot    a shard snapshot keeps the old value of a later overwrite
//   delete      attr_delete_object removes the object and its index
//               entries; the extent refcounts stay consistent
// test_store_attr_bigrange: the decimal 43682988485963829.13 (62
//   significant bits) lies in the integer range [43682988485963829,
//   43682988485963830] although its rounded-twice index key is below the
//   lower bound's; attr_find of that range finds it (a range scanned from
//   the bound's own key missed it).
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("attr test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("attr test: failed check \00")
  llvm.mlir.global internal constant @k_color("color")
  llvm.mlir.global internal constant @k_n("n")
  llvm.mlir.global internal constant @k_w("w")
  llvm.mlir.global internal constant @k_v("v")
  llvm.mlir.global internal constant @v_red("red")
  llvm.mlir.global internal constant @v_x("x")
  llvm.mlir.global internal constant @k_big("big")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @stt_refcheck(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @attr_set(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @attr_del(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @attr_scan(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @attr_find(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @attr_delete_object(!llvm.ptr, i64) -> i64

  // Value builders (@attr_val in v).
  func.func private @vint(%v: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %k = layout.constant @ATTR_INT
    layout.store %k, %v, @attr_val::@kind : i64, !llvm.ptr
    layout.store %n, %v, @attr_val::@num : i64, !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func private @vdec(%v: !llvm.ptr, %n: i64, %s: i64) -> !llvm.ptr {
    %k = layout.constant @ATTR_DEC
    layout.store %k, %v, @attr_val::@kind : i64, !llvm.ptr
    layout.store %n, %v, @attr_val::@num : i64, !llvm.ptr
    layout.store %s, %v, @attr_val::@scale : i64, !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func private @vstr(%v: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %k = layout.constant @ATTR_STR
    layout.store %k, %v, @attr_val::@kind : i64, !llvm.ptr
    layout.store %p, %v, @attr_val::@ptr : !llvm.ptr, !llvm.ptr
    layout.store %n, %v, @attr_val::@len : i64, !llvm.ptr
    return %v : !llvm.ptr
  }
  // attr_scan callback: cx = {count, kind, num, scale, first string byte}.
  func.func private @cb_take(%cx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %cx : i64, !llvm.ptr
    %kind = layout.load %v, @attr_val::@kind : !llvm.ptr -> i64
    %num = layout.load %v, @attr_val::@num : !llvm.ptr -> i64
    %sc = layout.load %v, @attr_val::@scale : !llvm.ptr -> i64
    %len = layout.load %v, @attr_val::@len : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %kind, %p1 : i64, !llvm.ptr
    %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %num, %p2 : i64, !llvm.ptr
    %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %sc, %p3 : i64, !llvm.ptr
    %ks = layout.constant @ATTR_STR
    %isstr = arith.cmpi eq, %kind, %ks : i64
    %some = arith.cmpi ugt, %len, %c0 : i64
    %b = arith.andi %isstr, %some : i1
    %first = scf.if %b -> (i64) {
      %p = layout.load %v, @attr_val::@ptr : !llvm.ptr -> !llvm.ptr
      %ch = llvm.load %p : !llvm.ptr -> i8
      %x = arith.extui %ch : i8 to i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %p4 = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %first, %p4 : i64, !llvm.ptr
    return %c0 : i64
  }
  // attr_find callback: cx = {count, xor of the object ids}.
  func.func private @cb_found(%cx: !llvm.ptr, %oid: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %cx : i64, !llvm.ptr
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %x = llvm.load %p1 : !llvm.ptr -> i64
    %y = arith.xori %x, %oid : i64
    llvm.store %y, %p1 : i64, !llvm.ptr
    return %c0 : i64
  }
  // Attribute key of oid (at snap, 0 = live) into cx; the scan result.
  func.func private @get(%st: !llvm.ptr, %oid: i64, %snap: i64, %k: !llvm.ptr, %kl: i64, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    llvm.store %c0, %cx : i64, !llvm.ptr
    %cb = work.fn_addr @cb_take
    %r = llvm.call @attr_scan(%st, %oid, %snap, %k, %kl, %cb, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // cx holds one attribute (kind, num, scale).
  func.func private @is(%cx: !llvm.ptr, %kind: i64, %num: i64, %sc: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %m = llvm.load %p2 : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %s = llvm.load %p3 : !llvm.ptr -> i64
    %a = arith.cmpi eq, %n, %c1 : i64
    %b = arith.cmpi eq, %k, %kind : i64
    %c = arith.cmpi eq, %m, %num : i64
    %d = arith.cmpi eq, %s, %sc : i64
    %ab = arith.andi %a, %b : i1
    %cd = arith.andi %c, %d : i1
    %r = arith.andi %ab, %cd : i1
    return %r : i1
  }
  // Objects found for key with (lo, hi) (null: any / exact): (count, xor).
  func.func private @find(%st: !llvm.ptr, %k: !llvm.ptr, %kl: i64, %lo: !llvm.ptr, %hi: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cx : i64, !llvm.ptr
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %p1 : i64, !llvm.ptr
    %cb = work.fn_addr @cb_found
    %r = llvm.call @attr_find(%st, %k, %kl, %lo, %hi, %cb, %cx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %x = llvm.load %p1 : !llvm.ptr -> i64
    return %r, %x : i64, i64
  }
  // Decimal i of the column object: (i * 37 - 1000) / 10^(i mod 4).
  func.func private @dcol(%i: i64) -> (i64, i64) {
    %c4 = arith.constant 4 : i64
    %c37 = arith.constant 37 : i64
    %c1000 = arith.constant 1000 : i64
    %a = arith.muli %i, %c37 : i64
    %n = arith.subi %a, %c1000 : i64
    %s = arith.remui %i, %c4 : i64
    return %n, %s : i64, i64
  }
  // The canonical form of num / 10^scale.
  func.func private @canon(%n: i64, %s: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %r:2 = scf.while (%m = %n, %t = %s) : (i64, i64) -> (i64, i64) {
      %pos = arith.cmpi sgt, %t, %c0 : i64
      %rem = arith.remsi %m, %c10 : i64
      %z = arith.cmpi eq, %rem, %c0 : i64
      %go = arith.andi %pos, %z : i1
      scf.condition(%go) %m, %t : i64, i64
    } do {
    ^bb0(%m2: i64, %t2: i64):
      %q = arith.divsi %m2, %c10 : i64
      %t3 = arith.subi %t2, %c1 : i64
      scf.yield %q, %t3 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }
  // Values of o1/o2 and the column object (codes base + 0..).
  func.func private @check_all(%st: !llvm.ptr, %o1: i64, %o3: i64, %acc: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c70 = arith.constant 70 : i64
    %c125 = arith.constant 125 : i64
    %c114 = arith.constant 114 : i64
    %cm42 = arith.constant -42 : i64
    %kint = layout.constant @ATTR_INT
    %kdec = layout.constant @ATTR_DEC
    %kstr = layout.constant @ATTR_STR
    %cx = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %kn = llvm.mlir.addressof @k_n : !llvm.ptr
    %kw = llvm.mlir.addressof @k_w : !llvm.ptr
    %kv = llvm.mlir.addressof @k_v : !llvm.ptr
    %kc = llvm.mlir.addressof @k_color : !llvm.ptr
    %g1 = func.call @get(%st, %o1, %c0, %kn, %c1, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %i1 = func.call @is(%cx, %kint, %cm42, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %b0 = arith.addi %base, %c0 : i64
    %e1 = llvm.call @t_expect(%acc, %i1, %b0) : (i64, i1, i64) -> i64
    %g2 = func.call @get(%st, %o1, %c0, %kw, %c1, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %i2 = func.call @is(%cx, %kdec, %c125, %c2) : (!llvm.ptr, i64, i64, i64) -> i1
    %b1 = arith.addi %base, %c1 : i64
    %e2 = llvm.call @t_expect(%e1, %i2, %b1) : (i64, i1, i64) -> i64
    %g3 = func.call @get(%st, %o1, %c0, %kv, %c1, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %i3 = func.call @is(%cx, %kdec, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %b2 = arith.addi %base, %c2 : i64
    %e3 = llvm.call @t_expect(%e2, %i3, %b2) : (i64, i1, i64) -> i64
    %g4 = func.call @get(%st, %o1, %c0, %kc, %c5, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %i4 = func.call @is(%cx, %kstr, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %p4 = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %ch = llvm.load %p4 : !llvm.ptr -> i64
    %isr = arith.cmpi eq, %ch, %c114 : i64
    %i4b = arith.andi %i4, %isr : i1
    %b3 = arith.addi %base, %c3 : i64
    %e4 = llvm.call @t_expect(%e3, %i4b, %b3) : (i64, i1, i64) -> i64
    // The column: key {'d', i}.
    %key = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %dch = arith.constant 100 : i8
    llvm.store %dch, %key : i8, !llvm.ptr
    %k1 = llvm.getelementptr %key[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %e5 = scf.for %i = %c0 to %c70 step %c1 iter_args(%a = %e4) -> (i64) : i64 {
      %ib = arith.trunci %i : i64 to i8
      llvm.store %ib, %k1 : i8, !llvm.ptr
      %g = func.call @get(%st, %o3, %c0, %key, %c2, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %d:2 = func.call @dcol(%i) : (i64) -> (i64, i64)
      %cn:2 = func.call @canon(%d#0, %d#1) : (i64, i64) -> (i64, i64)
      %ok = func.call @is(%cx, %kdec, %cn#0, %cn#1) : (!llvm.ptr, i64, i64, i64) -> i1
      %c4 = arith.constant 4 : i64
      %b4 = arith.addi %base, %c4 : i64
      %x = llvm.call @t_expect(%a, %ok, %b4) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    return %e5 : i64
  }

  func.func @test_store_attr() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c70 = arith.constant 70 : i64
    %c125 = arith.constant 125 : i64
    %cm42 = arith.constant -42 : i64
    %enoent = arith.constant -2 : i64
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
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %vx = llvm.mlir.addressof @v_x : !llvm.ptr
        %o1 = llvm.call @obj_create(%st, %c1, %vx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %o2 = llvm.call @obj_create(%st, %c0, %vx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %o3 = llvm.call @obj_create(%st, %c1, %vx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %vs = layout.size @attr_val
        %v = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %kn = llvm.mlir.addressof @k_n : !llvm.ptr
        %kw = llvm.mlir.addressof @k_w : !llvm.ptr
        %kv = llvm.mlir.addressof @k_v : !llvm.ptr
        %kc = llvm.mlir.addressof @k_color : !llvm.ptr
        %red = llvm.mlir.addressof @v_red : !llvm.ptr
        // o1: color=red, n=-42, w=1.25, v=3.0 (canonical 3, scale 0);
        // o2: n=7, w=1.5.
        %a1 = func.call @vstr(%v, %red, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %s1 = llvm.call @attr_set(%st, %o1, %kc, %c5, %a1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %a2 = func.call @vint(%v, %cm42) : (!llvm.ptr, i64) -> !llvm.ptr
        %s2 = llvm.call @attr_set(%st, %o1, %kn, %c1, %a2) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %a3 = func.call @vdec(%v, %c125, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %s3 = llvm.call @attr_set(%st, %o1, %kw, %c1, %a3) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %a4 = func.call @vdec(%v, %c30, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %s4 = llvm.call @attr_set(%st, %o1, %kv, %c1, %a4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %c7 = arith.constant 7 : i64
        %a5 = func.call @vint(%v, %c7) : (!llvm.ptr, i64) -> !llvm.ptr
        %s5 = llvm.call @attr_set(%st, %o2, %kn, %c1, %a5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %a6 = func.call @vdec(%v, %c15, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %s6 = llvm.call @attr_set(%st, %o2, %kw, %c1, %a6) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %s12 = arith.ori %s1, %s2 : i64
        %s34 = arith.ori %s3, %s4 : i64
        %s56 = arith.ori %s5, %s6 : i64
        %s14 = arith.ori %s12, %s34 : i64
        %sall = arith.ori %s14, %s56 : i64
        %oks = arith.cmpi eq, %sall, %c0 : i64
        %e1 = llvm.call @t_expect(%c0, %oks, %c2) : (i64, i1, i64) -> i64
        // The column object.
        %key = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
        %dch = arith.constant 100 : i8
        llvm.store %dch, %key : i8, !llvm.ptr
        %k1 = llvm.getelementptr %key[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %e2 = scf.for %i = %c0 to %c70 step %c1 iter_args(%a = %e1) -> (i64) : i64 {
          %ib = arith.trunci %i : i64 to i8
          llvm.store %ib, %k1 : i8, !llvm.ptr
          %d:2 = func.call @dcol(%i) : (i64) -> (i64, i64)
          %av = func.call @vdec(%v, %d#0, %d#1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %x = llvm.call @attr_set(%st, %o3, %key, %c2, %av) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %ok = arith.cmpi eq, %x, %c0 : i64
          %y = llvm.call @t_expect(%a, %ok, %c3) : (i64, i1, i64) -> i64
          scf.yield %y : i64
        }
        %e3 = func.call @check_all(%st, %o1, %o3, %e2, %c10) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        // find: n = -42 -> o1; n in [-100, 10] -> o1, o2; color red ->
        // o1; color any -> o1; w in [1.25, 1.5] -> o1, o2.
        %lo = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %hi = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %l1 = func.call @vint(%lo, %cm42) : (!llvm.ptr, i64) -> !llvm.ptr
        %f1:2 = func.call @find(%st, %kn, %c1, %l1, %z) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %ok1a = arith.cmpi eq, %f1#0, %c1 : i64
        %ok1b = arith.cmpi eq, %f1#1, %o1 : i64
        %ok1 = arith.andi %ok1a, %ok1b : i1
        %e4 = llvm.call @t_expect(%e3, %ok1, %c20) : (i64, i1, i64) -> i64
        %cm100 = arith.constant -100 : i64
        %l2 = func.call @vint(%lo, %cm100) : (!llvm.ptr, i64) -> !llvm.ptr
        %h2 = func.call @vint(%hi, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
        %f2:2 = func.call @find(%st, %kn, %c1, %l2, %h2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %both = arith.xori %o1, %o2 : i64
        %ok2a = arith.cmpi eq, %f2#0, %c2 : i64
        %ok2b = arith.cmpi eq, %f2#1, %both : i64
        %ok2 = arith.andi %ok2a, %ok2b : i1
        %c21 = arith.constant 21 : i64
        %e5 = llvm.call @t_expect(%e4, %ok2, %c21) : (i64, i1, i64) -> i64
        %l3 = func.call @vstr(%lo, %red, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %f3:2 = func.call @find(%st, %kc, %c5, %l3, %z) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %f4:2 = func.call @find(%st, %kc, %c5, %z, %z) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %ok3a = arith.cmpi eq, %f3#1, %o1 : i64
        %ok3b = arith.cmpi eq, %f4#1, %o1 : i64
        %ok3c = arith.cmpi eq, %f4#0, %c1 : i64
        %ok3ab = arith.andi %ok3a, %ok3b : i1
        %ok3 = arith.andi %ok3ab, %ok3c : i1
        %c22 = arith.constant 22 : i64
        %e6 = llvm.call @t_expect(%e5, %ok3, %c22) : (i64, i1, i64) -> i64
        %l5 = func.call @vdec(%lo, %c125, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %h5 = func.call @vdec(%hi, %c15, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %f5:2 = func.call @find(%st, %kw, %c1, %l5, %h5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %ok5 = arith.cmpi eq, %f5#1, %both : i64
        %c23 = arith.constant 23 : i64
        %e7 = llvm.call @t_expect(%e6, %ok5, %c23) : (i64, i1, i64) -> i64
        // Delete color: gone from the object and the index.
        %d1 = llvm.call @attr_del(%st, %o1, %kc, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %d2 = llvm.call @attr_del(%st, %o1, %kc, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %f6:2 = func.call @find(%st, %kc, %c5, %l3, %z) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %ok6a = arith.cmpi eq, %d1, %c0 : i64
        %ok6b = arith.cmpi eq, %d2, %enoent : i64
        %ok6c = arith.cmpi eq, %f6#0, %c0 : i64
        %ok6ab = arith.andi %ok6a, %ok6b : i1
        %ok6 = arith.andi %ok6ab, %ok6c : i1
        %c24 = arith.constant 24 : i64
        %e8 = llvm.call @t_expect(%e7, %ok6, %c24) : (i64, i1, i64) -> i64
        // Put color back for check_all, then remount.
        %a7 = func.call @vstr(%v, %red, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %s7 = llvm.call @attr_set(%st, %o1, %kc, %c5, %a7) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %t = arith.constant true
        %m = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %e9 = func.call @check_all(%st2, %o1, %o3, %e8, %c30) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          // A shard snapshot sees n = -42 after n is set to 5.
          %snap = llvm.call @store_snapshot(%st2, %c1) : (!llvm.ptr, i64) -> i64
          %a8 = func.call @vint(%v, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
          %s8 = llvm.call @attr_set(%st2, %o1, %kn, %c1, %a8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %cx = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
          %kint = layout.constant @ATTR_INT
          %g1 = func.call @get(%st2, %o1, %snap, %kn, %c1, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %old = func.call @is(%cx, %kint, %cm42, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
          %g2 = func.call @get(%st2, %o1, %c0, %kn, %c1, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %new = func.call @is(%cx, %kint, %c5, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
          %on = arith.andi %old, %new : i1
          %e10 = llvm.call @t_expect(%e9, %on, %c40) : (i64, i1, i64) -> i64
          // Delete o2 with its attributes: n in [-100, 10] finds only o1.
          %dl = llvm.call @attr_delete_object(%st2, %o2) : (!llvm.ptr, i64) -> i64
          %sz = llvm.call @obj_size(%st2, %o2) : (!llvm.ptr, i64) -> i64
          %l7 = func.call @vint(%lo, %cm100) : (!llvm.ptr, i64) -> !llvm.ptr
          %h7 = func.call @vint(%hi, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
          %f7:2 = func.call @find(%st2, %kn, %c1, %l7, %h7) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
          %ok7a = arith.cmpi eq, %dl, %c0 : i64
          %ok7b = arith.cmpi eq, %sz, %enoent : i64
          %ok7c = arith.cmpi eq, %f7#1, %o1 : i64
          %c51 = arith.constant 51 : i64
          %c52 = arith.constant 52 : i64
          %e11a = llvm.call @t_expect(%e10, %ok7a, %c50) : (i64, i1, i64) -> i64
          %e11b = llvm.call @t_expect(%e11a, %ok7b, %c51) : (i64, i1, i64) -> i64
          %e11 = llvm.call @t_expect(%e11b, %ok7c, %c52) : (i64, i1, i64) -> i64
          %nx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %rc = llvm.call @stt_refcheck(%st2, %nx) : (!llvm.ptr, !llvm.ptr) -> i64
          %okrc = arith.cmpi eq, %rc, %c0 : i64
          %e12 = llvm.call @t_expect(%e11, %okrc, %c60) : (i64, i1, i64) -> i64
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          scf.yield %e12 : i64
        } else {
          %c99 = arith.constant 99 : i64
          scf.yield %c99 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %bad = arith.cmpi ne, %r2, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %r2) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  func.func @test_store_attr_bigrange() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %m = arith.constant 4368298848596382913 : i64
    %lo = arith.constant 43682988485963829 : i64
    %hi = arith.constant 43682988485963830 : i64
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
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %vx = llvm.mlir.addressof @v_x : !llvm.ptr
        %o = llvm.call @obj_create(%st, %c1, %vx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %vs = layout.size @attr_val
        %v = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %vl = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %vh = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %kb = llvm.mlir.addressof @k_big : !llvm.ptr
        %a = func.call @vdec(%v, %m, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %set = llvm.call @attr_set(%st, %o, %kb, %c3, %a) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %pl = func.call @vint(%vl, %lo) : (!llvm.ptr, i64) -> !llvm.ptr
        %ph = func.call @vint(%vh, %hi) : (!llvm.ptr, i64) -> !llvm.ptr
        %fd:2 = func.call @find(%st, %kb, %c3, %pl, %ph) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        // Just above the value: nothing.
        %lo2 = arith.addi %lo, %c1 : i64
        %pl2 = func.call @vint(%vl, %lo2) : (!llvm.ptr, i64) -> !llvm.ptr
        %fe:2 = func.call @find(%st, %kb, %c3, %pl2, %ph) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %e1 = llvm.call @t_expect_eq(%c0, %set, %c0, %c1) : (i64, i64, i64, i64) -> i64
        %e2 = llvm.call @t_expect_eq(%e1, %fd#0, %c1, %c2) : (i64, i64, i64, i64) -> i64
        %e3 = llvm.call @t_expect_eq(%e2, %fd#1, %o, %c3) : (i64, i64, i64, i64) -> i64
        %e4 = llvm.call @t_expect_eq(%e3, %fe#0, %c0, %c4) : (i64, i64, i64, i64) -> i64
        %t = arith.constant true
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        scf.yield %e4 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
