// Named system objects in the production object store (store_default,
// guest/store): small records services keep across boots, such as the TLS
// server identity (net/tls/identity.mlir), looked up by a name.
//
//   sysobj_get(name, nlen, buf, cap) -> data length | -ENOENT | -EAGAIN (no
//       store mounted) | -EMSGSIZE (cap too small) | -EINVAL (nlen not
//       1..SYSOBJ_NAME_MAX) | store error
//   sysobj_put(name, nlen, data, len) -> 0 | -EAGAIN | -EINVAL | store error
//       creates or replaces the object and commits shard 0 (durable on
//       return)
//
// Layout: collection SYSOBJ_COLL of shard 0 maps fnv1a64(name) to an
// object holding {@sysobj_hdr: name length} || name || data
// (guest/layout/sysobj.mlir).  The stored name is compared on every read,
// so a hash collision reads as absent (-ENOENT) and a put over a colliding
// name replaces the other record.  A replacement creates the new object,
// repoints the collection entry and deletes the old object before the one
// shard-0 commit, so a crash leaves either the old or the new record.
// Writers are serialised: a put that finds another one in progress
// returns -EAGAIN (callers retry); readers take no lock.
// Costs: O(log n) tree operations plus O(len) copying per call, one commit
// per put.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64

  // 1 while a put runs.
  llvm.mlir.global internal @sysobj_busy(0 : i64) {alignment = 8 : i64} : i64

  func.func private @name_ok(%nlen: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %max = layout.constant @SYSOBJ_NAME_MAX
    %lo = arith.cmpi sge, %nlen, %c1 : i64
    %hi = arith.cmpi sle, %nlen, %max : i64
    %ok = arith.andi %lo, %hi : i1
    return %ok : i1
  }

  func.func @sysobj_get(%name: !llvm.ptr, %nlen: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    %eio = arith.constant -5 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @name_ok(%nlen) : (i64) -> i1
    cf.cond_br %ok, ^store, ^ret(%einval : i64)
  ^store:
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%eagain : i64), ^lookup
  ^lookup:
    %coll = layout.constant @SYSOBJ_COLL
    %key = llvm.call @fnv1a64(%name, %nlen) : (!llvm.ptr, i64) -> i64
    %oid = llvm.call @coll_get(%st, %c0, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
    %miss = arith.cmpi slt, %oid, %c0 : i64
    cf.cond_br %miss, ^ret(%oid : i64), ^size
  ^size:
    %sz = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %szbad = arith.cmpi slt, %sz, %c0 : i64
    cf.cond_br %szbad, ^ret(%sz : i64), ^read
  ^read:
    %tmp = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %tn = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    cf.cond_br %tn, ^ret(%enomem : i64), ^copy
  ^copy:
    %n = llvm.call @obj_read(%st, %oid, %c0, %tmp, %sz) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %short = arith.cmpi ne, %n, %sz : i64
    %nneg = arith.cmpi slt, %n, %c0 : i64
    %rerr = arith.select %nneg, %n, %eio : i64
    cf.cond_br %short, ^done(%rerr : i64), ^check
  ^check:
    %hsz = layout.size @sysobj_hdr
    %head = arith.addi %hsz, %nlen : i64
    %fits = arith.cmpi sge, %sz, %head : i64
    cf.cond_br %fits, ^check2, ^done(%enoent : i64)
  ^check2:
    %sl = layout.load %tmp, @sysobj_hdr::@name_len : !llvm.ptr -> i64
    %samel = arith.cmpi eq, %sl, %nlen : i64
    %sn = llvm.getelementptr %tmp[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @memcmp(%sn, %name, %nlen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %c0i = arith.constant 0 : i32
    %samen = arith.cmpi eq, %d, %c0i : i32
    %same = arith.andi %samel, %samen : i1
    cf.cond_br %same, ^data, ^done(%enoent : i64)
  ^data:
    %dl = arith.subi %sz, %head : i64
    %big = arith.cmpi sgt, %dl, %cap : i64
    cf.cond_br %big, ^done(%emsgsize : i64), ^out
  ^out:
    %src = llvm.getelementptr %tmp[%head] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%buf, %src, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^done(%dl : i64)
  ^done(%res: i64):
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @sysobj_put(%name: !llvm.ptr, %nlen: i64, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok0 = func.call @name_ok(%nlen) : (i64) -> i1
    %lok = arith.cmpi sge, %len, %c0 : i64
    %ok = arith.andi %ok0, %lok : i1
    cf.cond_br %ok, ^store, ^ret(%einval : i64)
  ^store:
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%eagain : i64), ^claim
  ^claim:
    %g = llvm.mlir.addressof @sysobj_busy : !llvm.ptr
    %x = llvm.cmpxchg %g, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^build, ^ret(%eagain : i64)
  ^build:
    %hsz = layout.size @sysobj_hdr
    %head = arith.addi %hsz, %nlen : i64
    %tot = arith.addi %head, %len : i64
    %obj = llvm.call @alloc(%tot) : (i64) -> !llvm.ptr
    %on = llvm.icmp "eq" %obj, %z : !llvm.ptr
    cf.cond_br %on, ^release(%enomem : i64), ^fill
  ^fill:
    layout.store %nlen, %obj, @sysobj_hdr::@name_len : i64, !llvm.ptr
    %np = llvm.getelementptr %obj[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c1p = llvm.call @memcpy(%np, %name, %nlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %dp = llvm.getelementptr %obj[%head] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c2p = llvm.call @memcpy(%dp, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %coll = layout.constant @SYSOBJ_COLL
    %key = llvm.call @fnv1a64(%name, %nlen) : (!llvm.ptr, i64) -> i64
    %old = llvm.call @coll_get(%st, %c0, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
    %oid = llvm.call @obj_create(%st, %c0, %obj, %tot) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%obj) : (!llvm.ptr) -> ()
    %cbad = arith.cmpi slt, %oid, %c0 : i64
    cf.cond_br %cbad, ^release(%oid : i64), ^link
  ^link:
    %p = llvm.call @coll_put(%st, %c0, %coll, %key, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %pbad = arith.cmpi slt, %p, %c0 : i64
    cf.cond_br %pbad, ^unmake(%p : i64), ^retire
  ^unmake(%pe: i64):
    %d0 = llvm.call @obj_delete(%st, %oid) : (!llvm.ptr, i64) -> i64
    cf.br ^release(%pe : i64)
  ^retire:
    %hadold = arith.cmpi sge, %old, %c0 : i64
    scf.if %hadold {
      %d1 = llvm.call @obj_delete(%st, %old) : (!llvm.ptr, i64) -> i64
    }
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    cf.br ^release(%cm : i64)
  ^release(%res: i64):
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
