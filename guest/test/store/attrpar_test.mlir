// Attribute concurrency and parallel select tests (store/attr.mlir) on the
// scratch disk "r0store" (tools/cases/store.sh; skipped without it):
//   attr_par         8 tasks, each owning 4 objects on shard tid mod 4,
//                    set them in 6 rounds: keys that exist (e0..e3, set on
//                    a seed object first), keys new to the volume that all
//                    tasks race to create (s0..s5) and keys of the task
//                    alone (p tid r).  Every value reads back; the key
//                    dictionary object holds each key exactly once (ids
//                    are positions, so unique and dense); attr_find of a
//                    raced key finds all 32 objects; all of it again after
//                    a simulated power loss and remount
//   attr_select_par  320 objects (one setter task per shard) with
//                    pseudo-random attributes a (int 0..7), b (int 0..49,
//                    absent on about a quarter), c (one of "p" "q" "r"
//                    "s"), d (decimal 0.00..9.99); 60 random queries of
//                    1..12 predicates (equality, ranges, presence) in 1..3
//                    alternatives: attr_select returns exactly the objects
//                    of the serial reference evaluation of the query over
//                    every object
//   attr_par_bench   concurrent updates of existing keys: 8 objects (two
//                    per shard) updated 8 times each by 1 task, by 8
//                    tasks, and by 8 tasks that also create a new key
//                    every 4th round (us per update, 3 runs each); then
//                    attr_select over 512 objects: broad and selective
//                    queries of 1, 2, 4 and 8 predicates, 9 rounds each
//                    alternating with a serial reference evaluation (the
//                    algorithm before parallel select, in this file):
//                    median us of both and the result size
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("attr par test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @s_pqrs("pqrs")
  llvm.mlir.global internal constant @s_abcd("abcd")
  llvm.mlir.global internal constant @m_set1("attr par bench: set us/op, 1 task \00")
  llvm.mlir.global internal constant @m_setn("attr par bench: set us/op, 8 tasks \00")
  llvm.mlir.global internal constant @m_setm("attr par bench: set us/op, 8 tasks with new keys \00")
  llvm.mlir.global internal constant @m_lerr("attr par bench: dataset load failed, -err \00")
  llvm.mlir.global internal constant @m_load("attr par bench: dataset objects \00")
  llvm.mlir.global internal constant @m_sel("attr par bench: select query \00")
  llvm.mlir.global internal constant @m_us(" median us \00")
  llvm.mlir.global internal constant @m_ser(" serial reference median us \00")
  llvm.mlir.global internal constant @m_cnt(" objects \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vi_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @attr_set(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @attr_scan(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @attr_find(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @attr_select(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @roaring_foreach(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @roaring_from_sorted(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @roaring_optimize(!llvm.ptr) -> i64
  llvm.func @roaring_and(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_or(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_cardinality(!llvm.ptr) -> i64
  llvm.func @roaring_free(!llvm.ptr)

  // ---- helpers --------------------------------------------------------------
  // splitmix64 (Steele, Lea, Flood, OOPSLA 2014).
  func.func private @mix(%x: i64) -> i64 {
    %g = arith.constant -7046029254386353131 : i64
    %m1 = arith.constant -4658895280553007687 : i64
    %m2 = arith.constant -7723592293110705685 : i64
    %c30 = arith.constant 30 : i64
    %c27 = arith.constant 27 : i64
    %c31 = arith.constant 31 : i64
    %z0 = arith.addi %x, %g : i64
    %a = arith.shrui %z0, %c30 : i64
    %z1 = arith.xori %z0, %a : i64
    %z2 = arith.muli %z1, %m1 : i64
    %b = arith.shrui %z2, %c27 : i64
    %z3 = arith.xori %z2, %b : i64
    %z4 = arith.muli %z3, %m2 : i64
    %c = arith.shrui %z4, %c31 : i64
    %z5 = arith.xori %z4, %c : i64
    return %z5 : i64
  }
  // The three key bytes (a, b, c) into k.
  func.func private @key3(%k: !llvm.ptr, %a: i64, %b: i64, %c: i64) {
    %a8 = arith.trunci %a : i64 to i8
    %b8 = arith.trunci %b : i64 to i8
    %c8 = arith.trunci %c : i64 to i8
    llvm.store %a8, %k : i8, !llvm.ptr
    %k1 = llvm.getelementptr %k[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b8, %k1 : i8, !llvm.ptr
    %k2 = llvm.getelementptr %k[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %c8, %k2 : i8, !llvm.ptr
    return
  }
  func.func private @vset(%v: !llvm.ptr, %kind: i64, %num: i64, %scale: i64, %p: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %v, @attr_val::@key : i64, !llvm.ptr
    layout.store %kind, %v, @attr_val::@kind : i64, !llvm.ptr
    layout.store %num, %v, @attr_val::@num : i64, !llvm.ptr
    layout.store %scale, %v, @attr_val::@scale : i64, !llvm.ptr
    layout.store %len, %v, @attr_val::@len : i64, !llvm.ptr
    layout.store %p, %v, @attr_val::@ptr : !llvm.ptr, !llvm.ptr
    return
  }
  func.func private @set_int(%st: !llvm.ptr, %oid: i64, %k: !llvm.ptr, %kl: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %vs = layout.size @attr_val
    %v = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ki = layout.constant @ATTR_INT
    func.call @vset(%v, %ki, %n, %c0, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
    %r = llvm.call @attr_set(%st, %oid, %k, %kl, %v) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  // attr_scan callback: cx = {count, num}.
  func.func private @cb_num(%cx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %cx : i64, !llvm.ptr
    %num = layout.load %v, @attr_val::@num : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %num, %p1 : i64, !llvm.ptr
    return %c0 : i64
  }
  // Integer attribute k of oid equals want (exactly one reported).
  func.func private @has_int(%st: !llvm.ptr, %oid: i64, %k: !llvm.ptr, %kl: i64, %want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cx : i64, !llvm.ptr
    %cb = work.fn_addr @cb_num
    %r = llvm.call @attr_scan(%st, %oid, %c0, %k, %kl, %cb, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %v = llvm.load %p1 : !llvm.ptr -> i64
    %a = arith.cmpi eq, %r, %c1 : i64
    %b = arith.cmpi eq, %n, %c1 : i64
    %c = arith.cmpi eq, %v, %want : i64
    %ab = arith.andi %a, %b : i1
    %ok = arith.andi %ab, %c : i1
    return %ok : i1
  }
  // attr_find callback: counts.
  func.func private @cb_count(%cx: !llvm.ptr, %oid: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %cx : i64, !llvm.ptr
    return %c0 : i64
  }
  // roaring_foreach callback: cx = {count, cap, array}: appends the key.
  func.func private @cb_keep(%cx: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %pc = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %pc : !llvm.ptr -> i64
    %pa = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %a = llvm.load %pa : !llvm.ptr -> !llvm.ptr
    %room = arith.cmpi ult, %n, %cap : i64
    scf.if %room {
      %p = llvm.getelementptr %a[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %key, %p : i64, !llvm.ptr
    }
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %cx : i64, !llvm.ptr
    return %c0 : i64
  }
  // n objects of one byte on shard into out[0, n).  0 | err.
  func.func private @make_objs(%st: !llvm.ptr, %n: i64, %shard: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %x = arith.constant 120 : i8
    llvm.store %x, %b : i8, !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %o = llvm.call @obj_create(%st, %shard, %b, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %o, %p : i64, !llvm.ptr
      %bad = arith.cmpi slt, %o, %c0 : i64
      %e = arith.select %bad, %o, %c0 : i64
      %e2 = arith.minsi %err, %e : i64
      scf.yield %e2 : i64
    }
    return %r : i64
  }
  func.func private @say(%m: !llvm.ptr, %v: i64) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }
  func.func private @nl() {
    %m = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }

  // ---- the dataset of attr_select ----------------------------------------------
  // Attributes of object oid: (a, b, has b, c, d).
  func.func private @vals(%oid: i64) -> (i64, i64, i1, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c50 = arith.constant 50 : i64
    %c1000 = arith.constant 1000 : i64
    %salt = arith.constant 1540483477 : i64
    %s = arith.xori %oid, %salt : i64
    %x = func.call @mix(%s) : (i64) -> i64
    %a = arith.andi %x, %c7 : i64
    %x3 = arith.shrui %x, %c3 : i64
    %b = arith.remui %x3, %c50 : i64
    %x9 = arith.shrui %x, %c9 : i64
    %h = arith.andi %x9, %c3 : i64
    %hasb = arith.cmpi ne, %h, %c0 : i64
    %x11 = arith.shrui %x, %c11 : i64
    %c = arith.andi %x11, %c3 : i64
    %x13 = arith.shrui %x, %c13 : i64
    %d = arith.remui %x13, %c1000 : i64
    return %a, %b, %hasb, %c, %d : i64, i64, i1, i64, i64
  }
  // Sets the dataset attributes of oids[0, n).  The first error | 0.
  func.func private @set_dataset(%st: !llvm.ptr, %oids: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ka = arith.constant 97 : i8
    %kb = arith.constant 98 : i8
    %kc = arith.constant 99 : i8
    %kd = arith.constant 100 : i8
    %k = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %vs = layout.size @attr_val
    %v = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ki = layout.constant @ATTR_INT
    %ks = layout.constant @ATTR_STR
    %kdec = layout.constant @ATTR_DEC
    %pq = llvm.mlir.addressof @s_pqrs : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %op = llvm.getelementptr %oids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %op : !llvm.ptr -> i64
      %f:5 = func.call @vals(%o) : (i64) -> (i64, i64, i1, i64, i64)
      llvm.store %ka, %k : i8, !llvm.ptr
      func.call @vset(%v, %ki, %f#0, %c0, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
      %e1 = llvm.call @attr_set(%st, %o, %k, %c1, %v) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %e2 = scf.if %f#2 -> (i64) {
        llvm.store %kb, %k : i8, !llvm.ptr
        func.call @vset(%v, %ki, %f#1, %c0, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        %x = llvm.call @attr_set(%st, %o, %k, %c1, %v) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      llvm.store %kc, %k : i8, !llvm.ptr
      %sp = llvm.getelementptr %pq[%f#3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @vset(%v, %ks, %c0, %c0, %sp, %c1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
      %e3 = llvm.call @attr_set(%st, %o, %k, %c1, %v) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.store %kd, %k : i8, !llvm.ptr
      func.call @vset(%v, %kdec, %f#4, %c2, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
      %e4 = llvm.call @attr_set(%st, %o, %k, %c1, %v) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %a = arith.minsi %e1, %e2 : i64
      %b = arith.minsi %e3, %e4 : i64
      %ab = arith.minsi %a, %b : i64
      %e = arith.minsi %err, %ab : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // ---- updater tasks ------------------------------------------------------------
  // mode 0: the attr_par workload; 1: existing keys e0..e3 only; 2: as 1
  // plus a new key (n tid r) every 4th round; 3: the attr_select dataset
  // of its objects.
  func.func private @upd_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %ce = arith.constant 101 : i64
    %cs = arith.constant 115 : i64
    %cp = arith.constant 112 : i64
    %cn = arith.constant 110 : i64
    %st = layout.load %cx, @atp_worker::@store : !llvm.ptr -> !llvm.ptr
    %tid = layout.load %cx, @atp_worker::@tid : !llvm.ptr -> i64
    %oids = layout.load %cx, @atp_worker::@oids : !llvm.ptr -> !llvm.ptr
    %nobj = layout.load %cx, @atp_worker::@nobj : !llvm.ptr -> i64
    %rounds = layout.load %cx, @atp_worker::@rounds : !llvm.ptr -> i64
    %mode = layout.load %cx, @atp_worker::@mode : !llvm.ptr -> i64
    %m0 = arith.cmpi eq, %mode, %c0 : i64
    %m2 = arith.cmpi eq, %mode, %c2 : i64
    %m3 = arith.cmpi eq, %mode, %c3 : i64
    %k = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %res = scf.if %m3 -> (i64) {
      %x = func.call @set_dataset(%st, %oids, %nobj) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %t1000 = arith.muli %tid, %c1000 : i64
      %t100 = arith.muli %tid, %c100 : i64
      %e = scf.for %r = %c0 to %rounds step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %r4 = arith.remui %r, %c4 : i64
        %e2 = scf.for %j = %c0 to %nobj step %c1 iter_args(%b = %a) -> (i64) : i64 {
          %op = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.load %op : !llvm.ptr -> i64
          %j10 = arith.muli %j, %c10 : i64
          %v0 = arith.addi %t1000, %j10 : i64
          %v1 = arith.addi %v0, %r : i64
          %ve = arith.select %m0, %v1, %r : i64
          func.call @key3(%k, %ce, %r4, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
          %x1 = func.call @set_int(%st, %o, %k, %c3, %ve) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %x2 = scf.if %m0 -> (i64) {
            %j100 = arith.muli %j, %c100 : i64
            %vs = arith.addi %j100, %tid : i64
            func.call @key3(%k, %cs, %r, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
            %y1 = func.call @set_int(%st, %o, %k, %c3, %vs) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
            %vp = arith.addi %t100, %r : i64
            func.call @key3(%k, %cp, %tid, %r) : (!llvm.ptr, i64, i64, i64) -> ()
            %y2 = func.call @set_int(%st, %o, %k, %c3, %vp) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
            %y = arith.minsi %y1, %y2 : i64
            scf.yield %y : i64
          } else {
            %r3 = arith.cmpi eq, %r4, %c3 : i64
            %first = arith.cmpi eq, %j, %c0 : i64
            %nk0 = arith.andi %m2, %r3 : i1
            %nk = arith.andi %nk0, %first : i1
            %y = scf.if %nk -> (i64) {
              func.call @key3(%k, %cn, %tid, %r) : (!llvm.ptr, i64, i64, i64) -> ()
              %z = func.call @set_int(%st, %o, %k, %c3, %r) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
              scf.yield %z : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %y : i64
          }
          %m = arith.minsi %x1, %x2 : i64
          %b2 = arith.minsi %b, %m : i64
          scf.yield %b2 : i64
        }
        scf.yield %e2 : i64
      }
      scf.yield %e : i64
    }
    layout.store %res, %cx, @atp_worker::@result : i64, !llvm.ptr
    return %res : i64
  }

  // Context w of cxs.
  func.func private @cx_at(%cxs: !llvm.ptr, %w: i64) -> !llvm.ptr {
    %sz = layout.size @atp_worker
    %o = arith.muli %w, %sz : i64
    %p = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @cx_init(%cxs: !llvm.ptr, %w: i64, %st: !llvm.ptr, %oids: !llvm.ptr, %nobj: i64, %rounds: i64, %mode: i64) {
    %c0 = arith.constant 0 : i64
    %cx = func.call @cx_at(%cxs, %w) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %st, %cx, @atp_worker::@store : !llvm.ptr, !llvm.ptr
    layout.store %w, %cx, @atp_worker::@tid : i64, !llvm.ptr
    layout.store %oids, %cx, @atp_worker::@oids : !llvm.ptr, !llvm.ptr
    layout.store %nobj, %cx, @atp_worker::@nobj : i64, !llvm.ptr
    layout.store %rounds, %cx, @atp_worker::@rounds : i64, !llvm.ptr
    layout.store %mode, %cx, @atp_worker::@mode : i64, !llvm.ptr
    layout.store %c0, %cx, @atp_worker::@result : i64, !llvm.ptr
    return
  }
  // Runs n updater tasks over cxs[0, n): (first error | 0, elapsed ns).
  func.func private @run(%cxs: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %tb = arith.muli %n, %c8 : i64
    %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %w = %c0 to %n step %c1 : i64 {
      %cx = func.call @cx_at(%cxs, %w) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = work.spawn @upd_worker(%cx) io
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %e = scf.for %w = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %x = work.join %t
      %e2 = arith.minsi %err, %x : i64
      scf.yield %e2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    return %e, %dt : i64, i64
  }

  // ---- attr_par ---------------------------------------------------------------
  // Keys in the dictionary object: (keys, duplicate pairs) | (err, 0).
  func.func private @dict_keys(%st: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c512 = arith.constant 512 : i64
    %z32 = arith.constant 0 : i32
    %coll = layout.constant @ATTR_COLL
    %doid = llvm.call @coll_get(%st, %c0, %coll, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %sz = llvm.call @obj_size(%st, %doid) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %sz, %c0 : i64
    %r:2 = scf.if %bad -> (i64, i64) {
      scf.yield %sz, %c0 : i64, i64
    } else {
      %buf = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
      %rd = llvm.call @obj_read(%st, %doid, %c0, %buf, %sz) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %pb = arith.muli %c512, %c8 : i64
      %offs = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
      %lens = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
      %up = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      // (position, keys)
      %w:2 = scf.while (%pos = %c0, %n = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %pos, %rd : i64
        %room = arith.cmpi ult, %n, %c512 : i64
        %go = arith.andi %more, %room : i1
        scf.condition(%go) %pos, %n : i64, i64
      } do {
      ^bb0(%p2: i64, %n2: i64):
        %p = llvm.getelementptr %buf[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %rd, %p2 : i64
        %len = llvm.call @vi_decode(%p, %left, %up) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %u = llvm.load %up : !llvm.ptr -> i64
        %ko = arith.addi %p2, %u : i64
        %op = llvm.getelementptr %offs[%n2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ko, %op : i64, !llvm.ptr
        %lp = llvm.getelementptr %lens[%n2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %len, %lp : i64, !llvm.ptr
        %np = arith.addi %ko, %len : i64
        %n3 = arith.addi %n2, %c1 : i64
        scf.yield %np, %n3 : i64, i64
      }
      %dups = scf.for %i = %c0 to %w#1 step %c1 iter_args(%d = %c0) -> (i64) : i64 {
        %i1 = arith.addi %i, %c1 : i64
        %d2 = scf.for %j = %i1 to %w#1 step %c1 iter_args(%dd = %d) -> (i64) : i64 {
          %oi = llvm.getelementptr %offs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %oj = llvm.getelementptr %offs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %li = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %lj = llvm.getelementptr %lens[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %a = llvm.load %oi : !llvm.ptr -> i64
          %b = llvm.load %oj : !llvm.ptr -> i64
          %la = llvm.load %li : !llvm.ptr -> i64
          %lb = llvm.load %lj : !llvm.ptr -> i64
          %same = arith.cmpi eq, %la, %lb : i64
          %eq = scf.if %same -> (i1) {
            %pa = llvm.getelementptr %buf[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %pb2 = llvm.getelementptr %buf[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %c = llvm.call @memcmp(%pa, %pb2, %la) : (!llvm.ptr, !llvm.ptr, i64) -> i32
            %e = arith.cmpi eq, %c, %z32 : i32
            scf.yield %e : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          %inc = arith.extui %eq : i1 to i64
          %d3 = arith.addi %dd, %inc : i64
          scf.yield %d3 : i64
        }
        scf.yield %d2 : i64
      }
      llvm.call @free(%offs) : (!llvm.ptr) -> ()
      llvm.call @free(%lens) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %full = arith.cmpi eq, %rd, %sz : i64
      %eio = arith.constant -5 : i64
      %n = arith.select %full, %w#1, %eio : i64
      scf.yield %n, %dups : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Every value of the attr_par workload, the dictionary and attr_find of
  // a raced key.  0 | the first failed check's code (base + 0..5).
  func.func private @verify_par(%st: !llvm.ptr, %cxs: !llvm.ptr, %nt: i64, %nobj: i64, %rounds: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %ce = arith.constant 101 : i64
    %cs = arith.constant 115 : i64
    %cp = arith.constant 112 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %b1 = arith.addi %base, %c1 : i64
    %b2 = arith.addi %base, %c2 : i64
    %b3 = arith.addi %base, %c3 : i64
    %b4 = arith.addi %base, %c4 : i64
    %b5 = arith.addi %base, %c5 : i64
    %acc = scf.for %t = %c0 to %nt step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %cx = func.call @cx_at(%cxs, %t) : (!llvm.ptr, i64) -> !llvm.ptr
      %oids = layout.load %cx, @atp_worker::@oids : !llvm.ptr -> !llvm.ptr
      %a2 = scf.for %j = %c0 to %nobj step %c1 iter_args(%b = %a) -> (i64) : i64 {
        %op = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o = llvm.load %op : !llvm.ptr -> i64
        // e_k: the last round r < rounds with r mod 4 = k.
        %b3x = scf.for %kk = %c0 to %c4 step %c1 iter_args(%x = %b) -> (i64) : i64 {
          %rm = arith.subi %rounds, %c1 : i64
          %rk = arith.subi %rm, %kk : i64
          %q = arith.divui %rk, %c4 : i64
          %q4 = arith.muli %q, %c4 : i64
          %rl = arith.addi %kk, %q4 : i64
          %t1000 = arith.muli %t, %c1000 : i64
          %j10 = arith.muli %j, %c10 : i64
          %w0 = arith.addi %t1000, %j10 : i64
          %want = arith.addi %w0, %rl : i64
          func.call @key3(%k, %ce, %kk, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
          %ok = func.call @has_int(%st, %o, %k, %c3, %want) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
          %y = llvm.call @t_expect(%x, %ok, %base) : (i64, i1, i64) -> i64
          scf.yield %y : i64
        }
        %b4x = scf.for %r = %c0 to %rounds step %c1 iter_args(%x = %b3x) -> (i64) : i64 {
          %j100 = arith.muli %j, %c100 : i64
          %vs = arith.addi %j100, %t : i64
          func.call @key3(%k, %cs, %r, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
          %ok1 = func.call @has_int(%st, %o, %k, %c3, %vs) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
          %y1 = llvm.call @t_expect(%x, %ok1, %b1) : (i64, i1, i64) -> i64
          %t100 = arith.muli %t, %c100 : i64
          %vp = arith.addi %t100, %r : i64
          func.call @key3(%k, %cp, %t, %r) : (!llvm.ptr, i64, i64, i64) -> ()
          %ok2 = func.call @has_int(%st, %o, %k, %c3, %vp) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
          %y2 = llvm.call @t_expect(%y1, %ok2, %b2) : (i64, i1, i64) -> i64
          scf.yield %y2 : i64
        }
        scf.yield %b4x : i64
      }
      scf.yield %a2 : i64
    }
    // The dictionary: e0..e3, s0.., p t r, each once.
    %dk:2 = func.call @dict_keys(%st) : (!llvm.ptr) -> (i64, i64)
    %ntr = arith.muli %nt, %rounds : i64
    %w0 = arith.addi %c4, %rounds : i64
    %wantk = arith.addi %w0, %ntr : i64
    %okn = arith.cmpi eq, %dk#0, %wantk : i64
    %e3 = llvm.call @t_expect(%acc, %okn, %b3) : (i64, i1, i64) -> i64
    %okd = arith.cmpi eq, %dk#1, %c0 : i64
    %e4 = llvm.call @t_expect(%e3, %okd, %b4) : (i64, i1, i64) -> i64
    // attr_find s0 (any value): every object.
    %fx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %fx : i64, !llvm.ptr
    func.call @key3(%k, %cs, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %cb = work.fn_addr @cb_count
    %f = llvm.call @attr_find(%st, %k, %c3, %z, %z, %cb, %fx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %fn = llvm.load %fx : !llvm.ptr -> i64
    %all = arith.muli %nt, %nobj : i64
    %okf1 = arith.cmpi eq, %f, %all : i64
    %okf2 = arith.cmpi eq, %fn, %all : i64
    %okf = arith.andi %okf1, %okf2 : i1
    %e5 = llvm.call @t_expect(%e4, %okf, %b5) : (i64, i1, i64) -> i64
    return %e5 : i64
  }

  // Formats r0store with 4 shards and runs body kind (0 attr_par, 1
  // attr_select_par, 2 bench) on it; unmounts after.  Skips without the
  // disk.
  func.func private @with_store(%kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c4, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %ki = arith.index_cast %kind : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %v = func.call @par_body(%out) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %v = func.call @select_body(%out) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        default {
          %v = func.call @bench_body(%out) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        %stf = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %live = llvm.icmp "ne" %stf, %z : !llvm.ptr
        scf.if %live {
          %t = arith.constant true
          %u = llvm.call @store_unmount(%stf, %t) : (!llvm.ptr, i1) -> i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Sets e0..e3 on a fresh object of shard 0.  0 | err.
  func.func private @seed_keys(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %ce = arith.constant 101 : i64
    %k = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %m = func.call @make_objs(%st, %c1, %c0, %op) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %o = llvm.load %op : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%err = %m) -> (i64) : i64 {
      func.call @key3(%k, %ce, %i, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %x = func.call @set_int(%st, %o, %k, %c3, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %e = arith.minsi %err, %x : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // nt tasks of nobj objects each (task t on shard t mod 4), contexts in a
  // fresh array (*cxsout) with ids in a fresh array (*idsout).  0 | err.
  func.func private @setup(%st: !llvm.ptr, %nt: i64, %nobj: i64, %rounds: i64, %mode: i64, %cxsout: !llvm.ptr, %idsout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %csz = layout.size @atp_worker
    %cb = arith.muli %nt, %csz : i64
    %cxs = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
    %n = arith.muli %nt, %nobj : i64
    %ib = arith.muli %n, %c8 : i64
    %ids = llvm.call @alloc_zeroed(%ib) : (i64) -> !llvm.ptr
    llvm.store %cxs, %cxsout : !llvm.ptr, !llvm.ptr
    llvm.store %ids, %idsout : !llvm.ptr, !llvm.ptr
    %r = scf.for %t = %c0 to %nt step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %o = arith.muli %t, %nobj : i64
      %mine = llvm.getelementptr %ids[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %sh = arith.andi %t, %c3 : i64
      %m = func.call @make_objs(%st, %nobj, %sh, %mine) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      func.call @cx_init(%cxs, %t, %st, %mine, %nobj, %rounds, %mode) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      %e = arith.minsi %err, %m : i64
      scf.yield %e : i64
    }
    %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %e = arith.minsi %r, %sy : i64
    return %e : i64
  }

  func.func private @par_body(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %sk = func.call @seed_keys(%st) : (!llvm.ptr) -> i64
    %pp = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %pi = llvm.getelementptr %pp[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %su = func.call @setup(%st, %c8, %c4, %c6, %c0, %pp, %pi) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %cxs = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ids = llvm.load %pi : !llvm.ptr -> !llvm.ptr
    %okp = arith.cmpi eq, %su, %c0 : i64
    %ok0 = arith.cmpi eq, %sk, %c0 : i64
    %ok1 = arith.andi %ok0, %okp : i1
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %rn:2 = func.call @run(%cxs, %c8) : (!llvm.ptr, i64) -> (i64, i64)
    %okr = arith.cmpi eq, %rn#0, %c0 : i64
    %e2 = llvm.call @t_expect(%e1, %okr, %c2) : (i64, i1, i64) -> i64
    %v1 = func.call @verify_par(%st, %cxs, %c8, %c4, %c6, %c10) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e3 = arith.select %okr, %v1, %c0 : i64
    %f = arith.constant false
    %rm = llvm.call @stt_remount(%st, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %okm = arith.cmpi eq, %rm, %c0 : i64
    %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    scf.if %okm {
    } else {
      llvm.store %z, %out : !llvm.ptr, !llvm.ptr
    }
    %e5 = llvm.call @t_expect(%e2, %okm, %c4) : (i64, i1, i64) -> i64
    %v2 = scf.if %okm -> (i64) {
      // The worker contexts still name the objects; the store changed.
      %y = func.call @verify_par(%st2, %cxs, %c8, %c4, %c6, %c20) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %y : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    %ne3 = arith.cmpi ne, %e3, %c0 : i64
    %a = arith.select %ne3, %e3, %v2 : i64
    %ne5 = arith.cmpi ne, %e5, %c0 : i64
    %r = arith.select %ne5, %e5, %a : i64
    return %r : i64
  }

  func.func @test_store_attr_par() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %r = func.call @with_store(%c0) : (i64) -> i64
    return %r : i64
  }

  // ---- attr_select_par ----------------------------------------------------------
  func.func private @q_at(%qs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @atp_q
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %qs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @bq(%qs: !llvm.ptr, %i: i64, %kind: i64, %p1: i64, %p2: i64, %alt: i64) {
    %q = func.call @q_at(%qs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %kind, %q, @atp_q::@kind : i64, !llvm.ptr
    layout.store %p1, %q, @atp_q::@p1 : i64, !llvm.ptr
    layout.store %p2, %q, @atp_q::@p2 : i64, !llvm.ptr
    layout.store %alt, %q, @atp_q::@alt : i64, !llvm.ptr
    return
  }
  // Random query number seed into qs: kinds 0 a = p1, 1 b in [p1, p1 +
  // p2], 2 c = "pqrs"[p1], 3 d in [p1, p1 + p2] / 100, 4 b present.  The
  // number of predicates.
  func.func private @gen_query(%seed: i64, %qs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c300 = arith.constant 300 : i64
    %c1000 = arith.constant 1000 : i64
    %c7919 = arith.constant 7919 : i64
    %c12345 = arith.constant 12345 : i64
    %s0 = arith.muli %seed, %c7919 : i64
    %s1 = arith.addi %s0, %c1 : i64
    %y0 = func.call @mix(%s1) : (i64) -> i64
    // 1..12 predicates: from @ATTR_SELECT_PAR (9) the parallel path.
    %c12 = arith.constant 12 : i64
    %m = arith.remui %y0, %c12 : i64
    %n = arith.addi %m, %c1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t0 = arith.muli %seed, %c1000 : i64
      %t1 = arith.addi %t0, %i : i64
      %t2 = arith.addi %t1, %c12345 : i64
      %y = func.call @mix(%t2) : (i64) -> i64
      %kind = arith.remui %y, %c5 : i64
      %y8 = arith.shrui %y, %c8 : i64
      %y16 = arith.shrui %y, %c16 : i64
      %y20 = arith.shrui %y, %c20 : i64
      %pa = arith.andi %y8, %c7 : i64
      %pb = arith.remui %y8, %c50 : i64
      %wb = arith.remui %y16, %c20 : i64
      %pc = arith.andi %y8, %c3 : i64
      %pd = arith.remui %y8, %c1000 : i64
      %wd = arith.remui %y20, %c300 : i64
      %ki = arith.index_cast %kind : i64 to index
      %pp:2 = scf.index_switch %ki -> i64, i64
      case 0 {
        scf.yield %pa, %c0 : i64, i64
      }
      case 1 {
        scf.yield %pb, %wb : i64, i64
      }
      case 2 {
        scf.yield %pc, %c0 : i64, i64
      }
      case 3 {
        scf.yield %pd, %wd : i64, i64
      }
      default {
        scf.yield %c0, %c0 : i64, i64
      }
      %y40 = arith.shrui %y, %c40 : i64
      %a3 = arith.andi %y40, %c3 : i64
      %a0 = arith.cmpi eq, %a3, %c0 : i64
      %later = arith.cmpi ugt, %i, %c0 : i64
      %alt = arith.andi %a0, %later : i1
      %alti = arith.extui %alt : i1 to i64
      func.call @bq(%qs, %i, %kind, %pp#0, %pp#1, %alti) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    return %n : i64
  }
  // The @attr_pred records of qs[0, n) into preds, their values into vals
  // (two @attr_val per predicate).
  func.func private @build_preds(%qs: !llvm.ptr, %n: i64, %preds: !llvm.ptr, %vals: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ki = layout.constant @ATTR_INT
    %ks = layout.constant @ATTR_STR
    %kd = layout.constant @ATTR_DEC
    %psz = layout.size @attr_pred
    %vsz = layout.size @attr_val
    %abcd = llvm.mlir.addressof @s_abcd : !llvm.ptr
    %pq = llvm.mlir.addressof @s_pqrs : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = func.call @q_at(%qs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %q, @atp_q::@kind : !llvm.ptr -> i64
      %p1 = layout.load %q, @atp_q::@p1 : !llvm.ptr -> i64
      %p2 = layout.load %q, @atp_q::@p2 : !llvm.ptr -> i64
      %alt = layout.load %q, @atp_q::@alt : !llvm.ptr -> i64
      %po = arith.muli %i, %psz : i64
      %p = llvm.getelementptr %preds[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %i2 = arith.muli %i, %c2 : i64
      %lo_o = arith.muli %i2, %vsz : i64
      %lo = llvm.getelementptr %vals[%lo_o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hi = llvm.getelementptr %lo[%vsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      // Key: a b c d b by kind.
      %k4 = arith.constant 4 : i64
      %isb = arith.cmpi eq, %kind, %k4 : i64
      %kidx = arith.select %isb, %c1, %kind : i64
      %kp = llvm.getelementptr %abcd[%kidx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %kp, %p, @attr_pred::@key : !llvm.ptr, !llvm.ptr
      layout.store %c1, %p, @attr_pred::@klen : i64, !llvm.ptr
      layout.store %alt, %p, @attr_pred::@alt : i64, !llvm.ptr
      %top = arith.addi %p1, %p2 : i64
      %kx = arith.index_cast %kind : i64 to index
      %lh:2 = scf.index_switch %kx -> !llvm.ptr, !llvm.ptr
      case 0 {
        func.call @vset(%lo, %ki, %p1, %c0, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        scf.yield %lo, %z : !llvm.ptr, !llvm.ptr
      }
      case 1 {
        func.call @vset(%lo, %ki, %p1, %c0, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @vset(%hi, %ki, %top, %c0, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        scf.yield %lo, %hi : !llvm.ptr, !llvm.ptr
      }
      case 2 {
        %sp = llvm.getelementptr %pq[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @vset(%lo, %ks, %c0, %c0, %sp, %c1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        scf.yield %lo, %z : !llvm.ptr, !llvm.ptr
      }
      case 3 {
        func.call @vset(%lo, %kd, %p1, %c2, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @vset(%hi, %kd, %top, %c2, %z, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        scf.yield %lo, %hi : !llvm.ptr, !llvm.ptr
      }
      default {
        scf.yield %z, %z : !llvm.ptr, !llvm.ptr
      }
      layout.store %lh#0, %p, @attr_pred::@lo : !llvm.ptr, !llvm.ptr
      layout.store %lh#1, %p, @attr_pred::@hi : !llvm.ptr, !llvm.ptr
    }
    return
  }
  // Predicate q holds for object oid (the dataset's values).
  func.func private @pred_ref(%oid: i64, %q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %kind = layout.load %q, @atp_q::@kind : !llvm.ptr -> i64
    %p1 = layout.load %q, @atp_q::@p1 : !llvm.ptr -> i64
    %p2 = layout.load %q, @atp_q::@p2 : !llvm.ptr -> i64
    %top = arith.addi %p1, %p2 : i64
    %v:5 = func.call @vals(%oid) : (i64) -> (i64, i64, i1, i64, i64)
    %kx = arith.index_cast %kind : i64 to index
    %r = scf.index_switch %kx -> i1
    case 0 {
      %e = arith.cmpi eq, %v#0, %p1 : i64
      scf.yield %e : i1
    }
    case 1 {
      %a = arith.cmpi sge, %v#1, %p1 : i64
      %b = arith.cmpi sle, %v#1, %top : i64
      %ab = arith.andi %a, %b : i1
      %x = arith.andi %ab, %v#2 : i1
      scf.yield %x : i1
    }
    case 2 {
      %e = arith.cmpi eq, %v#3, %p1 : i64
      scf.yield %e : i1
    }
    case 3 {
      %a = arith.cmpi sge, %v#4, %p1 : i64
      %b = arith.cmpi sle, %v#4, %top : i64
      %ab = arith.andi %a, %b : i1
      scf.yield %ab : i1
    }
    default {
      scf.yield %v#2 : i1
    }
    return %r : i1
  }
  // The query qs[0, n) (disjunctive normal form) holds for oid.
  func.func private @ref_match(%oid: i64, %qs: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%any = %f, %cur = %t) -> (i1, i1) : i64 {
      %q = func.call @q_at(%qs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %alt = layout.load %q, @atp_q::@alt : !llvm.ptr -> i64
      %starts = arith.cmpi ne, %alt, %c0 : i64
      %closed = arith.ori %any, %cur : i1
      %any2 = arith.select %starts, %closed, %any : i1
      %cur0 = arith.select %starts, %t, %cur : i1
      %m = func.call @pred_ref(%oid, %q) : (i64, !llvm.ptr) -> i1
      %cur2 = arith.andi %cur0, %m : i1
      scf.yield %any2, %cur2 : i1, i1
    }
    %x = arith.ori %r#0, %r#1 : i1
    return %x : i1
  }
  // Runs query qs[0, n) through attr_select and the reference over the
  // sorted ids soids[0, nobj); exp and got have room for nobj.
  // (results equal, objects, attr_select ns).
  func.func private @check_query(%st: !llvm.ptr, %qs: !llvm.ptr, %n: i64, %soids: !llvm.ptr, %nobj: i64, %exp: !llvm.ptr, %got: !llvm.ptr) -> (i1, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %f = arith.constant false
    %psz = layout.size @attr_pred
    %vsz = layout.size @attr_val
    %pb = arith.muli %psz, %c16 : i64
    %vb = arith.muli %vsz, %c32 : i64
    %preds = llvm.alloca %pb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vals = llvm.alloca %vb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @build_preds(%qs, %n, %preds, %vals) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @attr_select(%st, %preds, %n, %slot) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    %res:2 = scf.if %bad -> (i1, i64) {
      scf.yield %f, %r : i1, i64
    } else {
      %bm = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %cx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %cx : i64, !llvm.ptr
      %pc = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %nobj, %pc : i64, !llvm.ptr
      %pa = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %got, %pa : !llvm.ptr, !llvm.ptr
      %cb = work.fn_addr @cb_keep
      %fe = llvm.call @roaring_foreach(%bm, %cb, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @roaring_free(%bm) : (!llvm.ptr) -> ()
      %gn = llvm.load %cx : !llvm.ptr -> i64
      %en = scf.for %i = %c0 to %nobj step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %op = llvm.getelementptr %soids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o = llvm.load %op : !llvm.ptr -> i64
        %m = func.call @ref_match(%o, %qs, %n) : (i64, !llvm.ptr, i64) -> i1
        %k2 = scf.if %m -> (i64) {
          %ep = llvm.getelementptr %exp[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %o, %ep : i64, !llvm.ptr
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %k1 : i64
        } else {
          scf.yield %k : i64
        }
        scf.yield %k2 : i64
      }
      %same = scf.for %i = %c0 to %en step %c1 iter_args(%ok = %f) -> (i1) : i64 {
        %first = arith.cmpi eq, %i, %c0 : i64
        %ok0 = arith.ori %ok, %first : i1
        %ep = llvm.getelementptr %exp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %gp = llvm.getelementptr %got[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %ep : !llvm.ptr -> i64
        %g = llvm.load %gp : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %e, %g : i64
        %ok2 = arith.andi %ok0, %eq : i1
        scf.yield %ok2 : i1
      }
      %none = arith.cmpi eq, %en, %c0 : i64
      %same2 = arith.ori %same, %none : i1
      %c_r = arith.cmpi eq, %r, %en : i64
      %c_g = arith.cmpi eq, %gn, %en : i64
      %c_f = arith.cmpi eq, %fe, %c0 : i64
      %a = arith.andi %c_r, %c_g : i1
      %b = arith.andi %a, %c_f : i1
      %ok = arith.andi %b, %same2 : i1
      scf.yield %ok, %en : i1, i64
    }
    return %res#0, %res#1, %dt : i1, i64, i64
  }
  // nobj objects per shard (4 setter tasks) with the dataset; the sorted
  // ids into *soidsout (fresh).  0 | err.
  func.func private @load_dataset(%st: !llvm.ptr, %per: i64, %soidsout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %pp = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %pi = llvm.getelementptr %pp[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %su = func.call @setup(%st, %c4, %per, %c1, %c3, %pp, %pi) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %cxs = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ids = llvm.load %pi : !llvm.ptr -> !llvm.ptr
    %ok = arith.cmpi eq, %su, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %rn:2 = func.call @run(%cxs, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      %n = arith.muli %per, %c4 : i64
      %m = llvm.mlir.addressof @m_load : !llvm.ptr
      func.call @say(%m, %n) : (!llvm.ptr, i64) -> ()
      %mu = llvm.mlir.addressof @m_us : !llvm.ptr
      %c1000 = arith.constant 1000 : i64
      %us = arith.divui %rn#1, %c1000 : i64
      func.call @say(%mu, %us) : (!llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      scf.yield %rn#0 : i64
    } else {
      scf.yield %su : i64
    }
    %n = arith.muli %per, %c4 : i64
    algo.sort %ids, %n
    llvm.store %ids, %soidsout : !llvm.ptr, !llvm.ptr
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @select_body(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c60 = arith.constant 60 : i64
    %c80 = arith.constant 80 : i64
    %c100 = arith.constant 100 : i64
    %c320 = arith.constant 320 : i64
    %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %sp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ld = func.call @load_dataset(%st, %c80, %sp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %soids = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %okl = arith.cmpi eq, %ld, %c0 : i64
    %e1 = llvm.call @t_expect(%c0, %okl, %c1) : (i64, i1, i64) -> i64
    %qsz = layout.size @atp_q
    %qb = arith.muli %qsz, %c16 : i64
    %qs = llvm.alloca %qb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ab = arith.muli %c320, %c8 : i64
    %exp = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %got = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %r = scf.for %q = %c0 to %c60 step %c1 iter_args(%acc = %e1) -> (i64) : i64 {
      %n = func.call @gen_query(%q, %qs) : (i64, !llvm.ptr) -> i64
      %cq:3 = func.call @check_query(%st, %qs, %n, %soids, %c320, %exp, %got) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i1, i64, i64)
      %code = arith.addi %c100, %q : i64
      %x = llvm.call @t_expect(%acc, %cq#0, %code) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    llvm.call @free(%exp) : (!llvm.ptr) -> ()
    llvm.call @free(%got) : (!llvm.ptr) -> ()
    llvm.call @free(%soids) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_store_attr_select_par() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 300000 : i64} {
    %c1 = arith.constant 1 : i64
    %r = func.call @with_store(%c1) : (i64) -> i64
    return %r : i64
  }

  // ---- attr_par_bench ---------------------------------------------------------------
  // ---- serial reference of attr_select (the evaluation before S15) --------------
  // attr_find callback: appends oid (cx as for cb_keep).
  func.func private @cb_id(%cx: !llvm.ptr, %oid: i64, %v: !llvm.ptr) -> i64 {
    %r = func.call @cb_keep(%cx, %oid) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Bitmap of predicate p: attr_find into buf (room cap), sorted, bulk-
  // built and run-optimized.
  func.func private @ser_pred(%st: !llvm.ptr, %p: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %cx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cx : i64, !llvm.ptr
    %pc = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cap, %pc : i64, !llvm.ptr
    %pa = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %buf, %pa : !llvm.ptr, !llvm.ptr
    %key = layout.load %p, @attr_pred::@key : !llvm.ptr -> !llvm.ptr
    %kl = layout.load %p, @attr_pred::@klen : !llvm.ptr -> i64
    %lo = layout.load %p, @attr_pred::@lo : !llvm.ptr -> !llvm.ptr
    %hi = layout.load %p, @attr_pred::@hi : !llvm.ptr -> !llvm.ptr
    %cb = work.fn_addr @cb_id
    %f = llvm.call @attr_find(%st, %key, %kl, %lo, %hi, %cb, %cx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %n0 = llvm.load %cx : !llvm.ptr -> i64
    %n = arith.minui %n0, %cap : i64
    algo.sort %buf, %n
    %bm = llvm.call @roaring_from_sorted(%buf, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = llvm.call @roaring_optimize(%bm) : (!llvm.ptr) -> i64
    return %bm : !llvm.ptr
  }
  // attr_select of preds[0, n) evaluated serially: every predicate's
  // bitmap in turn, each alternative ANDed smallest first, the
  // alternatives ORed in order.  The bitmap.
  func.func private @serial_select(%st: !llvm.ptr, %preds: !llvm.ptr, %n: i64, %buf: !llvm.ptr, %cap: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %psz = layout.size @attr_pred
    %bms = llvm.alloca %c16 x !llvm.ptr : (i64) -> !llvm.ptr
    %ord = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %off = arith.muli %i, %psz : i64
      %p = llvm.getelementptr %preds[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bm = func.call @ser_pred(%st, %p, %buf, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %bp = llvm.getelementptr %bms[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %bm, %bp : !llvm.ptr, !llvm.ptr
    }
    // (start of the current alternative, union so far); one more step
    // at i = n closes the last alternative.
    %n1 = arith.addi %n, %c1 : i64
    %res:2 = scf.for %i = %c1 to %n1 step %c1 iter_args(%b = %c0, %acc = %null) -> (i64, !llvm.ptr) : i64 {
      %last = arith.cmpi eq, %i, %n : i64
      %starts = scf.if %last -> (i1) {
        %t = arith.constant true
        scf.yield %t : i1
      } else {
        %off = arith.muli %i, %psz : i64
        %p = llvm.getelementptr %preds[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %alt = layout.load %p, @attr_pred::@alt : !llvm.ptr -> i64
        %x = arith.cmpi ne, %alt, %c0 : i64
        scf.yield %x : i1
      }
      %nx:2 = scf.if %starts -> (i64, !llvm.ptr) {
        %m = arith.subi %i, %b : i64
        scf.for %j = %c0 to %m step %c1 : i64 {
          %bj = arith.addi %b, %j : i64
          %bp = llvm.getelementptr %bms[%bj] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %bm = llvm.load %bp : !llvm.ptr -> !llvm.ptr
          %card = llvm.call @roaring_cardinality(%bm) : (!llvm.ptr) -> i64
          %ck = arith.shli %card, %c8 : i64
          %k = arith.ori %ck, %bj : i64
          %op = llvm.getelementptr %ord[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %k, %op : i64, !llvm.ptr
        }
        algo.sort %ord, %m
        %k0 = llvm.load %ord : !llvm.ptr -> i64
        %i0 = arith.andi %k0, %c255 : i64
        %p0 = llvm.getelementptr %bms[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %a0 = llvm.load %p0 : !llvm.ptr -> !llvm.ptr
        %and = scf.for %j = %c1 to %m step %c1 iter_args(%a = %a0) -> (!llvm.ptr) : i64 {
          %op = llvm.getelementptr %ord[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %k = llvm.load %op : !llvm.ptr -> i64
          %ki = arith.andi %k, %c255 : i64
          %bp = llvm.getelementptr %bms[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %bm = llvm.load %bp : !llvm.ptr -> !llvm.ptr
          %ca = llvm.call @roaring_cardinality(%a) : (!llvm.ptr) -> i64
          %live = arith.cmpi ne, %ca, %c0 : i64
          %y = scf.if %live -> (!llvm.ptr) {
            %x = llvm.call @roaring_and(%a, %bm) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
            llvm.call @roaring_free(%a) : (!llvm.ptr) -> ()
            scf.yield %x : !llvm.ptr
          } else {
            scf.yield %a : !llvm.ptr
          }
          llvm.call @roaring_free(%bm) : (!llvm.ptr) -> ()
          scf.yield %y : !llvm.ptr
        }
        %first = llvm.icmp "eq" %acc, %null : !llvm.ptr
        %u = scf.if %first -> (!llvm.ptr) {
          scf.yield %and : !llvm.ptr
        } else {
          %o = llvm.call @roaring_or(%acc, %and) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
          llvm.call @roaring_free(%acc) : (!llvm.ptr) -> ()
          llvm.call @roaring_free(%and) : (!llvm.ptr) -> ()
          scf.yield %o : !llvm.ptr
        }
        scf.yield %i, %u : i64, !llvm.ptr
      } else {
        scf.yield %b, %acc : i64, !llvm.ptr
      }
      scf.yield %nx#0, %nx#1 : i64, !llvm.ptr
    }
    return %res#1 : !llvm.ptr
  }

  // 9 rounds of attr_select of qs[0, n) alternating with the serial
  // reference (same load on the host for both): (median us of
  // attr_select, of the reference, objects, attr_select equal to the
  // query's reference evaluation and the serial result's size in every
  // round).
  func.func private @time_query(%st: !llvm.ptr, %qs: !llvm.ptr, %n: i64, %soids: !llvm.ptr, %nobj: i64, %exp: !llvm.ptr, %got: !llvm.ptr) -> (i64, i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c1000 = arith.constant 1000 : i64
    %t = arith.constant true
    %ts = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %ss = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %psz = layout.size @attr_pred
    %vsz = layout.size @attr_val
    %pb = arith.muli %psz, %c16 : i64
    %vb = arith.muli %vsz, %c32 : i64
    %preds = llvm.alloca %pb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vals = llvm.alloca %vb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @build_preds(%qs, %n, %preds, %vals) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %r:2 = scf.for %i = %c0 to %c9 step %c1 iter_args(%ok = %t, %cnt = %c0) -> (i1, i64) : i64 {
      %cq:3 = func.call @check_query(%st, %qs, %n, %soids, %nobj, %exp, %got) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i1, i64, i64)
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cq#2, %tp : i64, !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %bm = func.call @serial_select(%st, %preds, %n, %got, %nobj) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %sc = llvm.call @roaring_cardinality(%bm) : (!llvm.ptr) -> i64
      llvm.call @roaring_free(%bm) : (!llvm.ptr) -> ()
      %dt = arith.subi %t1, %t0 : i64
      %sp = llvm.getelementptr %ss[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %dt, %sp : i64, !llvm.ptr
      %same = arith.cmpi eq, %sc, %cq#1 : i64
      %ok1 = arith.andi %ok, %cq#0 : i1
      %ok2 = arith.andi %ok1, %same : i1
      scf.yield %ok2, %cq#1 : i1, i64
    }
    algo.sort %ts, %c9
    algo.sort %ss, %c9
    %mp = llvm.getelementptr %ts[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %med = llvm.load %mp : !llvm.ptr -> i64
    %us = arith.divui %med, %c1000 : i64
    %mq = llvm.getelementptr %ss[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %meds = llvm.load %mq : !llvm.ptr -> i64
    %uss = arith.divui %meds, %c1000 : i64
    return %us, %uss, %r#1, %r#0 : i64, i64, i64, i1
  }
  // Bench query number k (see the header) into qs; its predicates.
  func.func private @bench_query(%k: i64, %qs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c35 = arith.constant 35 : i64
    %c30 = arith.constant 30 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c500 = arith.constant 500 : i64
    %c749 = arith.constant 749 : i64
    %c799 = arith.constant 799 : i64
    %c899 = arith.constant 899 : i64
    %c999 = arith.constant 999 : i64
    // Broad predicates (b present, d <= 7.49, b in [5, 40], d >= 1.00)
    // for queries 0..3 (1, 2, 4, 8 predicates; 8: two alternatives of 4,
    // the second d in [2.00, 9.99], b in [0, 30], b present, d <= 9.99);
    // selective (a = 3 and c = "q", then b in [10, 20], d <= 5.00) for
    // 4..5 (2, 4 predicates).
    func.call @bq(%qs, %c0, %c4, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @bq(%qs, %c1, %c3, %c0, %c749, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @bq(%qs, %c2, %c1, %c5, %c35, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @bq(%qs, %c3, %c3, %c100, %c899, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    func.call @bq(%qs, %c4, %c3, %c200, %c799, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @bq(%qs, %c5, %c1, %c0, %c30, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @bq(%qs, %c6, %c4, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @bq(%qs, %c7, %c3, %c0, %c999, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %sel = arith.cmpi uge, %k, %c4 : i64
    scf.if %sel {
      func.call @bq(%qs, %c0, %c0, %c3, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      func.call @bq(%qs, %c1, %c2, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      func.call @bq(%qs, %c2, %c1, %c10, %c10, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      func.call @bq(%qs, %c3, %c3, %c0, %c500, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    %ki = arith.index_cast %k : i64 to index
    %n = scf.index_switch %ki -> i64
    case 0 {
      scf.yield %c1 : i64
    }
    case 1 {
      scf.yield %c2 : i64
    }
    case 2 {
      scf.yield %c4 : i64
    }
    case 3 {
      scf.yield %c8 : i64
    }
    case 4 {
      scf.yield %c2 : i64
    }
    default {
      scf.yield %c4 : i64
    }
    return %n : i64
  }

  func.func private @bench_body(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %rounds = arith.constant 8 : i64
    %per = arith.constant 128 : i64
    %c1000 = arith.constant 1000 : i64
    %nds = arith.constant 512 : i64
    %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %sk = func.call @seed_keys(%st) : (!llvm.ptr) -> i64
    %pp = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %pi = llvm.getelementptr %pp[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %su = func.call @setup(%st, %c8, %c1, %rounds, %c1, %pp, %pi) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %cxs = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ids = llvm.load %pi : !llvm.ptr -> !llvm.ptr
    // One task over all 8 objects.
    %csz = layout.size @atp_worker
    %one = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    func.call @cx_init(%one, %c0, %st, %ids, %c8, %rounds, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %ops = arith.muli %c8, %rounds : i64
    %c4 = arith.constant 4 : i64
    %nk = arith.divui %rounds, %c4 : i64
    %nkt = arith.muli %nk, %c8 : i64
    %mixops = arith.addi %ops, %nkt : i64
    %e0 = arith.minsi %sk, %su : i64
    %errs = scf.for %run = %c0 to %c3 step %c1 iter_args(%err = %e0) -> (i64) : i64 {
      %a:2 = func.call @run(%one, %c1) : (!llvm.ptr, i64) -> (i64, i64)
      scf.for %t = %c0 to %c8 step %c1 : i64 {
        %cx = func.call @cx_at(%cxs, %t) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %c1, %cx, @atp_worker::@mode : i64, !llvm.ptr
        layout.store %t, %cx, @atp_worker::@tid : i64, !llvm.ptr
      }
      %b:2 = func.call @run(%cxs, %c8) : (!llvm.ptr, i64) -> (i64, i64)
      scf.for %t = %c0 to %c8 step %c1 : i64 {
        %cx = func.call @cx_at(%cxs, %t) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %c2, %cx, @atp_worker::@mode : i64, !llvm.ptr
        %r8 = arith.muli %run, %c8 : i64
        %tid = arith.addi %t, %r8 : i64
        layout.store %tid, %cx, @atp_worker::@tid : i64, !llvm.ptr
      }
      %m:2 = func.call @run(%cxs, %c8) : (!llvm.ptr, i64) -> (i64, i64)
      %ua = arith.divui %a#1, %ops : i64
      %ub = arith.divui %b#1, %ops : i64
      %um = arith.divui %m#1, %mixops : i64
      %ua2 = arith.divui %ua, %c1000 : i64
      %ub2 = arith.divui %ub, %c1000 : i64
      %um2 = arith.divui %um, %c1000 : i64
      %m1 = llvm.mlir.addressof @m_set1 : !llvm.ptr
      %mn = llvm.mlir.addressof @m_setn : !llvm.ptr
      %mm = llvm.mlir.addressof @m_setm : !llvm.ptr
      func.call @say(%m1, %ua2) : (!llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      func.call @say(%mn, %ub2) : (!llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      func.call @say(%mm, %um2) : (!llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      %x0 = arith.minsi %a#0, %b#0 : i64
      %x1 = arith.minsi %x0, %m#0 : i64
      %x2 = arith.minsi %err, %x1 : i64
      scf.yield %x2 : i64
    }
    llvm.call @free(%one) : (!llvm.ptr) -> ()
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    %oku = arith.cmpi eq, %errs, %c0 : i64
    %e1 = llvm.call @t_expect(%c0, %oku, %c1) : (i64, i1, i64) -> i64
    // attr_select over 512 objects.
    %sp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ld = func.call @load_dataset(%st, %per, %sp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %soids = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %okl = arith.cmpi eq, %ld, %c0 : i64
    scf.if %okl {
    } else {
      // The load's first error, negated.
      %ml = llvm.mlir.addressof @m_lerr : !llvm.ptr
      %nld = arith.subi %c0, %ld : i64
      func.call @say(%ml, %nld) : (!llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
    }
    %e2 = llvm.call @t_expect(%e1, %okl, %c2) : (i64, i1, i64) -> i64
    %qsz = layout.size @atp_q
    %qb = arith.muli %qsz, %c16 : i64
    %qs = llvm.alloca %qb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ab = arith.muli %nds, %c8 : i64
    %exp = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %got = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %r = scf.for %k = %c0 to %c6 step %c1 iter_args(%acc = %e2) -> (i64) : i64 {
      %n = func.call @bench_query(%k, %qs) : (i64, !llvm.ptr) -> i64
      %tq:4 = func.call @time_query(%st, %qs, %n, %soids, %nds, %exp, %got) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i1)
      %m = llvm.mlir.addressof @m_sel : !llvm.ptr
      func.call @say(%m, %k) : (!llvm.ptr, i64) -> ()
      %mu = llvm.mlir.addressof @m_us : !llvm.ptr
      func.call @say(%mu, %tq#0) : (!llvm.ptr, i64) -> ()
      %ms = llvm.mlir.addressof @m_ser : !llvm.ptr
      func.call @say(%ms, %tq#1) : (!llvm.ptr, i64) -> ()
      %mc = llvm.mlir.addressof @m_cnt : !llvm.ptr
      func.call @say(%mc, %tq#2) : (!llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      %c10 = arith.constant 10 : i64
      %code = arith.addi %c10, %k : i64
      %x = llvm.call @t_expect(%acc, %tq#3, %code) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    llvm.call @free(%exp) : (!llvm.ptr) -> ()
    llvm.call @free(%got) : (!llvm.ptr) -> ()
    llvm.call @free(%soids) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_store_attr_par_bench() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 1200000 : i64} {
    %c2 = arith.constant 2 : i64
    %r = func.call @with_store(%c2) : (i64) -> i64
    return %r : i64
  }
}
