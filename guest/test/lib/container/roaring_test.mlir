// Roaring bitmap tests (lib/container/roaring.mlir) against a reference
// bitset.  Keys come from a 2^21-element universe mapped to 64-bit keys
// (index i -> (i >> 20) << 56 | (i & (2^20 - 1)), like object ids of
// shards 0 and 1), 32 containers.  Sets:
//   0 random, density 1/32     (arrays of ~2048)
//   1 random, density 1/2      (bitmaps)
//   2 clusters: [4096 k, 4096 k + 1365) for k % 3 == 0, and every 7th
//     index elsewhere          (runs after roaring_optimize)
//   3 container 0: 4096 values (the largest array), container 1: 4097
//     (the smallest bitmap), container 2: 4095, then density 1/16
//   4 [0, 8192), 5 [4096, 12288): bitmaps whose AND is exactly 4096
//     values (bitmap AND bitmap -> array)
//   6 even, 7 odd indexes below 6000: arrays of 3000 whose OR (6000)
//     becomes a bitmap
//   8 every 2048th index (32 per container): AND with set 3's arrays of
//     4096 and 4095 gallops (64 times smaller)
// Every bitmap is compared with its reference by roaring_foreach (keys
// strictly ascending, each in the reference, as many as the reference)
// and roaring_cardinality, before and after roaring_optimize; AND and OR
// of pairs of sets are compared with the reference AND / OR.  Codes:
// 1 build failed, 2 foreach mismatch, 3 count mismatch, 4 cardinality
// mismatch, 5 optimize failed, 6 AND/OR failed; + 10 * set (+ 100 * the
// second set for pairs, + 1000 for OR, + 2000 after optimize).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @roaring_from_sorted(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @roaring_and(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_or(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_optimize(!llvm.ptr) -> i64
  llvm.func @roaring_cardinality(!llvm.ptr) -> i64
  llvm.func @roaring_foreach(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @roaring_free(!llvm.ptr)

  func.func private @universe() -> i64 {
    %u = arith.constant 2097152 : i64
    return %u : i64
  }
  func.func private @key_of(%i: i64) -> i64 {
    %c20 = arith.constant 20 : i64
    %c56 = arith.constant 56 : i64
    %m = arith.constant 1048575 : i64
    %h = arith.shrui %i, %c20 : i64
    %hs = arith.shli %h, %c56 : i64
    %l = arith.andi %i, %m : i64
    %k = arith.ori %hs, %l : i64
    return %k : i64
  }
  // Index of key, or -1 when the key is outside the mapped universe.
  func.func private @index_of(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %c56 = arith.constant 56 : i64
    %cm1 = arith.constant -1 : i64
    %m = arith.constant 1048575 : i64
    %mid = arith.constant 72057594036879360 : i64
    %h = arith.shrui %k, %c56 : i64
    %l = arith.andi %k, %m : i64
    %midb = arith.andi %k, %mid : i64
    %ok1 = arith.cmpi eq, %midb, %c0 : i64
    %ok2 = arith.cmpi ule, %h, %c1 : i64
    %ok = arith.andi %ok1, %ok2 : i1
    %hs = arith.shli %h, %c20 : i64
    %i = arith.ori %hs, %l : i64
    %r = arith.select %ok, %i, %cm1 : i64
    return %r : i64
  }
  func.func private @bit(%b: !llvm.ptr, %i: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %w = arith.shrui %i, %c6 : i64
    %p = llvm.getelementptr %b[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.load %p : !llvm.ptr -> i64
    %s = arith.andi %i, %c63 : i64
    %y = arith.shrui %x, %s : i64
    %z = arith.andi %y, %c1 : i64
    %r = arith.cmpi ne, %z, %c0 : i64
    return %r : i1
  }
  func.func private @set(%b: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %w = arith.shrui %i, %c6 : i64
    %p = llvm.getelementptr %b[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.load %p : !llvm.ptr -> i64
    %s = arith.andi %i, %c63 : i64
    %m = arith.shli %c1, %s : i64
    %y = arith.ori %x, %m : i64
    llvm.store %y, %p : i64, !llvm.ptr
    return
  }

  // Reference bitset of set `kind` (heap, 256 KiB).
  func.func private @make(%kind: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c17 = arith.constant 17 : i64
    %c31 = arith.constant 31 : i64
    %c1365 = arith.constant 1365 : i64
    %c4095 = arith.constant 4095 : i64
    %c4096 = arith.constant 4096 : i64
    %c6000 = arith.constant 6000 : i64
    %c8192 = arith.constant 8192 : i64
    %c12288 = arith.constant 12288 : i64
    %c16 = arith.constant 16 : i64
    %c65536 = arith.constant 65536 : i64
    %c131072 = arith.constant 131072 : i64
    %c196608 = arith.constant 196608 : i64
    %bytes = arith.constant 262144 : i64
    %b = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %u = func.call @universe() : () -> i64
    %seed0 = arith.constant 2463534242 : i64
    %seed = arith.addi %seed0, %kind : i64
    %unused = scf.for %i = %c0 to %u step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %a = arith.shli %s, %c13 : i64
      %s1 = arith.xori %s, %a : i64
      %bb = arith.shrui %s1, %c7 : i64
      %s2 = arith.xori %s1, %bb : i64
      %cc = arith.shli %s2, %c17 : i64
      %r = arith.xori %s2, %cc : i64
      %ki = arith.index_cast %kind : i64 to index
      %on = scf.index_switch %ki -> i1
      case 0 {
        %m = arith.andi %r, %c31 : i64
        %y = arith.cmpi eq, %m, %c0 : i64
        scf.yield %y : i1
      }
      case 1 {
        %m = arith.andi %r, %c1 : i64
        %y = arith.cmpi eq, %m, %c0 : i64
        scf.yield %y : i1
      }
      case 2 {
        %blk = arith.shrui %i, %c12 : i64
        %k3 = arith.remui %blk, %c3 : i64
        %clu = arith.cmpi eq, %k3, %c0 : i64
        %off = arith.andi %i, %c4095 : i64
        %inr = arith.cmpi ult, %off, %c1365 : i64
        %inc = arith.andi %clu, %inr : i1
        %m7 = arith.remui %i, %c7 : i64
        %sev = arith.cmpi eq, %m7, %c0 : i64
        %true = arith.constant true
        %ncl = arith.xori %clu, %true : i1
        %other = arith.andi %ncl, %sev : i1
        %y = arith.ori %inc, %other : i1
        scf.yield %y : i1
      }
      case 3 {
        %c0x = arith.cmpi ult, %i, %c65536 : i64
        %even = arith.andi %i, %c1 : i64
        %ise = arith.cmpi eq, %even, %c0 : i64
        %lo = arith.cmpi ult, %i, %c8192 : i64
        %z0a = arith.andi %ise, %lo : i1
        %z0 = arith.andi %c0x, %z0a : i1
        %c1x0 = arith.cmpi uge, %i, %c65536 : i64
        %c1x1 = arith.cmpi ult, %i, %c131072 : i64
        %c1x = arith.andi %c1x0, %c1x1 : i1
        %o1 = arith.subi %i, %c65536 : i64
        %e1 = arith.andi %o1, %c1 : i64
        %ise1 = arith.cmpi eq, %e1, %c0 : i64
        %lo1 = arith.cmpi ult, %o1, %c8192 : i64
        %first1 = arith.cmpi eq, %o1, %c1 : i64
        %z1a = arith.andi %ise1, %lo1 : i1
        %z1b = arith.ori %z1a, %first1 : i1
        %z1 = arith.andi %c1x, %z1b : i1
        %c2x0 = arith.cmpi uge, %i, %c131072 : i64
        %c2x1 = arith.cmpi ult, %i, %c196608 : i64
        %c2x = arith.andi %c2x0, %c2x1 : i1
        %o2 = arith.subi %i, %c131072 : i64
        %e2 = arith.andi %o2, %c1 : i64
        %ise2 = arith.cmpi eq, %e2, %c0 : i64
        %lo2 = arith.cmpi ult, %o2, %c8192 : i64
        %last2 = arith.cmpi ne, %o2, %c0 : i64
        %z2a = arith.andi %ise2, %lo2 : i1
        %z2b = arith.andi %z2a, %last2 : i1
        %z2 = arith.andi %c2x, %z2b : i1
        %rest = arith.cmpi uge, %i, %c196608 : i64
        %m16 = arith.andi %r, %c15 : i64
        %dense = arith.cmpi eq, %m16, %c0 : i64
        %z3 = arith.andi %rest, %dense : i1
        %y0 = arith.ori %z0, %z1 : i1
        %y1 = arith.ori %y0, %z2 : i1
        %y = arith.ori %y1, %z3 : i1
        scf.yield %y : i1
      }
      case 4 {
        %y = arith.cmpi ult, %i, %c8192 : i64
        scf.yield %y : i1
      }
      case 5 {
        %y0 = arith.cmpi uge, %i, %c4096 : i64
        %y1 = arith.cmpi ult, %i, %c12288 : i64
        %y = arith.andi %y0, %y1 : i1
        scf.yield %y : i1
      }
      case 6 {
        %e = arith.andi %i, %c1 : i64
        %ev = arith.cmpi eq, %e, %c0 : i64
        %lo = arith.cmpi ult, %i, %c6000 : i64
        %y = arith.andi %ev, %lo : i1
        scf.yield %y : i1
      }
      case 7 {
        %e = arith.andi %i, %c1 : i64
        %od = arith.cmpi ne, %e, %c0 : i64
        %lo = arith.cmpi ult, %i, %c6000 : i64
        %y = arith.andi %od, %lo : i1
        scf.yield %y : i1
      }
      default {
        %c2047 = arith.constant 2047 : i64
        %m = arith.andi %i, %c2047 : i64
        %y = arith.cmpi eq, %m, %c0 : i64
        scf.yield %y : i1
      }
      scf.if %on {
        func.call @set(%b, %i) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %r : i64
    }
    return %b : !llvm.ptr
  }

  // Bitmap of a reference: its keys ascending, each given twice (repeats
  // are allowed), through roaring_from_sorted.
  func.func private @build(%b: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %u = func.call @universe() : () -> i64
    %bytes = arith.muli %u, %c16 : i64
    %keys = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %n = scf.for %i = %c0 to %u step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %on = func.call @bit(%b, %i) : (!llvm.ptr, i64) -> i1
      %nk = scf.if %on -> (i64) {
        %key = func.call @key_of(%i) : (i64) -> i64
        %p = llvm.getelementptr %keys[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %key, %p : i64, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        %q = llvm.getelementptr %keys[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %key, %q : i64, !llvm.ptr
        %k2 = arith.addi %k, %c2 : i64
        scf.yield %k2 : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %nk : i64
    }
    %r = llvm.call @roaring_from_sorted(%keys, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    return %r : !llvm.ptr
  }

  // foreach callback: cx = {reference, count, last key + 1, bad}.
  func.func private @visit(%cx: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ref = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %lp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %bp = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cnt = llvm.load %cp : !llvm.ptr -> i64
    %next = llvm.load %lp : !llvm.ptr -> i64
    %first = arith.cmpi eq, %cnt, %c0 : i64
    %asc = arith.cmpi uge, %key, %next : i64
    %order = arith.ori %first, %asc : i1
    %i = func.call @index_of(%key) : (i64) -> i64
    %inu = arith.cmpi sge, %i, %c0 : i64
    %member = scf.if %inu -> (i1) {
      %m = func.call @bit(%ref, %i) : (!llvm.ptr, i64) -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %good = arith.andi %order, %member : i1
    %cnt1 = arith.addi %cnt, %c1 : i64
    llvm.store %cnt1, %cp : i64, !llvm.ptr
    %k1 = arith.addi %key, %c1 : i64
    llvm.store %k1, %lp : i64, !llvm.ptr
    scf.if %good {
    } else {
      llvm.store %c1, %bp : i64, !llvm.ptr
    }
    return %c0 : i64
  }

  // 0, or 2 foreach mismatch, 3 count mismatch, 4 cardinality mismatch.
  func.func private @check(%r: !llvm.ptr, %ref: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6v = arith.constant 6 : i64
    %u = func.call @universe() : () -> i64
    %words = arith.shrui %u, %c6v : i64
    %want = scf.for %w = %c0 to %words step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %ref[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %p : !llvm.ptr -> i64
      %pc = math.ctpop %x : i64
      %s1 = arith.addi %s, %pc : i64
      scf.yield %s1 : i64
    }
    %cx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %ref, %cx : !llvm.ptr, !llvm.ptr
    %cp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %lp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %bp = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %cp : i64, !llvm.ptr
    llvm.store %c0, %lp : i64, !llvm.ptr
    llvm.store %c0, %bp : i64, !llvm.ptr
    %cb = work.fn_addr @visit
    %e = llvm.call @roaring_foreach(%r, %cb, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %bad = llvm.load %bp : !llvm.ptr -> i64
    %cnt = llvm.load %cp : !llvm.ptr -> i64
    %card = llvm.call @roaring_cardinality(%r) : (!llvm.ptr) -> i64
    %okb = arith.cmpi eq, %bad, %c0 : i64
    %okc = arith.cmpi eq, %cnt, %want : i64
    %okd = arith.cmpi eq, %card, %want : i64
    %r4 = arith.select %okd, %c0, %c4 : i64
    %r3 = arith.select %okc, %r4, %c3 : i64
    %r2 = arith.select %okb, %r3, %c2 : i64
    return %r2 : i64
  }

  // Code + tag when code is nonzero.
  func.func private @tag(%code: i64, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %code, %c0 : i64
    %x = arith.addi %code, %t : i64
    %r = arith.select %bad, %x, %c0 : i64
    return %r : i64
  }
  func.func private @first(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi eq, %a, %c0 : i64
    %r = arith.select %ok, %b, %a : i64
    return %r : i64
  }

  // Every set: build, check, optimize, check.
  func.func @test_roaring_build() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c2000 = arith.constant 2000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = scf.for %k = %c0 to %c9 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ref = func.call @make(%k) : (i64) -> !llvm.ptr
      %bm = func.call @build(%ref) : (!llvm.ptr) -> !llvm.ptr
      %t = arith.muli %k, %c10 : i64
      %none = llvm.icmp "eq" %bm, %null : !llvm.ptr
      %code = scf.if %none -> (i64) {
        scf.yield %c1 : i64
      } else {
        %a = func.call @check(%bm, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
        %o = llvm.call @roaring_optimize(%bm) : (!llvm.ptr) -> i64
        %ook = arith.cmpi eq, %o, %c0 : i64
        %b0 = func.call @check(%bm, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
        %b1 = arith.select %ook, %b0, %c5 : i64
        %b = func.call @tag(%b1, %c2000) : (i64, i64) -> i64
        llvm.call @roaring_free(%bm) : (!llvm.ptr) -> ()
        %x = func.call @first(%a, %b) : (i64, i64) -> i64
        scf.yield %x : i64
      }
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %tagged = func.call @tag(%code, %t) : (i64, i64) -> i64
      %acc1 = func.call @first(%acc, %tagged) : (i64, i64) -> i64
      scf.yield %acc1 : i64
    }
    return %r : i64
  }

  // AND / OR of sets x and y (both orders of OR operands give the same
  // set) against the reference, as built and after optimize.
  func.func private @pair(%x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %c2000 = arith.constant 2000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.constant 262144 : i64
    %ra = func.call @make(%x) : (i64) -> !llvm.ptr
    %rb = func.call @make(%y) : (i64) -> !llvm.ptr
    %rand = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ror = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %c32768 = arith.constant 32768 : i64
    scf.for %w = %c0 to %c32768 step %c1 : i64 {
      %pa = llvm.getelementptr %ra[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pb = llvm.getelementptr %rb[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %pa : !llvm.ptr -> i64
      %b = llvm.load %pb : !llvm.ptr -> i64
      %n = arith.andi %a, %b : i64
      %o = arith.ori %a, %b : i64
      %pn = llvm.getelementptr %rand[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %po = llvm.getelementptr %ror[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %n, %pn : i64, !llvm.ptr
      llvm.store %o, %po : i64, !llvm.ptr
    }
    %ba = func.call @build(%ra) : (!llvm.ptr) -> !llvm.ptr
    %bb = func.call @build(%rb) : (!llvm.ptr) -> !llvm.ptr
    %tx = arith.muli %x, %c10 : i64
    %ty = arith.muli %y, %c100 : i64
    %txy = arith.addi %tx, %ty : i64
    %res = scf.for %round = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %opt = arith.cmpi eq, %round, %c1 : i64
      %oe = scf.if %opt -> (i64) {
        %o1 = llvm.call @roaring_optimize(%ba) : (!llvm.ptr) -> i64
        %o2 = llvm.call @roaring_optimize(%bb) : (!llvm.ptr) -> i64
        %o = arith.ori %o1, %o2 : i64
        scf.yield %o : i64
      } else {
        scf.yield %c0 : i64
      }
      %t0 = arith.select %opt, %c2000, %c0 : i64
      %t = arith.addi %t0, %txy : i64
      %ab = llvm.call @roaring_and(%ba, %bb) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %ob = llvm.call @roaring_or(%bb, %ba) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %n1 = llvm.icmp "eq" %ab, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %ob, %null : !llvm.ptr
      %nn = arith.ori %n1, %n2 : i1
      %oerr = arith.cmpi ne, %oe, %c0 : i64
      %code = scf.if %nn -> (i64) {
        scf.yield %c6 : i64
      } else {
        %a = func.call @check(%ab, %rand) : (!llvm.ptr, !llvm.ptr) -> i64
        %b0 = func.call @check(%ob, %ror) : (!llvm.ptr, !llvm.ptr) -> i64
        %b = func.call @tag(%b0, %c1000) : (i64, i64) -> i64
        %x1 = func.call @first(%a, %b) : (i64, i64) -> i64
        scf.yield %x1 : i64
      }
      scf.if %n1 {
      } else {
        llvm.call @roaring_free(%ab) : (!llvm.ptr) -> ()
      }
      scf.if %n2 {
      } else {
        llvm.call @roaring_free(%ob) : (!llvm.ptr) -> ()
      }
      %code2 = arith.select %oerr, %c5, %code : i64
      %tagged = func.call @tag(%code2, %t) : (i64, i64) -> i64
      %acc1 = func.call @first(%acc, %tagged) : (i64, i64) -> i64
      scf.yield %acc1 : i64
    }
    llvm.call @roaring_free(%ba) : (!llvm.ptr) -> ()
    llvm.call @roaring_free(%bb) : (!llvm.ptr) -> ()
    llvm.call @free(%ra) : (!llvm.ptr) -> ()
    llvm.call @free(%rb) : (!llvm.ptr) -> ()
    llvm.call @free(%rand) : (!llvm.ptr) -> ()
    llvm.call @free(%ror) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // Pairs covering every container combination: array/bitmap/run (after
  // optimize) with each other, the 4096 boundary (sets 3, 4/5, 6/7) and
  // sets with themselves.
  func.func @test_roaring_and_or() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %p0 = func.call @pair(%c0, %c1) : (i64, i64) -> i64
    %p1 = func.call @pair(%c1, %c2) : (i64, i64) -> i64
    %p2 = func.call @pair(%c2, %c0) : (i64, i64) -> i64
    %p3 = func.call @pair(%c3, %c1) : (i64, i64) -> i64
    %p4 = func.call @pair(%c4, %c5) : (i64, i64) -> i64
    %p5 = func.call @pair(%c6, %c7) : (i64, i64) -> i64
    %p6 = func.call @pair(%c2, %c2) : (i64, i64) -> i64
    %p7 = func.call @pair(%c0, %c3) : (i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %p8 = func.call @pair(%c8, %c3) : (i64, i64) -> i64
    %a = func.call @first(%p0, %p1) : (i64, i64) -> i64
    %b = func.call @first(%a, %p2) : (i64, i64) -> i64
    %c = func.call @first(%b, %p3) : (i64, i64) -> i64
    %d = func.call @first(%c, %p4) : (i64, i64) -> i64
    %e = func.call @first(%d, %p5) : (i64, i64) -> i64
    %f = func.call @first(%e, %p6) : (i64, i64) -> i64
    %g = func.call @first(%f, %p7) : (i64, i64) -> i64
    %h = func.call @first(%g, %p8) : (i64, i64) -> i64
    return %h : i64
  }
}
