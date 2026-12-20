// Parallel roaring_from_sorted / roaring_and / roaring_or (lib/container/
// roaring.mlir) against reference bitsets, and their timings.
//
// Universe: indexes 0 .. 2^25 (key = index; a high part per 65536).  Set
// A: containers 0..255, every index of container 7 (a full bitmap), of
// containers 8..15 with probability 1/4 (bitmaps of about 16384), of the
// others 1/64 (arrays of about 1024), about 450 000 keys; set B: indexes of
// containers 64..319 with probability 1/512 (arrays of about 128), each
// key repeated twice in the sorted input.  test_roaring_par: from_sorted
// of each set, AND and OR of the two (320 output slots for OR, 192 for
// AND), on the parallel path and on the serial path (preemption
// disabled), each enumerated by roaring_foreach equal to the reference
// set's keys in order (codes: 1 build, 2 A, 3 B, 4 AND, 5 OR; + 10 on the
// serial path); from_sorted of the 453 439 multiples of 37 below 2^24 (at
// least @ROAR_FROM_PAR_MIN keys) enumerates them exactly (code 6, 16).
// test_roaring_par_bench: C = 4 .. 256 containers of the multiples of 37
// (set A) and of 41 (set B) below C * 65536 (arrays of about 1771 and
// 1598 keys): from_sorted of A's keys (n = keys) and AND / OR of A and B
// (n = C output slots), serial path against parallel.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @roaring_from_sorted(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @roaring_and(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_or(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_foreach(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @roaring_free(!llvm.ptr)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @n_from("roaring_from_sorted\00")
  llvm.mlir.global internal constant @n_and("roaring_and\00")
  llvm.mlir.global internal constant @n_or("roaring_or\00")

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  func.func private @xs(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }
  func.func private @setbit(%w: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %wi = arith.shrui %i, %c6 : i64
    %b = arith.andi %i, %c63 : i64
    %m = arith.shli %c1, %b : i64
    %v = func.call @ld(%w, %wi) : (!llvm.ptr, i64) -> i64
    %v1 = arith.ori %v, %m : i64
    func.call @st(%w, %wi, %v1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Reference sets as bitsets of 2^24 bits: A (a) and B (b).
  func.func private @make_refs(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c63 = arith.constant 63 : i64
    %c16 = arith.constant 16 : i64
    %ua = arith.constant 16777216 : i64
    %b0 = arith.constant 4194304 : i64
    %b1 = arith.constant 20971520 : i64
    %seed = arith.constant 88172645463325252 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c511 = arith.constant 511 : i64
    %x = scf.for %i = %c0 to %ua step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %s1 = func.call @xs(%s) : (i64) -> i64
      %cont = arith.shrui %i, %c16 : i64
      %is7 = arith.cmpi eq, %cont, %c7 : i64
      %d0 = arith.cmpi uge, %cont, %c8 : i64
      %d1 = arith.cmpi ult, %cont, %c16 : i64
      %dense = arith.andi %d0, %d1 : i1
      %mask = arith.select %dense, %c3, %c63 : i64
      %r = arith.andi %s1, %mask : i64
      %hit0 = arith.cmpi eq, %r, %c0 : i64
      %hit = arith.ori %hit0, %is7 : i1
      scf.if %hit {
        func.call @setbit(%a, %i) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %s1 : i64
    }
    %y = scf.for %i = %b0 to %b1 step %c1 iter_args(%s = %x) -> (i64) : i64 {
      %s1 = func.call @xs(%s) : (i64) -> i64
      %r = arith.andi %s1, %c511 : i64
      %hit = arith.cmpi eq, %r, %c0 : i64
      scf.if %hit {
        func.call @setbit(%b, %i) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %s1 : i64
    }
    return
  }

  // Keys of bitset w (nbits bits) ascending into out, each `rep` times;
  // returns their number.
  func.func private @keys_of(%w: !llvm.ptr, %nbits: i64, %rep: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %nw = arith.shrui %nbits, %c6 : i64
    %n = scf.for %wi = %c0 to %nw step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %v = func.call @ld(%w, %wi) : (!llvm.ptr, i64) -> i64
      %k2 = scf.for %bi = %c0 to %c63 step %c1 iter_args(%kk = %k) -> (i64) : i64 {
        %s = arith.shrui %v, %bi : i64
        %bit = arith.andi %s, %c1 : i64
        %on = arith.cmpi ne, %bit, %c0 : i64
        %k3 = scf.if %on -> (i64) {
          %base = arith.shli %wi, %c6 : i64
          %key = arith.addi %base, %bi : i64
          %k4 = scf.for %r = %c0 to %rep step %c1 iter_args(%q = %kk) -> (i64) : i64 {
            func.call @st(%out, %q, %key) : (!llvm.ptr, i64, i64) -> ()
            %q1 = arith.addi %q, %c1 : i64
            scf.yield %q1 : i64
          }
          scf.yield %k4 : i64
        } else {
          scf.yield %kk : i64
        }
        scf.yield %k3 : i64
      }
      // bit 63
      %s = arith.shrui %v, %c63 : i64
      %on = arith.cmpi ne, %s, %c0 : i64
      %k5 = scf.if %on -> (i64) {
        %base = arith.shli %wi, %c6 : i64
        %key = arith.addi %base, %c63 : i64
        %k4 = scf.for %r = %c0 to %rep step %c1 iter_args(%q = %k2) -> (i64) : i64 {
          func.call @st(%out, %q, %key) : (!llvm.ptr, i64, i64) -> ()
          %q1 = arith.addi %q, %c1 : i64
          scf.yield %q1 : i64
        }
        scf.yield %k4 : i64
      } else {
        scf.yield %k2 : i64
      }
      scf.yield %k5 : i64
    }
    return %n : i64
  }

  // foreach callback: cx = {array, count}; appends key.
  func.func private @collect(%cx: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %arr = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    func.call @st(%arr, %n, %key) : (!llvm.ptr, i64, i64) -> ()
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %np : i64, !llvm.ptr
    return %c0 : i64
  }

  // True when bitmap r enumerates exactly want[0, nw).
  func.func private @same_keys(%r: !llvm.ptr, %want: !llvm.ptr, %nw: i64, %buf: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %r, %null : !llvm.ptr
    %res = scf.if %ok -> (i1) {
      %cx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      llvm.store %buf, %cx : !llvm.ptr, !llvm.ptr
      %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %np : i64, !llvm.ptr
      %cb = work.fn_addr @collect
      %e = llvm.call @roaring_foreach(%r, %cb, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %n = llvm.load %np : !llvm.ptr -> i64
      %eqn = arith.cmpi eq, %n, %nw : i64
      %r2 = scf.if %eqn -> (i1) {
        %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
          %x = func.call @ld(%buf, %i) : (!llvm.ptr, i64) -> i64
          %y = func.call @ld(%want, %i) : (!llvm.ptr, i64) -> i64
          %ne = arith.cmpi ne, %x, %y : i64
          %d = arith.extui %ne : i1 to i64
          %b1 = arith.addi %b, %d : i64
          scf.yield %b1 : i64
        }
        %z = arith.cmpi eq, %bad, %c0 : i64
        scf.yield %z : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %r2 : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %res : i1
  }

  // Builds A and B from their reference key lists and checks them, their
  // AND and their OR against the references; codes + off.
  func.func private @check_all(%ka: !llvm.ptr, %na: i64, %kb: !llvm.ptr, %nb: i64, %kab: !llvm.ptr, %nab: i64,
                               %kob: !llvm.ptr, %nob: i64, %wa: !llvm.ptr, %wb: !llvm.ptr, %wnb: i64,
                               %buf: !llvm.ptr, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ra = llvm.call @roaring_from_sorted(%ka, %na) : (!llvm.ptr, i64) -> !llvm.ptr
    %rb = llvm.call @roaring_from_sorted(%kb, %nb) : (!llvm.ptr, i64) -> !llvm.ptr
    %o1 = llvm.icmp "ne" %ra, %null : !llvm.ptr
    %o2 = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %built = arith.andi %o1, %o2 : i1
    %e1c = arith.addi %c1, %off : i64
    %a1 = func.call @t_expect(%c0, %built, %e1c) : (i64, i1, i64) -> i64
    %r = scf.if %built -> (i64) {
      %sa = func.call @same_keys(%ra, %wa, %na, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
      %e2c = arith.addi %c2, %off : i64
      %a2 = func.call @t_expect(%a1, %sa, %e2c) : (i64, i1, i64) -> i64
      %sb = func.call @same_keys(%rb, %wb, %wnb, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
      %e3c = arith.addi %c3, %off : i64
      %a3 = func.call @t_expect(%a2, %sb, %e3c) : (i64, i1, i64) -> i64
      %rand = llvm.call @roaring_and(%ra, %rb) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %sab = func.call @same_keys(%rand, %kab, %nab, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
      %e4c = arith.addi %c4, %off : i64
      %a4 = func.call @t_expect(%a3, %sab, %e4c) : (i64, i1, i64) -> i64
      %ror = llvm.call @roaring_or(%ra, %rb) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %sob = func.call @same_keys(%ror, %kob, %nob, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
      %e5c = arith.addi %c5, %off : i64
      %a5 = func.call @t_expect(%a4, %sob, %e5c) : (i64, i1, i64) -> i64
      %h1 = llvm.icmp "ne" %rand, %null : !llvm.ptr
      scf.if %h1 {
        llvm.call @roaring_free(%rand) : (!llvm.ptr) -> ()
      }
      %h2 = llvm.icmp "ne" %ror, %null : !llvm.ptr
      scf.if %h2 {
        llvm.call @roaring_free(%ror) : (!llvm.ptr) -> ()
      }
      scf.yield %a5 : i64
    } else {
      scf.yield %a1 : i64
    }
    scf.if %o1 {
      llvm.call @roaring_free(%ra) : (!llvm.ptr) -> ()
    }
    scf.if %o2 {
      llvm.call @roaring_free(%rb) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // The reference key arrays: (a, na, b-with-repeats, nb, b, nb1, a AND
  // b, nab, a OR b, nob) in one block, plus a scratch array.
  func.func private @refs() -> (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %bits = arith.constant 33554432 : i64
    %nwords = arith.shrui %bits, %c6 : i64
    %wbytes = arith.muli %nwords, %c8 : i64
    %wa = llvm.call @alloc_zeroed(%wbytes) : (i64) -> !llvm.ptr
    %wb = llvm.call @alloc_zeroed(%wbytes) : (i64) -> !llvm.ptr
    %wand = llvm.call @alloc_zeroed(%wbytes) : (i64) -> !llvm.ptr
    %wor = llvm.call @alloc_zeroed(%wbytes) : (i64) -> !llvm.ptr
    func.call @make_refs(%wa, %wb) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c0 to %nwords step %c1 : i64 {
      %x = func.call @ld(%wa, %i) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld(%wb, %i) : (!llvm.ptr, i64) -> i64
      %and = arith.andi %x, %y : i64
      %or = arith.ori %x, %y : i64
      func.call @st(%wand, %i, %and) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%wor, %i, %or) : (!llvm.ptr, i64, i64) -> ()
    }
    %cap = arith.constant 600000 : i64
    %cb = arith.muli %cap, %c8 : i64
    %ka = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %kb2 = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %kb = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %kab = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %kob = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %na = func.call @keys_of(%wa, %bits, %c1, %ka) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %nb2 = func.call @keys_of(%wb, %bits, %c2, %kb2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %nb = func.call @keys_of(%wb, %bits, %c1, %kb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %nab = func.call @keys_of(%wand, %bits, %c1, %kab) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %nob = func.call @keys_of(%wor, %bits, %c1, %kob) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    llvm.call @free(%wa) : (!llvm.ptr) -> ()
    llvm.call @free(%wb) : (!llvm.ptr) -> ()
    llvm.call @free(%wand) : (!llvm.ptr) -> ()
    llvm.call @free(%wor) : (!llvm.ptr) -> ()
    return %ka, %na, %kb2, %nb2, %kb, %nb, %kab, %nab, %kob, %nob, %buf : !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr
  }

  func.func private @free_refs(%a: !llvm.ptr, %b: !llvm.ptr, %c: !llvm.ptr, %d: !llvm.ptr, %e: !llvm.ptr, %f: !llvm.ptr) {
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_roaring_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %x:11 = func.call @refs() : () -> (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr)
    %p0 = func.call @check_all(%x#0, %x#1, %x#2, %x#3, %x#6, %x#7, %x#8, %x#9, %x#0, %x#4, %x#5, %x#10, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_disable() : () -> ()
    %s0 = func.call @check_all(%x#0, %x#1, %x#2, %x#3, %x#6, %x#7, %x#8, %x#9, %x#0, %x#4, %x#5, %x#10, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    // from_sorted at @ROAR_FROM_PAR_MIN keys and more: the multiples of 37
    // below 2^24 (453 439 keys), parallel (code 6) and serial (16).
    %cm = arith.constant 500000 : i64
    %c8 = arith.constant 8 : i64
    %mb = arith.muli %cm, %c8 : i64
    %km = llvm.call @alloc(%mb) : (i64) -> !llvm.ptr
    %c37 = arith.constant 37 : i64
    %nm = func.call @multiples(%c37, %km) : (i64, !llvm.ptr) -> i64
    %min = layout.constant @ROAR_FROM_PAR_MIN
    %enough = arith.cmpi uge, %nm, %min : i64
    %rm = llvm.call @roaring_from_sorted(%km, %nm) : (!llvm.ptr, i64) -> !llvm.ptr
    %okm0 = func.call @same_keys(%rm, %km, %nm, %x#10) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %okm = arith.andi %okm0, %enough : i1
    llvm.call @roaring_free(%rm) : (!llvm.ptr) -> ()
    llvm.call @preempt_disable() : () -> ()
    %rs = llvm.call @roaring_from_sorted(%km, %nm) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @preempt_enable() : () -> ()
    %oks = func.call @same_keys(%rs, %km, %nm, %x#10) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    llvm.call @roaring_free(%rs) : (!llvm.ptr) -> ()
    llvm.call @free(%km) : (!llvm.ptr) -> ()
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %p = func.call @t_expect(%p0, %okm, %c6) : (i64, i1, i64) -> i64
    %s = func.call @t_expect(%s0, %oks, %c16) : (i64, i1, i64) -> i64
    func.call @free_refs(%x#0, %x#2, %x#4, %x#6, %x#8, %x#10) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %z = arith.cmpi eq, %p, %c0 : i64
    %r = arith.select %z, %s, %p : i64
    return %r : i64
  }

  // ctx = {keys, n, ra, rb}
  func.func private @b_from(%ctx: !llvm.ptr) {
    %k = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %r = llvm.call @roaring_from_sorted(%k, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @roaring_free(%r) : (!llvm.ptr) -> ()
    return
  }
  func.func private @b_and(%ctx: !llvm.ptr) {
    %ap = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %a = llvm.load %ap : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @roaring_and(%a, %b) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.call @roaring_free(%r) : (!llvm.ptr) -> ()
    return
  }
  func.func private @b_or(%ctx: !llvm.ptr) {
    %ap = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %a = llvm.load %ap : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @roaring_or(%a, %b) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.call @roaring_free(%r) : (!llvm.ptr) -> ()
    return
  }

  // Keys k * step below 2^24 (256 containers of about 65536 / step keys).
  func.func private @multiples(%step: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %top = arith.constant 16777216 : i64
    %n0 = arith.addi %top, %step : i64
    %n1 = arith.subi %n0, %c1 : i64
    %n = arith.divui %n1, %step : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k = arith.muli %i, %step : i64
      func.call @st(%out, %i, %k) : (!llvm.ptr, i64, i64) -> ()
    }
    return %n : i64
  }

  func.func @test_roaring_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c37 = arith.constant 37 : i64
    %c41 = arith.constant 41 : i64
    %c256 = arith.constant 256 : i64
    %cap = arith.constant 500000 : i64
    %cb = arith.muli %cap, %c8 : i64
    %ka = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %kb = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %na = func.call @multiples(%c37, %ka) : (i64, !llvm.ptr) -> i64
    %nb = func.call @multiples(%c41, %kb) : (i64, !llvm.ptr) -> i64
    %ctx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %ka, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ap = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %bp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %f1 = work.fn_addr @b_from
    %f2 = work.fn_addr @b_and
    %f3 = work.fn_addr @b_or
    %m1 = llvm.mlir.addressof @n_from : !llvm.ptr
    %m2 = llvm.mlir.addressof @n_and : !llvm.ptr
    %m3 = llvm.mlir.addressof @n_or : !llvm.ptr
    // C containers: the keys below C * 65536 of both sets.
    %fin = scf.while (%cn = %c4) : (i64) -> i64 {
      %go = arith.cmpi ule, %cn, %c256 : i64
      scf.condition(%go) %cn : i64
    } do {
    ^bb0(%cn: i64):
      %c16b = arith.shli %cn, %c16 : i64
      %ea0 = arith.addi %c16b, %c37 : i64
      %ea1 = arith.subi %ea0, %c1 : i64
      %ea = arith.divui %ea1, %c37 : i64
      %eb0 = arith.addi %c16b, %c41 : i64
      %eb1 = arith.subi %eb0, %c1 : i64
      %eb = arith.divui %eb1, %c41 : i64
      %ra = llvm.call @roaring_from_sorted(%ka, %ea) : (!llvm.ptr, i64) -> !llvm.ptr
      %rb = llvm.call @roaring_from_sorted(%kb, %eb) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %ea, %np : i64, !llvm.ptr
      llvm.store %ra, %ap : !llvm.ptr, !llvm.ptr
      llvm.store %rb, %bp : !llvm.ptr, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%f1, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%f1, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m1, %ea, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_serial_ns(%f2, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = func.call @t_best3_ns(%f2, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m2, %cn, %t3, %t4) : (!llvm.ptr, i64, i64, i64) -> ()
      %t5 = func.call @t_best3_serial_ns(%f3, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t6 = func.call @t_best3_ns(%f3, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m3, %cn, %t5, %t6) : (!llvm.ptr, i64, i64, i64) -> ()
      llvm.call @roaring_free(%ra) : (!llvm.ptr) -> ()
      llvm.call @roaring_free(%rb) : (!llvm.ptr) -> ()
      %cn2 = arith.muli %cn, %c2 : i64
      scf.yield %cn2 : i64
    }
    llvm.call @free(%ka) : (!llvm.ptr) -> ()
    llvm.call @free(%kb) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

}
