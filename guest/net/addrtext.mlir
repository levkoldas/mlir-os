// Text forms of the stack's 16-byte addresses (IPv4-mapped for IPv4, see
// net/stack.mlir).
//
//   ipa_format(a16, buf, cap) -> length | -1 (cap < 46)
//       IPv4-mapped: dotted quad "a.b.c.d".  IPv6: RFC 5952 §4 canonical
//       form: lowercase hex without leading zeros, the first longest run
//       of two or more zero groups as "::".  NUL-terminated.
//   ipa_parse(s, n, out16) -> 0 | -EINVAL
//       "a.b.c.d" (four decimal parts 0..255 of 1-3 digits) into the
//       IPv4-mapped form, or RFC 4291 §2.2 forms 1 and 2 (eight groups of
//       1-4 hex digits, or fewer around one "::").  The mixed form with a
//       trailing dotted quad is not accepted.
// Both O(length).
module {
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64

  func.func private @putb(%buf: !llvm.ptr, %pos: i64, %c: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c, %p : i8, !llvm.ptr
    %n = arith.addi %pos, %c1 : i64
    return %n : i64
  }
  func.func private @putn(%buf: !llvm.ptr, %pos: i64, %v: i64, %base: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %p = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @fmt_u64(%p, %c8, %v, %base) : (!llvm.ptr, i64, i64, i64) -> i64
    %n = arith.addi %pos, %d : i64
    return %n : i64
  }
  func.func private @group(%a: !llvm.ptr, %i: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %o = arith.muli %i, %c2 : i64
    %p = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be16_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func @ipa_format(%a: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c46 = arith.constant 46 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %dot = arith.constant 46 : i8
    %colon = arith.constant 58 : i8
    %nul = arith.constant 0 : i8
    %small = arith.cmpi ult, %cap, %c46 : i64
    %r = scf.if %small -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
      %end = scf.if %v4 -> (i64) {
        %v = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
        %e = scf.for %i = %c0 to %c4 step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
          %k = arith.subi %c3, %i : i64
          %sh = arith.muli %k, %c8 : i64
          %x = arith.shrui %v, %sh : i64
          %o = arith.andi %x, %c255 : i64
          %first = arith.cmpi eq, %i, %c0 : i64
          %p1 = scf.if %first -> (i64) {
            scf.yield %pos : i64
          } else {
            %q = func.call @putb(%buf, %pos, %dot) : (!llvm.ptr, i64, i8) -> i64
            scf.yield %q : i64
          }
          %p2 = func.call @putn(%buf, %p1, %o, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %p2 : i64
        }
        scf.yield %e : i64
      } else {
        // Longest run of zero groups (first on ties): (start, length).
        %run:4 = scf.for %i = %c0 to %c8 step %c1 iter_args(%bs = %c0, %bl = %c0, %cs = %c0, %cl = %c0) -> (i64, i64, i64, i64) : i64 {
          %g = func.call @group(%a, %i) : (!llvm.ptr, i64) -> i64
          %z = arith.cmpi eq, %g, %c0 : i64
          %startnew = arith.cmpi eq, %cl, %c0 : i64
          %ns = arith.select %startnew, %i, %cs : i64
          %nl1 = arith.addi %cl, %c1 : i64
          %ncs = arith.select %z, %ns, %cs : i64
          %ncl = arith.select %z, %nl1, %c0 : i64
          %better = arith.cmpi ugt, %ncl, %bl : i64
          %nbs = arith.select %better, %ncs, %bs : i64
          %nbl = arith.select %better, %ncl, %bl : i64
          scf.yield %nbs, %nbl, %ncs, %ncl : i64, i64, i64, i64
        }
        %useful = arith.cmpi uge, %run#1, %c2 : i64
        %rs = arith.select %useful, %run#0, %c16 : i64
        %rl = arith.select %useful, %run#1, %c0 : i64
        %rend = arith.addi %rs, %rl : i64
        %e:2 = scf.while (%i = %c0, %pos = %c0) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ult, %i, %c8 : i64
          scf.condition(%more) %i, %pos : i64, i64
        } do {
        ^bb0(%i2: i64, %pos2: i64):
          %atrun = arith.cmpi eq, %i2, %rs : i64
          %o:2 = scf.if %atrun -> (i64, i64) {
            %q = func.call @putb(%buf, %pos2, %colon) : (!llvm.ptr, i64, i8) -> i64
            %q2 = func.call @putb(%buf, %q, %colon) : (!llvm.ptr, i64, i8) -> i64
            scf.yield %rend, %q2 : i64, i64
          } else {
            // No ':' before the first group or right after "::" (rend
            // is 16 without a run).
            %notfirst = arith.cmpi ne, %i2, %c0 : i64
            %notafter = arith.cmpi ne, %i2, %rend : i64
            %sep = arith.andi %notfirst, %notafter : i1
            %q = scf.if %sep -> (i64) {
              %q3 = func.call @putb(%buf, %pos2, %colon) : (!llvm.ptr, i64, i8) -> i64
              scf.yield %q3 : i64
            } else {
              scf.yield %pos2 : i64
            }
            %g = func.call @group(%a, %i2) : (!llvm.ptr, i64) -> i64
            %q4 = func.call @putn(%buf, %q, %g, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
            %i3 = arith.addi %i2, %c1 : i64
            scf.yield %i3, %q4 : i64, i64
          }
          scf.yield %o#0, %o#1 : i64, i64
        }
        scf.yield %e#1 : i64
      }
      %np = llvm.getelementptr %buf[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nul, %np : i8, !llvm.ptr
      scf.yield %end : i64
    }
    return %r : i64
  }

  // Digit value of c in base 16 (decimal digits first), or 16.
  func.func private @hexval(%c: i8) -> i64 {
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %cw = arith.extui %c : i8 to i64
    %d0 = arith.constant 48 : i64
    %d9 = arith.constant 57 : i64
    %la = arith.constant 97 : i64
    %lf = arith.constant 102 : i64
    %ua = arith.constant 65 : i64
    %uf = arith.constant 70 : i64
    %isd0 = arith.cmpi uge, %cw, %d0 : i64
    %isd1 = arith.cmpi ule, %cw, %d9 : i64
    %isd = arith.andi %isd0, %isd1 : i1
    %isl0 = arith.cmpi uge, %cw, %la : i64
    %isl1 = arith.cmpi ule, %cw, %lf : i64
    %isl = arith.andi %isl0, %isl1 : i1
    %isu0 = arith.cmpi uge, %cw, %ua : i64
    %isu1 = arith.cmpi ule, %cw, %uf : i64
    %isu = arith.andi %isu0, %isu1 : i1
    %dv = arith.subi %cw, %d0 : i64
    %lv0 = arith.subi %cw, %la : i64
    %lv = arith.addi %lv0, %c10 : i64
    %uv0 = arith.subi %cw, %ua : i64
    %uv = arith.addi %uv0, %c10 : i64
    %r1 = arith.select %isu, %uv, %c16 : i64
    %r2 = arith.select %isl, %lv, %r1 : i64
    %r3 = arith.select %isd, %dv, %r2 : i64
    return %r3 : i64
  }

  func.func private @parse4(%s: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %dot = arith.constant 46 : i8
    // (address so far, current part, digits in it, parts done, error)
    %st:5 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0, %part = %c0, %dg = %c0, %parts = %c0, %e = %c0) -> (i64, i64, i64, i64, i64) : i64 {
      %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.load %p : !llvm.ptr -> i8
      %isdot = arith.cmpi eq, %c, %dot : i8
      %d = func.call @hexval(%c) : (i8) -> i64
      %isdig = arith.cmpi ult, %d, %c10 : i64
      // A dot closes a part of 1..3 digits; at most three dots.
      %okdot0 = arith.cmpi ne, %dg, %c0 : i64
      %okdot1 = arith.cmpi ult, %parts, %c3 : i64
      %okdot = arith.andi %okdot0, %okdot1 : i1
      %acc8 = arith.shli %acc, %c8 : i64
      %accd = arith.ori %acc8, %part : i64
      %p10 = arith.muli %part, %c10 : i64
      %np = arith.addi %p10, %d : i64
      %dg1 = arith.addi %dg, %c1 : i64
      %okdig0 = arith.cmpi ule, %dg1, %c3 : i64
      %okdig1 = arith.cmpi ule, %np, %c255 : i64
      %okdig = arith.andi %okdig0, %okdig1 : i1
      %parts1 = arith.addi %parts, %c1 : i64
      %goodd = arith.andi %isdot, %okdot : i1
      %goodg = arith.andi %isdig, %okdig : i1
      %good = arith.ori %goodd, %goodg : i1
      %acc2 = arith.select %isdot, %accd, %acc : i64
      %part2 = arith.select %isdot, %c0, %np : i64
      %dg2 = arith.select %isdot, %c0, %dg1 : i64
      %parts2 = arith.select %isdot, %parts1, %parts : i64
      %e2 = arith.select %good, %e, %einval : i64
      scf.yield %acc2, %part2, %dg2, %parts2, %e2 : i64, i64, i64, i64, i64
    }
    %three = arith.cmpi eq, %st#3, %c3 : i64
    %lastok = arith.cmpi ne, %st#2, %c0 : i64
    %noerr = arith.cmpi eq, %st#4, %c0 : i64
    %ok0 = arith.andi %three, %lastok : i1
    %ok = arith.andi %ok0, %noerr : i1
    %r = scf.if %ok -> (i64) {
      %acc8 = arith.shli %st#0, %c8 : i64
      %v = arith.ori %acc8, %st#1 : i64
      llvm.call @ipa_set4(%out, %v) : (!llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Parser state words: 0 position, 1 groups, 2 index of "::" (-1 none),
  // 3 current value, 4 its digits, 5 error, 6 the last token was "::".
  func.func private @sget(%st: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sset(%st: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  // Appends the current value as a group (error past eight groups).
  func.func private @push(%st: !llvm.ptr, %g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %n = func.call @sget(%st, %c1) : (!llvm.ptr, i64) -> i64
    %full = arith.cmpi uge, %n, %c8 : i64
    scf.if %full {
      func.call @sset(%st, %c5, %einval) : (!llvm.ptr, i64, i64) -> ()
    } else {
      %v = func.call @sget(%st, %c3) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %g[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      func.call @sset(%st, %c1, %n1) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @sset(%st, %c3, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @sset(%st, %c4, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @step6(%st: !llvm.ptr, %g: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %colon = arith.constant 58 : i8
    %i = func.call @sget(%st, %c0) : (!llvm.ptr, i64) -> i64
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c = llvm.load %p : !llvm.ptr -> i8
    %iscolon = arith.cmpi eq, %c, %colon : i8
    %i1 = arith.addi %i, %c1 : i64
    %hasnext = arith.cmpi ult, %i1, %n : i64
    %dg = func.call @sget(%st, %c4) : (!llvm.ptr, i64) -> i64
    %used = scf.if %iscolon -> (i64) {
      %dbl = scf.if %hasnext -> (i1) {
        %np = llvm.getelementptr %s[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nc = llvm.load %np : !llvm.ptr -> i8
        %b = arith.cmpi eq, %nc, %colon : i8
        scf.yield %b : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %u = scf.if %dbl -> (i64) {
        %gap = func.call @sget(%st, %c2) : (!llvm.ptr, i64) -> i64
        %had = arith.cmpi sge, %gap, %c0 : i64
        scf.if %had {
          func.call @sset(%st, %c5, %einval) : (!llvm.ptr, i64, i64) -> ()
        } else {
          %open = arith.cmpi ne, %dg, %c0 : i64
          scf.if %open {
            func.call @push(%st, %g) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          %cnt = func.call @sget(%st, %c1) : (!llvm.ptr, i64) -> i64
          func.call @sset(%st, %c2, %cnt) : (!llvm.ptr, i64, i64) -> ()
          func.call @sset(%st, %c6, %c1) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %c2 : i64
      } else {
        // A single colon ends a non-empty group and must lead to another.
        %empty = arith.cmpi eq, %dg, %c0 : i64
        %t = arith.constant true
        %last = arith.xori %hasnext, %t : i1
        %bad = arith.ori %empty, %last : i1
        scf.if %bad {
          func.call @sset(%st, %c5, %einval) : (!llvm.ptr, i64, i64) -> ()
        } else {
          func.call @push(%st, %g) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @sset(%st, %c6, %c0) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %c1 : i64
      }
      scf.yield %u : i64
    } else {
      %d = func.call @hexval(%c) : (i8) -> i64
      %isx = arith.cmpi ult, %d, %c16 : i64
      %dg1 = arith.addi %dg, %c1 : i64
      %fits = arith.cmpi ule, %dg1, %c4 : i64
      %ok = arith.andi %isx, %fits : i1
      scf.if %ok {
        %v = func.call @sget(%st, %c3) : (!llvm.ptr, i64) -> i64
        %v16 = arith.muli %v, %c16 : i64
        %nv = arith.addi %v16, %d : i64
        func.call @sset(%st, %c3, %nv) : (!llvm.ptr, i64, i64) -> ()
        func.call @sset(%st, %c4, %dg1) : (!llvm.ptr, i64, i64) -> ()
        func.call @sset(%st, %c6, %c0) : (!llvm.ptr, i64, i64) -> ()
      } else {
        func.call @sset(%st, %c5, %einval) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %c1 : i64
    }
    %next = arith.addi %i, %used : i64
    func.call @sset(%st, %c0, %next) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @parse6(%s: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %st = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %g = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %c8 step %c1 : i64 {
      func.call @sset(%st, %k, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @sset(%g, %k, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @sset(%st, %c2, %cm1) : (!llvm.ptr, i64, i64) -> ()
    scf.while : () -> () {
      %i = func.call @sget(%st, %c0) : (!llvm.ptr, i64) -> i64
      %e = func.call @sget(%st, %c5) : (!llvm.ptr, i64) -> i64
      %more = arith.cmpi ult, %i, %n : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go)
    } do {
      func.call @step6(%st, %g, %s, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield
    }
    %dg = func.call @sget(%st, %c4) : (!llvm.ptr, i64) -> i64
    %open = arith.cmpi ne, %dg, %c0 : i64
    scf.if %open {
      func.call @push(%st, %g) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %e = func.call @sget(%st, %c5) : (!llvm.ptr, i64) -> i64
    %cnt = func.call @sget(%st, %c1) : (!llvm.ptr, i64) -> i64
    %gap = func.call @sget(%st, %c2) : (!llvm.ptr, i64) -> i64
    %dc = func.call @sget(%st, %c6) : (!llvm.ptr, i64) -> i64
    %hasgap = arith.cmpi sge, %gap, %c0 : i64
    %full = arith.cmpi eq, %cnt, %c8 : i64
    %short = arith.cmpi ule, %cnt, %c7 : i64
    %countok = arith.select %hasgap, %short, %full : i1
    // Ending in a lone ':' cannot happen (step6 rejects it); ending right
    // after a group or "::" is fine.
    %ended = arith.ori %open, %hasgap : i1
    %enddc = arith.cmpi ne, %dc, %c0 : i64
    %endok = arith.ori %ended, %enddc : i1
    %noerr = arith.cmpi eq, %e, %c0 : i64
    %ok0 = arith.andi %countok, %endok : i1
    %ok = arith.andi %ok0, %noerr : i1
    %r = scf.if %ok -> (i64) {
      // Groups before the gap stay; the rest move to the end.
      %gp = arith.select %hasgap, %gap, %cnt : i64
      %zeros = arith.subi %c8, %cnt : i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %before = arith.cmpi ult, %k, %gp : i64
        %zend = arith.addi %gp, %zeros : i64
        %inzero = arith.cmpi ult, %k, %zend : i64
        %t = arith.constant true
        %notbefore = arith.xori %before, %t : i1
        %iz = arith.andi %inzero, %notbefore : i1
        %src0 = arith.subi %k, %zeros : i64
        %src1 = arith.select %iz, %c0, %src0 : i64
        %src = arith.select %before, %k, %src1 : i64
        %sp = llvm.getelementptr %g[%src] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v0 = llvm.load %sp : !llvm.ptr -> i64
        %v = arith.select %iz, %c0, %v0 : i64
        %o = arith.muli %k, %c2 : i64
        %dp = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%dp, %v) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @ipa_parse(%s: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c45 = arith.constant 45 : i64
    %einval = arith.constant -22 : i64
    %colon = arith.constant 58 : i8
    %hascolon = scf.for %i = %c0 to %n step %c1 iter_args(%f = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.load %p : !llvm.ptr -> i8
      %is = arith.cmpi eq, %c, %colon : i8
      %f2 = arith.select %is, %c1, %f : i64
      scf.yield %f2 : i64
    }
    %bad = arith.cmpi ugt, %n, %c45 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %reject = arith.ori %bad, %empty : i1
    %six = arith.cmpi ne, %hascolon, %c0 : i64
    %r = scf.if %reject -> (i64) {
      scf.yield %einval : i64
    } else {
      %r2 = scf.if %six -> (i64) {
        %v = func.call @parse6(%s, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        %v = func.call @parse4(%s, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
