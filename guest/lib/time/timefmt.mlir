// strftime-style formatting of a broken-down local time (@tm_local from
// lib/time/tz.mlir tz_local; C locale names), the guest's one date and
// time formatter: the desktop's bar, lock screen and notifications, the
// shell's time and rtc commands, HTTP dates, X.509 times.
//
// API:
//   time_fmt(buf, cap, pattern, tm) -> length | -ENOSPC | -EINVAL
//       pattern: NUL-terminated.  Writes the expansion NUL-terminated to
//       buf and returns its length without the NUL; -ENOSPC when it needs
//       more than cap - 1 bytes (buf then holds the truncated prefix,
//       NUL-terminated when cap > 0); -EINVAL for an unknown conversion or
//       a pattern ending in '%'.
// Conversions (C99 7.23.3.5 strftime, ISO 8601 / RFC 3339 forms; the
// GNU flags '-' (no padding) and ':' (%:z)):
//   %a %A   Sat, Saturday          %b %B   Dec, December
//   %d %e   19 / " 9" (2 wide, zero / space padded)
//   %m %H %M %S   2 digits         %j   day of year 001..366
//   %Y      year, at least 4 digits ("-" before a negative one)
//   %y      year mod 100, 2 digits (X.509 UTCTime)
//   %u      ISO weekday 1 (Monday) .. 7
//   %z %:z  +hhmm / +hh:mm         %Z   abbreviation (CET, PDT, <+0530>'s +0530)
//   %F %T %R   %Y-%m-%d, %H:%M:%S, %H:%M      %%   '%'
//   %-d %-e %-m %-H %-M %-S %-j %-y %-Y   the number without padding
// Desktop patterns: bar "%a %-d %b  %H:%M" (Sat 19 Dec  14:05), lock date
// "%A, %-d %B" (Saturday, 19 December), lock and notification clock
// "%H:%M", ISO 8601 "%Y-%m-%dT%H:%M:%S%:z".
// Costs: O(pattern + output), pure.
module {
  llvm.mlir.global internal constant @tf_wday3("SunMonTueWedThuFriSat") {alignment = 1 : i64}
  llvm.mlir.global internal constant @tf_mon3("JanFebMarAprMayJunJulAugSepOctNovDec") {alignment = 1 : i64}
  // Full names, 10-byte slots, and their lengths.
  llvm.mlir.global internal constant @tf_wday_full("Sunday\00\00\00\00Monday\00\00\00\00Tuesday\00\00\00Wednesday\00Thursday\00\00Friday\00\00\00\00Saturday\00\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @tf_wday_len(dense<[6, 6, 7, 9, 8, 6, 8]> : tensor<7xi8>) : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @tf_mon_full("January\00\00\00February\00\00March\00\00\00\00\00April\00\00\00\00\00May\00\00\00\00\00\00\00June\00\00\00\00\00\00July\00\00\00\00\00\00August\00\00\00\00September\00October\00\00\00November\00\00December\00\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @tf_mon_len(dense<[7, 8, 5, 5, 3, 4, 4, 6, 9, 7, 8, 8]> : tensor<12xi8>) : !llvm.array<12 x i8>

  // Puts byte c at pos when it fits before the NUL; returns pos + 1.
  func.func private @tf_put(%buf: !llvm.ptr, %cap: i64, %pos: i64, %c: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %room = arith.subi %cap, %c1 : i64
    %fits = arith.cmpi slt, %pos, %room : i64
    scf.if %fits {
      %q = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = arith.trunci %c : i64 to i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    %r = arith.addi %pos, %c1 : i64
    return %r : i64
  }

  func.func private @tf_str(%buf: !llvm.ptr, %cap: i64, %pos: i64, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%p = %pos) -> (i64) : i64 {
      %q = llvm.getelementptr %s[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      %p1 = func.call @tf_put(%buf, %cap, %p, %v) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p1 : i64
    }
    return %r : i64
  }

  // v in decimal, at least width digits padded with pad ('-' first when
  // negative).
  func.func private @tf_num(%buf: !llvm.ptr, %cap: i64, %pos: i64, %v: i64, %width: i64, %pad: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c45 = arith.constant 45 : i64
    %c48 = arith.constant 48 : i64
    %digits = llvm.alloca %c20 x i8 : (i64) -> !llvm.ptr
    %neg = arith.cmpi slt, %v, %c0 : i64
    %p0 = scf.if %neg -> (i64) {
      %p = func.call @tf_put(%buf, %cap, %pos, %c45) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %pos : i64
    }
    // Digits of |v|, least significant first (as unsigned: |INT64_MIN|).
    %nv = arith.subi %c0, %v : i64
    %a = arith.select %neg, %nv, %v : i64
    %dg:2 = scf.while (%x = %a, %k = %c0) : (i64, i64) -> (i64, i64) {
      %q = llvm.getelementptr %digits[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = arith.remui %x, %c10 : i64
      %ch = arith.addi %r, %c48 : i64
      %b = arith.trunci %ch : i64 to i8
      llvm.store %b, %q : i8, !llvm.ptr
      %x1 = arith.divui %x, %c10 : i64
      %k1 = arith.addi %k, %c1 : i64
      %more = arith.cmpi ne, %x1, %c0 : i64
      scf.condition(%more) %x1, %k1 : i64, i64
    } do {
    ^bb0(%x: i64, %k: i64):
      scf.yield %x, %k : i64, i64
    }
    %padn0 = arith.subi %width, %dg#1 : i64
    %padn = arith.maxsi %padn0, %c0 : i64
    %p1 = scf.for %k = %c0 to %padn step %c1 iter_args(%p = %p0) -> (i64) : i64 {
      %p2 = func.call @tf_put(%buf, %cap, %p, %pad) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p2 : i64
    }
    %p3 = scf.for %k = %c0 to %dg#1 step %c1 iter_args(%p = %p1) -> (i64) : i64 {
      %nk = arith.subi %dg#1, %k : i64
      %i = arith.subi %nk, %c1 : i64
      %q = llvm.getelementptr %digits[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %ch = arith.extui %b : i8 to i64
      %p2 = func.call @tf_put(%buf, %cap, %p, %ch) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p2 : i64
    }
    return %p3 : i64
  }

  func.func private @tf_field(%tm: !llvm.ptr, %which: i64) -> i64 {
    %wi = arith.index_cast %which : i64 to index
    %v = scf.index_switch %wi -> i64
    case 0 {
      %x = layout.load %tm, @tm_local::@month : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    case 1 {
      %x = layout.load %tm, @tm_local::@day : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    case 2 {
      %x = layout.load %tm, @tm_local::@hour : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    case 3 {
      %x = layout.load %tm, @tm_local::@minute : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    case 4 {
      %x = layout.load %tm, @tm_local::@second : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    case 5 {
      %x = layout.load %tm, @tm_local::@wday : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    case 6 {
      %x = layout.load %tm, @tm_local::@yday : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    case 7 {
      %x = layout.load %tm, @tm_local::@utc_off : !llvm.ptr -> i32
      %y = arith.extsi %x : i32 to i64
      scf.yield %y : i64
    }
    default {
      %y = layout.load %tm, @tm_local::@year : !llvm.ptr -> i64
      scf.yield %y : i64
    }
    return %v : i64
  }

  // One conversion c (flag: 0 none, '-' or ':'): new position, or -1 for
  // an unknown conversion.
  func.func private @tf_conv(%buf: !llvm.ptr, %cap: i64, %pos: i64, %c: i64, %flag: i64, %tm: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c37 = arith.constant 37 : i64
    %c43 = arith.constant 43 : i64
    %c45 = arith.constant 45 : i64
    %c48 = arith.constant 48 : i64
    %c58 = arith.constant 58 : i64
    %c60 = arith.constant 60 : i64
    %c84 = arith.constant 84 : i64
    %c3600 = arith.constant 3600 : i64
    %cm1 = arith.constant -1 : i64
    %nopad = arith.cmpi eq, %flag, %c45 : i64
    %w2 = arith.select %nopad, %c1, %c2 : i64
    %w3 = arith.select %nopad, %c1, %c3 : i64
    %w4 = arith.select %nopad, %c1, %c4 : i64
    %ci = arith.index_cast %c : i64 to index
    %r = scf.index_switch %ci -> i64
    case 97 {
      // %a
      %wd = func.call @tf_field(%tm, %c5) : (!llvm.ptr, i64) -> i64
      %t = llvm.mlir.addressof @tf_wday3 : !llvm.ptr
      %o = arith.muli %wd, %c3 : i64
      %s = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p = func.call @tf_str(%buf, %cap, %pos, %s, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %p : i64
    }
    case 65 {
      // %A
      %wd = func.call @tf_field(%tm, %c5) : (!llvm.ptr, i64) -> i64
      %t = llvm.mlir.addressof @tf_wday_full : !llvm.ptr
      %lt = llvm.mlir.addressof @tf_wday_len : !llvm.ptr
      %o = arith.muli %wd, %c10 : i64
      %s = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %lt[%wd] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l8 = llvm.load %lp : !llvm.ptr -> i8
      %l = arith.extui %l8 : i8 to i64
      %p = func.call @tf_str(%buf, %cap, %pos, %s, %l) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %p : i64
    }
    case 98 {
      // %b
      %m = func.call @tf_field(%tm, %c0) : (!llvm.ptr, i64) -> i64
      %m0 = arith.subi %m, %c1 : i64
      %t = llvm.mlir.addressof @tf_mon3 : !llvm.ptr
      %o = arith.muli %m0, %c3 : i64
      %s = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p = func.call @tf_str(%buf, %cap, %pos, %s, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %p : i64
    }
    case 66 {
      // %B
      %m = func.call @tf_field(%tm, %c0) : (!llvm.ptr, i64) -> i64
      %m0 = arith.subi %m, %c1 : i64
      %t = llvm.mlir.addressof @tf_mon_full : !llvm.ptr
      %lt = llvm.mlir.addressof @tf_mon_len : !llvm.ptr
      %o = arith.muli %m0, %c10 : i64
      %s = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %lt[%m0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l8 = llvm.load %lp : !llvm.ptr -> i8
      %l = arith.extui %l8 : i8 to i64
      %p = func.call @tf_str(%buf, %cap, %pos, %s, %l) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %p : i64
    }
    case 100 {
      // %d
      %v = func.call @tf_field(%tm, %c1) : (!llvm.ptr, i64) -> i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 101 {
      // %e
      %v = func.call @tf_field(%tm, %c1) : (!llvm.ptr, i64) -> i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w2, %c32) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 109 {
      // %m
      %v = func.call @tf_field(%tm, %c0) : (!llvm.ptr, i64) -> i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 72 {
      // %H
      %v = func.call @tf_field(%tm, %c2) : (!llvm.ptr, i64) -> i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 77 {
      // %M
      %v = func.call @tf_field(%tm, %c3) : (!llvm.ptr, i64) -> i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 83 {
      // %S
      %v = func.call @tf_field(%tm, %c4) : (!llvm.ptr, i64) -> i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 106 {
      // %j
      %v0 = func.call @tf_field(%tm, %c6) : (!llvm.ptr, i64) -> i64
      %v = arith.addi %v0, %c1 : i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w3, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 89 {
      // %Y
      %v = func.call @tf_field(%tm, %c8) : (!llvm.ptr, i64) -> i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w4, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 121 {
      // %y
      %v0 = func.call @tf_field(%tm, %c8) : (!llvm.ptr, i64) -> i64
      %c100 = arith.constant 100 : i64
      %r0 = arith.remsi %v0, %c100 : i64
      %neg = arith.cmpi slt, %r0, %c0 : i64
      %r1 = arith.addi %r0, %c100 : i64
      %v = arith.select %neg, %r1, %r0 : i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %w2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 117 {
      // %u
      %wd = func.call @tf_field(%tm, %c5) : (!llvm.ptr, i64) -> i64
      %sun = arith.cmpi eq, %wd, %c0 : i64
      %v = arith.select %sun, %c7, %wd : i64
      %p = func.call @tf_num(%buf, %cap, %pos, %v, %c1, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    case 122 {
      // %z, %:z
      %off = func.call @tf_field(%tm, %c7) : (!llvm.ptr, i64) -> i64
      %neg = arith.cmpi slt, %off, %c0 : i64
      %sign = arith.select %neg, %c45, %c43 : i64
      %noff = arith.subi %c0, %off : i64
      %a = arith.select %neg, %noff, %off : i64
      %hh = arith.divsi %a, %c3600 : i64
      %r0 = arith.remsi %a, %c3600 : i64
      %mm = arith.divsi %r0, %c60 : i64
      %p0 = func.call @tf_put(%buf, %cap, %pos, %sign) : (!llvm.ptr, i64, i64, i64) -> i64
      %p1 = func.call @tf_num(%buf, %cap, %p0, %hh, %c2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %colon = arith.cmpi eq, %flag, %c58 : i64
      %p2 = scf.if %colon -> (i64) {
        %q = func.call @tf_put(%buf, %cap, %p1, %c58) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %q : i64
      } else {
        scf.yield %p1 : i64
      }
      %p3 = func.call @tf_num(%buf, %cap, %p2, %mm, %c2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p3 : i64
    }
    case 90 {
      // %Z
      %ab = layout.addr %tm, @tm_local::@abbr : !llvm.ptr
      %n = scf.while (%k = %c0) : (i64) -> i64 {
        %q = llvm.getelementptr %ab[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %q : !llvm.ptr -> i8
        %z = arith.constant 0 : i8
        %more0 = arith.cmpi ne, %b, %z : i8
        %c16 = arith.constant 16 : i64
        %in = arith.cmpi slt, %k, %c16 : i64
        %more = arith.andi %more0, %in : i1
        scf.condition(%more) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      %p = func.call @tf_str(%buf, %cap, %pos, %ab, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %p : i64
    }
    case 70 {
      // %F
      %y = func.call @tf_field(%tm, %c8) : (!llvm.ptr, i64) -> i64
      %m = func.call @tf_field(%tm, %c0) : (!llvm.ptr, i64) -> i64
      %d = func.call @tf_field(%tm, %c1) : (!llvm.ptr, i64) -> i64
      %p0 = func.call @tf_num(%buf, %cap, %pos, %y, %c4, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %p1 = func.call @tf_put(%buf, %cap, %p0, %c45) : (!llvm.ptr, i64, i64, i64) -> i64
      %p2 = func.call @tf_num(%buf, %cap, %p1, %m, %c2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %p3 = func.call @tf_put(%buf, %cap, %p2, %c45) : (!llvm.ptr, i64, i64, i64) -> i64
      %p4 = func.call @tf_num(%buf, %cap, %p3, %d, %c2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p4 : i64
    }
    case 84 {
      // %T
      %p0 = func.call @tf_hm(%buf, %cap, %pos, %tm) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %s = func.call @tf_field(%tm, %c4) : (!llvm.ptr, i64) -> i64
      %p1 = func.call @tf_put(%buf, %cap, %p0, %c58) : (!llvm.ptr, i64, i64, i64) -> i64
      %p2 = func.call @tf_num(%buf, %cap, %p1, %s, %c2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %p2 : i64
    }
    case 82 {
      // %R
      %p0 = func.call @tf_hm(%buf, %cap, %pos, %tm) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %p0 : i64
    }
    case 37 {
      %p = func.call @tf_put(%buf, %cap, %pos, %c37) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    default {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // "HH:MM".
  func.func private @tf_hm(%buf: !llvm.ptr, %cap: i64, %pos: i64, %tm: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c48 = arith.constant 48 : i64
    %c58 = arith.constant 58 : i64
    %h = func.call @tf_field(%tm, %c2) : (!llvm.ptr, i64) -> i64
    %m = func.call @tf_field(%tm, %c3) : (!llvm.ptr, i64) -> i64
    %p0 = func.call @tf_num(%buf, %cap, %pos, %h, %c2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %p1 = func.call @tf_put(%buf, %cap, %p0, %c58) : (!llvm.ptr, i64, i64, i64) -> i64
    %p2 = func.call @tf_num(%buf, %cap, %p1, %m, %c2, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %p2 : i64
  }

  func.func @time_fmt(%buf: !llvm.ptr, %cap: i64, %pat: !llvm.ptr, %tm: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c37 = arith.constant 37 : i64
    %c45 = arith.constant 45 : i64
    %c58 = arith.constant 58 : i64
    %cm1 = arith.constant -1 : i64
    %enospc = arith.constant -28 : i64
    %einval = arith.constant -22 : i64
    %false = arith.constant false
    // (pattern index, output position, bad conversion)
    %w:3 = scf.while (%i = %c0, %pos = %c0, %bad = %false) : (i64, i64, i1) -> (i64, i64, i1) {
      %q = llvm.getelementptr %pat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %z = arith.constant 0 : i8
      %more = arith.cmpi ne, %b, %z : i8
      %t = arith.constant true
      %ok = arith.xori %bad, %t : i1
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %pos, %bad : i64, i64, i1
    } do {
    ^bb0(%i: i64, %pos: i64, %bad: i1):
      %q = llvm.getelementptr %pat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %q : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %pct = arith.cmpi eq, %b, %c37 : i64
      %r:3 = scf.if %pct -> (i64, i64, i1) {
        %i1 = arith.addi %i, %c1 : i64
        %q1 = llvm.getelementptr %pat[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %f8 = llvm.load %q1 : !llvm.ptr -> i8
        %f = arith.extui %f8 : i8 to i64
        %isdash = arith.cmpi eq, %f, %c45 : i64
        %iscolon = arith.cmpi eq, %f, %c58 : i64
        %isflag = arith.ori %isdash, %iscolon : i1
        %flag = arith.select %isflag, %f, %c0 : i64
        %i2 = arith.addi %i1, %c1 : i64
        %ci = arith.select %isflag, %i2, %i1 : i64
        %q2 = llvm.getelementptr %pat[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c8 = llvm.load %q2 : !llvm.ptr -> i8
        %c = arith.extui %c8 : i8 to i64
        // ':' only before z.
        %cz = arith.constant 122 : i64
        %isz = arith.cmpi eq, %c, %cz : i64
        %t = arith.constant true
        %notz = arith.xori %isz, %t : i1
        %colonbad = arith.andi %iscolon, %notz : i1
        %np = func.call @tf_conv(%buf, %cap, %pos, %c, %flag, %tm) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
        %unknown = arith.cmpi slt, %np, %c0 : i64
        %nbad = arith.ori %unknown, %colonbad : i1
        // A bad conversion stops at it (at the NUL when the pattern ended).
        %ci1 = arith.addi %ci, %c1 : i64
        %next = arith.select %nbad, %ci, %ci1 : i64
        scf.yield %next, %np, %nbad : i64, i64, i1
      } else {
        %np = func.call @tf_put(%buf, %cap, %pos, %b) : (!llvm.ptr, i64, i64, i64) -> i64
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %np, %false : i64, i64, i1
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i1
    }
    %haveCap = arith.cmpi sgt, %cap, %c0 : i64
    scf.if %haveCap {
      %capm1 = arith.subi %cap, %c1 : i64
      %pp = arith.maxsi %w#1, %c0 : i64
      %e = arith.minsi %pp, %capm1 : i64
      %q = llvm.getelementptr %buf[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z = arith.constant 0 : i8
      llvm.store %z, %q : i8, !llvm.ptr
    }
    %fits = arith.cmpi slt, %w#1, %cap : i64
    %len = arith.select %fits, %w#1, %enospc : i64
    %res = arith.select %w#2, %einval, %len : i64
    return %res : i64
  }
}
