// Local time from a POSIX TZ string (POSIX.1-2024 XBD 8.3 "TZ", the
// second format, with its 0..167 hour transition times; RFC 9636 §3.3.1,
// the TZif footer's extensions: signed transition hours -167..167 and
// all-year DST "EST5EDT,0/0,J365/25"; the same grammar tzcode's
// localtime.c parses).  The zone comes from the boot argument tz=
// (core/cmdline.mlir), e.g. tz=PST8PDT,M3.2.0,M11.1.0 or
// tz=CET-1CEST,M3.5.0,M10.5.0/3; without it the clock is UTC.
//
//   std offset [dst [offset] [,start[/time],end[/time]]]
//   std, dst   3..15 letters, or <...> with 3..15 letters, digits, + and -
//   offset     [+|-]hh[:mm[:ss]], hh 0..24: the value added to local time
//              to get UTC (west positive); dst defaults to std - 1 hour
//   start/end  Jn (1..365, February 29 never counted), n (0..365, leap
//              days counted) or Mm.w.d (weekday d, 0 = Sunday, of week w
//              1..5 of month m, 5 = the last one)
//   time       [+|-]hh[:mm[:ss]], hh 0..167, default 02:00:00: local time
//              of the change (start in standard time, end in DST)
// A dst without rules uses ",M3.2.0,M11.1.0" (tzcode's TZDEFRULESTRING,
// the US rules since 2007).  The ":characters" form and IANA zone names
// (no zone database in the guest) are -EINVAL.
//
// API:
//   tz_parse(str, len, out) -> 0 | -EINVAL     out: @tz (layout/time.mlir)
//   tz_utc(out)                    UTC (offset 0, no DST, "UTC")
//   tz_boot(out) -> 0 | -EINVAL   the boot argument tz= (tz_utc when absent)
//   tz_local(tz, unix_s, out) -> 0 | -EINVAL (|unix_s| > 2^55)
//       out: @tm_local: civil date and time at unix_s in zone tz, weekday,
//       day of year, the UTC offset in effect, whether DST applies, the
//       abbreviation.  The DST state is that of the latest transition at
//       or before unix_s among the rules of the four years around it (so
//       rules that wrap the new year, negative or > 24 h times and
//       southern-hemisphere zones need no special case); a DST start and
//       an end at the same instant leave DST in effect (all-year DST).
// Calendar arithmetic: lib/time/civil.mlir (Hinnant).  Costs: tz_parse
// O(len); tz_local O(1) (8 transition instants).  Measured (host build,
// -O2, loaded host, 2026-12-19): tz_parse of the CET rule 93 ns, tz_local
// 0.44 us.  Pure apart from tz_boot,
// which reads the immutable boot command line.
module {
  func.func private @days_from_civil(i64, i64, i64) -> i64
  func.func private @civil_from_days(i64) -> i64
  func.func private @weekday_from_days(i64) -> i64
  func.func private @days_in_month(i64, i64) -> i64
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr

  llvm.mlir.global internal constant @tz_default_rules(",M3.2.0,M11.1.0") {alignment = 1 : i64}
  llvm.mlir.global internal constant @tz_key("tz") {alignment = 1 : i64}

  // Byte i of s, or -1 at or past the end.
  func.func private @tz_ch(%s: !llvm.ptr, %len: i64, %i: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %in = arith.cmpi slt, %i, %len : i64
    %r = scf.if %in -> (i64) {
      %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func private @tz_is_digit(%c: i64) -> i1 {
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %a = arith.cmpi sge, %c, %c48 : i64
    %b = arith.cmpi sle, %c, %c57 : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func private @tz_is_alpha(%c: i64) -> i1 {
    %c32 = arith.constant 32 : i64
    %ca = arith.constant 97 : i64
    %cz = arith.constant 122 : i64
    %l = arith.ori %c, %c32 : i64
    %a = arith.cmpi sge, %l, %ca : i64
    %b = arith.cmpi sle, %l, %cz : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // Decimal digits at i (at least one), value <= max: (end, value), end
  // -1 otherwise.
  func.func private @tz_num(%s: !llvm.ptr, %len: i64, %i: i64, %max: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %cm1 = arith.constant -1 : i64
    %lim = arith.addi %max, %c1 : i64
    %w:2 = scf.while (%j = %i, %v = %c0) : (i64, i64) -> (i64, i64) {
      %c = func.call @tz_ch(%s, %len, %j) : (!llvm.ptr, i64, i64) -> i64
      %d = func.call @tz_is_digit(%c) : (i64) -> i1
      scf.condition(%d) %j, %v : i64, i64
    } do {
    ^bb0(%j: i64, %v: i64):
      %c = func.call @tz_ch(%s, %len, %j) : (!llvm.ptr, i64, i64) -> i64
      %dv = arith.subi %c, %c48 : i64
      %v10 = arith.muli %v, %c10 : i64
      %v1 = arith.addi %v10, %dv : i64
      %v2 = arith.minsi %v1, %lim : i64
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1, %v2 : i64, i64
    }
    %none = arith.cmpi eq, %w#0, %i : i64
    %big = arith.cmpi sgt, %w#1, %max : i64
    %bad = arith.ori %none, %big : i1
    %e = arith.select %bad, %cm1, %w#0 : i64
    return %e, %w#1 : i64, i64
  }

  // [+|-]hh[:mm[:ss]] at i, hh 0..hmax: (end | -1, signed seconds).
  func.func private @tz_hms(%s: !llvm.ptr, %len: i64, %i: i64, %hmax: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c43 = arith.constant 43 : i64
    %c45 = arith.constant 45 : i64
    %c58 = arith.constant 58 : i64
    %c59 = arith.constant 59 : i64
    %c60 = arith.constant 60 : i64
    %c3600 = arith.constant 3600 : i64
    %cm1 = arith.constant -1 : i64
    %c = func.call @tz_ch(%s, %len, %i) : (!llvm.ptr, i64, i64) -> i64
    %neg = arith.cmpi eq, %c, %c45 : i64
    %plus = arith.cmpi eq, %c, %c43 : i64
    %signed = arith.ori %neg, %plus : i1
    %i1 = arith.addi %i, %c1 : i64
    %j = arith.select %signed, %i1, %i : i64
    %h:2 = func.call @tz_num(%s, %len, %j, %hmax) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %hok = arith.cmpi sge, %h#0, %c0 : i64
    %hs = arith.muli %h#1, %c3600 : i64
    // Optional :mm, then optional :ss; (end, seconds).
    %m:2 = scf.if %hok -> (i64, i64) {
      %c2 = func.call @tz_ch(%s, %len, %h#0) : (!llvm.ptr, i64, i64) -> i64
      %colon = arith.cmpi eq, %c2, %c58 : i64
      %r:2 = scf.if %colon -> (i64, i64) {
        %p = arith.addi %h#0, %c1 : i64
        %mm:2 = func.call @tz_num(%s, %len, %p, %c59) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %mok = arith.cmpi sge, %mm#0, %c0 : i64
        %r2:2 = scf.if %mok -> (i64, i64) {
          %ms = arith.muli %mm#1, %c60 : i64
          %t = arith.addi %hs, %ms : i64
          %c3 = func.call @tz_ch(%s, %len, %mm#0) : (!llvm.ptr, i64, i64) -> i64
          %colon2 = arith.cmpi eq, %c3, %c58 : i64
          %r3:2 = scf.if %colon2 -> (i64, i64) {
            %p2 = arith.addi %mm#0, %c1 : i64
            %ss:2 = func.call @tz_num(%s, %len, %p2, %c59) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
            %t2 = arith.addi %t, %ss#1 : i64
            scf.yield %ss#0, %t2 : i64, i64
          } else {
            scf.yield %mm#0, %t : i64, i64
          }
          scf.yield %r3#0, %r3#1 : i64, i64
        } else {
          scf.yield %cm1, %c0 : i64, i64
        }
        scf.yield %r2#0, %r2#1 : i64, i64
      } else {
        scf.yield %h#0, %hs : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    } else {
      scf.yield %cm1, %c0 : i64, i64
    }
    %nv = arith.subi %c0, %m#1 : i64
    %v = arith.select %neg, %nv, %m#1 : i64
    return %m#0, %v : i64, i64
  }

  // A zone abbreviation at i into dst (16 bytes, NUL-terminated): end or
  // -1.
  func.func private @tz_name(%s: !llvm.ptr, %len: i64, %i: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c43 = arith.constant 43 : i64
    %c45 = arith.constant 45 : i64
    %c60 = arith.constant 60 : i64
    %c62 = arith.constant 62 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %max = layout.constant @TZ_NAME_MAX
    %c = func.call @tz_ch(%s, %len, %i) : (!llvm.ptr, i64, i64) -> i64
    %quoted = arith.cmpi eq, %c, %c60 : i64
    %i1 = arith.addi %i, %c1 : i64
    %start = arith.select %quoted, %i1, %i : i64
    // (position, length)
    %w:2 = scf.while (%j = %start, %n = %c0) : (i64, i64) -> (i64, i64) {
      %x = func.call @tz_ch(%s, %len, %j) : (!llvm.ptr, i64, i64) -> i64
      %al = func.call @tz_is_alpha(%x) : (i64) -> i1
      %dg = func.call @tz_is_digit(%x) : (i64) -> i1
      %pl = arith.cmpi eq, %x, %c43 : i64
      %mi = arith.cmpi eq, %x, %c45 : i64
      %q0 = arith.ori %al, %dg : i1
      %q1 = arith.ori %q0, %pl : i1
      %q2 = arith.ori %q1, %mi : i1
      %ok = arith.select %quoted, %q2, %al : i1
      scf.condition(%ok) %j, %n : i64, i64
    } do {
    ^bb0(%j: i64, %n: i64):
      %room = arith.cmpi slt, %n, %max : i64
      scf.if %room {
        %x = func.call @tz_ch(%s, %len, %j) : (!llvm.ptr, i64, i64) -> i64
        %b = arith.trunci %x : i64 to i8
        %q = llvm.getelementptr %dst[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %q : i8, !llvm.ptr
      }
      %j1 = arith.addi %j, %c1 : i64
      %n1 = arith.addi %n, %c1 : i64
      scf.yield %j1, %n1 : i64, i64
    }
    %lo = arith.cmpi sge, %w#1, %c3 : i64
    %hi = arith.cmpi sle, %w#1, %max : i64
    %lenok = arith.andi %lo, %hi : i1
    %e = func.call @tz_ch(%s, %len, %w#0) : (!llvm.ptr, i64, i64) -> i64
    %closed = arith.cmpi eq, %e, %c62 : i64
    %qend = arith.addi %w#0, %c1 : i64
    %end = arith.select %quoted, %qend, %w#0 : i64
    %t = arith.constant true
    %nq = arith.xori %quoted, %t : i1
    %closeok = arith.ori %nq, %closed : i1
    %good = arith.andi %lenok, %closeok : i1
    %r = arith.select %good, %end, %cm1 : i64
    scf.if %good {
      %z = arith.constant 0 : i8
      %q = llvm.getelementptr %dst[%w#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z, %q : i8, !llvm.ptr
    }
    return %r : i64
  }

  // start or end date [/time] at i into rule r: end or -1.
  func.func private @tz_date(%s: !llvm.ptr, %len: i64, %i: i64, %r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c46 = arith.constant 46 : i64
    %c47 = arith.constant 47 : i64
    %c74 = arith.constant 74 : i64
    %c77 = arith.constant 77 : i64
    %c365 = arith.constant 365 : i64
    %c7200 = arith.constant 7200 : i64
    %cm1 = arith.constant -1 : i64
    %hmax = layout.constant @TZ_RULE_HOUR_MAX
    %kj1 = layout.constant @TZ_RULE_JULIAN1
    %kj0 = layout.constant @TZ_RULE_JULIAN0
    %km = layout.constant @TZ_RULE_MONTH
    %c = func.call @tz_ch(%s, %len, %i) : (!llvm.ptr, i64, i64) -> i64
    %isj = arith.cmpi eq, %c, %c74 : i64
    %ism = arith.cmpi eq, %c, %c77 : i64
    %i1 = arith.addi %i, %c1 : i64
    // (end, kind, day, week, month)
    %d:5 = scf.if %isj -> (i64, i64, i64, i64, i64) {
      %n:2 = func.call @tz_num(%s, %len, %i1, %c365) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %zero = arith.cmpi eq, %n#1, %c0 : i64
      %e = arith.select %zero, %cm1, %n#0 : i64
      scf.yield %e, %kj1, %n#1, %c0, %c0 : i64, i64, i64, i64, i64
    } else {
      %r2:5 = scf.if %ism -> (i64, i64, i64, i64, i64) {
        %m:2 = func.call @tz_num(%s, %len, %i1, %c12) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %c2 = func.call @tz_ch(%s, %len, %m#0) : (!llvm.ptr, i64, i64) -> i64
        %dot1 = arith.cmpi eq, %c2, %c46 : i64
        %mok0 = arith.cmpi sge, %m#0, %c0 : i64
        %mpos = arith.cmpi sgt, %m#1, %c0 : i64
        %mok1 = arith.andi %mok0, %mpos : i1
        %mok = arith.andi %mok1, %dot1 : i1
        %r3:5 = scf.if %mok -> (i64, i64, i64, i64, i64) {
          %p = arith.addi %m#0, %c1 : i64
          %w:2 = func.call @tz_num(%s, %len, %p, %c5) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
          %c3 = func.call @tz_ch(%s, %len, %w#0) : (!llvm.ptr, i64, i64) -> i64
          %dot2 = arith.cmpi eq, %c3, %c46 : i64
          %wok0 = arith.cmpi sge, %w#0, %c0 : i64
          %wpos = arith.cmpi sgt, %w#1, %c0 : i64
          %wok1 = arith.andi %wok0, %wpos : i1
          %wok = arith.andi %wok1, %dot2 : i1
          %r4:5 = scf.if %wok -> (i64, i64, i64, i64, i64) {
            %p2 = arith.addi %w#0, %c1 : i64
            %dd:2 = func.call @tz_num(%s, %len, %p2, %c6) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
            scf.yield %dd#0, %km, %dd#1, %w#1, %m#1 : i64, i64, i64, i64, i64
          } else {
            scf.yield %cm1, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64
          }
          scf.yield %r4#0, %r4#1, %r4#2, %r4#3, %r4#4 : i64, i64, i64, i64, i64
        } else {
          scf.yield %cm1, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64
        }
        scf.yield %r3#0, %r3#1, %r3#2, %r3#3, %r3#4 : i64, i64, i64, i64, i64
      } else {
        %n:2 = func.call @tz_num(%s, %len, %i, %c365) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        scf.yield %n#0, %kj0, %n#1, %c0, %c0 : i64, i64, i64, i64, i64
      }
      scf.yield %r2#0, %r2#1, %r2#2, %r2#3, %r2#4 : i64, i64, i64, i64, i64
    }
    %dok = arith.cmpi sge, %d#0, %c0 : i64
    // Optional /time.
    %t:2 = scf.if %dok -> (i64, i64) {
      %c4 = func.call @tz_ch(%s, %len, %d#0) : (!llvm.ptr, i64, i64) -> i64
      %slash = arith.cmpi eq, %c4, %c47 : i64
      %r5:2 = scf.if %slash -> (i64, i64) {
        %p = arith.addi %d#0, %c1 : i64
        %h:2 = func.call @tz_hms(%s, %len, %p, %hmax) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        scf.yield %h#0, %h#1 : i64, i64
      } else {
        scf.yield %d#0, %c7200 : i64, i64
      }
      scf.yield %r5#0, %r5#1 : i64, i64
    } else {
      scf.yield %cm1, %c0 : i64, i64
    }
    %k3 = arith.trunci %d#1 : i64 to i32
    %d3 = arith.trunci %d#2 : i64 to i32
    %w3 = arith.trunci %d#3 : i64 to i32
    %m3 = arith.trunci %d#4 : i64 to i32
    %t3 = arith.trunci %t#1 : i64 to i32
    layout.store %k3, %r, @tz_rule::@kind : i32, !llvm.ptr
    layout.store %d3, %r, @tz_rule::@day : i32, !llvm.ptr
    layout.store %w3, %r, @tz_rule::@week : i32, !llvm.ptr
    layout.store %m3, %r, @tz_rule::@month : i32, !llvm.ptr
    layout.store %t3, %r, @tz_rule::@time : i32, !llvm.ptr
    return %t#0 : i64
  }

  // ",start[/time],end[/time]" from i to exactly len: 0 or -1.
  func.func private @tz_rules(%s: !llvm.ptr, %len: i64, %i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c44 = arith.constant 44 : i64
    %cm1 = arith.constant -1 : i64
    %start = layout.addr %out, @tz::@start : !llvm.ptr
    %end = layout.addr %out, @tz::@end : !llvm.ptr
    %c = func.call @tz_ch(%s, %len, %i) : (!llvm.ptr, i64, i64) -> i64
    %comma = arith.cmpi eq, %c, %c44 : i64
    cf.cond_br %comma, ^first, ^bad
  ^first:
    %i1 = arith.addi %i, %c1 : i64
    %p = func.call @tz_date(%s, %len, %i1, %start) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %c2 = func.call @tz_ch(%s, %len, %p) : (!llvm.ptr, i64, i64) -> i64
    %pok = arith.cmpi sge, %p, %c0 : i64
    %comma2 = arith.cmpi eq, %c2, %c44 : i64
    %go = arith.andi %pok, %comma2 : i1
    cf.cond_br %go, ^second, ^bad
  ^second:
    %p1 = arith.addi %p, %c1 : i64
    %q = func.call @tz_date(%s, %len, %p1, %end) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %done = arith.cmpi eq, %q, %len : i64
    %r = arith.select %done, %c0, %cm1 : i64
    return %r : i64
  ^bad:
    return %cm1 : i64
  }

  func.func @tz_parse(%s: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c44 = arith.constant 44 : i64
    %c3600 = arith.constant 3600 : i64
    %einval = arith.constant -22 : i64
    %z8 = arith.constant 0 : i8
    %hmax = layout.constant @TZ_HOUR_MAX
    %sz = layout.size @tz
    scf.for %k = %c0 to %sz step %c1 : i64 {
      %q = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z8, %q : i8, !llvm.ptr
    }
    %sn = layout.addr %out, @tz::@std_name : !llvm.ptr
    %dn = layout.addr %out, @tz::@dst_name : !llvm.ptr
    %p0 = func.call @tz_name(%s, %len, %c0, %sn) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok0 = arith.cmpi sge, %p0, %c0 : i64
    cf.cond_br %ok0, ^off, ^bad
  ^off:
    %o:2 = func.call @tz_hms(%s, %len, %p0, %hmax) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %ok1 = arith.cmpi sge, %o#0, %c0 : i64
    %stdoff = arith.subi %c0, %o#1 : i64
    %so3 = arith.trunci %stdoff : i64 to i32
    layout.store %so3, %out, @tz::@std_off : i32, !llvm.ptr
    layout.store %so3, %out, @tz::@dst_off : i32, !llvm.ptr
    cf.cond_br %ok1, ^more, ^bad
  ^more:
    %end = arith.cmpi eq, %o#0, %len : i64
    cf.cond_br %end, ^good, ^dst
  ^dst:
    %p1 = func.call @tz_name(%s, %len, %o#0, %dn) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok2 = arith.cmpi sge, %p1, %c0 : i64
    cf.cond_br %ok2, ^dstoff, ^bad
  ^dstoff:
    %c = func.call @tz_ch(%s, %len, %p1) : (!llvm.ptr, i64, i64) -> i64
    %atend = arith.cmpi eq, %p1, %len : i64
    %comma = arith.cmpi eq, %c, %c44 : i64
    %noff = arith.ori %atend, %comma : i1
    %one = arith.constant 1 : i32
    %d0 = arith.addi %stdoff, %c3600 : i64
    cf.cond_br %noff, ^rules(%p1, %d0 : i64, i64), ^dsthms
  ^dsthms:
    %h:2 = func.call @tz_hms(%s, %len, %p1, %hmax) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %ok3 = arith.cmpi sge, %h#0, %c0 : i64
    %d1 = arith.subi %c0, %h#1 : i64
    cf.cond_br %ok3, ^rules(%h#0, %d1 : i64, i64), ^bad
  ^rules(%p2: i64, %doff: i64):
    %do3 = arith.trunci %doff : i64 to i32
    layout.store %do3, %out, @tz::@dst_off : i32, !llvm.ptr
    layout.store %one, %out, @tz::@has_dst : i32, !llvm.ptr
    %none = arith.cmpi eq, %p2, %len : i64
    %r = scf.if %none -> (i64) {
      %dr = llvm.mlir.addressof @tz_default_rules : !llvm.ptr
      %v = func.call @tz_rules(%dr, %c15, %c0, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %v = func.call @tz_rules(%s, %len, %p2, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    %rok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %rok, ^good, ^bad
  ^good:
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @tz_utc(%out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %sz = layout.size @tz
    scf.for %k = %c0 to %sz step %c1 : i64 {
      %q = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z8, %q : i8, !llvm.ptr
    }
    %sn = layout.addr %out, @tz::@std_name : !llvm.ptr
    %u = arith.constant 85 : i8
    %t = arith.constant 84 : i8
    %c = arith.constant 67 : i8
    %s1 = llvm.getelementptr %sn[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %s2 = llvm.getelementptr %sn[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %u, %sn : i8, !llvm.ptr
    llvm.store %t, %s1 : i8, !llvm.ptr
    llvm.store %c, %s2 : i8, !llvm.ptr
    return
  }

  func.func @tz_boot(%out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %key = llvm.mlir.addressof @tz_key : !llvm.ptr
    %v = llvm.call @boot_arg(%key, %c2, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %absent = llvm.icmp "eq" %v, %null : !llvm.ptr
    %r = scf.if %absent -> (i64) {
      func.call @tz_utc(%out) : (!llvm.ptr) -> ()
      %c0 = arith.constant 0 : i64
      scf.yield %c0 : i64
    } else {
      %n = llvm.load %lp : !llvm.ptr -> i64
      %x = func.call @tz_parse(%v, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // floor(a / b), b > 0.
  func.func private @tz_floordiv(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %q = arith.divsi %a, %b : i64
    %r = arith.remsi %a, %b : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %q1 = arith.subi %q, %c1 : i64
    %f = arith.select %neg, %q1, %q : i64
    return %f : i64
  }

  // Seconds since the epoch of rule r's date and time in year y, read as
  // UTC (the caller subtracts the offset the time is given in).
  func.func private @tz_when(%r: !llvm.ptr, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c29 = arith.constant 29 : i64
    %c60 = arith.constant 60 : i64
    %c86400 = arith.constant 86400 : i64
    %kj1 = layout.constant @TZ_RULE_JULIAN1
    %kj0 = layout.constant @TZ_RULE_JULIAN0
    %k3 = layout.load %r, @tz_rule::@kind : !llvm.ptr -> i32
    %d3 = layout.load %r, @tz_rule::@day : !llvm.ptr -> i32
    %w3 = layout.load %r, @tz_rule::@week : !llvm.ptr -> i32
    %m3 = layout.load %r, @tz_rule::@month : !llvm.ptr -> i32
    %t3 = layout.load %r, @tz_rule::@time : !llvm.ptr -> i32
    %kind = arith.extsi %k3 : i32 to i64
    %day = arith.extsi %d3 : i32 to i64
    %week = arith.extsi %w3 : i32 to i64
    %month = arith.extsi %m3 : i32 to i64
    %time = arith.extsi %t3 : i32 to i64
    %jan1 = func.call @days_from_civil(%y, %c1, %c1) : (i64, i64, i64) -> i64
    %isj1 = arith.cmpi eq, %kind, %kj1 : i64
    %isj0 = arith.cmpi eq, %kind, %kj0 : i64
    %days = scf.if %isj1 -> (i64) {
      %feb = func.call @days_in_month(%y, %c2) : (i64, i64) -> i64
      %leap = arith.cmpi eq, %feb, %c29 : i64
      %late = arith.cmpi sge, %day, %c60 : i64
      %skip = arith.andi %leap, %late : i1
      %sv = arith.extui %skip : i1 to i64
      %a = arith.addi %jan1, %day : i64
      %b = arith.subi %a, %c1 : i64
      %v = arith.addi %b, %sv : i64
      scf.yield %v : i64
    } else {
      %r2 = scf.if %isj0 -> (i64) {
        %v = arith.addi %jan1, %day : i64
        scf.yield %v : i64
      } else {
        %first = func.call @days_from_civil(%y, %month, %c1) : (i64, i64, i64) -> i64
        %wd = func.call @weekday_from_days(%first) : (i64) -> i64
        %x0 = arith.subi %day, %wd : i64
        %x1 = arith.addi %x0, %c7 : i64
        %delta = arith.remsi %x1, %c7 : i64
        %wm1 = arith.subi %week, %c1 : i64
        %w7 = arith.muli %wm1, %c7 : i64
        %dd0 = arith.addi %delta, %w7 : i64
        %dd = arith.addi %dd0, %c1 : i64
        %dim = func.call @days_in_month(%y, %month) : (i64, i64) -> i64
        %over = arith.cmpi sgt, %dd, %dim : i64
        %dd7 = arith.subi %dd, %c7 : i64
        %dday = arith.select %over, %dd7, %dd : i64
        %v0 = arith.addi %first, %dday : i64
        %v = arith.subi %v0, %c1 : i64
        scf.yield %v : i64
      }
      scf.yield %r2 : i64
    }
    %s = arith.muli %days, %c86400 : i64
    %r3 = arith.addi %s, %time : i64
    return %r3 : i64
  }

  func.func @tz_local(%tz: !llvm.ptr, %t: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c60 = arith.constant 60 : i64
    %c255 = arith.constant 255 : i64
    %c3600 = arith.constant 3600 : i64
    %c86400 = arith.constant 86400 : i64
    %einval = arith.constant -22 : i64
    %min = arith.constant -9223372036854775808 : i64
    %lim = arith.constant 36028797018963968 : i64
    %nlim = arith.subi %c0, %lim : i64
    %b0 = arith.cmpi sgt, %t, %lim : i64
    %b1 = arith.cmpi slt, %t, %nlim : i64
    %bad = arith.ori %b0, %b1 : i1
    %res = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %so3 = layout.load %tz, @tz::@std_off : !llvm.ptr -> i32
      %do3 = layout.load %tz, @tz::@dst_off : !llvm.ptr -> i32
      %hd3 = layout.load %tz, @tz::@has_dst : !llvm.ptr -> i32
      %so = arith.extsi %so3 : i32 to i64
      %do = arith.extsi %do3 : i32 to i64
      %z3 = arith.constant 0 : i32
      %has = arith.cmpi ne, %hd3, %z3 : i32
      %dst = scf.if %has -> (i1) {
        %ls = arith.addi %t, %so : i64
        %ld = func.call @tz_floordiv(%ls, %c86400) : (i64, i64) -> i64
        %pk = func.call @civil_from_days(%ld) : (i64) -> i64
        %y = arith.shrsi %pk, %c16 : i64
        %y0 = arith.subi %y, %c2 : i64
        %y1 = arith.addi %y, %c2 : i64
        %sr = layout.addr %tz, @tz::@start : !llvm.ptr
        %er = layout.addr %tz, @tz::@end : !llvm.ptr
        %false = arith.constant false
        %st:2 = scf.for %yy = %y0 to %y1 step %c1 iter_args(%best = %min, %on = %false) -> (i64, i1) : i64 {
          %s0 = func.call @tz_when(%sr, %yy) : (!llvm.ptr, i64) -> i64
          %e0 = func.call @tz_when(%er, %yy) : (!llvm.ptr, i64) -> i64
          %s = arith.subi %s0, %so : i64
          %e = arith.subi %e0, %do : i64
          %ein = arith.cmpi sle, %e, %t : i64
          %egt = arith.cmpi sgt, %e, %best : i64
          %etake = arith.andi %ein, %egt : i1
          %b1v = arith.select %etake, %e, %best : i64
          %f = arith.constant false
          %on1 = arith.select %etake, %f, %on : i1
          %sin = arith.cmpi sle, %s, %t : i64
          %sge = arith.cmpi sge, %s, %b1v : i64
          %stake = arith.andi %sin, %sge : i1
          %b2v = arith.select %stake, %s, %b1v : i64
          %tr = arith.constant true
          %on2 = arith.select %stake, %tr, %on1 : i1
          scf.yield %b2v, %on2 : i64, i1
        }
        scf.yield %st#1 : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %off = arith.select %dst, %do, %so : i64
      %local = arith.addi %t, %off : i64
      %days = func.call @tz_floordiv(%local, %c86400) : (i64, i64) -> i64
      %dsec = arith.muli %days, %c86400 : i64
      %sod = arith.subi %local, %dsec : i64
      %pk = func.call @civil_from_days(%days) : (i64) -> i64
      %y = arith.shrsi %pk, %c16 : i64
      %m0 = arith.shrui %pk, %c8 : i64
      %m = arith.andi %m0, %c255 : i64
      %d = arith.andi %pk, %c255 : i64
      %hh = arith.divsi %sod, %c3600 : i64
      %rem = arith.remsi %sod, %c3600 : i64
      %mm = arith.divsi %rem, %c60 : i64
      %ss = arith.remsi %rem, %c60 : i64
      %wd = func.call @weekday_from_days(%days) : (i64) -> i64
      %jan1 = func.call @days_from_civil(%y, %c1, %c1) : (i64, i64, i64) -> i64
      %yd = arith.subi %days, %jan1 : i64
      layout.store %y, %out, @tm_local::@year : i64, !llvm.ptr
      %m3 = arith.trunci %m : i64 to i32
      %d3 = arith.trunci %d : i64 to i32
      %h3 = arith.trunci %hh : i64 to i32
      %mi3 = arith.trunci %mm : i64 to i32
      %s3 = arith.trunci %ss : i64 to i32
      %w3 = arith.trunci %wd : i64 to i32
      %yd3 = arith.trunci %yd : i64 to i32
      %o3 = arith.trunci %off : i64 to i32
      %isd = arith.extui %dst : i1 to i32
      layout.store %m3, %out, @tm_local::@month : i32, !llvm.ptr
      layout.store %d3, %out, @tm_local::@day : i32, !llvm.ptr
      layout.store %h3, %out, @tm_local::@hour : i32, !llvm.ptr
      layout.store %mi3, %out, @tm_local::@minute : i32, !llvm.ptr
      layout.store %s3, %out, @tm_local::@second : i32, !llvm.ptr
      layout.store %w3, %out, @tm_local::@wday : i32, !llvm.ptr
      layout.store %yd3, %out, @tm_local::@yday : i32, !llvm.ptr
      layout.store %o3, %out, @tm_local::@utc_off : i32, !llvm.ptr
      layout.store %isd, %out, @tm_local::@is_dst : i32, !llvm.ptr
      %sn = layout.addr %tz, @tz::@std_name : !llvm.ptr
      %dn = layout.addr %tz, @tz::@dst_name : !llvm.ptr
      %src = arith.select %dst, %dn, %sn : !llvm.ptr
      %ab = layout.addr %out, @tm_local::@abbr : !llvm.ptr
      scf.for %k = %c0 to %c16 step %c1 : i64 {
        %p = llvm.getelementptr %src[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %q = llvm.getelementptr %ab[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %q : i8, !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    return %res : i64
  }
}
