// Parse ASN.1 UTCTime and GeneralizedTime values as restricted by DER
// (ITU-T X.690 sec. 11.7-11.8; RFC 5280 sec. 4.1.2.5) into broken-down UTC
// time plus Unix seconds.  Days are converted with H. Hinnant's
// days_from_civil algorithm ("chrono-Compatible Low-Level Date
// Algorithms", 2013; lib/time/civil.mlir).
//
// Output: out[7] i64 = { year, month, day, hour, minute, second,
//                        seconds since 1970-01-01T00:00:00Z }
//
// API:
//   der_utctime_parse(s, n, out) -> i64
//       "YYMMDDHHMMSSZ" (n = 13; DER requires the seconds, X.690 sec.
//       11.8.2, RFC 5280 sec. 4.1.2.5.1); YY >= 50 means 19YY, else 20YY.
//       Returns 7, or -1 on a bad length, missing 'Z', non-digit, or field
//       out of range.
//   der_gentime_parse(s, n, out) -> i64
//       "YYYYMMDDHHMMSSZ" (n = 15) only; year >= 1.  Returns 7 or -1.
//
// Leap seconds.  UTC labels an inserted leap second 23:59:60 (ITU-R
// TF.460-6 sec. 2.2; RFC 3339 sec. 5.7 allows second 60 in timestamps;
// X.680 GeneralizedTime/UTCTime inherit the ISO 8601 time of day, whose
// seconds run to 60).  Second 60 is accepted only at an actual leap second:
// 23:59:60 on a day after which the IERS inserted one, per the IERS
// leap-second list @uc_leap below (the NTP-epoch first column of
// Leap_Second.list / leap-seconds.list, https://hpiers.obspm.fr/iers/bul/
// bulc/ntp/leap-seconds.list, updated through IERS Bulletin C 72, July
// 2026, file expiry 28 June 2027 = NTP 4023129600; no leap second has been
// inserted since 2016-12-31).  Every other second 60, including one on a
// date the list does not cover yet, is rejected: it cannot be shown to be
// a leap second.  POSIX time has no value for the inserted second (POSIX
// XBD sec. 4.16: every day is 86400 s), so out[6] of 23:59:60 is the Unix
// time of the following 00:00:00 -- the instant the leap second ends;
// timestamps stay monotone and an X.509 notAfter of 23:59:60 is still
// valid during the leap second.  out[5] keeps 60.
//
// Not supported (not DER): fractional seconds, time-zone offsets.  The
// day must exist in its month (Gregorian leap years), so e.g. Feb 29 2023
// or Apr 31 is rejected rather than normalised into the next month.
// Complexity: O(1) (the leap test scans the 27-entry table).
module {
  func.func private @days_from_civil(i64, i64, i64) -> i64
  // IERS leap-second list: NTP seconds (since 1900-01-01) of each 00:00:00
  // UTC that follows an inserted leap second (the 1972-01-01 line of the
  // list, the initial TAI - UTC = 10 s, is not a leap second).
  llvm.mlir.global internal constant @uc_leap(dense<[2287785600, 2303683200, 2335219200, 2366755200, 2398291200, 2429913600, 2461449600, 2492985600, 2524521600, 2571782400, 2603318400, 2634854400, 2698012800, 2776982400, 2840140800, 2871676800, 2918937600, 2950473600, 2982009600, 3029443200, 3076704000, 3124137600, 3345062400, 3439756800, 3550089600, 3644697600, 3692217600]> : tensor<27xi64>) {addr_space = 0 : i32} : !llvm.array<27 x i64>

  // Decimal value of the byte at p, or -1 if it is not '0'-'9'.
  func.func private @uc_digit(%p: !llvm.ptr) -> i64 {
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %cm1 = arith.constant -1 : i64
    %b8 = llvm.load %p : !llvm.ptr -> i8
    %b = arith.extui %b8 : i8 to i64
    %ge = arith.cmpi uge, %b, %c48 : i64
    %le = arith.cmpi ule, %b, %c57 : i64
    %isd = arith.andi %ge, %le : i1
    %v = arith.subi %b, %c48 : i64
    %r = arith.select %isd, %v, %cm1 : i64
    return %r : i64
  }

  // Two-digit decimal s[i] s[i+1], or -1 if either is not a digit.
  func.func private @uc_field(%s: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %j = arith.addi %i, %c1 : i64
    %pi = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pj = llvm.getelementptr %s[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hi = func.call @uc_digit(%pi) : (!llvm.ptr) -> i64
    %lo = func.call @uc_digit(%pj) : (!llvm.ptr) -> i64
    %hi_ok = arith.cmpi sge, %hi, %c0 : i64
    %lo_ok = arith.cmpi sge, %lo, %c0 : i64
    %ok = arith.andi %hi_ok, %lo_ok : i1
    %t = arith.muli %hi, %c10 : i64
    %v = arith.addi %t, %lo : i64
    %r = arith.select %ok, %v, %cm1 : i64
    return %r : i64
  }

  // 1 when byte s[i] is 'Z'.
  func.func private @uc_is_z(%s: !llvm.ptr, %i: i64) -> i1 {
    %zch = arith.constant 90 : i8
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %z = arith.cmpi eq, %b, %zch : i8
    return %z : i1
  }

  // 1 when the IERS list has a leap second at the end of the day before
  // Unix day `next` (i.e. next * 86400 + 2208988800 is listed).
  func.func private @uc_leap_before(%next: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c27 = arith.constant 27 : i64
    %c86400 = arith.constant 86400 : i64
    %ntp_epoch = arith.constant 2208988800 : i64
    %false = arith.constant false
    %secs = arith.muli %next, %c86400 : i64
    %ntp = arith.addi %secs, %ntp_epoch : i64
    %tab = llvm.mlir.addressof @uc_leap : !llvm.ptr
    %hit = scf.for %i = %c0 to %c27 step %c1 iter_args(%h = %false) -> (i1) : i64 {
      %p = llvm.getelementptr %tab[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %v, %ntp : i64
      %h1 = arith.ori %h, %eq : i1
      scf.yield %h1 : i1
    }
    return %hit : i1
  }

  // Days in month mon (1..12; 31 for any other value, which the caller
  // rejects) of year: 30 in April, June, September and November, February
  // 29 in Gregorian leap years (divisible by 4, not by 100 unless by 400)
  // and 28 otherwise, 31 in the rest.
  func.func private @uc_month_days(%year: i64, %mon: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c100 = arith.constant 100 : i64
    %c400 = arith.constant 400 : i64
    %c4m = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %y4 = arith.remui %year, %c4 : i64
    %y100 = arith.remui %year, %c100 : i64
    %y400 = arith.remui %year, %c400 : i64
    %d4 = arith.cmpi eq, %y4, %c0 : i64
    %n100 = arith.cmpi ne, %y100, %c0 : i64
    %d400 = arith.cmpi eq, %y400, %c0 : i64
    %a = arith.andi %d4, %n100 : i1
    %leap = arith.ori %a, %d400 : i1
    %feb = arith.select %leap, %c29, %c28 : i64
    %is2 = arith.cmpi eq, %mon, %c2 : i64
    %m4 = arith.cmpi eq, %mon, %c4m : i64
    %m6 = arith.cmpi eq, %mon, %c6 : i64
    %m9 = arith.cmpi eq, %mon, %c9 : i64
    %m11 = arith.cmpi eq, %mon, %c11 : i64
    %s1 = arith.ori %m4, %m6 : i1
    %s2 = arith.ori %m9, %m11 : i1
    %short = arith.ori %s1, %s2 : i1
    %d1 = arith.select %short, %c30, %c31 : i64
    %d = arith.select %is2, %feb, %d1 : i64
    return %d : i64
  }

  // Validates the fields (each -1 when its digits were bad), writes out[7]
  // and returns 7, or -1.  Second 60 needs 23:59 on a listed leap day.
  func.func private @uc_finish(%out: !llvm.ptr, %year: i64, %mon: i64, %day: i64, %hour: i64, %min: i64, %sec: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c23 = arith.constant 23 : i64
    %c59 = arith.constant 59 : i64
    %c60 = arith.constant 60 : i64
    %c3600 = arith.constant 3600 : i64
    %c86400 = arith.constant 86400 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %k0 = arith.cmpi sge, %year, %c1 : i64
    %k1 = arith.cmpi sge, %mon, %c1 : i64
    %k2 = arith.cmpi sle, %mon, %c12 : i64
    %k3 = arith.cmpi sge, %day, %c1 : i64
    %dim = func.call @uc_month_days(%year, %mon) : (i64, i64) -> i64
    %k4 = arith.cmpi sle, %day, %dim : i64
    %k5 = arith.cmpi ule, %hour, %c23 : i64
    %k6 = arith.cmpi ule, %min, %c59 : i64
    %k7 = arith.cmpi ule, %sec, %c60 : i64
    %a1 = arith.andi %k0, %k1 : i1
    %a2 = arith.andi %a1, %k2 : i1
    %a3 = arith.andi %a2, %k3 : i1
    %a4 = arith.andi %a3, %k4 : i1
    %a5 = arith.andi %a4, %k5 : i1
    %a6 = arith.andi %a5, %k6 : i1
    %fields = arith.andi %a6, %k7 : i1
    %res = scf.if %fields -> (i64) {
      %days = func.call @days_from_civil(%year, %mon, %day) : (i64, i64, i64) -> i64
      %leap = arith.cmpi eq, %sec, %c60 : i64
      %sec_ok = scf.if %leap -> (i1) {
        %h23 = arith.cmpi eq, %hour, %c23 : i64
        %m59 = arith.cmpi eq, %min, %c59 : i64
        %at_end = arith.andi %h23, %m59 : i1
        %ok = scf.if %at_end -> (i1) {
          %next = arith.addi %days, %c1 : i64
          %l = func.call @uc_leap_before(%next) : (i64) -> i1
          scf.yield %l : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %ok : i1
      } else {
        %t = arith.constant true
        scf.yield %t : i1
      }
      %r = scf.if %sec_ok -> (i64) {
        %ds = arith.muli %days, %c86400 : i64
        %hs = arith.muli %hour, %c3600 : i64
        %ms = arith.muli %min, %c60 : i64
        %t1 = arith.addi %ds, %hs : i64
        %t2 = arith.addi %t1, %ms : i64
        %unix = arith.addi %t2, %sec : i64
        %o0 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %year, %o0 : i64, !llvm.ptr
        %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %mon, %o1 : i64, !llvm.ptr
        %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %day, %o2 : i64, !llvm.ptr
        %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %hour, %o3 : i64, !llvm.ptr
        %o4 = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %min, %o4 : i64, !llvm.ptr
        %o5 = llvm.getelementptr %out[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %sec, %o5 : i64, !llvm.ptr
        %o6 = llvm.getelementptr %out[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %unix, %o6 : i64, !llvm.ptr
        scf.yield %c7 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  func.func @der_utctime_parse(%s: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c50 = arith.constant 50 : i64
    %c1900 = arith.constant 1900 : i64
    %c2000 = arith.constant 2000 : i64
    %cm1 = arith.constant -1 : i64
    %len_ok = arith.cmpi eq, %n, %c13 : i64
    %res = scf.if %len_ok -> (i64) {
      %z_ok = func.call @uc_is_z(%s, %c12) : (!llvm.ptr, i64) -> i1
      %r1 = scf.if %z_ok -> (i64) {
        %yy = func.call @uc_field(%s, %c0) : (!llvm.ptr, i64) -> i64
        %mon = func.call @uc_field(%s, %c2) : (!llvm.ptr, i64) -> i64
        %day = func.call @uc_field(%s, %c4) : (!llvm.ptr, i64) -> i64
        %hour = func.call @uc_field(%s, %c6) : (!llvm.ptr, i64) -> i64
        %min = func.call @uc_field(%s, %c8) : (!llvm.ptr, i64) -> i64
        %sec = func.call @uc_field(%s, %c10) : (!llvm.ptr, i64) -> i64
        %yy_ok = arith.cmpi sge, %yy, %c0 : i64
        %c19 = arith.cmpi uge, %yy, %c50 : i64
        %y19 = arith.addi %c1900, %yy : i64
        %y20 = arith.addi %c2000, %yy : i64
        %y = arith.select %c19, %y19, %y20 : i64
        %year = arith.select %yy_ok, %y, %cm1 : i64
        %r2 = func.call @uc_finish(%out, %year, %mon, %day, %hour, %min, %sec) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        scf.yield %r2 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  func.func @der_gentime_parse(%s: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c100 = arith.constant 100 : i64
    %cm1 = arith.constant -1 : i64
    %len_ok = arith.cmpi eq, %n, %c15 : i64
    %res = scf.if %len_ok -> (i64) {
      %z_ok = func.call @uc_is_z(%s, %c14) : (!llvm.ptr, i64) -> i1
      %r1 = scf.if %z_ok -> (i64) {
        %cent = func.call @uc_field(%s, %c0) : (!llvm.ptr, i64) -> i64
        %yy = func.call @uc_field(%s, %c2) : (!llvm.ptr, i64) -> i64
        %mon = func.call @uc_field(%s, %c4) : (!llvm.ptr, i64) -> i64
        %day = func.call @uc_field(%s, %c6) : (!llvm.ptr, i64) -> i64
        %hour = func.call @uc_field(%s, %c8) : (!llvm.ptr, i64) -> i64
        %min = func.call @uc_field(%s, %c10) : (!llvm.ptr, i64) -> i64
        %sec = func.call @uc_field(%s, %c12) : (!llvm.ptr, i64) -> i64
        %cent_ok = arith.cmpi sge, %cent, %c0 : i64
        %yy_ok = arith.cmpi sge, %yy, %c0 : i64
        %y_ok = arith.andi %cent_ok, %yy_ok : i1
        %t = arith.muli %cent, %c100 : i64
        %y = arith.addi %t, %yy : i64
        %year = arith.select %y_ok, %y, %cm1 : i64
        %r2 = func.call @uc_finish(%out, %year, %mon, %day, %hour, %min, %sec) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        scf.yield %r2 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
