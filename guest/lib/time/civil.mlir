// Proleptic Gregorian calendar arithmetic on day counts since 1970-01-01:
// H. Hinnant, "chrono-Compatible Low-Level Date Algorithms" (2013,
// howardhinnant.github.io/date_algorithms.html): days_from_civil,
// civil_from_days and weekday_from_days, branch-free over 400-year eras of
// 146097 days counted from 0000-03-01, so leap days end each era-year.
// The one calendar implementation of the guest (the shell's time and rtc
// commands, HTTP dates, X.509 times, local time in lib/time/tz.mlir).
//
// API (years astronomical: 0 = 1 BC; every i64 day count whose year fits
// the packing below):
//   days_from_civil(y, m, d) -> days since 1970-01-01 of y-m-d (m 1..12,
//       d 1..31; d beyond the month's end counts on into the next)
//   civil_from_days(days) -> y << 16 | m << 8 | d; decode y with an
//       arithmetic shift (negative years), m = (r >> 8) & 255, d = r & 255
//   weekday_from_days(days) -> 0 Sunday .. 6 Saturday (1970-01-01 was a
//       Thursday)
//   days_in_month(y, m) -> 28..31
// All O(1), pure.
module {
  func.func @days_from_civil(%y: i64, %m: i64, %d: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c100 = arith.constant 100 : i64
    %c153 = arith.constant 153 : i64
    %c365 = arith.constant 365 : i64
    %c399 = arith.constant 399 : i64
    %c400 = arith.constant 400 : i64
    %c146097 = arith.constant 146097 : i64
    %c719468 = arith.constant 719468 : i64
    %janfeb = arith.cmpi sle, %m, %c2 : i64
    %ym1 = arith.subi %y, %c1 : i64
    %yy = arith.select %janfeb, %ym1, %y : i64
    %neg = arith.cmpi slt, %yy, %c0 : i64
    %yn = arith.subi %yy, %c399 : i64
    %ye = arith.select %neg, %yn, %yy : i64
    %era = arith.divsi %ye, %c400 : i64
    %eray = arith.muli %era, %c400 : i64
    %yoe = arith.subi %yy, %eray : i64
    %mp9 = arith.addi %m, %c9 : i64
    %mm3 = arith.subi %m, %c3 : i64
    %mp = arith.select %janfeb, %mp9, %mm3 : i64
    %t153 = arith.muli %mp, %c153 : i64
    %t2 = arith.addi %t153, %c2 : i64
    %md = arith.divsi %t2, %c5 : i64
    %dm1 = arith.subi %d, %c1 : i64
    %doy = arith.addi %md, %dm1 : i64
    %y365 = arith.muli %yoe, %c365 : i64
    %y4 = arith.divsi %yoe, %c4 : i64
    %y100 = arith.divsi %yoe, %c100 : i64
    %a = arith.addi %y365, %y4 : i64
    %b = arith.subi %a, %y100 : i64
    %doe = arith.addi %b, %doy : i64
    %erad = arith.muli %era, %c146097 : i64
    %days = arith.addi %erad, %doe : i64
    %r = arith.subi %days, %c719468 : i64
    return %r : i64
  }

  func.func @civil_from_days(%days: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c100 = arith.constant 100 : i64
    %c153 = arith.constant 153 : i64
    %c365 = arith.constant 365 : i64
    %c400 = arith.constant 400 : i64
    %c1460 = arith.constant 1460 : i64
    %c36524 = arith.constant 36524 : i64
    %c146096 = arith.constant 146096 : i64
    %c146097 = arith.constant 146097 : i64
    %c719468 = arith.constant 719468 : i64
    %z = arith.addi %days, %c719468 : i64
    %neg = arith.cmpi slt, %z, %c0 : i64
    %zn = arith.subi %z, %c146096 : i64
    %zz = arith.select %neg, %zn, %z : i64
    %era = arith.divsi %zz, %c146097 : i64
    %eb = arith.muli %era, %c146097 : i64
    %doe = arith.subi %z, %eb : i64
    %a = arith.divui %doe, %c1460 : i64
    %b = arith.divui %doe, %c36524 : i64
    %cq = arith.divui %doe, %c146096 : i64
    %t0 = arith.subi %doe, %a : i64
    %t1 = arith.addi %t0, %b : i64
    %t2 = arith.subi %t1, %cq : i64
    %yoe = arith.divui %t2, %c365 : i64
    %ye = arith.muli %era, %c400 : i64
    %y0 = arith.addi %yoe, %ye : i64
    %y4 = arith.divui %yoe, %c4 : i64
    %y100 = arith.divui %yoe, %c100 : i64
    %yd = arith.muli %yoe, %c365 : i64
    %yd1 = arith.addi %yd, %y4 : i64
    %yd2 = arith.subi %yd1, %y100 : i64
    %doy = arith.subi %doe, %yd2 : i64
    %m5 = arith.muli %doy, %c5 : i64
    %m52 = arith.addi %m5, %c2 : i64
    %mp = arith.divui %m52, %c153 : i64
    %mpm = arith.muli %mp, %c153 : i64
    %mpm2 = arith.addi %mpm, %c2 : i64
    %md = arith.divui %mpm2, %c5 : i64
    %d0 = arith.subi %doy, %md : i64
    %d = arith.addi %d0, %c1 : i64
    %low = arith.cmpi ult, %mp, %c10 : i64
    %mhi = arith.addi %mp, %c3 : i64
    %mlo = arith.subi %mp, %c9 : i64
    %mm = arith.select %low, %mhi, %mlo : i64
    %early = arith.cmpi ule, %mm, %c2 : i64
    %y1 = arith.addi %y0, %c1 : i64
    %y = arith.select %early, %y1, %y0 : i64
    %ys = arith.shli %y, %c16 : i64
    %mss = arith.shli %mm, %c8 : i64
    %o1 = arith.ori %ys, %mss : i64
    %o = arith.ori %o1, %d : i64
    return %o : i64
  }

  func.func @weekday_from_days(%z: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %cm4 = arith.constant -4 : i64
    %ge = arith.cmpi sge, %z, %cm4 : i64
    %a0 = arith.addi %z, %c4 : i64
    %a = arith.remsi %a0, %c7 : i64
    %b0 = arith.addi %z, %c5 : i64
    %b1 = arith.remsi %b0, %c7 : i64
    %b = arith.addi %b1, %c6 : i64
    %r = arith.select %ge, %a, %b : i64
    return %r : i64
  }

  func.func @days_in_month(%y: i64, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c28 = arith.constant 28 : i64
    %c30 = arith.constant 30 : i64
    %c100 = arith.constant 100 : i64
    %c400 = arith.constant 400 : i64
    %r4 = arith.remsi %y, %c4 : i64
    %r100 = arith.remsi %y, %c100 : i64
    %r400 = arith.remsi %y, %c400 : i64
    %d4 = arith.cmpi eq, %r4, %c0 : i64
    %n100 = arith.cmpi ne, %r100, %c0 : i64
    %d400 = arith.cmpi eq, %r400, %c0 : i64
    %c = arith.ori %n100, %d400 : i1
    %leap = arith.andi %d4, %c : i1
    %lv = arith.extui %leap : i1 to i64
    %feb = arith.addi %c28, %lv : i64
    // 31-day months have bit 0 of m ^ (m >> 3) set.
    %sh = arith.shrui %m, %c3 : i64
    %x = arith.xori %m, %sh : i64
    %b = arith.andi %x, %c1 : i64
    %other = arith.addi %c30, %b : i64
    %isfeb = arith.cmpi eq, %m, %c2 : i64
    %r = arith.select %isfeb, %feb, %other : i64
    return %r : i64
  }
}
