// Civil calendar (lib/time/civil.mlir), POSIX TZ local time
// (lib/time/tz.mlir) and time_fmt (lib/time/timefmt.mlir).  The tz_local
// expectations come from Go's time package (its RFC 8536 / 9636 TZ-string
// rules evaluated on a TZif footer) and agree with glibc's localtime
// everywhere except all-year DST "EST5EDT,0/0,J365/25", where glibc ends
// DST at the new year but POSIX.1-2024 and RFC 9636 keep it all year:
// DST edges on both sides of each transition (US, EU, Newfoundland's
// half-hour zone, Australia and New Zealand across the new year, Greenland's
// negative transition times, Ireland's negative DST), fixed half and
// three-quarter hour offsets, Jn and n rules around February 29, the
// default rule, leap years 1900 / 2000 / 2024 / 2100, years 1 and 9999,
// negative times.  Rows of @tzt_rows: zone, unix_s, year, month, day,
// hour, minute, second, weekday, yday, offset, is_dst, abbreviation
// offset and length in @tzt_blob.
module {
  func.func private @tz_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tz_boot(!llvm.ptr) -> i64
  func.func private @tz_local(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @time_fmt(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @days_from_civil(i64, i64, i64) -> i64
  func.func private @civil_from_days(i64) -> i64
  func.func private @weekday_from_days(i64) -> i64
  func.func private @days_in_month(i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @tzt_blob(dense<[85, 84, 67, 48, 80, 83, 84, 56, 80, 68, 84, 44, 77, 51, 46, 50, 46, 48, 44, 77, 49, 49, 46, 49, 46, 48, 67, 69, 84, 45, 49, 67, 69, 83, 84, 44, 77, 51, 46, 53, 46, 48, 44, 77, 49, 48, 46, 53, 46, 48, 47, 51, 65, 69, 83, 84, 45, 49, 48, 65, 69, 68, 84, 44, 77, 49, 48, 46, 49, 46, 48, 44, 77, 52, 46, 49, 46, 48, 47, 51, 78, 90, 83, 84, 45, 49, 50, 78, 90, 68, 84, 44, 77, 57, 46, 53, 46, 48, 44, 77, 52, 46, 49, 46, 48, 47, 51, 60, 43, 48, 53, 51, 48, 62, 45, 53, 58, 51, 48, 60, 43, 48, 53, 52, 53, 62, 45, 53, 58, 52, 53, 78, 83, 84, 51, 58, 51, 48, 78, 68, 84, 44, 77, 51, 46, 50, 46, 48, 44, 77, 49, 49, 46, 49, 46, 48, 69, 83, 84, 53, 69, 68, 84, 44, 48, 47, 48, 44, 74, 51, 54, 53, 47, 50, 53, 73, 83, 84, 45, 49, 71, 77, 84, 48, 44, 77, 49, 48, 46, 53, 46, 48, 44, 77, 51, 46, 53, 46, 48, 47, 49, 60, 45, 48, 50, 62, 50, 60, 45, 48, 49, 62, 44, 77, 51, 46, 53, 46, 48, 47, 45, 49, 44, 77, 49, 48, 46, 53, 46, 48, 47, 48, 69, 83, 84, 53, 69, 68, 84, 88, 83, 84, 51, 88, 68, 84, 44, 74, 54, 48, 47, 48, 44, 51, 48, 48, 47, 48, 88, 83, 84, 51, 88, 68, 84, 44, 53, 57, 47, 48, 44, 74, 51, 48, 48, 60, 45, 48, 51, 62, 51, 85, 84, 67, 85, 84, 67, 85, 84, 67, 85, 84, 67, 85, 84, 67, 85, 84, 67, 85, 84, 67, 85, 84, 67, 85, 84, 67, 85, 84, 67, 80, 83, 84, 80, 68, 84, 80, 68, 84, 80, 83, 84, 80, 83, 84, 80, 68, 84, 67, 69, 84, 67, 69, 84, 67, 69, 83, 84, 67, 69, 83, 84, 67, 69, 84, 67, 69, 84, 65, 69, 68, 84, 65, 69, 68, 84, 65, 69, 83, 84, 65, 69, 83, 84, 65, 69, 68, 84, 65, 69, 83, 84, 78, 90, 68, 84, 78, 90, 68, 84, 78, 90, 68, 84, 78, 90, 83, 84, 78, 90, 83, 84, 78, 90, 68, 84, 43, 48, 53, 51, 48, 43, 48, 53, 51, 48, 43, 48, 53, 52, 53, 78, 83, 84, 78, 68, 84, 78, 83, 84, 69, 68, 84, 69, 68, 84, 69, 68, 84, 69, 68, 84, 73, 83, 84, 71, 77, 84, 73, 83, 84, 71, 77, 84, 71, 77, 84, 73, 83, 84, 45, 48, 50, 45, 48, 49, 45, 48, 49, 45, 48, 50, 69, 83, 84, 69, 68, 84, 69, 68, 84, 69, 83, 84, 88, 83, 84, 88, 68, 84, 88, 68, 84, 88, 68, 84, 88, 83, 84, 88, 83, 84, 88, 68, 84, 88, 68, 84, 88, 83, 84, 45, 48, 51]> : tensor<505xi8>) : !llvm.array<505 x i8>
  llvm.mlir.global internal constant @tzt_zones(dense<[0, 4, 4, 22, 26, 26, 52, 28, 80, 27, 107, 12, 119, 12, 131, 25, 156, 19, 175, 26, 201, 31, 232, 7, 239, 19, 258, 17, 275, 6]> : tensor<30xi64>) : !llvm.array<30 x i64>
  llvm.mlir.global internal constant @tzt_rows(dense<[0, 0, 1970, 1, 1, 0, 0, 0, 4, 0, 0, 0, 281, 3, 0, -1, 1969, 12, 31, 23, 59, 59, 3, 364, 0, 0, 284, 3, 0, 1797689100, 2026, 12, 19, 14, 5, 0, 6, 352, 0, 0, 287, 3, 0, 951825600, 2000, 2, 29, 12, 0, 0, 2, 59, 0, 0, 290, 3, 0, -2203891200, 1900, 3, 1, 0, 0, 0, 4, 59, 0, 0, 293, 3, 0, 4107542399, 2100, 2, 28, 23, 59, 59, 0, 58, 0, 0, 296, 3, 0, 4107542400, 2100, 3, 1, 0, 0, 0, 1, 59, 0, 0, 299, 3, 0, -1, 1969, 12, 31, 23, 59, 59, 3, 364, 0, 0, 302, 3, 0, -62135596800, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 305, 3, 0, 253402300799, 9999, 12, 31, 23, 59, 59, 5, 364, 0, 0, 308, 3, 1, 1772963999, 2026, 3, 8, 1, 59, 59, 0, 66, -28800, 0, 311, 3, 1, 1772964000, 2026, 3, 8, 3, 0, 0, 0, 66, -25200, 1, 314, 3, 1, 1793523599, 2026, 11, 1, 1, 59, 59, 0, 304, -25200, 1, 317, 3, 1, 1793523600, 2026, 11, 1, 1, 0, 0, 0, 304, -28800, 0, 320, 3, 1, 1797717900, 2026, 12, 19, 14, 5, 0, 6, 352, -28800, 0, 323, 3, 1, 1783191600, 2026, 7, 4, 12, 0, 0, 6, 184, -25200, 1, 326, 3, 2, 1797685500, 2026, 12, 19, 14, 5, 0, 6, 352, 3600, 0, 329, 3, 2, 1774745999, 2026, 3, 29, 1, 59, 59, 0, 87, 3600, 0, 332, 3, 2, 1774746000, 2026, 3, 29, 3, 0, 0, 0, 87, 7200, 1, 335, 4, 2, 1792889999, 2026, 10, 25, 2, 59, 59, 0, 297, 7200, 1, 339, 4, 2, 1792890000, 2026, 10, 25, 2, 0, 0, 0, 297, 3600, 0, 343, 3, 2, 1709249400, 2024, 3, 1, 0, 30, 0, 5, 60, 3600, 0, 346, 3, 3, 1767225600, 2026, 1, 1, 11, 0, 0, 4, 0, 39600, 1, 349, 4, 3, 1775318399, 2026, 4, 5, 2, 59, 59, 0, 94, 39600, 1, 353, 4, 3, 1775318400, 2026, 4, 5, 2, 0, 0, 0, 94, 36000, 0, 357, 4, 3, 1791043199, 2026, 10, 4, 1, 59, 59, 0, 276, 36000, 0, 361, 4, 3, 1791043200, 2026, 10, 4, 3, 0, 0, 0, 276, 39600, 1, 365, 4, 3, 1781481600, 2026, 6, 15, 10, 0, 0, 1, 165, 36000, 0, 369, 4, 4, 1798714800, 2027, 1, 1, 0, 0, 0, 5, 0, 46800, 1, 373, 4, 4, 1798714799, 2026, 12, 31, 23, 59, 59, 4, 364, 46800, 1, 377, 4, 4, 1806760799, 2027, 4, 4, 2, 59, 59, 0, 93, 46800, 1, 381, 4, 4, 1806760800, 2027, 4, 4, 2, 0, 0, 0, 93, 43200, 0, 385, 4, 4, 1790431199, 2026, 9, 27, 1, 59, 59, 0, 269, 43200, 0, 389, 4, 4, 1790431200, 2026, 9, 27, 3, 0, 0, 0, 269, 46800, 1, 393, 4, 5, 1797669300, 2026, 12, 19, 14, 5, 0, 6, 352, 19800, 0, 397, 5, 5, 1798741800, 2027, 1, 1, 0, 0, 0, 5, 0, 19800, 0, 402, 5, 6, 1797668400, 2026, 12, 19, 14, 5, 0, 6, 352, 20700, 0, 407, 5, 7, 1772947799, 2026, 3, 8, 1, 59, 59, 0, 66, -12600, 0, 412, 3, 7, 1772947800, 2026, 3, 8, 3, 0, 0, 0, 66, -9000, 1, 415, 3, 7, 1767238199, 2025, 12, 31, 23, 59, 59, 3, 364, -12600, 0, 418, 3, 8, 1780315200, 2026, 6, 1, 8, 0, 0, 1, 151, -14400, 1, 421, 3, 8, 1798775999, 2026, 12, 31, 23, 59, 59, 4, 364, -14400, 1, 424, 3, 8, 1798776000, 2027, 1, 1, 0, 0, 0, 5, 0, -14400, 1, 427, 3, 8, 1798758000, 2026, 12, 31, 19, 0, 0, 4, 364, -14400, 1, 430, 3, 9, 1782907200, 2026, 7, 1, 13, 0, 0, 3, 181, 3600, 0, 433, 3, 9, 1796126400, 2026, 12, 1, 12, 0, 0, 2, 334, 0, 1, 436, 3, 9, 1792889999, 2026, 10, 25, 1, 59, 59, 0, 297, 3600, 0, 439, 3, 9, 1792890000, 2026, 10, 25, 1, 0, 0, 0, 297, 0, 1, 442, 3, 9, 1774745999, 2026, 3, 29, 0, 59, 59, 0, 87, 0, 1, 445, 3, 9, 1774746000, 2026, 3, 29, 2, 0, 0, 0, 87, 3600, 0, 448, 3, 10, 1774745999, 2026, 3, 28, 22, 59, 59, 6, 86, -7200, 0, 451, 3, 10, 1774746000, 2026, 3, 29, 0, 0, 0, 0, 87, -3600, 1, 454, 3, 10, 1792889999, 2026, 10, 24, 23, 59, 59, 6, 296, -3600, 1, 457, 3, 10, 1792890000, 2026, 10, 24, 23, 0, 0, 6, 296, -7200, 0, 460, 3, 11, 1772953199, 2026, 3, 8, 1, 59, 59, 0, 66, -18000, 0, 463, 3, 11, 1772953200, 2026, 3, 8, 3, 0, 0, 0, 66, -14400, 1, 466, 3, 11, 1793512799, 2026, 11, 1, 1, 59, 59, 0, 304, -14400, 1, 469, 3, 11, 1793512800, 2026, 11, 1, 1, 0, 0, 0, 304, -18000, 0, 472, 3, 12, 1709261999, 2024, 2, 29, 23, 59, 59, 4, 59, -10800, 0, 475, 3, 12, 1709262000, 2024, 3, 1, 1, 0, 0, 5, 60, -7200, 1, 478, 3, 12, 1740798000, 2025, 3, 1, 1, 0, 0, 6, 59, -7200, 1, 481, 3, 12, 1729994399, 2024, 10, 26, 23, 59, 59, 6, 299, -7200, 1, 484, 3, 12, 1729994400, 2024, 10, 26, 23, 0, 0, 6, 299, -10800, 0, 487, 3, 13, 1709175599, 2024, 2, 28, 23, 59, 59, 3, 58, -10800, 0, 490, 3, 13, 1709175600, 2024, 2, 29, 1, 0, 0, 4, 59, -7200, 1, 493, 3, 13, 1740798000, 2025, 3, 1, 1, 0, 0, 6, 59, -7200, 1, 496, 3, 13, 1740783600, 2025, 2, 28, 20, 0, 0, 5, 58, -10800, 0, 499, 3, 14, 1797699900, 2026, 12, 19, 14, 5, 0, 6, 352, -10800, 0, 502, 3]> : tensor<952xi64>) : !llvm.array<952 x i64>

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @ld32(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  // Parses zone z of @tzt_zones into out.
  func.func private @zone(%z: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %blob = llvm.mlir.addressof @tzt_blob : !llvm.ptr
    %tab = llvm.mlir.addressof @tzt_zones : !llvm.ptr
    %k = arith.muli %z, %c2 : i64
    %k1 = arith.addi %k, %c1 : i64
    %o = func.call @ld(%tab, %k) : (!llvm.ptr, i64) -> i64
    %n = func.call @ld(%tab, %k1) : (!llvm.ptr, i64) -> i64
    %s = llvm.getelementptr %blob[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @tz_parse(%s, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Every zone parses; every row's broken-down time matches.  Codes:
  // 1000 + zone (parse), 16 * row + field.
  func.func @test_tz_local_cases() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c1000 = arith.constant 1000 : i64
    %nz = arith.constant 15 : i64
    %nr = arith.constant 68 : i64
    %tzsz = layout.size @tz
    %all = arith.muli %tzsz, %nz : i64
    %zones = llvm.alloca %all x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tmsz = layout.size @tm_local
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %a0 = scf.for %z = %c0 to %nz step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %z, %tzsz : i64
      %zp = llvm.getelementptr %zones[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = func.call @zone(%z, %zp) : (i64, !llvm.ptr) -> i64
      %code = arith.addi %c1000, %z : i64
      %a = func.call @t_expect_eq(%acc, %r, %c0, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    }
    %blob = llvm.mlir.addressof @tzt_blob : !llvm.ptr
    %rows = llvm.mlir.addressof @tzt_rows : !llvm.ptr
    %res = scf.for %i = %c0 to %nr step %c1 iter_args(%acc = %a0) -> (i64) : i64 {
      %b = arith.muli %i, %c14 : i64
      %row = llvm.getelementptr %rows[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %z = func.call @ld(%row, %c0) : (!llvm.ptr, i64) -> i64
      %t = func.call @ld(%row, %c1) : (!llvm.ptr, i64) -> i64
      %o = arith.muli %z, %tzsz : i64
      %zp = llvm.getelementptr %zones[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = func.call @tz_local(%zp, %t, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %base = arith.muli %i, %c16 : i64
      %a1 = func.call @t_expect_eq(%acc, %e, %c0, %base) : (i64, i64, i64, i64) -> i64
      %y = layout.load %tm, @tm_local::@year : !llvm.ptr -> i64
      %f1 = layout.addr %tm, @tm_local::@month : !llvm.ptr
      %f2 = layout.addr %tm, @tm_local::@day : !llvm.ptr
      %f3 = layout.addr %tm, @tm_local::@hour : !llvm.ptr
      %f4 = layout.addr %tm, @tm_local::@minute : !llvm.ptr
      %f5 = layout.addr %tm, @tm_local::@second : !llvm.ptr
      %f6 = layout.addr %tm, @tm_local::@wday : !llvm.ptr
      %f7 = layout.addr %tm, @tm_local::@yday : !llvm.ptr
      %f8 = layout.addr %tm, @tm_local::@utc_off : !llvm.ptr
      %f9 = layout.addr %tm, @tm_local::@is_dst : !llvm.ptr
      %v1 = func.call @ld32(%f1) : (!llvm.ptr) -> i64
      %v2 = func.call @ld32(%f2) : (!llvm.ptr) -> i64
      %v3 = func.call @ld32(%f3) : (!llvm.ptr) -> i64
      %v4 = func.call @ld32(%f4) : (!llvm.ptr) -> i64
      %v5 = func.call @ld32(%f5) : (!llvm.ptr) -> i64
      %v6 = func.call @ld32(%f6) : (!llvm.ptr) -> i64
      %v7 = func.call @ld32(%f7) : (!llvm.ptr) -> i64
      %v8 = func.call @ld32(%f8) : (!llvm.ptr) -> i64
      %v9 = func.call @ld32(%f9) : (!llvm.ptr) -> i64
      %w0 = func.call @ld(%row, %c2) : (!llvm.ptr, i64) -> i64
      %w1 = func.call @ld(%row, %c3) : (!llvm.ptr, i64) -> i64
      %w2 = func.call @ld(%row, %c4) : (!llvm.ptr, i64) -> i64
      %w3 = func.call @ld(%row, %c5) : (!llvm.ptr, i64) -> i64
      %w4 = func.call @ld(%row, %c6) : (!llvm.ptr, i64) -> i64
      %w5 = func.call @ld(%row, %c7) : (!llvm.ptr, i64) -> i64
      %w6 = func.call @ld(%row, %c8) : (!llvm.ptr, i64) -> i64
      %w7 = func.call @ld(%row, %c9) : (!llvm.ptr, i64) -> i64
      %w8 = func.call @ld(%row, %c10) : (!llvm.ptr, i64) -> i64
      %w9 = func.call @ld(%row, %c11) : (!llvm.ptr, i64) -> i64
      %ao = func.call @ld(%row, %c12) : (!llvm.ptr, i64) -> i64
      %al = func.call @ld(%row, %c13) : (!llvm.ptr, i64) -> i64
      %k1 = arith.addi %base, %c1 : i64
      %k2 = arith.addi %base, %c2 : i64
      %k3 = arith.addi %base, %c3 : i64
      %k4 = arith.addi %base, %c4 : i64
      %k5 = arith.addi %base, %c5 : i64
      %k6 = arith.addi %base, %c6 : i64
      %k7 = arith.addi %base, %c7 : i64
      %k8 = arith.addi %base, %c8 : i64
      %k9 = arith.addi %base, %c9 : i64
      %k10 = arith.addi %base, %c10 : i64
      %k11 = arith.addi %base, %c11 : i64
      %e1 = func.call @t_expect_eq(%a1, %y, %w0, %k1) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @t_expect_eq(%e1, %v1, %w1, %k2) : (i64, i64, i64, i64) -> i64
      %e3 = func.call @t_expect_eq(%e2, %v2, %w2, %k3) : (i64, i64, i64, i64) -> i64
      %e4 = func.call @t_expect_eq(%e3, %v3, %w3, %k4) : (i64, i64, i64, i64) -> i64
      %e5 = func.call @t_expect_eq(%e4, %v4, %w4, %k5) : (i64, i64, i64, i64) -> i64
      %e6 = func.call @t_expect_eq(%e5, %v5, %w5, %k6) : (i64, i64, i64, i64) -> i64
      %e7 = func.call @t_expect_eq(%e6, %v6, %w6, %k7) : (i64, i64, i64, i64) -> i64
      %e8 = func.call @t_expect_eq(%e7, %v7, %w7, %k8) : (i64, i64, i64, i64) -> i64
      %e9 = func.call @t_expect_eq(%e8, %v8, %w8, %k9) : (i64, i64, i64, i64) -> i64
      %e10 = func.call @t_expect_eq(%e9, %v9, %w9, %k10) : (i64, i64, i64, i64) -> i64
      %ab = layout.addr %tm, @tm_local::@abbr : !llvm.ptr
      %want = llvm.getelementptr %blob[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %same = func.call @t_memeq(%ab, %want, %al) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %nulp = llvm.getelementptr %ab[%al] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nul = llvm.load %nulp : !llvm.ptr -> i8
      %z8 = arith.constant 0 : i8
      %ended = arith.cmpi eq, %nul, %z8 : i8
      %abok = arith.andi %same, %ended : i1
      %e11 = func.call @t_expect(%e10, %abok, %k11) : (i64, i1, i64) -> i64
      scf.yield %e11 : i64
    }
    return %res : i64
  }

  llvm.mlir.global internal constant @bad_tz("PS8|PST|PST25|PST8:60|PST8x|PST8PDT,M13.1.0,M11.1.0|PST8PDT,M3.6.0,M11.1.0|PST8PDT,M3.2.7,M11.1.0|PST8PDT,M0.2.0,M11.1.0|PST8PDT,J0,J365|PST8PDT,366,J1|PST8PDT,M3.2.0/168,M11.1.0|PST8PDT,M3.2.0|PST8PDT,M3.2.0,M11.1.0,|<AB>3|<ABC3|:America/New_York|Europe/Paris|PST8PDT,M3.2.0,M11.1.0x|ABCDEFGHIJKLMNOP3|PST8PDT;M3.2.0,M11.1.0|") {alignment = 1 : i64}
  llvm.mlir.global internal constant @good_us("PST8PDT,M3.2.0,M11.1.0") {alignment = 1 : i64}
  llvm.mlir.global internal constant @good_q("<-0330>+3:30:15<x+1>2:00,J1/-167,59/167:59:59") {alignment = 1 : i64}

  // Malformed strings ('|'-separated in @bad_tz) are -EINVAL; two valid
  // ones decode field by field.
  func.func @test_tz_parse() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c124 = arith.constant 124 : i8
    %einval = arith.constant -22 : i64
    %tzsz = layout.size @tz
    %tz = llvm.alloca %tzsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %bad = llvm.mlir.addressof @bad_tz : !llvm.ptr
    %nb = arith.constant 326 : i64
    // (byte, field start, field index, acc)
    %w:4 = scf.for %i = %c0 to %nb step %c1 iter_args(%st = %c0, %k = %c0, %acc = %c0, %cnt = %c0) -> (i64, i64, i64, i64) : i64 {
      %p = llvm.getelementptr %bad[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %sep = arith.cmpi eq, %b, %c124 : i8
      %r:4 = scf.if %sep -> (i64, i64, i64, i64) {
        %s = llvm.getelementptr %bad[%st] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n = arith.subi %i, %st : i64
        %e = func.call @tz_parse(%s, %n, %tz) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %k1 = arith.addi %k, %c1 : i64
        %a = func.call @t_expect_eq(%acc, %e, %einval, %k1) : (i64, i64, i64, i64) -> i64
        %i1 = arith.addi %i, %c1 : i64
        %c2 = arith.addi %cnt, %c1 : i64
        scf.yield %i1, %k1, %a, %c2 : i64, i64, i64, i64
      } else {
        scf.yield %st, %k, %acc, %cnt : i64, i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
    }
    %c21 = arith.constant 21 : i64
    %c50 = arith.constant 50 : i64
    %a0 = func.call @t_expect_eq(%w#2, %w#3, %c21, %c50) : (i64, i64, i64, i64) -> i64
    // US Pacific: offsets, both rules.
    %us = llvm.mlir.addressof @good_us : !llvm.ptr
    %c22 = arith.constant 22 : i64
    %e1 = func.call @tz_parse(%us, %c22, %tz) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c100 = arith.constant 100 : i64
    %a1 = func.call @t_expect_eq(%a0, %e1, %c0, %c100) : (i64, i64, i64, i64) -> i64
    %want_us = llvm.mlir.addressof @want_us : !llvm.ptr
    %a2 = func.call @check_tz(%a1, %tz, %want_us, %c100) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Quoted names with + and -, an offset with seconds, a dst offset,
    // Jn and n rules with the extreme -167 h and 167:59:59 times.
    %q = llvm.mlir.addressof @good_q : !llvm.ptr
    %c45 = arith.constant 45 : i64
    %e2 = func.call @tz_parse(%q, %c45, %tz) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c200 = arith.constant 200 : i64
    %a3 = func.call @t_expect_eq(%a2, %e2, %c0, %c200) : (i64, i64, i64, i64) -> i64
    %want_q = llvm.mlir.addressof @want_q : !llvm.ptr
    %a4 = func.call @check_tz(%a3, %tz, %want_q, %c200) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %sn = layout.addr %tz, @tz::@std_name : !llvm.ptr
    %dn = layout.addr %tz, @tz::@dst_name : !llvm.ptr
    %nq = llvm.mlir.addressof @name_q : !llvm.ptr
    %c6 = arith.constant 6 : i64
    %c4 = arith.constant 4 : i64
    %s1 = func.call @t_memeq(%sn, %nq, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %d0 = llvm.getelementptr %nq[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %s2 = func.call @t_memeq(%dn, %d0, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %s12 = arith.andi %s1, %s2 : i1
    %c300 = arith.constant 300 : i64
    %a5 = func.call @t_expect(%a4, %s12, %c300) : (i64, i1, i64) -> i64
    return %a5 : i64
  }
  // std_off, dst_off, has_dst, start (kind, day, week, month, time), end.
  llvm.mlir.global internal constant @want_us(dense<[-28800, -25200, 1, 3, 0, 2, 3, 7200, 3, 0, 1, 11, 7200]> : tensor<13xi64>) : !llvm.array<13 x i64>
  llvm.mlir.global internal constant @want_q(dense<[-12615, -7200, 1, 1, 1, 0, 0, -601200, 2, 59, 0, 0, 604799]> : tensor<13xi64>) : !llvm.array<13 x i64>
  llvm.mlir.global internal constant @name_q("-0330\00x+1\00") {alignment = 1 : i64}

  func.func private @check_tz(%acc: i64, %tz: !llvm.ptr, %want: !llvm.ptr, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %vals = llvm.alloca %c13 x i64 : (i64) -> !llvm.ptr
    %so = layout.addr %tz, @tz::@std_off : !llvm.ptr
    %do = layout.addr %tz, @tz::@dst_off : !llvm.ptr
    %hd = layout.addr %tz, @tz::@has_dst : !llvm.ptr
    %sr = layout.addr %tz, @tz::@start : !llvm.ptr
    %er = layout.addr %tz, @tz::@end : !llvm.ptr
    %v0 = func.call @ld32(%so) : (!llvm.ptr) -> i64
    %v1 = func.call @ld32(%do) : (!llvm.ptr) -> i64
    %v2 = func.call @ld32(%hd) : (!llvm.ptr) -> i64
    %p0 = llvm.getelementptr %vals[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v0, %p0 : i64, !llvm.ptr
    %p1 = llvm.getelementptr %vals[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v1, %p1 : i64, !llvm.ptr
    %p2 = llvm.getelementptr %vals[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v2, %p2 : i64, !llvm.ptr
    func.call @rule_vals(%sr, %vals, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %c2 = arith.constant 2 : i64
    func.call @rule_vals(%er, %vals, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r = scf.for %i = %c0 to %c13 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %g = func.call @ld(%vals, %i) : (!llvm.ptr, i64) -> i64
      %w = func.call @ld(%want, %i) : (!llvm.ptr, i64) -> i64
      %b1 = arith.addi %base, %c1 : i64
      %k = arith.addi %b1, %i : i64
      %a1 = func.call @t_expect_eq(%a, %g, %w, %k) : (i64, i64, i64, i64) -> i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  // Rule r's five fields to vals[3 + 5 (which - 1) ..].
  func.func private @rule_vals(%r: !llvm.ptr, %vals: !llvm.ptr, %which: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %w1 = arith.subi %which, %c1 : i64
    %w5 = arith.muli %w1, %c5 : i64
    %b = arith.addi %w5, %c3 : i64
    %f0 = layout.addr %r, @tz_rule::@kind : !llvm.ptr
    %f1 = layout.addr %r, @tz_rule::@day : !llvm.ptr
    %f2 = layout.addr %r, @tz_rule::@week : !llvm.ptr
    %f3 = layout.addr %r, @tz_rule::@month : !llvm.ptr
    %f4 = layout.addr %r, @tz_rule::@time : !llvm.ptr
    %v0 = func.call @ld32(%f0) : (!llvm.ptr) -> i64
    %v1 = func.call @ld32(%f1) : (!llvm.ptr) -> i64
    %v2 = func.call @ld32(%f2) : (!llvm.ptr) -> i64
    %v3 = func.call @ld32(%f3) : (!llvm.ptr) -> i64
    %v4 = func.call @ld32(%f4) : (!llvm.ptr) -> i64
    %q0 = llvm.getelementptr %vals[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v0, %q0 : i64, !llvm.ptr
    %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v1, %q1 : i64, !llvm.ptr
    %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v2, %q2 : i64, !llvm.ptr
    %q3 = llvm.getelementptr %q0[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v3, %q3 : i64, !llvm.ptr
    %q4 = llvm.getelementptr %q0[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v4, %q4 : i64, !llvm.ptr
    return
  }

  // Round trips over 1600 days spread across +-2200 years, weekdays one
  // apart, known dates, month lengths.
  func.func @test_civil_days() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %lo = arith.constant -800000 : i64
    %hi = arith.constant 800000 : i64
    %step = arith.constant 997 : i64
    %r:2 = scf.for %d = %lo to %hi step %step iter_args(%acc = %c0, %pw = %c0) -> (i64, i64) : i64 {
      %pk = func.call @civil_from_days(%d) : (i64) -> i64
      %y = arith.shrsi %pk, %c16 : i64
      %m0 = arith.shrui %pk, %c8 : i64
      %m = arith.andi %m0, %c255 : i64
      %dd = arith.andi %pk, %c255 : i64
      %back = func.call @days_from_civil(%y, %m, %dd) : (i64, i64, i64) -> i64
      %a = func.call @t_expect_eq(%acc, %back, %d, %c1) : (i64, i64, i64, i64) -> i64
      %w = func.call @weekday_from_days(%d) : (i64) -> i64
      %dm1 = arith.subi %d, %c1 : i64
      %wp = func.call @weekday_from_days(%dm1) : (i64) -> i64
      %wp1 = arith.addi %wp, %c1 : i64
      %wn = arith.remsi %wp1, %c7 : i64
      %a2 = func.call @t_expect_eq(%a, %w, %wn, %c2) : (i64, i64, i64, i64) -> i64
      %dim = func.call @days_in_month(%y, %m) : (i64, i64) -> i64
      %inm = arith.cmpi sle, %dd, %dim : i64
      %a3 = func.call @t_expect(%a2, %inm, %c3) : (i64, i1, i64) -> i64
      scf.yield %a3, %w : i64, i64
    }
    // 1970-01-01 = 0 (Thursday), 2000-03-01 = 11017, 0000-03-01 =
    // -719468, -0001-01-01 = -719893.
    %c1970 = arith.constant 1970 : i64
    %c2000 = arith.constant 2000 : i64
    %c11017 = arith.constant 11017 : i64
    %cm719468 = arith.constant -719468 : i64
    %cm719893 = arith.constant -719893 : i64
    %cm1 = arith.constant -1 : i64
    %k0 = func.call @days_from_civil(%c1970, %c1, %c1) : (i64, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %a0 = func.call @t_expect_eq(%r#0, %k0, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %k1 = func.call @days_from_civil(%c2000, %c3, %c1) : (i64, i64, i64) -> i64
    %c11 = arith.constant 11 : i64
    %a1 = func.call @t_expect_eq(%a0, %k1, %c11017, %c11) : (i64, i64, i64, i64) -> i64
    %k2 = func.call @days_from_civil(%c0, %c3, %c1) : (i64, i64, i64) -> i64
    %c12 = arith.constant 12 : i64
    %a2 = func.call @t_expect_eq(%a1, %k2, %cm719468, %c12) : (i64, i64, i64, i64) -> i64
    %k3 = func.call @days_from_civil(%cm1, %c1, %c1) : (i64, i64, i64) -> i64
    %c13 = arith.constant 13 : i64
    %a3 = func.call @t_expect_eq(%a2, %k3, %cm719893, %c13) : (i64, i64, i64, i64) -> i64
    %w0 = func.call @weekday_from_days(%c0) : (i64) -> i64
    %c4 = arith.constant 4 : i64
    %c14 = arith.constant 14 : i64
    %a4 = func.call @t_expect_eq(%a3, %w0, %c4, %c14) : (i64, i64, i64, i64) -> i64
    // February 2024 29, 2100 28, 2000 29; April 30, December 31.
    %c2024 = arith.constant 2024 : i64
    %c2100 = arith.constant 2100 : i64
    %c4m = arith.constant 4 : i64
    %c12m = arith.constant 12 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %m1 = func.call @days_in_month(%c2024, %c2) : (i64, i64) -> i64
    %m2 = func.call @days_in_month(%c2100, %c2) : (i64, i64) -> i64
    %m3 = func.call @days_in_month(%c2000, %c2) : (i64, i64) -> i64
    %m4 = func.call @days_in_month(%c2024, %c4m) : (i64, i64) -> i64
    %m5 = func.call @days_in_month(%c2024, %c12m) : (i64, i64) -> i64
    %c15 = arith.constant 15 : i64
    %c16b = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %b1 = func.call @t_expect_eq(%a4, %m1, %c29, %c15) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @t_expect_eq(%b1, %m2, %c28, %c16b) : (i64, i64, i64, i64) -> i64
    %b3 = func.call @t_expect_eq(%b2, %m3, %c29, %c17) : (i64, i64, i64, i64) -> i64
    %b4 = func.call @t_expect_eq(%b3, %m4, %c30, %c18) : (i64, i64, i64, i64) -> i64
    %b5 = func.call @t_expect_eq(%b4, %m5, %c31, %c19) : (i64, i64, i64, i64) -> i64
    // civil_from_days of known days: 1970-01-01, 2000-01-01, 2024-02-29
    // (leap day), 2024-03-01, 1969-12-31 (negative count), 2100-03-01
    // (2100 is not leap), 0000-03-01.
    %kd = llvm.mlir.addressof @known_days : !llvm.ptr
    %c4k = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %b6 = scf.for %i = %c0 to %c7 step %c1 iter_args(%a = %b5) -> (i64) : i64 {
      %r0 = arith.muli %i, %c4k : i64
      %row = llvm.getelementptr %kd[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = func.call @ld(%row, %c0) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld(%row, %c1) : (!llvm.ptr, i64) -> i64
      %mk = func.call @ld(%row, %c2) : (!llvm.ptr, i64) -> i64
      %dk = func.call @ld(%row, %c3) : (!llvm.ptr, i64) -> i64
      %ys = arith.shli %y, %c16 : i64
      %ms = arith.shli %mk, %c8 : i64
      %wk0 = arith.ori %ys, %ms : i64
      %wk = arith.ori %wk0, %dk : i64
      %g = func.call @civil_from_days(%d) : (i64) -> i64
      %k = arith.addi %c20, %i : i64
      %ak = func.call @t_expect_eq(%a, %g, %wk, %k) : (i64, i64, i64, i64) -> i64
      scf.yield %ak : i64
    }
    return %b6 : i64
  }
  llvm.mlir.global internal constant @known_days(dense<[0, 1970, 1, 1, 10957, 2000, 1, 1, 19782, 2024, 2, 29, 19783, 2024, 3, 1, -1, 1969, 12, 31, 47541, 2100, 3, 1, -719468, 0, 3, 1]> : tensor<28xi64>) : !llvm.array<28 x i64>

  // Formatting cases: (zone, unix_s, pattern, expected).
  llvm.mlir.global internal constant @f_bar("%a %-d %b  %H:%M\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_bar("Sat 19 Dec  14:05") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_lock("%A, %-d %B\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_lock("Saturday, 19 December") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_clock("%H:%M\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_clock("14:05") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_iso("%Y-%m-%dT%H:%M:%S%:z\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_iso("2026-12-19T14:05:00+00:00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_cet("%FT%T%:z %Z %z\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_cet("2026-12-19T15:05:00+01:00 CET +0100") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_ind("%T %Z %:z\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_ind("19:35:00 +0530 +05:30") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_nst("%R %z\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_nst("10:35 -0330") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_pad("%d|%-d|%e|%j|%-j|%u|%m|%-m|%H|%-H|%M|%-M|%S|%-S|%y\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_pad("05|5| 5|005|5|1|01|1|03|3|04|4|05|5|26") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_y("%Y %F\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_y1("0001 0001-01-01") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_y0("0000 0000-01-01") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_yneg("%Y|%-Y|%y|%-y\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_yneg("-0001|-1|99|99") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_http("%a, %d %b %Y %H:%M:%S GMT\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_http("Sun, 06 Nov 1994 08:49:37 GMT") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_pct("100%%\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_pct("100%") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_names("%A%B%a%b\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_names("SundayJanuarySunJanMondayFebruaryMonFebTuesdayMarchTueMarWednesdayAprilWedAprThursdayMayThuMayFridayJuneFriJunSaturdayJulySatJulSundayAugustSunAugMondaySeptemberMonSepTuesdayOctoberTueOctWednesdayNovemberWedNovThursdayDecemberThuDec") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_badq("%Q\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_badend("abc%\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_badcolon("%:d\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_trunc("14:0\00") {alignment = 1 : i64}

  // Formats unix_s in zone z with pattern; compares with want (n bytes,
  // NUL after it).
  func.func private @fmt_case(%acc: i64, %zones: !llvm.ptr, %z: i64, %t: i64, %pat: !llvm.ptr, %want: !llvm.ptr, %n: i64, %code: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %tzsz = layout.size @tz
    %tmsz = layout.size @tm_local
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %o = arith.muli %z, %tzsz : i64
    %zp = llvm.getelementptr %zones[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %e = func.call @tz_local(%zp, %t, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %l = func.call @time_fmt(%buf, %c64, %pat, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%acc, %l, %n, %code) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %np = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nb = llvm.load %np : !llvm.ptr -> i8
    %z8 = arith.constant 0 : i8
    %nul = arith.cmpi eq, %nb, %z8 : i8
    %ok = arith.andi %same, %nul : i1
    %c1000 = arith.constant 1000 : i64
    %code2 = arith.addi %code, %c1000 : i64
    %a2 = func.call @t_expect(%a1, %ok, %code2) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  func.func @test_time_fmt() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %nz = arith.constant 15 : i64
    %tzsz = layout.size @tz
    %all = arith.muli %tzsz, %nz : i64
    %zones = llvm.alloca %all x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %p0 = scf.for %z = %c0 to %nz step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %z, %tzsz : i64
      %zp = llvm.getelementptr %zones[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = func.call @zone(%z, %zp) : (i64, !llvm.ptr) -> i64
      %a = arith.ori %acc, %r : i64
      scf.yield %a : i64
    }
    %c99 = arith.constant 99 : i64
    %a0 = func.call @t_expect_eq(%c0, %p0, %c0, %c99) : (i64, i64, i64, i64) -> i64
    // Zones: 0 UTC, 2 CET, 5 +0530, 7 NST.
    %t = arith.constant 1797689100 : i64
    %zcet = arith.constant 2 : i64
    %zind = arith.constant 5 : i64
    %znst = arith.constant 7 : i64
    %fb = llvm.mlir.addressof @f_bar : !llvm.ptr
    %wb = llvm.mlir.addressof @w_bar : !llvm.ptr
    %n17 = arith.constant 17 : i64
    %a1 = func.call @fmt_case(%a0, %zones, %c0, %t, %fb, %wb, %n17, %c1) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fl = llvm.mlir.addressof @f_lock : !llvm.ptr
    %wl = llvm.mlir.addressof @w_lock : !llvm.ptr
    %n21 = arith.constant 21 : i64
    %a2 = func.call @fmt_case(%a1, %zones, %c0, %t, %fl, %wl, %n21, %c2) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fc = llvm.mlir.addressof @f_clock : !llvm.ptr
    %wc = llvm.mlir.addressof @w_clock : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %a3 = func.call @fmt_case(%a2, %zones, %c0, %t, %fc, %wc, %c5, %c3) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fi = llvm.mlir.addressof @f_iso : !llvm.ptr
    %wi = llvm.mlir.addressof @w_iso : !llvm.ptr
    %n25 = arith.constant 25 : i64
    %c4 = arith.constant 4 : i64
    %a4 = func.call @fmt_case(%a3, %zones, %c0, %t, %fi, %wi, %n25, %c4) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fcet = llvm.mlir.addressof @f_cet : !llvm.ptr
    %wcet = llvm.mlir.addressof @w_cet : !llvm.ptr
    %n35 = arith.constant 35 : i64
    %a5 = func.call @fmt_case(%a4, %zones, %zcet, %t, %fcet, %wcet, %n35, %c5) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %find = llvm.mlir.addressof @f_ind : !llvm.ptr
    %wind = llvm.mlir.addressof @w_ind : !llvm.ptr
    %a6 = func.call @fmt_case(%a5, %zones, %zind, %t, %find, %wind, %n21, %c6) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fn = llvm.mlir.addressof @f_nst : !llvm.ptr
    %wn = llvm.mlir.addressof @w_nst : !llvm.ptr
    %n11 = arith.constant 11 : i64
    %a7 = func.call @fmt_case(%a6, %zones, %znst, %t, %fn, %wn, %n11, %c7) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // 2026-01-05 03:04:05 UTC, a Monday.
    %tpad = arith.constant 1767582245 : i64
    %fp = llvm.mlir.addressof @f_pad : !llvm.ptr
    %wp = llvm.mlir.addressof @w_pad : !llvm.ptr
    %n38 = arith.constant 38 : i64
    %c8 = arith.constant 8 : i64
    %a8 = func.call @fmt_case(%a7, %zones, %c0, %tpad, %fp, %wp, %n38, %c8) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Years 1, 0 and -1.
    %ty1 = arith.constant -62135596800 : i64
    %ty0 = arith.constant -62167219200 : i64
    %tyn = arith.constant -62198755200 : i64
    %fy = llvm.mlir.addressof @f_y : !llvm.ptr
    %wy1 = llvm.mlir.addressof @w_y1 : !llvm.ptr
    %wy0 = llvm.mlir.addressof @w_y0 : !llvm.ptr
    %n15 = arith.constant 15 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %a9 = func.call @fmt_case(%a8, %zones, %c0, %ty1, %fy, %wy1, %n15, %c9) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a10 = func.call @fmt_case(%a9, %zones, %c0, %ty0, %fy, %wy0, %n15, %c10) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fyn = llvm.mlir.addressof @f_yneg : !llvm.ptr
    %wyn = llvm.mlir.addressof @w_yneg : !llvm.ptr
    %n14 = arith.constant 14 : i64
    %a11 = func.call @fmt_case(%a10, %zones, %c0, %tyn, %fyn, %wyn, %n14, %c11) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // RFC 9110's IMF-fixdate example, and "%%".
    %thttp = arith.constant 784111777 : i64
    %fh = llvm.mlir.addressof @f_http : !llvm.ptr
    %wh = llvm.mlir.addressof @w_http : !llvm.ptr
    %n29 = arith.constant 29 : i64
    %c12 = arith.constant 12 : i64
    %a12 = func.call @fmt_case(%a11, %zones, %c0, %thttp, %fh, %wh, %n29, %c12) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fpc = llvm.mlir.addressof @f_pct : !llvm.ptr
    %wpc = llvm.mlir.addressof @w_pct : !llvm.ptr
    %c13 = arith.constant 13 : i64
    %a13 = func.call @fmt_case(%a12, %zones, %c0, %t, %fpc, %wpc, %c4, %c13) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Every weekday and month name (@names_case).
    %a14 = func.call @names_case(%a13, %zones) : (i64, !llvm.ptr) -> i64
    // Errors.
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %tmsz = layout.size @tm_local
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e0 = func.call @tz_local(%zones, %t, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %fq = llvm.mlir.addressof @f_badq : !llvm.ptr
    %fe = llvm.mlir.addressof @f_badend : !llvm.ptr
    %fcol = llvm.mlir.addressof @f_badcolon : !llvm.ptr
    %r1 = func.call @time_fmt(%buf, %c64, %fq, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %r2 = func.call @time_fmt(%buf, %c64, %fe, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %r3 = func.call @time_fmt(%buf, %c64, %fcol, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %b1 = func.call @t_expect_eq(%a14, %r1, %einval, %c20) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @t_expect_eq(%b1, %r2, %einval, %c21) : (i64, i64, i64, i64) -> i64
    %b3 = func.call @t_expect_eq(%b2, %r3, %einval, %c22) : (i64, i64, i64, i64) -> i64
    // "%H:%M" needs 6 bytes: cap 5 truncates, cap 6 fits.
    %r4 = func.call @time_fmt(%buf, %c5, %fc, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %b4 = func.call @t_expect_eq(%b3, %r4, %enospc, %c23) : (i64, i64, i64, i64) -> i64
    %wt = llvm.mlir.addressof @w_trunc : !llvm.ptr
    %tr = func.call @t_memeq(%buf, %wt, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %b5 = func.call @t_expect(%b4, %tr, %c24) : (i64, i1, i64) -> i64
    %r5 = func.call @time_fmt(%buf, %c6, %fc, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %b6 = func.call @t_expect_eq(%b5, %r5, %c5, %c25) : (i64, i64, i64, i64) -> i64
    return %b6 : i64
  }

  // "%A%B%a%b" for twelve noons UTC of 2026: day k lies in month k + 1
  // on weekday k mod 7 (the first such day of the month).
  llvm.mlir.global internal constant @names_days(dense<[1767528000, 1770033600, 1772539200, 1775044800, 1778155200, 1780660800, 1783166400, 1785672000, 1788782400, 1791288000, 1793793600, 1796299200]> : tensor<12xi64>) : !llvm.array<12 x i64>

  func.func private @names_case(%acc: i64, %zones: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %buf = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %tmsz = layout.size @tm_local
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %days = llvm.mlir.addressof @names_days : !llvm.ptr
    %fmt = llvm.mlir.addressof @f_names : !llvm.ptr
    %len = scf.for %k = %c0 to %c12 step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
      %t = func.call @ld(%days, %k) : (!llvm.ptr, i64) -> i64
      %e = func.call @tz_local(%zones, %t, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %dst = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = func.call @time_fmt(%dst, %c64, %fmt, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %p1 = arith.addi %pos, %n : i64
      scf.yield %p1 : i64
    }
    %want = llvm.mlir.addressof @w_names : !llvm.ptr
    %n = arith.constant 232 : i64
    %c30 = arith.constant 30 : i64
    %a1 = func.call @t_expect_eq(%acc, %len, %n, %c30) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c31 = arith.constant 31 : i64
    %a2 = func.call @t_expect(%a1, %same, %c31) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  // The boot command line of the test runs has no tz=: UTC.
  func.func @test_tz_boot_default() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %tzsz = layout.size @tz
    %tz = llvm.alloca %tzsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = func.call @tz_boot(%tz) : (!llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %e, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %so = layout.addr %tz, @tz::@std_off : !llvm.ptr
    %hd = layout.addr %tz, @tz::@has_dst : !llvm.ptr
    %v0 = func.call @ld32(%so) : (!llvm.ptr) -> i64
    %v1 = func.call @ld32(%hd) : (!llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %v0, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %v1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }
}
