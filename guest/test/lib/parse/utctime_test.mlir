// der_utctime_parse / der_gentime_parse: 2024 and 2025 UTCTime values,
// a 2050 GeneralizedTime, and wrong lengths; leap seconds (second 60):
// accepted at the IERS-listed insertions 1972-06-30, 1998-12-31,
// 2015-06-30 and 2016-12-31 (Unix time of the following midnight, second
// kept as 60), rejected at 23:58:60, on unlisted month ends (2015-12-31,
// 2026-12-31), on a non-month-end and as second 61; calendar validity
// (leap days, month lengths, month 13) and the seconds-less UTCTime form.
module {
  llvm.func @der_gentime_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @der_utctime_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @uc_ok("utctime: ok\0A\00")
  llvm.mlir.global internal constant @uc_bad("utctime: BAD\0A\00")
  llvm.mlir.global internal constant @uc_nb("240101000000Z") {alignment = 16 : i64}
  llvm.mlir.global internal constant @uc_na("250101000000Z") {alignment = 16 : i64}
  llvm.mlir.global internal constant @uc_expnb(dense<[2024, 1, 1, 0, 0, 0, 1704067200]> : tensor<7xi64>) {alignment = 32 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @uc_expna(dense<[2025, 1, 1, 0, 0, 0, 1735689600]> : tensor<7xi64>) {alignment = 32 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global external @uc_out(dense<0> : tensor<7xi64>) {alignment = 32 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @gt_ok("gentime: ok\0A\00")
  llvm.mlir.global internal constant @gt_bad("gentime: BAD\0A\00")
  llvm.mlir.global internal constant @gt_v("20500101000000Z") {alignment = 16 : i64}
  // (kind 0 UTCTime / 1 GeneralizedTime, expected Unix time or -1), text.
  llvm.mlir.global internal constant @lp_case(dense<[0, 1483228800, 1, 78796800, 1, 1435708800, 0, 915148800, 1, -1, 1, -1, 1, -1, 1, -1, 0, -1, 1, 1483228800]> : tensor<20xi64>) {addr_space = 0 : i32} : !llvm.array<20 x i64>
  llvm.mlir.global internal constant @lp_text("161231235960Z\0019720630235960Z\0020150630235960Z\00981231235960Z\0020151231235960Z\0020161231235860Z\0020161230235960Z\0020261231235960Z\00161231235961Z\0020170101000000Z\00") {addr_space = 0 : i32}
  // Calendar validity: (kind, expected Unix time or -1), text: leap days
  // 2024-02-29 and 2000-02-29 accepted, 2023-02-29, 2024-02-30, 2024-04-31,
  // 2100-02-29, 1999-06-31 and month 13 rejected, 2024-12-31 23:59:59
  // accepted, the seconds-less UTCTime form (not DER) rejected.
  llvm.mlir.global internal constant @dt_case(dense<[0, 1709208000, 0, -1, 0, -1, 0, -1, 0, 1735689599, 1, 951825600, 1, -1, 0, -1, 0, -1, 1, -1]> : tensor<20xi64>) {addr_space = 0 : i32} : !llvm.array<20 x i64>
  llvm.mlir.global internal constant @dt_text("240229120000Z\00230229120000Z\00240230120000Z\00240431120000Z\00241231235959Z\0020000229120000Z\0021000229120000Z\002401011200Z\00241301000000Z\0019990631000000Z\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @gt_exp(dense<[2050, 1, 1, 0, 0, 0, 2524608000]> : tensor<7xi64>) {alignment = 32 : i64} : !llvm.array<7 x i64>

  func.func @test_utctime_der_utctime() -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c56 = arith.constant 56 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %out = llvm.mlir.addressof @uc_out : !llvm.ptr
    %nb = llvm.mlir.addressof @uc_nb : !llvm.ptr
    %na = llvm.mlir.addressof @uc_na : !llvm.ptr
    %expnb = llvm.mlir.addressof @uc_expnb : !llvm.ptr
    %expna = llvm.mlir.addressof @uc_expna : !llvm.ptr
    %r1 = llvm.call @der_utctime_parse(%nb, %c13, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %d1 = llvm.call @memcmp(%out, %expnb, %c56) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r2 = llvm.call @der_utctime_parse(%na, %c13, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %d2 = llvm.call @memcmp(%out, %expna, %c56) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r3 = llvm.call @der_utctime_parse(%na, %c14, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.cmpi eq, %r1, %c7 : i64
    %k2 = arith.cmpi eq, %d1, %z32 : i32
    %k3 = arith.cmpi eq, %r2, %c7 : i64
    %k4 = arith.cmpi eq, %d2, %z32 : i32
    %k5 = arith.cmpi eq, %r3, %cm1 : i64
    %a1 = arith.andi %k1, %k2 : i1
    %a2 = arith.andi %a1, %k3 : i1
    %a3 = arith.andi %a2, %k4 : i1
    %pass = arith.andi %a3, %k5 : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @uc_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @uc_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  func.func @test_utctime_der_gentime() -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c56 = arith.constant 56 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %out = llvm.mlir.addressof @uc_out : !llvm.ptr
    %v = llvm.mlir.addressof @gt_v : !llvm.ptr
    %exp = llvm.mlir.addressof @gt_exp : !llvm.ptr
    %r1 = llvm.call @der_gentime_parse(%v, %c15, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %d1 = llvm.call @memcmp(%out, %exp, %c56) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r2 = llvm.call @der_gentime_parse(%v, %c14, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.cmpi eq, %r1, %c7 : i64
    %k2 = arith.cmpi eq, %d1, %z32 : i32
    %k3 = arith.cmpi eq, %r2, %cm1 : i64
    %a1 = arith.andi %k1, %k2 : i1
    %pass = arith.andi %a1, %k3 : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @gt_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @gt_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  // Fails with 1 + i (result or Unix time) or 101 + i (second not kept as
  // 60) for the first bad case i.
  func.func @test_utctime_leap_second() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c60 = arith.constant 60 : i64
    %c101 = arith.constant 101 : i64
    %cm1 = arith.constant -1 : i64
    %cases = llvm.mlir.addressof @lp_case : !llvm.ptr
    %text = llvm.mlir.addressof @lp_text : !llvm.ptr
    %out = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %c10 step %c1 iter_args(%off = %c0, %acc = %c0) -> (i64, i64) : i64 {
      %ki = arith.muli %i, %c2 : i64
      %kp = llvm.getelementptr %cases[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kind = llvm.load %kp : !llvm.ptr -> i64
      %wi = arith.addi %ki, %c1 : i64
      %wp = llvm.getelementptr %cases[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %want = llvm.load %wp : !llvm.ptr -> i64
      %s = llvm.getelementptr %text[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
      %gen = arith.cmpi eq, %kind, %c1 : i64
      %rc = scf.if %gen -> (i64) {
        %g = llvm.call @der_gentime_parse(%s, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %g : i64
      } else {
        %u = llvm.call @der_utctime_parse(%s, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %u : i64
      }
      %up = llvm.getelementptr %out[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %unix = llvm.load %up : !llvm.ptr -> i64
      %sp = llvm.getelementptr %out[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %sec = llvm.load %sp : !llvm.ptr -> i64
      %reject = arith.cmpi eq, %want, %cm1 : i64
      %got = arith.select %reject, %rc, %unix : i64
      %rcok = arith.cmpi eq, %rc, %c7 : i64
      %accept = arith.cmpi ne, %want, %cm1 : i64
      %rcfine = arith.cmpi eq, %rcok, %accept : i1
      %vok = arith.cmpi eq, %got, %want : i64
      %ok = arith.andi %rcfine, %vok : i1
      %code = arith.addi %i, %c1 : i64
      %a1 = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
      // Every accepted case but the last (a plain 00:00:00) is a :60.
      %c9 = arith.constant 9 : i64
      %notlast = arith.cmpi ne, %i, %c9 : i64
      %chk60 = arith.andi %accept, %notlast : i1
      %is60 = arith.cmpi eq, %sec, %c60 : i64
      %t = arith.constant true
      %skip = arith.xori %chk60, %t : i1
      %okc = arith.ori %skip, %is60 : i1
      %code2 = arith.addi %i, %c101 : i64
      %a2 = func.call @t_expect(%a1, %okc, %code2) : (i64, i1, i64) -> i64
      %n1 = arith.addi %n, %c1 : i64
      %off1 = arith.addi %off, %n1 : i64
      scf.yield %off1, %a2 : i64, i64
    }
    return %r#1 : i64
  }

  // Fails with 1 + i for the first case i whose result or Unix time differs.
  func.func @test_utctime_dates() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %cases = llvm.mlir.addressof @dt_case : !llvm.ptr
    %text = llvm.mlir.addressof @dt_text : !llvm.ptr
    %out = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %c10 step %c1 iter_args(%off = %c0, %acc = %c0) -> (i64, i64) : i64 {
      %ki = arith.muli %i, %c2 : i64
      %kp = llvm.getelementptr %cases[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kind = llvm.load %kp : !llvm.ptr -> i64
      %wi = arith.addi %ki, %c1 : i64
      %wp = llvm.getelementptr %cases[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %want = llvm.load %wp : !llvm.ptr -> i64
      %s = llvm.getelementptr %text[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
      %gen = arith.cmpi eq, %kind, %c1 : i64
      %rc = scf.if %gen -> (i64) {
        %g = llvm.call @der_gentime_parse(%s, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %g : i64
      } else {
        %u = llvm.call @der_utctime_parse(%s, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %u : i64
      }
      %up = llvm.getelementptr %out[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %unix = llvm.load %up : !llvm.ptr -> i64
      %reject = arith.cmpi eq, %want, %cm1 : i64
      %got = arith.select %reject, %rc, %unix : i64
      %rcok = arith.cmpi eq, %rc, %c7 : i64
      %accept = arith.cmpi ne, %want, %cm1 : i64
      %rcfine = arith.cmpi eq, %rcok, %accept : i1
      %vok = arith.cmpi eq, %got, %want : i64
      %ok = arith.andi %rcfine, %vok : i1
      %code = arith.addi %i, %c1 : i64
      %a1 = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
      %n1 = arith.addi %n, %c1 : i64
      %off1 = arith.addi %off, %n1 : i64
      scf.yield %off1, %a1 : i64, i64
    }
    return %r#1 : i64
  }
}
