// X25519 tests; vectors copied from RFC 7748 §5.2 and §6.1.
// test_x25519_rate prints the cost of one X25519 ("x25519: <ns> ns") for
// the implementation the CPU selects (4 x 64-bit MULX/ADX limbs with BMI2
// and ADX, 5 x 51-bit limbs otherwise: compare the base and cpu-legacy
// logs).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @x25519(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_rate("x25519: \00")
  llvm.mlir.global internal constant @m_ns(" ns\0A\00")
  llvm.mlir.global internal constant @x_k1("\A5\46\E3\6B\F0\52\7C\9D\3B\16\15\4B\82\46\5E\DD\62\14\4C\0A\C1\FC\5A\18\50\6A\22\44\BA\44\9A\C4")
  llvm.mlir.global internal constant @x_u1("\E6\DB\68\67\58\30\30\DB\35\94\C1\A4\24\B1\5F\7C\72\66\24\EC\26\B3\35\3B\10\A9\03\A6\D0\AB\1C\4C")
  llvm.mlir.global internal constant @x_o1("\C3\DA\55\37\9D\E9\C6\90\8E\94\EA\4D\F2\8D\08\4F\32\EC\CF\03\49\1C\71\F7\54\B4\07\55\77\A2\85\52")
  llvm.mlir.global internal constant @x_k2("\4B\66\E9\D4\D1\B4\67\3C\5A\D2\26\91\95\7D\6A\F5\C1\1B\64\21\E0\EA\01\D4\2C\A4\16\9E\79\18\BA\0D")
  llvm.mlir.global internal constant @x_u2("\E5\21\0F\12\78\68\11\D3\F4\B7\95\9D\05\38\AE\2C\31\DB\E7\10\6F\C0\3C\3E\FC\4C\D5\49\C7\15\A4\93")
  llvm.mlir.global internal constant @x_o2("\95\CB\DE\94\76\E8\90\7D\7A\AD\E4\5C\B4\B8\73\F8\8B\59\5A\68\79\9F\A1\52\E6\F8\F7\64\7A\AC\79\57")
  llvm.mlir.global internal constant @x_it1("\42\2C\8E\7A\62\27\D7\BC\A1\35\0B\3E\2B\B7\27\9F\78\97\B8\7B\B6\85\4B\78\3C\60\E8\03\11\AE\30\79")
  llvm.mlir.global internal constant @x_it1000("\68\4C\F5\9B\A8\33\09\55\28\00\EF\56\6F\2F\4D\3C\1C\38\87\C4\93\60\E3\87\5F\2E\B9\4D\99\53\2C\51")
  llvm.mlir.global internal constant @x_a("\77\07\6D\0A\73\18\A5\7D\3C\16\C1\72\51\B2\66\45\DF\4C\2F\87\EB\C0\99\2A\B1\77\FB\A5\1D\B9\2C\2A")
  llvm.mlir.global internal constant @x_apub("\85\20\F0\09\89\30\A7\54\74\8B\7D\DC\B4\3E\F7\5A\0D\BF\3A\0D\26\38\1A\F4\EB\A4\A9\8E\AA\9B\4E\6A")
  llvm.mlir.global internal constant @x_b("\5D\AB\08\7E\62\4A\8A\4B\79\E1\7F\8B\83\80\0E\E6\6F\3B\B1\29\26\18\B6\FD\1C\2F\8B\27\FF\88\E0\EB")
  llvm.mlir.global internal constant @x_bpub("\DE\9E\DB\7D\7B\7D\C1\B4\D3\5B\61\C2\EC\E4\35\37\3F\83\43\C8\5B\78\67\4D\AD\FC\7E\14\6F\88\2B\4F")
  llvm.mlir.global internal constant @x_shared("\4A\5D\9D\5B\A4\CE\2D\E1\72\8E\3B\F4\80\35\0F\25\E0\7E\21\C9\47\D1\9E\33\76\F0\9B\3C\1E\16\17\42")
  llvm.mlir.global internal constant @x_zero("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")

  // RFC 7748 §5.2 X25519 test vectors (u with bit 255 set in the second).
  func.func @test_x25519_rfc7748_vectors() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v4 = llvm.mlir.addressof @x_k1 : !llvm.ptr
    %v5 = llvm.mlir.addressof @x_u1 : !llvm.ptr
    %v6 = llvm.call @x25519(%v2, %v4, %v5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v7 = arith.constant 1 : i64
    %v8 = arith.cmpi eq, %v6, %v7 : i64
    %v9 = arith.constant 1 : i64
    %v10 = func.call @t_expect(%v1, %v8, %v9) : (i64, i1, i64) -> i64
    %v11 = llvm.mlir.addressof @x_o1 : !llvm.ptr
    %v12 = arith.constant 32 : i64
    %v13 = func.call @t_memeq(%v2, %v11, %v12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v14 = arith.constant 2 : i64
    %v15 = func.call @t_expect(%v10, %v13, %v14) : (i64, i1, i64) -> i64
    %v16 = llvm.mlir.addressof @x_k2 : !llvm.ptr
    %v17 = llvm.mlir.addressof @x_u2 : !llvm.ptr
    %v18 = llvm.call @x25519(%v2, %v16, %v17) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v19 = arith.constant 1 : i64
    %v20 = arith.cmpi eq, %v18, %v19 : i64
    %v21 = arith.constant 3 : i64
    %v22 = func.call @t_expect(%v15, %v20, %v21) : (i64, i1, i64) -> i64
    %v23 = llvm.mlir.addressof @x_o2 : !llvm.ptr
    %v24 = arith.constant 32 : i64
    %v25 = func.call @t_memeq(%v2, %v23, %v24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v26 = arith.constant 4 : i64
    %v27 = func.call @t_expect(%v22, %v25, %v26) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    return %v27 : i64
  }

  // RFC 7748 §5.2 iterated test: k = u = 9, (k, u) <- (X25519(k, u), k);
  // values after 1 and 1,000 iterations.
  func.func @test_x25519_iterated() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 32 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v7 = arith.constant 32 : i64
    %v6 = llvm.call @alloc_zeroed(%v7) : (i64) -> !llvm.ptr
    %v8 = arith.constant 32 : i64
    %v9 = arith.constant 9 : i8
    llvm.store %v9, %v2 : i8, !llvm.ptr
    %v10 = arith.constant 9 : i8
    llvm.store %v10, %v4 : i8, !llvm.ptr
    %v11 = llvm.call @x25519(%v6, %v2, %v4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v12 = llvm.mlir.addressof @x_it1 : !llvm.ptr
    %v13 = arith.constant 32 : i64
    %v14 = func.call @t_memeq(%v6, %v12, %v13) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v15 = arith.constant 1 : i64
    %v16 = func.call @t_expect(%v1, %v14, %v15) : (i64, i1, i64) -> i64
    %v17 = arith.constant 0 : i64
    %v18 = arith.constant 1 : i64
    %v19 = arith.constant 1000 : i64
    "llvm.intr.memcpy"(%v4, %v2, %v8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    "llvm.intr.memcpy"(%v2, %v6, %v8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %i = %v18 to %v19 step %v18 : i64 {
      %r = llvm.call @x25519(%v6, %v2, %v4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      "llvm.intr.memcpy"(%v4, %v2, %v8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      "llvm.intr.memcpy"(%v2, %v6, %v8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %v20 = llvm.mlir.addressof @x_it1000 : !llvm.ptr
    %v21 = arith.constant 32 : i64
    %v22 = func.call @t_memeq(%v2, %v20, %v21) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v23 = arith.constant 2 : i64
    %v24 = func.call @t_expect(%v16, %v22, %v23) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    return %v24 : i64
  }

  // RFC 7748 §6.1 Diffie-Hellman: both public keys and the shared secret
  // from either side; u = 0 (small order) yields all zero and result 0.
  func.func @test_x25519_dh() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 32 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @x_a : !llvm.ptr
    %v7 = llvm.call @x25519_base(%v2, %v6) : (!llvm.ptr, !llvm.ptr) -> i64
    %v8 = arith.constant 1 : i64
    %v9 = arith.cmpi eq, %v7, %v8 : i64
    %v10 = arith.constant 1 : i64
    %v11 = func.call @t_expect(%v1, %v9, %v10) : (i64, i1, i64) -> i64
    %v12 = llvm.mlir.addressof @x_apub : !llvm.ptr
    %v13 = arith.constant 32 : i64
    %v14 = func.call @t_memeq(%v2, %v12, %v13) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v15 = arith.constant 2 : i64
    %v16 = func.call @t_expect(%v11, %v14, %v15) : (i64, i1, i64) -> i64
    %v17 = llvm.mlir.addressof @x_b : !llvm.ptr
    %v18 = llvm.call @x25519_base(%v2, %v17) : (!llvm.ptr, !llvm.ptr) -> i64
    %v19 = llvm.mlir.addressof @x_bpub : !llvm.ptr
    %v20 = arith.constant 32 : i64
    %v21 = func.call @t_memeq(%v2, %v19, %v20) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v22 = arith.constant 3 : i64
    %v23 = func.call @t_expect(%v16, %v21, %v22) : (i64, i1, i64) -> i64
    %v24 = llvm.mlir.addressof @x_a : !llvm.ptr
    %v25 = llvm.mlir.addressof @x_bpub : !llvm.ptr
    %v26 = llvm.call @x25519(%v4, %v24, %v25) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v27 = arith.constant 1 : i64
    %v28 = arith.cmpi eq, %v26, %v27 : i64
    %v29 = arith.constant 4 : i64
    %v30 = func.call @t_expect(%v23, %v28, %v29) : (i64, i1, i64) -> i64
    %v31 = llvm.mlir.addressof @x_shared : !llvm.ptr
    %v32 = arith.constant 32 : i64
    %v33 = func.call @t_memeq(%v4, %v31, %v32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v34 = arith.constant 5 : i64
    %v35 = func.call @t_expect(%v30, %v33, %v34) : (i64, i1, i64) -> i64
    %v36 = llvm.mlir.addressof @x_b : !llvm.ptr
    %v37 = llvm.mlir.addressof @x_apub : !llvm.ptr
    %v38 = llvm.call @x25519(%v4, %v36, %v37) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v39 = llvm.mlir.addressof @x_shared : !llvm.ptr
    %v40 = arith.constant 32 : i64
    %v41 = func.call @t_memeq(%v4, %v39, %v40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v42 = arith.constant 6 : i64
    %v43 = func.call @t_expect(%v35, %v41, %v42) : (i64, i1, i64) -> i64
    %v44 = llvm.mlir.addressof @x_a : !llvm.ptr
    %v45 = llvm.mlir.addressof @x_zero : !llvm.ptr
    %v46 = llvm.call @x25519(%v4, %v44, %v45) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v47 = arith.constant 0 : i64
    %v48 = arith.cmpi eq, %v46, %v47 : i64
    %v49 = arith.constant 7 : i64
    %v50 = func.call @t_expect(%v43, %v48, %v49) : (i64, i1, i64) -> i64
    %v51 = llvm.mlir.addressof @x_zero : !llvm.ptr
    %v52 = arith.constant 32 : i64
    %v53 = func.call @t_memeq(%v4, %v51, %v52) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v54 = arith.constant 8 : i64
    %v55 = func.call @t_expect(%v50, %v53, %v54) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    return %v55 : i64
  }

  // 512 chained ladders (each output is the next input), timed.
  func.func @test_x25519_rate() -> i64 attributes {test.cases = "base,cpu-legacy"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %n = arith.constant 512 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %k = llvm.mlir.addressof @x_k1 : !llvm.ptr
    %u = llvm.mlir.addressof @x_u1 : !llvm.ptr
    "llvm.intr.memcpy"(%buf, %u, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %okall = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c1) -> (i64) : i64 {
      %ok = llvm.call @x25519(%buf, %k, %buf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %b = arith.andi %a, %ok : i64
      scf.yield %b : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %per = arith.divui %dt, %n : i64
    %m = llvm.mlir.addressof @m_rate : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%per) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %good = arith.cmpi eq, %okall, %c1 : i64
    %r = arith.select %good, %c0, %c1 : i64
    return %r : i64
  }
}
