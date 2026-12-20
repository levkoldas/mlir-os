// b32_encode / b32_decode (RFC 4648 sec. 10 vectors "foo", "foob") and
// rejection of bad characters, non-zero tail bits, misplaced or excess
// padding, and lengths that are not a multiple of 8.
module {
  llvm.func @b32_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @b32_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @b32_ok("base32: ok\0A\00")
  llvm.mlir.global internal constant @b32_bad("base32: BAD\0A\00")
  llvm.mlir.global internal constant @b32_msg("foo")
  llvm.mlir.global internal constant @b32_expect("MZXW6===")
  llvm.mlir.global external @b32_out(dense<0> : tensor<16xi8>) {alignment = 16 : i64} : !llvm.array<16 x i8>
  llvm.mlir.global external @b32_dec(dense<0> : tensor<8xi8>) {alignment = 16 : i64} : !llvm.array<8 x i8>
  llvm.mlir.global internal constant @b32_badchar("MZXW6!=?") {alignment = 16 : i64}
  llvm.mlir.global internal constant @b32_badtail("MZXW7===") {alignment = 16 : i64}
  llvm.mlir.global internal constant @b32_datapad("MZXW6=ZZ") {alignment = 16 : i64}
  llvm.mlir.global internal constant @b32_allpad("========") {alignment = 16 : i64}
  llvm.mlir.global internal constant @b32_onebyte("MY======") {alignment = 16 : i64}
  llvm.mlir.global internal constant @b32_foob("foob") {alignment = 1 : i64}
  llvm.mlir.global internal constant @b32_foob_expect("MZXW6YQ=") {alignment = 1 : i64}
  llvm.mlir.global internal constant @b32_at("MZ@W6===") {alignment = 16 : i64}
  llvm.mlir.global internal constant @b32_eight("MZ8W6===") {alignment = 16 : i64}

  func.func @test_base32_b32() -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c1 = arith.constant 1 : i64
    %g_b32_msg = llvm.mlir.addressof @b32_msg : !llvm.ptr
    %g_b32_out = llvm.mlir.addressof @b32_out : !llvm.ptr
    %g_b32_expect = llvm.mlir.addressof @b32_expect : !llvm.ptr
    %g_b32_dec = llvm.mlir.addressof @b32_dec : !llvm.ptr
    %g_b32_foob = llvm.mlir.addressof @b32_foob : !llvm.ptr
    %g_b32_foob_expect = llvm.mlir.addressof @b32_foob_expect : !llvm.ptr
    %g_b32_badchar = llvm.mlir.addressof @b32_badchar : !llvm.ptr
    %g_b32_badtail = llvm.mlir.addressof @b32_badtail : !llvm.ptr
    %g_b32_datapad = llvm.mlir.addressof @b32_datapad : !llvm.ptr
    %g_b32_allpad = llvm.mlir.addressof @b32_allpad : !llvm.ptr
    %g_b32_onebyte = llvm.mlir.addressof @b32_onebyte : !llvm.ptr
    %g_b32_at = llvm.mlir.addressof @b32_at : !llvm.ptr
    %g_b32_eight = llvm.mlir.addressof @b32_eight : !llvm.ptr
    %v1 = llvm.call @b32_encode(%g_b32_msg, %c3, %g_b32_out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e2 = arith.cmpi eq, %v1, %c8 : i64
    %v3 = llvm.call @memcmp(%g_b32_out, %g_b32_expect, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e4 = arith.cmpi eq, %v3, %c0_i32 : i32
    %v5 = llvm.call @b32_decode(%g_b32_expect, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v6 = llvm.call @memcmp(%g_b32_dec, %g_b32_msg, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e7 = arith.cmpi eq, %v5, %c3 : i64
    %e8 = arith.cmpi eq, %v6, %c0_i32 : i32
    %v9 = llvm.call @b32_encode(%g_b32_foob, %c4, %g_b32_out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e10 = arith.cmpi eq, %v9, %c8 : i64
    %v11 = llvm.call @memcmp(%g_b32_out, %g_b32_foob_expect, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e12 = arith.cmpi eq, %v11, %c0_i32 : i32
    %v13 = llvm.call @b32_decode(%g_b32_badchar, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v14 = llvm.call @b32_decode(%g_b32_badtail, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v15 = llvm.call @b32_decode(%g_b32_datapad, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v16 = llvm.call @b32_decode(%g_b32_allpad, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v17 = llvm.call @b32_decode(%g_b32_onebyte, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v18 = llvm.call @b32_decode(%g_b32_expect, %c7, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v19 = llvm.call @b32_decode(%g_b32_at, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v20 = llvm.call @b32_decode(%g_b32_eight, %c8, %g_b32_dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e21 = arith.cmpi eq, %v13, %cm1 : i64
    %e22 = arith.cmpi eq, %v14, %cm1 : i64
    %e23 = arith.cmpi eq, %v15, %cm1 : i64
    %e24 = arith.cmpi eq, %v16, %cm1 : i64
    %e25 = arith.cmpi eq, %v17, %c1 : i64
    %e26 = arith.cmpi eq, %v18, %cm1 : i64
    %e27 = arith.cmpi eq, %v19, %cm1 : i64
    %e28 = arith.cmpi eq, %v20, %cm1 : i64
    %all0 = arith.andi %e2, %e4 : i1
    %all1 = arith.andi %all0, %e7 : i1
    %all2 = arith.andi %all1, %e8 : i1
    %all3 = arith.andi %all2, %e10 : i1
    %all4 = arith.andi %all3, %e12 : i1
    %all5 = arith.andi %all4, %e21 : i1
    %all6 = arith.andi %all5, %e22 : i1
    %all7 = arith.andi %all6, %e23 : i1
    %all8 = arith.andi %all7, %e24 : i1
    %all9 = arith.andi %all8, %e25 : i1
    %all10 = arith.andi %all9, %e26 : i1
    %all11 = arith.andi %all10, %e27 : i1
    %pass = arith.andi %all11, %e28 : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @b32_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @b32_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
