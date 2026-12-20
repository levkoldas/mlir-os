// GF(2^255 - 19) arithmetic tests (expected values from Python integers).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @fe25519_frombytes(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_tobytes(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_mul(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_sq(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_invert(!llvm.ptr, !llvm.ptr)
  llvm.mlir.global internal constant @fe_in0("\EC\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\7F")
  llvm.mlir.global internal constant @fe_canon0("\EC\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\7F")
  llvm.mlir.global internal constant @fe_inv0("\EC\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\7F")
  llvm.mlir.global internal constant @fe_sq0("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_in1("\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\7F")
  llvm.mlir.global internal constant @fe_canon1("\12\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_inv1("\89\E3\38\8E\E3\38\8E\E3\38\8E\E3\38\8E\E3\38\8E\E3\38\8E\E3\38\8E\E3\38\8E\E3\38\8E\E3\38\8E\23")
  llvm.mlir.global internal constant @fe_sq1("\44\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_in2("\ED\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\7F")
  llvm.mlir.global internal constant @fe_canon2("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_inv2("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_sq2("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_in3("\15\81\39\6E\B1\C9\BE\46\32\1B\E4\27\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_canon3("\15\81\39\6E\B1\C9\BE\46\32\1B\E4\27\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_inv3("\DF\EE\A6\95\4C\DC\12\73\B7\EC\2D\34\37\52\39\C0\5E\1D\95\52\84\36\E2\FE\59\AF\1A\CE\53\FB\87\48")
  llvm.mlir.global internal constant @fe_sq3("\B9\2B\70\C8\E2\F0\D8\FE\36\04\A8\8D\CE\F6\40\48\17\CA\FF\C5\89\4B\37\06\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @fe_in4("\03\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\40")
  llvm.mlir.global internal constant @fe_canon4("\03\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\40")
  llvm.mlir.global internal constant @fe_inv4("\3C\0A\D7\A3\70\3D\0A\D7\A3\70\3D\0A\D7\A3\70\3D\0A\D7\A3\70\3D\0A\D7\A3\70\3D\0A\D7\A3\70\3D\0A")
  llvm.mlir.global internal constant @fe_sq4("\8E\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\60")
  llvm.mlir.global internal constant @fe_one("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")

  // Canonical encoding of boundary values (p - 1, 2^255 - 1, p, ...),
  // squaring, inversion z^(p-2) and z * z^-1 = 1 against host big-integer
  // arithmetic (Python).
  func.func @test_fe25519_reduce_invert() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 40 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 40 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v7 = arith.constant 32 : i64
    %v6 = llvm.call @alloc_zeroed(%v7) : (i64) -> !llvm.ptr
    %v8 = llvm.mlir.addressof @fe_in0 : !llvm.ptr
    llvm.call @fe25519_frombytes(%v2, %v8) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    %v9 = llvm.mlir.addressof @fe_canon0 : !llvm.ptr
    %v10 = arith.constant 32 : i64
    %v11 = func.call @t_memeq(%v6, %v9, %v10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v12 = arith.constant 1 : i64
    %v13 = func.call @t_expect(%v1, %v11, %v12) : (i64, i1, i64) -> i64
    llvm.call @fe25519_sq(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v14 = llvm.mlir.addressof @fe_sq0 : !llvm.ptr
    %v15 = arith.constant 32 : i64
    %v16 = func.call @t_memeq(%v6, %v14, %v15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v17 = arith.constant 2 : i64
    %v18 = func.call @t_expect(%v13, %v16, %v17) : (i64, i1, i64) -> i64
    llvm.call @fe25519_invert(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v19 = llvm.mlir.addressof @fe_inv0 : !llvm.ptr
    %v20 = arith.constant 32 : i64
    %v21 = func.call @t_memeq(%v6, %v19, %v20) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v22 = arith.constant 3 : i64
    %v23 = func.call @t_expect(%v18, %v21, %v22) : (i64, i1, i64) -> i64
    llvm.call @fe25519_mul(%v4, %v4, %v2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v24 = llvm.mlir.addressof @fe_one : !llvm.ptr
    %v25 = arith.constant 32 : i64
    %v26 = func.call @t_memeq(%v6, %v24, %v25) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v27 = arith.constant 4 : i64
    %v28 = func.call @t_expect(%v23, %v26, %v27) : (i64, i1, i64) -> i64
    %v29 = llvm.mlir.addressof @fe_in1 : !llvm.ptr
    llvm.call @fe25519_frombytes(%v2, %v29) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    %v30 = llvm.mlir.addressof @fe_canon1 : !llvm.ptr
    %v31 = arith.constant 32 : i64
    %v32 = func.call @t_memeq(%v6, %v30, %v31) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v33 = arith.constant 11 : i64
    %v34 = func.call @t_expect(%v28, %v32, %v33) : (i64, i1, i64) -> i64
    llvm.call @fe25519_sq(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v35 = llvm.mlir.addressof @fe_sq1 : !llvm.ptr
    %v36 = arith.constant 32 : i64
    %v37 = func.call @t_memeq(%v6, %v35, %v36) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v38 = arith.constant 12 : i64
    %v39 = func.call @t_expect(%v34, %v37, %v38) : (i64, i1, i64) -> i64
    llvm.call @fe25519_invert(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v40 = llvm.mlir.addressof @fe_inv1 : !llvm.ptr
    %v41 = arith.constant 32 : i64
    %v42 = func.call @t_memeq(%v6, %v40, %v41) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v43 = arith.constant 13 : i64
    %v44 = func.call @t_expect(%v39, %v42, %v43) : (i64, i1, i64) -> i64
    llvm.call @fe25519_mul(%v4, %v4, %v2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v45 = llvm.mlir.addressof @fe_one : !llvm.ptr
    %v46 = arith.constant 32 : i64
    %v47 = func.call @t_memeq(%v6, %v45, %v46) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v48 = arith.constant 14 : i64
    %v49 = func.call @t_expect(%v44, %v47, %v48) : (i64, i1, i64) -> i64
    %v50 = llvm.mlir.addressof @fe_in2 : !llvm.ptr
    llvm.call @fe25519_frombytes(%v2, %v50) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    %v51 = llvm.mlir.addressof @fe_canon2 : !llvm.ptr
    %v52 = arith.constant 32 : i64
    %v53 = func.call @t_memeq(%v6, %v51, %v52) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v54 = arith.constant 21 : i64
    %v55 = func.call @t_expect(%v49, %v53, %v54) : (i64, i1, i64) -> i64
    llvm.call @fe25519_sq(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v56 = llvm.mlir.addressof @fe_sq2 : !llvm.ptr
    %v57 = arith.constant 32 : i64
    %v58 = func.call @t_memeq(%v6, %v56, %v57) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v59 = arith.constant 22 : i64
    %v60 = func.call @t_expect(%v55, %v58, %v59) : (i64, i1, i64) -> i64
    llvm.call @fe25519_invert(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v61 = llvm.mlir.addressof @fe_inv2 : !llvm.ptr
    %v62 = arith.constant 32 : i64
    %v63 = func.call @t_memeq(%v6, %v61, %v62) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v64 = arith.constant 23 : i64
    %v65 = func.call @t_expect(%v60, %v63, %v64) : (i64, i1, i64) -> i64
    %v66 = llvm.mlir.addressof @fe_in3 : !llvm.ptr
    llvm.call @fe25519_frombytes(%v2, %v66) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    %v67 = llvm.mlir.addressof @fe_canon3 : !llvm.ptr
    %v68 = arith.constant 32 : i64
    %v69 = func.call @t_memeq(%v6, %v67, %v68) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v70 = arith.constant 31 : i64
    %v71 = func.call @t_expect(%v65, %v69, %v70) : (i64, i1, i64) -> i64
    llvm.call @fe25519_sq(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v72 = llvm.mlir.addressof @fe_sq3 : !llvm.ptr
    %v73 = arith.constant 32 : i64
    %v74 = func.call @t_memeq(%v6, %v72, %v73) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v75 = arith.constant 32 : i64
    %v76 = func.call @t_expect(%v71, %v74, %v75) : (i64, i1, i64) -> i64
    llvm.call @fe25519_invert(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v77 = llvm.mlir.addressof @fe_inv3 : !llvm.ptr
    %v78 = arith.constant 32 : i64
    %v79 = func.call @t_memeq(%v6, %v77, %v78) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v80 = arith.constant 33 : i64
    %v81 = func.call @t_expect(%v76, %v79, %v80) : (i64, i1, i64) -> i64
    llvm.call @fe25519_mul(%v4, %v4, %v2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v82 = llvm.mlir.addressof @fe_one : !llvm.ptr
    %v83 = arith.constant 32 : i64
    %v84 = func.call @t_memeq(%v6, %v82, %v83) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v85 = arith.constant 34 : i64
    %v86 = func.call @t_expect(%v81, %v84, %v85) : (i64, i1, i64) -> i64
    %v87 = llvm.mlir.addressof @fe_in4 : !llvm.ptr
    llvm.call @fe25519_frombytes(%v2, %v87) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    %v88 = llvm.mlir.addressof @fe_canon4 : !llvm.ptr
    %v89 = arith.constant 32 : i64
    %v90 = func.call @t_memeq(%v6, %v88, %v89) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v91 = arith.constant 41 : i64
    %v92 = func.call @t_expect(%v86, %v90, %v91) : (i64, i1, i64) -> i64
    llvm.call @fe25519_sq(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v93 = llvm.mlir.addressof @fe_sq4 : !llvm.ptr
    %v94 = arith.constant 32 : i64
    %v95 = func.call @t_memeq(%v6, %v93, %v94) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v96 = arith.constant 42 : i64
    %v97 = func.call @t_expect(%v92, %v95, %v96) : (i64, i1, i64) -> i64
    llvm.call @fe25519_invert(%v4, %v2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v98 = llvm.mlir.addressof @fe_inv4 : !llvm.ptr
    %v99 = arith.constant 32 : i64
    %v100 = func.call @t_memeq(%v6, %v98, %v99) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v101 = arith.constant 43 : i64
    %v102 = func.call @t_expect(%v97, %v100, %v101) : (i64, i1, i64) -> i64
    llvm.call @fe25519_mul(%v4, %v4, %v2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%v6, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %v103 = llvm.mlir.addressof @fe_one : !llvm.ptr
    %v104 = arith.constant 32 : i64
    %v105 = func.call @t_memeq(%v6, %v103, %v104) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v106 = arith.constant 44 : i64
    %v107 = func.call @t_expect(%v102, %v105, %v106) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    return %v107 : i64
  }
}
