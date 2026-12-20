// QUIC token and stateless-reset tests (net/quic/token.mlir).
//
// test_token_retry_roundtrip   Retry token sealed/opened with address,
//   port, ODCID and Retry SCID recovered; fresh nonce per token; wrong
//   port/address (-3); expired and future-dated (-2); a tampered byte,
//   another secret and a short token (-1); seal argument errors (-22);
//   info kind field (72) on success, -2, -3 and -1
// test_token_new_token         NEW_TOKEN token: port ignored, address bound
//   (-3), its own lifetime (valid past the Retry lifetime, then -2)
// test_token_stateless_reset   reset token = HMAC-SHA256(reset key, cid)
//   [0..16) for key 00..1f and cid 8394c8f03e515708 (value computed with
//   Python hmac/hashlib), deterministic per CID, differs across CIDs and
//   secrets; reset lengths for triggers 21/22/43/1200 and a small cap;
//   first byte 01xxxxxx; quic_reset_match on own reset, a 20-byte datagram
//   and an altered datagram
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @quic_secret_new() -> !llvm.ptr
  func.func private @quic_secret_init(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_secret_free(!llvm.ptr)
  func.func private @quic_token_seal(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_token_open(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @quic_reset_token(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @quic_stateless_reset(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_reset_match(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.mlir.global internal constant @addr_a("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @addr_b("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @odcid("\83\94\C8\F0\3E\51\57\08") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rscid("\F0\67\A5\50\2A\42\62\B5") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tkey("\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rkey("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rtok("\50\B5\D2\56\60\7B\A9\FA\76\86\FF\5C\EA\8C\78\C9") {addr_space = 0 : i32}

  // First failing check wins: prev if nonzero, else 0 when ok, else code.


  func.func private @ldq(%p: !llvm.ptr, %off: i64) -> i64 {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @flip(%p: !llvm.ptr, %off: i64) {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i8
    %one = arith.constant 1 : i8
    %x = arith.xori %v, %one : i8
    llvm.store %x, %a {alignment = 1 : i64} : i8, !llvm.ptr
    return
  }

  func.func @test_token_retry_roundtrip() -> i64 {
    %k0 = arith.constant 128 : i64
    %k1 = arith.constant 80 : i64
    %k2 = arith.constant 0 : i64
    %k3 = arith.constant 4433 : i64
    %k4 = arith.constant 8 : i64
    %k5 = arith.constant 1000 : i64
    %k6 = arith.constant 73 : i64
    %k7 = arith.constant 1 : i64
    %k8 = arith.constant 2000 : i64
    %k9 = arith.constant 10000 : i64
    %k10 = arith.constant 100000 : i64
    %k11 = arith.constant 2 : i64
    %k12 = arith.constant 72 : i64
    %k13 = arith.constant 3 : i64
    %k14 = arith.constant 4 : i64
    %k15 = arith.constant 5 : i64
    %k16 = arith.constant 32 : i64
    %k17 = arith.constant 6 : i64
    %k18 = arith.constant 40 : i64
    %k19 = arith.constant 7 : i64
    %k20 = arith.constant 64 : i64
    %k21 = arith.constant 9 : i64
    %k22 = arith.constant true
    %k23 = arith.constant 10 : i64
    %k24 = arith.constant 11 : i64
    %k25 = arith.constant 4434 : i64
    %k26 = arith.constant -3 : i64
    %k27 = arith.constant 12 : i64
    %k28 = arith.constant 13 : i64
    %k29 = arith.constant 14 : i64
    %k30 = arith.constant 11000 : i64
    %k31 = arith.constant 15 : i64
    %k32 = arith.constant 11001 : i64
    %k33 = arith.constant -2 : i64
    %k34 = arith.constant 16 : i64
    %k35 = arith.constant 17 : i64
    %k36 = arith.constant 999 : i64
    %k37 = arith.constant 18 : i64
    %k38 = arith.constant -1 : i64
    %k39 = arith.constant 19 : i64
    %k40 = arith.constant 30 : i64
    %k41 = arith.constant 20 : i64
    %k42 = arith.constant 21 : i64
    %k43 = arith.constant 22 : i64
    %k44 = arith.constant 23 : i64
    %k45 = arith.constant 24 : i64
    %k46 = arith.constant 25 : i64
    %k47 = arith.constant 56 : i64
    %k48 = arith.constant 26 : i64
    %k49 = arith.constant -22 : i64
    %k50 = arith.constant 27 : i64
    %k51 = arith.constant 28 : i64
    %k52 = arith.constant 29 : i64
    %k53 = arith.constant 65536 : i64
    %k54 = arith.constant 31 : i64
    %k55 = arith.constant 97 : i64
    %k56 = arith.constant 33 : i64
    %e0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v1 = func.call @quic_secret_new() : () -> !llvm.ptr
    %v2 = func.call @quic_secret_new() : () -> !llvm.ptr
    %v3 = llvm.mlir.addressof @addr_a : !llvm.ptr
    %v4 = llvm.mlir.addressof @addr_b : !llvm.ptr
    %v5 = llvm.mlir.addressof @odcid : !llvm.ptr
    %v6 = llvm.mlir.addressof @rscid : !llvm.ptr
    %v7 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v8 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v9 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v10 = func.call @quic_token_seal(%v1, %k2, %v3, %k3, %v5, %k4, %v6, %k4, %k5, %v7, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v11 = arith.cmpi eq, %v10, %k6 : i64
    %v12 = func.call @t_expect(%e0, %v11, %k7) : (i64, i1, i64) -> i64
    %v13 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v14 = arith.cmpi eq, %v13, %k2 : i64
    %v15 = func.call @t_expect(%v12, %v14, %k11) : (i64, i1, i64) -> i64
    %v16 = func.call @ldq(%v9, %k12) : (!llvm.ptr, i64) -> i64
    %v17 = arith.cmpi eq, %v16, %k2 : i64
    %v18 = func.call @t_expect(%v15, %v17, %k13) : (i64, i1, i64) -> i64
    %v19 = func.call @ldq(%v9, %k2) : (!llvm.ptr, i64) -> i64
    %v20 = arith.cmpi eq, %v19, %k4 : i64
    %v21 = func.call @t_expect(%v18, %v20, %k14) : (i64, i1, i64) -> i64
    %v22 = llvm.getelementptr %v9[%k4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v23 = func.call @t_memeq(%v22, %v5, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v24 = func.call @t_expect(%v21, %v23, %k15) : (i64, i1, i64) -> i64
    %v25 = func.call @ldq(%v9, %k16) : (!llvm.ptr, i64) -> i64
    %v26 = arith.cmpi eq, %v25, %k4 : i64
    %v27 = func.call @t_expect(%v24, %v26, %k17) : (i64, i1, i64) -> i64
    %v28 = llvm.getelementptr %v9[%k18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v29 = func.call @t_memeq(%v28, %v6, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v30 = func.call @t_expect(%v27, %v29, %k19) : (i64, i1, i64) -> i64
    %v31 = func.call @ldq(%v9, %k20) : (!llvm.ptr, i64) -> i64
    %v32 = arith.cmpi eq, %v31, %k5 : i64
    %v33 = func.call @t_expect(%v30, %v32, %k4) : (i64, i1, i64) -> i64
    %v34 = func.call @quic_token_seal(%v1, %k2, %v3, %k3, %v5, %k4, %v6, %k4, %k5, %v8, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v35 = arith.cmpi eq, %v34, %k6 : i64
    %v36 = func.call @t_expect(%v33, %v35, %k21) : (i64, i1, i64) -> i64
    %v37 = func.call @t_memeq(%v7, %v8, %k6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v38 = arith.xori %v37, %k22 : i1
    %v39 = func.call @t_expect(%v36, %v38, %k23) : (i64, i1, i64) -> i64
    %v40 = func.call @quic_token_open(%v1, %v8, %k6, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v41 = arith.cmpi eq, %v40, %k2 : i64
    %v42 = func.call @t_expect(%v39, %v41, %k24) : (i64, i1, i64) -> i64
    %v43 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k25, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v44 = arith.cmpi eq, %v43, %k26 : i64
    %v45 = func.call @t_expect(%v42, %v44, %k27) : (i64, i1, i64) -> i64
    %v46 = func.call @ldq(%v9, %k12) : (!llvm.ptr, i64) -> i64
    %v47 = arith.cmpi eq, %v46, %k2 : i64
    %v48 = func.call @t_expect(%v45, %v47, %k28) : (i64, i1, i64) -> i64
    %v49 = func.call @quic_token_open(%v1, %v7, %k6, %v4, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v50 = arith.cmpi eq, %v49, %k26 : i64
    %v51 = func.call @t_expect(%v48, %v50, %k29) : (i64, i1, i64) -> i64
    %v52 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k30, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v53 = arith.cmpi eq, %v52, %k2 : i64
    %v54 = func.call @t_expect(%v51, %v53, %k31) : (i64, i1, i64) -> i64
    %v55 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k32, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v56 = arith.cmpi eq, %v55, %k33 : i64
    %v57 = func.call @t_expect(%v54, %v56, %k34) : (i64, i1, i64) -> i64
    %v58 = func.call @ldq(%v9, %k12) : (!llvm.ptr, i64) -> i64
    %v59 = arith.cmpi eq, %v58, %k2 : i64
    %v60 = func.call @t_expect(%v57, %v59, %k35) : (i64, i1, i64) -> i64
    %v61 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k36, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v62 = arith.cmpi eq, %v61, %k33 : i64
    %v63 = func.call @t_expect(%v60, %v62, %k37) : (i64, i1, i64) -> i64
    func.call @flip(%v7, %k15) : (!llvm.ptr, i64) -> ()
    %v64 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v65 = arith.cmpi eq, %v64, %k38 : i64
    %v66 = func.call @t_expect(%v63, %v65, %k39) : (i64, i1, i64) -> i64
    func.call @flip(%v7, %k15) : (!llvm.ptr, i64) -> ()
    func.call @flip(%v7, %k40) : (!llvm.ptr, i64) -> ()
    %v67 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v68 = arith.cmpi eq, %v67, %k38 : i64
    %v69 = func.call @t_expect(%v66, %v68, %k41) : (i64, i1, i64) -> i64
    func.call @flip(%v7, %k40) : (!llvm.ptr, i64) -> ()
    func.call @flip(%v7, %k12) : (!llvm.ptr, i64) -> ()
    %v70 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v71 = arith.cmpi eq, %v70, %k38 : i64
    %v72 = func.call @t_expect(%v69, %v71, %k42) : (i64, i1, i64) -> i64
    func.call @flip(%v7, %k12) : (!llvm.ptr, i64) -> ()
    %v73 = func.call @quic_token_open(%v1, %v7, %k6, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v74 = arith.cmpi eq, %v73, %k2 : i64
    %v75 = func.call @t_expect(%v72, %v74, %k43) : (i64, i1, i64) -> i64
    %v76 = func.call @quic_token_open(%v2, %v7, %k6, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v77 = arith.cmpi eq, %v76, %k38 : i64
    %v78 = func.call @t_expect(%v75, %v77, %k44) : (i64, i1, i64) -> i64
    %v79 = func.call @ldq(%v9, %k12) : (!llvm.ptr, i64) -> i64
    %v80 = arith.cmpi eq, %v79, %k38 : i64
    %v81 = func.call @t_expect(%v78, %v80, %k45) : (i64, i1, i64) -> i64
    %v82 = func.call @quic_token_open(%v1, %v7, %k12, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v83 = arith.cmpi eq, %v82, %k38 : i64
    %v84 = func.call @t_expect(%v81, %v83, %k46) : (i64, i1, i64) -> i64
    %v85 = func.call @quic_token_open(%v1, %v7, %k47, %v3, %k3, %k8, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v86 = arith.cmpi eq, %v85, %k38 : i64
    %v87 = func.call @t_expect(%v84, %v86, %k48) : (i64, i1, i64) -> i64
    %v88 = func.call @quic_token_seal(%v1, %k2, %v3, %k3, %v5, %k4, %v6, %k4, %k5, %v8, %k12) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v89 = arith.cmpi eq, %v88, %k49 : i64
    %v90 = func.call @t_expect(%v87, %v89, %k50) : (i64, i1, i64) -> i64
    %v91 = func.call @quic_token_seal(%v1, %k11, %v3, %k3, %v5, %k4, %v6, %k4, %k5, %v8, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v92 = arith.cmpi eq, %v91, %k49 : i64
    %v93 = func.call @t_expect(%v90, %v92, %k51) : (i64, i1, i64) -> i64
    %v94 = func.call @quic_token_seal(%v1, %k7, %v3, %k3, %v5, %k4, %null, %k2, %k5, %v8, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v95 = arith.cmpi eq, %v94, %k49 : i64
    %v96 = func.call @t_expect(%v93, %v95, %k52) : (i64, i1, i64) -> i64
    %v97 = func.call @quic_token_seal(%v1, %k2, %v3, %k3, %v7, %k42, %v6, %k4, %k5, %v8, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v98 = arith.cmpi eq, %v97, %k49 : i64
    %v99 = func.call @t_expect(%v96, %v98, %k40) : (i64, i1, i64) -> i64
    %v100 = func.call @quic_token_seal(%v1, %k2, %v3, %k53, %v5, %k4, %v6, %k4, %k5, %v8, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v101 = arith.cmpi eq, %v100, %k49 : i64
    %v102 = func.call @t_expect(%v99, %v101, %k54) : (i64, i1, i64) -> i64
    %v103 = func.call @quic_token_seal(%v1, %k2, %v3, %k7, %v7, %k41, %v7, %k41, %k19, %v8, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v104 = arith.cmpi eq, %v103, %k55 : i64
    %v105 = func.call @t_expect(%v102, %v104, %k16) : (i64, i1, i64) -> i64
    %v106 = func.call @quic_token_open(%v1, %v8, %k55, %v3, %k7, %k19, %k9, %k10, %v9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v107 = arith.cmpi eq, %v106, %k2 : i64
    %v108 = func.call @t_expect(%v105, %v107, %k56) : (i64, i1, i64) -> i64
    func.call @quic_secret_free(%v1) : (!llvm.ptr) -> ()
    func.call @quic_secret_free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v7) : (!llvm.ptr) -> ()
    llvm.call @free(%v8) : (!llvm.ptr) -> ()
    llvm.call @free(%v9) : (!llvm.ptr) -> ()
    return %v108 : i64
  }

  func.func @test_token_new_token() -> i64 {
    %k0 = arith.constant 128 : i64
    %k1 = arith.constant 80 : i64
    %k2 = arith.constant 1 : i64
    %k3 = arith.constant 4433 : i64
    %k4 = arith.constant 0 : i64
    %k5 = arith.constant 5000 : i64
    %k6 = arith.constant 57 : i64
    %k7 = arith.constant 6000 : i64
    %k8 = arith.constant 10000 : i64
    %k9 = arith.constant 100000 : i64
    %k10 = arith.constant 2 : i64
    %k11 = arith.constant 72 : i64
    %k12 = arith.constant 3 : i64
    %k13 = arith.constant 4 : i64
    %k14 = arith.constant 32 : i64
    %k15 = arith.constant 5 : i64
    %k16 = arith.constant 64 : i64
    %k17 = arith.constant 6 : i64
    %k18 = arith.constant 9999 : i64
    %k19 = arith.constant 7 : i64
    %k20 = arith.constant -3 : i64
    %k21 = arith.constant 8 : i64
    %k22 = arith.constant 9 : i64
    %k23 = arith.constant 55000 : i64
    %k24 = arith.constant 10 : i64
    %k25 = arith.constant 105001 : i64
    %k26 = arith.constant -2 : i64
    %k27 = arith.constant 11 : i64
    %k28 = arith.constant 12 : i64
    %k29 = arith.constant 56 : i64
    %k30 = arith.constant -1 : i64
    %k31 = arith.constant 13 : i64
    %k32 = arith.constant 14 : i64
    %e0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v1 = func.call @quic_secret_new() : () -> !llvm.ptr
    %v2 = llvm.mlir.addressof @addr_a : !llvm.ptr
    %v3 = llvm.mlir.addressof @addr_b : !llvm.ptr
    %v4 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v5 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v6 = func.call @quic_token_seal(%v1, %k2, %v2, %k3, %null, %k4, %null, %k4, %k5, %v4, %k0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v7 = arith.cmpi eq, %v6, %k6 : i64
    %v8 = func.call @t_expect(%e0, %v7, %k2) : (i64, i1, i64) -> i64
    %v9 = func.call @quic_token_open(%v1, %v4, %k6, %v2, %k3, %k7, %k8, %k9, %v5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v10 = arith.cmpi eq, %v9, %k2 : i64
    %v11 = func.call @t_expect(%v8, %v10, %k10) : (i64, i1, i64) -> i64
    %v12 = func.call @ldq(%v5, %k11) : (!llvm.ptr, i64) -> i64
    %v13 = arith.cmpi eq, %v12, %k2 : i64
    %v14 = func.call @t_expect(%v11, %v13, %k12) : (i64, i1, i64) -> i64
    %v15 = func.call @ldq(%v5, %k4) : (!llvm.ptr, i64) -> i64
    %v16 = arith.cmpi eq, %v15, %k4 : i64
    %v17 = func.call @t_expect(%v14, %v16, %k13) : (i64, i1, i64) -> i64
    %v18 = func.call @ldq(%v5, %k14) : (!llvm.ptr, i64) -> i64
    %v19 = arith.cmpi eq, %v18, %k4 : i64
    %v20 = func.call @t_expect(%v17, %v19, %k15) : (i64, i1, i64) -> i64
    %v21 = func.call @ldq(%v5, %k16) : (!llvm.ptr, i64) -> i64
    %v22 = arith.cmpi eq, %v21, %k5 : i64
    %v23 = func.call @t_expect(%v20, %v22, %k17) : (i64, i1, i64) -> i64
    %v24 = func.call @quic_token_open(%v1, %v4, %k6, %v2, %k18, %k7, %k8, %k9, %v5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v25 = arith.cmpi eq, %v24, %k2 : i64
    %v26 = func.call @t_expect(%v23, %v25, %k19) : (i64, i1, i64) -> i64
    %v27 = func.call @quic_token_open(%v1, %v4, %k6, %v3, %k3, %k7, %k8, %k9, %v5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v28 = arith.cmpi eq, %v27, %k20 : i64
    %v29 = func.call @t_expect(%v26, %v28, %k21) : (i64, i1, i64) -> i64
    %v30 = func.call @ldq(%v5, %k11) : (!llvm.ptr, i64) -> i64
    %v31 = arith.cmpi eq, %v30, %k2 : i64
    %v32 = func.call @t_expect(%v29, %v31, %k22) : (i64, i1, i64) -> i64
    %v33 = func.call @quic_token_open(%v1, %v4, %k6, %v2, %k2, %k23, %k8, %k9, %v5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v34 = arith.cmpi eq, %v33, %k2 : i64
    %v35 = func.call @t_expect(%v32, %v34, %k24) : (i64, i1, i64) -> i64
    %v36 = func.call @quic_token_open(%v1, %v4, %k6, %v2, %k2, %k25, %k8, %k9, %v5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v37 = arith.cmpi eq, %v36, %k26 : i64
    %v38 = func.call @t_expect(%v35, %v37, %k27) : (i64, i1, i64) -> i64
    %v39 = func.call @ldq(%v5, %k11) : (!llvm.ptr, i64) -> i64
    %v40 = arith.cmpi eq, %v39, %k2 : i64
    %v41 = func.call @t_expect(%v38, %v40, %k28) : (i64, i1, i64) -> i64
    func.call @flip(%v4, %k29) : (!llvm.ptr, i64) -> ()
    %v42 = func.call @quic_token_open(%v1, %v4, %k6, %v2, %k3, %k7, %k8, %k9, %v5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %v43 = arith.cmpi eq, %v42, %k30 : i64
    %v44 = func.call @t_expect(%v41, %v43, %k31) : (i64, i1, i64) -> i64
    %v45 = func.call @ldq(%v5, %k11) : (!llvm.ptr, i64) -> i64
    %v46 = arith.cmpi eq, %v45, %k30 : i64
    %v47 = func.call @t_expect(%v44, %v46, %k32) : (i64, i1, i64) -> i64
    func.call @quic_secret_free(%v1) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v5) : (!llvm.ptr) -> ()
    return %v47 : i64
  }

  func.func @test_token_stateless_reset() -> i64 {
    %k0 = arith.constant 64 : i64
    %k1 = arith.constant 16 : i64
    %k2 = arith.constant 8 : i64
    %k3 = arith.constant 1 : i64
    %k4 = arith.constant 2 : i64
    %k5 = arith.constant true
    %k6 = arith.constant 3 : i64
    %k7 = arith.constant 4 : i64
    %k8 = arith.constant 2048 : i64
    %k9 = arith.constant 21 : i64
    %k10 = arith.constant 0 : i64
    %k11 = arith.constant 5 : i64
    %k12 = arith.constant 6 : i64
    %k13 = arith.constant 22 : i64
    %k14 = arith.constant 7 : i64
    %k15 = arith.constant 43 : i64
    %k16 = arith.constant 42 : i64
    %k17 = arith.constant 1200 : i64
    %k18 = arith.constant 30 : i64
    %k19 = arith.constant 9 : i64
    %k20 = arith.constant 20 : i64
    %k21 = arith.constant 10 : i64
    %k22 = arith.constant 1199 : i64
    %k23 = arith.constant 11 : i64
    %k24 = arith.constant 192 : i64
    %k25 = arith.constant 12 : i64
    %k26 = arith.constant 13 : i64
    %k27 = arith.constant 14 : i64
    %k28 = arith.constant 15 : i64
    %k29 = arith.constant 17 : i64
    %k30 = arith.constant 18 : i64
    %k31 = arith.constant 19 : i64
    %k32 = arith.constant 23 : i64
    %k33 = arith.constant 24 : i64
    %k34 = arith.constant 25 : i64
    %k35 = arith.constant 26 : i64
    %k36 = arith.constant 27 : i64
    %k37 = arith.constant 28 : i64
    %k38 = arith.constant 29 : i64
    %k39 = arith.constant 31 : i64
    %k40 = arith.constant 32 : i64
    %k41 = arith.constant 33 : i64
    %k42 = arith.constant 34 : i64
    %k43 = arith.constant 35 : i64
    %k44 = arith.constant 36 : i64
    %k45 = arith.constant 37 : i64
    %k46 = arith.constant 38 : i64
    %e0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v1 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v2 = llvm.mlir.addressof @tkey : !llvm.ptr
    %v3 = llvm.mlir.addressof @rkey : !llvm.ptr
    %vi = func.call @quic_secret_init(%v1, %v2, %v3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v4 = llvm.mlir.addressof @odcid : !llvm.ptr
    %v5 = llvm.mlir.addressof @rscid : !llvm.ptr
    %v6 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v7 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v8 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    func.call @quic_reset_token(%v1, %v4, %k2, %v6) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %v9 = llvm.mlir.addressof @rtok : !llvm.ptr
    %v10 = func.call @t_memeq(%v6, %v9, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %vin = arith.cmpi eq, %vi, %e0 : i64
    %v10i = arith.andi %v10, %vin : i1
    %v11 = func.call @t_expect(%e0, %v10i, %k3) : (i64, i1, i64) -> i64
    %v12 = func.call @quic_secret_new() : () -> !llvm.ptr
    %v13 = func.call @quic_secret_new() : () -> !llvm.ptr
    func.call @quic_reset_token(%v12, %v4, %k2, %v6) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @quic_reset_token(%v12, %v4, %k2, %v7) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %v14 = func.call @t_memeq(%v6, %v7, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v15 = func.call @t_expect(%v11, %v14, %k4) : (i64, i1, i64) -> i64
    func.call @quic_reset_token(%v12, %v5, %k2, %v7) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %v16 = func.call @t_memeq(%v6, %v7, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v17 = arith.xori %v16, %k5 : i1
    %v18 = func.call @t_expect(%v15, %v17, %k6) : (i64, i1, i64) -> i64
    func.call @quic_reset_token(%v13, %v4, %k2, %v8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %v19 = func.call @t_memeq(%v6, %v8, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v20 = arith.xori %v19, %k5 : i1
    %v21 = func.call @t_expect(%v18, %v20, %k7) : (i64, i1, i64) -> i64
    %v22 = llvm.call @alloc_zeroed(%k8) : (i64) -> !llvm.ptr
    %v23 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k9, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v24 = arith.cmpi eq, %v23, %k10 : i64
    %v25 = func.call @t_expect(%v21, %v24, %k11) : (i64, i1, i64) -> i64
    %v26 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k3, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v27 = arith.cmpi eq, %v26, %k10 : i64
    %v28 = func.call @t_expect(%v25, %v27, %k12) : (i64, i1, i64) -> i64
    %v29 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k13, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v30 = arith.cmpi eq, %v29, %k9 : i64
    %v31 = func.call @t_expect(%v28, %v30, %k14) : (i64, i1, i64) -> i64
    %v32 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k15, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v33 = arith.cmpi eq, %v32, %k16 : i64
    %v34 = func.call @t_expect(%v31, %v33, %k2) : (i64, i1, i64) -> i64
    %v35 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k18) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v36 = arith.cmpi eq, %v35, %k18 : i64
    %v37 = func.call @t_expect(%v34, %v36, %k19) : (i64, i1, i64) -> i64
    %v38 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k20) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v39 = arith.cmpi eq, %v38, %k10 : i64
    %v40 = func.call @t_expect(%v37, %v39, %k21) : (i64, i1, i64) -> i64
    %v41 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v42 = arith.cmpi sge, %v41, %k15 : i64
    %v43 = arith.cmpi sle, %v41, %k22 : i64
    %v44 = arith.andi %v42, %v43 : i1
    %v45 = func.call @t_expect(%v40, %v44, %k23) : (i64, i1, i64) -> i64
    %v46 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v47 = arith.extui %v46 : i8 to i64
    %v48 = arith.andi %v47, %k24 : i64
    %v49 = arith.cmpi eq, %v48, %k0 : i64
    %v50 = func.call @t_expect(%v45, %v49, %k25) : (i64, i1, i64) -> i64
    %v51 = func.call @quic_reset_match(%v22, %v41, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v52 = func.call @t_expect(%v50, %v51, %k26) : (i64, i1, i64) -> i64
    %v53 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v54 = arith.cmpi sge, %v53, %k15 : i64
    %v55 = arith.cmpi sle, %v53, %k22 : i64
    %v56 = arith.andi %v54, %v55 : i1
    %v57 = func.call @t_expect(%v52, %v56, %k27) : (i64, i1, i64) -> i64
    %v58 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v59 = arith.extui %v58 : i8 to i64
    %v60 = arith.andi %v59, %k24 : i64
    %v61 = arith.cmpi eq, %v60, %k0 : i64
    %v62 = func.call @t_expect(%v57, %v61, %k28) : (i64, i1, i64) -> i64
    %v63 = func.call @quic_reset_match(%v22, %v53, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v64 = func.call @t_expect(%v62, %v63, %k1) : (i64, i1, i64) -> i64
    %v65 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v66 = arith.cmpi sge, %v65, %k15 : i64
    %v67 = arith.cmpi sle, %v65, %k22 : i64
    %v68 = arith.andi %v66, %v67 : i1
    %v69 = func.call @t_expect(%v64, %v68, %k29) : (i64, i1, i64) -> i64
    %v70 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v71 = arith.extui %v70 : i8 to i64
    %v72 = arith.andi %v71, %k24 : i64
    %v73 = arith.cmpi eq, %v72, %k0 : i64
    %v74 = func.call @t_expect(%v69, %v73, %k30) : (i64, i1, i64) -> i64
    %v75 = func.call @quic_reset_match(%v22, %v65, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v76 = func.call @t_expect(%v74, %v75, %k31) : (i64, i1, i64) -> i64
    %v77 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v78 = arith.cmpi sge, %v77, %k15 : i64
    %v79 = arith.cmpi sle, %v77, %k22 : i64
    %v80 = arith.andi %v78, %v79 : i1
    %v81 = func.call @t_expect(%v76, %v80, %k20) : (i64, i1, i64) -> i64
    %v82 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v83 = arith.extui %v82 : i8 to i64
    %v84 = arith.andi %v83, %k24 : i64
    %v85 = arith.cmpi eq, %v84, %k0 : i64
    %v86 = func.call @t_expect(%v81, %v85, %k9) : (i64, i1, i64) -> i64
    %v87 = func.call @quic_reset_match(%v22, %v77, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v88 = func.call @t_expect(%v86, %v87, %k13) : (i64, i1, i64) -> i64
    %v89 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v90 = arith.cmpi sge, %v89, %k15 : i64
    %v91 = arith.cmpi sle, %v89, %k22 : i64
    %v92 = arith.andi %v90, %v91 : i1
    %v93 = func.call @t_expect(%v88, %v92, %k32) : (i64, i1, i64) -> i64
    %v94 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v95 = arith.extui %v94 : i8 to i64
    %v96 = arith.andi %v95, %k24 : i64
    %v97 = arith.cmpi eq, %v96, %k0 : i64
    %v98 = func.call @t_expect(%v93, %v97, %k33) : (i64, i1, i64) -> i64
    %v99 = func.call @quic_reset_match(%v22, %v89, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v100 = func.call @t_expect(%v98, %v99, %k34) : (i64, i1, i64) -> i64
    %v101 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v102 = arith.cmpi sge, %v101, %k15 : i64
    %v103 = arith.cmpi sle, %v101, %k22 : i64
    %v104 = arith.andi %v102, %v103 : i1
    %v105 = func.call @t_expect(%v100, %v104, %k35) : (i64, i1, i64) -> i64
    %v106 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v107 = arith.extui %v106 : i8 to i64
    %v108 = arith.andi %v107, %k24 : i64
    %v109 = arith.cmpi eq, %v108, %k0 : i64
    %v110 = func.call @t_expect(%v105, %v109, %k36) : (i64, i1, i64) -> i64
    %v111 = func.call @quic_reset_match(%v22, %v101, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v112 = func.call @t_expect(%v110, %v111, %k37) : (i64, i1, i64) -> i64
    %v113 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v114 = arith.cmpi sge, %v113, %k15 : i64
    %v115 = arith.cmpi sle, %v113, %k22 : i64
    %v116 = arith.andi %v114, %v115 : i1
    %v117 = func.call @t_expect(%v112, %v116, %k38) : (i64, i1, i64) -> i64
    %v118 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v119 = arith.extui %v118 : i8 to i64
    %v120 = arith.andi %v119, %k24 : i64
    %v121 = arith.cmpi eq, %v120, %k0 : i64
    %v122 = func.call @t_expect(%v117, %v121, %k18) : (i64, i1, i64) -> i64
    %v123 = func.call @quic_reset_match(%v22, %v113, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v124 = func.call @t_expect(%v122, %v123, %k39) : (i64, i1, i64) -> i64
    %v125 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k17, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v126 = arith.cmpi sge, %v125, %k15 : i64
    %v127 = arith.cmpi sle, %v125, %k22 : i64
    %v128 = arith.andi %v126, %v127 : i1
    %v129 = func.call @t_expect(%v124, %v128, %k40) : (i64, i1, i64) -> i64
    %v130 = llvm.load %v22 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v131 = arith.extui %v130 : i8 to i64
    %v132 = arith.andi %v131, %k24 : i64
    %v133 = arith.cmpi eq, %v132, %k0 : i64
    %v134 = func.call @t_expect(%v129, %v133, %k41) : (i64, i1, i64) -> i64
    %v135 = func.call @quic_reset_match(%v22, %v125, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v136 = func.call @t_expect(%v134, %v135, %k42) : (i64, i1, i64) -> i64
    %v137 = func.call @quic_stateless_reset(%v12, %v4, %k2, %k13, %v22, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v138 = func.call @quic_reset_match(%v22, %v137, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v139 = func.call @t_expect(%v136, %v138, %k43) : (i64, i1, i64) -> i64
    %v140 = llvm.getelementptr %v22[5] : (!llvm.ptr) -> !llvm.ptr, i8
    %v141 = func.call @t_memeq(%v140, %v6, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v142 = func.call @t_expect(%v139, %v141, %k44) : (i64, i1, i64) -> i64
    %v143 = llvm.getelementptr %v22[%k3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v144 = func.call @quic_reset_match(%v143, %k20, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v145 = arith.xori %v144, %k5 : i1
    %v146 = func.call @t_expect(%v142, %v145, %k45) : (i64, i1, i64) -> i64
    func.call @flip(%v22, %k21) : (!llvm.ptr, i64) -> ()
    %v147 = func.call @quic_reset_match(%v22, %v137, %v6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %v148 = arith.xori %v147, %k5 : i1
    %v149 = func.call @t_expect(%v146, %v148, %k46) : (i64, i1, i64) -> i64
    func.call @quic_secret_free(%v12) : (!llvm.ptr) -> ()
    func.call @quic_secret_free(%v13) : (!llvm.ptr) -> ()
    func.call @quic_secret_free(%v1) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    llvm.call @free(%v7) : (!llvm.ptr) -> ()
    llvm.call @free(%v8) : (!llvm.ptr) -> ()
    llvm.call @free(%v22) : (!llvm.ptr) -> ()
    return %v149 : i64
  }
}
