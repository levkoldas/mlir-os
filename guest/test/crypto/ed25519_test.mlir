// Ed25519 tests; vectors copied from RFC 8032 §7.1 (TEST 1, 2, 3, SHA(abc)).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @ed25519_public_key(!llvm.ptr, !llvm.ptr)
  llvm.func @ed25519_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @ed25519_verify(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @ed_sk1("\9D\61\B1\9D\EF\FD\5A\60\BA\84\4A\F4\92\EC\2C\C4\44\49\C5\69\7B\32\69\19\70\3B\AC\03\1C\AE\7F\60")
  llvm.mlir.global internal constant @ed_pk1("\D7\5A\98\01\82\B1\0A\B7\D5\4B\FE\D3\C9\64\07\3A\0E\E1\72\F3\DA\A6\23\25\AF\02\1A\68\F7\07\51\1A")
  llvm.mlir.global internal constant @ed_sig1("\E5\56\43\00\C3\60\AC\72\90\86\E2\CC\80\6E\82\8A\84\87\7F\1E\B8\E5\D9\74\D8\73\E0\65\22\49\01\55\5F\B8\82\15\90\A3\3B\AC\C6\1E\39\70\1C\F9\B4\6B\D2\5B\F5\F0\59\5B\BE\24\65\51\41\43\8E\7A\10\0B")
  llvm.mlir.global internal constant @ed_sk2("\4C\CD\08\9B\28\FF\96\DA\9D\B6\C3\46\EC\11\4E\0F\5B\8A\31\9F\35\AB\A6\24\DA\8C\F6\ED\4F\B8\A6\FB")
  llvm.mlir.global internal constant @ed_pk2("\3D\40\17\C3\E8\43\89\5A\92\B7\0A\A7\4D\1B\7E\BC\9C\98\2C\CF\2E\C4\96\8C\C0\CD\55\F1\2A\F4\66\0C")
  llvm.mlir.global internal constant @ed_sig2("\92\A0\09\A9\F0\D4\CA\B8\72\0E\82\0B\5F\64\25\40\A2\B2\7B\54\16\50\3F\8F\B3\76\22\23\EB\DB\69\DA\08\5A\C1\E4\3E\15\99\6E\45\8F\36\13\D0\F1\1D\8C\38\7B\2E\AE\B4\30\2A\EE\B0\0D\29\16\12\BB\0C\00")
  llvm.mlir.global internal constant @ed_msg2("\72")
  llvm.mlir.global internal constant @ed_sk3("\C5\AA\8D\F4\3F\9F\83\7B\ED\B7\44\2F\31\DC\B7\B1\66\D3\85\35\07\6F\09\4B\85\CE\3A\2E\0B\44\58\F7")
  llvm.mlir.global internal constant @ed_pk3("\FC\51\CD\8E\62\18\A1\A3\8D\A4\7E\D0\02\30\F0\58\08\16\ED\13\BA\33\03\AC\5D\EB\91\15\48\90\80\25")
  llvm.mlir.global internal constant @ed_sig3("\62\91\D6\57\DE\EC\24\02\48\27\E6\9C\3A\BE\01\A3\0C\E5\48\A2\84\74\3A\44\5E\36\80\D7\DB\5A\C3\AC\18\FF\9B\53\8D\16\F2\90\AE\67\F7\60\98\4D\C6\59\4A\7C\15\E9\71\6E\D2\8D\C0\27\BE\CE\EA\1E\C4\0A")
  llvm.mlir.global internal constant @ed_msg3("\AF\82")
  llvm.mlir.global internal constant @ed_skabc("\83\3F\E6\24\09\23\7B\9D\62\EC\77\58\75\20\91\1E\9A\75\9C\EC\1D\19\75\5B\7D\A9\01\B9\6D\CA\3D\42")
  llvm.mlir.global internal constant @ed_pkabc("\EC\17\2B\93\AD\5E\56\3B\F4\93\2C\70\E1\24\50\34\C3\54\67\EF\2E\FD\4D\64\EB\F8\19\68\34\67\E2\BF")
  llvm.mlir.global internal constant @ed_sigabc("\DC\2A\44\59\E7\36\96\33\A5\2B\1B\F2\77\83\9A\00\20\10\09\A3\EF\BF\3E\CB\69\BE\A2\18\6C\26\B5\89\09\35\1F\C9\AC\90\B3\EC\FD\FB\C7\C6\64\31\E0\30\3D\CA\17\9C\13\8A\C1\7A\D9\BE\F1\17\73\31\A7\04")
  llvm.mlir.global internal constant @ed_msgabc("\DD\AF\35\A1\93\61\7A\BA\CC\41\73\49\AE\20\41\31\12\E6\FA\4E\89\A9\7E\A2\0A\9E\EE\E6\4B\55\D3\9A\21\92\99\2A\27\4F\C1\A8\36\BA\3C\23\A3\FE\EB\BD\45\4D\44\23\64\3C\E8\0E\2A\9A\C9\4F\A5\4C\A4\9F")
  llvm.mlir.global internal constant @ed_sig1_sl("\E5\56\43\00\C3\60\AC\72\90\86\E2\CC\80\6E\82\8A\84\87\7F\1E\B8\E5\D9\74\D8\73\E0\65\22\49\01\55\4C\8C\78\72\AA\06\4E\04\9D\BB\30\13\FB\F2\93\80\D2\5B\F5\F0\59\5B\BE\24\65\51\41\43\8E\7A\10\1B")

  // RFC 8032 §7.1 TEST 1: public key from the secret seed, signature,
  // verification; flipped bits in S and in R are rejected; the same signature with S + L (non-canonical) is rejected.
  func.func @test_ed25519_rfc8032_1() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 64 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @ed_sk1 : !llvm.ptr
    %v7 = arith.constant 0 : i64
    %v8 = llvm.mlir.addressof @ed_sk1 : !llvm.ptr
    llvm.call @ed25519_public_key(%v2, %v8) : (!llvm.ptr, !llvm.ptr) -> ()
    %v9 = llvm.mlir.addressof @ed_pk1 : !llvm.ptr
    %v10 = arith.constant 32 : i64
    %v11 = func.call @t_memeq(%v2, %v9, %v10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v12 = arith.constant 1 : i64
    %v13 = func.call @t_expect(%v1, %v11, %v12) : (i64, i1, i64) -> i64
    %v14 = llvm.mlir.addressof @ed_sk1 : !llvm.ptr
    llvm.call @ed25519_sign(%v4, %v6, %v7, %v14, %v2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %v15 = llvm.mlir.addressof @ed_sig1 : !llvm.ptr
    %v16 = arith.constant 64 : i64
    %v17 = func.call @t_memeq(%v4, %v15, %v16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = arith.constant 2 : i64
    %v19 = func.call @t_expect(%v13, %v17, %v18) : (i64, i1, i64) -> i64
    %v20 = llvm.mlir.addressof @ed_pk1 : !llvm.ptr
    %v21 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v20) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v22 = arith.constant 1 : i64
    %v23 = arith.cmpi eq, %v21, %v22 : i64
    %v24 = arith.constant 3 : i64
    %v25 = func.call @t_expect(%v19, %v23, %v24) : (i64, i1, i64) -> i64
    %v26 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v27 = llvm.load %v26 : !llvm.ptr -> i8
    %v28 = arith.constant 16 : i8
    %v29 = arith.xori %v27, %v28 : i8
    llvm.store %v29, %v26 : i8, !llvm.ptr
    %v30 = llvm.mlir.addressof @ed_pk1 : !llvm.ptr
    %v31 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v30) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v32 = arith.constant 0 : i64
    %v33 = arith.cmpi eq, %v31, %v32 : i64
    %v34 = arith.constant 4 : i64
    %v35 = func.call @t_expect(%v25, %v33, %v34) : (i64, i1, i64) -> i64
    %v36 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v37 = llvm.load %v36 : !llvm.ptr -> i8
    %v38 = arith.constant 16 : i8
    %v39 = arith.xori %v37, %v38 : i8
    llvm.store %v39, %v36 : i8, !llvm.ptr
    %v40 = llvm.getelementptr %v4[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %v41 = llvm.load %v40 : !llvm.ptr -> i8
    %v42 = arith.constant 1 : i8
    %v43 = arith.xori %v41, %v42 : i8
    llvm.store %v43, %v40 : i8, !llvm.ptr
    %v44 = llvm.mlir.addressof @ed_pk1 : !llvm.ptr
    %v45 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v44) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v46 = arith.constant 0 : i64
    %v47 = arith.cmpi eq, %v45, %v46 : i64
    %v48 = arith.constant 5 : i64
    %v49 = func.call @t_expect(%v35, %v47, %v48) : (i64, i1, i64) -> i64
    %v50 = llvm.mlir.addressof @ed_sig1_sl : !llvm.ptr
    %v51 = llvm.mlir.addressof @ed_pk1 : !llvm.ptr
    %v52 = llvm.call @ed25519_verify(%v50, %v6, %v7, %v51) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v53 = arith.constant 0 : i64
    %v54 = arith.cmpi eq, %v52, %v53 : i64
    %v55 = arith.constant 6 : i64
    %v56 = func.call @t_expect(%v49, %v54, %v55) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    return %v56 : i64
  }

  // RFC 8032 §7.1 TEST 2: public key from the secret seed, signature,
  // verification; flipped bits in S and in R are rejected; a truncated message is rejected.
  func.func @test_ed25519_rfc8032_2() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 64 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @ed_msg2 : !llvm.ptr
    %v7 = arith.constant 1 : i64
    %v8 = llvm.mlir.addressof @ed_sk2 : !llvm.ptr
    llvm.call @ed25519_public_key(%v2, %v8) : (!llvm.ptr, !llvm.ptr) -> ()
    %v9 = llvm.mlir.addressof @ed_pk2 : !llvm.ptr
    %v10 = arith.constant 32 : i64
    %v11 = func.call @t_memeq(%v2, %v9, %v10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v12 = arith.constant 1 : i64
    %v13 = func.call @t_expect(%v1, %v11, %v12) : (i64, i1, i64) -> i64
    %v14 = llvm.mlir.addressof @ed_sk2 : !llvm.ptr
    llvm.call @ed25519_sign(%v4, %v6, %v7, %v14, %v2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %v15 = llvm.mlir.addressof @ed_sig2 : !llvm.ptr
    %v16 = arith.constant 64 : i64
    %v17 = func.call @t_memeq(%v4, %v15, %v16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = arith.constant 2 : i64
    %v19 = func.call @t_expect(%v13, %v17, %v18) : (i64, i1, i64) -> i64
    %v20 = llvm.mlir.addressof @ed_pk2 : !llvm.ptr
    %v21 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v20) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v22 = arith.constant 1 : i64
    %v23 = arith.cmpi eq, %v21, %v22 : i64
    %v24 = arith.constant 3 : i64
    %v25 = func.call @t_expect(%v19, %v23, %v24) : (i64, i1, i64) -> i64
    %v26 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v27 = llvm.load %v26 : !llvm.ptr -> i8
    %v28 = arith.constant 16 : i8
    %v29 = arith.xori %v27, %v28 : i8
    llvm.store %v29, %v26 : i8, !llvm.ptr
    %v30 = llvm.mlir.addressof @ed_pk2 : !llvm.ptr
    %v31 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v30) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v32 = arith.constant 0 : i64
    %v33 = arith.cmpi eq, %v31, %v32 : i64
    %v34 = arith.constant 4 : i64
    %v35 = func.call @t_expect(%v25, %v33, %v34) : (i64, i1, i64) -> i64
    %v36 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v37 = llvm.load %v36 : !llvm.ptr -> i8
    %v38 = arith.constant 16 : i8
    %v39 = arith.xori %v37, %v38 : i8
    llvm.store %v39, %v36 : i8, !llvm.ptr
    %v40 = llvm.getelementptr %v4[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %v41 = llvm.load %v40 : !llvm.ptr -> i8
    %v42 = arith.constant 1 : i8
    %v43 = arith.xori %v41, %v42 : i8
    llvm.store %v43, %v40 : i8, !llvm.ptr
    %v44 = llvm.mlir.addressof @ed_pk2 : !llvm.ptr
    %v45 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v44) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v46 = arith.constant 0 : i64
    %v47 = arith.cmpi eq, %v45, %v46 : i64
    %v48 = arith.constant 5 : i64
    %v49 = func.call @t_expect(%v35, %v47, %v48) : (i64, i1, i64) -> i64
    %v50 = arith.constant 0 : i64
    %v51 = llvm.getelementptr %v4[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %v52 = llvm.load %v51 : !llvm.ptr -> i8
    %v53 = arith.constant 1 : i8
    %v54 = arith.xori %v52, %v53 : i8
    llvm.store %v54, %v51 : i8, !llvm.ptr
    %v55 = llvm.mlir.addressof @ed_pk2 : !llvm.ptr
    %v56 = llvm.call @ed25519_verify(%v4, %v6, %v50, %v55) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v57 = arith.constant 0 : i64
    %v58 = arith.cmpi eq, %v56, %v57 : i64
    %v59 = arith.constant 6 : i64
    %v60 = func.call @t_expect(%v49, %v58, %v59) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    return %v60 : i64
  }

  // RFC 8032 §7.1 TEST 3: public key from the secret seed, signature,
  // verification; flipped bits in S and in R are rejected; a truncated message is rejected.
  func.func @test_ed25519_rfc8032_3() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 64 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @ed_msg3 : !llvm.ptr
    %v7 = arith.constant 2 : i64
    %v8 = llvm.mlir.addressof @ed_sk3 : !llvm.ptr
    llvm.call @ed25519_public_key(%v2, %v8) : (!llvm.ptr, !llvm.ptr) -> ()
    %v9 = llvm.mlir.addressof @ed_pk3 : !llvm.ptr
    %v10 = arith.constant 32 : i64
    %v11 = func.call @t_memeq(%v2, %v9, %v10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v12 = arith.constant 1 : i64
    %v13 = func.call @t_expect(%v1, %v11, %v12) : (i64, i1, i64) -> i64
    %v14 = llvm.mlir.addressof @ed_sk3 : !llvm.ptr
    llvm.call @ed25519_sign(%v4, %v6, %v7, %v14, %v2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %v15 = llvm.mlir.addressof @ed_sig3 : !llvm.ptr
    %v16 = arith.constant 64 : i64
    %v17 = func.call @t_memeq(%v4, %v15, %v16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = arith.constant 2 : i64
    %v19 = func.call @t_expect(%v13, %v17, %v18) : (i64, i1, i64) -> i64
    %v20 = llvm.mlir.addressof @ed_pk3 : !llvm.ptr
    %v21 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v20) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v22 = arith.constant 1 : i64
    %v23 = arith.cmpi eq, %v21, %v22 : i64
    %v24 = arith.constant 3 : i64
    %v25 = func.call @t_expect(%v19, %v23, %v24) : (i64, i1, i64) -> i64
    %v26 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v27 = llvm.load %v26 : !llvm.ptr -> i8
    %v28 = arith.constant 16 : i8
    %v29 = arith.xori %v27, %v28 : i8
    llvm.store %v29, %v26 : i8, !llvm.ptr
    %v30 = llvm.mlir.addressof @ed_pk3 : !llvm.ptr
    %v31 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v30) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v32 = arith.constant 0 : i64
    %v33 = arith.cmpi eq, %v31, %v32 : i64
    %v34 = arith.constant 4 : i64
    %v35 = func.call @t_expect(%v25, %v33, %v34) : (i64, i1, i64) -> i64
    %v36 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v37 = llvm.load %v36 : !llvm.ptr -> i8
    %v38 = arith.constant 16 : i8
    %v39 = arith.xori %v37, %v38 : i8
    llvm.store %v39, %v36 : i8, !llvm.ptr
    %v40 = llvm.getelementptr %v4[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %v41 = llvm.load %v40 : !llvm.ptr -> i8
    %v42 = arith.constant 1 : i8
    %v43 = arith.xori %v41, %v42 : i8
    llvm.store %v43, %v40 : i8, !llvm.ptr
    %v44 = llvm.mlir.addressof @ed_pk3 : !llvm.ptr
    %v45 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v44) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v46 = arith.constant 0 : i64
    %v47 = arith.cmpi eq, %v45, %v46 : i64
    %v48 = arith.constant 5 : i64
    %v49 = func.call @t_expect(%v35, %v47, %v48) : (i64, i1, i64) -> i64
    %v50 = arith.constant 1 : i64
    %v51 = llvm.getelementptr %v4[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %v52 = llvm.load %v51 : !llvm.ptr -> i8
    %v53 = arith.constant 1 : i8
    %v54 = arith.xori %v52, %v53 : i8
    llvm.store %v54, %v51 : i8, !llvm.ptr
    %v55 = llvm.mlir.addressof @ed_pk3 : !llvm.ptr
    %v56 = llvm.call @ed25519_verify(%v4, %v6, %v50, %v55) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v57 = arith.constant 0 : i64
    %v58 = arith.cmpi eq, %v56, %v57 : i64
    %v59 = arith.constant 6 : i64
    %v60 = func.call @t_expect(%v49, %v58, %v59) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    return %v60 : i64
  }

  // RFC 8032 §7.1 TEST abc: public key from the secret seed, signature,
  // verification; flipped bits in S and in R are rejected; a truncated message is rejected.
  func.func @test_ed25519_rfc8032_abc() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 64 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @ed_msgabc : !llvm.ptr
    %v7 = arith.constant 64 : i64
    %v8 = llvm.mlir.addressof @ed_skabc : !llvm.ptr
    llvm.call @ed25519_public_key(%v2, %v8) : (!llvm.ptr, !llvm.ptr) -> ()
    %v9 = llvm.mlir.addressof @ed_pkabc : !llvm.ptr
    %v10 = arith.constant 32 : i64
    %v11 = func.call @t_memeq(%v2, %v9, %v10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v12 = arith.constant 1 : i64
    %v13 = func.call @t_expect(%v1, %v11, %v12) : (i64, i1, i64) -> i64
    %v14 = llvm.mlir.addressof @ed_skabc : !llvm.ptr
    llvm.call @ed25519_sign(%v4, %v6, %v7, %v14, %v2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %v15 = llvm.mlir.addressof @ed_sigabc : !llvm.ptr
    %v16 = arith.constant 64 : i64
    %v17 = func.call @t_memeq(%v4, %v15, %v16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = arith.constant 2 : i64
    %v19 = func.call @t_expect(%v13, %v17, %v18) : (i64, i1, i64) -> i64
    %v20 = llvm.mlir.addressof @ed_pkabc : !llvm.ptr
    %v21 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v20) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v22 = arith.constant 1 : i64
    %v23 = arith.cmpi eq, %v21, %v22 : i64
    %v24 = arith.constant 3 : i64
    %v25 = func.call @t_expect(%v19, %v23, %v24) : (i64, i1, i64) -> i64
    %v26 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v27 = llvm.load %v26 : !llvm.ptr -> i8
    %v28 = arith.constant 16 : i8
    %v29 = arith.xori %v27, %v28 : i8
    llvm.store %v29, %v26 : i8, !llvm.ptr
    %v30 = llvm.mlir.addressof @ed_pkabc : !llvm.ptr
    %v31 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v30) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v32 = arith.constant 0 : i64
    %v33 = arith.cmpi eq, %v31, %v32 : i64
    %v34 = arith.constant 4 : i64
    %v35 = func.call @t_expect(%v25, %v33, %v34) : (i64, i1, i64) -> i64
    %v36 = llvm.getelementptr %v4[63] : (!llvm.ptr) -> !llvm.ptr, i8
    %v37 = llvm.load %v36 : !llvm.ptr -> i8
    %v38 = arith.constant 16 : i8
    %v39 = arith.xori %v37, %v38 : i8
    llvm.store %v39, %v36 : i8, !llvm.ptr
    %v40 = llvm.getelementptr %v4[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %v41 = llvm.load %v40 : !llvm.ptr -> i8
    %v42 = arith.constant 1 : i8
    %v43 = arith.xori %v41, %v42 : i8
    llvm.store %v43, %v40 : i8, !llvm.ptr
    %v44 = llvm.mlir.addressof @ed_pkabc : !llvm.ptr
    %v45 = llvm.call @ed25519_verify(%v4, %v6, %v7, %v44) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v46 = arith.constant 0 : i64
    %v47 = arith.cmpi eq, %v45, %v46 : i64
    %v48 = arith.constant 5 : i64
    %v49 = func.call @t_expect(%v35, %v47, %v48) : (i64, i1, i64) -> i64
    %v50 = arith.constant 63 : i64
    %v51 = llvm.getelementptr %v4[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %v52 = llvm.load %v51 : !llvm.ptr -> i8
    %v53 = arith.constant 1 : i8
    %v54 = arith.xori %v52, %v53 : i8
    llvm.store %v54, %v51 : i8, !llvm.ptr
    %v55 = llvm.mlir.addressof @ed_pkabc : !llvm.ptr
    %v56 = llvm.call @ed25519_verify(%v4, %v6, %v50, %v55) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v57 = arith.constant 0 : i64
    %v58 = arith.cmpi eq, %v56, %v57 : i64
    %v59 = arith.constant 6 : i64
    %v60 = func.call @t_expect(%v49, %v58, %v59) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    return %v60 : i64
  }

  // Fixed-base table sweep: 64 seeds (byte i of seed k = 37 k + 11 i + 1)
  // whose public keys A = [a]B and nonces R = [r]B come from the build-time
  // table; verify checks [S]B = R + [k]A with the per-call variable-base
  // table for [k]A, so any wrong table entry a digit selects breaks the
  // equation.  Each signature must verify and fail under the next key.
  func.func @test_ed25519_fixed_base_sweep() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c37 = arith.constant 37 : i64
    %c64 = arith.constant 64 : i64
    %c192 = arith.constant 192 : i64
    %buf = llvm.call @alloc_zeroed(%c192) : (i64) -> !llvm.ptr
    %seed = llvm.getelementptr %buf[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %pk = llvm.getelementptr %buf[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %sig = llvm.getelementptr %buf[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %pk2 = llvm.getelementptr %buf[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %err = scf.for %k = %c0 to %c64 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      scf.for %i = %c0 to %c32 step %c1 : i64 {
        %a = arith.muli %k, %c37 : i64
        %b = arith.muli %i, %c11 : i64
        %v = arith.addi %a, %b : i64
        %v1 = arith.addi %v, %c1 : i64
        %v8 = arith.trunci %v1 : i64 to i8
        %p = llvm.getelementptr %seed[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %p : i8, !llvm.ptr
      }
      llvm.call @ed25519_public_key(%pk, %seed) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @ed25519_sign(%sig, %seed, %c32, %seed, %pk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
      %ok = llvm.call @ed25519_verify(%sig, %seed, %c32, %pk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %e1 = func.call @t_expect_eq(%e, %ok, %c1, %c1) : (i64, i64, i64, i64) -> i64
      // The next seed's key must not verify this signature.
      %s0 = llvm.load %seed : !llvm.ptr -> i8
      %one8 = arith.constant 1 : i8
      %s1 = arith.addi %s0, %one8 : i8
      llvm.store %s1, %seed : i8, !llvm.ptr
      llvm.call @ed25519_public_key(%pk2, %seed) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.store %s0, %seed : i8, !llvm.ptr
      %bad = llvm.call @ed25519_verify(%sig, %seed, %c32, %pk2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %c2 = arith.constant 2 : i64
      %e2 = func.call @t_expect_eq(%e1, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %err : i64
  }
}
