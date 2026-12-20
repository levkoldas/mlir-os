// ML-KEM-768 known-answer tests (FIPS 203, deterministic KeyGen_internal /
// Encaps_internal).  Expected values were produced by a host reference
// implementation of FIPS 203 whose ek/dk equal OpenSSL 4.1's ML-KEM-768
// keys for the same seed (d || z) and whose ciphertexts OpenSSL decapsulates
// to the same K; large outputs are embedded as their SHA3-256.
//
// test_mlkem_bench: TSC cycles of keypair_derand, encaps_derand and
// decaps (best of 16 runs each), printed as
// "bench: mlkem768 keygen <c> encaps <c> decaps <c> cycles".
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @mlkem768_keypair_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mlkem768_encaps_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mlkem768_decaps(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_bench("bench: mlkem768 keygen \00")
  llvm.mlir.global internal constant @m_enc(" encaps \00")
  llvm.mlir.global internal constant @m_dec(" decaps \00")
  llvm.mlir.global internal constant @m_cyc(" cycles\0A\00")
  llvm.mlir.global internal constant @kem_d("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F")
  llvm.mlir.global internal constant @kem_z("\20\21\22\23\24\25\26\27\28\29\2A\2B\2C\2D\2E\2F\30\31\32\33\34\35\36\37\38\39\3A\3B\3C\3D\3E\3F")
  llvm.mlir.global internal constant @kem_m("\40\41\42\43\44\45\46\47\48\49\4A\4B\4C\4D\4E\4F\50\51\52\53\54\55\56\57\58\59\5A\5B\5C\5D\5E\5F")
  llvm.mlir.global internal constant @kem_ek_h("\A2\4E\16\D8\F8\F9\38\3A\95\B7\70\50\F4\D9\FD\2F\57\33\EE\C1\D6\3E\F3\C2\3E\BF\99\18\17\36\69\A7")
  llvm.mlir.global internal constant @kem_dk_h("\11\49\F1\7C\3C\4A\C6\AB\1E\3E\2D\9D\8B\D0\17\13\55\AC\0F\A3\1B\B8\85\5C\48\CE\AD\E8\74\C0\86\4B")
  llvm.mlir.global internal constant @kem_ct_h("\B4\CF\BD\24\CE\F6\7A\FD\37\64\27\6C\69\80\E0\F8\8F\8E\9C\A5\7F\59\B7\F1\2F\E1\A9\C1\E7\2F\47\10")
  llvm.mlir.global internal constant @kem_ss("\9C\DD\D0\89\FF\E7\0E\39\96\E7\6F\7C\8D\06\74\6D\F3\4D\07\E8\65\7B\C0\FC\F2\BB\0E\1C\30\84\AE\A1")
  llvm.mlir.global internal constant @kem_rej_ss("\F9\3A\6D\49\17\14\F8\41\00\F5\F3\41\3D\33\6B\62\29\C7\A5\0C\9F\9C\79\6C\97\F8\FA\1C\39\15\8B\6D")

  // KeyGen_internal(d = 00..1f, z = 20..3f): SHA3-256 of ek and dk.
  func.func @test_mlkem_keygen() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 1184 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 2400 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @kem_d : !llvm.ptr
    %v7 = llvm.mlir.addressof @kem_z : !llvm.ptr
    llvm.call @mlkem768_keypair_derand(%v2, %v4, %v6, %v7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %v9 = arith.constant 32 : i64
    %v8 = llvm.call @alloc_zeroed(%v9) : (i64) -> !llvm.ptr
    %v10 = arith.constant 1184 : i64
    algo.hash sha3_256 %v8, %v2, %v10
    %v11 = llvm.mlir.addressof @kem_ek_h : !llvm.ptr
    %v12 = arith.constant 32 : i64
    %v13 = func.call @t_memeq(%v8, %v11, %v12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v14 = arith.constant 1 : i64
    %v15 = func.call @t_expect(%v1, %v13, %v14) : (i64, i1, i64) -> i64
    %v17 = arith.constant 32 : i64
    %v16 = llvm.call @alloc_zeroed(%v17) : (i64) -> !llvm.ptr
    %v18 = arith.constant 2400 : i64
    algo.hash sha3_256 %v16, %v4, %v18
    %v19 = llvm.mlir.addressof @kem_dk_h : !llvm.ptr
    %v20 = arith.constant 32 : i64
    %v21 = func.call @t_memeq(%v16, %v19, %v20) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v22 = arith.constant 2 : i64
    %v23 = func.call @t_expect(%v15, %v21, %v22) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v8) : (!llvm.ptr) -> ()
    llvm.call @free(%v16) : (!llvm.ptr) -> ()
    return %v23 : i64
  }

  // Encaps_internal(ek, m = 40..5f): SHA3-256 of c and the shared key K;
  // Decaps recovers K.
  func.func @test_mlkem_encaps_decaps() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 1184 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 2400 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @kem_d : !llvm.ptr
    %v7 = llvm.mlir.addressof @kem_z : !llvm.ptr
    llvm.call @mlkem768_keypair_derand(%v2, %v4, %v6, %v7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %v9 = arith.constant 1088 : i64
    %v8 = llvm.call @alloc_zeroed(%v9) : (i64) -> !llvm.ptr
    %v11 = arith.constant 32 : i64
    %v10 = llvm.call @alloc_zeroed(%v11) : (i64) -> !llvm.ptr
    %v13 = arith.constant 32 : i64
    %v12 = llvm.call @alloc_zeroed(%v13) : (i64) -> !llvm.ptr
    %v14 = llvm.mlir.addressof @kem_m : !llvm.ptr
    %v15 = llvm.call @mlkem768_encaps_derand(%v8, %v10, %v2, %v14) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v16 = arith.constant 0 : i64
    %v17 = arith.cmpi eq, %v15, %v16 : i64
    %v18 = arith.constant 1 : i64
    %v19 = func.call @t_expect(%v1, %v17, %v18) : (i64, i1, i64) -> i64
    %v21 = arith.constant 32 : i64
    %v20 = llvm.call @alloc_zeroed(%v21) : (i64) -> !llvm.ptr
    %v22 = arith.constant 1088 : i64
    algo.hash sha3_256 %v20, %v8, %v22
    %v23 = llvm.mlir.addressof @kem_ct_h : !llvm.ptr
    %v24 = arith.constant 32 : i64
    %v25 = func.call @t_memeq(%v20, %v23, %v24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v26 = arith.constant 2 : i64
    %v27 = func.call @t_expect(%v19, %v25, %v26) : (i64, i1, i64) -> i64
    %v28 = llvm.mlir.addressof @kem_ss : !llvm.ptr
    %v29 = arith.constant 32 : i64
    %v30 = func.call @t_memeq(%v10, %v28, %v29) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v31 = arith.constant 3 : i64
    %v32 = func.call @t_expect(%v27, %v30, %v31) : (i64, i1, i64) -> i64
    %v33 = llvm.call @mlkem768_decaps(%v12, %v8, %v4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v34 = arith.constant 0 : i64
    %v35 = arith.cmpi eq, %v33, %v34 : i64
    %v36 = arith.constant 4 : i64
    %v37 = func.call @t_expect(%v32, %v35, %v36) : (i64, i1, i64) -> i64
    %v38 = llvm.mlir.addressof @kem_ss : !llvm.ptr
    %v39 = arith.constant 32 : i64
    %v40 = func.call @t_memeq(%v12, %v38, %v39) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v41 = arith.constant 5 : i64
    %v42 = func.call @t_expect(%v37, %v40, %v41) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v8) : (!llvm.ptr) -> ()
    llvm.call @free(%v10) : (!llvm.ptr) -> ()
    llvm.call @free(%v12) : (!llvm.ptr) -> ()
    llvm.call @free(%v20) : (!llvm.ptr) -> ()
    return %v42 : i64
  }

  // Decaps of a ciphertext with bit 6 of byte 1000 flipped returns the
  // implicit-rejection key J(z || c') (FIPS 203 Algorithm 18), not K.
  func.func @test_mlkem_implicit_rejection() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 1184 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 2400 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @kem_d : !llvm.ptr
    %v7 = llvm.mlir.addressof @kem_z : !llvm.ptr
    llvm.call @mlkem768_keypair_derand(%v2, %v4, %v6, %v7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %v9 = arith.constant 1088 : i64
    %v8 = llvm.call @alloc_zeroed(%v9) : (i64) -> !llvm.ptr
    %v11 = arith.constant 32 : i64
    %v10 = llvm.call @alloc_zeroed(%v11) : (i64) -> !llvm.ptr
    %v13 = arith.constant 32 : i64
    %v12 = llvm.call @alloc_zeroed(%v13) : (i64) -> !llvm.ptr
    %v14 = llvm.mlir.addressof @kem_m : !llvm.ptr
    %v15 = llvm.call @mlkem768_encaps_derand(%v8, %v10, %v2, %v14) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v16 = llvm.getelementptr %v8[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    %v17 = llvm.load %v16 : !llvm.ptr -> i8
    %v18 = arith.constant 64 : i8
    %v19 = arith.xori %v17, %v18 : i8
    llvm.store %v19, %v16 : i8, !llvm.ptr
    %v20 = llvm.call @mlkem768_decaps(%v12, %v8, %v4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v21 = arith.constant 0 : i64
    %v22 = arith.cmpi eq, %v20, %v21 : i64
    %v23 = arith.constant 1 : i64
    %v24 = func.call @t_expect(%v1, %v22, %v23) : (i64, i1, i64) -> i64
    %v25 = llvm.mlir.addressof @kem_rej_ss : !llvm.ptr
    %v26 = arith.constant 32 : i64
    %v27 = func.call @t_memeq(%v12, %v25, %v26) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v28 = arith.constant 2 : i64
    %v29 = func.call @t_expect(%v24, %v27, %v28) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v8) : (!llvm.ptr) -> ()
    llvm.call @free(%v10) : (!llvm.ptr) -> ()
    llvm.call @free(%v12) : (!llvm.ptr) -> ()
    return %v29 : i64
  }

  // FIPS 203 §7 input checks: an ek coefficient >= q fails the modulus
  // check; a dk whose H(ek) field is corrupted fails the hash check.
  func.func @test_mlkem_input_checks() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 1184 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 2400 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @kem_d : !llvm.ptr
    %v7 = llvm.mlir.addressof @kem_z : !llvm.ptr
    llvm.call @mlkem768_keypair_derand(%v2, %v4, %v6, %v7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %v9 = arith.constant 1088 : i64
    %v8 = llvm.call @alloc_zeroed(%v9) : (i64) -> !llvm.ptr
    %v11 = arith.constant 32 : i64
    %v10 = llvm.call @alloc_zeroed(%v11) : (i64) -> !llvm.ptr
    %v12 = arith.constant 255 : i8
    llvm.store %v12, %v2 : i8, !llvm.ptr
    %v13 = llvm.getelementptr %v2[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %v14 = llvm.load %v13 : !llvm.ptr -> i8
    %v15 = arith.constant 15 : i8
    %v16 = arith.ori %v14, %v15 : i8
    llvm.store %v16, %v13 : i8, !llvm.ptr
    %v17 = llvm.mlir.addressof @kem_m : !llvm.ptr
    %v18 = llvm.call @mlkem768_encaps_derand(%v8, %v10, %v2, %v17) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v19 = arith.constant 1 : i64
    %v20 = arith.cmpi eq, %v18, %v19 : i64
    %v21 = arith.constant 1 : i64
    %v22 = func.call @t_expect(%v1, %v20, %v21) : (i64, i1, i64) -> i64
    %v23 = llvm.getelementptr %v4[2340] : (!llvm.ptr) -> !llvm.ptr, i8
    %v24 = llvm.load %v23 : !llvm.ptr -> i8
    %v25 = arith.constant 1 : i8
    %v26 = arith.xori %v24, %v25 : i8
    llvm.store %v26, %v23 : i8, !llvm.ptr
    %v27 = llvm.call @mlkem768_decaps(%v10, %v8, %v4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %v28 = arith.constant 1 : i64
    %v29 = arith.cmpi eq, %v27, %v28 : i64
    %v30 = arith.constant 2 : i64
    %v31 = func.call @t_expect(%v22, %v29, %v30) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v8) : (!llvm.ptr) -> ()
    llvm.call @free(%v10) : (!llvm.ptr) -> ()
    return %v31 : i64
  }

  func.func @test_mlkem_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %max = arith.constant 9223372036854775807 : i64
    %ekn = arith.constant 1184 : i64
    %dkn = arith.constant 2400 : i64
    %ctn = arith.constant 1088 : i64
    %ek = llvm.call @alloc_zeroed(%ekn) : (i64) -> !llvm.ptr
    %dk = llvm.call @alloc_zeroed(%dkn) : (i64) -> !llvm.ptr
    %ct = llvm.call @alloc_zeroed(%ctn) : (i64) -> !llvm.ptr
    %ss = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %ss2 = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %d = llvm.mlir.addressof @kem_d : !llvm.ptr
    %z = llvm.mlir.addressof @kem_z : !llvm.ptr
    %m = llvm.mlir.addressof @kem_m : !llvm.ptr
    // The return codes feed the verdict, so no timed call is dead code.
    %t:4 = scf.for %i = %c0 to %c16 step %c1 iter_args(%bk = %max, %be = %max, %bd = %max, %rc = %c0) -> (i64, i64, i64, i64) : i64 {
      %s0 = native.rdtsc
      llvm.call @mlkem768_keypair_derand(%ek, %dk, %d, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %s1 = native.rdtsc
      %re = llvm.call @mlkem768_encaps_derand(%ct, %ss, %ek, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %s2 = native.rdtsc
      %rd = llvm.call @mlkem768_decaps(%ss2, %ct, %dk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %s3 = native.rdtsc
      %dk0 = arith.subi %s1, %s0 : i64
      %de0 = arith.subi %s2, %s1 : i64
      %dd0 = arith.subi %s3, %s2 : i64
      %nk = arith.minui %bk, %dk0 : i64
      %ne = arith.minui %be, %de0 : i64
      %nd = arith.minui %bd, %dd0 : i64
      %r1 = arith.ori %rc, %re : i64
      %r2 = arith.ori %r1, %rd : i64
      scf.yield %nk, %ne, %nd, %r2 : i64, i64, i64, i64
    }
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#0) : (i64) -> ()
    %me = llvm.mlir.addressof @m_enc : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#1) : (i64) -> ()
    %md = llvm.mlir.addressof @m_dec : !llvm.ptr
    llvm.call @puts(%md) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#2) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cyc : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %same = func.call @t_memeq(%ss, %ss2, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok0 = arith.cmpi eq, %t#3, %c0 : i64
    %a0 = func.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect(%a0, %same, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%ek) : (!llvm.ptr) -> ()
    llvm.call @free(%dk) : (!llvm.ptr) -> ()
    llvm.call @free(%ct) : (!llvm.ptr) -> ()
    llvm.call @free(%ss) : (!llvm.ptr) -> ()
    llvm.call @free(%ss2) : (!llvm.ptr) -> ()
    return %a1 : i64
  }
}
