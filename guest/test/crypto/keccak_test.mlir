// Keccak sponge tests.  Expected digests are the FIPS 202 values (NIST
// "Examples with Intermediate Values" for SHA-3 and SHAKE), reproduced with
// Python hashlib before embedding.
//
// test_keccak_x4: the 4-way sponge (keccak_x4_absorb_once /
// keccak_x4_squeezeblocks) against the FIPS 202 SHAKE128 value of the
// 1600-bit 0xA3 message in every lane, and against four scalar SHAKE128
// (34-byte inputs, three blocks) and SHAKE256 (66-byte inputs, two blocks)
// runs over distinct inputs per lane.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sha3_512(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @shake256(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @shake128_init(!llvm.ptr)
  llvm.func @keccak_init(!llvm.ptr, i64, i64)
  llvm.func @keccak_absorb(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @keccak_squeeze(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @shake256_init(!llvm.ptr)
  llvm.func @keccak_x4_absorb_once(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @keccak_x4_squeezeblocks(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.mlir.global internal constant @abc("\61\62\63")
  llvm.mlir.global internal constant @m1600("\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3\A3")
  llvm.mlir.global internal constant @sha3_256_abc("\3A\98\5D\A7\4F\E2\25\B2\04\5C\17\2D\6B\D3\90\BD\85\5F\08\6E\3E\9D\52\5B\46\BF\E2\45\11\43\15\32")
  llvm.mlir.global internal constant @sha3_256_empty("\A7\FF\C6\F8\BF\1E\D7\66\51\C1\47\56\A0\61\D6\62\F5\80\FF\4D\E4\3B\49\FA\82\D8\0A\4B\80\F8\43\4A")
  llvm.mlir.global internal constant @sha3_256_1600("\79\F3\8A\DE\C5\C2\03\07\A9\8E\F7\6E\83\24\AF\BF\D4\6C\FD\81\B2\2E\39\73\C6\5F\A1\BD\9D\E3\17\87")
  llvm.mlir.global internal constant @sha3_512_abc("\B7\51\85\0B\1A\57\16\8A\56\93\CD\92\4B\6B\09\6E\08\F6\21\82\74\44\F7\0D\88\4F\5D\02\40\D2\71\2E\10\E1\16\E9\19\2A\F3\C9\1A\7E\C5\76\47\E3\93\40\57\34\0B\4C\F4\08\D5\A5\65\92\F8\27\4E\EC\53\F0")
  llvm.mlir.global internal constant @sha3_512_1600("\E7\6D\FA\D2\20\84\A8\B1\46\7F\CF\2F\FA\58\36\1B\EC\76\28\ED\F5\F3\FD\C0\E4\80\5D\C4\8C\AE\EC\A8\1B\7C\13\C3\0A\DF\52\A3\65\95\84\73\9A\2D\F4\6B\E5\89\C5\1C\A1\A4\A8\41\6D\F6\54\5A\1C\E8\BA\00")
  llvm.mlir.global internal constant @shake128_empty("\7F\9C\2B\A4\E8\8F\82\7D\61\60\45\50\76\05\85\3E\D7\3B\80\93\F6\EF\BC\88\EB\1A\6E\AC\FA\66\EF\26")
  llvm.mlir.global internal constant @shake256_empty("\46\B9\DD\2B\0B\A8\8D\13\23\3B\3F\EB\74\3E\EB\24\3F\CD\52\EA\62\B8\1B\82\B5\0C\27\64\6E\D5\76\2F\D7\5D\C4\DD\D8\C0\F2\00\CB\05\01\9D\67\B5\92\F6\FC\82\1C\49\47\9A\B4\86\40\29\2E\AC\B3\B7\C4\BE")
  llvm.mlir.global internal constant @shake128_1600("\13\1A\B8\D2\B5\94\94\6B\9C\81\33\3F\9B\B6\E0\CE\75\C3\B9\31\04\FA\34\69\D3\91\74\57\38\5D\A0\37\CF\23\2E\F7\16\4A\6D\1E\B4\48\C8\90\81\86\AD\85\2D\3F\85\A5\CF\28\DA\1A\B6\FE\34\38\17\19\78\46\7F\1C\05\D5\8C\7E\F3\8C\28\4C\41\F6\C2\22\1A\76\F1\2A\B1\C0\40\82\66\02\50\80\22\94\FB\87\18\02\13\FD\EF\5B\0E\CB\7D\F5\0C\A1\F8\55\5B\E1\4D\32\E1\0F\6E\DC\DE\89\2C\09\42\4B\29\F5\97\AF\C2\70\C9\04\55\6B\FC\B4\7A\7D\40\77\8D\39\09\23\64\2B\3C\BD\05\79\E6\09\08\D5\A0\00\C1\D0\8B\98\EF\93\3F\80\64\45\BF\87\F8\B0\09\BA\9E\94\F7\26\61\22\ED\7A\C2\4E\5E\26\6C\42\A8\2F\A1\BB\EF\B7\B8\DB\00\66\E1\6A\85\E0\49\3F\07\DF\48\09\AE\C0\84\A5\93\74\8A\C3\DD\E5\A6\D7\AA\E1\E8\B6\E5\35\2B\2D\71\EF\BB\47\D4\CA\EE\D5\E6\D6\33\80\5D\2D\32\3E\6F\D8\1B\46\84\B9\3A\26\77\D4\5E\74\21\C2\C6\AE\A2\59\B8\55\A6\98\FD\7D\13\47\7A\1F\E5\3E\5A\4A\61\97\DB\EC\5C\E9\5F\50\5B\52\0B\CD\95\70\C4\A8\26\5A\7E\01\F8\9C\0C\00\2C\59\BF\EC\6C\D4\A5\C1\09\25\89\53\EE\5E\E7\0C\D5\77\EE\21\7A\F2\1F\A7\01\78\F0\94\6C\9B\F6\CA\87\51\79\34\79\F6\B5\37\73\7E\40\B6\ED\28\51\1D\8A\2D\7E\73\EB\75\F8\DA\AC\91\2F\F9\06\E0\AB\95\5B\08\3B\AC\45\A8\E5\E9\B7\44\C8\50\6F\37\E9\B4\E7\49\A1\84\B3\0F\43\EB\18\8D\85\5F\1B\70\D7\1F\F3\E5\0C\53\7A\C1\B0\F8\97\4F\0F\E1\A6\AD\29\5B\A4\2F\6A\EC\74\D1\23\A7\AB\ED\DE\6E\2C\07\11\CA\B3\6B\E5\AC\B1\A5\A1\1A\4B\1D\B0\8B\A6\98\2E\FC\CD\71\69\29\A7\74\1C\FC\63\AA\44\35\E0\B6\9A\90\63\E8\80\79\5C\3D\C5\EF\32\72\E1\1C\49\7A\91\AC\F6\99\FE\FE\E2\06\22\7A\44\C9\FB\35\9F\D5\6A\C0\A9\A7\5A\74\3C\FF\68\62\F1\7D\72\59\AB\07\52\16\C0\69\95\11\64\3B\64\39")
  llvm.mlir.global internal constant @shake256_1600("\CD\8A\92\0E\D1\41\AA\04\07\A2\2D\59\28\86\52\E9\D9\F1\A7\EE\0C\1E\7C\1C\A6\99\42\4D\A8\4A\90\4D\2D\70\0C\AA\E7\39\6E\CE\96\60\44\40\57\7D\A4\F3\AA\22\AE\B8\85\7F\96\1C\4C\D8\E0\6F\0A\E6\61\0B\10\48\A7\F6\4E\10\74\CD\62\9E\85\AD\75\66\04\8E\FC\4F\B5\00\B4\86\A3\30\9A\8F\26\72\4C\0E\D6\28\00\1A\10\99\42\24\68\DE\72\6F\10\61\D9\9E\B9\E9\36\04\D5\AA\74\67\D4\B1\BD\64\84\58\2A\38\43\17\D7\F4\7D\75\0B\8F\54\99\51\2B\B8\5A\22\6C\42\43\55\6E\69\6F\6B\D0\72\C5\AA\2D\9B\69\73\02\44\B5\68\53\D1\69\70\AD\81\7E\21\3E\47\06\18\17\80\01\C9\FB\56\C5\4F\EF\A5\FE\E6\7D\2D\A5\24\BB\3B\0B\61\EF\0E\91\14\A9\2C\DB\B6\CC\CB\98\61\5C\FE\76\E3\51\0D\D8\8D\1C\C2\8F\F9\92\87\51\2F\24\BF\AF\A1\A7\68\77\B6\F3\71\98\E3\A6\41\C6\8A\7C\42\D4\5F\A7\AC\C1\0D\AE\5F\3C\EF\B7\B7\35\F1\2D\4E\58\9F\7A\45\6E\78\C0\F5\E4\C4\47\1F\FF\A5\E4\FA\05\14\AE\97\4D\8C\26\48\51\3B\5D\B4\94\CE\A8\47\15\6D\27\7A\D0\E1\41\C2\4C\78\39\06\4C\D0\88\51\BC\2E\7C\A1\09\FD\4E\25\1C\35\BB\0A\04\FB\05\B3\64\FF\8C\4D\8B\59\BC\30\3E\25\32\8C\09\A8\82\E9\52\51\8E\1A\8A\E0\FF\26\5D\61\C4\65\89\69\73\D7\49\04\99\DC\63\9F\B8\50\2B\39\45\67\91\B1\B6\EC\5B\CC\5D\9A\C3\6A\6D\F6\22\A0\70\D4\3F\ED\78\1F\5F\14\9F\7B\62\67\5E\7D\1A\4D\6D\EC\48\C1\C7\16\45\86\EA\E0\6A\51\20\8C\0B\79\12\44\D3\07\72\65\05\C3\AD\4B\26\B6\82\23\77\25\7A\A1\52\03\75\60\A7\39\71\4A\3C\A7\9B\D6\05\54\7C\9B\78\DD\1F\59\6F\2D\4F\17\91\BC\68\9A\0E\9B\79\9A\37\33\9C\04\27\57\33\74\01\43\EF\5D\2B\58\B9\6A\36\3D\4E\08\07\6A\1A\9D\78\46\43\6E\4D\CA\57\28\B6\F7\60\EE\F0\CA\92\BF\0B\E5\61\5E\96\95\9D\76\71\97\A0\BE\EB")


  // FIPS 202 SHA3-256: "abc", empty and the 1600-bit 0xA3 message of the NIST
  // examples with intermediate values (csrc.nist.gov, SHA3-256_Msg0/1600).
  func.func @test_keccak_sha3_256() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 32 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v4 = llvm.mlir.addressof @abc : !llvm.ptr
    %v5 = arith.constant 0 : i64
    %v6 = arith.constant 3 : i64
    algo.hash sha3_256 %v2, %v4, %v6
    %v7 = llvm.mlir.addressof @sha3_256_abc : !llvm.ptr
    %v8 = arith.constant 32 : i64
    %v9 = func.call @t_memeq(%v2, %v7, %v8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v10 = arith.constant 1 : i64
    %v11 = func.call @t_expect(%v1, %v9, %v10) : (i64, i1, i64) -> i64
    algo.hash sha3_256 %v2, %v4, %v5
    %v12 = llvm.mlir.addressof @sha3_256_empty : !llvm.ptr
    %v13 = arith.constant 32 : i64
    %v14 = func.call @t_memeq(%v2, %v12, %v13) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v15 = arith.constant 2 : i64
    %v16 = func.call @t_expect(%v11, %v14, %v15) : (i64, i1, i64) -> i64
    %v17 = llvm.mlir.addressof @m1600 : !llvm.ptr
    %v18 = arith.constant 200 : i64
    algo.hash sha3_256 %v2, %v17, %v18
    %v19 = llvm.mlir.addressof @sha3_256_1600 : !llvm.ptr
    %v20 = arith.constant 32 : i64
    %v21 = func.call @t_memeq(%v2, %v19, %v20) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v22 = arith.constant 3 : i64
    %v23 = func.call @t_expect(%v16, %v21, %v22) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    return %v23 : i64
  }

  // FIPS 202 SHA3-512: "abc" and the 1600-bit 0xA3 message (NIST examples).
  func.func @test_keccak_sha3_512() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 64 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v4 = llvm.mlir.addressof @abc : !llvm.ptr
    %v5 = arith.constant 3 : i64
    %v6 = llvm.mlir.addressof @m1600 : !llvm.ptr
    %v7 = arith.constant 200 : i64
    llvm.call @sha3_512(%v2, %v4, %v5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v8 = llvm.mlir.addressof @sha3_512_abc : !llvm.ptr
    %v9 = arith.constant 64 : i64
    %v10 = func.call @t_memeq(%v2, %v8, %v9) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v11 = arith.constant 1 : i64
    %v12 = func.call @t_expect(%v1, %v10, %v11) : (i64, i1, i64) -> i64
    llvm.call @sha3_512(%v2, %v6, %v7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v13 = llvm.mlir.addressof @sha3_512_1600 : !llvm.ptr
    %v14 = arith.constant 64 : i64
    %v15 = func.call @t_memeq(%v2, %v13, %v14) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v16 = arith.constant 2 : i64
    %v17 = func.call @t_expect(%v12, %v15, %v16) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    return %v17 : i64
  }

  // SHAKE128 through the streaming interface mlkem uses.
  func.func private @shake128(%out: !llvm.ptr, %outlen: i64, %in: !llvm.ptr, %len: i64) {
    %c224 = arith.constant 224 : i64
    %st = llvm.alloca %c224 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @shake128_init(%st) : (!llvm.ptr) -> ()
    llvm.call @keccak_absorb(%st, %in, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_squeeze(%st, %out, %outlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // FIPS 202 SHAKE128/256: empty input and the 1600-bit 0xA3 message with
  // 4096-bit output (NIST examples), output spanning several squeeze blocks.
  func.func @test_keccak_shake() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 512 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v4 = arith.constant 0 : i64
    %v5 = llvm.mlir.addressof @m1600 : !llvm.ptr
    %v6 = arith.constant 200 : i64
    %v7 = arith.constant 32 : i64
    %v8 = arith.constant 64 : i64
    %v9 = arith.constant 512 : i64
    func.call @shake128(%v2, %v7, %v5, %v4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %v10 = llvm.mlir.addressof @shake128_empty : !llvm.ptr
    %v11 = arith.constant 32 : i64
    %v12 = func.call @t_memeq(%v2, %v10, %v11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v13 = arith.constant 1 : i64
    %v14 = func.call @t_expect(%v1, %v12, %v13) : (i64, i1, i64) -> i64
    llvm.call @shake256(%v2, %v8, %v5, %v4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %v15 = llvm.mlir.addressof @shake256_empty : !llvm.ptr
    %v16 = arith.constant 64 : i64
    %v17 = func.call @t_memeq(%v2, %v15, %v16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = arith.constant 2 : i64
    %v19 = func.call @t_expect(%v14, %v17, %v18) : (i64, i1, i64) -> i64
    func.call @shake128(%v2, %v9, %v5, %v6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %v20 = llvm.mlir.addressof @shake128_1600 : !llvm.ptr
    %v21 = arith.constant 512 : i64
    %v22 = func.call @t_memeq(%v2, %v20, %v21) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v23 = arith.constant 3 : i64
    %v24 = func.call @t_expect(%v19, %v22, %v23) : (i64, i1, i64) -> i64
    llvm.call @shake256(%v2, %v9, %v5, %v6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %v25 = llvm.mlir.addressof @shake256_1600 : !llvm.ptr
    %v26 = arith.constant 512 : i64
    %v27 = func.call @t_memeq(%v2, %v25, %v26) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v28 = arith.constant 4 : i64
    %v29 = func.call @t_expect(%v24, %v27, %v28) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    return %v29 : i64
  }

  // Incremental sponge: uneven absorb pieces crossing the rate boundary and
  // uneven squeezes give the SHAKE128 / SHA3-256 results.
  func.func @test_keccak_incremental() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 512 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 224 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v6 = llvm.mlir.addressof @m1600 : !llvm.ptr
    llvm.call @shake128_init(%v4) : (!llvm.ptr) -> ()
    %v7 = arith.constant 1 : i64
    llvm.call @keccak_absorb(%v4, %v6, %v7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v8 = llvm.getelementptr %v6[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %v9 = arith.constant 135 : i64
    llvm.call @keccak_absorb(%v4, %v8, %v9) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v10 = llvm.getelementptr %v6[136] : (!llvm.ptr) -> !llvm.ptr, i8
    %v11 = arith.constant 2 : i64
    llvm.call @keccak_absorb(%v4, %v10, %v11) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v12 = llvm.getelementptr %v6[138] : (!llvm.ptr) -> !llvm.ptr, i8
    %v13 = arith.constant 62 : i64
    llvm.call @keccak_absorb(%v4, %v12, %v13) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v14 = arith.constant 7 : i64
    llvm.call @keccak_squeeze(%v4, %v2, %v14) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v15 = llvm.getelementptr %v2[7] : (!llvm.ptr) -> !llvm.ptr, i8
    %v16 = arith.constant 161 : i64
    llvm.call @keccak_squeeze(%v4, %v15, %v16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v17 = llvm.getelementptr %v2[168] : (!llvm.ptr) -> !llvm.ptr, i8
    %v18 = arith.constant 168 : i64
    llvm.call @keccak_squeeze(%v4, %v17, %v18) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v19 = llvm.getelementptr %v2[336] : (!llvm.ptr) -> !llvm.ptr, i8
    %v20 = arith.constant 1 : i64
    llvm.call @keccak_squeeze(%v4, %v19, %v20) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v21 = llvm.getelementptr %v2[337] : (!llvm.ptr) -> !llvm.ptr, i8
    %v22 = arith.constant 175 : i64
    llvm.call @keccak_squeeze(%v4, %v21, %v22) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v23 = llvm.mlir.addressof @shake128_1600 : !llvm.ptr
    %v24 = arith.constant 512 : i64
    %v25 = func.call @t_memeq(%v2, %v23, %v24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v26 = arith.constant 1 : i64
    %v27 = func.call @t_expect(%v1, %v25, %v26) : (i64, i1, i64) -> i64
    // SHA3-256: rate 136 bytes, domain byte 0x06.
    %r136 = arith.constant 136 : i64
    %ds6 = arith.constant 6 : i64
    llvm.call @keccak_init(%v4, %r136, %ds6) : (!llvm.ptr, i64, i64) -> ()
    %v28 = arith.constant 100 : i64
    llvm.call @keccak_absorb(%v4, %v6, %v28) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v29 = llvm.getelementptr %v6[100] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @keccak_absorb(%v4, %v29, %v28) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v30 = arith.constant 32 : i64
    llvm.call @keccak_squeeze(%v4, %v2, %v30) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v31 = llvm.mlir.addressof @sha3_256_1600 : !llvm.ptr
    %v32 = arith.constant 32 : i64
    %v33 = func.call @t_memeq(%v2, %v31, %v32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v34 = arith.constant 2 : i64
    %v35 = func.call @t_expect(%v27, %v33, %v34) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    return %v35 : i64
  }

  // Scalar SHAKE (init by rate) of in[0..len) into out[0..outlen).
  func.func private @x4_ref(%rate: i64, %out: !llvm.ptr, %outlen: i64, %in: !llvm.ptr, %len: i64) {
    %c1 = arith.constant 1 : i64
    %ds = arith.constant 31 : i64
    %st = llvm.alloca %c1 x !llvm.array<28 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @keccak_init(%st, %rate, %ds) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @keccak_absorb(%st, %in, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_squeeze(%st, %out, %outlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Runs the 4-way sponge over in + j * stride (len bytes each) for
  // nblocks blocks into out + j * 512, then checks lane j against
  // want(j) = ref + j * refstride (refstride 0: one shared reference)
  // over nblocks * rate bytes; failure code code0 + j.
  func.func private @x4_check(%acc: i64, %rate: i64, %in: !llvm.ptr, %stride: i64, %len: i64, %nblocks: i64, %out: !llvm.ptr, %ref: !llvm.ptr, %refstride: i64, %code0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c512 = arith.constant 512 : i64
    %ds = arith.constant 31 : i64
    %st = llvm.alloca %c1 x !llvm.array<100 x i64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %s1 = arith.muli %stride, %c1 : i64
    %i1 = llvm.getelementptr %in[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s2 = arith.addi %s1, %stride : i64
    %i2 = llvm.getelementptr %in[%s2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s3 = arith.addi %s2, %stride : i64
    %i3 = llvm.getelementptr %in[%s3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %o1 = llvm.getelementptr %out[512] : (!llvm.ptr) -> !llvm.ptr, i8
    %o2 = llvm.getelementptr %out[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    %o3 = llvm.getelementptr %out[1536] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @keccak_x4_absorb_once(%st, %in, %i1, %i2, %i3, %len, %rate, %ds) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @keccak_x4_squeezeblocks(%st, %out, %o1, %o2, %o3, %nblocks, %rate) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n = arith.muli %nblocks, %rate : i64
    %r = scf.for %j = %c0 to %c4 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %oo = arith.muli %j, %c512 : i64
      %oj = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ro = arith.muli %j, %refstride : i64
      %rj = llvm.getelementptr %ref[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eq = func.call @t_memeq(%oj, %rj, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %code = arith.addi %code0, %j : i64
      %a1 = func.call @t_expect(%a, %eq, %code) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  func.func @test_keccak_x4() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c34 = arith.constant 34 : i64
    %c66 = arith.constant 66 : i64
    %c136 = arith.constant 136 : i64
    %c168 = arith.constant 168 : i64
    %c200 = arith.constant 200 : i64
    %c264 = arith.constant 264 : i64
    %c512 = arith.constant 512 : i64
    %c2048 = arith.constant 2048 : i64
    %out = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %ref = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %in = llvm.call @alloc_zeroed(%c264) : (i64) -> !llvm.ptr
    // FIPS 202: SHAKE128(0xA3 x 200) in all four lanes (one full block
    // absorbed lane-wise, 32 bytes byte-wise), three blocks.
    %m = llvm.mlir.addressof @m1600 : !llvm.ptr
    %want = llvm.mlir.addressof @shake128_1600 : !llvm.ptr
    %ma = llvm.alloca %c1 x !llvm.array<800 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %o = arith.muli %j, %c200 : i64
      %d = llvm.getelementptr %ma[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%d, %m, %c200) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %a0 = func.call @x4_check(%c0, %c168, %ma, %c200, %c200, %c3, %out, %want, %c0, %c1) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Distinct inputs: byte i = 7 i + 1 (mod 256), lane j starting at j.
    scf.for %i = %c0 to %c264 step %c1 : i64 {
      %v0 = arith.muli %i, %c3 : i64
      %v1 = arith.addi %v0, %i : i64
      %v2 = arith.addi %v1, %v0 : i64
      %v = arith.addi %v2, %c1 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    // SHAKE256, 66-byte inputs (ML-DSA ExpandS / ExpandMask shape), 2 blocks.
    %n256 = arith.constant 272 : i64
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %ro = arith.muli %j, %c512 : i64
      %rj = llvm.getelementptr %ref[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ij0 = arith.muli %j, %c66 : i64
      %ij = llvm.getelementptr %in[%ij0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @x4_ref(%c136, %rj, %n256, %ij, %c66) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %a1 = func.call @x4_check(%a0, %c136, %in, %c66, %c66, %c2, %out, %ref, %c512, %c5) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // SHAKE128, 34-byte inputs (ML-KEM / ML-DSA matrix shape), 3 blocks.
    %n128 = arith.constant 504 : i64
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %ro = arith.muli %j, %c512 : i64
      %rj = llvm.getelementptr %ref[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ij0 = arith.muli %j, %c34 : i64
      %ij = llvm.getelementptr %in[%ij0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @x4_ref(%c168, %rj, %n128, %ij, %c34) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %a2 = func.call @x4_check(%a1, %c168, %in, %c34, %c34, %c3, %out, %ref, %c512, %c9) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%in) : (!llvm.ptr) -> ()
    return %a2 : i64
  }
}
