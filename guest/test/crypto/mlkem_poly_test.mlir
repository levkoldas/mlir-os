// mlkem_poly transform tests (q = 3329); expected values computed on the host.
// The polynomial layer keeps signed, lazily reduced coefficients, so every
// result is reduced to [0, q) (canon) before it is compared.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @mlkem_ntt(!llvm.ptr)
  llvm.func @mlkem_invntt(!llvm.ptr)
  llvm.func @mlkem_basemul_acc(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @mlkem_mulcache(!llvm.ptr, !llvm.ptr)
  llvm.mlir.global internal constant @pa("\05\00\2A\00\4F\00\74\00\99\00\BE\00\E3\00\08\01\2D\01\52\01\77\01\9C\01\C1\01\E6\01\0B\02\30\02\55\02\7A\02\9F\02\C4\02\E9\02\0E\03\33\03\58\03\7D\03\A2\03\C7\03\EC\03\11\04\36\04\5B\04\80\04\A5\04\CA\04\EF\04\14\05\39\05\5E\05\83\05\A8\05\CD\05\F2\05\17\06\3C\06\61\06\86\06\AB\06\D0\06\F5\06\1A\07\3F\07\64\07\89\07\AE\07\D3\07\F8\07\1D\08\42\08\67\08\8C\08\B1\08\D6\08\FB\08\20\09\45\09\6A\09\8F\09\B4\09\D9\09\FE\09\23\0A\48\0A\6D\0A\92\0A\B7\0A\DC\0A\01\0B\26\0B\4B\0B\70\0B\95\0B\BA\0B\DF\0B\04\0C\29\0C\4E\0C\73\0C\98\0C\BD\0C\E2\0C\06\00\2B\00\50\00\75\00\9A\00\BF\00\E4\00\09\01\2E\01\53\01\78\01\9D\01\C2\01\E7\01\0C\02\31\02\56\02\7B\02\A0\02\C5\02\EA\02\0F\03\34\03\59\03\7E\03\A3\03\C8\03\ED\03\12\04\37\04\5C\04\81\04\A6\04\CB\04\F0\04\15\05\3A\05\5F\05\84\05\A9\05\CE\05\F3\05\18\06\3D\06\62\06\87\06\AC\06\D1\06\F6\06\1B\07\40\07\65\07\8A\07\AF\07\D4\07\F9\07\1E\08\43\08\68\08\8D\08\B2\08\D7\08\FC\08\21\09\46\09\6B\09\90\09\B5\09\DA\09\FF\09\24\0A\49\0A\6E\0A\93\0A\B8\0A\DD\0A\02\0B\27\0B\4C\0B\71\0B\96\0B\BB\0B\E0\0B\05\0C\2A\0C\4F\0C\74\0C\99\0C\BE\0C\E3\0C\07\00\2C\00\51\00\76\00\9B\00\C0\00\E5\00\0A\01\2F\01\54\01\79\01\9E\01\C3\01\E8\01\0D\02\32\02\57\02\7C\02\A1\02\C6\02\EB\02\10\03\35\03\5A\03\7F\03\A4\03\C9\03\EE\03\13\04\38\04\5D\04\82\04\A7\04\CC\04\F1\04\16\05\3B\05\60\05\85\05\AA\05\CF\05\F4\05\19\06\3E\06\63\06\88\06\AD\06\D2\06\F7\06\1C\07\41\07\66\07\8B\07\B0\07\D5\07\FA\07\1F\08\44\08\69\08\8E\08\B3\08\D8\08\FD\08\22\09\47\09\6C\09\91\09\B6\09\DB\09\00\0A\25\0A\4A\0A\6F\0A\94\0A\B9\0A\DE\0A")
  llvm.mlir.global internal constant @pb("\07\00\12\00\33\00\6A\00\B7\00\1A\01\93\01\22\02\C7\02\82\03\53\04\3A\05\37\06\4A\07\73\08\B2\09\07\0B\72\0C\F2\00\89\02\36\04\F9\05\D2\07\C1\09\C6\0B\E0\00\11\03\58\05\B5\07\28\0A\B1\0C\4F\02\04\05\CF\07\B0\0A\A6\00\B3\03\D6\06\0F\0A\5D\00\C2\03\3D\07\CE\0A\74\01\31\05\04\09\ED\0C\EB\03\00\08\2B\0C\6B\03\C2\07\2F\0C\B1\03\4A\08\F9\0C\BD\04\98\09\88\01\8F\06\AC\0B\DE\03\27\09\85\01\FA\06\85\0C\25\05\DC\0A\A8\03\8B\09\83\02\92\08\B6\01\F1\07\41\01\A8\07\24\01\B7\07\5F\01\1E\08\F2\01\DD\08\DD\02\F4\09\20\04\63\0B\BB\05\29\00\AE\07\48\02\F9\09\BF\04\9C\0C\8E\07\96\02\B5\0A\E9\05\33\01\94\09\0A\05\96\00\39\09\F1\04\BF\00\A4\09\9E\05\AE\01\D5\0A\11\07\63\03\CC\0C\4A\09\DE\05\88\02\49\0C\1F\09\0B\06\0D\03\25\00\54\0A\98\07\F2\04\62\02\E9\0C\85\0A\37\08\FF\05\DD\03\D1\01\DC\0C\FC\0A\32\09\7E\07\E0\05\58\04\E6\02\8A\01\44\00\15\0C\FB\0A\F7\09\09\09\31\08\6F\07\C3\06\2D\06\AD\05\43\05\EF\04\B1\04\89\04\77\04\7B\04\95\04\C5\04\0B\05\67\05\D9\05\61\06\FF\06\B3\07\7D\08\5D\09\53\0A\5F\0B\81\0C\B8\00\06\02\6A\03\E4\04\74\06\1A\08\D6\09\A8\0B\8F\00\8D\02\A1\04\CB\06\0B\09\61\0B\CC\00\4E\03\E6\05\94\08\58\0B\31\01\21\04\27\07\43\0A\74\00\BC\03\1A\07\8E\0A\17\01\B7\04\6D\08\39\0C\1A\03\12\07\20\0B\43\02\7D\06\CD\0A\32\02\AE\06\40\0B\E7\02\A5\07\79\0C\62\04\62\09\77\01\A3\06\E5\0B\3C\04\AA\09\2D\02\C7\07\76\00\3C\06\18\0C\09\05\11\0B\2E\04\62\0A\AB\03\0B\0A\80\03\0C\0A\AD\03\65\0A\32\04\16\0B\0F\05\1F\0C\44\06\7F\00\D1\07\38\02\B6\09\49\04\F3\0B\B2\06\87\01\73\09\74\04\8C\0C\B9\07\FC\02\56\0B\C5\06\4A\02\E6\0A\97\06\5E\02\3C\0B")
  llvm.mlir.global internal constant @ntt_a_h("\53\E8\D5\F8\3A\9A\0D\1F\1B\AA\1B\1F\A0\B8\C0\F7\DD\F5\1C\D3\20\D1\AA\F4\A4\68\A0\3B\ED\51\DB\53")
  llvm.mlir.global internal constant @prod("\C9\07\0C\07\6F\0B\17\00\89\0A\A0\08\96\05\00\06\CE\07\4B\02\1F\00\4D\05\32\02\89\07\66\05\3B\0C\D3\0B\56\07\48\08\87\04\4E\05\32\00\26\0B\74\01\C7\05\21\00\E3\05\C7\0B\E3\0C\A9\0A\E7\0C\C5\07\C8\02\D1\0B\19\03\39\03\23\06\25\0C\E7\01\70\01\20\04\B3\09\40\0B\3A\08\70\06\0C\05\94\09\E8\05\46\0C\44\01\D8\03\50\05\57\0A\F2\03\84\03\CA\06\DC\04\2F\08\92\07\30\00\91\02\97\0B\7E\04\E1\03\B5\0C\48\01\49\0B\BD\0C\07\08\E6\05\74\08\26\0B\CC\02\94\04\05\05\03\0C\CB\00\FA\04\85\0C\BC\04\4E\08\42\04\FD\05\3E\07\20\08\19\02\FC\01\F6\00\91\0B\AF\00\93\06\D7\08\72\06\B7\04\54\02\53\04\19\09\66\08\56\00\62\02\5D\0C\74\08\32\01\7E\07\98\0B\1C\04\04\08\A2\00\A7\04\1D\0A\69\00\4F\04\EB\04\B6\04\85\0C\86\04\46\02\AC\07\F9\02\CC\02\1E\02\44\02\EF\0A\29\03\5C\0C\48\00\0E\00\28\0C\69\04\04\03\85\01\D5\0C\35\04\46\01\03\0A\C0\03\30\01\60\01\B9\09\FE\0B\4E\00\27\0C\5C\00\22\02\06\09\F0\05\26\0A\47\06\50\0B\97\09\CF\04\07\07\A8\06\77\00\96\04\80\02\0E\0A\72\0A\3B\06\54\06\02\00\E8\08\01\09\A6\08\8B\09\BF\06\AD\01\1C\02\2E\09\5F\04\89\01\E1\07\F6\0A\B3\04\60\02\A0\0A\6F\03\28\00\80\00\88\0A\AA\03\B0\0B\BB\07\4B\0A\39\05\BC\0A\64\0C\1D\02\31\04\43\0A\51\05\B7\06\2B\0C\BE\0C\DD\05\52\08\40\04\28\0A\E4\09\AB\06\10\0A\00\0A\C4\02\02\04\BA\09\47\09\61\0B\1A\05\E2\0B\81\07\1D\00\38\04\AD\01\B5\06\E2\00\25\0B\C6\05\6D\0B\1A\09\2B\0C\57\01\B4\02\B1\09\18\09\10\07\1B\03\17\03\3D\06\21\05\B4\0B\40\05\6E\0A\3F\06\12\04\A1\08\00\05\A1\0A\4F\0A\32\08\CD\01\00\08\04\0B\6E\01\31\02\99\03\4E\02\54\01\0B\0A\2C\05\CF\08\65\0A\BB\05\FB\09\A8\05\A3\07\27\0B")

  // f[i] = f[i] * m mod q in [0, q) for the 256 i16 coefficients at f.
  func.func private @canon(%f: !llvm.ptr, %m: i32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %q = arith.constant 3329 : i32
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %p = llvm.getelementptr %f[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = llvm.load %p : !llvm.ptr -> i16
      %x = arith.extsi %v : i16 to i32
      %xm = arith.muli %x, %m : i32
      %r = arith.remsi %xm, %q : i32
      %neg = arith.cmpi slt, %r, %z : i32
      %rq = arith.addi %r, %q : i32
      %c = arith.select %neg, %rq, %r : i32
      %t = arith.trunci %c : i32 to i16
      llvm.store %t, %p : i16, !llvm.ptr
    }
    return
  }

  // FIPS 203 Algorithms 9-11: NTT of a fixed polynomial (digest from the host reference),
  // NTT^-1(NTT(a) * NTT(b)) equals the schoolbook negacyclic product mod
  // X^256 + 1 (mlkem_basemul_acc's 2^-16 cancels mlkem_invntt's 2^16), and
  // NTT^-1(NTT(a)) = 2^16 a.
  func.func @test_mlkem_poly_ntt() -> i64 attributes {test.pure} {
    %v1 = arith.constant 0 : i64
    %v3 = arith.constant 512 : i64
    %v2 = llvm.call @alloc_zeroed(%v3) : (i64) -> !llvm.ptr
    %v5 = arith.constant 512 : i64
    %v4 = llvm.call @alloc_zeroed(%v5) : (i64) -> !llvm.ptr
    %v7 = arith.constant 512 : i64
    %v6 = llvm.call @alloc_zeroed(%v7) : (i64) -> !llvm.ptr
    %v8 = arith.constant 512 : i64
    %v9 = llvm.mlir.addressof @pa : !llvm.ptr
    "llvm.intr.memcpy"(%v2, %v9, %v8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v10 = llvm.mlir.addressof @pb : !llvm.ptr
    "llvm.intr.memcpy"(%v4, %v10, %v8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @mlkem_ntt(%v2) : (!llvm.ptr) -> ()
    %one = arith.constant 1 : i32
    %ntta = llvm.call @alloc_zeroed(%v8) : (i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%ntta, %v2, %v8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @canon(%ntta, %one) : (!llvm.ptr, i32) -> ()
    %v12 = arith.constant 32 : i64
    %v11 = llvm.call @alloc_zeroed(%v12) : (i64) -> !llvm.ptr
    algo.hash sha3_256 %v11, %ntta, %v8
    %v13 = llvm.mlir.addressof @ntt_a_h : !llvm.ptr
    %v14 = arith.constant 32 : i64
    %v15 = func.call @t_memeq(%v11, %v13, %v14) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v16 = arith.constant 1 : i64
    %v17 = func.call @t_expect(%v1, %v15, %v16) : (i64, i1, i64) -> i64
    llvm.call @mlkem_ntt(%v4) : (!llvm.ptr) -> ()
    %cn = arith.constant 256 : i64
    %bc = llvm.call @alloc_zeroed(%cn) : (i64) -> !llvm.ptr
    llvm.call @mlkem_mulcache(%bc, %v4) : (!llvm.ptr, !llvm.ptr) -> ()
    %k1 = arith.constant 1 : i64
    llvm.call @mlkem_basemul_acc(%v6, %v2, %v8, %v4, %bc, %k1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @mlkem_invntt(%v6) : (!llvm.ptr) -> ()
    func.call @canon(%v6, %one) : (!llvm.ptr, i32) -> ()
    %v18 = llvm.mlir.addressof @prod : !llvm.ptr
    %v19 = arith.constant 512 : i64
    %v20 = func.call @t_memeq(%v6, %v18, %v19) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v21 = arith.constant 2 : i64
    %v22 = func.call @t_expect(%v17, %v20, %v21) : (i64, i1, i64) -> i64
    llvm.call @mlkem_invntt(%v2) : (!llvm.ptr) -> ()
    func.call @canon(%v2, %one) : (!llvm.ptr, i32) -> ()
    // 2^16 a mod q: a scaled by 2^16 mod q = 2285.
    %v23 = llvm.mlir.addressof @pa : !llvm.ptr
    %v24 = arith.constant 512 : i64
    %ar = llvm.call @alloc_zeroed(%v24) : (i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%ar, %v23, %v24) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mont = arith.constant 2285 : i32
    func.call @canon(%ar, %mont) : (!llvm.ptr, i32) -> ()
    %v25 = func.call @t_memeq(%v2, %ar, %v24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v26 = arith.constant 3 : i64
    %v27 = func.call @t_expect(%v22, %v25, %v26) : (i64, i1, i64) -> i64
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    llvm.call @free(%v11) : (!llvm.ptr) -> ()
    llvm.call @free(%ntta) : (!llvm.ptr) -> ()
    llvm.call @free(%bc) : (!llvm.ptr) -> ()
    llvm.call @free(%ar) : (!llvm.ptr) -> ()
    return %v27 : i64
  }
}
