// Tests for net/dns (RFC 1035 §4 encoding and parsing, RFC 6891 OPT in
// queries, RFC 7766 truncation, RFC 2308 negative answers, cache).  Messages were built on the host with Python's struct
// module; each test returns the 1-based index of its first failing check,
// 0 when all pass.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  func.func private @dns_build_query(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @dns_parse_response(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @dns_cache_put(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @dns_cache_get(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @dns_query(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @dns_resolve(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @dns_resolve_all(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.mlir.global internal constant @r_multi("\51\51\81\80\00\01\00\05\00\00\00\00\05\6D\75\6C\74\69\04\74\65\73\74\00\00\01\00\01\C0\0C\00\05\00\01\00\00\01\F4\00\0F\01\6D\07\65\78\61\6D\70\6C\65\03\6E\65\74\00\C0\28\00\01\00\01\00\00\01\90\00\04\0A\00\00\01\05\6F\74\68\65\72\04\74\65\73\74\00\00\01\00\01\00\00\00\0A\00\04\09\09\09\09\C0\28\00\01\00\01\00\00\00\5A\00\04\0A\00\00\02\C0\28\00\01\00\01\00\00\01\2C\00\04\0A\00\00\03") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_tc("\12\34\83\80\00\01\00\01\00\00\00\00\07\65\78\61\6D\70\6C\65\03\63\6F\6D\00\00\01\00\01\C0\0C\00\01\00\01\00\00\0E\10\00\04\5D\B8\D8\22") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_all("\61\6C\6C\2D\74\65\73\74\2E\65\78\61\6D\70\6C\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_half("\68\61\6C\66\2D\74\65\73\74\2E\65\78\61\6D\70\6C\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_example("\65\78\61\6D\70\6C\65\2E\63\6F\6D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_example_dot("\45\78\61\6D\70\6C\65\2E\43\4F\4D\2E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_emptylabel("\61\2E\2E\62") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_longlabel("\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\61\2E\63\6F\6D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_dot("\2E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @q_a("\12\34\01\00\00\01\00\00\00\00\00\01\07\65\78\61\6D\70\6C\65\03\63\6F\6D\00\00\01\00\01\00\00\29\04\D0\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @q_aaaa("\BE\EF\01\00\00\01\00\00\00\00\00\01\07\45\78\61\6D\70\6C\65\03\43\4F\4D\00\00\1C\00\01\00\00\29\04\D0\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_a("\12\34\81\80\00\01\00\01\00\00\00\00\07\65\78\61\6D\70\6C\65\03\63\6F\6D\00\00\01\00\01\C0\0C\00\01\00\01\00\00\0E\10\00\04\5D\B8\D8\22") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_cname("\42\42\81\80\00\01\00\03\00\00\00\00\03\77\77\77\07\45\78\61\6D\70\6C\65\03\63\6F\6D\00\00\01\00\01\03\57\57\57\07\45\58\41\4D\50\4C\45\03\43\4F\4D\00\00\05\00\01\00\00\01\2C\00\0F\01\61\07\65\78\61\6D\70\6C\65\03\6E\65\74\00\01\62\C0\3E\00\01\00\01\00\00\00\C8\00\04\05\06\07\08\C0\3C\00\05\00\01\00\00\00\78\00\04\01\62\C0\3E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_aaaa("\00\01\81\80\00\01\00\02\00\00\00\00\02\76\36\04\74\65\73\74\00\00\1C\00\01\C0\0C\00\01\00\01\00\00\00\0A\00\04\01\01\01\01\C0\0C\00\1C\00\01\00\03\00\00\00\10\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_nx("\77\77\81\83\00\01\00\00\00\01\00\00\02\6E\78\07\65\78\61\6D\70\6C\65\00\00\01\00\01\C0\0F\00\06\00\01\00\00\03\84\00\20\02\6E\73\C0\0F\04\68\6F\73\74\C0\0F\00\00\00\01\00\00\00\02\00\00\00\03\00\00\00\04\00\00\01\2C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_nodata("\01\02\81\80\00\01\00\01\00\00\00\00\05\6F\6E\6C\79\34\07\65\78\61\6D\70\6C\65\00\00\1C\00\01\C0\0C\00\01\00\01\00\00\00\32\00\04\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_servfail("\22\22\81\82\00\01\00\00\00\00\00\00\07\65\78\61\6D\70\6C\65\03\63\6F\6D\00\00\01\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_loop("\33\33\81\80\00\01\00\01\00\00\00\00\01\61\C0\0C\00\01\00\01\C0\0C\00\01\00\01\00\00\00\3C\00\04\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_fwd("\33\34\81\80\00\01\00\01\00\00\00\00\07\65\78\61\6D\70\6C\65\03\63\6F\6D\00\00\01\00\01\C0\21\00\01\00\01\00\00\00\3C\00\04\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_badlen("\12\34\81\80\00\01\00\01\00\00\00\00\07\65\78\61\6D\70\6C\65\03\63\6F\6D\00\00\01\00\01\C0\0C\00\01\00\01\00\00\00\3C\00\05\01\02\03\04\05") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ip_a("\00\00\00\00\00\00\00\00\00\00\FF\FF\5D\B8\D8\22") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ip_cname("\00\00\00\00\00\00\00\00\00\00\FF\FF\05\06\07\08") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ip_aaaa("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ip_cache("\00\00\00\00\00\00\00\00\00\00\FF\FF\0A\00\00\07") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ip_query("\00\00\00\00\00\00\00\00\00\00\FF\FF\C0\00\02\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_cache_put("\43\61\63\68\65\2D\54\65\73\74\2E\65\78\61\6D\70\6C\65\2E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_cache_get("\63\61\63\68\65\2D\74\65\73\74\2E\45\58\41\4D\50\4C\45") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_neg("\6E\65\67\2D\74\65\73\74\2E\65\78\61\6D\70\6C\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_cap("\63\61\70\2D\74\65\73\74\2E\65\78\61\6D\70\6C\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_zero("\7A\65\72\6F\2D\74\74\6C\2E\65\78\61\6D\70\6C\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_query("\71\75\65\72\79\2D\74\65\73\74\2E\65\78\61\6D\70\6C\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @n_nxq("\6E\78\71\2D\74\65\73\74\2E\65\78\61\6D\70\6C\65") {addr_space = 0 : i32}

  func.func private @memeq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i32
    %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %d, %c0 : i32
    return %e : i1
  }

  // Records a dns_query callback into ctx (@dns_test_cb).
  func.func private @rec_cb(%ctx: !llvm.ptr, %status: i64, %addr: !llvm.ptr, %na: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %n = layout.load %ctx, @dns_test_cb::@calls : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %ctx, @dns_test_cb::@calls : i64, !llvm.ptr
    layout.store %status, %ctx, @dns_test_cb::@status : i64, !llvm.ptr
    layout.store %na, %ctx, @dns_test_cb::@n : i64, !llvm.ptr
    %ai = llvm.ptrtoint %addr : !llvm.ptr to i64
    %isnull = arith.cmpi eq, %ai, %c0 : i64
    %flag = arith.extui %isnull : i1 to i64
    layout.store %flag, %ctx, @dns_test_cb::@null_addr : i64, !llvm.ptr
    %has = arith.cmpi ne, %ai, %c0 : i64
    scf.if %has {
      %dp = layout.addr %ctx, @dns_test_cb::@addr : !llvm.ptr
      %cp = llvm.call @memcpy(%dp, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // dns_build_query: exact wire bytes (RFC 1035 §4.1.1/§4.1.2), case kept, trailing dot, error cases.
  func.func @test_dns_query_encode() -> i64 {
    %f0 = arith.constant 0 : i64
    %kmax = arith.constant 1 : i64
    %k1 = arith.constant 512 : i64
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %a3 = llvm.mlir.addressof @n_example : !llvm.ptr
    %k4 = arith.constant 512 : i64
    %k5 = arith.constant 4660 : i64
    %k6 = arith.constant 11 : i64
    %k7 = arith.constant 1 : i64
    %r8 = func.call @dns_build_query(%r2, %k4, %k5, %a3, %k6, %k7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k9 = arith.constant 40 : i64
    %c10 = arith.cmpi eq, %r8, %k9 : i64
    %k11 = arith.constant 1 : i64
    %f12 = func.call @t_expect(%f0, %c10, %k11) : (i64, i1, i64) -> i64
    %a13 = llvm.mlir.addressof @q_a : !llvm.ptr
    %k14 = arith.constant 40 : i64
    %r15 = func.call @memeq(%r2, %a13, %k14) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k16 = arith.constant 2 : i64
    %f17 = func.call @t_expect(%f12, %r15, %k16) : (i64, i1, i64) -> i64
    %a18 = llvm.mlir.addressof @n_example_dot : !llvm.ptr
    %k19 = arith.constant 40 : i64
    %k20 = arith.constant 48879 : i64
    %k21 = arith.constant 12 : i64
    %k22 = arith.constant 28 : i64
    %r23 = func.call @dns_build_query(%r2, %k19, %k20, %a18, %k21, %k22) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k24 = arith.constant 40 : i64
    %c25 = arith.cmpi eq, %r23, %k24 : i64
    %k26 = arith.constant 3 : i64
    %f27 = func.call @t_expect(%f17, %c25, %k26) : (i64, i1, i64) -> i64
    %a28 = llvm.mlir.addressof @q_aaaa : !llvm.ptr
    %k29 = arith.constant 40 : i64
    %r30 = func.call @memeq(%r2, %a28, %k29) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k31 = arith.constant 4 : i64
    %f32 = func.call @t_expect(%f27, %r30, %k31) : (i64, i1, i64) -> i64
    %a33 = llvm.mlir.addressof @n_example : !llvm.ptr
    %k34 = arith.constant 39 : i64
    %k35 = arith.constant 1 : i64
    %k36 = arith.constant 11 : i64
    %k37 = arith.constant 1 : i64
    %r38 = func.call @dns_build_query(%r2, %k34, %k35, %a33, %k36, %k37) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k39 = arith.constant -90 : i64
    %c40 = arith.cmpi eq, %r38, %k39 : i64
    %k41 = arith.constant 5 : i64
    %f42 = func.call @t_expect(%f32, %c40, %k41) : (i64, i1, i64) -> i64
    %k43 = arith.constant 8 : i64
    %k44 = arith.constant 1 : i64
    %k45 = arith.constant 11 : i64
    %k46 = arith.constant 1 : i64
    %r47 = func.call @dns_build_query(%r2, %k43, %k44, %a33, %k45, %k46) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k48 = arith.constant -90 : i64
    %c49 = arith.cmpi eq, %r47, %k48 : i64
    %k50 = arith.constant 6 : i64
    %f51 = func.call @t_expect(%f42, %c49, %k50) : (i64, i1, i64) -> i64
    %a52 = llvm.mlir.addressof @n_emptylabel : !llvm.ptr
    %k53 = arith.constant 512 : i64
    %k54 = arith.constant 1 : i64
    %k55 = arith.constant 4 : i64
    %k56 = arith.constant 1 : i64
    %r57 = func.call @dns_build_query(%r2, %k53, %k54, %a52, %k55, %k56) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k58 = arith.constant -22 : i64
    %c59 = arith.cmpi eq, %r57, %k58 : i64
    %k60 = arith.constant 7 : i64
    %f61 = func.call @t_expect(%f51, %c59, %k60) : (i64, i1, i64) -> i64
    %a62 = llvm.mlir.addressof @n_longlabel : !llvm.ptr
    %k63 = arith.constant 512 : i64
    %k64 = arith.constant 1 : i64
    %k65 = arith.constant 68 : i64
    %k66 = arith.constant 1 : i64
    %r67 = func.call @dns_build_query(%r2, %k63, %k64, %a62, %k65, %k66) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k68 = arith.constant -22 : i64
    %c69 = arith.cmpi eq, %r67, %k68 : i64
    %k70 = arith.constant 8 : i64
    %f71 = func.call @t_expect(%f61, %c69, %k70) : (i64, i1, i64) -> i64
    %a72 = llvm.mlir.addressof @n_dot : !llvm.ptr
    %k73 = arith.constant 512 : i64
    %k74 = arith.constant 1 : i64
    %k75 = arith.constant 1 : i64
    %k76 = arith.constant 1 : i64
    %r77 = func.call @dns_build_query(%r2, %k73, %k74, %a72, %k75, %k76) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k78 = arith.constant -22 : i64
    %c79 = arith.cmpi eq, %r77, %k78 : i64
    %k80 = arith.constant 9 : i64
    %f81 = func.call @t_expect(%f71, %c79, %k80) : (i64, i1, i64) -> i64
    %a82 = llvm.mlir.addressof @n_example : !llvm.ptr
    %k83 = arith.constant 512 : i64
    %k84 = arith.constant 1 : i64
    %k85 = arith.constant 0 : i64
    %k86 = arith.constant 1 : i64
    %r87 = func.call @dns_build_query(%r2, %k83, %k84, %a82, %k85, %k86) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k88 = arith.constant -22 : i64
    %c89 = arith.cmpi eq, %r87, %k88 : i64
    %k90 = arith.constant 10 : i64
    %f91 = func.call @t_expect(%f81, %c89, %k90) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    return %f91 : i64
  }

  // dns_parse_response: A via a compression pointer (TTL 3600), wrong ID / truncation / question type mismatch / unsupported qtype.
  func.func @test_dns_parse_answer() -> i64 {
    %f0 = arith.constant 0 : i64
    %kmax = arith.constant 1 : i64
    %k1 = arith.constant 16 : i64
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 8 : i64
    %r4 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %a5 = llvm.mlir.addressof @r_a : !llvm.ptr
    %k6 = arith.constant 45 : i64
    %k7 = arith.constant 4660 : i64
    %k8 = arith.constant 1 : i64
    %r9 = func.call @dns_parse_response(%a5, %k6, %k7, %k8, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k10 = arith.constant 1 : i64
    %c11 = arith.cmpi eq, %r9, %k10 : i64
    %k12 = arith.constant 1 : i64
    %f13 = func.call @t_expect(%f0, %c11, %k12) : (i64, i1, i64) -> i64
    %a14 = llvm.mlir.addressof @ip_a : !llvm.ptr
    %k15 = arith.constant 16 : i64
    %r16 = func.call @memeq(%r2, %a14, %k15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k17 = arith.constant 2 : i64
    %f18 = func.call @t_expect(%f13, %r16, %k17) : (i64, i1, i64) -> i64
    %l19 = llvm.load %r4 : !llvm.ptr -> i64
    %k20 = arith.constant 3600 : i64
    %c21 = arith.cmpi eq, %l19, %k20 : i64
    %k22 = arith.constant 3 : i64
    %f23 = func.call @t_expect(%f18, %c21, %k22) : (i64, i1, i64) -> i64
    %a24 = llvm.mlir.addressof @r_a : !llvm.ptr
    %k25 = arith.constant 45 : i64
    %k26 = arith.constant 4661 : i64
    %k27 = arith.constant 1 : i64
    %r28 = func.call @dns_parse_response(%a24, %k25, %k26, %k27, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k29 = arith.constant -5 : i64
    %c30 = arith.cmpi eq, %r28, %k29 : i64
    %k31 = arith.constant 4 : i64
    %f32 = func.call @t_expect(%f23, %c30, %k31) : (i64, i1, i64) -> i64
    %a33 = llvm.mlir.addressof @r_a : !llvm.ptr
    %k34 = arith.constant 44 : i64
    %k35 = arith.constant 4660 : i64
    %k36 = arith.constant 1 : i64
    %r37 = func.call @dns_parse_response(%a33, %k34, %k35, %k36, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k38 = arith.constant -5 : i64
    %c39 = arith.cmpi eq, %r37, %k38 : i64
    %k40 = arith.constant 5 : i64
    %f41 = func.call @t_expect(%f32, %c39, %k40) : (i64, i1, i64) -> i64
    %a42 = llvm.mlir.addressof @r_a : !llvm.ptr
    %k43 = arith.constant 11 : i64
    %k44 = arith.constant 4660 : i64
    %k45 = arith.constant 1 : i64
    %r46 = func.call @dns_parse_response(%a42, %k43, %k44, %k45, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k47 = arith.constant -5 : i64
    %c48 = arith.cmpi eq, %r46, %k47 : i64
    %k49 = arith.constant 6 : i64
    %f50 = func.call @t_expect(%f41, %c48, %k49) : (i64, i1, i64) -> i64
    %a51 = llvm.mlir.addressof @r_a : !llvm.ptr
    %k52 = arith.constant 45 : i64
    %k53 = arith.constant 4660 : i64
    %k54 = arith.constant 28 : i64
    %r55 = func.call @dns_parse_response(%a51, %k52, %k53, %k54, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k56 = arith.constant -5 : i64
    %c57 = arith.cmpi eq, %r55, %k56 : i64
    %k58 = arith.constant 7 : i64
    %f59 = func.call @t_expect(%f50, %c57, %k58) : (i64, i1, i64) -> i64
    %a60 = llvm.mlir.addressof @r_a : !llvm.ptr
    %k61 = arith.constant 45 : i64
    %k62 = arith.constant 4660 : i64
    %k63 = arith.constant 15 : i64
    %r64 = func.call @dns_parse_response(%a60, %k61, %k62, %k63, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k65 = arith.constant -22 : i64
    %c66 = arith.cmpi eq, %r64, %k65 : i64
    %k67 = arith.constant 8 : i64
    %f68 = func.call @t_expect(%f59, %c66, %k67) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    llvm.call @free(%r4) : (!llvm.ptr) -> ()
    return %f68 : i64
  }

  // CNAME chain www.Example.com -> a.example.net -> b.example.net (records out of order, owner in upper case, pointers into RDATA): A 5.6.7.8, TTL min(300, 120, 200) = 120; AAAA after an A of the same owner, TTL 196608 capped at 86400.
  func.func @test_dns_parse_cname() -> i64 {
    %f0 = arith.constant 0 : i64
    %kmax = arith.constant 1 : i64
    %k1 = arith.constant 16 : i64
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 8 : i64
    %r4 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %a5 = llvm.mlir.addressof @r_cname : !llvm.ptr
    %k6 = arith.constant 109 : i64
    %k7 = arith.constant 16962 : i64
    %k8 = arith.constant 1 : i64
    %r9 = func.call @dns_parse_response(%a5, %k6, %k7, %k8, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k10 = arith.constant 1 : i64
    %c11 = arith.cmpi eq, %r9, %k10 : i64
    %k12 = arith.constant 1 : i64
    %f13 = func.call @t_expect(%f0, %c11, %k12) : (i64, i1, i64) -> i64
    %a14 = llvm.mlir.addressof @ip_cname : !llvm.ptr
    %k15 = arith.constant 16 : i64
    %r16 = func.call @memeq(%r2, %a14, %k15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k17 = arith.constant 2 : i64
    %f18 = func.call @t_expect(%f13, %r16, %k17) : (i64, i1, i64) -> i64
    %l19 = llvm.load %r4 : !llvm.ptr -> i64
    %k20 = arith.constant 120 : i64
    %c21 = arith.cmpi eq, %l19, %k20 : i64
    %k22 = arith.constant 3 : i64
    %f23 = func.call @t_expect(%f18, %c21, %k22) : (i64, i1, i64) -> i64
    %a24 = llvm.mlir.addressof @r_aaaa : !llvm.ptr
    %k25 = arith.constant 69 : i64
    %k26 = arith.constant 1 : i64
    %k27 = arith.constant 28 : i64
    %r28 = func.call @dns_parse_response(%a24, %k25, %k26, %k27, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k29 = arith.constant 1 : i64
    %c30 = arith.cmpi eq, %r28, %k29 : i64
    %k31 = arith.constant 4 : i64
    %f32 = func.call @t_expect(%f23, %c30, %k31) : (i64, i1, i64) -> i64
    %a33 = llvm.mlir.addressof @ip_aaaa : !llvm.ptr
    %k34 = arith.constant 16 : i64
    %r35 = func.call @memeq(%r2, %a33, %k34) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k36 = arith.constant 5 : i64
    %f37 = func.call @t_expect(%f32, %r35, %k36) : (i64, i1, i64) -> i64
    %l38 = llvm.load %r4 : !llvm.ptr -> i64
    %k39 = arith.constant 86400 : i64
    %c40 = arith.cmpi eq, %l38, %k39 : i64
    %k41 = arith.constant 6 : i64
    %f42 = func.call @t_expect(%f37, %c40, %k41) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    llvm.call @free(%r4) : (!llvm.ptr) -> ()
    return %f42 : i64
  }

  // RFC 2308: NXDOMAIN with SOA (TTL 900, MINIMUM 300) -> -ENOENT, 300 s; NODATA without SOA -> -ENOENT, 60 s; SERVFAIL -> -EIO.
  func.func @test_dns_parse_negative() -> i64 {
    %f0 = arith.constant 0 : i64
    %kmax = arith.constant 1 : i64
    %k1 = arith.constant 16 : i64
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 8 : i64
    %r4 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %a5 = llvm.mlir.addressof @r_nx : !llvm.ptr
    %k6 = arith.constant 72 : i64
    %k7 = arith.constant 30583 : i64
    %k8 = arith.constant 1 : i64
    %r9 = func.call @dns_parse_response(%a5, %k6, %k7, %k8, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k10 = arith.constant -2 : i64
    %c11 = arith.cmpi eq, %r9, %k10 : i64
    %k12 = arith.constant 1 : i64
    %f13 = func.call @t_expect(%f0, %c11, %k12) : (i64, i1, i64) -> i64
    %l14 = llvm.load %r4 : !llvm.ptr -> i64
    %k15 = arith.constant 300 : i64
    %c16 = arith.cmpi eq, %l14, %k15 : i64
    %k17 = arith.constant 2 : i64
    %f18 = func.call @t_expect(%f13, %c16, %k17) : (i64, i1, i64) -> i64
    %a19 = llvm.mlir.addressof @r_nodata : !llvm.ptr
    %k20 = arith.constant 47 : i64
    %k21 = arith.constant 258 : i64
    %k22 = arith.constant 28 : i64
    %r23 = func.call @dns_parse_response(%a19, %k20, %k21, %k22, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k24 = arith.constant -2 : i64
    %c25 = arith.cmpi eq, %r23, %k24 : i64
    %k26 = arith.constant 3 : i64
    %f27 = func.call @t_expect(%f18, %c25, %k26) : (i64, i1, i64) -> i64
    %l28 = llvm.load %r4 : !llvm.ptr -> i64
    %k29 = arith.constant 60 : i64
    %c30 = arith.cmpi eq, %l28, %k29 : i64
    %k31 = arith.constant 4 : i64
    %f32 = func.call @t_expect(%f27, %c30, %k31) : (i64, i1, i64) -> i64
    %a33 = llvm.mlir.addressof @r_servfail : !llvm.ptr
    %k34 = arith.constant 29 : i64
    %k35 = arith.constant 8738 : i64
    %k36 = arith.constant 1 : i64
    %r37 = func.call @dns_parse_response(%a33, %k34, %k35, %k36, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k38 = arith.constant -5 : i64
    %c39 = arith.cmpi eq, %r37, %k38 : i64
    %k40 = arith.constant 5 : i64
    %f41 = func.call @t_expect(%f32, %c39, %k40) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    llvm.call @free(%r4) : (!llvm.ptr) -> ()
    return %f41 : i64
  }

  // Compression loop (question name a + pointer to itself), forward pointer owner, A RDLENGTH 5: all -EIO.
  func.func @test_dns_parse_malformed() -> i64 {
    %f0 = arith.constant 0 : i64
    %kmax = arith.constant 1 : i64
    %k1 = arith.constant 16 : i64
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 8 : i64
    %r4 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %a5 = llvm.mlir.addressof @r_loop : !llvm.ptr
    %k6 = arith.constant 36 : i64
    %k7 = arith.constant 13107 : i64
    %k8 = arith.constant 1 : i64
    %r9 = func.call @dns_parse_response(%a5, %k6, %k7, %k8, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k10 = arith.constant -5 : i64
    %c11 = arith.cmpi eq, %r9, %k10 : i64
    %k12 = arith.constant 1 : i64
    %f13 = func.call @t_expect(%f0, %c11, %k12) : (i64, i1, i64) -> i64
    %a14 = llvm.mlir.addressof @r_fwd : !llvm.ptr
    %k15 = arith.constant 45 : i64
    %k16 = arith.constant 13108 : i64
    %k17 = arith.constant 1 : i64
    %r18 = func.call @dns_parse_response(%a14, %k15, %k16, %k17, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k19 = arith.constant -5 : i64
    %c20 = arith.cmpi eq, %r18, %k19 : i64
    %k21 = arith.constant 2 : i64
    %f22 = func.call @t_expect(%f13, %c20, %k21) : (i64, i1, i64) -> i64
    %a23 = llvm.mlir.addressof @r_badlen : !llvm.ptr
    %k24 = arith.constant 46 : i64
    %k25 = arith.constant 4660 : i64
    %k26 = arith.constant 1 : i64
    %r27 = func.call @dns_parse_response(%a23, %k24, %k25, %k26, %r2, %kmax, %r4) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k28 = arith.constant -5 : i64
    %c29 = arith.cmpi eq, %r27, %k28 : i64
    %k30 = arith.constant 3 : i64
    %f31 = func.call @t_expect(%f22, %c29, %k30) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    llvm.call @free(%r4) : (!llvm.ptr) -> ()
    return %f31 : i64
  }

  // Cache: case-insensitive hit with trailing dot, per-qtype keys, expiry after the TTL (entry removed), TTL caps (1 day positive, 3 h negative), TTL 0 not cached, invalid arguments.
  func.func @test_dns_cache() -> i64 {
    %f0 = arith.constant 0 : i64
    %kmax = arith.constant 1 : i64
    %k1 = arith.constant 16 : i64
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %z3 = llvm.mlir.zero : !llvm.ptr
    %a4 = llvm.mlir.addressof @ip_cache : !llvm.ptr
    %a5 = llvm.mlir.addressof @n_cache_put : !llvm.ptr
    %k6 = arith.constant 19 : i64
    %k7 = arith.constant 1 : i64
    %k8 = arith.constant 0 : i64
    %k9 = arith.constant 30 : i64
    %k10 = arith.constant 1000000000000 : i64
    %r11 = func.call @dns_cache_put(%a5, %k6, %k7, %k8, %a4, %kmax, %k9, %k10) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k12 = arith.constant 0 : i64
    %c13 = arith.cmpi eq, %r11, %k12 : i64
    %k14 = arith.constant 1 : i64
    %f15 = func.call @t_expect(%f0, %c13, %k14) : (i64, i1, i64) -> i64
    %a16 = llvm.mlir.addressof @n_cache_get : !llvm.ptr
    %k17 = arith.constant 18 : i64
    %k18 = arith.constant 1 : i64
    %k19 = arith.constant 1029000000000 : i64
    %r20 = func.call @dns_cache_get(%a16, %k17, %k18, %r2, %kmax, %k19) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k21 = arith.constant 1 : i64
    %c22 = arith.cmpi eq, %r20, %k21 : i64
    %k23 = arith.constant 2 : i64
    %f24 = func.call @t_expect(%f15, %c22, %k23) : (i64, i1, i64) -> i64
    %a25 = llvm.mlir.addressof @ip_cache : !llvm.ptr
    %k26 = arith.constant 16 : i64
    %r27 = func.call @memeq(%r2, %a25, %k26) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k28 = arith.constant 3 : i64
    %f29 = func.call @t_expect(%f24, %r27, %k28) : (i64, i1, i64) -> i64
    %a30 = llvm.mlir.addressof @n_cache_get : !llvm.ptr
    %k31 = arith.constant 18 : i64
    %k32 = arith.constant 28 : i64
    %k33 = arith.constant 1029000000000 : i64
    %r34 = func.call @dns_cache_get(%a30, %k31, %k32, %r2, %kmax, %k33) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k35 = arith.constant -61 : i64
    %c36 = arith.cmpi eq, %r34, %k35 : i64
    %k37 = arith.constant 4 : i64
    %f38 = func.call @t_expect(%f29, %c36, %k37) : (i64, i1, i64) -> i64
    %a39 = llvm.mlir.addressof @n_cache_get : !llvm.ptr
    %k40 = arith.constant 18 : i64
    %k41 = arith.constant 1 : i64
    %k42 = arith.constant 1031000000000 : i64
    %r43 = func.call @dns_cache_get(%a39, %k40, %k41, %r2, %kmax, %k42) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k44 = arith.constant -61 : i64
    %c45 = arith.cmpi eq, %r43, %k44 : i64
    %k46 = arith.constant 5 : i64
    %f47 = func.call @t_expect(%f38, %c45, %k46) : (i64, i1, i64) -> i64
    %a48 = llvm.mlir.addressof @n_cache_get : !llvm.ptr
    %k49 = arith.constant 18 : i64
    %k50 = arith.constant 1 : i64
    %k51 = arith.constant 1001000000000 : i64
    %r52 = func.call @dns_cache_get(%a48, %k49, %k50, %r2, %kmax, %k51) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k53 = arith.constant -61 : i64
    %c54 = arith.cmpi eq, %r52, %k53 : i64
    %k55 = arith.constant 6 : i64
    %f56 = func.call @t_expect(%f47, %c54, %k55) : (i64, i1, i64) -> i64
    %a57 = llvm.mlir.addressof @n_neg : !llvm.ptr
    %k58 = arith.constant 16 : i64
    %k59 = arith.constant 28 : i64
    %k60 = arith.constant -2 : i64
    %k61 = arith.constant 100000 : i64
    %k62 = arith.constant 1000000000000 : i64
    %r63 = func.call @dns_cache_put(%a57, %k58, %k59, %k60, %z3, %kmax, %k61, %k62) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k64 = arith.constant 0 : i64
    %c65 = arith.cmpi eq, %r63, %k64 : i64
    %k66 = arith.constant 7 : i64
    %f67 = func.call @t_expect(%f56, %c65, %k66) : (i64, i1, i64) -> i64
    %a68 = llvm.mlir.addressof @n_neg : !llvm.ptr
    %k69 = arith.constant 16 : i64
    %k70 = arith.constant 28 : i64
    %k71 = arith.constant 11799000000000 : i64
    %r72 = func.call @dns_cache_get(%a68, %k69, %k70, %r2, %kmax, %k71) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k73 = arith.constant -2 : i64
    %c74 = arith.cmpi eq, %r72, %k73 : i64
    %k75 = arith.constant 8 : i64
    %f76 = func.call @t_expect(%f67, %c74, %k75) : (i64, i1, i64) -> i64
    %a77 = llvm.mlir.addressof @n_neg : !llvm.ptr
    %k78 = arith.constant 16 : i64
    %k79 = arith.constant 28 : i64
    %k80 = arith.constant 11801000000000 : i64
    %r81 = func.call @dns_cache_get(%a77, %k78, %k79, %r2, %kmax, %k80) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k82 = arith.constant -61 : i64
    %c83 = arith.cmpi eq, %r81, %k82 : i64
    %k84 = arith.constant 9 : i64
    %f85 = func.call @t_expect(%f76, %c83, %k84) : (i64, i1, i64) -> i64
    %a86 = llvm.mlir.addressof @n_cap : !llvm.ptr
    %k87 = arith.constant 16 : i64
    %k88 = arith.constant 1 : i64
    %k89 = arith.constant 0 : i64
    %k90 = arith.constant 200000 : i64
    %k91 = arith.constant 1000000000000 : i64
    %r92 = func.call @dns_cache_put(%a86, %k87, %k88, %k89, %a4, %kmax, %k90, %k91) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k93 = arith.constant 0 : i64
    %c94 = arith.cmpi eq, %r92, %k93 : i64
    %k95 = arith.constant 10 : i64
    %f96 = func.call @t_expect(%f85, %c94, %k95) : (i64, i1, i64) -> i64
    %a97 = llvm.mlir.addressof @n_cap : !llvm.ptr
    %k98 = arith.constant 16 : i64
    %k99 = arith.constant 1 : i64
    %k100 = arith.constant 87399000000000 : i64
    %r101 = func.call @dns_cache_get(%a97, %k98, %k99, %z3, %kmax, %k100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k102 = arith.constant 1 : i64
    %c103 = arith.cmpi eq, %r101, %k102 : i64
    %k104 = arith.constant 11 : i64
    %f105 = func.call @t_expect(%f96, %c103, %k104) : (i64, i1, i64) -> i64
    %a106 = llvm.mlir.addressof @n_cap : !llvm.ptr
    %k107 = arith.constant 16 : i64
    %k108 = arith.constant 1 : i64
    %k109 = arith.constant 87401000000000 : i64
    %r110 = func.call @dns_cache_get(%a106, %k107, %k108, %z3, %kmax, %k109) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k111 = arith.constant -61 : i64
    %c112 = arith.cmpi eq, %r110, %k111 : i64
    %k113 = arith.constant 12 : i64
    %f114 = func.call @t_expect(%f105, %c112, %k113) : (i64, i1, i64) -> i64
    %a115 = llvm.mlir.addressof @n_zero : !llvm.ptr
    %k116 = arith.constant 16 : i64
    %k117 = arith.constant 1 : i64
    %k118 = arith.constant 0 : i64
    %k119 = arith.constant 0 : i64
    %k120 = arith.constant 1000000000000 : i64
    %r121 = func.call @dns_cache_put(%a115, %k116, %k117, %k118, %a4, %kmax, %k119, %k120) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k122 = arith.constant 0 : i64
    %c123 = arith.cmpi eq, %r121, %k122 : i64
    %k124 = arith.constant 13 : i64
    %f125 = func.call @t_expect(%f114, %c123, %k124) : (i64, i1, i64) -> i64
    %a126 = llvm.mlir.addressof @n_zero : !llvm.ptr
    %k127 = arith.constant 16 : i64
    %k128 = arith.constant 1 : i64
    %k129 = arith.constant 1000000000000 : i64
    %r130 = func.call @dns_cache_get(%a126, %k127, %k128, %r2, %kmax, %k129) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k131 = arith.constant -61 : i64
    %c132 = arith.cmpi eq, %r130, %k131 : i64
    %k133 = arith.constant 14 : i64
    %f134 = func.call @t_expect(%f125, %c132, %k133) : (i64, i1, i64) -> i64
    %a135 = llvm.mlir.addressof @n_zero : !llvm.ptr
    %k136 = arith.constant 16 : i64
    %k137 = arith.constant 1 : i64
    %k138 = arith.constant -5 : i64
    %k139 = arith.constant 60 : i64
    %k140 = arith.constant 1000000000000 : i64
    %r141 = func.call @dns_cache_put(%a135, %k136, %k137, %k138, %a4, %kmax, %k139, %k140) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k142 = arith.constant -22 : i64
    %c143 = arith.cmpi eq, %r141, %k142 : i64
    %k144 = arith.constant 15 : i64
    %f145 = func.call @t_expect(%f134, %c143, %k144) : (i64, i1, i64) -> i64
    %a146 = llvm.mlir.addressof @n_zero : !llvm.ptr
    %k147 = arith.constant 16 : i64
    %k148 = arith.constant 1 : i64
    %k149 = arith.constant 0 : i64
    %k150 = arith.constant 60 : i64
    %k151 = arith.constant 1000000000000 : i64
    %r152 = func.call @dns_cache_put(%a146, %k147, %k148, %k149, %z3, %kmax, %k150, %k151) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k153 = arith.constant -22 : i64
    %c154 = arith.cmpi eq, %r152, %k153 : i64
    %k155 = arith.constant 16 : i64
    %f156 = func.call @t_expect(%f145, %c154, %k155) : (i64, i1, i64) -> i64
    %a157 = llvm.mlir.addressof @n_zero : !llvm.ptr
    %k158 = arith.constant 0 : i64
    %k159 = arith.constant 1 : i64
    %k160 = arith.constant 0 : i64
    %k161 = arith.constant 60 : i64
    %k162 = arith.constant 1000000000000 : i64
    %r163 = func.call @dns_cache_put(%a157, %k158, %k159, %k160, %a4, %kmax, %k161, %k162) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k164 = arith.constant -22 : i64
    %c165 = arith.cmpi eq, %r163, %k164 : i64
    %k166 = arith.constant 17 : i64
    %f167 = func.call @t_expect(%f156, %c165, %k166) : (i64, i1, i64) -> i64
    %a168 = llvm.mlir.addressof @n_zero : !llvm.ptr
    %k169 = arith.constant 16 : i64
    %k170 = arith.constant 15 : i64
    %k171 = arith.constant 1000000000000 : i64
    %r172 = func.call @dns_cache_get(%a168, %k169, %k170, %r2, %kmax, %k171) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k173 = arith.constant -22 : i64
    %c174 = arith.cmpi eq, %r172, %k173 : i64
    %k175 = arith.constant 18 : i64
    %f176 = func.call @t_expect(%f167, %c174, %k175) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    return %f176 : i64
  }

  // dns_query answers from the cache synchronously (callback before return, -ENOENT with a null address for a negative entry); dns_resolve returns cached answers; bad qtype -> -EINVAL without a callback.
  func.func @test_dns_query_cached() -> i64 {
    %f0 = arith.constant 0 : i64
    %kmax = arith.constant 1 : i64
    %k1 = layout.size @dns_test_cb
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 16 : i64
    %r4 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %z5 = llvm.mlir.zero : !llvm.ptr
    %a6 = llvm.mlir.addressof @ip_query : !llvm.ptr
    %r7 = llvm.call @monotonic_ns() : () -> i64
    %a8 = llvm.mlir.addressof @n_query : !llvm.ptr
    %k9 = arith.constant 18 : i64
    %k10 = arith.constant 1 : i64
    %k11 = arith.constant 0 : i64
    %k12 = arith.constant 300 : i64
    %r13 = func.call @dns_cache_put(%a8, %k9, %k10, %k11, %a6, %kmax, %k12, %r7) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k14 = arith.constant 0 : i64
    %c15 = arith.cmpi eq, %r13, %k14 : i64
    %k16 = arith.constant 1 : i64
    %f17 = func.call @t_expect(%f0, %c15, %k16) : (i64, i1, i64) -> i64
    %a18 = llvm.mlir.addressof @n_nxq : !llvm.ptr
    %k19 = arith.constant 16 : i64
    %k20 = arith.constant 1 : i64
    %k21 = arith.constant -2 : i64
    %k22 = arith.constant 300 : i64
    %r23 = func.call @dns_cache_put(%a18, %k19, %k20, %k21, %z5, %kmax, %k22, %r7) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %k24 = arith.constant 0 : i64
    %c25 = arith.cmpi eq, %r23, %k24 : i64
    %k26 = arith.constant 2 : i64
    %f27 = func.call @t_expect(%f17, %c25, %k26) : (i64, i1, i64) -> i64
    %fp29 = work.fn_addr @rec_cb
    %k30 = arith.constant 18 : i64
    %k31 = arith.constant 1 : i64
    %r32 = func.call @dns_query(%a8, %k30, %k31, %fp29, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %k33 = arith.constant 0 : i64
    %c34 = arith.cmpi eq, %r32, %k33 : i64
    %k35 = arith.constant 3 : i64
    %f36 = func.call @t_expect(%f27, %c34, %k35) : (i64, i1, i64) -> i64
    %l37 = layout.load %r2, @dns_test_cb::@calls : !llvm.ptr -> i64
    %k38 = arith.constant 1 : i64
    %c39 = arith.cmpi eq, %l37, %k38 : i64
    %k40 = arith.constant 4 : i64
    %f41 = func.call @t_expect(%f36, %c39, %k40) : (i64, i1, i64) -> i64
    %l44 = layout.load %r2, @dns_test_cb::@status : !llvm.ptr -> i64
    %k45 = arith.constant 1 : i64
    %c46 = arith.cmpi eq, %l44, %k45 : i64
    %k47 = arith.constant 5 : i64
    %f48 = func.call @t_expect(%f41, %c46, %k47) : (i64, i1, i64) -> i64
    %l51 = layout.load %r2, @dns_test_cb::@null_addr : !llvm.ptr -> i64
    %k52 = arith.constant 0 : i64
    %c53 = arith.cmpi eq, %l51, %k52 : i64
    %k54 = arith.constant 6 : i64
    %f55 = func.call @t_expect(%f48, %c53, %k54) : (i64, i1, i64) -> i64
    %p57 = layout.addr %r2, @dns_test_cb::@addr : !llvm.ptr
    %a58 = llvm.mlir.addressof @ip_query : !llvm.ptr
    %k59 = arith.constant 16 : i64
    %r60 = func.call @memeq(%p57, %a58, %k59) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k61 = arith.constant 7 : i64
    %f62 = func.call @t_expect(%f55, %r60, %k61) : (i64, i1, i64) -> i64
    %k63 = arith.constant 16 : i64
    %k64 = arith.constant 1 : i64
    %r65 = func.call @dns_query(%a18, %k63, %k64, %fp29, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %k66 = arith.constant 0 : i64
    %c67 = arith.cmpi eq, %r65, %k66 : i64
    %k68 = arith.constant 8 : i64
    %f69 = func.call @t_expect(%f62, %c67, %k68) : (i64, i1, i64) -> i64
    %l70 = layout.load %r2, @dns_test_cb::@calls : !llvm.ptr -> i64
    %k71 = arith.constant 2 : i64
    %c72 = arith.cmpi eq, %l70, %k71 : i64
    %k73 = arith.constant 9 : i64
    %f74 = func.call @t_expect(%f69, %c72, %k73) : (i64, i1, i64) -> i64
    %l77 = layout.load %r2, @dns_test_cb::@status : !llvm.ptr -> i64
    %k78 = arith.constant -2 : i64
    %c79 = arith.cmpi eq, %l77, %k78 : i64
    %k80 = arith.constant 10 : i64
    %f81 = func.call @t_expect(%f74, %c79, %k80) : (i64, i1, i64) -> i64
    %l84 = layout.load %r2, @dns_test_cb::@null_addr : !llvm.ptr -> i64
    %k85 = arith.constant 1 : i64
    %c86 = arith.cmpi eq, %l84, %k85 : i64
    %k87 = arith.constant 11 : i64
    %f88 = func.call @t_expect(%f81, %c86, %k87) : (i64, i1, i64) -> i64
    %k89 = arith.constant 18 : i64
    %k90 = arith.constant 15 : i64
    %r91 = func.call @dns_query(%a8, %k89, %k90, %fp29, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %k92 = arith.constant -22 : i64
    %c93 = arith.cmpi eq, %r91, %k92 : i64
    %k94 = arith.constant 12 : i64
    %f95 = func.call @t_expect(%f88, %c93, %k94) : (i64, i1, i64) -> i64
    %l96 = layout.load %r2, @dns_test_cb::@calls : !llvm.ptr -> i64
    %k97 = arith.constant 2 : i64
    %c98 = arith.cmpi eq, %l96, %k97 : i64
    %k99 = arith.constant 13 : i64
    %f100 = func.call @t_expect(%f95, %c98, %k99) : (i64, i1, i64) -> i64
    %k101 = arith.constant 18 : i64
    %k102 = arith.constant 1 : i64
    %k103 = arith.constant -1 : i64
    %r104 = func.call @dns_resolve(%a8, %k101, %k102, %r4, %k103) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %k105 = arith.constant 0 : i64
    %c106 = arith.cmpi eq, %r104, %k105 : i64
    %k107 = arith.constant 14 : i64
    %f108 = func.call @t_expect(%f100, %c106, %k107) : (i64, i1, i64) -> i64
    %a109 = llvm.mlir.addressof @ip_query : !llvm.ptr
    %k110 = arith.constant 16 : i64
    %r111 = func.call @memeq(%r4, %a109, %k110) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k112 = arith.constant 15 : i64
    %f113 = func.call @t_expect(%f108, %r111, %k112) : (i64, i1, i64) -> i64
    %k114 = arith.constant 16 : i64
    %k115 = arith.constant 1 : i64
    %k116 = arith.constant 1000000000 : i64
    %r117 = func.call @dns_resolve(%a18, %k114, %k115, %r4, %k116) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %k118 = arith.constant -2 : i64
    %c119 = arith.cmpi eq, %r117, %k118 : i64
    %k120 = arith.constant 16 : i64
    %f121 = func.call @t_expect(%f113, %c119, %k120) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    llvm.call @free(%r4) : (!llvm.ptr) -> ()
    return %f121 : i64
  }
  // CNAME followed by three A records of its target (another owner's A in
  // between): all three counted, the first two of them returned in answer
  // order with max 2, TTL min(500, 400, 90, 300) = 90; TC set -> -EMSGSIZE.
  func.func @test_dns_parse_multi() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c45 = arith.constant 45 : i64
    %c64 = arith.constant 64 : i64
    %c129 = arith.constant 129 : i64
    %out = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %ttl = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %m = llvm.mlir.addressof @r_multi : !llvm.ptr
    %id = arith.constant 20817 : i64
    %n = func.call @dns_parse_response(%m, %c129, %id, %c1, %out, %c2, %ttl) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e1 = arith.cmpi eq, %n, %c3 : i64
    %f1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %ip1 = arith.constant 167772161 : i64
    %ip2 = arith.constant 167772162 : i64
    llvm.call @ipa_set4(%want, %ip1) : (!llvm.ptr, i64) -> ()
    %w2 = llvm.getelementptr %want[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @ipa_set4(%w2, %ip2) : (!llvm.ptr, i64) -> ()
    %c32 = arith.constant 32 : i64
    %e2 = func.call @memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %f2 = func.call @t_expect(%f1, %e2, %c2) : (i64, i1, i64) -> i64
    // Nothing written past max.
    %o3 = llvm.getelementptr %out[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w3 = llvm.getelementptr %want[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %e3 = func.call @memeq(%o3, %w3, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %f3 = func.call @t_expect(%f2, %e3, %c3) : (i64, i1, i64) -> i64
    %t = llvm.load %ttl : !llvm.ptr -> i64
    %c90 = arith.constant 90 : i64
    %e4 = arith.cmpi eq, %t, %c90 : i64
    %f4 = func.call @t_expect(%f3, %e4, %c4) : (i64, i1, i64) -> i64
    %tc = llvm.mlir.addressof @r_tc : !llvm.ptr
    %idtc = arith.constant 4660 : i64
    %r5 = func.call @dns_parse_response(%tc, %c45, %idtc, %c1, %out, %c2, %ttl) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %emsg = arith.constant -90 : i64
    %e5 = arith.cmpi eq, %r5, %emsg : i64
    %f5 = func.call @t_expect(%f4, %e5, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%ttl) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    return %f5 : i64
  }

  // dns_resolve_all from cached answers: AAAA (2 addresses) before A (1),
  // max truncates, one family negative still returns the other, both
  // negative -> -ENOENT, empty mask -> -EINVAL.
  func.func @test_dns_resolve_all_cached() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c300 = arith.constant 300 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %t = arith.constant 1000000000 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %v6 = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %one = arith.constant 1 : i8
    %two = arith.constant 2 : i8
    llvm.store %one, %v6 : i8, !llvm.ptr
    %v6b = llvm.getelementptr %v6[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %two, %v6b : i8, !llvm.ptr
    %v4 = llvm.mlir.addressof @ip_cache : !llvm.ptr
    %na = llvm.mlir.addressof @n_all : !llvm.ptr
    %p1 = func.call @dns_cache_put(%na, %c16, %c28, %c0, %v6, %c2, %c300, %now) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %p2 = func.call @dns_cache_put(%na, %c16, %c1, %c0, %v4, %c1, %c300, %now) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %pp = arith.ori %p1, %p2 : i64
    %e1 = arith.cmpi eq, %pp, %c0 : i64
    %f1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %out = llvm.call @alloc_zeroed(%c48) : (i64) -> !llvm.ptr
    %n = func.call @dns_resolve_all(%na, %c16, %c3, %out, %c4, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e2 = arith.cmpi eq, %n, %c3 : i64
    %f2 = func.call @t_expect(%f1, %e2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @memeq(%out, %v6, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %f3 = func.call @t_expect(%f2, %e3, %c3) : (i64, i1, i64) -> i64
    %o3 = llvm.getelementptr %out[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %e4 = func.call @memeq(%o3, %v4, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %f4 = func.call @t_expect(%f3, %e4, %c4) : (i64, i1, i64) -> i64
    %n2 = func.call @dns_resolve_all(%na, %c16, %c3, %out, %c1, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e5 = arith.cmpi eq, %n2, %c1 : i64
    %f5 = func.call @t_expect(%f4, %e5, %c5) : (i64, i1, i64) -> i64
    %nh = llvm.mlir.addressof @n_half : !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %p3 = func.call @dns_cache_put(%nh, %c17, %c28, %enoent, %z, %c0, %c300, %now) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %p4 = func.call @dns_cache_put(%nh, %c17, %c1, %c0, %v4, %c1, %c300, %now) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %n3 = func.call @dns_resolve_all(%nh, %c17, %c3, %out, %c4, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e6a = arith.cmpi eq, %n3, %c1 : i64
    %e6b = func.call @memeq(%out, %v4, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e6 = arith.andi %e6a, %e6b : i1
    %f6 = func.call @t_expect(%f5, %e6, %c6) : (i64, i1, i64) -> i64
    %n4 = func.call @dns_resolve_all(%nh, %c17, %c2, %out, %c4, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n5 = func.call @dns_resolve_all(%nh, %c17, %c0, %out, %c4, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e7a = arith.cmpi eq, %n4, %enoent : i64
    %e7b = arith.cmpi eq, %n5, %einval : i64
    %e7 = arith.andi %e7a, %e7b : i1
    %f7 = func.call @t_expect(%f6, %e7, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    return %f7 : i64
  }
}
