// media/asc: AudioSpecificConfig parsing of the short and explicit-rate
// forms, 960-sample frames and a core coder delay, and rejection of non-GA
// object types, channel configuration 0, a reserved frequency index and a
// cut buffer.  Returns 0 or the number of the first failed check.
module {
  llvm.func @asc_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64

  // AAC LC, 44.1 kHz (index 4), stereo.
  llvm.mlir.global internal constant @as_lc("\12\10") : !llvm.array<2 x i8>
  llvm.mlir.global internal constant @as_lc_want(dense<[2, 4, 44100, 2, 0]> : tensor<5xi64>) : !llvm.array<5 x i64>
  // AAC LC, index 15 with an explicit 48000, stereo.
  llvm.mlir.global internal constant @as_explicit("\17\80]\C0\10") : !llvm.array<5 x i8>
  llvm.mlir.global internal constant @as_explicit_want(dense<[2, 15, 48000, 2, 0]> : tensor<5xi64>) : !llvm.array<5 x i64>
  // AAC LC, 48 kHz, stereo, 960-sample frames.
  llvm.mlir.global internal constant @as_f960("\11\94") : !llvm.array<2 x i8>
  llvm.mlir.global internal constant @as_f960_want(dense<[2, 3, 48000, 2, 1]> : tensor<5xi64>) : !llvm.array<5 x i64>
  // AAC main with a core coder delay, 22.05 kHz, mono.
  llvm.mlir.global internal constant @as_core("\0B\8A&\90") : !llvm.array<4 x i8>
  llvm.mlir.global internal constant @as_core_want(dense<[1, 7, 22050, 1, 0]> : tensor<5xi64>) : !llvm.array<5 x i64>
  // Object type 5 (SBR) is not a GA type.
  llvm.mlir.global internal constant @as_sbr("*\10") : !llvm.array<2 x i8>
  // Channel configuration 0.
  llvm.mlir.global internal constant @as_noch("\12\00") : !llvm.array<2 x i8>
  // Reserved frequency index 13.
  llvm.mlir.global internal constant @as_fi13("\16\90") : !llvm.array<2 x i8>
  // The explicit rate cut short.
  llvm.mlir.global internal constant @as_cut("\17\80]") : !llvm.array<3 x i8>

  func.func @test_asc() -> i64 attributes {test.pure} {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c40 = arith.constant 40 : i64
    %cm1 = arith.constant -1 : i64
    %info = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %lc = llvm.mlir.addressof @as_lc : !llvm.ptr
    %lc_l = arith.constant 2 : i64
    %lc_r = llvm.call @asc_parse(%lc, %lc_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %lc_k = arith.constant 1 : i64
    %lc_a = func.call @t_expect_eq(%c0, %lc_r, %c5, %lc_k) : (i64, i64, i64, i64) -> i64
    %lc_w = llvm.mlir.addressof @as_lc_want : !llvm.ptr
    %lc_s = func.call @t_memeq(%info, %lc_w, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %lc_k1 = arith.constant 2 : i64
    %lc_b = func.call @t_expect(%lc_a, %lc_s, %lc_k1) : (i64, i1, i64) -> i64
    %explicit = llvm.mlir.addressof @as_explicit : !llvm.ptr
    %explicit_l = arith.constant 5 : i64
    %explicit_r = llvm.call @asc_parse(%explicit, %explicit_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %explicit_k = arith.constant 3 : i64
    %explicit_a = func.call @t_expect_eq(%lc_b, %explicit_r, %c5, %explicit_k) : (i64, i64, i64, i64) -> i64
    %explicit_w = llvm.mlir.addressof @as_explicit_want : !llvm.ptr
    %explicit_s = func.call @t_memeq(%info, %explicit_w, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %explicit_k1 = arith.constant 4 : i64
    %explicit_b = func.call @t_expect(%explicit_a, %explicit_s, %explicit_k1) : (i64, i1, i64) -> i64
    %f960 = llvm.mlir.addressof @as_f960 : !llvm.ptr
    %f960_l = arith.constant 2 : i64
    %f960_r = llvm.call @asc_parse(%f960, %f960_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f960_k = arith.constant 5 : i64
    %f960_a = func.call @t_expect_eq(%explicit_b, %f960_r, %c5, %f960_k) : (i64, i64, i64, i64) -> i64
    %f960_w = llvm.mlir.addressof @as_f960_want : !llvm.ptr
    %f960_s = func.call @t_memeq(%info, %f960_w, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %f960_k1 = arith.constant 6 : i64
    %f960_b = func.call @t_expect(%f960_a, %f960_s, %f960_k1) : (i64, i1, i64) -> i64
    %core = llvm.mlir.addressof @as_core : !llvm.ptr
    %core_l = arith.constant 4 : i64
    %core_r = llvm.call @asc_parse(%core, %core_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %core_k = arith.constant 7 : i64
    %core_a = func.call @t_expect_eq(%f960_b, %core_r, %c5, %core_k) : (i64, i64, i64, i64) -> i64
    %core_w = llvm.mlir.addressof @as_core_want : !llvm.ptr
    %core_s = func.call @t_memeq(%info, %core_w, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %core_k1 = arith.constant 8 : i64
    %core_b = func.call @t_expect(%core_a, %core_s, %core_k1) : (i64, i1, i64) -> i64
    %sbr = llvm.mlir.addressof @as_sbr : !llvm.ptr
    %sbr_l = arith.constant 2 : i64
    %sbr_r = llvm.call @asc_parse(%sbr, %sbr_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sbr_k = arith.constant 9 : i64
    %sbr_a = func.call @t_expect_eq(%core_b, %sbr_r, %cm1, %sbr_k) : (i64, i64, i64, i64) -> i64
    %noch = llvm.mlir.addressof @as_noch : !llvm.ptr
    %noch_l = arith.constant 2 : i64
    %noch_r = llvm.call @asc_parse(%noch, %noch_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %noch_k = arith.constant 10 : i64
    %noch_a = func.call @t_expect_eq(%sbr_a, %noch_r, %cm1, %noch_k) : (i64, i64, i64, i64) -> i64
    %fi13 = llvm.mlir.addressof @as_fi13 : !llvm.ptr
    %fi13_l = arith.constant 2 : i64
    %fi13_r = llvm.call @asc_parse(%fi13, %fi13_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %fi13_k = arith.constant 11 : i64
    %fi13_a = func.call @t_expect_eq(%noch_a, %fi13_r, %cm1, %fi13_k) : (i64, i64, i64, i64) -> i64
    %cut = llvm.mlir.addressof @as_cut : !llvm.ptr
    %cut_l = arith.constant 3 : i64
    %cut_r = llvm.call @asc_parse(%cut, %cut_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %cut_k = arith.constant 12 : i64
    %cut_a = func.call @t_expect_eq(%fi13_a, %cut_r, %cm1, %cut_k) : (i64, i64, i64, i64) -> i64
    return %cut_a : i64
  }
}
