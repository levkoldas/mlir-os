// LEB128 varint tests: 300 encodes to 2 bytes and decodes back (2 bytes
// consumed); 0 encodes to 1 byte; 2^64 - 1 to 10 bytes and back; zigzag
// signed round trips of -1, 1000, -1000 and INT64_MIN (10 bytes); a
// truncated varint, a 10-byte continuation run, a 10th byte with bits
// above 2^64 and a truncated signed value are rejected (0 bytes used,
// value 0).
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @vi_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @vi_encode(i64, !llvm.ptr) -> i64
  llvm.func @vi_sdec(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @vi_senc(i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @vi_ok("varint: ok\0A\00")
  llvm.mlir.global internal constant @vi_bad("varint: BAD\0A\00")
  llvm.mlir.global internal @vi_buf(dense<0> : tensor<16xi8>) {alignment = 16 : i64} : !llvm.array<16 x i8>
  llvm.mlir.global internal constant @vi_overflow("\80\80\80\80\80\80\80\80\80\80") {alignment = 16 : i64}
  llvm.mlir.global internal constant @vi_overbit("\80\80\80\80\80\80\80\80\80\02") {alignment = 16 : i64}
  llvm.mlir.global internal constant @vi_trunc("\80") {alignment = 16 : i64}

  func.func @test_varint_vi() -> i64 {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %okm = llvm.mlir.addressof @vi_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @vi_bad : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c300 = arith.constant 300 : i64
    %c1000 = arith.constant 1000 : i64
    %cm1000 = arith.constant -1000 : i64
    %min = arith.constant -9223372036854775808 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.mlir.addressof @vi_buf : !llvm.ptr
    %overflow = llvm.mlir.addressof @vi_overflow : !llvm.ptr
    %overbit = llvm.mlir.addressof @vi_overbit : !llvm.ptr
    %trunc = llvm.mlir.addressof @vi_trunc : !llvm.ptr
    %n300 = llvm.call @vi_encode(%c300, %buf) : (i64, !llvm.ptr) -> i64
    %used = llvm.alloca %one x i64 {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %v300 = llvm.call @vi_decode(%buf, %n300, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %u300 = llvm.load %used : !llvm.ptr -> i64
    %short = llvm.call @vi_decode(%buf, %c1, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %u_short = llvm.load %used : !llvm.ptr -> i64
    %n0 = llvm.call @vi_encode(%c0, %buf) : (i64, !llvm.ptr) -> i64
    %v0 = llvm.call @vi_decode(%buf, %n0, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %nm1 = llvm.call @vi_senc(%fail, %buf) : (i64, !llvm.ptr) -> i64
    %sm1 = llvm.call @vi_sdec(%buf, %nm1, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %n1000 = llvm.call @vi_senc(%c1000, %buf) : (i64, !llvm.ptr) -> i64
    %s1000 = llvm.call @vi_sdec(%buf, %n1000, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %nm1000 = llvm.call @vi_senc(%cm1000, %buf) : (i64, !llvm.ptr) -> i64
    %sm1000 = llvm.call @vi_sdec(%buf, %nm1000, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %nmin = llvm.call @vi_senc(%min, %buf) : (i64, !llvm.ptr) -> i64
    %smin = llvm.call @vi_sdec(%buf, %nmin, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r_over = llvm.call @vi_decode(%overflow, %c10, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %u_over = llvm.load %used : !llvm.ptr -> i64
    %r_bit = llvm.call @vi_decode(%overbit, %c10, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %u_bit = llvm.load %used : !llvm.ptr -> i64
    %r_trunc = llvm.call @vi_sdec(%trunc, %c1, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %u_trunc = llvm.load %used : !llvm.ptr -> i64
    %nmax = llvm.call @vi_encode(%fail, %buf) : (i64, !llvm.ptr) -> i64
    %vmax = llvm.call @vi_decode(%buf, %nmax, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %umax = llvm.load %used : !llvm.ptr -> i64
    %e1 = arith.cmpi eq, %n300, %c2 : i64
    %e2 = arith.cmpi eq, %v300, %c300 : i64
    %e3 = arith.cmpi eq, %u300, %c2 : i64
    %e4 = arith.cmpi eq, %n0, %c1 : i64
    %e5 = arith.cmpi eq, %v0, %c0 : i64
    %e6a = arith.cmpi eq, %short, %c0 : i64
    %e6b = arith.cmpi eq, %u_short, %c0 : i64
    %e6 = arith.andi %e6a, %e6b : i1
    %e7 = arith.cmpi eq, %sm1, %fail : i64
    %e8 = arith.cmpi eq, %s1000, %c1000 : i64
    %e9 = arith.cmpi eq, %sm1000, %cm1000 : i64
    %e10 = arith.cmpi eq, %nmin, %c10 : i64
    %e11 = arith.cmpi eq, %smin, %min : i64
    %e12a = arith.cmpi eq, %r_over, %c0 : i64
    %e12b = arith.cmpi eq, %u_over, %c0 : i64
    %e12 = arith.andi %e12a, %e12b : i1
    %e13a = arith.cmpi eq, %r_bit, %c0 : i64
    %e13b = arith.cmpi eq, %u_bit, %c0 : i64
    %e13 = arith.andi %e13a, %e13b : i1
    %e14a = arith.cmpi eq, %r_trunc, %c0 : i64
    %e14b = arith.cmpi eq, %u_trunc, %c0 : i64
    %e14c = arith.cmpi eq, %nmax, %c10 : i64
    %e14d = arith.cmpi eq, %vmax, %fail : i64
    %e14e = arith.cmpi eq, %umax, %c10 : i64
    %e14f = arith.andi %e14a, %e14b : i1
    %e14g = arith.andi %e14c, %e14d : i1
    %e14h = arith.andi %e14f, %e14g : i1
    %e14 = arith.andi %e14h, %e14e : i1
    %a1 = arith.andi %e1, %e2 : i1
    %a2 = arith.andi %a1, %e3 : i1
    %a3 = arith.andi %a2, %e4 : i1
    %a4 = arith.andi %a3, %e5 : i1
    %a5 = arith.andi %a4, %e6 : i1
    %a6 = arith.andi %a5, %e7 : i1
    %a7 = arith.andi %a6, %e8 : i1
    %a8 = arith.andi %a7, %e9 : i1
    %a9 = arith.andi %a8, %e10 : i1
    %a10 = arith.andi %a9, %e11 : i1
    %a11 = arith.andi %a10, %e12 : i1
    %a12 = arith.andi %a11, %e13 : i1
    %ok = arith.andi %a12, %e14 : i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
