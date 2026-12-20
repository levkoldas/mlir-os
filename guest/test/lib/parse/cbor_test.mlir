// cbor_head / cbor_decode_head: encode [1, 24, "foo", h'010203'] heads,
// 8-byte argument round trips (2^56 and above, and 2^64 - 1 under major
// type 7: the whole argument and the major type come back separately),
// and rejection of additional info 28.
module {
  llvm.func @cbor_decode_head(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @cbor_head(!llvm.ptr, i64, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @cbor_ok("cbor: ok\0A\00")
  llvm.mlir.global internal constant @cbor_bad("cbor: FAIL\0A\00")
  llvm.mlir.global internal constant @text_foo("foo")
  llvm.mlir.global internal constant @bytes_123("\01\02\03")
  llvm.mlir.global internal constant @expect("\83\01\18\18cfooC\01\02\03")
  llvm.mlir.global internal constant @expect64("\1B\01\02\03\04\05\06\07\08") {alignment = 16 : i64}
  llvm.mlir.global internal constant @expect_reserved("\1C\01\02\03\04\05\06\07\08") {alignment = 16 : i64}

  func.func @test_cbor_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %big = arith.constant 72623859790382856 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %buf = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // array(3), uint 1, uint 24, text(3) "foo", bytes(3) 01 02 03
    %l0 = llvm.call @cbor_head(%buf, %c4, %c3) : (!llvm.ptr, i64, i64) -> i64
    %p1 = llvm.getelementptr %buf[%l0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l1 = llvm.call @cbor_head(%p1, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %p2 = llvm.getelementptr %p1[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l2 = llvm.call @cbor_head(%p2, %c0, %c24) : (!llvm.ptr, i64, i64) -> i64
    %p3 = llvm.getelementptr %p2[%l2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l3 = llvm.call @cbor_head(%p3, %c3, %c3) : (!llvm.ptr, i64, i64) -> i64
    %p4 = llvm.getelementptr %p3[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %foo = llvm.mlir.addressof @text_foo : !llvm.ptr
    %cp1 = llvm.call @memcpy(%p4, %foo, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p5 = llvm.getelementptr %p4[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l5 = llvm.call @cbor_head(%p5, %c2, %c3) : (!llvm.ptr, i64, i64) -> i64
    %p6 = llvm.getelementptr %p5[%l5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b123 = llvm.mlir.addressof @bytes_123 : !llvm.ptr
    %cp2 = llvm.call @memcpy(%p6, %b123, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %t1 = arith.addi %l0, %l1 : i64
    %t2 = arith.addi %t1, %l2 : i64
    %t3 = arith.addi %t2, %l3 : i64
    %t4 = arith.addi %t3, %c3 : i64
    %t5 = arith.addi %t4, %l5 : i64
    %total = arith.addi %t5, %c3 : i64
    %len_ok = arith.cmpi eq, %total, %c12 : i64
    %expect = llvm.mlir.addressof @expect : !llvm.ptr
    %d0 = llvm.call @memcmp(%expect, %buf, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %enc_ok = arith.cmpi eq, %d0, %z32 : i32
    %hd = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %hd1 = llvm.getelementptr %hd[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.call @cbor_decode_head(%buf, %c12, %hd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hmaj = llvm.load %hd : !llvm.ptr -> i64
    %harg = llvm.load %hd1 : !llvm.ptr -> i64
    %hlen_ok = arith.cmpi eq, %h, %c1 : i64
    %hmaj_ok = arith.cmpi eq, %hmaj, %c4 : i64
    %harg_ok = arith.cmpi eq, %harg, %c3 : i64
    %head_ok0 = arith.andi %hmaj_ok, %harg_ok : i1
    %head_ok = arith.andi %head_ok0, %hlen_ok : i1
    // 8-byte argument: shortest form is 0x1B + big-endian u64.
    %buf2 = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %l64 = llvm.call @cbor_head(%buf2, %c0, %big) : (!llvm.ptr, i64, i64) -> i64
    %expect64 = llvm.mlir.addressof @expect64 : !llvm.ptr
    %d64 = llvm.call @memcmp(%expect64, %buf2, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %h64 = llvm.call @cbor_decode_head(%buf2, %c9, %hd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %m64 = llvm.load %hd : !llvm.ptr -> i64
    %a64 = llvm.load %hd1 : !llvm.ptr -> i64
    %reserved = llvm.mlir.addressof @expect_reserved : !llvm.ptr
    %hres = llvm.call @cbor_decode_head(%reserved, %c9, %hd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k64a = arith.cmpi eq, %l64, %c9 : i64
    %k64b = arith.cmpi eq, %d64, %z32 : i32
    %k64c0 = arith.cmpi eq, %a64, %big : i64
    %k64c1 = arith.cmpi eq, %m64, %c0 : i64
    %k64c2 = arith.cmpi eq, %h64, %c9 : i64
    %k64c3 = arith.andi %k64c0, %k64c1 : i1
    %k64c = arith.andi %k64c3, %k64c2 : i1
    %kres = arith.cmpi eq, %hres, %cm1 : i64
    // Major 7 with argument 2^64 - 1.
    %c7 = arith.constant 7 : i64
    %lmax = llvm.call @cbor_head(%buf2, %c7, %cm1) : (!llvm.ptr, i64, i64) -> i64
    %hmax = llvm.call @cbor_decode_head(%buf2, %c9, %hd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %mmax = llvm.load %hd : !llvm.ptr -> i64
    %amax = llvm.load %hd1 : !llvm.ptr -> i64
    %km0 = arith.cmpi eq, %lmax, %c9 : i64
    %km1 = arith.cmpi eq, %hmax, %c9 : i64
    %km2 = arith.cmpi eq, %mmax, %c7 : i64
    %km3 = arith.cmpi eq, %amax, %cm1 : i64
    %km01 = arith.andi %km0, %km1 : i1
    %km23 = arith.andi %km2, %km3 : i1
    %kmax = arith.andi %km01, %km23 : i1
    %a1 = arith.andi %len_ok, %enc_ok : i1
    %a2 = arith.andi %a1, %head_ok : i1
    %a3 = arith.andi %a2, %k64a : i1
    %a4 = arith.andi %a3, %k64b : i1
    %a5 = arith.andi %a4, %k64c : i1
    %a6 = arith.andi %a5, %kres : i1
    %pass = arith.andi %a6, %kmax : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @cbor_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @cbor_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
