// Constant-time helper tests: ct_memeq on equal, last-byte-different and
// first-byte-different inputs plus the empty range; ct_select both ways;
// ct_wipe zeroises exactly the requested bytes.
module {
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ct_select(i64, i64, i64) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.mlir.global internal constant @ct_a("\00\01\02\03\04\05\06\07\F0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct_b("\00\01\02\03\04\05\06\07\F0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct_c("\00\01\02\03\04\05\06\07\F1") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct_d("\80\01\02\03\04\05\06\07\F0") {addr_space = 0 : i32}

  func.func @test_ct_memeq() -> i64 attributes {test.pure} {
    %a = llvm.mlir.addressof @ct_a : !llvm.ptr
    %b = llvm.mlir.addressof @ct_b : !llvm.ptr
    %c = llvm.mlir.addressof @ct_c : !llvm.ptr
    %d = llvm.mlir.addressof @ct_d : !llvm.ptr
    %n = arith.constant 9 : i64
    %z = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %e = llvm.call @ct_memeq(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %l = llvm.call @ct_memeq(%a, %c, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %f = llvm.call @ct_memeq(%a, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %m = llvm.call @ct_memeq(%c, %d, %z) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi eq, %e, %one : i64
    %ok2 = arith.cmpi eq, %l, %z : i64
    %ok3 = arith.cmpi eq, %f, %z : i64
    %ok4 = arith.cmpi eq, %m, %one : i64
    %a1 = arith.andi %ok1, %ok2 : i1
    %a2 = arith.andi %ok3, %ok4 : i1
    %all = arith.andi %a1, %a2 : i1
    %r = arith.select %all, %z, %one : i64
    return %r : i64
  }

  func.func @test_ct_select() -> i64 attributes {test.pure} {
    %x = arith.constant 111 : i64
    %y = arith.constant -222 : i64
    %z = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %s1 = llvm.call @ct_select(%one, %x, %y) : (i64, i64, i64) -> i64
    %s0 = llvm.call @ct_select(%z, %x, %y) : (i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %s1, %x : i64
    %ok0 = arith.cmpi eq, %s0, %y : i64
    %all = arith.andi %ok1, %ok0 : i1
    %r = arith.select %all, %z, %one : i64
    return %r : i64
  }

  func.func @test_ct_wipe() -> i64 attributes {test.pure} {
    %c1 = arith.constant 1 : i32
    %buf = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %ones = arith.constant -1 : i64
    %hi = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ones, %buf : i64, !llvm.ptr
    llvm.store %ones, %hi : i64, !llvm.ptr
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %n = arith.constant 14 : i64
    llvm.call @ct_wipe(%p1, %n) : (!llvm.ptr, i64) -> ()
    %lo = llvm.load %buf : !llvm.ptr -> i64
    %h = llvm.load %hi : !llvm.ptr -> i64
    // Bytes 1..14 cleared, bytes 0 and 15 untouched.
    %elo = arith.constant 255 : i64
    %ehi = arith.constant -72057594037927936 : i64
    %ok1 = arith.cmpi eq, %lo, %elo : i64
    %ok2 = arith.cmpi eq, %h, %ehi : i64
    %all = arith.andi %ok1, %ok2 : i1
    %z = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %r = arith.select %all, %z, %one : i64
    return %r : i64
  }
}
