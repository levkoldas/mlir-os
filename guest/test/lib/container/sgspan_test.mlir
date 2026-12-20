// sgspan tests: three adjacent spans of a 21-byte payload set through
// sg_set read back as {address, length} @sg elements; an !io.sg span
// (ring0-lower-span) built through scf.if branches (the bounded form).
module {
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @sg_payload("0123456789abcdefghijk")

  func.func @test_sgspan_sg() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c21 = arith.constant 21 : i64
    %payload = llvm.mlir.addressof @sg_payload : !llvm.ptr
    %esz = layout.size @sg
    %bytes = arith.muli %esz, %c3 : i64
    %sg = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %p5 = llvm.getelementptr %payload[5] : (!llvm.ptr) -> !llvm.ptr, i8
    %p12 = llvm.getelementptr %payload[12] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @sg_set(%sg, %c0, %payload, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c1, %p5, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c2, %p12, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ad0 = layout.load %sg, @sg::@addr : !llvm.ptr -> i64
    %pi0 = llvm.ptrtoint %payload : !llvm.ptr to i64
    %a0 = func.call @t_expect_eq(%c0, %ad0, %pi0, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = llvm.getelementptr %sg[%esz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ad1 = layout.load %e1, @sg::@addr : !llvm.ptr -> i64
    %pi5 = llvm.ptrtoint %p5 : !llvm.ptr to i64
    %a1 = func.call @t_expect_eq(%a0, %ad1, %pi5, %c2) : (i64, i64, i64, i64) -> i64
    %l1 = layout.load %e1, @sg::@len : !llvm.ptr -> i64
    %a2 = func.call @t_expect_eq(%a1, %l1, %c7, %c4) : (i64, i64, i64, i64) -> i64
    %two = arith.muli %esz, %c2 : i64
    %e2 = llvm.getelementptr %sg[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ad2 = layout.load %e2, @sg::@addr : !llvm.ptr -> i64
    %pi12 = llvm.ptrtoint %p12 : !llvm.ptr to i64
    %a3 = func.call @t_expect_eq(%a2, %ad2, %pi12, %c6) : (i64, i64, i64, i64) -> i64
    %l2 = layout.load %e2, @sg::@len : !llvm.ptr -> i64
    %a4 = func.call @t_expect_eq(%a3, %l2, %c9, %c5) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }

  // Element i of an @sg array as (address, length).
  func.func private @elem_at(%sg: !llvm.ptr, %i: i64) -> (i64, i64) {
    %esz = layout.size @sg
    %o = arith.muli %i, %esz : i64
    %e = llvm.getelementptr %sg[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = layout.load %e, @sg::@addr : !llvm.ptr -> i64
    %l = layout.load %e, @sg::@len : !llvm.ptr -> i64
    return %a, %l : i64, i64
  }

  // Pushes in scf.if branches (taken, not taken, taken) and one after
  // them: four push sites, each run at most once, so four elements
  // provably hold the list; it keeps the pushed elements in order.
  func.func @test_sgspan_branches() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %payload = llvm.mlir.addressof @sg_payload : !llvm.ptr
    %pi = llvm.ptrtoint %payload : !llvm.ptr to i64
    %p5 = llvm.getelementptr %payload[5] : (!llvm.ptr) -> !llvm.ptr, i8
    %p12 = llvm.getelementptr %payload[12] : (!llvm.ptr) -> !llvm.ptr, i8
    // Conditions the compiler cannot fold: the payload's first byte is '0'.
    %b0 = llvm.load %payload : !llvm.ptr -> i8
    %zero = arith.constant 48 : i8
    %yes = arith.cmpi eq, %b0, %zero : i8
    %no = arith.cmpi ne, %b0, %zero : i8
    %s0 = io.sg_new : !io.sg<4>
    %s1 = scf.if %yes -> (!io.sg<4>) {
      %t = io.sg_push %s0, %payload, %c5 : !io.sg<4>
      scf.yield %t : !io.sg<4>
    } else {
      scf.yield %s0 : !io.sg<4>
    }
    %s2 = scf.if %no -> (!io.sg<4>) {
      %t = io.sg_push %s1, %payload, %c1 : !io.sg<4>
      scf.yield %t : !io.sg<4>
    } else {
      scf.yield %s1 : !io.sg<4>
    }
    %s3 = scf.if %yes -> (!io.sg<4>) {
      %t = io.sg_push %s2, %p12, %c9 : !io.sg<4>
      scf.yield %t : !io.sg<4>
    } else {
      scf.yield %s2 : !io.sg<4>
    }
    %s4 = io.sg_push %s3, %p5, %c6 : !io.sg<4>
    %n = io.sg_len %s4 : !io.sg<4>
    %d = io.sg_data %s4 : !io.sg<4>
    %r1 = func.call @t_expect_eq(%c0, %n, %c3, %c2) : (i64, i64, i64, i64) -> i64
    %a0, %l0 = func.call @elem_at(%d, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %a1, %l1 = func.call @elem_at(%d, %c1) : (!llvm.ptr, i64) -> (i64, i64)
    %a2, %l2 = func.call @elem_at(%d, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %pi12 = llvm.ptrtoint %p12 : !llvm.ptr to i64
    %pi5 = llvm.ptrtoint %p5 : !llvm.ptr to i64
    %r2 = func.call @t_expect_eq(%r1, %a0, %pi, %c3) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %l0, %c5, %c4) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @t_expect_eq(%r3, %a1, %pi12, %c5) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %l1, %c9, %c6) : (i64, i64, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %r6 = func.call @t_expect_eq(%r5, %a2, %pi5, %c7) : (i64, i64, i64, i64) -> i64
    %r7 = func.call @t_expect_eq(%r6, %l2, %c6, %c8) : (i64, i64, i64, i64) -> i64
    return %r7 : i64
  }
}
