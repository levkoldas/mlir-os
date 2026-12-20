// media/codec/opuspkt: TOC decode and frame packing for codes 0-3.  Returns
// 0 or the number of the first packet whose parse differed; a mismatch also
// prints the return value and the ten parsed fields.
// test_opuspkt_code3: RFC 6716 3.2.5 packets: CBR with a two-byte padding
// chain (255 = 254 + next: 255 bytes of padding, which used to be read as
// a 2-byte frame length) and VBR with three frames (two coded lengths, of
// which only the first used to be read); a CBR packet whose bytes do not
// split into M equal frames and one whose padding runs past the packet
// are refused.
module {
  llvm.func @opuspkt_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Code 0, config 16 (CELT NB 2.5 ms), stereo, 3-byte frame.
  llvm.mlir.global internal constant @opp_p0("\80\AA\BB\CC")
  llvm.mlir.global internal constant @opp_exp0(dense<[16, 2, 0, 5, 0, 0, 1, 5, 1, 3]> : tensor<10xi64>) : !llvm.array<10 x i64>
  // Code 1, config 8 (SILK WB 10 ms), stereo, two 3-byte frames.
  llvm.mlir.global internal constant @opp_p1("E\01\02\03\04\05\06")
  llvm.mlir.global internal constant @opp_exp1(dense<[8, 0, 2, 20, 1, 1, 2, 40, 1, 3]> : tensor<10xi64>) : !llvm.array<10 x i64>
  // Code 2, config 20 (CELT WB 2.5 ms), first frame 3 bytes.
  llvm.mlir.global internal constant @opp_p2("\A2\03\AA\BB\CC\DD")
  llvm.mlir.global internal constant @opp_exp2(dense<[20, 2, 2, 5, 0, 2, 2, 10, 2, 3]> : tensor<10xi64>) : !llvm.array<10 x i64>
  // Code 3, config 0 (SILK NB 10 ms), CBR, two frames, no padding.
  llvm.mlir.global internal constant @opp_p3("\03\02\AA\BB\CC\DD")
  llvm.mlir.global internal constant @opp_exp3(dense<[0, 0, 0, 20, 0, 3, 2, 40, 2, 2]> : tensor<10xi64>) : !llvm.array<10 x i64>
  // Code 3, CBR, two 2-byte frames, padding chain FF 01 (255 bytes).
  llvm.mlir.global internal constant @opp_pad("\03\42\FF\01\AA\BB\CC\DD\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @opp_exppad(dense<[0, 0, 0, 20, 0, 3, 2, 40, 4, 2]> : tensor<10xi64>) : !llvm.array<10 x i64>
  // Code 3, VBR, three frames of 1, 2 and 3 bytes.
  llvm.mlir.global internal constant @opp_vbr("\03\83\01\02\AA\BB\BB\CC\CC\CC")
  llvm.mlir.global internal constant @opp_expvbr(dense<[0, 0, 0, 20, 0, 3, 3, 60, 4, 1]> : tensor<10xi64>) : !llvm.array<10 x i64>
  // Code 3, CBR, two frames in 3 bytes; and padding of 5 in a 4-byte packet.
  llvm.mlir.global internal constant @opp_odd("\03\02\AA\BB\CC")
  llvm.mlir.global internal constant @opp_longpad("\03\41\05\AA")

  // Parses pkt and compares with want[10]; on mismatch prints the result
  // and the fields.
  func.func private @packet_ok(%pkt: !llvm.ptr, %len: i64, %want: !llvm.ptr) -> i1 {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c80 = arith.constant 80 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %out = llvm.alloca %one x !llvm.array<10 x i64> : (i32) -> !llvm.ptr
    %r = llvm.call @opuspkt_parse(%pkt, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ret_ok = arith.cmpi eq, %r, %c10 : i64
    %same = func.call @t_memeq(%out, %want, %c80) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok = arith.andi %ret_ok, %same : i1
    %true = arith.constant true
    %bad = arith.xori %ok, %true : i1
    scf.if %bad {
      llvm.call @putu64(%r) : (i64) -> ()
      scf.for %i = %c0 to %c10 step %c1 : i64 {
        llvm.call @putc(%sp) : (i8) -> ()
        %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        llvm.call @putu64(%v) : (i64) -> ()
      }
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %ok : i1
  }

  func.func @test_opuspkt() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %p0 = llvm.mlir.addressof @opp_p0 : !llvm.ptr
    %e0 = llvm.mlir.addressof @opp_exp0 : !llvm.ptr
    %p1 = llvm.mlir.addressof @opp_p1 : !llvm.ptr
    %e1 = llvm.mlir.addressof @opp_exp1 : !llvm.ptr
    %p2 = llvm.mlir.addressof @opp_p2 : !llvm.ptr
    %e2 = llvm.mlir.addressof @opp_exp2 : !llvm.ptr
    %p3 = llvm.mlir.addressof @opp_p3 : !llvm.ptr
    %e3 = llvm.mlir.addressof @opp_exp3 : !llvm.ptr
    %k0 = func.call @packet_ok(%p0, %c4, %e0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k1 = func.call @packet_ok(%p1, %c7, %e1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k2 = func.call @packet_ok(%p2, %c6, %e2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k3 = func.call @packet_ok(%p3, %c6, %e3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a1 = func.call @t_expect(%c0, %k0, %c1) : (i64, i1, i64) -> i64
    %a2 = func.call @t_expect(%a1, %k1, %c2) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect(%a2, %k2, %c3) : (i64, i1, i64) -> i64
    %a4 = func.call @t_expect(%a3, %k3, %c4) : (i64, i1, i64) -> i64
    return %a4 : i64
  }

  func.func @test_opuspkt_code3() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c263 = arith.constant 263 : i64
    %m1 = arith.constant -1 : i64
    %pp = llvm.mlir.addressof @opp_pad : !llvm.ptr
    %ep = llvm.mlir.addressof @opp_exppad : !llvm.ptr
    %pv = llvm.mlir.addressof @opp_vbr : !llvm.ptr
    %ev = llvm.mlir.addressof @opp_expvbr : !llvm.ptr
    %k1 = func.call @packet_ok(%pp, %c263, %ep) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %k2 = func.call @packet_ok(%pv, %c10, %ev) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
    %out = llvm.alloca %c10 x i64 : (i64) -> !llvm.ptr
    %po = llvm.mlir.addressof @opp_odd : !llvm.ptr
    %r3 = llvm.call @opuspkt_parse(%po, %c5, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e3 = arith.cmpi eq, %r3, %m1 : i64
    %a3 = func.call @t_expect(%a2, %e3, %c3) : (i64, i1, i64) -> i64
    %pl = llvm.mlir.addressof @opp_longpad : !llvm.ptr
    %r4 = llvm.call @opuspkt_parse(%pl, %c4, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e4 = arith.cmpi eq, %r4, %m1 : i64
    %a4 = func.call @t_expect(%a3, %e4, %c4) : (i64, i1, i64) -> i64
    return %a4 : i64
  }
}
