// DHCP reply validation (net/dhcp.mlir dhcp_parse): a BOOTREPLY built here
// (op 2, our xid and MAC, magic cookie, options 53 type, 54 server and 1
// mask when given) is parsed for its message type.
//
// test_dhcp_lease_checks  OFFER 10.0.2.15/24 -> 2; OFFER of 0.0.0.0,
//                         127.0.0.1, 224.0.0.1, 255.255.255.255, the
//                         subnet broadcast 10.0.2.255/24, the network
//                         10.0.2.0/24 (/24 also without option 1) or a
//                         non-contiguous mask 255.0.255.0 -> -EINVAL; ACK
//                         10.0.0.1/31 (RFC 3021) -> 5; a NAK (yiaddr 0)
//                         -> 6.
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @dhcp_parse(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @be32_st(!llvm.ptr, i64)

  llvm.mlir.global internal constant @mac("\52\54\00\12\34\56")

  // Parses a reply of `type` offering yiaddr with mask (0: option 1
  // omitted); returns dhcp_parse's result.
  func.func private @t_reply(%type: i64, %yi: i64, %mask: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c300 = arith.constant 300 : i64
    %c128 = arith.constant 128 : i64
    %xid = arith.constant 305419896 : i64
    %b = llvm.call @alloc_zeroed(%c300) : (i64) -> !llvm.ptr
    %l = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
    %two = arith.constant 2 : i8
    llvm.store %two, %b : i8, !llvm.ptr
    %b1 = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %one = arith.constant 1 : i8
    llvm.store %one, %b1 : i8, !llvm.ptr
    %b2 = llvm.getelementptr %b[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %six = arith.constant 6 : i8
    llvm.store %six, %b2 : i8, !llvm.ptr
    %b4 = llvm.getelementptr %b[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%b4, %xid) : (!llvm.ptr, i64) -> ()
    %b16 = llvm.getelementptr %b[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%b16, %yi) : (!llvm.ptr, i64) -> ()
    %m = llvm.mlir.addressof @mac : !llvm.ptr
    %b28 = llvm.getelementptr %b[28] : (!llvm.ptr) -> !llvm.ptr, i8
    %m0 = llvm.load %m {alignment = 1 : i64} : !llvm.ptr -> i32
    llvm.store %m0, %b28 {alignment = 1 : i64} : i32, !llvm.ptr
    %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %m1 = llvm.load %m4 {alignment = 1 : i64} : !llvm.ptr -> i16
    %b32 = llvm.getelementptr %b[32] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %m1, %b32 {alignment = 1 : i64} : i16, !llvm.ptr
    %b236 = llvm.getelementptr %b[236] : (!llvm.ptr) -> !llvm.ptr, i8
    %cookie = arith.constant 1669485411 : i64
    llvm.call @be32_st(%b236, %cookie) : (!llvm.ptr, i64) -> ()
    // 53 type, 54 server 10.0.2.2, [1 mask], 255.
    %o = llvm.getelementptr %b[240] : (!llvm.ptr) -> !llvm.ptr, i8
    %t53 = arith.constant 53 : i8
    llvm.store %t53, %o : i8, !llvm.ptr
    %o1 = llvm.getelementptr %o[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %one, %o1 : i8, !llvm.ptr
    %o2 = llvm.getelementptr %o[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %ty8 = arith.trunci %type : i64 to i8
    llvm.store %ty8, %o2 : i8, !llvm.ptr
    %o3 = llvm.getelementptr %o[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %t54 = arith.constant 54 : i8
    llvm.store %t54, %o3 : i8, !llvm.ptr
    %o4 = llvm.getelementptr %o[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %four = arith.constant 4 : i8
    llvm.store %four, %o4 : i8, !llvm.ptr
    %o5 = llvm.getelementptr %o[5] : (!llvm.ptr) -> !llvm.ptr, i8
    %srv = arith.constant 167772674 : i64
    llvm.call @be32_st(%o5, %srv) : (!llvm.ptr, i64) -> ()
    %o9 = llvm.getelementptr %o[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %end = arith.constant -1 : i8
    %hasm = arith.cmpi ne, %mask, %c0 : i64
    scf.if %hasm {
      llvm.store %one, %o9 : i8, !llvm.ptr
      %o10 = llvm.getelementptr %o[10] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %four, %o10 : i8, !llvm.ptr
      %o11 = llvm.getelementptr %o[11] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%o11, %mask) : (!llvm.ptr, i64) -> ()
      %o15 = llvm.getelementptr %o[15] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %end, %o15 : i8, !llvm.ptr
    } else {
      llvm.store %end, %o9 : i8, !llvm.ptr
    }
    %r = llvm.call @dhcp_parse(%b, %c300, %xid, %m, %l) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_dhcp_lease_checks() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %m24 = arith.constant 4294967040 : i64
    %m31 = arith.constant 4294967294 : i64
    %bad = arith.constant 4278255360 : i64
    %a15 = arith.constant 167772687 : i64
    %a255 = arith.constant 167772927 : i64
    %a0n = arith.constant 167772672 : i64
    %lo = arith.constant 2130706433 : i64
    %mc = arith.constant 3758096385 : i64
    %bc = arith.constant 4294967295 : i64
    %p31 = arith.constant 167772161 : i64
    %v1 = func.call @t_reply(%c2, %a15, %m24) : (i64, i64, i64) -> i64
    %c1 = arith.constant 1 : i64
    %r1 = func.call @t_expect_eq(%c0, %v1, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %v2 = func.call @t_reply(%c2, %c0, %m24) : (i64, i64, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %v2, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %v3 = func.call @t_reply(%c2, %lo, %c0) : (i64, i64, i64) -> i64
    %c3 = arith.constant 3 : i64
    %r3 = func.call @t_expect_eq(%r2, %v3, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %v4 = func.call @t_reply(%c2, %mc, %c0) : (i64, i64, i64) -> i64
    %c4 = arith.constant 4 : i64
    %r4 = func.call @t_expect_eq(%r3, %v4, %einval, %c4) : (i64, i64, i64, i64) -> i64
    %v5 = func.call @t_reply(%c2, %bc, %c0) : (i64, i64, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %v5, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %v6 = func.call @t_reply(%c2, %a255, %m24) : (i64, i64, i64) -> i64
    %r6 = func.call @t_expect_eq(%r5, %v6, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %v7 = func.call @t_reply(%c2, %a0n, %c0) : (i64, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %r7 = func.call @t_expect_eq(%r6, %v7, %einval, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = func.call @t_reply(%c2, %a15, %bad) : (i64, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %r8 = func.call @t_expect_eq(%r7, %v8, %einval, %c8) : (i64, i64, i64, i64) -> i64
    %v9 = func.call @t_reply(%c5, %p31, %m31) : (i64, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %r9 = func.call @t_expect_eq(%r8, %v9, %c5, %c9) : (i64, i64, i64, i64) -> i64
    %v10 = func.call @t_reply(%c6, %c0, %c0) : (i64, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %r10 = func.call @t_expect_eq(%r9, %v10, %c6, %c10) : (i64, i64, i64, i64) -> i64
    return %r10 : i64
  }
}
