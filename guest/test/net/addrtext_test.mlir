// Address text tests (net/addrtext.mlir).
//
//   test_addrtext_roundtrip  parse then format gives the canonical text
//                            (RFC 5952 for IPv6: lowercase, no leading
//                            zeros, the first longest zero run as ::, a
//                            single zero group kept)
//   test_addrtext_invalid    malformed IPv4 and IPv6 strings are -EINVAL
module {
  // input, canonical form; NUL-separated pairs, then an empty input.
  llvm.mlir.global internal constant @valid("10.0.2.15\0010.0.2.15\000.0.0.0\000.0.0.0\00255.255.255.255\00255.255.255.255\00010.1.02.3\0010.1.2.3\00::\00::\00::1\00::1\001::\001::\00FE80:0:0:0:5054:FF:FE12:3456\00fe80::5054:ff:fe12:3456\002001:db8:0:0:1:0:0:1\002001:db8::1:0:0:1\001:0:0:2:0:0:0:3\001:0:0:2::3\002001:db8:0:1:1:1:1:1\002001:db8:0:1:1:1:1:1\00abcd:ef01:2345:6789:abcd:ef01:2345:6789\00abcd:ef01:2345:6789:abcd:ef01:2345:6789\000:0:1:0:0:0:0:0\000:0:1::\00\00")
  llvm.mlir.global internal constant @invalid("256.1.1.1\001.2.3\001.2.3.4.5\001..2.3\001.2.3.\00.1.2.3\001.2.3.4a\001234.1.1.1\001:2\00:::\001::2::3\0012345::\00g::\001:2:3:4:5:6:7:8:9\00:1::\001::2:\001:2:3:4:5:6:7::8\00\00")

  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ipa_format(!llvm.ptr, !llvm.ptr, i64) -> i64

  func.func @test_addrtext_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %z32 = arith.constant 0 : i32
    %a = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %list = llvm.mlir.addressof @valid : !llvm.ptr
    %w:3 = scf.while (%p = %list, %e = %c0, %k = %c1) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %more = arith.cmpi ne, %l, %c0 : i64
      scf.condition(%more) %p, %e, %k : !llvm.ptr, i64, i64
    } do {
    ^bb0(%p2: !llvm.ptr, %e2: i64, %k2: i64):
      %l = llvm.call @strlen(%p2) : (!llvm.ptr) -> i64
      %l1 = arith.addi %l, %c1 : i64
      %exp = llvm.getelementptr %p2[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %el = llvm.call @strlen(%exp) : (!llvm.ptr) -> i64
      %r = llvm.call @ipa_parse(%p2, %l, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %parsed = arith.cmpi eq, %r, %c0 : i64
      %n = llvm.call @ipa_format(%a, %buf, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %samelen = arith.cmpi eq, %n, %el : i64
      %same = scf.if %samelen -> (i1) {
        %c = llvm.call @memcmp(%buf, %exp, %el) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %c, %z32 : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %ok = arith.andi %parsed, %same : i1
      %first = arith.cmpi eq, %e2, %c0 : i64
      %fail = arith.xori %ok, %first : i1
      %firstfail = arith.andi %fail, %first : i1
      %e3 = arith.select %firstfail, %k2, %e2 : i64
      %el1 = arith.addi %el, %c1 : i64
      %next = llvm.getelementptr %exp[%el1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %next, %e3, %k3 : !llvm.ptr, i64, i64
    }
    return %w#1 : i64
  }

  func.func @test_addrtext_invalid() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %a = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %list = llvm.mlir.addressof @invalid : !llvm.ptr
    %w:3 = scf.while (%p = %list, %e = %c0, %k = %c1) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %more = arith.cmpi ne, %l, %c0 : i64
      scf.condition(%more) %p, %e, %k : !llvm.ptr, i64, i64
    } do {
    ^bb0(%p2: !llvm.ptr, %e2: i64, %k2: i64):
      %l = llvm.call @strlen(%p2) : (!llvm.ptr) -> i64
      %r = llvm.call @ipa_parse(%p2, %l, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %einval : i64
      %first = arith.cmpi eq, %e2, %c0 : i64
      %t = arith.constant true
      %bad = arith.xori %ok, %t : i1
      %take = arith.andi %bad, %first : i1
      %e3 = arith.select %take, %k2, %e2 : i64
      %l1 = arith.addi %l, %c1 : i64
      %next = llvm.getelementptr %p2[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %next, %e3, %k3 : !llvm.ptr, i64, i64
    }
    // The empty string is invalid too.
    %r0 = llvm.call @ipa_parse(%list, %c0, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok0 = arith.cmpi eq, %r0, %einval : i64
    %c99 = arith.constant 99 : i64
    %none = arith.cmpi eq, %w#1, %c0 : i64
    %v = arith.select %ok0, %c0, %c99 : i64
    %r = arith.select %none, %v, %w#1 : i64
    return %r : i64
  }
}
