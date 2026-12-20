// x509_verify_chain reference identities (RFC 9525 §6.2-6.3) on the
// loopback test certificate (test/net/tls_fixture.mlir: subjectAltName
// DNS:ring0.test, IP:10.0.2.15, self-signed, its own anchor): the IPv4
// literal matches the iPAddress entry, another address and an IPv6
// literal do not (-519), the DNS name matches its dNSName entry, and an
// IP literal is never compared with dNSName entries.
module {
  func.func private @t_tls_cert(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @x509_verify_chain(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @h_ip("10.0.2.15")
  llvm.mlir.global internal constant @h_other("10.0.2.16")
  llvm.mlir.global internal constant @h_v6("2001:db8::15")
  llvm.mlir.global internal constant @h_dns("ring0.test")

  func.func private @check(%chain: !llvm.ptr, %anchor: !llvm.ptr, %h: !llvm.ptr, %hl: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    // 2027-01-15, inside the certificate's validity.
    %now = arith.constant 1800000000 : i64
    %k = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @x509_verify_chain(%chain, %c1, %anchor, %c1, %h, %hl, %now, %c1, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_x509_ip_san() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %ehost = arith.constant -519 : i64
    %chain = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %len = func.call @t_tls_cert(%chain) : (!llvm.ptr) -> i64
    %lp = llvm.getelementptr %chain[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %len, %lp : i64, !llvm.ptr
    %der = llvm.load %chain : !llvm.ptr -> !llvm.ptr
    %anchor = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %a = llvm.call @x509_anchor_from_der(%anchor, %der, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e1 = arith.cmpi eq, %a, %c0 : i64
    %f1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %hip = llvm.mlir.addressof @h_ip : !llvm.ptr
    %r2 = func.call @check(%chain, %anchor, %hip, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e2 = arith.cmpi eq, %r2, %c0 : i64
    %f2 = func.call @t_expect(%f1, %e2, %c2) : (i64, i1, i64) -> i64
    %ho = llvm.mlir.addressof @h_other : !llvm.ptr
    %r3 = func.call @check(%chain, %anchor, %ho, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e3 = arith.cmpi eq, %r3, %ehost : i64
    %f3 = func.call @t_expect(%f2, %e3, %c3) : (i64, i1, i64) -> i64
    %h6 = llvm.mlir.addressof @h_v6 : !llvm.ptr
    %r4 = func.call @check(%chain, %anchor, %h6, %c12) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e4 = arith.cmpi eq, %r4, %ehost : i64
    %f4 = func.call @t_expect(%f3, %e4, %c4) : (i64, i1, i64) -> i64
    %hd = llvm.mlir.addressof @h_dns : !llvm.ptr
    %r5 = func.call @check(%chain, %anchor, %hd, %c10) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e5 = arith.cmpi eq, %r5, %c0 : i64
    %f5 = func.call @t_expect(%f4, %e5, %c5) : (i64, i1, i64) -> i64
    return %f5 : i64
  }
}
