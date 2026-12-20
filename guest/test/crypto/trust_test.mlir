// The compiled-in trust store (`r0-gen certs`, build/out/gen/trust.mlir)
// agrees with the guest X.509 parser and every root is usable:
//   test_x509_trust_store       every anchor entry equals the entry
//       x509_anchor_from_der derives from the same DER (subject Name span,
//       key algorithm, key span) and the store is not empty.  Returns 0, 1
//       for an empty store, or 2 + i for the first disagreeing anchor i.
//   test_x509_trust_store_keys  every root's key is of a type path
//       validation verifies with: Ed25519 (32 B), a valid P-256 / P-384 /
//       P-521 point (ecdsa_point_valid), or an rsaEncryption / RSASSA-PSS
//       key the RSA module accepts (rsa_key_bits, 2048..4096 bits).
//       Returns 0 or 1 + i for the first unusable root i.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @ecdsa_point_valid(i64, !llvm.ptr, i64) -> i64
  func.func private @rsa_key_bits(!llvm.ptr, i64) -> i64
  llvm.mlir.global external constant @x509_trust_count() : i64
  llvm.mlir.global external constant @x509_trust_store() : !llvm.array<0 x struct<(ptr, i64, i64, i64, i64, i64, i64)>>

  func.func @test_x509_trust_store() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %z32 = arith.constant 0 : i32
    %np = llvm.mlir.addressof @x509_trust_count : !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %store = llvm.mlir.addressof @x509_trust_store : !llvm.ptr
    %mine = llvm.alloca %c56 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %empty = arith.cmpi eq, %n, %c0 : i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c56 : i64
      %e = llvm.getelementptr %store[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %der = llvm.load %e : !llvm.ptr -> !llvm.ptr
      %lp = llvm.getelementptr %e[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %len = llvm.load %lp : !llvm.ptr -> i64
      %r = func.call @x509_anchor_from_der(%mine, %der, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %cmp = llvm.call @memcmp(%mine, %e, %c56) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %ok0 = arith.cmpi eq, %r, %c0 : i64
      %ok1 = arith.cmpi eq, %cmp, %z32 : i32
      %ok = arith.andi %ok0, %ok1 : i1
      %first = arith.cmpi eq, %acc, %c0 : i64
      %t = arith.constant true
      %nok = arith.xori %ok, %t : i1
      %take = arith.andi %first, %nok : i1
      %code = arith.addi %i, %c2 : i64
      %nacc = arith.select %take, %code, %acc : i64
      scf.yield %nacc : i64
    }
    %res = arith.select %empty, %c1, %bad : i64
    return %res : i64
  }

  // 1 when the anchor's key (alg, key, len) can verify signatures.
  func.func private @usable(%alg: i64, %key: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %ed = arith.cmpi eq, %alg, %c1 : i64
    cf.cond_br %ed, ^ed, ^ec
  ^ed:
    %l32 = arith.cmpi eq, %len, %c32 : i64
    return %l32 : i1
  ^ec:
    %p256 = arith.cmpi eq, %alg, %c2 : i64
    %p384 = arith.cmpi eq, %alg, %c4 : i64
    %p521 = arith.cmpi eq, %alg, %c5 : i64
    %v0 = arith.select %p521, %c3, %c0 : i64
    %v1 = arith.select %p384, %c2, %v0 : i64
    %curve = arith.select %p256, %c1, %v1 : i64
    %isec = arith.cmpi ne, %curve, %c0 : i64
    cf.cond_br %isec, ^point, ^rsa
  ^point:
    %pv = func.call @ecdsa_point_valid(%curve, %key, %len) : (i64, !llvm.ptr, i64) -> i64
    %pok = arith.cmpi eq, %pv, %c1 : i64
    return %pok : i1
  ^rsa:
    %r1 = arith.cmpi eq, %alg, %c3 : i64
    %r2 = arith.cmpi eq, %alg, %c6 : i64
    %isrsa = arith.ori %r1, %r2 : i1
    cf.cond_br %isrsa, ^bits, ^no
  ^bits:
    %b = func.call @rsa_key_bits(%key, %len) : (!llvm.ptr, i64) -> i64
    %bok = arith.cmpi sgt, %b, %c0 : i64
    return %bok : i1
  ^no:
    %f = arith.constant false
    return %f : i1
  }

  func.func @test_x509_trust_store_keys() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %np = llvm.mlir.addressof @x509_trust_count : !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %store = llvm.mlir.addressof @x509_trust_store : !llvm.ptr
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c56 : i64
      %e = llvm.getelementptr %store[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %der = llvm.load %e : !llvm.ptr -> !llvm.ptr
      %ap = llvm.getelementptr %e[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %alg = llvm.load %ap : !llvm.ptr -> i64
      %kop = llvm.getelementptr %e[40] : (!llvm.ptr) -> !llvm.ptr, i8
      %ko = llvm.load %kop : !llvm.ptr -> i64
      %klp = llvm.getelementptr %e[48] : (!llvm.ptr) -> !llvm.ptr, i8
      %kl = llvm.load %klp : !llvm.ptr -> i64
      %key = llvm.getelementptr %der[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ok = func.call @usable(%alg, %key, %kl) : (i64, !llvm.ptr, i64) -> i1
      %first = arith.cmpi eq, %acc, %c0 : i64
      %t = arith.constant true
      %nok = arith.xori %ok, %t : i1
      %take = arith.andi %first, %nok : i1
      %code = arith.addi %i, %c1 : i64
      %nacc = arith.select %take, %code, %acc : i64
      scf.yield %nacc : i64
    }
    return %bad : i64
  }
}
