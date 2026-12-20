// RUN: r0-gen certs %S/Inputs/certs.pem -o %t && FileCheck %s < %t && r0-opt %t > /dev/null
// RUN: not r0-gen certs %S/Inputs/bad.pem -o %t.bad 2>&1 | FileCheck %s --check-prefix=BAD
// Inputs/certs.pem: the Ed25519 root, P-256 intermediate, RSA root, P-384
// root and P-521 root of guest/test/crypto/x509_fixtures.mlir.  Offsets cross-checked with
// `openssl asn1parse -inform DER` (subject Name TLV start and length; BIT
// STRING contents after the unused-bits octet).
// CHECK: 5 trust anchors
// CHECK: @x509_root_0("0\82\01O0\82\01\01\A0\03\02\01\02
// CHECK: @x509_trust_count(5 : i64)
// CHECK: llvm.mlir.constant(339 : i64)
// CHECK: llvm.mlir.constant(104 : i64)
// CHECK: llvm.mlir.constant(49 : i64)
// CHECK: llvm.mlir.constant(1 : i64)
// CHECK: llvm.mlir.constant(165 : i64)
// CHECK: llvm.mlir.constant(32 : i64)
// CHECK: llvm.mlir.constant(427 : i64)
// CHECK: llvm.mlir.constant(104 : i64)
// CHECK: llvm.mlir.constant(54 : i64)
// CHECK: llvm.mlir.constant(2 : i64)
// CHECK: llvm.mlir.constant(184 : i64)
// CHECK: llvm.mlir.constant(65 : i64)
// CHECK: llvm.mlir.constant(791 : i64)
// CHECK: llvm.mlir.constant(108 : i64)
// CHECK: llvm.mlir.constant(45 : i64)
// CHECK: llvm.mlir.constant(3 : i64)
// CHECK: llvm.mlir.constant(177 : i64)
// CHECK: llvm.mlir.constant(270 : i64)
// CHECK: llvm.mlir.constant(493 : i64)
// CHECK: llvm.mlir.constant(124 : i64)
// CHECK: llvm.mlir.constant(63 : i64)
// CHECK: llvm.mlir.constant(4 : i64)
// CHECK: llvm.mlir.constant(210 : i64)
// CHECK: llvm.mlir.constant(97 : i64)
// CHECK: llvm.mlir.constant(567 : i64)
// CHECK: llvm.mlir.constant(124 : i64)
// CHECK: llvm.mlir.constant(63 : i64)
// CHECK: llvm.mlir.constant(5 : i64)
// CHECK: llvm.mlir.constant(212 : i64)
// CHECK: llvm.mlir.constant(133 : i64)
// CHECK: llvm.return %{{.*}} : !llvm.array<5 x struct<(ptr, i64, i64, i64, i64, i64, i64)>>
// BAD: certificate 0 is malformed
