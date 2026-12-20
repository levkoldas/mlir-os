// RUN: r0-opt %s | r0-opt | FileCheck %s --check-prefix=RT
// RUN: r0-opt %s --ring0-lower-library | FileCheck %s

// RT: algo.crc crc32 %{{.*}}, %{{.*}}, %{{.*}}
// RT: algo.crc crc32c
// RT: algo.hash sha3_256
// RT: algo.aead_init aes256gcm %{{.*}}
// RT: algo.aead_seal %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}
// RT: algo.aead_free %{{.*}}
// RT: algo.sort %{{.*}}, %{{.*}}
// CHECK-LABEL: func.func @a
// CHECK: llvm.call @crc32(%{{.*}}, %{{.*}}, %{{.*}}) : (i32, !llvm.ptr, i64) -> i32
// CHECK: llvm.call @crc32c(%{{.*}}, %{{.*}}, %{{.*}}) : (i32, !llvm.ptr, i64) -> i32
// CHECK: llvm.call @sha256_digest(%{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i64) -> ()
// CHECK: llvm.call @sha384_digest(
// CHECK: llvm.call @sha512_digest(
// CHECK: llvm.call @blake3_digest(
// CHECK: llvm.call @sha3_256(
// CHECK: %[[K256:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: %[[C:.*]] = llvm.call @aead_new(%[[K256]], %{{.*}}) : (i64, !llvm.ptr) -> !llvm.ptr
// CHECK: %[[S:.*]] = llvm.call @aead_seal(%[[C]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK: llvm.icmp "eq" %[[S]]
// CHECK: %[[O:.*]] = llvm.call @aead_open(%[[C]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK: llvm.icmp "eq" %[[O]]
// CHECK: llvm.call @aead_free(%[[C]]) : (!llvm.ptr) -> ()
// CHECK: %[[K128:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @aead_new(%[[K128]], %{{.*}})
// CHECK: %[[KCH:.*]] = llvm.mlir.constant(2 : i64) : i64
// CHECK: llvm.call @aead_new(%[[KCH]], %{{.*}})
// CHECK: llvm.call @sort_u64_par(%{{.*}}, %{{.*}}) : (!llvm.ptr, i64) -> ()
func.func @a(%p: !llvm.ptr, %n: i64, %s: i32) -> i1 {
  %c0 = algo.crc crc32 %s, %p, %n
  %c1 = algo.crc crc32c %s, %p, %n
  algo.hash sha256 %p, %p, %n
  algo.hash sha384 %p, %p, %n
  algo.hash sha512 %p, %p, %n
  algo.hash blake3 %p, %p, %n
  algo.hash sha3_256 %p, %p, %n
  %ctx = algo.aead_init aes256gcm %p
  %s0 = algo.aead_seal %ctx, %p, %p, %n, %p, %n, %p
  %ok = algo.aead_open %ctx, %p, %p, %n, %p, %n, %p
  algo.aead_free %ctx
  %c128 = algo.aead_init aes128gcm %p
  %cch = algo.aead_init chacha20poly1305 %p
  algo.sort %p, %n
  return %ok : i1
}
