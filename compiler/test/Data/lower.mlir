// RUN: r0-opt %s | r0-opt | FileCheck %s --check-prefix=RT
// RUN: r0-opt %s --ring0-lower-library | FileCheck %s

// RT: data.cow_commit
// RT: data.extent_encode lz4 %
// RT: data.extent_encode lz4 level 9
// RT: data.extent_encode zstd %
// RT: data.extent_encode zstd level 19
// RT: data.extent_decode zstd
// RT: data.extent_encode raw
// CHECK-LABEL: func.func @d
// CHECK: llvm.call @store_commit(%{{.*}}, %{{.*}}) : (!llvm.ptr, i64) -> i64
// LZ4: the level is a constant argument, 1 unless given.
// CHECK: %[[L1:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: llvm.call @lz4_encode(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[L1]]) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
// CHECK: %[[L9:.*]] = llvm.mlir.constant(9 : i64) : i64
// CHECK: llvm.call @lz4_encode(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[L9]])
// CHECK: llvm.call @lz4_decode(
// Zstandard: the level is a constant argument, 3 unless given.
// CHECK: %[[L3:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK: llvm.call @zstd_encode(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[L3]]) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
// CHECK: %[[L19:.*]] = llvm.mlir.constant(19 : i64) : i64
// CHECK: llvm.call @zstd_encode(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[L19]])
// CHECK: llvm.call @zstd_decode(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
// Raw: copy when it fits, -1 otherwise.
// CHECK: %[[FITS:.*]] = llvm.icmp "ule" %[[LEN:.*]], %[[CAP:.*]] : i64
// CHECK: %[[N:.*]] = llvm.select %[[FITS]], %[[LEN]], %{{.*}} : i1, i64
// CHECK: "llvm.intr.memcpy"(%{{.*}}, %{{.*}}, %[[N]]) <{isVolatile = false}>
// CHECK: llvm.select %[[FITS]], %[[LEN]], %{{.*}} : i1, i64
// CHECK: llvm.icmp "ule"
// CHECK: "llvm.intr.memcpy"
func.func @d(%s: !llvm.ptr, %r: !llvm.ptr, %n: i64, %cap: i64) -> i64 {
  %st = data.cow_commit %s, %n
  %a = data.extent_encode lz4 %s, %cap, %r, %n
  %a9 = data.extent_encode lz4 level 9 %s, %cap, %r, %n
  %b = data.extent_decode lz4 %s, %cap, %r, %n
  %c = data.extent_encode zstd %s, %cap, %r, %n
  %c2 = data.extent_encode zstd level 19 %s, %cap, %r, %n
  %d = data.extent_decode zstd %s, %cap, %r, %n
  %e = data.extent_encode raw %s, %cap, %r, %n
  %f = data.extent_decode raw %s, %cap, %r, %n
  return %a : i64
}
