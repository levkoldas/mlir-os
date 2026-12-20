// RUN: r0-opt %s | r0-opt | FileCheck %s --check-prefix=RT
// RUN: r0-opt %s --ring0-lower-library | FileCheck %s

// RT: data.edit
// RT: data.view_delta %{{.*}}, %{{.*}} to %{{.*}} into %{{.*}}, %{{.*}} max %{{.*}}
// RT: data.encoded_match attr_blob
// CHECK-LABEL: func.func @store
// CHECK: llvm.call @bpt_put_batch(%arg1, %arg2, %arg3)
// CHECK: llvm.call @store_checkpoint(%arg0)
// CHECK: llvm.call @store_sync(%arg0)
// CHECK: llvm.call @view_by_time(%arg0, %arg3, %arg3, %arg1, %arg2, %arg3)
// The encoded-access interface names the evaluator: <encoding>_match.
// CHECK: llvm.call @attr_blob_match(%arg1, %arg3, %arg3, %arg2, %arg2, %arg1)
func.func @store(%s: !llvm.ptr, %t: !llvm.ptr, %r: !llvm.ptr, %n: i64) -> (i64, i64, i64, i64, i64) {
  %a = data.edit %t, %r, %n
  %b = data.publish %s
  %c = data.durable %s
  %d = data.view_delta %s, %n to %n into %t, %r max %n
  %e = data.encoded_match attr_blob %t, %n key %n in %r, %r into %t
  return %a, %b, %c, %d, %e : i64, i64, i64, i64, i64
}
