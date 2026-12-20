// RUN: r0-opt %s | r0-opt | FileCheck %s --check-prefix=RT
// RUN: r0-opt %s --ring0-lower-library | FileCheck %s

// RT: io.device_fence store_load coherent
// RT: io.dma_map_sg %{{.*}}, %{{.*}} to_device %{{.*}} from_device %{{.*}} into %{{.*}}
// RT: io.submit %{{.*}}, %{{.*}} out %{{.*}} in %{{.*}} token %{{.*}} notify

// Device ordering picks the x86 sequence per domain: store-load is the
// one MFENCE (seq_cst fence), coherent store-store a compiler-only
// release fence, write-combining and persistence an SFENCE.
// CHECK-LABEL: func.func @fences
// CHECK-NEXT: llvm.fence seq_cst
// CHECK-NEXT: llvm.fence release
// CHECK-NEXT: llvm.fence acquire
// CHECK-NEXT: llvm.call_intrinsic "llvm.x86.sse.sfence"
// CHECK-NEXT: llvm.fence release
// CHECK-NEXT: llvm.call_intrinsic "llvm.x86.sse.sfence"
// CHECK-NEXT: llvm.fence release
// CHECK-NEXT: return
func.func @fences() {
  io.device_fence store_load coherent
  io.device_fence store_store uncached
  io.device_fence load_load coherent
  io.device_fence store_store write_combining
  io.device_fence store_store persistent
  return
}

// The direction split becomes dma_map_sg's (n, n_out); submit with notify
// kicks only a posted request.
// CHECK-LABEL: func.func @requests
// CHECK: %[[N:.*]] = llvm.add %arg2, %arg3
// CHECK: llvm.call @dma_map_sg(%arg0, %arg1, %[[N]], %arg2, %arg4)
// CHECK: llvm.call @dma_map_sg(%arg0, %arg1, %arg2, %arg2, %arg4)
// CHECK: %[[S:.*]] = llvm.call @vq_submit(%arg5, %arg1, %arg2, %arg3, %arg6)
// CHECK: llvm.icmp "eq" %[[S]]
// CHECK: llvm.cond_br
// CHECK: llvm.call @vq_kick(%arg5)
// CHECK: llvm.call @vq_kick(%arg5)
// CHECK: llvm.call @vq_waiter_complete(%arg7, %[[S]])
func.func @requests(%d: !llvm.ptr, %sg: !llvm.ptr, %n: i64, %m: i64, %out: !llvm.ptr, %q: !llvm.ptr, %tok: i64, %w: !llvm.ptr) -> (i64, i64, i64) {
  %s = io.dma_map_sg %d, %sg to_device %n from_device %m into %out
  %s2 = io.dma_map_sg %d, %sg to_device %n into %out
  %t = io.submit %q, %sg out %n in %m token %tok notify
  io.notify %q
  io.complete %w, %t
  return %s, %s2, %t : i64, i64, i64
}
