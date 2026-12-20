// RUN: r0-opt --ring0-lower-layout="defs=%S/Inputs/defs" %s | FileCheck %s

// CHECK-LABEL: func.func @offsets
func.func @offsets() -> (i64, i64, i64, i64, i64, i64, i64) {
  // CHECK-DAG: llvm.mlir.constant(32 : i64)
  // CHECK-DAG: llvm.mlir.constant(128 : i64)
  // CHECK-DAG: llvm.mlir.constant(20 : i64)
  // CHECK-DAG: llvm.mlir.constant(40 : i64)
  // CHECK-DAG: llvm.mlir.constant(104 : i64)
  // CHECK-DAG: llvm.mlir.constant(112 : i64)
  // CHECK-DAG: llvm.mlir.constant(3 : i64)
  %a = layout.size @inner
  %b = layout.size @outer
  %c = layout.offset @inner::@h
  %d = layout.offset @outer::@arr
  %e = layout.offset @outer::@p
  %f = layout.offset @outer::@f
  %g = layout.constant @N
  return %a, %b, %c, %d, %e, %f, %g : i64, i64, i64, i64, i64, i64, i64
}

// CHECK-LABEL: func.func @access
func.func @access(%p: !llvm.ptr, %i: i64, %x: i16) -> (i64, !llvm.ptr) {
  // Nested struct field address: outer.in at 8.
  // CHECK: %[[IN:.*]] = llvm.getelementptr inbounds %arg0[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %in = layout.addr %p, @outer::@in : !llvm.ptr
  // inner.v at 8, natural alignment 8, atomic.
  // CHECK: %[[VP:.*]] = llvm.getelementptr inbounds %[[IN]][8] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK: llvm.load %[[VP]] atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
  %v = layout.load %in, @inner::@v atomic acquire : !llvm.ptr -> i64
  // Array of structs: outer.arr[i] stride 32.
  // CHECK: %[[A0:.*]] = llvm.getelementptr inbounds %arg0[40] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK: llvm.getelementptr %[[A0]][%arg1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<32 x i8>
  %ai = layout.addr %p, @outer::@arr[%i] : !llvm.ptr
  // Scalar array element: inner.h[i] is i16 at 20, alignment 2.
  // CHECK: %[[H0:.*]] = llvm.getelementptr inbounds %{{.*}}[20] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK: %[[HI:.*]] = llvm.getelementptr %[[H0]][%arg1] : (!llvm.ptr, i64) -> !llvm.ptr, i16
  // CHECK: llvm.store %arg2, %[[HI]] {alignment = 2 : i64} : i16, !llvm.ptr
  layout.store %x, %ai, @inner::@h[%i] : i16, !llvm.ptr
  // Field at offset 0: no GEP.
  // CHECK: llvm.load %arg0 {alignment = 1 : i64} : !llvm.ptr -> i8
  %t = layout.load %p, @inner::@tag : !llvm.ptr -> i8
  // CHECK-NOT: layout.
  return %v, %ai : i64, !llvm.ptr
}

// gs-relative (address space 256) pointers keep their address space.
// CHECK-LABEL: func.func @addrspace
func.func @addrspace(%g: !llvm.ptr<256>) -> !llvm.ptr {
  // CHECK: llvm.getelementptr inbounds %arg0[104] : (!llvm.ptr<256>) -> !llvm.ptr<256>, i8
  // CHECK: llvm.load %{{.*}} {alignment = 8 : i64} : !llvm.ptr<256> -> !llvm.ptr
  %p = layout.load %g, @outer::@p : !llvm.ptr<256> -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @view
func.func @view(%p: !llvm.ptr, %r: i64, %c: i64) -> memref<?x?xf32, strided<[?, 1]>> {
  // CHECK: %[[D0:.*]] = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
  // CHECK: llvm.insertvalue %arg0, %[[D0]][0]
  // CHECK: llvm.insertvalue %arg0, %{{.*}}[1]
  // CHECK: llvm.insertvalue %arg1, %{{.*}}[3, 0]
  // CHECK: llvm.insertvalue %arg2, %{{.*}}[3, 1]
  // CHECK: llvm.insertvalue %arg2, %{{.*}}[4, 0]
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} to memref<?x?xf32, strided<[?, 1]>>
  %one = arith.constant 1 : i64
  %m = layout.view %p sizes(%r, %c) strides(%c, %one) : memref<?x?xf32, strided<[?, 1]>>
  return %m : memref<?x?xf32, strided<[?, 1]>>
}

llvm.mlir.global internal @exact(dense<0> : tensor<4xi64>) : !llvm.array<4 x i64>
llvm.mlir.global external @decl() : i8
llvm.mlir.global internal @slot() : !llvm.ptr {
  %p = llvm.mlir.zero : !llvm.ptr
  llvm.return %p : !llvm.ptr
}
func.func private @read_slot() -> !llvm.ptr {
  %slot = llvm.mlir.addressof @slot : !llvm.ptr
  %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @backings
// CHECK: llvm.load
// CHECK: llvm.load
// CHECK: llvm.load
// CHECK: return
func.func @backings() -> (i8, i8, i8) {
  %a = llvm.mlir.addressof @exact : !llvm.ptr
  %b = llvm.mlir.addressof @decl : !llvm.ptr
  %c = func.call @read_slot() : () -> !llvm.ptr
  %x = layout.load %a, @inner::@tag : !llvm.ptr -> i8
  %y = layout.load %b, @inner::@tag : !llvm.ptr -> i8
  %z = layout.load %c, @inner::@tag : !llvm.ptr -> i8
  return %x, %y, %z : i8, i8, i8
}
