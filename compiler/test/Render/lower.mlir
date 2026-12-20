// RUN: r0-opt %s | r0-opt | FileCheck %s --check-prefix=RT
// RUN: r0-opt %s --ring0-lower-library | FileCheck %s

// RT: render.tile %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} size 64
// CHECK-LABEL: func.func @r
// CHECK: %[[S:.*]] = llvm.mlir.constant(64 : i64)
// CHECK: llvm.call @render_tile(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[S]])
// CHECK: llvm.call @render_blit
func.func @r(%sc: !llvm.ptr, %sf: !llvm.ptr, %x: i64) {
  render.tile %sc, %sf, %x, %x size 64
  render.blit %sf, %sf, %x, %x, %x, %x
  return
}

// Resource uses become dependency edges: read after write, write after
// read; a pass's own uses add none.
// CHECK-LABEL: func.func @uses
// CHECK: llvm.call @rg_dep(%arg0, %arg1, %arg2)
// CHECK: llvm.call @rg_dep(%arg0, %arg2, %arg3)
// CHECK-NOT: rg_dep
// CHECK: return
func.func @uses(%g: !llvm.ptr, %a: i64, %b: i64, %c: i64, %r: !llvm.ptr) -> (i64, i64) {
  %u1 = render.use %g, %a writes %r : !llvm.ptr
  %u2 = render.use %g, %b reads %r : !llvm.ptr
  %u3 = render.use %g, %c writes %r : !llvm.ptr
  %u4 = render.use %g, %c reads %r : !llvm.ptr
  return %u2, %u3 : i64, i64
}

// Present: the flush only when the scanout succeeded.
// CHECK-LABEL: func.func @present
// CHECK: %[[S:.*]] = llvm.call @gpu_surface_scanout(%arg0
// CHECK: llvm.cond_br
// CHECK: llvm.call @gpu_surface_id(%arg0)
// CHECK: llvm.call @gpu_resource_flush(
// CHECK: llvm.call @gpu_status(
func.func @present(%s: !llvm.ptr, %w: i64, %h: i64, %f: i64) -> (i64, i1) {
  %r, %on = render.present %s size %w x %h fence %f
  return %r, %on : i64, i1
}
