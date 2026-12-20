// RUN: r0-opt %s --ring0-lower-math | FileCheck %s
// RUN: r0-opt %s --ring0-lower-math --convert-scf-to-cf --convert-math-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | llc -O2 -mtriple=x86_64-unknown-none | FileCheck %s --check-prefix=ASM

// No libm reference survives code generation.
// ASM-NOT: call
// ASM-NOT: jmp{{.*}}{{exp|log|sin|cos|tanh|pow|floor|fma}}

// CHECK: llvm.mlir.global internal constant @__ring0_two_over_pi(dense<[0, -6703182060581546711,
// CHECK-LABEL: func.func @f64_exp
// CHECK-NOT: math.exp
// CHECK: arith.fptosi
// CHECK: arith.divf
func.func @f64_exp(%x: f64) -> f64 {
  %r = math.exp %x : f64
  return %r : f64
}
// Vector f64: the scalar expansion on whole vectors (same constants).
// CHECK-LABEL: func.func @v_exp
// CHECK-NOT: math.exp
// CHECK: arith.fptosi {{.*}} : vector<4xf64> to vector<4xi64>
// CHECK: arith.divf {{.*}} : vector<4xf64>
func.func @v_exp(%x: vector<4xf64>) -> vector<4xf64> {
  %r = math.exp %x : vector<4xf64>
  return %r : vector<4xf64>
}
// CHECK-LABEL: func.func @v_log
// CHECK-NOT: math.log
// CHECK: arith.bitcast {{.*}} : vector<2xf64> to vector<2xi64>
func.func @v_log(%x: vector<2xf64>) -> vector<2xf64> {
  %r = math.log %x : vector<2xf64>
  return %r : vector<2xf64>
}
// sin on vectors: lane by lane.
// CHECK-LABEL: func.func @v_sin
// CHECK-NOT: math.sin
// CHECK-COUNT-2: llvm.extractelement
func.func @v_sin(%x: vector<2xf64>) -> vector<2xf64> {
  %r = math.sin %x : vector<2xf64>
  return %r : vector<2xf64>
}
// fastmath<afn>: the division-free approximations.
// CHECK-LABEL: func.func @fast_log2
// CHECK-NOT: math.log2
// CHECK-NOT: arith.divf
// CHECK: return
func.func @fast_log2(%x: vector<4xf64>) -> vector<4xf64> {
  %r = math.log2 %x fastmath<afn> : vector<4xf64>
  return %r : vector<4xf64>
}
// CHECK-LABEL: func.func @fast_exp
// CHECK-NOT: math.exp
// CHECK-NOT: arith.divf
// CHECK: return
func.func @fast_exp(%x: f64) -> f64 {
  %r = math.exp %x fastmath<afn> : f64
  return %r : f64
}
// CHECK-LABEL: func.func @f64_exp2
// CHECK-NOT: math.exp2
func.func @f64_exp2(%x: f64) -> f64 {
  %r = math.exp2 %x : f64
  return %r : f64
}
// CHECK-LABEL: func.func @f64_log
// CHECK-NOT: math.log
// CHECK: arith.bitcast
func.func @f64_log(%x: f64) -> f64 {
  %r = math.log %x : f64
  return %r : f64
}
// CHECK-LABEL: func.func @f64_log2
// CHECK-NOT: math.log2
func.func @f64_log2(%x: f64) -> f64 {
  %r = math.log2 %x : f64
  return %r : f64
}
// Large arguments take the Payne-Hanek branch: four table words and two
// 64x64->128 products.
// CHECK-LABEL: func.func @f64_sin
// CHECK: llvm.mlir.addressof @__ring0_two_over_pi
// CHECK: scf.if
// CHECK-COUNT-4: llvm.load
// CHECK-COUNT-2: arith.mului_extended
// CHECK: math.ctlz
// CHECK-NOT: math.sin
func.func @f64_sin(%x: f64) -> f64 {
  %r = math.sin %x : f64
  return %r : f64
}
// CHECK-LABEL: func.func @f64_cos
// CHECK-NOT: math.cos
func.func @f64_cos(%x: f64) -> f64 {
  %r = math.cos %x : f64
  return %r : f64
}
// tanh's exp is expanded too.
// CHECK-LABEL: func.func @f64_tanh
// CHECK-NOT: math.tanh
// CHECK-NOT: math.exp
func.func @f64_tanh(%x: f64) -> f64 {
  %r = math.tanh %x : f64
  return %r : f64
}
// tan expands to sin/cos, powf to exp/log, all lowered.
// CHECK-LABEL: func.func @f64_derived
// CHECK-NOT: math.{{tan|sin|cos|powf|exp|log}}
// CHECK: return
func.func @f64_derived(%x: f64, %y: f64) -> (f64, f64) {
  %t = math.tan %x : f64
  %p = math.powf %x, %y : f64
  return %t, %p : f64, f64
}
// f32 uses the upstream approximations; their fma becomes fmuladd and their
// floor the integer round trip.
// CHECK-LABEL: func.func @f32_exp
// CHECK-NOT: math.exp
// CHECK-NOT: math.fma
// CHECK-NOT: math.floor
// CHECK: llvm.intr.fmuladd
func.func @f32_exp(%x: f32) -> f32 {
  %r = math.exp %x : f32
  return %r : f32
}
// CHECK-LABEL: func.func @floor_trunc
// CHECK: arith.fptosi %{{.*}} : vector<4xf64> to vector<4xi64>
// CHECK: math.copysign
// CHECK-NOT: math.floor
// CHECK-NOT: math.trunc
func.func @floor_trunc(%v: vector<4xf64>, %x: f32) -> (vector<4xf64>, f32) {
  %f = math.floor %v : vector<4xf64>
  %t = math.trunc %x : f32
  return %f, %t : vector<4xf64>, f32
}
// sqrt and absf lower inline and stay.
// CHECK-LABEL: func.func @inline_ops
// CHECK: math.sqrt
// CHECK: math.absf
func.func @inline_ops(%x: f64) -> f64 {
  %s = math.sqrt %x : f64
  %a = math.absf %s : f64
  return %a : f64
}
