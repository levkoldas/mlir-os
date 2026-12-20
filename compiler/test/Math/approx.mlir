// approx ops lower to the shortest table polynomial meeting their contract
// (ApproxTables.inc); the Horner chain's length shows the choice.
// RUN: r0-opt %s --ring0-lower-math | FileCheck %s
// RUN: r0-opt %s --ring0-lower-math --convert-scf-to-cf --convert-math-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | llc -O2 -mtriple=x86_64-unknown-none | FileCheck %s --check-prefix=ASM

// No libm or other call survives.
// ASM-NOT: call

// |x| <= pi/4 within 1 ulp: the 3-term sine kernel (0.79 ulp), no
// reduction: r + (r t) P(t), 2 Horner adds + 1.
// CHECK-LABEL: func.func @sin_kernel
// CHECK-NOT: arith.extf
// CHECK-COUNT-3: arith.addf
// CHECK-NOT: arith.addf
// CHECK: return
func.func @sin_kernel(%x: f32) -> f32 {
  %r = approx.sin %x ulp 1 bound 0.785398185 : f32
  return %r : f32
}

// Within 30 ulp the 2-term kernel (25.1 ulp) does.
// CHECK-LABEL: func.func @sin_coarse
// CHECK-COUNT-2: arith.addf
// CHECK-NOT: arith.addf
// CHECK: return
func.func @sin_coarse(%x: f32) -> f32 {
  %r = approx.sin %x ulp 30 bound 0.5 : f32
  return %r : f32
}

// |x| <= 2 pi: f64 reduction (rint by the 1.5 * 2^52 shift, quadrant from
// its low bits), both 3-term kernels and the quadrant select.
// CHECK-LABEL: func.func @sin_reduced
// CHECK: arith.constant 0x4338000000000000 : f64
// CHECK: arith.extf %{{.*}} : f32 to f64
// CHECK: arith.truncf %{{.*}} : f64 to f32
// CHECK: arith.bitcast %{{.*}} : f64 to i64
// CHECK: arith.andi
// CHECK-COUNT-3: arith.select
// CHECK: return
func.func @sin_reduced(%x: f32) -> f32 {
  %r = approx.sin %x ulp 4 bound 6.28318548 : f32
  return %r : f32
}

// Vectors keep their shape throughout.
// CHECK-LABEL: func.func @cos_vector
// CHECK: arith.extf %{{.*}} : vector<8xf32> to vector<8xf64>
// CHECK: arith.truncf %{{.*}} : vector<8xf64> to vector<8xf32>
// CHECK: return %{{.*}} : vector<8xf32>
func.func @cos_vector(%x: vector<8xf32>) -> vector<8xf32> {
  %r = approx.cos %x ulp 3 bound 6.28318548 : vector<8xf32>
  return %r : vector<8xf32>
}

// log2 within 8 ulp: 8 terms (4.9 ulp): 7 Horner adds, k + f P(f), x + x.
// CHECK-LABEL: func.func @log2_meter
// CHECK: arith.shrsi
// CHECK-COUNT-9: arith.addf
// CHECK-NOT: arith.addf
// CHECK: return
func.func @log2_meter(%x: f32) -> f32 {
  %r = approx.log2 %x ulp 8 : f32
  return %r : f32
}

// Within 2 ulp: 10 terms (1.8 ulp).
// CHECK-LABEL: func.func @log2_tight
// CHECK-COUNT-11: arith.addf
// CHECK-NOT: arith.addf
// CHECK: return
func.func @log2_tight(%x: f32) -> f32 {
  %r = approx.log2 %x ulp 2 : f32
  return %r : f32
}
