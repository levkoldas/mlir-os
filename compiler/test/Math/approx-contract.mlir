// Contracts tighter than the best table polynomial are lowering errors.
// RUN: r0-opt %s --ring0-lower-math -split-input-file -verify-diagnostics

// Reduced sin/cos: the kernels must meet ulp - 1 (the reduction's ulp);
// the cosine kernel's best is 2, so 3 is the tightest.
func.func @sin_reduced(%x: f32) -> f32 {
  // expected-error@+1 {{no polynomial meets 2 ulp (1 ulp goes to the reduction modulo pi/2); the best reaches 3 ulp}}
  %r = approx.sin %x ulp 2 bound 6.28318548 : f32
  return %r : f32
}

// -----

func.func @cos_kernel(%x: f32) -> f32 {
  // expected-error@+1 {{no polynomial meets 1 ulp; the best reaches 2 ulp}}
  %r = approx.cos %x ulp 1 bound 0.5 : f32
  return %r : f32
}

// -----

func.func @log2(%x: vector<4xf32>) -> vector<4xf32> {
  // expected-error@+1 {{no polynomial meets 1 ulp; the best reaches 2 ulp}}
  %r = approx.log2 %x ulp 1 : vector<4xf32>
  return %r : vector<4xf32>
}
