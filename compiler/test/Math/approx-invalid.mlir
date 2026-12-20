// RUN: r0-opt %s -split-input-file -verify-diagnostics

func.func @zero_ulp(%x: f32) -> f32 {
  // expected-error@+1 {{attribute 'ulp' failed to satisfy constraint: 32-bit signless integer attribute whose value is positive}}
  %r = approx.log2 %x ulp 0 : f32
  return %r : f32
}

// -----

func.func @no_bound(%x: f32) -> f32 {
  // expected-error@+1 {{bound must be in (0, 2^28 pi/2]}}
  %r = approx.sin %x ulp 4 bound 0.0 : f32
  return %r : f32
}

// -----

// Beyond 2^28 pi/2 the two-part f64 reduction is no longer exact.
func.func @huge_bound(%x: f32) -> f32 {
  // expected-error@+1 {{bound must be in (0, 2^28 pi/2]}}
  %r = approx.cos %x ulp 4 bound 1.0e9 : f32
  return %r : f32
}

// -----

// f64 has the math dialect's < 1 ulp lowerings; approx is f32 only.
func.func @f64(%x: f64) -> f64 {
  // expected-error@+1 {{op operand #0 must be 32-bit float or vector of 32-bit float values, but got 'f64'}}
  %r = approx.log2 %x ulp 4 : f64
  return %r : f64
}
