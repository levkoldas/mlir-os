// RUN: r0-opt %s --ring0-lower-math -verify-diagnostics

// Only scalars and 1-D vectors of f64 have the f64 expansions; libm is
// never called.
func.func @mat_exp(%v: vector<2x2xf64>) -> vector<2x2xf64> {
  // expected-error@+1 {{math.exp has no libm-free lowering for this type}}
  %r = math.exp %v : vector<2x2xf64>
  return %r : vector<2x2xf64>
}
