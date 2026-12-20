// RUN: r0-opt %s --ring0-specialize --split-input-file --verify-diagnostics

// expected-error@+1 {{a function with `ring0.static` arguments must be a private definition}}
func.func @public(%v: i64, %m: i64 {ring0.static}) -> i64 {
  return %v : i64
}

// -----

// expected-error@+1 {{static argument #0 is not an integer}}
func.func private @float(%m: f32 {ring0.static}) {
  return
}

// -----

func.func private @k(%v: i64, %m: i64 {ring0.static}) -> i64 {
  return %v : i64
}

func.func @dynamic(%v: i64) -> i64 {
  // expected-error@+1 {{static argument #1 of @k is not a compile-time integer constant}}
  %r = func.call @k(%v, %v) : (i64, i64) -> i64
  return %r : i64
}

// -----

func.func private @k(%v: i64, %m: i64 {ring0.static}) -> i64 {
  return %v : i64
}

func.func @address() -> i64 {
  // expected-error@+1 {{only func.call may use @k, which has static arguments}}
  %f = func.constant @k : (i64, i64) -> i64
  %c = arith.constant 0 : i64
  return %c : i64
}
