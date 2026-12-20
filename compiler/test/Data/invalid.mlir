// RUN: r0-opt %s -split-input-file -verify-diagnostics

// Codecs are the store's extent codecs: raw, LZ4 and Zstandard.
func.func @codec(%p: !llvm.ptr, %n: i64) -> i64 {
  // expected-error@+1 {{enum values for attribute 'codec' [raw, lz4, zstd]}}
  %c = data.extent_encode deflate %p, %n, %p, %n
  return %c : i64
}

// -----

// A level selects an LZ4 or Zstandard level; raw has none.
func.func @level_codec(%p: !llvm.ptr, %n: i64) -> i64 {
  // expected-error@+1 {{'level' is only valid with the lz4 and zstd codecs}}
  %c = data.extent_encode raw level 3 %p, %n, %p, %n
  return %c : i64
}

// -----

// LZ4 levels are 1..9.
func.func @level_lz4(%p: !llvm.ptr, %n: i64) -> i64 {
  // expected-error@+1 {{lz4 levels are 1..9}}
  %c = data.extent_encode lz4 level 10 %p, %n, %p, %n
  return %c : i64
}

// -----

// Zstandard levels are 1..22.
func.func @level_range(%p: !llvm.ptr, %n: i64) -> i64 {
  // expected-error@+1 {{attribute 'level' failed to satisfy constraint}}
  %c = data.extent_encode zstd level 23 %p, %n, %p, %n
  return %c : i64
}

// -----

func.func @delta(%s: !llvm.ptr, %p: !llvm.ptr) -> i64 {
  %c0 = arith.constant 0 : i64
  %c5 = arith.constant 5 : i64
  // expected-error@+1 {{empty time range}}
  %n = data.view_delta %s, %c5 to %c0 into %p, %p max %c5
  return %n : i64
}
