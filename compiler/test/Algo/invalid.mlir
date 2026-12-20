// RUN: r0-opt %s -split-input-file -verify-diagnostics

// CRC variants are the library's: CRC-32/IEEE and CRC-32C.
func.func @bad(%p: !llvm.ptr, %n: i64, %s: i32) -> i32 {
  // expected-error@+1 {{enum values for attribute 'kind' [crc32, crc32c]}}
  %c = algo.crc mpeg %s, %p, %n
  return %c : i32
}
