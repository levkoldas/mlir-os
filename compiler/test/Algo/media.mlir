// RUN: r0-opt %s -split-input-file -verify-diagnostics | FileCheck %s --check-prefix=RT
// RUN: r0-opt %s -split-input-file -verify-diagnostics --ring0-lower-library | FileCheck %s

// Media kernel ops: block transform, colour conversion, swizzle and the
// JPEG block entropy decoder, each lowered to its single guest
// implementation.

// RT-LABEL: func.func @kernels
// RT: algo.block_transform idct8x8_islow %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}
// RT: algo.color_convert ycc_to_rgb %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}
// RT: algo.swizzle rgba_to_bgra %{{.*}}, %{{.*}}, %{{.*}}
// RT: algo.huffman_decode jpeg_block %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}
// CHECK-LABEL: func.func @kernels
// CHECK: llvm.call @idct8x8_islow(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
// CHECK: llvm.call @ycc_to_rgb_row(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
// CHECK: llvm.call @swizzle_rgba_to_bgra(%{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i64) -> ()
// CHECK: %[[S:.*]] = llvm.call @jpeg_huff_block(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
// CHECK: return %[[S]] : i64
// CHECK-NOT: algo.
func.func @kernels(%a: !llvm.ptr, %b: !llvm.ptr, %c: !llvm.ptr, %d: !llvm.ptr, %n: i64) -> i64 {
  %s8 = arith.constant 8 : i64
  algo.block_transform idct8x8_islow %a, %b, %c, %s8
  algo.color_convert ycc_to_rgb %a, %b, %c, %d, %n
  algo.swizzle rgba_to_bgra %a, %a, %n
  %st = algo.huffman_decode jpeg_block %a, %b, %c, %d
  return %st : i64
}

// -----

// Inside the defining module the lowering calls the func.func directly.
// CHECK-LABEL: func.func @jpeg_huff_block
// CHECK-LABEL: func.func @user
// CHECK: call @jpeg_huff_block(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
func.func @jpeg_huff_block(%r: !llvm.ptr, %dc: !llvm.ptr, %ac: !llvm.ptr, %blk: !llvm.ptr) -> i64 {
  %z = arith.constant 0 : i64
  return %z : i64
}
func.func @user(%r: !llvm.ptr, %dc: !llvm.ptr, %ac: !llvm.ptr, %blk: !llvm.ptr) -> i64 {
  %s = algo.huffman_decode jpeg_block %r, %dc, %ac, %blk
  return %s : i64
}

// -----

func.func @short_stride(%a: !llvm.ptr) {
  %s = arith.constant 4 : i64
  // expected-error@+1 {{stride must be at least 8 bytes}}
  algo.block_transform idct8x8_islow %a, %a, %a, %s
  return
}

// -----

func.func @negative_pixels(%a: !llvm.ptr) {
  %n = arith.constant -1 : i64
  // expected-error@+1 {{pixel count must not be negative}}
  algo.color_convert ycc_to_rgb %a, %a, %a, %a, %n
  return
}

// -----

func.func @negative_swizzle(%a: !llvm.ptr) {
  %n = llvm.mlir.constant(-8 : i64) : i64
  // expected-error@+1 {{pixel count must not be negative}}
  algo.swizzle rgba_to_bgra %a, %a, %n
  return
}

// -----

func.func @same_table(%r: !llvm.ptr, %t: !llvm.ptr, %b: !llvm.ptr) -> i64 {
  // expected-error@+1 {{DC and AC tables must be different values}}
  %s = algo.huffman_decode jpeg_block %r, %t, %t, %b
  return %s : i64
}

// -----

// The kinds are the guest library's.
func.func @bad_kind(%a: !llvm.ptr, %n: i64) {
  // expected-error@+1 {{enum values for attribute 'kind' [idct8x8_islow]}}
  algo.block_transform fdct8x8 %a, %a, %a, %n
  return
}
