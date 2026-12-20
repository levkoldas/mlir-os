// RUN: r0-gen fft 960,64 -o %t && FileCheck %s < %t && r0-opt %t > /dev/null
// RUN: not r0-gen fft 64,14 -o %t.bad 2>&1 | FileCheck --check-prefix=BAD %s
// RUN: not r0-gen fft 64,64 -o %t.dup 2>&1 | FileCheck --check-prefix=DUP %s
// RUN: not ls %t.bad %t.dup
// Plans are sorted by length.  64 = 4 4 4: strides 1, 4, 16 with 16, 4, 1
// columns; its stages hold 16*3 + 4*3 + 1*3 = 63 twiddles, then the real
// split's 33 (k = 0..32), so 960 = 4 4 4 3 5 starts at complex entry 96.
// CHECK: //   N = 64: radix 4 4 4
// CHECK: //   N = 960: radix 4 4 4 3 5
// CHECK: @fft_plan_count(2 : i64)
// CHECK: @fft_plans(dense<[64, 3, 63, 0, 4, 1, 16, 0, 4, 4, 4, 48, 4, 16, 1, 60, 0,
// CHECK-SAME: 960, 5, 1055, 0, 4, 1, 240, 96, 4, 4, 60, 816, 4, 16, 15, 996, 3, 64, 5, 1041, 5, 192, 1, 1051, 0,
// CHECK-SAME: tensor<72xi64>
// Stage 1 of 64, column 0: three unit twiddles (exact), then column 1:
// exp(-2 pi i / 64) = 0.995184719 - 0.0980171412 i.
// CHECK: @fft_tw(dense<[1.000000e+00, 0.000000e+00, 1.000000e+00, 0.000000e+00, 1.000000e+00, 0.000000e+00, 0.995184719, -0.0980171412,
// Radix-3 stage of 960 (n = 15), column 1: exp(-2 pi i / 15) and
// exp(-4 pi i / 15).
// CHECK-SAME: 0.913545429, -0.406736642, 0.669130623, -0.74314481,
// CHECK-SAME: tensor<3072xf32>
// BAD: r0-gen fft: 14 is not an even 2^a 3^b 5^c length
// DUP: r0-gen fft: sizes must be a non-empty list of distinct lengths
