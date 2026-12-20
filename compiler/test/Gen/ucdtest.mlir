// ucdtest: break suites (marks between code points; 1 = ÷ before each
// code point and at the end) and the BidiCharacterTest fields.
// RUN: r0-gen ucdtest %S/Inputs/ucd -o %t.t && FileCheck %s --check-prefix=TEST < %t.t && r0-opt %t.t > /dev/null
// TEST: cases gb 2 wb 1 lb 2 bidi 2 nf 4.
// TEST: @ucdt_gb_count(2 : i64)
// TEST: @ucdt_gb_off(dense<[0, 2, 4]> : tensor<3xi32>)
// TEST: @ucdt_gb_cp(dense<[32, 32, 65, 776]> : tensor<4xi32>)
// TEST: @ucdt_gb_brk(dense<[1, 1, 1, 1, 0, 1]> : tensor<6xi8>)
// TEST: @ucdt_lb_brk(dense<[0, 0, 1, 0, 1, 1]> : tensor<6xi8>)
// TEST: @ucdt_bidi_cp(dense<[1488, 8234, 97, 97, 98]> : tensor<5xi32>)
// TEST: @ucdt_bidi_dir(dense<[-1, 0]> : tensor<2xi8>)
// TEST: @ucdt_bidi_para(dense<[1, 0]> : tensor<2xi8>)
// TEST: @ucdt_bidi_lev(dense<[1, -1, 2, 0, 0]> : tensor<5xi8>)
// TEST: @ucdt_bidi_ordoff(dense<[0, 2, 4]> : tensor<3xi32>)
// TEST: @ucdt_bidi_ord(dense<[2, 0, 0, 1]> : tensor<4xi32>)
// NormalizationTest: five columns per case; Part 1 sources, distinct and
// sorted, are U+00C0 and U+1E69.
// TEST: @ucdt_nf_count(4 : i64)
// TEST: @ucdt_nf_off(dense<[0, 1, 2, 5, 6, 9, 10, 11, 13, 14, 16, 17, 18, 21, 22, 25, 26, 27, 29, 30, 32]> : tensor<21xi32>)
// TEST: @ucdt_nf_part1(dense<[192, 7785]> : tensor<2xi32>)
// TEST: @ucdt_nf_part1_count(2 : i64)
