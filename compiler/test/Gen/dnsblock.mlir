// RUN: r0-gen dnsblock %S/Inputs/dnsblock.txt -o %t && FileCheck %s < %t && r0-opt %t > /dev/null
// RUN: not r0-gen dnsblock %S/Inputs/dnsblock-dup.txt -o %t.1 2>&1 | FileCheck %s --check-prefix=DUP
// RUN: not r0-gen dnsblock %S/Inputs/dnsblock-upper.txt -o %t.2 2>&1 | FileCheck %s --check-prefix=UPPER
// RUN: not r0-gen dnsblock %S/Inputs/dnsblock-ip.txt -o %t.3 2>&1 | FileCheck %s --check-prefix=IP
// RUN: not r0-gen dnsblock %S/Inputs/dnsblock-tld.txt -o %t.4 2>&1 | FileCheck %s --check-prefix=TLD
// RUN: not r0-gen dnsblock %S/Inputs/dnsblock-hyphen.txt -o %t.5 2>&1 | FileCheck %s --check-prefix=HYPHEN
// Inputs/dnsblock.txt: three names.  The keys are the ones a host
// recomputation (Python) gives: fnv1a64 of each name reversed, as
// unsigned: evil.example 646502917468206507, x-y.net
// 10654970029237178896, a.b.c.test 11979613301094091335 (printed as
// signed i64), in that ascending order, emitted in Eytzinger order
// (x-y.net at the root, node 1; evil.example node 2; a.b.c.test node 3)
// after the unused slot 0; the names follow the same order.
// A host Xor8 recomputation with the guest's seed/slot/fingerprint rules
// finds all three keys in the emitted fingerprints.
// CHECK: 3 names, Xor8 block 12, seed 6238072747940578789
// CHECK: @dns_block_count(3 : i64)
// CHECK: @dns_block_key(dense<[0, -7791774044472372720, 646502917468206507, -6467130772615460281]> : tensor<4xi64>)
// CHECK: @dns_block_off(dense<[0, 7, 19, 29]> : tensor<4xi32>)
// CHECK: @dns_block_names("x-y.netevil.examplea.b.c.test")
// CHECK: @dns_block_fp(dense<[{{.*}}]> : tensor<36xi8>)
// CHECK: llvm.mlir.global external constant @dns_block_filter() {{.*}}alignment = 8 : i64} : !llvm.struct<(i64, i64, ptr)>
// CHECK: llvm.mlir.constant(6238072747940578789 : i64)
// CHECK: llvm.mlir.constant(12 : i64)
// CHECK: llvm.mlir.addressof @dns_block_fp
// DUP: dnsblock-dup.txt:3: duplicate of line 1
// UPPER: dnsblock-upper.txt:1: not lower-case LDH
// IP: dnsblock-ip.txt:2: numeric top label (address literal)
// TLD: dnsblock-tld.txt:1: fewer than two labels
// HYPHEN: dnsblock-hyphen.txt:1: label starts or ends with '-'
