// RUN: yaml2obj %S/Inputs/ksyms.yaml -o %t.elf
// RUN: r0-gen ksyms %t.elf --capacity 88 -o %t.bin
// RUN: od -An -v -tx1 -w8 %t.bin | FileCheck %s
// RUN: not r0-gen ksyms %t.elf --capacity 80 -o %t.small 2>&1 | FileCheck %s --check-prefix=SMALL
// RUN: r0-gen ksyms --reserve 64 -o %t.res && FileCheck %s --check-prefix=RES < %t.res && r0-opt %t.res > /dev/null
// RUN: mlir-translate --mlir-to-llvmir %t.res | FileCheck %s --check-prefix=LL
// RUN: not r0-gen ksyms --reserve 12 -o %t.odd 2>&1 | FileCheck %s --check-prefix=ODD
// RUN: not r0-gen ksyms %S/Inputs/ksyms.yaml --capacity 88 -o %t.bad 2>&1 | FileCheck %s --check-prefix=BAD
// Inputs/ksyms.yaml: text symbols alpha, beta, zeta (FUNC) and r0_isr_14,
// aaa_label (NOTYPE labels; aaa_label shares zeta's address, where the
// function wins); a data object, a data label, an absolute and an
// undefined symbol, none of them in the table.  The table: the count 4,
// the addresses sorted, the name offsets 0, 6, 11, 16, the names
// NUL-separated (82 bytes), zero-padded to the 88-byte capacity.
// CHECK:      04 00 00 00 00 00 00 00
// CHECK-NEXT: 00 00 20 00 00 00 00 00
// CHECK-NEXT: 10 00 20 00 00 00 00 00
// CHECK-NEXT: 40 00 20 00 00 00 00 00
// CHECK-NEXT: 80 00 20 00 00 00 00 00
// CHECK-NEXT: 00 00 00 00 06 00 00 00
// CHECK-NEXT: 0b 00 00 00 10 00 00 00
// CHECK-NEXT: 61 6c 70 68 61 00 62 65
// CHECK-NEXT: 74 61 00 7a 65 74 61 00
// CHECK-NEXT: 72 30 5f 69 73 72 5f 31
// CHECK-NEXT: 34 00 00 00 00 00 00 00
// CHECK-NOT: {{.}}
// SMALL: r0-gen ksyms: {{.*}}: the table (82 bytes, 4 symbols) exceeds the reservation of 80 bytes
// RES: 64-byte zero-filled kernel symbol table reservation
// RES: llvm.mlir.global external constant @ksyms(dense<0> : tensor<64xi8>) {{{.*}}alignment = 8 : i64, section = ".ksyms"}
// LL: @ksyms = constant [64 x i8] zeroinitializer, section ".ksyms", align 8
// ODD: r0-gen ksyms: --reserve 12: need a nonzero multiple of 8 bytes
// BAD: r0-gen ksyms: {{.*}}ksyms.yaml: The file was not recognized as a valid object file
