// RUN: r0-gen mph %S/Inputs/commands.txt -o %t && FileCheck %s < %t && r0-opt %t > /dev/null
// RUN: not r0-gen mph %S/Inputs/commands-dup.txt -o %t.dup 2>&1 | FileCheck %s --check-prefix=DUP
// Inputs/commands.txt: five commands (one function shared by two names).
// The PtrHash tables are the ones a host recomputation gives: 2 buckets
// (lambda = 3, at least 2), 6 slots (alpha = 0.99), split = 0.6 * 2^64,
// mul_lo = floor(1 * 2^64 / split), mul_hi = floor(1 * 2^64 / (2^64 -
// split)); for every name, x = mix64(fnv1a64(name) ^ 0),
// b = x < split ? mulhi(x, 1) : 1 + mulhi(x - split, 2),
// s = mulhi((x << 32) ^ (pilots[b] * 0x517CC1B727220A95), 6),
// v = s < 5 ? s : remap[s - 5] gives net 0, info 1, obj 2, ps2 3 and
// help 4 (net lands in slot 5 and is remapped to the free slot 0), so
// the table is in that order and @sh_cmd_order lists each command's
// table index in file order.
// CHECK: 5 commands, 2 buckets, 6 slots, seed 0
// CHECK: llvm.func @cmd_help(!llvm.ptr) -> i64
// CHECK-NOT: llvm.func @cmd_help(
// CHECK: @sh_cmd_name0("help\00")
// CHECK: @sh_cmd_help0("list \22commands\22\00")
// CHECK-NOT: @sh_usage_help
// CHECK: @sh_usage_obj("usage: obj create <text> | ls\00")
// CHECK: @sh_cmd_help3("network \\ tools\00")
// CHECK-NOT: @sh_usage_net
// CHECK: @sh_usage_ps2("usage: ps2 [n]\00")
// CHECK: @sh_mph_pilots(dense<[1, 0]> : tensor<2xi8>)
// CHECK: @sh_mph_remap(dense<0> : tensor<1xi8>)
// CHECK: @sh_cmd_order(dense<[4, 1, 2, 0, 3]> : tensor<5xi8>)
// CHECK: @sh_mph_seed(0 : i64)
// CHECK: @sh_mph_split(-7378697629483820647 : i64)
// CHECK: @sh_mph_mul_lo(1 : i64)
// CHECK: @sh_mph_mul_hi(2 : i64)
// CHECK: @sh_mph_buckets_lo(1 : i64)
// CHECK: @sh_mph_slots(6 : i64)
// CHECK: @sh_cmd_count(5 : i64)
// CHECK: @sh_cmd_table() {{.*}} : !llvm.array<5 x struct<(ptr, i64, ptr, ptr)>>
// CHECK: llvm.mlir.addressof @sh_cmd_name3
// CHECK: llvm.mlir.addressof @cmd_net
// CHECK: llvm.mlir.addressof @sh_cmd_name1
// CHECK: llvm.mlir.addressof @sh_cmd_name2
// CHECK: llvm.mlir.addressof @sh_cmd_name4
// CHECK: llvm.mlir.addressof @sh_cmd_name0
// CHECK: llvm.mlir.addressof @cmd_help
// DUP: commands-dup.txt:3: duplicate command name
// RUN: not r0-gen mph %S/Inputs/commands-usage-dup.txt -o %t.udup 2>&1 | FileCheck %s --check-prefix=UDUP
// UDUP: commands-usage-dup.txt:3: command names differ only in '-' and '_'
// Usage lines: the synopsis is the HELP text up to ": " when HELP starts
// with the command name (obj, ps2); help and net have no synopsis and no
// usage line.
