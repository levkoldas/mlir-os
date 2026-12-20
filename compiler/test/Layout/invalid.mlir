// RUN: r0-opt --split-input-file --verify-diagnostics %s
// RUN: r0-opt --split-input-file --verify-diagnostics --ring0-lower-layout="defs=%S/Inputs/defs" %S/Inputs/invalid-uses.mlir
// RUN: not r0-opt --ring0-lower-layout="defs=%S/Inputs/bad-size" %S/Inputs/empty.mlir 2>&1 | FileCheck %s --check-prefix=SIZE
// RUN: not r0-opt --ring0-lower-layout="defs=%S/Inputs/bad-ref" %S/Inputs/empty.mlir 2>&1 | FileCheck %s --check-prefix=REF
// RUN: not r0-opt --ring0-lower-layout="defs=%S/Inputs/cycle" %S/Inputs/empty.mlir 2>&1 | FileCheck %s --check-prefix=CYCLE
// SIZE: computed size 16 differs from expect_size 12
// REF: unknown struct 'missing'
// CYCLE: contains itself

// expected-error @+1 {{align 12 is not a power of two}}
layout.struct @s align 12 {
  layout.field @a : i8
}

// -----

// expected-error @+1 {{repr must be natural, reordered, packed or auto, got 'soa'}}
layout.struct @s repr "soa" {
  layout.field @a : i8
}

// -----

// expected-error @+1 {{repr "auto" may change the size that expect_size pins}}
layout.struct @s repr "auto" expect_size 8 {
  layout.field @a : i64
}

// -----

layout.struct @s {
  // expected-error @+1 {{field type must be i8, i16, i32, i64, f32, f64 or !llvm.ptr, got 'i1'}}
  layout.field @a : i1
}

// -----

layout.struct @s {
  // expected-error @+1 {{count must be positive}}
  layout.field @a : i8 count 0
}

// -----

layout.struct @s {
  // expected-error @+1 {{field type must be i8, i16, i32, i64, f32, f64 or !llvm.ptr, got '!llvm.ptr<256>'}}
  layout.field @a : !llvm.ptr<256>
}
