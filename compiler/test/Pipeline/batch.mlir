// r0-lower lowers several guest modules in one process: per module the
// guest pipeline (the same output as r0-opt --ring0-guest-lowering), the
// LLVM IR named after the path relative to --root, and the ThinLTO bitcode
// `opt -passes='thinlto-pre-link<O2>' --thinlto-bc` makes of that IR.
// RUN: rm -rf %t && mkdir -p %t/root/a %t/cache
// RUN: cp %s %t/root/a/one.mlir && cp %S/Inputs/batch-two.mlir %t/root/two.mlir
// RUN: r0-lower --obj %t/obj --root %t/root --defs %S/Inputs/layout --cache %t/cache -j 4 %t/root/a/one.mlir %t/root/two.mlir
// RUN: r0-opt %t/root/a/one.mlir --ring0-guest-lowering="defs=%S/Inputs/layout" -o %t/one.ref.mlir
// RUN: cmp %t/one.ref.mlir %t/obj/a_one.mlir
// RUN: FileCheck %s --check-prefix=LL < %t/obj/a_one.ll
// RUN: opt -passes='thinlto-pre-link<O2>' --thinlto-bc %t/obj/a_one.ll -o %t/one.ref.bc
// RUN: cmp %t/one.ref.bc %t/obj/a_one.bc
// RUN: FileCheck %s --check-prefix=TWO < %t/obj/two.ll
// LL: ; ModuleID = 'a/one.mlir'
// LL: source_filename = "a/one.mlir"
// LL: define i64 @one_b(ptr {{.*}})
// TWO: source_filename = "two.mlir"
// TWO: define i64 @two(i64 {{.*}})
//
// A second run hits the cache: the outputs are hard links to the entries
// (obj, cache and obj2: three names) with the same bytes.
// RUN: r0-lower --obj %t/obj2 --root %t/root --defs %S/Inputs/layout --cache %t/cache %t/root/a/one.mlir %t/root/two.mlir
// RUN: cmp %t/obj/a_one.bc %t/obj2/a_one.bc
// RUN: find %t/obj2 -name a_one.bc -links 3 | FileCheck %s --check-prefix=HIT
// HIT: a_one.bc
//
// A module that fails is reported, the others are still lowered.
// RUN: cp %S/Inputs/batch-bad.mlir %t/root/bad.mlir
// RUN: not r0-lower --obj %t/obj3 --root %t/root --defs %S/Inputs/layout %t/root/bad.mlir %t/root/two.mlir 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: test -s %t/obj3/two.bc
// RUN: not test -e %t/obj3/bad.bc
// BAD: struct 'rec' has no field 'nope'
// BAD: r0-lower: 1 of 2 modules failed
module {
  func.func @one_b(%p: !llvm.ptr) -> i64 {
    %b = layout.load %p, @rec::@b : !llvm.ptr -> i64
    return %b : i64
  }
}
