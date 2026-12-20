// RUN: r0-opt %s --ring0-lower-sync | FileCheck %s
// RUN: r0-opt %s --ring0-lower-sync --mlir-pass-statistics 2>&1 | FileCheck %s --check-prefix=STAT

// STAT: (S) 5 coalesced
// STAT: (S) 5 elided

llvm.mlir.global internal constant @root(0 : i64) {alignment = 8 : i64} : !llvm.ptr
llvm.mlir.global internal @shared(0 : i64) {alignment = 8 : i64} : !llvm.ptr
llvm.func @use(!llvm.ptr)

// A stack slot that only ever holds the address of a global or of another
// stack object names no retirable object: a plain load, and the slot's
// clear goes with it (the fresh record's slot was empty before).
// CHECK-LABEL: func.func @local_slot
// CHECK: %[[R:.*]] = llvm.call @hp_acquire()
// CHECK-NOT: hp_protect
// CHECK: %[[V:.*]] = llvm.load %[[SLOT:.*]] {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK-NOT: hp_clear
// CHECK: llvm.call @hp_release(%[[R]])
func.func @local_slot(%c: i1) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  %other = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  %g = llvm.mlir.addressof @shared : !llvm.ptr
  llvm.store %g, %slot : !llvm.ptr, !llvm.ptr
  %f = llvm.getelementptr %slot[0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
  llvm.store %other, %f : !llvm.ptr, !llvm.ptr
  %r = sync.acquire hazard
  %p = sync.protect hazard %r[%c0], %slot
  sync.clear hazard %r[%c0]
  sync.release hazard %r
  return %p : !llvm.ptr
}

// A link in a constant global never changes, so nothing it names is ever
// unlinked or retired.  The record comes from the caller, so the slot's
// state is unknown and its clear stays.
// CHECK-LABEL: func.func @constant_root
// CHECK: %[[A:.*]] = llvm.mlir.addressof @root
// CHECK-NOT: hp_protect
// CHECK: llvm.load %[[A]] {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @hp_clear
func.func @constant_root(%r: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %a = llvm.mlir.addressof @root : !llvm.ptr
  %p = sync.protect hazard %r[%c0], %a
  sync.clear hazard %r[%c0]
  return %p : !llvm.ptr
}

// The same in a crystal domain: a plain load; the dup stays.
// CHECK-LABEL: func.func @crystal_local
// CHECK-NOT: cr_protect
// CHECK: llvm.load
// CHECK: llvm.call @cr_dup
func.func @crystal_local(%d: !llvm.ptr, %r: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %one = arith.constant 1 : i64
  %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  %z = llvm.mlir.zero : !llvm.ptr
  layout.store %z, %slot, @lfh_node::@next : !llvm.ptr, !llvm.ptr
  %np = layout.addr %slot, @lfh_node::@next : !llvm.ptr
  %p = sync.protect crystal(%d) %r[%c0], %np
  sync.dup crystal(%d) %r[%c0] to [%c1]
  return %p : !llvm.ptr
}

// An escaping slot, a slot holding a pointer of unknown origin and a
// shared global keep their protection.
// CHECK-LABEL: func.func @shared_sources
// CHECK: llvm.call @hp_protect
// CHECK: llvm.call @hp_protect
// CHECK: llvm.call @hp_protect
func.func @shared_sources(%r: !llvm.ptr, %q: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %one = arith.constant 1 : i64
  %esc = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  llvm.call @use(%esc) : (!llvm.ptr) -> ()
  %p0 = sync.protect hazard %r[%c0], %esc
  %held = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  llvm.store %q, %held : !llvm.ptr, !llvm.ptr
  %p1 = sync.protect hazard %r[%c1], %held
  %g = llvm.mlir.addressof @shared : !llvm.ptr
  %p2 = sync.protect hazard %r[%c0], %g
  llvm.call @use(%p0) : (!llvm.ptr) -> ()
  llvm.call @use(%p1) : (!llvm.ptr) -> ()
  return %p2 : !llvm.ptr
}

// The slot was protected before: the elided protection keeps the clear, so
// the slot is empty after it as before.
// CHECK-LABEL: func.func @clear_kept
// CHECK: llvm.call @hp_protect
// CHECK: llvm.load
// CHECK: llvm.call @hp_clear
func.func @clear_kept(%g: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  %r = sync.acquire hazard
  %a = sync.protect hazard %r[%c0], %g
  llvm.call @use(%a) : (!llvm.ptr) -> ()
  %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  %z = llvm.mlir.zero : !llvm.ptr
  llvm.store %z, %slot : !llvm.ptr, !llvm.ptr
  %p = sync.protect hazard %r[%c0], %slot
  sync.clear hazard %r[%c0]
  sync.release hazard %r
  return %p : !llvm.ptr
}

// A release followed by an acquire of the same scheme and domain keeps the
// record: one scope.
// CHECK-LABEL: func.func @adjacent_scopes
// CHECK: %[[R:.*]] = llvm.call @cr_acquire(%arg0)
// CHECK: llvm.call @cr_protect(%arg0, %[[R]]
// CHECK-NOT: cr_acquire
// CHECK: llvm.call @cr_protect(%arg0, %[[R]]
// CHECK: llvm.call @cr_release(%arg0, %[[R]])
// CHECK-NOT: cr_release
func.func @adjacent_scopes(%d: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %r1 = sync.acquire crystal(%d)
  %p = sync.protect crystal(%d) %r1[%c0], %a
  llvm.call @use(%p) : (!llvm.ptr) -> ()
  sync.release crystal(%d) %r1
  %c1 = arith.constant 1 : i64
  %r2 = sync.acquire crystal(%d)
  %q = sync.protect crystal(%d) %r2[%c1], %b
  sync.release crystal(%d) %r2
  return %q : !llvm.ptr
}

// An unused protection goes, with the clear of its (empty) slot; a clear
// immediately followed by a protection of the same slot goes too.
// CHECK-LABEL: func.func @redundant
// CHECK: %[[R:.*]] = llvm.call @hp_acquire()
// CHECK-NEXT: %[[P:.*]] = llvm.call @hp_protect(%[[R]], %{{.*}}, %arg0)
// CHECK-NEXT: llvm.call @use(%[[P]])
// CHECK-NEXT: arith.constant 0
// CHECK-NEXT: %[[Q:.*]] = llvm.call @hp_protect(%[[R]], %{{.*}}, %arg1)
// CHECK-NEXT: llvm.call @use(%[[Q]])
// CHECK-NEXT: llvm.call @hp_release(%[[R]])
func.func @redundant(%a: !llvm.ptr, %b: !llvm.ptr) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %r = sync.acquire hazard
  %u = sync.protect hazard %r[%c1], %b
  sync.clear hazard %r[%c1]
  %p = sync.protect hazard %r[%c0], %a
  llvm.call @use(%p) : (!llvm.ptr) -> ()
  sync.clear hazard %r[%c0]
  %c0b = arith.constant 0 : i64
  %q = sync.protect hazard %r[%c0b], %b
  llvm.call @use(%q) : (!llvm.ptr) -> ()
  sync.release hazard %r
  return
}

// A protection of the slot inside a nested region in between: the slot's
// state before the elided protection is unknown, so its clear stays.
// CHECK-LABEL: func.func @nested_protect
// CHECK: scf.if
// CHECK: llvm.call @hp_protect
// CHECK: llvm.load
// CHECK: llvm.call @hp_clear
func.func @nested_protect(%c: i1, %g: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  %r = sync.acquire hazard
  scf.if %c {
    %a = sync.protect hazard %r[%c0], %g
    llvm.call @use(%a) : (!llvm.ptr) -> ()
  }
  %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  %z = llvm.mlir.zero : !llvm.ptr
  llvm.store %z, %slot : !llvm.ptr, !llvm.ptr
  %p = sync.protect hazard %r[%c0], %slot
  sync.clear hazard %r[%c0]
  sync.release hazard %r
  return %p : !llvm.ptr
}
