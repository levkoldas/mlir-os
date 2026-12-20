// RUN: r0-opt %s -split-input-file -verify-diagnostics

// A crystal op names its domain.
func.func @no_domain() {
  // expected-error@+1 {{crystal needs its domain: crystal(%dom)}}
  %r = sync.acquire crystal
  return
}

// -----

// Hazard pointers have one global domain.
func.func @hazard_domain(%d: !llvm.ptr, %r: !llvm.ptr) {
  // expected-error@+1 {{hazard pointers have no domain operand}}
  sync.release hazard(%d) %r
  return
}

// -----

// Era reservations are not cleared slot by slot.
func.func @clear_crystal(%d: !llvm.ptr, %r: !llvm.ptr, %s: i64) {
  // expected-error@+1 {{only hazard slots are cleared}}
  sync.clear crystal(%d) %r[%s]
  return
}

// -----

// Hazard slots are not duplicated.
func.func @dup_hazard(%r: !llvm.ptr, %s: i64) {
  // expected-error@+1 {{only era reservations (crystal) are duplicated}}
  sync.dup hazard %r[%s] to [%s]
  return
}

// -----

// A hazard retirement names its object.
func.func @retire_no_object(%n: !llvm.ptr, %f: !llvm.ptr) {
  // expected-error@+1 {{hazard retirement names the object: object %obj}}
  sync.retire hazard %n fn %f
  return
}

// -----

// A crystal node already carries its object (cr_birth).
func.func @retire_object(%d: !llvm.ptr, %n: !llvm.ptr, %f: !llvm.ptr) {
  // expected-error@+1 {{no object operand}}
  sync.retire crystal(%d) %n object %n fn %f
  return
}

// -----

// The schemes are hazard and crystal.
func.func @scheme() {
  // expected-error@+1 {{enum values for attribute 'scheme' [hazard, crystal]}}
  %r = sync.acquire epoch
  return
}
