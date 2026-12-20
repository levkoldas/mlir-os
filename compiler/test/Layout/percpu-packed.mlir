// RUN: r0-opt --verify-diagnostics --ring0-lower-layout="defs=%S/Inputs/percpu-packed" %s

// work.percpu_add is one locked instruction: a field its representation
// leaves misaligned is rejected like an atomic layout.load/store (it used
// to emit an atomicrmw claiming the field's natural 8-byte alignment).
func.func @add(%n: i64) {
  // expected-error@+1 {{atomic access to field @percpu::@count aligned to only 1}}
  work.percpu_add @percpu::@count, %n : i64
  return
}
