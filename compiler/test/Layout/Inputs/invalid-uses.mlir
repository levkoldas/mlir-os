func.func @f(%p: !llvm.ptr) {
  // expected-error @+1 {{unknown struct 'nope'}}
  %a = layout.addr %p, @nope::@x : !llvm.ptr
  return
}

// -----

func.func @f(%p: !llvm.ptr) {
  // expected-error @+1 {{struct 'inner' has no field 'nope'}}
  %a = layout.addr %p, @inner::@nope : !llvm.ptr
  return
}

// -----

func.func @f(%p: !llvm.ptr) {
  // expected-error @+1 {{type 'i32' does not match field @inner::@v of type 'i64'}}
  %a = layout.load %p, @inner::@v : !llvm.ptr -> i32
  return
}

// -----

func.func @f(%p: !llvm.ptr, %i: i64) {
  // expected-error @+1 {{index on non-array field @inner::@v}}
  %a = layout.load %p, @inner::@v[%i] : !llvm.ptr -> i64
  return
}

// -----

func.func @f(%p: !llvm.ptr, %x: i16) {
  // expected-error @+1 {{array field @inner::@h needs an index}}
  layout.store %x, %p, @inner::@h : i16, !llvm.ptr
  return
}

// -----

func.func @f(%p: !llvm.ptr) {
  // expected-error @+1 {{cannot load or store struct-typed field @outer::@in; use layout.addr}}
  %a = layout.load %p, @outer::@in : !llvm.ptr -> i64
  return
}

// -----

func.func @f() {
  // expected-error @+1 {{unknown constant 'M'}}
  %a = layout.constant @M
  return
}

// -----

// expected-error @+1 {{layout definitions belong in the defs directory}}
layout.const @X = 1

// -----

llvm.mlir.global internal @words(dense<0> : tensor<3xi64>) : !llvm.array<3 x i64>
func.func @store(%v: i8) {
  %p = llvm.mlir.addressof @words : !llvm.ptr
  // expected-error @+1 {{global @words has 24 bytes, but @inner requires 32}}
  layout.store %v, %p, @inner::@tag : i8, !llvm.ptr
  return
}

// -----

llvm.mlir.global internal @state(dense<0> : tensor<31xi8>) : !llvm.array<31 x i8>
func.func private @get_state() -> !llvm.ptr {
  %p = llvm.mlir.addressof @state : !llvm.ptr
  return %p : !llvm.ptr
}
func.func @address() -> !llvm.ptr {
  %p = func.call @get_state() : () -> !llvm.ptr
  // expected-error @+1 {{global @state has 31 bytes, but @inner requires 32}}
  %a = layout.addr %p, @inner::@tag : !llvm.ptr
  return %a : !llvm.ptr
}

// -----

llvm.mlir.global private @buffer(dense<0> : tensor<15xi64>) : !llvm.array<15 x i64>
llvm.func internal @get_buffer() -> !llvm.ptr {
  %p = llvm.mlir.addressof @buffer : !llvm.ptr
  llvm.return %p : !llvm.ptr
}
func.func @load() -> i8 {
  %p = llvm.call @get_buffer() : () -> !llvm.ptr
  // expected-error @+1 {{global @buffer has 120 bytes, but @outer requires 128}}
  %v = layout.load %p, @outer::@flag : !llvm.ptr -> i8
  return %v : i8
}
