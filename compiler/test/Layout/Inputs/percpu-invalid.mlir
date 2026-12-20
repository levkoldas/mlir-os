func.func @f() {
  %one = arith.constant 1 : i32
  // expected-error@+1 {{type 'i32' does not match field @percpu::@count of type 'i64'}}
  work.percpu_add @percpu::@count, %one : i32
  return
}

// -----

func.func @f() -> !llvm.ptr {
  // expected-error@+1 {{struct 'percpu' has no field 'nope'}}
  %p = work.percpu_ref @percpu::@nope
  return %p : !llvm.ptr
}
