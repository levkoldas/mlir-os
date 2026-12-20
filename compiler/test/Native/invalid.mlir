// RUN: r0-opt %s -split-input-file -verify-diagnostics

llvm.func @bad_cr() -> i64 {
  // expected-error@+1 {{attribute 'reg' failed to satisfy constraint}}
  %0 = native.cr_read 5
  llvm.return %0 : i64
}

// -----

// expected-error@+1 {{interrupt handler must be (!llvm.ptr, i64) -> ()}}
llvm.func @bad_handler(%a: i64) attributes {native.interrupt_entry = [{first = 32 : i64, last = 32 : i64, ist = 0 : i64}]} {
  llvm.return
}

// -----

// expected-error@+1 {{native.interrupt_entry entries are}}
llvm.func @bad_keys(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 8 : i64, last = 8 : i64, error_code = true, ist = 0 : i64}]} {
  llvm.return
}

// -----

// expected-error@+1 {{interrupt vector 9 appears in two entries}}
llvm.func @self_overlap(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 8 : i64, last = 9 : i64, ist = 0 : i64}, {first = 9 : i64, last = 10 : i64, ist = 0 : i64}]} {
  llvm.return
}

// -----

llvm.func @first(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 32 : i64, last = 40 : i64, ist = 0 : i64}]} {
  llvm.return
}
// expected-error@+1 {{interrupt vectors 38..40 are also handled by 'first'}}
llvm.func @second(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 38 : i64, last = 50 : i64, ist = 0 : i64}]} {
  llvm.return
}

// -----

// expected-error@+1 {{interrupt handler must be public}}
func.func private @hidden(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 32 : i64, last = 32 : i64, ist = 0 : i64}]} {
  return
}

// -----

// expected-error@+1 {{interrupt handler must be public}}
llvm.func internal @hidden_llvm(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 32 : i64, last = 32 : i64, ist = 0 : i64}]} {
  llvm.return
}

// -----

llvm.func @ap_main()
// expected-error@+1 {{trampoline base must be page aligned below 0xF000}}
native.ap_trampoline @ap_main at 4097

// -----

llvm.func @ap_main()
// expected-error@+1 {{trampoline base must be page aligned below 0xF000}}
native.ap_trampoline @ap_main at 61440

// -----

llvm.func @kmain(!llvm.ptr)
// expected-error@+1 {{stack size must be a nonzero multiple of 16}}
native.boot_entry @kmain stack 24

// -----

llvm.func @kmain(!llvm.ptr)
// expected-error@+1 {{stack size must be a nonzero multiple of 16}}
native.boot_entry @kmain stack 0

// -----

// expected-error@+1 {{IST index out of [0, 7]}}
llvm.func @bad_ist(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 2 : i64, last = 2 : i64, ist = 9 : i64}]} {
  llvm.return
}

// -----

// expected-error@+1 {{native.interrupt_entry must be a non-empty array of entries}}
llvm.func @bad_shape(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = {first = 2 : i64, last = 2 : i64, ist = 0 : i64}} {
  llvm.return
}

// -----

llvm.func @bad_mmio(%a: !llvm.ptr) -> i1 {
  // expected-error@+1 {{result #0 must be 8-bit signless integer or 16-bit signless integer or 32-bit signless integer or 64-bit signless integer}}
  %v = native.mmio_load %a : i1
  llvm.return %v : i1
}

// -----

llvm.func @bad_mmio_store(%a: !llvm.ptr, %v: i128) {
  // expected-error@+1 {{operand #1 must be 8-bit signless integer or 16-bit signless integer or 32-bit signless integer or 64-bit signless integer}}
  native.mmio_store %a, %v : i128
  llvm.return
}
