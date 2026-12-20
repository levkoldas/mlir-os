// RUN: r0-opt %s --ring0-contract -split-input-file -verify-diagnostics | FileCheck %s

// The guest target is implied.
// CHECK: module attributes {llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-none"
module {
}

// -----

// expected-error@+1 {{guest module sets llvm.target_triple = "x86_64-unknown-linux-gnu"; the guest target is "x86_64-unknown-none"}}
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
}

// -----

module {
  llvm.func @f() {
    // expected-error@+1 {{authored inline assembly; use native ops}}
    llvm.inline_asm has_side_effects "cli", "" : () -> ()
    llvm.return
  }
}

// -----

// expected-error@+1 {{authored module-level assembly; use native ops}}
module attributes {llvm.module_asm = ["nop"]} {
}

// -----

// A conforming module passes.
module {
  llvm.func @g() {
    native.cli
    llvm.return
  }
}

// -----

module {
  func.func @cb() { return }
  func.func @h() -> !llvm.ptr {
    %f = func.constant @cb : () -> ()
    // expected-error@+1 {{use work.fn_addr instead of unrealized_conversion_cast}}
    %p = builtin.unrealized_conversion_cast %f : () -> () to !llvm.ptr
    return %p : !llvm.ptr
  }
}
