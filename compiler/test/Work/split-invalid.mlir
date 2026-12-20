// RUN: r0-opt %s --ring0-split-continuations -split-input-file -verify-diagnostics

func.func private @c(%o: !llvm.ptr) attributes {work.continuation} {
  return
}
func.func private @d(%o: !llvm.ptr) attributes {work.continuation} {
  // expected-error@+1 {{in a continuation would block its executor; use work.start}}
  work.run @c(%o) io
  return
}

// -----

func.func private @stack(%o: !llvm.ptr) attributes {work.continuation} {
  %one = arith.constant 1 : i32
  // expected-error@+1 {{a stack address cannot move into its frame}}
  %a = llvm.alloca %one x i64 : (i32) -> !llvm.ptr
  %v = work.wait %o
  llvm.store %v, %a : i64, !llvm.ptr
  return
}
func.func @s(%o: !llvm.ptr) {
  work.run @stack(%o) io
  return
}

// -----

func.func private @wide(%o: !llvm.ptr) attributes {work.continuation} {
  // expected-error@+1 {{value of type 'vector<4xi32>' crosses a suspension block}}
  %x = llvm.load %o : !llvm.ptr -> vector<4xi32>
  %v = work.wait %o
  llvm.store %x, %o : vector<4xi32>, !llvm.ptr
  return
}
func.func @w(%o: !llvm.ptr) {
  work.run @wide(%o) io
  return
}

// -----

func.func private @blocks(%t: !llvm.ptr) attributes {work.continuation} {
  // expected-error@+1 {{in a continuation would block its executor}}
  %r = work.join %t
  return
}
func.func @b(%t: !llvm.ptr) {
  work.run @blocks(%t) io
  return
}
