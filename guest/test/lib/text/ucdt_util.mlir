// Helpers of the Unicode conformance tests (segment_test, linebreak_test,
// bidi_test): the vectors come from `r0-gen ucdtest` (UCD test files in
// guest/lib/text/ucd/), generated into the test image only.
//
//   ucdt_encode(cps, s, m, buf, pos) -> len   UTF-8 of cps[s, s+m), offsets
//   ucdt_report(name, total, fails) -> fails  prints the pass count
//
// Complexity: O(m) and O(1).
module {
  llvm.func @puts(!llvm.ptr)
  func.func private @putu64(i64)
  func.func private @utf8_encode(i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @ucdt_m_colon(": \00")
  llvm.mlir.global internal constant @ucdt_m_slash("/\00")
  llvm.mlir.global internal constant @ucdt_m_passed(" passed, \00")
  llvm.mlir.global internal constant @ucdt_m_failed(" failed\0A\00")

  // Encodes code points cps[s, s + m) into buf with utf8_encode; pos[i] gets
  // the byte offset of code point i and pos[m] the length, which is returned.
  func.func @ucdt_encode(%cps: !llvm.ptr, %s: i64, %m: i64, %buf: !llvm.ptr, %pos: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f2:1 = scf.for %k1 = %c0 to %m step %c1 iter_args(%a3 = %c0) -> (i64) : i64 {
      %q4 = llvm.getelementptr %pos[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %a3, %q4 : i64, !llvm.ptr
      %v5 = arith.addi %s, %k1 : i64
      %q6 = llvm.getelementptr %cps[%v5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l7 = llvm.load %q6 : !llvm.ptr -> i32
      %e8 = arith.extsi %l7 : i32 to i64
      %d9 = llvm.getelementptr %buf[%a3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n10 = func.call @utf8_encode(%e8, %d9) : (i64, !llvm.ptr) -> i64
      %v11 = arith.addi %a3, %n10 : i64
      scf.yield %v11 : i64
    }
    %q12 = llvm.getelementptr %pos[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %f2#0, %q12 : i64, !llvm.ptr
    return %f2#0 : i64
  }

  // Prints "<name>: <passed>/<total> passed, <fails> failed" and returns
  // fails (0 = pass).
  func.func @ucdt_report(%name: !llvm.ptr, %total: i64, %fails: i64) -> i64 {
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %g1 = llvm.mlir.addressof @ucdt_m_colon : !llvm.ptr
    llvm.call @puts(%g1) : (!llvm.ptr) -> ()
    %v2 = arith.subi %total, %fails : i64
    func.call @putu64(%v2) : (i64) -> ()
    %g3 = llvm.mlir.addressof @ucdt_m_slash : !llvm.ptr
    llvm.call @puts(%g3) : (!llvm.ptr) -> ()
    func.call @putu64(%total) : (i64) -> ()
    %g4 = llvm.mlir.addressof @ucdt_m_passed : !llvm.ptr
    llvm.call @puts(%g4) : (!llvm.ptr) -> ()
    func.call @putu64(%fails) : (i64) -> ()
    %g5 = llvm.mlir.addressof @ucdt_m_failed : !llvm.ptr
    llvm.call @puts(%g5) : (!llvm.ptr) -> ()
    return %fails : i64
  }
}
