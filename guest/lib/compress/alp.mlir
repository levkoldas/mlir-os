// ALP-style decimal scaling of an i64 vector (after Afroozeh, Kuffo and
// Boncz, "ALP: Adaptive Lossless floating-Point Compression", SIGMOD 2024,
// reduced to integers): values divisible by the factor f are stored as
// v / f, the rest verbatim as exceptions flagged in an MSB-first bitmap.
//
// API:
//   alp_encode(src, n, f, enc, bitmap) -> i64
//       enc[i] = src[i] / f if src[i] % f == 0 (bitmap bit i = 0), else
//       src[i] (bit i = 1); returns the exception count, or -1 if n > 64.
//   alp_decode(enc, bitmap, n, f, out) -> i64
//       out[i] = enc[i] if bit i is 1, else enc[i] * f; 0, or -1 if n > 64
//
// f must be nonzero (signed division).  Complexity: O(n) time, O(1) space.
module {
  func.func private @alp_setbit(%bm: !llvm.ptr, %i: i64, %bit: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %ones = arith.constant -1 : i64
    %byte = arith.shrui %i, %c3 : i64
    %low = arith.andi %i, %c7 : i64
    %sh = arith.subi %c7, %low : i64
    %p = llvm.getelementptr %bm[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %old = llvm.load %p : !llvm.ptr -> i8
    %m = arith.shli %c1, %sh : i64
    %nm = arith.xori %m, %ones : i64
    %nm8 = arith.trunci %nm : i64 to i8
    %cleared = arith.andi %old, %nm8 : i8
    %b = arith.shli %bit, %sh : i64
    %b8 = arith.trunci %b : i64 to i8
    %new = arith.ori %cleared, %b8 : i8
    llvm.store %new, %p : i8, !llvm.ptr
    return
  }

  func.func private @alp_getbit(%bm: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %byte = arith.shrui %i, %c3 : i64
    %low = arith.andi %i, %c7 : i64
    %sh = arith.subi %c7, %low : i64
    %p = llvm.getelementptr %bm[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %bw = arith.extui %b : i8 to i64
    %s = arith.shrui %bw, %sh : i64
    %bit = arith.andi %s, %c1 : i64
    return %bit : i64
  }

  func.func @alp_encode(%src: !llvm.ptr, %n: i64, %f: i64, %enc: !llvm.ptr, %bm: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -1 : i64
    %ok = arith.cmpi ule, %n, %c64 : i64
    %res = scf.if %ok -> (i64) {
      %exc = scf.for %i = %c0 to %n step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
        %ps = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %ps : !llvm.ptr -> i64
        %pe = llvm.getelementptr %enc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r = arith.remsi %v, %f : i64
        %exact = arith.cmpi eq, %r, %c0 : i64
        %next = scf.if %exact -> (i64) {
          %q = arith.divsi %v, %f : i64
          llvm.store %q, %pe : i64, !llvm.ptr
          func.call @alp_setbit(%bm, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %cnt : i64
        } else {
          llvm.store %v, %pe : i64, !llvm.ptr
          func.call @alp_setbit(%bm, %i, %c1) : (!llvm.ptr, i64, i64) -> ()
          %inc = arith.addi %cnt, %c1 : i64
          scf.yield %inc : i64
        }
        scf.yield %next : i64
      }
      scf.yield %exc : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }

  func.func @alp_decode(%enc: !llvm.ptr, %bm: !llvm.ptr, %n: i64, %f: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -1 : i64
    %ok = arith.cmpi ule, %n, %c64 : i64
    %res = scf.if %ok -> (i64) {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %pe = llvm.getelementptr %enc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %pe : !llvm.ptr -> i64
        %bit = func.call @alp_getbit(%bm, %i) : (!llvm.ptr, i64) -> i64
        %exc = arith.cmpi eq, %bit, %c1 : i64
        %scaled = arith.muli %v, %f : i64
        %o = arith.select %exc, %v, %scaled : i64
        %po = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %o, %po : i64, !llvm.ptr
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }
}
