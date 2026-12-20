// Delta-of-delta timestamp encoding (T. Pelkonen et al., "Gorilla: A Fast,
// Scalable, In-Memory Time Series Database", VLDB 2015, section 4.1.1),
// simplified to two cases.  Bit stream, MSB-first within each byte:
//   64 bits  first value, little-endian bytes (buf[0..8))
//   per further value: dod = (v[i] - v[i-1]) - (v[i-1] - v[i-2]), with the
//   delta before the first value taken as 0:
//     '0'                       dod == 0
//     '1' 0x40 (8 bits) dod (64 bits, MSB first)   otherwise
//
// API:
//   dod_encode(src, n, buf) -> i64
//       bits written, or -1 if n > 64; reads src[0] even when n == 0
//   dod_decode(buf, nbits, n, out) -> i64
//       out[0..n) (out[0] written even when n == 0); 0 if the stream fits
//       in nbits, -1 if not or n > 64
//
// Complexity: O(n) time (73 bit operations per value worst case), O(1)
// extra space; arithmetic wraps.
module {
  func.func private @le64_ld(!llvm.ptr) -> i64

  func.func private @dod_putbit(%buf: !llvm.ptr, %pos: i64, %bit: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %ones = arith.constant -1 : i64
    %byte = arith.shrui %pos, %c3 : i64
    %low = arith.andi %pos, %c7 : i64
    %sh = arith.subi %c7, %low : i64
    %p = llvm.getelementptr %buf[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %old = llvm.load %p : !llvm.ptr -> i8
    %b = arith.shli %bit, %sh : i64
    %b8 = arith.trunci %b : i64 to i8
    %m = arith.shli %c1, %sh : i64
    %nm = arith.xori %m, %ones : i64
    %nm8 = arith.trunci %nm : i64 to i8
    %cleared = arith.andi %old, %nm8 : i8
    %new = arith.ori %cleared, %b8 : i8
    llvm.store %new, %p : i8, !llvm.ptr
    return
  }

  func.func private @dod_getbit(%buf: !llvm.ptr, %pos: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %byte = arith.shrui %pos, %c3 : i64
    %low = arith.andi %pos, %c7 : i64
    %sh = arith.subi %c7, %low : i64
    %p = llvm.getelementptr %buf[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %bw = arith.extui %b : i8 to i64
    %s = arith.shrui %bw, %sh : i64
    %bit = arith.andi %s, %c1 : i64
    return %bit : i64
  }

  // Writes the low nb bits of v MSB first at pos; returns pos + nb.
  func.func private @dod_putbits(%buf: !llvm.ptr, %pos: i64, %v: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k_end, %pos_end = scf.while (%k = %nb, %p = %pos) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %k, %c0 : i64
      scf.condition(%more) %k, %p : i64, i64
    } do {
    ^bb0(%k: i64, %p: i64):
      %km1 = arith.subi %k, %c1 : i64
      %s = arith.shrui %v, %km1 : i64
      %bit = arith.andi %s, %c1 : i64
      func.call @dod_putbit(%buf, %p, %bit) : (!llvm.ptr, i64, i64) -> ()
      %pn = arith.addi %p, %c1 : i64
      scf.yield %km1, %pn : i64, i64
    }
    return %pos_end : i64
  }

  // Reads nb bits MSB first at pos.
  func.func private @dod_getbits(%buf: !llvm.ptr, %pos: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k_end, %p_end, %v = scf.while (%k = %nb, %p = %pos, %acc = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ne, %k, %c0 : i64
      scf.condition(%more) %k, %p, %acc : i64, i64, i64
    } do {
    ^bb0(%k: i64, %p: i64, %acc: i64):
      %km1 = arith.subi %k, %c1 : i64
      %bit = func.call @dod_getbit(%buf, %p) : (!llvm.ptr, i64) -> i64
      %s = arith.shli %bit, %km1 : i64
      %an = arith.ori %acc, %s : i64
      %pn = arith.addi %p, %c1 : i64
      scf.yield %km1, %pn, %an : i64, i64, i64
    }
    return %v : i64
  }

  func.func @dod_encode(%src: !llvm.ptr, %n: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -1 : i64
    %ok = arith.cmpi ule, %n, %c64 : i64
    %res = scf.if %ok -> (i64) {
      %first = llvm.load %src : !llvm.ptr -> i64
      scf.for %b = %c0 to %c8 step %c1 : i64 {
        %sh = arith.muli %b, %c8 : i64
        %s = arith.shrui %first, %sh : i64
        %byte = arith.trunci %s : i64 to i8
        %p = llvm.getelementptr %buf[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %byte, %p : i8, !llvm.ptr
      }
      %r:3 = scf.for %i = %c1 to %n step %c1 iter_args(%prev = %first, %pdelta = %c0, %pos = %c64) -> (i64, i64, i64) : i64 {
        %ps = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %ps : !llvm.ptr -> i64
        %delta = arith.subi %v, %prev : i64
        %dod = arith.subi %delta, %pdelta : i64
        %zero = arith.cmpi eq, %dod, %c0 : i64
        %pos1 = arith.addi %pos, %c1 : i64
        %pn = scf.if %zero -> (i64) {
          func.call @dod_putbit(%buf, %pos, %c0) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %pos1 : i64
        } else {
          func.call @dod_putbit(%buf, %pos, %c1) : (!llvm.ptr, i64, i64) -> ()
          %pos9 = func.call @dod_putbits(%buf, %pos1, %c64, %c8) : (!llvm.ptr, i64, i64, i64) -> i64
          %pos73 = func.call @dod_putbits(%buf, %pos9, %dod, %c64) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %pos73 : i64
        }
        scf.yield %v, %delta, %pn : i64, i64, i64
      }
      scf.yield %r#2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }

  func.func @dod_decode(%buf: !llvm.ptr, %nbits: i64, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -1 : i64
    %ok = arith.cmpi ule, %n, %c64 : i64
    %res = scf.if %ok -> (i64) {
      %first = func.call @le64_ld(%buf) : (!llvm.ptr) -> i64
      llvm.store %first, %out : i64, !llvm.ptr
      %r:3 = scf.for %i = %c1 to %n step %c1 iter_args(%prev = %first, %pdelta = %c0, %pos = %c64) -> (i64, i64, i64) : i64 {
        %bit = func.call @dod_getbit(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %pos1 = arith.addi %pos, %c1 : i64
        %zero = arith.cmpi eq, %bit, %c0 : i64
        %dod, %pn = scf.if %zero -> (i64, i64) {
          scf.yield %c0, %pos1 : i64, i64
        } else {
          %tag = func.call @dod_getbits(%buf, %pos1, %c8) : (!llvm.ptr, i64, i64) -> i64
          %pos9 = arith.addi %pos1, %c8 : i64
          %d = func.call @dod_getbits(%buf, %pos9, %c64) : (!llvm.ptr, i64, i64) -> i64
          %pos73 = arith.addi %pos9, %c64 : i64
          scf.yield %d, %pos73 : i64, i64
        }
        %delta = arith.addi %pdelta, %dod : i64
        %v = arith.addi %prev, %delta : i64
        %po = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %po : i64, !llvm.ptr
        scf.yield %v, %delta, %pn : i64, i64, i64
      }
      %fits = arith.cmpi ule, %r#2, %nbits : i64
      %rc = arith.select %fits, %c0, %einval : i64
      scf.yield %rc : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }
}
