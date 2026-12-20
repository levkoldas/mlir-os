// SWAR (SIMD-within-a-register) byte matching on 64-bit words, using the
// "has zero byte" trick (A. Mycroft, 1987; see H. S. Warren, "Hacker's
// Delight", 2nd ed., sec. 6-1): for y = x ^ broadcast(b),
// (y - 0x0101..01) & ~y & 0x8080..80 flags zero bytes of y.
//
// API:
//   swar_eq8(x, b) -> i64     mask with bit 7 of byte i set where byte i of
//                             x equals b (little-endian byte order).  The
//                             lowest flagged byte is exact; bytes above a
//                             true match may be false positives (borrow
//                             propagation turns a 0x01 byte of y into a
//                             hit), so use cttz on the result, not popcount
//   mem_find_byte(p, from, to, b) -> i64
//                             index of the first byte b in p[from, to), or
//                             to (memchr; glibc's and musl's memchr compare
//                             a vector of bytes against a broadcast and
//                             take the lowest set bit of the compare mask):
//                             32 bytes per step as one vector compare and
//                             a mask (pcmpeqb + pmovmskb on SSE2, one
//                             ymm compare on x86-64-v3), the tail byte by
//                             byte.  Reads only p[from, to).
//
// Complexity: swar_eq8 O(1), 8 bytes per call; mem_find_byte O(to - from)
// with 32 bytes per step.
module {
  func.func private @sw_broadcast(%b: i8) -> i64 {
    %ones = arith.constant 72340172838076673 : i64
    %w = arith.extui %b : i8 to i64
    %r = arith.muli %w, %ones : i64
    return %r : i64
  }

  func.func @swar_eq8(%x: i64, %b: i8) -> i64 {
    %ones = arith.constant 72340172838076673 : i64
    %all = arith.constant -1 : i64
    %highs = arith.constant -9187201950435737472 : i64
    %bc = func.call @sw_broadcast(%b) : (i8) -> i64
    %y = arith.xori %x, %bc : i64
    %ym1 = arith.subi %y, %ones : i64
    %ny = arith.xori %y, %all : i64
    %m = arith.andi %ym1, %ny : i64
    %r = arith.andi %m, %highs : i64
    return %r : i64
  }


  func.func @mem_find_byte(%p: !llvm.ptr, %from: i64, %to: i64, %b: i8) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %z32 = arith.constant 0 : i32
    %t = arith.constant true
    %f = arith.constant false
    %bv = vector.broadcast %b : i8 to vector<32xi8>
    // Whole 32-byte blocks: (position, found).
    %v:2 = scf.while (%i = %from, %hit = %f) : (i64, i1) -> (i64, i1) {
      %end = arith.addi %i, %c32 : i64
      %fits = arith.cmpi ule, %end, %to : i64
      %nohit = arith.xori %hit, %t : i1
      %go = arith.andi %fits, %nohit : i1
      scf.condition(%go) %i, %hit : i64, i1
    } do {
    ^bb0(%i2: i64, %h2: i1):
      %q = llvm.getelementptr %p[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> vector<32xi8>
      %e = arith.cmpi eq, %w, %bv : vector<32xi8>
      %m = llvm.bitcast %e : vector<32xi1> to i32
      %any = arith.cmpi ne, %m, %z32 : i32
      %tz = math.cttz %m : i32
      %tz64 = arith.extui %tz : i32 to i64
      %at = arith.addi %i2, %tz64 : i64
      %next = arith.addi %i2, %c32 : i64
      %ni = arith.select %any, %at, %next : i64
      scf.yield %ni, %any : i64, i1
    }
    %r = scf.if %v#1 -> (i64) {
      scf.yield %v#0 : i64
    } else {
      // Fewer than 32 bytes left.
      %s = scf.while (%k = %v#0) : (i64) -> i64 {
        %in = arith.cmpi ult, %k, %to : i64
        %more = scf.if %in -> (i1) {
          %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %c = llvm.load %q : !llvm.ptr -> i8
          %ne = arith.cmpi ne, %c, %b : i8
          scf.yield %ne : i1
        } else {
          scf.yield %f : i1
        }
        scf.condition(%more) %k : i64
      } do {
      ^bb0(%k2: i64):
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %k3 : i64
      }
      scf.yield %s : i64
    }
    return %r : i64
  }
}
