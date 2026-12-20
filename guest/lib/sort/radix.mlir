// LSD radix sort of unsigned 64-bit keys, ascending (Knuth, TAOCP vol. 3,
// 5.2.5; one counting pass for every digit as in P. Terdiman, "Radix Sort
// Revisited", 2000, and M. Herf, "Radix Tricks", 2001).
//
//   radix_sort_u64(ptr a, i64 n) -> i1   true: sorted; false: no memory for
//                                        the ping-pong buffer (a untouched)
//
// Eight 8-bit digits, least significant first.  One read pass fills all
// eight 256-entry histograms; a digit whose histogram puts all n keys in one
// bucket (a byte every key shares, e.g. the high bytes of small keys) is
// skipped, so its scatter pass costs nothing.  Every other digit is an
// exclusive prefix sum of its histogram followed by a stable scatter from
// the current array into the other one; the two alternate (a and a buffer
// of n keys allocated per call), and a result that ends in the buffer is
// copied back.  8-bit digits keep the 256 scatter destinations within the
// L1 cache and the store buffers' write combining (Wassenberg and Sanders,
// "Engineering a Multi-core Radix Sort", Euro-Par 2011); 11-bit digits
// save two passes but scatter to 2048 streams.
// sort_u64 (guest/lib/sort/pdqsort.mlir) uses it from
// @SORT_RADIX_MIN keys up, the measured crossover with pdqsort, and falls
// back to pdqsort when the buffer cannot be allocated.
// Time O(n + 256) per digit, at most 8 digits: O(n).  Space n + 2048
// words of heap per call.  Stable.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func @radix_sort_u64(%a: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %hbytes = arith.constant 16384 : i64
    %z8 = arith.constant 0 : i8
    %bytes = arith.muli %n, %c8 : i64
    %total = arith.addi %bytes, %hbytes : i64
    %mem = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %mem, %null : !llvm.ptr
    scf.if %ok {
      // hist[d * 256 + byte d of the key], then the key buffer.
      %hist = llvm.getelementptr %mem[%bytes] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hz = llvm.call @memset(%hist, %z8, %hbytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %p : !llvm.ptr -> i64
        scf.for %d = %c0 to %c8 step %c1 : i64 {
          %sh = arith.muli %d, %c8 : i64
          %xs = arith.shrui %x, %sh : i64
          %b = arith.andi %xs, %c255 : i64
          %row = arith.muli %d, %c256 : i64
          %ix = arith.addi %row, %b : i64
          %hp = llvm.getelementptr %hist[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %h = llvm.load %hp : !llvm.ptr -> i64
          %h1 = arith.addi %h, %c1 : i64
          llvm.store %h1, %hp : i64, !llvm.ptr
        }
      }
      %x0 = llvm.load %a : !llvm.ptr -> i64
      // (source, destination) after each digit.
      %fin:2 = scf.for %d = %c0 to %c8 step %c1 iter_args(%src = %a, %dst = %mem) -> (!llvm.ptr, !llvm.ptr) : i64 {
        %sh = arith.muli %d, %c8 : i64
        %row = arith.muli %d, %c256 : i64
        %h = llvm.getelementptr %hist[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x0s = arith.shrui %x0, %sh : i64
        %b0 = arith.andi %x0s, %c255 : i64
        %b0p = llvm.getelementptr %h[%b0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cnt0 = llvm.load %b0p : !llvm.ptr -> i64
        %trivial = arith.cmpi eq, %cnt0, %n : i64
        %nx:2 = scf.if %trivial -> (!llvm.ptr, !llvm.ptr) {
          scf.yield %src, %dst : !llvm.ptr, !llvm.ptr
        } else {
          %s = scf.for %b = %c0 to %c256 step %c1 iter_args(%sum = %c0) -> (i64) : i64 {
            %bp = llvm.getelementptr %h[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v = llvm.load %bp : !llvm.ptr -> i64
            llvm.store %sum, %bp : i64, !llvm.ptr
            %s1 = arith.addi %sum, %v : i64
            scf.yield %s1 : i64
          }
          scf.for %i = %c0 to %n step %c1 : i64 {
            %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %x = llvm.load %p : !llvm.ptr -> i64
            %xs = arith.shrui %x, %sh : i64
            %b = arith.andi %xs, %c255 : i64
            %op = llvm.getelementptr %h[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o = llvm.load %op : !llvm.ptr -> i64
            %o1 = arith.addi %o, %c1 : i64
            llvm.store %o1, %op : i64, !llvm.ptr
            %q = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %x, %q : i64, !llvm.ptr
          }
          scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
        }
        scf.yield %nx#0, %nx#1 : !llvm.ptr, !llvm.ptr
      }
      %inbuf = llvm.icmp "ne" %fin#0, %a : !llvm.ptr
      scf.if %inbuf {
        %cp = llvm.call @memcpy(%a, %fin#0, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      llvm.call @free(%mem) : (!llvm.ptr) -> ()
    }
    return %ok : i1
  }
}
