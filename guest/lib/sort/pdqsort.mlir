// Sorting of an unsigned 64-bit array, ascending, in place on the calling
// CPU: the sequential base case of `algo.sort` (lib/sort/ips4o below its
// threshold, with one CPU or where the caller may not block; a
// continuation's algo.sort).
//
//   sort_u64(ptr a, i64 n)
//   median_u64(ptr a, i64 n) -> i64   n >= 1 keys, sorted in place: the
//       middle key, for even n the mean of the middle two (rounded down)
//
// Selection by size:
//   * n <= 16: the 16-input sorting network (sort16_u64,
//     guest/lib/sort/sorttiny.mlir);
//   * otherwise a whole input that is one non-descending or non-ascending
//     run is detected up front (at most n-1 comparisons) and finished in
//     O(n) (a descending run is reversed);
//   * n >= @SORT_RADIX_MIN: LSD radix sort (radix_sort_u64,
//     guest/lib/sort/radix.mlir), O(n); when its buffer cannot be
//     allocated, pdqsort sorts in place instead;
//   * else pattern-defeating quicksort (O. Peters, "Pattern-defeating
//     Quicksort", arXiv:2106.05123, 2021; reference pdqsort.h).
// The crossover @SORT_RADIX_MIN = 512 (guest/layout/sort.mlir) was
// measured with test_sort_radix_crossover (guest/test/lib/sort/
// sort_test.mlir: best of 3 on random keys, KVM guest) with the radix
// path of sort_u64 disabled: pdqsort 7.8 us against radix sort 8.2 us at
// 256 keys, 21.6 against 12.9 us at 512, 54.0 against 22.7 us at 1 Ki;
// radix sort's eight passes and buffer allocation do not pay below.  The
// test keeps printing sort_u64 (pdqsort below the crossover) against
// radix_sort_u64.
//
// pdqsort, per pdqsort.h:
//   * ranges of <= 16 elements: the sorting network;
//   * pivot: median of 3, or Tukey's ninther above 128 elements;
//   * if the element left of the range equals the pivot, partition_left
//     moves every element equal to the pivot left and drops them (O(n) on
//     inputs with few distinct values);
//   * partition_right (pdqsort.h's branchless form, BlockQuicksort's
//     classification of 64-element blocks) reports whether the range was
//     already partitioned;
//     then a bounded partial insertion sort (at most 8 moves) finishes
//     nearly sorted ranges in O(n);
//   * a partition leaving less than 1/8 on one side is "bad": it shuffles
//     a few elements to break the pattern, and after floor(log2 n) bad
//     partitions the range falls back to heapsort, so the worst case is
//     O(n log n).
// The recursion descends into the smaller partition and loops on the
// larger, so the stack depth is O(log n).
// Time: O(n) from @SORT_RADIX_MIN keys up, O(n log n) worst below; O(n) on
// sorted, reverse-sorted and all-equal input.  Space: O(log n) stack, plus
// n words of heap on the radix path.  Not stable.
module {
  llvm.func @sort16_u64(!llvm.ptr, i64)
  llvm.func @radix_sort_u64(!llvm.ptr, i64) -> i1

  func.func private @swap(%a: !llvm.ptr, %i: i64, %j: i64) {
    %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.load %x_p : !llvm.ptr -> i64
    %y_p = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %y = llvm.load %y_p : !llvm.ptr -> i64
    llvm.store %y, %x_p : i64, !llvm.ptr
    llvm.store %x, %y_p : i64, !llvm.ptr
    return
  }

  // Orders a[i] <= a[j].
  func.func private @sort2(%a: !llvm.ptr, %i: i64, %j: i64) {
    %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.load %x_p : !llvm.ptr -> i64
    %y_p = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %y = llvm.load %y_p : !llvm.ptr -> i64
    %lo = arith.minui %x, %y : i64
    %hi = arith.maxui %x, %y : i64
    llvm.store %lo, %x_p : i64, !llvm.ptr
    llvm.store %hi, %y_p : i64, !llvm.ptr
    return
  }

  // Orders a[i] <= a[j] <= a[k].
  func.func private @sort3(%a: !llvm.ptr, %i: i64, %j: i64, %k: i64) {
    func.call @sort2(%a, %i, %j) : (!llvm.ptr, i64, i64) -> ()
    func.call @sort2(%a, %j, %k) : (!llvm.ptr, i64, i64) -> ()
    func.call @sort2(%a, %i, %j) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Smallest f > from with a[f] >= pivot (one must exist).
  func.func private @scan_ge(%a: !llvm.ptr, %from: i64, %pivot: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = scf.while (%f = %from) : (i64) -> i64 {
      %f1 = arith.addi %f, %c1 : i64
      %v_p = llvm.getelementptr %a[%f1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %v_p : !llvm.ptr -> i64
      %lt = arith.cmpi ult, %v, %pivot : i64
      scf.condition(%lt) %f1 : i64
    } do {
    ^bb0(%f1: i64):
      scf.yield %f1 : i64
    }
    return %r : i64
  }

  // Largest l < from with a[l] < pivot, scanning down; when %floor >= 0
  // the scan also stops (without decrementing) once l <= floor.
  func.func private @scan_lt(%a: !llvm.ptr, %from: i64, %pivot: i64, %floor: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %unguarded = arith.cmpi slt, %floor, %c0 : i64
    %r = scf.while (%l = %from) : (i64) -> i64 {
      %above = arith.cmpi sgt, %l, %floor : i64
      %room = arith.ori %unguarded, %above : i1
      %s:2 = scf.if %room -> (i1, i64) {
        %l1 = arith.subi %l, %c1 : i64
        %v_p = llvm.getelementptr %a[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %v_p : !llvm.ptr -> i64
        %ge = arith.cmpi uge, %v, %pivot : i64
        scf.yield %ge, %l1 : i1, i64
      } else {
        scf.yield %false, %l : i1, i64
      }
      scf.condition(%s#0) %s#1 : i64
    } do {
    ^bb0(%l1: i64):
      scf.yield %l1 : i64
    }
    return %r : i64
  }

  // Partitions [b, e) around the pivot a[b]: elements < pivot left of it,
  // elements >= pivot right.  a[e-1] >= pivot must hold (median selection
  // guarantees it).  Returns (pivot position, already partitioned).
  //
  // pdqsort.h's partition_right_branchless, after BlockQuicksort (S.
  // Edelkamp, A. Weiss, "BlockQuicksort: Avoiding Branch Mispredictions in
  // Quicksort", ESA 2016 / JEA 24, 2019): after the scans that settle the
  // "already partitioned" answer, blocks of up to PDQ_BLOCK elements from
  // each end are classified without branches (every offset is stored, the
  // count advances by the comparison), then the misplaced elements of both
  // blocks are swapped pairwise; leftovers of the last blocks go to the
  // middle.  The comparisons' outcomes never steer a branch, so random
  // data costs no mispredictions in the inner loops.
  func.func private @partition_right(%a: !llvm.ptr, %b: i64, %e: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %blk = arith.constant 64 : i64
    %pivot_p = llvm.getelementptr %a[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pivot = llvm.load %pivot_p : !llvm.ptr -> i64
    %f0 = func.call @scan_ge(%a, %b, %pivot) : (!llvm.ptr, i64, i64) -> i64
    // No element < pivot was skipped: the downward scan needs a guard.
    %fm = arith.subi %f0, %c1 : i64
    %first_is_b = arith.cmpi eq, %fm, %b : i64
    %floor = arith.select %first_is_b, %f0, %cm1 : i64
    %l0 = func.call @scan_lt(%a, %e, %pivot, %floor) : (!llvm.ptr, i64, i64, i64) -> i64
    %already = arith.cmpi sge, %f0, %l0 : i64
    %first = scf.if %already -> (i64) {
      scf.yield %f0 : i64
    } else {
      func.call @swap(%a, %f0, %l0) : (!llvm.ptr, i64, i64) -> ()
      %offl = llvm.alloca %blk x i8 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %offr = llvm.alloca %blk x i8 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %f1 = arith.addi %f0, %c1 : i64
      // (first, last, num_l, num_r, start_l, start_r, base_l, base_r)
      %w:8 = scf.while (%fi = %f1, %la = %l0, %nl = %c0, %nr = %c0, %sl = %c0, %sr = %c0, %bl = %f1, %br = %l0)
          : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
        %go = arith.cmpi slt, %fi, %la : i64
        scf.condition(%go) %fi, %la, %nl, %nr, %sl, %sr, %bl, %br : i64, i64, i64, i64, i64, i64, i64, i64
      } do {
      ^bb0(%fi: i64, %la: i64, %nl: i64, %nr: i64, %sl: i64, %sr: i64, %bl: i64, %br: i64):
        // Refill whichever offset block is empty (both: split the rest).
        %unk = arith.subi %la, %fi : i64
        %half = arith.shrui %unk, %c1 : i64
        %nl0 = arith.cmpi eq, %nl, %c0 : i64
        %nr0 = arith.cmpi eq, %nr, %c0 : i64
        %ls0 = arith.select %nr0, %half, %unk : i64
        %lsplit = arith.select %nl0, %ls0, %c0 : i64
        %rs0 = arith.subi %unk, %lsplit : i64
        %rsplit = arith.select %nr0, %rs0, %c0 : i64
        %ls = arith.minui %lsplit, %blk : i64
        %rs = arith.minui %rsplit, %blk : i64
        %nl1 = scf.for %i = %c0 to %ls step %c1 iter_args(%k = %nl) -> (i64) : i64 {
          %x = arith.addi %fi, %i : i64
          %xp = llvm.getelementptr inbounds %a[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %xp : !llvm.ptr -> i64
          %op = llvm.getelementptr inbounds %offl[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %i8 = arith.trunci %i : i64 to i8
          llvm.store %i8, %op : i8, !llvm.ptr
          %wrong = arith.cmpi uge, %v, %pivot : i64
          %inc = arith.extui %wrong : i1 to i64
          %k1 = arith.addi %k, %inc : i64
          scf.yield %k1 : i64
        }
        %fi1 = arith.addi %fi, %ls : i64
        %nr1 = scf.for %i = %c0 to %rs step %c1 iter_args(%k = %nr) -> (i64) : i64 {
          %i1 = arith.addi %i, %c1 : i64
          %x = arith.subi %la, %i1 : i64
          %xp = llvm.getelementptr inbounds %a[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %xp : !llvm.ptr -> i64
          %op = llvm.getelementptr inbounds %offr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %i8 = arith.trunci %i1 : i64 to i8
          llvm.store %i8, %op : i8, !llvm.ptr
          %wrong = arith.cmpi ult, %v, %pivot : i64
          %inc = arith.extui %wrong : i1 to i64
          %k1 = arith.addi %k, %inc : i64
          scf.yield %k1 : i64
        }
        %la1 = arith.subi %la, %rs : i64
        // Swap min(num_l, num_r) misplaced pairs.
        %num = arith.minui %nl1, %nr1 : i64
        scf.for %i = %c0 to %num step %c1 : i64 {
          %il = arith.addi %sl, %i : i64
          %ir = arith.addi %sr, %i : i64
          %olp = llvm.getelementptr inbounds %offl[%il] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %orp = llvm.getelementptr inbounds %offr[%ir] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ol8 = llvm.load %olp : !llvm.ptr -> i8
          %or8 = llvm.load %orp : !llvm.ptr -> i8
          %ol = arith.extui %ol8 : i8 to i64
          %orr = arith.extui %or8 : i8 to i64
          %x = arith.addi %bl, %ol : i64
          %y = arith.subi %br, %orr : i64
          func.call @swap(%a, %x, %y) : (!llvm.ptr, i64, i64) -> ()
        }
        %nl2 = arith.subi %nl1, %num : i64
        %nr2 = arith.subi %nr1, %num : i64
        %sl1 = arith.addi %sl, %num : i64
        %sr1 = arith.addi %sr, %num : i64
        %lempty = arith.cmpi eq, %nl2, %c0 : i64
        %rempty = arith.cmpi eq, %nr2, %c0 : i64
        %sl2 = arith.select %lempty, %c0, %sl1 : i64
        %bl2 = arith.select %lempty, %fi1, %bl : i64
        %sr2 = arith.select %rempty, %c0, %sr1 : i64
        %br2 = arith.select %rempty, %la1, %br : i64
        scf.yield %fi1, %la1, %nl2, %nr2, %sl2, %sr2, %bl2, %br2 : i64, i64, i64, i64, i64, i64, i64, i64
      }
      // Misplaced elements left in one block go to the middle.
      %lleft = arith.cmpi ne, %w#2, %c0 : i64
      %rleft = arith.cmpi ne, %w#3, %c0 : i64
      %fin = scf.if %lleft -> (i64) {
        %last = scf.for %j = %c0 to %w#2 step %c1 iter_args(%la = %w#1) -> (i64) : i64 {
          %jr0 = arith.subi %w#2, %j : i64
          %jr = arith.subi %jr0, %c1 : i64
          %idx = arith.addi %w#4, %jr : i64
          %op = llvm.getelementptr inbounds %offl[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %o8 = llvm.load %op : !llvm.ptr -> i8
          %o = arith.extui %o8 : i8 to i64
          %x = arith.addi %w#6, %o : i64
          %la1 = arith.subi %la, %c1 : i64
          func.call @swap(%a, %x, %la1) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %la1 : i64
        }
        scf.yield %last : i64
      } else {
        %f2 = scf.if %rleft -> (i64) {
          %fr = scf.for %j = %c0 to %w#3 step %c1 iter_args(%fi = %w#0) -> (i64) : i64 {
            %jr0 = arith.subi %w#3, %j : i64
            %jr = arith.subi %jr0, %c1 : i64
            %idx = arith.addi %w#5, %jr : i64
            %op = llvm.getelementptr inbounds %offr[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %o8 = llvm.load %op : !llvm.ptr -> i8
            %o = arith.extui %o8 : i8 to i64
            %y = arith.subi %w#7, %o : i64
            func.call @swap(%a, %y, %fi) : (!llvm.ptr, i64, i64) -> ()
            %fi1 = arith.addi %fi, %c1 : i64
            scf.yield %fi1 : i64
          }
          scf.yield %fr : i64
        } else {
          scf.yield %w#0 : i64
        }
        scf.yield %f2 : i64
      }
      scf.yield %fin : i64
    }
    %pp = arith.subi %first, %c1 : i64
    %v_p = llvm.getelementptr %a[%pp] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %v_p : !llvm.ptr -> i64
    llvm.store %v, %pivot_p : i64, !llvm.ptr
    llvm.store %pivot, %v_p : i64, !llvm.ptr
    return %pp, %already : i64, i1
  }

  // Largest l < from with a[l] <= pivot (one must exist).
  func.func private @scan_le(%a: !llvm.ptr, %from: i64, %pivot: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = scf.while (%l = %from) : (i64) -> i64 {
      %l1 = arith.subi %l, %c1 : i64
      %v_p = llvm.getelementptr %a[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %v_p : !llvm.ptr -> i64
      %gt = arith.cmpi ugt, %v, %pivot : i64
      scf.condition(%gt) %l1 : i64
    } do {
    ^bb0(%l1: i64):
      scf.yield %l1 : i64
    }
    return %r : i64
  }

  // Smallest f > from with a[f] > pivot; when %ceil >= 0 the scan also
  // stops (without incrementing) once f >= ceil.
  func.func private @scan_gt(%a: !llvm.ptr, %from: i64, %pivot: i64, %ceil: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %unguarded = arith.cmpi slt, %ceil, %c0 : i64
    %r = scf.while (%f = %from) : (i64) -> i64 {
      %below = arith.cmpi slt, %f, %ceil : i64
      %room = arith.ori %unguarded, %below : i1
      %s:2 = scf.if %room -> (i1, i64) {
        %f1 = arith.addi %f, %c1 : i64
        %v_p = llvm.getelementptr %a[%f1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %v_p : !llvm.ptr -> i64
        %le = arith.cmpi ule, %v, %pivot : i64
        scf.yield %le, %f1 : i1, i64
      } else {
        scf.yield %false, %f : i1, i64
      }
      scf.condition(%s#0) %s#1 : i64
    } do {
    ^bb0(%f1: i64):
      scf.yield %f1 : i64
    }
    return %r : i64
  }

  // Partitions [b, e) around the pivot a[b] with elements equal to the
  // pivot on the left.  Used when a[b-1] == pivot: everything left of the
  // returned position equals the pivot and is final.
  func.func private @partition_left(%a: !llvm.ptr, %b: i64, %e: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %pivot_p = llvm.getelementptr %a[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pivot = llvm.load %pivot_p : !llvm.ptr -> i64
    %l0 = func.call @scan_le(%a, %e, %pivot) : (!llvm.ptr, i64, i64) -> i64
    %lp = arith.addi %l0, %c1 : i64
    %last_is_e = arith.cmpi eq, %lp, %e : i64
    %ceil = arith.select %last_is_e, %l0, %cm1 : i64
    %f0 = func.call @scan_gt(%a, %b, %pivot, %ceil) : (!llvm.ptr, i64, i64, i64) -> i64
    %r:2 = scf.while (%f = %f0, %l = %l0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi slt, %f, %l : i64
      scf.condition(%go) %f, %l : i64, i64
    } do {
    ^bb0(%f: i64, %l: i64):
      func.call @swap(%a, %f, %l) : (!llvm.ptr, i64, i64) -> ()
      %l2 = func.call @scan_le(%a, %l, %pivot) : (!llvm.ptr, i64, i64) -> i64
      %f2 = func.call @scan_gt(%a, %f, %pivot, %cm1) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %f2, %l2 : i64, i64
    }
    %v_p = llvm.getelementptr %a[%r#1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %v_p : !llvm.ptr -> i64
    llvm.store %v, %pivot_p : i64, !llvm.ptr
    llvm.store %pivot, %v_p : i64, !llvm.ptr
    return %r#1 : i64
  }

  // Insertion sort of [b, e) that gives up once more than 8 elements have
  // been moved.  Returns whether the range is sorted.
  func.func private @partial_insertion_sort(%a: !llvm.ptr, %b: i64, %e: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %true = arith.constant true
    %empty = arith.cmpi eq, %b, %e : i64
    %res = scf.if %empty -> (i1) {
      scf.yield %true : i1
    } else {
      %b1 = arith.addi %b, %c1 : i64
      %r:2 = scf.while (%cur = %b1, %lim = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %cur, %e : i64
        %under = arith.cmpi ule, %lim, %c8 : i64
        %go = arith.andi %more, %under : i1
        scf.condition(%go) %cur, %lim : i64, i64
      } do {
      ^bb0(%cur: i64, %lim: i64):
        %curm = arith.subi %cur, %c1 : i64
        %x_p = llvm.getelementptr %a[%cur] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %x_p : !llvm.ptr -> i64
        %y_p = llvm.getelementptr %a[%curm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %y = llvm.load %y_p : !llvm.ptr -> i64
        %lt = arith.cmpi ult, %x, %y : i64
        %nl = scf.if %lt -> (i64) {
          %s = scf.while (%sift = %cur) : (i64) -> i64 {
            %sm = arith.subi %sift, %c1 : i64
            %pv_p = llvm.getelementptr %a[%sm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %pv = llvm.load %pv_p : !llvm.ptr -> i64
            %sp = llvm.getelementptr %a[%sift] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %pv, %sp : i64, !llvm.ptr
            %notb = arith.cmpi ne, %sm, %b : i64
            %c = scf.if %notb -> (i1) {
              %smm = arith.subi %sm, %c1 : i64
              %w_p = llvm.getelementptr %a[%smm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %w = llvm.load %w_p : !llvm.ptr -> i64
              %less = arith.cmpi ult, %x, %w : i64
              scf.yield %less : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%c) %sm : i64
          } do {
          ^bb0(%sm: i64):
            scf.yield %sm : i64
          }
          %hole = llvm.getelementptr %a[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %x, %hole : i64, !llvm.ptr
          %moved = arith.subi %cur, %s : i64
          %lim1 = arith.addi %lim, %moved : i64
          scf.yield %lim1 : i64
        } else {
          scf.yield %lim : i64
        }
        %cur1 = arith.addi %cur, %c1 : i64
        scf.yield %cur1, %nl : i64, i64
      }
      %done = arith.cmpi sge, %r#0, %e : i64
      scf.yield %done : i1
    }
    return %res : i1
  }

  // Max-heap sift-down of q[i] within q[0, n).
  func.func private @sift_down(%q: !llvm.ptr, %i0: i64, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %r = scf.while (%i = %i0) : (i64) -> i64 {
      %l2 = arith.muli %i, %c2 : i64
      %child = arith.addi %l2, %c1 : i64
      %has = arith.cmpi slt, %child, %n : i64
      %s:2 = scf.if %has -> (i1, i64) {
        %right = arith.addi %child, %c1 : i64
        %hasr = arith.cmpi slt, %right, %n : i64
        %pick = scf.if %hasr -> (i64) {
          %lv_p = llvm.getelementptr %q[%child] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %lv = llvm.load %lv_p : !llvm.ptr -> i64
          %rv_p = llvm.getelementptr %q[%right] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %rv = llvm.load %rv_p : !llvm.ptr -> i64
          %rb = arith.cmpi ult, %lv, %rv : i64
          %c = arith.select %rb, %right, %child : i64
          scf.yield %c : i64
        } else {
          scf.yield %child : i64
        }
        %iv_p = llvm.getelementptr %q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %iv = llvm.load %iv_p : !llvm.ptr -> i64
        %cv_p = llvm.getelementptr %q[%pick] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cv = llvm.load %cv_p : !llvm.ptr -> i64
        %down = arith.cmpi ult, %iv, %cv : i64
        scf.if %down {
          llvm.store %cv, %iv_p : i64, !llvm.ptr
          llvm.store %iv, %cv_p : i64, !llvm.ptr
        }
        scf.yield %down, %pick : i1, i64
      } else {
        scf.yield %false, %i : i1, i64
      }
      scf.condition(%s#0) %s#1 : i64
    } do {
    ^bb0(%i1: i64):
      scf.yield %i1 : i64
    }
    return
  }

  // Heapsort of [b, e) (Williams 1964): O(n log n) worst case fallback.
  func.func private @heapsort(%a: !llvm.ptr, %b: i64, %e: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %q = llvm.getelementptr %a[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %n = arith.subi %e, %b : i64
    %half = arith.divui %n, %c2 : i64
    scf.for %j = %c0 to %half step %c1 : i64 {
      %jr = arith.subi %half, %j : i64
      %i = arith.subi %jr, %c1 : i64
      func.call @sift_down(%q, %i, %n) : (!llvm.ptr, i64, i64) -> ()
    }
    %nm = arith.subi %n, %c1 : i64
    scf.for %j = %c0 to %nm step %c1 : i64 {
      %end = arith.subi %nm, %j : i64
      func.call @swap(%q, %c0, %end) : (!llvm.ptr, i64, i64) -> ()
      func.call @sift_down(%q, %c0, %end) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Swaps that break a pattern after a bad partition of size m starting at
  // s (towards larger indices) and ending at t (exclusive, towards smaller
  // indices): pdqsort.h's shuffle of one side.
  func.func private @break_pattern(%a: !llvm.ptr, %s: i64, %t: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %m = arith.subi %t, %s : i64
    %big = arith.cmpi sge, %m, %c16 : i64
    scf.if %big {
      %q = arith.divui %m, %c4 : i64
      %sq = arith.addi %s, %q : i64
      func.call @swap(%a, %s, %sq) : (!llvm.ptr, i64, i64) -> ()
      %t1 = arith.subi %t, %c1 : i64
      %tq = arith.subi %t, %q : i64
      func.call @swap(%a, %t1, %tq) : (!llvm.ptr, i64, i64) -> ()
      %huge = arith.cmpi sgt, %m, %c128 : i64
      scf.if %huge {
        %s1 = arith.addi %s, %c1 : i64
        %s2 = arith.addi %s, %c2 : i64
        %sq1 = arith.addi %sq, %c1 : i64
        %sq2 = arith.addi %sq, %c2 : i64
        func.call @swap(%a, %s1, %sq1) : (!llvm.ptr, i64, i64) -> ()
        func.call @swap(%a, %s2, %sq2) : (!llvm.ptr, i64, i64) -> ()
        %t2 = arith.subi %t, %c2 : i64
        %t3 = arith.subi %t, %c3 : i64
        %tq1 = arith.subi %tq, %c1 : i64
        %tq2 = arith.subi %tq, %c2 : i64
        func.call @swap(%a, %t2, %tq1) : (!llvm.ptr, i64, i64) -> ()
        func.call @swap(%a, %t3, %tq2) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Places the pivot at a[b]: median of a[b], a[b+n/2], a[e-1], or Tukey's
  // ninther for n > 128.  Afterwards some a[j] >= pivot with j > b exists
  // (a sentinel for partition_right).
  func.func private @choose_pivot(%a: !llvm.ptr, %b: i64, %e: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %n = arith.subi %e, %b : i64
    %h = arith.divui %n, %c2 : i64
    %mid = arith.addi %b, %h : i64
    %e1 = arith.subi %e, %c1 : i64
    %big = arith.cmpi sgt, %n, %c128 : i64
    scf.if %big {
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %e2 = arith.subi %e, %c2 : i64
      %e3 = arith.subi %e, %c3 : i64
      %m1 = arith.subi %mid, %c1 : i64
      %p1 = arith.addi %mid, %c1 : i64
      func.call @sort3(%a, %b, %mid, %e1) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @sort3(%a, %b1, %m1, %e2) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @sort3(%a, %b2, %p1, %e3) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @sort3(%a, %m1, %mid, %p1) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @swap(%a, %b, %mid) : (!llvm.ptr, i64, i64) -> ()
    } else {
      func.call @sort3(%a, %mid, %b, %e1) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return
  }

  // One partitioning step on [b, e) of more than 16 elements.  Returns
  // (continue, next b, next e, next bad, next leftmost); the smaller
  // partition has already been sorted recursively.
  func.func private @pdq_step(%a: !llvm.ptr, %b: i64, %e: i64, %bad: i64, %leftmost: i1) -> (i1, i64, i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %false = arith.constant false
    func.call @choose_pivot(%a, %b, %e) : (!llvm.ptr, i64, i64) -> ()
    // Predecessor equal to the pivot: drop the run of equal elements.
    %eq = scf.if %leftmost -> (i1) {
      scf.yield %false : i1
    } else {
      %bm = arith.subi %b, %c1 : i64
      %pv_p = llvm.getelementptr %a[%bm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pv = llvm.load %pv_p : !llvm.ptr -> i64
      %v_p = llvm.getelementptr %a[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %v_p : !llvm.ptr -> i64
      %same = arith.cmpi uge, %pv, %v : i64
      scf.yield %same : i1
    }
    %res:5 = scf.if %eq -> (i1, i64, i64, i64, i1) {
      %pl = func.call @partition_left(%a, %b, %e) : (!llvm.ptr, i64, i64) -> i64
      %nb = arith.addi %pl, %c1 : i64
      scf.yield %true, %nb, %e, %bad, %leftmost : i1, i64, i64, i64, i1
    } else {
      %pr:2 = func.call @partition_right(%a, %b, %e) : (!llvm.ptr, i64, i64) -> (i64, i1)
      %n = arith.subi %e, %b : i64
      %pp1 = arith.addi %pr#0, %c1 : i64
      %ls = arith.subi %pr#0, %b : i64
      %rs = arith.subi %e, %pp1 : i64
      %eighth = arith.divui %n, %c8 : i64
      %lsmall = arith.cmpi slt, %ls, %eighth : i64
      %rsmall = arith.cmpi slt, %rs, %eighth : i64
      %unbalanced = arith.ori %lsmall, %rsmall : i1
      // (finished, bad)
      %st:2 = scf.if %unbalanced -> (i1, i64) {
        %bad1 = arith.subi %bad, %c1 : i64
        %out = arith.cmpi eq, %bad1, %c0 : i64
        scf.if %out {
          func.call @heapsort(%a, %b, %e) : (!llvm.ptr, i64, i64) -> ()
        } else {
          func.call @break_pattern(%a, %b, %pr#0) : (!llvm.ptr, i64, i64) -> ()
          func.call @break_pattern(%a, %pp1, %e) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %out, %bad1 : i1, i64
      } else {
        %fin = scf.if %pr#1 -> (i1) {
          %l = func.call @partial_insertion_sort(%a, %b, %pr#0) : (!llvm.ptr, i64, i64) -> i1
          %r = scf.if %l -> (i1) {
            %rr = func.call @partial_insertion_sort(%a, %pp1, %e) : (!llvm.ptr, i64, i64) -> i1
            scf.yield %rr : i1
          } else {
            scf.yield %false : i1
          }
          scf.yield %r : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %fin, %bad : i1, i64
      }
      %more = arith.xori %st#0, %true : i1
      %nx:4 = scf.if %st#0 -> (i64, i64, i64, i1) {
        scf.yield %b, %e, %st#1, %leftmost : i64, i64, i64, i1
      } else {
        // Recurse into the smaller side, continue with the larger.
        %leftfirst = arith.cmpi slt, %ls, %rs : i64
        %side:4 = scf.if %leftfirst -> (i64, i64, i64, i1) {
          func.call @pdq_loop(%a, %b, %pr#0, %st#1, %leftmost) : (!llvm.ptr, i64, i64, i64, i1) -> ()
          scf.yield %pp1, %e, %st#1, %false : i64, i64, i64, i1
        } else {
          func.call @pdq_loop(%a, %pp1, %e, %st#1, %false) : (!llvm.ptr, i64, i64, i64, i1) -> ()
          scf.yield %b, %pr#0, %st#1, %leftmost : i64, i64, i64, i1
        }
        scf.yield %side#0, %side#1, %side#2, %side#3 : i64, i64, i64, i1
      }
      scf.yield %more, %nx#0, %nx#1, %nx#2, %nx#3 : i1, i64, i64, i64, i1
    }
    return %res#0, %res#1, %res#2, %res#3, %res#4 : i1, i64, i64, i64, i1
  }

  // Sorts [b, e).  %leftmost: no element precedes b (otherwise a[b-1] is a
  // former pivot <= every element of the range).
  func.func private @pdq_loop(%a: !llvm.ptr, %b0: i64, %e0: i64, %bad0: i64, %left0: i1) {
    %c16 = arith.constant 16 : i64
    %r:4 = scf.while (%b = %b0, %e = %e0, %bad = %bad0, %left = %left0) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
      %n = arith.subi %e, %b : i64
      %large = arith.cmpi sgt, %n, %c16 : i64
      scf.condition(%large) %b, %e, %bad, %left : i64, i64, i64, i1
    } do {
    ^bb0(%b: i64, %e: i64, %bad: i64, %left: i1):
      %s:5 = func.call @pdq_step(%a, %b, %e, %bad, %left) : (!llvm.ptr, i64, i64, i64, i1) -> (i1, i64, i64, i64, i1)
      // A finished range continues as the empty range [e, e).
      %nb = arith.select %s#0, %s#1, %e : i64
      scf.yield %nb, %s#2, %s#3, %s#4 : i64, i64, i64, i1
    }
    %n = arith.subi %r#1, %r#0 : i64
    %q = llvm.getelementptr %a[%r#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.call @sort16_u64(%q, %n) : (!llvm.ptr, i64) -> ()
    return
  }

  // Length of the longest prefix of a[0, n) (n >= 2) in which every
  // adjacent pair satisfies pair(x, y): x <= y when %up, else x >= y.
  func.func private @run_len(%a: !llvm.ptr, %n: i64, %up: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = scf.while (%i = %c1) : (i64) -> i64 {
      %in = arith.cmpi ult, %i, %n : i64
      %ok = scf.if %in -> (i1) {
        %im = arith.subi %i, %c1 : i64
        %x_p = llvm.getelementptr %a[%im] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %x_p : !llvm.ptr -> i64
        %y_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %y = llvm.load %y_p : !llvm.ptr -> i64
        %le = arith.cmpi ule, %x, %y : i64
        %ge = arith.cmpi uge, %x, %y : i64
        %p = arith.select %up, %le, %ge : i1
        scf.yield %p : i1
      } else {
        scf.yield %in : i1
      }
      scf.condition(%ok) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %r : i64
  }

  func.func @sort_u64(%a: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %true = arith.constant true
    %false = arith.constant false
    %rmin = layout.constant @SORT_RADIX_MIN
    %tiny = arith.cmpi ule, %n, %c16 : i64
    scf.if %tiny {
      llvm.call @sort16_u64(%a, %n) : (!llvm.ptr, i64) -> ()
    } else {
      %asc = func.call @run_len(%a, %n, %true) : (!llvm.ptr, i64, i1) -> i64
      %ascend = arith.cmpi eq, %asc, %n : i64
      // A descending run is checked only when the first pair descends.
      %firstdesc = arith.cmpi eq, %asc, %c1 : i64
      %descend = scf.if %firstdesc -> (i1) {
        %d = func.call @run_len(%a, %n, %false) : (!llvm.ptr, i64, i1) -> i64
        %all = arith.cmpi eq, %d, %n : i64
        scf.yield %all : i1
      } else {
        scf.yield %false : i1
      }
      scf.if %ascend {
      } else {
        scf.if %descend {
          %h = arith.divui %n, %c2 : i64
          %nm = arith.subi %n, %c1 : i64
          scf.for %i = %c0 to %h step %c1 : i64 {
            %j = arith.subi %nm, %i : i64
            func.call @swap(%a, %i, %j) : (!llvm.ptr, i64, i64) -> ()
          }
        } else {
          %big = arith.cmpi uge, %n, %rmin : i64
          %done = scf.if %big -> (i1) {
            %ok = llvm.call @radix_sort_u64(%a, %n) : (!llvm.ptr, i64) -> i1
            scf.yield %ok : i1
          } else {
            scf.yield %false : i1
          }
          // Below the crossover, or no memory for radix sort's buffer.
          scf.if %done {
          } else {
            %lz = math.ctlz %n : i64
            %lg = arith.subi %c63, %lz : i64
            func.call @pdq_loop(%a, %c0, %n, %lg, %true) : (!llvm.ptr, i64, i64, i64, i1) -> ()
          }
        }
      }
    }
    return
  }

  func.func @median_u64(%a: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    func.call @sort_u64(%a, %n) : (!llvm.ptr, i64) -> ()
    %nm = arith.subi %n, %c1 : i64
    %il = arith.divui %nm, %c2 : i64
    %ih = arith.divui %n, %c2 : i64
    %pl = llvm.getelementptr %a[%il] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ph = llvm.getelementptr %a[%ih] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %lo = llvm.load %pl : !llvm.ptr -> i64
    %hi = llvm.load %ph : !llvm.ptr -> i64
    %d = arith.subi %hi, %lo : i64
    %h = arith.divui %d, %c2 : i64
    %m = arith.addi %lo, %h : i64
    return %m : i64
  }
}
