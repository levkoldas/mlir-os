// Work-stealing deque (spec 4.2, 5.1 "Chase-Lev-family deque"): Chase &
// Lev, "Dynamic Circular Work-Stealing Deque", SPAA 2005, in the C11
// formulation of Le, Pop, Cohen & Zappa Nardelli, "Correct and Efficient
// Work-Stealing for Weak Memory Models", PPoPP 2013 (Fig. 1, with the
// memory orders proved there).  One owner pushes and takes at the bottom;
// any number of thieves steal at the top with a CAS on `top`.  The owner
// races thieves only for the last item (CAS in take).
//
// Mapping of the paper's orders to LLVM atomics: relaxed -> monotonic,
// consume -> acquire, fences and the CASes seq_cst.  top and bottom are
// signed 64-bit counters (bottom - 1 may be below top), so they never wrap.
//
// Growth: a full deque doubles its circular array (copying [top, bottom))
// and publishes it with a release store.  Thieves may still read the old
// array, so it is freed through RCU (sync/rcu.mlir, QSBR) after the push
// that retired it has finished: a thief must steal inside a read-side
// section (rcu_read_lock or interrupts disabled), during which its CPU
// reports no quiescent state.  The array never shrinks.
//
// Complexity: push O(1) amortized (a growth copies the live items once,
// total O(n) over n pushes), take O(1), steal O(1) and lock-free (a steal
// that loses a CAS returns DEQUE_ABORT and may retry); space O(c) for
// capacity c <= 2 * the largest size reached (>= 256), plus retired arrays
// until a grace period passes.
//
// Items are nonzero i64 values other than -1 (pointers, optionally tagged).
// The owner side is not reentrant: one thread at a time (the scheduler's
// per-CPU deques are owned by their CPU with interrupts disabled).
//
// Deque: @deque (guest/layout/task.mlir, 192 B, 64-byte aligned, three
// cache lines so the thieves' CAS on top does not share a line with the
// owner's bottom).  The array is exactly capacity * 8 bytes, a power of two
// (256 slots, 2 KiB, first), so it fills its slab object or page block
// with nothing wasted.  Its capacity lives in the header next to it: the
// header's array word is the array address | log2(capacity) (arrays are at
// least 64-byte aligned: 2 KiB slab objects sit at 64 + k * 2 KiB, larger
// arrays are page blocks), so a thief gets the array and its mask from one
// atomic load and never pairs a new array with an old mask.
//
// An all-zero @deque is empty; its array is allocated by deque_reserve or
// on the first push.  The scheduler reserves each CPU's array before the
// CPU goes online (sched/idle.mlir sched_idle), so a wake-up publishing
// in interrupt context allocates only to grow a deque.  The scheduler's
// per-CPU deques live for the whole run, so arrays are never freed except
// when retired by growth.
//
//   deque_reserve(q) -> i1           owner; gives an array-less deque its
//                                    first array (true when it has one)
//   deque_push(q, item) -> i1        owner; false when full and the larger
//                                    array could not be allocated
//   deque_take(q) -> item | 0        owner; newest item (LIFO)
//   deque_take_if(q, item) -> i1     owner; takes the newest item only if
//                                    it is `item`
//   deque_peek(q) -> item | 0        owner; the newest item, not taken (a
//                                    thief may still take it)
//   deque_steal(q) -> item | 0 | -1  thief; oldest item (FIFO), 0 empty,
//                                    -1 (DEQUE_ABORT) lost a race
//   deque_size(q) -> n               approximate (racy) item count
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.mlir.global internal constant @msg_align("deque: array not 64-byte aligned:\00")

  func.func private @top_p(%q: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %q, @deque::@top : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @bottom_p(%q: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %q, @deque::@bottom : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @array_p(%q: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %q, @deque::@array : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @retired_p(%q: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %q, @deque::@retired : !llvm.ptr
    return %p : !llvm.ptr
  }
  // Array word w: address | log2(capacity).
  func.func private @base(%w: i64) -> !llvm.ptr {
    %low = arith.constant 63 : i64
    %all = arith.constant -1 : i64
    %hi = arith.xori %low, %all : i64
    %b = arith.andi %w, %hi : i64
    %p = llvm.inttoptr %b : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @mask(%w: i64) -> i64 {
    %low = arith.constant 63 : i64
    %c1 = arith.constant 1 : i64
    %lg = arith.andi %w, %low : i64
    %cap = arith.shli %c1, %lg : i64
    %m = arith.subi %cap, %c1 : i64
    return %m : i64
  }
  // Address of the slot for index i in array word w.
  func.func private @slot(%w: i64, %i: i64) -> !llvm.ptr {
    %m = func.call @mask(%w) : (i64) -> i64
    %k = arith.andi %i, %m : i64
    %a = func.call @base(%w) : (i64) -> !llvm.ptr
    %p = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @deque_size(%q: !llvm.ptr) -> i64 {
    %tp = func.call @top_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %bp = func.call @bottom_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %t = llvm.load %tp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %b = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = arith.subi %b, %t : i64
    %c0 = arith.constant 0 : i64
    %n = arith.maxsi %d, %c0 : i64
    return %n : i64
  }

  // Owner: an all-zero deque gets its first array, published like a
  // growth's (release store); a deque that has one is left alone.  True
  // when the deque has an array.  O(1) plus one allocation.
  func.func @deque_reserve(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %ap = func.call @array_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %a0 = llvm.load %ap atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %none = arith.cmpi eq, %a0, %c0 : i64
    %ok = scf.if %none -> (i1) {
      %w = func.call @grow(%c0, %c0, %c0) : (i64, i64, i64) -> i64
      %got = arith.cmpi ne, %w, %c0 : i64
      scf.if %got {
        llvm.store %w, %ap atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      scf.yield %got : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    return %ok : i1
  }

  // Owner: the word of a twice larger array holding [t, b) of the array
  // word `old` (0: the first array, DEQUE_MIN_LOG); 0 when memory runs out.
  // Copies are relaxed: the release store of the array word publishes
  // them.
  func.func private @grow(%old: i64, %t: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %low = arith.constant 63 : i64
    %first = arith.cmpi eq, %old, %c0 : i64
    %minlg = layout.constant @DEQUE_MIN_LOG
    %oldlg = arith.andi %old, %low : i64
    %grown = arith.addi %oldlg, %c1 : i64
    %lg = arith.select %first, %minlg, %grown : i64
    %cap = arith.shli %c1, %lg : i64
    %bytes = arith.muli %cap, %c8 : i64
    %a = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %oom.z = llvm.mlir.zero : !llvm.ptr
    %oom = llvm.icmp "eq" %a, %oom.z : !llvm.ptr
    %ai = llvm.ptrtoint %a : !llvm.ptr to i64
    %mis = arith.andi %ai, %low : i64
    %bad = arith.cmpi ne, %mis, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_align : !llvm.ptr
      llvm.call @r0_panic(%m, %ai) : (!llvm.ptr, i64) -> ()
    }
    %tagged = arith.ori %ai, %lg : i64
    %w = arith.select %oom, %c0, %tagged : i64
    %copy = arith.cmpi ne, %w, %c0 : i64
    %notfirst = arith.cmpi ne, %old, %c0 : i64
    %go = arith.andi %copy, %notfirst : i1
    scf.if %go {
      scf.for %i = %t to %b step %c1 : i64 {
        %sp = func.call @slot(%old, %i) : (i64, i64) -> !llvm.ptr
        %x = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %dp = func.call @slot(%w, %i) : (i64, i64) -> !llvm.ptr
        llvm.store %x, %dp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
    }
    return %w : i64
  }

  // push (Le et al. Fig. 1): b = bottom; t = top (acquire); grow if
  // b - t >= capacity; slot[b] = x; release fence; bottom = b + 1.
  func.func @deque_push(%q: !llvm.ptr, %x: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %tp = func.call @top_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %bp = func.call @bottom_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %ap = func.call @array_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %b = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %t = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %a0 = llvm.load %ap atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %none = arith.cmpi eq, %a0, %c0 : i64
    %used = arith.subi %b, %t : i64
    %mask = func.call @mask(%a0) : (i64) -> i64
    %over = arith.cmpi sgt, %used, %mask : i64
    %full = arith.ori %none, %over : i1
    %a = scf.if %full -> (i64) {
      %na = func.call @grow(%a0, %t, %b) : (i64, i64, i64) -> i64
      %oom = arith.cmpi eq, %na, %c0 : i64
      scf.if %oom {
      } else {
        llvm.store %na, %ap atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %rp = func.call @retired_p(%q) : (!llvm.ptr) -> !llvm.ptr
        %oldp = func.call @base(%a0) : (i64) -> !llvm.ptr
        llvm.store %oldp, %rp : !llvm.ptr, !llvm.ptr
      }
      scf.yield %na : i64
    } else {
      scf.yield %a0 : i64
    }
    %failed = arith.cmpi eq, %a, %c0 : i64
    %ok = scf.if %failed -> (i1) {
      scf.yield %false : i1
    } else {
      %sp = func.call @slot(%a, %b) : (i64, i64) -> !llvm.ptr
      llvm.store %x, %sp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.fence release
      %b1 = arith.addi %b, %c1 : i64
      llvm.store %b1, %bp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      // The push is complete: hand a replaced array to RCU.  call_rcu may
      // re-enter the owner (a wake-up pushing onto this deque), which is
      // safe only now.
      %rp = func.call @retired_p(%q) : (!llvm.ptr) -> !llvm.ptr
      %old = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %noold.z = llvm.mlir.zero : !llvm.ptr
      %noold = llvm.icmp "eq" %old, %noold.z : !llvm.ptr
      scf.if %noold {
      } else {
        %z = llvm.mlir.zero : !llvm.ptr
        llvm.store %z, %rp : !llvm.ptr, !llvm.ptr
        %fr = llvm.mlir.addressof @free : !llvm.ptr
        llvm.call @call_rcu(%fr, %old) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %true : i1
    }
    return %ok : i1
  }

  // take (Le et al. Fig. 1) once bottom has been lowered to b and `a` read:
  // returns the item at b, or 0 when the deque was empty or a thief won
  // the last item.
  func.func private @take_at(%q: !llvm.ptr, %a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tp = func.call @top_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %bp = func.call @bottom_p(%q) : (!llvm.ptr) -> !llvm.ptr
    llvm.store %b, %bp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.fence seq_cst
    %t = llvm.load %tp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %b1 = arith.addi %b, %c1 : i64
    %nonempty = arith.cmpi sle, %t, %b : i64
    %r = scf.if %nonempty -> (i64) {
      %sp = func.call @slot(%a, %b) : (i64, i64) -> !llvm.ptr
      %x = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %last = arith.cmpi eq, %t, %b : i64
      %y = scf.if %last -> (i64) {
        %t1 = arith.addi %t, %c1 : i64
        %pair = llvm.cmpxchg %tp, %t, %t1 seq_cst monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        llvm.store %b1, %bp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        %v = arith.select %won, %x, %c0 : i64
        scf.yield %v : i64
      } else {
        scf.yield %x : i64
      }
      scf.yield %y : i64
    } else {
      llvm.store %b1, %bp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @deque_take(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ap = func.call @array_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %a = llvm.load %ap atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %none = arith.cmpi eq, %a, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %bp = func.call @bottom_p(%q) : (!llvm.ptr) -> !llvm.ptr
      %b0 = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %b = arith.subi %b0, %c1 : i64
      %x = func.call @take_at(%q, %a, %b) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Only the owner writes slots, so the bottom slot can be compared before
  // bottom is lowered; a stale slot of an empty deque that happens to equal
  // `item` is rejected by take_at.
  func.func @deque_take_if(%q: !llvm.ptr, %item: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %ap = func.call @array_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %a = llvm.load %ap atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %none = arith.cmpi eq, %a, %c0 : i64
    %r = scf.if %none -> (i1) {
      scf.yield %false : i1
    } else {
      %bp = func.call @bottom_p(%q) : (!llvm.ptr) -> !llvm.ptr
      %b0 = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %b = arith.subi %b0, %c1 : i64
      %sp = func.call @slot(%a, %b) : (i64, i64) -> !llvm.ptr
      %x = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %match = arith.cmpi eq, %x, %item : i64
      %got = scf.if %match -> (i1) {
        %y = func.call @take_at(%q, %a, %b) : (!llvm.ptr, i64, i64) -> i64
        %ok = arith.cmpi eq, %y, %item : i64
        scf.yield %ok : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %got : i1
    }
    return %r : i1
  }

  // Only the owner writes slots and bottom, so the newest slot can be read
  // without lowering bottom; a thief taking that item meanwhile makes the
  // owner's next deque_take return 0.
  func.func @deque_peek(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ap = func.call @array_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %a = llvm.load %ap atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %tp = func.call @top_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %bp = func.call @bottom_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %b0 = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %t = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %b = arith.subi %b0, %c1 : i64
    %some = arith.cmpi sle, %t, %b : i64
    %has = arith.cmpi ne, %a, %c0 : i64
    %ok = arith.andi %some, %has : i1
    %r = scf.if %ok -> (i64) {
      %sp = func.call @slot(%a, %b) : (i64, i64) -> !llvm.ptr
      %x = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // steal (Le et al. Fig. 1): t = top (acquire); seq_cst fence; b = bottom
  // (acquire); if t < b: a = array (consume), x = slot[t], CAS top t -> t+1.
  func.func @deque_steal(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %abort = arith.constant -1 : i64
    %tp = func.call @top_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %bp = func.call @bottom_p(%q) : (!llvm.ptr) -> !llvm.ptr
    %t = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    llvm.fence seq_cst
    %b = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %nonempty = arith.cmpi slt, %t, %b : i64
    %r = scf.if %nonempty -> (i64) {
      %ap = func.call @array_p(%q) : (!llvm.ptr) -> !llvm.ptr
      %a = llvm.load %ap atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %sp = func.call @slot(%a, %t) : (i64, i64) -> !llvm.ptr
      %x = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %t1 = arith.addi %t, %c1 : i64
      %pair = llvm.cmpxchg %tp, %t, %t1 seq_cst monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      %v = arith.select %won, %x, %abort : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
