// Roaring bitmaps of unsigned 64-bit keys (D. Lemire, O. Kaser, N. Kurz,
// L. Deri, C. O'Hara, F. Saint-Jacques, G. Ssi-Yan-Kai, "Roaring Bitmaps:
// Implementation of an Optimized Software Library", Software: Practice and
// Experience 48(4), 2018; S. Chambi, D. Lemire, O. Kaser, R. Godin,
// "Better bitmap performance with Roaring bitmaps", SPE 46(5), 2016).
//
// A key's low 16 bits live in a container chosen by its high 48 bits, as
// in CRoaring's roaring64 (which indexes the 48-bit high parts with an
// adaptive radix tree; these bitmaps are built in bulk and combined, never
// updated in place, so a sorted array of high parts serves).  Containers
// (@rcont, guest/layout/roaring.mlir):
//   array   sorted u16[card], card <= @ROAR_ARRAY_MAX (4096): 2 card bytes
//   bitmap  u64[1024] (8 KiB) for card > 4096
//   run     (start, length - 1) u16 pairs, 4 bytes per run, produced by
//           roaring_optimize where smaller than the array or bitmap form
// so a container never takes more than 8 KiB, and a dense or clustered
// set (consecutive object ids) costs a few bytes per run.
//
//   roaring_from_sorted(keys, n) -> bitmap | null (no memory): keys
//       ascending (repeats allowed); per container the distinct low parts
//       become an array, or set bits of a bitmap past 4096
//   roaring_and(a, b), roaring_or(a, b) -> new bitmap | null: containers
//       with equal high parts are combined (a key in only one operand is
//       copied by OR, dropped by AND):
//         array AND array  merge, or galloping (exponential then binary
//                          search of the larger array from the last hit)
//                          when one is 64 times smaller (Culpepper and
//                          Moffat; CRoaring's intersect_skewed_uint16)
//         array AND bitmap one bit probe per array value
//         bitmap AND bitmap word ANDs with popcount; at most 4096 bits
//                          become an array
//         array OR array   merge when the sum fits an array, else as
//                          bitmaps
//         bitmap OR any    word ORs with popcount
//       a run operand is first expanded to bitmap words (O(1024 + runs))
//   roaring_optimize(r) -> 0 | -ENOMEM: each array or bitmap container
//       whose run form (4 bytes per run) is smaller becomes runs
//   roaring_cardinality(r) -> keys
//   roaring_foreach(r, cb, cx) -> 0 | cb's first nonzero result:
//       cb(cx, key) -> i64 for every key in ascending order
//   roaring_free(r)
// Parallel forms (RoaringBitmap's ParallelAggregation, Lemire et al.:
// containers of different high parts are independent):
//   from_sorted: from @ROAR_FROM_PAR_MIN keys on, the group starts (keys
//     whose high part differs from the previous key's) are counted per
//     @ROAR_KEY_CHUNK keys, offset by a parallel exclusive scan
//     (algo/scan.mlir) and written per chunk, then every group's container
//     is built by work.parallel_for into its own slot;
//   AND / OR: a serial merge of the two key arrays lists the output slots
//     (key, container of a or none, container of b or none); from
//     @ROAR_PAR_MIN slots on they are computed by work.parallel_for, each
//     into its own slot; empty results are then dropped in key order.
// Both give the containers the serial order gives (callers that may not
// block, and smaller inputs, run the same steps one after another);
// memory runs out -> null with every container built so far freed.
// Measured (test_roaring_par_bench, method in guest/layout/libpar.mlir;
// speedup = serial / parallel by output containers): AND 4 0.92, 8 0.98, 16
// 0.93, 32 1.06, 64 1.09, 128 1.03, 256 0.93; OR 4 0.99, 8 0.98, 16 0.99, 32
// 1.03, 64 2.02, 128 1.06, 256 0.99; crossover, the cutoff: 32 containers
// (@ROAR_PAR_MIN).  from_sorted by keys (RR-pinned vCPUs, median of 3
// boots): 56680 0.97 (one chunk), 113360 1.41, 226720 1.99, 453439 2.82;
// crossover, the cutoff: 113360 keys, two chunks (@ROAR_FROM_PAR_MIN).
// Costs (C containers, c keys in a container): from_sorted O(n); AND/OR
// O(Ca + Cb) container pairs, each O(ca + cb) for arrays (galloping
// O(cs log(cl / cs))), O(1024) words with a bitmap or run; optimize O(c)
// per array, O(1024 + runs) per bitmap (word-wise run boundaries); foreach
// O(keys + words).  Space: <= 8
// KiB per container plus 40 bytes per container of index.
module {
  func.func private @sched_parallel_ok() -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @scan_exclusive_i64(!llvm.ptr, i64) -> i64

  //===-- helpers ---------------------------------------------------------===//

  func.func private @ld16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %q : !llvm.ptr -> i16
    %w = arith.extui %v : i16 to i64
    return %w : i64
  }
  func.func private @st16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %q : i16, !llvm.ptr
    return
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  func.func private @cont(%r: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %cs = layout.load %r, @roaring::@conts : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @rcont
    %o = arith.muli %i, %sz : i64
    %c = llvm.getelementptr %cs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %c : !llvm.ptr
  }
  func.func private @set_cont(%c: !llvm.ptr, %kind: i64, %card: i64, %len: i64, %data: !llvm.ptr) {
    layout.store %kind, %c, @rcont::@kind : i64, !llvm.ptr
    layout.store %card, %c, @rcont::@card : i64, !llvm.ptr
    layout.store %len, %c, @rcont::@len : i64, !llvm.ptr
    layout.store %data, %c, @rcont::@data : !llvm.ptr, !llvm.ptr
    return
  }
  // Sets bit v of words.
  func.func private @setbit(%w: !llvm.ptr, %v: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %i = arith.shrui %v, %c6 : i64
    %b = arith.andi %v, %c63 : i64
    %m = arith.shli %c1, %b : i64
    %x = func.call @ld64(%w, %i) : (!llvm.ptr, i64) -> i64
    %y = arith.ori %x, %m : i64
    func.call @st64(%w, %i, %y) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // Sets bits s..e (inclusive, s <= e) of words a word at a time
  // (CRoaring's bitset_set_range): the partial first and last words by
  // mask, the words between by stores of all ones.
  func.func private @setrange(%w: !llvm.ptr, %s: i64, %e: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %all = arith.constant -1 : i64
    %ws = arith.shrui %s, %c6 : i64
    %we = arith.shrui %e, %c6 : i64
    %sb = arith.andi %s, %c63 : i64
    %eb = arith.andi %e, %c63 : i64
    %lo = arith.shli %all, %sb : i64
    %top = arith.subi %c63, %eb : i64
    %hi = arith.shrui %all, %top : i64
    %one = arith.cmpi eq, %ws, %we : i64
    scf.if %one {
      %m = arith.andi %lo, %hi : i64
      %x = func.call @ld64(%w, %ws) : (!llvm.ptr, i64) -> i64
      %y = arith.ori %x, %m : i64
      func.call @st64(%w, %ws, %y) : (!llvm.ptr, i64, i64) -> ()
    } else {
      %x = func.call @ld64(%w, %ws) : (!llvm.ptr, i64) -> i64
      %y = arith.ori %x, %lo : i64
      func.call @st64(%w, %ws, %y) : (!llvm.ptr, i64, i64) -> ()
      %ws1 = arith.addi %ws, %c1 : i64
      scf.for %i = %ws1 to %we step %c1 : i64 {
        func.call @st64(%w, %i, %all) : (!llvm.ptr, i64, i64) -> ()
      }
      %u = func.call @ld64(%w, %we) : (!llvm.ptr, i64) -> i64
      %v = arith.ori %u, %hi : i64
      func.call @st64(%w, %we, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  // Bit v of words.
  func.func private @testbit(%w: !llvm.ptr, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %i = arith.shrui %v, %c6 : i64
    %b = arith.andi %v, %c63 : i64
    %x = func.call @ld64(%w, %i) : (!llvm.ptr, i64) -> i64
    %s = arith.shrui %x, %b : i64
    %t = arith.andi %s, %c1 : i64
    %r = arith.cmpi ne, %t, %c0 : i64
    return %r : i1
  }

  // An empty bitmap with room for cap containers (null: no memory).
  func.func private @new_roaring(%cap: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %hs = layout.size @roaring
    %cs = layout.size @rcont
    %per = arith.addi %c8, %cs : i64
    %body = arith.muli %cap, %per : i64
    %total = arith.addi %hs, %body : i64
    %r = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %r, %null : !llvm.ptr
    scf.if %ok {
      %keys = llvm.getelementptr %r[%hs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ko = arith.muli %cap, %c8 : i64
      %conts = llvm.getelementptr %keys[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %c0, %r, @roaring::@n : i64, !llvm.ptr
      layout.store %keys, %r, @roaring::@keys : !llvm.ptr, !llvm.ptr
      layout.store %conts, %r, @roaring::@conts : !llvm.ptr, !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @roaring_free(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %r, @roaring::@n : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %c = func.call @cont(%r, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %d = layout.load %c, @rcont::@data : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%d) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    return
  }

  // Appends container c under key to r (room reserved by new_roaring).
  func.func private @push(%r: !llvm.ptr, %key: i64, %c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %n = layout.load %r, @roaring::@n : !llvm.ptr -> i64
    %keys = layout.load %r, @roaring::@keys : !llvm.ptr -> !llvm.ptr
    func.call @st64(%keys, %n, %key) : (!llvm.ptr, i64, i64) -> ()
    %d = func.call @cont(%r, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %sz = layout.size @rcont
    %cp = llvm.call @memcpy(%d, %c, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %r, @roaring::@n : i64, !llvm.ptr
    return
  }

  //===-- container conversions -------------------------------------------===//

  // Container c from bitmap words of popcount card, taking ownership of
  // words: an array when card <= 4096 (words freed), else the bitmap.
  // Kind 0 for card 0.  Returns 0 | -ENOMEM (words freed).
  func.func private @from_words(%c: !llvm.ptr, %w: !llvm.ptr, %card: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %amax = layout.constant @ROAR_ARRAY_MAX
    %nw = layout.constant @ROAR_WORDS
    %kb = layout.constant @ROAR_BITMAP
    %ka = layout.constant @ROAR_ARRAY
    %empty = arith.cmpi eq, %card, %c0 : i64
    %small = arith.cmpi ule, %card, %amax : i64
    %r = scf.if %empty -> (i64) {
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      func.call @set_cont(%c, %c0, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %r2 = scf.if %small -> (i64) {
        %bytes = arith.muli %card, %c2 : i64
        %arr = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %arr, %null : !llvm.ptr
        %r3 = scf.if %ok -> (i64) {
          %k = scf.for %i = %c0 to %nw step %c1 iter_args(%k0 = %c0) -> (i64) : i64 {
            %x0 = func.call @ld64(%w, %i) : (!llvm.ptr, i64) -> i64
            %base = arith.muli %i, %c64 : i64
            %res:2 = scf.while (%x = %x0, %kk = %k0) : (i64, i64) -> (i64, i64) {
              %more = arith.cmpi ne, %x, %c0 : i64
              scf.condition(%more) %x, %kk : i64, i64
            } do {
            ^bb0(%x: i64, %kk: i64):
              %t = math.cttz %x : i64
              %v = arith.addi %base, %t : i64
              func.call @st16(%arr, %kk, %v) : (!llvm.ptr, i64, i64) -> ()
              %xm = arith.subi %x, %c1 : i64
              %x2 = arith.andi %x, %xm : i64
              %k2 = arith.addi %kk, %c1 : i64
              scf.yield %x2, %k2 : i64, i64
            }
            scf.yield %res#1 : i64
          }
          func.call @set_cont(%c, %ka, %card, %card, %arr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          scf.yield %enomem : i64
        }
        llvm.call @free(%w) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        func.call @set_cont(%c, %kb, %card, %nw, %w) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ORs container c into bitmap words w.
  func.func private @or_into(%c: !llvm.ptr, %w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %nw = layout.constant @ROAR_WORDS
    %ka = layout.constant @ROAR_ARRAY
    %kb = layout.constant @ROAR_BITMAP
    %kind = layout.load %c, @rcont::@kind : !llvm.ptr -> i64
    %len = layout.load %c, @rcont::@len : !llvm.ptr -> i64
    %d = layout.load %c, @rcont::@data : !llvm.ptr -> !llvm.ptr
    %isa = arith.cmpi eq, %kind, %ka : i64
    %isb = arith.cmpi eq, %kind, %kb : i64
    scf.if %isa {
      scf.for %i = %c0 to %len step %c1 : i64 {
        %v = func.call @ld16(%d, %i) : (!llvm.ptr, i64) -> i64
        func.call @setbit(%w, %v) : (!llvm.ptr, i64) -> ()
      }
    } else {
      scf.if %isb {
        scf.for %i = %c0 to %nw step %c1 : i64 {
          %x = func.call @ld64(%d, %i) : (!llvm.ptr, i64) -> i64
          %y = func.call @ld64(%w, %i) : (!llvm.ptr, i64) -> i64
          %z = arith.ori %x, %y : i64
          func.call @st64(%w, %i, %z) : (!llvm.ptr, i64, i64) -> ()
        }
      } else {
        scf.for %j = %c0 to %len step %c1 : i64 {
          %j2 = arith.muli %j, %c2 : i64
          %j21 = arith.addi %j2, %c1 : i64
          %s = func.call @ld16(%d, %j2) : (!llvm.ptr, i64) -> i64
          %l = func.call @ld16(%d, %j21) : (!llvm.ptr, i64) -> i64
          %e = arith.addi %s, %l : i64
          func.call @setrange(%w, %s, %e) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  // Bitmap words of c: its own for a bitmap container (owned = false),
  // else freshly expanded (owned = true; null: no memory).
  func.func private @words_of(%c: !llvm.ptr) -> (!llvm.ptr, i1) {
    %c8k = arith.constant 8192 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = layout.constant @ROAR_BITMAP
    %kind = layout.load %c, @rcont::@kind : !llvm.ptr -> i64
    %isb = arith.cmpi eq, %kind, %kb : i64
    %r:2 = scf.if %isb -> (!llvm.ptr, i1) {
      %d = layout.load %c, @rcont::@data : !llvm.ptr -> !llvm.ptr
      %f = arith.constant false
      scf.yield %d, %f : !llvm.ptr, i1
    } else {
      %w = llvm.call @alloc_zeroed(%c8k) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %w, %null : !llvm.ptr
      scf.if %ok {
        func.call @or_into(%c, %w) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %t = arith.constant true
      scf.yield %w, %t : !llvm.ptr, i1
    }
    return %r#0, %r#1 : !llvm.ptr, i1
  }

  // Deep copy of container s into d.  0 | -ENOMEM.
  func.func private @cont_copy(%s: !llvm.ptr, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8k = arith.constant 8192 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ka = layout.constant @ROAR_ARRAY
    %kb = layout.constant @ROAR_BITMAP
    %kind = layout.load %s, @rcont::@kind : !llvm.ptr -> i64
    %card = layout.load %s, @rcont::@card : !llvm.ptr -> i64
    %len = layout.load %s, @rcont::@len : !llvm.ptr -> i64
    %data = layout.load %s, @rcont::@data : !llvm.ptr -> !llvm.ptr
    %isa = arith.cmpi eq, %kind, %ka : i64
    %isb = arith.cmpi eq, %kind, %kb : i64
    %ab = arith.muli %len, %c2 : i64
    %rb = arith.muli %len, %c4 : i64
    %b1 = arith.select %isa, %ab, %rb : i64
    %bytes = arith.select %isb, %c8k, %b1 : i64
    %p = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %p, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %cp = llvm.call @memcpy(%p, %data, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @set_cont(%d, %kind, %card, %len, %p) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  //===-- AND -------------------------------------------------------------===//

  // First index i in [lo, n) with arr[i] >= v (n if none): exponential
  // probes from lo, then binary search.
  func.func private @gallop(%arr: !llvm.ptr, %lo: i64, %n: i64, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    // Smallest step with arr[lo + step - 1] >= v (or past n).
    %hi = scf.while (%step = %c1) : (i64) -> i64 {
      %at0 = arith.addi %lo, %step : i64
      %at = arith.subi %at0, %c1 : i64
      %inr = arith.cmpi ult, %at, %n : i64
      %less = scf.if %inr -> (i1) {
        %x = func.call @ld16(%arr, %at) : (!llvm.ptr, i64) -> i64
        %l = arith.cmpi ult, %x, %v : i64
        scf.yield %l : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%less) %step : i64
    } do {
    ^bb0(%step: i64):
      %s2 = arith.muli %step, %c2 : i64
      scf.yield %s2 : i64
    }
    // Answer in [lo + hi/2, min(lo + hi, n)).
    %half = arith.divui %hi, %c2 : i64
    %b0 = arith.addi %lo, %half : i64
    %e0 = arith.addi %lo, %hi : i64
    %e = arith.minui %e0, %n : i64
    %r:2 = scf.while (%b = %b0, %t = %e) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ult, %b, %t : i64
      scf.condition(%go) %b, %t : i64, i64
    } do {
    ^bb0(%b: i64, %t: i64):
      %s = arith.addi %b, %t : i64
      %m = arith.divui %s, %c2 : i64
      %x = func.call @ld16(%arr, %m) : (!llvm.ptr, i64) -> i64
      %l = arith.cmpi ult, %x, %v : i64
      %m1 = arith.addi %m, %c1 : i64
      %nb = arith.select %l, %m1, %b : i64
      %nt = arith.select %l, %t, %m : i64
      scf.yield %nb, %nt : i64, i64
    }
    return %r#0 : i64
  }

  // Intersection of sorted arrays x[nx], y[ny] into out; returns its size.
  func.func private @arr_and(%x: !llvm.ptr, %nx: i64, %y: !llvm.ptr, %ny: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %xs = arith.cmpi ule, %nx, %ny : i64
    %s = llvm.select %xs, %x, %y : i1, !llvm.ptr
    %ns = arith.select %xs, %nx, %ny : i64
    %l = llvm.select %xs, %y, %x : i1, !llvm.ptr
    %nl = arith.select %xs, %ny, %nx : i64
    %ns64 = arith.muli %ns, %c64 : i64
    %skewed = arith.cmpi ult, %ns64, %nl : i64
    %k = scf.if %skewed -> (i64) {
      %r:2 = scf.for %i = %c0 to %ns step %c1 iter_args(%j = %c0, %k0 = %c0) -> (i64, i64) : i64 {
        %v = func.call @ld16(%s, %i) : (!llvm.ptr, i64) -> i64
        %jn = func.call @gallop(%l, %j, %nl, %v) : (!llvm.ptr, i64, i64, i64) -> i64
        %inr = arith.cmpi ult, %jn, %nl : i64
        %hit = scf.if %inr -> (i1) {
          %w = func.call @ld16(%l, %jn) : (!llvm.ptr, i64) -> i64
          %e = arith.cmpi eq, %w, %v : i64
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.if %hit {
          func.call @st16(%out, %k0, %v) : (!llvm.ptr, i64, i64) -> ()
        }
        %hi = arith.extui %hit : i1 to i64
        %k1 = arith.addi %k0, %hi : i64
        scf.yield %jn, %k1 : i64, i64
      }
      scf.yield %r#1 : i64
    } else {
      %r:3 = scf.while (%i = %c0, %j = %c0, %k0 = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %a = arith.cmpi ult, %i, %nx : i64
        %b = arith.cmpi ult, %j, %ny : i64
        %go = arith.andi %a, %b : i1
        scf.condition(%go) %i, %j, %k0 : i64, i64, i64
      } do {
      ^bb0(%i: i64, %j: i64, %k0: i64):
        %u = func.call @ld16(%x, %i) : (!llvm.ptr, i64) -> i64
        %v = func.call @ld16(%y, %j) : (!llvm.ptr, i64) -> i64
        %eq = arith.cmpi eq, %u, %v : i64
        %le = arith.cmpi ule, %u, %v : i64
        %ge = arith.cmpi uge, %u, %v : i64
        func.call @st16(%out, %k0, %u) : (!llvm.ptr, i64, i64) -> ()
        %ei = arith.extui %eq : i1 to i64
        %li = arith.extui %le : i1 to i64
        %gi = arith.extui %ge : i1 to i64
        %i1 = arith.addi %i, %li : i64
        %j1 = arith.addi %j, %gi : i64
        %k1 = arith.addi %k0, %ei : i64
        scf.yield %i1, %j1, %k1 : i64, i64, i64
      }
      scf.yield %r#2 : i64
    }
    return %k : i64
  }

  // x AND y into container out (kind 0 when empty).  0 | -ENOMEM.
  func.func private @and_cont(%x: !llvm.ptr, %y: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8k = arith.constant 8192 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ka = layout.constant @ROAR_ARRAY
    %nw = layout.constant @ROAR_WORDS
    %kx = layout.load %x, @rcont::@kind : !llvm.ptr -> i64
    %ky = layout.load %y, @rcont::@kind : !llvm.ptr -> i64
    %xa = arith.cmpi eq, %kx, %ka : i64
    %ya = arith.cmpi eq, %ky, %ka : i64
    %both = arith.andi %xa, %ya : i1
    %one = arith.ori %xa, %ya : i1
    %r = scf.if %one -> (i64) {
      // An array side: the result is an array no larger than it.
      %arr = llvm.select %xa, %x, %y : i1, !llvm.ptr
      %oth = llvm.select %xa, %y, %x : i1, !llvm.ptr
      %na = layout.load %arr, @rcont::@card : !llvm.ptr -> i64
      %ad = layout.load %arr, @rcont::@data : !llvm.ptr -> !llvm.ptr
      %bytes = arith.muli %na, %c2 : i64
      %o = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ook = llvm.icmp "ne" %o, %null : !llvm.ptr
      %r2 = scf.if %ook -> (i64) {
        %k:2 = scf.if %both -> (i64, i64) {
          %nb = layout.load %oth, @rcont::@card : !llvm.ptr -> i64
          %bd = layout.load %oth, @rcont::@data : !llvm.ptr -> !llvm.ptr
          %kk = func.call @arr_and(%ad, %na, %bd, %nb, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %kk, %c0 : i64, i64
        } else {
          %w:2 = func.call @words_of(%oth) : (!llvm.ptr) -> (!llvm.ptr, i1)
          %wok = llvm.icmp "ne" %w#0, %null : !llvm.ptr
          %res:2 = scf.if %wok -> (i64, i64) {
            %kk = scf.for %i = %c0 to %na step %c1 iter_args(%k0 = %c0) -> (i64) : i64 {
              %v = func.call @ld16(%ad, %i) : (!llvm.ptr, i64) -> i64
              %hit = func.call @testbit(%w#0, %v) : (!llvm.ptr, i64) -> i1
              func.call @st16(%o, %k0, %v) : (!llvm.ptr, i64, i64) -> ()
              %hi = arith.extui %hit : i1 to i64
              %k1 = arith.addi %k0, %hi : i64
              scf.yield %k1 : i64
            }
            scf.if %w#1 {
              llvm.call @free(%w#0) : (!llvm.ptr) -> ()
            }
            scf.yield %kk, %c0 : i64, i64
          } else {
            scf.yield %c0, %enomem : i64, i64
          }
          scf.yield %res#0, %res#1 : i64, i64
        }
        %fail = arith.cmpi ne, %k#1, %c0 : i64
        %empty = arith.cmpi eq, %k#0, %c0 : i64
        %drop = arith.ori %fail, %empty : i1
        scf.if %drop {
          llvm.call @free(%o) : (!llvm.ptr) -> ()
          func.call @set_cont(%out, %c0, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        } else {
          func.call @set_cont(%out, %ka, %k#0, %k#0, %o) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        }
        scf.yield %k#1 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %r2 : i64
    } else {
      // Bitmaps and runs: word ANDs.
      %wx:2 = func.call @words_of(%x) : (!llvm.ptr) -> (!llvm.ptr, i1)
      %wy:2 = func.call @words_of(%y) : (!llvm.ptr) -> (!llvm.ptr, i1)
      %o = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
      %n1 = llvm.icmp "eq" %wx#0, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %wy#0, %null : !llvm.ptr
      %n3 = llvm.icmp "eq" %o, %null : !llvm.ptr
      %n12 = arith.ori %n1, %n2 : i1
      %bad = arith.ori %n12, %n3 : i1
      %r2 = scf.if %bad -> (i64) {
        scf.if %n3 {
        } else {
          llvm.call @free(%o) : (!llvm.ptr) -> ()
        }
        scf.yield %enomem : i64
      } else {
        %card = scf.for %i = %c0 to %nw step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %a = func.call @ld64(%wx#0, %i) : (!llvm.ptr, i64) -> i64
          %b = func.call @ld64(%wy#0, %i) : (!llvm.ptr, i64) -> i64
          %v = arith.andi %a, %b : i64
          func.call @st64(%o, %i, %v) : (!llvm.ptr, i64, i64) -> ()
          %p = math.ctpop %v : i64
          %s1 = arith.addi %s, %p : i64
          scf.yield %s1 : i64
        }
        %e = func.call @from_words(%out, %o, %card) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %e : i64
      }
      %true = arith.constant true
      %nn1 = arith.xori %n1, %true : i1
      %freex = arith.andi %wx#1, %nn1 : i1
      scf.if %freex {
        llvm.call @free(%wx#0) : (!llvm.ptr) -> ()
      }
      %nn2 = arith.xori %n2, %true : i1
      %freey = arith.andi %wy#1, %nn2 : i1
      scf.if %freey {
        llvm.call @free(%wy#0) : (!llvm.ptr) -> ()
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- OR --------------------------------------------------------------===//

  // x OR y into container out.  0 | -ENOMEM.
  func.func private @or_cont(%x: !llvm.ptr, %y: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8k = arith.constant 8192 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ka = layout.constant @ROAR_ARRAY
    %amax = layout.constant @ROAR_ARRAY_MAX
    %nw = layout.constant @ROAR_WORDS
    %kx = layout.load %x, @rcont::@kind : !llvm.ptr -> i64
    %ky = layout.load %y, @rcont::@kind : !llvm.ptr -> i64
    %nx = layout.load %x, @rcont::@card : !llvm.ptr -> i64
    %ny = layout.load %y, @rcont::@card : !llvm.ptr -> i64
    %xa = arith.cmpi eq, %kx, %ka : i64
    %ya = arith.cmpi eq, %ky, %ka : i64
    %both = arith.andi %xa, %ya : i1
    %sum = arith.addi %nx, %ny : i64
    %fits = arith.cmpi ule, %sum, %amax : i64
    %merge = arith.andi %both, %fits : i1
    %r = scf.if %merge -> (i64) {
      %xd = layout.load %x, @rcont::@data : !llvm.ptr -> !llvm.ptr
      %yd = layout.load %y, @rcont::@data : !llvm.ptr -> !llvm.ptr
      %bytes = arith.muli %sum, %c2 : i64
      %o = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %o, %null : !llvm.ptr
      %r2 = scf.if %ok -> (i64) {
        %m:3 = scf.while (%i = %c0, %j = %c0, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
          %a = arith.cmpi ult, %i, %nx : i64
          %b = arith.cmpi ult, %j, %ny : i64
          %go = arith.ori %a, %b : i1
          scf.condition(%go) %i, %j, %k : i64, i64, i64
        } do {
        ^bb0(%i: i64, %j: i64, %k: i64):
          %a = arith.cmpi ult, %i, %nx : i64
          %b = arith.cmpi ult, %j, %ny : i64
          %big = arith.constant 65536 : i64
          %u = scf.if %a -> (i64) {
            %v = func.call @ld16(%xd, %i) : (!llvm.ptr, i64) -> i64
            scf.yield %v : i64
          } else {
            scf.yield %big : i64
          }
          %v = scf.if %b -> (i64) {
            %w = func.call @ld16(%yd, %j) : (!llvm.ptr, i64) -> i64
            scf.yield %w : i64
          } else {
            scf.yield %big : i64
          }
          %m = arith.minui %u, %v : i64
          func.call @st16(%o, %k, %m) : (!llvm.ptr, i64, i64) -> ()
          %le = arith.cmpi ule, %u, %v : i64
          %ge = arith.cmpi uge, %u, %v : i64
          %li = arith.extui %le : i1 to i64
          %gi = arith.extui %ge : i1 to i64
          %i1 = arith.addi %i, %li : i64
          %j1 = arith.addi %j, %gi : i64
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %i1, %j1, %k1 : i64, i64, i64
        }
        func.call @set_cont(%out, %ka, %m#2, %m#2, %o) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %r2 : i64
    } else {
      %w = llvm.call @alloc_zeroed(%c8k) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %w, %null : !llvm.ptr
      %r2 = scf.if %ok -> (i64) {
        func.call @or_into(%x, %w) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @or_into(%y, %w) : (!llvm.ptr, !llvm.ptr) -> ()
        %card = scf.for %i = %c0 to %nw step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %v = func.call @ld64(%w, %i) : (!llvm.ptr, i64) -> i64
          %p = math.ctpop %v : i64
          %s1 = arith.addi %s, %p : i64
          scf.yield %s1 : i64
        }
        %e = func.call @from_words(%out, %w, %card) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- bitmaps ---------------------------------------------------------===//

  // Container of the keys [i, e) (one high part) into c: (0 | -ENOMEM).
  func.func private @group_cont(%keys: !llvm.ptr, %i: i64, %e: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8k = arith.constant 8192 : i64
    %m16 = arith.constant 65535 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %amax = layout.constant @ROAR_ARRAY_MAX
    %ka = layout.constant @ROAR_ARRAY
    %kb = layout.constant @ROAR_BITMAP
    %nw = layout.constant @ROAR_WORDS
    // Distinct low parts.
    %d = scf.for %j = %i to %e step %c1 iter_args(%dc = %c0) -> (i64) : i64 {
      %v = func.call @ld64(%keys, %j) : (!llvm.ptr, i64) -> i64
      %first = arith.cmpi eq, %j, %i : i64
      %jm = arith.subi %j, %c1 : i64
      %jp = arith.select %first, %j, %jm : i64
      %u = func.call @ld64(%keys, %jp) : (!llvm.ptr, i64) -> i64
      %ne = arith.cmpi ne, %u, %v : i64
      %new = arith.ori %first, %ne : i1
      %ni = arith.extui %new : i1 to i64
      %d1 = arith.addi %dc, %ni : i64
      scf.yield %d1 : i64
    }
    %small = arith.cmpi ule, %d, %amax : i64
    %r = scf.if %small -> (i64) {
      %bytes = arith.muli %d, %c2 : i64
      %arr = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %arr, %null : !llvm.ptr
      %e2 = scf.if %ok -> (i64) {
        %cnt = scf.for %j = %i to %e step %c1 iter_args(%k = %c0) -> (i64) : i64 {
          %v = func.call @ld64(%keys, %j) : (!llvm.ptr, i64) -> i64
          %first = arith.cmpi eq, %j, %i : i64
          %jm = arith.subi %j, %c1 : i64
          %jp = arith.select %first, %j, %jm : i64
          %u = func.call @ld64(%keys, %jp) : (!llvm.ptr, i64) -> i64
          %ne = arith.cmpi ne, %u, %v : i64
          %new = arith.ori %first, %ne : i1
          %lo = arith.andi %v, %m16 : i64
          scf.if %new {
            func.call @st16(%arr, %k, %lo) : (!llvm.ptr, i64, i64) -> ()
          }
          %ni = arith.extui %new : i1 to i64
          %k1 = arith.addi %k, %ni : i64
          scf.yield %k1 : i64
        }
        func.call @set_cont(%c, %ka, %cnt, %cnt, %arr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %e2 : i64
    } else {
      %w = llvm.call @alloc_zeroed(%c8k) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %w, %null : !llvm.ptr
      %e2 = scf.if %ok -> (i64) {
        scf.for %j = %i to %e step %c1 : i64 {
          %v = func.call @ld64(%keys, %j) : (!llvm.ptr, i64) -> i64
          %lo = arith.andi %v, %m16 : i64
          func.call @setbit(%w, %lo) : (!llvm.ptr, i64) -> ()
        }
        func.call @set_cont(%c, %kb, %d, %nw, %w) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %e2 : i64
    }
    return %r : i64
  }

  // 1 when keys[i] starts a group (a new high part), else 0.
  func.func private @starts_group(%keys: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %v = func.call @ld64(%keys, %i) : (!llvm.ptr, i64) -> i64
    %h = arith.shrui %v, %c16 : i64
    %first = arith.cmpi eq, %i, %c0 : i64
    %im = arith.subi %i, %c1 : i64
    %ip = arith.select %first, %c0, %im : i64
    %u = func.call @ld64(%keys, %ip) : (!llvm.ptr, i64) -> i64
    %hu = arith.shrui %u, %c16 : i64
    %ne = arith.cmpi ne, %h, %hu : i64
    %new = arith.ori %first, %ne : i1
    %ni = arith.extui %new : i1 to i64
    return %ni : i64
  }

  // Group starts of keys[k lo, min((k + 1) lo, n)) written from starts[at].
  func.func private @mark_starts(%keys: !llvm.ptr, %n: i64, %lo: i64, %hi: i64, %starts: !llvm.ptr, %at: i64) {
    %c1 = arith.constant 1 : i64
    %e = scf.for %i = %lo to %hi step %c1 iter_args(%k = %at) -> (i64) : i64 {
      %s = func.call @starts_group(%keys, %i) : (!llvm.ptr, i64) -> i64
      %isn = arith.cmpi ne, %s, %c1 : i64
      %k1 = scf.if %isn -> (i64) {
        scf.yield %k : i64
      } else {
        func.call @st64(%starts, %k, %i) : (!llvm.ptr, i64, i64) -> ()
        %kk = arith.addi %k, %c1 : i64
        scf.yield %kk : i64
      }
      scf.yield %k1 : i64
    }
    return
  }

  // Containers conts[0, g) (zeroed @rcont records) are moved into a new
  // bitmap under keys hs[0, g), dropping empty ones; when any status is
  // nonzero every built container is freed instead and the result is
  // null.
  func.func private @assemble(%g: i64, %hs: !llvm.ptr, %conts: !llvm.ptr, %st: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %csz = layout.size @rcont
    %bad = scf.for %k = %c0 to %g step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %e = func.call @ld64(%st, %k) : (!llvm.ptr, i64) -> i64
      %z = arith.cmpi eq, %b, %c0 : i64
      %nb = arith.select %z, %e, %b : i64
      scf.yield %nb : i64
    }
    %failed = arith.cmpi ne, %bad, %c0 : i64
    %r = func.call @new_roaring(%g) : (i64) -> !llvm.ptr
    %rok = llvm.icmp "ne" %r, %null : !llvm.ptr
    %t = arith.constant true
    %nf = arith.xori %failed, %t : i1
    %ok = arith.andi %rok, %nf : i1
    %out = scf.if %ok -> (!llvm.ptr) {
      scf.for %k = %c0 to %g step %c1 : i64 {
        %o = arith.muli %k, %csz : i64
        %c = llvm.getelementptr %conts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %kind = layout.load %c, @rcont::@kind : !llvm.ptr -> i64
        %nonempty = arith.cmpi ne, %kind, %c0 : i64
        scf.if %nonempty {
          %h = func.call @ld64(%hs, %k) : (!llvm.ptr, i64) -> i64
          func.call @push(%r, %h, %c) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        }
      }
      scf.yield %r : !llvm.ptr
    } else {
      scf.for %k = %c0 to %g step %c1 : i64 {
        %e = func.call @ld64(%st, %k) : (!llvm.ptr, i64) -> i64
        %built = arith.cmpi eq, %e, %c0 : i64
        scf.if %built {
          %o = arith.muli %k, %csz : i64
          %c = llvm.getelementptr %conts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d = layout.load %c, @rcont::@data : !llvm.ptr -> !llvm.ptr
          llvm.call @free(%d) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%r) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %out : !llvm.ptr
  }

  // Parallel loops of this module run when the work is at least min and
  // the caller may block with a parallel width of at least 2
  // (sched_parallel_ok).
  func.func private @go_par(%work: i64, %min: i64) -> i1 {
    %big = arith.cmpi uge, %work, %min : i64
    %par = scf.if %big -> (i1) {
      %m = func.call @sched_parallel_ok() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %par : i1
  }

  func.func @roaring_from_sorted(%keys: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chunk = layout.constant @ROAR_KEY_CHUNK
    %min = layout.constant @ROAR_FROM_PAR_MIN
    %par = func.call @go_par(%n, %min) : (i64, i64) -> i1
    // Group starts: per-chunk counts, their exclusive scan, then the
    // starts written from each chunk's offset.
    %nc0 = arith.addi %n, %chunk : i64
    %nc1 = arith.subi %nc0, %c1 : i64
    %nch = arith.divui %nc1, %chunk : i64
    %nch1 = arith.addi %nch, %c1 : i64
    %cntb = arith.muli %nch1, %c8 : i64
    %cnt = llvm.call @alloc(%cntb) : (i64) -> !llvm.ptr
    %cok = llvm.icmp "ne" %cnt, %null : !llvm.ptr
    %out = scf.if %cok -> (!llvm.ptr) {
      scf.if %par {
        work.parallel_for %c0 to %nch grain %c1 {
        ^bb0(%k: i64):
          %lo = arith.muli %k, %chunk : i64
          %hi0 = arith.addi %lo, %chunk : i64
          %hi = arith.minui %hi0, %n : i64
          %s = scf.for %i = %lo to %hi step %c1 iter_args(%a = %c0) -> (i64) : i64 {
            %x = func.call @starts_group(%keys, %i) : (!llvm.ptr, i64) -> i64
            %a1 = arith.addi %a, %x : i64
            scf.yield %a1 : i64
          }
          func.call @st64(%cnt, %k, %s) : (!llvm.ptr, i64, i64) -> ()
          work.parallel_yield
        }
      } else {
        scf.for %k = %c0 to %nch step %c1 : i64 {
          %lo = arith.muli %k, %chunk : i64
          %hi0 = arith.addi %lo, %chunk : i64
          %hi = arith.minui %hi0, %n : i64
          %s = scf.for %i = %lo to %hi step %c1 iter_args(%a = %c0) -> (i64) : i64 {
            %x = func.call @starts_group(%keys, %i) : (!llvm.ptr, i64) -> i64
            %a1 = arith.addi %a, %x : i64
            scf.yield %a1 : i64
          }
          func.call @st64(%cnt, %k, %s) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      %g = llvm.call @scan_exclusive_i64(%cnt, %nch) : (!llvm.ptr, i64) -> i64
      %g1 = arith.addi %g, %c1 : i64
      %sb = arith.muli %g1, %c8 : i64
      %csz = layout.size @rcont
      %cb0 = arith.muli %g, %csz : i64
      %cb = arith.maxui %cb0, %c8 : i64
      %gb0 = arith.muli %g, %c8 : i64
      %gb = arith.maxui %gb0, %c8 : i64
      %starts = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %conts = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
      %hs = llvm.call @alloc(%gb) : (i64) -> !llvm.ptr
      %st = llvm.call @alloc_zeroed(%gb) : (i64) -> !llvm.ptr
      %n0 = llvm.icmp "eq" %starts, %null : !llvm.ptr
      %n1 = llvm.icmp "eq" %conts, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %hs, %null : !llvm.ptr
      %n3 = llvm.icmp "eq" %st, %null : !llvm.ptr
      %o1 = arith.ori %n0, %n1 : i1
      %o2 = arith.ori %n2, %n3 : i1
      %oom = arith.ori %o1, %o2 : i1
      %res = scf.if %oom -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        func.call @st64(%starts, %g, %n) : (!llvm.ptr, i64, i64) -> ()
        scf.if %par {
          work.parallel_for %c0 to %nch grain %c1 {
          ^bb0(%k: i64):
            %lo = arith.muli %k, %chunk : i64
            %hi0 = arith.addi %lo, %chunk : i64
            %hi = arith.minui %hi0, %n : i64
            %at = func.call @ld64(%cnt, %k) : (!llvm.ptr, i64) -> i64
            func.call @mark_starts(%keys, %n, %lo, %hi, %starts, %at) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
            work.parallel_yield
          }
        } else {
          func.call @mark_starts(%keys, %n, %c0, %n, %starts, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        }
        // Containers: about @ROAR_KEY_CHUNK keys per stealable unit.
        %gk = arith.muli %g, %chunk : i64
        %n1x = arith.maxui %n, %c1 : i64
        %gr0 = arith.divui %gk, %n1x : i64
        %grain = arith.maxui %gr0, %c1 : i64
        scf.if %par {
          work.parallel_for %c0 to %g grain %grain {
          ^bb0(%k: i64):
            func.call @build_group(%keys, %starts, %conts, %hs, %st, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
            work.parallel_yield
          }
        } else {
          scf.for %k = %c0 to %g step %c1 : i64 {
            func.call @build_group(%keys, %starts, %conts, %hs, %st, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          }
        }
        %r = func.call @assemble(%g, %hs, %conts, %st) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        scf.yield %r : !llvm.ptr
      }
      llvm.call @free(%starts) : (!llvm.ptr) -> ()
      llvm.call @free(%conts) : (!llvm.ptr) -> ()
      llvm.call @free(%hs) : (!llvm.ptr) -> ()
      llvm.call @free(%st) : (!llvm.ptr) -> ()
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    llvm.call @free(%cnt) : (!llvm.ptr) -> ()
    return %out : !llvm.ptr
  }

  // Group k of from_sorted: its container, high part and status.
  func.func private @build_group(%keys: !llvm.ptr, %starts: !llvm.ptr, %conts: !llvm.ptr, %hs: !llvm.ptr, %st: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %i = func.call @ld64(%starts, %k) : (!llvm.ptr, i64) -> i64
    %k1 = arith.addi %k, %c1 : i64
    %e = func.call @ld64(%starts, %k1) : (!llvm.ptr, i64) -> i64
    %v = func.call @ld64(%keys, %i) : (!llvm.ptr, i64) -> i64
    %h = arith.shrui %v, %c16 : i64
    func.call @st64(%hs, %k, %h) : (!llvm.ptr, i64, i64) -> ()
    %csz = layout.size @rcont
    %o = arith.muli %k, %csz : i64
    %c = llvm.getelementptr %conts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @group_cont(%keys, %i, %e, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    func.call @st64(%st, %k, %r) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // AND (op 0) or OR (op 1) of two bitmaps: (1) a serial merge of the two
  // key arrays lists the output slots, each (key, index in a or -1, index
  // in b or -1); (2) the slots' containers are computed into a zeroed
  // array, in parallel from @ROAR_PAR_MIN slots on (container pairs are
  // independent: RoaringBitmap's ParallelAggregation, Lemire et al.); (3)
  // assemble keeps the non-empty ones in key order.
  func.func private @combine(%a: !llvm.ptr, %b: !llvm.ptr, %op: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %na = layout.load %a, @roaring::@n : !llvm.ptr -> i64
    %nb = layout.load %b, @roaring::@n : !llvm.ptr -> i64
    %ka = layout.load %a, @roaring::@keys : !llvm.ptr -> !llvm.ptr
    %kb = layout.load %b, @roaring::@keys : !llvm.ptr -> !llvm.ptr
    %isor = arith.cmpi eq, %op, %c1 : i64
    %sum = arith.addi %na, %nb : i64
    %plan_b = arith.muli %sum, %c8 : i64
    %pb3 = arith.muli %plan_b, %c3 : i64
    %pb = arith.maxui %pb3, %c8 : i64
    %plan = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %pok = llvm.icmp "ne" %plan, %null : !llvm.ptr
    %out = scf.if %pok -> (!llvm.ptr) {
      %big = arith.constant -1 : i64
      // (1) slots: plan[3s] key, plan[3s+1] i or -1, plan[3s+2] j or -1.
      %m:3 = scf.while (%i = %c0, %j = %c0, %s = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %ai = arith.cmpi ult, %i, %na : i64
        %bj = arith.cmpi ult, %j, %nb : i64
        %any = arith.ori %ai, %bj : i1
        %all = arith.andi %ai, %bj : i1
        %go = arith.select %isor, %any, %all : i1
        scf.condition(%go) %i, %j, %s : i64, i64, i64
      } do {
      ^bb0(%i: i64, %j: i64, %s: i64):
        %ai = arith.cmpi ult, %i, %na : i64
        %bj = arith.cmpi ult, %j, %nb : i64
        %x = scf.if %ai -> (i64) {
          %v = func.call @ld64(%ka, %i) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %big : i64
        }
        %y = scf.if %bj -> (i64) {
          %v = func.call @ld64(%kb, %j) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %big : i64
        }
        // Past the end counts as the largest key (a bitmap's high parts
        // stay below 2^48).
        %le = arith.cmpi ule, %x, %y : i64
        %ge = arith.cmpi uge, %x, %y : i64
        %eq = arith.cmpi eq, %x, %y : i64
        // AND keeps only equal keys; OR every key.
        %take = arith.ori %isor, %eq : i1
        %s1 = scf.if %take -> (i64) {
          %key = arith.minui %x, %y : i64
          %ia = arith.select %le, %i, %cm1 : i64
          %jb = arith.select %ge, %j, %cm1 : i64
          %s3 = arith.muli %s, %c3 : i64
          func.call @st64(%plan, %s3, %key) : (!llvm.ptr, i64, i64) -> ()
          %s3a = arith.addi %s3, %c1 : i64
          func.call @st64(%plan, %s3a, %ia) : (!llvm.ptr, i64, i64) -> ()
          %s3b = arith.addi %s3a, %c1 : i64
          func.call @st64(%plan, %s3b, %jb) : (!llvm.ptr, i64, i64) -> ()
          %sn = arith.addi %s, %c1 : i64
          scf.yield %sn : i64
        } else {
          scf.yield %s : i64
        }
        %li = arith.extui %le : i1 to i64
        %gi = arith.extui %ge : i1 to i64
        %i1 = arith.addi %i, %li : i64
        %j1 = arith.addi %j, %gi : i64
        scf.yield %i1, %j1, %s1 : i64, i64, i64
      }
      %csz = layout.size @rcont
      %cb0 = arith.muli %m#2, %csz : i64
      %cb = arith.maxui %cb0, %c8 : i64
      %gb0 = arith.muli %m#2, %c8 : i64
      %gb = arith.maxui %gb0, %c8 : i64
      %conts = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
      %hs = llvm.call @alloc(%gb) : (i64) -> !llvm.ptr
      %st = llvm.call @alloc_zeroed(%gb) : (i64) -> !llvm.ptr
      %n1 = llvm.icmp "eq" %conts, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %hs, %null : !llvm.ptr
      %n3 = llvm.icmp "eq" %st, %null : !llvm.ptr
      %o1 = arith.ori %n1, %n2 : i1
      %oom = arith.ori %o1, %n3 : i1
      %res = scf.if %oom -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        %min = layout.constant @ROAR_PAR_MIN
        %par = func.call @go_par(%m#2, %min) : (i64, i64) -> i1
        scf.if %par {
          work.parallel_for %c0 to %m#2 grain %c1 {
          ^bb0(%k: i64):
            func.call @combine_slot(%a, %b, %op, %plan, %conts, %hs, %st, %k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
            work.parallel_yield
          }
        } else {
          scf.for %k = %c0 to %m#2 step %c1 : i64 {
            func.call @combine_slot(%a, %b, %op, %plan, %conts, %hs, %st, %k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          }
        }
        %r = func.call @assemble(%m#2, %hs, %conts, %st) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        scf.yield %r : !llvm.ptr
      }
      llvm.call @free(%conts) : (!llvm.ptr) -> ()
      llvm.call @free(%hs) : (!llvm.ptr) -> ()
      llvm.call @free(%st) : (!llvm.ptr) -> ()
      llvm.call @free(%plan) : (!llvm.ptr) -> ()
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %out : !llvm.ptr
  }

  // Output slot k of combine: its container (AND/OR of a pair, or a copy
  // of a key's container in one operand for OR), key and status.
  func.func private @combine_slot(%a: !llvm.ptr, %b: !llvm.ptr, %op: i64, %plan: !llvm.ptr, %conts: !llvm.ptr,
                                  %hs: !llvm.ptr, %st: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %k3 = arith.muli %k, %c3 : i64
    %key = func.call @ld64(%plan, %k3) : (!llvm.ptr, i64) -> i64
    %k3a = arith.addi %k3, %c1 : i64
    %k3b = arith.addi %k3, %c2 : i64
    %i = func.call @ld64(%plan, %k3a) : (!llvm.ptr, i64) -> i64
    %j = func.call @ld64(%plan, %k3b) : (!llvm.ptr, i64) -> i64
    func.call @st64(%hs, %k, %key) : (!llvm.ptr, i64, i64) -> ()
    %csz = layout.size @rcont
    %o = arith.muli %k, %csz : i64
    %tmp = llvm.getelementptr %conts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ina = arith.cmpi sge, %i, %c0 : i64
    %inb = arith.cmpi sge, %j, %c0 : i64
    %both = arith.andi %ina, %inb : i1
    %isor = arith.cmpi eq, %op, %c1 : i64
    %e = scf.if %both -> (i64) {
      %cx = func.call @cont(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %cy = func.call @cont(%b, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = scf.if %isor -> (i64) {
        %t = func.call @or_cont(%cx, %cy, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %t : i64
      } else {
        %t = func.call @and_cont(%cx, %cy, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %t : i64
      }
      scf.yield %s : i64
    } else {
      %src = scf.if %ina -> (!llvm.ptr) {
        %c = func.call @cont(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %c : !llvm.ptr
      } else {
        %c = func.call @cont(%b, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %c : !llvm.ptr
      }
      %t = func.call @cont_copy(%src, %tmp) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %t : i64
    }
    func.call @st64(%st, %k, %e) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @roaring_and(%a: !llvm.ptr, %b: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %r = func.call @combine(%a, %b, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @roaring_or(%a: !llvm.ptr, %b: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %r = func.call @combine(%a, %b, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @roaring_cardinality(%r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %r, @roaring::@n : !llvm.ptr -> i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %c = func.call @cont(%r, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = layout.load %c, @rcont::@card : !llvm.ptr -> i64
      %a1 = arith.addi %acc, %k : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }

  //===-- runs ------------------------------------------------------------===//

  // Number of runs of container c (an array or a bitmap).
  func.func private @run_count(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %ka = layout.constant @ROAR_ARRAY
    %nw = layout.constant @ROAR_WORDS
    %kind = layout.load %c, @rcont::@kind : !llvm.ptr -> i64
    %card = layout.load %c, @rcont::@card : !llvm.ptr -> i64
    %d = layout.load %c, @rcont::@data : !llvm.ptr -> !llvm.ptr
    %isa = arith.cmpi eq, %kind, %ka : i64
    %r = scf.if %isa -> (i64) {
      // 1 + the gaps between neighbours.
      %g = scf.for %i = %c1 to %card step %c1 iter_args(%k = %c1) -> (i64) : i64 {
        %im = arith.subi %i, %c1 : i64
        %u = func.call @ld16(%d, %im) : (!llvm.ptr, i64) -> i64
        %v = func.call @ld16(%d, %i) : (!llvm.ptr, i64) -> i64
        %u1 = arith.addi %u, %c1 : i64
        %gap = arith.cmpi ne, %u1, %v : i64
        %gi = arith.extui %gap : i1 to i64
        %k1 = arith.addi %k, %gi : i64
        scf.yield %k1 : i64
      }
      scf.yield %g : i64
    } else {
      // Run starts: set bits whose lower neighbour (across words) is clear.
      %s:2 = scf.for %i = %c0 to %nw step %c1 iter_args(%k = %c0, %carry = %c0) -> (i64, i64) : i64 {
        %w = func.call @ld64(%d, %i) : (!llvm.ptr, i64) -> i64
        %sh = arith.shli %w, %c1 : i64
        %prev = arith.ori %sh, %carry : i64
        %all = arith.constant -1 : i64
        %np = arith.xori %prev, %all : i64
        %starts = arith.andi %w, %np : i64
        %p = math.ctpop %starts : i64
        %k1 = arith.addi %k, %p : i64
        %top = arith.shrui %w, %c63 : i64
        scf.yield %k1, %top : i64, i64
      }
      scf.yield %s#0 : i64
    }
    return %r : i64
  }

  // Converts array or bitmap container c with `runs` runs into runs.
  // 0 | -ENOMEM (c unchanged).
  func.func private @to_runs(%c: !llvm.ptr, %runs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c65536 = arith.constant 65536 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ka = layout.constant @ROAR_ARRAY
    %kr = layout.constant @ROAR_RUN
    %kind = layout.load %c, @rcont::@kind : !llvm.ptr -> i64
    %card = layout.load %c, @rcont::@card : !llvm.ptr -> i64
    %d = layout.load %c, @rcont::@data : !llvm.ptr -> !llvm.ptr
    %bytes = arith.muli %runs, %c4 : i64
    %o = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %o, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %isa = arith.cmpi eq, %kind, %ka : i64
      // Emits runs as (start, length - 1) at pair index k; state (k, start,
      // last, open): the run being extended.
      scf.if %isa {
        %v0 = func.call @ld16(%d, %c0) : (!llvm.ptr, i64) -> i64
        %st:3 = scf.for %i = %c1 to %card step %c1 iter_args(%k = %c0, %s = %v0, %l = %v0) -> (i64, i64, i64) : i64 {
          %v = func.call @ld16(%d, %i) : (!llvm.ptr, i64) -> i64
          %l1 = arith.addi %l, %c1 : i64
          %cont = arith.cmpi eq, %v, %l1 : i64
          %nx:2 = scf.if %cont -> (i64, i64) {
            scf.yield %k, %s : i64, i64
          } else {
            func.call @put_run(%o, %k, %s, %l) : (!llvm.ptr, i64, i64, i64) -> ()
            %k1 = arith.addi %k, %c1 : i64
            scf.yield %k1, %v : i64, i64
          }
          scf.yield %nx#0, %nx#1, %v : i64, i64, i64
        }
        func.call @put_run(%o, %st#0, %st#1, %st#2) : (!llvm.ptr, i64, i64, i64) -> ()
      } else {
        // Word by word: a run starts at a set bit whose lower neighbour
        // (across words) is clear and ends at one whose upper neighbour is
        // clear; the boundary bits come in ascending order, a start before
        // the end of the same run, O(1024 + runs).
        %nw = layout.constant @ROAR_WORDS
        %c63 = arith.constant 63 : i64
        %c64 = arith.constant 64 : i64
        %all = arith.constant -1 : i64
        %st:3 = scf.for %i = %c0 to %nw step %c1 iter_args(%k = %c0, %s = %c0, %carry = %c0) -> (i64, i64, i64) : i64 {
          %x = func.call @ld64(%d, %i) : (!llvm.ptr, i64) -> i64
          %i1 = arith.addi %i, %c1 : i64
          %last = arith.cmpi eq, %i1, %nw : i64
          %nx = scf.if %last -> (i64) {
            scf.yield %c0 : i64
          } else {
            %y = func.call @ld64(%d, %i1) : (!llvm.ptr, i64) -> i64
            scf.yield %y : i64
          }
          %nb0 = arith.andi %nx, %c1 : i64
          %nb = arith.shli %nb0, %c63 : i64
          %shl = arith.shli %x, %c1 : i64
          %below = arith.ori %shl, %carry : i64
          %nbelow = arith.xori %below, %all : i64
          %starts = arith.andi %x, %nbelow : i64
          %shr = arith.shrui %x, %c1 : i64
          %above = arith.ori %shr, %nb : i64
          %nabove = arith.xori %above, %all : i64
          %ends = arith.andi %x, %nabove : i64
          %base = arith.muli %i, %c64 : i64
          %t = arith.ori %starts, %ends : i64
          %r:3 = scf.while (%bits = %t, %kk = %k, %ss = %s) : (i64, i64, i64) -> (i64, i64, i64) {
            %more = arith.cmpi ne, %bits, %c0 : i64
            scf.condition(%more) %bits, %kk, %ss : i64, i64, i64
          } do {
          ^bb0(%bits: i64, %kk: i64, %ss: i64):
            %b = math.cttz %bits : i64
            %bm = arith.shli %c1, %b : i64
            %v = arith.addi %base, %b : i64
            %sm = arith.andi %starts, %bm : i64
            %isst = arith.cmpi ne, %sm, %c0 : i64
            %s1 = arith.select %isst, %v, %ss : i64
            %em = arith.andi %ends, %bm : i64
            %isend = arith.cmpi ne, %em, %c0 : i64
            %k1 = scf.if %isend -> (i64) {
              func.call @put_run(%o, %kk, %s1, %v) : (!llvm.ptr, i64, i64, i64) -> ()
              %kn = arith.addi %kk, %c1 : i64
              scf.yield %kn : i64
            } else {
              scf.yield %kk : i64
            }
            %bm1 = arith.subi %bits, %c1 : i64
            %rest = arith.andi %bits, %bm1 : i64
            scf.yield %rest, %k1, %s1 : i64, i64, i64
          }
          %top = arith.shrui %x, %c63 : i64
          scf.yield %r#1, %r#2, %top : i64, i64, i64
        }
      }
      llvm.call @free(%d) : (!llvm.ptr) -> ()
      func.call @set_cont(%c, %kr, %card, %runs, %o) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }
  // Run k = [s, l].
  func.func private @put_run(%o: !llvm.ptr, %k: i64, %s: i64, %l: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %k2 = arith.muli %k, %c2 : i64
    %k21 = arith.addi %k2, %c1 : i64
    %len = arith.subi %l, %s : i64
    func.call @st16(%o, %k2, %s) : (!llvm.ptr, i64, i64) -> ()
    func.call @st16(%o, %k21, %len) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @roaring_optimize(%r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8k = arith.constant 8192 : i64
    %ka = layout.constant @ROAR_ARRAY
    %kr = layout.constant @ROAR_RUN
    %n = layout.load %r, @roaring::@n : !llvm.ptr -> i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %c = func.call @cont(%r, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %c, @rcont::@kind : !llvm.ptr -> i64
      %card = layout.load %c, @rcont::@card : !llvm.ptr -> i64
      %isrun = arith.cmpi eq, %kind, %kr : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %nrun = arith.cmpi ne, %kind, %kr : i64
      %go = arith.andi %ok, %nrun : i1
      %e2 = scf.if %go -> (i64) {
        %runs = func.call @run_count(%c) : (!llvm.ptr) -> i64
        %isa = arith.cmpi eq, %kind, %ka : i64
        %ab = arith.muli %card, %c2 : i64
        %cur = arith.select %isa, %ab, %c8k : i64
        %rb = arith.muli %runs, %c4 : i64
        %smaller = arith.cmpi ult, %rb, %cur : i64
        %e3 = scf.if %smaller -> (i64) {
          %x = func.call @to_runs(%c, %runs) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %e3 : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %e2 : i64
    }
    return %e : i64
  }

  //===-- iteration -------------------------------------------------------===//

  func.func @roaring_foreach(%r: !llvm.ptr, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %ka = layout.constant @ROAR_ARRAY
    %kb = layout.constant @ROAR_BITMAP
    %nw = layout.constant @ROAR_WORDS
    %n = layout.load %r, @roaring::@n : !llvm.ptr -> i64
    %keys = layout.load %r, @roaring::@keys : !llvm.ptr -> !llvm.ptr
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%stop = %c0) -> (i64) : i64 {
      %going = arith.cmpi eq, %stop, %c0 : i64
      %s = scf.if %going -> (i64) {
        %c = func.call @cont(%r, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kind = layout.load %c, @rcont::@kind : !llvm.ptr -> i64
        %len = layout.load %c, @rcont::@len : !llvm.ptr -> i64
        %d = layout.load %c, @rcont::@data : !llvm.ptr -> !llvm.ptr
        %h = func.call @ld64(%keys, %i) : (!llvm.ptr, i64) -> i64
        %base = arith.shli %h, %c16 : i64
        %isa = arith.cmpi eq, %kind, %ka : i64
        %isb = arith.cmpi eq, %kind, %kb : i64
        %s2 = scf.if %isa -> (i64) {
          %x = scf.for %j = %c0 to %len step %c1 iter_args(%st = %c0) -> (i64) : i64 {
            %g = arith.cmpi eq, %st, %c0 : i64
            %y = scf.if %g -> (i64) {
              %v = func.call @ld16(%d, %j) : (!llvm.ptr, i64) -> i64
              %k = arith.ori %base, %v : i64
              %z = llvm.call %cb(%cx, %k) : !llvm.ptr, (!llvm.ptr, i64) -> i64
              scf.yield %z : i64
            } else {
              scf.yield %st : i64
            }
            scf.yield %y : i64
          }
          scf.yield %x : i64
        } else {
          %s3 = scf.if %isb -> (i64) {
            %x = scf.for %w = %c0 to %nw step %c1 iter_args(%st = %c0) -> (i64) : i64 {
              %word = func.call @ld64(%d, %w) : (!llvm.ptr, i64) -> i64
              %wb0 = arith.muli %w, %c64 : i64
              %wb = arith.ori %base, %wb0 : i64
              %y:2 = scf.while (%bits = %word, %st2 = %st) : (i64, i64) -> (i64, i64) {
                %more = arith.cmpi ne, %bits, %c0 : i64
                %g = arith.cmpi eq, %st2, %c0 : i64
                %go = arith.andi %more, %g : i1
                scf.condition(%go) %bits, %st2 : i64, i64
              } do {
              ^bb0(%bits: i64, %st2: i64):
                %t = math.cttz %bits : i64
                %k = arith.ori %wb, %t : i64
                %z = llvm.call %cb(%cx, %k) : !llvm.ptr, (!llvm.ptr, i64) -> i64
                %bm = arith.subi %bits, %c1 : i64
                %b2 = arith.andi %bits, %bm : i64
                scf.yield %b2, %z : i64, i64
              }
              scf.yield %y#1 : i64
            }
            scf.yield %x : i64
          } else {
            %x = scf.for %j = %c0 to %len step %c1 iter_args(%st = %c0) -> (i64) : i64 {
              %j2 = arith.muli %j, %c2 : i64
              %j21 = arith.addi %j2, %c1 : i64
              %rs = func.call @ld16(%d, %j2) : (!llvm.ptr, i64) -> i64
              %rl = func.call @ld16(%d, %j21) : (!llvm.ptr, i64) -> i64
              %re0 = arith.addi %rs, %rl : i64
              %re = arith.addi %re0, %c1 : i64
              %y = scf.for %v = %rs to %re step %c1 iter_args(%st2 = %st) -> (i64) : i64 {
                %g = arith.cmpi eq, %st2, %c0 : i64
                %z = scf.if %g -> (i64) {
                  %k = arith.ori %base, %v : i64
                  %q = llvm.call %cb(%cx, %k) : !llvm.ptr, (!llvm.ptr, i64) -> i64
                  scf.yield %q : i64
                } else {
                  scf.yield %st2 : i64
                }
                scf.yield %z : i64
              }
              scf.yield %y : i64
            }
            scf.yield %x : i64
          }
          scf.yield %s3 : i64
        }
        scf.yield %s2 : i64
      } else {
        scf.yield %stop : i64
      }
      scf.yield %s : i64
    }
    return %res : i64
  }
}
