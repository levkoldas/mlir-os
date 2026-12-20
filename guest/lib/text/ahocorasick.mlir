// Aho-Corasick multi-pattern matching (A. V. Aho and M. J. Corasick,
// "Efficient String Matching: An Aid to Bibliographic Search", CACM 18(6),
// 1975), as the deterministic automaton of the paper's sec. 6: the goto
// trie with every missing move filled in from the failure links, so the
// scan makes exactly one table lookup per text byte.
//
// Construction: the k patterns are inserted into a trie whose goto table
// is dense over byte classes (bytes that occur in no pattern share class
// 0, every other byte has its own class); a breadth-first pass then sets
// each node's failure link fail(v) = delta(fail(u), c) for v = goto(u, c),
// replaces each missing goto(u, c) by delta(fail(u), c), and links every
// node to the nearest node on its failure chain where a pattern ends (the
// dictionary suffix link), so all patterns ending at a position are found
// without walking failure links.  Each table entry holds the target's row
// offset shifted left one bit, the low bit set when some pattern ends
// there.
//
// Semantics: all matches, overlapping ones included, reported by end
// position; at one end position the longest pattern first (the node's
// own pattern, then the dictionary chain).  A pattern listed twice
// reports its first index.  Patterns are byte strings (no case folding).
//
// API:
//   ac_build(pats, lens, k, *err) -> ac
//       pats/lens: arrays of k pattern pointers and byte lengths (k >= 1,
//       every length >= 1).  null with *err = -EINVAL (no pattern or an
//       empty one), -E2BIG (the move table would exceed AC_TABLE_MAX = 16
//       MiB: nodes * classes * 4 bytes) or -ENOMEM.
//   ac_next(ac, s, n, cur) -> i64
//       cur: i64[3], zeroed to start a scan of s[0, n) (the text position,
//       automaton state and pending output, kept between calls).  Returns
//       the index of the next matching pattern, which ends at s[cur[0] -
//       1], or -1 when the text is exhausted.
//   ac_free(ac)
//
// Parallel scan: when no output is pending and at least @AC_PAR_MIN text
// bytes remain (longest pattern D at most a quarter of @AC_CHUNK), ac_next
// first locates the next end position with work.parallel_for over
// @AC_CHUNK-byte chunks: chunk 0 continues from the caller's state, every
// other chunk starts at the root D bytes before its chunk and scans them
// to warm up (the automaton's state is the longest suffix of the text read
// that is a trie prefix, at most D bytes, so after D bytes it equals the
// serial state), and each lowers a shared first end position with an
// atomic unsigned min (chunks after it are skipped).  The scan then
// resumes serially from the state at that position minus D (recomputed
// the same way), which reports the same match the serial scan would; with
// no match the cursor moves to the end with the end state.  Smaller texts,
// and callers that may not block, scan serially.  Measured
// (test_search_par_bench, no match, method in guest/layout/libpar.mlir;
// speedup = serial / parallel time by input size): 64K 0.92, 128K 0.82, 256K
// 1.11, 512K 1.01, 1M 1.00, 2M 1.15, 4M 1.07, 8M 1.00. Crossover, the cutoff:
// 256 KiB (@AC_PAR_MIN).
//
// Complexity: build O(L * classes) time and space for total pattern
// length L; scan O(n + matches) (plus O(D) per chunk on the parallel
// path).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_may_block() -> i1

  func.func private @ac_b(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  func.func private @ac_ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %w = arith.extsi %v : i32 to i64
    return %w : i64
  }
  func.func private @ac_st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }
  func.func private @ac_ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @ac_ldp(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %v = llvm.load %q : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }

  func.func @ac_build(%pats: !llvm.ptr, %lens: !llvm.ptr, %k: i64, %errp: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %m8 = arith.constant -8 : i64
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %tmax = layout.constant @AC_TABLE_MAX
    // Total length; any empty pattern.
    %tot:3 = scf.for %i = %c0 to %k step %c1 iter_args(%t = %c0, %e = %false, %mx = %c0) -> (i64, i1, i64) : i64 {
      %l = func.call @ac_ld64(%lens, %i) : (!llvm.ptr, i64) -> i64
      %t1 = arith.addi %t, %l : i64
      %z = arith.cmpi eq, %l, %c0 : i64
      %e1 = arith.ori %e, %z : i1
      %mx1 = arith.maxui %mx, %l : i64
      scf.yield %t1, %e1, %mx1 : i64, i1, i64
    }
    %none = arith.cmpi eq, %k, %c0 : i64
    %inval = arith.ori %none, %tot#1 : i1
    %r = scf.if %inval -> (!llvm.ptr) {
      llvm.store %einval, %errp : i64, !llvm.ptr
      scf.yield %null : !llvm.ptr
    } else {
      // Byte classes: 0 for bytes in no pattern, 1.. in byte order.
      %map = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      "llvm.intr.memset"(%map, %z8, %c256) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %one8 = arith.constant 1 : i8
      scf.for %i = %c0 to %k step %c1 : i64 {
        %p = func.call @ac_ldp(%pats, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %l = func.call @ac_ld64(%lens, %i) : (!llvm.ptr, i64) -> i64
        scf.for %j = %c0 to %l step %c1 : i64 {
          %b = func.call @ac_b(%p, %j) : (!llvm.ptr, i64) -> i64
          %q = llvm.getelementptr %map[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %one8, %q : i8, !llvm.ptr
        }
      }
      %nc0 = scf.for %b = %c0 to %c256 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
        %used = func.call @ac_b(%map, %b) : (!llvm.ptr, i64) -> i64
        %u = arith.cmpi ne, %used, %c0 : i64
        %n1 = arith.addi %n, %c1 : i64
        %nn = arith.select %u, %n1, %n : i64
        %cls = arith.select %u, %n1, %c0 : i64
        %q = llvm.getelementptr %map[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c8 = arith.trunci %cls : i64 to i8
        llvm.store %c8, %q : i8, !llvm.ptr
        scf.yield %nn : i64
      }
      %nc = arith.addi %nc0, %c1 : i64
      %nodes = arith.addi %tot#0, %c1 : i64
      %cells = arith.muli %nodes, %nc : i64
      %tbytes = arith.muli %cells, %c4 : i64
      %big = arith.cmpi ugt, %tbytes, %tmax : i64
      %r1 = scf.if %big -> (!llvm.ptr) {
        llvm.store %e2big, %errp : i64, !llvm.ptr
        scf.yield %null : !llvm.ptr
      } else {
        %hsz = layout.size @ac
        %nb0 = arith.muli %nodes, %c4 : i64
        %nb1 = arith.addi %nb0, %c7 : i64
        %nb = arith.andi %nb1, %m8 : i64
        %o_map = arith.addi %c0, %hsz : i64
        %o_delta = arith.addi %o_map, %c256 : i64
        %o_out = arith.addi %o_delta, %tbytes : i64
        %o_dict = arith.addi %o_out, %nb : i64
        %total = arith.addi %o_dict, %nb : i64
        %ac = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
        // Build scratch: failure links and the BFS queue.
        %tmp = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
        %queue = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
        %n0 = llvm.icmp "eq" %ac, %null : !llvm.ptr
        %n1 = llvm.icmp "eq" %tmp, %null : !llvm.ptr
        %n2 = llvm.icmp "eq" %queue, %null : !llvm.ptr
        %o0 = arith.ori %n0, %n1 : i1
        %oom = arith.ori %o0, %n2 : i1
        %r2 = scf.if %oom -> (!llvm.ptr) {
          llvm.call @free(%ac) : (!llvm.ptr) -> ()
          llvm.store %enomem, %errp : i64, !llvm.ptr
          scf.yield %null : !llvm.ptr
        } else {
          %p_map = llvm.getelementptr %ac[%o_map] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %delta = llvm.getelementptr %ac[%o_delta] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %out = llvm.getelementptr %ac[%o_out] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dict = llvm.getelementptr %ac[%o_dict] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          "llvm.intr.memcpy"(%p_map, %map, %c256) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %ff = arith.constant -1 : i8
          "llvm.intr.memset"(%delta, %ff, %tbytes) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
          "llvm.intr.memset"(%out, %ff, %nb) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
          "llvm.intr.memset"(%dict, %ff, %nb) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
          // Trie: goto moves as node indexes (-1 none).
          %used = scf.for %i = %c0 to %k step %c1 iter_args(%nn = %c1) -> (i64) : i64 {
            %p = func.call @ac_ldp(%pats, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %l = func.call @ac_ld64(%lens, %i) : (!llvm.ptr, i64) -> i64
            %w:2 = scf.for %j = %c0 to %l step %c1 iter_args(%u = %c0, %m = %nn) -> (i64, i64) : i64 {
              %b = func.call @ac_b(%p, %j) : (!llvm.ptr, i64) -> i64
              %c = func.call @ac_b(%p_map, %b) : (!llvm.ptr, i64) -> i64
              %row = arith.muli %u, %nc : i64
              %ti = arith.addi %row, %c : i64
              %v = func.call @ac_ld(%delta, %ti) : (!llvm.ptr, i64) -> i64
              %has = arith.cmpi sge, %v, %c0 : i64
              %nx:2 = scf.if %has -> (i64, i64) {
                scf.yield %v, %m : i64, i64
              } else {
                func.call @ac_st(%delta, %ti, %m) : (!llvm.ptr, i64, i64) -> ()
                %m1 = arith.addi %m, %c1 : i64
                scf.yield %m, %m1 : i64, i64
              }
              scf.yield %nx#0, %nx#1 : i64, i64
            }
            %prev = func.call @ac_ld(%out, %w#0) : (!llvm.ptr, i64) -> i64
            %fresh = arith.cmpi slt, %prev, %c0 : i64
            scf.if %fresh {
              func.call @ac_st(%out, %w#0, %i) : (!llvm.ptr, i64, i64) -> ()
            }
            scf.yield %w#1 : i64
          }
          // Breadth-first: failure links (in tmp), completed moves,
          // dictionary links.  Root moves without a child stay at the
          // root.
          func.call @ac_st(%tmp, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
          func.call @ac_st(%queue, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
          %qend:2 = scf.while (%head = %c0, %tail = %c1) : (i64, i64) -> (i64, i64) {
            %more = arith.cmpi ult, %head, %tail : i64
            scf.condition(%more) %head, %tail : i64, i64
          } do {
          ^bb0(%h0: i64, %t0: i64):
            %u = func.call @ac_ld(%queue, %h0) : (!llvm.ptr, i64) -> i64
            %fu = func.call @ac_ld(%tmp, %u) : (!llvm.ptr, i64) -> i64
            %isroot = arith.cmpi eq, %u, %c0 : i64
            %urow = arith.muli %u, %nc : i64
            %frow = arith.muli %fu, %nc : i64
            %t1 = scf.for %c = %c0 to %nc step %c1 iter_args(%t = %t0) -> (i64) : i64 {
              %ti = arith.addi %urow, %c : i64
              %v = func.call @ac_ld(%delta, %ti) : (!llvm.ptr, i64) -> i64
              %fi = arith.addi %frow, %c : i64
              %fm = func.call @ac_ld(%delta, %fi) : (!llvm.ptr, i64) -> i64
              %child = arith.cmpi sge, %v, %c0 : i64
              %tn = scf.if %child -> (i64) {
                // fail(v) = delta(fail(u), c), but the root's children
                // fail to the root.
                %fv = arith.select %isroot, %c0, %fm : i64
                func.call @ac_st(%tmp, %v, %fv) : (!llvm.ptr, i64, i64) -> ()
                %ofv = func.call @ac_ld(%out, %fv) : (!llvm.ptr, i64) -> i64
                %dfv = func.call @ac_ld(%dict, %fv) : (!llvm.ptr, i64) -> i64
                %ends = arith.cmpi sge, %ofv, %c0 : i64
                %dv = arith.select %ends, %fv, %dfv : i64
                func.call @ac_st(%dict, %v, %dv) : (!llvm.ptr, i64, i64) -> ()
                func.call @ac_st(%queue, %t, %v) : (!llvm.ptr, i64, i64) -> ()
                %t2 = arith.addi %t, %c1 : i64
                scf.yield %t2 : i64
              } else {
                %mv = arith.select %isroot, %c0, %fm : i64
                func.call @ac_st(%delta, %ti, %mv) : (!llvm.ptr, i64, i64) -> ()
                scf.yield %t : i64
              }
              scf.yield %tn : i64
            }
            %h1 = arith.addi %h0, %c1 : i64
            scf.yield %h1, %t1 : i64, i64
          }
          // Entries: (target row offset << 1) | (a pattern ends there).
          scf.for %i = %c0 to %cells step %c1 : i64 {
            %v = func.call @ac_ld(%delta, %i) : (!llvm.ptr, i64) -> i64
            %o = func.call @ac_ld(%out, %v) : (!llvm.ptr, i64) -> i64
            %d = func.call @ac_ld(%dict, %v) : (!llvm.ptr, i64) -> i64
            %oe = arith.cmpi sge, %o, %c0 : i64
            %de = arith.cmpi sge, %d, %c0 : i64
            %hit = arith.ori %oe, %de : i1
            %hb = arith.extui %hit : i1 to i64
            %row = arith.muli %v, %nc : i64
            %sh = arith.shli %row, %c1 : i64
            %e = arith.ori %sh, %hb : i64
            func.call @ac_st(%delta, %i, %e) : (!llvm.ptr, i64, i64) -> ()
          }
          layout.store %used, %ac, @ac::@nnodes : i64, !llvm.ptr
          layout.store %nc, %ac, @ac::@nclass : i64, !llvm.ptr
          layout.store %p_map, %ac, @ac::@bytemap : !llvm.ptr, !llvm.ptr
          layout.store %delta, %ac, @ac::@delta : !llvm.ptr, !llvm.ptr
          layout.store %out, %ac, @ac::@out : !llvm.ptr, !llvm.ptr
          layout.store %dict, %ac, @ac::@dict : !llvm.ptr, !llvm.ptr
          layout.store %tot#2, %ac, @ac::@maxlen : i64, !llvm.ptr
          scf.yield %ac : !llvm.ptr
        }
        llvm.call @free(%tmp) : (!llvm.ptr) -> ()
        llvm.call @free(%queue) : (!llvm.ptr) -> ()
        scf.yield %r2 : !llvm.ptr
      }
      scf.yield %r1 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Table entry after reading s[lo, hi) from entry e.
  func.func private @ac_run(%ac: !llvm.ptr, %s: !llvm.ptr, %lo: i64, %hi: i64, %e0: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %nc = layout.load %ac, @ac::@nclass : !llvm.ptr -> i64
    %map = layout.load %ac, @ac::@bytemap : !llvm.ptr -> !llvm.ptr
    %delta = layout.load %ac, @ac::@delta : !llvm.ptr -> !llvm.ptr
    %e = scf.for %i = %lo to %hi step %c1 iter_args(%x = %e0) -> (i64) : i64 {
      %b = func.call @ac_b(%s, %i) : (!llvm.ptr, i64) -> i64
      %c = func.call @ac_b(%map, %b) : (!llvm.ptr, i64) -> i64
      %row = arith.shrui %x, %c1 : i64
      %ti = arith.addi %row, %c : i64
      %t = func.call @ac_ld(%delta, %ti) : (!llvm.ptr, i64) -> i64
      scf.yield %t : i64
    }
    return %e : i64
  }

  // First i in [lo, hi) whose move (from entry e at lo) ends a pattern,
  // or -1 (as unsigned: none).
  func.func private @ac_first(%ac: !llvm.ptr, %s: !llvm.ptr, %lo: i64, %hi: i64, %e0: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %map = layout.load %ac, @ac::@bytemap : !llvm.ptr -> !llvm.ptr
    %delta = layout.load %ac, @ac::@delta : !llvm.ptr -> !llvm.ptr
    %w:3 = scf.while (%i = %lo, %e = %e0, %f = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %i, %hi : i64
      %none = arith.cmpi eq, %f, %cm1 : i64
      %go = arith.andi %more, %none : i1
      scf.condition(%go) %i, %e, %f : i64, i64, i64
    } do {
    ^bb0(%i: i64, %e: i64, %f: i64):
      %b = func.call @ac_b(%s, %i) : (!llvm.ptr, i64) -> i64
      %c = func.call @ac_b(%map, %b) : (!llvm.ptr, i64) -> i64
      %row = arith.shrui %e, %c1 : i64
      %ti = arith.addi %row, %c : i64
      %t = func.call @ac_ld(%delta, %ti) : (!llvm.ptr, i64) -> i64
      %hb = arith.andi %t, %c1 : i64
      %hit = arith.cmpi ne, %hb, %c1 : i64
      %f1 = arith.select %hit, %f, %i : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %t, %f1 : i64, i64, i64
    }
    return %w#2 : i64
  }

  // The parallel search of the header from (pos, entry e): the first
  // index whose move ends a pattern, or -1 (unsigned max) for none.
  func.func private @ac_par_first(%ac: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pos: i64, %e0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %d = layout.load %ac, @ac::@maxlen : !llvm.ptr -> i64
    %chunk = layout.constant @AC_CHUNK
    %best = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %cm1, %best : i64, !llvm.ptr
    %left = arith.subi %n, %pos : i64
    %nc0 = arith.addi %left, %chunk : i64
    %nc1 = arith.subi %nc0, %c1 : i64
    %nch = arith.divui %nc1, %chunk : i64
    work.parallel_for %c0 to %nch grain %c1 {
    ^bb0(%k: i64):
      %off = arith.muli %k, %chunk : i64
      %lo = arith.addi %pos, %off : i64
      %cur = llvm.load %best atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %later = arith.cmpi uge, %lo, %cur : i64
      scf.if %later {
      } else {
        %hi0 = arith.addi %lo, %chunk : i64
        %hi = arith.minui %hi0, %n : i64
        %first = arith.cmpi eq, %k, %c0 : i64
        %e = scf.if %first -> (i64) {
          scf.yield %e0 : i64
        } else {
          %w0 = arith.subi %lo, %d : i64
          %x = func.call @ac_run(%ac, %s, %w0, %lo, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        }
        %f = func.call @ac_first(%ac, %s, %lo, %hi, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %o = llvm.atomicrmw umin %best, %f monotonic : !llvm.ptr, i64
      }
      work.parallel_yield
    }
    %b = llvm.load %best : !llvm.ptr -> i64
    return %b : i64
  }

  // ac_next's fast-forward (header): the (position, entry) to resume the
  // serial scan from, possibly the end of the text with its state.
  func.func private @ac_skip(%ac: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pos: i64, %e0: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %d = layout.load %ac, @ac::@maxlen : !llvm.ptr -> i64
    %f = func.call @ac_par_first(%ac, %s, %n, %pos, %e0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %none = arith.cmpi eq, %f, %cm1 : i64
    %r:2 = scf.if %none -> (i64, i64) {
      %w0 = arith.subi %n, %d : i64
      %e = func.call @ac_run(%ac, %s, %w0, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %n, %e : i64, i64
    } else {
      %d2 = arith.shli %d, %c1 : i64
      %gap = arith.subi %f, %pos : i64
      %far = arith.cmpi ugt, %gap, %d2 : i64
      %x:2 = scf.if %far -> (i64, i64) {
        %q = arith.subi %f, %d : i64
        %w0 = arith.subi %q, %d : i64
        %e = func.call @ac_run(%ac, %s, %w0, %q, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        scf.yield %q, %e : i64, i64
      } else {
        scf.yield %pos, %e0 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @ac_next(%ac: !llvm.ptr, %s: !llvm.ptr, %n: i64, %cur: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %nc = layout.load %ac, @ac::@nclass : !llvm.ptr -> i64
    %map = layout.load %ac, @ac::@bytemap : !llvm.ptr -> !llvm.ptr
    %delta = layout.load %ac, @ac::@delta : !llvm.ptr -> !llvm.ptr
    %out = layout.load %ac, @ac::@out : !llvm.ptr -> !llvm.ptr
    %dict = layout.load %ac, @ac::@dict : !llvm.ptr -> !llvm.ptr
    %pp = llvm.getelementptr %cur[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %qp = llvm.getelementptr %cur[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %posi = llvm.load %cur : !llvm.ptr -> i64
    %sti = llvm.load %pp : !llvm.ptr -> i64
    %pend0 = llvm.load %qp : !llvm.ptr -> i64
    // Fast-forward in parallel over a long rest of text (header).
    %nopend = arith.cmpi eq, %pend0, %c0 : i64
    %rest = arith.subi %n, %posi : i64
    %pmin = layout.constant @AC_PAR_MIN
    %long = arith.cmpi sge, %rest, %pmin : i64
    %dmax = layout.load %ac, @ac::@maxlen : !llvm.ptr -> i64
    %chunk = layout.constant @AC_CHUNK
    %c2s = arith.constant 2 : i64
    %q4 = arith.shrui %chunk, %c2s : i64
    %shallow = arith.cmpi ule, %dmax, %q4 : i64
    %t0 = arith.andi %nopend, %long : i1
    %try = arith.andi %t0, %shallow : i1
    %par = scf.if %try -> (i1) {
      %mb = llvm.call @sched_may_block() : () -> i1
      scf.yield %mb : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %ff:2 = scf.if %par -> (i64, i64) {
      %x:2 = func.call @ac_skip(%ac, %s, %n, %posi, %sti) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64)
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %posi, %sti : i64, i64
    }
    // Scan to the next entry with the output bit unless one is pending
    // (cur[2] = node + 1); cur[1] is the state's table entry.
    %none = arith.cmpi eq, %pend0, %c0 : i64
    %sc:3 = scf.if %none -> (i64, i64, i64) {
      %w:3 = scf.while (%i = %ff#0, %e = %ff#1) : (i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ult, %i, %n : i64
        %t = scf.if %more -> (i64) {
          %b = func.call @ac_b(%s, %i) : (!llvm.ptr, i64) -> i64
          %c = func.call @ac_b(%map, %b) : (!llvm.ptr, i64) -> i64
          %row = arith.shrui %e, %c1 : i64
          %ti = arith.addi %row, %c : i64
          %x = func.call @ac_ld(%delta, %ti) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %e : i64
        }
        %hb = arith.andi %t, %c1 : i64
        %quiet = arith.cmpi eq, %hb, %c0 : i64
        %go = arith.andi %more, %quiet : i1
        scf.condition(%go) %i, %e, %t : i64, i64, i64
      } do {
      ^bb0(%i1: i64, %e1: i64, %t1: i64):
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2, %t1 : i64, i64
      }
      // Ran out of text, or w#2 is a state where something ends.
      %end = arith.cmpi uge, %w#0, %n : i64
      %r:3 = scf.if %end -> (i64, i64, i64) {
        scf.yield %w#0, %w#1, %c0 : i64, i64, i64
      } else {
        %row = arith.shrui %w#2, %c1 : i64
        %node = arith.divui %row, %nc : i64
        %o = func.call @ac_ld(%out, %node) : (!llvm.ptr, i64) -> i64
        %d = func.call @ac_ld(%dict, %node) : (!llvm.ptr, i64) -> i64
        %own = arith.cmpi sge, %o, %c0 : i64
        %first = arith.select %own, %node, %d : i64
        %p1 = arith.addi %first, %c1 : i64
        %i3 = arith.addi %w#0, %c1 : i64
        scf.yield %i3, %w#2, %p1 : i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
    } else {
      scf.yield %ff#0, %ff#1, %pend0 : i64, i64, i64
    }
    %has = arith.cmpi ne, %sc#2, %c0 : i64
    %res:2 = scf.if %has -> (i64, i64) {
      %node = arith.subi %sc#2, %c1 : i64
      %pid = func.call @ac_ld(%out, %node) : (!llvm.ptr, i64) -> i64
      %nd = func.call @ac_ld(%dict, %node) : (!llvm.ptr, i64) -> i64
      %np = arith.addi %nd, %c1 : i64
      scf.yield %pid, %np : i64, i64
    } else {
      scf.yield %cm1, %c0 : i64, i64
    }
    llvm.store %sc#0, %cur : i64, !llvm.ptr
    llvm.store %sc#1, %pp : i64, !llvm.ptr
    llvm.store %res#1, %qp : i64, !llvm.ptr
    return %res#0 : i64
  }

  func.func @ac_free(%ac: !llvm.ptr) {
    llvm.call @free(%ac) : (!llvm.ptr) -> ()
    return
  }
}
