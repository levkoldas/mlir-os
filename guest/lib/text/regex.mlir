// Regular expressions with RE2 syntax and semantics (R. Cox, RE2,
// github.com/google/re2; no backreferences or lookaround), run in time
// linear in the text: the pattern is parsed into a syntax tree, compiled
// by Thompson's construction (K. Thompson, "Regular Expression Search
// Algorithm", CACM 11(6), 1968) into a program of CLASS / SPLIT / JMP /
// BOL / EOL / MATCH instructions (R. Cox, "Regular Expression Matching:
// the Virtual Machine Approach", 2009), and executed by a lazily built DFA
// (R. Cox, "Regular Expression Matching in the Wild", 2010, RE2's DFA):
// each DFA state is the sorted set of NFA pcs a Thompson simulation would
// hold, built on first use from the state's set and one byte class and
// cached with its transition row.  The cache is bounded (rows of 4 bytes
// per byte class within RE_DFA_TRANS_BYTES = 256 KiB, at most 4096
// states, 64 Ki pc entries); when a search fills it, the cache is emptied
// for the next search and this one is finished by the Pike VM (the same
// simulation without caching), so every search is O(n * program size)
// worst case and O(n) once the states it needs are cached.
//
// Syntax (RE2's, over bytes): literals; . (any byte but \n); [...] and
// [^...] with ranges a-z, escapes and \d \w \s inside; \d \D \w \W \s \S
// (\d [0-9], \w [0-9A-Za-z_], \s [\t\n\f\r ]); \t \n \r \f \v \xHH;
// a backslash before any other byte that is not a letter or digit
// quotes it; * + ? {m} {m,} {m,n} (counts up to 1000), each optionally
// lazy with a trailing ?; | ; ( ) and (?: ); ^ and $ at the start and end
// of the text (the text is one line: there is no multi-line mode).
// Errors (-EINVAL): an unknown letter escape, a (? group other than (?:
// (no flags or named groups), a repetition operator with
// nothing to repeat or after another one, an unclosed ( or [, an
// unmatched ), a reversed range or count, a count above 1000, groups
// nested deeper than 64; -E2BIG for programs above RE_PROG_MAX = 16384
// instructions (counted repetitions multiply their operand).
//
// Semantics.  Byte semantics: a UTF-8 character in the pattern matches its
// byte sequence, while . and classes match single bytes.  re_match
// answers RE2's PartialMatch question (is there a match anywhere?): the
// DFA stops at the first state containing MATCH, so the preference order
// RE2 gives alternatives and lazy operators (leftmost-first) only matters
// for which match would be reported, and no match span is reported.
//
// Byte classes: bytes no class bitmap boundary separates share a column
// of the transition table (RE2's bytemap), so a DFA row has as many
// entries as the pattern distinguishes byte ranges, not 256.
//
// API:
//   re_compile(pat, len, *err) -> re
//       A compiled expression, or null with *err = -EINVAL, -E2BIG or
//       -ENOMEM.  One allocation of about 1 MiB at most (program, tables,
//       DFA cache).
//   re_match(re, s, n) -> 1 when re matches somewhere in s[0, n), else 0.
//       Mutates the DFA cache: one search at a time per re.
//   re_free(re)
//
// Data-parallel matching of one long text (T. Mytkowicz, M. Musuvathi,
// W. Schulte, "Data-Parallel Finite-State Machines", ASPLOS 2014, with
// the unanchored search's own speculation): from @RE_PAR_MIN bytes on,
// re_match cuts the text into @RE_CHUNK-byte chunks scanned by
// work.parallel_for, each on a private copy of the expression (its DFA
// cache included, rebased).  Chunk 0 starts from the start state; every
// other chunk from the fresh state F (the closure of pc 0 without BOL),
// which is a subset of the true state there because the unanchored search
// adds pc 0 at every position, so a MATCH found from F (or an ENDMATCH of
// F's run at the end of the text) is a real match.  Without one, a serial
// fix-up carries the true state T across the chunks: it runs T and F in
// lockstep from each chunk start until they are the same DFA state (then
// the chunk's speculative run is exact: T's end state is that run's,
// interned from its pc list), giving up the lockstep after
// @RE_CONVERGE bytes and finishing the chunk with T alone.  Smaller
// texts, callers that may not block or find no parallel width (sched_parallel_ok), and any chunk that fills its cache
// or lacks memory, take the serial search (the cache-full Pike VM
// fallback included), so the answer always equals the serial one.
// Measured (test_regex_par_bench, [0-9]{3}x, no match, method in
// guest/layout/libpar.mlir, RR-pinned vCPUs; speedup = serial / parallel
// time by input size, median of 3 boots): 128K 0.99, 256K 0.95 (one chunk),
// 512K 1.81, 1M 1.84, 2M 3.51, 4M 3.37, 8M 3.46.  Crossover, the cutoff:
// 512 KiB, two chunks (@RE_PAR_MIN).
//
// Complexity: compile O(pattern + program * byte classes); match O(n)
// when the needed states are cached, O(n * program) worst case; the
// parallel form adds one block copy per chunk and the fix-up's lockstep
// (at most @RE_CONVERGE bytes per chunk).
module {
  func.func private @sched_parallel_ok() -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  //===-- small helpers -------------------------------------------------------===//

  func.func private @rb(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %w = arith.extsi %v : i32 to i64
    return %w : i64
  }
  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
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

  // Byte-set bitmaps: 4 x i64, bit b of word b / 64.
  func.func private @bm_test(%bm: !llvm.ptr, %b: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %wi = arith.shrui %b, %c6 : i64
    %w = func.call @ld64(%bm, %wi) : (!llvm.ptr, i64) -> i64
    %sh = arith.andi %b, %c63 : i64
    %x = arith.shrui %w, %sh : i64
    %bit = arith.andi %x, %c1 : i64
    %s = arith.cmpi eq, %bit, %c1 : i64
    return %s : i1
  }
  // Sets bytes lo..hi (inclusive).
  func.func private @bm_range(%bm: !llvm.ptr, %lo: i64, %hi: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %end = arith.addi %hi, %c1 : i64
    scf.for %b = %lo to %end step %c1 : i64 {
      %wi = arith.shrui %b, %c6 : i64
      %w = func.call @ld64(%bm, %wi) : (!llvm.ptr, i64) -> i64
      %sh = arith.andi %b, %c63 : i64
      %m = arith.shli %c1, %sh : i64
      %w1 = arith.ori %w, %m : i64
      func.call @st64(%bm, %wi, %w1) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  // dst |= src, complemented first when neg.
  func.func private @bm_or(%dst: !llvm.ptr, %src: !llvm.ptr, %neg: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %ones = arith.constant -1 : i64
    %z = arith.constant 0 : i64
    %flip = arith.select %neg, %ones, %z : i64
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %a = func.call @ld64(%dst, %i) : (!llvm.ptr, i64) -> i64
      %b = func.call @ld64(%src, %i) : (!llvm.ptr, i64) -> i64
      %bf = arith.xori %b, %flip : i64
      %r = arith.ori %a, %bf : i64
      func.call @st64(%dst, %i, %r) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  func.func private @bm_not(%bm: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %ones = arith.constant -1 : i64
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %a = func.call @ld64(%bm, %i) : (!llvm.ptr, i64) -> i64
      %r = arith.xori %a, %ones : i64
      func.call @st64(%bm, %i, %r) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- parser --------------------------------------------------------------===//

  func.func private @ps_fail(%ps: !llvm.ptr) {
    %einval = arith.constant -22 : i64
    %c0 = arith.constant 0 : i64
    %e = layout.load %ps, @re_parser::@err : !llvm.ptr -> i64
    %first = arith.cmpi eq, %e, %c0 : i64
    scf.if %first {
      layout.store %einval, %ps, @re_parser::@err : i64, !llvm.ptr
    }
    return
  }
  func.func private @ps_ok(%ps: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %e = layout.load %ps, @re_parser::@err : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    return %ok : i1
  }
  // Byte at pos + k, or -1 past the end.
  func.func private @ps_peek(%ps: !llvm.ptr, %k: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %pat = layout.load %ps, @re_parser::@pat : !llvm.ptr -> !llvm.ptr
    %len = layout.load %ps, @re_parser::@len : !llvm.ptr -> i64
    %pos = layout.load %ps, @re_parser::@pos : !llvm.ptr -> i64
    %i = arith.addi %pos, %k : i64
    %in = arith.cmpi ult, %i, %len : i64
    %r = scf.if %in -> (i64) {
      %b = func.call @rb(%pat, %i) : (!llvm.ptr, i64) -> i64
      scf.yield %b : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
  func.func private @ps_skip(%ps: !llvm.ptr, %k: i64) {
    %pos = layout.load %ps, @re_parser::@pos : !llvm.ptr -> i64
    %p1 = arith.addi %pos, %k : i64
    layout.store %p1, %ps, @re_parser::@pos : i64, !llvm.ptr
    return
  }
  func.func private @ps_node(%ps: !llvm.ptr, %kind: i64, %a: i64, %b: i64, %c: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %nodes = layout.load %ps, @re_parser::@nodes : !llvm.ptr -> !llvm.ptr
    %k = layout.load %ps, @re_parser::@nnodes : !llvm.ptr -> i64
    %np = llvm.getelementptr %nodes[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
    %k32 = arith.trunci %kind : i64 to i32
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    %c32 = arith.trunci %c : i64 to i32
    layout.store %k32, %np, @re_node::@kind : i32, !llvm.ptr
    layout.store %a32, %np, @re_node::@a : i32, !llvm.ptr
    layout.store %b32, %np, @re_node::@b : i32, !llvm.ptr
    layout.store %c32, %np, @re_node::@c : i32, !llvm.ptr
    %k1 = arith.addi %k, %c1 : i64
    layout.store %k1, %ps, @re_parser::@nnodes : i64, !llvm.ptr
    return %k : i64
  }
  // A new empty class bitmap: (index, address).
  func.func private @ps_class(%ps: !llvm.ptr) -> (i64, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cls = layout.load %ps, @re_parser::@cls : !llvm.ptr -> !llvm.ptr
    %k = layout.load %ps, @re_parser::@ncls : !llvm.ptr -> i64
    %w = arith.muli %k, %c4 : i64
    %bm = llvm.getelementptr %cls[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k1 = arith.addi %k, %c1 : i64
    layout.store %k1, %ps, @re_parser::@ncls : i64, !llvm.ptr
    return %k, %bm : i64, !llvm.ptr
  }
  // A class node for the single byte b.
  func.func private @ps_lit(%ps: !llvm.ptr, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %kc = layout.constant @RE_N_CLASS
    %k:2 = func.call @ps_class(%ps) : (!llvm.ptr) -> (i64, !llvm.ptr)
    func.call @bm_range(%k#1, %b, %b) : (!llvm.ptr, i64, i64) -> ()
    %n = func.call @ps_node(%ps, %kc, %k#0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %n : i64
  }

  // Perl class \d \w \s (lower-case letter e) ORed into bm, complemented
  // for the upper-case forms: \d [0-9], \w [0-9A-Za-z_], \s [\t\n\f\r ]
  // (RE2's definitions).  Returns false for any other letter.
  func.func private @ps_perl(%bm: !llvm.ptr, %e: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %c65 = arith.constant 65 : i64
    %c90 = arith.constant 90 : i64
    %c95 = arith.constant 95 : i64
    %c97 = arith.constant 97 : i64
    %c122 = arith.constant 122 : i64
    %ch_d = arith.constant 100 : i64
    %ch_s = arith.constant 115 : i64
    %ch_w = arith.constant 119 : i64
    %low = arith.ori %e, %c32 : i64
    %upper = arith.cmpi ne, %low, %e : i64
    %isd = arith.cmpi eq, %low, %ch_d : i64
    %iss = arith.cmpi eq, %low, %ch_s : i64
    %isw = arith.cmpi eq, %low, %ch_w : i64
    %a0 = arith.ori %isd, %iss : i1
    %known = arith.ori %a0, %isw : i1
    scf.if %known {
      %tmp = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        func.call @st64(%tmp, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %dw = arith.ori %isd, %isw : i1
      scf.if %dw {
        func.call @bm_range(%tmp, %c48, %c57) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %isw {
        func.call @bm_range(%tmp, %c65, %c90) : (!llvm.ptr, i64, i64) -> ()
        func.call @bm_range(%tmp, %c97, %c122) : (!llvm.ptr, i64, i64) -> ()
        func.call @bm_range(%tmp, %c95, %c95) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %iss {
        func.call @bm_range(%tmp, %c9, %c10) : (!llvm.ptr, i64, i64) -> ()
        func.call @bm_range(%tmp, %c12, %c13) : (!llvm.ptr, i64, i64) -> ()
        func.call @bm_range(%tmp, %c32, %c32) : (!llvm.ptr, i64, i64) -> ()
      }
      func.call @bm_or(%bm, %tmp, %upper) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    }
    return %known : i1
  }

  // Value of hex digit c, or -1.
  func.func private @ps_hex(%c: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c87 = arith.constant 87 : i64
    %c9 = arith.constant 9 : i64
    %c97 = arith.constant 97 : i64
    %c102 = arith.constant 102 : i64
    %cm1 = arith.constant -1 : i64
    %d = arith.subi %c, %c48 : i64
    %isd = arith.cmpi ule, %d, %c9 : i64
    %l = arith.ori %c, %c32 : i64
    %ge = arith.cmpi uge, %l, %c97 : i64
    %le = arith.cmpi ule, %l, %c102 : i64
    %isx = arith.andi %ge, %le : i1
    %xv = arith.subi %l, %c87 : i64
    %r0 = arith.select %isx, %xv, %cm1 : i64
    %r = arith.select %isd, %d, %r0 : i64
    return %r : i64
  }

  // The byte of a single-byte escape whose letter (after '\') is the
  // next pattern byte, consumed: \t \n \r \f \v, \xHH, or any byte other
  // than an ASCII letter or digit standing for itself.  -1 (nothing
  // consumed) for other letters and digits and at the end.
  func.func private @ps_esc_byte(%ps: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %c97 = arith.constant 97 : i64
    %c122 = arith.constant 122 : i64
    %cm1 = arith.constant -1 : i64
    %ch_t = arith.constant 116 : i64
    %ch_n = arith.constant 110 : i64
    %ch_r = arith.constant 114 : i64
    %ch_f = arith.constant 102 : i64
    %ch_v = arith.constant 118 : i64
    %ch_x = arith.constant 120 : i64
    %e = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
    %l = arith.ori %e, %c32 : i64
    %la = arith.cmpi uge, %l, %c97 : i64
    %lz = arith.cmpi ule, %l, %c122 : i64
    %letter = arith.andi %la, %lz : i1
    %da = arith.cmpi uge, %e, %c48 : i64
    %dz = arith.cmpi ule, %e, %c57 : i64
    %digit = arith.andi %da, %dz : i1
    %alnum = arith.ori %letter, %digit : i1
    %end = arith.cmpi slt, %e, %c0 : i64
    %t0 = arith.cmpi eq, %e, %ch_t : i64
    %n0 = arith.cmpi eq, %e, %ch_n : i64
    %r0 = arith.cmpi eq, %e, %ch_r : i64
    %f0 = arith.cmpi eq, %e, %ch_f : i64
    %v0 = arith.cmpi eq, %e, %ch_v : i64
    %x0 = arith.cmpi eq, %e, %ch_x : i64
    %s0 = arith.select %t0, %c9, %cm1 : i64
    %s1 = arith.select %n0, %c10, %s0 : i64
    %s2 = arith.select %r0, %c13, %s1 : i64
    %s3 = arith.select %f0, %c12, %s2 : i64
    %ctl = arith.select %v0, %c11, %s3 : i64
    %r = scf.if %end -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %r1 = scf.if %x0 -> (i64) {
        %h1 = func.call @ps_peek(%ps, %c1) : (!llvm.ptr, i64) -> i64
        %h2 = func.call @ps_peek(%ps, %c2) : (!llvm.ptr, i64) -> i64
        %v1 = func.call @ps_hex(%h1) : (i64) -> i64
        %v2 = func.call @ps_hex(%h2) : (i64) -> i64
        %ok1 = arith.cmpi sge, %v1, %c0 : i64
        %ok2 = arith.cmpi sge, %v2, %c0 : i64
        %ok = arith.andi %ok1, %ok2 : i1
        %hi = arith.muli %v1, %c4 : i64
        %hi4 = arith.muli %hi, %c4 : i64
        %v = arith.addi %hi4, %v2 : i64
        scf.if %ok {
          func.call @ps_skip(%ps, %c3) : (!llvm.ptr, i64) -> ()
        }
        %rv = arith.select %ok, %v, %cm1 : i64
        scf.yield %rv : i64
      } else {
        %isctl = arith.cmpi sge, %ctl, %c0 : i64
        %t = arith.constant true
        %notalnum = arith.xori %alnum, %t : i1
        %val = arith.select %isctl, %ctl, %e : i64
        %good = arith.ori %isctl, %notalnum : i1
        scf.if %good {
          func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
        }
        %rv = arith.select %good, %val, %cm1 : i64
        scf.yield %rv : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // [...] after the '['; returns the class node.
  func.func private @ps_bracket(%ps: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c45 = arith.constant 45 : i64
    %c92 = arith.constant 92 : i64
    %c93 = arith.constant 93 : i64
    %c94 = arith.constant 94 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %kc = layout.constant @RE_N_CLASS
    %k:2 = func.call @ps_class(%ps) : (!llvm.ptr) -> (i64, !llvm.ptr)
    %first = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
    %neg = arith.cmpi eq, %first, %c94 : i64
    scf.if %neg {
      func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
    }
    // (more items, at the first item)
    %done = scf.while (%start = %true) : (i1) -> i1 {
      %ok = func.call @ps_ok(%ps) : (!llvm.ptr) -> i1
      %c = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
      %end = arith.cmpi slt, %c, %c0 : i64
      scf.if %end {
        func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
      }
      %close = arith.cmpi eq, %c, %c93 : i64
      %nstart = arith.xori %start, %true : i1
      %closes = arith.andi %close, %nstart : i1
      scf.if %closes {
        func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
      }
      %stop0 = arith.ori %end, %closes : i1
      %nok = arith.xori %ok, %true : i1
      %stop = arith.ori %stop0, %nok : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %start : i1
    } do {
    ^bb0(%s0: i1):
      // One item: a perl class, or a byte (escaped or not) optionally
      // followed by -hi.
      %c = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
      func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
      %isesc = arith.cmpi eq, %c, %c92 : i64
      %lo = scf.if %isesc -> (i64) {
        %e = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
        %perl = func.call @ps_perl(%k#1, %e) : (!llvm.ptr, i64) -> i1
        %v = scf.if %perl -> (i64) {
          func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
          %m2 = arith.constant -2 : i64
          scf.yield %m2 : i64
        } else {
          %b = func.call @ps_esc_byte(%ps) : (!llvm.ptr) -> i64
          %bad = arith.cmpi slt, %b, %c0 : i64
          scf.if %bad {
            func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
          }
          scf.yield %b : i64
        }
        scf.yield %v : i64
      } else {
        scf.yield %c : i64
      }
      %byte = arith.cmpi sge, %lo, %c0 : i64
      scf.if %byte {
        %dash = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
        %after = func.call @ps_peek(%ps, %c1) : (!llvm.ptr, i64) -> i64
        %isdash = arith.cmpi eq, %dash, %c45 : i64
        %notclose = arith.cmpi ne, %after, %c93 : i64
        %notend = arith.cmpi sge, %after, %c0 : i64
        %r0 = arith.andi %isdash, %notclose : i1
        %range = arith.andi %r0, %notend : i1
        %hi = scf.if %range -> (i64) {
          func.call @ps_skip(%ps, %c2) : (!llvm.ptr, i64) -> ()
          %hesc = arith.cmpi eq, %after, %c92 : i64
          %h = scf.if %hesc -> (i64) {
            %b = func.call @ps_esc_byte(%ps) : (!llvm.ptr) -> i64
            scf.yield %b : i64
          } else {
            scf.yield %after : i64
          }
          scf.yield %h : i64
        } else {
          scf.yield %lo : i64
        }
        %badhi = arith.cmpi slt, %hi, %lo : i64
        scf.if %badhi {
          func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
        } else {
          func.call @bm_range(%k#1, %lo, %hi) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      scf.yield %false : i1
    }
    scf.if %neg {
      func.call @bm_not(%k#1) : (!llvm.ptr) -> ()
    }
    %n = func.call @ps_node(%ps, %kc, %k#0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %n : i64
  }

  // {m}, {m,} or {m,n} at pos + 1 (pos at the '{'): (valid, m, n, length
  // including the braces); n = -1 for no maximum.
  func.func private @ps_counts(%ps: !llvm.ptr) -> (i1, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c44 = arith.constant 44 : i64
    %c48 = arith.constant 48 : i64
    %c125 = arith.constant 125 : i64
    %cm1 = arith.constant -1 : i64
    %big = arith.constant 100000 : i64
    %c9 = arith.constant 9 : i64
    // Digits from offset k: (value capped above RE_REP_MAX, end offset).
    %m:2 = scf.while (%k = %c1, %v = %c0) : (i64, i64) -> (i64, i64) {
      %ch = func.call @ps_peek(%ps, %k) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %ch, %c48 : i64
      %isd = arith.cmpi ule, %d, %c9 : i64
      scf.condition(%isd) %k, %v : i64, i64
    } do {
    ^bb0(%k0: i64, %v0: i64):
      %ch = func.call @ps_peek(%ps, %k0) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %ch, %c48 : i64
      %v10 = arith.muli %v0, %c10 : i64
      %v1 = arith.addi %v10, %d : i64
      %v2 = arith.minui %v1, %big : i64
      %k1 = arith.addi %k0, %c1 : i64
      scf.yield %k1, %v2 : i64, i64
    }
    %hasm = arith.cmpi ugt, %m#0, %c1 : i64
    %sep = func.call @ps_peek(%ps, %m#0) : (!llvm.ptr, i64) -> i64
    %comma = arith.cmpi eq, %sep, %c44 : i64
    %k2 = arith.addi %m#0, %c1 : i64
    %n:2 = scf.while (%k = %k2, %v = %c0) : (i64, i64) -> (i64, i64) {
      %ch = func.call @ps_peek(%ps, %k) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %ch, %c48 : i64
      %isd = arith.cmpi ule, %d, %c9 : i64
      %go = arith.andi %isd, %comma : i1
      scf.condition(%go) %k, %v : i64, i64
    } do {
    ^bb0(%k0: i64, %v0: i64):
      %ch = func.call @ps_peek(%ps, %k0) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %ch, %c48 : i64
      %v10 = arith.muli %v0, %c10 : i64
      %v1 = arith.addi %v10, %d : i64
      %v2 = arith.minui %v1, %big : i64
      %k1 = arith.addi %k0, %c1 : i64
      scf.yield %k1, %v2 : i64, i64
    }
    %hasn = arith.cmpi ugt, %n#0, %k2 : i64
    %endk = arith.select %comma, %n#0, %m#0 : i64
    %close = func.call @ps_peek(%ps, %endk) : (!llvm.ptr, i64) -> i64
    %closed = arith.cmpi eq, %close, %c125 : i64
    %valid = arith.andi %hasm, %closed : i1
    %open = arith.select %hasn, %n#1, %cm1 : i64
    %max = arith.select %comma, %open, %m#1 : i64
    %len = arith.addi %endk, %c1 : i64
    return %valid, %m#1, %max, %len : i1, i64, i64, i64
  }

  func.func private @ps_atom(%ps: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c255 = arith.constant 255 : i64
    %c11 = arith.constant 11 : i64
    %c9 = arith.constant 9 : i64
    %cm1 = arith.constant -1 : i64
    %lp = arith.constant 40 : i64
    %rp = arith.constant 41 : i64
    %star = arith.constant 42 : i64
    %plus = arith.constant 43 : i64
    %dot = arith.constant 46 : i64
    %colon = arith.constant 58 : i64
    %quest = arith.constant 63 : i64
    %lb = arith.constant 91 : i64
    %bs = arith.constant 92 : i64
    %caret = arith.constant 94 : i64
    %dollar = arith.constant 36 : i64
    %kc = layout.constant @RE_N_CLASS
    %kbol = layout.constant @RE_N_BOL
    %keol = layout.constant @RE_N_EOL
    %dmax = layout.constant @RE_DEPTH_MAX
    %c = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
    func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
    %isgrp = arith.cmpi eq, %c, %lp : i64
    %r = scf.if %isgrp -> (i64) {
      %q = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
      %q2 = func.call @ps_peek(%ps, %c1) : (!llvm.ptr, i64) -> i64
      %isq = arith.cmpi eq, %q, %quest : i64
      %isc = arith.cmpi eq, %q2, %colon : i64
      %nc = arith.andi %isq, %isc : i1
      scf.if %nc {
        func.call @ps_skip(%ps, %c2) : (!llvm.ptr, i64) -> ()
      }
      %d = layout.load %ps, @re_parser::@depth : !llvm.ptr -> i64
      %d1 = arith.addi %d, %c1 : i64
      layout.store %d1, %ps, @re_parser::@depth : i64, !llvm.ptr
      %deep = arith.cmpi sgt, %d1, %dmax : i64
      %bad = arith.xori %isq, %nc : i1
      %stop = arith.ori %deep, %bad : i1
      scf.if %stop {
        func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
      }
      %n = scf.if %stop -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %inner = func.call @ps_alt(%ps) : (!llvm.ptr) -> i64
        %close = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
        %closed = arith.cmpi eq, %close, %rp : i64
        scf.if %closed {
          func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
        } else {
          func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
        }
        scf.yield %inner : i64
      }
      layout.store %d, %ps, @re_parser::@depth : i64, !llvm.ptr
      scf.yield %n : i64
    } else {
      %isbr = arith.cmpi eq, %c, %lb : i64
      %r1 = scf.if %isbr -> (i64) {
        %n = func.call @ps_bracket(%ps) : (!llvm.ptr) -> i64
        scf.yield %n : i64
      } else {
        %isdot = arith.cmpi eq, %c, %dot : i64
        %r2 = scf.if %isdot -> (i64) {
          // any byte but \n
          %k:2 = func.call @ps_class(%ps) : (!llvm.ptr) -> (i64, !llvm.ptr)
          func.call @bm_range(%k#1, %c0, %c9) : (!llvm.ptr, i64, i64) -> ()
          func.call @bm_range(%k#1, %c11, %c255) : (!llvm.ptr, i64, i64) -> ()
          %n = func.call @ps_node(%ps, %kc, %k#0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          scf.yield %n : i64
        } else {
          %isbol = arith.cmpi eq, %c, %caret : i64
          %iseol = arith.cmpi eq, %c, %dollar : i64
          %anch = arith.ori %isbol, %iseol : i1
          %r3 = scf.if %anch -> (i64) {
            %kind = arith.select %isbol, %kbol, %keol : i64
            %n = func.call @ps_node(%ps, %kind, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            scf.yield %n : i64
          } else {
            %isesc = arith.cmpi eq, %c, %bs : i64
            %r4 = scf.if %isesc -> (i64) {
              %e = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
              %k:2 = func.call @ps_class(%ps) : (!llvm.ptr) -> (i64, !llvm.ptr)
              %perl = func.call @ps_perl(%k#1, %e) : (!llvm.ptr, i64) -> i1
              scf.if %perl {
                func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
              } else {
                %b = func.call @ps_esc_byte(%ps) : (!llvm.ptr) -> i64
                %bad = arith.cmpi slt, %b, %c0 : i64
                scf.if %bad {
                  func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
                } else {
                  func.call @bm_range(%k#1, %b, %b) : (!llvm.ptr, i64, i64) -> ()
                }
              }
              %n = func.call @ps_node(%ps, %kc, %k#0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
              scf.yield %n : i64
            } else {
              // A repetition operator with nothing to repeat, an
              // unmatched ')' or the end: syntax errors (RE2: "missing
              // argument to repetition operator").  Anything else,
              // including '{' and ']', is a literal byte.
              %iss = arith.cmpi eq, %c, %star : i64
              %isp = arith.cmpi eq, %c, %plus : i64
              %isq = arith.cmpi eq, %c, %quest : i64
              %isr = arith.cmpi eq, %c, %rp : i64
              %ise = arith.cmpi slt, %c, %c0 : i64
              %b0 = arith.ori %iss, %isp : i1
              %b1 = arith.ori %b0, %isq : i1
              %b2 = arith.ori %b1, %isr : i1
              %bad = arith.ori %b2, %ise : i1
              %r5 = scf.if %bad -> (i64) {
                func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
                scf.yield %cm1 : i64
              } else {
                %n = func.call @ps_lit(%ps, %c) : (!llvm.ptr, i64) -> i64
                scf.yield %n : i64
              }
              scf.yield %r5 : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // atom, then at most one of * + ? {m} {m,} {m,n}, optionally followed
  // by '?' (lazy).  A second operator is an error, as in RE2.
  func.func private @ps_repeat(%ps: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %star = arith.constant 42 : i64
    %plus = arith.constant 43 : i64
    %quest = arith.constant 63 : i64
    %lbrace = arith.constant 123 : i64
    %false = arith.constant false
    %krep = layout.constant @RE_N_REP
    %klazy = layout.constant @RE_N_LAZY
    %rmax = layout.constant @RE_REP_MAX
    %a = func.call @ps_atom(%ps) : (!llvm.ptr) -> i64
    %ok = func.call @ps_ok(%ps) : (!llvm.ptr) -> i1
    %r = scf.if %ok -> (i64) {
      %c = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
      %iss = arith.cmpi eq, %c, %star : i64
      %isp = arith.cmpi eq, %c, %plus : i64
      %isq = arith.cmpi eq, %c, %quest : i64
      %isb = arith.cmpi eq, %c, %lbrace : i64
      %cnt:4 = scf.if %isb -> (i1, i64, i64, i64) {
        %v:4 = func.call @ps_counts(%ps) : (!llvm.ptr) -> (i1, i64, i64, i64)
        scf.yield %v#0, %v#1, %v#2, %v#3 : i1, i64, i64, i64
      } else {
        scf.yield %false, %c0, %c0, %c0 : i1, i64, i64, i64
      }
      %o0 = arith.ori %iss, %isp : i1
      %o1 = arith.ori %o0, %isq : i1
      %isop = arith.ori %o1, %cnt#0 : i1
      %r1 = scf.if %isop -> (i64) {
        %len = arith.select %cnt#0, %cnt#3, %c1 : i64
        func.call @ps_skip(%ps, %len) : (!llvm.ptr, i64) -> ()
        %mn0 = arith.select %isp, %c1, %c0 : i64
        %mx0 = arith.select %isq, %c1, %cm1 : i64
        %mn = arith.select %cnt#0, %cnt#1, %mn0 : i64
        %mx = arith.select %cnt#0, %cnt#2, %mx0 : i64
        %l = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
        %lazy = arith.cmpi eq, %l, %quest : i64
        scf.if %lazy {
          func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
        }
        // Range checks: m <= RE_REP_MAX, n <= RE_REP_MAX, m <= n.
        %mbig = arith.cmpi sgt, %mn, %rmax : i64
        %nbig = arith.cmpi sgt, %mx, %rmax : i64
        %bounded = arith.cmpi sge, %mx, %c0 : i64
        %inv = arith.cmpi slt, %mx, %mn : i64
        %binv = arith.andi %bounded, %inv : i1
        %e0 = arith.ori %mbig, %nbig : i1
        %e1 = arith.ori %e0, %binv : i1
        // A second repetition operator.
        %c2 = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
        %s2 = arith.cmpi eq, %c2, %star : i64
        %p2 = arith.cmpi eq, %c2, %plus : i64
        %q2 = arith.cmpi eq, %c2, %quest : i64
        %b2 = arith.cmpi eq, %c2, %lbrace : i64
        %cnt2 = scf.if %b2 -> (i1) {
          %v:4 = func.call @ps_counts(%ps) : (!llvm.ptr) -> (i1, i64, i64, i64)
          scf.yield %v#0 : i1
        } else {
          scf.yield %false : i1
        }
        %d0 = arith.ori %s2, %p2 : i1
        %d1 = arith.ori %d0, %q2 : i1
        %d2 = arith.ori %d1, %cnt2 : i1
        %bad = arith.ori %e1, %d2 : i1
        scf.if %bad {
          func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
        }
        %kind = arith.select %lazy, %klazy, %krep : i64
        %n = func.call @ps_node(%ps, %kind, %a, %mn, %mx) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %n : i64
      } else {
        scf.yield %a : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %a : i64
    }
    return %r : i64
  }

  // repeat* up to '|', ')' or the end (EMPTY when there is none).
  func.func private @ps_concat(%ps: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %bar = arith.constant 124 : i64
    %rp = arith.constant 41 : i64
    %kcat = layout.constant @RE_N_CAT
    %kempty = layout.constant @RE_N_EMPTY
    %n = scf.while (%acc = %cm1) : (i64) -> i64 {
      %ok = func.call @ps_ok(%ps) : (!llvm.ptr) -> i1
      %c = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
      %end = arith.cmpi slt, %c, %c0 : i64
      %isbar = arith.cmpi eq, %c, %bar : i64
      %isrp = arith.cmpi eq, %c, %rp : i64
      %s0 = arith.ori %end, %isbar : i1
      %stop = arith.ori %s0, %isrp : i1
      %t = arith.constant true
      %more = arith.xori %stop, %t : i1
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %acc : i64
    } do {
    ^bb0(%acc0: i64):
      %r = func.call @ps_repeat(%ps) : (!llvm.ptr) -> i64
      %none = arith.cmpi slt, %acc0, %c0 : i64
      %acc1 = scf.if %none -> (i64) {
        scf.yield %r : i64
      } else {
        %x = func.call @ps_node(%ps, %kcat, %acc0, %r, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %acc1 : i64
    }
    %empty = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %empty -> (i64) {
      %x = func.call @ps_node(%ps, %kempty, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func private @ps_alt(%ps: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bar = arith.constant 124 : i64
    %kalt = layout.constant @RE_N_ALT
    %first = func.call @ps_concat(%ps) : (!llvm.ptr) -> i64
    %n = scf.while (%acc = %first) : (i64) -> i64 {
      %ok = func.call @ps_ok(%ps) : (!llvm.ptr) -> i1
      %c = func.call @ps_peek(%ps, %c0) : (!llvm.ptr, i64) -> i64
      %isbar = arith.cmpi eq, %c, %bar : i64
      %go = arith.andi %isbar, %ok : i1
      scf.condition(%go) %acc : i64
    } do {
    ^bb0(%acc0: i64):
      func.call @ps_skip(%ps, %c1) : (!llvm.ptr, i64) -> ()
      %r = func.call @ps_concat(%ps) : (!llvm.ptr) -> i64
      %x = func.call @ps_node(%ps, %kalt, %acc0, %r, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %n : i64
  }

  //===-- compiler: syntax tree -> program ------------------------------------===//

  // Appends an instruction; returns its pc (sets E2BIG past RE_PROG_MAX).
  func.func private @pg_emit(%ps: !llvm.ptr, %op: i64, %x: i64, %y: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %e2big = arith.constant -7 : i64
    %c0 = arith.constant 0 : i64
    %max = layout.constant @RE_PROG_MAX
    %pc = layout.load %ps, @re_parser::@nprog : !llvm.ptr -> i64
    %room = arith.cmpi slt, %pc, %max : i64
    scf.if %room {
      %prog = layout.load %ps, @re_parser::@prog : !llvm.ptr -> !llvm.ptr
      func.call @pg_set(%prog, %pc, %op, %x, %y) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %pc1 = arith.addi %pc, %c1 : i64
      layout.store %pc1, %ps, @re_parser::@nprog : i64, !llvm.ptr
    } else {
      %e = layout.load %ps, @re_parser::@err : !llvm.ptr -> i64
      %first = arith.cmpi eq, %e, %c0 : i64
      scf.if %first {
        layout.store %e2big, %ps, @re_parser::@err : i64, !llvm.ptr
      }
    }
    return %pc : i64
  }
  func.func private @pg_inst(%prog: !llvm.ptr, %pc: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %prog[%pc] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<12 x i8>
    return %p : !llvm.ptr
  }
  func.func private @pg_set(%prog: !llvm.ptr, %pc: i64, %op: i64, %x: i64, %y: i64) {
    %p = func.call @pg_inst(%prog, %pc) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = arith.trunci %op : i64 to i32
    %a = arith.trunci %x : i64 to i32
    %b = arith.trunci %y : i64 to i32
    layout.store %o, %p, @re_inst::@op : i32, !llvm.ptr
    layout.store %a, %p, @re_inst::@x : i32, !llvm.ptr
    layout.store %b, %p, @re_inst::@y : i32, !llvm.ptr
    return
  }
  // (op, x, y) of instruction pc.
  func.func private @pg_get(%prog: !llvm.ptr, %pc: i64) -> (i64, i64, i64) {
    %p = func.call @pg_inst(%prog, %pc) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = layout.load %p, @re_inst::@op : !llvm.ptr -> i32
    %a = layout.load %p, @re_inst::@x : !llvm.ptr -> i32
    %b = layout.load %p, @re_inst::@y : !llvm.ptr -> i32
    %o64 = arith.extsi %o : i32 to i64
    %a64 = arith.extsi %a : i32 to i64
    %b64 = arith.extsi %b : i32 to i64
    return %o64, %a64, %b64 : i64, i64, i64
  }
  // Writes a SPLIT at pc to (next, other), swapped when lazy.
  func.func private @pg_split(%ps: !llvm.ptr, %pc: i64, %next: i64, %other: i64, %lazy: i1) {
    %ok = func.call @ps_ok(%ps) : (!llvm.ptr) -> i1
    scf.if %ok {
      %prog = layout.load %ps, @re_parser::@prog : !llvm.ptr -> !llvm.ptr
      %op = layout.constant @RE_OP_SPLIT
      %x = arith.select %lazy, %other, %next : i64
      %y = arith.select %lazy, %next, %other : i64
      func.call @pg_set(%prog, %pc, %op, %x, %y) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  // Thompson's construction (Thompson, CACM 11(6), 1968, in the
  // instruction form of Cox, "Regular Expression Matching: the Virtual
  // Machine Approach", 2009): code for node k at the end of the program.
  func.func private @pg_node(%ps: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ok = func.call @ps_ok(%ps) : (!llvm.ptr) -> i1
    scf.if %ok {
      %nodes = layout.load %ps, @re_parser::@nodes : !llvm.ptr -> !llvm.ptr
      %np = llvm.getelementptr %nodes[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
      %kind32 = layout.load %np, @re_node::@kind : !llvm.ptr -> i32
      %a32 = layout.load %np, @re_node::@a : !llvm.ptr -> i32
      %b32 = layout.load %np, @re_node::@b : !llvm.ptr -> i32
      %cc32 = layout.load %np, @re_node::@c : !llvm.ptr -> i32
      %kind = arith.extsi %kind32 : i32 to i64
      %a = arith.extsi %a32 : i32 to i64
      %b = arith.extsi %b32 : i32 to i64
      %cc = arith.extsi %cc32 : i32 to i64
      %nclass = layout.constant @RE_N_CLASS
      %ncat = layout.constant @RE_N_CAT
      %nalt = layout.constant @RE_N_ALT
      %nrep = layout.constant @RE_N_REP
      %nlazy = layout.constant @RE_N_LAZY
      %nbol = layout.constant @RE_N_BOL
      %neol = layout.constant @RE_N_EOL
      %oclass = layout.constant @RE_OP_CLASS
      %ojmp = layout.constant @RE_OP_JMP
      %obol = layout.constant @RE_OP_BOL
      %oeol = layout.constant @RE_OP_EOL
      %isclass = arith.cmpi eq, %kind, %nclass : i64
      %iscat = arith.cmpi eq, %kind, %ncat : i64
      %isalt = arith.cmpi eq, %kind, %nalt : i64
      %isrep = arith.cmpi eq, %kind, %nrep : i64
      %islazy = arith.cmpi eq, %kind, %nlazy : i64
      %isbol = arith.cmpi eq, %kind, %nbol : i64
      %iseol = arith.cmpi eq, %kind, %neol : i64
      %anyrep = arith.ori %isrep, %islazy : i1
      scf.if %isclass {
        %pc = func.call @pg_emit(%ps, %oclass, %a, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      scf.if %isbol {
        %pc = func.call @pg_emit(%ps, %obol, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      scf.if %iseol {
        %pc = func.call @pg_emit(%ps, %oeol, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      scf.if %iscat {
        func.call @pg_node(%ps, %a) : (!llvm.ptr, i64) -> ()
        func.call @pg_node(%ps, %b) : (!llvm.ptr, i64) -> ()
      }
      scf.if %isalt {
        // L: SPLIT L1, L2   L1: a   JMP end   L2: b   end:
        %s = func.call @pg_emit(%ps, %ojmp, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        func.call @pg_node(%ps, %a) : (!llvm.ptr, i64) -> ()
        %j = func.call @pg_emit(%ps, %ojmp, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        %l2 = layout.load %ps, @re_parser::@nprog : !llvm.ptr -> i64
        func.call @pg_node(%ps, %b) : (!llvm.ptr, i64) -> ()
        %end = layout.load %ps, @re_parser::@nprog : !llvm.ptr -> i64
        %s1 = arith.addi %s, %c1 : i64
        func.call @pg_split(%ps, %s, %s1, %l2, %false) : (!llvm.ptr, i64, i64, i64, i1) -> ()
        %ok2 = func.call @ps_ok(%ps) : (!llvm.ptr) -> i1
        scf.if %ok2 {
          %prog = layout.load %ps, @re_parser::@prog : !llvm.ptr -> !llvm.ptr
          func.call @pg_set(%prog, %j, %ojmp, %end, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        }
      }
      scf.if %anyrep {
        func.call @pg_repeat(%ps, %a, %b, %cc, %islazy) : (!llvm.ptr, i64, i64, i64, i1) -> ()
      }
    }
    return
  }

  // a{mn,mx} (mx = -1: unbounded): mn copies, then either a loop (x* as
  // L: SPLIT L+1, end; x; JMP L -- or, after at least one copy, the last
  // copy looping back: L: x; SPLIT L, next) or mx - mn nested optional
  // copies SPLIT next, end; x (RE2's expansion of counted repetition).
  func.func private @pg_repeat(%ps: !llvm.ptr, %a: i64, %mn: i64, %mx: i64, %lazy: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ojmp = layout.constant @RE_OP_JMP
    %unb = arith.cmpi slt, %mx, %c0 : i64
    %loopback = arith.cmpi sgt, %mn, %c0 : i64
    %lb = arith.andi %unb, %loopback : i1
    // Plain copies: mn, or mn - 1 when the last one loops back.
    %plain0 = arith.subi %mn, %c1 : i64
    %plain = arith.select %lb, %plain0, %mn : i64
    scf.for %i = %c0 to %plain step %c1 : i64 {
      func.call @pg_node(%ps, %a) : (!llvm.ptr, i64) -> ()
    }
    scf.if %unb {
      scf.if %lb {
        %l = layout.load %ps, @re_parser::@nprog : !llvm.ptr -> i64
        func.call @pg_node(%ps, %a) : (!llvm.ptr, i64) -> ()
        %s = func.call @pg_emit(%ps, %ojmp, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        %next = arith.addi %s, %c1 : i64
        func.call @pg_split(%ps, %s, %l, %next, %lazy) : (!llvm.ptr, i64, i64, i64, i1) -> ()
      } else {
        %s = func.call @pg_emit(%ps, %ojmp, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        func.call @pg_node(%ps, %a) : (!llvm.ptr, i64) -> ()
        %j = func.call @pg_emit(%ps, %ojmp, %s, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        %end = arith.addi %j, %c1 : i64
        %s1 = arith.addi %s, %c1 : i64
        func.call @pg_split(%ps, %s, %s1, %end, %lazy) : (!llvm.ptr, i64, i64, i64, i1) -> ()
      }
    } else {
      %opt = arith.subi %mx, %mn : i64
      %first = layout.load %ps, @re_parser::@nprog : !llvm.ptr -> i64
      scf.for %i = %c0 to %opt step %c1 : i64 {
        %s = func.call @pg_emit(%ps, %ojmp, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        func.call @pg_node(%ps, %a) : (!llvm.ptr, i64) -> ()
      }
      // Every optional copy has the same length; patch each SPLIT to
      // (its copy, the common end).
      %end = layout.load %ps, @re_parser::@nprog : !llvm.ptr -> i64
      %any = arith.cmpi sgt, %opt, %c0 : i64
      scf.if %any {
        %span = arith.subi %end, %first : i64
        %step = arith.divui %span, %opt : i64
        scf.for %i = %c0 to %opt step %c1 : i64 {
          %off = arith.muli %i, %step : i64
          %s = arith.addi %first, %off : i64
          %s1 = arith.addi %s, %c1 : i64
          func.call @pg_split(%ps, %s, %s1, %end, %lazy) : (!llvm.ptr, i64, i64, i64, i1) -> ()
        }
      }
    }
    return
  }

  //===-- closure (shared by the DFA and the Pike VM) -------------------------===//

  // Follows the empty transitions from the nsrc pcs in src (JMP, SPLIT,
  // BOL when bol, EOL when eol) and appends each reached CLASS, MATCH and
  // pending EOL (when !eol) pc once to out[*nout ..] (a new visit
  // generation; out may alias nothing on the stack).  Returns 1 when a
  // MATCH was reached.
  func.func private @re_closure(%re: !llvm.ptr, %src: !llvm.ptr, %nsrc: i64, %bol: i1, %eol: i1, %out: !llvm.ptr, %nout: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %oclass = layout.constant @RE_OP_CLASS
    %osplit = layout.constant @RE_OP_SPLIT
    %ojmp = layout.constant @RE_OP_JMP
    %omatch = layout.constant @RE_OP_MATCH
    %obol = layout.constant @RE_OP_BOL
    %oeol = layout.constant @RE_OP_EOL
    %prog = layout.load %re, @regex::@prog : !llvm.ptr -> !llvm.ptr
    %mark = layout.load %re, @regex::@mark : !llvm.ptr -> !llvm.ptr
    %stack = layout.load %re, @regex::@stack : !llvm.ptr -> !llvm.ptr
    %g0 = layout.load %re, @regex::@gen : !llvm.ptr -> i64
    %gen = arith.addi %g0, %c1 : i64
    layout.store %gen, %re, @regex::@gen : i64, !llvm.ptr
    // Push the sources in reverse so they are explored in order.
    scf.for %i = %c0 to %nsrc step %c1 : i64 {
      %j0 = arith.subi %nsrc, %i : i64
      %j = arith.subi %j0, %c1 : i64
      %pc = func.call @ld32(%src, %j) : (!llvm.ptr, i64) -> i64
      func.call @st32(%stack, %i, %pc) : (!llvm.ptr, i64, i64) -> ()
    }
    %r:3 = scf.while (%sp = %nsrc, %n = %nout, %m = %false) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi sgt, %sp, %c0 : i64
      scf.condition(%more) %sp, %n, %m : i64, i64, i1
    } do {
    ^bb0(%sp0: i64, %n0: i64, %m0: i1):
      %top = arith.subi %sp0, %c1 : i64
      %pc = func.call @ld32(%stack, %top) : (!llvm.ptr, i64) -> i64
      %seen = func.call @ld64(%mark, %pc) : (!llvm.ptr, i64) -> i64
      %new = arith.cmpi ne, %seen, %gen : i64
      %res:3 = scf.if %new -> (i64, i64, i1) {
        func.call @st64(%mark, %pc, %gen) : (!llvm.ptr, i64, i64) -> ()
        %ins:3 = func.call @pg_get(%prog, %pc) : (!llvm.ptr, i64) -> (i64, i64, i64)
        %isjmp = arith.cmpi eq, %ins#0, %ojmp : i64
        %issplit = arith.cmpi eq, %ins#0, %osplit : i64
        %isbol = arith.cmpi eq, %ins#0, %obol : i64
        %iseol = arith.cmpi eq, %ins#0, %oeol : i64
        %ismatch = arith.cmpi eq, %ins#0, %omatch : i64
        %pc1 = arith.addi %pc, %c1 : i64
        %folbol = arith.andi %isbol, %bol : i1
        %foleol = arith.andi %iseol, %eol : i1
        %fol = arith.ori %folbol, %foleol : i1
        %neol = arith.xori %eol, %true : i1
        %pend = arith.andi %iseol, %neol : i1
        %isclass = arith.cmpi eq, %ins#0, %oclass : i64
        %k0 = arith.ori %isclass, %ismatch : i1
        %keep = arith.ori %k0, %pend : i1
        scf.if %keep {
          func.call @st32(%out, %n0, %pc) : (!llvm.ptr, i64, i64) -> ()
        }
        %ki = arith.extui %keep : i1 to i64
        %n1 = arith.addi %n0, %ki : i64
        %m1 = arith.ori %m0, %ismatch : i1
        // Push successors: SPLIT y then x (x explored first), JMP x,
        // a satisfied assertion pc + 1.
        %sp1 = scf.if %issplit -> (i64) {
          func.call @st32(%stack, %top, %ins#2) : (!llvm.ptr, i64, i64) -> ()
          func.call @st32(%stack, %sp0, %ins#1) : (!llvm.ptr, i64, i64) -> ()
          %s = arith.addi %sp0, %c1 : i64
          scf.yield %s : i64
        } else {
          %one = arith.ori %isjmp, %fol : i1
          %s = scf.if %one -> (i64) {
            %t = arith.select %isjmp, %ins#1, %pc1 : i64
            func.call @st32(%stack, %top, %t) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %sp0 : i64
          } else {
            scf.yield %top : i64
          }
          scf.yield %s : i64
        }
        scf.yield %sp1, %n1, %m1 : i64, i64, i1
      } else {
        scf.yield %top, %n0, %m0 : i64, i64, i1
      }
      scf.yield %res#0, %res#1, %res#2 : i64, i64, i1
    }
    return %r#1, %r#2 : i64, i1
  }

  // 1 when byte b is in the class of CLASS instruction pc.
  func.func private @re_accepts(%re: !llvm.ptr, %pc: i64, %b: i64) -> i1 {
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %oclass = layout.constant @RE_OP_CLASS
    %prog = layout.load %re, @regex::@prog : !llvm.ptr -> !llvm.ptr
    %ins:3 = func.call @pg_get(%prog, %pc) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %isc = arith.cmpi eq, %ins#0, %oclass : i64
    %r = scf.if %isc -> (i1) {
      %cls = layout.load %re, @regex::@cls : !llvm.ptr -> !llvm.ptr
      %w = arith.muli %ins#1, %c4 : i64
      %bm = llvm.getelementptr %cls[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t = func.call @bm_test(%bm, %b) : (!llvm.ptr, i64) -> i1
      scf.yield %t : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  //===-- Pike VM (Cox 2009; Thompson's simulation) ---------------------------===//

  // 1 when the program matches somewhere in s[0, n).  Thread lists are
  // pc sets (the closure's generations dedupe them), so the run is
  // O(n * nprog) time whatever the pattern.
  func.func private @re_pike(%re: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %la = layout.load %re, @regex::@memb : !llvm.ptr -> !llvm.ptr
    %lb = layout.load %re, @regex::@memb2 : !llvm.ptr -> !llvm.ptr
    %src = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
    func.call @st32(%src, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    %atend0 = arith.cmpi eq, %n, %c0 : i64
    %st0:2 = func.call @re_closure(%re, %src, %c1, %true, %atend0, %la, %c0) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, !llvm.ptr, i64) -> (i64, i1)
    // (position, current list, its length, matched, other list)
    %r:5 = scf.while (%i = %c0, %cl = %la, %cn = %st0#0, %m = %st0#1, %nl = %lb) : (i64, !llvm.ptr, i64, i1, !llvm.ptr) -> (i64, !llvm.ptr, i64, i1, !llvm.ptr) {
      %more = arith.cmpi ult, %i, %n : i64
      %nm = arith.xori %m, %true : i1
      %go = arith.andi %more, %nm : i1
      scf.condition(%go) %i, %cl, %cn, %m, %nl : i64, !llvm.ptr, i64, i1, !llvm.ptr
    } do {
    ^bb0(%i0: i64, %cl0: !llvm.ptr, %cn0: i64, %m0: i1, %nl0: !llvm.ptr):
      %b = func.call @rb(%s, %i0) : (!llvm.ptr, i64) -> i64
      // Successors of the threads that accept b, then a new thread at the
      // start (unanchored search), as one closure at position i + 1.
      %k = scf.for %j = %c0 to %cn0 step %c1 iter_args(%kk = %c0) -> (i64) : i64 {
        %pc = func.call @ld32(%cl0, %j) : (!llvm.ptr, i64) -> i64
        %acc = func.call @re_accepts(%re, %pc, %b) : (!llvm.ptr, i64, i64) -> i1
        %r1 = scf.if %acc -> (i64) {
          %pc1 = arith.addi %pc, %c1 : i64
          func.call @st32(%cl0, %kk, %pc1) : (!llvm.ptr, i64, i64) -> ()
          %k1 = arith.addi %kk, %c1 : i64
          scf.yield %k1 : i64
        } else {
          scf.yield %kk : i64
        }
        scf.yield %r1 : i64
      }
      func.call @st32(%cl0, %k, %c0) : (!llvm.ptr, i64, i64) -> ()
      %k1 = arith.addi %k, %c1 : i64
      %i1 = arith.addi %i0, %c1 : i64
      %atend = arith.cmpi eq, %i1, %n : i64
      %nx:2 = func.call @re_closure(%re, %cl0, %k1, %false, %atend, %nl0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, !llvm.ptr, i64) -> (i64, i1)
      scf.yield %i1, %nl0, %nx#0, %nx#1, %cl0 : i64, !llvm.ptr, i64, i1, !llvm.ptr
    }
    %ri = arith.extui %r#3 : i1 to i64
    return %ri : i64
  }

  //===-- lazy DFA (RE2's DFA: Cox, "Regular Expression Matching in the Wild",
  //     2010) ----------------------------------------------------------------===//

  func.func private @dfa_state(%re: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %states = layout.load %re, @regex::@states : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %states[%id] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
    return %p : !llvm.ptr
  }

  // Empties the state cache.
  func.func private @dfa_reset(%re: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    layout.store %c0, %re, @regex::@nstates : i64, !llvm.ptr
    layout.store %c0, %re, @regex::@pused : i64, !llvm.ptr
    layout.store %cm1, %re, @regex::@start : i64, !llvm.ptr
    %bk = layout.load %re, @regex::@buckets : !llvm.ptr -> !llvm.ptr
    %nb = layout.load %re, @regex::@nbuckets : !llvm.ptr -> i64
    scf.for %i = %c0 to %nb step %c1 : i64 {
      func.call @st32(%bk, %i, %cm1) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // The state for the nm pcs at memb (sorted here) with flags; a new one
  // when absent.  -1 when the cache is full.
  func.func private @dfa_intern(%re: !llvm.ptr, %memb: !llvm.ptr, %nm: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %mul = arith.constant -7046029254386353131 : i64
    %c29 = arith.constant 29 : i64
    // Insertion sort (sets are small; equal sets must compare equal).
    scf.for %i = %c1 to %nm step %c1 : i64 {
      %v = func.call @ld32(%memb, %i) : (!llvm.ptr, i64) -> i64
      %j = scf.while (%j0 = %i) : (i64) -> i64 {
        %pos = arith.cmpi sgt, %j0, %c0 : i64
        %gt = scf.if %pos -> (i1) {
          %jm = arith.subi %j0, %c1 : i64
          %w = func.call @ld32(%memb, %jm) : (!llvm.ptr, i64) -> i64
          %g = arith.cmpi sgt, %w, %v : i64
          scf.yield %g : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%gt) %j0 : i64
      } do {
      ^bb0(%j1: i64):
        %jm = arith.subi %j1, %c1 : i64
        %w = func.call @ld32(%memb, %jm) : (!llvm.ptr, i64) -> i64
        func.call @st32(%memb, %j1, %w) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %jm : i64
      }
      func.call @st32(%memb, %j, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    %h = scf.for %i = %c0 to %nm step %c1 iter_args(%hh = %flags) -> (i64) : i64 {
      %v = func.call @ld32(%memb, %i) : (!llvm.ptr, i64) -> i64
      %x = arith.xori %hh, %v : i64
      %y = arith.muli %x, %mul : i64
      %z = arith.shrui %y, %c29 : i64
      %w = arith.xori %y, %z : i64
      scf.yield %w : i64
    }
    %nb = layout.load %re, @regex::@nbuckets : !llvm.ptr -> i64
    %nbm = arith.subi %nb, %c1 : i64
    %bi = arith.andi %h, %nbm : i64
    %bk = layout.load %re, @regex::@buckets : !llvm.ptr -> !llvm.ptr
    %head = func.call @ld32(%bk, %bi) : (!llvm.ptr, i64) -> i64
    %pool = layout.load %re, @regex::@pool : !llvm.ptr -> !llvm.ptr
    %found = scf.while (%s = %head) : (i64) -> i64 {
      %live = arith.cmpi sge, %s, %c0 : i64
      %differs = scf.if %live -> (i1) {
        %sp = func.call @dfa_state(%re, %s) : (!llvm.ptr, i64) -> !llvm.ptr
        %off32 = layout.load %sp, @re_dstate::@off : !llvm.ptr -> i32
        %len32 = layout.load %sp, @re_dstate::@len : !llvm.ptr -> i32
        %fl32 = layout.load %sp, @re_dstate::@flags : !llvm.ptr -> i32
        %off = arith.extui %off32 : i32 to i64
        %len = arith.extui %len32 : i32 to i64
        %fl = arith.extui %fl32 : i32 to i64
        %slen = arith.cmpi eq, %len, %nm : i64
        %sfl = arith.cmpi eq, %fl, %flags : i64
        %pre = arith.andi %slen, %sfl : i1
        %same = scf.if %pre -> (i1) {
          %t = arith.constant true
          %eq = scf.for %i = %c0 to %nm step %c1 iter_args(%e = %t) -> (i1) : i64 {
            %pi = arith.addi %off, %i : i64
            %a = func.call @ld32(%pool, %pi) : (!llvm.ptr, i64) -> i64
            %b = func.call @ld32(%memb, %i) : (!llvm.ptr, i64) -> i64
            %q = arith.cmpi eq, %a, %b : i64
            %e1 = arith.andi %e, %q : i1
            scf.yield %e1 : i1
          }
          scf.yield %eq : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %t = arith.constant true
        %d = arith.xori %same, %t : i1
        scf.yield %d : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%differs) %s : i64
    } do {
    ^bb0(%s0: i64):
      %sp = func.call @dfa_state(%re, %s0) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx32 = layout.load %sp, @re_dstate::@next : !llvm.ptr -> i32
      %nx = arith.extsi %nx32 : i32 to i64
      scf.yield %nx : i64
    }
    %hit = arith.cmpi sge, %found, %c0 : i64
    %r = scf.if %hit -> (i64) {
      scf.yield %found : i64
    } else {
      %ns = layout.load %re, @regex::@nstates : !llvm.ptr -> i64
      %scap = layout.load %re, @regex::@scap : !llvm.ptr -> i64
      %pu = layout.load %re, @regex::@pused : !llvm.ptr -> i64
      %pcap = layout.load %re, @regex::@pcap : !llvm.ptr -> i64
      %pu1 = arith.addi %pu, %nm : i64
      %sroom = arith.cmpi slt, %ns, %scap : i64
      %proom = arith.cmpi sle, %pu1, %pcap : i64
      %room = arith.andi %sroom, %proom : i1
      %r1 = scf.if %room -> (i64) {
        scf.for %i = %c0 to %nm step %c1 : i64 {
          %v = func.call @ld32(%memb, %i) : (!llvm.ptr, i64) -> i64
          %pi = arith.addi %pu, %i : i64
          func.call @st32(%pool, %pi, %v) : (!llvm.ptr, i64, i64) -> ()
        }
        layout.store %pu1, %re, @regex::@pused : i64, !llvm.ptr
        %sp = func.call @dfa_state(%re, %ns) : (!llvm.ptr, i64) -> !llvm.ptr
        %off32 = arith.trunci %pu : i64 to i32
        %len32 = arith.trunci %nm : i64 to i32
        %fl32 = arith.trunci %flags : i64 to i32
        %hd32 = arith.trunci %head : i64 to i32
        layout.store %off32, %sp, @re_dstate::@off : i32, !llvm.ptr
        layout.store %len32, %sp, @re_dstate::@len : i32, !llvm.ptr
        layout.store %fl32, %sp, @re_dstate::@flags : i32, !llvm.ptr
        layout.store %hd32, %sp, @re_dstate::@next : i32, !llvm.ptr
        func.call @st32(%bk, %bi, %ns) : (!llvm.ptr, i64, i64) -> ()
        %ns1 = arith.addi %ns, %c1 : i64
        layout.store %ns1, %re, @regex::@nstates : i64, !llvm.ptr
        // Unknown transitions.
        %nc = layout.load %re, @regex::@nclass : !llvm.ptr -> i64
        %tr = layout.load %re, @regex::@trans : !llvm.ptr -> !llvm.ptr
        %row = arith.muli %ns, %nc : i64
        scf.for %c = %c0 to %nc step %c1 : i64 {
          %ti = arith.addi %row, %c : i64
          func.call @st32(%tr, %ti, %cm1) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %ns : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // State from a closure of the nsrc pcs at src: its flags record a MATCH,
  // a match at the end of the text (pending EOLs completed), an empty set.
  func.func private @dfa_make(%re: !llvm.ptr, %src: !llvm.ptr, %nsrc: i64, %start: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %oeol = layout.constant @RE_OP_EOL
    %fmatch = layout.constant @RE_DS_MATCH
    %fend = layout.constant @RE_DS_ENDMATCH
    %fstart = layout.constant @RE_DS_START
    %fdead = layout.constant @RE_DS_DEAD
    %memb = layout.load %re, @regex::@memb : !llvm.ptr -> !llvm.ptr
    %memb2 = layout.load %re, @regex::@memb2 : !llvm.ptr -> !llvm.ptr
    %prog = layout.load %re, @regex::@prog : !llvm.ptr -> !llvm.ptr
    %cl:2 = func.call @re_closure(%re, %src, %nsrc, %start, %false, %memb, %c0) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, !llvm.ptr, i64) -> (i64, i1)
    // End check: the closure of every pending EOL's successor at the end.
    %ne = scf.for %i = %c0 to %cl#0 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %pc = func.call @ld32(%memb, %i) : (!llvm.ptr, i64) -> i64
      %ins:3 = func.call @pg_get(%prog, %pc) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %ise = arith.cmpi eq, %ins#0, %oeol : i64
      %r = scf.if %ise -> (i64) {
        %pc1 = arith.addi %pc, %c1 : i64
        func.call @st32(%memb2, %k, %pc1) : (!llvm.ptr, i64, i64) -> ()
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %r : i64
    }
    %hase = arith.cmpi sgt, %ne, %c0 : i64
    %endm = scf.if %hase -> (i1) {
      // The scratch output goes after the sources in memb2.
      %out = llvm.getelementptr %memb2[%ne] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %e:2 = func.call @re_closure(%re, %memb2, %ne, %start, %true, %out, %c0) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, !llvm.ptr, i64) -> (i64, i1)
      scf.yield %e#1 : i1
    } else {
      scf.yield %false : i1
    }
    %m = arith.extui %cl#1 : i1 to i64
    %f1 = arith.muli %m, %fmatch : i64
    %em = arith.ori %cl#1, %endm : i1
    %emi = arith.extui %em : i1 to i64
    %f2 = arith.muli %emi, %fend : i64
    %si = arith.extui %start : i1 to i64
    %f3 = arith.muli %si, %fstart : i64
    %empty = arith.cmpi eq, %cl#0, %c0 : i64
    %ei = arith.extui %empty : i1 to i64
    %f4 = arith.muli %ei, %fdead : i64
    %fa = arith.ori %f1, %f2 : i64
    %fb = arith.ori %f3, %f4 : i64
    %flags = arith.ori %fa, %fb : i64
    %id = func.call @dfa_intern(%re, %memb, %cl#0, %flags) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %id : i64
  }

  // Successor of state id on byte class c: the closure of pc + 1 for every
  // CLASS pc accepting the class's bytes, plus the start (unanchored).
  func.func private @dfa_step(%re: !llvm.ptr, %id: i64, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %sp = func.call @dfa_state(%re, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %off32 = layout.load %sp, @re_dstate::@off : !llvm.ptr -> i32
    %len32 = layout.load %sp, @re_dstate::@len : !llvm.ptr -> i32
    %off = arith.extui %off32 : i32 to i64
    %len = arith.extui %len32 : i32 to i64
    %pool = layout.load %re, @regex::@pool : !llvm.ptr -> !llvm.ptr
    %rep = layout.load %re, @regex::@rep : !llvm.ptr -> !llvm.ptr
    %b = func.call @rb(%rep, %c) : (!llvm.ptr, i64) -> i64
    %src = layout.load %re, @regex::@memb2 : !llvm.ptr -> !llvm.ptr
    %k = scf.for %i = %c0 to %len step %c1 iter_args(%kk = %c0) -> (i64) : i64 {
      %pi = arith.addi %off, %i : i64
      %pc = func.call @ld32(%pool, %pi) : (!llvm.ptr, i64) -> i64
      %acc = func.call @re_accepts(%re, %pc, %b) : (!llvm.ptr, i64, i64) -> i1
      %r = scf.if %acc -> (i64) {
        %pc1 = arith.addi %pc, %c1 : i64
        func.call @st32(%src, %kk, %pc1) : (!llvm.ptr, i64, i64) -> ()
        %k1 = arith.addi %kk, %c1 : i64
        scf.yield %k1 : i64
      } else {
        scf.yield %kk : i64
      }
      scf.yield %r : i64
    }
    func.call @st32(%src, %k, %c0) : (!llvm.ptr, i64, i64) -> ()
    %k1 = arith.addi %k, %c1 : i64
    %nid = func.call @dfa_make(%re, %src, %k1, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    return %nid : i64
  }

  //===-- API -----------------------------------------------------------------===//

  // Byte equivalence classes: bytes between two consecutive boundaries of
  // any class bitmap behave alike.  Writes bytemap[256] and rep[class];
  // returns the class count.
  func.func private @re_bytemap(%cls: !llvm.ptr, %ncls: i64, %bytemap: !llvm.ptr, %rep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c256 = arith.constant 256 : i64
    %false = arith.constant false
    %b0 = arith.trunci %c0 : i64 to i8
    llvm.store %b0, %bytemap : i8, !llvm.ptr
    llvm.store %b0, %rep : i8, !llvm.ptr
    %n = scf.for %b = %c1 to %c256 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %bm1 = arith.subi %b, %c1 : i64
      %split = scf.for %j = %c0 to %ncls step %c1 iter_args(%s = %false) -> (i1) : i64 {
        %w = arith.muli %j, %c4 : i64
        %bm = llvm.getelementptr %cls[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = func.call @bm_test(%bm, %b) : (!llvm.ptr, i64) -> i1
        %y = func.call @bm_test(%bm, %bm1) : (!llvm.ptr, i64) -> i1
        %d = arith.xori %x, %y : i1
        %s1 = arith.ori %s, %d : i1
        scf.yield %s1 : i1
      }
      %k1 = scf.if %split -> (i64) {
        %kn = arith.addi %k, %c1 : i64
        %rp = llvm.getelementptr %rep[%kn] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bb = arith.trunci %b : i64 to i8
        llvm.store %bb, %rp : i8, !llvm.ptr
        scf.yield %kn : i64
      } else {
        scf.yield %k : i64
      }
      %mp = llvm.getelementptr %bytemap[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kb = arith.trunci %k1 : i64 to i8
      llvm.store %kb, %mp : i8, !llvm.ptr
      scf.yield %k1 : i64
    }
    %r = arith.addi %n, %c1 : i64
    return %r : i64
  }

  // Bytes rounded up to a multiple of 8.
  func.func private @re_round8(%n: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %m = arith.constant -8 : i64
    %a = arith.addi %n, %c7 : i64
    %r = arith.andi %a, %m : i64
    return %r : i64
  }

  func.func @re_compile(%pat: !llvm.ptr, %len: i64, %errp: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pmax = layout.constant @RE_PROG_MAX
    %omatch = layout.constant @RE_OP_MATCH
    %tbytes = layout.constant @RE_DFA_TRANS_BYTES
    %smax = layout.constant @RE_DFA_STATES_MAX
    %pool = layout.constant @RE_DFA_POOL
    %ncap0 = arith.muli %len, %c4 : i64
    %ncap = arith.addi %ncap0, %c8 : i64
    %nbytes = arith.muli %ncap, %c16 : i64
    %ccap = arith.addi %len, %c2 : i64
    %cbytes = arith.muli %ccap, %c32 : i64
    %pbytes = arith.muli %pmax, %c12 : i64
    %nodes = llvm.call @alloc(%nbytes) : (i64) -> !llvm.ptr
    %cls = llvm.call @alloc_zeroed(%cbytes) : (i64) -> !llvm.ptr
    %prog = llvm.call @alloc(%pbytes) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %nodes, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %cls, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %prog, %null : !llvm.ptr
    %o0 = arith.ori %n0, %n1 : i1
    %oom = arith.ori %o0, %n2 : i1
    %psz = layout.size @re_parser
    %ps = llvm.alloca %psz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %pat, %ps, @re_parser::@pat : !llvm.ptr, !llvm.ptr
    layout.store %len, %ps, @re_parser::@len : i64, !llvm.ptr
    layout.store %c0, %ps, @re_parser::@pos : i64, !llvm.ptr
    layout.store %nodes, %ps, @re_parser::@nodes : !llvm.ptr, !llvm.ptr
    layout.store %c0, %ps, @re_parser::@nnodes : i64, !llvm.ptr
    layout.store %cls, %ps, @re_parser::@cls : !llvm.ptr, !llvm.ptr
    layout.store %c0, %ps, @re_parser::@ncls : i64, !llvm.ptr
    %e0 = arith.select %oom, %enomem, %c0 : i64
    layout.store %e0, %ps, @re_parser::@err : i64, !llvm.ptr
    layout.store %c0, %ps, @re_parser::@depth : i64, !llvm.ptr
    layout.store %prog, %ps, @re_parser::@prog : !llvm.ptr, !llvm.ptr
    layout.store %c0, %ps, @re_parser::@nprog : i64, !llvm.ptr
    %t = arith.constant true
    %go = arith.xori %oom, %t : i1
    scf.if %go {
      %root = func.call @ps_alt(%ps) : (!llvm.ptr) -> i64
      // A leftover byte can only be an unmatched ')'.
      %pos = layout.load %ps, @re_parser::@pos : !llvm.ptr -> i64
      %rest = arith.cmpi ne, %pos, %len : i64
      scf.if %rest {
        func.call @ps_fail(%ps) : (!llvm.ptr) -> ()
      }
      func.call @pg_node(%ps, %root) : (!llvm.ptr, i64) -> ()
      %m = func.call @pg_emit(%ps, %omatch, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    %err = layout.load %ps, @re_parser::@err : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %err, %c0 : i64
    %re = scf.if %bad -> (!llvm.ptr) {
      llvm.store %err, %errp : i64, !llvm.ptr
      scf.yield %null : !llvm.ptr
    } else {
      %np = layout.load %ps, @re_parser::@nprog : !llvm.ptr -> i64
      %nc = layout.load %ps, @re_parser::@ncls : !llvm.ptr -> i64
      %bm = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      %rp = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      %ncl = func.call @re_bytemap(%cls, %nc, %bm, %rp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      // DFA budget: transition rows of 4 * nclass bytes.
      %rowb = arith.muli %ncl, %c4 : i64
      %s0 = arith.divui %tbytes, %rowb : i64
      %scap = arith.minui %s0, %smax : i64
      %two = arith.muli %scap, %c2 : i64
      %nbk = scf.while (%p = %c1) : (i64) -> i64 {
        %lt = arith.cmpi ult, %p, %two : i64
        scf.condition(%lt) %p : i64
      } do {
      ^bb0(%p0: i64):
        %p1 = arith.muli %p0, %c2 : i64
        scf.yield %p1 : i64
      }
      // One block: header, prog, classes, bytemap, rep, mark, stack,
      // memb, memb2, states, pool, trans, buckets.
      %hsz = layout.size @regex
      %sz_prog0 = arith.muli %np, %c12 : i64
      %sz_prog = func.call @re_round8(%sz_prog0) : (i64) -> i64
      %sz_cls = arith.muli %nc, %c32 : i64
      %sz_mark = arith.muli %np, %c8 : i64
      %st0 = arith.muli %np, %c3 : i64
      %st1 = arith.addi %st0, %c4 : i64
      %sz_stack0 = arith.muli %st1, %c4 : i64
      %sz_stack = func.call @re_round8(%sz_stack0) : (i64) -> i64
      %mb0 = arith.addi %np, %c1 : i64
      %sz_memb0 = arith.muli %mb0, %c4 : i64
      %sz_memb = func.call @re_round8(%sz_memb0) : (i64) -> i64
      %sz_states = arith.muli %scap, %c16 : i64
      %sz_pool = arith.muli %pool, %c4 : i64
      %tr0 = arith.muli %scap, %ncl : i64
      %sz_trans = arith.muli %tr0, %c4 : i64
      %sz_bk0 = arith.muli %nbk, %c4 : i64
      %sz_bk = func.call @re_round8(%sz_bk0) : (i64) -> i64
      %o_prog = arith.addi %c0, %hsz : i64
      %o_cls = arith.addi %o_prog, %sz_prog : i64
      %o_bm = arith.addi %o_cls, %sz_cls : i64
      %o_rep = arith.addi %o_bm, %c256 : i64
      %o_mark = arith.addi %o_rep, %c256 : i64
      %o_stack = arith.addi %o_mark, %sz_mark : i64
      %o_memb = arith.addi %o_stack, %sz_stack : i64
      %o_memb2 = arith.addi %o_memb, %sz_memb : i64
      %o_states = arith.addi %o_memb2, %sz_memb : i64
      %o_pool = arith.addi %o_states, %sz_states : i64
      %o_trans = arith.addi %o_pool, %sz_pool : i64
      %o_bk = arith.addi %o_trans, %sz_trans : i64
      %total = arith.addi %o_bk, %sz_bk : i64
      %blk = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
      %nob = llvm.icmp "eq" %blk, %null : !llvm.ptr
      %r = scf.if %nob -> (!llvm.ptr) {
        llvm.store %enomem, %errp : i64, !llvm.ptr
        scf.yield %null : !llvm.ptr
      } else {
        %p_prog = llvm.getelementptr %blk[%o_prog] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_cls = llvm.getelementptr %blk[%o_cls] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_bm = llvm.getelementptr %blk[%o_bm] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_rep = llvm.getelementptr %blk[%o_rep] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_mark = llvm.getelementptr %blk[%o_mark] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_stack = llvm.getelementptr %blk[%o_stack] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_memb = llvm.getelementptr %blk[%o_memb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_memb2 = llvm.getelementptr %blk[%o_memb2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_states = llvm.getelementptr %blk[%o_states] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_pool = llvm.getelementptr %blk[%o_pool] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_trans = llvm.getelementptr %blk[%o_trans] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p_bk = llvm.getelementptr %blk[%o_bk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        "llvm.intr.memcpy"(%p_prog, %prog, %sz_prog0) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        "llvm.intr.memcpy"(%p_cls, %cls, %sz_cls) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        "llvm.intr.memcpy"(%p_bm, %bm, %c256) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        "llvm.intr.memcpy"(%p_rep, %rp, %c256) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        layout.store %p_prog, %blk, @regex::@prog : !llvm.ptr, !llvm.ptr
        layout.store %np, %blk, @regex::@nprog : i64, !llvm.ptr
        layout.store %p_cls, %blk, @regex::@cls : !llvm.ptr, !llvm.ptr
        layout.store %p_bm, %blk, @regex::@bytemap : !llvm.ptr, !llvm.ptr
        layout.store %p_rep, %blk, @regex::@rep : !llvm.ptr, !llvm.ptr
        layout.store %ncl, %blk, @regex::@nclass : i64, !llvm.ptr
        layout.store %p_mark, %blk, @regex::@mark : !llvm.ptr, !llvm.ptr
        layout.store %c0, %blk, @regex::@gen : i64, !llvm.ptr
        layout.store %p_stack, %blk, @regex::@stack : !llvm.ptr, !llvm.ptr
        layout.store %p_memb, %blk, @regex::@memb : !llvm.ptr, !llvm.ptr
        layout.store %p_memb2, %blk, @regex::@memb2 : !llvm.ptr, !llvm.ptr
        layout.store %p_states, %blk, @regex::@states : !llvm.ptr, !llvm.ptr
        layout.store %scap, %blk, @regex::@scap : i64, !llvm.ptr
        layout.store %p_pool, %blk, @regex::@pool : !llvm.ptr, !llvm.ptr
        layout.store %pool, %blk, @regex::@pcap : i64, !llvm.ptr
        layout.store %p_trans, %blk, @regex::@trans : !llvm.ptr, !llvm.ptr
        layout.store %p_bk, %blk, @regex::@buckets : !llvm.ptr, !llvm.ptr
        layout.store %nbk, %blk, @regex::@nbuckets : i64, !llvm.ptr
        layout.store %c0, %blk, @regex::@flushes : i64, !llvm.ptr
        layout.store %total, %blk, @regex::@size : i64, !llvm.ptr
        func.call @dfa_reset(%blk) : (!llvm.ptr) -> ()
        scf.yield %blk : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    // free(null) is a no-op for whichever allocation failed.
    llvm.call @free(%nodes) : (!llvm.ptr) -> ()
    llvm.call @free(%cls) : (!llvm.ptr) -> ()
    llvm.call @free(%prog) : (!llvm.ptr) -> ()
    return %re : !llvm.ptr
  }

  func.func @re_free(%re: !llvm.ptr) {
    llvm.call @free(%re) : (!llvm.ptr) -> ()
    return
  }

  // Transition-table entry for state id: its row offset (id * nclass)
  // shifted left 4, with its RE_DS_* flags in the low bits, so the scan
  // loop needs one load per byte and no multiply.
  func.func private @dfa_entry(%re: !llvm.ptr, %id: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %nc = layout.load %re, @regex::@nclass : !llvm.ptr -> i64
    %sp = func.call @dfa_state(%re, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %fl32 = layout.load %sp, @re_dstate::@flags : !llvm.ptr -> i32
    %fl = arith.extui %fl32 : i32 to i64
    %row = arith.muli %id, %nc : i64
    %sh = arith.shli %row, %c4 : i64
    %e = arith.ori %sh, %fl : i64
    return %e : i64
  }

  // The start state's id (made on first use), or -1 when the cache is
  // full.
  func.func private @re_start(%re: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %st0 = layout.load %re, @regex::@start : !llvm.ptr -> i64
    %need = arith.cmpi slt, %st0, %c0 : i64
    %start = scf.if %need -> (i64) {
      %src = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
      func.call @st32(%src, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %id = func.call @dfa_make(%re, %src, %c1, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
      layout.store %id, %re, @regex::@start : i64, !llvm.ptr
      scf.yield %id : i64
    } else {
      scf.yield %st0 : i64
    }
    return %start : i64
  }

  // The fresh state F: the closure of pc 0 away from the text start; -1
  // when the cache is full.
  func.func private @re_fresh(%re: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %src = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
    func.call @st32(%src, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    %id = func.call @dfa_make(%re, %src, %c1, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    return %id : i64
  }

  // The DFA over s[i0, hi) from entry e0: (position, entry, result) with
  // result 1 a MATCH state reached, 0 a DEAD state reached, -1 hi reached
  // undecided, -2 the cache is full.
  func.func private @dfa_scan(%re: !llvm.ptr, %s: !llvm.ptr, %lo: i64, %hi: i64, %e0: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %fmatch = layout.constant @RE_DS_MATCH
    %fdead = layout.constant @RE_DS_DEAD
    %stop = arith.ori %fmatch, %fdead : i64
    %nc = layout.load %re, @regex::@nclass : !llvm.ptr -> i64
    %tr = layout.load %re, @regex::@trans : !llvm.ptr -> !llvm.ptr
    %bmap = layout.load %re, @regex::@bytemap : !llvm.ptr -> !llvm.ptr
    // (position, current entry, result: -3 running)
    %r:3 = scf.while (%i = %lo, %e = %e0, %res = %cm3) : (i64, i64, i64) -> (i64, i64, i64) {
      %run = arith.cmpi eq, %res, %cm3 : i64
      scf.condition(%run) %i, %e, %res : i64, i64, i64
    } do {
    ^bb0(%i0: i64, %e0a: i64, %r0: i64):
      // Hot loop: cached transitions into states without MATCH or DEAD.
      %in:3 = scf.while (%i = %i0, %e = %e0a) : (i64, i64) -> (i64, i64, i64) {
        %fl = arith.andi %e, %stop : i64
        %live = arith.cmpi eq, %fl, %c0 : i64
        %more = arith.cmpi ult, %i, %hi : i64
        %look = arith.andi %live, %more : i1
        %t = scf.if %look -> (i64) {
          %b = func.call @rb(%s, %i) : (!llvm.ptr, i64) -> i64
          %c = func.call @rb(%bmap, %b) : (!llvm.ptr, i64) -> i64
          %row = arith.shrui %e, %c4 : i64
          %ti = arith.addi %row, %c : i64
          %x = func.call @ld32(%tr, %ti) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %cm1 : i64
        }
        %known = arith.cmpi sge, %t, %c0 : i64
        %go = arith.andi %look, %known : i1
        scf.condition(%go) %i, %e, %t : i64, i64, i64
      } do {
      ^bb0(%i1: i64, %e1: i64, %t1: i64):
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2, %t1 : i64, i64
      }
      %fm = arith.andi %in#1, %fmatch : i64
      %matched = arith.cmpi ne, %fm, %c0 : i64
      %fd = arith.andi %in#1, %fdead : i64
      %dead = arith.cmpi ne, %fd, %c0 : i64
      %atend = arith.cmpi eq, %in#0, %hi : i64
      %done0 = arith.ori %matched, %dead : i1
      %done = arith.ori %done0, %atend : i1
      %out:3 = scf.if %done -> (i64, i64, i64) {
        %v0 = arith.select %dead, %c0, %cm1 : i64
        %v = arith.select %matched, %c1, %v0 : i64
        scf.yield %in#0, %in#1, %v : i64, i64, i64
      } else {
        // Unknown transition: build the state.
        %b = func.call @rb(%s, %in#0) : (!llvm.ptr, i64) -> i64
        %c = func.call @rb(%bmap, %b) : (!llvm.ptr, i64) -> i64
        %row = arith.shrui %in#1, %c4 : i64
        %id = arith.divui %row, %nc : i64
        %x = func.call @dfa_step(%re, %id, %c) : (!llvm.ptr, i64, i64) -> i64
        %got = arith.cmpi sge, %x, %c0 : i64
        %o:2 = scf.if %got -> (i64, i64) {
          %te = func.call @dfa_entry(%re, %x) : (!llvm.ptr, i64) -> i64
          %ti = arith.addi %row, %c : i64
          func.call @st32(%tr, %ti, %te) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %te, %cm3 : i64, i64
        } else {
          scf.yield %in#1, %cm2 : i64, i64
        }
        %i3 = arith.addi %in#0, %c1 : i64
        scf.yield %i3, %o#0, %o#1 : i64, i64, i64
      }
      scf.yield %out#0, %out#1, %out#2 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // 1 when entry e matches at the end of the text (ENDMATCH), else 0.
  func.func private @endmatch(%e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fend = layout.constant @RE_DS_ENDMATCH
    %f = arith.andi %e, %fend : i64
    %m = arith.cmpi ne, %f, %c0 : i64
    %r = arith.select %m, %c1, %c0 : i64
    return %r : i64
  }

  // The serial search (header).
  func.func private @match_serial(%re: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %start = func.call @re_start(%re) : (!llvm.ptr) -> i64
    %ok = arith.cmpi sge, %start, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %e = func.call @dfa_entry(%re, %start) : (!llvm.ptr, i64) -> i64
      %x:3 = func.call @dfa_scan(%re, %s, %c0, %n, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      %und = arith.cmpi eq, %x#2, %cm1 : i64
      %em = func.call @endmatch(%x#1) : (i64) -> i64
      %v = arith.select %und, %em, %x#2 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm2 : i64
    }
    %full = arith.cmpi eq, %r, %cm2 : i64
    %res = scf.if %full -> (i64) {
      // Cache exhausted: start afresh next time, finish this search with
      // the NFA simulation.
      func.call @dfa_reset(%re) : (!llvm.ptr) -> ()
      %f = layout.load %re, @regex::@flushes : !llvm.ptr -> i64
      %f1 = arith.addi %f, %c1 : i64
      layout.store %f1, %re, @regex::@flushes : i64, !llvm.ptr
      %p = func.call @re_pike(%re, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  // A private copy of re (its DFA cache included), every array pointer
  // rebased into the copy; null without memory.
  func.func private @re_clone(%re: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.load %re, @regex::@size : !llvm.ptr -> i64
    %b = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %b, %null : !llvm.ptr
    scf.if %ok {
      %u = llvm.call @memcpy(%b, %re, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %o = llvm.ptrtoint %re : !llvm.ptr to i64
      %nb = llvm.ptrtoint %b : !llvm.ptr to i64
      %d = arith.subi %nb, %o : i64
      func.call @rebase(%b, %d) : (!llvm.ptr, i64) -> ()
    }
    return %b : !llvm.ptr
  }
  func.func private @rebase(%b: !llvm.ptr, %d: i64) {
    %f0 = layout.load %b, @regex::@prog : !llvm.ptr -> !llvm.ptr
    %f1 = layout.load %b, @regex::@cls : !llvm.ptr -> !llvm.ptr
    %f2 = layout.load %b, @regex::@bytemap : !llvm.ptr -> !llvm.ptr
    %f3 = layout.load %b, @regex::@rep : !llvm.ptr -> !llvm.ptr
    %f4 = layout.load %b, @regex::@mark : !llvm.ptr -> !llvm.ptr
    %f5 = layout.load %b, @regex::@stack : !llvm.ptr -> !llvm.ptr
    %f6 = layout.load %b, @regex::@memb : !llvm.ptr -> !llvm.ptr
    %f7 = layout.load %b, @regex::@memb2 : !llvm.ptr -> !llvm.ptr
    %f8 = layout.load %b, @regex::@states : !llvm.ptr -> !llvm.ptr
    %f9 = layout.load %b, @regex::@pool : !llvm.ptr -> !llvm.ptr
    %f10 = layout.load %b, @regex::@trans : !llvm.ptr -> !llvm.ptr
    %f11 = layout.load %b, @regex::@buckets : !llvm.ptr -> !llvm.ptr
    %g0 = llvm.getelementptr %f0[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g1 = llvm.getelementptr %f1[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g2 = llvm.getelementptr %f2[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g3 = llvm.getelementptr %f3[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g4 = llvm.getelementptr %f4[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g5 = llvm.getelementptr %f5[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g6 = llvm.getelementptr %f6[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g7 = llvm.getelementptr %f7[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g8 = llvm.getelementptr %f8[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g9 = llvm.getelementptr %f9[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g10 = llvm.getelementptr %f10[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g11 = llvm.getelementptr %f11[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %g0, %b, @regex::@prog : !llvm.ptr, !llvm.ptr
    layout.store %g1, %b, @regex::@cls : !llvm.ptr, !llvm.ptr
    layout.store %g2, %b, @regex::@bytemap : !llvm.ptr, !llvm.ptr
    layout.store %g3, %b, @regex::@rep : !llvm.ptr, !llvm.ptr
    layout.store %g4, %b, @regex::@mark : !llvm.ptr, !llvm.ptr
    layout.store %g5, %b, @regex::@stack : !llvm.ptr, !llvm.ptr
    layout.store %g6, %b, @regex::@memb : !llvm.ptr, !llvm.ptr
    layout.store %g7, %b, @regex::@memb2 : !llvm.ptr, !llvm.ptr
    layout.store %g8, %b, @regex::@states : !llvm.ptr, !llvm.ptr
    layout.store %g9, %b, @regex::@pool : !llvm.ptr, !llvm.ptr
    layout.store %g10, %b, @regex::@trans : !llvm.ptr, !llvm.ptr
    layout.store %g11, %b, @regex::@buckets : !llvm.ptr, !llvm.ptr
    return
  }

  // Chunk record (4 words): result (1 match, 0 dead, -1 undecided, -2
  // cache full or no memory), end-state pc list (heap, i32), its length,
  // its RE_DS_* flags.
  func.func private @rec(%recs: !llvm.ptr, %k: i64, %f: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %k4 = arith.muli %k, %c4 : i64
    %i = arith.addi %k4, %f : i64
    %p = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // One chunk of the parallel search (header) into its record.
  func.func private @chunk_scan(%re: !llvm.ptr, %s: !llvm.ptr, %n: i64, %recs: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chunk = layout.constant @RE_CHUNK
    %lo = arith.muli %k, %chunk : i64
    %hi0 = arith.addi %lo, %chunk : i64
    %hi = arith.minui %hi0, %n : i64
    %rp = func.call @rec(%recs, %k, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %cl = func.call @re_clone(%re) : (!llvm.ptr) -> !llvm.ptr
    %ok = llvm.icmp "ne" %cl, %null : !llvm.ptr
    scf.if %ok {
      %first = arith.cmpi eq, %k, %c0 : i64
      %id = scf.if %first -> (i64) {
        %x = func.call @re_start(%cl) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @re_fresh(%cl) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      %have = arith.cmpi sge, %id, %c0 : i64
      %res = scf.if %have -> (i64) {
        %e = func.call @dfa_entry(%cl, %id) : (!llvm.ptr, i64) -> i64
        %x:3 = func.call @dfa_scan(%cl, %s, %lo, %hi, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
        %und = arith.cmpi eq, %x#2, %cm1 : i64
        %r2 = scf.if %und -> (i64) {
          // At the end of the text an ENDMATCH from here is a match.
          %last = arith.cmpi eq, %hi, %n : i64
          %em = func.call @endmatch(%x#1) : (i64) -> i64
          %emb = arith.cmpi ne, %em, %c0 : i64
          %hit = arith.andi %last, %emb : i1
          %r3 = scf.if %hit -> (i64) {
            scf.yield %c1 : i64
          } else {
            // Keep the end state's pc list and flags.
            %nc = layout.load %cl, @regex::@nclass : !llvm.ptr -> i64
            %row = arith.shrui %x#1, %c4 : i64
            %sid = arith.divui %row, %nc : i64
            %sp = func.call @dfa_state(%cl, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
            %off32 = layout.load %sp, @re_dstate::@off : !llvm.ptr -> i32
            %len32 = layout.load %sp, @re_dstate::@len : !llvm.ptr -> i32
            %fl32 = layout.load %sp, @re_dstate::@flags : !llvm.ptr -> i32
            %off = arith.extui %off32 : i32 to i64
            %len = arith.extui %len32 : i32 to i64
            %fl = arith.extui %fl32 : i32 to i64
            %bytes0 = arith.muli %len, %c4 : i64
            %bytes = arith.maxui %bytes0, %c4 : i64
            %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
            %bok = llvm.icmp "ne" %buf, %null : !llvm.ptr
            %r4 = scf.if %bok -> (i64) {
              %pool = layout.load %cl, @regex::@pool : !llvm.ptr -> !llvm.ptr
              %src = llvm.getelementptr %pool[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %u = llvm.call @memcpy(%buf, %src, %bytes0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %p1 = func.call @rec(%recs, %k, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
              %p2 = func.call @rec(%recs, %k, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
              %p3 = func.call @rec(%recs, %k, %c3) : (!llvm.ptr, i64, i64) -> !llvm.ptr
              llvm.store %buf, %p1 : !llvm.ptr, !llvm.ptr
              llvm.store %len, %p2 : i64, !llvm.ptr
              llvm.store %fl, %p3 : i64, !llvm.ptr
              scf.yield %cm1 : i64
            } else {
              scf.yield %cm2 : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %x#2 : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %cm2 : i64
      }
      llvm.store %res, %rp : i64, !llvm.ptr
      llvm.call @free(%cl) : (!llvm.ptr) -> ()
    } else {
      llvm.store %cm2, %rp : i64, !llvm.ptr
    }
    return
  }

  // Entry after one byte b from entry e: (entry, ok); ok false when the
  // cache is full.
  func.func private @dfa_adv(%re: !llvm.ptr, %e: i64, %b: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %nc = layout.load %re, @regex::@nclass : !llvm.ptr -> i64
    %tr = layout.load %re, @regex::@trans : !llvm.ptr -> !llvm.ptr
    %bmap = layout.load %re, @regex::@bytemap : !llvm.ptr -> !llvm.ptr
    %c = func.call @rb(%bmap, %b) : (!llvm.ptr, i64) -> i64
    %row = arith.shrui %e, %c4 : i64
    %ti = arith.addi %row, %c : i64
    %x = func.call @ld32(%tr, %ti) : (!llvm.ptr, i64) -> i64
    %known = arith.cmpi sge, %x, %c0 : i64
    %r:2 = scf.if %known -> (i64, i1) {
      %t = arith.constant true
      scf.yield %x, %t : i64, i1
    } else {
      %id = arith.divui %row, %nc : i64
      %y = func.call @dfa_step(%re, %id, %c) : (!llvm.ptr, i64, i64) -> i64
      %got = arith.cmpi sge, %y, %c0 : i64
      %te = scf.if %got -> (i64) {
        %t = func.call @dfa_entry(%re, %y) : (!llvm.ptr, i64) -> i64
        func.call @st32(%tr, %ti, %t) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %t : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %te, %got : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  // The serial fix-up over chunk k (header) from the true entry t:
  // (result as dfa_scan's, true entry at the chunk's end).
  func.func private @fixup(%re: !llvm.ptr, %s: !llvm.ptr, %n: i64, %recs: !llvm.ptr, %k: i64, %t0: i64, %f0: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %fmatch = layout.constant @RE_DS_MATCH
    %fdead = layout.constant @RE_DS_DEAD
    %chunk = layout.constant @RE_CHUNK
    %conv = layout.constant @RE_CONVERGE
    %lo = arith.muli %k, %chunk : i64
    %hi0 = arith.addi %lo, %chunk : i64
    %hi = arith.minui %hi0, %n : i64
    %lim0 = arith.addi %lo, %conv : i64
    %lim = arith.minui %lim0, %hi : i64
    // Lockstep: (position, T, F, state: -3 running, -4 converged, else a
    // dfa_scan result).
    %cm4 = arith.constant -4 : i64
    %w:4 = scf.while (%i = %lo, %t = %t0, %f = %f0, %st = %cm3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %run = arith.cmpi eq, %st, %cm3 : i64
      scf.condition(%run) %i, %t, %f, %st : i64, i64, i64, i64
    } do {
    ^bb0(%i: i64, %t: i64, %f: i64, %st: i64):
      %same = arith.cmpi eq, %t, %f : i64
      %tm = arith.andi %t, %fmatch : i64
      %matched = arith.cmpi ne, %tm, %c0 : i64
      %td = arith.andi %t, %fdead : i64
      %dead = arith.cmpi ne, %td, %c0 : i64
      %out = arith.cmpi uge, %i, %lim : i64
      %r:4 = scf.if %matched -> (i64, i64, i64, i64) {
        scf.yield %i, %t, %f, %c1 : i64, i64, i64, i64
      } else {
        %r2:4 = scf.if %dead -> (i64, i64, i64, i64) {
          scf.yield %i, %t, %f, %c0 : i64, i64, i64, i64
        } else {
          %r3:4 = scf.if %same -> (i64, i64, i64, i64) {
            scf.yield %i, %t, %f, %cm4 : i64, i64, i64, i64
          } else {
            %r4:4 = scf.if %out -> (i64, i64, i64, i64) {
              scf.yield %i, %t, %f, %cm1 : i64, i64, i64, i64
            } else {
              %b = func.call @rb(%s, %i) : (!llvm.ptr, i64) -> i64
              %ta:2 = func.call @dfa_adv(%re, %t, %b) : (!llvm.ptr, i64, i64) -> (i64, i1)
              %fa:2 = func.call @dfa_adv(%re, %f, %b) : (!llvm.ptr, i64, i64) -> (i64, i1)
              %ok = arith.andi %ta#1, %fa#1 : i1
              %nst = arith.select %ok, %cm3, %cm2 : i64
              %i1 = arith.addi %i, %c1 : i64
              scf.yield %i1, %ta#0, %fa#0, %nst : i64, i64, i64, i64
            }
            scf.yield %r4#0, %r4#1, %r4#2, %r4#3 : i64, i64, i64, i64
          }
          scf.yield %r3#0, %r3#1, %r3#2, %r3#3 : i64, i64, i64, i64
        }
        scf.yield %r2#0, %r2#1, %r2#2, %r2#3 : i64, i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
    }
    %converged = arith.cmpi eq, %w#3, %cm4 : i64
    %res:2 = scf.if %converged -> (i64, i64) {
      // T is F's speculative run from here: its record's end state.
      %rr = func.call @rec(%recs, %k, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %rv = llvm.load %rr : !llvm.ptr -> i64
      %und = arith.cmpi eq, %rv, %cm1 : i64
      %x:2 = scf.if %und -> (i64, i64) {
        %p1 = func.call @rec(%recs, %k, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %p2 = func.call @rec(%recs, %k, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %p3 = func.call @rec(%recs, %k, %c3) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %buf = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
        %len = llvm.load %p2 : !llvm.ptr -> i64
        %fl = llvm.load %p3 : !llvm.ptr -> i64
        %memb = layout.load %re, @regex::@memb : !llvm.ptr -> !llvm.ptr
        %c4 = arith.constant 4 : i64
        %bytes = arith.muli %len, %c4 : i64
        %u = llvm.call @memcpy(%memb, %buf, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %id = func.call @dfa_intern(%re, %memb, %len, %fl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %got = arith.cmpi sge, %id, %c0 : i64
        %y:2 = scf.if %got -> (i64, i64) {
          %e = func.call @dfa_entry(%re, %id) : (!llvm.ptr, i64) -> i64
          scf.yield %cm1, %e : i64, i64
        } else {
          scf.yield %cm2, %w#1 : i64, i64
        }
        scf.yield %y#0, %y#1 : i64, i64
      } else {
        // F's run went dead in this chunk: so does T.
        scf.yield %rv, %w#1 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      %gaveup = arith.cmpi eq, %w#3, %cm1 : i64
      %x:2 = scf.if %gaveup -> (i64, i64) {
        %y:3 = func.call @dfa_scan(%re, %s, %w#0, %hi, %w#1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
        scf.yield %y#2, %y#1 : i64, i64
      } else {
        scf.yield %w#3, %w#1 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    }
    return %res#0, %res#1 : i64, i64
  }

  // The parallel search (header); -2 when some chunk filled its cache or
  // ran out of memory (the caller searches serially).
  func.func private @match_par(%re: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chunk = layout.constant @RE_CHUNK
    %nc0 = arith.addi %n, %chunk : i64
    %nc1 = arith.subi %nc0, %c1 : i64
    %nch = arith.divui %nc1, %chunk : i64
    %rb = arith.muli %nch, %c32 : i64
    %recs = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %rok = llvm.icmp "ne" %recs, %null : !llvm.ptr
    // Warm the shared cache's start state first: every clone copies it.
    %st = func.call @re_start(%re) : (!llvm.ptr) -> i64
    %fr = func.call @re_fresh(%re) : (!llvm.ptr) -> i64
    %s1 = arith.cmpi sge, %st, %c0 : i64
    %s2 = arith.cmpi sge, %fr, %c0 : i64
    %s12 = arith.andi %s1, %s2 : i1
    %go = arith.andi %rok, %s12 : i1
    %r = scf.if %go -> (i64) {
      work.parallel_for %c0 to %nch grain %c1 {
      ^bb0(%k: i64):
        func.call @chunk_scan(%re, %s, %n, %recs, %k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        work.parallel_yield
      }
      // Any match found speculatively is real; any failure: serial.
      %summ:2 = scf.for %k = %c0 to %nch step %c1 iter_args(%m = %c0, %f = %c0) -> (i64, i64) : i64 {
        %rp = func.call @rec(%recs, %k, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %v = llvm.load %rp : !llvm.ptr -> i64
        %is1 = arith.cmpi eq, %v, %c1 : i64
        %is2 = arith.cmpi eq, %v, %cm2 : i64
        %m1 = arith.select %is1, %c1, %m : i64
        %f1 = arith.select %is2, %c1, %f : i64
        scf.yield %m1, %f1 : i64, i64
      }
      %any = arith.cmpi ne, %summ#0, %c0 : i64
      %fail = arith.cmpi ne, %summ#1, %c0 : i64
      %x = scf.if %any -> (i64) {
        scf.yield %c1 : i64
      } else {
        %y = scf.if %fail -> (i64) {
          scf.yield %cm2 : i64
        } else {
          %r0p = func.call @rec(%recs, %c0, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %r0 = llvm.load %r0p : !llvm.ptr -> i64
          %dead0 = arith.cmpi eq, %r0, %c0 : i64
          %z = scf.if %dead0 -> (i64) {
            scf.yield %c0 : i64
          } else {
            // T at the end of chunk 0: its record's end state.
            %p1 = func.call @rec(%recs, %c0, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            %p2 = func.call @rec(%recs, %c0, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            %c3 = arith.constant 3 : i64
            %c4 = arith.constant 4 : i64
            %p3 = func.call @rec(%recs, %c0, %c3) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            %buf = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
            %len = llvm.load %p2 : !llvm.ptr -> i64
            %fl = llvm.load %p3 : !llvm.ptr -> i64
            %memb = layout.load %re, @regex::@memb : !llvm.ptr -> !llvm.ptr
            %bytes = arith.muli %len, %c4 : i64
            %u = llvm.call @memcpy(%memb, %buf, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %id = func.call @dfa_intern(%re, %memb, %len, %fl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %got = arith.cmpi sge, %id, %c0 : i64
            %w = scf.if %got -> (i64) {
              %t0 = func.call @dfa_entry(%re, %id) : (!llvm.ptr, i64) -> i64
              %fe = func.call @dfa_entry(%re, %fr) : (!llvm.ptr, i64) -> i64
              // (chunk, T, result: -1 undecided so far)
              %fx:3 = scf.while (%k = %c1, %t = %t0, %res = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
                %more = arith.cmpi ult, %k, %nch : i64
                %und = arith.cmpi eq, %res, %cm1 : i64
                %g = arith.andi %more, %und : i1
                scf.condition(%g) %k, %t, %res : i64, i64, i64
              } do {
              ^bb0(%k: i64, %t: i64, %res: i64):
                // F's entry may have moved: re-read it (states never move
                // while the cache is not flushed).
                %q:2 = func.call @fixup(%re, %s, %n, %recs, %k, %t, %fe) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> (i64, i64)
                %k1 = arith.addi %k, %c1 : i64
                scf.yield %k1, %q#1, %q#0 : i64, i64, i64
              }
              %und = arith.cmpi eq, %fx#2, %cm1 : i64
              %em = func.call @endmatch(%fx#1) : (i64) -> i64
              %v = arith.select %und, %em, %fx#2 : i64
              scf.yield %v : i64
            } else {
              scf.yield %cm2 : i64
            }
            scf.yield %w : i64
          }
          scf.yield %z : i64
        }
        scf.yield %y : i64
      }
      scf.for %k = %c0 to %nch step %c1 : i64 {
        %p1 = func.call @rec(%recs, %k, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %buf = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    } else {
      scf.yield %cm2 : i64
    }
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @re_match(%re: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %cm2 = arith.constant -2 : i64
    %min = layout.constant @RE_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %m = func.call @sched_parallel_ok() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %p = scf.if %par -> (i64) {
      %x = func.call @match_par(%re, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %cm2 : i64
    }
    %serial = arith.cmpi eq, %p, %cm2 : i64
    %r = scf.if %serial -> (i64) {
      %x = func.call @match_serial(%re, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %p : i64
    }
    return %r : i64
  }
}
