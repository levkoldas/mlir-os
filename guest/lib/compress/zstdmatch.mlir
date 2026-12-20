// Zstandard match finders and parsers for zstd_encode (guest/lib/compress/zstdenc.mlir).
//
//   zstd_mf_block(cc, start, end) -> index of the first trailing literal
//       Runs the strategy selected in the encoder context cc over the block
//       src[start - 1, end - 1) (positions are 1-based indices: index i is byte
//       src[i - 1], so 0 marks an empty table slot) and appends its sequences
//       {u32 lit_len, u32 match_len, u32 distance} and their literals to the
//       context's sequence store.  The caller owns the repeat-offset history in
//       @zstd_cctx::@rep (the decoder's history at block start); the finder
//       updates it as the decoder would when every sequence is emitted.
//       Distances are true byte distances; the block encoder turns them into
//       Offset_Values against the decoder's history (RFC 8878 3.1.1.5).
//   zstd_mf_reset(cc) forgets every indexed position (btultra2 first pass).
//   zstd_mf_load(cc, end) indexes the dictionary content at positions
//       [1, end) (zstd_compress_dict places it before the input) into the
//       strategy's tables (ZSTD_loadDictionaryContent: ZSTD_fillHashTable,
//       ZSTD_fillDoubleHashTable with every position, the hash chains, the
//       binary tree); O(end) for fast/dfast/chains, the tree's insertion
//       cost for btopt and up.
//
// Strategies follow the reference implementation (zstd v1.5.7, lib/compress):
//   fast (zstd_fast.c ZSTD_compressBlock_fast): one hash table of hashLog bits
//       over minMatch (4..8) bytes, repeat-offset check at ip + 1, skip
//       acceleration ((ip - anchor) >> kSearchStrength) + 1, immediate
//       rep2 matches after each sequence.
//   dfast (zstd_double_fast.c): a long table (hashLog bits, 8-byte hash) and a
//       short table (chainLog bits, minMatch bytes); the long candidate wins, a
//       short hit is upgraded by a long probe at ip + 1.
//   greedy / lazy / lazy2 / btlazy2 (zstd_lazy.c ZSTD_compressBlock_lazy_generic
//       with ZSTD_HcFindBestMatch): hash chains (chainLog) searched
//       1 << searchLog candidates deep, lazy evaluation of the next one or two
//       positions with the reference gain formulas, lazy skipping after long
//       literal runs, immediate rep2 matches.  btlazy2 uses the chain search
//       with the lazy2 depth.
//   btopt / btultra / btultra2 (zstd_opt.c ZSTD_compressBlock_opt_generic): a
//       binary tree of suffixes (chainLog - 1 bits of nodes, ZSTD_insertBt1 and
//       ZSTD_insertBtAndGetAllMatches) plus a 3-byte hash table when minMatch is
//       3 yield every improving match, repeat offsets checked first; prices come
//       from adaptive statistics of literals and of the literal-length,
//       match-length and offset codes (ZSTD_rescaleFreqs, ZSTD_updateStats;
//       btopt prices in whole bits, btultra fractional), a forward dynamic
//       program over up to ZSTD_OPT_NUM (4096) positions keeps per-position
//       repeat histories, and the cheapest path is backtracked into sequences.
//       btultra2 first parses the first block once only to seed the
//       statistics (ZSTD_initStats_ultra), then forgets the indexed positions.
//
// Time: fast/dfast O(n); chain strategies O(n * 2^searchLog) worst case; the
// optimal parsers O(n * 2^searchLog + n * matches * targetLength) worst case.
// Space: the hash, chain/tree and 3-byte hash tables sized by the adjusted
// parameters (allocated by zstd_encode), plus the 4104-entry price table.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.mlir.global internal constant @LL_CODE(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24]> : tensor<64xi8>) : !llvm.array<64 x i8>
  llvm.mlir.global internal constant @ML_CODE(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37, 38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42]> : tensor<128xi8>) : !llvm.array<128 x i8>
  llvm.mlir.global internal constant @LL_BITS(dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]> : tensor<36xi8>) : !llvm.array<36 x i8>
  llvm.mlir.global internal constant @ML_BITS(dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]> : tensor<53xi8>) : !llvm.array<53 x i8>
  llvm.mlir.global internal constant @BASE_LL_FREQ(dense<[4, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]> : tensor<36xi8>) : !llvm.array<36 x i8>
  llvm.mlir.global internal constant @BASE_OF_FREQ(dense<[6, 2, 1, 1, 2, 3, 4, 4, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]> : tensor<32xi8>) : !llvm.array<32 x i8>

  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func private @ld32s(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @rd32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func private @rd64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a : i32, !llvm.ptr
    return
  }

  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }

  // Index of the highest set bit of x (x > 0).
  func.func private @highbit(%x: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %t1 = math.ctlz %x : i64
    %t2 = arith.subi %c63, %t1 : i64
    return %t2 : i64
  }

  // ZSTD_LLcode.
  func.func private @ll_code(%ll: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %c19 = arith.constant 19 : i64
    %true = arith.constant true
    %LL_CODE_addr = llvm.mlir.addressof @LL_CODE : !llvm.ptr
    %t1 = arith.cmpi sgt, %ll, %c63 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %t2 = func.call @highbit(%ll) : (i64) -> i64
      %rv0_1 = arith.addi %t2, %c19 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t3 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t3 -> (i64, i1) {
      %rv0_2 = func.call @ld8(%LL_CODE_addr, %ll) : (!llvm.ptr, i64) -> i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_MLcode of match length - 3.
  func.func private @ml_code(%mlbase: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c127 = arith.constant 127 : i64
    %c36 = arith.constant 36 : i64
    %true = arith.constant true
    %ML_CODE_addr = llvm.mlir.addressof @ML_CODE : !llvm.ptr
    %t1 = arith.cmpi sgt, %mlbase, %c127 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %t2 = func.call @highbit(%mlbase) : (i64) -> i64
      %rv0_1 = arith.addi %t2, %c36 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t3 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t3 -> (i64, i1) {
      %rv0_2 = func.call @ld8(%ML_CODE_addr, %mlbase) : (!llvm.ptr, i64) -> i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  func.func private @hash_prime(%mls: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %prime4 = arith.constant 2654435761 : i64
    %prime5 = arith.constant 889523592379 : i64
    %prime6 = arith.constant 227718039650203 : i64
    %prime7 = arith.constant 58295818150454627 : i64
    %prime8 = arith.constant -3523014627327384477 : i64
    %p4 = arith.shli %prime4, %c32 : i64
    %p5 = arith.shli %prime5, %c24 : i64
    %p6 = arith.shli %prime6, %c16 : i64
    %p7 = arith.shli %prime7, %c8 : i64
    %is5 = arith.cmpi eq, %mls, %c5 : i64
    %is6 = arith.cmpi eq, %mls, %c6 : i64
    %is7 = arith.cmpi eq, %mls, %c7 : i64
    %is8 = arith.cmpi eq, %mls, %c8 : i64
    %a = arith.select %is5, %p5, %p4 : i64
    %b = arith.select %is6, %p6, %a : i64
    %c = arith.select %is7, %p7, %b : i64
    %d = arith.select %is8, %prime8, %c : i64
    return %d : i64
  }

  func.func private @word_hash(%word: i64, %prime: i64, %hbits: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %v = arith.muli %word, %prime : i64
    %shift = arith.subi %c64, %hbits : i64
    %h = arith.shrui %v, %shift : i64
    return %h : i64
  }

  func.func private @hash_at(%base: !llvm.ptr, %idx: i64, %hbits: i64, %mls: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %short = arith.cmpi sle, %mls, %c4 : i64
    %word = scf.if %short -> (i64) {
      %w = func.call @rd32(%base, %idx) : (!llvm.ptr, i64) -> i64
      scf.yield %w : i64
    } else {
      %w = func.call @rd64(%base, %idx) : (!llvm.ptr, i64) -> i64
      scf.yield %w : i64
    }
    %prime = func.call @hash_prime(%mls) : (i64) -> i64
    %h = func.call @word_hash(%word, %prime, %hbits) : (i64, i64, i64) -> i64
    return %h : i64
  }

  // ZSTD_hash3Ptr: hash of the 3 bytes at index idx.
  func.func private @hash3_at(%base: !llvm.ptr, %idx: i64, %hbits: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %M32 = arith.constant 4294967295 : i64
    %PRIME3 = arith.constant 506832829 : i64
    %c32 = arith.constant 32 : i64
    %t1 = func.call @rd32(%base, %idx) : (!llvm.ptr, i64) -> i64
    %t2 = arith.shli %t1, %c8 : i64
    %t3 = arith.andi %t2, %M32 : i64
    %t4 = arith.muli %t3, %PRIME3 : i64
    %t5 = arith.andi %t4, %M32 : i64
    %t6 = arith.subi %c32, %hbits : i64
    %t7 = arith.shrui %t5, %t6 : i64
    return %t7 : i64
  }

  // ZSTD_count: length of the common prefix of index a and index b (b < a),
  // stopping before index limit (the end of the input for a).
  func.func private @zcount(%base: !llvm.ptr, %a: i64, %b: i64, %limit: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %len = arith.subi %limit, %a : i64
    %last = arith.subi %len, %c8 : i64
    %words:2 = scf.while (%n = %c0) : (i64) -> (i64, i64) {
      %room = arith.cmpi sle, %n, %last : i64
      %diff = scf.if %room -> (i64) {
        %i = arith.addi %a, %n : i64
        %j = arith.addi %b, %n : i64
        %x = func.call @rd64(%base, %i) : (!llvm.ptr, i64) -> i64
        %y = func.call @rd64(%base, %j) : (!llvm.ptr, i64) -> i64
        %d = arith.xori %x, %y : i64
        scf.yield %d : i64
      } else {
        scf.yield %c0 : i64
      }
      %same = arith.cmpi eq, %diff, %c0 : i64
      %more = arith.andi %room, %same : i1
      scf.condition(%more) %n, %diff : i64, i64
    } do {
    ^bb0(%n: i64, %diff: i64):
      %next = arith.addi %n, %c8 : i64
      scf.yield %next : i64
    }
    %mismatch = arith.cmpi ne, %words#1, %c0 : i64
    %count = scf.if %mismatch -> (i64) {
      %bits = math.cttz %words#1 : i64
      %bytes = arith.shrui %bits, %c3 : i64
      %end = arith.addi %words#0, %bytes : i64
      scf.yield %end : i64
    } else {
      %end = scf.while (%n = %words#0) : (i64) -> (i64) {
        %room = arith.cmpi slt, %n, %len : i64
        %same = scf.if %room -> (i1) {
          %i = arith.addi %a, %n : i64
          %j = arith.addi %b, %n : i64
          %x = func.call @ld8(%base, %i) : (!llvm.ptr, i64) -> i64
          %y = func.call @ld8(%base, %j) : (!llvm.ptr, i64) -> i64
          %eq = arith.cmpi eq, %x, %y : i64
          scf.yield %eq : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%same) %n : i64
      } do {
      ^bb0(%n: i64):
        %next = arith.addi %n, %c1 : i64
        scf.yield %next : i64
      }
      scf.yield %end : i64
    }
    return %count : i64
  }

  // ZSTD_getLowestMatchIndex: the oldest index inside the window of curr.
  func.func private @low_index(%cc: !llvm.ptr, %curr: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %t1 = layout.load %cc, @zstd_cctx::@wlog : !llvm.ptr -> i64
    %maxd_1 = arith.shli %c1, %t1 : i64
    %t2 = arith.subi %curr, %c1 : i64
    %t3 = arith.cmpi sgt, %t2, %maxd_1 : i64
    %if_1:2 = scf.if %t3 -> (i64, i1) {
      %rv0_1 = arith.subi %curr, %maxd_1 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t4 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t4 -> (i64, i1) {
      scf.yield %c1, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  func.func private @write_seq(%seq: !llvm.ptr, %ns: i64, %litlen: i64, %dist: i64, %mlen: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %i = arith.muli %c3, %ns : i64
    %j = arith.addi %i, %c1 : i64
    %k = arith.addi %i, %c2 : i64
    func.call @st32(%seq, %i, %litlen) : (!llvm.ptr, i64, i64) -> ()
    func.call @st32(%seq, %j, %mlen) : (!llvm.ptr, i64, i64) -> ()
    func.call @st32(%seq, %k, %dist) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @write_lits(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64, %can_read8: i1) {
    %c8 = arith.constant 8 : i64
    %c0 = arith.constant 0 : i64
    %short = arith.cmpi ule, %n, %c8 : i64
    %small = arith.andi %short, %can_read8 : i1
    scf.if %small {
      %word = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i64
      llvm.store %word, %dst {alignment = 1 : i64} : i64, !llvm.ptr
    } else {
      %any = arith.cmpi ne, %n, %c0 : i64
      scf.if %any {
        %copied = llvm.call @memcpy(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    return
  }

  func.func private @store_seq(%cc: !llvm.ptr, %anchor: i64, %litlen: i64, %dist: i64, %mlen: i64) {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %base = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %lit = layout.load %cc, @zstd_cctx::@lit : !llvm.ptr -> !llvm.ptr
    %nl = layout.load %cc, @zstd_cctx::@nlit : !llvm.ptr -> i64
    %src = llvm.getelementptr %base[%anchor] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %lit[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len = layout.load %cc, @zstd_cctx::@len : !llvm.ptr -> i64
    %last = arith.addi %anchor, %c7 : i64
    %safe = arith.cmpi ule, %last, %len : i64
    func.call @write_lits(%dst, %src, %litlen, %safe) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %nextlit = arith.addi %nl, %litlen : i64
    layout.store %nextlit, %cc, @zstd_cctx::@nlit : i64, !llvm.ptr
    %seq = layout.load %cc, @zstd_cctx::@seq : !llvm.ptr -> !llvm.ptr
    %ns = layout.load %cc, @zstd_cctx::@nseq : !llvm.ptr -> i64
    func.call @write_seq(%seq, %ns, %litlen, %dist, %mlen) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %nextseq = arith.addi %ns, %c1 : i64
    layout.store %nextseq, %cc, @zstd_cctx::@nseq : i64, !llvm.ptr
    return
  }

  // History update for a new offset: rep = {dist, rep0, rep1}.
  func.func private @rep_push(%cc: !llvm.ptr, %dist: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %t3 = layout.load %cc, @zstd_cctx::@rep[%c1] : !llvm.ptr -> i64
    layout.store %t3, %cc, @zstd_cctx::@rep[%c2] : i64, !llvm.ptr
    %t5 = layout.load %cc, @zstd_cctx::@rep[%c0] : !llvm.ptr -> i64
    layout.store %t5, %cc, @zstd_cctx::@rep[%c1] : i64, !llvm.ptr
    layout.store %dist, %cc, @zstd_cctx::@rep[%c0] : i64, !llvm.ptr
    return
  }

  func.func private @narrow_positions(%cc: !llvm.ptr) -> i1 {
    %c65536 = arith.constant 65536 : i64
    %len = layout.load %cc, @zstd_cctx::@len : !llvm.ptr -> i64
    %small = arith.cmpi ule, %len, %c65536 : i64
    return %small : i1
  }

  func.func private @load_pos(%tab: !llvm.ptr, %h: i64, %narrow: i1) -> i64 {
    %pos = scf.if %narrow -> (i64) {
      %p = llvm.getelementptr %tab[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = llvm.load %p : !llvm.ptr -> i16
      %i = arith.extui %v : i16 to i64
      scf.yield %i : i64
    } else {
      %i = func.call @ld32(%tab, %h) : (!llvm.ptr, i64) -> i64
      scf.yield %i : i64
    }
    return %pos : i64
  }

  func.func private @store_pos(%tab: !llvm.ptr, %h: i64, %pos: i64, %narrow: i1) {
    scf.if %narrow {
      %p = llvm.getelementptr %tab[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = arith.trunci %pos : i64 to i16
      llvm.store %v, %p : i16, !llvm.ptr
    } else {
      func.call @st32(%tab, %h, %pos) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func private @probe_word(%base: !llvm.ptr, %word: i64, %pos: i64, %lowest: i64, %long: i1) -> i1 {
    %valid = arith.cmpi uge, %pos, %lowest : i64
    %index = arith.maxui %pos, %lowest : i64
    %eq = scf.if %long -> (i1) {
      %v = func.call @rd64(%base, %index) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %word, %v : i64
      scf.yield %same : i1
    } else {
      %v = func.call @rd32(%base, %index) : (!llvm.ptr, i64) -> i64
      %lo = arith.trunci %word : i64 to i32
      %x = arith.trunci %v : i64 to i32
      %same = arith.cmpi eq, %lo, %x : i32
      scf.yield %same : i1
    }
    %hit = arith.andi %valid, %eq : i1
    return %hit : i1
  }

  func.func private @mf_fast(%cc: !llvm.ptr, %istart: i64, %iend: i64, %dual: i1, %narrow: i1, %lowest: i64) -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %false = arith.constant false
    %base = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %seq = layout.load %cc, @zstd_cctx::@seq : !llvm.ptr -> !llvm.ptr
    %lit = layout.load %cc, @zstd_cctx::@lit : !llvm.ptr -> !llvm.ptr
    %ht = layout.load %cc, @zstd_cctx::@hash : !llvm.ptr -> !llvm.ptr
    %hlog = layout.load %cc, @zstd_cctx::@hlog : !llvm.ptr -> i64
    %short = scf.if %dual -> (!llvm.ptr) {
      %chain = layout.load %cc, @zstd_cctx::@chain : !llvm.ptr -> !llvm.ptr
      scf.yield %chain : !llvm.ptr
    } else {
      scf.yield %ht : !llvm.ptr
    }
    %clog = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
    %slog = arith.select %dual, %clog, %hlog : i64
    %mls = layout.load %cc, @zstd_cctx::@mml : !llvm.ptr -> i64
    %prime = func.call @hash_prime(%mls) : (i64) -> i64
    %long_prime = func.call @hash_prime(%c8) : (i64) -> i64
    %limit = arith.subi %iend, %c8 : i64
    %first = arith.cmpi eq, %istart, %lowest : i64
    %skip = arith.extui %first : i1 to i64
    %start = arith.addi %istart, %skip : i64
    %r1 = layout.load %cc, @zstd_cctx::@rep[%c0] : !llvm.ptr -> i64
    %r2 = layout.load %cc, @zstd_cctx::@rep[%c1] : !llvm.ptr -> i64
    %maxrep = arith.subi %start, %lowest : i64
    %far1 = arith.cmpi ugt, %r1, %maxrep : i64
    %far2 = arith.cmpi ugt, %r2, %maxrep : i64
    %saved1 = arith.select %far1, %r1, %c0 : i64
    %saved2 = arith.select %far2, %r2, %c0 : i64
    %rep1 = arith.select %far1, %c0, %r1 : i64
    %rep2 = arith.select %far2, %c0, %r2 : i64
    %result:6 = scf.while (%p = %start, %anchor = %istart, %off1 = %rep1, %off2 = %rep2, %ns = %c0, %nl = %c0) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64) {
      %more = arith.cmpi slt, %p, %limit : i64
      scf.condition(%more) %p, %anchor, %off1, %off2, %ns, %nl : i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%p: i64, %anchor: i64, %off1: i64, %off2: i64, %ns: i64, %nl: i64):
      %word = func.call @rd64(%base, %p) : (!llvm.ptr, i64) -> i64
      %sh = func.call @word_hash(%word, %prime, %slog) : (i64, i64, i64) -> i64
      %lh = func.call @word_hash(%word, %long_prime, %hlog) : (i64, i64, i64) -> i64
      %sp = func.call @load_pos(%short, %sh, %narrow) : (!llvm.ptr, i64, i1) -> i64
      %lp = scf.if %dual -> (i64) {
        %v = func.call @load_pos(%ht, %lh, %narrow) : (!llvm.ptr, i64, i1) -> i64
        func.call @store_pos(%ht, %lh, %p, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      func.call @store_pos(%short, %sh, %p, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
      %p1 = arith.addi %p, %c1 : i64
      %rp = arith.subi %p1, %off1 : i64
      %rc = func.call @rd32(%base, %rp) : (!llvm.ptr, i64) -> i64
      %next = func.call @rd32(%base, %p1) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %rc, %next : i64
      %enabled = arith.cmpi ne, %off1, %c0 : i64
      %rep = arith.andi %same, %enabled : i1
      %hit:3 = scf.if %rep -> (i64, i64, i64) {
        scf.yield %p1, %rp, %c4 : i64, i64, i64
      } else {
        %long = scf.if %dual -> (i1) {
          %ok = func.call @probe_word(%base, %word, %lp, %lowest, %true) : (!llvm.ptr, i64, i64, i64, i1) -> i1
          scf.yield %ok : i1
        } else {
          scf.yield %false : i1
        }
        %m:3 = scf.if %long -> (i64, i64, i64) {
          scf.yield %p, %lp, %c8 : i64, i64, i64
        } else {
          %found = func.call @probe_word(%base, %word, %sp, %lowest, %false) : (!llvm.ptr, i64, i64, i64, i1) -> i1
          %upgrade = arith.andi %dual, %found : i1
          %s:3 = scf.if %upgrade -> (i64, i64, i64) {
            %word1 = func.call @rd64(%base, %p1) : (!llvm.ptr, i64) -> i64
            %h1 = func.call @word_hash(%word1, %long_prime, %hlog) : (i64, i64, i64) -> i64
            %lp1 = func.call @load_pos(%ht, %h1, %narrow) : (!llvm.ptr, i64, i1) -> i64
            func.call @store_pos(%ht, %h1, %p1, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
            %better = func.call @probe_word(%base, %word1, %lp1, %lowest, %true) : (!llvm.ptr, i64, i64, i64, i1) -> i1
            %at = arith.select %better, %p1, %p : i64
            %candidate = arith.select %better, %lp1, %sp : i64
            %known = arith.select %better, %c8, %c4 : i64
            scf.yield %at, %candidate, %known : i64, i64, i64
          } else {
            %known = arith.select %found, %c4, %c0 : i64
            scf.yield %p, %sp, %known : i64, i64, i64
          }
          scf.yield %s#0, %s#1, %s#2 : i64, i64, i64
        }
        scf.yield %m#0, %m#1, %m#2 : i64, i64, i64
      }
      %match = arith.cmpi ne, %hit#2, %c0 : i64
      %step:6 = scf.if %match -> (i64, i64, i64, i64, i64, i64) {
        %dist = arith.subi %hit#0, %hit#1 : i64
        %a = arith.addi %hit#0, %hit#2 : i64
        %b = arith.addi %hit#1, %hit#2 : i64
        %extra = func.call @zcount(%base, %a, %b, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
        %end = arith.addi %a, %extra : i64
        %floor0 = arith.addi %lowest, %dist : i64
        %floor1 = arith.maxui %floor0, %anchor : i64
        %floor = arith.select %rep, %hit#0, %floor1 : i64
        %begin = scf.while (%i = %hit#0) : (i64) -> (i64) {
          %room = arith.cmpi ugt, %i, %floor : i64
          %back = scf.if %room -> (i1) {
            %ip = arith.subi %i, %c1 : i64
            %cp = arith.subi %ip, %dist : i64
            %x = func.call @ld8(%base, %ip) : (!llvm.ptr, i64) -> i64
            %y = func.call @ld8(%base, %cp) : (!llvm.ptr, i64) -> i64
            %eq = arith.cmpi eq, %x, %y : i64
            scf.yield %eq : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%back) %i : i64
        } do {
        ^bb0(%i: i64):
          %prev = arith.subi %i, %c1 : i64
          scf.yield %prev : i64
        }
        %ll = arith.subi %begin, %anchor : i64
        %ml = arith.subi %end, %begin : i64
        %dst = llvm.getelementptr %lit[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %src = llvm.getelementptr %base[%anchor] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @write_lits(%dst, %src, %ll, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
        func.call @write_seq(%seq, %ns, %ll, %dist, %ml) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %ns1 = arith.addi %ns, %c1 : i64
        %nl1 = arith.addi %nl, %ll : i64
        %other = arith.select %rep, %off2, %off1 : i64
        %inside = arith.cmpi sle, %end, %limit : i64
        scf.if %inside {
          %first_idx = arith.addi %p, %c2 : i64
          %last_idx = arith.subi %end, %c2 : i64
          %w = func.call @rd64(%base, %first_idx) : (!llvm.ptr, i64) -> i64
          %z = func.call @rd64(%base, %last_idx) : (!llvm.ptr, i64) -> i64
          scf.if %dual {
            %h0 = func.call @word_hash(%w, %long_prime, %hlog) : (i64, i64, i64) -> i64
            %h1 = func.call @word_hash(%z, %long_prime, %hlog) : (i64, i64, i64) -> i64
            func.call @store_pos(%ht, %h0, %first_idx, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
            func.call @store_pos(%ht, %h1, %last_idx, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
          }
          %delta = arith.select %dual, %c1, %c2 : i64
          %tail = arith.subi %end, %delta : i64
          %tail_word = func.call @rd64(%base, %tail) : (!llvm.ptr, i64) -> i64
          %h0 = func.call @word_hash(%w, %prime, %slog) : (i64, i64, i64) -> i64
          %h1 = func.call @word_hash(%tail_word, %prime, %slog) : (i64, i64, i64) -> i64
          func.call @store_pos(%short, %h0, %first_idx, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
          func.call @store_pos(%short, %h1, %tail, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
        }
        %chain:4 = scf.while (%i = %end, %d1 = %dist, %d2 = %other, %count = %ns1) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
          %ok = arith.cmpi sle, %i, %limit : i64
          %valid = arith.cmpi ne, %d2, %c0 : i64
          %probe = arith.andi %ok, %valid : i1
          %again = scf.if %probe -> (i1) {
            %j = arith.subi %i, %d2 : i64
            %x = func.call @rd32(%base, %i) : (!llvm.ptr, i64) -> i64
            %y = func.call @rd32(%base, %j) : (!llvm.ptr, i64) -> i64
            %eq = arith.cmpi eq, %x, %y : i64
            scf.yield %eq : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%again) %i, %d1, %d2, %count : i64, i64, i64, i64
        } do {
        ^bb0(%i: i64, %d1: i64, %d2: i64, %count: i64):
          %w = func.call @rd64(%base, %i) : (!llvm.ptr, i64) -> i64
          %h = func.call @word_hash(%w, %prime, %slog) : (i64, i64, i64) -> i64
          func.call @store_pos(%short, %h, %i, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
          scf.if %dual {
            %h1 = func.call @word_hash(%w, %long_prime, %hlog) : (i64, i64, i64) -> i64
            func.call @store_pos(%ht, %h1, %i, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
          }
          %ip = arith.addi %i, %c4 : i64
          %jp = arith.subi %ip, %d2 : i64
          %n = func.call @zcount(%base, %ip, %jp, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
          %len = arith.addi %n, %c4 : i64
          func.call @write_seq(%seq, %count, %c0, %d2, %len) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          %next_i = arith.addi %i, %len : i64
          %next_count = arith.addi %count, %c1 : i64
          scf.yield %next_i, %d2, %d1, %next_count : i64, i64, i64, i64
        }
        scf.yield %chain#0, %chain#0, %chain#1, %chain#2, %chain#3, %nl1 : i64, i64, i64, i64, i64, i64
      } else {
        %pending = arith.subi %p, %anchor : i64
        %advance = arith.shrui %pending, %c8 : i64
        %probe = arith.addi %p1, %advance : i64
        scf.yield %probe, %anchor, %off1, %off2, %ns, %nl : i64, i64, i64, i64, i64, i64
      }
      scf.yield %step#0, %step#1, %step#2, %step#3, %step#4, %step#5 : i64, i64, i64, i64, i64, i64
    }
    layout.store %result#4, %cc, @zstd_cctx::@nseq : i64, !llvm.ptr
    layout.store %result#5, %cc, @zstd_cctx::@nlit : i64, !llvm.ptr
    func.call @finish_reps(%cc, %result#2, %result#3, %saved1, %saved2) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return %result#1 : i64
  }

  func.func private @fast_window(%cc: !llvm.ptr, %start: i64, %end: i64, %dual: i1) -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %false = arith.constant false
    %lowest = func.call @low_index(%cc, %end) : (!llvm.ptr, i64) -> i64
    %a = func.call @mf_fast(%cc, %start, %end, %dual, %false, %lowest) : (!llvm.ptr, i64, i64, i1, i1, i64) -> i64
    return %a : i64
  }

  func.func private @fast_block(%cc: !llvm.ptr, %start: i64, %end: i64, %dual: i1) -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %narrow = func.call @narrow_positions(%cc) : (!llvm.ptr) -> i1
    %anchor = scf.if %narrow -> (i64) {
      %a = func.call @mf_fast(%cc, %start, %end, %dual, %true, %c1) : (!llvm.ptr, i64, i64, i1, i1, i64) -> i64
      scf.yield %a : i64
    } else {
      %a = func.call @fast_window(%cc, %start, %end, %dual) : (!llvm.ptr, i64, i64, i1) -> i64
      scf.yield %a : i64
    }
    return %anchor : i64
  }

  // Save rep0/rep1 for the next block; offsets disabled at block start
  // (beyond the window) are restored (rep2 is not tracked by these finders).
  func.func private @finish_reps(%cc: !llvm.ptr, %off1: i64, %off2: i64, %saved1: i64, %saved2: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t1 = arith.cmpi ne, %saved1, %c0 : i64
    %t2 = arith.cmpi ne, %off1, %c0 : i64
    %t3 = arith.andi %t1, %t2 : i1
    %s2_1 = scf.if %t3 -> (i64) {
      scf.yield %saved1 : i64
    } else {
      scf.yield %saved2 : i64
    }
    %t4 = arith.cmpi ne, %off1, %c0 : i64
    %t5 = arith.select %t4, %off1, %saved1 : i64
    layout.store %t5, %cc, @zstd_cctx::@rep[%c0] : i64, !llvm.ptr
    %t7 = arith.cmpi ne, %off2, %c0 : i64
    %t8 = arith.select %t7, %off2, %s2_1 : i64
    layout.store %t8, %cc, @zstd_cctx::@rep[%c1] : i64, !llvm.ptr
    return
  }

  // ZSTD_insertAndFindFirstIndex_internal: index positions up to ip into the
  // chains (one per call in lazy-skipping mode); returns the chain head for ip.
  func.func private @hc_insert(%cc: !llvm.ptr, %ip: i64, %mls: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %htab_1 = layout.load %cc, @zstd_cctx::@hash : !llvm.ptr -> !llvm.ptr
    %chain_1 = layout.load %cc, @zstd_cctx::@chain : !llvm.ptr -> !llvm.ptr
    %hlog_1 = layout.load %cc, @zstd_cctx::@hlog : !llvm.ptr -> i64
    %t1 = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
    %t2 = arith.shli %c1, %t1 : i64
    %cmask_1 = arith.subi %t2, %c1 : i64
    %skip_1 = layout.load %cc, @zstd_cctx::@lazyskip : !llvm.ptr -> i64
    %idx_1 = layout.load %cc, @zstd_cctx::@next : !llvm.ptr -> i64
    %w_1:2 = scf.while (%idx_2 = %idx_1, %brk1_1 = %false) : (i64, i1) -> (i64, i1) {
      %t3 = arith.xori %brk1_1, %true : i1
      %t4 = arith.cmpi slt, %idx_2, %ip : i64
      %t5 = arith.andi %t3, %t4 : i1
      scf.condition(%t5) %idx_2, %brk1_1 : i64, i1
    } do {
    ^bb0(%idx_3: i64, %brk1_2: i1):
      %h_1 = func.call @hash_at(%base_1, %idx_3, %hlog_1, %mls) : (!llvm.ptr, i64, i64, i64) -> i64
      %t6 = arith.andi %idx_3, %cmask_1 : i64
      %t7 = func.call @ld32(%htab_1, %h_1) : (!llvm.ptr, i64) -> i64
      func.call @st32(%chain_1, %t6, %t7) : (!llvm.ptr, i64, i64) -> ()
      func.call @st32(%htab_1, %h_1, %idx_3) : (!llvm.ptr, i64, i64) -> ()
      %idx_4 = arith.addi %idx_3, %c1 : i64
      %t8 = arith.cmpi ne, %skip_1, %c0 : i64
      %brk1_3 = scf.if %t8 -> (i1) {
        scf.yield %true : i1
      } else {
        scf.yield %brk1_2 : i1
      }
      scf.yield %idx_4, %brk1_3 : i64, i1
    }
    layout.store %ip, %cc, @zstd_cctx::@next : i64, !llvm.ptr
    %t9 = func.call @hash_at(%base_1, %ip, %hlog_1, %mls) : (!llvm.ptr, i64, i64, i64) -> i64
    %t10 = func.call @ld32(%htab_1, %t9) : (!llvm.ptr, i64) -> i64
    return %t10 : i64
  }

  // ZSTD_HcFindBestMatch (noDict): best (length, distance) among the first
  // 1 << searchLog chain candidates; length 3 means none.
  func.func private @hc_find(%cc: !llvm.ptr, %ip: i64, %iend: i64, %mls: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %true = arith.constant true
    %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %chain_1 = layout.load %cc, @zstd_cctx::@chain : !llvm.ptr -> !llvm.ptr
    %t1 = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
    %csize_1 = arith.shli %c1, %t1 : i64
    %cmask_1 = arith.subi %csize_1, %c1 : i64
    %lowlimit_1 = func.call @low_index(%cc, %ip) : (!llvm.ptr, i64) -> i64
    %t2 = arith.cmpi sgt, %ip, %csize_1 : i64
    %t3 = arith.subi %ip, %csize_1 : i64
    %minchain_1 = arith.select %t2, %t3, %c0 : i64
    %t4 = layout.load %cc, @zstd_cctx::@slog : !llvm.ptr -> i64
    %attempts_1 = arith.shli %c1, %t4 : i64
    %mi_1 = func.call @hc_insert(%cc, %ip, %mls) : (!llvm.ptr, i64, i64) -> i64
    %w_1:5 = scf.while (%ml_1 = %c3, %dist_1 = %c0, %brk1_1 = %false, %mi_2 = %mi_1, %attempts_2 = %attempts_1) : (i64, i64, i1, i64, i64) -> (i64, i64, i1, i64, i64) {
      %t5 = arith.xori %brk1_1, %true : i1
      %t6 = arith.cmpi sge, %mi_2, %lowlimit_1 : i64
      %t7 = arith.cmpi sgt, %attempts_2, %c0 : i64
      %t8 = arith.andi %t6, %t7 : i1
      %t9 = arith.andi %t5, %t8 : i1
      scf.condition(%t9) %ml_1, %dist_1, %brk1_1, %mi_2, %attempts_2 : i64, i64, i1, i64, i64
    } do {
    ^bb0(%ml_2: i64, %dist_2: i64, %brk1_2: i1, %mi_3: i64, %attempts_3: i64):
      %t10 = arith.addi %mi_3, %ml_2 : i64
      %t11 = arith.subi %t10, %c3 : i64
      %t12 = func.call @rd32(%base_1, %t11) : (!llvm.ptr, i64) -> i64
      %t13 = arith.addi %ip, %ml_2 : i64
      %t14 = arith.subi %t13, %c3 : i64
      %t15 = func.call @rd32(%base_1, %t14) : (!llvm.ptr, i64) -> i64
      %t16 = arith.cmpi eq, %t12, %t15 : i64
      %cur_1 = scf.if %t16 -> (i64) {
        %cur_2 = func.call @zcount(%base_1, %ip, %mi_3, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %cur_2 : i64
      } else {
        scf.yield %c0 : i64
      }
      %t17 = arith.cmpi sgt, %cur_1, %ml_2 : i64
      %if_1:3 = scf.if %t17 -> (i64, i64, i1) {
        %dist_3 = arith.subi %ip, %mi_3 : i64
        %t18 = arith.addi %ip, %cur_1 : i64
        %t19 = arith.cmpi eq, %t18, %iend : i64
        %brk1_3 = scf.if %t19 -> (i1) {
          scf.yield %true : i1
        } else {
          scf.yield %brk1_2 : i1
        }
        scf.yield %cur_1, %dist_3, %brk1_3 : i64, i64, i1
      } else {
        scf.yield %ml_2, %dist_2, %brk1_2 : i64, i64, i1
      }
      %t20 = arith.xori %if_1#2, %true : i1
      %if_2:3 = scf.if %t20 -> (i1, i64, i64) {
        %t21 = arith.cmpi sle, %mi_3, %minchain_1 : i64
        %brk1_4 = scf.if %t21 -> (i1) {
          scf.yield %true : i1
        } else {
          scf.yield %if_1#2 : i1
        }
        %t22 = arith.xori %brk1_4, %true : i1
        %if_3:2 = scf.if %t22 -> (i64, i64) {
          %t23 = arith.andi %mi_3, %cmask_1 : i64
          %mi_4 = func.call @ld32(%chain_1, %t23) : (!llvm.ptr, i64) -> i64
          %attempts_4 = arith.subi %attempts_3, %c1 : i64
          scf.yield %mi_4, %attempts_4 : i64, i64
        } else {
          scf.yield %mi_3, %attempts_3 : i64, i64
        }
        scf.yield %brk1_4, %if_3#0, %if_3#1 : i1, i64, i64
      } else {
        scf.yield %if_1#2, %mi_3, %attempts_3 : i1, i64, i64
      }
      scf.yield %if_1#0, %if_1#1, %if_2#0, %if_2#1, %if_2#2 : i64, i64, i1, i64, i64
    }
    return %w_1#0, %w_1#1 : i64, i64
  }

  // ZSTD_compressBlock_lazy_generic (hash chain, noDict) with depth 0
  // (greedy), 1 (lazy) or 2 (lazy2).
  func.func private @mf_lazy(%cc: !llvm.ptr, %istart: i64, %iend: i64, %depth: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %true = arith.constant true
    %c5 = arith.constant 5 : i64
    %c3 = arith.constant 3 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %t1 = layout.load %cc, @zstd_cctx::@mml : !llvm.ptr -> i64
    %t2 = arith.maxsi %t1, %c4 : i64
    %mls_1 = arith.minsi %t2, %c6 : i64
    %ilimit_1 = arith.subi %iend, %c8 : i64
    %t3 = arith.cmpi eq, %istart, %c1 : i64
    %ip_1 = scf.if %t3 -> (i64) {
      %ip_2 = arith.addi %istart, %c1 : i64
      scf.yield %ip_2 : i64
    } else {
      scf.yield %istart : i64
    }
    %off1_1 = layout.load %cc, @zstd_cctx::@rep[%c0] : !llvm.ptr -> i64
    %off2_1 = layout.load %cc, @zstd_cctx::@rep[%c1] : !llvm.ptr -> i64
    %t5 = func.call @low_index(%cc, %ip_1) : (!llvm.ptr, i64) -> i64
    %maxrep_1 = arith.subi %ip_1, %t5 : i64
    %t6 = arith.cmpi sgt, %off2_1, %maxrep_1 : i64
    %if_1:2 = scf.if %t6 -> (i64, i64) {
      scf.yield %off2_1, %c0 : i64, i64
    } else {
      scf.yield %c0, %off2_1 : i64, i64
    }
    %t7 = arith.cmpi sgt, %off1_1, %maxrep_1 : i64
    %if_2:2 = scf.if %t7 -> (i64, i64) {
      scf.yield %off1_1, %c0 : i64, i64
    } else {
      scf.yield %c0, %off1_1 : i64, i64
    }
    layout.store %c0, %cc, @zstd_cctx::@lazyskip : i64, !llvm.ptr
    %w_1:5 = scf.while (%cont1_1 = %false, %ip_3 = %ip_1, %off2_2 = %if_1#1, %off1_2 = %if_2#1, %anchor_1 = %istart) : (i1, i64, i64, i64, i64) -> (i1, i64, i64, i64, i64) {
      %t8 = arith.cmpi slt, %ip_3, %ilimit_1 : i64
      scf.condition(%t8) %cont1_1, %ip_3, %off2_2, %off1_2, %anchor_1 : i1, i64, i64, i64, i64
    } do {
    ^bb0(%cont1_2: i1, %ip_4: i64, %off2_3: i64, %off1_3: i64, %anchor_2: i64):
      %start_1 = arith.addi %ip_4, %c1 : i64
      %t9 = arith.cmpi sgt, %off1_3, %c0 : i64
      %t10 = scf.if %t9 -> (i1) {
        %t11 = arith.addi %ip_4, %c1 : i64
        %t12 = arith.subi %t11, %off1_3 : i64
        %t13 = func.call @rd32(%base_1, %t12) : (!llvm.ptr, i64) -> i64
        %t14 = arith.addi %ip_4, %c1 : i64
        %t15 = func.call @rd32(%base_1, %t14) : (!llvm.ptr, i64) -> i64
        %t16 = arith.cmpi eq, %t13, %t15 : i64
        scf.yield %t16 : i1
      } else {
        scf.yield %false : i1
      }
      %if_3:2 = scf.if %t10 -> (i64, i1) {
        %t17 = arith.addi %ip_4, %c5 : i64
        %t18 = arith.addi %ip_4, %c5 : i64
        %t19 = arith.subi %t18, %off1_3 : i64
        %t20 = func.call @zcount(%base_1, %t17, %t19, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
        %mlen_1 = arith.addi %t20, %c4 : i64
        %t21 = arith.cmpi eq, %depth, %c0 : i64
        %found_1 = scf.if %t21 -> (i1) {
          scf.yield %true : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %mlen_1, %found_1 : i64, i1
      } else {
        scf.yield %c0, %false : i64, i1
      }
      %t22 = arith.xori %if_3#1, %true : i1
      %if_4:8 = scf.if %t22 -> (i64, i64, i64, i1, i64, i1, i64, i64) {
        %hc_find_1:2 = func.call @hc_find(%cc, %ip_4, %iend, %mls_1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %t23 = arith.cmpi sgt, %hc_find_1#0, %if_3#0 : i64
        %if_5:4 = scf.if %t23 -> (i64, i64, i64, i1) {
          scf.yield %hc_find_1#0, %ip_4, %hc_find_1#1, %false : i64, i64, i64, i1
        } else {
          scf.yield %if_3#0, %start_1, %off1_3, %true : i64, i64, i64, i1
        }
        %t24 = arith.cmpi slt, %if_5#0, %c4 : i64
        %if_6:2 = scf.if %t24 -> (i64, i1) {
          %t25 = arith.subi %ip_4, %anchor_2 : i64
          %t26 = arith.shrui %t25, %c8 : i64
          %step_1 = arith.addi %t26, %c1 : i64
          %ip_5 = arith.addi %ip_4, %step_1 : i64
          %t27 = arith.cmpi sgt, %step_1, %c8 : i64
          %t28 = arith.extui %t27 : i1 to i64
          layout.store %t28, %cc, @zstd_cctx::@lazyskip : i64, !llvm.ptr
          scf.yield %ip_5, %true : i64, i1
        } else {
          scf.yield %ip_4, %false : i64, i1
        }
        %t29 = arith.xori %if_6#1, %true : i1
        %if_7:9 = scf.if %t29 -> (i64, i64, i64, i64, i64, i1, i64, i64, i64) {
          %go_1 = arith.cmpi sge, %depth, %c1 : i64
          %w_2:9 = scf.while (%cont2_1 = %false, %ip_6 = %if_6#0, %mlen_2 = %if_5#0, %dist_1 = %if_5#2, %isrep_1 = %if_5#3, %start_2 = %if_5#1, %ml2_1 = %hc_find_1#0, %d2_1 = %hc_find_1#1, %go_2 = %go_1) : (i1, i64, i64, i64, i1, i64, i64, i64, i1) -> (i1, i64, i64, i64, i1, i64, i64, i64, i1) {
            %t30 = arith.cmpi slt, %ip_6, %ilimit_1 : i64
            %t31 = arith.andi %go_2, %t30 : i1
            scf.condition(%t31) %cont2_1, %ip_6, %mlen_2, %dist_1, %isrep_1, %start_2, %ml2_1, %d2_1, %go_2 : i1, i64, i64, i64, i1, i64, i64, i64, i1
          } do {
          ^bb0(%cont2_2: i1, %ip_7: i64, %mlen_3: i64, %dist_2: i64, %isrep_2: i1, %start_3: i64, %ml2_2: i64, %d2_2: i64, %go_3: i1):
            %ip_8 = arith.addi %ip_7, %c1 : i64
            %t32 = arith.addi %dist_2, %c3 : i64
            %obase_1 = arith.select %isrep_2, %c1, %t32 : i64
            %t33 = arith.cmpi sgt, %off1_3, %c0 : i64
            %t34 = scf.if %t33 -> (i1) {
              %t35 = func.call @rd32(%base_1, %ip_8) : (!llvm.ptr, i64) -> i64
              %t36 = arith.subi %ip_8, %off1_3 : i64
              %t37 = func.call @rd32(%base_1, %t36) : (!llvm.ptr, i64) -> i64
              %t38 = arith.cmpi eq, %t35, %t37 : i64
              scf.yield %t38 : i1
            } else {
              scf.yield %false : i1
            }
            %if_8:5 = scf.if %t34 -> (i64, i64, i1, i64, i64) {
              %t39 = arith.addi %ip_8, %c4 : i64
              %t40 = arith.addi %ip_8, %c4 : i64
              %t41 = arith.subi %t40, %off1_3 : i64
              %t42 = func.call @zcount(%base_1, %t39, %t41, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
              %mlrep_1 = arith.addi %t42, %c4 : i64
              %t43 = arith.muli %mlrep_1, %c3 : i64
              %t44 = arith.muli %mlen_3, %c3 : i64
              %t45 = func.call @highbit(%obase_1) : (i64) -> i64
              %t46 = arith.subi %t44, %t45 : i64
              %t47 = arith.addi %t46, %c1 : i64
              %t48 = arith.cmpi sgt, %t43, %t47 : i64
              %if_9:5 = scf.if %t48 -> (i64, i64, i1, i64, i64) {
                scf.yield %mlrep_1, %off1_3, %true, %ip_8, %c1 : i64, i64, i1, i64, i64
              } else {
                scf.yield %mlen_3, %dist_2, %isrep_2, %start_3, %obase_1 : i64, i64, i1, i64, i64
              }
              scf.yield %if_9#0, %if_9#1, %if_9#2, %if_9#3, %if_9#4 : i64, i64, i1, i64, i64
            } else {
              scf.yield %mlen_3, %dist_2, %isrep_2, %start_3, %obase_1 : i64, i64, i1, i64, i64
            }
            %hc_find_2:2 = func.call @hc_find(%cc, %ip_8, %iend, %mls_1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
            %t49 = arith.cmpi sge, %hc_find_2#0, %c4 : i64
            %t50 = scf.if %t49 -> (i1) {
              %t51 = arith.muli %hc_find_2#0, %c4 : i64
              %t52 = arith.addi %hc_find_2#1, %c3 : i64
              %t53 = func.call @highbit(%t52) : (i64) -> i64
              %t54 = arith.subi %t51, %t53 : i64
              %t55 = arith.muli %if_8#0, %c4 : i64
              %t56 = func.call @highbit(%if_8#4) : (i64) -> i64
              %t57 = arith.subi %t55, %t56 : i64
              %t58 = arith.addi %t57, %c4 : i64
              %t59 = arith.cmpi sgt, %t54, %t58 : i64
              scf.yield %t59 : i1
            } else {
              scf.yield %false : i1
            }
            %if_10:5 = scf.if %t50 -> (i64, i64, i1, i64, i1) {
              scf.yield %hc_find_2#0, %hc_find_2#1, %false, %ip_8, %true : i64, i64, i1, i64, i1
            } else {
              scf.yield %if_8#0, %if_8#1, %if_8#2, %if_8#3, %false : i64, i64, i1, i64, i1
            }
            %t60 = arith.xori %if_10#4, %true : i1
            %if_11:9 = scf.if %t60 -> (i1, i64, i64, i64, i64, i64, i1, i64, i64) {
              %t61 = arith.cmpi eq, %depth, %c2 : i64
              %t62 = arith.cmpi slt, %ip_8, %ilimit_1 : i64
              %t63 = arith.andi %t61, %t62 : i1
              %if_12:9 = scf.if %t63 -> (i64, i64, i64, i1, i64, i64, i64, i64, i1) {
                %ip_9 = arith.addi %ip_8, %c1 : i64
                %t64 = arith.cmpi sgt, %off1_3, %c0 : i64
                %t65 = scf.if %t64 -> (i1) {
                  %t66 = func.call @rd32(%base_1, %ip_9) : (!llvm.ptr, i64) -> i64
                  %t67 = arith.subi %ip_9, %off1_3 : i64
                  %t68 = func.call @rd32(%base_1, %t67) : (!llvm.ptr, i64) -> i64
                  %t69 = arith.cmpi eq, %t66, %t68 : i64
                  scf.yield %t69 : i1
                } else {
                  scf.yield %false : i1
                }
                %if_13:5 = scf.if %t65 -> (i64, i64, i1, i64, i64) {
                  %t70 = arith.addi %ip_9, %c4 : i64
                  %t71 = arith.addi %ip_9, %c4 : i64
                  %t72 = arith.subi %t71, %off1_3 : i64
                  %t73 = func.call @zcount(%base_1, %t70, %t72, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
                  %mlrep_2 = arith.addi %t73, %c4 : i64
                  %t74 = arith.muli %mlrep_2, %c4 : i64
                  %t75 = arith.muli %if_10#0, %c4 : i64
                  %t76 = func.call @highbit(%if_8#4) : (i64) -> i64
                  %t77 = arith.subi %t75, %t76 : i64
                  %t78 = arith.addi %t77, %c1 : i64
                  %t79 = arith.cmpi sgt, %t74, %t78 : i64
                  %if_14:5 = scf.if %t79 -> (i64, i64, i1, i64, i64) {
                    scf.yield %mlrep_2, %off1_3, %true, %ip_9, %c1 : i64, i64, i1, i64, i64
                  } else {
                    scf.yield %if_10#0, %if_10#1, %if_10#2, %if_10#3, %if_8#4 : i64, i64, i1, i64, i64
                  }
                  scf.yield %if_14#0, %if_14#1, %if_14#2, %if_14#3, %if_14#4 : i64, i64, i1, i64, i64
                } else {
                  scf.yield %if_10#0, %if_10#1, %if_10#2, %if_10#3, %if_8#4 : i64, i64, i1, i64, i64
                }
                %hc_find_3:2 = func.call @hc_find(%cc, %ip_9, %iend, %mls_1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
                %t80 = arith.cmpi sge, %hc_find_3#0, %c4 : i64
                %t81 = scf.if %t80 -> (i1) {
                  %t82 = arith.muli %hc_find_3#0, %c4 : i64
                  %t83 = arith.addi %hc_find_3#1, %c3 : i64
                  %t84 = func.call @highbit(%t83) : (i64) -> i64
                  %t85 = arith.subi %t82, %t84 : i64
                  %t86 = arith.muli %if_13#0, %c4 : i64
                  %t87 = func.call @highbit(%if_13#4) : (i64) -> i64
                  %t88 = arith.subi %t86, %t87 : i64
                  %t89 = arith.addi %t88, %c7 : i64
                  %t90 = arith.cmpi sgt, %t85, %t89 : i64
                  scf.yield %t90 : i1
                } else {
                  scf.yield %false : i1
                }
                %if_15:5 = scf.if %t81 -> (i64, i64, i1, i64, i1) {
                  scf.yield %hc_find_3#0, %hc_find_3#1, %false, %ip_9, %true : i64, i64, i1, i64, i1
                } else {
                  scf.yield %if_13#0, %if_13#1, %if_13#2, %if_13#3, %false : i64, i64, i1, i64, i1
                }
                scf.yield %ip_9, %if_15#0, %if_15#1, %if_15#2, %if_15#3, %if_13#4, %hc_find_3#0, %hc_find_3#1, %if_15#4 : i64, i64, i64, i1, i64, i64, i64, i64, i1
              } else {
                scf.yield %ip_8, %if_10#0, %if_10#1, %if_10#2, %if_10#3, %if_8#4, %hc_find_2#0, %hc_find_2#1, %false : i64, i64, i64, i1, i64, i64, i64, i64, i1
              }
              scf.yield %if_12#8, %if_12#0, %if_12#6, %if_12#7, %if_12#1, %if_12#2, %if_12#3, %if_12#4, %if_12#5 : i1, i64, i64, i64, i64, i64, i1, i64, i64
            } else {
              scf.yield %go_3, %ip_8, %hc_find_2#0, %hc_find_2#1, %if_10#0, %if_10#1, %if_10#2, %if_10#3, %if_8#4 : i1, i64, i64, i64, i64, i64, i1, i64, i64
            }
            scf.yield %if_10#4, %if_11#1, %if_11#4, %if_11#5, %if_11#6, %if_11#7, %if_11#2, %if_11#3, %if_11#0 : i1, i64, i64, i64, i1, i64, i64, i64, i1
          }
          %t91 = arith.xori %w_2#4, %true : i1
          %if_16:4 = scf.if %t91 -> (i64, i64, i64, i64) {
            %w_3:2 = scf.while (%start_4 = %w_2#5, %mlen_4 = %w_2#2) : (i64, i64) -> (i64, i64) {
              %t92 = arith.cmpi sgt, %start_4, %anchor_2 : i64
              %t93 = arith.subi %start_4, %w_2#3 : i64
              %t94 = arith.cmpi sgt, %t93, %c1 : i64
              %t95 = arith.andi %t92, %t94 : i1
              %t96 = scf.if %t95 -> (i1) {
                %t97 = arith.subi %start_4, %c1 : i64
                %t98 = func.call @ld8(%base_1, %t97) : (!llvm.ptr, i64) -> i64
                %t99 = arith.subi %start_4, %w_2#3 : i64
                %t100 = arith.subi %t99, %c1 : i64
                %t101 = func.call @ld8(%base_1, %t100) : (!llvm.ptr, i64) -> i64
                %t102 = arith.cmpi eq, %t98, %t101 : i64
                scf.yield %t102 : i1
              } else {
                scf.yield %false : i1
              }
              scf.condition(%t96) %start_4, %mlen_4 : i64, i64
            } do {
            ^bb0(%start_5: i64, %mlen_5: i64):
              %start_6 = arith.subi %start_5, %c1 : i64
              %mlen_6 = arith.addi %mlen_5, %c1 : i64
              scf.yield %start_6, %mlen_6 : i64, i64
            }
            scf.yield %w_3#0, %w_3#1, %off1_3, %w_2#3 : i64, i64, i64, i64
          } else {
            scf.yield %w_2#5, %w_2#2, %off2_3, %off1_3 : i64, i64, i64, i64
          }
          scf.yield %w_2#1, %w_2#6, %w_2#7, %if_16#1, %w_2#3, %w_2#4, %if_16#0, %if_16#2, %if_16#3 : i64, i64, i64, i64, i64, i1, i64, i64, i64
        } else {
          scf.yield %if_6#0, %hc_find_1#0, %hc_find_1#1, %if_5#0, %if_5#2, %if_5#3, %if_5#1, %off2_3, %off1_3 : i64, i64, i64, i64, i64, i1, i64, i64, i64
        }
        scf.yield %if_7#3, %if_7#6, %if_7#4, %if_7#5, %if_7#0, %if_6#1, %if_7#7, %if_7#8 : i64, i64, i64, i1, i64, i1, i64, i64
      } else {
        scf.yield %if_3#0, %start_1, %off1_3, %true, %ip_4, %false, %off2_3, %off1_3 : i64, i64, i64, i1, i64, i1, i64, i64
      }
      %t103 = arith.xori %if_4#5, %true : i1
      %if_17:5 = scf.if %t103 -> (i64, i64, i64, i64, i64) {
        %t104 = arith.subi %if_4#1, %anchor_2 : i64
        func.call @store_seq(%cc, %anchor_2, %t104, %if_4#2, %if_4#0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %ip_10 = arith.addi %if_4#1, %if_4#0 : i64
        layout.store %c0, %cc, @zstd_cctx::@lazyskip : i64, !llvm.ptr
        %w_4:5 = scf.while (%mlen_7 = %if_4#0, %off2_4 = %if_4#6, %off1_4 = %if_4#7, %ip_11 = %ip_10, %anchor_3 = %ip_10) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
          %t105 = arith.cmpi sle, %ip_11, %ilimit_1 : i64
          %t106 = arith.cmpi sgt, %off2_4, %c0 : i64
          %t107 = arith.andi %t105, %t106 : i1
          %t108 = scf.if %t107 -> (i1) {
            %t109 = func.call @rd32(%base_1, %ip_11) : (!llvm.ptr, i64) -> i64
            %t110 = arith.subi %ip_11, %off2_4 : i64
            %t111 = func.call @rd32(%base_1, %t110) : (!llvm.ptr, i64) -> i64
            %t112 = arith.cmpi eq, %t109, %t111 : i64
            scf.yield %t112 : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%t108) %mlen_7, %off2_4, %off1_4, %ip_11, %anchor_3 : i64, i64, i64, i64, i64
        } do {
        ^bb0(%mlen_8: i64, %off2_5: i64, %off1_5: i64, %ip_12: i64, %anchor_4: i64):
          %t113 = arith.addi %ip_12, %c4 : i64
          %t114 = arith.addi %ip_12, %c4 : i64
          %t115 = arith.subi %t114, %off2_5 : i64
          %t116 = func.call @zcount(%base_1, %t113, %t115, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
          %mlen_9 = arith.addi %t116, %c4 : i64
          func.call @store_seq(%cc, %anchor_4, %c0, %off2_5, %mlen_9) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          %ip_13 = arith.addi %ip_12, %mlen_9 : i64
          scf.yield %mlen_9, %off1_5, %off2_5, %ip_13, %ip_13 : i64, i64, i64, i64, i64
        }
        scf.yield %w_4#3, %w_4#4, %w_4#0, %w_4#1, %w_4#2 : i64, i64, i64, i64, i64
      } else {
        scf.yield %if_4#4, %anchor_2, %if_4#0, %if_4#6, %if_4#7 : i64, i64, i64, i64, i64
      }
      scf.yield %if_4#5, %if_17#0, %if_17#3, %if_17#4, %if_17#1 : i1, i64, i64, i64, i64
    }
    func.call @finish_reps(%cc, %w_1#3, %w_1#2, %if_2#0, %if_1#0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return %w_1#4 : i64
  }

  // ZSTD_insertBt1: insert index ip into the binary tree; returns how many
  // positions may be skipped (long repetitions).
  func.func private @bt_insert1(%cc: !llvm.ptr, %ip: i64, %iend: i64, %target: i64, %mls: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %true = arith.constant true
    %c384 = arith.constant 384 : i64
    %c192 = arith.constant 192 : i64
    %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %htab_1 = layout.load %cc, @zstd_cctx::@hash : !llvm.ptr -> !llvm.ptr
    %bt_1 = layout.load %cc, @zstd_cctx::@chain : !llvm.ptr -> !llvm.ptr
    %t1 = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
    %t2 = arith.subi %t1, %c1 : i64
    %t3 = arith.shli %c1, %t2 : i64
    %btmask_1 = arith.subi %t3, %c1 : i64
    %t4 = arith.addi %btmask_1, %c1 : i64
    %dummy_1 = arith.muli %c2, %t4 : i64
    %t5 = layout.load %cc, @zstd_cctx::@hlog : !llvm.ptr -> i64
    %h_1 = func.call @hash_at(%base_1, %ip, %t5, %mls) : (!llvm.ptr, i64, i64, i64) -> i64
    %mi_1 = func.call @ld32(%htab_1, %h_1) : (!llvm.ptr, i64) -> i64
    %t6 = arith.cmpi sge, %btmask_1, %ip : i64
    %t7 = arith.subi %ip, %btmask_1 : i64
    %btlow_1 = arith.select %t6, %c0, %t7 : i64
    %t8 = arith.andi %ip, %btmask_1 : i64
    %smaller_1 = arith.muli %c2, %t8 : i64
    %larger_1 = arith.addi %smaller_1, %c1 : i64
    %wlow_1 = func.call @low_index(%cc, %target) : (!llvm.ptr, i64) -> i64
    %mend_1 = arith.addi %ip, %c9 : i64
    %t9 = layout.load %cc, @zstd_cctx::@slog : !llvm.ptr -> i64
    %nb_1 = arith.shli %c1, %t9 : i64
    func.call @st32(%htab_1, %h_1, %ip) : (!llvm.ptr, i64, i64) -> ()
    %w_1:9 = scf.while (%best_1 = %c8, %mend_2 = %mend_1, %brk1_1 = %false, %cls_1 = %c0, %cll_1 = %c0, %nb_2 = %nb_1, %smaller_2 = %smaller_1, %mi_2 = %mi_1, %larger_2 = %larger_1) : (i64, i64, i1, i64, i64, i64, i64, i64, i64) -> (i64, i64, i1, i64, i64, i64, i64, i64, i64) {
      %t10 = arith.xori %brk1_1, %true : i1
      %t11 = arith.cmpi sgt, %nb_2, %c0 : i64
      %t12 = arith.cmpi sge, %mi_2, %wlow_1 : i64
      %t13 = arith.andi %t11, %t12 : i1
      %t14 = arith.andi %t10, %t13 : i1
      scf.condition(%t14) %best_1, %mend_2, %brk1_1, %cls_1, %cll_1, %nb_2, %smaller_2, %mi_2, %larger_2 : i64, i64, i1, i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%best_2: i64, %mend_3: i64, %brk1_2: i1, %cls_2: i64, %cll_2: i64, %nb_3: i64, %smaller_3: i64, %mi_3: i64, %larger_3: i64):
      %t15 = arith.andi %mi_3, %btmask_1 : i64
      %nxt_1 = arith.muli %c2, %t15 : i64
      %ml_1 = arith.minsi %cls_2, %cll_2 : i64
      %t16 = arith.addi %ip, %ml_1 : i64
      %t17 = arith.addi %mi_3, %ml_1 : i64
      %t18 = func.call @zcount(%base_1, %t16, %t17, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
      %ml_2 = arith.addi %ml_1, %t18 : i64
      %t19 = arith.cmpi sgt, %ml_2, %best_2 : i64
      %if_1:2 = scf.if %t19 -> (i64, i64) {
        %t20 = arith.subi %mend_3, %mi_3 : i64
        %t21 = arith.cmpi sgt, %ml_2, %t20 : i64
        %mend_4 = scf.if %t21 -> (i64) {
          %mend_5 = arith.addi %mi_3, %ml_2 : i64
          scf.yield %mend_5 : i64
        } else {
          scf.yield %mend_3 : i64
        }
        scf.yield %ml_2, %mend_4 : i64, i64
      } else {
        scf.yield %best_2, %mend_3 : i64, i64
      }
      %t22 = arith.addi %ip, %ml_2 : i64
      %t23 = arith.cmpi eq, %t22, %iend : i64
      %brk1_3 = scf.if %t23 -> (i1) {
        scf.yield %true : i1
      } else {
        scf.yield %brk1_2 : i1
      }
      %t24 = arith.xori %brk1_3, %true : i1
      %if_2:7 = scf.if %t24 -> (i64, i64, i64, i1, i64, i64, i64) {
        %t25 = arith.addi %mi_3, %ml_2 : i64
        %t26 = func.call @ld8(%base_1, %t25) : (!llvm.ptr, i64) -> i64
        %t27 = arith.addi %ip, %ml_2 : i64
        %t28 = func.call @ld8(%base_1, %t27) : (!llvm.ptr, i64) -> i64
        %t29 = arith.cmpi slt, %t26, %t28 : i64
        %if_3:6 = scf.if %t29 -> (i64, i64, i1, i64, i64, i64) {
          func.call @st32(%bt_1, %smaller_3, %mi_3) : (!llvm.ptr, i64, i64) -> ()
          %t30 = arith.cmpi sle, %mi_3, %btlow_1 : i64
          %if_4:2 = scf.if %t30 -> (i64, i1) {
            scf.yield %dummy_1, %true : i64, i1
          } else {
            scf.yield %smaller_3, %brk1_3 : i64, i1
          }
          %t31 = arith.xori %if_4#1, %true : i1
          %if_5:2 = scf.if %t31 -> (i64, i64) {
            %smaller_4 = arith.addi %nxt_1, %c1 : i64
            %t32 = arith.addi %nxt_1, %c1 : i64
            %mi_4 = func.call @ld32(%bt_1, %t32) : (!llvm.ptr, i64) -> i64
            scf.yield %smaller_4, %mi_4 : i64, i64
          } else {
            scf.yield %if_4#0, %mi_3 : i64, i64
          }
          scf.yield %ml_2, %if_5#0, %if_4#1, %if_5#1, %cll_2, %larger_3 : i64, i64, i1, i64, i64, i64
        } else {
          func.call @st32(%bt_1, %larger_3, %mi_3) : (!llvm.ptr, i64, i64) -> ()
          %t33 = arith.cmpi sle, %mi_3, %btlow_1 : i64
          %if_6:2 = scf.if %t33 -> (i64, i1) {
            scf.yield %dummy_1, %true : i64, i1
          } else {
            scf.yield %larger_3, %brk1_3 : i64, i1
          }
          %t34 = arith.xori %if_6#1, %true : i1
          %if_7:2 = scf.if %t34 -> (i64, i64) {
            %mi_5 = func.call @ld32(%bt_1, %nxt_1) : (!llvm.ptr, i64) -> i64
            scf.yield %nxt_1, %mi_5 : i64, i64
          } else {
            scf.yield %if_6#0, %mi_3 : i64, i64
          }
          scf.yield %cls_2, %smaller_3, %if_6#1, %if_7#1, %ml_2, %if_7#0 : i64, i64, i1, i64, i64, i64
        }
        %t35 = arith.xori %if_3#2, %true : i1
        %nb_4 = scf.if %t35 -> (i64) {
          %nb_5 = arith.subi %nb_3, %c1 : i64
          scf.yield %nb_5 : i64
        } else {
          scf.yield %nb_3 : i64
        }
        scf.yield %if_3#0, %if_3#4, %if_3#1, %if_3#2, %if_3#3, %if_3#5, %nb_4 : i64, i64, i64, i1, i64, i64, i64
      } else {
        scf.yield %cls_2, %cll_2, %smaller_3, %brk1_3, %mi_3, %larger_3, %nb_3 : i64, i64, i64, i1, i64, i64, i64
      }
      scf.yield %if_1#0, %if_1#1, %if_2#3, %if_2#0, %if_2#1, %if_2#6, %if_2#2, %if_2#4, %if_2#5 : i64, i64, i1, i64, i64, i64, i64, i64, i64
    }
    func.call @st32(%bt_1, %w_1#6, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st32(%bt_1, %w_1#8, %c0) : (!llvm.ptr, i64, i64) -> ()
    %t36 = arith.cmpi sgt, %w_1#0, %c384 : i64
    %positions_1 = scf.if %t36 -> (i64) {
      %t37 = arith.subi %w_1#0, %c384 : i64
      %positions_2 = arith.minsi %c192, %t37 : i64
      scf.yield %positions_2 : i64
    } else {
      scf.yield %c0 : i64
    }
    %t38 = arith.addi %ip, %c8 : i64
    %t39 = arith.subi %w_1#1, %t38 : i64
    %t40 = arith.maxsi %positions_1, %t39 : i64
    return %t40 : i64
  }

  // ZSTD_updateTree_internal: insert every position before ip.
  func.func private @bt_update(%cc: !llvm.ptr, %ip: i64, %iend: i64, %mls: i64) {
    %idx_1 = layout.load %cc, @zstd_cctx::@next : !llvm.ptr -> i64
    %idx_2 = scf.while (%idx_3 = %idx_1) : (i64) -> (i64) {
      %t1 = arith.cmpi slt, %idx_3, %ip : i64
      scf.condition(%t1) %idx_3 : i64
    } do {
    ^bb0(%idx_4: i64):
      %t2 = func.call @bt_insert1(%cc, %idx_4, %iend, %ip, %mls) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %idx_5 = arith.addi %idx_4, %t2 : i64
      scf.yield %idx_5 : i64
    }
    layout.store %ip, %cc, @zstd_cctx::@next : i64, !llvm.ptr
    return
  }

  // ZSTD_readMINMATCH: the first 3 or 4 bytes, for equality tests.
  func.func private @read_mm(%base: !llvm.ptr, %idx: i64, %mm: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %M32 = arith.constant 4294967295 : i64
    %true = arith.constant true
    %t1 = arith.cmpi eq, %mm, %c3 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %t2 = func.call @rd32(%base, %idx) : (!llvm.ptr, i64) -> i64
      %t3 = arith.shli %t2, %c8 : i64
      %rv0_1 = arith.andi %t3, %M32 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t4 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t4 -> (i64, i1) {
      %rv0_2 = func.call @rd32(%base, %idx) : (!llvm.ptr, i64) -> i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_btGetAllMatches (noDict): stores {offBase, length} pairs of strictly
  // increasing length into the match table; returns their count.
  func.func private @bt_get_all(%cc: !llvm.ptr, %ip: i64, %iend: i64, %r0: i64, %r1: i64, %r2: i64, %ll0: i64, %mm: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %OPT_NUM = arith.constant 4096 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c262144 = arith.constant 262144 : i64
    %c8 = arith.constant 8 : i64
    %t1 = layout.load %cc, @zstd_cctx::@next : !llvm.ptr -> i64
    %t2 = arith.cmpi slt, %ip, %t1 : i64
    %if_1:2 = scf.if %t2 -> (i64, i1) {
      scf.yield %c0, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t3 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t3 -> (i64, i1) {
      %t4 = arith.maxsi %mm, %c3 : i64
      %mls_1 = arith.minsi %t4, %c6 : i64
      func.call @bt_update(%cc, %ip, %iend, %mls_1) : (!llvm.ptr, i64, i64, i64) -> ()
      %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
      %htab_1 = layout.load %cc, @zstd_cctx::@hash : !llvm.ptr -> !llvm.ptr
      %bt_1 = layout.load %cc, @zstd_cctx::@chain : !llvm.ptr -> !llvm.ptr
      %mt_1 = layout.load %cc, @zstd_cctx::@matches : !llvm.ptr -> !llvm.ptr
      %t5 = layout.load %cc, @zstd_cctx::@tlen : !llvm.ptr -> i64
      %t6 = arith.subi %OPT_NUM, %c1 : i64
      %suff_1 = arith.minsi %t5, %t6 : i64
      %t7 = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
      %t8 = arith.subi %t7, %c1 : i64
      %t9 = arith.shli %c1, %t8 : i64
      %btmask_1 = arith.subi %t9, %c1 : i64
      %t10 = arith.addi %btmask_1, %c1 : i64
      %dummy_1 = arith.muli %c2, %t10 : i64
      %t11 = layout.load %cc, @zstd_cctx::@hlog : !llvm.ptr -> i64
      %h_1 = func.call @hash_at(%base_1, %ip, %t11, %mls_1) : (!llvm.ptr, i64, i64, i64) -> i64
      %mi_1 = func.call @ld32(%htab_1, %h_1) : (!llvm.ptr, i64) -> i64
      %t12 = arith.cmpi sge, %btmask_1, %ip : i64
      %t13 = arith.subi %ip, %btmask_1 : i64
      %btlow_1 = arith.select %t12, %c0, %t13 : i64
      %wlow_1 = func.call @low_index(%cc, %ip) : (!llvm.ptr, i64) -> i64
      %t14 = arith.cmpi sgt, %wlow_1, %c0 : i64
      %mlow_1 = arith.select %t14, %wlow_1, %c1 : i64
      %t15 = arith.andi %ip, %btmask_1 : i64
      %smaller_1 = arith.muli %c2, %t15 : i64
      %larger_1 = arith.addi %smaller_1, %c1 : i64
      %mend_1 = arith.addi %ip, %c9 : i64
      %t16 = layout.load %cc, @zstd_cctx::@slog : !llvm.ptr -> i64
      %nb_1 = arith.shli %c1, %t16 : i64
      %best_1 = arith.subi %mm, %c1 : i64
      %lim1_1 = arith.addi %c3, %ll0 : i64
      %w_1:5 = scf.while (%best_2 = %best_1, %mnum_1 = %c0, %rv0_1 = %if_1#0, %ret_1 = %if_1#1, %rc_1 = %ll0) : (i64, i64, i64, i1, i64) -> (i64, i64, i64, i1, i64) {
        %t17 = arith.xori %ret_1, %true : i1
        %t18 = arith.cmpi slt, %rc_1, %lim1_1 : i64
        %t19 = arith.andi %t17, %t18 : i1
        scf.condition(%t19) %best_2, %mnum_1, %rv0_1, %ret_1, %rc_1 : i64, i64, i64, i1, i64
      } do {
      ^bb0(%best_3: i64, %mnum_2: i64, %rv0_2: i64, %ret_2: i1, %rc_2: i64):
        %t20 = arith.cmpi eq, %rc_2, %c3 : i64
        %t21 = arith.subi %r0, %c1 : i64
        %t22 = arith.cmpi eq, %rc_2, %c0 : i64
        %t23 = arith.cmpi eq, %rc_2, %c1 : i64
        %t24 = arith.select %t23, %r1, %r2 : i64
        %t25 = arith.select %t22, %r0, %t24 : i64
        %roff_1 = arith.select %t20, %t21, %t25 : i64
        %t26 = arith.cmpi sge, %roff_1, %c1 : i64
        %t27 = arith.subi %ip, %c1 : i64
        %t28 = arith.cmpi sle, %roff_1, %t27 : i64
        %t29 = arith.andi %t26, %t28 : i1
        %t30 = arith.subi %ip, %roff_1 : i64
        %t31 = arith.cmpi sge, %t30, %wlow_1 : i64
        %t32 = arith.andi %t29, %t31 : i1
        %rlen_1 = scf.if %t32 -> (i64) {
          %t33 = func.call @read_mm(%base_1, %ip, %mm) : (!llvm.ptr, i64, i64) -> i64
          %t34 = arith.subi %ip, %roff_1 : i64
          %t35 = func.call @read_mm(%base_1, %t34, %mm) : (!llvm.ptr, i64, i64) -> i64
          %t36 = arith.cmpi eq, %t33, %t35 : i64
          %rlen_2 = scf.if %t36 -> (i64) {
            %t37 = arith.addi %ip, %mm : i64
            %t38 = arith.addi %ip, %mm : i64
            %t39 = arith.subi %t38, %roff_1 : i64
            %t40 = func.call @zcount(%base_1, %t37, %t39, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
            %rlen_3 = arith.addi %t40, %mm : i64
            scf.yield %rlen_3 : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %rlen_2 : i64
        } else {
          scf.yield %c0 : i64
        }
        %t41 = arith.cmpi sgt, %rlen_1, %best_3 : i64
        %if_3:4 = scf.if %t41 -> (i64, i64, i64, i1) {
          %t42 = arith.muli %c2, %mnum_2 : i64
          %t43 = arith.subi %rc_2, %ll0 : i64
          %t44 = arith.addi %t43, %c1 : i64
          func.call @st32(%mt_1, %t42, %t44) : (!llvm.ptr, i64, i64) -> ()
          %t45 = arith.muli %c2, %mnum_2 : i64
          %t46 = arith.addi %t45, %c1 : i64
          func.call @st32(%mt_1, %t46, %rlen_1) : (!llvm.ptr, i64, i64) -> ()
          %mnum_3 = arith.addi %mnum_2, %c1 : i64
          %t47 = arith.cmpi sgt, %rlen_1, %suff_1 : i64
          %t48 = arith.addi %ip, %rlen_1 : i64
          %t49 = arith.cmpi eq, %t48, %iend : i64
          %t50 = arith.ori %t47, %t49 : i1
          %if_4:2 = scf.if %t50 -> (i64, i1) {
            scf.yield %mnum_3, %true : i64, i1
          } else {
            scf.yield %rv0_2, %ret_2 : i64, i1
          }
          scf.yield %rlen_1, %mnum_3, %if_4#0, %if_4#1 : i64, i64, i64, i1
        } else {
          scf.yield %best_3, %mnum_2, %rv0_2, %ret_2 : i64, i64, i64, i1
        }
        %rc_3 = arith.addi %rc_2, %c1 : i64
        scf.yield %if_3#0, %if_3#1, %if_3#2, %if_3#3, %rc_3 : i64, i64, i64, i1, i64
      }
      %t51 = arith.xori %w_1#3, %true : i1
      %if_5:11 = scf.if %t51 -> (i64, i64, i64, i1, i64, i64, i64, i64, i64, i64, i64) {
        %t52 = arith.cmpi eq, %mls_1, %c3 : i64
        %t53 = arith.cmpi slt, %w_1#0, %c3 : i64
        %t54 = arith.andi %t52, %t53 : i1
        %if_6:4 = scf.if %t54 -> (i64, i64, i64, i1) {
          %h3tab_1 = layout.load %cc, @zstd_cctx::@hash3 : !llvm.ptr -> !llvm.ptr
          %hlog3_1 = layout.load %cc, @zstd_cctx::@hlog3 : !llvm.ptr -> i64
          %idx_1 = layout.load %cc, @zstd_cctx::@next3 : !llvm.ptr -> i64
          %idx_2 = scf.while (%idx_3 = %idx_1) : (i64) -> (i64) {
            %t55 = arith.cmpi slt, %idx_3, %ip : i64
            scf.condition(%t55) %idx_3 : i64
          } do {
          ^bb0(%idx_4: i64):
            %t56 = func.call @hash3_at(%base_1, %idx_4, %hlog3_1) : (!llvm.ptr, i64, i64) -> i64
            func.call @st32(%h3tab_1, %t56, %idx_4) : (!llvm.ptr, i64, i64) -> ()
            %idx_5 = arith.addi %idx_4, %c1 : i64
            scf.yield %idx_5 : i64
          }
          layout.store %ip, %cc, @zstd_cctx::@next3 : i64, !llvm.ptr
          %t57 = func.call @hash3_at(%base_1, %ip, %hlog3_1) : (!llvm.ptr, i64, i64) -> i64
          %mi3_1 = func.call @ld32(%h3tab_1, %t57) : (!llvm.ptr, i64) -> i64
          %t58 = arith.cmpi sge, %mi3_1, %mlow_1 : i64
          %t59 = arith.subi %ip, %mi3_1 : i64
          %t60 = arith.cmpi slt, %t59, %c262144 : i64
          %t61 = arith.andi %t58, %t60 : i1
          %if_7:4 = scf.if %t61 -> (i64, i64, i64, i1) {
            %ml3_1 = func.call @zcount(%base_1, %ip, %mi3_1, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
            %t62 = arith.cmpi sge, %ml3_1, %c3 : i64
            %if_8:4 = scf.if %t62 -> (i64, i64, i64, i1) {
              %t63 = arith.subi %ip, %mi3_1 : i64
              %t64 = arith.addi %t63, %c3 : i64
              func.call @st32(%mt_1, %c0, %t64) : (!llvm.ptr, i64, i64) -> ()
              func.call @st32(%mt_1, %c1, %ml3_1) : (!llvm.ptr, i64, i64) -> ()
              %t65 = arith.cmpi sgt, %ml3_1, %suff_1 : i64
              %t66 = arith.addi %ip, %ml3_1 : i64
              %t67 = arith.cmpi eq, %t66, %iend : i64
              %t68 = arith.ori %t65, %t67 : i1
              %if_9:2 = scf.if %t68 -> (i64, i1) {
                %t69 = arith.addi %ip, %c1 : i64
                layout.store %t69, %cc, @zstd_cctx::@next : i64, !llvm.ptr
                scf.yield %c1, %true : i64, i1
              } else {
                scf.yield %w_1#2, %w_1#3 : i64, i1
              }
              scf.yield %ml3_1, %c1, %if_9#0, %if_9#1 : i64, i64, i64, i1
            } else {
              scf.yield %w_1#0, %w_1#1, %w_1#2, %w_1#3 : i64, i64, i64, i1
            }
            scf.yield %if_8#0, %if_8#1, %if_8#2, %if_8#3 : i64, i64, i64, i1
          } else {
            scf.yield %w_1#0, %w_1#1, %w_1#2, %w_1#3 : i64, i64, i64, i1
          }
          scf.yield %if_7#0, %if_7#1, %if_7#2, %if_7#3 : i64, i64, i64, i1
        } else {
          scf.yield %w_1#0, %w_1#1, %w_1#2, %w_1#3 : i64, i64, i64, i1
        }
        %t70 = arith.xori %if_6#3, %true : i1
        %if_10:11 = scf.if %t70 -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1) {
          func.call @st32(%htab_1, %h_1, %ip) : (!llvm.ptr, i64, i64) -> ()
          %w_2:10 = scf.while (%best_4 = %if_6#0, %mnum_4 = %if_6#1, %mend_2 = %mend_1, %brk3_1 = %false, %cls_1 = %c0, %cll_1 = %c0, %nb_2 = %nb_1, %smaller_2 = %smaller_1, %mi_2 = %mi_1, %larger_2 = %larger_1) : (i64, i64, i64, i1, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i1, i64, i64, i64, i64, i64, i64) {
            %t71 = arith.xori %brk3_1, %true : i1
            %t72 = arith.cmpi sgt, %nb_2, %c0 : i64
            %t73 = arith.cmpi sge, %mi_2, %mlow_1 : i64
            %t74 = arith.andi %t72, %t73 : i1
            %t75 = arith.andi %t71, %t74 : i1
            scf.condition(%t75) %best_4, %mnum_4, %mend_2, %brk3_1, %cls_1, %cll_1, %nb_2, %smaller_2, %mi_2, %larger_2 : i64, i64, i64, i1, i64, i64, i64, i64, i64, i64
          } do {
          ^bb0(%best_5: i64, %mnum_5: i64, %mend_3: i64, %brk3_2: i1, %cls_2: i64, %cll_2: i64, %nb_3: i64, %smaller_3: i64, %mi_3: i64, %larger_3: i64):
            %t76 = arith.andi %mi_3, %btmask_1 : i64
            %nxt_1 = arith.muli %c2, %t76 : i64
            %ml_1 = arith.minsi %cls_2, %cll_2 : i64
            %t77 = arith.addi %ip, %ml_1 : i64
            %t78 = arith.addi %mi_3, %ml_1 : i64
            %t79 = func.call @zcount(%base_1, %t77, %t78, %iend) : (!llvm.ptr, i64, i64, i64) -> i64
            %ml_2 = arith.addi %ml_1, %t79 : i64
            %t80 = arith.cmpi sgt, %ml_2, %best_5 : i64
            %if_11:4 = scf.if %t80 -> (i64, i64, i64, i1) {
              %t81 = arith.subi %mend_3, %mi_3 : i64
              %t82 = arith.cmpi sgt, %ml_2, %t81 : i64
              %mend_4 = scf.if %t82 -> (i64) {
                %mend_5 = arith.addi %mi_3, %ml_2 : i64
                scf.yield %mend_5 : i64
              } else {
                scf.yield %mend_3 : i64
              }
              %t83 = arith.muli %c2, %mnum_5 : i64
              %t84 = arith.subi %ip, %mi_3 : i64
              %t85 = arith.addi %t84, %c3 : i64
              func.call @st32(%mt_1, %t83, %t85) : (!llvm.ptr, i64, i64) -> ()
              %t86 = arith.muli %c2, %mnum_5 : i64
              %t87 = arith.addi %t86, %c1 : i64
              func.call @st32(%mt_1, %t87, %ml_2) : (!llvm.ptr, i64, i64) -> ()
              %mnum_6 = arith.addi %mnum_5, %c1 : i64
              %t88 = arith.cmpi sgt, %ml_2, %OPT_NUM : i64
              %t89 = arith.addi %ip, %ml_2 : i64
              %t90 = arith.cmpi eq, %t89, %iend : i64
              %t91 = arith.ori %t88, %t90 : i1
              %stop_1 = scf.if %t91 -> (i1) {
                scf.yield %true : i1
              } else {
                scf.yield %false : i1
              }
              scf.yield %mend_4, %ml_2, %mnum_6, %stop_1 : i64, i64, i64, i1
            } else {
              scf.yield %mend_3, %best_5, %mnum_5, %false : i64, i64, i64, i1
            }
            %brk3_3 = scf.if %if_11#3 -> (i1) {
              scf.yield %true : i1
            } else {
              scf.yield %brk3_2 : i1
            }
            %t92 = arith.xori %brk3_3, %true : i1
            %if_12:7 = scf.if %t92 -> (i64, i64, i64, i1, i64, i64, i64) {
              %t93 = arith.addi %mi_3, %ml_2 : i64
              %t94 = func.call @ld8(%base_1, %t93) : (!llvm.ptr, i64) -> i64
              %t95 = arith.addi %ip, %ml_2 : i64
              %t96 = func.call @ld8(%base_1, %t95) : (!llvm.ptr, i64) -> i64
              %t97 = arith.cmpi slt, %t94, %t96 : i64
              %if_13:6 = scf.if %t97 -> (i64, i64, i1, i64, i64, i64) {
                func.call @st32(%bt_1, %smaller_3, %mi_3) : (!llvm.ptr, i64, i64) -> ()
                %t98 = arith.cmpi sle, %mi_3, %btlow_1 : i64
                %if_14:2 = scf.if %t98 -> (i64, i1) {
                  scf.yield %dummy_1, %true : i64, i1
                } else {
                  scf.yield %smaller_3, %brk3_3 : i64, i1
                }
                %t99 = arith.xori %if_14#1, %true : i1
                %if_15:2 = scf.if %t99 -> (i64, i64) {
                  %smaller_4 = arith.addi %nxt_1, %c1 : i64
                  %t100 = arith.addi %nxt_1, %c1 : i64
                  %mi_4 = func.call @ld32(%bt_1, %t100) : (!llvm.ptr, i64) -> i64
                  scf.yield %smaller_4, %mi_4 : i64, i64
                } else {
                  scf.yield %if_14#0, %mi_3 : i64, i64
                }
                scf.yield %ml_2, %if_15#0, %if_14#1, %if_15#1, %cll_2, %larger_3 : i64, i64, i1, i64, i64, i64
              } else {
                func.call @st32(%bt_1, %larger_3, %mi_3) : (!llvm.ptr, i64, i64) -> ()
                %t101 = arith.cmpi sle, %mi_3, %btlow_1 : i64
                %if_16:2 = scf.if %t101 -> (i64, i1) {
                  scf.yield %dummy_1, %true : i64, i1
                } else {
                  scf.yield %larger_3, %brk3_3 : i64, i1
                }
                %t102 = arith.xori %if_16#1, %true : i1
                %if_17:2 = scf.if %t102 -> (i64, i64) {
                  %mi_5 = func.call @ld32(%bt_1, %nxt_1) : (!llvm.ptr, i64) -> i64
                  scf.yield %nxt_1, %mi_5 : i64, i64
                } else {
                  scf.yield %if_16#0, %mi_3 : i64, i64
                }
                scf.yield %cls_2, %smaller_3, %if_16#1, %if_17#1, %ml_2, %if_17#0 : i64, i64, i1, i64, i64, i64
              }
              %t103 = arith.xori %if_13#2, %true : i1
              %nb_4 = scf.if %t103 -> (i64) {
                %nb_5 = arith.subi %nb_3, %c1 : i64
                scf.yield %nb_5 : i64
              } else {
                scf.yield %nb_3 : i64
              }
              scf.yield %if_13#0, %if_13#4, %if_13#1, %if_13#2, %if_13#3, %if_13#5, %nb_4 : i64, i64, i64, i1, i64, i64, i64
            } else {
              scf.yield %cls_2, %cll_2, %smaller_3, %brk3_3, %mi_3, %larger_3, %nb_3 : i64, i64, i64, i1, i64, i64, i64
            }
            scf.yield %if_11#1, %if_11#2, %if_11#0, %if_12#3, %if_12#0, %if_12#1, %if_12#6, %if_12#2, %if_12#4, %if_12#5 : i64, i64, i64, i1, i64, i64, i64, i64, i64, i64
          }
          func.call @st32(%bt_1, %w_2#7, %c0) : (!llvm.ptr, i64, i64) -> ()
          func.call @st32(%bt_1, %w_2#9, %c0) : (!llvm.ptr, i64, i64) -> ()
          %t104 = arith.subi %w_2#2, %c8 : i64
          layout.store %t104, %cc, @zstd_cctx::@next : i64, !llvm.ptr
          scf.yield %w_2#0, %w_2#1, %w_2#2, %w_2#4, %w_2#5, %w_2#6, %w_2#7, %w_2#8, %w_2#9, %w_2#1, %true : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1
        } else {
          scf.yield %if_6#0, %if_6#1, %mend_1, %c0, %c0, %nb_1, %smaller_1, %mi_1, %larger_1, %if_6#2, %if_6#3 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1
        }
        scf.yield %if_10#0, %if_10#1, %if_10#9, %if_10#10, %if_10#2, %if_10#3, %if_10#4, %if_10#5, %if_10#6, %if_10#7, %if_10#8 : i64, i64, i64, i1, i64, i64, i64, i64, i64, i64, i64
      } else {
        scf.yield %w_1#0, %w_1#1, %w_1#2, %w_1#3, %mend_1, %c0, %c0, %nb_1, %smaller_1, %mi_1, %larger_1 : i64, i64, i64, i1, i64, i64, i64, i64, i64, i64, i64
      }
      scf.yield %if_5#2, %if_5#3 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // WEIGHT: ZSTD_bitWeight (btopt) or ZSTD_fracWeight (btultra), 1/256 bits.
  func.func private @weight(%stat: i64, %olevel: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %c8 = arith.constant 8 : i64
    %s_1 = arith.addi %stat, %c1 : i64
    %hb_1 = func.call @highbit(%s_1) : (i64) -> i64
    %t1 = arith.cmpi eq, %olevel, %c0 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %rv0_1 = arith.muli %hb_1, %c256 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %t3 = arith.muli %hb_1, %c256 : i64
      %t4 = arith.shli %s_1, %c8 : i64
      %t5 = arith.shrui %t4, %hb_1 : i64
      %rv0_2 = arith.addi %t3, %t5 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_rawLiteralsCost of one literal byte c.
  func.func private @lit_price(%cc: !llvm.ptr, %c: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %S_LIT = arith.constant 0 : i64
    %t1 = layout.load %cc, @zstd_cctx::@predef : !llvm.ptr -> i64
    %t2 = arith.cmpi ne, %t1, %c0 : i64
    %if_1:2 = scf.if %t2 -> (i64, i1) {
      %rv0_1 = arith.muli %c6, %c256 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t3 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t3 -> (i64, i1) {
      %bp_1 = layout.load %cc, @zstd_cctx::@litbp : !llvm.ptr -> i64
      %t4 = layout.load %cc, @zstd_cctx::@stats : !llvm.ptr -> !llvm.ptr
      %t5 = arith.addi %S_LIT, %c : i64
      %t6 = func.call @ld32(%t4, %t5) : (!llvm.ptr, i64) -> i64
      %t7 = layout.load %cc, @zstd_cctx::@optlevel : !llvm.ptr -> i64
      %p_1 = func.call @weight(%t6, %t7) : (i64, i64) -> i64
      %t8 = arith.subi %bp_1, %c256 : i64
      %p_2 = arith.minsi %p_1, %t8 : i64
      %rv0_2 = arith.subi %bp_1, %p_2 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_litLengthPrice.
  func.func private @ll_price(%cc: !llvm.ptr, %ll: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %BLOCK_MAX = arith.constant 131072 : i64
    %c256 = arith.constant 256 : i64
    %c1 = arith.constant 1 : i64
    %LL_BITS_addr = llvm.mlir.addressof @LL_BITS : !llvm.ptr
    %S_LL = arith.constant 256 : i64
    %olevel_1 = layout.load %cc, @zstd_cctx::@optlevel : !llvm.ptr -> i64
    %t1 = layout.load %cc, @zstd_cctx::@predef : !llvm.ptr -> i64
    %t2 = arith.cmpi ne, %t1, %c0 : i64
    %if_1:2 = scf.if %t2 -> (i64, i1) {
      %rv0_1 = func.call @weight(%ll, %olevel_1) : (i64, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t3 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t3 -> (i64, i1) {
      %t4 = arith.cmpi eq, %ll, %BLOCK_MAX : i64
      %if_3:2 = scf.if %t4 -> (i64, i64) {
        %l_1 = arith.subi %BLOCK_MAX, %c1 : i64
        scf.yield %c256, %l_1 : i64, i64
      } else {
        scf.yield %c0, %ll : i64, i64
      }
      %code_1 = func.call @ll_code(%if_3#1) : (i64) -> i64
      %t5 = func.call @ld8(%LL_BITS_addr, %code_1) : (!llvm.ptr, i64) -> i64
      %t6 = arith.muli %t5, %c256 : i64
      %t7 = arith.addi %if_3#0, %t6 : i64
      %t8 = layout.load %cc, @zstd_cctx::@llbp : !llvm.ptr -> i64
      %t9 = arith.addi %t7, %t8 : i64
      %t10 = layout.load %cc, @zstd_cctx::@stats : !llvm.ptr -> !llvm.ptr
      %t11 = arith.addi %S_LL, %code_1 : i64
      %t12 = func.call @ld32(%t10, %t11) : (!llvm.ptr, i64) -> i64
      %t13 = func.call @weight(%t12, %olevel_1) : (i64, i64) -> i64
      %rv0_2 = arith.subi %t9, %t13 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_getMatchPrice of the {offBase, match length} part of a sequence.
  func.func private @match_price(%cc: !llvm.ptr, %obase: i64, %mlen: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %S_OF = arith.constant 345 : i64
    %c2 = arith.constant 2 : i64
    %c20 = arith.constant 20 : i64
    %c19 = arith.constant 19 : i64
    %ML_BITS_addr = llvm.mlir.addressof @ML_BITS : !llvm.ptr
    %S_ML = arith.constant 292 : i64
    %c51 = arith.constant 51 : i64
    %olevel_1 = layout.load %cc, @zstd_cctx::@optlevel : !llvm.ptr -> i64
    %ocode_1 = func.call @highbit(%obase) : (i64) -> i64
    %mlb_1 = arith.subi %mlen, %c3 : i64
    %t1 = layout.load %cc, @zstd_cctx::@predef : !llvm.ptr -> i64
    %t2 = arith.cmpi ne, %t1, %c0 : i64
    %if_1:2 = scf.if %t2 -> (i64, i1) {
      %t3 = func.call @weight(%mlb_1, %olevel_1) : (i64, i64) -> i64
      %t4 = arith.addi %c16, %ocode_1 : i64
      %t5 = arith.muli %t4, %c256 : i64
      %rv0_1 = arith.addi %t3, %t5 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t6 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t6 -> (i64, i1) {
      %stats_1 = layout.load %cc, @zstd_cctx::@stats : !llvm.ptr -> !llvm.ptr
      %t7 = arith.muli %ocode_1, %c256 : i64
      %t8 = layout.load %cc, @zstd_cctx::@ofbp : !llvm.ptr -> i64
      %t9 = arith.addi %t7, %t8 : i64
      %t10 = arith.addi %S_OF, %ocode_1 : i64
      %t11 = func.call @ld32(%stats_1, %t10) : (!llvm.ptr, i64) -> i64
      %t12 = func.call @weight(%t11, %olevel_1) : (i64, i64) -> i64
      %price_1 = arith.subi %t9, %t12 : i64
      %t13 = arith.cmpi slt, %olevel_1, %c2 : i64
      %t14 = arith.cmpi sge, %ocode_1, %c20 : i64
      %t15 = arith.andi %t13, %t14 : i1
      %price_2 = scf.if %t15 -> (i64) {
        %t16 = arith.subi %ocode_1, %c19 : i64
        %t17 = arith.muli %t16, %c2 : i64
        %t18 = arith.muli %t17, %c256 : i64
        %price_3 = arith.addi %price_1, %t18 : i64
        scf.yield %price_3 : i64
      } else {
        scf.yield %price_1 : i64
      }
      %mc_1 = func.call @ml_code(%mlb_1) : (i64) -> i64
      %t19 = func.call @ld8(%ML_BITS_addr, %mc_1) : (!llvm.ptr, i64) -> i64
      %t20 = arith.muli %t19, %c256 : i64
      %t21 = layout.load %cc, @zstd_cctx::@mlbp : !llvm.ptr -> i64
      %t22 = arith.addi %t20, %t21 : i64
      %t23 = arith.addi %S_ML, %mc_1 : i64
      %t24 = func.call @ld32(%stats_1, %t23) : (!llvm.ptr, i64) -> i64
      %t25 = func.call @weight(%t24, %olevel_1) : (i64, i64) -> i64
      %t26 = arith.subi %t22, %t25 : i64
      %price_4 = arith.addi %price_2, %t26 : i64
      %rv0_2 = arith.addi %price_4, %c51 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_setBasePrices.
  func.func private @set_base_prices(%cc: !llvm.ptr) {
    %olevel_1 = layout.load %cc, @zstd_cctx::@optlevel : !llvm.ptr -> i64
    %t1 = layout.load %cc, @zstd_cctx::@litsum : !llvm.ptr -> i64
    %t2 = func.call @weight(%t1, %olevel_1) : (i64, i64) -> i64
    layout.store %t2, %cc, @zstd_cctx::@litbp : i64, !llvm.ptr
    %t3 = layout.load %cc, @zstd_cctx::@llsum : !llvm.ptr -> i64
    %t4 = func.call @weight(%t3, %olevel_1) : (i64, i64) -> i64
    layout.store %t4, %cc, @zstd_cctx::@llbp : i64, !llvm.ptr
    %t5 = layout.load %cc, @zstd_cctx::@mlsum : !llvm.ptr -> i64
    %t6 = func.call @weight(%t5, %olevel_1) : (i64, i64) -> i64
    layout.store %t6, %cc, @zstd_cctx::@mlbp : i64, !llvm.ptr
    %t7 = layout.load %cc, @zstd_cctx::@ofsum : !llvm.ptr -> i64
    %t8 = func.call @weight(%t7, %olevel_1) : (i64, i64) -> i64
    layout.store %t8, %cc, @zstd_cctx::@ofbp : i64, !llvm.ptr
    return
  }

  // ZSTD_downscaleStats over tab[first..last].
  func.func private @downscale(%tab: !llvm.ptr, %first: i64, %last: i64, %shift: i64, %base1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t1 = arith.addi %last, %c1 : i64
    %total_1 = scf.for %s_1 = %first to %t1 step %c1 iter_args(%total_2 = %c0) -> (i64) : i64 {
      %v_1 = func.call @ld32(%tab, %s_1) : (!llvm.ptr, i64) -> i64
      %t2 = arith.cmpi ne, %base1, %c0 : i64
      %t3 = arith.cmpi sgt, %v_1, %c0 : i64
      %t4 = arith.extui %t3 : i1 to i64
      %t5 = arith.select %t2, %c1, %t4 : i64
      %t6 = arith.shrui %v_1, %shift : i64
      %nv_1 = arith.addi %t5, %t6 : i64
      func.call @st32(%tab, %s_1, %nv_1) : (!llvm.ptr, i64, i64) -> ()
      %total_3 = arith.addi %total_2, %nv_1 : i64
      scf.yield %total_3 : i64
    }
    return %total_1 : i64
  }

  // ZSTD_scaleStats: downscale when the sum exceeds 2^logt.
  func.func private @scale_stats(%tab: !llvm.ptr, %first: i64, %last: i64, %logt: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %t1 = arith.addi %last, %c1 : i64
    %total_1 = scf.for %s_1 = %first to %t1 step %c1 iter_args(%total_2 = %c0) -> (i64) : i64 {
      %t2 = func.call @ld32(%tab, %s_1) : (!llvm.ptr, i64) -> i64
      %total_3 = arith.addi %total_2, %t2 : i64
      scf.yield %total_3 : i64
    }
    %factor_1 = arith.shrui %total_1, %logt : i64
    %t3 = arith.cmpi sle, %factor_1, %c1 : i64
    %if_1:2 = scf.if %t3 -> (i64, i1) {
      scf.yield %total_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t4 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t4 -> (i64, i1) {
      %t5 = func.call @highbit(%factor_1) : (i64) -> i64
      %rv0_1 = func.call @downscale(%tab, %first, %last, %t5, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_rescaleFreqs: initial statistics on the first block (literal
  // histogram, baseline code frequencies), scaled-down history afterwards.
  func.func private @rescale_freqs(%cc: !llvm.ptr, %start: i64, %size: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %S_LIT = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %c36 = arith.constant 36 : i64
    %BASE_LL_FREQ_addr = llvm.mlir.addressof @BASE_LL_FREQ : !llvm.ptr
    %S_LL = arith.constant 256 : i64
    %c53 = arith.constant 53 : i64
    %S_ML = arith.constant 292 : i64
    %c32 = arith.constant 32 : i64
    %BASE_OF_FREQ_addr = llvm.mlir.addressof @BASE_OF_FREQ : !llvm.ptr
    %S_OF = arith.constant 345 : i64
    %c12 = arith.constant 12 : i64
    %c35 = arith.constant 35 : i64
    %c11 = arith.constant 11 : i64
    %c52 = arith.constant 52 : i64
    %c31 = arith.constant 31 : i64
    %stats_1 = layout.load %cc, @zstd_cctx::@stats : !llvm.ptr -> !llvm.ptr
    layout.store %c0, %cc, @zstd_cctx::@predef : i64, !llvm.ptr
    %t1 = layout.load %cc, @zstd_cctx::@llsum : !llvm.ptr -> i64
    %t2 = arith.cmpi eq, %t1, %c0 : i64
    scf.if %t2 {
      %t3 = arith.cmpi sle, %size, %c8 : i64
      scf.if %t3 {
        layout.store %c1, %cc, @zstd_cctx::@predef : i64, !llvm.ptr
      }
      %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
      scf.for %s_1 = %c0 to %c256 step %c1 : i64 {
        %t4 = arith.addi %S_LIT, %s_1 : i64
        func.call @st32(%stats_1, %t4, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %t5 = arith.addi %start, %size : i64
      scf.for %i_1 = %start to %t5 step %c1 : i64 {
        %c_1 = func.call @ld8(%base_1, %i_1) : (!llvm.ptr, i64) -> i64
        %t6 = arith.addi %S_LIT, %c_1 : i64
        %t7 = arith.addi %S_LIT, %c_1 : i64
        %t8 = func.call @ld32(%stats_1, %t7) : (!llvm.ptr, i64) -> i64
        %t9 = arith.addi %t8, %c1 : i64
        func.call @st32(%stats_1, %t6, %t9) : (!llvm.ptr, i64, i64) -> ()
      }
      %t10 = arith.addi %S_LIT, %c255 : i64
      %t11 = func.call @downscale(%stats_1, %S_LIT, %t10, %c8, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      layout.store %t11, %cc, @zstd_cctx::@litsum : i64, !llvm.ptr
      %total_1 = scf.for %s_2 = %c0 to %c36 step %c1 iter_args(%total_2 = %c0) -> (i64) : i64 {
        %v_1 = func.call @ld8(%BASE_LL_FREQ_addr, %s_2) : (!llvm.ptr, i64) -> i64
        %t12 = arith.addi %S_LL, %s_2 : i64
        func.call @st32(%stats_1, %t12, %v_1) : (!llvm.ptr, i64, i64) -> ()
        %total_3 = arith.addi %total_2, %v_1 : i64
        scf.yield %total_3 : i64
      }
      layout.store %total_1, %cc, @zstd_cctx::@llsum : i64, !llvm.ptr
      scf.for %s_3 = %c0 to %c53 step %c1 : i64 {
        %t13 = arith.addi %S_ML, %s_3 : i64
        func.call @st32(%stats_1, %t13, %c1) : (!llvm.ptr, i64, i64) -> ()
      }
      layout.store %c53, %cc, @zstd_cctx::@mlsum : i64, !llvm.ptr
      %total_4 = scf.for %s_4 = %c0 to %c32 step %c1 iter_args(%total_5 = %c0) -> (i64) : i64 {
        %v_2 = func.call @ld8(%BASE_OF_FREQ_addr, %s_4) : (!llvm.ptr, i64) -> i64
        %t14 = arith.addi %S_OF, %s_4 : i64
        func.call @st32(%stats_1, %t14, %v_2) : (!llvm.ptr, i64, i64) -> ()
        %total_6 = arith.addi %total_5, %v_2 : i64
        scf.yield %total_6 : i64
      }
      layout.store %total_4, %cc, @zstd_cctx::@ofsum : i64, !llvm.ptr
    } else {
      %t15 = arith.addi %S_LIT, %c255 : i64
      %t16 = func.call @scale_stats(%stats_1, %S_LIT, %t15, %c12) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %t16, %cc, @zstd_cctx::@litsum : i64, !llvm.ptr
      %t17 = arith.addi %S_LL, %c35 : i64
      %t18 = func.call @scale_stats(%stats_1, %S_LL, %t17, %c11) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %t18, %cc, @zstd_cctx::@llsum : i64, !llvm.ptr
      %t19 = arith.addi %S_ML, %c52 : i64
      %t20 = func.call @scale_stats(%stats_1, %S_ML, %t19, %c11) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %t20, %cc, @zstd_cctx::@mlsum : i64, !llvm.ptr
      %t21 = arith.addi %S_OF, %c31 : i64
      %t22 = func.call @scale_stats(%stats_1, %S_OF, %t21, %c11) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %t22, %cc, @zstd_cctx::@ofsum : i64, !llvm.ptr
    }
    func.call @set_base_prices(%cc) : (!llvm.ptr) -> ()
    return
  }

  // ZSTD_updateStats.
  func.func private @update_stats(%cc: !llvm.ptr, %anchor: i64, %litlen: i64, %obase: i64, %mlen: i64) {
    %c1 = arith.constant 1 : i64
    %S_LIT = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %S_LL = arith.constant 256 : i64
    %S_OF = arith.constant 345 : i64
    %c3 = arith.constant 3 : i64
    %S_ML = arith.constant 292 : i64
    %stats_1 = layout.load %cc, @zstd_cctx::@stats : !llvm.ptr -> !llvm.ptr
    %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %t1 = arith.addi %anchor, %litlen : i64
    scf.for %i_1 = %anchor to %t1 step %c1 : i64 {
      %c_1 = func.call @ld8(%base_1, %i_1) : (!llvm.ptr, i64) -> i64
      %t2 = arith.addi %S_LIT, %c_1 : i64
      %t3 = arith.addi %S_LIT, %c_1 : i64
      %t4 = func.call @ld32(%stats_1, %t3) : (!llvm.ptr, i64) -> i64
      %t5 = arith.addi %t4, %c2 : i64
      func.call @st32(%stats_1, %t2, %t5) : (!llvm.ptr, i64, i64) -> ()
    }
    %t6 = layout.load %cc, @zstd_cctx::@litsum : !llvm.ptr -> i64
    %t7 = arith.muli %litlen, %c2 : i64
    %t8 = arith.addi %t6, %t7 : i64
    layout.store %t8, %cc, @zstd_cctx::@litsum : i64, !llvm.ptr
    %lc_1 = func.call @ll_code(%litlen) : (i64) -> i64
    %t9 = arith.addi %S_LL, %lc_1 : i64
    %t10 = arith.addi %S_LL, %lc_1 : i64
    %t11 = func.call @ld32(%stats_1, %t10) : (!llvm.ptr, i64) -> i64
    %t12 = arith.addi %t11, %c1 : i64
    func.call @st32(%stats_1, %t9, %t12) : (!llvm.ptr, i64, i64) -> ()
    %t13 = layout.load %cc, @zstd_cctx::@llsum : !llvm.ptr -> i64
    %t14 = arith.addi %t13, %c1 : i64
    layout.store %t14, %cc, @zstd_cctx::@llsum : i64, !llvm.ptr
    %oc_1 = func.call @highbit(%obase) : (i64) -> i64
    %t15 = arith.addi %S_OF, %oc_1 : i64
    %t16 = arith.addi %S_OF, %oc_1 : i64
    %t17 = func.call @ld32(%stats_1, %t16) : (!llvm.ptr, i64) -> i64
    %t18 = arith.addi %t17, %c1 : i64
    func.call @st32(%stats_1, %t15, %t18) : (!llvm.ptr, i64, i64) -> ()
    %t19 = layout.load %cc, @zstd_cctx::@ofsum : !llvm.ptr -> i64
    %t20 = arith.addi %t19, %c1 : i64
    layout.store %t20, %cc, @zstd_cctx::@ofsum : i64, !llvm.ptr
    %t21 = arith.subi %mlen, %c3 : i64
    %mc_1 = func.call @ml_code(%t21) : (i64) -> i64
    %t22 = arith.addi %S_ML, %mc_1 : i64
    %t23 = arith.addi %S_ML, %mc_1 : i64
    %t24 = func.call @ld32(%stats_1, %t23) : (!llvm.ptr, i64) -> i64
    %t25 = arith.addi %t24, %c1 : i64
    func.call @st32(%stats_1, %t22, %t25) : (!llvm.ptr, i64, i64) -> ()
    %t26 = layout.load %cc, @zstd_cctx::@mlsum : !llvm.ptr -> i64
    %t27 = arith.addi %t26, %c1 : i64
    layout.store %t27, %cc, @zstd_cctx::@mlsum : i64, !llvm.ptr
    return
  }

  func.func private @opt_get(%opt: !llvm.ptr, %i: i64, %f: i64) -> i64 {
    %O_WORDS = arith.constant 8 : i64
    %t1 = arith.muli %i, %O_WORDS : i64
    %t2 = arith.addi %t1, %f : i64
    %t3 = func.call @ld32s(%opt, %t2) : (!llvm.ptr, i64) -> i64
    return %t3 : i64
  }

  func.func private @opt_set(%opt: !llvm.ptr, %i: i64, %f: i64, %v: i64) {
    %O_WORDS = arith.constant 8 : i64
    %t1 = arith.muli %i, %O_WORDS : i64
    %t2 = arith.addi %t1, %f : i64
    func.call @st32(%opt, %t2, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // opt[dst] = opt[src].
  func.func private @opt_copy(%opt: !llvm.ptr, %dst: i64, %src: i64) {
    %c0 = arith.constant 0 : i64
    %O_WORDS = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    scf.for %f_1 = %c0 to %O_WORDS step %c1 : i64 {
      %t1 = arith.muli %dst, %O_WORDS : i64
      %t2 = arith.addi %t1, %f_1 : i64
      %t3 = arith.muli %src, %O_WORDS : i64
      %t4 = arith.addi %t3, %f_1 : i64
      %t5 = func.call @ld32(%opt, %t4) : (!llvm.ptr, i64) -> i64
      func.call @st32(%opt, %t2, %t5) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // ZSTD_newRep: store into opt[dst].rep the history after {offBase} applied to {r0, r1, r2}.
  func.func private @new_rep(%opt: !llvm.ptr, %dst: i64, %r0: i64, %r1: i64, %r2: i64, %obase: i64, %ll0: i64) {
    %c3 = arith.constant 3 : i64
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %O_REP = arith.constant 4 : i64
    %t1 = arith.cmpi sgt, %obase, %c3 : i64
    %if_1:3 = scf.if %t1 -> (i64, i64, i64) {
      %n0_1 = arith.subi %obase, %c3 : i64
      scf.yield %r1, %r0, %n0_1 : i64, i64, i64
    } else {
      %t2 = arith.subi %obase, %c1 : i64
      %rc_1 = arith.addi %t2, %ll0 : i64
      %t3 = arith.cmpi sgt, %rc_1, %c0 : i64
      %if_2:3 = scf.if %t3 -> (i64, i64, i64) {
        %t4 = arith.cmpi eq, %rc_1, %c3 : i64
        %t5 = arith.subi %r0, %c1 : i64
        %t6 = arith.cmpi eq, %rc_1, %c1 : i64
        %t7 = arith.select %t6, %r1, %r2 : i64
        %cur_1 = arith.select %t4, %t5, %t7 : i64
        %t8 = arith.cmpi sge, %rc_1, %c2 : i64
        %n2_1 = arith.select %t8, %r1, %r2 : i64
        scf.yield %n2_1, %r0, %cur_1 : i64, i64, i64
      } else {
        scf.yield %r2, %r1, %r0 : i64, i64, i64
      }
      scf.yield %if_2#0, %if_2#1, %if_2#2 : i64, i64, i64
    }
    func.call @opt_set(%opt, %dst, %O_REP, %if_1#2) : (!llvm.ptr, i64, i64, i64) -> ()
    %t9 = arith.addi %O_REP, %c1 : i64
    func.call @opt_set(%opt, %dst, %t9, %if_1#1) : (!llvm.ptr, i64, i64, i64) -> ()
    %t10 = arith.addi %O_REP, %c2 : i64
    func.call @opt_set(%opt, %dst, %t10, %if_1#0) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @new_rep_from(%opt: !llvm.ptr, %dst: i64, %src: i64, %obase: i64, %ll0: i64) {
    %O_REP = arith.constant 4 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t1 = func.call @opt_get(%opt, %src, %O_REP) : (!llvm.ptr, i64, i64) -> i64
    %t2 = arith.addi %O_REP, %c1 : i64
    %t3 = func.call @opt_get(%opt, %src, %t2) : (!llvm.ptr, i64, i64) -> i64
    %t4 = arith.addi %O_REP, %c2 : i64
    %t5 = func.call @opt_get(%opt, %src, %t4) : (!llvm.ptr, i64, i64) -> i64
    func.call @new_rep(%opt, %dst, %t1, %t3, %t5, %obase, %ll0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  // Store one parsed sequence: resolve offBase against the running history
  // (ZSTD_updateRep) and append it with its literals.
  func.func private @opt_store(%cc: !llvm.ptr, %anchor: i64, %llen: i64, %obase: i64, %mlen: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %r0_1 = layout.load %cc, @zstd_cctx::@rep[%c0] : !llvm.ptr -> i64
    %r1_1 = layout.load %cc, @zstd_cctx::@rep[%c1] : !llvm.ptr -> i64
    %r2_1 = layout.load %cc, @zstd_cctx::@rep[%c2] : !llvm.ptr -> i64
    %dist_1 = arith.subi %obase, %c3 : i64
    %t3 = arith.cmpi sle, %obase, %c3 : i64
    %dist_2 = scf.if %t3 -> (i64) {
      %t4 = arith.subi %obase, %c1 : i64
      %t5 = arith.cmpi eq, %llen, %c0 : i64
      %t6 = arith.extui %t5 : i1 to i64
      %rc_1 = arith.addi %t4, %t6 : i64
      %t7 = arith.cmpi eq, %rc_1, %c3 : i64
      %t8 = arith.subi %r0_1, %c1 : i64
      %t9 = arith.cmpi eq, %rc_1, %c0 : i64
      %t10 = arith.cmpi eq, %rc_1, %c1 : i64
      %t11 = arith.select %t10, %r1_1, %r2_1 : i64
      %t12 = arith.select %t9, %r0_1, %t11 : i64
      %dist_3 = arith.select %t7, %t8, %t12 : i64
      %t13 = arith.cmpi sgt, %rc_1, %c0 : i64
      scf.if %t13 {
        %t14 = arith.cmpi sge, %rc_1, %c2 : i64
        scf.if %t14 {
          layout.store %r1_1, %cc, @zstd_cctx::@rep[%c2] : i64, !llvm.ptr
        }
        layout.store %r0_1, %cc, @zstd_cctx::@rep[%c1] : i64, !llvm.ptr
        layout.store %dist_3, %cc, @zstd_cctx::@rep[%c0] : i64, !llvm.ptr
      }
      scf.yield %dist_3 : i64
    } else {
      func.call @rep_push(%cc, %dist_1) : (!llvm.ptr, i64) -> ()
      scf.yield %dist_1 : i64
    }
    func.call @store_seq(%cc, %anchor, %llen, %dist_2, %mlen) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  // ZSTD_compressBlock_opt_generic (noDict, no LDM).
  func.func private @mf_opt(%cc: !llvm.ptr, %istart: i64, %iend: i64, %olevel: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %OPT_NUM = arith.constant 4096 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %LAST_STRETCH = arith.constant 4100 : i64
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %O_MLEN = arith.constant 2 : i64
    %O_LITLEN = arith.constant 3 : i64
    %O_PRICE = arith.constant 0 : i64
    %O_REP = arith.constant 4 : i64
    %O_OFF = arith.constant 1 : i64
    %MAX_PRICE = arith.constant 1073741824 : i64
    %c128 = arith.constant 128 : i64
    %base_1 = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
    %opt_1 = layout.load %cc, @zstd_cctx::@opt : !llvm.ptr -> !llvm.ptr
    %mt_1 = layout.load %cc, @zstd_cctx::@matches : !llvm.ptr -> !llvm.ptr
    layout.store %olevel, %cc, @zstd_cctx::@optlevel : i64, !llvm.ptr
    %ilimit_1 = arith.subi %iend, %c8 : i64
    %t1 = layout.load %cc, @zstd_cctx::@tlen : !llvm.ptr -> i64
    %t2 = arith.subi %OPT_NUM, %c1 : i64
    %suff_1 = arith.minsi %t1, %t2 : i64
    %t3 = layout.load %cc, @zstd_cctx::@mml : !llvm.ptr -> i64
    %t4 = arith.cmpi eq, %t3, %c3 : i64
    %mm_1 = arith.select %t4, %c3, %c4 : i64
    %t5 = layout.load %cc, @zstd_cctx::@next : !llvm.ptr -> i64
    layout.store %t5, %cc, @zstd_cctx::@next3 : i64, !llvm.ptr
    %t6 = arith.subi %iend, %istart : i64
    func.call @rescale_freqs(%cc, %istart, %t6) : (!llvm.ptr, i64, i64) -> ()
    %t7 = arith.cmpi eq, %istart, %c1 : i64
    %ip_1 = scf.if %t7 -> (i64) {
      %ip_2 = arith.addi %istart, %c1 : i64
      scf.yield %ip_2 : i64
    } else {
      scf.yield %istart : i64
    }
    %w_1:3 = scf.while (%cont1_1 = %false, %ip_3 = %ip_1, %anchor_1 = %istart) : (i1, i64, i64) -> (i1, i64, i64) {
      %t8 = arith.cmpi slt, %ip_3, %ilimit_1 : i64
      scf.condition(%t8) %cont1_1, %ip_3, %anchor_1 : i1, i64, i64
    } do {
    ^bb0(%cont1_2: i1, %ip_4: i64, %anchor_2: i64):
      %litlen_1 = arith.subi %ip_4, %anchor_2 : i64
      %t9 = arith.cmpi eq, %litlen_1, %c0 : i64
      %ll0_1 = arith.extui %t9 : i1 to i64
      %t10 = layout.load %cc, @zstd_cctx::@rep[%c0] : !llvm.ptr -> i64
      %t12 = layout.load %cc, @zstd_cctx::@rep[%c1] : !llvm.ptr -> i64
      %t14 = layout.load %cc, @zstd_cctx::@rep[%c2] : !llvm.ptr -> i64
      %nm_1 = func.call @bt_get_all(%cc, %ip_4, %iend, %t10, %t12, %t14, %ll0_1, %mm_1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
      %t15 = arith.cmpi eq, %nm_1, %c0 : i64
      %if_1:2 = scf.if %t15 -> (i64, i1) {
        %ip_5 = arith.addi %ip_4, %c1 : i64
        scf.yield %ip_5, %true : i64, i1
      } else {
        scf.yield %ip_4, %false : i64, i1
      }
      %t16 = arith.xori %if_1#1, %true : i1
      %if_2:5 = scf.if %t16 -> (i64, i64, i64, i1, i64) {
        func.call @opt_set(%opt_1, %c0, %O_MLEN, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @opt_set(%opt_1, %c0, %O_LITLEN, %litlen_1) : (!llvm.ptr, i64, i64, i64) -> ()
        %t17 = func.call @ll_price(%cc, %litlen_1) : (!llvm.ptr, i64) -> i64
        func.call @opt_set(%opt_1, %c0, %O_PRICE, %t17) : (!llvm.ptr, i64, i64, i64) -> ()
        %t18 = layout.load %cc, @zstd_cctx::@rep[%c0] : !llvm.ptr -> i64
        func.call @opt_set(%opt_1, %c0, %O_REP, %t18) : (!llvm.ptr, i64, i64, i64) -> ()
        %t19 = arith.addi %O_REP, %c1 : i64
        %t21 = layout.load %cc, @zstd_cctx::@rep[%c1] : !llvm.ptr -> i64
        func.call @opt_set(%opt_1, %c0, %t19, %t21) : (!llvm.ptr, i64, i64, i64) -> ()
        %t22 = arith.addi %O_REP, %c2 : i64
        %t24 = layout.load %cc, @zstd_cctx::@rep[%c2] : !llvm.ptr -> i64
        func.call @opt_set(%opt_1, %c0, %t22, %t24) : (!llvm.ptr, i64, i64, i64) -> ()
        %t25 = arith.subi %nm_1, %c1 : i64
        %t26 = arith.muli %c2, %t25 : i64
        %t27 = arith.addi %t26, %c1 : i64
        %maxml_1 = func.call @ld32(%mt_1, %t27) : (!llvm.ptr, i64) -> i64
        %t28 = arith.subi %nm_1, %c1 : i64
        %t29 = arith.muli %c2, %t28 : i64
        %maxob_1 = func.call @ld32(%mt_1, %t29) : (!llvm.ptr, i64) -> i64
        %t30 = arith.cmpi sgt, %maxml_1, %suff_1 : i64
        %if_3:3 = scf.if %t30 -> (i64, i64, i1) {
          func.call @opt_set(%opt_1, %LAST_STRETCH, %O_LITLEN, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @opt_set(%opt_1, %LAST_STRETCH, %O_MLEN, %maxml_1) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @opt_set(%opt_1, %LAST_STRETCH, %O_OFF, %maxob_1) : (!llvm.ptr, i64, i64, i64) -> ()
          scf.yield %c0, %maxml_1, %true : i64, i64, i1
        } else {
          scf.yield %c0, %c0, %false : i64, i64, i1
        }
        %t31 = arith.xori %if_3#2, %true : i1
        %if_4:3 = scf.if %t31 -> (i64, i64, i1) {
          %pos_1 = scf.while (%pos_2 = %c1) : (i64) -> (i64) {
            %t32 = arith.cmpi slt, %pos_2, %mm_1 : i64
            scf.condition(%t32) %pos_2 : i64
          } do {
          ^bb0(%pos_3: i64):
            func.call @opt_set(%opt_1, %pos_3, %O_PRICE, %MAX_PRICE) : (!llvm.ptr, i64, i64, i64) -> ()
            func.call @opt_set(%opt_1, %pos_3, %O_MLEN, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
            %t33 = arith.addi %litlen_1, %pos_3 : i64
            func.call @opt_set(%opt_1, %pos_3, %O_LITLEN, %t33) : (!llvm.ptr, i64, i64, i64) -> ()
            %pos_4 = arith.addi %pos_3, %c1 : i64
            scf.yield %pos_4 : i64
          }
          %p0_1 = func.call @opt_get(%opt_1, %c0, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
          %llp0_1 = func.call @ll_price(%cc, %c0) : (!llvm.ptr, i64) -> i64
          %pos_5 = scf.for %k_1 = %c0 to %nm_1 step %c1 iter_args(%pos_6 = %pos_1) -> (i64) : i64 {
            %t34 = arith.muli %c2, %k_1 : i64
            %ob_1 = func.call @ld32(%mt_1, %t34) : (!llvm.ptr, i64) -> i64
            %t35 = arith.muli %c2, %k_1 : i64
            %t36 = arith.addi %t35, %c1 : i64
            %end_1 = func.call @ld32(%mt_1, %t36) : (!llvm.ptr, i64) -> i64
            %pos_7 = scf.while (%pos_8 = %pos_6) : (i64) -> (i64) {
              %t37 = arith.cmpi sle, %pos_8, %end_1 : i64
              scf.condition(%t37) %pos_8 : i64
            } do {
            ^bb0(%pos_9: i64):
              func.call @opt_set(%opt_1, %pos_9, %O_MLEN, %pos_9) : (!llvm.ptr, i64, i64, i64) -> ()
              func.call @opt_set(%opt_1, %pos_9, %O_OFF, %ob_1) : (!llvm.ptr, i64, i64, i64) -> ()
              func.call @opt_set(%opt_1, %pos_9, %O_LITLEN, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
              %t38 = func.call @match_price(%cc, %ob_1, %pos_9) : (!llvm.ptr, i64, i64) -> i64
              %t39 = arith.addi %p0_1, %t38 : i64
              %t40 = arith.addi %t39, %llp0_1 : i64
              func.call @opt_set(%opt_1, %pos_9, %O_PRICE, %t40) : (!llvm.ptr, i64, i64, i64) -> ()
              %pos_10 = arith.addi %pos_9, %c1 : i64
              scf.yield %pos_10 : i64
            }
            scf.yield %pos_7 : i64
          }
          %lastpos_1 = arith.subi %pos_5, %c1 : i64
          func.call @opt_set(%opt_1, %pos_5, %O_PRICE, %MAX_PRICE) : (!llvm.ptr, i64, i64, i64) -> ()
          %w_2:6 = scf.while (%cont5_1 = %false, %lastpos_2 = %lastpos_1, %cur_1 = %c1, %brk5_1 = %false, %shortcut_1 = %if_3#2, %pos_11 = %pos_5) : (i1, i64, i64, i1, i1, i64) -> (i1, i64, i64, i1, i1, i64) {
            %t41 = arith.xori %brk5_1, %true : i1
            %t42 = arith.cmpi sle, %cur_1, %lastpos_2 : i64
            %t43 = arith.xori %shortcut_1, %true : i1
            %t44 = arith.andi %t42, %t43 : i1
            %t45 = arith.andi %t41, %t44 : i1
            scf.condition(%t45) %cont5_1, %lastpos_2, %cur_1, %brk5_1, %shortcut_1, %pos_11 : i1, i64, i64, i1, i1, i64
          } do {
          ^bb0(%cont5_2: i1, %lastpos_3: i64, %cur_2: i64, %brk5_2: i1, %shortcut_2: i1, %pos_12: i64):
            %inr_1 = arith.addi %if_1#0, %cur_2 : i64
            %t46 = arith.subi %cur_2, %c1 : i64
            %t47 = func.call @opt_get(%opt_1, %t46, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
            %pl_1 = arith.addi %t47, %c1 : i64
            %t48 = arith.subi %cur_2, %c1 : i64
            %t49 = func.call @opt_get(%opt_1, %t48, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
            %t50 = arith.subi %inr_1, %c1 : i64
            %t51 = func.call @ld8(%base_1, %t50) : (!llvm.ptr, i64) -> i64
            %t52 = func.call @lit_price(%cc, %t51) : (!llvm.ptr, i64) -> i64
            %t53 = arith.addi %t49, %t52 : i64
            %t54 = func.call @ll_price(%cc, %pl_1) : (!llvm.ptr, i64) -> i64
            %t55 = arith.addi %t53, %t54 : i64
            %t56 = arith.subi %pl_1, %c1 : i64
            %t57 = func.call @ll_price(%cc, %t56) : (!llvm.ptr, i64) -> i64
            %price_1 = arith.subi %t55, %t57 : i64
            %t58 = func.call @opt_get(%opt_1, %cur_2, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
            %t59 = arith.cmpi sle, %price_1, %t58 : i64
            %lastpos_4 = scf.if %t59 -> (i64) {
              %t60 = arith.addi %LAST_STRETCH, %c1 : i64
              func.call @opt_copy(%opt_1, %t60, %cur_2) : (!llvm.ptr, i64, i64) -> ()
              %t61 = arith.subi %cur_2, %c1 : i64
              func.call @opt_copy(%opt_1, %cur_2, %t61) : (!llvm.ptr, i64, i64) -> ()
              func.call @opt_set(%opt_1, %cur_2, %O_LITLEN, %pl_1) : (!llvm.ptr, i64, i64, i64) -> ()
              func.call @opt_set(%opt_1, %cur_2, %O_PRICE, %price_1) : (!llvm.ptr, i64, i64, i64) -> ()
              %t62 = arith.addi %LAST_STRETCH, %c1 : i64
              %pv_lit_1 = func.call @opt_get(%opt_1, %t62, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
              %t63 = arith.cmpi sge, %olevel, %c1 : i64
              %t64 = arith.cmpi eq, %pv_lit_1, %c0 : i64
              %t65 = arith.andi %t63, %t64 : i1
              %t66 = scf.if %t65 -> (i1) {
                %t67 = func.call @ll_price(%cc, %c1) : (!llvm.ptr, i64) -> i64
                %t68 = func.call @ll_price(%cc, %c0) : (!llvm.ptr, i64) -> i64
                %t69 = arith.subi %t67, %t68 : i64
                %t70 = arith.cmpi slt, %t69, %c0 : i64
                scf.yield %t70 : i1
              } else {
                scf.yield %false : i1
              }
              %t71 = arith.cmpi slt, %inr_1, %iend : i64
              %t72 = arith.andi %t66, %t71 : i1
              %lastpos_5 = scf.if %t72 -> (i64) {
                %t73 = func.call @ld8(%base_1, %inr_1) : (!llvm.ptr, i64) -> i64
                %lp_1 = func.call @lit_price(%cc, %t73) : (!llvm.ptr, i64) -> i64
                %t74 = arith.addi %LAST_STRETCH, %c1 : i64
                %t75 = func.call @opt_get(%opt_1, %t74, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
                %t76 = arith.addi %t75, %lp_1 : i64
                %t77 = func.call @ll_price(%cc, %c1) : (!llvm.ptr, i64) -> i64
                %t78 = arith.addi %t76, %t77 : i64
                %t79 = func.call @ll_price(%cc, %c0) : (!llvm.ptr, i64) -> i64
                %with1_1 = arith.subi %t78, %t79 : i64
                %t80 = arith.addi %price_1, %lp_1 : i64
                %t81 = arith.addi %pl_1, %c1 : i64
                %t82 = func.call @ll_price(%cc, %t81) : (!llvm.ptr, i64) -> i64
                %t83 = arith.addi %t80, %t82 : i64
                %t84 = func.call @ll_price(%cc, %pl_1) : (!llvm.ptr, i64) -> i64
                %withmore_1 = arith.subi %t83, %t84 : i64
                %t85 = arith.cmpi slt, %with1_1, %withmore_1 : i64
                %t86 = scf.if %t85 -> (i1) {
                  %t87 = arith.addi %cur_2, %c1 : i64
                  %t88 = func.call @opt_get(%opt_1, %t87, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
                  %t89 = arith.cmpi slt, %with1_1, %t88 : i64
                  scf.yield %t89 : i1
                } else {
                  scf.yield %false : i1
                }
                %lastpos_6 = scf.if %t86 -> (i64) {
                  %t90 = arith.addi %LAST_STRETCH, %c1 : i64
                  %t91 = func.call @opt_get(%opt_1, %t90, %O_MLEN) : (!llvm.ptr, i64, i64) -> i64
                  %prev_1 = arith.subi %cur_2, %t91 : i64
                  %t92 = arith.addi %cur_2, %c1 : i64
                  %t93 = arith.addi %LAST_STRETCH, %c1 : i64
                  func.call @opt_copy(%opt_1, %t92, %t93) : (!llvm.ptr, i64, i64) -> ()
                  %t94 = arith.addi %cur_2, %c1 : i64
                  %t95 = arith.addi %LAST_STRETCH, %c1 : i64
                  %t96 = func.call @opt_get(%opt_1, %t95, %O_OFF) : (!llvm.ptr, i64, i64) -> i64
                  %t97 = func.call @opt_get(%opt_1, %prev_1, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
                  %t98 = arith.cmpi eq, %t97, %c0 : i64
                  %t99 = arith.extui %t98 : i1 to i64
                  func.call @new_rep_from(%opt_1, %t94, %prev_1, %t96, %t99) : (!llvm.ptr, i64, i64, i64, i64) -> ()
                  %t100 = arith.addi %cur_2, %c1 : i64
                  func.call @opt_set(%opt_1, %t100, %O_LITLEN, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
                  %t101 = arith.addi %cur_2, %c1 : i64
                  func.call @opt_set(%opt_1, %t101, %O_PRICE, %with1_1) : (!llvm.ptr, i64, i64, i64) -> ()
                  %t102 = arith.addi %cur_2, %c1 : i64
                  %t103 = arith.cmpi slt, %lastpos_3, %t102 : i64
                  %lastpos_7 = scf.if %t103 -> (i64) {
                    %lastpos_8 = arith.addi %cur_2, %c1 : i64
                    scf.yield %lastpos_8 : i64
                  } else {
                    scf.yield %lastpos_3 : i64
                  }
                  scf.yield %lastpos_7 : i64
                } else {
                  scf.yield %lastpos_3 : i64
                }
                scf.yield %lastpos_6 : i64
              } else {
                scf.yield %lastpos_3 : i64
              }
              scf.yield %lastpos_5 : i64
            } else {
              scf.yield %lastpos_3 : i64
            }
            %t104 = func.call @opt_get(%opt_1, %cur_2, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
            %t105 = arith.cmpi eq, %t104, %c0 : i64
            scf.if %t105 {
              %t106 = func.call @opt_get(%opt_1, %cur_2, %O_MLEN) : (!llvm.ptr, i64, i64) -> i64
              %prev_2 = arith.subi %cur_2, %t106 : i64
              %t107 = func.call @opt_get(%opt_1, %cur_2, %O_OFF) : (!llvm.ptr, i64, i64) -> i64
              %t108 = func.call @opt_get(%opt_1, %prev_2, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
              %t109 = arith.cmpi eq, %t108, %c0 : i64
              %t110 = arith.extui %t109 : i1 to i64
              func.call @new_rep_from(%opt_1, %cur_2, %prev_2, %t107, %t110) : (!llvm.ptr, i64, i64, i64, i64) -> ()
            }
            %t111 = arith.cmpi sgt, %inr_1, %ilimit_1 : i64
            %if_5:2 = scf.if %t111 -> (i64, i1) {
              %cur_3 = arith.addi %cur_2, %c1 : i64
              scf.yield %cur_3, %true : i64, i1
            } else {
              scf.yield %cur_2, %false : i64, i1
            }
            %t112 = arith.xori %if_5#1, %true : i1
            %if_6:6 = scf.if %t112 -> (i1, i64, i1, i64, i1, i64) {
              %t113 = arith.cmpi eq, %if_5#0, %lastpos_4 : i64
              %brk5_3 = scf.if %t113 -> (i1) {
                scf.yield %true : i1
              } else {
                scf.yield %brk5_2 : i1
              }
              %t114 = arith.xori %brk5_3, %true : i1
              %if_7:5 = scf.if %t114 -> (i64, i1, i64, i1, i64) {
                %t115 = arith.cmpi eq, %olevel, %c0 : i64
                %t116 = scf.if %t115 -> (i1) {
                  %t117 = arith.addi %if_5#0, %c1 : i64
                  %t118 = func.call @opt_get(%opt_1, %t117, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
                  %t119 = func.call @opt_get(%opt_1, %if_5#0, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
                  %t120 = arith.addi %t119, %c128 : i64
                  %t121 = arith.cmpi sle, %t118, %t120 : i64
                  scf.yield %t121 : i1
                } else {
                  scf.yield %false : i1
                }
                %if_8:2 = scf.if %t116 -> (i64, i1) {
                  %cur_4 = arith.addi %if_5#0, %c1 : i64
                  scf.yield %cur_4, %true : i64, i1
                } else {
                  scf.yield %if_5#0, %if_5#1 : i64, i1
                }
                %t122 = arith.xori %if_8#1, %true : i1
                %if_9:5 = scf.if %t122 -> (i64, i1, i64, i1, i64) {
                  %t123 = func.call @opt_get(%opt_1, %if_8#0, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
                  %t124 = arith.cmpi eq, %t123, %c0 : i64
                  %cll0_1 = arith.extui %t124 : i1 to i64
                  %t125 = func.call @opt_get(%opt_1, %if_8#0, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
                  %t126 = func.call @ll_price(%cc, %c0) : (!llvm.ptr, i64) -> i64
                  %bprice_1 = arith.addi %t125, %t126 : i64
                  %t127 = func.call @opt_get(%opt_1, %if_8#0, %O_REP) : (!llvm.ptr, i64, i64) -> i64
                  %t128 = arith.addi %O_REP, %c1 : i64
                  %t129 = func.call @opt_get(%opt_1, %if_8#0, %t128) : (!llvm.ptr, i64, i64) -> i64
                  %t130 = arith.addi %O_REP, %c2 : i64
                  %t131 = func.call @opt_get(%opt_1, %if_8#0, %t130) : (!llvm.ptr, i64, i64) -> i64
                  %nm2_1 = func.call @bt_get_all(%cc, %inr_1, %iend, %t127, %t129, %t131, %cll0_1, %mm_1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
                  %t132 = arith.cmpi eq, %nm2_1, %c0 : i64
                  %if_10:2 = scf.if %t132 -> (i64, i1) {
                    %cur_5 = arith.addi %if_8#0, %c1 : i64
                    scf.yield %cur_5, %true : i64, i1
                  } else {
                    scf.yield %if_8#0, %if_8#1 : i64, i1
                  }
                  %t133 = arith.xori %if_10#1, %true : i1
                  %if_11:5 = scf.if %t133 -> (i64, i1, i1, i64, i64) {
                    %t134 = arith.subi %nm2_1, %c1 : i64
                    %t135 = arith.muli %c2, %t134 : i64
                    %t136 = arith.addi %t135, %c1 : i64
                    %lml_1 = func.call @ld32(%mt_1, %t136) : (!llvm.ptr, i64) -> i64
                    %t137 = arith.cmpi sgt, %lml_1, %suff_1 : i64
                    %t138 = arith.addi %if_10#0, %lml_1 : i64
                    %t139 = arith.cmpi sge, %t138, %OPT_NUM : i64
                    %t140 = arith.ori %t137, %t139 : i1
                    %t141 = arith.addi %inr_1, %lml_1 : i64
                    %t142 = arith.cmpi sge, %t141, %iend : i64
                    %t143 = arith.ori %t140, %t142 : i1
                    %if_12:3 = scf.if %t143 -> (i64, i1, i1) {
                      func.call @opt_set(%opt_1, %LAST_STRETCH, %O_MLEN, %lml_1) : (!llvm.ptr, i64, i64, i64) -> ()
                      %t144 = arith.subi %nm2_1, %c1 : i64
                      %t145 = arith.muli %c2, %t144 : i64
                      %t146 = func.call @ld32(%mt_1, %t145) : (!llvm.ptr, i64) -> i64
                      func.call @opt_set(%opt_1, %LAST_STRETCH, %O_OFF, %t146) : (!llvm.ptr, i64, i64, i64) -> ()
                      func.call @opt_set(%opt_1, %LAST_STRETCH, %O_LITLEN, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
                      %lastpos_9 = arith.addi %if_10#0, %lml_1 : i64
                      scf.yield %lastpos_9, %true, %true : i64, i1, i1
                    } else {
                      scf.yield %lastpos_4, %shortcut_2, %if_10#1 : i64, i1, i1
                    }
                    %t147 = arith.xori %if_12#2, %true : i1
                    %if_13:3 = scf.if %t147 -> (i64, i64, i64) {
                      %w_3:3 = scf.while (%pos_13 = %pos_12, %lastpos_10 = %if_12#0, %k_2 = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
                        %t148 = arith.xori %false, %true : i1
                        %t149 = arith.cmpi slt, %k_2, %nm2_1 : i64
                        %t150 = arith.andi %t148, %t149 : i1
                        scf.condition(%t150) %pos_13, %lastpos_10, %k_2 : i64, i64, i64
                      } do {
                      ^bb0(%pos_14: i64, %lastpos_11: i64, %k_3: i64):
                        %t151 = arith.muli %c2, %k_3 : i64
                        %ob_2 = func.call @ld32(%mt_1, %t151) : (!llvm.ptr, i64) -> i64
                        %t152 = arith.muli %c2, %k_3 : i64
                        %t153 = arith.addi %t152, %c1 : i64
                        %lastml_1 = func.call @ld32(%mt_1, %t153) : (!llvm.ptr, i64) -> i64
                        %t154 = arith.cmpi sgt, %k_3, %c0 : i64
                        %startml_1 = scf.if %t154 -> (i64) {
                          %t155 = arith.subi %k_3, %c1 : i64
                          %t156 = arith.muli %c2, %t155 : i64
                          %t157 = arith.addi %t156, %c1 : i64
                          %t158 = func.call @ld32(%mt_1, %t157) : (!llvm.ptr, i64) -> i64
                          %t159 = arith.addi %t158, %c1 : i64
                          scf.yield %t159 : i64
                        } else {
                          scf.yield %mm_1 : i64
                        }
                        %w_4:4 = scf.while (%pos_15 = %pos_14, %lastpos_12 = %lastpos_11, %brk7_1 = %false, %ml_1 = %lastml_1) : (i64, i64, i1, i64) -> (i64, i64, i1, i64) {
                          %t160 = arith.xori %brk7_1, %true : i1
                          %t161 = arith.cmpi sge, %ml_1, %startml_1 : i64
                          %t162 = arith.andi %t160, %t161 : i1
                          scf.condition(%t162) %pos_15, %lastpos_12, %brk7_1, %ml_1 : i64, i64, i1, i64
                        } do {
                        ^bb0(%pos_16: i64, %lastpos_13: i64, %brk7_2: i1, %ml_2: i64):
                          %pos_17 = arith.addi %if_10#0, %ml_2 : i64
                          %t163 = func.call @match_price(%cc, %ob_2, %ml_2) : (!llvm.ptr, i64, i64) -> i64
                          %mp_1 = arith.addi %bprice_1, %t163 : i64
                          %t164 = arith.cmpi sgt, %pos_17, %lastpos_13 : i64
                          %t165 = scf.if %t164 -> (i1) {
                            scf.yield %true : i1
                          } else {
                            %t166 = func.call @opt_get(%opt_1, %pos_17, %O_PRICE) : (!llvm.ptr, i64, i64) -> i64
                            %t167 = arith.cmpi slt, %mp_1, %t166 : i64
                            scf.yield %t167 : i1
                          }
                          %if_14:2 = scf.if %t165 -> (i64, i1) {
                            %lastpos_14 = scf.while (%lastpos_15 = %lastpos_13) : (i64) -> (i64) {
                              %t168 = arith.cmpi slt, %lastpos_15, %pos_17 : i64
                              scf.condition(%t168) %lastpos_15 : i64
                            } do {
                            ^bb0(%lastpos_16: i64):
                              %lastpos_17 = arith.addi %lastpos_16, %c1 : i64
                              func.call @opt_set(%opt_1, %lastpos_17, %O_PRICE, %MAX_PRICE) : (!llvm.ptr, i64, i64, i64) -> ()
                              func.call @opt_set(%opt_1, %lastpos_17, %O_LITLEN, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
                              scf.yield %lastpos_17 : i64
                            }
                            func.call @opt_set(%opt_1, %pos_17, %O_MLEN, %ml_2) : (!llvm.ptr, i64, i64, i64) -> ()
                            func.call @opt_set(%opt_1, %pos_17, %O_OFF, %ob_2) : (!llvm.ptr, i64, i64, i64) -> ()
                            func.call @opt_set(%opt_1, %pos_17, %O_LITLEN, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
                            func.call @opt_set(%opt_1, %pos_17, %O_PRICE, %mp_1) : (!llvm.ptr, i64, i64, i64) -> ()
                            scf.yield %lastpos_14, %brk7_2 : i64, i1
                          } else {
                            %t169 = arith.cmpi eq, %olevel, %c0 : i64
                            %brk7_3 = scf.if %t169 -> (i1) {
                              scf.yield %true : i1
                            } else {
                              scf.yield %brk7_2 : i1
                            }
                            scf.yield %lastpos_13, %brk7_3 : i64, i1
                          }
                          %t170 = arith.xori %if_14#1, %true : i1
                          %ml_3 = scf.if %t170 -> (i64) {
                            %ml_4 = arith.subi %ml_2, %c1 : i64
                            scf.yield %ml_4 : i64
                          } else {
                            scf.yield %ml_2 : i64
                          }
                          scf.yield %pos_17, %if_14#0, %if_14#1, %ml_3 : i64, i64, i1, i64
                        }
                        %k_4 = arith.addi %k_3, %c1 : i64
                        scf.yield %w_4#0, %w_4#1, %k_4 : i64, i64, i64
                      }
                      %t171 = arith.addi %w_3#1, %c1 : i64
                      func.call @opt_set(%opt_1, %t171, %O_PRICE, %MAX_PRICE) : (!llvm.ptr, i64, i64, i64) -> ()
                      %cur_6 = arith.addi %if_10#0, %c1 : i64
                      scf.yield %w_3#0, %w_3#1, %cur_6 : i64, i64, i64
                    } else {
                      scf.yield %pos_12, %if_12#0, %if_10#0 : i64, i64, i64
                    }
                    scf.yield %if_13#1, %if_12#1, %if_12#2, %if_13#2, %if_13#0 : i64, i1, i1, i64, i64
                  } else {
                    scf.yield %lastpos_4, %shortcut_2, %if_10#1, %if_10#0, %pos_12 : i64, i1, i1, i64, i64
                  }
                  scf.yield %if_11#3, %if_11#2, %if_11#0, %if_11#1, %if_11#4 : i64, i1, i64, i1, i64
                } else {
                  scf.yield %if_8#0, %if_8#1, %lastpos_4, %shortcut_2, %pos_12 : i64, i1, i64, i1, i64
                }
                scf.yield %if_9#0, %if_9#1, %if_9#2, %if_9#3, %if_9#4 : i64, i1, i64, i1, i64
              } else {
                scf.yield %if_5#0, %if_5#1, %lastpos_4, %shortcut_2, %pos_12 : i64, i1, i64, i1, i64
              }
              scf.yield %brk5_3, %if_7#0, %if_7#1, %if_7#2, %if_7#3, %if_7#4 : i1, i64, i1, i64, i1, i64
            } else {
              scf.yield %brk5_2, %if_5#0, %if_5#1, %lastpos_4, %shortcut_2, %pos_12 : i1, i64, i1, i64, i1, i64
            }
            scf.yield %if_6#2, %if_6#3, %if_6#1, %if_6#0, %if_6#4, %if_6#5 : i1, i64, i64, i1, i1, i64
          }
          %t172 = arith.xori %w_2#4, %true : i1
          %cur_7 = scf.if %t172 -> (i64) {
            func.call @opt_copy(%opt_1, %LAST_STRETCH, %w_2#1) : (!llvm.ptr, i64, i64) -> ()
            %t173 = func.call @opt_get(%opt_1, %LAST_STRETCH, %O_MLEN) : (!llvm.ptr, i64, i64) -> i64
            %cur_8 = arith.subi %w_2#1, %t173 : i64
            scf.yield %cur_8 : i64
          } else {
            scf.yield %w_2#2 : i64
          }
          scf.yield %w_2#1, %cur_7, %w_2#4 : i64, i64, i1
        } else {
          scf.yield %if_3#1, %if_3#0, %if_3#2 : i64, i64, i1
        }
        // Shortest path: the last stretch ends at lastpos (cur = its match start).
        %t174 = func.call @opt_get(%opt_1, %LAST_STRETCH, %O_MLEN) : (!llvm.ptr, i64, i64) -> i64
        %t175 = arith.cmpi eq, %t174, %c0 : i64
        %if_15:2 = scf.if %t175 -> (i64, i1) {
          %ip_6 = arith.addi %if_1#0, %if_4#0 : i64
          scf.yield %ip_6, %true : i64, i1
        } else {
          scf.yield %if_1#0, %if_1#1 : i64, i1
        }
        %t176 = arith.xori %if_15#1, %true : i1
        %if_16:3 = scf.if %t176 -> (i64, i64, i64) {
          %t177 = func.call @opt_get(%opt_1, %LAST_STRETCH, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
          %t178 = arith.cmpi ne, %t177, %c0 : i64
          %cur_9 = scf.if %t178 -> (i64) {
            %t179 = func.call @opt_get(%opt_1, %LAST_STRETCH, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
            %cur_10 = arith.subi %if_4#1, %t179 : i64
            scf.yield %cur_10 : i64
          } else {
            scf.yield %if_4#1 : i64
          }
          // Rewrite the stretches (match then literals) ending at cur + 2 into
          // sequences (literals then match), walking back to the first stretch.
          %storeend_1 = arith.addi %cur_9, %c2 : i64
          func.call @opt_copy(%opt_1, %storeend_1, %LAST_STRETCH) : (!llvm.ptr, i64, i64) -> ()
          %w_5:3 = scf.while (%walking_1 = %true, %storestart_1 = %storeend_1, %spos_1 = %cur_9) : (i1, i64, i64) -> (i1, i64, i64) {
            scf.condition(%walking_1) %walking_1, %storestart_1, %spos_1 : i1, i64, i64
          } do {
          ^bb0(%walking_2: i1, %storestart_2: i64, %spos_2: i64):
            %nl_1 = func.call @opt_get(%opt_1, %spos_2, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
            %nml_1 = func.call @opt_get(%opt_1, %spos_2, %O_MLEN) : (!llvm.ptr, i64, i64) -> i64
            func.call @opt_set(%opt_1, %storestart_2, %O_LITLEN, %nl_1) : (!llvm.ptr, i64, i64, i64) -> ()
            %t180 = arith.cmpi eq, %nml_1, %c0 : i64
            %if_17:3 = scf.if %t180 -> (i1, i64, i64) {
              scf.yield %false, %storestart_2, %spos_2 : i1, i64, i64
            } else {
              %storestart_3 = arith.subi %storestart_2, %c1 : i64
              func.call @opt_copy(%opt_1, %storestart_3, %spos_2) : (!llvm.ptr, i64, i64) -> ()
              %t181 = arith.addi %nl_1, %nml_1 : i64
              %spos_3 = arith.subi %spos_2, %t181 : i64
              scf.yield %walking_2, %storestart_3, %spos_3 : i1, i64, i64
            }
            scf.yield %if_17#0, %if_17#1, %if_17#2 : i1, i64, i64
          }
          %t182 = arith.addi %storeend_1, %c1 : i64
          %f_1:2 = scf.for %sp_1 = %w_5#1 to %t182 step %c1 iter_args(%anchor_3 = %anchor_2, %ip_7 = %if_15#0) -> (i64, i64) : i64 {
            %llen_1 = func.call @opt_get(%opt_1, %sp_1, %O_LITLEN) : (!llvm.ptr, i64, i64) -> i64
            %mlen_1 = func.call @opt_get(%opt_1, %sp_1, %O_MLEN) : (!llvm.ptr, i64, i64) -> i64
            %ob_3 = func.call @opt_get(%opt_1, %sp_1, %O_OFF) : (!llvm.ptr, i64, i64) -> i64
            func.call @update_stats(%cc, %anchor_3, %llen_1, %ob_3, %mlen_1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
            func.call @opt_store(%cc, %anchor_3, %llen_1, %ob_3, %mlen_1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
            %t183 = arith.addi %llen_1, %mlen_1 : i64
            %anchor_4 = arith.addi %anchor_3, %t183 : i64
            scf.yield %anchor_4, %anchor_4 : i64, i64
          }
          func.call @set_base_prices(%cc) : (!llvm.ptr) -> ()
          scf.yield %cur_9, %f_1#0, %f_1#1 : i64, i64, i64
        } else {
          scf.yield %if_4#1, %anchor_2, %if_15#0 : i64, i64, i64
        }
        scf.yield %if_16#0, %if_4#0, %if_16#2, %if_15#1, %if_16#1 : i64, i64, i64, i1, i64
      } else {
        scf.yield %c0, %c0, %if_1#0, %if_1#1, %anchor_2 : i64, i64, i64, i1, i64
      }
      scf.yield %if_2#3, %if_2#2, %if_2#4 : i1, i64, i64
    }
    return %w_1#2 : i64
  }

  // Forget every indexed position (tables back to empty).
  func.func @zstd_mf_reset(%cc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %S_FAST = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %strat_1 = layout.load %cc, @zstd_cctx::@strat : !llvm.ptr -> i64
    %t1 = layout.load %cc, @zstd_cctx::@hash : !llvm.ptr -> !llvm.ptr
    %t2 = layout.load %cc, @zstd_cctx::@hlog : !llvm.ptr -> i64
    %S_DFAST = arith.constant 2 : i64
    %small = func.call @narrow_positions(%cc) : (!llvm.ptr) -> i1
    %fast = arith.cmpi ule, %strat_1, %S_DFAST : i64
    %narrow = arith.andi %small, %fast : i1
    %c2 = arith.constant 2 : i64
    %width = arith.select %narrow, %c2, %c4 : i64
    %t3 = arith.shli %width, %t2 : i64
    %t4 = arith.trunci %c0 : i64 to i8
    %t5 = llvm.call @memset(%t1, %t4, %t3) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t6 = arith.cmpi ne, %strat_1, %S_FAST : i64
    scf.if %t6 {
      %t7 = layout.load %cc, @zstd_cctx::@chain : !llvm.ptr -> !llvm.ptr
      %t8 = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
      %t9 = arith.shli %width, %t8 : i64
      %t10 = arith.addi %t9, %c8 : i64
      %t11 = arith.trunci %c0 : i64 to i8
      %t12 = llvm.call @memset(%t7, %t11, %t10) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    %t13 = layout.load %cc, @zstd_cctx::@hlog3 : !llvm.ptr -> i64
    %t14 = arith.cmpi ne, %t13, %c0 : i64
    scf.if %t14 {
      %t15 = layout.load %cc, @zstd_cctx::@hash3 : !llvm.ptr -> !llvm.ptr
      %t16 = layout.load %cc, @zstd_cctx::@hlog3 : !llvm.ptr -> i64
      %t17 = arith.shli %c4, %t16 : i64
      %t18 = arith.trunci %c0 : i64 to i8
      %t19 = llvm.call @memset(%t15, %t18, %t17) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    return
  }

  // Index the dictionary content at positions [1, end) (the bytes before
  // the first block) into the strategy's tables, as zstd
  // ZSTD_loadDictionaryContent does: every position whose 8-byte read stays
  // inside the content goes into the fast hash table, both dfast tables, the
  // hash chains (greedy..btlazy2, ZSTD_insertAndFindFirstIndex) or the
  // binary tree (btopt..btultra2, ZSTD_updateTree).  The last 7 positions are
  // left to the finders' own indexing.
  func.func @zstd_mf_load(%cc: !llvm.ptr, %end: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %S_FAST = arith.constant 1 : i64
    %S_DFAST = arith.constant 2 : i64
    %S_BTOPT = arith.constant 7 : i64
    %lim = arith.subi %end, %c7 : i64
    %any = arith.cmpi sgt, %lim, %c1 : i64
    scf.if %any {
      %strat = layout.load %cc, @zstd_cctx::@strat : !llvm.ptr -> i64
      %mml = layout.load %cc, @zstd_cctx::@mml : !llvm.ptr -> i64
      %base = layout.load %cc, @zstd_cctx::@base : !llvm.ptr -> !llvm.ptr
      %htab = layout.load %cc, @zstd_cctx::@hash : !llvm.ptr -> !llvm.ptr
      %hlog = layout.load %cc, @zstd_cctx::@hlog : !llvm.ptr -> i64
      %m4 = arith.maxsi %mml, %c4 : i64
      %mls8 = arith.minsi %m4, %c8 : i64
      %narrow = func.call @narrow_positions(%cc) : (!llvm.ptr) -> i1
      %fast = arith.cmpi eq, %strat, %S_FAST : i64
      %dfast = arith.cmpi eq, %strat, %S_DFAST : i64
      %opt = arith.cmpi sge, %strat, %S_BTOPT : i64
      scf.if %fast {
        scf.for %i = %c1 to %lim step %c1 : i64 {
          %h = func.call @hash_at(%base, %i, %hlog, %mls8) : (!llvm.ptr, i64, i64, i64) -> i64
          func.call @store_pos(%htab, %h, %i, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
        }
      } else {
        scf.if %dfast {
          %stab = layout.load %cc, @zstd_cctx::@chain : !llvm.ptr -> !llvm.ptr
          %slog = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
          scf.for %i = %c1 to %lim step %c1 : i64 {
            %hl = func.call @hash_at(%base, %i, %hlog, %c8) : (!llvm.ptr, i64, i64, i64) -> i64
            func.call @store_pos(%htab, %hl, %i, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
            %hs = func.call @hash_at(%base, %i, %slog, %mls8) : (!llvm.ptr, i64, i64, i64) -> i64
            func.call @store_pos(%stab, %hs, %i, %narrow) : (!llvm.ptr, i64, i64, i1) -> ()
          }
        } else {
          scf.if %opt {
            %is3 = arith.cmpi eq, %mml, %c3 : i64
            %mm = arith.select %is3, %c3, %c4 : i64
            func.call @bt_update(%cc, %lim, %end, %mm) : (!llvm.ptr, i64, i64, i64) -> ()
          } else {
            %mls6 = arith.minsi %m4, %c6 : i64
            %head = func.call @hc_insert(%cc, %lim, %mls6) : (!llvm.ptr, i64, i64) -> i64
          }
        }
      }
    }
    return
  }

  // Parse the block [start, end) (1-based indices) with the context's strategy.
  func.func @zstd_mf_block(%cc: !llvm.ptr, %start: i64, %end: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %S_FAST = arith.constant 1 : i64
    %true = arith.constant true
    %S_DFAST = arith.constant 2 : i64
    %S_GREEDY = arith.constant 3 : i64
    %S_LAZY = arith.constant 4 : i64
    %c1 = arith.constant 1 : i64
    %S_LAZY2 = arith.constant 5 : i64
    %S_BTLAZY2 = arith.constant 6 : i64
    %c2 = arith.constant 2 : i64
    %S_BTULTRA2 = arith.constant 9 : i64
    %c8 = arith.constant 8 : i64
    %S_BTOPT = arith.constant 7 : i64
    %strat_1 = layout.load %cc, @zstd_cctx::@strat : !llvm.ptr -> i64
    %t1 = arith.cmpi eq, %strat_1, %S_FAST : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %rv0_1 = func.call @fast_block(%cc, %start, %end, %false) : (!llvm.ptr, i64, i64, i1) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %t3 = arith.cmpi eq, %strat_1, %S_DFAST : i64
      %if_3:2 = scf.if %t3 -> (i64, i1) {
        %rv0_2 = func.call @fast_block(%cc, %start, %end, %true) : (!llvm.ptr, i64, i64, i1) -> i64
        scf.yield %rv0_2, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t4 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t4 -> (i64, i1) {
        %t5 = arith.cmpi eq, %strat_1, %S_GREEDY : i64
        %if_5:2 = scf.if %t5 -> (i64, i1) {
          %rv0_3 = func.call @mf_lazy(%cc, %start, %end, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %rv0_3, %true : i64, i1
        } else {
          scf.yield %if_3#0, %if_3#1 : i64, i1
        }
        %t6 = arith.xori %if_5#1, %true : i1
        %if_6:2 = scf.if %t6 -> (i64, i1) {
          %t7 = arith.cmpi eq, %strat_1, %S_LAZY : i64
          %if_7:2 = scf.if %t7 -> (i64, i1) {
            %rv0_4 = func.call @mf_lazy(%cc, %start, %end, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %rv0_4, %true : i64, i1
          } else {
            scf.yield %if_5#0, %if_5#1 : i64, i1
          }
          %t8 = arith.xori %if_7#1, %true : i1
          %if_8:2 = scf.if %t8 -> (i64, i1) {
            %t9 = arith.cmpi eq, %strat_1, %S_LAZY2 : i64
            %t10 = arith.cmpi eq, %strat_1, %S_BTLAZY2 : i64
            %t11 = arith.ori %t9, %t10 : i1
            %if_9:2 = scf.if %t11 -> (i64, i1) {
              %rv0_5 = func.call @mf_lazy(%cc, %start, %end, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
              scf.yield %rv0_5, %true : i64, i1
            } else {
              scf.yield %if_7#0, %if_7#1 : i64, i1
            }
            %t12 = arith.xori %if_9#1, %true : i1
            %if_10:2 = scf.if %t12 -> (i64, i1) {
              %t13 = arith.cmpi eq, %strat_1, %S_BTULTRA2 : i64
              %t14 = scf.if %t13 -> (i1) {
                %t15 = layout.load %cc, @zstd_cctx::@llsum : !llvm.ptr -> i64
                %t16 = arith.cmpi eq, %t15, %c0 : i64
                scf.yield %t16 : i1
              } else {
                scf.yield %false : i1
              }
              %t17 = arith.cmpi eq, %start, %c1 : i64
              %t18 = arith.andi %t14, %t17 : i1
              %t19 = arith.subi %end, %start : i64
              %t20 = arith.cmpi sgt, %t19, %c8 : i64
              %t21 = arith.andi %t18, %t20 : i1
              scf.if %t21 {
                // ZSTD_initStats_ultra: a first pass seeds the statistics; its sequences,
                // history and indexed positions are discarded.
                %r0_1 = layout.load %cc, @zstd_cctx::@rep[%c0] : !llvm.ptr -> i64
                %r1_1 = layout.load %cc, @zstd_cctx::@rep[%c1] : !llvm.ptr -> i64
                %r2_1 = layout.load %cc, @zstd_cctx::@rep[%c2] : !llvm.ptr -> i64
                %ns_1 = layout.load %cc, @zstd_cctx::@nseq : !llvm.ptr -> i64
                %nl_1 = layout.load %cc, @zstd_cctx::@nlit : !llvm.ptr -> i64
                %t24 = func.call @mf_opt(%cc, %start, %end, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
                layout.store %r0_1, %cc, @zstd_cctx::@rep[%c0] : i64, !llvm.ptr
                layout.store %r1_1, %cc, @zstd_cctx::@rep[%c1] : i64, !llvm.ptr
                layout.store %r2_1, %cc, @zstd_cctx::@rep[%c2] : i64, !llvm.ptr
                layout.store %ns_1, %cc, @zstd_cctx::@nseq : i64, !llvm.ptr
                layout.store %nl_1, %cc, @zstd_cctx::@nlit : i64, !llvm.ptr
                func.call @zstd_mf_reset(%cc) : (!llvm.ptr) -> ()
                layout.store %start, %cc, @zstd_cctx::@next : i64, !llvm.ptr
              }
              %t27 = arith.cmpi eq, %strat_1, %S_BTOPT : i64
              %t28 = arith.select %t27, %c0, %c2 : i64
              %rv0_6 = func.call @mf_opt(%cc, %start, %end, %t28) : (!llvm.ptr, i64, i64, i64) -> i64
              scf.yield %rv0_6, %true : i64, i1
            } else {
              scf.yield %if_9#0, %if_9#1 : i64, i1
            }
            scf.yield %if_10#0, %if_10#1 : i64, i1
          } else {
            scf.yield %if_7#0, %if_7#1 : i64, i1
          }
          scf.yield %if_8#0, %if_8#1 : i64, i1
        } else {
          scf.yield %if_5#0, %if_5#1 : i64, i1
        }
        scf.yield %if_6#0, %if_6#1 : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }
}
