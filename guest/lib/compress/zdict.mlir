// Zstandard dictionary training (fastCover with its parameter search) and
// dictionary identity.
//
// Dictionary format: RFC 8878 section 5 (formatted dictionary: magic
// 0xEC30A437, Dictionary_ID, entropy tables, three repeat offsets, content).
// Content selection: the COVER algorithm of Kewen Liao, Matthias Petri,
// Alistair Moffat and Anthony Wirth, "Effective Construction of Relative
// Lempel-Ziv Dictionaries", WWW 2016, in the fastCover form of zstd
// (lib/dictBuilder/fastcover.c, v1.5.7), including the parameter search of
// ZDICT_optimizeTrainFromBuffer_fastCover with ZDICT_trainFromBuffer's
// settings (steps 4, accel 1, compression level 3):
//
//   The samples split into training samples (the first max(1, 3/4 n)) and
//   test samples (the rest; all of them when that leaves none, zstd's
//   splitPoint 1.0).  d-mers (d bytes) of the training samples are hashed
//   to f bits (ZSTD_hash8Ptr for d = 8, ZSTD_hash6Ptr for d = 6) and their
//   frequencies counted over every training sample
//   (FASTCOVER_computeFrequency, d-mers wholly inside one sample).  Every
//   candidate (d, k), d in {6, 8} and k in {50, 537, 1024, 1511, 1998}
//   (zstd's k from 50 to 2000 in steps of (2000 - 50) / 4) up to the
//   content capacity, builds a dictionary from its own copy of the
//   frequencies: the concatenated training samples are cut into epochs
//   (FASTCOVER_computeEpochs: max(1, content capacity / k) epochs, at least
//   10 k d-mers each); epochs are visited round robin, each contributing
//   the segment of k bytes whose distinct d-mers have the largest summed
//   frequency (sliding window, FASTCOVER_selectSegment), after which the
//   frequencies of the chosen d-mers drop to 0 so later segments cover new
//   material.  Segments fill the content from its end towards its start, so
//   the earliest (best) segments sit closest to the data.  Selection stops
//   when the content is full, a segment would be shorter than d, or
//   max(10, min(100, epochs / 8)) consecutive epochs score 0.  The
//   candidate's score is the total size of the test samples compressed at
//   level 3 with its dictionary (COVER_checkTotalCompressedSize); the
//   smallest wins, ties to the earlier candidate (d = 6 before d = 8, then
//   increasing k), so the result does not depend on scheduling.  f = bit
//   length of the training bytes + 1 clamped to [12, 20] (zstd: 20).
//
// Parallel form.  Frequency counting from @ZDICT_PAR_MIN training bytes on
// (and when the caller may block): the training bytes split into
// min(online CPUs, ceil(bytes / @ZDICT_PIECE)) position ranges counted by
// work.parallel_for into private tables (the first into the result), then
// summed into the result by a parallel_for over table slices; below the
// cutoff one loop counts into the result.  The candidate search is one task
// per candidate (fastcover.c's thread pool, one job per (k, d)); epoch
// selection stays serial inside a candidate (frequencies are zeroed in
// order).  A caller that may not block runs the same candidates in a loop:
// the dictionary is a pure function of the samples, cap and id.
// Measured (test_zdict_par_bench, n = sample bytes, 16 KiB dictionary,
// speedup = serial (preemption disabled) / parallel time, medians of 6
// boots, 4 vCPUs pinned to host E-cores under SCHED_RR): 16K 2.44, 32K
// 2.21, 64K 1.85, 128K 1.85, 256K 1.88, 512K 1.76, 1M 1.80, 2M 1.81, 4M
// 1.76.  The candidate search's ten tasks carry it at every size: an
// image with that loop inlined (its grain removed, as ring0-lower-work
// compiled it before an explicit grain kept it out of the static budget),
// booted alongside, measured 0.99-1.03 up to 2M and 1.10 at 4M, the
// counting alone, which is why counting splits only from 2 MiB of samples
// (@ZDICT_PAR_MIN, 1.5 MiB of training bytes).
//
// Entropy tables: minimal but valid (zstd ZDICT_finalizeDictionary instead
// derives them from trial compressions): a Huffman description with direct
// 4-bit weights giving every byte 0..127 a 7-bit code, then the FSE table
// descriptions of the predefined Offset, Match_Length and Literals_Length
// distributions (RFC 8878 3.1.1.3.2.2; every offset code up to 28 has a
// nonzero probability, as libzstd's dictionary loader demands for the codes
// a dictionary of this size can need), then repeat offsets 1, 4, 8.  The
// 128 bytes are precomputed with FSE_writeNCount and accepted by zstd
// v1.5.7 `zstd -D`.  Decoders seed their Treeless/Repeat state from them;
// zstdenc.mlir emits fresh tables for every block regardless.
//
//   zdict_train(samples, sizes, nsamples, dict, cap, id) -> dictionary length
//       samples: the nsamples samples concatenated; sizes: u64[nsamples]
//       their lengths; dict: output of cap bytes; id: Dictionary_ID
//       (1..2^32 - 1).  Writes a formatted dictionary of at most cap bytes:
//       the 148-byte header then up to cap - 148 bytes of content.
//       -22 (EINVAL): nsamples < 1, id out of range, cap < 256 (zstd's
//       ZDICT_DICTSIZE_MIN), fewer than 8 training bytes, or no candidate
//       content of at least 8 bytes (the repeat offsets must lie inside
//       it); -12 (ENOMEM).
//   zdict_id(dict, len) -> Dictionary_ID of a formatted dictionary, 0 for raw
//       content (len < 8 or no magic).
//
// Time: O(T) to count (T training bytes; span O(T / P + 2^f)), then per
// candidate O(2^f) to copy the table, O(epochs selected x max(10 k,
// T / epochs)) to select and the test-sample compression; ten candidates
// in parallel.  Space: per counting task one u32 table of 2^f entries;
// per running candidate two (at most 8 MiB) plus cap bytes; ten candidate
// dictionaries of cap bytes.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sched_may_block() -> i1
  llvm.func @sched_online_count() -> i64
  llvm.func @zstd_compress_dict(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64

  // Huffman description (254: 127 direct weights, all 1; byte 127 implied)
  // and the FSE descriptions of the predefined OF (accuracy 5), ML and LL
  // (accuracy 6) distributions.
  llvm.mlir.global internal constant @zd_entropy("\FE\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\11\10\20\84\10\42\66\46\44\44\44\44\24\49\02\00\21\14\C4\18\63\8C\21\84\10\42\08\21\84\10\42\08\21\44\44\44\44\44\44\44\44\24\09\00\00\51\10\63\8C\31\C6\18\63\0C\21\C4\18\63\66\66\86\46\92\04\00")

  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a : i32, !llvm.ptr
    return
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }
  func.func private @ldp(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %v = llvm.load %a : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func private @stp(%p: !llvm.ptr, %i: i64, %v: !llvm.ptr) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %v, %a : !llvm.ptr, !llvm.ptr
    return
  }
  // Unaligned little-endian u32 store at byte offset off.
  func.func private @wr32(%p: !llvm.ptr, %off: i64, %v: i64) {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }
  // Unaligned little-endian u32 load at byte offset off.
  func.func private @rd32(%p: !llvm.ptr, %off: i64) -> i64 {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // Hash of the d-mer (d = 6 or 8 bytes) at s[i] to f bits: ZSTD_hash8Ptr
  // (LE64 * 0xCF1BBCDCB7A56463 >> (64 - f)) or ZSTD_hash6Ptr ((LE64 << 16)
  // * 227718039650203 >> (64 - f)); a 6-mer reads its 6 bytes only.
  func.func private @dmer(%s: !llvm.ptr, %i: i64, %f: i64, %d: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %prime8 = arith.constant -3523014627327384477 : i64
    %prime6 = arith.constant 227718039650203 : i64
    %a = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %six = arith.cmpi eq, %d, %c6 : i64
    %m = scf.if %six -> (i64) {
      %lo = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i32
      %b = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b4 = llvm.getelementptr %b[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hi = llvm.load %b4 {alignment = 1 : i64} : !llvm.ptr -> i16
      %l64 = arith.extui %lo : i32 to i64
      %h64 = arith.extui %hi : i16 to i64
      %hs = arith.shli %h64, %c32 : i64
      %v = arith.ori %l64, %hs : i64
      %v16 = arith.shli %v, %c16 : i64
      %x = arith.muli %v16, %prime6 : i64
      scf.yield %x : i64
    } else {
      %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i64
      %x = arith.muli %v, %prime8 : i64
      scf.yield %x : i64
    }
    %sh = arith.subi %c64, %f : i64
    %h = arith.shrui %m, %sh : i64
    return %h : i64
  }

  // Counts into t the d-mers starting at positions [lo, hi) that lie wholly
  // inside one of the n samples (offs: u64[n + 1] sample start offsets).
  func.func private @count_range(%s: !llvm.ptr, %offs: !llvm.ptr, %n: i64, %f: i64, %d: i64, %lo: i64, %hi: i64, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // First sample whose end lies past lo (binary search).
    %b:2 = scf.while (%l = %c0, %h = %n) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ult, %l, %h : i64
      scf.condition(%go) %l, %h : i64, i64
    } do {
    ^bb0(%l: i64, %h: i64):
      %sum = arith.addi %l, %h : i64
      %mid = arith.shrui %sum, %c1 : i64
      %m1 = arith.addi %mid, %c1 : i64
      %e = func.call @ld64(%offs, %m1) : (!llvm.ptr, i64) -> i64
      %past = arith.cmpi ugt, %e, %lo : i64
      %nl = arith.select %past, %l, %m1 : i64
      %nh = arith.select %past, %mid, %h : i64
      scf.yield %nl, %nh : i64, i64
    }
    %w = scf.while (%i = %b#0) : (i64) -> i64 {
      %in = arith.cmpi ult, %i, %n : i64
      %st = func.call @ld64(%offs, %i) : (!llvm.ptr, i64) -> i64
      %before = arith.cmpi ult, %st, %hi : i64
      %go = arith.andi %in, %before : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %st = func.call @ld64(%offs, %i) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %en = func.call @ld64(%offs, %i1) : (!llvm.ptr, i64) -> i64
      %a = arith.maxui %lo, %st : i64
      // Last d-mer start of the sample + 1 (signed: a sample shorter than d
      // has none).
      %e0 = arith.subi %en, %d : i64
      %e1 = arith.addi %e0, %c1 : i64
      %e = arith.minsi %e1, %hi : i64
      scf.for %p = %a to %e step %c1 : i64 {
        %hh = func.call @dmer(%s, %p, %f, %d) : (!llvm.ptr, i64, i64, i64) -> i64
        %v = func.call @ld32(%t, %hh) : (!llvm.ptr, i64) -> i64
        %v1 = arith.addi %v, %c1 : i64
        func.call @st32(%t, %hh, %v1) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %i1 : i64
    }
    return
  }

  // Counting task j of np over [0, total): table j (the result fq for j =
  // 0, else a fresh zeroed one recorded in tabs[j], null when out of memory).
  func.func private @count_job(%s: !llvm.ptr, %offs: !llvm.ptr, %n: i64, %f: i64, %d: i64, %total: i64, %np: i64,
                               %fq: !llvm.ptr, %tabs: !llvm.ptr, %j: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %step0 = arith.addi %total, %np : i64
    %step1 = arith.subi %step0, %c1 : i64
    %step = arith.divui %step1, %np : i64
    %lo0 = arith.muli %j, %step : i64
    %lo = arith.minui %lo0, %total : i64
    %hi0 = arith.addi %lo, %step : i64
    %hi = arith.minui %hi0, %total : i64
    %first = arith.cmpi eq, %j, %c0 : i64
    %t = scf.if %first -> (!llvm.ptr) {
      scf.yield %fq : !llvm.ptr
    } else {
      %tsz = arith.shli %c4, %f : i64
      %x = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    func.call @stp(%tabs, %j, %t) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %ok {
      func.call @count_range(%s, %offs, %n, %f, %d, %lo, %hi, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
    }
    return
  }

  // Merge slice j (2^16 entries) of tables 1..np-1 into table 0.
  func.func private @merge_job(%tabs: !llvm.ptr, %np: i64, %f: i64, %j: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %slice = arith.shli %c1, %c16 : i64
    %size = arith.shli %c1, %f : i64
    %lo = arith.muli %j, %slice : i64
    %hi0 = arith.addi %lo, %slice : i64
    %hi = arith.minui %hi0, %size : i64
    %t0 = func.call @ldp(%tabs, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.for %k = %c1 to %np step %c1 : i64 {
      %tk = func.call @ldp(%tabs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.for %h = %lo to %hi step %c1 : i64 {
        %a = func.call @ld32(%t0, %h) : (!llvm.ptr, i64) -> i64
        %b = func.call @ld32(%tk, %h) : (!llvm.ptr, i64) -> i64
        %v = arith.addi %a, %b : i64
        func.call @st32(%t0, %h, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // d-mer frequencies of the n training samples (total bytes) into the
  // zeroed table fq of 2^f u32 (header: serial below @ZDICT_PAR_MIN, else
  // private tables merged).  0 or -12.
  func.func private @count_freqs(%s: !llvm.ptr, %offs: !llvm.ptr, %n: i64, %total: i64, %f: i64, %d: i64, %fq: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %cm12 = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %piece = layout.constant @ZDICT_PIECE
    %min = layout.constant @ZDICT_PAR_MIN
    %big = arith.cmpi uge, %total, %min : i64
    %cpus = llvm.call @sched_online_count() : () -> i64
    %np0 = arith.addi %total, %piece : i64
    %np1 = arith.subi %np0, %c1 : i64
    %np2 = arith.divui %np1, %piece : i64
    %np = arith.minui %np2, %cpus : i64
    %c2 = arith.constant 2 : i64
    %many = arith.cmpi sge, %np, %c2 : i64
    %b2 = arith.andi %big, %many : i1
    %par = scf.if %b2 -> (i1) {
      %m = llvm.call @sched_may_block() : () -> i1
      scf.yield %m : i1
    } else {
      %f0 = arith.constant false
      scf.yield %f0 : i1
    }
    %r = scf.if %par -> (i64) {
      %tb = arith.muli %np, %c8 : i64
      %tabs = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
      %nt = llvm.icmp "eq" %tabs, %null : !llvm.ptr
      %x = scf.if %nt -> (i64) {
        scf.yield %cm12 : i64
      } else {
        work.parallel_for %c0 to %np grain %c1 {
        ^bb0(%j: i64):
          func.call @count_job(%s, %offs, %n, %f, %d, %total, %np, %fq, %tabs, %j) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
          work.parallel_yield
        }
        %lost = scf.for %j = %c1 to %np step %c1 iter_args(%l = %c0) -> (i64) : i64 {
          %t = func.call @ldp(%tabs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %no = llvm.icmp "eq" %t, %null : !llvm.ptr
          %one = arith.extui %no : i1 to i64
          %l1 = arith.ori %l, %one : i64
          scf.yield %l1 : i64
        }
        %ok = arith.cmpi eq, %lost, %c0 : i64
        scf.if %ok {
          %size = arith.shli %c1, %f : i64
          %sl0 = arith.shrui %size, %c16 : i64
          %sl = arith.maxui %sl0, %c1 : i64
          work.parallel_for %c0 to %sl grain %c1 {
          ^bb0(%j: i64):
            func.call @merge_job(%tabs, %np, %f, %j) : (!llvm.ptr, i64, i64, i64) -> ()
            work.parallel_yield
          }
        }
        scf.for %j = %c1 to %np step %c1 : i64 {
          %t = func.call @ldp(%tabs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %has = llvm.icmp "ne" %t, %null : !llvm.ptr
          scf.if %has {
            llvm.call @free(%t) : (!llvm.ptr) -> ()
          }
        }
        llvm.call @free(%tabs) : (!llvm.ptr) -> ()
        %v = arith.select %ok, %c0, %cm12 : i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    } else {
      func.call @count_range(%s, %offs, %n, %f, %d, %c0, %total, %fq) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // FASTCOVER_selectSegment over the d-mers [begin, end) of s: the window of
  // at most kd d-mers maximising the summed frequency fq of its distinct
  // d-mers (sf counts the window's d-mers, all zero on entry and exit).
  // Zeroes fq for the chosen d-mers.  Returns (first d-mer, end d-mer,
  // score).
  func.func private @select_segment(%s: !llvm.ptr, %fq: !llvm.ptr, %sf: !llvm.ptr, %begin: i64, %end: i64,
                                    %f: i64, %d: i64, %kd: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kd1 = arith.addi %kd, %c1 : i64
    %w:6 = scf.while (%ab = %begin, %ae = %begin, %sc = %c0, %bb = %begin, %be = %begin, %bs = %c0)
        : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64) {
      %more = arith.cmpi slt, %ae, %end : i64
      scf.condition(%more) %ab, %ae, %sc, %bb, %be, %bs : i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%xab: i64, %xae: i64, %xsc: i64, %xbb: i64, %xbe: i64, %xbs: i64):
      %h = func.call @dmer(%s, %xae, %f, %d) : (!llvm.ptr, i64, i64, i64) -> i64
      %cnt = func.call @ld32(%sf, %h) : (!llvm.ptr, i64) -> i64
      %fr = func.call @ld32(%fq, %h) : (!llvm.ptr, i64) -> i64
      %new = arith.cmpi eq, %cnt, %c0 : i64
      %add = arith.select %new, %fr, %c0 : i64
      %sc1 = arith.addi %xsc, %add : i64
      %cnt1 = arith.addi %cnt, %c1 : i64
      func.call @st32(%sf, %h, %cnt1) : (!llvm.ptr, i64, i64) -> ()
      %ae1 = arith.addi %xae, %c1 : i64
      %wid = arith.subi %ae1, %xab : i64
      %full = arith.cmpi eq, %wid, %kd1 : i64
      %r:2 = scf.if %full -> (i64, i64) {
        %dh = func.call @dmer(%s, %xab, %f, %d) : (!llvm.ptr, i64, i64, i64) -> i64
        %dc0 = func.call @ld32(%sf, %dh) : (!llvm.ptr, i64) -> i64
        %dc = arith.subi %dc0, %c1 : i64
        func.call @st32(%sf, %dh, %dc) : (!llvm.ptr, i64, i64) -> ()
        %gone = arith.cmpi eq, %dc, %c0 : i64
        %dfq = func.call @ld32(%fq, %dh) : (!llvm.ptr, i64) -> i64
        %sub = arith.select %gone, %dfq, %c0 : i64
        %sc2 = arith.subi %sc1, %sub : i64
        %ab1 = arith.addi %xab, %c1 : i64
        scf.yield %ab1, %sc2 : i64, i64
      } else {
        scf.yield %xab, %sc1 : i64, i64
      }
      %better = arith.cmpi ugt, %r#1, %xbs : i64
      %nbb = arith.select %better, %r#0, %xbb : i64
      %nbe = arith.select %better, %ae1, %xbe : i64
      %nbs = arith.select %better, %r#1, %xbs : i64
      scf.yield %r#0, %ae1, %r#1, %nbb, %nbe, %nbs : i64, i64, i64, i64, i64, i64
    }
    scf.for %p = %w#0 to %end step %c1 : i64 {
      %dh = func.call @dmer(%s, %p, %f, %d) : (!llvm.ptr, i64, i64, i64) -> i64
      %dc0 = func.call @ld32(%sf, %dh) : (!llvm.ptr, i64) -> i64
      %dc = arith.subi %dc0, %c1 : i64
      func.call @st32(%sf, %dh, %dc) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.for %p = %w#3 to %w#4 step %c1 : i64 {
      %h = func.call @dmer(%s, %p, %f, %d) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @st32(%fq, %h, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    return %w#3, %w#4, %w#5 : i64, i64, i64
  }


  // One candidate's dictionary: epochs over the total training bytes of s
  // with segments of k bytes (fq: its own frequency copy, consumed; sf:
  // zeroed scratch), written formatted to dict.  Length or -22.
  func.func private @build(%s: !llvm.ptr, %total: i64, %fq: !llvm.ptr, %sf: !llvm.ptr, %f: i64, %d: i64, %k: i64,
                           %ccap: i64, %dict: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c128 = arith.constant 128 : i64
    %c136 = arith.constant 136 : i64
    %c140 = arith.constant 140 : i64
    %c144 = arith.constant 144 : i64
    %chdr = arith.constant 148 : i64
    %cmagic = arith.constant 3962610743 : i64
    %cm22 = arith.constant -22 : i64
    %false = arith.constant false
    %true = arith.constant true
    %d1 = arith.subi %d, %c1 : i64
    %kd = arith.subi %k, %d1 : i64
    %nbd = arith.subi %total, %d1 : i64
    // Epochs (FASTCOVER_computeEpochs, one pass).
    %num0 = arith.divui %ccap, %k : i64
    %num1 = arith.maxsi %num0, %c1 : i64
    %size0 = arith.divui %nbd, %num1 : i64
    %minsz = arith.muli %k, %c10 : i64
    %small = arith.cmpi slt, %size0, %minsz : i64
    %size1 = arith.minsi %minsz, %nbd : i64
    %size = arith.select %small, %size1, %size0 : i64
    %num2 = arith.divui %nbd, %size : i64
    %num = arith.select %small, %num2, %num1 : i64
    %n8 = arith.shrui %num, %c3 : i64
    %z1 = arith.minsi %n8, %c100 : i64
    %maxzero = arith.maxsi %z1, %c10 : i64
    %body = llvm.getelementptr %dict[%chdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %L:4 = scf.while (%tail = %ccap, %ep = %c0, %zr = %c0, %stop = %false) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
      %room = arith.cmpi sgt, %tail, %c0 : i64
      %live = arith.cmpi slt, %zr, %maxzero : i64
      %go0 = arith.xori %stop, %true : i1
      %g1 = arith.andi %room, %live : i1
      %go = arith.andi %g1, %go0 : i1
      scf.condition(%go) %tail, %ep, %zr, %stop : i64, i64, i64, i1
    } do {
    ^bb0(%xt: i64, %xep: i64, %xzr: i64, %xst: i1):
      %eb = arith.muli %xep, %size : i64
      %ee = arith.addi %eb, %size : i64
      %seg:3 = func.call @select_segment(%s, %fq, %sf, %eb, %ee, %f, %d, %kd)
          : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i64)
      %ep1 = arith.addi %xep, %c1 : i64
      %ep2 = arith.remui %ep1, %num : i64
      %zero = arith.cmpi eq, %seg#2, %c0 : i64
      %res:3 = scf.if %zero -> (i64, i64, i1) {
        %zr1 = arith.addi %xzr, %c1 : i64
        scf.yield %xt, %zr1, %false : i64, i64, i1
      } else {
        %span = arith.subi %seg#1, %seg#0 : i64
        %len0 = arith.addi %span, %d1 : i64
        %slen = arith.minsi %len0, %xt : i64
        %short = arith.cmpi slt, %slen, %d : i64
        %res2:3 = scf.if %short -> (i64, i64, i1) {
          scf.yield %xt, %c0, %true : i64, i64, i1
        } else {
          %t2 = arith.subi %xt, %slen : i64
          %dp = llvm.getelementptr %body[%t2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %sp = llvm.getelementptr %s[%seg#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u = llvm.call @memcpy(%dp, %sp, %slen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          scf.yield %t2, %c0, %false : i64, i64, i1
        }
        scf.yield %res2#0, %res2#1, %res2#2 : i64, i64, i1
      }
      scf.yield %res#0, %ep2, %res#1, %res#2 : i64, i64, i64, i1
    }
    %content = arith.subi %ccap, %L#0 : i64
    %tiny = arith.cmpi slt, %content, %c8 : i64
    %r = scf.if %tiny -> (i64) {
      scf.yield %cm22 : i64
    } else {
      %cs = llvm.getelementptr %body[%L#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u1 = llvm.call @memmove(%body, %cs, %content) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @wr32(%dict, %c0, %cmagic) : (!llvm.ptr, i64, i64) -> ()
      func.call @wr32(%dict, %c4, %id) : (!llvm.ptr, i64, i64) -> ()
      %ent = llvm.mlir.addressof @zd_entropy : !llvm.ptr
      %dent = llvm.getelementptr %dict[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u2 = llvm.call @memcpy(%dent, %ent, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @wr32(%dict, %c136, %c1) : (!llvm.ptr, i64, i64) -> ()
      func.call @wr32(%dict, %c140, %c4) : (!llvm.ptr, i64, i64) -> ()
      func.call @wr32(%dict, %c144, %c8) : (!llvm.ptr, i64, i64) -> ()
      %n = arith.addi %chdr, %content : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Candidate c (d = 6 for c < 5, else 8; k = 50 + 487 (c mod 5)): its
  // dictionary into dbufs[c cap ..] and (score, length) into res[2 c ..]:
  // score = total compressed size of the test samples [t0, t1) (at byte
  // offset toff), -1 when the candidate fails (length: its error).
  func.func private @cand_job(%s: !llvm.ptr, %sizes: !llvm.ptr, %total: i64, %t0: i64, %t1: i64, %toff: i64,
                              %tmax: i64, %fq6: !llvm.ptr, %fq8: !llvm.ptr, %f: i64, %ccap: i64, %cap: i64,
                              %id: i64, %dbufs: !llvm.ptr, %res: !llvm.ptr, %c: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c50 = arith.constant 50 : i64
    %c487 = arith.constant 487 : i64
    %c512 = arith.constant 512 : i64
    %cm1 = arith.constant -1 : i64
    %cm12 = arith.constant -12 : i64
    %cm22 = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hi = arith.cmpi uge, %c, %c5 : i64
    %d = arith.select %hi, %c8, %c6 : i64
    %src = llvm.select %hi, %fq8, %fq6 : i1, !llvm.ptr
    %j = arith.remui %c, %c5 : i64
    %kj = arith.muli %j, %c487 : i64
    %k = arith.addi %kj, %c50 : i64
    %r0 = arith.muli %c, %c2 : i64
    %r1 = arith.addi %r0, %c1 : i64
    %db0 = arith.muli %c, %cap : i64
    %db = llvm.getelementptr %dbufs[%db0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fits = arith.cmpi ule, %k, %ccap : i64
    scf.if %fits {
      %tsz = arith.shli %c4, %f : i64
      %t7 = arith.shrui %tmax, %c7 : i64
      %ob0 = arith.addi %tmax, %t7 : i64
      %ocap = arith.addi %ob0, %c512 : i64
      %fq = llvm.call @alloc(%tsz) : (i64) -> !llvm.ptr
      %sf = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
      %out = llvm.call @alloc(%ocap) : (i64) -> !llvm.ptr
      %n0 = llvm.icmp "eq" %fq, %null : !llvm.ptr
      %n1 = llvm.icmp "eq" %sf, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %out, %null : !llvm.ptr
      %o0 = arith.ori %n0, %n1 : i1
      %oom = arith.ori %o0, %n2 : i1
      scf.if %oom {
        func.call @st64(%res, %r0, %cm1) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%res, %r1, %cm12) : (!llvm.ptr, i64, i64) -> ()
      } else {
        %u = llvm.call @memcpy(%fq, %src, %tsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %dl = func.call @build(%s, %total, %fq, %sf, %f, %d, %k, %ccap, %db, %id) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi sgt, %dl, %c0 : i64
        %score = scf.if %ok -> (i64) {
          %w:2 = scf.for %i = %t0 to %t1 step %c1 iter_args(%off = %toff, %acc = %c0) -> (i64, i64) : i64 {
            %z = func.call @ld64(%sizes, %i) : (!llvm.ptr, i64) -> i64
            %live = arith.cmpi sge, %acc, %c0 : i64
            %a1 = scf.if %live -> (i64) {
              %sp = llvm.getelementptr %s[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %lv = arith.constant 3 : i64
              %cz = llvm.call @zstd_compress_dict(%out, %ocap, %sp, %z, %lv, %db, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
              %bad = arith.cmpi slt, %cz, %c0 : i64
              %sum = arith.addi %acc, %cz : i64
              %v = arith.select %bad, %cm1, %sum : i64
              scf.yield %v : i64
            } else {
              scf.yield %acc : i64
            }
            %off1 = arith.addi %off, %z : i64
            scf.yield %off1, %a1 : i64, i64
          }
          scf.yield %w#1 : i64
        } else {
          scf.yield %cm1 : i64
        }
        func.call @st64(%res, %r0, %score) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%res, %r1, %dl) : (!llvm.ptr, i64, i64) -> ()
      }
      %h0 = llvm.icmp "ne" %fq, %null : !llvm.ptr
      scf.if %h0 {
        llvm.call @free(%fq) : (!llvm.ptr) -> ()
      }
      %h1 = llvm.icmp "ne" %sf, %null : !llvm.ptr
      scf.if %h1 {
        llvm.call @free(%sf) : (!llvm.ptr) -> ()
      }
      %h2 = llvm.icmp "ne" %out, %null : !llvm.ptr
      scf.if %h2 {
        llvm.call @free(%out) : (!llvm.ptr) -> ()
      }
    } else {
      func.call @st64(%res, %r0, %cm1) : (!llvm.ptr, i64, i64) -> ()
      func.call @st64(%res, %r1, %cm22) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @zdict_id(%dict: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cmagic = arith.constant 3962610743 : i64
    %big = arith.cmpi sge, %len, %c8 : i64
    %r = scf.if %big -> (i64) {
      %m = func.call @rd32(%dict, %c0) : (!llvm.ptr, i64) -> i64
      %fmt = arith.cmpi eq, %m, %cmagic : i64
      %id = func.call @rd32(%dict, %c4) : (!llvm.ptr, i64) -> i64
      %v = arith.select %fmt, %id, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @zdict_train(%samples: !llvm.ptr, %sizes: !llvm.ptr, %ns: i64, %dict: !llvm.ptr, %cap: i64, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %chdr = arith.constant 148 : i64
    %cmax = arith.constant 4294967295 : i64
    %cm1 = arith.constant -1 : i64
    %cm12 = arith.constant -12 : i64
    %cm22 = arith.constant -22 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %nok = arith.cmpi sge, %ns, %c1 : i64
    %count = arith.select %nok, %ns, %c0 : i64
    // Training samples: the first max(1, 3/4 n); the rest test (all of
    // them when none remain).
    %q3 = arith.muli %count, %c3 : i64
    %q4 = arith.divui %q3, %c4 : i64
    %ntr0 = arith.maxui %q4, %c1 : i64
    %ntr = arith.minui %ntr0, %count : i64
    %nte = arith.subi %count, %ntr : i64
    %alltest = arith.cmpi eq, %nte, %c0 : i64
    %t0 = arith.select %alltest, %c0, %ntr : i64
    %sums:3 = scf.for %i = %c0 to %count step %c1 iter_args(%acc = %c0, %tt = %c0, %mx = %c0) -> (i64, i64, i64) : i64 {
      %z = func.call @ld64(%sizes, %i) : (!llvm.ptr, i64) -> i64
      %acc1 = arith.addi %acc, %z : i64
      %istr = arith.cmpi ult, %i, %ntr : i64
      %ztr = arith.select %istr, %z, %c0 : i64
      %tt1 = arith.addi %tt, %ztr : i64
      %iste = arith.cmpi uge, %i, %t0 : i64
      %zte = arith.select %iste, %z, %c0 : i64
      %mx1 = arith.maxui %mx, %zte : i64
      scf.yield %acc1, %tt1, %mx1 : i64, i64, i64
    }
    %toff = arith.select %alltest, %c0, %sums#1 : i64
    %idz = arith.cmpi eq, %id, %c0 : i64
    %idbig = arith.cmpi ugt, %id, %cmax : i64
    %capsmall = arith.cmpi slt, %cap, %c256 : i64
    %few = arith.cmpi slt, %sums#1, %c8 : i64
    %nbad = arith.xori %nok, %true : i1
    %b1 = arith.ori %nbad, %idz : i1
    %b2 = arith.ori %b1, %idbig : i1
    %b3 = arith.ori %b2, %capsmall : i1
    %bad = arith.ori %b3, %few : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %cm22 : i64
    } else {
      %ccap = arith.subi %cap, %chdr : i64
      %lz = math.ctlz %sums#1 : i64
      %bl = arith.subi %c64, %lz : i64
      %f0 = arith.addi %bl, %c1 : i64
      %f1 = arith.maxsi %f0, %c12 : i64
      %f = arith.minsi %f1, %c20 : i64
      %tsz = arith.shli %c4, %f : i64
      %ntr1 = arith.addi %ntr, %c1 : i64
      %ob = arith.muli %ntr1, %c8 : i64
      %ncand = arith.constant 10 : i64
      %dbb = arith.muli %ncand, %cap : i64
      %rb = arith.muli %ncand, %c16 : i64
      %offs = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
      %fq6 = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
      %fq8 = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
      %dbufs = llvm.call @alloc(%dbb) : (i64) -> !llvm.ptr
      %res = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
      %m0 = llvm.icmp "eq" %offs, %null : !llvm.ptr
      %m1 = llvm.icmp "eq" %fq6, %null : !llvm.ptr
      %m2 = llvm.icmp "eq" %fq8, %null : !llvm.ptr
      %m3 = llvm.icmp "eq" %dbufs, %null : !llvm.ptr
      %m4 = llvm.icmp "eq" %res, %null : !llvm.ptr
      %o1 = arith.ori %m0, %m1 : i1
      %o2 = arith.ori %o1, %m2 : i1
      %o3 = arith.ori %o2, %m3 : i1
      %oom = arith.ori %o3, %m4 : i1
      %r2 = scf.if %oom -> (i64) {
        scf.yield %cm12 : i64
      } else {
        %e = scf.for %i = %c0 to %ntr step %c1 iter_args(%o = %c0) -> (i64) : i64 {
          func.call @st64(%offs, %i, %o) : (!llvm.ptr, i64, i64) -> ()
          %z = func.call @ld64(%sizes, %i) : (!llvm.ptr, i64) -> i64
          %on = arith.addi %o, %z : i64
          scf.yield %on : i64
        }
        func.call @st64(%offs, %ntr, %e) : (!llvm.ptr, i64, i64) -> ()
        %e6 = func.call @count_freqs(%samples, %offs, %ntr, %sums#1, %f, %c6, %fq6) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
        %e8 = func.call @count_freqs(%samples, %offs, %ntr, %sums#1, %f, %c8, %fq8) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
        %eor = arith.ori %e6, %e8 : i64
        %cok = arith.cmpi eq, %eor, %c0 : i64
        %x = scf.if %cok -> (i64) {
          %par = llvm.call @sched_may_block() : () -> i1
          scf.if %par {
            work.parallel_for %c0 to %ncand grain %c1 {
            ^bb0(%c: i64):
              func.call @cand_job(%samples, %sizes, %sums#1, %t0, %count, %toff, %sums#2, %fq6, %fq8, %f, %ccap, %cap, %id, %dbufs, %res, %c)
                  : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
              work.parallel_yield
            }
          } else {
            scf.for %c = %c0 to %ncand step %c1 : i64 {
              func.call @cand_job(%samples, %sizes, %sums#1, %t0, %count, %toff, %sums#2, %fq6, %fq8, %f, %ccap, %cap, %id, %dbufs, %res, %c)
                  : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
            }
          }
          // Best: the smallest score, the earliest on ties; else the first
          // candidate's error.
          %best:3 = scf.for %c = %c0 to %ncand step %c1 iter_args(%bi = %cm1, %bs = %cm1, %err = %c0) -> (i64, i64, i64) : i64 {
            %r0 = arith.muli %c, %c2 : i64
            %r1 = arith.addi %r0, %c1 : i64
            %sc = func.call @ld64(%res, %r0) : (!llvm.ptr, i64) -> i64
            %dl = func.call @ld64(%res, %r1) : (!llvm.ptr, i64) -> i64
            %ok = arith.cmpi sge, %sc, %c0 : i64
            %none = arith.cmpi slt, %bi, %c0 : i64
            %lt = arith.cmpi slt, %sc, %bs : i64
            %bt = arith.ori %none, %lt : i1
            %take = arith.andi %ok, %bt : i1
            %nbi = arith.select %take, %c, %bi : i64
            %nbs = arith.select %take, %sc, %bs : i64
            %noerr = arith.cmpi eq, %err, %c0 : i64
            %fail = arith.cmpi slt, %sc, %c0 : i64
            %rec = arith.andi %noerr, %fail : i1
            %nerr = arith.select %rec, %dl, %err : i64
            scf.yield %nbi, %nbs, %nerr : i64, i64, i64
          }
          %found = arith.cmpi sge, %best#0, %c0 : i64
          %y = scf.if %found -> (i64) {
            %r0 = arith.muli %best#0, %c2 : i64
            %r1 = arith.addi %r0, %c1 : i64
            %dl = func.call @ld64(%res, %r1) : (!llvm.ptr, i64) -> i64
            %bo = arith.muli %best#0, %cap : i64
            %bp = llvm.getelementptr %dbufs[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %u = llvm.call @memcpy(%dict, %bp, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            scf.yield %dl : i64
          } else {
            scf.yield %best#2 : i64
          }
          scf.yield %y : i64
        } else {
          scf.yield %cm12 : i64
        }
        scf.yield %x : i64
      }
      %h0 = llvm.icmp "ne" %offs, %null : !llvm.ptr
      scf.if %h0 {
        llvm.call @free(%offs) : (!llvm.ptr) -> ()
      }
      %h1 = llvm.icmp "ne" %fq6, %null : !llvm.ptr
      scf.if %h1 {
        llvm.call @free(%fq6) : (!llvm.ptr) -> ()
      }
      %h2 = llvm.icmp "ne" %fq8, %null : !llvm.ptr
      scf.if %h2 {
        llvm.call @free(%fq8) : (!llvm.ptr) -> ()
      }
      %h3 = llvm.icmp "ne" %dbufs, %null : !llvm.ptr
      scf.if %h3 {
        llvm.call @free(%dbufs) : (!llvm.ptr) -> ()
      }
      %h4 = llvm.icmp "ne" %res, %null : !llvm.ptr
      scf.if %h4 {
        llvm.call @free(%res) : (!llvm.ptr) -> ()
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
