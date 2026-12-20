// Typed tables: multi-column i64 collections with cross-column transforms
// and a multi-column cost model (spec §12.3, §41.2, §41.6).
//
// A table is an i64 column object (class @ASSET_COL_I64) whose head kind
// word carries k = 2..16 columns per row (@KIND_COLS_SHIFT,
// store/object.mlir obj_create_table): its bytes are the rows, row-major,
// k little-endian i64 values each, and every write, append and cut is a
// whole number of rows.  obj_read, obj_append, snapshots, clones and the
// cleaner treat it as any column object; only the encoding of its chunks
// and the column scans differ.
//
// Chunk encoding (typed extent type @TCOL_TAB, guest/layout/tcol.mlir):
// chunk c holds values c x 8192 .. c x 8192 + 8191 of the row-major array,
// so a row may straddle two chunks; value i of the chunk belongs to column
// (phase + i) mod k with phase = (c x 8192) mod k, and the header records k
// and phase, so every chunk decodes on its own.  The values are split into
// the k columns and each column is packed in blocks of 1024 by the
// FastLanes frame-of-reference layout of single columns
// (lib/compress/ffor.mlir), either as its values (@TCOL_XPLAIN) or as the
// wrapping difference from the same row's value of a reference column
// (@TCOL_XDIFF; a value whose row has no reference value in the chunk, at
// a straddling edge, keeps the value itself).  This is the cross-column
// "multi-column compression" of the FastLanes file format (Afroozeh,
// Boncz et al., PVLDB 18(11) 2025, [F16]): correlated columns
// (timestamps of an event's start and end, a counter and a counter
// derived from it, a value repeated in another column) pack in the bits
// of their difference.  A reference column is always plain, so a value
// depends on at most one other column (no chains: spec §41.6 bounded
// restart information).  Every block summary keeps the column values'
// own range besides the code frame, so a scan rejects or accepts blocks
// of a transformed column without its reference.  A column has about 8192 / k
// values per chunk and its last block packs a whole block's 16 w words
// (the FastLanes layout has no partial rows), so a table of k > 8 columns
// packs half-empty blocks; the size estimates below count those words,
// and a chunk that does not store smaller than raw is stored raw.
//
// Multi-column cost model (spec §41.6: the dependency is a real read
// cost).  Per chunk and column j the encoder measures the packed size of
// j plain, P_j, and of j minus every other column r, D_jr (exact: frames
// of every block, O(k n) per chunk), and prices a transform as
//   saving(j, r) = (P_j - D_jr) (w + R d) - R q n_r u
// with w, d the device's write and read time per byte (the measured
// EWMAs of the byte codec model, store/codec.mlir st_codec_stat 7, 10, or
// the fixed `obj codec` value), R = @CODEC_READS expected decodes per
// write, n_r the reference's values in the chunk, u the unpack time per
// value (an EWMA of the reference decodes scans actually pay, measured
// with the task's CPU clock; @TCOL_UNPACK_PRIOR per block before the
// first) and q the fraction of table reads that project one column
// (one-column scans and sums, which must also unpack the reference,
// against whole-chunk decodes such as obj_read, which decode it anyway;
// counted since boot, Laplace-smoothed).  Transforms are chosen greedily
// by largest positive saving with no column both transformed and a
// reference (O(k^3) per chunk).  A slow device makes the denser
// difference win; a fast device, a fast cache or one-column scans keep
// columns independent.
//
// Immutable groups and a bounded mutable tail (store/object.mlir): a
// column or table chunk is written as an immutable typed extent, the
// group, except that an append of under 512 bytes at the end of the
// object's last chunk, when the chunk stays partial, is stored as a delta
// record of the appended bytes on the chunk's existing extent
// (@tcol_stats::@tails), so a stream of small appends writes the appended
// bytes instead of re-encoding and rewriting the whole chunk.  The delta
// chain is bounded like every delta chain (2048 bytes and
// @DELTA_DEPTH_MAX records, spec §14.3): beyond the bound, at the append
// that fills the chunk, on any other write and when the cleaner merges
// the chunk's deltas, the chunk is rewritten whole and encoded again.  A
// chunk with a delta is scanned in decoded form (base and records merged,
// obj_chunk_load).

// Scans and sums of one column (obj_tab_scan, obj_tab_sum, shell `obj col
// scan|sum <id> ... <col>`) run per chunk on the encoded form like
// store/tcol.mlir's: a block is rejected or accepted from its value range,
// a plain block compares packed codes (ffor_select), a difference block
// adds the reference (decoded once per chunk, counted in @refdec and
// timed for u) to its unpacked codes.  A sum adds n base + codes per block
// (ffor_sum); a difference column's sum is the sum of its codes plus the
// reference's codes over the aligned rows, so only the reference's edge
// blocks are unpacked.  A chunk that is cached, raw, or deduplicated with
// an extent of another layout (another k or phase) is read decoded.
//
// API:
//   tcol_tab_encode(st, src, llen, ctype, chunk, dst, cap) -> stored |
//       -1 (not smaller than cap, or not a table chunk); ctype =
//       @TCOL_TAB | k << 8, chunk = the chunk's index in the object
//   tcol_tab_decode(src, slen, dst, llen) -> llen | -EBADMSG | -ENOMEM
//       (store/tcol.mlir tcol_decode for @TCOL_TAB extents)
//   obj_tab_scan(st, oid, col, lo, hi, sel, max) -> matching rows | err:
//       the first max row numbers (ascending) whose column col (signed)
//       lies in [lo, hi]; -EINVAL when oid is not a table or col >= k
//   obj_tab_sum(st, oid, col, out) -> rows | err; *out = the wrapping sum
// Complexity: encode O(k n) for n values; decode O(n); a scan or sum
// O(chunks log N) lookups plus per chunk one stored read and O(1) per
// decided block, O(1024) per compared block and O(n / k) once for a
// difference column's reference.  Scratch: 72 KiB per encode, 8 KiB per
// decode, 82 KiB per scan or sum.
module {
  // Unpack ns per 1024-value block (EWMA, 0 before the first sample) and
  // the projection counters of q (since boot, all volumes).
  llvm.mlir.global internal @unpack_ns(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @proj_one(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @proj_all(0 : i64) {alignment = 8 : i64} : i64

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ffor_frame(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @ffor_width(i64, i64) -> i64
  llvm.func @ffor_pack(!llvm.ptr, i64, i64, i64, !llvm.ptr)
  llvm.func @ffor_unpack(!llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @ffor_select(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ffor_sum(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @st_codec_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_cpu_ns() -> i64
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @obj_col_chunks(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @obj_chunk_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @cache_release(!llvm.ptr)
  func.func private @tcol_open(!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
  llvm.func @tcol_close(i64, !llvm.ptr)
  func.func private @tcol_chunk(!llvm.ptr, i64) -> (i64, i64, !llvm.ptr)
  llvm.func @tcol_stats_of(!llvm.ptr) -> !llvm.ptr
  llvm.func @tcol_bump(!llvm.ptr, i64)

  // ---- geometry --------------------------------------------------------------
  func.func private @at8(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %q : !llvm.ptr
  }
  func.func private @byte(%p: !llvm.ptr, %o: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }
  // Column j's descriptor in the stored bytes.
  func.func private @tcol_at(%src: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %hs = layout.size @tcol_hdr
    %ts = layout.size @tcol_thdr
    %cs = layout.size @tcol_tcol
    %o0 = arith.addi %hs, %ts : i64
    %o1 = arith.muli %j, %cs : i64
    %o = arith.addi %o0, %o1 : i64
    %p = func.call @byte(%src, %o) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // Header bytes of a chunk of k columns and nblk blocks.
  func.func private @hdr_bytes(%k: i64, %nblk: i64) -> i64 {
    %hs = layout.size @tcol_hdr
    %ts = layout.size @tcol_thdr
    %cs = layout.size @tcol_tcol
    %bs = layout.size @tcol_tblk
    %a = arith.muli %k, %cs : i64
    %b = arith.muli %nblk, %bs : i64
    %h0 = arith.addi %hs, %ts : i64
    %h1 = arith.addi %h0, %a : i64
    %h = arith.addi %h1, %b : i64
    return %h : i64
  }
  // Block summary b (counted over every column) of a chunk of k columns.
  func.func private @tblk_at(%src: !llvm.ptr, %k: i64, %b: i64) -> !llvm.ptr {
    %o = func.call @hdr_bytes(%k, %b) : (i64, i64) -> i64
    %p = func.call @byte(%src, %o) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // First chunk position of column j: (j - phase) mod k.
  func.func private @first_of(%k: i64, %phase: i64, %j: i64) -> i64 {
    %a = arith.addi %j, %k : i64
    %b = arith.subi %a, %phase : i64
    %r = arith.remui %b, %k : i64
    return %r : i64
  }
  // Values of column j (first position f) among n.
  func.func private @rows_of(%k: i64, %n: i64, %f: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %some = arith.cmpi ugt, %n, %f : i64
    %a = arith.subi %n, %f : i64
    %km1 = arith.subi %k, %c1 : i64
    %b = arith.addi %a, %km1 : i64
    %q = arith.divui %b, %k : i64
    %r = arith.select %some, %q, %c0 : i64
    return %r : i64
  }
  // Index shift from column j's value t to its row's value in column r:
  // (f_j - j - f_r + r) / k, in {-1, 0, 1}.
  func.func private @shift_of(%k: i64, %phase: i64, %j: i64, %r: i64) -> i64 {
    %fj = func.call @first_of(%k, %phase, %j) : (i64, i64, i64) -> i64
    %fr = func.call @first_of(%k, %phase, %r) : (i64, i64, i64) -> i64
    %a = arith.subi %fj, %j : i64
    %b = arith.subi %fr, %r : i64
    %d = arith.subi %a, %b : i64
    %q = arith.divsi %d, %k : i64
    return %q : i64
  }
  // Values in block b of a column of `rows` values.
  func.func private @blk_len(%rows: i64, %b: i64) -> i64 {
    %kb = layout.constant @TCOL_BLOCK
    %first = arith.muli %b, %kb : i64
    %left = arith.subi %rows, %first : i64
    %m = arith.minui %left, %kb : i64
    return %m : i64
  }
  func.func private @nblk_of(%rows: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %kb = layout.constant @TCOL_BLOCK
    %km1 = arith.subi %kb, %c1 : i64
    %a = arith.addi %rows, %km1 : i64
    %r = arith.divui %a, %kb : i64
    return %r : i64
  }
  // (min, max, width) of m values.
  func.func private @frame(%p: !llvm.ptr, %m: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %fr = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @ffor_frame(%p, %m, %fr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %mn = llvm.load %fr : !llvm.ptr -> i64
    %f1 = func.call @at8(%fr, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %mx = llvm.load %f1 : !llvm.ptr -> i64
    %w = llvm.call @ffor_width(%mn, %mx) : (i64, i64) -> i64
    return %mn, %mx, %w : i64, i64, i64
  }
  // Value of column r at index u (rows_r values at vr), 0 outside.
  func.func private @refval(%vr: !llvm.ptr, %rows: i64, %u: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ge = arith.cmpi sge, %u, %c0 : i64
    %lt = arith.cmpi slt, %u, %rows : i64
    %ok = arith.andi %ge, %lt : i1
    %v = scf.if %ok -> (i64) {
      %p = func.call @at8(%vr, %u) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %p : !llvm.ptr -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %v : i64
  }
  // out[t] = vj[t0 + t] - (reference of that row, 0 when absent), t < m.
  func.func private @resid(%vj: !llvm.ptr, %vr: !llvm.ptr, %rr: i64, %delta: i64, %t0: i64, %m: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %t = %c0 to %m step %c1 : i64 {
      %tt = arith.addi %t0, %t : i64
      %pv = func.call @at8(%vj, %tt) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %pv : !llvm.ptr -> i64
      %u = arith.addi %tt, %delta : i64
      %x = func.call @refval(%vr, %rr, %u) : (!llvm.ptr, i64, i64) -> i64
      %d = arith.subi %v, %x : i64
      %po = func.call @at8(%out, %t) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %d, %po : i64, !llvm.ptr
    }
    return
  }
  // Packed bytes of column vj (rows values) as itself (vr null) or minus
  // column vr: the sum of 128 w over its blocks.
  func.func private @col_bytes(%vj: !llvm.ptr, %rows: i64, %vr: !llvm.ptr, %rr: i64, %delta: i64, %res: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %kb = layout.constant @TCOL_BLOCK
    %null = llvm.mlir.zero : !llvm.ptr
    %plain = llvm.icmp "eq" %vr, %null : !llvm.ptr
    %nb = func.call @nblk_of(%rows) : (i64) -> i64
    %r = scf.for %b = %c0 to %nb step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %m = func.call @blk_len(%rows, %b) : (i64, i64) -> i64
      %t0 = arith.muli %b, %kb : i64
      %src = scf.if %plain -> (!llvm.ptr) {
        %p = func.call @at8(%vj, %t0) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %p : !llvm.ptr
      } else {
        func.call @resid(%vj, %vr, %rr, %delta, %t0, %m, %res) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
        scf.yield %res : !llvm.ptr
      }
      %fr:3 = func.call @frame(%src, %m) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %bytes = arith.muli %fr#2, %c128 : i64
      %a2 = arith.addi %acc, %bytes : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }
  // Unpack ns per block in use (measured EWMA, else the prior).
  func.func private @unpack_cost() -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @unpack_ns : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %prior = layout.constant @TCOL_UNPACK_PRIOR
    %none = arith.cmpi eq, %v, %c0 : i64
    %r = arith.select %none, %prior, %v : i64
    return %r : i64
  }
  // Records one reference decode of nblk blocks that took ns.
  func.func private @note_unpack(%ns: i64, %nblk: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %some = arith.cmpi ugt, %nblk, %c0 : i64
    %pos = arith.cmpi sgt, %ns, %c0 : i64
    %ok = arith.andi %some, %pos : i1
    scf.if %ok {
      %per = arith.divui %ns, %nblk : i64
      %g = llvm.mlir.addressof @unpack_ns : !llvm.ptr
      %old = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %first = arith.cmpi eq, %old, %c0 : i64
      %o7 = arith.muli %old, %c7 : i64
      %s = arith.addi %o7, %per : i64
      %avg = arith.shrui %s, %c3 : i64
      %nv = arith.select %first, %per, %avg : i64
      llvm.store %nv, %g atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }
  func.func private @count(%which: i1) {
    %c1 = arith.constant 1 : i64
    %a = llvm.mlir.addressof @proj_one : !llvm.ptr
    %b = llvm.mlir.addressof @proj_all : !llvm.ptr
    %p = llvm.select %which, %a, %b : i1, !llvm.ptr
    %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    return
  }

  // ---- encode ----------------------------------------------------------------
  func.func @tcol_tab_encode(%s: !llvm.ptr, %src: !llvm.ptr, %llen: i64, %ctype: i64, %chunk: i64, %dst: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = layout.constant @TCOL_BLOCK
    %kc = layout.constant @TCOL_CHUNK
    %kmax = layout.constant @TCOL_TAB_MAXK
    %ktab = layout.constant @TCOL_TAB
    %k0 = arith.shrui %ctype, %c8 : i64
    %k = arith.andi %k0, %c255 : i64
    %ty = arith.andi %ctype, %c255 : i64
    %istab = arith.cmpi eq, %ty, %ktab : i64
    %kge = arith.cmpi uge, %k, %c2 : i64
    %kle = arith.cmpi ule, %k, %kmax : i64
    %lo7 = arith.andi %llen, %c7 : i64
    %aligned = arith.cmpi eq, %lo7, %c0 : i64
    %pos = arith.cmpi sgt, %llen, %c0 : i64
    %o1 = arith.andi %istab, %kge : i1
    %o2 = arith.andi %kle, %aligned : i1
    %o3 = arith.andi %o1, %o2 : i1
    %ok = arith.andi %o3, %pos : i1
    %r = scf.if %ok -> (i64) {
      %n = arith.shrui %llen, %c3 : i64
      %p0 = arith.muli %chunk, %kc : i64
      %phase = arith.remui %p0, %k : i64
      // Scratch: the columns one after another (n values), one block of
      // codes.
      %vb = arith.shli %n, %c3 : i64
      %bk8 = arith.muli %kb, %c8 : i64
      %sb = arith.addi %vb, %bk8 : i64
      %scr = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %scr, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %res = func.call @byte(%scr, %vb) : (!llvm.ptr, i64) -> !llvm.ptr
        // Per column: start in scr, rows, plain bytes, transform, reference,
        // used-as-reference flag.
        %start = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %rows = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %pbytes = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %xf = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %refs = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %used = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %c256 = arith.constant 256 : i64
        %dbytes = llvm.alloca %c256 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        // Split into columns.
        %nblk = scf.for %j = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %f = func.call @first_of(%k, %phase, %j) : (i64, i64, i64) -> i64
          %rj = func.call @rows_of(%k, %n, %f) : (i64, i64, i64) -> i64
          %sj = scf.for %jj = %c0 to %j step %c1 iter_args(%a = %c0) -> (i64) : i64 {
            %p = func.call @at8(%rows, %jj) : (!llvm.ptr, i64) -> !llvm.ptr
            %v = llvm.load %p : !llvm.ptr -> i64
            %a2 = arith.addi %a, %v : i64
            scf.yield %a2 : i64
          }
          %ps = func.call @at8(%start, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %sj, %ps : i64, !llvm.ptr
          %pr = func.call @at8(%rows, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %rj, %pr : i64, !llvm.ptr
          %vj = func.call @at8(%scr, %sj) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.for %t = %c0 to %rj step %c1 : i64 {
            %kt = arith.muli %t, %k : i64
            %i = arith.addi %f, %kt : i64
            %pi = func.call @at8(%src, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %v = llvm.load %pi : !llvm.ptr -> i64
            %po = func.call @at8(%vj, %t) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %v, %po : i64, !llvm.ptr
          }
          %pxf = func.call @at8(%xf, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %c0, %pxf : i64, !llvm.ptr
          %pu = func.call @at8(%used, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %c0, %pu : i64, !llvm.ptr
          %pref = func.call @at8(%refs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %c0, %pref : i64, !llvm.ptr
          %nbj = func.call @nblk_of(%rj) : (i64) -> i64
          %acc2 = arith.addi %acc, %nbj : i64
          scf.yield %acc2 : i64
        }
        // Exact packed sizes: plain, and minus every other column.
        scf.for %j = %c0 to %k step %c1 : i64 {
          %ps = func.call @at8(%start, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %sj = llvm.load %ps : !llvm.ptr -> i64
          %pr = func.call @at8(%rows, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %rj = llvm.load %pr : !llvm.ptr -> i64
          %vj = func.call @at8(%scr, %sj) : (!llvm.ptr, i64) -> !llvm.ptr
          %pb = func.call @col_bytes(%vj, %rj, %null, %c0, %c0, %res) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
          %pp = func.call @at8(%pbytes, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %pb, %pp : i64, !llvm.ptr
          scf.for %rc = %c0 to %k step %c1 : i64 {
            %same = arith.cmpi eq, %rc, %j : i64
            %db = scf.if %same -> (i64) {
              scf.yield %pb : i64
            } else {
              %psr = func.call @at8(%start, %rc) : (!llvm.ptr, i64) -> !llvm.ptr
              %sr = llvm.load %psr : !llvm.ptr -> i64
              %prr = func.call @at8(%rows, %rc) : (!llvm.ptr, i64) -> !llvm.ptr
              %rr = llvm.load %prr : !llvm.ptr -> i64
              %vr = func.call @at8(%scr, %sr) : (!llvm.ptr, i64) -> !llvm.ptr
              %dl = func.call @shift_of(%k, %phase, %j, %rc) : (i64, i64, i64, i64) -> i64
              %y = func.call @col_bytes(%vj, %rj, %vr, %rr, %dl, %res) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
              scf.yield %y : i64
            }
            %jk = arith.muli %j, %c16 : i64
            %ji = arith.addi %jk, %rc : i64
            %pd = func.call @at8(%dbytes, %ji) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %db, %pd : i64, !llvm.ptr
          }
        }
        // The cost model's prices (ns per byte, ns per value) and q.
        %cw = arith.constant 7 : i64
        %cr = arith.constant 10 : i64
        %wk = llvm.call @st_codec_stat(%s, %cw) : (!llvm.ptr, i64) -> i64
        %rk = llvm.call @st_codec_stat(%s, %cr) : (!llvm.ptr, i64) -> i64
        %reads = layout.constant @CODEC_READS
        %rdk = arith.muli %reads, %rk : i64
        %devk = arith.addi %wk, %rdk : i64
        %devf = arith.uitofp %devk : i64 to f64
        %kib = arith.constant 1024.0 : f64
        %perb = arith.divf %devf, %kib : f64
        %un = func.call @unpack_cost() : () -> i64
        %unf = arith.uitofp %un : i64 to f64
        %kbf = arith.uitofp %kb : i64 to f64
        %perv = arith.divf %unf, %kbf : f64
        %ga = llvm.mlir.addressof @proj_one : !llvm.ptr
        %gb = llvm.mlir.addressof @proj_all : !llvm.ptr
        %na = llvm.load %ga atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %nbb = llvm.load %gb atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %na1 = arith.addi %na, %c1 : i64
        %tot0 = arith.addi %na, %nbb : i64
        %tot = arith.addi %tot0, %c2 : i64
        %naf = arith.uitofp %na1 : i64 to f64
        %totf = arith.uitofp %tot : i64 to f64
        %q = arith.divf %naf, %totf : f64
        %readsf = arith.uitofp %reads : i64 to f64
        %rq = arith.mulf %readsf, %q : f64
        %rqu = arith.mulf %rq, %perv : f64
        // Greedy choice: the largest positive saving among columns neither
        // transformed nor a reference, with a plain reference.
        %zf = arith.constant 0.0 : f64
        scf.for %it = %c0 to %k step %c1 : i64 {
          %best:3 = scf.for %j = %c0 to %k step %c1 iter_args(%bs = %zf, %bj = %cm1, %br = %cm1) -> (f64, i64, i64) : i64 {
            %pxj = func.call @at8(%xf, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %xj = llvm.load %pxj : !llvm.ptr -> i64
            %puj = func.call @at8(%used, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %uj = llvm.load %puj : !llvm.ptr -> i64
            %freej0 = arith.ori %xj, %uj : i64
            %freej = arith.cmpi eq, %freej0, %c0 : i64
            %pp = func.call @at8(%pbytes, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %pb = llvm.load %pp : !llvm.ptr -> i64
            %inner:3 = scf.for %rc = %c0 to %k step %c1 iter_args(%s2 = %bs, %j2 = %bj, %r2 = %br) -> (f64, i64, i64) : i64 {
              %pxr = func.call @at8(%xf, %rc) : (!llvm.ptr, i64) -> !llvm.ptr
              %xr = llvm.load %pxr : !llvm.ptr -> i64
              %plainr = arith.cmpi eq, %xr, %c0 : i64
              %other = arith.cmpi ne, %rc, %j : i64
              %e0 = arith.andi %freej, %plainr : i1
              %elig = arith.andi %e0, %other : i1
              %jk = arith.muli %j, %c16 : i64
              %ji = arith.addi %jk, %rc : i64
              %pd = func.call @at8(%dbytes, %ji) : (!llvm.ptr, i64) -> !llvm.ptr
              %db = llvm.load %pd : !llvm.ptr -> i64
              %prr = func.call @at8(%rows, %rc) : (!llvm.ptr, i64) -> !llvm.ptr
              %rr = llvm.load %prr : !llvm.ptr -> i64
              %pbf = arith.uitofp %pb : i64 to f64
              %dbf = arith.uitofp %db : i64 to f64
              %gain = arith.subf %pbf, %dbf : f64
              %io = arith.mulf %gain, %perb : f64
              %rrf = arith.uitofp %rr : i64 to f64
              %dep = arith.mulf %rqu, %rrf : f64
              %sv = arith.subf %io, %dep : f64
              %better = arith.cmpf ogt, %sv, %s2 : f64
              %take = arith.andi %elig, %better : i1
              %s3 = arith.select %take, %sv, %s2 : f64
              %j3 = arith.select %take, %j, %j2 : i64
              %r3 = arith.select %take, %rc, %r2 : i64
              scf.yield %s3, %j3, %r3 : f64, i64, i64
            }
            scf.yield %inner#0, %inner#1, %inner#2 : f64, i64, i64
          }
          %found = arith.cmpi sge, %best#1, %c0 : i64
          scf.if %found {
            %pxj = func.call @at8(%xf, %best#1) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %c1, %pxj : i64, !llvm.ptr
            %pref = func.call @at8(%refs, %best#1) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %best#2, %pref : i64, !llvm.ptr
            %pu = func.call @at8(%used, %best#2) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %c1, %pu : i64, !llvm.ptr
          }
        }
        // Emit: headers, then every column's blocks.
        %hb = func.call @hdr_bytes(%k, %nblk) : (i64, i64) -> i64
        %room = arith.cmpi ule, %hb, %cap : i64
        %e = scf.if %room -> (i64) {
          %magic = layout.constant @TCOL_MAGIC
          %m32 = arith.trunci %magic : i64 to i32
          %t32 = arith.trunci %ktab : i64 to i32
          %n32 = arith.trunci %n : i64 to i32
          %b32 = arith.trunci %nblk : i64 to i32
          layout.store %m32, %dst, @tcol_hdr::@magic : i32, !llvm.ptr
          layout.store %t32, %dst, @tcol_hdr::@type : i32, !llvm.ptr
          layout.store %n32, %dst, @tcol_hdr::@count : i32, !llvm.ptr
          layout.store %b32, %dst, @tcol_hdr::@nblk : i32, !llvm.ptr
          %hs = layout.size @tcol_hdr
          %th = func.call @byte(%dst, %hs) : (!llvm.ptr, i64) -> !llvm.ptr
          %k16 = arith.trunci %k : i64 to i16
          %ph16 = arith.trunci %phase : i64 to i16
          %z32 = arith.constant 0 : i32
          layout.store %k16, %th, @tcol_thdr::@k : i16, !llvm.ptr
          layout.store %ph16, %th, @tcol_thdr::@phase : i16, !llvm.ptr
          layout.store %z32, %th, @tcol_thdr::@pad : i32, !llvm.ptr
          %fin:2 = scf.for %j = %c0 to %k step %c1 iter_args(%at = %hb, %bi = %c0) -> (i64, i64) : i64 {
            %ps = func.call @at8(%start, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %sj = llvm.load %ps : !llvm.ptr -> i64
            %pr = func.call @at8(%rows, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %rj = llvm.load %pr : !llvm.ptr -> i64
            %pxj = func.call @at8(%xf, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %xj = llvm.load %pxj : !llvm.ptr -> i64
            %pref = func.call @at8(%refs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %rf = llvm.load %pref : !llvm.ptr -> i64
            %nbj = func.call @nblk_of(%rj) : (i64) -> i64
            %tc = func.call @tcol_at(%dst, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %x16 = arith.trunci %xj : i64 to i16
            %r16 = arith.trunci %rf : i64 to i16
            %nb16 = arith.trunci %nbj : i64 to i16
            %bi16 = arith.trunci %bi : i64 to i16
            %rj32 = arith.trunci %rj : i64 to i32
            layout.store %x16, %tc, @tcol_tcol::@xform : i16, !llvm.ptr
            layout.store %r16, %tc, @tcol_tcol::@ref : i16, !llvm.ptr
            layout.store %nb16, %tc, @tcol_tcol::@nblk : i16, !llvm.ptr
            layout.store %bi16, %tc, @tcol_tcol::@first : i16, !llvm.ptr
            layout.store %rj32, %tc, @tcol_tcol::@rows : i32, !llvm.ptr
            layout.store %z32, %tc, @tcol_tcol::@pad : i32, !llvm.ptr
            %diff = arith.cmpi ne, %xj, %c0 : i64
            %vj = func.call @at8(%scr, %sj) : (!llvm.ptr, i64) -> !llvm.ptr
            %psr = func.call @at8(%start, %rf) : (!llvm.ptr, i64) -> !llvm.ptr
            %sr = llvm.load %psr : !llvm.ptr -> i64
            %prr = func.call @at8(%rows, %rf) : (!llvm.ptr, i64) -> !llvm.ptr
            %rr = llvm.load %prr : !llvm.ptr -> i64
            %vr = func.call @at8(%scr, %sr) : (!llvm.ptr, i64) -> !llvm.ptr
            %dl = func.call @shift_of(%k, %phase, %j, %rf) : (i64, i64, i64, i64) -> i64
            %w:2 = scf.for %b = %c0 to %nbj step %c1 iter_args(%a = %at, %bb = %bi) -> (i64, i64) : i64 {
              %live = arith.cmpi sge, %a, %c0 : i64
              %y = scf.if %live -> (i64) {
                %m = func.call @blk_len(%rj, %b) : (i64, i64) -> i64
                %t0 = arith.muli %b, %kb : i64
                %pv = func.call @at8(%vj, %t0) : (!llvm.ptr, i64) -> !llvm.ptr
                %vf:3 = func.call @frame(%pv, %m) : (!llvm.ptr, i64) -> (i64, i64, i64)
                %codes = scf.if %diff -> (!llvm.ptr) {
                  func.call @resid(%vj, %vr, %rr, %dl, %t0, %m, %res) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
                  scf.yield %res : !llvm.ptr
                } else {
                  scf.yield %pv : !llvm.ptr
                }
                %cf:3 = func.call @frame(%codes, %m) : (!llvm.ptr, i64) -> (i64, i64, i64)
                %pw = arith.muli %cf#2, %c128 : i64
                %need = arith.addi %a, %pw : i64
                %fits = arith.cmpi ule, %need, %cap : i64
                %z = scf.if %fits -> (i64) {
                  %pp = func.call @byte(%dst, %a) : (!llvm.ptr, i64) -> !llvm.ptr
                  llvm.call @ffor_pack(%codes, %m, %cf#0, %cf#2, %pp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
                  %gb2 = arith.addi %bb, %b : i64
                  %tb = func.call @tblk_at(%dst, %k, %gb2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
                  layout.store %vf#0, %tb, @tcol_tblk::@vmin : i64, !llvm.ptr
                  layout.store %vf#1, %tb, @tcol_tblk::@vmax : i64, !llvm.ptr
                  layout.store %cf#0, %tb, @tcol_tblk::@cmin : i64, !llvm.ptr
                  layout.store %cf#1, %tb, @tcol_tblk::@cmax : i64, !llvm.ptr
                  %a32 = arith.trunci %a : i64 to i32
                  layout.store %a32, %tb, @tcol_tblk::@off : i32, !llvm.ptr
                  %w16 = arith.trunci %cf#2 : i64 to i16
                  layout.store %w16, %tb, @tcol_tblk::@width : i16, !llvm.ptr
                  %z16 = arith.constant 0 : i16
                  layout.store %z16, %tb, @tcol_tblk::@pad : i16, !llvm.ptr
                  scf.yield %need : i64
                } else {
                  scf.yield %cm1 : i64
                }
                scf.yield %z : i64
              } else {
                scf.yield %a : i64
              }
              scf.yield %y, %bb : i64, i64
            }
            %bi2 = arith.addi %bi, %nbj : i64
            scf.yield %w#0, %bi2 : i64, i64
          }
          // Kept only when smaller than the raw values.
          %small = arith.cmpi slt, %fin#0, %llen : i64
          %okk = arith.cmpi sgt, %fin#0, %c0 : i64
          %keep = arith.andi %small, %okk : i1
          %y = arith.select %keep, %fin#0, %cm1 : i64
          scf.if %keep {
            %cs = llvm.call @tcol_stats_of(%s) : (!llvm.ptr) -> !llvm.ptr
            %has = llvm.icmp "ne" %cs, %null : !llvm.ptr
            scf.if %has {
              %c5 = arith.constant 5 : i64
              %c6 = arith.constant 6 : i64
              llvm.call @tcol_bump(%cs, %c5) : (!llvm.ptr, i64) -> ()
              scf.for %j = %c0 to %k step %c1 : i64 {
                %pxj = func.call @at8(%xf, %j) : (!llvm.ptr, i64) -> !llvm.ptr
                %xj = llvm.load %pxj : !llvm.ptr -> i64
                %d = arith.cmpi ne, %xj, %c0 : i64
                scf.if %d {
                  llvm.call @tcol_bump(%cs, %c6) : (!llvm.ptr, i64) -> ()
                }
              }
            }
          }
          scf.yield %y : i64
        } else {
          scf.yield %cm1 : i64
        }
        llvm.call @free(%scr) : (!llvm.ptr) -> ()
        scf.yield %e : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // ---- validation and decode -------------------------------------------------
  // Validates the stored bytes of a table chunk of llen logical bytes:
  // (k, phase) | (-EBADMSG, 0).  Every column, block, frame and packed
  // range lies inside the bytes, a difference column's reference is plain.
  func.func private @check(%src: !llvm.ptr, %slen: i64, %llen: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c128 = arith.constant 128 : i64
    %ebad = arith.constant -74 : i64
    %hs = layout.size @tcol_hdr
    %ts = layout.size @tcol_thdr
    %h0 = arith.addi %hs, %ts : i64
    %big = arith.cmpi uge, %slen, %h0 : i64
    %r:2 = scf.if %big -> (i64, i64) {
      %mg32 = layout.load %src, @tcol_hdr::@magic : !llvm.ptr -> i32
      %t32 = layout.load %src, @tcol_hdr::@type : !llvm.ptr -> i32
      %n32 = layout.load %src, @tcol_hdr::@count : !llvm.ptr -> i32
      %b32 = layout.load %src, @tcol_hdr::@nblk : !llvm.ptr -> i32
      %mg = arith.extui %mg32 : i32 to i64
      %t = arith.extui %t32 : i32 to i64
      %n = arith.extui %n32 : i32 to i64
      %nblk = arith.extui %b32 : i32 to i64
      %th = func.call @byte(%src, %hs) : (!llvm.ptr, i64) -> !llvm.ptr
      %k16 = layout.load %th, @tcol_thdr::@k : !llvm.ptr -> i16
      %ph16 = layout.load %th, @tcol_thdr::@phase : !llvm.ptr -> i16
      %k = arith.extui %k16 : i16 to i64
      %phase = arith.extui %ph16 : i16 to i64
      %kmag = layout.constant @TCOL_MAGIC
      %ktab = layout.constant @TCOL_TAB
      %kmax = layout.constant @TCOL_TAB_MAXK
      %okm = arith.cmpi eq, %mg, %kmag : i64
      %okt = arith.cmpi eq, %t, %ktab : i64
      %n8 = arith.shli %n, %c3 : i64
      %okn = arith.cmpi eq, %n8, %llen : i64
      %okk0 = arith.cmpi uge, %k, %c2 : i64
      %okk1 = arith.cmpi ule, %k, %kmax : i64
      %okp = arith.cmpi ult, %phase, %k : i64
      %hb = func.call @hdr_bytes(%k, %nblk) : (i64, i64) -> i64
      %okh = arith.cmpi ule, %hb, %slen : i64
      %a1 = arith.andi %okm, %okt : i1
      %a2 = arith.andi %okn, %okk0 : i1
      %a3 = arith.andi %okk1, %okp : i1
      %a4 = arith.andi %a1, %a2 : i1
      %a5 = arith.andi %a3, %okh : i1
      %head = arith.andi %a4, %a5 : i1
      %good = scf.if %head -> (i1) {
        %cols:2 = scf.for %j = %c0 to %k step %c1 iter_args(%ok = %head, %bi = %c0) -> (i1, i64) : i64 {
          %tc = func.call @tcol_at(%src, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %x16 = layout.load %tc, @tcol_tcol::@xform : !llvm.ptr -> i16
          %r16 = layout.load %tc, @tcol_tcol::@ref : !llvm.ptr -> i16
          %nb16 = layout.load %tc, @tcol_tcol::@nblk : !llvm.ptr -> i16
          %f16 = layout.load %tc, @tcol_tcol::@first : !llvm.ptr -> i16
          %rw32 = layout.load %tc, @tcol_tcol::@rows : !llvm.ptr -> i32
          %xj = arith.extui %x16 : i16 to i64
          %rf = arith.extui %r16 : i16 to i64
          %nbj = arith.extui %nb16 : i16 to i64
          %fj = arith.extui %f16 : i16 to i64
          %rj = arith.extui %rw32 : i32 to i64
          %f = func.call @first_of(%k, %phase, %j) : (i64, i64, i64) -> i64
          %want = func.call @rows_of(%k, %n, %f) : (i64, i64, i64) -> i64
          %wnb = func.call @nblk_of(%want) : (i64) -> i64
          %okr = arith.cmpi eq, %rj, %want : i64
          %oknb = arith.cmpi eq, %nbj, %wnb : i64
          %okf = arith.cmpi eq, %fj, %bi : i64
          %plain = arith.cmpi eq, %xj, %c0 : i64
          %isd = arith.cmpi eq, %xj, %c1 : i64
          %refin = arith.cmpi ult, %rf, %k : i64
          %refne = arith.cmpi ne, %rf, %j : i64
          %rsafe = arith.select %refin, %rf, %c0 : i64
          %tr = func.call @tcol_at(%src, %rsafe) : (!llvm.ptr, i64) -> !llvm.ptr
          %rx16 = layout.load %tr, @tcol_tcol::@xform : !llvm.ptr -> i16
          %rx = arith.extui %rx16 : i16 to i64
          %rplain = arith.cmpi eq, %rx, %c0 : i64
          %d1 = arith.andi %isd, %refin : i1
          %d2 = arith.andi %refne, %rplain : i1
          %dok = arith.andi %d1, %d2 : i1
          %xok = arith.ori %plain, %dok : i1
          %b1 = arith.andi %okr, %oknb : i1
          %b2 = arith.andi %okf, %xok : i1
          %b3 = arith.andi %b1, %b2 : i1
          %cok = arith.andi %ok, %b3 : i1
          %bi2 = arith.addi %bi, %nbj : i64
          scf.yield %cok, %bi2 : i1, i64
        }
        %okall = arith.cmpi eq, %cols#1, %nblk : i64
        %c0ok = arith.andi %cols#0, %okall : i1
        %blks = scf.if %c0ok -> (i1) {
          %all = scf.for %b = %c0 to %nblk step %c1 iter_args(%ok = %c0ok) -> (i1) : i64 {
            %tb = func.call @tblk_at(%src, %k, %b) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            %vmn = layout.load %tb, @tcol_tblk::@vmin : !llvm.ptr -> i64
            %vmx = layout.load %tb, @tcol_tblk::@vmax : !llvm.ptr -> i64
            %cmn = layout.load %tb, @tcol_tblk::@cmin : !llvm.ptr -> i64
            %cmx = layout.load %tb, @tcol_tblk::@cmax : !llvm.ptr -> i64
            %o32 = layout.load %tb, @tcol_tblk::@off : !llvm.ptr -> i32
            %w16 = layout.load %tb, @tcol_tblk::@width : !llvm.ptr -> i16
            %off = arith.extui %o32 : i32 to i64
            %w = arith.extui %w16 : i16 to i64
            %ww = llvm.call @ffor_width(%cmn, %cmx) : (i64, i64) -> i64
            %okw = arith.cmpi eq, %w, %ww : i64
            %oc = arith.cmpi sle, %cmn, %cmx : i64
            %ov = arith.cmpi sle, %vmn, %vmx : i64
            %oa0 = arith.andi %off, %c7 : i64
            %oa = arith.cmpi eq, %oa0, %c0 : i64
            %ol = arith.cmpi uge, %off, %hb : i64
            %pw = arith.muli %w, %c128 : i64
            %pend = arith.addi %off, %pw : i64
            %oe = arith.cmpi ule, %pend, %slen : i64
            %p1 = arith.andi %okw, %oc : i1
            %p2 = arith.andi %ov, %oa : i1
            %p3 = arith.andi %ol, %oe : i1
            %p4 = arith.andi %p1, %p2 : i1
            %p5 = arith.andi %p4, %p3 : i1
            %ok2 = arith.andi %ok, %p5 : i1
            scf.yield %ok2 : i1
          }
          scf.yield %all : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.yield %blks : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %rk = arith.select %good, %k, %ebad : i64
      %rp = arith.select %good, %phase, %c0 : i64
      scf.yield %rk, %rp : i64, i64
    } else {
      scf.yield %ebad, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Column j's descriptor of validated bytes: (xform, ref, nblk, first
  // block, rows).
  func.func private @coldesc(%src: !llvm.ptr, %j: i64) -> (i64, i64, i64, i64, i64) {
    %tc = func.call @tcol_at(%src, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %x16 = layout.load %tc, @tcol_tcol::@xform : !llvm.ptr -> i16
    %r16 = layout.load %tc, @tcol_tcol::@ref : !llvm.ptr -> i16
    %nb16 = layout.load %tc, @tcol_tcol::@nblk : !llvm.ptr -> i16
    %f16 = layout.load %tc, @tcol_tcol::@first : !llvm.ptr -> i16
    %rw32 = layout.load %tc, @tcol_tcol::@rows : !llvm.ptr -> i32
    %x = arith.extui %x16 : i16 to i64
    %r = arith.extui %r16 : i16 to i64
    %nb = arith.extui %nb16 : i16 to i64
    %f = arith.extui %f16 : i16 to i64
    %rw = arith.extui %rw32 : i32 to i64
    return %x, %r, %nb, %f, %rw : i64, i64, i64, i64, i64
  }
  // Unpacks block gb (1024 codes, frame base) into out.
  func.func private @unpack(%src: !llvm.ptr, %k: i64, %gb: i64, %out: !llvm.ptr) {
    %tb = func.call @tblk_at(%src, %k, %gb) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %cmn = layout.load %tb, @tcol_tblk::@cmin : !llvm.ptr -> i64
    %o32 = layout.load %tb, @tcol_tblk::@off : !llvm.ptr -> i32
    %w16 = layout.load %tb, @tcol_tblk::@width : !llvm.ptr -> i16
    %off = arith.extui %o32 : i32 to i64
    %w = arith.extui %w16 : i16 to i64
    %pp = func.call @byte(%src, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ffor_unpack(%pp, %w, %cmn, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    return
  }
  // Decodes plain column r of validated bytes into out (its rows values).
  func.func private @decode_plain(%src: !llvm.ptr, %k: i64, %r: i64, %out: !llvm.ptr, %scr: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %kb = layout.constant @TCOL_BLOCK
    %d:5 = func.call @coldesc(%src, %r) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    scf.for %b = %c0 to %d#2 step %c1 : i64 {
      %gb = arith.addi %d#3, %b : i64
      func.call @unpack(%src, %k, %gb, %scr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      %m = func.call @blk_len(%d#4, %b) : (i64, i64) -> i64
      %t0 = arith.muli %b, %kb : i64
      %po = func.call @at8(%out, %t0) : (!llvm.ptr, i64) -> !llvm.ptr
      %mb = arith.muli %m, %c8 : i64
      %cp = llvm.call @memcpy(%po, %scr, %mb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  func.func @tcol_tab_decode(%src: !llvm.ptr, %slen: i64, %dst: !llvm.ptr, %llen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = layout.constant @TCOL_BLOCK
    %chk:2 = func.call @check(%src, %slen, %llen) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ok = arith.cmpi sge, %chk#0, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %k = arith.addi %chk#0, %c0 : i64
      %phase = arith.addi %chk#1, %c0 : i64
      %n = arith.shrui %llen, %c3 : i64
      %sb = arith.muli %kb, %c8 : i64
      %scr = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %scr, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        // Plain columns first: a difference column reads its reference's
        // decoded values from dst.
        %c2 = arith.constant 2 : i64
        scf.for %pass = %c0 to %c2 step %c1 : i64 {
          scf.for %j = %c0 to %k step %c1 : i64 {
            %d:5 = func.call @coldesc(%src, %j) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
            %now = arith.cmpi eq, %d#0, %pass : i64
            scf.if %now {
              %f = func.call @first_of(%k, %phase, %j) : (i64, i64, i64) -> i64
              %rdel = arith.subi %d#1, %j : i64
              %diff = arith.cmpi ne, %d#0, %c0 : i64
              scf.for %b = %c0 to %d#2 step %c1 : i64 {
                %gb = arith.addi %d#3, %b : i64
                func.call @unpack(%src, %k, %gb, %scr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
                %m = func.call @blk_len(%d#4, %b) : (i64, i64) -> i64
                %t0 = arith.muli %b, %kb : i64
                scf.for %t = %c0 to %m step %c1 : i64 {
                  %tt = arith.addi %t0, %t : i64
                  %kt = arith.muli %tt, %k : i64
                  %i = arith.addi %f, %kt : i64
                  %pc = func.call @at8(%scr, %t) : (!llvm.ptr, i64) -> !llvm.ptr
                  %code = llvm.load %pc : !llvm.ptr -> i64
                  %ri = arith.addi %i, %rdel : i64
                  %ge = arith.cmpi sge, %ri, %c0 : i64
                  %lt = arith.cmpi slt, %ri, %n : i64
                  %in0 = arith.andi %ge, %lt : i1
                  %in = arith.andi %in0, %diff : i1
                  %rv = scf.if %in -> (i64) {
                    %pr = func.call @at8(%dst, %ri) : (!llvm.ptr, i64) -> !llvm.ptr
                    %y = llvm.load %pr : !llvm.ptr -> i64
                    scf.yield %y : i64
                  } else {
                    scf.yield %c0 : i64
                  }
                  %v = arith.addi %code, %rv : i64
                  %pd = func.call @at8(%dst, %i) : (!llvm.ptr, i64) -> !llvm.ptr
                  llvm.store %v, %pd : i64, !llvm.ptr
                }
              }
            }
          }
        }
        llvm.call @free(%scr) : (!llvm.ptr) -> ()
        %f = arith.constant false
        func.call @count(%f) : (i1) -> ()
        scf.yield %llen : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %chk#0 : i64
    }
    return %r : i64
  }

  // ---- table geometry -------------------------------------------------------------
  // (chunks | err, k, rows) of table oid: its chunk records into *arrp.
  func.func private @table(%s: !llvm.ptr, %oid: i64, %arrp: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c15 = arith.constant 15 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %hsz = layout.size @ohead
    %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nch = llvm.call @obj_col_chunks(%s, %oid, %head, %arrp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %kind = layout.load %head, @ohead::@kind : !llvm.ptr -> i64
    %kcs = layout.constant @KIND_CLASS_SHIFT
    %cl0 = arith.shrui %kind, %kcs : i64
    %cl = arith.andi %cl0, %c255 : i64
    %kci = layout.constant @ASSET_COL_I64
    %isi = arith.cmpi eq, %cl, %kci : i64
    %kks = layout.constant @KIND_COLS_SHIFT
    %k0 = arith.shrui %kind, %kks : i64
    %km1 = arith.andi %k0, %c15 : i64
    %k = arith.addi %km1, %c1 : i64
    %multi = arith.cmpi ugt, %k, %c1 : i64
    %istab = arith.andi %isi, %multi : i1
    %size = layout.load %head, @ohead::@size : !llvm.ptr -> i64
    %n = arith.shrui %size, %c3 : i64
    %rows = arith.divui %n, %k : i64
    %ok = arith.cmpi sge, %nch, %c0 : i64
    %true = arith.constant true
    %nott = arith.xori %istab, %true : i1
    %notab = arith.andi %ok, %nott : i1
    %r = arith.select %notab, %einval, %nch : i64
    return %r, %k, %rows : i64, i64, i64
  }
  // One table chunk (its @pc record pc, cnt values), opened for a scan or
  // sum: (kind, pointer) as tcol_open (1 resident decoded values, 2
  // validated stored bytes of this table's layout, 3 owned decoded values,
  // or err); tcol_close(kind, pointer).  A typed extent of another layout
  // (another k or phase, shared by deduplication) is loaded decoded.
  func.func private @open_chunk(%s: !llvm.ptr, %shard: i64, %pc: !llvm.ptr, %cnt: i64, %k: i64, %phase: i64) -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ktab = layout.constant @TCOL_TAB
    %op:3 = func.call @tcol_open(%s, %shard, %pc, %ktab) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
    %isenc = arith.cmpi eq, %op#0, %c2 : i64
    %r:2 = scf.if %isenc -> (i64, !llvm.ptr) {
      %cb = arith.shli %cnt, %c3 : i64
      %chk:2 = func.call @check(%op#1, %op#2, %cb) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %sk = arith.cmpi eq, %chk#0, %k : i64
      %sp = arith.cmpi eq, %chk#1, %phase : i64
      %same = arith.andi %sk, %sp : i1
      %x:2 = scf.if %same -> (i64, !llvm.ptr) {
        scf.yield %c2, %op#1 : i64, !llvm.ptr
      } else {
        llvm.call @tcol_close(%op#0, %op#1) : (i64, !llvm.ptr) -> ()
        %c64k = arith.constant 65536 : i64
        %b = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
        %nob = llvm.icmp "eq" %b, %null : !llvm.ptr
        %y:2 = scf.if %nob -> (i64, !llvm.ptr) {
          scf.yield %enomem, %null : i64, !llvm.ptr
        } else {
          %l = llvm.call @obj_chunk_load(%s, %shard, %pc, %b) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
          %lok = arith.cmpi eq, %l, %c0 : i64
          scf.if %lok {
          } else {
            llvm.call @free(%b) : (!llvm.ptr) -> ()
          }
          %kk = arith.select %lok, %c3, %l : i64
          %bp = llvm.select %lok, %b, %null : i1, !llvm.ptr
          scf.yield %kk, %bp : i64, !llvm.ptr
        }
        scf.yield %y#0, %y#1 : i64, !llvm.ptr
      }
      scf.yield %x#0, %x#1 : i64, !llvm.ptr
    } else {
      scf.yield %op#0, %op#1 : i64, !llvm.ptr
    }
    return %r#0, %r#1 : i64, !llvm.ptr
  }

  // Appends row number `row` as match `total` (kept below max).
  func.func private @emit(%sel: !llvm.ptr, %max: i64, %total: i64, %row: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %room = arith.cmpi ult, %total, %max : i64
    scf.if %room {
      %p = func.call @at8(%sel, %total) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %row, %p : i64, !llvm.ptr
    }
    %t = arith.addi %total, %c1 : i64
    return %t : i64
  }
  func.func private @inrange(%v: i64, %lo: i64, %hi: i64) -> i1 {
    %a = arith.cmpi sge, %v, %lo : i64
    %b = arith.cmpi sle, %v, %hi : i64
    %x = arith.andi %a, %b : i1
    return %x : i1
  }
  // Decodes reference column r of validated bytes into ref (once per
  // chunk), timing it for the cost model's u.
  func.func private @load_ref(%cs: !llvm.ptr, %src: !llvm.ptr, %k: i64, %r: i64, %ref: !llvm.ptr, %scr: !llvm.ptr) {
    %c7 = arith.constant 7 : i64
    %t0 = llvm.call @st_cpu_ns() : () -> i64
    func.call @decode_plain(%src, %k, %r, %ref, %scr) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    %t1 = llvm.call @st_cpu_ns() : () -> i64
    %ns = arith.subi %t1, %t0 : i64
    %d:5 = func.call @coldesc(%src, %r) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    func.call @note_unpack(%ns, %d#2) : (i64, i64) -> ()
    llvm.call @tcol_bump(%cs, %c7) : (!llvm.ptr, i64) -> ()
    return
  }

  // Scans column col of the validated table chunk src (chunk values from
  // global value position p0): matches appended after total; new total.
  func.func private @scan_chunk(%cs: !llvm.ptr, %src: !llvm.ptr, %k: i64, %phase: i64, %n: i64, %col: i64, %p0: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %total: i64, %scr: !llvm.ptr, %ref: !llvm.ptr, %sel16: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %kb = layout.constant @TCOL_BLOCK
    %d:5 = func.call @coldesc(%src, %col) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %f = func.call @first_of(%k, %phase, %col) : (i64, i64, i64) -> i64
    %pf = arith.addi %p0, %f : i64
    %row0 = arith.divui %pf, %k : i64
    %diff = arith.cmpi ne, %d#0, %c0 : i64
    %dl = func.call @shift_of(%k, %phase, %col, %d#1) : (i64, i64, i64, i64) -> i64
    %fr = func.call @first_of(%k, %phase, %d#1) : (i64, i64, i64) -> i64
    %rr = func.call @rows_of(%k, %n, %fr) : (i64, i64, i64) -> i64
    %modep = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %valid = arith.cmpi sle, %lo, %hi : i64
    %res:2 = scf.for %b = %c0 to %d#2 step %c1 iter_args(%t = %total, %have = %false) -> (i64, i1) : i64 {
      %gb = arith.addi %d#3, %b : i64
      %tb = func.call @tblk_at(%src, %k, %gb) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %vmn = layout.load %tb, @tcol_tblk::@vmin : !llvm.ptr -> i64
      %vmx = layout.load %tb, @tcol_tblk::@vmax : !llvm.ptr -> i64
      %m = func.call @blk_len(%d#4, %b) : (i64, i64) -> i64
      %t0 = arith.muli %b, %kb : i64
      %rb = arith.addi %row0, %t0 : i64
      %below = arith.cmpi slt, %hi, %vmn : i64
      %above = arith.cmpi sgt, %lo, %vmx : i64
      %inv = arith.xori %valid, %true : i1
      %m0 = arith.ori %below, %above : i1
      %miss = arith.ori %m0, %inv : i1
      %cl = arith.cmpi sle, %lo, %vmn : i64
      %ch = arith.cmpi sge, %hi, %vmx : i64
      %all = arith.andi %cl, %ch : i1
      %mode0 = arith.select %all, %c1, %c2 : i64
      %mode = arith.select %miss, %c0, %mode0 : i64
      %mi = arith.index_cast %mode : i64 to index
      %y:2 = scf.index_switch %mi -> i64, i1
      case 0 {
        scf.yield %t, %have : i64, i1
      }
      case 1 {
        %t2 = scf.for %u = %c0 to %m step %c1 iter_args(%tt = %t) -> (i64) : i64 {
          %row = arith.addi %rb, %u : i64
          %x = func.call @emit(%sel, %max, %tt, %row) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %t2, %have : i64, i1
      }
      default {
        %z:2 = scf.if %diff -> (i64, i1) {
          // Codes plus the row's reference value.
          %need = arith.xori %have, %true : i1
          scf.if %need {
            func.call @load_ref(%cs, %src, %k, %d#1, %ref, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
          }
          func.call @unpack(%src, %k, %gb, %scr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
          %t2 = scf.for %u = %c0 to %m step %c1 iter_args(%tt = %t) -> (i64) : i64 {
            %pc = func.call @at8(%scr, %u) : (!llvm.ptr, i64) -> !llvm.ptr
            %code = llvm.load %pc : !llvm.ptr -> i64
            %tu = arith.addi %t0, %u : i64
            %ui = arith.addi %tu, %dl : i64
            %rv = func.call @refval(%ref, %rr, %ui) : (!llvm.ptr, i64, i64) -> i64
            %v = arith.addi %code, %rv : i64
            %in = func.call @inrange(%v, %lo, %hi) : (i64, i64, i64) -> i1
            %t3 = scf.if %in -> (i64) {
              %row = arith.addi %rb, %u : i64
              %x = func.call @emit(%sel, %max, %tt, %row) : (!llvm.ptr, i64, i64, i64) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %tt : i64
            }
            scf.yield %t3 : i64
          }
          scf.yield %t2, %true : i64, i1
        } else {
          // Plain: the packed codes against the shifted range.
          %cmn = layout.load %tb, @tcol_tblk::@cmin : !llvm.ptr -> i64
          %cmx = layout.load %tb, @tcol_tblk::@cmax : !llvm.ptr -> i64
          %o32 = layout.load %tb, @tcol_tblk::@off : !llvm.ptr -> i32
          %w16 = layout.load %tb, @tcol_tblk::@width : !llvm.ptr -> i16
          %off = arith.extui %o32 : i32 to i64
          %w = arith.extui %w16 : i16 to i64
          %pp = func.call @byte(%src, %off) : (!llvm.ptr, i64) -> !llvm.ptr
          %kk = llvm.call @ffor_select(%pp, %w, %cmn, %cmx, %m, %lo, %hi, %sel16, %modep) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          %t2 = scf.for %i = %c0 to %kk step %c1 iter_args(%tt = %t) -> (i64) : i64 {
            %sp = llvm.getelementptr %sel16[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
            %s16 = llvm.load %sp : !llvm.ptr -> i16
            %sv = arith.extui %s16 : i16 to i64
            %row = arith.addi %rb, %sv : i64
            %x = func.call @emit(%sel, %max, %tt, %row) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %x : i64
          }
          scf.yield %t2, %have : i64, i1
        }
        scf.yield %z#0, %z#1 : i64, i1
      }
      llvm.call @tcol_bump(%cs, %mode) : (!llvm.ptr, i64) -> ()
      scf.yield %y#0, %y#1 : i64, i1
    }
    return %res#0 : i64
  }

  // Wrapping sum of values [a, b) of plain column r (validated bytes) from
  // its packed codes: whole blocks by ffor_sum, partial ones unpacked.
  func.func private @range_sum(%src: !llvm.ptr, %k: i64, %r: i64, %a: i64, %b: i64, %scr: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kb = layout.constant @TCOL_BLOCK
    %d:5 = func.call @coldesc(%src, %r) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %s = scf.for %bl = %c0 to %d#2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %m = func.call @blk_len(%d#4, %bl) : (i64, i64) -> i64
      %t0 = arith.muli %bl, %kb : i64
      %t1 = arith.addi %t0, %m : i64
      %lo = arith.maxsi %a, %t0 : i64
      %hi = arith.minsi %b, %t1 : i64
      %some = arith.cmpi slt, %lo, %hi : i64
      %whole0 = arith.cmpi eq, %lo, %t0 : i64
      %whole1 = arith.cmpi eq, %hi, %t1 : i64
      %whole = arith.andi %whole0, %whole1 : i1
      %gb = arith.addi %d#3, %bl : i64
      %add = scf.if %some -> (i64) {
        %y = scf.if %whole -> (i64) {
          %tb = func.call @tblk_at(%src, %k, %gb) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %cmn = layout.load %tb, @tcol_tblk::@cmin : !llvm.ptr -> i64
          %o32 = layout.load %tb, @tcol_tblk::@off : !llvm.ptr -> i32
          %w16 = layout.load %tb, @tcol_tblk::@width : !llvm.ptr -> i16
          %off = arith.extui %o32 : i32 to i64
          %w = arith.extui %w16 : i16 to i64
          %pp = func.call @byte(%src, %off) : (!llvm.ptr, i64) -> !llvm.ptr
          %x = llvm.call @ffor_sum(%pp, %w, %cmn, %m) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          func.call @unpack(%src, %k, %gb, %scr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
          %u0 = arith.subi %lo, %t0 : i64
          %u1 = arith.subi %hi, %t0 : i64
          %x = scf.for %u = %u0 to %u1 step %c1 iter_args(%z = %c0) -> (i64) : i64 {
            %p = func.call @at8(%scr, %u) : (!llvm.ptr, i64) -> !llvm.ptr
            %v = llvm.load %p : !llvm.ptr -> i64
            %z2 = arith.addi %z, %v : i64
            scf.yield %z2 : i64
          }
          scf.yield %x : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %acc2 = arith.addi %acc, %add : i64
      scf.yield %acc2 : i64
    }
    return %s : i64
  }
  // Sum of column col of a validated table chunk of n values.
  func.func private @sum_chunk(%src: !llvm.ptr, %k: i64, %phase: i64, %n: i64, %col: i64, %scr: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %d:5 = func.call @coldesc(%src, %col) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    // Codes (values, or differences): n base + codes per block.
    %own = func.call @range_sum(%src, %k, %col, %c0, %d#4, %scr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %diff = arith.cmpi ne, %d#0, %c0 : i64
    %r = scf.if %diff -> (i64) {
      // Plus the reference's values over the aligned rows.
      %dl = func.call @shift_of(%k, %phase, %col, %d#1) : (i64, i64, i64, i64) -> i64
      %fr = func.call @first_of(%k, %phase, %d#1) : (i64, i64, i64) -> i64
      %rr = func.call @rows_of(%k, %n, %fr) : (i64, i64, i64) -> i64
      %a = arith.maxsi %dl, %c0 : i64
      %b0 = arith.addi %d#4, %dl : i64
      %b = arith.minsi %rr, %b0 : i64
      %x = func.call @range_sum(%src, %k, %d#1, %a, %b, %scr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      %y = arith.addi %own, %x : i64
      scf.yield %y : i64
    } else {
      scf.yield %own : i64
    }
    return %r : i64
  }

  // Chunk c of table column col on the CPU (a chunk task of walk): its
  // matching rows (scan: into out, at most cap of them, the count beyond
  // that still counted) or its partial sum (wrapping), the chunk's zero
  // tail included; into slot (@tcol_cslot @res / @err).  Returns the
  // partial sum (sum), else 0.
  func.func private @tab_chunk(%s: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %c: i64, %k: i64, %nv: i64, %col: i64, %lo: i64, %hi: i64, %scan: i1, %cap: i64, %cs: !llvm.ptr, %out: !llvm.ptr, %slot: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kc = layout.constant @TCOL_CHUNK
    // Scratch: a block of codes, the reference column (8192 / 2 + 1
    // values at most), a u16 selection vector.
    %sb = arith.constant 83968 : i64
    %scr = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %noscr = llvm.icmp "eq" %scr, %null : !llvm.ptr
    %p0 = arith.muli %c, %kc : i64
    %left = arith.subi %nv, %p0 : i64
    %span = arith.minui %left, %kc : i64
    %phase = arith.remui %p0, %k : i64
    %fcol = func.call @first_of(%k, %phase, %col) : (i64, i64, i64) -> i64
    %ch:3 = func.call @tcol_chunk(%arr, %c) : (!llvm.ptr, i64) -> (i64, i64, !llvm.ptr)
    %present = arith.cmpi eq, %ch#0, %c1 : i64
    %cnt = arith.minui %ch#1, %span : i64
    %pf = arith.addi %p0, %fcol : i64
    %row0 = arith.divui %pf, %k : i64
    %u:2 = scf.if %noscr -> (i64, i64) {
      scf.yield %c0, %enomem : i64, i64
    } else {
      %o8k = arith.constant 8192 : i64
      %o80k = arith.constant 81920 : i64
      %ref = func.call @byte(%scr, %o8k) : (!llvm.ptr, i64) -> !llvm.ptr
      %sel16 = func.call @byte(%scr, %o80k) : (!llvm.ptr, i64) -> !llvm.ptr
      %x:2 = scf.if %present -> (i64, i64) {
        %op:2 = func.call @open_chunk(%s, %shard, %ch#2, %ch#1, %k, %phase) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> (i64, !llvm.ptr)
        %isres = arith.cmpi eq, %op#0, %c1 : i64
        %ismrg = arith.cmpi eq, %op#0, %c3 : i64
        %isview = arith.ori %isres, %ismrg : i1
        %isenc = arith.cmpi eq, %op#0, %c2 : i64
        %v:2 = scf.if %isview -> (i64, i64) {
          // Decoded values: column col's every k-th value.
          llvm.call @tcol_bump(%cs, %c3) : (!llvm.ptr, i64) -> ()
          %rows = func.call @rows_of(%k, %cnt, %fcol) : (i64, i64, i64) -> i64
          %t2 = scf.for %q = %c0 to %rows step %c1 iter_args(%tt = %c0) -> (i64) : i64 {
            %kq = arith.muli %q, %k : i64
            %i = arith.addi %fcol, %kq : i64
            %pv = func.call @at8(%op#1, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %val = llvm.load %pv : !llvm.ptr -> i64
            %t3 = scf.if %scan -> (i64) {
              %in = func.call @inrange(%val, %lo, %hi) : (i64, i64, i64) -> i1
              %t4 = scf.if %in -> (i64) {
                %row = arith.addi %row0, %q : i64
                %e = func.call @emit(%out, %cap, %tt, %row) : (!llvm.ptr, i64, i64, i64) -> i64
                scf.yield %e : i64
              } else {
                scf.yield %tt : i64
              }
              scf.yield %t4 : i64
            } else {
              %e = arith.addi %tt, %val : i64
              scf.yield %e : i64
            }
            scf.yield %t3 : i64
          }
          scf.yield %t2, %c0 : i64, i64
        } else {
          %q:2 = scf.if %isenc -> (i64, i64) {
            %tr = arith.constant true
            func.call @count(%tr) : (i1) -> ()
            %t2 = scf.if %scan -> (i64) {
              %e = func.call @scan_chunk(%cs, %op#1, %k, %phase, %ch#1, %col, %p0, %lo, %hi, %out, %cap, %c0, %scr, %ref, %sel16) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              scf.yield %e : i64
            } else {
              %sm = func.call @sum_chunk(%op#1, %k, %phase, %ch#1, %col, %scr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
              scf.yield %sm : i64
            }
            scf.yield %t2, %c0 : i64, i64
          } else {
            scf.yield %c0, %op#0 : i64, i64
          }
          scf.yield %q#0, %q#1 : i64, i64
        }
        llvm.call @tcol_close(%op#0, %op#1) : (i64, !llvm.ptr) -> ()
        scf.yield %v#0, %v#1 : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      // Column col's values in the chunk's zero tail are 0.
      %have = arith.select %present, %cnt, %c0 : i64
      %rall = func.call @rows_of(%k, %span, %fcol) : (i64, i64, i64) -> i64
      %rhave = func.call @rows_of(%k, %have, %fcol) : (i64, i64, i64) -> i64
      %zin = func.call @inrange(%c0, %lo, %hi) : (i64, i64, i64) -> i1
      %zt = arith.andi %scan, %zin : i1
      %t5 = scf.if %zt -> (i64) {
        %t6 = scf.for %q = %rhave to %rall step %c1 iter_args(%tt = %x#0) -> (i64) : i64 {
          %row = arith.addi %row0, %q : i64
          %e = func.call @emit(%out, %cap, %tt, %row) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %e : i64
        }
        scf.yield %t6 : i64
      } else {
        scf.yield %x#0 : i64
      }
      scf.yield %t5, %x#1 : i64, i64
    }
    %hs = llvm.icmp "ne" %scr, %null : !llvm.ptr
    scf.if %hs {
      llvm.call @free(%scr) : (!llvm.ptr) -> ()
    }
    layout.store %u#0, %slot, @tcol_cslot::@res : i64, !llvm.ptr
    layout.store %u#1, %slot, @tcol_cslot::@err : i64, !llvm.ptr
    %part = arith.select %scan, %c0, %u#0 : i64
    return %part : i64
  }

  // Walks the chunks of table column col: scan (sel != null) or sum
  // (sum into *out).  matches | rows | err.  Windows of @TCOL_CPU_WINDOW
  // chunks run their chunks as tasks (tab_chunk; work.parallel_for for a
  // scan, work.parallel_reduce for a sum, grain @TCOL_CPU_GRAIN), each
  // scan chunk keeping at most the room left in sel when its window
  // started; the window's results are combined in chunk order (matches by
  // the prefix sum of the counts), so they equal a serial walk's.
  func.func private @walk(%s: !llvm.ptr, %oid: i64, %col: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %c64k = arith.constant 65536 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %kc = layout.constant @TCOL_CHUNK
    %wmax = layout.constant @TCOL_CPU_WINDOW
    %grain = layout.constant @TCOL_CPU_GRAIN
    %scan = llvm.icmp "ne" %sel, %null : !llvm.ptr
    %shard = arith.shrui %oid, %c56 : i64
    %arrp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %arrp : !llvm.ptr, !llvm.ptr
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    %g:3 = func.call @table(%s, %oid, %arrp) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %arr = llvm.load %arrp : !llvm.ptr -> !llvm.ptr
    %ok0 = arith.cmpi sge, %g#0, %c0 : i64
    %colok = arith.cmpi ult, %col, %g#1 : i64
    %ok = arith.andi %ok0, %colok : i1
    %e0 = arith.select %ok0, %einval, %g#0 : i64
    %k = arith.addi %g#1, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %cs = llvm.call @tcol_stats_of(%s) : (!llvm.ptr) -> !llvm.ptr
      %csz = layout.size @tcol_cslot
      %sb = arith.muli %wmax, %csz : i64
      %slots = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      // Scan positions: a chunk has at most 8192 rows.
      %rb0 = arith.muli %wmax, %c64k : i64
      %rb = arith.select %scan, %rb0, %c64k : i64
      %rbuf = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
      %n1 = llvm.icmp "eq" %cs, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %slots, %null : !llvm.ptr
      %n3 = llvm.icmp "eq" %rbuf, %null : !llvm.ptr
      %n12 = arith.ori %n1, %n2 : i1
      %nomem = arith.ori %n12, %n3 : i1
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        %nv = arith.muli %g#2, %k : i64
        %w:3 = scf.while (%cc = %c0, %t = %c0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
          %more = arith.cmpi ult, %cc, %g#0 : i64
          %fine = arith.cmpi eq, %err, %c0 : i64
          %go = arith.andi %more, %fine : i1
          scf.condition(%go) %cc, %t, %err : i64, i64, i64
        } do {
        ^bb0(%cc: i64, %t: i64, %err: i64):
          %left = arith.subi %g#0, %cc : i64
          %nw = arith.minui %left, %wmax : i64
          %inroom = arith.cmpi ult, %t, %max : i64
          %room0 = arith.subi %max, %t : i64
          %room = arith.select %inroom, %room0, %c0 : i64
          %cap = arith.minui %room, %kc : i64
          %part = scf.if %scan -> (i64) {
            work.parallel_for %c0 to %nw grain %grain {
            ^bb0(%j: i64):
              %c = arith.addi %cc, %j : i64
              %ro = arith.muli %j, %c64k : i64
              %o = llvm.getelementptr %rbuf[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %so = arith.muli %j, %csz : i64
              %sl = llvm.getelementptr %slots[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %y = func.call @tab_chunk(%s, %shard, %arr, %c, %k, %nv, %col, %lo, %hi, %scan, %cap, %cs, %o, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i1, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              work.parallel_yield
            }
            scf.yield %c0 : i64
          } else {
            %p = work.parallel_reduce addi %c0 to %nw grain %grain {
            ^bb0(%j: i64):
              %c = arith.addi %cc, %j : i64
              %so = arith.muli %j, %csz : i64
              %sl = llvm.getelementptr %slots[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %y = func.call @tab_chunk(%s, %shard, %arr, %c, %k, %nv, %col, %lo, %hi, %scan, %c0, %cs, %rbuf, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i1, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              work.reduce_yield %y
            }
            scf.yield %p : i64
          }
          // In chunk order: the first error ends the walk; matches are
          // concatenated after the ones before.
          %y:2 = scf.for %j = %c0 to %nw step %c1 iter_args(%tt = %t, %e = %c0) -> (i64, i64) : i64 {
            %live = arith.cmpi eq, %e, %c0 : i64
            %z:2 = scf.if %live -> (i64, i64) {
              %so = arith.muli %j, %csz : i64
              %sl = llvm.getelementptr %slots[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %ej = layout.load %sl, @tcol_cslot::@err : !llvm.ptr -> i64
              %vj = layout.load %sl, @tcol_cslot::@res : !llvm.ptr -> i64
              %fine = arith.cmpi eq, %ej, %c0 : i64
              %doit = arith.andi %fine, %scan : i1
              scf.if %doit {
                %in2 = arith.cmpi ult, %tt, %max : i64
                %l2 = arith.subi %max, %tt : i64
                %lft = arith.select %in2, %l2, %c0 : i64
                %kk = arith.minui %vj, %lft : i64
                %some = arith.cmpi ne, %kk, %c0 : i64
                scf.if %some {
                  %ro = arith.muli %j, %c64k : i64
                  %src = llvm.getelementptr %rbuf[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %dst = func.call @at8(%sel, %tt) : (!llvm.ptr, i64) -> !llvm.ptr
                  %bytes = arith.shli %kk, %c3 : i64
                  %m = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                }
              }
              %t2 = arith.addi %tt, %vj : i64
              %t3 = arith.select %doit, %t2, %tt : i64
              scf.yield %t3, %ej : i64, i64
            } else {
              scf.yield %tt, %e : i64, i64
            }
            scf.yield %z#0, %z#1 : i64, i64
          }
          %ts = arith.addi %y#0, %part : i64
          %cn = arith.addi %cc, %nw : i64
          scf.yield %cn, %ts, %y#1 : i64, i64, i64
        }
        %fail = arith.cmpi ne, %w#2, %c0 : i64
        %sumres = arith.select %fail, %w#2, %g#2 : i64
        %scanres = arith.select %fail, %w#2, %w#1 : i64
        %isum = arith.xori %scan, %true : i1
        %nostore = arith.xori %fail, %true : i1
        %wr = arith.andi %isum, %nostore : i1
        scf.if %wr {
          llvm.store %w#1, %out : i64, !llvm.ptr
        }
        %res = arith.select %scan, %scanres, %sumres : i64
        scf.yield %res : i64
      }
      %hs = llvm.icmp "ne" %slots, %null : !llvm.ptr
      scf.if %hs {
        llvm.call @free(%slots) : (!llvm.ptr) -> ()
      }
      %hr = llvm.icmp "ne" %rbuf, %null : !llvm.ptr
      scf.if %hr {
        llvm.call @free(%rbuf) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    } else {
      scf.yield %e0 : i64
    }
    %ha = llvm.icmp "ne" %arr, %null : !llvm.ptr
    scf.if %ha {
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
    }
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @obj_tab_scan(%s: !llvm.ptr, %oid: i64, %col: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %einval = arith.constant -22 : i64
    %nosel = llvm.icmp "eq" %sel, %null : !llvm.ptr
    %r = scf.if %nosel -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = func.call @walk(%s, %oid, %col, %lo, %hi, %sel, %max, %null) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @obj_tab_sum(%s: !llvm.ptr, %oid: i64, %col: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @walk(%s, %oid, %col, %c0, %c0, %null, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }
}
