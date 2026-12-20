// Typed column objects with encoded extents and encoded scans (spec §12.3,
// §14.1, §41.1-41.3).
//
// A column is an object of class @ASSET_COL_I64 or @ASSET_COL_F64 (head
// kind word, store/object.mlir obj_create_kind): its bytes are
// little-endian i64 or f64 values, its 64 KiB chunks hold 8192 values, and
// every write, append and truncation is 8-byte aligned (-EINVAL
// otherwise).  The write path stores each chunk as a typed encoded extent
// (codec @CODEC_TCOL, this module's tcol_encode) instead of running the
// byte-codec cost model, never as a delta record except for a small
// append to the last chunk (the bounded mutable tail, store/tcoltab.mlir;
// a small overwrite rewrites the chunk) and keeps the raw form when the
// encoding is not smaller; the cleaner never recompresses a typed extent (it only seals
// it on an encrypted volume); obj_read returns the exact raw bytes because
// extent_decode decodes codec 5 with tcol_decode.
//
// Typed extent (guest/layout/tcol.mlir): a header, one @tcol_blk summary
// per block of 1024 values, then each block's data:
//   i64: FastLanes frame-of-reference bit packing (lib/compress/ffor.mlir;
//        Afroozeh & Boncz, PVLDB 2023): base = block min, width = bits of
//        max - min, 16 interleaved lanes;
//   f64: per block the smaller of two schemes.  ALP (lib/compress/alpf.mlir;
//        Afroozeh, Kuffo & Boncz, SIGMOD 2024): exponent/factor chosen by
//        two-level sampling over the chunk, the digits frame-of-reference
//        packed like i64, exceptions (raw bits + u16 position) for every
//        value whose decode is not bit-identical.  ALP-RD
//        (lib/compress/alprd.mlir, same paper §3.4) for values without a
//        decimal form: the cut and the dictionary of at most 8 left parts
//        sampled over the chunk, the right parts frame-of-reference packed,
//        the codes packed, exceptions (u16 left part + u16 position);
//        @tcol_blk::@ef holds @TCOL_RD | d << 8 | r.  The summary also
//        holds the range of the non-NaN values and the NaN count.
// Reconstruction is bit-exact for every input (signed zeros, NaN
// payloads, infinities, subnormals are ALP exceptions; ALP-RD only splits
// bits).
//
// Encoded scans (spec §41.3): obj_col_scan finds the positions whose value
// lies in [lo, hi] (i64: signed; f64: IEEE ordered comparison, NaN never
// matches) chunk by chunk.  A chunk whose decoded bytes are resident in
// the chunk cache is scanned decoded (no device read), and so is a chunk
// with an appended tail (base and delta records merged, obj_chunk_load); a typed extent is
// read in stored form (CRC-checked, opened when sealed) and never decoded
// whole: each block is rejected from its summary without unpacking,
// accepted whole when the summary lies inside [lo, hi] (f64: and it has no
// NaN), and otherwise compared - i64 blocks on the packed codes against
// [lo - base, hi - base] (ffor_select), f64 blocks on that block's decoded
// values only.  A chunk stored raw (encoding not smaller, or inline) is
// scanned decoded.  Chunks never written and the zero tail of a short
// chunk are value 0 (+0.0).  Counters (store_stat 38-41, per store,
// @store::@tcol): blocks rejected, blocks accepted whole, blocks compared,
// chunks scanned decoded.
// obj_col_sum sums a column: i64 in wrapping arithmetic from the encoded
// form (per block n * base + sum of the codes, ffor_sum, exact modulo
// 2^64); f64 by sequential IEEE addition in position order starting from
// -0.0 (the additive identity), decoding each block - the declared order of
// a floating-point sum is kept, so no reassociation or multiplication
// shortcut is taken (spec §41.3).
//
// Device choice (spec §41.4): scans and sums walk a column in windows of
// chunks.  Pass 1 opens a window's chunks (validated typed extents held
// in stored form) and counts its eligible i64 blocks, k: for a scan the
// blocks whose summary neither rejects nor accepts them, for a sum the
// blocks with codes (w > 0).  The window goes to the GPU (the Venus
// compute context of render/vkcompute.mlir, its fused decode kernel
// render/shaders/tcol.mlir) when one exists and either the policy forces
// it (tcol_device 2) or, under the automatic policy, the cost model says
// it wins: k (cpu - gpu) > submit, with cpu and gpu the EWMAs (weight
// 1/8) of measured nanoseconds per eligible block for that operation
// (CPU: the typed i64 extents' scan_typed / sum_typed time; GPU: staging,
// run and result emission less the submission), gpu the calibrated cost
// until measured, submit the calibrated empty run; with no CPU
// measurement yet the CPU runs, so it is measured first.  On the GPU,
// eligible blocks are staged in position order, one run decodes them
// all, and pass 2 emits matches from each block's bitmap in ascending
// position order (summary-decided blocks exactly as ffor_select) and adds
// n * base + the GPU's code sum per block: the results are those of the
// CPU path bit for bit.  Without a context (or under tcol_device 1, or for
// f64 columns: ALP and ALP-RD blocks carry exceptions and per-block
// schemes the kernel does not implement) the column is walked in CPU
// windows of @TCOL_CPU_WINDOW chunks.  A GPU window holds at most
// VKC_BLOCKS / 8 = 64 chunks (one run's 512 blocks and 4 MiB of packed
// words).
//
// CPU parallelism (spec §29.5): a window processed on the CPU runs its
// chunks as tasks (work.parallel_for; i64 sums work.parallel_reduce,
// wrapping addition being associative), each into its own slot: a scan's
// matches (at most the room left in sel when the window started, so
// windows past max only count), an i64 partial sum, or an f64 chunk's
// decoded values; the window then combines the slots in chunk order:
// matches concatenated by the prefix sum of the counts, partial sums
// added, f64 values added one at a time in position order, so every
// result is the serial walk's bit for bit.  Grain @TCOL_CPU_GRAIN chunks
// (measured, test_store_tcol_par_bench: see guest/layout/tcol.mlir).
//
// API:
//   tcol_encode(src, llen, type, dst, cap) -> stored bytes | -1 (not
//       smaller than cap, or llen not a positive multiple of 8)
//   tcol_decode(src, slen, dst, llen) -> llen | -EBADMSG
//   obj_col_scan(st, oid, lo, hi, sel, max) -> matches | err: the first
//       max matching positions (ascending, i64) go to sel; lo, hi are the
//       bounds' 64-bit patterns (f64 bit patterns for an f64 column);
//       -EINVAL when oid is not a column
//   obj_col_sum(st, oid, out) -> values | err; *out = the i64 sum or the
//       f64 sum's bit pattern
//   st_tcol_stat(st, k) -> k 0 rejected 1 accepted 2 compared 3 decoded,
//       4..7 tables and tails (store/tcoltab.mlir) | -EINVAL
//   st_tcol_free(st)                        volume destruction
// Shared with store/tcoltab.mlir (tables) and store/object.mlir:
//   tcol_chunk(arr, c) -> (present, values, @pc record) of an
//       obj_col_chunks array
//   tcol_open(st, shard, pc, want) -> (kind, pointer, stored length):
//       below; tcol_close(kind, pointer)
//   tcol_stats_of(st) -> the store's @tcol_stats (null: no memory)
//   tcol_bump(stats, k)                     counter k += 1
//   tcol_device(mode) -> previous | -EINVAL    0 auto, 1 cpu, 2 gpu (a
//       forced GPU without a context fails i64 scans and sums -ENODEV)
//   tcol_device_stat(k) -> 0 mode, 1 GPU blocks, 2 CPU blocks, 3 GPU
//       runs, 4..7 ns per block (CPU scan, CPU sum, GPU scan, GPU sum), 8
//       submit ns, 9 calibrated GPU ns per block, 10 shaderInt64 (8..10:
//       -ENODEV without a context), 11 GPU runs left to the CPU (the
//       context busy with an abandoned run or retired after a device
//       reset, or the run's wait bound passed: render/vkcompute.mlir) |
//       -EINVAL.  Counters are global (the
//       machine's devices), blocks are eligible i64 blocks
// Complexity: encode O(n) (i64) or O(n + 8 x 190 x 32) (f64 sampling);
// decode O(n); a scan O(chunks log N) lookups plus, per typed chunk, one
// stored-bytes read and O(1) per decided block or O(1024) per compared
// block (f64: plus its decode), O(8192) per decoded chunk; sum likewise.
// Scratch: 18 KiB per encode; per scan or sum 64 KiB of slot per window
// chunk and 10 KiB per running chunk task.  A GPU window
// costs one staging copy of its eligible blocks' packed words, one
// submission and wait, and O(blocks) result bytes; it holds up to 64
// chunks' stored bytes at once.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ffor_frame(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @ffor_width(i64, i64) -> i64
  llvm.func @ffor_pack(!llvm.ptr, i64, i64, i64, !llvm.ptr)
  llvm.func @ffor_unpack(!llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @ffor_select(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ffor_sum(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @alpf_sample(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @alpf_encode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alpf_decode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @alprd_sample(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @alprd_encode(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alprd_decode(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @obj_col_chunks(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_cache_key(!llvm.ptr, i64, i64) -> i64
  llvm.func @cache_get_ref(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @extent_read_stored(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @extent_load_ref(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @st_unseal(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tcol_tab_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_chunk_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64

  // ---- helpers ---------------------------------------------------------------
  func.func private @blk_at(%src: !llvm.ptr, %b: i64) -> !llvm.ptr {
    %hs = layout.size @tcol_hdr
    %bs = layout.size @tcol_blk
    %o0 = arith.muli %b, %bs : i64
    %o = arith.addi %o0, %hs : i64
    %p = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @at8(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %q : !llvm.ptr
  }
  func.func private @byte(%p: !llvm.ptr, %o: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }
  // Values in block b of a chunk of n values.
  func.func private @blk_len(%n: i64, %b: i64) -> i64 {
    %k = layout.constant @TCOL_BLOCK
    %first = arith.muli %b, %k : i64
    %left = arith.subi %n, %first : i64
    %m = arith.minui %left, %k : i64
    return %m : i64
  }
  func.func private @ext16(%p: !llvm.ptr, %f: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %fi = arith.index_cast %f : i64 to index
    %v = scf.index_switch %fi -> i16
    case 0 {
      %x = layout.load %p, @tcol_blk::@width : !llvm.ptr -> i16
      scf.yield %x : i16
    }
    case 1 {
      %x = layout.load %p, @tcol_blk::@nexc : !llvm.ptr -> i16
      scf.yield %x : i16
    }
    case 2 {
      %x = layout.load %p, @tcol_blk::@ef : !llvm.ptr -> i16
      scf.yield %x : i16
    }
    default {
      %x = layout.load %p, @tcol_blk::@nnan : !llvm.ptr -> i16
      scf.yield %x : i16
    }
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  // Exception bytes of nexc exceptions: bits, u16 positions, 8-aligned.
  func.func private @xbytes(%nexc: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %cm8 = arith.constant -8 : i64
    %b = arith.muli %nexc, %c10 : i64
    %b7 = arith.addi %b, %c7 : i64
    %r = arith.andi %b7, %cm8 : i64
    return %r : i64
  }
  // ALP-RD code width for d dictionary entries: ceil(log2 d), 0 for d <= 1.
  func.func private @rd_cw(%d: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %one = arith.cmpi ule, %d, %c1 : i64
    %dm1 = arith.subi %d, %c1 : i64
    %lz = math.ctlz %dm1 : i64
    %b = arith.subi %c64, %lz : i64
    %r = arith.select %one, %c0, %b : i64
    return %r : i64
  }
  // Bytes after an ALP-RD block's right parts: 8 u16 dictionary entries,
  // the codes (16 x width words), nexc u16 left parts and u16 positions,
  // 8-aligned.
  func.func private @rd_bytes(%d: i64, %nexc: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %cm8 = arith.constant -8 : i64
    %cw = func.call @rd_cw(%d) : (i64) -> i64
    %cb = arith.muli %cw, %c128 : i64
    %x = arith.muli %nexc, %c4 : i64
    %x7 = arith.addi %x, %c7 : i64
    %xa = arith.andi %x7, %cm8 : i64
    %a = arith.addi %cb, %xa : i64
    %r = arith.addi %a, %c16 : i64
    return %r : i64
  }
  // Writes an ALP-RD block's tail at t (zeroed, rd_bytes long): the
  // dictionary of params (alprd_sample), the m codes packed, the left parts
  // and positions of the nexc exceptions.
  func.func private @rd_tail(%t: !llvm.ptr, %params: !llvm.ptr, %codes: !llvm.ptr, %m: i64, %nexc: i64, %xl: !llvm.ptr, %xp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %pd = func.call @at8(%params, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %d = llvm.load %pd : !llvm.ptr -> i64
    scf.for %j = %c0 to %d step %c1 : i64 {
      %j2 = arith.addi %j, %c2 : i64
      %pv = func.call @at8(%params, %j2) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %pv : !llvm.ptr -> i64
      %v16 = arith.trunci %v : i64 to i16
      %q = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %v16, %q : i16, !llvm.ptr
    }
    %cw = func.call @rd_cw(%d) : (i64) -> i64
    %cp = func.call @byte(%t, %c16) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ffor_pack(%codes, %m, %c0, %cw, %cp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    %cb = arith.muli %cw, %c128 : i64
    %lp = func.call @byte(%cp, %cb) : (!llvm.ptr, i64) -> !llvm.ptr
    %nb2 = arith.muli %nexc, %c2 : i64
    %a = llvm.call @memcpy(%lp, %xl, %nb2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %pp = func.call @byte(%lp, %nb2) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = llvm.call @memcpy(%pp, %xp, %nb2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }
  // (min, max, NaN count) of n f64 values; (+inf, -inf) without a
  // non-NaN value.
  func.func private @frange(%src: !llvm.ptr, %n: i64) -> (f64, f64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pinf = arith.constant 0x7FF0000000000000 : f64
    %ninf = arith.constant 0xFFF0000000000000 : f64
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%mn = %pinf, %mx = %ninf, %nn = %c0) -> (f64, f64, i64) : i64 {
      %p = func.call @at8(%src, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> f64
      %nan = arith.cmpf uno, %v, %v : f64
      %lt = arith.cmpf olt, %v, %mn : f64
      %gt = arith.cmpf ogt, %v, %mx : f64
      %mn2 = arith.select %lt, %v, %mn : f64
      %mx2 = arith.select %gt, %v, %mx : f64
      %nn1 = arith.addi %nn, %c1 : i64
      %nn2 = arith.select %nan, %nn1, %nn : i64
      scf.yield %mn2, %mx2, %nn2 : f64, f64, i64
    }
    return %r#0, %r#1, %r#2 : f64, f64, i64
  }

  // ---- encode ----------------------------------------------------------------
  func.func @tcol_encode(%src: !llvm.ptr, %llen: i64, %type: i64, %dst: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %kb = layout.constant @TCOL_BLOCK
    %kf = layout.constant @TCOL_F64
    %hs = layout.size @tcol_hdr
    %bs = layout.size @tcol_blk
    %lo7 = arith.andi %llen, %c7 : i64
    %aligned = arith.cmpi eq, %lo7, %c0 : i64
    %pos = arith.cmpi sgt, %llen, %c0 : i64
    %ok0 = arith.andi %aligned, %pos : i1
    %n = arith.shrui %llen, %c3 : i64
    %km1 = arith.subi %kb, %c1 : i64
    %n1 = arith.addi %n, %km1 : i64
    %nblk = arith.divui %n1, %kb : i64
    %hb = arith.muli %nblk, %bs : i64
    %hdr = arith.addi %hb, %hs : i64
    %room = arith.cmpi ule, %hdr, %cap : i64
    %go = arith.andi %ok0, %room : i1
    %isf = arith.cmpi eq, %type, %kf : i64
    %r = scf.if %go -> (i64) {
      // f64 scratch: ALP digits (8 KiB), exception bits (8 KiB), positions
      // (2 KiB); ALP-RD right parts (8 KiB), codes (8 KiB), exception left
      // parts and positions (2 KiB each).
      %sbytes = arith.constant 38912 : i64
      %null = llvm.mlir.zero : !llvm.ptr
      %scr = scf.if %isf -> (!llvm.ptr) {
        %x = llvm.call @alloc(%sbytes) : (i64) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %nomem0 = llvm.icmp "eq" %scr, %null : !llvm.ptr
      %nomem = arith.andi %isf, %nomem0 : i1
      %x = scf.if %nomem -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %magic = layout.constant @TCOL_MAGIC
        %m32 = arith.trunci %magic : i64 to i32
        %t32 = arith.trunci %type : i64 to i32
        %n32 = arith.trunci %n : i64 to i32
        %b32 = arith.trunci %nblk : i64 to i32
        layout.store %m32, %dst, @tcol_hdr::@magic : i32, !llvm.ptr
        layout.store %t32, %dst, @tcol_hdr::@type : i32, !llvm.ptr
        layout.store %n32, %dst, @tcol_hdr::@count : i32, !llvm.ptr
        layout.store %b32, %dst, @tcol_hdr::@nblk : i32, !llvm.ptr
        %digits = func.call @byte(%scr, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
        %o8k = arith.constant 8192 : i64
        %o16k = arith.constant 16384 : i64
        %xbits = func.call @byte(%scr, %o8k) : (!llvm.ptr, i64) -> !llvm.ptr
        %xpos = func.call @byte(%scr, %o16k) : (!llvm.ptr, i64) -> !llvm.ptr
        %cands = llvm.alloca %c5 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %efp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %fr = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %c10 = arith.constant 10 : i64
        %rdp = llvm.alloca %c10 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %o18k = arith.constant 18432 : i64
        %o26k = arith.constant 26624 : i64
        %o34k = arith.constant 34816 : i64
        %o36k = arith.constant 36864 : i64
        %rights = func.call @byte(%scr, %o18k) : (!llvm.ptr, i64) -> !llvm.ptr
        %codes = func.call @byte(%scr, %o26k) : (!llvm.ptr, i64) -> !llvm.ptr
        %rxl = func.call @byte(%scr, %o34k) : (!llvm.ptr, i64) -> !llvm.ptr
        %rxp = func.call @byte(%scr, %o36k) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = scf.if %isf -> (i64) {
          %y = llvm.call @alpf_sample(%src, %n, %cands) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %c0 : i64
        }
        // ALP-RD cut and dictionary for the chunk (none without scratch);
        // rdd: its dictionary size.
        %rdok = scf.if %isf -> (i1) {
          %y = llvm.call @alprd_sample(%src, %n, %rdp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %ok = arith.cmpi sge, %y, %c0 : i64
          scf.yield %ok : i1
        } else {
          %fl = arith.constant false
          scf.yield %fl : i1
        }
        %rdd = scf.if %rdok -> (i64) {
          %pd = func.call @at8(%rdp, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
          %y = llvm.load %pd : !llvm.ptr -> i64
          scf.yield %y : i64
        } else {
          scf.yield %c1 : i64
        }
        %end = scf.for %b = %c0 to %nblk step %c1 iter_args(%at = %hdr) -> (i64) : i64 {
          %live = arith.cmpi sge, %at, %c0 : i64
          %nx = scf.if %live -> (i64) {
            %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
            %first = arith.muli %b, %kb : i64
            %bsrc = func.call @at8(%src, %first) : (!llvm.ptr, i64) -> !llvm.ptr
            %blk = func.call @blk_at(%dst, %b) : (!llvm.ptr, i64) -> !llvm.ptr
            // The integers to pack: the values, the ALP digits or the
            // ALP-RD right parts, whichever scheme stores the block smaller.
            %nexc0 = scf.if %isf -> (i64) {
              %y = llvm.call @alpf_encode(%bsrc, %m, %cands, %k, %digits, %xbits, %xpos, %efp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              scf.yield %y : i64
            } else {
              scf.yield %c0 : i64
            }
            %ints0 = arith.select %isf, %digits, %bsrc : !llvm.ptr
            llvm.call @ffor_frame(%ints0, %m, %fr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
            %mn0 = llvm.load %fr : !llvm.ptr -> i64
            %fr1 = func.call @at8(%fr, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
            %mx0 = llvm.load %fr1 : !llvm.ptr -> i64
            %w0 = llvm.call @ffor_width(%mn0, %mx0) : (i64, i64) -> i64
            %pw0 = arith.muli %w0, %c128 : i64
            %xba = func.call @xbytes(%nexc0) : (i64) -> i64
            %xb0 = arith.select %isf, %xba, %c0 : i64
            %asz = arith.addi %pw0, %xb0 : i64
            %tryrd = arith.andi %isf, %rdok : i1
            %rd:5 = scf.if %tryrd -> (i1, i64, i64, i64, i64) {
              %rx = llvm.call @alprd_encode(%bsrc, %m, %rdp, %rights, %codes, %rxl, %rxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              llvm.call @ffor_frame(%rights, %m, %fr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
              %rmn = llvm.load %fr : !llvm.ptr -> i64
              %rmx = llvm.load %fr1 : !llvm.ptr -> i64
              %rw = llvm.call @ffor_width(%rmn, %rmx) : (i64, i64) -> i64
              %rpw = arith.muli %rw, %c128 : i64
              %rxb = func.call @rd_bytes(%rdd, %rx) : (i64, i64) -> i64
              %rsz = arith.addi %rpw, %rxb : i64
              %take = arith.cmpi ult, %rsz, %asz : i64
              scf.yield %take, %rx, %rmn, %rmx, %rw : i1, i64, i64, i64, i64
            } else {
              %fl = arith.constant false
              scf.yield %fl, %c0, %c0, %c0, %c0 : i1, i64, i64, i64, i64
            }
            %ints = arith.select %rd#0, %rights, %ints0 : !llvm.ptr
            %nexc = arith.select %rd#0, %rd#1, %nexc0 : i64
            %mn = arith.select %rd#0, %rd#2, %mn0 : i64
            %mx = arith.select %rd#0, %rd#3, %mx0 : i64
            %w = arith.select %rd#0, %rd#4, %w0 : i64
            %pw = arith.muli %w, %c128 : i64
            %xbr = func.call @rd_bytes(%rdd, %nexc) : (i64, i64) -> i64
            %xb = arith.select %rd#0, %xbr, %xb0 : i64
            %need0 = arith.addi %at, %pw : i64
            %need = arith.addi %need0, %xb : i64
            %fits = arith.cmpi ule, %need, %cap : i64
            %y = scf.if %fits -> (i64) {
              %pp = func.call @byte(%dst, %at) : (!llvm.ptr, i64) -> !llvm.ptr
              llvm.call @ffor_pack(%ints, %m, %mn, %w, %pp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
              layout.store %mn, %blk, @tcol_blk::@min : i64, !llvm.ptr
              layout.store %mx, %blk, @tcol_blk::@max : i64, !llvm.ptr
              %at32 = arith.trunci %at : i64 to i32
              layout.store %at32, %blk, @tcol_blk::@off : i32, !llvm.ptr
              %w16 = arith.trunci %w : i64 to i16
              layout.store %w16, %blk, @tcol_blk::@width : i16, !llvm.ptr
              %ne16 = arith.trunci %nexc : i64 to i16
              layout.store %ne16, %blk, @tcol_blk::@nexc : i16, !llvm.ptr
              %xo = arith.select %isf, %need0, %c0 : i64
              %xo32 = arith.trunci %xo : i64 to i32
              layout.store %xo32, %blk, @tcol_blk::@xoff : i32, !llvm.ptr
              %zf = arith.constant 0.0 : f64
              %z16 = arith.constant 0 : i16
              scf.if %isf {
                %fmn, %fmx, %nn = func.call @frange(%bsrc, %m) : (!llvm.ptr, i64) -> (f64, f64, i64)
                layout.store %fmn, %blk, @tcol_blk::@fmin : f64, !llvm.ptr
                layout.store %fmx, %blk, @tcol_blk::@fmax : f64, !llvm.ptr
                %nn16 = arith.trunci %nn : i64 to i16
                layout.store %nn16, %blk, @tcol_blk::@nnan : i16, !llvm.ptr
                %xp = func.call @byte(%dst, %need0) : (!llvm.ptr, i64) -> !llvm.ptr
                %zx = llvm.call @memset(%xp, %z8, %xb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
                %ef = scf.if %rd#0 -> (i64) {
                  func.call @rd_tail(%xp, %rdp, %codes, %m, %nexc, %rxl, %rxp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
                  %krd = layout.constant @TCOL_RD
                  %rr = llvm.load %rdp : !llvm.ptr -> i64
                  %d8 = arith.shli %rdd, %c8 : i64
                  %e0 = arith.ori %krd, %d8 : i64
                  %e1 = arith.ori %e0, %rr : i64
                  scf.yield %e1 : i64
                } else {
                  %nb8 = arith.muli %nexc, %c8 : i64
                  %c1a = llvm.call @memcpy(%xp, %xbits, %nb8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                  %xq = func.call @byte(%xp, %nb8) : (!llvm.ptr, i64) -> !llvm.ptr
                  %nb2 = arith.muli %nexc, %c2 : i64
                  %c2a = llvm.call @memcpy(%xq, %xpos, %nb2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                  %e1 = llvm.load %efp : !llvm.ptr -> i64
                  scf.yield %e1 : i64
                }
                %ef16 = arith.trunci %ef : i64 to i16
                layout.store %ef16, %blk, @tcol_blk::@ef : i16, !llvm.ptr
              } else {
                layout.store %zf, %blk, @tcol_blk::@fmin : f64, !llvm.ptr
                layout.store %zf, %blk, @tcol_blk::@fmax : f64, !llvm.ptr
                layout.store %z16, %blk, @tcol_blk::@ef : i16, !llvm.ptr
                layout.store %z16, %blk, @tcol_blk::@nnan : i16, !llvm.ptr
              }
              scf.yield %need : i64
            } else {
              scf.yield %cm1 : i64
            }
            scf.yield %y : i64
          } else {
            scf.yield %at : i64
          }
          scf.yield %nx : i64
        }
        scf.if %isf {
          llvm.call @free(%scr) : (!llvm.ptr) -> ()
        }
        // Kept only when smaller than the raw values.
        %small = arith.cmpi slt, %end, %llen : i64
        %ok = arith.cmpi sgt, %end, %c0 : i64
        %keep = arith.andi %small, %ok : i1
        %e = arith.select %keep, %end, %cm1 : i64
        scf.yield %e : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // ---- validation and decode -----------------------------------------------------
  // Validates the stored bytes of a typed extent of llen logical bytes:
  // (blocks, type) | (-EBADMSG, 0).  Every offset and size lies inside the
  // bytes and every block's width matches its frame, so the decoders read
  // only inside them.
  func.func private @check(%src: !llvm.ptr, %slen: i64, %llen: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c18 = arith.constant 18 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %ebad = arith.constant -74 : i64
    %hs = layout.size @tcol_hdr
    %bs = layout.size @tcol_blk
    %kb = layout.constant @TCOL_BLOCK
    %ki = layout.constant @TCOL_I64
    %kf = layout.constant @TCOL_F64
    %big = arith.cmpi uge, %slen, %hs : i64
    %r:2 = scf.if %big -> (i64, i64) {
      %mg32 = layout.load %src, @tcol_hdr::@magic : !llvm.ptr -> i32
      %t32 = layout.load %src, @tcol_hdr::@type : !llvm.ptr -> i32
      %n32 = layout.load %src, @tcol_hdr::@count : !llvm.ptr -> i32
      %b32 = layout.load %src, @tcol_hdr::@nblk : !llvm.ptr -> i32
      %mg = arith.extui %mg32 : i32 to i64
      %t = arith.extui %t32 : i32 to i64
      %n = arith.extui %n32 : i32 to i64
      %nblk = arith.extui %b32 : i32 to i64
      %kmag = layout.constant @TCOL_MAGIC
      %okm = arith.cmpi eq, %mg, %kmag : i64
      %isi = arith.cmpi eq, %t, %ki : i64
      %isf = arith.cmpi eq, %t, %kf : i64
      %okt = arith.ori %isi, %isf : i1
      %n8 = arith.shli %n, %c3 : i64
      %okn = arith.cmpi eq, %n8, %llen : i64
      %km1 = arith.subi %kb, %c1 : i64
      %n1 = arith.addi %n, %km1 : i64
      %want = arith.divui %n1, %kb : i64
      %okb = arith.cmpi eq, %nblk, %want : i64
      %hb = arith.muli %nblk, %bs : i64
      %hdr = arith.addi %hb, %hs : i64
      %okh = arith.cmpi ule, %hdr, %slen : i64
      %o1 = arith.andi %okm, %okt : i1
      %o2 = arith.andi %okn, %okb : i1
      %o3 = arith.andi %o1, %o2 : i1
      %head = arith.andi %o3, %okh : i1
      %good = scf.if %head -> (i1) {
        %all = scf.for %b = %c0 to %nblk step %c1 iter_args(%ok = %head) -> (i1) : i64 {
          %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
          %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
          %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
          %nexc = func.call @ext16(%blk, %c1) : (!llvm.ptr, i64) -> i64
          %ef = func.call @ext16(%blk, %c2) : (!llvm.ptr, i64) -> i64
          %mn = layout.load %blk, @tcol_blk::@min : !llvm.ptr -> i64
          %mx = layout.load %blk, @tcol_blk::@max : !llvm.ptr -> i64
          %o32 = layout.load %blk, @tcol_blk::@off : !llvm.ptr -> i32
          %x32 = layout.load %blk, @tcol_blk::@xoff : !llvm.ptr -> i32
          %off = arith.extui %o32 : i32 to i64
          %xoff = arith.extui %x32 : i32 to i64
          %ww = llvm.call @ffor_width(%mn, %mx) : (i64, i64) -> i64
          %okw0 = arith.cmpi eq, %w, %ww : i64
          %ordered = arith.cmpi sle, %mn, %mx : i64
          %okw = arith.andi %okw0, %ordered : i1
          %oa = arith.andi %off, %c7 : i64
          %oka = arith.cmpi eq, %oa, %c0 : i64
          %okl = arith.cmpi uge, %off, %hdr : i64
          %pw = arith.muli %w, %c128 : i64
          %pend = arith.addi %off, %pw : i64
          %okp = arith.cmpi ule, %pend, %slen : i64
          %p1 = arith.andi %okw, %oka : i1
          %p2 = arith.andi %okl, %okp : i1
          %pok = arith.andi %p1, %p2 : i1
          // f64 ALP: exceptions inside the bytes, e <= 18, f <= e.  f64
          // ALP-RD: the cut 48 <= r <= 63, 1 <= d <= 8 dictionary entries,
          // the dictionary, codes and exceptions inside the bytes.  i64:
          // no exceptions.
          %xa = arith.andi %xoff, %c7 : i64
          %okxa = arith.cmpi eq, %xa, %c0 : i64
          %okxn = arith.cmpi ule, %nexc, %m : i64
          %krd = layout.constant @TCOL_RD
          %rdf = arith.andi %ef, %krd : i64
          %isrd = arith.cmpi ne, %rdf, %c0 : i64
          %xb0 = func.call @xbytes(%nexc) : (i64) -> i64
          %rr = arith.andi %ef, %c255 : i64
          %d8 = arith.shrui %ef, %c8 : i64
          %c127 = arith.constant 127 : i64
          %dn = arith.andi %d8, %c127 : i64
          %xb1 = func.call @rd_bytes(%dn, %nexc) : (i64, i64) -> i64
          %xb = arith.select %isrd, %xb1, %xb0 : i64
          %xend = arith.addi %xoff, %xb : i64
          %okxe = arith.cmpi ule, %xend, %slen : i64
          %e = arith.andi %ef, %c255 : i64
          %f = arith.shrui %ef, %c8 : i64
          %oke = arith.cmpi ule, %e, %c18 : i64
          %okf = arith.cmpi ule, %f, %e : i64
          %aok = arith.andi %oke, %okf : i1
          %c48 = arith.constant 48 : i64
          %c63 = arith.constant 63 : i64
          %okr0 = arith.cmpi uge, %rr, %c48 : i64
          %okr1 = arith.cmpi ule, %rr, %c63 : i64
          %okd0 = arith.cmpi uge, %dn, %c1 : i64
          %okd1 = arith.cmpi ule, %dn, %c8 : i64
          %r1 = arith.andi %okr0, %okr1 : i1
          %r2 = arith.andi %okd0, %okd1 : i1
          %rok = arith.andi %r1, %r2 : i1
          %sok = arith.select %isrd, %rok, %aok : i1
          %f1 = arith.andi %okxa, %okxe : i1
          %f2 = arith.andi %f1, %okxn : i1
          %fok = arith.andi %f2, %sok : i1
          %noexc = arith.cmpi eq, %nexc, %c0 : i64
          %tok = arith.select %isf, %fok, %noexc : i1
          %bok = arith.andi %pok, %tok : i1
          %ok2 = arith.andi %ok, %bok : i1
          scf.yield %ok2 : i1
        }
        scf.yield %all : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %rb = arith.select %good, %nblk, %ebad : i64
      scf.yield %rb, %t : i64, i64
    } else {
      scf.yield %ebad, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }
  // Decodes block b of a validated typed extent into out (room for 1024
  // values; the block's m values are valid).  0 | -EBADMSG.
  func.func private @blk_decode(%src: !llvm.ptr, %type: i64, %b: i64, %m: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %ebad = arith.constant -74 : i64
    %kf = layout.constant @TCOL_F64
    %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
    %mn = layout.load %blk, @tcol_blk::@min : !llvm.ptr -> i64
    %o32 = layout.load %blk, @tcol_blk::@off : !llvm.ptr -> i32
    %off = arith.extui %o32 : i32 to i64
    %pp = func.call @byte(%src, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ffor_unpack(%pp, %w, %mn, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %isf = arith.cmpi eq, %type, %kf : i64
    %r = scf.if %isf -> (i64) {
      %nexc = func.call @ext16(%blk, %c1) : (!llvm.ptr, i64) -> i64
      %ef = func.call @ext16(%blk, %c2) : (!llvm.ptr, i64) -> i64
      %x32 = layout.load %blk, @tcol_blk::@xoff : !llvm.ptr -> i32
      %xoff = arith.extui %x32 : i32 to i64
      %xb = func.call @byte(%src, %xoff) : (!llvm.ptr, i64) -> !llvm.ptr
      %krd = layout.constant @TCOL_RD
      %rdf = arith.andi %ef, %krd : i64
      %isrd = arith.cmpi ne, %rdf, %c0 : i64
      %d = scf.if %isrd -> (i64) {
        // ALP-RD: out holds the right parts; dictionary, codes, exceptions.
        %c127 = arith.constant 127 : i64
        %c255 = arith.constant 255 : i64
        %c16 = arith.constant 16 : i64
        %c128 = arith.constant 128 : i64
        %rr = arith.andi %ef, %c255 : i64
        %d8 = arith.shrui %ef, %c8 : i64
        %dn = arith.andi %d8, %c127 : i64
        %cw = func.call @rd_cw(%dn) : (i64) -> i64
        %cp = func.call @byte(%xb, %c16) : (!llvm.ptr, i64) -> !llvm.ptr
        %cb = arith.muli %cw, %c128 : i64
        %xl = func.call @byte(%cp, %cb) : (!llvm.ptr, i64) -> !llvm.ptr
        %nb2 = arith.muli %nexc, %c2 : i64
        %xp = func.call @byte(%xl, %nb2) : (!llvm.ptr, i64) -> !llvm.ptr
        %y = llvm.call @alprd_decode(%out, %m, %rr, %dn, %xb, %cp, %cw, %xl, %xp, %nexc) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %nb8 = arith.muli %nexc, %c8 : i64
        %xp = func.call @byte(%xb, %nb8) : (!llvm.ptr, i64) -> !llvm.ptr
        %y = llvm.call @alpf_decode(%out, %m, %ef, %xb, %xp, %nexc, %out) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %y : i64
      }
      %ok = arith.cmpi eq, %d, %c0 : i64
      %y = arith.select %ok, %c0, %ebad : i64
      scf.yield %y : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @tcol_decode(%src: !llvm.ptr, %slen: i64, %dst: !llvm.ptr, %llen: i64) -> i64 {
    %hs0 = layout.size @tcol_hdr
    %big0 = arith.cmpi uge, %slen, %hs0 : i64
    %tab = scf.if %big0 -> (i1) {
      %t32 = layout.load %src, @tcol_hdr::@type : !llvm.ptr -> i32
      %t = arith.extui %t32 : i32 to i64
      %ktab = layout.constant @TCOL_TAB
      %is = arith.cmpi eq, %t, %ktab : i64
      scf.yield %is : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %res = scf.if %tab -> (i64) {
      %x = llvm.call @tcol_tab_decode(%src, %slen, %dst, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @col_decode(%src, %slen, %dst, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %res : i64
  }
  // A single column's chunk.
  func.func private @col_decode(%src: !llvm.ptr, %slen: i64, %dst: !llvm.ptr, %llen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %kb = layout.constant @TCOL_BLOCK
    %chk:2 = func.call @check(%src, %slen, %llen) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ok = arith.cmpi sge, %chk#0, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %n = arith.shrui %llen, %c3 : i64
      %sb = arith.muli %kb, %c8 : i64
      %scr = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %scr, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        %e = scf.for %b = %c0 to %chk#0 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
          %first = arith.muli %b, %kb : i64
          %dp = func.call @at8(%dst, %first) : (!llvm.ptr, i64) -> !llvm.ptr
          %whole = arith.cmpi eq, %m, %kb : i64
          %tgt = arith.select %whole, %dp, %scr : !llvm.ptr
          %d = func.call @blk_decode(%src, %chk#1, %b, %m, %tgt) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %part = arith.cmpi ne, %m, %kb : i64
          scf.if %part {
            %mb = arith.muli %m, %c8 : i64
            %cp = llvm.call @memcpy(%dp, %scr, %mb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          %first_err = arith.cmpi eq, %err, %c0 : i64
          %e2 = arith.select %first_err, %d, %err : i64
          scf.yield %e2 : i64
        }
        llvm.call @free(%scr) : (!llvm.ptr) -> ()
        %good = arith.cmpi eq, %e, %c0 : i64
        %y = arith.select %good, %llen, %e : i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %chk#0 : i64
    }
    return %r : i64
  }

  // ---- counters -------------------------------------------------------------------
  // The store's counters, allocated on first use (null: no memory).
  func.func @tcol_stats_of(%s: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = layout.addr %s, @store::@tcol : !llvm.ptr
    %cur = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %r = scf.if %have -> (!llvm.ptr) {
      scf.yield %cur : !llvm.ptr
    } else {
      %sz = layout.size @tcol_stats
      %t = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %t, %null : !llvm.ptr
      %x = scf.if %none -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        %res = llvm.cmpxchg %slot, %null, %t acq_rel acquire : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %res[1] : !llvm.struct<(ptr, i1)>
        %other = llvm.extractvalue %res[0] : !llvm.struct<(ptr, i1)>
        %y = scf.if %won -> (!llvm.ptr) {
          scf.yield %t : !llvm.ptr
        } else {
          llvm.call @free(%t) : (!llvm.ptr) -> ()
          scf.yield %other : !llvm.ptr
        }
        scf.yield %y : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Counter k (@tcol_stats field k: 0 rejected, 1 accepted, 2 compared,
  // 3 decoded, 4 tails, 5 table chunks, 6 difference columns, 7 reference
  // decodes) += 1.
  func.func @tcol_bump(%cs: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %p = func.call @at8(%cs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    return
  }
  func.func @st_tcol_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %known = arith.cmpi ult, %k, %c8 : i64
    %cs = layout.load %s, @store::@tcol atomic acquire : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cs, %null : !llvm.ptr
    %r = scf.if %known -> (i64) {
      %x = scf.if %have -> (i64) {
        %p = func.call @at8(%cs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func @st_tcol_free(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %cs = layout.load %s, @store::@tcol : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cs, %null : !llvm.ptr
    scf.if %have {
      llvm.call @free(%cs) : (!llvm.ptr) -> ()
      layout.store %null, %s, @store::@tcol : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // ---- chunk access ---------------------------------------------------------------
  // Opens a column chunk from its @pc record (tcol_chunk): (3, decoded
  // values in an owned buffer) when it has an appended tail (delta records,
  // merged by obj_chunk_load); else, for its base extent, (1, decoded
  // values, owner view) when its decoded bytes are resident, it is not a
  // typed extent, or its stored type differs from `want` (@TCOL_I64,
  // @TCOL_F64, @TCOL_TAB: deduplication can share one column's extent with
  // another column type or a table) (loaded without filling the cache),
  // (2, verified plaintext stored bytes, owner buffer, their length) for a
  // typed extent of type `want`, or (err, null, 0).  tcol_close(kind, p).
  func.func @tcol_open(%s: !llvm.ptr, %shard: i64, %pcr: !llvm.ptr, %want: i64) -> (i64, !llvm.ptr, i64) {
    %pv = layout.addr %pcr, @pc::@val : !llvm.ptr
    %dl = layout.load %pv, @chunk_val::@delta : !llvm.ptr -> i64
    %z0 = arith.constant 0 : i64
    %tailed = arith.cmpi ne, %dl, %z0 : i64
    %res:3 = scf.if %tailed -> (i64, !llvm.ptr, i64) {
      // An appended tail: base and delta records merged.
      %c64k = arith.constant 65536 : i64
      %enm = arith.constant -12 : i64
      %nl0 = llvm.mlir.zero : !llvm.ptr
      %b = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
      %nob = llvm.icmp "eq" %b, %nl0 : !llvm.ptr
      %y:3 = scf.if %nob -> (i64, !llvm.ptr, i64) {
        scf.yield %enm, %nl0, %z0 : i64, !llvm.ptr, i64
      } else {
        %l = llvm.call @obj_chunk_load(%s, %shard, %pcr, %b) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        %lok = arith.cmpi eq, %l, %z0 : i64
        %c3m = arith.constant 3 : i64
        %k = arith.select %lok, %c3m, %l : i64
        scf.if %lok {
        } else {
          llvm.call @free(%b) : (!llvm.ptr) -> ()
        }
        %bp = llvm.select %lok, %b, %nl0 : i1, !llvm.ptr
        scf.yield %k, %bp, %z0 : i64, !llvm.ptr, i64
      }
      scf.yield %y#0, %y#1, %y#2 : i64, !llvm.ptr, i64
    } else {
      %eid = layout.load %pv, @chunk_val::@base : !llvm.ptr -> i64
      %desc = layout.addr %pcr, @pc::@bdesc : !llvm.ptr
      %y:3 = func.call @open_base(%s, %shard, %eid, %desc, %want) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      scf.yield %y#0, %y#1, %y#2 : i64, !llvm.ptr, i64
    }
    return %res#0, %res#1, %res#2 : i64, !llvm.ptr, i64
  }
  func.func private @open_base(%s: !llvm.ptr, %shard: i64, %eid: i64, %desc: !llvm.ptr, %want: i64) -> (i64, !llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m32 = arith.constant 4294967295 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %key = llvm.call @st_cache_key(%s, %shard, %eid) : (!llvm.ptr, i64, i64) -> i64
    %hit = llvm.call @cache_get_ref(%key, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
    %ishit = llvm.icmp "ne" %hit, %null : !llvm.ptr
    %cc = layout.load %desc, @extent::@codec : !llvm.ptr -> i64
    %km = layout.constant @EXT_CODEC_MASK
    %id = arith.andi %cc, %km : i64
    %kt = layout.constant @CODEC_TCOL
    %typed = arith.cmpi eq, %id, %kt : i64
    %r:3 = scf.if %ishit -> (i64, !llvm.ptr, i64) {
      scf.yield %c1, %hit, %c0 : i64, !llvm.ptr, i64
    } else {
      %x:3 = scf.if %typed -> (i64, !llvm.ptr, i64) {
        %sl = layout.load %desc, @extent::@sizes : !llvm.ptr -> i64
        %stored = arith.andi %sl, %m32 : i64
        %buf = llvm.call @alloc(%stored) : (i64) -> !llvm.ptr
        %nb = llvm.icmp "eq" %buf, %null : !llvm.ptr
        %y:3 = scf.if %nb -> (i64, !llvm.ptr, i64) {
          scf.yield %enomem, %null, %c0 : i64, !llvm.ptr, i64
        } else {
          %rd = llvm.call @extent_read_stored(%s, %desc, %buf, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          %rok = arith.cmpi eq, %rd, %c0 : i64
          %ks = layout.constant @EXT_SEALED
          %sb = arith.andi %cc, %ks : i64
          %sealed = arith.cmpi ne, %sb, %c0 : i64
          %z:3 = scf.if %rok -> (i64, !llvm.ptr, i64) {
            %u:3 = scf.if %sealed -> (i64, !llvm.ptr, i64) {
              %pt = llvm.call @alloc(%stored) : (i64) -> !llvm.ptr
              %np = llvm.icmp "eq" %pt, %null : !llvm.ptr
              %v:3 = scf.if %np -> (i64, !llvm.ptr, i64) {
                scf.yield %enomem, %null, %c0 : i64, !llvm.ptr, i64
              } else {
                %n = llvm.call @st_unseal(%s, %buf, %stored, %pt) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
                %nok = arith.cmpi sge, %n, %c0 : i64
                %w:3 = scf.if %nok -> (i64, !llvm.ptr, i64) {
                  scf.yield %c2, %pt, %n : i64, !llvm.ptr, i64
                } else {
                  llvm.call @free(%pt) : (!llvm.ptr) -> ()
                  scf.yield %n, %null, %c0 : i64, !llvm.ptr, i64
                }
                scf.yield %w#0, %w#1, %w#2 : i64, !llvm.ptr, i64
              }
              llvm.call @free(%buf) : (!llvm.ptr) -> ()
              scf.yield %v#0, %v#1, %v#2 : i64, !llvm.ptr, i64
            } else {
              scf.yield %c2, %buf, %stored : i64, !llvm.ptr, i64
            }
            scf.yield %u#0, %u#1, %u#2 : i64, !llvm.ptr, i64
          } else {
            llvm.call @free(%buf) : (!llvm.ptr) -> ()
            scf.yield %rd, %null, %c0 : i64, !llvm.ptr, i64
          }
          scf.yield %z#0, %z#1, %z#2 : i64, !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1, %y#2 : i64, !llvm.ptr, i64
      } else {
        %kn = layout.constant @HINTW_NOCACHE
        %v = llvm.call @extent_load_ref(%s, %shard, %eid, %desc, %kn, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
        %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
        %e = llvm.load %lp : !llvm.ptr -> i64
        %k = arith.select %ok, %c1, %e : i64
        scf.yield %k, %v, %c0 : i64, !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1, %x#2 : i64, !llvm.ptr, i64
    }
    // Stored bytes of another column layout are read decoded.
    %isenc = arith.cmpi eq, %r#0, %c2 : i64
    %hs = layout.size @tcol_hdr
    %big = arith.cmpi uge, %r#2, %hs : i64
    %chk = arith.andi %isenc, %big : i1
    %other = scf.if %chk -> (i1) {
      %t32 = layout.load %r#1, @tcol_hdr::@type : !llvm.ptr -> i32
      %t = arith.extui %t32 : i32 to i64
      %ne = arith.cmpi ne, %t, %want : i64
      scf.yield %ne : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %o:3 = scf.if %other -> (i64, !llvm.ptr, i64) {
      llvm.call @free(%r#1) : (!llvm.ptr) -> ()
      %kn = layout.constant @HINTW_NOCACHE
      %v = llvm.call @extent_load_ref(%s, %shard, %eid, %desc, %kn, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
      %e = llvm.load %lp : !llvm.ptr -> i64
      %k = arith.select %ok, %c1, %e : i64
      scf.yield %k, %v, %c0 : i64, !llvm.ptr, i64
    } else {
      scf.yield %r#0, %r#1, %r#2 : i64, !llvm.ptr, i64
    }
    return %o#0, %o#1, %o#2 : i64, !llvm.ptr, i64
  }
  func.func @tcol_close(%kind: i64, %p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %isv = arith.cmpi eq, %kind, %c1 : i64
    %isb0 = arith.cmpi eq, %kind, %c2 : i64
    %ism = arith.cmpi eq, %kind, %c3 : i64
    %isb = arith.ori %isb0, %ism : i1
    scf.if %isv {
      llvm.call @cache_release(%p) : (!llvm.ptr) -> ()
    }
    scf.if %isb {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // ---- predicates and emission -------------------------------------------------------
  // Value bits v in [lo, hi]: signed integers, or f64 ordered comparison.
  func.func private @inrange(%isf: i1, %v: i64, %lo: i64, %hi: i64) -> i1 {
    %r = scf.if %isf -> (i1) {
      %vf = arith.bitcast %v : i64 to f64
      %lf = arith.bitcast %lo : i64 to f64
      %hf = arith.bitcast %hi : i64 to f64
      %a = arith.cmpf oge, %vf, %lf : f64
      %b = arith.cmpf ole, %vf, %hf : f64
      %x = arith.andi %a, %b : i1
      scf.yield %x : i1
    } else {
      %a = arith.cmpi sge, %v, %lo : i64
      %b = arith.cmpi sle, %v, %hi : i64
      %x = arith.andi %a, %b : i1
      scf.yield %x : i1
    }
    return %r : i1
  }
  // Appends position pos as match number `total` (kept below max).
  func.func private @emit(%sel: !llvm.ptr, %max: i64, %total: i64, %pos: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %room = arith.cmpi ult, %total, %max : i64
    scf.if %room {
      %p = func.call @at8(%sel, %total) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %pos, %p : i64, !llvm.ptr
    }
    %t = arith.addi %total, %c1 : i64
    return %t : i64
  }
  // Positions [from, from + n) all match when `match`.
  func.func private @emit_run(%sel: !llvm.ptr, %max: i64, %total: i64, %from: i64, %n: i64, %match: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cnt = arith.select %match, %n, %c0 : i64
    %used = arith.minui %total, %max : i64
    %room = arith.subi %max, %used : i64
    %keep = arith.minui %cnt, %room : i64
    scf.for %i = %c0 to %keep step %c1 : i64 {
      %pos = arith.addi %from, %i : i64
      %j = arith.addi %total, %i : i64
      %p = func.call @at8(%sel, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %pos, %p : i64, !llvm.ptr
    }
    %r = arith.addi %total, %cnt : i64
    return %r : i64
  }
  // Brute-force comparison of n decoded values from position `from`.
  func.func private @scan_vals(%isf: i1, %vals: !llvm.ptr, %n: i64, %from: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %total) -> (i64) : i64 {
      %p = func.call @at8(%vals, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %in = func.call @inrange(%isf, %v, %lo, %hi) : (i1, i64, i64, i64) -> i1
      %t2 = scf.if %in -> (i64) {
        %pos = arith.addi %from, %i : i64
        %x = func.call @emit(%sel, %max, %t, %pos) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %t : i64
      }
      scf.yield %t2 : i64
    }
    return %r : i64
  }

  // Scans the validated typed extent src (n values from position `from`)
  // block by block: matches appended after `total`; new total | err.
  func.func private @scan_typed(%cs: !llvm.ptr, %src: !llvm.ptr, %nblk: i64, %isf: i1, %n: i64, %from: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %total: i64, %vals: !llvm.ptr, %sel16: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %kb = layout.constant @TCOL_BLOCK
    %kf = layout.constant @TCOL_F64
    %ki = layout.constant @TCOL_I64
    %ty = arith.select %isf, %kf, %ki : i64
    %modep = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r:2 = scf.for %b = %c0 to %nblk step %c1 iter_args(%t = %total, %err = %c0) -> (i64, i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %y:2 = scf.if %ok -> (i64, i64) {
        %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
        %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
        %first = arith.muli %b, %kb : i64
        %pos0 = arith.addi %from, %first : i64
        %x:2 = scf.if %isf -> (i64, i64) {
          // f64: the summary of the non-NaN values decides or the block's
          // decoded values are compared.
          %fmn = layout.load %blk, @tcol_blk::@fmin : !llvm.ptr -> f64
          %fmx = layout.load %blk, @tcol_blk::@fmax : !llvm.ptr -> f64
          %nn = func.call @ext16(%blk, %c3) : (!llvm.ptr, i64) -> i64
          %lf = arith.bitcast %lo : i64 to f64
          %hf = arith.bitcast %hi : i64 to f64
          %valid = arith.cmpf ole, %lf, %hf : f64
          %below = arith.cmpf olt, %hf, %fmn : f64
          %above = arith.cmpf ogt, %lf, %fmx : f64
          %miss0 = arith.ori %below, %above : i1
          %tr = arith.constant true
          %inv = arith.xori %valid, %tr : i1
          %miss = arith.ori %miss0, %inv : i1
          %cl = arith.cmpf ole, %lf, %fmn : f64
          %ch = arith.cmpf oge, %hf, %fmx : f64
          %nonan = arith.cmpi eq, %nn, %c0 : i64
          %c12 = arith.andi %cl, %ch : i1
          %all = arith.andi %c12, %nonan : i1
          %mode0 = arith.select %all, %c1, %c2 : i64
          %mode = arith.select %miss, %c0, %mode0 : i64
          %mi = arith.index_cast %mode : i64 to index
          %z:2 = scf.index_switch %mi -> i64, i64
          case 0 {
            scf.yield %t, %c0 : i64, i64
          }
          case 1 {
            %tr2 = arith.constant true
            %t2 = func.call @emit_run(%sel, %max, %t, %pos0, %m, %tr2) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
            scf.yield %t2, %c0 : i64, i64
          }
          default {
            %d = func.call @blk_decode(%src, %ty, %b, %m, %vals) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            %dok = arith.cmpi eq, %d, %c0 : i64
            %w:2 = scf.if %dok -> (i64, i64) {
              %t2 = func.call @scan_vals(%isf, %vals, %m, %pos0, %lo, %hi, %sel, %max, %t) : (i1, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
              scf.yield %t2, %c0 : i64, i64
            } else {
              scf.yield %t, %d : i64, i64
            }
            scf.yield %w#0, %w#1 : i64, i64
          }
          func.call @tcol_bump(%cs, %mode) : (!llvm.ptr, i64) -> ()
          scf.yield %z#0, %z#1 : i64, i64
        } else {
          // i64: packed codes against the shifted range (ffor_select).
          %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
          %mn = layout.load %blk, @tcol_blk::@min : !llvm.ptr -> i64
          %mx = layout.load %blk, @tcol_blk::@max : !llvm.ptr -> i64
          %o32 = layout.load %blk, @tcol_blk::@off : !llvm.ptr -> i32
          %off = arith.extui %o32 : i32 to i64
          %pp = func.call @byte(%src, %off) : (!llvm.ptr, i64) -> !llvm.ptr
          %k = llvm.call @ffor_select(%pp, %w, %mn, %mx, %m, %lo, %hi, %sel16, %modep) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          %mode = llvm.load %modep : !llvm.ptr -> i64
          func.call @tcol_bump(%cs, %mode) : (!llvm.ptr, i64) -> ()
          %t2 = scf.for %i = %c0 to %k step %c1 iter_args(%tt = %t) -> (i64) : i64 {
            %sp = llvm.getelementptr %sel16[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
            %s16 = llvm.load %sp : !llvm.ptr -> i16
            %sv = arith.extui %s16 : i16 to i64
            %pos = arith.addi %pos0, %sv : i64
            %t3 = func.call @emit(%sel, %max, %tt, %pos) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %t3 : i64
          }
          scf.yield %t2, %c0 : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      } else {
        scf.yield %t, %err : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    }
    %bad = arith.cmpi ne, %r#1, %c0 : i64
    %res = arith.select %bad, %r#1, %r#0 : i64
    return %res : i64
  }

  // ---- column walk ----------------------------------------------------------------------
  // Column geometry: (chunks | err, type, values, chunk records).
  func.func private @columns(%s: !llvm.ptr, %oid: i64, %arrp: !llvm.ptr) -> (i64, i64, i64) {
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %hsz = layout.size @ohead
    %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nch = llvm.call @obj_col_chunks(%s, %oid, %head, %arrp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %kind = layout.load %head, @ohead::@kind : !llvm.ptr -> i64
    %kcs = layout.constant @KIND_CLASS_SHIFT
    %cl0 = arith.shrui %kind, %kcs : i64
    %cl = arith.andi %cl0, %c255 : i64
    %kcf = layout.constant @ASSET_COL_F64
    %isf = arith.cmpi eq, %cl, %kcf : i64
    %kf = layout.constant @TCOL_F64
    %ki = layout.constant @TCOL_I64
    %ty = arith.select %isf, %kf, %ki : i64
    %size = layout.load %head, @ohead::@size : !llvm.ptr -> i64
    %n = arith.shrui %size, %c3 : i64
    // A table's columns are scanned by store/tcoltab.mlir.
    %c15 = arith.constant 15 : i64
    %einval = arith.constant -22 : i64
    %c0 = arith.constant 0 : i64
    %kks = layout.constant @KIND_COLS_SHIFT
    %k0 = arith.shrui %kind, %kks : i64
    %km1 = arith.andi %k0, %c15 : i64
    %multi = arith.cmpi ne, %km1, %c0 : i64
    %ok = arith.cmpi sge, %nch, %c0 : i64
    %tab = arith.andi %multi, %ok : i1
    %r = arith.select %tab, %einval, %nch : i64
    return %r, %ty, %n : i64, i64, i64
  }
  // Chunk c's record: (present, values in the chunk, the @pc record for
  // tcol_open).
  func.func @tcol_chunk(%arr: !llvm.ptr, %c: i64) -> (i64, i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %m32 = arith.constant 4294967295 : i64
    %pcsz = layout.size @pc
    %o = arith.muli %c, %pcsz : i64
    %pc = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
    %v = layout.addr %pc, @pc::@val : !llvm.ptr
    %lens = layout.load %v, @chunk_val::@lens : !llvm.ptr -> i64
    %llen = arith.andi %lens, %m32 : i64
    %cnt = arith.shrui %llen, %c3 : i64
    %present = arith.cmpi ne, %had, %c0 : i64
    %p = arith.extui %present : i1 to i64
    return %p, %cnt, %pc : i64, i64, !llvm.ptr
  }

  func.func @obj_col_scan(%s: !llvm.ptr, %oid: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kf = layout.constant @TCOL_F64
    %shard = arith.shrui %oid, %c56 : i64
    %arrp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %arrp : !llvm.ptr, !llvm.ptr
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    %g:3 = func.call @columns(%s, %oid, %arrp) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %arr = llvm.load %arrp : !llvm.ptr -> !llvm.ptr
    %ok = arith.cmpi sge, %g#0, %c0 : i64
    %isf = arith.cmpi eq, %g#1, %kf : i64
    %r = scf.if %ok -> (i64) {
      %cs = func.call @tcol_stats_of(%s) : (!llvm.ptr) -> !llvm.ptr
      %nomem = llvm.icmp "eq" %cs, %null : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        %w:2 = func.call @walk(%s, %shard, %arr, %g#0, %g#2, %isf, %c0, %lo, %hi, %sel, %max, %c0, %cs) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
        %fail = arith.cmpi ne, %w#1, %c0 : i64
        %res = arith.select %fail, %w#1, %w#0 : i64
        scf.yield %res : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %g#0 : i64
    }
    %ha = llvm.icmp "ne" %arr, %null : !llvm.ptr
    scf.if %ha {
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
    }
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // Adds n decoded values to the running sum (i64 wrapping, f64 in order).
  func.func private @sum_vals(%isf: i1, %vals: !llvm.ptr, %n: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %p = func.call @at8(%vals, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %af = arith.bitcast %a : i64 to f64
      %vf = arith.bitcast %v : i64 to f64
      %sf = arith.addf %af, %vf : f64
      %sfb = arith.bitcast %sf : f64 to i64
      %si = arith.addi %a, %v : i64
      %s2 = arith.select %isf, %sfb, %si : i64
      scf.yield %s2 : i64
    }
    return %r : i64
  }
  // Sum of a validated typed extent of n values: i64 from the codes
  // (ffor_sum), f64 by decoding each block.  new sum | err in the second.
  func.func private @sum_typed(%src: !llvm.ptr, %nblk: i64, %isf: i1, %n: i64, %acc: i64, %vals: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kf = layout.constant @TCOL_F64
    %r:2 = scf.for %b = %c0 to %nblk step %c1 iter_args(%a = %acc, %err = %c0) -> (i64, i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %y:2 = scf.if %ok -> (i64, i64) {
        %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
        %x:2 = scf.if %isf -> (i64, i64) {
          %d = func.call @blk_decode(%src, %kf, %b, %m, %vals) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          %a2 = scf.if %dok -> (i64) {
            %s = func.call @sum_vals(%isf, %vals, %m, %a) : (i1, !llvm.ptr, i64, i64) -> i64
            scf.yield %s : i64
          } else {
            scf.yield %a : i64
          }
          scf.yield %a2, %d : i64, i64
        } else {
          %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
          %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
          %mn = layout.load %blk, @tcol_blk::@min : !llvm.ptr -> i64
          %o32 = layout.load %blk, @tcol_blk::@off : !llvm.ptr -> i32
          %off = arith.extui %o32 : i32 to i64
          %pp = func.call @byte(%src, %off) : (!llvm.ptr, i64) -> !llvm.ptr
          %s = llvm.call @ffor_sum(%pp, %w, %mn, %m) : (!llvm.ptr, i64, i64, i64) -> i64
          %a2 = arith.addi %a, %s : i64
          scf.yield %a2, %c0 : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      } else {
        scf.yield %a, %err : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @obj_col_sum(%s: !llvm.ptr, %oid: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kf = layout.constant @TCOL_F64
    %shard = arith.shrui %oid, %c56 : i64
    %arrp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %arrp : !llvm.ptr, !llvm.ptr
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    %g:3 = func.call @columns(%s, %oid, %arrp) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %arr = llvm.load %arrp : !llvm.ptr -> !llvm.ptr
    %ok = arith.cmpi sge, %g#0, %c0 : i64
    %isf = arith.cmpi eq, %g#1, %kf : i64
    %r = scf.if %ok -> (i64) {
      // f64 starts from -0.0, the identity of IEEE addition.
      %nz = arith.constant -9223372036854775808 : i64
      %acc0 = arith.select %isf, %nz, %c0 : i64
      %w:2 = func.call @walk(%s, %shard, %arr, %g#0, %g#2, %isf, %c1, %c0, %c0, %null, %c0, %acc0, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
      %fail = arith.cmpi ne, %w#1, %c0 : i64
      scf.if %fail {
      } else {
        llvm.store %w#0, %out : i64, !llvm.ptr
      }
      %res = arith.select %fail, %w#1, %g#2 : i64
      scf.yield %res : i64
    } else {
      scf.yield %g#0 : i64
    }
    %ha = llvm.icmp "ne" %arr, %null : !llvm.ptr
    scf.if %ha {
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
    }
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // ---- device choice: CPU or GPU decode (spec §41.4) ----------------------------
  // The device policy (@dev_mode: 0 auto, 1 cpu, 2 gpu), the counters
  // (@dev_cnt: i64 blocks decoded on the GPU, on the CPU, GPU dispatches,
  // GPU runs left to the CPU: not started or not finished in their bound)
  // and the cost model's EWMAs of nanoseconds per block (@dev_ns: CPU
  // scan, CPU sum, GPU scan, GPU sum; 0 = not measured).  Global, not per
  // store: they describe the machine.
  llvm.mlir.global internal @dev_mode(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @dev_cnt(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @dev_ns(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.func @monotonic_ns() -> i64
  llvm.func @vkc_get() -> !llvm.ptr
  llvm.func @vkc_begin(!llvm.ptr) -> i64
  llvm.func @vkc_put(!llvm.ptr)
  llvm.func @vkc_end(!llvm.ptr, i64)
  llvm.func @vkc_stage(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @vkc_run(!llvm.ptr, i64, i64) -> i64
  llvm.func @vkc_result(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @vkc_stat(!llvm.ptr, i64) -> i64

  func.func private @dev_at(%g: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  // EWMA k (weight 1/8, the first observation taken whole) += obs.
  func.func private @ewma(%k: i64, %obs: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %g = llvm.mlir.addressof @dev_ns : !llvm.ptr
    %p = func.call @dev_at(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %old = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = arith.subi %obs, %old : i64
    %d8 = arith.shrsi %d, %c3 : i64
    %upd = arith.addi %old, %d8 : i64
    %none = arith.cmpi eq, %old, %c0 : i64
    %new = arith.select %none, %obs, %upd : i64
    llvm.store %new, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @count(%k: i64, %v: i64) {
    %g = llvm.mlir.addressof @dev_cnt : !llvm.ptr
    %p = func.call @dev_at(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = llvm.atomicrmw add %p, %v monotonic : !llvm.ptr, i64
    return
  }

  // ffor_select's summary decision for block blk of m values and [lo, hi]
  // (lib/compress/ffor.mlir): 0 rejected, 1 accepted, 2 codes compared.
  func.func private @blk_mode(%blk: !llvm.ptr, %m: i64, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %mn = layout.load %blk, @tcol_blk::@min : !llvm.ptr -> i64
    %mx = layout.load %blk, @tcol_blk::@max : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %m, %c0 : i64
    %inv = arith.cmpi sgt, %lo, %hi : i64
    %below = arith.cmpi slt, %hi, %mn : i64
    %above = arith.cmpi sgt, %lo, %mx : i64
    %e1 = arith.ori %empty, %inv : i1
    %e2 = arith.ori %below, %above : i1
    %reject = arith.ori %e1, %e2 : i1
    %covlo = arith.cmpi sle, %lo, %mn : i64
    %covhi = arith.cmpi sge, %hi, %mx : i64
    %accept = arith.andi %covlo, %covhi : i1
    %m0 = arith.select %accept, %c1, %c2 : i64
    %r = arith.select %reject, %c0, %m0 : i64
    return %r : i64
  }
  // Block blk (m values) of an i64 extent goes to the GPU for operation
  // op (0 scan: its codes must be compared; 1 sum: it has codes, w > 0).
  func.func private @eligible(%blk: !llvm.ptr, %m: i64, %op: i64, %lo: i64, %hi: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %mode = func.call @blk_mode(%blk, %m, %lo, %hi) : (!llvm.ptr, i64, i64, i64) -> i64
    %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
    %cmp = arith.cmpi eq, %mode, %c2 : i64
    %has = arith.cmpi ne, %w, %c0 : i64
    %scan = arith.cmpi eq, %op, %c0 : i64
    %r = arith.select %scan, %cmp, %has : i1
    return %r : i1
  }
  // (eligible blocks, their packed bytes) of a validated i64 extent.
  func.func private @elig_count(%src: !llvm.ptr, %nblk: i64, %n: i64, %op: i64, %lo: i64, %hi: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %r:2 = scf.for %b = %c0 to %nblk step %c1 iter_args(%k = %c0, %by = %c0) -> (i64, i64) : i64 {
      %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
      %el = func.call @eligible(%blk, %m, %op, %lo, %hi) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
      %pb = arith.muli %w, %c128 : i64
      %k1 = arith.addi %k, %c1 : i64
      %by1 = arith.addi %by, %pb : i64
      %k2 = arith.select %el, %k1, %k : i64
      %by2 = arith.select %el, %by1, %by : i64
      scf.yield %k2, %by2 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // A window's chunk handles: per chunk (kind 0 absent, 1 decoded view,
  // 2 typed stored bytes; pointer; stored length; blocks).
  func.func private @hnd(%h: !llvm.ptr, %j: i64, %f: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %b = arith.muli %j, %c4 : i64
    %i = arith.addi %b, %f : i64
    %p = llvm.getelementptr %h[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @hld(%h: !llvm.ptr, %j: i64, %f: i64) -> i64 {
    %p = func.call @hnd(%h, %j, %f) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @hst(%h: !llvm.ptr, %j: i64, %f: i64, %v: i64) {
    %p = func.call @hnd(%h, %j, %f) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  // Pass 1 of a window: opens chunks cc, cc + 1, ... (at most wmax, and
  // while another chunk's eight blocks and 64 KiB of packed words fit a
  // GPU run) into handles h, validating typed extents and counting their
  // eligible i64 blocks.  (chunks opened, eligible blocks, 0 | err); on an
  // error the handles opened so far are still to be closed.
  func.func private @win_open(%s: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %cc: i64, %nch: i64, %wmax: i64, %isf: i1, %op: i64, %lo: i64, %hi: i64, %h: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c64k = arith.constant 65536 : i64
    %kmax = layout.constant @VKC_BLOCKS
    %dmax = layout.constant @VKC_DATA
    %r:4 = scf.while (%j = %c0, %k = %c0, %by = %c0, %err = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %ci = arith.addi %cc, %j : i64
      %a0 = arith.cmpi ult, %j, %wmax : i64
      %a1 = arith.cmpi ult, %ci, %nch : i64
      %a2 = arith.cmpi eq, %err, %c0 : i64
      %k8 = arith.addi %k, %c8 : i64
      %a3 = arith.cmpi ule, %k8, %kmax : i64
      %b64 = arith.addi %by, %c64k : i64
      %a4 = arith.cmpi ule, %b64, %dmax : i64
      %first = arith.cmpi eq, %j, %c0 : i64
      %fits = arith.andi %a3, %a4 : i1
      %room = arith.ori %first, %fits : i1
      %b0 = arith.andi %a0, %a1 : i1
      %b1 = arith.andi %a2, %room : i1
      %go = arith.andi %b0, %b1 : i1
      scf.condition(%go) %j, %k, %by, %err : i64, i64, i64, i64
    } do {
    ^bb0(%j: i64, %k: i64, %by: i64, %err: i64):
      %ci = arith.addi %cc, %j : i64
      %ch:3 = func.call @tcol_chunk(%arr, %ci) : (!llvm.ptr, i64) -> (i64, i64, !llvm.ptr)
      %present = arith.cmpi eq, %ch#0, %c1 : i64
      %u:4 = scf.if %present -> (i64, i64, i64, i64) {
        %kf = layout.constant @TCOL_F64
        %ki = layout.constant @TCOL_I64
        %want = arith.select %isf, %kf, %ki : i64
        %op3:3 = func.call @tcol_open(%s, %shard, %ch#2, %want) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
        %oerr = arith.cmpi slt, %op3#0, %c0 : i64
        %v:4 = scf.if %oerr -> (i64, i64, i64, i64) {
          scf.yield %j, %k, %by, %op3#0 : i64, i64, i64, i64
        } else {
          %pi = llvm.ptrtoint %op3#1 : !llvm.ptr to i64
          func.call @hst(%h, %j, %c0, %op3#0) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @hst(%h, %j, %c1, %pi) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @hst(%h, %j, %c2, %op3#2) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @hst(%h, %j, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
          %j1 = arith.addi %j, %c1 : i64
          %typed = arith.cmpi eq, %op3#0, %c2 : i64
          %w:4 = scf.if %typed -> (i64, i64, i64, i64) {
            %cb = arith.shli %ch#1, %c3 : i64
            %chk:2 = func.call @check(%op3#1, %op3#2, %cb) : (!llvm.ptr, i64, i64) -> (i64, i64)
            %cbad = arith.cmpi slt, %chk#0, %c0 : i64
            %x:4 = scf.if %cbad -> (i64, i64, i64, i64) {
              scf.yield %j1, %k, %by, %chk#0 : i64, i64, i64, i64
            } else {
              func.call @hst(%h, %j, %c3, %chk#0) : (!llvm.ptr, i64, i64, i64) -> ()
              %t:2 = scf.if %isf -> (i64, i64) {
                scf.yield %c0, %c0 : i64, i64
              } else {
                %e:2 = func.call @elig_count(%op3#1, %chk#0, %ch#1, %op, %lo, %hi) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64)
                scf.yield %e#0, %e#1 : i64, i64
              }
              %k2 = arith.addi %k, %t#0 : i64
              %by2 = arith.addi %by, %t#1 : i64
              scf.yield %j1, %k2, %by2, %c0 : i64, i64, i64, i64
            }
            scf.yield %x#0, %x#1, %x#2, %x#3 : i64, i64, i64, i64
          } else {
            scf.yield %j1, %k, %by, %c0 : i64, i64, i64, i64
          }
          scf.yield %w#0, %w#1, %w#2, %w#3 : i64, i64, i64, i64
        }
        scf.yield %v#0, %v#1, %v#2, %v#3 : i64, i64, i64, i64
      } else {
        func.call @hst(%h, %j, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1, %k, %by, %c0 : i64, i64, i64, i64
      }
      scf.yield %u#0, %u#1, %u#2, %u#3 : i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#3 : i64, i64, i64
  }
  func.func private @win_close(%h: !llvm.ptr, %nw: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %j = %c0 to %nw step %c1 : i64 {
      %kind = func.call @hld(%h, %j, %c0) : (!llvm.ptr, i64, i64) -> i64
      %pi = func.call @hld(%h, %j, %c1) : (!llvm.ptr, i64, i64) -> i64
      %p = llvm.inttoptr %pi : i64 to !llvm.ptr
      func.call @tcol_close(%kind, %p) : (i64, !llvm.ptr) -> ()
    }
    return
  }

  // Stages the eligible blocks of the window's typed i64 extents, in
  // position order, for one GPU run in run slot `run`.  0 | err.
  func.func private @win_stage(%ctx: !llvm.ptr, %run: i64, %h: !llvm.ptr, %nw: i64, %arr: !llvm.ptr, %cc: i64, %op: i64, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %r = scf.for %j = %c0 to %nw step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %kind = func.call @hld(%h, %j, %c0) : (!llvm.ptr, i64, i64) -> i64
      %typed = arith.cmpi eq, %kind, %c2 : i64
      %e = scf.if %typed -> (i64) {
        %pi = func.call @hld(%h, %j, %c1) : (!llvm.ptr, i64, i64) -> i64
        %src = llvm.inttoptr %pi : i64 to !llvm.ptr
        %nblk = func.call @hld(%h, %j, %c3) : (!llvm.ptr, i64, i64) -> i64
        %ci = arith.addi %cc, %j : i64
        %ch:3 = func.call @tcol_chunk(%arr, %ci) : (!llvm.ptr, i64) -> (i64, i64, !llvm.ptr)
        %eb = scf.for %b = %c0 to %nblk step %c1 iter_args(%eb0 = %err) -> (i64) : i64 {
          %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
          %m = func.call @blk_len(%ch#1, %b) : (i64, i64) -> i64
          %el = func.call @eligible(%blk, %m, %op, %lo, %hi) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          %e2 = scf.if %el -> (i64) {
            %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
            %mn = layout.load %blk, @tcol_blk::@min : !llvm.ptr -> i64
            %mx = layout.load %blk, @tcol_blk::@max : !llvm.ptr -> i64
            %o32 = layout.load %blk, @tcol_blk::@off : !llvm.ptr -> i32
            %off = arith.extui %o32 : i32 to i64
            %pp = func.call @byte(%src, %off) : (!llvm.ptr, i64) -> !llvm.ptr
            // Scan: the codes in [max(lo, base) - base, min(hi, max) -
            // base] (ffor_select); sum: no predicate (clo > chi).
            %l0 = arith.maxsi %lo, %mn : i64
            %h0 = arith.minsi %hi, %mx : i64
            %clo0 = arith.subi %l0, %mn : i64
            %chi0 = arith.subi %h0, %mn : i64
            %scan = arith.cmpi eq, %op, %c0 : i64
            %clo = arith.select %scan, %clo0, %c1 : i64
            %chi = arith.select %scan, %chi0, %c0 : i64
            %slot = llvm.call @vkc_stage(%ctx, %run, %pp, %w, %m, %clo, %chi) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
            %sbad = arith.cmpi slt, %slot, %c0 : i64
            %e3 = arith.select %sbad, %slot, %c0 : i64
            %e4 = func.call @first_err(%eb0, %e3) : (i64, i64) -> i64
            scf.yield %e4 : i64
          } else {
            scf.yield %eb0 : i64
          }
          scf.yield %e2 : i64
        }
        scf.yield %eb : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %e : i64
    }
    return %r : i64
  }
  func.func private @first_err(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %a, %c0 : i64
    %r = arith.select %bad, %a, %b : i64
    return %r : i64
  }

  func.func private @scan_gpu(%results: !llvm.ptr, %cs: !llvm.ptr, %src: !llvm.ptr, %nblk: i64, %n: i64, %from: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %total: i64, %slot: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %kb = layout.constant @TCOL_BLOCK
    %r:2 = scf.for %b = %c0 to %nblk step %c1 iter_args(%t = %total, %sl = %slot) -> (i64, i64) : i64 {
      %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
      %first = arith.muli %b, %kb : i64
      %pos0 = arith.addi %from, %first : i64
      %mode = func.call @blk_mode(%blk, %m, %lo, %hi) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @tcol_bump(%cs, %mode) : (!llvm.ptr, i64) -> ()
      %mi = arith.index_cast %mode : i64 to index
      %y:2 = scf.index_switch %mi -> i64, i64
      case 0 {
        scf.yield %t, %sl : i64, i64
      }
      case 1 {
        %t2 = func.call @emit_run(%sel, %max, %t, %pos0, %m, %true) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
        scf.yield %t2, %sl : i64, i64
      }
      default {
        %offset = arith.muli %sl, %c16 : i64
        %res = func.call @at8(%results, %offset) : (!llvm.ptr, i64) -> !llvm.ptr
        %t2 = scf.for %i = %c0 to %c16 step %c1 iter_args(%tt = %t) -> (i64) : i64 {
          %wp = func.call @at8(%res, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %bits = llvm.load %wp : !llvm.ptr -> i64
          %base0 = arith.muli %i, %c64 : i64
          %base = arith.addi %pos0, %base0 : i64
          %e:2 = scf.while (%bb = %bits, %ttt = %tt) : (i64, i64) -> (i64, i64) {
            %more = arith.cmpi ne, %bb, %c0 : i64
            %room = arith.cmpi ult, %ttt, %max : i64
            %emit = arith.andi %more, %room : i1
            scf.condition(%emit) %bb, %ttt : i64, i64
          } do {
          ^bb0(%b2: i64, %t3: i64):
            %tz = math.cttz %b2 : i64
            %pos = arith.addi %base, %tz : i64
            %p = func.call @at8(%sel, %t3) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %pos, %p : i64, !llvm.ptr
            %t4 = arith.addi %t3, %c1 : i64
            %bm1 = arith.subi %b2, %c1 : i64
            %b3 = arith.andi %b2, %bm1 : i64
            scf.yield %b3, %t4 : i64, i64
          }
          %rest = math.ctpop %e#0 : i64
          %next = arith.addi %e#1, %rest : i64
          scf.yield %next : i64
        }
        %sl2 = arith.addi %sl, %c1 : i64
        scf.yield %t2, %sl2 : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func private @sum_gpu(%results: !llvm.ptr, %src: !llvm.ptr, %nblk: i64, %n: i64, %acc: i64, %slot: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:2 = scf.for %b = %c0 to %nblk step %c1 iter_args(%a = %acc, %sl = %slot) -> (i64, i64) : i64 {
      %blk = func.call @blk_at(%src, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = func.call @blk_len(%n, %b) : (i64, i64) -> i64
      %w = func.call @ext16(%blk, %c0) : (!llvm.ptr, i64) -> i64
      %mn = layout.load %blk, @tcol_blk::@min : !llvm.ptr -> i64
      %nb = arith.muli %m, %mn : i64
      %a1 = arith.addi %a, %nb : i64
      %has = arith.cmpi ne, %w, %c0 : i64
      %y:2 = scf.if %has -> (i64, i64) {
        %sp = func.call @at8(%results, %sl) : (!llvm.ptr, i64) -> !llvm.ptr
        %cs = llvm.load %sp : !llvm.ptr -> i64
        %a2 = arith.addi %a1, %cs : i64
        %sl2 = arith.addi %sl, %c1 : i64
        scf.yield %a2, %sl2 : i64, i64
      } else {
        scf.yield %a1, %sl : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Pass 2 of a GPU window (run slot `run`): the chunks' contributions in
  // position order (op 0: matches appended to sel; 1: the running sum),
  // typed i64 extents from the GPU's results; then every chunk's zero
  // tail.  (result, 0 | err, nanoseconds spent on typed i64 extents).
  func.func private @win_emit(%ctx: !llvm.ptr, %run: i64, %h: !llvm.ptr, %nw: i64, %arr: !llvm.ptr, %cc: i64, %nv: i64, %isf: i1, %op: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %acc0: i64, %cs: !llvm.ptr) -> (i64, i64, i64) {
    %results = llvm.call @vkc_result(%ctx, %run) : (!llvm.ptr, i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %kc = layout.constant @TCOL_CHUNK
    %scan = arith.cmpi eq, %op, %c0 : i64
    %zin = func.call @inrange(%isf, %c0, %lo, %hi) : (i1, i64, i64, i64) -> i1
    %true = arith.constant true
    %isi = arith.xori %isf, %true : i1
    %r:4 = scf.for %j = %c0 to %nw step %c1 iter_args(%a = %acc0, %err = %c0, %ns = %c0, %sl = %c0) -> (i64, i64, i64, i64) : i64 {
      %live = arith.cmpi eq, %err, %c0 : i64
      %y:4 = scf.if %live -> (i64, i64, i64, i64) {
        %ci = arith.addi %cc, %j : i64
        %from = arith.muli %ci, %kc : i64
        %left = arith.subi %nv, %from : i64
        %span = arith.minui %left, %kc : i64
        %ch:3 = func.call @tcol_chunk(%arr, %ci) : (!llvm.ptr, i64) -> (i64, i64, !llvm.ptr)
        %present = arith.cmpi eq, %ch#0, %c1 : i64
        %cnt = arith.minui %ch#1, %span : i64
        %kind = func.call @hld(%h, %j, %c0) : (!llvm.ptr, i64, i64) -> i64
        %pi = func.call @hld(%h, %j, %c1) : (!llvm.ptr, i64, i64) -> i64
        %p = llvm.inttoptr %pi : i64 to !llvm.ptr
        %nblk = func.call @hld(%h, %j, %c3) : (!llvm.ptr, i64, i64) -> i64
        // Decoded values: resident (1) or a merged tail (3).
        %isres = arith.cmpi eq, %kind, %c1 : i64
        %ismrg = arith.cmpi eq, %kind, %c3 : i64
        %isview = arith.ori %isres, %ismrg : i1
        %istyped = arith.cmpi eq, %kind, %c2 : i64
        %u:4 = scf.if %isview -> (i64, i64, i64, i64) {
          %v = scf.if %scan -> (i64) {
            func.call @tcol_bump(%cs, %c3) : (!llvm.ptr, i64) -> ()
            %t2 = func.call @scan_vals(%isf, %p, %cnt, %from, %lo, %hi, %sel, %max, %a) : (i1, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
            scf.yield %t2 : i64
          } else {
            %s2 = func.call @sum_vals(%isf, %p, %cnt, %a) : (i1, !llvm.ptr, i64, i64) -> i64
            scf.yield %s2 : i64
          }
          scf.yield %v, %c0, %ns, %sl : i64, i64, i64, i64
        } else {
          %w:4 = scf.if %istyped -> (i64, i64, i64, i64) {
            %t0 = llvm.call @monotonic_ns() : () -> i64
            %z:2 = scf.if %scan -> (i64, i64) {
              %g:2 = func.call @scan_gpu(%results, %cs, %p, %nblk, %ch#1, %from, %lo, %hi, %sel, %max, %a, %sl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> (i64, i64)
              scf.yield %g#0, %g#1 : i64, i64
            } else {
              %g:2 = func.call @sum_gpu(%results, %p, %nblk, %ch#1, %a, %sl) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
              scf.yield %g#0, %g#1 : i64, i64
            }
            %t1 = llvm.call @monotonic_ns() : () -> i64
            %dt = arith.subi %t1, %t0 : i64
            %dti = arith.select %isi, %dt, %c0 : i64
            %ns2 = arith.addi %ns, %dti : i64
            scf.yield %z#0, %c0, %ns2, %z#1 : i64, i64, i64, i64
          } else {
            scf.yield %a, %c0, %ns, %sl : i64, i64, i64, i64
          }
          scf.yield %w#0, %w#1, %w#2, %w#3 : i64, i64, i64, i64
        }
        // The chunk's zero tail (never written, or a short extent): value
        // 0 matches when 0 lies in [lo, hi]; adding one +0.0 to an f64 sum
        // is adding any number of them.
        %have = arith.select %present, %cnt, %c0 : i64
        %zf = arith.addi %from, %have : i64
        %zn = arith.subi %span, %have : i64
        %ok = arith.cmpi eq, %u#1, %c0 : i64
        %tail = scf.if %scan -> (i64) {
          %zm = arith.andi %zin, %ok : i1
          %t3 = func.call @emit_run(%sel, %max, %u#0, %zf, %zn, %zm) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
          scf.yield %t3 : i64
        } else {
          %some = arith.cmpi ult, %have, %span : i64
          %zadd = arith.andi %some, %isf : i1
          %af = arith.bitcast %u#0 : i64 to f64
          %zf0 = arith.constant 0.0 : f64
          %sf = arith.addf %af, %zf0 : f64
          %sb = arith.bitcast %sf : f64 to i64
          %a3 = arith.select %zadd, %sb, %u#0 : i64
          scf.yield %a3 : i64
        }
        scf.yield %tail, %u#1, %u#2, %u#3 : i64, i64, i64, i64
      } else {
        scf.yield %a, %err, %ns, %sl : i64, i64, i64, i64
      }
      scf.yield %y#0, %y#1, %y#2, %y#3 : i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // GPU decode of k eligible blocks wins for operation op: the CPU's
  // measured cost per block exceeds the GPU's (measured, or calibrated
  // at setup until measured) by more than the submission costs over k
  // blocks, k (cpu - gpu) > submit.
  func.func private @gpu_wins(%ctx: !llvm.ptr, %op: i64, %k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %g = llvm.mlir.addressof @dev_ns : !llvm.ptr
    %pc = func.call @dev_at(%g, %op) : (!llvm.ptr, i64) -> !llvm.ptr
    %gi = arith.addi %op, %c2 : i64
    %pg = func.call @dev_at(%g, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
    %cpu = llvm.load %pc atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %gm = llvm.load %pg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %cal = llvm.call @vkc_stat(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %sub = llvm.call @vkc_stat(%ctx, %c0) : (!llvm.ptr, i64) -> i64
    %unm = arith.cmpi eq, %gm, %c0 : i64
    %gpu = arith.select %unm, %cal, %gm : i64
    %gain = arith.subi %cpu, %gpu : i64
    %pos = arith.cmpi sgt, %gain, %c0 : i64
    %total = arith.muli %k, %gain : i64
    %pays = arith.cmpi sgt, %total, %sub : i64
    %meas = arith.cmpi ne, %cpu, %c0 : i64
    %a = arith.andi %pos, %pays : i1
    %r = arith.andi %a, %meas : i1
    return %r : i1
  }

  // ---- CPU windows: chunk tasks ---------------------------------------------------
  // A CPU window's chunks are independent work (spec §41.3 fixes only the
  // order of the results): each runs as a task (work.parallel_for, or
  // work.parallel_reduce for i64 sums, grain @TCOL_CPU_GRAIN chunks, the
  // measured cutoff: test_store_tcol_par_bench) that writes its matches,
  // partial sum or decoded f64 values into its own slot, and the window's
  // results are combined in chunk order: matches concatenated by the
  // prefix sum of the chunks' counts (each chunk keeps at most the room
  // left before its window, so later windows past max only count), i64
  // partial sums added (wrapping), f64 values added one by one in position
  // order (the declared order of the sum).  Slot words (@tcol_cslot).

  func.func private @cslot(%slots: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %sz = layout.size @tcol_cslot
    %o = arith.muli %j, %sz : i64
    %p = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Chunk j of the window at chunk cc on the CPU into slot j and its part
  // (64 KiB) of rbuf: opened here (and closed) when h is null, else from
  // the window's handles.  Returns the chunk's i64 partial sum (op 1,
  // not f64), else 0.
  func.func private @cpu_chunk(%s: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %cc: i64, %j: i64, %h: !llvm.ptr, %nv: i64, %isf: i1, %op: i64, %lo: i64, %hi: i64, %cs: !llvm.ptr, %slots: !llvm.ptr, %rbuf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64k = arith.constant 65536 : i64
    %scrb = arith.constant 10240 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %kc = layout.constant @TCOL_CHUNK
    %kb = layout.constant @TCOL_BLOCK
    %kf = layout.constant @TCOL_F64
    %ki = layout.constant @TCOL_I64
    %tstart = llvm.call @monotonic_ns() : () -> i64
    %sl = func.call @cslot(%slots, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %ro = arith.muli %j, %c64k : i64
    %out = llvm.getelementptr %rbuf[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %scan = arith.cmpi eq, %op, %c0 : i64
    %isi = arith.xori %isf, %true : i1
    %ci = arith.addi %cc, %j : i64
    %from = arith.muli %ci, %kc : i64
    %left = arith.subi %nv, %from : i64
    %span = arith.minui %left, %kc : i64
    %ch:3 = func.call @tcol_chunk(%arr, %ci) : (!llvm.ptr, i64) -> (i64, i64, !llvm.ptr)
    %present = arith.cmpi eq, %ch#0, %c1 : i64
    %cnt = arith.minui %ch#1, %span : i64
    %own = llvm.icmp "eq" %h, %null : !llvm.ptr
    // (kind, pointer, blocks, error)
    %hd:4 = scf.if %own -> (i64, !llvm.ptr, i64, i64) {
      %o:4 = scf.if %present -> (i64, !llvm.ptr, i64, i64) {
        %want = arith.select %isf, %kf, %ki : i64
        %op3:3 = func.call @tcol_open(%s, %shard, %ch#2, %want) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
        %oerr = arith.cmpi slt, %op3#0, %c0 : i64
        %v:4 = scf.if %oerr -> (i64, !llvm.ptr, i64, i64) {
          scf.yield %c0, %null, %c0, %op3#0 : i64, !llvm.ptr, i64, i64
        } else {
          %typed = arith.cmpi eq, %op3#0, %c2 : i64
          %w:4 = scf.if %typed -> (i64, !llvm.ptr, i64, i64) {
            %cb = arith.shli %ch#1, %c3 : i64
            %chk:2 = func.call @check(%op3#1, %op3#2, %cb) : (!llvm.ptr, i64, i64) -> (i64, i64)
            %cbad = arith.cmpi slt, %chk#0, %c0 : i64
            %e = arith.select %cbad, %chk#0, %c0 : i64
            %nb = arith.select %cbad, %c0, %chk#0 : i64
            scf.yield %op3#0, %op3#1, %nb, %e : i64, !llvm.ptr, i64, i64
          } else {
            scf.yield %op3#0, %op3#1, %c0, %c0 : i64, !llvm.ptr, i64, i64
          }
          scf.yield %w#0, %w#1, %w#2, %w#3 : i64, !llvm.ptr, i64, i64
        }
        scf.yield %v#0, %v#1, %v#2, %v#3 : i64, !llvm.ptr, i64, i64
      } else {
        scf.yield %c0, %null, %c0, %c0 : i64, !llvm.ptr, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2, %o#3 : i64, !llvm.ptr, i64, i64
    } else {
      %kind = func.call @hld(%h, %j, %c0) : (!llvm.ptr, i64, i64) -> i64
      %pi = func.call @hld(%h, %j, %c1) : (!llvm.ptr, i64, i64) -> i64
      %p = llvm.inttoptr %pi : i64 to !llvm.ptr
      %nblk = func.call @hld(%h, %j, %c3) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %kind, %p, %nblk, %c0 : i64, !llvm.ptr, i64, i64
    }
    %scr = llvm.call @alloc(%scrb) : (i64) -> !llvm.ptr
    %noscr = llvm.icmp "eq" %scr, %null : !llvm.ptr
    %ok0 = arith.cmpi eq, %hd#3, %c0 : i64
    %e0 = arith.select %noscr, %enomem, %hd#3 : i64
    %e00 = arith.select %ok0, %e0, %hd#3 : i64
    %go = arith.cmpi eq, %e00, %c0 : i64
    %isres = arith.cmpi eq, %hd#0, %c1 : i64
    %ismrg = arith.cmpi eq, %hd#0, %c3 : i64
    %isview = arith.ori %isres, %ismrg : i1
    %istyped = arith.cmpi eq, %hd#0, %c2 : i64
    %ti = arith.andi %istyped, %isi : i1
    %have = arith.select %present, %cnt, %c0 : i64
    %zf = arith.addi %from, %have : i64
    %zn = arith.subi %span, %have : i64
    // (count | partial sum, error, typed i64 ns, f64 values written, eligible blocks)
    %res:5 = scf.if %go -> (i64, i64, i64, i64, i64) {
      %o8k = arith.constant 8192 : i64
      %sel16 = func.call @byte(%scr, %o8k) : (!llvm.ptr, i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %elig = scf.if %ti -> (i64) {
        %e:2 = func.call @elig_count(%hd#1, %hd#2, %ch#1, %op, %lo, %hi) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64)
        scf.yield %e#0 : i64
      } else {
        scf.yield %c0 : i64
      }
      %opi = arith.index_cast %op : i64 to index
      %w:4 = scf.if %scan -> (i64, i64, i64, i64) {
        %cap = layout.load %sl, @tcol_cslot::@cap : !llvm.ptr -> i64
        %z:2 = scf.if %isview -> (i64, i64) {
          func.call @tcol_bump(%cs, %c3) : (!llvm.ptr, i64) -> ()
          %t = func.call @scan_vals(%isf, %hd#1, %cnt, %from, %lo, %hi, %out, %cap, %c0) : (i1, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %t, %c0 : i64, i64
        } else {
          %y:2 = scf.if %istyped -> (i64, i64) {
            %t = func.call @scan_typed(%cs, %hd#1, %hd#2, %isf, %ch#1, %from, %lo, %hi, %out, %cap, %c0, %scr, %sel16) : (!llvm.ptr, !llvm.ptr, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
            %tbad = arith.cmpi slt, %t, %c0 : i64
            %tv = arith.select %tbad, %c0, %t : i64
            %te = arith.select %tbad, %t, %c0 : i64
            scf.yield %tv, %te : i64, i64
          } else {
            scf.yield %c0, %c0 : i64, i64
          }
          scf.yield %y#0, %y#1 : i64, i64
        }
        %zin = func.call @inrange(%isf, %c0, %lo, %hi) : (i1, i64, i64, i64) -> i1
        %zok = arith.cmpi eq, %z#1, %c0 : i64
        %zm = arith.andi %zin, %zok : i1
        %t3 = func.call @emit_run(%out, %cap, %z#0, %zf, %zn, %zm) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
        scf.yield %t3, %z#1, %c0, %c0 : i64, i64, i64, i64
      } else {
        %u:3 = scf.if %isf -> (i64, i64, i64) {
          // f64: the values in position order into out.
          %v:2 = scf.if %isview -> (i64, i64) {
            %bytes = arith.shli %cnt, %c3 : i64
            %m = llvm.call @memcpy(%out, %hd#1, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            scf.yield %cnt, %c0 : i64, i64
          } else {
            %y:2 = scf.if %istyped -> (i64, i64) {
              %de = scf.for %b = %c0 to %hd#2 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
                %ok = arith.cmpi eq, %err, %c0 : i64
                %x = scf.if %ok -> (i64) {
                  %m = func.call @blk_len(%ch#1, %b) : (i64, i64) -> i64
                  %bo = arith.muli %b, %kb : i64
                  %dst = func.call @at8(%out, %bo) : (!llvm.ptr, i64) -> !llvm.ptr
                  %d = func.call @blk_decode(%hd#1, %kf, %b, %m, %dst) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
                  scf.yield %d : i64
                } else {
                  scf.yield %err : i64
                }
                scf.yield %x : i64
              }
              scf.yield %ch#1, %de : i64, i64
            } else {
              scf.yield %c0, %c0 : i64, i64
            }
            scf.yield %y#0, %y#1 : i64, i64
          }
          scf.yield %c0, %v#1, %v#0 : i64, i64, i64
        } else {
          %v:2 = scf.if %isview -> (i64, i64) {
            %s2 = func.call @sum_vals(%isf, %hd#1, %cnt, %c0) : (i1, !llvm.ptr, i64, i64) -> i64
            scf.yield %s2, %c0 : i64, i64
          } else {
            %y:2 = scf.if %istyped -> (i64, i64) {
              %st:2 = func.call @sum_typed(%hd#1, %hd#2, %isf, %ch#1, %c0, %scr) : (!llvm.ptr, i64, i1, i64, i64, !llvm.ptr) -> (i64, i64)
              scf.yield %st#0, %st#1 : i64, i64
            } else {
              scf.yield %c0, %c0 : i64, i64
            }
            scf.yield %y#0, %y#1 : i64, i64
          }
          scf.yield %v#0, %v#1, %c0 : i64, i64, i64
        }
        scf.yield %u#0, %u#1, %c0, %u#2 : i64, i64, i64, i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %dti = arith.select %ti, %dt, %c0 : i64
      scf.yield %w#0, %w#1, %dti, %w#3, %elig : i64, i64, i64, i64, i64
    } else {
      scf.yield %c0, %e00, %c0, %c0, %c0 : i64, i64, i64, i64, i64
    }
    func.call @free_opt(%scr) : (!llvm.ptr) -> ()
    scf.if %own {
      func.call @tcol_close(%hd#0, %hd#1) : (i64, !llvm.ptr) -> ()
    }
    %some = arith.cmpi ult, %have, %span : i64
    %zadd = arith.extui %some : i1 to i64
    layout.store %res#0, %sl, @tcol_cslot::@res : i64, !llvm.ptr
    layout.store %res#1, %sl, @tcol_cslot::@err : i64, !llvm.ptr
    layout.store %res#2, %sl, @tcol_cslot::@tns : i64, !llvm.ptr
    layout.store %res#3, %sl, @tcol_cslot::@have : i64, !llvm.ptr
    layout.store %zadd, %sl, @tcol_cslot::@zadd : i64, !llvm.ptr
    layout.store %res#4, %sl, @tcol_cslot::@elig : i64, !llvm.ptr
    %tend = llvm.call @monotonic_ns() : () -> i64
    %all = arith.subi %tend, %tstart : i64
    layout.store %all, %sl, @tcol_cslot::@ans : i64, !llvm.ptr
    %sum = arith.cmpi eq, %op, %c1 : i64
    %isum = arith.andi %sum, %isi : i1
    %part = arith.select %isum, %res#0, %c0 : i64
    return %part : i64
  }
  func.func private @free_opt(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %h {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  // The CPU window of nw chunks at chunk cc (h: their open handles, or
  // null to open them in the tasks), op 0 scan into sel (max) after acc
  // matches, op 1 sum onto acc.  (result, 0 | err, typed i64 ns: the
  // window's wall time in proportion to its tasks' time on typed i64
  // extents, eligible blocks).
  func.func private @cpu_window(%s: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %cc: i64, %nw: i64, %h: !llvm.ptr, %nv: i64, %isf: i1, %op: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %acc: i64, %cs: !llvm.ptr, %slots: !llvm.ptr, %rbuf: !llvm.ptr) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %kc = layout.constant @TCOL_CHUNK
    %grain = layout.constant @TCOL_CPU_GRAIN
    %scan = arith.cmpi eq, %op, %c0 : i64
    %isi = arith.xori %isf, %true : i1
    %sum = arith.cmpi eq, %op, %c1 : i64
    %isum = arith.andi %sum, %isi : i1
    // Room left for positions before this window.
    %after = arith.cmpi ult, %acc, %max : i64
    %room0 = arith.subi %max, %acc : i64
    %room = arith.select %after, %room0, %c0 : i64
    scf.for %j = %c0 to %nw step %c1 : i64 {
      %sl = func.call @cslot(%slots, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %cap = arith.minui %kc, %room : i64
      %cp = arith.select %scan, %cap, %c0 : i64
      layout.store %cp, %sl, @tcol_cslot::@cap : i64, !llvm.ptr
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %part = scf.if %isum -> (i64) {
      %p = work.parallel_reduce addi %c0 to %nw grain %grain {
      ^bb0(%j: i64):
        %x = func.call @cpu_chunk(%s, %shard, %arr, %cc, %j, %h, %nv, %isf, %op, %lo, %hi, %cs, %slots, %rbuf) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        work.reduce_yield %x
      }
      scf.yield %p : i64
    } else {
      work.parallel_for %c0 to %nw grain %grain {
      ^bb0(%j: i64):
        %x = func.call @cpu_chunk(%s, %shard, %arr, %cc, %j, %h, %nv, %isf, %op, %lo, %hi, %cs, %slots, %rbuf) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        work.parallel_yield
      }
      scf.yield %c0 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %wall = arith.subi %t1, %t0 : i64
    // (result, error, typed ns, all ns, eligible) in chunk order; a failed
    // chunk ends the window as the serial walk did.
    %c64k = arith.constant 65536 : i64
    %r:5 = scf.for %j = %c0 to %nw step %c1 iter_args(%a = %acc, %err = %c0, %tn = %c0, %an = %c0, %el = %c0) -> (i64, i64, i64, i64, i64) : i64 {
      %live = arith.cmpi eq, %err, %c0 : i64
      %y:5 = scf.if %live -> (i64, i64, i64, i64, i64) {
        %sl = func.call @cslot(%slots, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %e = layout.load %sl, @tcol_cslot::@err : !llvm.ptr -> i64
        %v = layout.load %sl, @tcol_cslot::@res : !llvm.ptr -> i64
        %tns = layout.load %sl, @tcol_cslot::@tns : !llvm.ptr -> i64
        %ans = layout.load %sl, @tcol_cslot::@ans : !llvm.ptr -> i64
        %eg = layout.load %sl, @tcol_cslot::@elig : !llvm.ptr -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %ro = arith.muli %j, %c64k : i64
        %src = llvm.getelementptr %rbuf[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a2 = scf.if %ok -> (i64) {
          %x = scf.if %scan -> (i64) {
            %inroom = arith.cmpi ult, %a, %max : i64
            %left = arith.subi %max, %a : i64
            %lft = arith.select %inroom, %left, %c0 : i64
            %k = arith.minui %v, %lft : i64
            %some = arith.cmpi ne, %k, %c0 : i64
            scf.if %some {
              %dst = func.call @at8(%sel, %a) : (!llvm.ptr, i64) -> !llvm.ptr
              %bytes = arith.shli %k, %c3 : i64
              %m = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            }
            %t = arith.addi %a, %v : i64
            scf.yield %t : i64
          } else {
            %z = scf.if %isf -> (i64) {
              %hv = layout.load %sl, @tcol_cslot::@have : !llvm.ptr -> i64
              %zd = layout.load %sl, @tcol_cslot::@zadd : !llvm.ptr -> i64
              %s2 = func.call @sum_vals(%isf, %src, %hv, %a) : (i1, !llvm.ptr, i64, i64) -> i64
              %zadd = arith.cmpi ne, %zd, %c0 : i64
              %af = arith.bitcast %s2 : i64 to f64
              %zf0 = arith.constant 0.0 : f64
              %sf = arith.addf %af, %zf0 : f64
              %sb = arith.bitcast %sf : f64 to i64
              %s3 = arith.select %zadd, %sb, %s2 : i64
              scf.yield %s3 : i64
            } else {
              scf.yield %a : i64
            }
            scf.yield %z : i64
          }
          scf.yield %x : i64
        } else {
          scf.yield %a : i64
        }
        %tn2 = arith.addi %tn, %tns : i64
        %an2 = arith.addi %an, %ans : i64
        %el2 = arith.addi %el, %eg : i64
        scf.yield %a2, %e, %tn2, %an2, %el2 : i64, i64, i64, i64, i64
      } else {
        scf.yield %a, %err, %tn, %an, %el : i64, i64, i64, i64, i64
      }
      scf.yield %y#0, %y#1, %y#2, %y#3, %y#4 : i64, i64, i64, i64, i64
    }
    %withp = arith.addi %r#0, %part : i64
    %res = arith.select %isum, %withp, %r#0 : i64
    %an1 = arith.maxui %r#3, %c1 : i64
    %wt = arith.muli %wall, %r#2 : i64
    %ns = arith.divui %wt, %an1 : i64
    return %res, %r#1, %ns, %r#4 : i64, i64, i64, i64
  }

  // Walks a column of nch chunks and nv values window by window (header:
  // "Device choice"): (scan matches | sum, 0 | err).  Without a GPU
  // context every window is a CPU window of @TCOL_CPU_WINDOW chunks whose
  // chunks are opened and processed by chunk tasks (cpu_window); with one,
  // windows are opened for the GPU and those the cost model leaves to the
  // CPU are processed by chunk tasks from their open handles.
  func.func private @walk(%s: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %nch: i64, %nv: i64, %isf: i1, %op: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %max: i64, %acc0: i64, %cs: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c64k = arith.constant 65536 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %mp = llvm.mlir.addressof @dev_mode : !llvm.ptr
    %mode = llvm.load %mp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %cpu = arith.cmpi eq, %mode, %c1 : i64
    %forced = arith.cmpi eq, %mode, %c2 : i64
    %skip = arith.ori %isf, %cpu : i1
    %ctx = scf.if %skip -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %v = llvm.call @vkc_get() : () -> !llvm.ptr
      scf.yield %v : !llvm.ptr
    }
    %have = llvm.icmp "ne" %ctx, %null : !llvm.ptr
    %isi = arith.xori %isf, %true : i1
    %nogpu = arith.xori %have, %true : i1
    %f0 = arith.andi %forced, %isi : i1
    %unavail = arith.andi %f0, %nogpu : i1
    %kmax = layout.constant @VKC_BLOCKS
    %wgpu = arith.divui %kmax, %c8 : i64
    %wcpu = layout.constant @TCOL_CPU_WINDOW
    %wmax = arith.select %have, %wgpu, %wcpu : i64
    %r:2 = scf.if %unavail -> (i64, i64) {
      scf.yield %acc0, %enodev : i64, i64
    } else {
      %hb = arith.muli %wmax, %c32 : i64
      %h = llvm.call @alloc(%hb) : (i64) -> !llvm.ptr
      %csz = layout.size @tcol_cslot
      %sb = arith.muli %wmax, %csz : i64
      %slots = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %rb = arith.muli %wmax, %c64k : i64
      %rbuf = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
      %nh = llvm.icmp "eq" %h, %null : !llvm.ptr
      %ns0 = llvm.icmp "eq" %slots, %null : !llvm.ptr
      %nr = llvm.icmp "eq" %rbuf, %null : !llvm.ptr
      %n01 = arith.ori %nh, %ns0 : i1
      %nomem = arith.ori %n01, %nr : i1
      %x:2 = scf.if %nomem -> (i64, i64) {
        scf.yield %acc0, %enomem : i64, i64
      } else {
        %w:3 = scf.while (%cc = %c0, %a = %acc0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
          %more = arith.cmpi ult, %cc, %nch : i64
          %fine = arith.cmpi eq, %err, %c0 : i64
          %go = arith.andi %more, %fine : i1
          scf.condition(%go) %cc, %a, %err : i64, i64, i64
        } do {
        ^bb0(%cc: i64, %a: i64, %err: i64):
          // (chunks done, result, error)
          %y:3 = scf.if %have -> (i64, i64, i64) {
            %o:3 = func.call @win_open(%s, %shard, %arr, %cc, %nch, %wmax, %isf, %op, %lo, %hi, %h) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1, i64, i64, i64, !llvm.ptr) -> (i64, i64, i64)
            %opened = arith.cmpi eq, %o#2, %c0 : i64
            %z:2 = scf.if %opened -> (i64, i64) {
              %some = arith.cmpi ne, %o#1, %c0 : i64
              %use = scf.if %some -> (i1) {
                %wins = func.call @gpu_wins(%ctx, %op, %o#1) : (!llvm.ptr, i64, i64) -> i1
                %u = arith.ori %forced, %wins : i1
                scf.yield %u : i1
              } else {
                %f = arith.constant false
                scf.yield %f : i1
              }
              %t0 = llvm.call @monotonic_ns() : () -> i64
              // A GPU run (in the run slot vkc_begin gives) that cannot
              // start (the context was retired after a device reset, or
              // abandoned runs hold every free slot) or does not finish (its
              // wait bound passed, vkc_run -ETIMEDOUT, or the device failed
              // it) leaves the window to the CPU's chunk tasks.
              %fls = arith.constant false
              %m1r = arith.constant -1 : i64
              %st:3 = scf.if %use -> (i1, i64, i64) {
                %b = llvm.call @vkc_begin(%ctx) : (!llvm.ptr) -> i64
                %began = arith.cmpi sge, %b, %c0 : i64
                %rr = scf.if %began -> (i64) {
                  %e = func.call @win_stage(%ctx, %b, %h, %o#0, %arr, %cc, %op, %lo, %hi) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
                  %staged = arith.cmpi eq, %e, %c0 : i64
                  %q = scf.if %staged -> (i64) {
                    %x = llvm.call @vkc_run(%ctx, %b, %op) : (!llvm.ptr, i64, i64) -> i64
                    scf.yield %x : i64
                  } else {
                    scf.yield %e : i64
                  }
                  scf.yield %q : i64
                } else {
                  scf.yield %b : i64
                }
                scf.yield %began, %rr, %b : i1, i64, i64
              } else {
                scf.yield %fls, %c0, %m1r : i1, i64, i64
              }
              %t1 = llvm.call @monotonic_ns() : () -> i64
              %gpuran = arith.cmpi eq, %st#1, %c0 : i64
              %gpuok = arith.andi %use, %gpuran : i1
              %tru = arith.constant true
              %nran = arith.xori %gpuran, %tru : i1
              %fell = arith.andi %use, %nran : i1
              scf.if %fell {
                %c3f = arith.constant 3 : i64
                func.call @count(%c3f, %c1) : (i64, i64) -> ()
              }
              %p2:3 = scf.if %gpuok -> (i64, i64, i64) {
                %g:3 = func.call @win_emit(%ctx, %st#2, %h, %o#0, %arr, %cc, %nv, %isf, %op, %lo, %hi, %sel, %max, %a, %cs) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i1, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64, i64)
                scf.yield %g#0, %g#1, %g#2 : i64, i64, i64
              } else {
                %g:4 = func.call @cpu_window(%s, %shard, %arr, %cc, %o#0, %h, %nv, %isf, %op, %lo, %hi, %sel, %max, %a, %cs, %slots, %rbuf) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64)
                scf.yield %g#0, %g#1, %g#2 : i64, i64, i64
              }
              scf.if %st#0 {
                llvm.call @vkc_end(%ctx, %st#2) : (!llvm.ptr, i64) -> ()
              }
              func.call @win_close(%h, %o#0) : (!llvm.ptr, i64) -> ()
              // The cost model's observations and the counters.
              %clean = arith.cmpi eq, %p2#1, %c0 : i64
              %acct = arith.andi %clean, %some : i1
              scf.if %acct {
                scf.if %gpuok {
                  %sub = llvm.call @vkc_stat(%ctx, %c0) : (!llvm.ptr, i64) -> i64
                  %run = arith.subi %t1, %t0 : i64
                  %tot = arith.addi %run, %p2#2 : i64
                  %net0 = arith.subi %tot, %sub : i64
                  %net = arith.maxsi %net0, %c0 : i64
                  %per = arith.divui %net, %o#1 : i64
                  %gi = arith.addi %op, %c2 : i64
                  func.call @ewma(%gi, %per) : (i64, i64) -> ()
                  func.call @count(%c0, %o#1) : (i64, i64) -> ()
                  func.call @count(%c2, %c1) : (i64, i64) -> ()
                } else {
                  %per = arith.divui %p2#2, %o#1 : i64
                  func.call @ewma(%op, %per) : (i64, i64) -> ()
                  func.call @count(%c1, %o#1) : (i64, i64) -> ()
                }
              }
              scf.yield %p2#0, %p2#1 : i64, i64
            } else {
              func.call @win_close(%h, %o#0) : (!llvm.ptr, i64) -> ()
              scf.yield %a, %o#2 : i64, i64
            }
            scf.yield %o#0, %z#0, %z#1 : i64, i64, i64
          } else {
            %left = arith.subi %nch, %cc : i64
            %nw = arith.minui %left, %wmax : i64
            %g:4 = func.call @cpu_window(%s, %shard, %arr, %cc, %nw, %null, %nv, %isf, %op, %lo, %hi, %sel, %max, %a, %cs, %slots, %rbuf) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64)
            %clean = arith.cmpi eq, %g#1, %c0 : i64
            %some = arith.cmpi ne, %g#3, %c0 : i64
            %acct = arith.andi %clean, %some : i1
            scf.if %acct {
              %per = arith.divui %g#2, %g#3 : i64
              func.call @ewma(%op, %per) : (i64, i64) -> ()
              func.call @count(%c1, %g#3) : (i64, i64) -> ()
            }
            scf.yield %nw, %g#0, %g#1 : i64, i64, i64
          }
          %cc2 = arith.addi %cc, %y#0 : i64
          scf.yield %cc2, %y#1, %y#2 : i64, i64, i64
        }
        scf.yield %w#1, %w#2 : i64, i64
      }
      func.call @free_opt(%h) : (!llvm.ptr) -> ()
      func.call @free_opt(%slots) : (!llvm.ptr) -> ()
      func.call @free_opt(%rbuf) : (!llvm.ptr) -> ()
      llvm.call @vkc_put(%ctx) : (!llvm.ptr) -> ()
      scf.yield %x#0, %x#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @tcol_device(%mode: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ule, %mode, %c2 : i64
    %r = scf.if %ok -> (i64) {
      %mp = llvm.mlir.addressof @dev_mode : !llvm.ptr
      %old = llvm.atomicrmw xchg %mp, %mode monotonic : !llvm.ptr, i64
      scf.yield %old : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @tcol_device_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ismode = arith.cmpi eq, %k, %c0 : i64
    %iscnt = arith.cmpi ult, %k, %c4 : i64
    %isns = arith.cmpi ult, %k, %c8 : i64
    %isgpu = arith.cmpi ult, %k, %c11 : i64
    %r = scf.if %ismode -> (i64) {
      %mp = llvm.mlir.addressof @dev_mode : !llvm.ptr
      %v = llvm.load %mp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      %w = scf.if %iscnt -> (i64) {
        %g = llvm.mlir.addressof @dev_cnt : !llvm.ptr
        %i = arith.subi %k, %c1 : i64
        %p = func.call @dev_at(%g, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %v : i64
      } else {
        %x = scf.if %isns -> (i64) {
          %g = llvm.mlir.addressof @dev_ns : !llvm.ptr
          %i = arith.subi %k, %c4 : i64
          %p = func.call @dev_at(%g, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          scf.yield %v : i64
        } else {
          %y = scf.if %isgpu -> (i64) {
            %ctx = llvm.call @vkc_get() : () -> !llvm.ptr
            %have = llvm.icmp "ne" %ctx, %null : !llvm.ptr
            %z = scf.if %have -> (i64) {
              %i = arith.subi %k, %c8 : i64
              %v = llvm.call @vkc_stat(%ctx, %i) : (!llvm.ptr, i64) -> i64
              scf.yield %v : i64
            } else {
              scf.yield %enodev : i64
            }
            llvm.call @vkc_put(%ctx) : (!llvm.ptr) -> ()
            scf.yield %z : i64
          } else {
            %isfb = arith.cmpi eq, %k, %c11 : i64
            %fb = scf.if %isfb -> (i64) {
              %g = llvm.mlir.addressof @dev_cnt : !llvm.ptr
              %c3s = arith.constant 3 : i64
              %p = func.call @dev_at(%g, %c3s) : (!llvm.ptr, i64) -> !llvm.ptr
              %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
              scf.yield %v : i64
            } else {
              scf.yield %einval : i64
            }
            scf.yield %fb : i64
          }
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      scf.yield %w : i64
    }
    return %r : i64
  }
}
