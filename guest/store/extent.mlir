// Store extents (spec §14.1, §14.6): independently compressed chunks of at
// most 64 KiB logical bytes.  extent_encode runs one codec option
// (@COPT_*, guest/layout/store.mlir): LZ4 level 1 or level 9 (block
// format, lib/compress/lz4.mlir) or Zstandard level 3 on the write path,
// chosen per chunk by the cost model of store/codec.mlir, and Zstandard
// level 19 (RFC 8878, lib/compress/zstd*.mlir; spec §14.2: the denser
// codec for cold data) when the cleaner rewrites cold data; the compressed
// form is kept only when it is at most 9/10 of the logical size, otherwise
// the chunk is stored raw (spec §14.1: compression that does not save
// enough is not kept).  Codec ids: 0 raw, 1 LZ4, 2 Zstandard, the
// `data.extent_encode/decode` codecs this module is written with, and 5
// (@CODEC_TCOL) the typed column extents store/tcol.mlir encodes and
// decodes (tcol_decode).  Every decode reports its CPU time to the cost
// model (st_codec_note_decode).
//
// The stored bytes carry a CRC32C (recorded in the extent descriptor) that
// is verified on every read from the device; the logical bytes have a
// BLAKE3-128 fingerprint (the first 16 bytes of the BLAKE3 digest) used for
// deduplication.  Decoded chunks are cached in the unified chunk cache
// (store/cache.mlir) keyed by mount, shard and extent id: an extent's
// logical content never changes (relocation and recompression keep it), so
// cached chunks need no invalidation.  A plain extent (not inline, delta or
// composite, with a fingerprint) is cached with its fingerprint, so a miss
// first looks for the same content resident under another key
// (cache_get_fp_ref: a foreign descriptor or another mount naming the same
// bytes) before reading the device, and the cache keeps one copy.  A miss
// decodes into a referenced cache buffer that becomes resident as it is
// (cache_put_ref), and readers of a whole chunk take a view of it
// (extent_load_ref) instead of a copy.
//
// Coalescing of identical outstanding reads (spec §15.3): a miss registers
// an in-flight load (@xload) keyed like the cache in one of
// @XLOAD_BUCKETS spinlocked chains (by mix64 of the key).  Other readers
// of the same key that miss meanwhile join it instead of reading the
// device: they block on its wait object (sched/wait.mlir) and share the
// decoded buffer, the leader taking one buffer reference for each of them
// (cache_retain) before it wakes them.  A reader that cannot block (in an
// atomic context) reads on its own.  The cost is one bucket lock per miss;
// extent_stat counts device loads and joined readers.
//   extent_stat(k) -> 0 chunk loads from the device, 1 readers served by
//       another's in-flight load, 2 time reading stored bytes (ns), 3 time
//       opening and decoding them (ns) | -EINVAL: the miss cost the joint
//       controller (store/ctl.mlir) weighs
//
// Descriptor: @extent (guest/layout/store.mlir, 56 B): lba, sizes (stored |
// logical << 32), codec (codec | crc << 32), refs, birth, fingerprint.
// Codec word flags (bits 8-15): @EXT_SEALED, @EXT_DELTA, @EXT_PINNED,
// @EXT_INLINE and @EXT_COLD (the cleaner's cold recompression is done).
//
//   extent_encode(src, len, opt, dst, codec_out) -> stored_len
//       option opt (@COPT_*); dst holds >= len bytes; the codec id goes
//       to *codec_out (i64).  The caller screens incompressible data
//       (extent_incompressible) first.
//   extent_decode(codec, src, slen, dst, llen) -> 0 | -EBADMSG   codec ids
//       0-2 and 5 (both report the bytes they streamed: sched/membw.mlir)
//   extent_read_stored(st, desc, buf, cls) -> 0 | -EBADMSG | -EIO: the
//       stored bytes, CRC-checked, from the primary or the second copy; a
//       damaged primary posts EV_STORE_DEGRADED (a = its LBA), a failure
//       EV_STORE_ERROR (a = the LBA, b = the error) on the event bus
//       (core/evbus.mlir)
//   extent_unpack(st, codec word, src, slen, dst, llen) -> 0 | -EACCES |
//       -EBADMSG: opens sealed bytes (@EXT_SEALED, store/crypt.mlir), then
//       decodes
//   extent_fp(src, len, out16)               BLAKE3-128 of the logical bytes
//       (plain: store/crypt.mlir st_fp keys it on an encrypted volume)
//   extent_load_ref(st, shard, eid, desc, hint, lenp) -> bytes | null
//       a referenced view of the whole decoded chunk (cache_release it),
//       *lenp = logical length or err; hint: the packed application hint
//       word (guest/layout/hint.mlir): @HINTW_NOCACHE keeps a miss out of
//       the cache, priority and pin go to cache_put_ref
//   extent_load(st, shard, eid, desc, dst) -> logical length | err
//       whole chunk into dst (>= logical length bytes), through the cache;
//       the caller is inside a reader epoch (st_rd_enter)
//   extent_load_nocache: the same without filling the cache
//   extent_read(st, shard, eid, desc, off, len, dst, hint) -> 0 | err
//       [off, off + len) of the chunk; len <= logical length - off
// Complexity: encode/decode O(n); load O(stored + logical) on a miss,
// O(len) on a cache hit (O(1) for a view).
module {
  llvm.func @ext_composite(!llvm.ptr) -> i1
  llvm.func @cdc_assemble(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sched_membw_note(i64)

  // ---- inline extents (@EXT_INLINE) ------------------------------------------
  func.func @ext_inline(%d: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
    %k = layout.constant @EXT_INLINE
    %b = arith.andi %cc, %k : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  // The 32 payload bytes of an inline descriptor into buf.
  func.func @ext_inline_get(%d: !llvm.ptr, %buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w0 = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %w1 = layout.load %d, @extent::@fp[%c0] : !llvm.ptr -> i64
    %w2 = layout.load %d, @extent::@fp[%c1] : !llvm.ptr -> i64
    %w3 = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %buf[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w0, %buf {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %w1, %p1 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %w2, %p2 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %w3, %p3 {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }
  // Stores n <= @INLINE_MAX bytes of src (zero padded) as the payload.
  func.func @ext_inline_set(%d: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %max = layout.constant @INLINE_MAX
    %t = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %m0 = llvm.call @memset(%t, %z8, %max) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %m1 = llvm.call @memcpy(%t, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %w0 = llvm.load %t : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %t[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %t[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %t[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %w1 = llvm.load %p1 : !llvm.ptr -> i64
    %w2 = llvm.load %p2 : !llvm.ptr -> i64
    %w3 = llvm.load %p3 : !llvm.ptr -> i64
    layout.store %w0, %d, @extent::@lba : i64, !llvm.ptr
    layout.store %w1, %d, @extent::@fp[%c0] : i64, !llvm.ptr
    layout.store %w2, %d, @extent::@fp[%c1] : i64, !llvm.ptr
    layout.store %w3, %d, @extent::@mirror : i64, !llvm.ptr
    return
  }
  llvm.func @cache_get(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @cache_get_ref(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @cache_get_fp_ref(i64, i64, i64) -> !llvm.ptr
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @cache_ref_alloc(i64) -> !llvm.ptr
  llvm.func @cache_put_ref(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @cache_retain(!llvm.ptr, i64)
  llvm.func @mix64(i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sched_may_block() -> i1
  llvm.func @wait_init(!llvm.ptr)
  // In-flight loads: @XLOAD_BUCKETS x {lock, first @xload}.
  llvm.mlir.global internal @xl_tab(dense<0> : tensor<32xi64>) {alignment = 8 : i64} : !llvm.array<32 x i64>
  llvm.mlir.global internal @xl_loads(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @xl_joins(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @xl_dev_ns(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @xl_dec_ns(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @st_cache_key(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_read(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @st_unseal(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_dict_get(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @zstd_decompress_dict(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_cpu_ns() -> i64
  llvm.func @st_codec_note_decode(i64, i64, i64)
  llvm.func @tcol_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64

  // True when the bytes are already compressed or encrypted, so a codec
  // cannot save a tenth (spec §14.1): a known compressed-format signature
  // at the start, or a byte histogram of the first 4 KiB whose Shannon
  // entropy exceeds 7.9 bits per byte (compressed and encrypted data sit at
  // 7.95-8; text and binaries LZ4 shrinks lie well below).  O(min(n, 4096)).
  func.func @extent_incompressible(%src: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %c4096 = arith.constant 4096 : i64
    %f = arith.constant false
    %enough = arith.cmpi uge, %len, %c512 : i64
    %r = scf.if %enough -> (i1) {
      // Signatures (little-endian first word): gzip 1f 8b, zstd 28 b5 2f fd,
      // xz fd 37 7a 58, PNG 89 50 4e 47, JPEG ff d8 ff, zip 50 4b 03 04,
      // bzip2 42 5a 68, Ogg 4f 67 67 53, FLAC 66 4c 61 43.
      %w = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i32
      %w64 = arith.extui %w : i32 to i64
      %m16 = arith.constant 65535 : i64
      %m24 = arith.constant 16777215 : i64
      %w16 = arith.andi %w64, %m16 : i64
      %w24 = arith.andi %w64, %m24 : i64
      %gz = arith.constant 35615 : i64
      %zst = arith.constant 4247762216 : i64
      %xz = arith.constant 1484404733 : i64
      %png = arith.constant 1196314761 : i64
      %jpg = arith.constant 16767231 : i64
      %zip = arith.constant 67324752 : i64
      %bz = arith.constant 6838850 : i64
      %ogg = arith.constant 1399285583 : i64
      %flac = arith.constant 1130450022 : i64
      %s1 = arith.cmpi eq, %w16, %gz : i64
      %s2 = arith.cmpi eq, %w64, %zst : i64
      %s3 = arith.cmpi eq, %w64, %xz : i64
      %s4 = arith.cmpi eq, %w64, %png : i64
      %s5 = arith.cmpi eq, %w24, %jpg : i64
      %s6 = arith.cmpi eq, %w64, %zip : i64
      %s7 = arith.cmpi eq, %w24, %bz : i64
      %s8 = arith.cmpi eq, %w64, %ogg : i64
      %s9 = arith.cmpi eq, %w64, %flac : i64
      %o1 = arith.ori %s1, %s2 : i1
      %o2 = arith.ori %o1, %s3 : i1
      %o3 = arith.ori %o2, %s4 : i1
      %o4 = arith.ori %o3, %s5 : i1
      %o5 = arith.ori %o4, %s6 : i1
      %o6 = arith.ori %o5, %s7 : i1
      %o7 = arith.ori %o6, %s8 : i1
      %sig = arith.ori %o7, %s9 : i1
      %x = scf.if %sig -> (i1) {
        %t = arith.constant true
        scf.yield %t : i1
      } else {
        %n = arith.minui %len, %c4096 : i64
        %hist = llvm.alloca %c256 x i32 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %z8 = arith.constant 0 : i8
        %hb = arith.muli %c256, %c4 : i64
        %m = llvm.call @memset(%hist, %z8, %hb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %one32 = arith.constant 1 : i32
        scf.for %i = %c0 to %n step %c1 : i64 {
          %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %bi = arith.extui %b : i8 to i64
          %hp = llvm.getelementptr %hist[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %h = llvm.load %hp : !llvm.ptr -> i32
          %h1 = arith.addi %h, %one32 : i32
          llvm.store %h1, %hp : i32, !llvm.ptr
        }
        // H = log2 n - (1/n) sum c log2 c
        %zf = arith.constant 0.0 : f64
        %sum = scf.for %i = %c0 to %c256 step %c1 iter_args(%acc = %zf) -> (f64) : i64 {
          %hp = llvm.getelementptr %hist[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %h = llvm.load %hp : !llvm.ptr -> i32
          %z32 = arith.constant 0 : i32
          %nz = arith.cmpi ne, %h, %z32 : i32
          %term = scf.if %nz -> (f64) {
            %hf = arith.uitofp %h : i32 to f64
            %lg = math.log2 %hf : f64
            %tm = arith.mulf %hf, %lg : f64
            scf.yield %tm : f64
          } else {
            scf.yield %zf : f64
          }
          %a2 = arith.addf %acc, %term : f64
          scf.yield %a2 : f64
        }
        %nf = arith.uitofp %n : i64 to f64
        %lgn = math.log2 %nf : f64
        %avg = arith.divf %sum, %nf : f64
        %ent = arith.subf %lgn, %avg : f64
        %lim = arith.constant 7.9 : f64
        %hi = arith.cmpf ogt, %ent, %lim : f64
        scf.yield %hi : i1
      }
      scf.yield %x : i1
    } else {
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @extent_encode(%src: !llvm.ptr, %len: i64, %opt: i64, %dst: !llvm.ptr, %cout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %n9 = arith.muli %len, %c9 : i64
    %cap = arith.divui %n9, %c10 : i64
    %oi = arith.index_cast %opt : i64 to index
    // (stored length or negative, codec id when kept)
    %e:2 = scf.index_switch %oi -> i64, i64
    case 1 {
      %l = data.extent_encode lz4 %dst, %cap, %src, %len
      scf.yield %l, %c1 : i64, i64
    }
    case 2 {
      %l = data.extent_encode lz4 level 9 %dst, %cap, %src, %len
      scf.yield %l, %c1 : i64, i64
    }
    case 3 {
      %z = data.extent_encode zstd level 3 %dst, %cap, %src, %len
      scf.yield %z, %c2 : i64, i64
    }
    case 4 {
      %z = data.extent_encode zstd level 19 %dst, %cap, %src, %len
      scf.yield %z, %c2 : i64, i64
    }
    default {
      scf.yield %cm1, %c0 : i64, i64
    }
    // Anything that did not fit 9/10 (or failed) is stored raw.
    %fit = arith.cmpi sgt, %e#0, %c0 : i64
    %r:2 = scf.if %fit -> (i64, i64) {
      scf.yield %e#0, %e#1 : i64, i64
    } else {
      %m = data.extent_encode raw %dst, %len, %src, %len
      scf.yield %m, %c0 : i64, i64
    }
    llvm.store %r#1, %cout : i64, !llvm.ptr
    // Bytes streamed, for bandwidth-aware placement (sched/membw.mlir).
    %pos = arith.maxsi %r#0, %c0 : i64
    %moved = arith.addi %len, %pos : i64
    llvm.call @sched_membw_note(%moved) : (i64) -> ()
    return %r#0 : i64
  }

  func.func @extent_decode(%codec: i64, %src: !llvm.ptr, %slen: i64, %dst: !llvm.ptr, %llen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ebad = arith.constant -74 : i64
    %israw = arith.cmpi eq, %codec, %c0 : i64
    %islz4 = arith.cmpi eq, %codec, %c1 : i64
    %iszstd = arith.cmpi eq, %codec, %c2 : i64
    %t0 = llvm.call @st_cpu_ns() : () -> i64
    %n = scf.if %israw -> (i64) {
      %d = data.extent_decode raw %dst, %llen, %src, %slen
      scf.yield %d : i64
    } else {
      %d = scf.if %islz4 -> (i64) {
        %l = data.extent_decode lz4 %dst, %llen, %src, %slen
        scf.yield %l : i64
      } else {
        %i = scf.if %iszstd -> (i64) {
          %f = data.extent_decode zstd %dst, %llen, %src, %slen
          scf.yield %f : i64
        } else {
          // A typed column extent (store/tcol.mlir).
          %kt = layout.constant @CODEC_TCOL
          %istc = arith.cmpi eq, %codec, %kt : i64
          %t = scf.if %istc -> (i64) {
            %y = llvm.call @tcol_decode(%src, %slen, %dst, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            scf.yield %y : i64
          } else {
            %cm1 = arith.constant -1 : i64
            scf.yield %cm1 : i64
          }
          scf.yield %t : i64
        }
        scf.yield %i : i64
      }
      scf.yield %d : i64
    }
    %moved = arith.addi %slen, %llen : i64
    llvm.call @sched_membw_note(%moved) : (i64) -> ()
    // Every codec must reproduce exactly the logical length.
    %ok = arith.cmpi eq, %n, %llen : i64
    scf.if %ok {
      %t1 = llvm.call @st_cpu_ns() : () -> i64
      %ns = arith.subi %t1, %t0 : i64
      llvm.call @st_codec_note_decode(%codec, %llen, %ns) : (i64, i64, i64) -> ()
    }
    %r = arith.select %ok, %c0, %ebad : i64
    return %r : i64
  }

  // Reads an extent's stored bytes into buf (blkfair class cls) and checks
  // them against the descriptor's CRC32C: the primary copy, else the
  // second copy (@SB_MIRROR, spec §13.6 full-payload redundancy).  Each
  // damaged copy met counts in @store::@bad_copies, a read served by the
  // second copy in @store::@mirror_reads.  0 | -EBADMSG (no good copy) |
  // -EIO.
  func.func @extent_read_stored(%s: !llvm.ptr, %desc: !llvm.ptr, %buf: !llvm.ptr, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %ebad = arith.constant -74 : i64
    %z32 = arith.constant 0 : i32
    %lba = layout.load %desc, @extent::@lba : !llvm.ptr -> i64
    %mir = layout.load %desc, @extent::@mirror : !llvm.ptr -> i64
    %sl = layout.load %desc, @extent::@sizes : !llvm.ptr -> i64
    %stored = arith.andi %sl, %m32 : i64
    %cc = layout.load %desc, @extent::@codec : !llvm.ptr -> i64
    %want = arith.shrui %cc, %c32 : i64
    // An inline extent's bytes are in the descriptor; it has no mirror.
    %inl = func.call @ext_inline(%desc) : (!llvm.ptr) -> i1
    %r0 = scf.if %inl -> (i64) {
      %max = layout.constant @INLINE_MAX
      %ib = llvm.alloca %max x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @ext_inline_get(%desc, %ib) : (!llvm.ptr, !llvm.ptr) -> ()
      %mi = llvm.call @memcpy(%buf, %ib, %stored) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c0 : i64
    } else {
      %rd = llvm.call @st_read(%s, %lba, %buf, %stored, %cls) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %rd : i64
    }
    %rok0 = arith.cmpi eq, %r0, %c0 : i64
    %ok0 = scf.if %rok0 -> (i1) {
      %c = algo.crc crc32c %z32, %buf, %stored
      %c64 = arith.extui %c : i32 to i64
      %e = arith.cmpi eq, %c64, %want : i64
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %ok0 -> (i64) {
      scf.yield %c0 : i64
    } else {
      %bc = layout.addr %s, @store::@bad_copies : !llvm.ptr
      %o1 = llvm.atomicrmw add %bc, %c1 monotonic : !llvm.ptr, i64
      %e0 = arith.select %rok0, %ebad, %r0 : i64
      %hasm0 = arith.cmpi ne, %mir, %c0 : i64
      %tru = arith.constant true
      %ninl = arith.xori %inl, %tru : i1
      %hasm = arith.andi %hasm0, %ninl : i1
      %x = scf.if %hasm -> (i64) {
        %r1 = llvm.call @st_read(%s, %mir, %buf, %stored, %cls) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %rok1 = arith.cmpi eq, %r1, %c0 : i64
        %ok1 = scf.if %rok1 -> (i1) {
          %c = algo.crc crc32c %z32, %buf, %stored
          %c64 = arith.extui %c : i32 to i64
          %e = arith.cmpi eq, %c64, %want : i64
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %y = scf.if %ok1 -> (i64) {
          %mr = layout.addr %s, @store::@mirror_reads : !llvm.ptr
          %o2 = llvm.atomicrmw add %mr, %c1 monotonic : !llvm.ptr, i64
          scf.yield %c0 : i64
        } else {
          %o3 = llvm.atomicrmw add %bc, %c1 monotonic : !llvm.ptr, i64
          %e1 = arith.select %rok1, %ebad, %r1 : i64
          scf.yield %e1 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %e0 : i64
      }
      scf.yield %x : i64
    }
    // Damage goes on the event bus (core/evbus.mlir): a damaged primary
    // copy, and a read no copy could serve.
    %nul = llvm.mlir.zero : !llvm.ptr
    %tru2 = arith.constant true
    %damaged = arith.xori %ok0, %tru2 : i1
    scf.if %damaged {
      %k = layout.constant @EV_STORE_DEGRADED
      %e = llvm.call @evbus_post(%k, %lba, %c0, %nul, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    }
    %failed = arith.cmpi ne, %r, %c0 : i64
    scf.if %failed {
      %k = layout.constant @EV_STORE_ERROR
      %e = llvm.call @evbus_post(%k, %lba, %r, %nul, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    }
    return %r : i64
  }

  // Decodes verified stored bytes of codec word `codec` into dst (llen
  // bytes): sealed bytes are opened first (store/crypt.mlir).  0 | -EACCES
  // (sealed, volume locked) | -EBADMSG | -ENOMEM.
  func.func @extent_unpack(%s: !llvm.ptr, %codec: i64, %src: !llvm.ptr, %slen: i64, %dst: !llvm.ptr, %llen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ks = layout.constant @EXT_SEALED
    %km = layout.constant @EXT_CODEC_MASK
    %sb = arith.andi %codec, %ks : i64
    %sealed = arith.cmpi ne, %sb, %c0 : i64
    %id = arith.andi %codec, %km : i64
    %r = scf.if %sealed -> (i64) {
      %pt = llvm.call @alloc(%slen) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %pt, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        %n = llvm.call @st_unseal(%s, %src, %slen, %pt) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %ok = arith.cmpi sge, %n, %c0 : i64
        %y = scf.if %ok -> (i64) {
          %d = func.call @decode_x(%s, %codec, %pt, %n, %dst, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %d : i64
        } else {
          scf.yield %n : i64
        }
        llvm.call @free(%pt) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %d = func.call @decode_x(%s, %codec, %src, %slen, %dst, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %d : i64
    }
    return %r : i64
  }
  // Codec id of the codec word: 0-2 through extent_decode, 3 Zstandard with
  // the dictionary named in bits 16-31 (store/dict.mlir).
  func.func private @decode_x(%s: !llvm.ptr, %codec: i64, %src: !llvm.ptr, %slen: i64, %dst: !llvm.ptr, %llen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m16 = arith.constant 65535 : i64
    %ebad = arith.constant -74 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %km = layout.constant @EXT_CODEC_MASK
    %kd = layout.constant @CODEC_ZSTD_DICT
    %ksh = layout.constant @DICT_SHIFT
    %id = arith.andi %codec, %km : i64
    %isdict = arith.cmpi eq, %id, %kd : i64
    %r = scf.if %isdict -> (i64) {
      %dsh = arith.shrui %codec, %ksh : i64
      %did = arith.andi %dsh, %m16 : i64
      %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %dict = llvm.call @st_dict_get(%s, %did, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %none = llvm.icmp "eq" %dict, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %ebad : i64
      } else {
        %dl = llvm.load %lp : !llvm.ptr -> i64
        %n = llvm.call @zstd_decompress_dict(%dst, %llen, %src, %slen, %dict, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %n, %llen : i64
        %y = arith.select %ok, %c0, %ebad : i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %d = func.call @extent_decode(%id, %src, %slen, %dst, %llen) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %d : i64
    }
    return %r : i64
  }

  func.func @extent_fp(%src: !llvm.ptr, %len: i64, %out: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %d = llvm.alloca %c1 x !llvm.array<32 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    algo.hash blake3 %d, %src, %len
    %m = llvm.call @memcpy(%out, %d, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // Content fingerprint of a plain extent's logical bytes, (0, 0) for
  // inline, delta and composite extents (their fingerprint words hold
  // other data) and descriptors without one.
  func.func private @desc_fp(%desc: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kd = layout.constant @EXT_DELTA
    %cc = layout.load %desc, @extent::@codec : !llvm.ptr -> i64
    %db = arith.andi %cc, %kd : i64
    %delta = arith.cmpi ne, %db, %c0 : i64
    %inl = func.call @ext_inline(%desc) : (!llvm.ptr) -> i1
    %comp = llvm.call @ext_composite(%desc) : (!llvm.ptr) -> i1
    %o1 = arith.ori %delta, %inl : i1
    %other = arith.ori %o1, %comp : i1
    %f0 = layout.load %desc, @extent::@fp[%c0] : !llvm.ptr -> i64
    %f1 = layout.load %desc, @extent::@fp[%c1] : !llvm.ptr -> i64
    %r0 = arith.select %other, %c0, %f0 : i64
    %r1 = arith.select %other, %c0, %f1 : i64
    return %r0, %r1 : i64, i64
  }

  // Reads the stored bytes from the device, verifies and decodes them into
  // dst (the logical length).  0 | err.
  func.func private @read_timed(%s: !llvm.ptr, %desc: !llvm.ptr, %tmp: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %rd = func.call @extent_read_stored(%s, %desc, %tmp, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt0 = arith.subi %t1, %t0 : i64
    %gd = llvm.mlir.addressof @xl_dev_ns : !llvm.ptr
    %od = llvm.atomicrmw add %gd, %dt0 monotonic : !llvm.ptr, i64
    return %rd, %t1 : i64, i64
  }

  func.func private @fetch(%s: !llvm.ptr, %shard: i64, %desc: !llvm.ptr, %dst: !llvm.ptr, %private: i64 {ring0.static}) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %sl = layout.load %desc, @extent::@sizes : !llvm.ptr -> i64
    %stored = arith.andi %sl, %m32 : i64
    %llen = arith.shrui %sl, %c32 : i64
    %cc = layout.load %desc, @extent::@codec : !llvm.ptr -> i64
    %codec = arith.andi %cc, %m32 : i64
    %km = layout.constant @EXT_CODEC_MASK
    %ks = layout.constant @EXT_SEALED
    %mask = arith.ori %km, %ks : i64
    %kind = arith.andi %codec, %mask : i64
    %raw = arith.cmpi eq, %kind, %c0 : i64
    %same = arith.cmpi eq, %stored, %llen : i64
    %plain = arith.andi %raw, %same : i1
    %owned = arith.cmpi ne, %private, %c0 : i64
    %direct = arith.andi %plain, %owned : i1
    %r = scf.if %direct -> (i64) {
      %rd, %t1 = func.call @read_timed(%s, %desc, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      scf.yield %rd : i64
    } else {
      %d = func.call @fetch_decoded(%s, %shard, %desc, %dst, %stored, %llen, %codec) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %d : i64
    }
    return %r : i64
  }

  func.func private @fetch_decoded(%s: !llvm.ptr, %shard: i64, %desc: !llvm.ptr, %dst: !llvm.ptr, %stored: i64, %llen: i64, %codec: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tmp = llvm.call @alloc(%stored) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %tmp, %null : !llvm.ptr
    %r = scf.if %nobuf -> (i64) {
      scf.yield %enomem : i64
    } else {
      %rd, %t1 = func.call @read_timed(%s, %desc, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %rdok = arith.cmpi eq, %rd, %c0 : i64
      %r2 = scf.if %rdok -> (i64) {
        // A composite (store/cdc.mlir) is assembled from its pieces.
        %comp = llvm.call @ext_composite(%desc) : (!llvm.ptr) -> i1
        %d = scf.if %comp -> (i64) {
          %x = llvm.call @cdc_assemble(%s, %shard, %tmp, %stored, %dst, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = func.call @extent_unpack(%s, %codec, %tmp, %stored, %dst, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        %t2 = llvm.call @monotonic_ns() : () -> i64
        %dt1 = arith.subi %t2, %t1 : i64
        %gc = llvm.mlir.addressof @xl_dec_ns : !llvm.ptr
        %oc = llvm.atomicrmw add %gc, %dt1 monotonic : !llvm.ptr, i64
        scf.yield %d : i64
      } else {
        scf.yield %rd : i64
      }
      llvm.call @free(%tmp) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ---- in-flight loads -------------------------------------------------------

  func.func private @xl_bucket(%key: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %nb = layout.constant @XLOAD_BUCKETS
    %m = arith.subi %nb, %c1 : i64
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %i = arith.andi %h, %m : i64
    %w = arith.shli %i, %c1 : i64
    %tab = llvm.mlir.addressof @xl_tab : !llvm.ptr
    %p = llvm.getelementptr %tab[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @xl_lock(%b: !llvm.ptr) -> i64 {
    %fl = native.irq_save
    llvm.call @spin_lock(%b) : (!llvm.ptr) -> ()
    return %fl : i64
  }
  func.func private @xl_unlock(%b: !llvm.ptr, %fl: i64) {
    llvm.call @spin_unlock(%b) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }
  // Joins the in-flight load of key or registers one: (record, 1 joined |
  // 0 registered, this reader loads) or (null, 0): load alone (cannot
  // block, or no memory for a record).
  func.func private @xl_enter(%key: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %may = llvm.call @sched_may_block() : () -> i1
    %r:2 = scf.if %may -> (!llvm.ptr, i64) {
      %sz = layout.size @xload
      %fresh = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %b = func.call @xl_bucket(%key) : (i64) -> !llvm.ptr
      %headp = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %fl = func.call @xl_lock(%b) : (!llvm.ptr) -> i64
      %head = llvm.load %headp : !llvm.ptr -> !llvm.ptr
      %found = scf.while (%x = %head) : (!llvm.ptr) -> !llvm.ptr {
        %some = llvm.icmp "ne" %x, %null : !llvm.ptr
        %k = scf.if %some -> (i1) {
          %xk = layout.load %x, @xload::@key : !llvm.ptr -> i64
          %ne = arith.cmpi ne, %xk, %key : i64
          scf.yield %ne : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%k) %x : !llvm.ptr
      } do {
      ^bb0(%y: !llvm.ptr):
        %n = layout.load %y, @xload::@next : !llvm.ptr -> !llvm.ptr
        scf.yield %n : !llvm.ptr
      }
      %hit = llvm.icmp "ne" %found, %null : !llvm.ptr
      %have = llvm.icmp "ne" %fresh, %null : !llvm.ptr
      %x:2 = scf.if %hit -> (!llvm.ptr, i64) {
        %hp = layout.addr %found, @xload::@holders : !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> i64
        %h1 = arith.addi %h, %c1 : i64
        llvm.store %h1, %hp : i64, !llvm.ptr
        %jp = layout.addr %found, @xload::@joined : !llvm.ptr
        %j = llvm.load %jp : !llvm.ptr -> i64
        %j1 = arith.addi %j, %c1 : i64
        llvm.store %j1, %jp : i64, !llvm.ptr
        scf.yield %found, %c1 : !llvm.ptr, i64
      } else {
        %y = scf.if %have -> (!llvm.ptr) {
          layout.store %key, %fresh, @xload::@key : i64, !llvm.ptr
          layout.store %c1, %fresh, @xload::@holders : i64, !llvm.ptr
          %w = layout.addr %fresh, @xload::@wait : !llvm.ptr
          llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
          layout.store %head, %fresh, @xload::@next : !llvm.ptr, !llvm.ptr
          llvm.store %fresh, %headp : !llvm.ptr, !llvm.ptr
          scf.yield %fresh : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        scf.yield %y, %c0 : !llvm.ptr, i64
      }
      func.call @xl_unlock(%b, %fl) : (!llvm.ptr, i64) -> ()
      // A record allocated in vain (the key was in flight).
      %spare = arith.andi %hit, %have : i1
      scf.if %spare {
        llvm.call @free(%fresh) : (!llvm.ptr) -> ()
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i64
    } else {
      scf.yield %null, %c0 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // Drops one holder of a record; the last frees it.
  func.func private @xl_drop(%x: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %hp = layout.addr %x, @xload::@holders : !llvm.ptr
    %o = llvm.atomicrmw sub %hp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %o, %c1 : i64
    scf.if %last {
      llvm.call @free(%x) : (!llvm.ptr) -> ()
    }
    return
  }
  // The leader's load finished with (data, result): unregisters the
  // record, gives each joined reader a reference and wakes them.
  func.func private @xl_finish(%x: !llvm.ptr, %data: !llvm.ptr, %res: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = layout.load %x, @xload::@key : !llvm.ptr -> i64
    %b = func.call @xl_bucket(%key) : (i64) -> !llvm.ptr
    %headp = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i64
    layout.store %data, %x, @xload::@data : !llvm.ptr, !llvm.ptr
    layout.store %res, %x, @xload::@result : i64, !llvm.ptr
    %fl = func.call @xl_lock(%b) : (!llvm.ptr) -> i64
    %next = layout.load %x, @xload::@next : !llvm.ptr -> !llvm.ptr
    %head = llvm.load %headp : !llvm.ptr -> !llvm.ptr
    %first = llvm.icmp "eq" %head, %x : !llvm.ptr
    scf.if %first {
      llvm.store %next, %headp : !llvm.ptr, !llvm.ptr
    } else {
      %prev = scf.while (%p = %head) : (!llvm.ptr) -> !llvm.ptr {
        %pn = layout.load %p, @xload::@next : !llvm.ptr -> !llvm.ptr
        %go = llvm.icmp "ne" %pn, %x : !llvm.ptr
        scf.condition(%go) %p : !llvm.ptr
      } do {
      ^bb0(%q: !llvm.ptr):
        %qn = layout.load %q, @xload::@next : !llvm.ptr -> !llvm.ptr
        scf.yield %qn : !llvm.ptr
      }
      layout.store %next, %prev, @xload::@next : !llvm.ptr, !llvm.ptr
    }
    %joined = layout.load %x, @xload::@joined : !llvm.ptr -> i64
    func.call @xl_unlock(%b, %fl) : (!llvm.ptr, i64) -> ()
    %ok = llvm.icmp "ne" %data, %null : !llvm.ptr
    %some = arith.cmpi ne, %joined, %c0 : i64
    %give = arith.andi %ok, %some : i1
    scf.if %give {
      llvm.call @cache_retain(%data, %joined) : (!llvm.ptr, i64) -> ()
    }
    %w = layout.addr %x, @xload::@wait : !llvm.ptr
    work.wake %w, %res
    func.call @xl_drop(%x) : (!llvm.ptr) -> ()
    return
  }

  func.func @extent_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %gl = llvm.mlir.addressof @xl_loads : !llvm.ptr
    %gj = llvm.mlir.addressof @xl_joins : !llvm.ptr
    %gd = llvm.mlir.addressof @xl_dev_ns : !llvm.ptr
    %gc = llvm.mlir.addressof @xl_dec_ns : !llvm.ptr
    %l = llvm.load %gl atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %j = llvm.load %gj atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = llvm.load %gd atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %e = llvm.load %gc atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %is1 = arith.cmpi eq, %k, %c1 : i64
    %is2 = arith.cmpi eq, %k, %c2 : i64
    %is3 = arith.cmpi eq, %k, %c3 : i64
    %v3 = arith.select %is3, %e, %einval : i64
    %v2 = arith.select %is2, %d, %v3 : i64
    %v1 = arith.select %is1, %j, %v2 : i64
    %r = arith.select %is0, %l, %v1 : i64
    return %r : i64
  }

  // A referenced view of the whole decoded chunk (store/cache.mlir
  // zero-copy entries): the cached buffer on a hit, the resident buffer of
  // the same content (fingerprint) on a duplicate hit, else a fresh buffer
  // the chunk is decoded into, made resident without a copy when put is
  // set.  *lenp = the logical length, or the error with a null result.
  // The caller releases the view with cache_release.
  func.func @extent_load_ref(%s: !llvm.ptr, %shard: i64, %eid: i64, %desc: !llvm.ptr, %hint: i64, %lenp: !llvm.ptr) -> !llvm.ptr {
    %kn = layout.constant @HINTW_NOCACHE
    %c0 = arith.constant 0 : i64
    %ncb = arith.andi %hint, %kn : i64
    %put = arith.cmpi eq, %ncb, %c0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.call @st_cache_key(%s, %shard, %eid) : (!llvm.ptr, i64, i64) -> i64
    %sl = layout.load %desc, @extent::@sizes : !llvm.ptr -> i64
    %llen = arith.shrui %sl, %c32 : i64
    %hit = llvm.call @cache_get_ref(%key, %lenp) : (i64, !llvm.ptr) -> !llvm.ptr
    %ishit = llvm.icmp "ne" %hit, %null : !llvm.ptr
    %r = scf.if %ishit -> (!llvm.ptr) {
      scf.yield %hit : !llvm.ptr
    } else {
      %fp:2 = func.call @desc_fp(%desc) : (!llvm.ptr) -> (i64, i64)
      %dup = llvm.call @cache_get_fp_ref(%fp#0, %fp#1, %llen) : (i64, i64, i64) -> !llvm.ptr
      %isdup = llvm.icmp "ne" %dup, %null : !llvm.ptr
      %x = scf.if %isdup -> (!llvm.ptr) {
        llvm.store %llen, %lenp : i64, !llvm.ptr
        scf.yield %dup : !llvm.ptr
      } else {
        %xl:2 = func.call @xl_enter(%key) : (i64) -> (!llvm.ptr, i64)
        %joined = arith.cmpi ne, %xl#1, %c0 : i64
        %y = scf.if %joined -> (!llvm.ptr) {
          // Another reader is loading it: share its result.
          %w = layout.addr %xl#0, @xload::@wait : !llvm.ptr
          %res = work.wait %w
          %data = layout.load %xl#0, @xload::@data : !llvm.ptr -> !llvm.ptr
          func.call @xl_drop(%xl#0) : (!llvm.ptr) -> ()
          %gj = llvm.mlir.addressof @xl_joins : !llvm.ptr
          %oj = llvm.atomicrmw add %gj, %c1 monotonic : !llvm.ptr, i64
          llvm.store %res, %lenp : i64, !llvm.ptr
          %good = arith.cmpi sge, %res, %c0 : i64
          %v = arith.select %good, %data, %null : !llvm.ptr
          scf.yield %v : !llvm.ptr
        } else {
          %gl = llvm.mlir.addressof @xl_loads : !llvm.ptr
          %ol = llvm.atomicrmw add %gl, %c1 monotonic : !llvm.ptr, i64
          %buf = llvm.call @cache_ref_alloc(%llen) : (i64) -> !llvm.ptr
          %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
          %z:2 = scf.if %nobuf -> (!llvm.ptr, i64) {
            scf.yield %null, %enomem : !llvm.ptr, i64
          } else {
            %e = func.call @fetch(%s, %shard, %desc, %buf, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
            %ok = arith.cmpi eq, %e, %c0 : i64
            %u:2 = scf.if %ok -> (!llvm.ptr, i64) {
              // A failed insertion only leaves the view private.
              scf.if %put {
                %p = llvm.call @cache_put_ref(%key, %buf, %fp#0, %fp#1, %hint) : (i64, !llvm.ptr, i64, i64, i64) -> i64
              }
              scf.yield %buf, %llen : !llvm.ptr, i64
            } else {
              llvm.call @cache_release(%buf) : (!llvm.ptr) -> ()
              scf.yield %null, %e : !llvm.ptr, i64
            }
            scf.yield %u#0, %u#1 : !llvm.ptr, i64
          }
          %rec = llvm.icmp "ne" %xl#0, %null : !llvm.ptr
          scf.if %rec {
            func.call @xl_finish(%xl#0, %z#0, %z#1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          llvm.store %z#1, %lenp : i64, !llvm.ptr
          scf.yield %z#0 : !llvm.ptr
        }
        scf.yield %y : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @extent_load(%s: !llvm.ptr, %shard: i64, %eid: i64, %desc: !llvm.ptr, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %v = func.call @extent_load_ref(%s, %shard, %eid, %desc, %c0, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %l = llvm.load %lp : !llvm.ptr -> i64
    %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
    scf.if %ok {
      %m = llvm.call @memcpy(%dst, %v, %l) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
    }
    return %l : i64
  }
  // A streaming read (spec §14.2): a cache hit (or a duplicate hit) is
  // used, a miss is decoded into dst without entering the chunk cache, so
  // a large sequential scan does not displace the interactive working set.
  func.func @extent_load_nocache(%s: !llvm.ptr, %shard: i64, %eid: i64, %desc: !llvm.ptr, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.call @st_cache_key(%s, %shard, %eid) : (!llvm.ptr, i64, i64) -> i64
    %sl = layout.load %desc, @extent::@sizes : !llvm.ptr -> i64
    %llen = arith.shrui %sl, %c32 : i64
    %hit = llvm.call @cache_get(%key, %dst, %c0, %llen) : (i64, !llvm.ptr, i64, i64) -> i64
    %ishit = arith.cmpi eq, %hit, %llen : i64
    %r = scf.if %ishit -> (i64) {
      scf.yield %llen : i64
    } else {
      %fp:2 = func.call @desc_fp(%desc) : (!llvm.ptr) -> (i64, i64)
      %dup = llvm.call @cache_get_fp_ref(%fp#0, %fp#1, %llen) : (i64, i64, i64) -> !llvm.ptr
      %isdup = llvm.icmp "ne" %dup, %null : !llvm.ptr
      %x = scf.if %isdup -> (i64) {
        %m = llvm.call @memcpy(%dst, %dup, %llen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.call @cache_release(%dup) : (!llvm.ptr) -> ()
        scf.yield %llen : i64
      } else {
        %e = func.call @fetch(%s, %shard, %desc, %dst, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %y = arith.select %ok, %llen, %e : i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @extent_read(%s: !llvm.ptr, %shard: i64, %eid: i64, %desc: !llvm.ptr, %off: i64, %len: i64, %dst: !llvm.ptr, %hint: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %v = func.call @extent_load_ref(%s, %shard, %eid, %desc, %hint, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %sp = llvm.getelementptr %v[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dst, %sp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %e = llvm.load %lp : !llvm.ptr -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }
}
