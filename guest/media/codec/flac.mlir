// FLAC stream decoder (RFC 9639): the "fLaC" marker, the metadata block
// chain with STREAMINFO (sections 8.1-8.2) and the audio frames
// (media/codec/flacframe.mlir), with the MD5 of the decoded PCM checked
// against STREAMINFO.
//
//   flac_parse_streaminfo(buf, len, info) -> 8 | -1
//       len >= 42, the marker and a first metadata block of type 0 with
//       length 34 (the last-block flag is ignored).  info is 8 x i64:
//         [0] minimum block size  [1] maximum block size
//         [2] minimum frame size  [3] maximum frame size (24-bit, 0 unknown)
//         [4] sample rate         [5] channels           [6] bits per sample
//         [7] total samples per channel (36-bit, 0 unknown)
//   flac_dec_new(buf, len) -> dec | null
//       Validates STREAMINFO (1-8 channels, 4-32 bits, 1 <= minimum <=
//       maximum block size), walks the metadata chain to its last block and
//       allocates the block buffers; buf must stay valid until
//       flac_dec_free.  null when malformed or out of memory.
//   flac_dec_info(dec, out)
//       out is 7 x i64: [0] sample rate [1] channels [2] bits per sample
//       [3] total frames (0 unknown) [4] maximum block size [5] frames
//       decoded so far [6] MD5 status: 0 pending (end not reached), 1 the
//       decoded PCM matches STREAMINFO's MD5, 2 STREAMINFO stores no MD5
//       (all zero), -1 mismatch.
//   flac_dec_read(dec, out, max_frames) -> frames | 0 at the end | -errno
//       Up to max_frames interleaved frames as signed 16-bit samples:
//       deeper streams are shifted right by bps - 16 (arithmetic, i.e.
//       truncated), shallower ones left by 16 - bps.  The decoder works at
//       full precision internally; the MD5 check (flac_dec_info [6])
//       covers the full-precision PCM.
//   flac_dec_free(dec)
//   flac_decode_all(buf, len, fmt, out) -> 0 | -errno
//       The whole stream to interleaved S16 (as flac_dec_read) in parallel
//       (below): fmt is 3 x i64, [0] channels [1] frames [2] sample rate;
//       *out a buffer of frames x channels i16 the caller frees.  -EINVAL
//       when flac_dec_new rejects the stream, -ENOMEM, or flac_dec_read's
//       errors.  For whole stored objects (`encode`); streaming playback
//       (media/source.mlir) keeps flac_dec_read.
//
// Reads decode frames on demand, one block at a time, so a streaming
// consumer pulls only what it plays; a read that hits an error after
// delivering frames returns those, and every later read returns the error.
// Errors (-errno): -EBADMSG (-74) for a malformed frame, a CRC mismatch, a
// frame whose channel count or bit depth differs from STREAMINFO, a stream
// shorter or longer than STREAMINFO's total, or a decoded PCM whose MD5
// differs from STREAMINFO's (reported by the read that reaches the end).
// The MD5 input is RFC 9639's: every sample little-endian in
// ceil(bps / 8) bytes, interleaved.
//
// Time O(total samples x (predictor order + 1)) plus O(len) for the CRCs;
// space O(channels x maximum block size): one i64 block per channel and a
// 4-byte-per-sample MD5 staging buffer.  flac_decode_all: the same work
// over min(64, frames) frames at a time on the CPUs, span one round's
// longest frame plus its in-order confirmation (O(64)); space the output
// plus 2 x 64 x channels x maximum block size x ceil(bps / 8) staging.
module {
  llvm.mlir.global internal constant @fLaC("fLaC")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @flac_frame_header(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @flac_frame_decode(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @md5_init(!llvm.ptr)
  func.func private @md5_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @md5_final(!llvm.ptr, !llvm.ptr)

  func.func private @byte_at(%p: !llvm.ptr, %off: i64) -> i64 {
    %bp = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %bp : !llvm.ptr -> i8
    %r = arith.extui %b : i8 to i64
    return %r : i64
  }

  // Big-endian 24-bit value at p + off.
  func.func private @be24_at(%p: !llvm.ptr, %off: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %o1 = arith.addi %off, %c1 : i64
    %o2 = arith.addi %off, %c2 : i64
    %b0 = func.call @byte_at(%p, %off) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @byte_at(%p, %o1) : (!llvm.ptr, i64) -> i64
    %b2 = func.call @byte_at(%p, %o2) : (!llvm.ptr, i64) -> i64
    %h = arith.shli %b0, %c16 : i64
    %m = arith.shli %b1, %c8 : i64
    %hm = arith.ori %h, %m : i64
    %r = arith.ori %hm, %b2 : i64
    return %r : i64
  }

  func.func private @set(%p: !llvm.ptr, %k: i64, %v: i64) {
    %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  func.func private @get(%p: !llvm.ptr, %k: i64) -> i64 {
    %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @flac_parse_streaminfo(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c42 = arith.constant 42 : i64
    %c127 = arith.constant 127 : i64
    %m1 = arith.constant -1 : i64
    %z = arith.constant 0 : i32
    %big = arith.cmpi uge, %len, %c42 : i64
    %r = scf.if %big -> (i64) {
      %magic = llvm.mlir.addressof @fLaC : !llvm.ptr
      %d = llvm.call @memcmp(%buf, %magic, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %mok = arith.cmpi eq, %d, %z : i32
      %bh = func.call @byte_at(%buf, %c4) : (!llvm.ptr, i64) -> i64
      %btype = arith.andi %bh, %c127 : i64
      %tok = arith.cmpi eq, %btype, %c0 : i64
      %blen = func.call @be24_at(%buf, %c5) : (!llvm.ptr, i64) -> i64
      %lok = arith.cmpi eq, %blen, %c34 : i64
      %a = arith.andi %mok, %tok : i1
      %ok = arith.andi %a, %lok : i1
      %rr = scf.if %ok -> (i64) {
        %s = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %minblk = func.call @be16_ld(%s) : (!llvm.ptr) -> i64
        %s2 = llvm.getelementptr %s[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %maxblk = func.call @be16_ld(%s2) : (!llvm.ptr) -> i64
        %minfr = func.call @be24_at(%s, %c4) : (!llvm.ptr, i64) -> i64
        %maxfr = func.call @be24_at(%s, %c7) : (!llvm.ptr, i64) -> i64
        %b10 = func.call @byte_at(%s, %c10) : (!llvm.ptr, i64) -> i64
        %b11 = func.call @byte_at(%s, %c11) : (!llvm.ptr, i64) -> i64
        %b12 = func.call @byte_at(%s, %c12) : (!llvm.ptr, i64) -> i64
        %b13 = func.call @byte_at(%s, %c13) : (!llvm.ptr, i64) -> i64
        // 20-bit rate, 3-bit channels - 1, 5-bit bits - 1, 36-bit total.
        %r10 = arith.shli %b10, %c12 : i64
        %r11 = arith.shli %b11, %c4 : i64
        %r12 = arith.shrui %b12, %c4 : i64
        %ra = arith.ori %r10, %r11 : i64
        %rate = arith.ori %ra, %r12 : i64
        %ch0 = arith.shrui %b12, %c1 : i64
        %ch1 = arith.andi %ch0, %c7 : i64
        %chans = arith.addi %ch1, %c1 : i64
        %bs0 = arith.andi %b12, %c1 : i64
        %bs1 = arith.shli %bs0, %c4 : i64
        %bs2 = arith.shrui %b13, %c4 : i64
        %bs3 = arith.ori %bs1, %bs2 : i64
        %bps = arith.addi %bs3, %c1 : i64
        %t0 = arith.andi %b13, %c15 : i64
        %th = arith.shli %t0, %c32 : i64
        %s14 = llvm.getelementptr %s[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %t1 = func.call @be32_ld(%s14) : (!llvm.ptr) -> i64
        %total = arith.ori %th, %t1 : i64
        func.call @set(%info, %c0, %minblk) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%info, %c1, %maxblk) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%info, %c2, %minfr) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%info, %c3, %maxfr) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%info, %c4, %rate) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%info, %c5, %chans) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%info, %c6, %bps) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%info, %c7, %total) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c8 : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func @flac_dec_new(%buf: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c26 = arith.constant 26 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %n = func.call @flac_parse_streaminfo(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %parsed = arith.cmpi eq, %n, %c8 : i64
    cf.cond_br %parsed, ^check, ^fail
  ^check:
    %minblk = func.call @get(%info, %c0) : (!llvm.ptr, i64) -> i64
    %maxblk = func.call @get(%info, %c1) : (!llvm.ptr, i64) -> i64
    %rate = func.call @get(%info, %c4) : (!llvm.ptr, i64) -> i64
    %chans = func.call @get(%info, %c5) : (!llvm.ptr, i64) -> i64
    %bps = func.call @get(%info, %c6) : (!llvm.ptr, i64) -> i64
    %total = func.call @get(%info, %c7) : (!llvm.ptr, i64) -> i64
    %k0 = arith.cmpi uge, %minblk, %c1 : i64
    %k1 = arith.cmpi ule, %minblk, %maxblk : i64
    %k2 = arith.cmpi uge, %bps, %c4 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %valid = arith.andi %k01, %k2 : i1
    // Metadata chain: 1-bit last flag, 7-bit type, 24-bit length each.
    %w:2 = scf.while (%pos = %c4, %last = %c0) : (i64, i64) -> (i64, i64) {
      %h4 = arith.addi %pos, %c4 : i64
      %in = arith.cmpi ule, %h4, %len : i64
      %more = arith.cmpi eq, %last, %c0 : i64
      %go = arith.andi %in, %more : i1
      scf.condition(%go) %pos, %last : i64, i64
    } do {
    ^bb0(%pos: i64, %last: i64):
      %hb = func.call @byte_at(%buf, %pos) : (!llvm.ptr, i64) -> i64
      %lf = arith.andi %hb, %c128 : i64
      %p1 = arith.addi %pos, %c1 : i64
      %blen = func.call @be24_at(%buf, %p1) : (!llvm.ptr, i64) -> i64
      %p4 = arith.addi %pos, %c4 : i64
      %next = arith.addi %p4, %blen : i64
      scf.yield %next, %lf : i64, i64
    }
    %ended = arith.cmpi ne, %w#1, %c0 : i64
    %inside = arith.cmpi ule, %w#0, %len : i64
    %chain = arith.andi %ended, %inside : i1
    %good = arith.andi %valid, %chain : i1
    cf.cond_br %good, ^alloc, ^fail
  ^alloc:
    %size = layout.size @flac_dec
    %d = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %sn = arith.muli %maxblk, %chans : i64
    %sbytes = arith.shli %sn, %c3 : i64
    %smp = llvm.call @alloc(%sbytes) : (i64) -> !llvm.ptr
    %pb0 = arith.shli %sn, %c2 : i64
    %pbytes = arith.addi %pb0, %c8 : i64
    %pack = llvm.call @alloc(%pbytes) : (i64) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %sn0 = llvm.icmp "eq" %smp, %null : !llvm.ptr
    %pn = llvm.icmp "eq" %pack, %null : !llvm.ptr
    %any0 = arith.ori %dn, %sn0 : i1
    %any = arith.ori %any0, %pn : i1
    cf.cond_br %any, ^oom, ^init
  ^oom:
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    llvm.call @free(%smp) : (!llvm.ptr) -> ()
    llvm.call @free(%pack) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^init:
    layout.store %buf, %d, @flac_dec::@buf : !llvm.ptr, !llvm.ptr
    layout.store %len, %d, @flac_dec::@len : i64, !llvm.ptr
    layout.store %w#0, %d, @flac_dec::@pos : i64, !llvm.ptr
    layout.store %rate, %d, @flac_dec::@rate : i64, !llvm.ptr
    layout.store %chans, %d, @flac_dec::@channels : i64, !llvm.ptr
    layout.store %bps, %d, @flac_dec::@bps : i64, !llvm.ptr
    layout.store %total, %d, @flac_dec::@total : i64, !llvm.ptr
    layout.store %minblk, %d, @flac_dec::@minblk : i64, !llvm.ptr
    layout.store %maxblk, %d, @flac_dec::@maxblk : i64, !llvm.ptr
    layout.store %smp, %d, @flac_dec::@samples : !llvm.ptr, !llvm.ptr
    layout.store %pack, %d, @flac_dec::@pack : !llvm.ptr, !llvm.ptr
    // STREAMINFO's MD5 is its last 16 bytes (file offset 8 + 18).
    %want = layout.addr %d, @flac_dec::@md5want[%c0] : !llvm.ptr
    %src = llvm.getelementptr %buf[%c26] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%want, %src, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ctx = layout.addr %d, @flac_dec::@md5 : !llvm.ptr
    func.call @md5_init(%ctx) : (!llvm.ptr) -> ()
    return %d : !llvm.ptr
  ^fail:
    return %null : !llvm.ptr
  }

  func.func @flac_dec_info(%d: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %rate = layout.load %d, @flac_dec::@rate : !llvm.ptr -> i64
    %ch = layout.load %d, @flac_dec::@channels : !llvm.ptr -> i64
    %bps = layout.load %d, @flac_dec::@bps : !llvm.ptr -> i64
    %total = layout.load %d, @flac_dec::@total : !llvm.ptr -> i64
    %maxblk = layout.load %d, @flac_dec::@maxblk : !llvm.ptr -> i64
    %done = layout.load %d, @flac_dec::@done : !llvm.ptr -> i64
    %md5 = layout.load %d, @flac_dec::@md5state : !llvm.ptr -> i64
    func.call @set(%out, %c0, %rate) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%out, %c1, %ch) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%out, %c2, %bps) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%out, %c3, %total) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%out, %c4, %maxblk) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%out, %c5, %done) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%out, %c6, %md5) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @flac_dec_free(%d: !llvm.ptr) {
    %smp = layout.load %d, @flac_dec::@samples : !llvm.ptr -> !llvm.ptr
    %pack = layout.load %d, @flac_dec::@pack : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%smp) : (!llvm.ptr) -> ()
    llvm.call @free(%pack) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  // End of stream: settles the MD5 status and the final state (1, or
  // -EBADMSG for a total or MD5 mismatch).
  func.func private @finish(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %ebadmsg = arith.constant -74 : i64
    %z32 = arith.constant 0 : i32
    %got = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %zero = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %zb = arith.constant 0 : i8
    "llvm.intr.memset"(%zero, %zb, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %ctx = layout.addr %d, @flac_dec::@md5 : !llvm.ptr
    func.call @md5_final(%ctx, %got) : (!llvm.ptr, !llvm.ptr) -> ()
    %want = layout.addr %d, @flac_dec::@md5want[%c0] : !llvm.ptr
    %e = llvm.call @memcmp(%got, %want, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = llvm.call @memcmp(%zero, %want, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq = arith.cmpi eq, %e, %z32 : i32
    %unset = arith.cmpi eq, %z, %z32 : i32
    %s0 = arith.select %eq, %c1, %m1 : i64
    %md5 = arith.select %unset, %c2, %s0 : i64
    layout.store %md5, %d, @flac_dec::@md5state : i64, !llvm.ptr
    %total = layout.load %d, @flac_dec::@total : !llvm.ptr -> i64
    %done = layout.load %d, @flac_dec::@done : !llvm.ptr -> i64
    %known = arith.cmpi ne, %total, %c0 : i64
    %differ = arith.cmpi ne, %total, %done : i64
    %short = arith.andi %known, %differ : i1
    %bad5 = arith.cmpi eq, %md5, %m1 : i64
    %bad = arith.ori %short, %bad5 : i1
    %st = arith.select %bad, %ebadmsg, %c1 : i64
    layout.store %st, %d, @flac_dec::@state : i64, !llvm.ptr
    return
  }

  // Decodes the next frame into the block buffers and feeds the MD5; at
  // the end of the stream settles the state instead.
  func.func private @next_block(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %buf = layout.load %d, @flac_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @flac_dec::@len : !llvm.ptr -> i64
    %pos = layout.load %d, @flac_dec::@pos : !llvm.ptr -> i64
    %total = layout.load %d, @flac_dec::@total : !llvm.ptr -> i64
    %done = layout.load %d, @flac_dec::@done : !llvm.ptr -> i64
    %eof = arith.cmpi uge, %pos, %len : i64
    %known = arith.cmpi ne, %total, %c0 : i64
    %all = arith.cmpi uge, %done, %total : i64
    %full = arith.andi %known, %all : i1
    %end = arith.ori %eof, %full : i1
    cf.cond_br %end, ^finish, ^frame
  ^finish:
    func.call @finish(%d) : (!llvm.ptr) -> ()
    return
  ^frame:
    %rate = layout.load %d, @flac_dec::@rate : !llvm.ptr -> i64
    %bps = layout.load %d, @flac_dec::@bps : !llvm.ptr -> i64
    %ch = layout.load %d, @flac_dec::@channels : !llvm.ptr -> i64
    %maxblk = layout.load %d, @flac_dec::@maxblk : !llvm.ptr -> i64
    %smp = layout.load %d, @flac_dec::@samples : !llvm.ptr -> !llvm.ptr
    %hdr = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
    %fp = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %len, %pos : i64
    %n = func.call @flac_frame_decode(%fp, %left, %rate, %bps, %ch, %smp, %maxblk, %hdr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %nok = arith.cmpi sgt, %n, %c0 : i64
    cf.cond_br %nok, ^accept, ^err(%n : i64)
  ^accept:
    %bs = func.call @get(%hdr, %c1) : (!llvm.ptr, i64) -> i64
    %npos = arith.addi %pos, %n : i64
    %ndone = arith.addi %done, %bs : i64
    layout.store %npos, %d, @flac_dec::@pos : i64, !llvm.ptr
    layout.store %ndone, %d, @flac_dec::@done : i64, !llvm.ptr
    layout.store %bs, %d, @flac_dec::@blen : i64, !llvm.ptr
    layout.store %c0, %d, @flac_dec::@boff : i64, !llvm.ptr
    // MD5 input: each sample in ceil(bps / 8) little-endian bytes,
    // interleaved; a 4-byte store per sample, overlapped by the next.
    %pack = layout.load %d, @flac_dec::@pack : !llvm.ptr -> !llvm.ptr
    %b7 = arith.addi %bps, %c7 : i64
    %nbytes = arith.shrui %b7, %c3 : i64
    %bytes = scf.for %i = %c0 to %bs step %c1 iter_args(%o = %c0) -> (i64) : i64 {
      %oi = scf.for %c = %c0 to %ch step %c1 iter_args(%oc = %o) -> (i64) : i64 {
        %ci = arith.muli %c, %maxblk : i64
        %si = arith.addi %ci, %i : i64
        %sp = llvm.getelementptr %smp[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %sp : !llvm.ptr -> i64
        %v32 = arith.trunci %v : i64 to i32
        %dp = llvm.getelementptr %pack[%oc] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v32, %dp {alignment = 1 : i64} : i32, !llvm.ptr
        %no = arith.addi %oc, %nbytes : i64
        scf.yield %no : i64
      }
      scf.yield %oi : i64
    }
    %ctx = layout.addr %d, @flac_dec::@md5 : !llvm.ptr
    func.call @md5_update(%ctx, %pack, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  ^err(%e: i64):
    layout.store %e, %d, @flac_dec::@state : i64, !llvm.ptr
    return
  }

  // Read loop: up to max frames of S16 from the decoded blocks.
  func.func private @read(%d: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %ch = layout.load %d, @flac_dec::@channels : !llvm.ptr -> i64
    %bps = layout.load %d, @flac_dec::@bps : !llvm.ptr -> i64
    %maxblk = layout.load %d, @flac_dec::@maxblk : !llvm.ptr -> i64
    %smp = layout.load %d, @flac_dec::@samples : !llvm.ptr -> !llvm.ptr
    %deep = arith.cmpi ugt, %bps, %c16 : i64
    %rsh = arith.subi %bps, %c16 : i64
    %lsh = arith.subi %c16, %bps : i64
    %w:2 = scf.while (%got = %c0, %go = %true) : (i64, i1) -> (i64, i1) {
      %room = arith.cmpi ult, %got, %max : i64
      %g = arith.andi %room, %go : i1
      scf.condition(%g) %got, %go : i64, i1
    } do {
    ^bb0(%got: i64, %go: i1):
      %blen0 = layout.load %d, @flac_dec::@blen : !llvm.ptr -> i64
      %boff0 = layout.load %d, @flac_dec::@boff : !llvm.ptr -> i64
      %st0 = layout.load %d, @flac_dec::@state : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %boff0, %blen0 : i64
      %live = arith.cmpi eq, %st0, %c0 : i64
      %refill = arith.andi %empty, %live : i1
      scf.if %refill {
        func.call @next_block(%d) : (!llvm.ptr) -> ()
      }
      %blen = layout.load %d, @flac_dec::@blen : !llvm.ptr -> i64
      %boff = layout.load %d, @flac_dec::@boff : !llvm.ptr -> i64
      %st = layout.load %d, @flac_dec::@state : !llvm.ptr -> i64
      %avail = arith.subi %blen, %boff : i64
      %want = arith.subi %max, %got : i64
      %n = arith.minui %avail, %want : i64
      %stalled = arith.cmpi ne, %st, %c0 : i64
      %none = arith.cmpi eq, %avail, %c0 : i64
      %stop = arith.andi %stalled, %none : i1
      scf.for %i = %c0 to %n step %c1 : i64 {
        %f = arith.addi %got, %i : i64
        %bi = arith.addi %boff, %i : i64
        %fbase = arith.muli %f, %ch : i64
        scf.for %c = %c0 to %ch step %c1 : i64 {
          %ci = arith.muli %c, %maxblk : i64
          %si = arith.addi %ci, %bi : i64
          %sp = llvm.getelementptr %smp[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %sp : !llvm.ptr -> i64
          %oi = arith.addi %fbase, %c : i64
          %dn = arith.shrsi %v, %rsh : i64
          %up = arith.shli %v, %lsh : i64
          %s = arith.select %deep, %dn, %up : i64
          %s16 = arith.trunci %s : i64 to i16
          %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.store %s16, %op : i16, !llvm.ptr
        }
      }
      %nboff = arith.addi %boff, %n : i64
      layout.store %nboff, %d, @flac_dec::@boff : i64, !llvm.ptr
      %ngot = arith.addi %got, %n : i64
      %more = arith.xori %stop, %true : i1
      scf.yield %ngot, %more : i64, i1
    }
    %st = layout.load %d, @flac_dec::@state : !llvm.ptr -> i64
    %some = arith.cmpi ne, %w#0, %c0 : i64
    %err = arith.cmpi slt, %st, %c0 : i64
    %e = arith.select %err, %st, %c0 : i64
    %r = arith.select %some, %w#0, %e : i64
    return %r : i64
  }

  func.func @flac_dec_read(%d: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %r = func.call @read(%d, %out, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // ---- batch FLAC decode ----------------------------------------------------
  //
  // A whole stored FLAC stream to S16 (`encode` sources; streaming playback
  // keeps flac_dec_read).  Frames decode independently once their starts are
  // known (RFC 9639 section 9): rounds of up to 64 frames are located by
  // their sync code and a header whose CRC-8 checks and whose number follows
  // the previous one (flac_frame_header), decoded in parallel by
  // flac_frame_decode straight into the S16 output and an MD5 staging
  // buffer, then confirmed in order: a frame must end where the next
  // located one starts (a false sync inside frame data is caught there and
  // the next round restarts at the true end).  The MD5 of the confirmed
  // frames (RFC 9639 section 8.2: each sample in ceil(bps / 8)
  // little-endian bytes) runs as its own task, one round behind the
  // decoding.  Errors as flac_dec_read: -EBADMSG for a malformed frame, a
  // channel count or depth other than STREAMINFO's, a stream shorter or
  // longer than its total, or an MD5 mismatch.

  // Decoded frame k of a round: one frame's samples converted in place.
  func.func private @fl_frame(%buf: !llvm.ptr, %len: i64, %off: i64, %rate: i64, %bps: i64, %ch: i64, %maxbs: i64,
                              %out: !llvm.ptr, %stage: !llvm.ptr, %res: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %ebadmsg = arith.constant -74 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sn = arith.muli %ch, %maxbs : i64
    %sb = arith.shli %sn, %c3 : i64
    %smp = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %nos = llvm.icmp "eq" %smp, %null : !llvm.ptr
    cf.cond_br %nos, ^done(%enomem : i64), ^dec
  ^dec:
    %hdr = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %fp = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %len, %off : i64
    %n = func.call @flac_frame_decode(%fp, %left, %rate, %bps, %ch, %smp, %maxbs, %hdr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %nok = arith.cmpi sgt, %n, %c0 : i64
    cf.cond_br %nok, ^convert, ^free(%ebadmsg : i64)
  ^convert:
    %bs = func.call @get(%hdr, %c1) : (!llvm.ptr, i64) -> i64
    %deep = arith.cmpi ugt, %bps, %c16 : i64
    %rsh = arith.subi %bps, %c16 : i64
    %lsh = arith.subi %c16, %bps : i64
    %b7 = arith.addi %bps, %c7 : i64
    %nbytes = arith.shrui %b7, %c3 : i64
    scf.for %i = %c0 to %bs step %c1 : i64 {
      %fbase = arith.muli %i, %ch : i64
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %ci = arith.muli %c, %maxbs : i64
        %si = arith.addi %ci, %i : i64
        %sp = llvm.getelementptr %smp[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %sp : !llvm.ptr -> i64
        %oi = arith.addi %fbase, %c : i64
        %dn = arith.shrsi %v, %rsh : i64
        %up = arith.shli %v, %lsh : i64
        %s = arith.select %deep, %dn, %up : i64
        %s16 = arith.trunci %s : i64 to i16
        %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %s16, %op : i16, !llvm.ptr
        // MD5 input: nbytes little-endian bytes per sample.
        %mo = arith.muli %oi, %nbytes : i64
        scf.for %b = %c0 to %nbytes step %c1 : i64 {
          %sh = arith.muli %b, %c8 : i64
          %x = arith.shrui %v, %sh : i64
          %x8 = arith.trunci %x : i64 to i8
          %mi = arith.addi %mo, %b : i64
          %mp = llvm.getelementptr %stage[%mi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %x8, %mp : i8, !llvm.ptr
        }
      }
    }
    // res: {frame bytes or -errno, block size}
    %rb = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %bs, %rb : i64, !llvm.ptr
    cf.br ^free(%n : i64)
  ^free(%r: i64):
    llvm.call @free(%smp) : (!llvm.ptr) -> ()
    cf.br ^done(%r : i64)
  ^done(%rv: i64):
    llvm.store %rv, %res : i64, !llvm.ptr
    return
  }

  // MD5 task: {md5 ctx, data, bytes}.
  func.func private @fl_md5(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cv = func.call @get(%a, %c0) : (!llvm.ptr, i64) -> i64
    %dv = func.call @get(%a, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @get(%a, %c2) : (!llvm.ptr, i64) -> i64
    %ctx = llvm.inttoptr %cv : i64 to !llvm.ptr
    %d = llvm.inttoptr %dv : i64 to !llvm.ptr
    func.call @md5_update(%ctx, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  // Frame candidates from byte pos: offsets and header block sizes of up to
  // 64 frames into offs / bsz (the first at pos, each next one the first
  // sync after the previous header whose header checks and continues the
  // numbering), stopping once `need` samples are covered (need 0: no
  // limit).  The count, or -EBADMSG when pos holds no frame header.
  func.func private @fl_locate(%buf: !llvm.ptr, %len: i64, %pos: i64, %rate: i64, %bps: i64, %maxbs: i64, %need: i64,
                               %offs: !llvm.ptr, %bsz: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c248 = arith.constant 248 : i64
    %c254 = arith.constant 254 : i64
    %c255 = arith.constant 255 : i64
    %ebadmsg = arith.constant -74 : i64
    %true_c = arith.constant true
    %hdr = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %fp = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %len, %pos : i64
    %h0 = func.call @flac_frame_header(%fp, %left, %rate, %bps, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok0 = arith.cmpi sgt, %h0, %c0 : i64
    %bs0 = func.call @get(%hdr, %c1) : (!llvm.ptr, i64) -> i64
    // A block above STREAMINFO's maximum does not decode (staging and
    // output are sized by it).
    %fits0 = arith.cmpi ule, %bs0, %maxbs : i64
    %good0 = arith.andi %ok0, %fits0 : i1
    cf.cond_br %good0, ^first, ^ret(%ebadmsg : i64)
  ^first:
    %var = func.call @get(%hdr, %c0) : (!llvm.ptr, i64) -> i64
    %num0 = func.call @get(%hdr, %c5) : (!llvm.ptr, i64) -> i64
    func.call @set(%offs, %c0, %pos) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%bsz, %c0, %bs0) : (!llvm.ptr, i64, i64) -> ()
    %isvar = arith.cmpi ne, %var, %c0 : i64
    %limited = arith.cmpi ne, %need, %c0 : i64
    // (count, scan position, expected next number, samples covered)
    %start = arith.addi %pos, %h0 : i64
    %step0 = arith.select %isvar, %bs0, %c1 : i64
    %next0 = arith.addi %num0, %step0 : i64
    %r:4 = scf.while (%k = %c1, %q = %start, %want = %next0, %cov = %bs0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %room = arith.cmpi ult, %k, %c64 : i64
      %q1 = arith.addi %q, %c1 : i64
      %in = arith.cmpi ult, %q1, %len : i64
      %short = arith.cmpi ult, %cov, %need : i64
      %nolim = arith.xori %limited, %true_c : i1
      %more = arith.ori %short, %nolim : i1
      %g0 = arith.andi %room, %in : i1
      %go = arith.andi %g0, %more : i1
      scf.condition(%go) %k, %q, %want, %cov : i64, i64, i64, i64
    } do {
    ^bb0(%k: i64, %q: i64, %want: i64, %cov: i64):
      %b0 = func.call @byte_at(%buf, %q) : (!llvm.ptr, i64) -> i64
      %q1 = arith.addi %q, %c1 : i64
      %b1 = func.call @byte_at(%buf, %q1) : (!llvm.ptr, i64) -> i64
      %ff = arith.cmpi eq, %b0, %c255 : i64
      %b1m = arith.andi %b1, %c254 : i64
      %sync = arith.cmpi eq, %b1m, %c248 : i64
      %cand = arith.andi %ff, %sync : i1
      %hit:2 = scf.if %cand -> (i1, i64) {
        %cp = llvm.getelementptr %buf[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cl = arith.subi %len, %q : i64
        %h = func.call @flac_frame_header(%cp, %cl, %rate, %bps, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %hok = arith.cmpi sgt, %h, %c0 : i64
        %num = func.call @get(%hdr, %c5) : (!llvm.ptr, i64) -> i64
        %v2 = func.call @get(%hdr, %c0) : (!llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %v2, %var : i64
        %seq = arith.cmpi eq, %num, %want : i64
        %cbs = func.call @get(%hdr, %c1) : (!llvm.ptr, i64) -> i64
        %cfits = arith.cmpi ule, %cbs, %maxbs : i64
        %a0 = arith.andi %hok, %same : i1
        %a1 = arith.andi %a0, %cfits : i1
        %a = arith.andi %a1, %seq : i1
        scf.yield %a, %h : i1, i64
      } else {
        %f = arith.constant false
        scf.yield %f, %c0 : i1, i64
      }
      %nx:4 = scf.if %hit#0 -> (i64, i64, i64, i64) {
        %bs = func.call @get(%hdr, %c1) : (!llvm.ptr, i64) -> i64
        func.call @set(%offs, %k, %q) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%bsz, %k, %bs) : (!llvm.ptr, i64, i64) -> ()
        %k1 = arith.addi %k, %c1 : i64
        %qn = arith.addi %q, %hit#1 : i64
        %step = arith.select %isvar, %bs, %c1 : i64
        %w2 = arith.addi %want, %step : i64
        %cov2 = arith.addi %cov, %bs : i64
        scf.yield %k1, %qn, %w2, %cov2 : i64, i64, i64, i64
      } else {
        scf.yield %k, %q1, %want, %cov : i64, i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i64, i64
    }
    cf.br ^ret(%r#0 : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  // out with room for want frames of ch samples (done frames kept),
  // doubling; (buffer, capacity), null when out of memory (out freed).
  func.func private @fl_room(%out: !llvm.ptr, %cap: i64, %done: i64, %want: i64, %ch: i64) -> (!llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fits = arith.cmpi ule, %want, %cap : i64
    %r:2 = scf.if %fits -> (!llvm.ptr, i64) {
      scf.yield %out, %cap : !llvm.ptr, i64
    } else {
      %ncap = scf.while (%c = %cap) : (i64) -> i64 {
        %small = arith.cmpi ult, %c, %want : i64
        scf.condition(%small) %c : i64
      } do {
      ^bb0(%c: i64):
        %c2x = arith.muli %c, %c2 : i64
        scf.yield %c2x : i64
      }
      %nb0 = arith.muli %ncap, %ch : i64
      %nb = arith.muli %nb0, %c2 : i64
      %np = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %ob0 = arith.muli %done, %ch : i64
      %ob = arith.muli %ob0, %c2 : i64
      %ok = llvm.icmp "ne" %np, %null : !llvm.ptr
      scf.if %ok {
        "llvm.intr.memcpy"(%np, %out, %ob) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      scf.yield %np, %ncap : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // One round: frames located from pos decoded in parallel and confirmed.
  // st: {out, cap, pos, done, round, md5 task, error}; stages / mrecs: two
  // each.
  func.func private @fl_round(%buf: !llvm.ptr, %len: i64, %rate: i64, %bps: i64, %ch: i64, %maxbs: i64, %total: i64,
                              %st: !llvm.ptr, %offs: !llvm.ptr, %bsz: !llvm.ptr, %pre: !llvm.ptr, %res: !llvm.ptr,
                              %stages: !llvm.ptr, %mrecs: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %enomem = arith.constant -12 : i64
    %ebadmsg = arith.constant -74 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %outv = func.call @get(%st, %c0) : (!llvm.ptr, i64) -> i64
    %out = llvm.inttoptr %outv : i64 to !llvm.ptr
    %cap = func.call @get(%st, %c1) : (!llvm.ptr, i64) -> i64
    %pos = func.call @get(%st, %c2) : (!llvm.ptr, i64) -> i64
    %done = func.call @get(%st, %c3) : (!llvm.ptr, i64) -> i64
    %rn = func.call @get(%st, %c4) : (!llvm.ptr, i64) -> i64
    %known = arith.cmpi ne, %total, %c0 : i64
    %need = arith.subi %total, %done : i64
    %needk = arith.select %known, %need, %c0 : i64
    %m = func.call @fl_locate(%buf, %len, %pos, %rate, %bps, %maxbs, %needk, %offs, %bsz) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi sgt, %m, %c0 : i64
    cf.cond_br %lok, ^room, ^err(%ebadmsg : i64)
  ^room:
    %covered = scf.for %k = %c0 to %m step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      func.call @set(%pre, %k, %a) : (!llvm.ptr, i64, i64) -> ()
      %b = func.call @get(%bsz, %k) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %b : i64
      scf.yield %a1 : i64
    }
    %want = arith.addi %done, %covered : i64
    %g:2 = func.call @fl_room(%out, %cap, %done, %want, %ch) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %gv = llvm.ptrtoint %g#0 : !llvm.ptr to i64
    func.call @set(%st, %c0, %gv) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c1, %g#1) : (!llvm.ptr, i64, i64) -> ()
    %nog = llvm.icmp "eq" %g#0, %null : !llvm.ptr
    cf.cond_br %nog, ^err(%enomem : i64), ^decode
  ^decode:
    %odd = arith.andi %rn, %c1 : i64
    %sv = func.call @get(%stages, %odd) : (!llvm.ptr, i64) -> i64
    %stage = llvm.inttoptr %sv : i64 to !llvm.ptr
    %b7 = arith.addi %bps, %c7 : i64
    %nbytes = arith.shrui %b7, %c3 : i64
    %obase0 = arith.muli %done, %ch : i64
    %obase = llvm.getelementptr %g#0[%obase0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    work.parallel_for %c0 to %m grain %c1 {
    ^bb0(%k: i64):
      %o = func.call @get(%offs, %k) : (!llvm.ptr, i64) -> i64
      %pk = func.call @get(%pre, %k) : (!llvm.ptr, i64) -> i64
      %ps = arith.muli %pk, %ch : i64
      %op = llvm.getelementptr %obase[%ps] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %ms = arith.muli %ps, %nbytes : i64
      %mp = llvm.getelementptr %stage[%ms] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k2 = arith.muli %k, %c2 : i64
      %rp = llvm.getelementptr %res[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @fl_frame(%buf, %len, %o, %rate, %bps, %ch, %maxbs, %op, %mp, %rp) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      work.parallel_yield
    }
    // Confirmation in order: frames up to the first that does not end at
    // the next candidate (whose start was confirmed by its predecessor),
    // each decoded without error and of its header's block size.
    %nconf = func.call @fl_confirmed(%offs, %res, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ebad = scf.for %k = %c0 to %nconf step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %r = func.call @get(%res, %k2) : (!llvm.ptr, i64) -> i64
      %k21 = arith.addi %k2, %c1 : i64
      %bs = func.call @get(%res, %k21) : (!llvm.ptr, i64) -> i64
      %wbs = func.call @get(%bsz, %k) : (!llvm.ptr, i64) -> i64
      %good0 = arith.cmpi sgt, %r, %c0 : i64
      %bseq = arith.cmpi eq, %bs, %wbs : i64
      %good = arith.andi %good0, %bseq : i1
      %en = arith.select %good, %e, %ebadmsg : i64
      scf.yield %en : i64
    }
    %bad = arith.cmpi ne, %ebad, %c0 : i64
    cf.cond_br %bad, ^err(%ebad : i64), ^count
  ^count:
    %lastk = arith.subi %nconf, %c1 : i64
    %l2 = arith.muli %lastk, %c2 : i64
    %lr = func.call @get(%res, %l2) : (!llvm.ptr, i64) -> i64
    %lo = func.call @get(%offs, %lastk) : (!llvm.ptr, i64) -> i64
    %npos = arith.addi %lo, %lr : i64
    %samples = scf.for %k = %c0 to %nconf step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %b = func.call @get(%bsz, %k) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %b : i64
      scf.yield %a1 : i64
    }
    %ndone = arith.addi %done, %samples : i64
    // MD5 of this round's samples in its own task, after the previous one.
    %tv = func.call @get(%st, %c5) : (!llvm.ptr, i64) -> i64
    %t = llvm.inttoptr %tv : i64 to !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %has {
      %j = work.join %t
    }
    %mb0 = arith.muli %samples, %ch : i64
    %mb = arith.muli %mb0, %nbytes : i64
    %c3o = arith.muli %odd, %c3 : i64
    %mrec = llvm.getelementptr %mrecs[%c3o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    func.call @set(%mrec, %c1, %sv) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%mrec, %c2, %mb) : (!llvm.ptr, i64, i64) -> ()
    %nt = work.spawn @fl_md5(%mrec) batch
    %ntv = llvm.ptrtoint %nt : !llvm.ptr to i64
    func.call @set(%st, %c5, %ntv) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c2, %npos) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c3, %ndone) : (!llvm.ptr, i64, i64) -> ()
    %rn1 = arith.addi %rn, %c1 : i64
    func.call @set(%st, %c4, %rn1) : (!llvm.ptr, i64, i64) -> ()
    return
  ^err(%e: i64):
    func.call @set(%st, %c6, %e) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Frames of a decoded round that are confirmed: up to and including the
  // first whose end is not the next candidate's start.
  func.func private @fl_confirmed(%offs: !llvm.ptr, %res: !llvm.ptr, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r = scf.while (%k = %c0) : (i64) -> i64 {
      %k1 = arith.addi %k, %c1 : i64
      %inr = arith.cmpi ult, %k1, %m : i64
      %go = scf.if %inr -> (i1) {
        %k2 = arith.muli %k, %c2 : i64
        %n = func.call @get(%res, %k2) : (!llvm.ptr, i64) -> i64
        %o = func.call @get(%offs, %k) : (!llvm.ptr, i64) -> i64
        %e = arith.addi %o, %n : i64
        %on = func.call @get(%offs, %k1) : (!llvm.ptr, i64) -> i64
        %meets = arith.cmpi eq, %e, %on : i64
        scf.yield %meets : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    %n = arith.addi %r, %c1 : i64
    return %n : i64
  }

  // Whole FLAC stream to S16 (flac_decode_all, header API).
  func.func @flac_decode_all(%buf: !llvm.ptr, %len: i64, %fmt: !llvm.ptr, %outp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c26 = arith.constant 26 : i64
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %c65536 = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %ebadmsg = arith.constant -74 : i64
    %z32 = arith.constant 0 : i32
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    // flac_dec_new validates STREAMINFO and the metadata chain.
    %d = func.call @flac_dec_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %nod, ^ret(%einval : i64), ^info
  ^info:
    // STREAMINFO through the decoder's accessor.
    %info = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    func.call @flac_dec_info(%d, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %rate = func.call @get(%info, %c0) : (!llvm.ptr, i64) -> i64
    %ch = func.call @get(%info, %c1) : (!llvm.ptr, i64) -> i64
    %bps = func.call @get(%info, %c2) : (!llvm.ptr, i64) -> i64
    %total = func.call @get(%info, %c3) : (!llvm.ptr, i64) -> i64
    %maxbs = func.call @get(%info, %c4) : (!llvm.ptr, i64) -> i64
    // The first frame follows the metadata chain flac_dec_new walked.
    %pos0 = layout.load %d, @flac_dec::@pos : !llvm.ptr -> i64
    func.call @flac_dec_free(%d) : (!llvm.ptr) -> ()
    %b7 = arith.addi %bps, %c7 : i64
    %nbytes = arith.shrui %b7, %c3 : i64
    // Per round: 64 offsets, block sizes, prefix sums, results; the MD5
    // context, two staging buffers and two task records (rounds alternate).
    %offs = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %bsz = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %pre = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %res = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %msz = layout.size @md5_ctx
    %md5 = llvm.call @alloc(%msz) : (i64) -> !llvm.ptr
    %stmax0 = arith.muli %c64, %maxbs : i64
    %stmax1 = arith.muli %stmax0, %ch : i64
    %stmax = arith.muli %stmax1, %nbytes : i64
    %st0 = llvm.call @alloc(%stmax) : (i64) -> !llvm.ptr
    %st1 = llvm.call @alloc(%stmax) : (i64) -> !llvm.ptr
    %ob0 = arith.muli %c65536, %ch : i64
    %known = arith.cmpi ne, %total, %c0 : i64
    %cap0 = arith.select %known, %total, %c65536 : i64
    %ob1 = arith.muli %cap0, %ch : i64
    %ob = arith.muli %ob1, %c2 : i64
    %out0 = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %a0 = llvm.icmp "eq" %offs, %null : !llvm.ptr
    %a1 = llvm.icmp "eq" %bsz, %null : !llvm.ptr
    %a2 = llvm.icmp "eq" %res, %null : !llvm.ptr
    %a3 = llvm.icmp "eq" %md5, %null : !llvm.ptr
    %a4 = llvm.icmp "eq" %st0, %null : !llvm.ptr
    %a5 = llvm.icmp "eq" %st1, %null : !llvm.ptr
    %a6 = llvm.icmp "eq" %out0, %null : !llvm.ptr
    %a7 = llvm.icmp "eq" %pre, %null : !llvm.ptr
    %o01 = arith.ori %a0, %a1 : i1
    %o23 = arith.ori %a2, %a3 : i1
    %o45 = arith.ori %a4, %a5 : i1
    %o67 = arith.ori %a6, %a7 : i1
    %o03 = arith.ori %o01, %o23 : i1
    %o47 = arith.ori %o45, %o67 : i1
    %oom = arith.ori %o03, %o47 : i1
    %st = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %stages = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %mrecs = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    cf.cond_br %oom, ^nomem, ^start
  ^nomem:
    llvm.call @free(%out0) : (!llvm.ptr) -> ()
    cf.br ^release(%enomem : i64)
  ^start:
    func.call @md5_init(%md5) : (!llvm.ptr) -> ()
    %mdv = llvm.ptrtoint %md5 : !llvm.ptr to i64
    func.call @set(%mrecs, %c0, %mdv) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%mrecs, %c3, %mdv) : (!llvm.ptr, i64, i64) -> ()
    %s0v = llvm.ptrtoint %st0 : !llvm.ptr to i64
    %s1v = llvm.ptrtoint %st1 : !llvm.ptr to i64
    func.call @set(%stages, %c0, %s0v) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%stages, %c1, %s1v) : (!llvm.ptr, i64, i64) -> ()
    %ov = llvm.ptrtoint %out0 : !llvm.ptr to i64
    func.call @set(%st, %c0, %ov) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c1, %cap0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c2, %pos0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c3, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c4, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%st, %c6, %c0) : (!llvm.ptr, i64, i64) -> ()
    // Rounds until the end of the data or the announced total (as
    // flac_dec_read), or an error.
    scf.while : () -> () {
      %pos = func.call @get(%st, %c2) : (!llvm.ptr, i64) -> i64
      %done = func.call @get(%st, %c3) : (!llvm.ptr, i64) -> i64
      %e = func.call @get(%st, %c6) : (!llvm.ptr, i64) -> i64
      %inb = arith.cmpi ult, %pos, %len : i64
      %short = arith.cmpi ult, %done, %total : i64
      %unk = arith.cmpi eq, %total, %c0 : i64
      %want = arith.ori %short, %unk : i1
      %ok = arith.cmpi eq, %e, %c0 : i64
      %g0 = arith.andi %inb, %want : i1
      %go = arith.andi %g0, %ok : i1
      scf.condition(%go)
    } do {
      func.call @fl_round(%buf, %len, %rate, %bps, %ch, %maxbs, %total, %st, %offs, %bsz, %pre, %res, %stages, %mrecs) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    %tv = func.call @get(%st, %c5) : (!llvm.ptr, i64) -> i64
    %t = llvm.inttoptr %tv : i64 to !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %has {
      %j = work.join %t
    }
    %outv = func.call @get(%st, %c0) : (!llvm.ptr, i64) -> i64
    %out = llvm.inttoptr %outv : i64 to !llvm.ptr
    %done = func.call @get(%st, %c3) : (!llvm.ptr, i64) -> i64
    %err = func.call @get(%st, %c6) : (!llvm.ptr, i64) -> i64
    // Totals and the MD5 (STREAMINFO's at byte 26; all zero: none).
    %got = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %zero = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%zero, %z8, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    func.call @md5_final(%md5, %got) : (!llvm.ptr, !llvm.ptr) -> ()
    %wantp = llvm.getelementptr %buf[%c26] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %me = llvm.call @memcmp(%got, %wantp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %mz = llvm.call @memcmp(%zero, %wantp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %mdiff = arith.cmpi ne, %me, %z32 : i32
    %mset = arith.cmpi ne, %mz, %z32 : i32
    %mbad = arith.andi %mdiff, %mset : i1
    %differ = arith.cmpi ne, %done, %total : i64
    %tbad = arith.andi %known, %differ : i1
    %bad = arith.ori %mbad, %tbad : i1
    %e1 = arith.select %bad, %ebadmsg, %c0 : i64
    %failed = arith.cmpi ne, %err, %c0 : i64
    %e2 = arith.select %failed, %err, %e1 : i64
    %ok = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok, ^good, ^drop(%out, %e2 : !llvm.ptr, i64)
  ^good:
    func.call @set(%fmt, %c0, %ch) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%fmt, %c1, %done) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%fmt, %c2, %rate) : (!llvm.ptr, i64, i64) -> ()
    llvm.store %out, %outp : !llvm.ptr, !llvm.ptr
    cf.br ^release(%c0 : i64)
  ^drop(%xo: !llvm.ptr, %xe: i64):
    llvm.call @free(%xo) : (!llvm.ptr) -> ()
    cf.br ^release(%xe : i64)
  ^release(%rs: i64):
    llvm.call @free(%offs) : (!llvm.ptr) -> ()
    llvm.call @free(%bsz) : (!llvm.ptr) -> ()
    llvm.call @free(%pre) : (!llvm.ptr) -> ()
    llvm.call @free(%res) : (!llvm.ptr) -> ()
    llvm.call @free(%md5) : (!llvm.ptr) -> ()
    llvm.call @free(%st0) : (!llvm.ptr) -> ()
    llvm.call @free(%st1) : (!llvm.ptr) -> ()
    cf.br ^ret(%rs : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

}
