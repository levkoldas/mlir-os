// r0mv: the system's local media container (spec 18.3: "store frame
// indexes and timing directly, with chunk boundaries aligned to useful
// seek/decode units").  A file is a fixed header, the codec's private
// bytes, the complete frame index, then the coded units; every number is
// little-endian.
//
//   header (96 bytes)
//     0 "R0MV"   4 u16 version 1   6 u16 header bytes (96)
//     8 u32 codec: 1 Motion JPEG (one JPEG image per unit; DHT may be
//       omitted, meaning the T.81 K.3 tables, as in AVI), 2 GIF (one
//       animation unit per frame as gif_anim_decode takes it; the private
//       bytes are the GIF header, logical screen descriptor and global
//       colour table), 3 MPEG-1 video (ISO/IEC 11172-2: one unit per coded
//       picture in coding order, from its picture start code up to the
//       next one; the private bytes are the elementary stream before the
//       first picture, so private bytes + units = the stream, which
//       m1v_new decodes; pts = coded index * picture period, flags from
//       picture_coding_type: I key + reference, P reference, B droppable,
//       D key + droppable)
//     12 u32 width   16 u32 height   20 u32 video frames
//     24 u32 audio chunks   28 u32 audio rate   32 u16 channels
//     34 u16 bits (8 unsigned / 16 signed PCM)   36 i32 loop count
//     40 u32 private bytes   44 u32 index entry bytes (32)
//     48 u64 private offset   56 u64 index offset   64 u64 data offset
//     72 u64 duration ns   80 u64 file bytes   88 u64 0
//   index: video frames, then audio chunks, 32 bytes each
//     0 u64 unit offset   8 u64 pts ns   16 u32 bytes
//     20 u32 key: the frame decoding starts from to show this one
//     24 u32 flags: 1 key (decodes from nothing), 2 reference (later frames
//       depend on it), 4 droppable (none does: its decode may be skipped)
//     28 u32 0
//   units: in presentation order, video and audio merged by pts; a unit
//     of at most 64 KiB never crosses a 64 KiB boundary and a larger one
//     starts on one (zero padding between), so reading any unit touches
//     the fewest store chunks (store objects are 64 KiB compressed chunks,
//     store/object.mlir) and no other unit's bytes.
// With the index up front, a player finds any frame's bytes, timing and
// decode start in O(1) (seeking by time is a binary search over pts, and
// dropping needs only the flags) without touching the data, unlike AVI
// (idx1 at the end, or no index), GIF (no index at all) or an MPEG-1
// stream (start-code scan).  Choice for GIF: the frames stay the GIF's own
// LZW-coded units (byte-exact, about 4-10x smaller than RGBA and decoded
// by the same code) rather than re-encoded or raw frames; they depend on
// the canvas, so they carry the reference flag and key frames mark where
// decoding may start (gif_anim_new's rule).  Motion JPEG frames are all
// key and droppable.
//
//   r0mv_open(src, trk) -> 0 | -EINVAL | -ENOMEM | read error: reads the
//       header, private bytes and index of the source (msrc_read,
//       media/player.mlir) into the zeroed track trk (@vtrack, freed with
//       video_track_free).  Validates magic, version, sizes, every unit
//       inside the file, nondecreasing video pts and key references.
//       O(frames) time and memory, 3 reads.
//   r0mv_write(trk, src, st, shard) -> object id | -errno: writes trk (its
//       units read from src) as a new r0mv object in shard of store st:
//       header, private bytes and index with one obj_create, then the
//       units in groups of consecutive units (up to R0MV_GROUP bytes, the
//       units of one 64 KiB store chunk always in one group), each read
//       into one buffer at its aligned offset and written with one
//       obj_write, the groups as a blocking parallel loop (copy_units);
//       the object is deleted again on failure.  O(frames + bytes) work,
//       O(bytes / P + R0MV_GROUP) span.
// Layout: the track (@vtrack, @vframe) in guest/layout/player.mlir.
module {
  llvm.mlir.global internal constant @r0mv_magic("R0MV")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  func.func private @le16_ld(!llvm.ptr) -> i64
  func.func private @le32_ld(!llvm.ptr) -> i64
  func.func private @le64_ld(!llvm.ptr) -> i64
  func.func private @msrc_read(!llvm.ptr, i64, !llvm.ptr, i64) -> i64

  func.func private @at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }
  func.func private @u16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = func.call @at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = func.call @le16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @u32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = func.call @at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = func.call @le32_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @u64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = func.call @at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = func.call @le64_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @w16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = func.call @at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %q {alignment = 1 : i64} : i16, !llvm.ptr
    return
  }
  func.func private @w32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = func.call @at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }
  func.func private @w64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = func.call @at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %v, %q {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @vf(%base: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @vframe
    %o = arith.muli %i, %sz : i64
    %e = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  // Exactly n bytes at off into buf: 0 or the error (-EIO when short).
  func.func private @read(%src: !llvm.ptr, %off: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %r = func.call @msrc_read(%src, %off, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %r, %n : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %e = arith.select %neg, %r, %eio : i64
    %v = arith.select %full, %c0, %e : i64
    return %v : i64
  }

  //===-- reader --------------------------------------------------------===//

  // Index entry e (32 bytes) into frame record f; whether it lies in the
  // file.
  func.func private @entry(%e: !llvm.ptr, %f: !llvm.ptr, %fsize: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %off = func.call @u64(%e, %c0) : (!llvm.ptr, i64) -> i64
    %pts = func.call @u64(%e, %c8) : (!llvm.ptr, i64) -> i64
    %sz = func.call @u32(%e, %c16) : (!llvm.ptr, i64) -> i64
    %key = func.call @u32(%e, %c20) : (!llvm.ptr, i64) -> i64
    %fl = func.call @u32(%e, %c24) : (!llvm.ptr, i64) -> i64
    layout.store %off, %f, @vframe::@off : i64, !llvm.ptr
    layout.store %sz, %f, @vframe::@size : i64, !llvm.ptr
    layout.store %pts, %f, @vframe::@pts : i64, !llvm.ptr
    layout.store %key, %f, @vframe::@key : i64, !llvm.ptr
    layout.store %fl, %f, @vframe::@flags : i64, !llvm.ptr
    %end = arith.addi %off, %sz : i64
    %nowrap = arith.cmpi uge, %end, %off : i64
    %inside = arith.cmpi ule, %end, %fsize : i64
    %ok = arith.andi %nowrap, %inside : i1
    return %ok : i1
  }

  func.func @r0mv_open(%src: !llvm.ptr, %trk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c36 = arith.constant 36 : i64
    %c40 = arith.constant 40 : i64
    %c44 = arith.constant 44 : i64
    %c48 = arith.constant 48 : i64
    %c56 = arith.constant 56 : i64
    %c72 = arith.constant 72 : i64
    %c80 = arith.constant 80 : i64
    %c96 = arith.constant 96 : i64
    %maxn = arith.constant 16777216 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fsize = layout.load %src, @msrc::@size : !llvm.ptr -> i64
    %h = llvm.alloca %c96 x i8 : (i64) -> !llvm.ptr
    %big = arith.cmpi uge, %fsize, %c96 : i64
    cf.cond_br %big, ^head, ^ret(%einval : i64)
  ^head:
    %rh = func.call @read(%src, %c0, %h, %c96) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rhok = arith.cmpi eq, %rh, %c0 : i64
    cf.cond_br %rhok, ^check, ^ret(%rh : i64)
  ^check:
    %mg = llvm.mlir.addressof @r0mv_magic : !llvm.ptr
    %mc = llvm.call @memcmp(%h, %mg, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %magic = arith.cmpi eq, %mc, %z32 : i32
    %ver = func.call @u16(%h, %c4) : (!llvm.ptr, i64) -> i64
    %hb = func.call @u16(%h, %c6) : (!llvm.ptr, i64) -> i64
    %codec = func.call @u32(%h, %c8) : (!llvm.ptr, i64) -> i64
    %w = func.call @u32(%h, %c12) : (!llvm.ptr, i64) -> i64
    %ht = func.call @u32(%h, %c16) : (!llvm.ptr, i64) -> i64
    %n = func.call @u32(%h, %c20) : (!llvm.ptr, i64) -> i64
    %an = func.call @u32(%h, %c24) : (!llvm.ptr, i64) -> i64
    %ar = func.call @u32(%h, %c28) : (!llvm.ptr, i64) -> i64
    %ach = func.call @u16(%h, %c32) : (!llvm.ptr, i64) -> i64
    %abits = func.call @u16(%h, %c34) : (!llvm.ptr, i64) -> i64
    %loopu = func.call @u32(%h, %c36) : (!llvm.ptr, i64) -> i64
    %loop32 = arith.trunci %loopu : i64 to i32
    %loop = arith.extsi %loop32 : i32 to i64
    %plen = func.call @u32(%h, %c40) : (!llvm.ptr, i64) -> i64
    %esz = func.call @u32(%h, %c44) : (!llvm.ptr, i64) -> i64
    %poff = func.call @u64(%h, %c48) : (!llvm.ptr, i64) -> i64
    %ioff = func.call @u64(%h, %c56) : (!llvm.ptr, i64) -> i64
    %dur = func.call @u64(%h, %c72) : (!llvm.ptr, i64) -> i64
    %flen = func.call @u64(%h, %c80) : (!llvm.ptr, i64) -> i64
    %v1 = arith.cmpi eq, %ver, %c1 : i64
    %hok = arith.cmpi uge, %hb, %c96 : i64
    %k1 = arith.cmpi eq, %codec, %c1 : i64
    %k2 = arith.cmpi eq, %codec, %c2 : i64
    %k3 = arith.cmpi eq, %codec, %c3 : i64
    %k12 = arith.ori %k1, %k2 : i1
    %kok = arith.ori %k12, %k3 : i1
    %wok = arith.cmpi ugt, %w, %c0 : i64
    %htok = arith.cmpi ugt, %ht, %c0 : i64
    %nok0 = arith.cmpi ugt, %n, %c0 : i64
    %nok1 = arith.cmpi ule, %n, %maxn : i64
    %aok = arith.cmpi ule, %an, %maxn : i64
    %e32 = arith.cmpi eq, %esz, %c32 : i64
    %fl = arith.cmpi ule, %flen, %fsize : i64
    %pend = arith.addi %poff, %plen : i64
    %pin = arith.cmpi ule, %pend, %flen : i64
    %tot = arith.addi %n, %an : i64
    %ib = arith.muli %tot, %c32 : i64
    %iend = arith.addi %ioff, %ib : i64
    %iin = arith.cmpi ule, %iend, %flen : i64
    %a0 = arith.andi %magic, %v1 : i1
    %a1 = arith.andi %hok, %kok : i1
    %a2 = arith.andi %wok, %htok : i1
    %a3 = arith.andi %nok0, %nok1 : i1
    %a4 = arith.andi %aok, %e32 : i1
    %a5 = arith.andi %fl, %pin : i1
    %b0 = arith.andi %a0, %a1 : i1
    %b1 = arith.andi %a2, %a3 : i1
    %b2 = arith.andi %a4, %a5 : i1
    %b3 = arith.andi %b0, %b1 : i1
    %b4 = arith.andi %b2, %iin : i1
    %good = arith.andi %b3, %b4 : i1
    cf.cond_br %good, ^alloc, ^ret(%einval : i64)
  ^alloc:
    %fsz = layout.size @vframe
    %vb = arith.muli %n, %fsz : i64
    %frames = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %an1 = arith.maxui %an, %c1 : i64
    %ab = arith.muli %an1, %fsz : i64
    %audio = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %pl1 = arith.maxui %plen, %c1 : i64
    %priv = llvm.call @alloc(%pl1) : (i64) -> !llvm.ptr
    %idx = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    // The track owns frames, audio and priv from here (video_track_free).
    layout.store %frames, %trk, @vtrack::@frames : !llvm.ptr, !llvm.ptr
    layout.store %audio, %trk, @vtrack::@audio : !llvm.ptr, !llvm.ptr
    layout.store %priv, %trk, @vtrack::@priv : !llvm.ptr, !llvm.ptr
    %e1 = llvm.icmp "eq" %frames, %null : !llvm.ptr
    %e2 = llvm.icmp "eq" %audio, %null : !llvm.ptr
    %e3 = llvm.icmp "eq" %priv, %null : !llvm.ptr
    %e4 = llvm.icmp "eq" %idx, %null : !llvm.ptr
    %e12 = arith.ori %e1, %e2 : i1
    %e34 = arith.ori %e3, %e4 : i1
    %oom = arith.ori %e12, %e34 : i1
    cf.cond_br %oom, ^done(%enomem : i64), ^rpriv
  ^rpriv:
    %rp = func.call @read(%src, %poff, %priv, %plen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ri = func.call @read(%src, %ioff, %idx, %ib) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rbad = arith.ori %rp, %ri : i64
    %rok = arith.cmpi eq, %rbad, %c0 : i64
    %rerr = arith.cmpi ne, %rp, %c0 : i64
    %re = arith.select %rerr, %rp, %ri : i64
    cf.cond_br %rok, ^index, ^done(%re : i64)
  ^index:
    // Video entries: inside the file, pts nondecreasing, key <= i and a
    // key frame; the largest unit.
    %t = arith.constant true
    %vres:3 = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %t, %prev = %c0, %mx = %c0) -> (i1, i64, i64) : i64 {
      %eo = arith.muli %i, %c32 : i64
      %e = func.call @at(%idx, %eo) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = func.call @vf(%frames, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %in = func.call @entry(%e, %f, %flen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %pts = layout.load %f, @vframe::@pts : !llvm.ptr -> i64
      %key = layout.load %f, @vframe::@key : !llvm.ptr -> i64
      %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
      %mono = arith.cmpi uge, %pts, %prev : i64
      %kle = arith.cmpi ule, %key, %i : i64
      %kf = scf.if %kle -> (i1) {
        %ko = arith.muli %key, %c32 : i64
        %kidx = func.call @at(%idx, %ko) : (!llvm.ptr, i64) -> !llvm.ptr
        %kfl = func.call @u32(%kidx, %c24) : (!llvm.ptr, i64) -> i64
        %kb = arith.andi %kfl, %c1 : i64
        %isk = arith.cmpi ne, %kb, %c0 : i64
        scf.yield %isk : i1
      } else {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      }
      %g0 = arith.andi %in, %mono : i1
      %g1 = arith.andi %g0, %kf : i1
      %g = arith.andi %ok, %g1 : i1
      %m = arith.maxui %mx, %sz : i64
      scf.yield %g, %pts, %m : i1, i64, i64
    }
    %ares:2 = scf.for %j = %c0 to %an step %c1 iter_args(%ok = %t, %mx = %c0) -> (i1, i64) : i64 {
      %k = arith.addi %n, %j : i64
      %eo = arith.muli %k, %c32 : i64
      %e = func.call @at(%idx, %eo) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = func.call @vf(%audio, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %in = func.call @entry(%e, %f, %flen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
      %g = arith.andi %ok, %in : i1
      %m = arith.maxui %mx, %sz : i64
      scf.yield %g, %m : i1, i64
    }
    %valid = arith.andi %vres#0, %ares#0 : i1
    // Audio must be 8- or 16-bit PCM with channels and a rate.
    %noaud = arith.cmpi eq, %an, %c0 : i64
    %b8 = arith.cmpi eq, %abits, %c8 : i64
    %b16 = arith.cmpi eq, %abits, %c16 : i64
    %bok = arith.ori %b8, %b16 : i1
    %chok = arith.cmpi ugt, %ach, %c0 : i64
    %rok2 = arith.cmpi ugt, %ar, %c0 : i64
    %af0 = arith.andi %bok, %chok : i1
    %af = arith.andi %af0, %rok2 : i1
    %aud = arith.ori %noaud, %af : i1
    %all = arith.andi %valid, %aud : i1
    cf.cond_br %all, ^fill, ^done(%einval : i64)
  ^fill:
    %r0mv = arith.constant 3 : i64
    layout.store %r0mv, %trk, @vtrack::@container : i64, !llvm.ptr
    layout.store %codec, %trk, @vtrack::@codec : i64, !llvm.ptr
    layout.store %w, %trk, @vtrack::@w : i64, !llvm.ptr
    layout.store %ht, %trk, @vtrack::@h : i64, !llvm.ptr
    layout.store %n, %trk, @vtrack::@n : i64, !llvm.ptr
    layout.store %loop, %trk, @vtrack::@loop : i64, !llvm.ptr
    layout.store %dur, %trk, @vtrack::@duration : i64, !llvm.ptr
    layout.store %vres#2, %trk, @vtrack::@max_unit : i64, !llvm.ptr
    layout.store %plen, %trk, @vtrack::@priv_len : i64, !llvm.ptr
    layout.store %an, %trk, @vtrack::@an : i64, !llvm.ptr
    layout.store %ar, %trk, @vtrack::@arate : i64, !llvm.ptr
    layout.store %ach, %trk, @vtrack::@ach : i64, !llvm.ptr
    layout.store %abits, %trk, @vtrack::@abits : i64, !llvm.ptr
    layout.store %ares#1, %trk, @vtrack::@max_achunk : i64, !llvm.ptr
    cf.br ^done(%c0 : i64)
  ^done(%x: i64):
    %inull = llvm.icmp "eq" %idx, %null : !llvm.ptr
    scf.if %inull {
    } else {
      llvm.call @free(%idx) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%x : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- writer --------------------------------------------------------===//

  // Next unit position at or after pos for an s-byte unit (64 KiB rule).
  func.func private @place(%pos: i64, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %chunk = arith.constant 65536 : i64
    %mask = arith.constant 65535 : i64
    %in = arith.andi %pos, %mask : i64
    %next0 = arith.subi %pos, %in : i64
    %next = arith.addi %next0, %chunk : i64
    %mid = arith.cmpi ne, %in, %c0 : i64
    %small = arith.cmpi ule, %s, %chunk : i64
    %end = arith.addi %in, %s : i64
    %cross = arith.cmpi ugt, %end, %chunk : i64
    %move0 = arith.andi %small, %cross : i1
    %notsmall = arith.cmpi ugt, %s, %chunk : i64
    %move1 = arith.andi %notsmall, %mid : i1
    %move = arith.ori %move0, %move1 : i1
    %r = arith.select %move, %next, %pos : i64
    return %r : i64
  }

  // Writes index entry k (32 bytes at idx) for frame record f placed at off.
  func.func private @put_entry(%idx: !llvm.ptr, %k: i64, %f: !llvm.ptr, %off: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %eo = arith.muli %k, %c32 : i64
    %e = func.call @at(%idx, %eo) : (!llvm.ptr, i64) -> !llvm.ptr
    %pts = layout.load %f, @vframe::@pts : !llvm.ptr -> i64
    %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
    %key = layout.load %f, @vframe::@key : !llvm.ptr -> i64
    %fl = layout.load %f, @vframe::@flags : !llvm.ptr -> i64
    func.call @w64(%e, %c0, %off) : (!llvm.ptr, i64, i64) -> ()
    func.call @w64(%e, %c8, %pts) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%e, %c16, %sz) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%e, %c20, %key) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%e, %c24, %fl) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%e, %c28, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Walks the units in presentation order (video before audio at equal
  // pts) and places them from offset data, writing their index entries
  // into idx and their entry numbers in that order into ord (i64 each);
  // returns the file size.
  func.func private @place_units(%trk: !llvm.ptr, %data: i64, %idx: !llvm.ptr, %ord: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %trk, @vtrack::@n : !llvm.ptr -> i64
    %an = layout.load %trk, @vtrack::@an : !llvm.ptr -> i64
    %frames = layout.load %trk, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %audio = layout.load %trk, @vtrack::@audio : !llvm.ptr -> !llvm.ptr
    %total = arith.addi %n, %an : i64
    %true_c = arith.constant true
    %s:4 = scf.while (%vi = %c0, %ai = %c0, %pos = %data, %err = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %done = arith.addi %vi, %ai : i64
      %more = arith.cmpi ult, %done, %total : i64
      %clean = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %clean : i1
      scf.condition(%go) %vi, %ai, %pos, %err : i64, i64, i64, i64
    } do {
    ^bb0(%vi: i64, %ai: i64, %pos: i64, %err: i64):
      %vleft = arith.cmpi ult, %vi, %n : i64
      %aleft = arith.cmpi ult, %ai, %an : i64
      %vf = func.call @vf(%frames, %vi) : (!llvm.ptr, i64) -> !llvm.ptr
      %af = func.call @vf(%audio, %ai) : (!llvm.ptr, i64) -> !llvm.ptr
      // Video next unless only audio is left or audio comes first.
      %vpts = scf.if %vleft -> (i64) {
        %p = layout.load %vf, @vframe::@pts : !llvm.ptr -> i64
        scf.yield %p : i64
      } else {
        scf.yield %c0 : i64
      }
      %apts = scf.if %aleft -> (i64) {
        %p = layout.load %af, @vframe::@pts : !llvm.ptr -> i64
        scf.yield %p : i64
      } else {
        scf.yield %c0 : i64
      }
      %aearly = arith.cmpi ult, %apts, %vpts : i64
      %abefore = arith.andi %aleft, %aearly : i1
      %novideo = arith.xori %vleft, %true_c : i1
      %pick_a = arith.ori %novideo, %abefore : i1
      %f = arith.select %pick_a, %af, %vf : !llvm.ptr
      %k0 = arith.addi %n, %ai : i64
      %k = arith.select %pick_a, %k0, %vi : i64
      %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
      %at = func.call @place(%pos, %sz) : (i64, i64) -> i64
      func.call @put_entry(%idx, %k, %f, %at) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %done = arith.addi %vi, %ai : i64
      %op = llvm.getelementptr %ord[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k, %op : i64, !llvm.ptr
      %np = arith.addi %at, %sz : i64
      %va = arith.select %pick_a, %c1, %c0 : i64
      %vv = arith.subi %c1, %va : i64
      %vi1 = arith.addi %vi, %vv : i64
      %ai1 = arith.addi %ai, %va : i64
      scf.yield %vi1, %ai1, %np, %err : i64, i64, i64, i64
    }
    return %s#2 : i64
  }

  // Copies the units into object id: consecutive units (presentation
  // order, ord[0, total) index entries of idx) form groups of up to
  // R0MV_GROUP bytes of the file, never splitting the units of one 64 KiB
  // chunk; each group's units are read into one buffer at their file
  // offsets (zero between them) and written with one obj_write, the groups
  // as a blocking parallel loop (reads and writes in flight at once,
  // sched/pfor.mlir); groups touch disjoint store chunks.  0 or the first
  // error in group order.  O(total + bytes) work.
  func.func private @copy_units(%trk: !llvm.ptr, %idx: !llvm.ptr, %ord: !llvm.ptr, %total: i64, %src: !llvm.ptr, %st: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gmax = layout.constant @R0MV_GROUP
    %m64k = arith.constant -65536 : i64
    %t1 = arith.addi %total, %c1 : i64
    %gb = arith.muli %t1, %c8 : i64
    %gs = llvm.call @alloc(%gb) : (i64) -> !llvm.ptr
    %es = llvm.call @alloc_zeroed(%gb) : (i64) -> !llvm.ptr
    %bad1 = llvm.icmp "eq" %gs, %null : !llvm.ptr
    %bad2 = llvm.icmp "eq" %es, %null : !llvm.ptr
    %bad = arith.ori %bad1, %bad2 : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %enomem : i64
    } else {
      // Group starts (positions in ord), gs[ng] = total.
      %ng = scf.for %p = %c0 to %total step %c1 iter_args(%g = %c0) -> (i64) : i64 {
        %first = arith.cmpi eq, %p, %c0 : i64
        %new = scf.if %first -> (i1) {
          %t = arith.constant true
          scf.yield %t : i1
        } else {
          %gi = arith.subi %g, %c1 : i64
          %sp = llvm.getelementptr %gs[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %sp0 = llvm.load %sp : !llvm.ptr -> i64
          %a0:2 = func.call @unit_at(%idx, %ord, %sp0) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
          %pm1 = arith.subi %p, %c1 : i64
          %ap:2 = func.call @unit_at(%idx, %ord, %pm1) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
          %ac:2 = func.call @unit_at(%idx, %ord, %p) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
          %end = arith.addi %ac#0, %ac#1 : i64
          %span = arith.subi %end, %a0#0 : i64
          %over = arith.cmpi ugt, %span, %gmax : i64
          // The previous unit's last chunk and this unit's first.
          %pe0 = arith.addi %ap#0, %ap#1 : i64
          %pe1 = arith.subi %pe0, %c1 : i64
          %pc = arith.andi %pe1, %m64k : i64
          %cc = arith.andi %ac#0, %m64k : i64
          %apart = arith.cmpi ne, %pc, %cc : i64
          %cut = arith.andi %over, %apart : i1
          scf.yield %cut : i1
        }
        %g2 = scf.if %new -> (i64) {
          %sp = llvm.getelementptr %gs[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %p, %sp : i64, !llvm.ptr
          %g1 = arith.addi %g, %c1 : i64
          scf.yield %g1 : i64
        } else {
          scf.yield %g : i64
        }
        scf.yield %g2 : i64
      }
      %endp = llvm.getelementptr %gs[%ng] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %total, %endp : i64, !llvm.ptr
      work.parallel_for %c0 to %ng grain %c1 class io blocking {
      ^bb0(%g: i64):
        %e = func.call @copy_group(%trk, %idx, %ord, %gs, %g, %src, %st, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %ep = llvm.getelementptr %es[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %e, %ep : i64, !llvm.ptr
        work.parallel_yield
      }
      %first = scf.for %g = %c0 to %ng step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %ep = llvm.getelementptr %es[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %ep : !llvm.ptr -> i64
        %none = arith.cmpi eq, %err, %c0 : i64
        %v = arith.select %none, %e, %err : i64
        scf.yield %v : i64
      }
      scf.yield %first : i64
    }
    %gn = llvm.icmp "ne" %gs, %null : !llvm.ptr
    scf.if %gn {
      llvm.call @free(%gs) : (!llvm.ptr) -> ()
    }
    %en = llvm.icmp "ne" %es, %null : !llvm.ptr
    scf.if %en {
      llvm.call @free(%es) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }
  // (file offset, bytes) of the unit at presentation position p.
  func.func private @unit_at(%idx: !llvm.ptr, %ord: !llvm.ptr, %p: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %op = llvm.getelementptr %ord[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k = llvm.load %op : !llvm.ptr -> i64
    %eo = arith.muli %k, %c32 : i64
    %e = func.call @at(%idx, %eo) : (!llvm.ptr, i64) -> !llvm.ptr
    %off = func.call @u64(%e, %c0) : (!llvm.ptr, i64) -> i64
    %sz = func.call @u32(%e, %c16) : (!llvm.ptr, i64) -> i64
    return %off, %sz : i64, i64
  }
  // The track's frame record of index entry k (video, then audio).
  func.func private @rec_of(%trk: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %n = layout.load %trk, @vtrack::@n : !llvm.ptr -> i64
    %frames = layout.load %trk, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %audio = layout.load %trk, @vtrack::@audio : !llvm.ptr -> !llvm.ptr
    %isv = arith.cmpi ult, %k, %n : i64
    %ka = arith.subi %k, %n : i64
    %base = arith.select %isv, %frames, %audio : !llvm.ptr
    %i = arith.select %isv, %k, %ka : i64
    %f = func.call @vf(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    return %f : !llvm.ptr
  }
  // Group g of copy_units: 0 | -errno.
  func.func private @copy_group(%trk: !llvm.ptr, %idx: !llvm.ptr, %ord: !llvm.ptr, %gs: !llvm.ptr, %g: i64, %src: !llvm.ptr, %st: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = llvm.getelementptr %gs[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p0 = llvm.load %sp : !llvm.ptr -> i64
    %g1 = arith.addi %g, %c1 : i64
    %sp1 = llvm.getelementptr %gs[%g1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.load %sp1 : !llvm.ptr -> i64
    %pl = arith.subi %p1, %c1 : i64
    %a0:2 = func.call @unit_at(%idx, %ord, %p0) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %al:2 = func.call @unit_at(%idx, %ord, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %end = arith.addi %al#0, %al#1 : i64
    %span = arith.subi %end, %a0#0 : i64
    %buf = llvm.call @alloc_zeroed(%span) : (i64) -> !llvm.ptr
    %nob = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %nob -> (i64) {
      scf.yield %enomem : i64
    } else {
      %own = layout.load %trk, @vtrack::@stream : !llvm.ptr -> !llvm.ptr
      %inmem = llvm.icmp "ne" %own, %null : !llvm.ptr
      %re = scf.for %p = %p0 to %p1 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %ok = arith.cmpi eq, %err, %c0 : i64
        %e2 = scf.if %ok -> (i64) {
          %op = llvm.getelementptr %ord[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %k = llvm.load %op : !llvm.ptr -> i64
          %f = func.call @rec_of(%trk, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %a:2 = func.call @unit_at(%idx, %ord, %p) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
          %off = layout.load %f, @vframe::@off : !llvm.ptr -> i64
          %rel = arith.subi %a#0, %a0#0 : i64
          %dst = func.call @at(%buf, %rel) : (!llvm.ptr, i64) -> !llvm.ptr
          // Units in the track's own stream (MPEG-1 opened from a file) or
          // in the source.
          %rr = scf.if %inmem -> (i64) {
            %from = func.call @at(%own, %off) : (!llvm.ptr, i64) -> !llvm.ptr
            %m = llvm.call @memcpy(%dst, %from, %a#1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            scf.yield %c0 : i64
          } else {
            %v = func.call @read(%src, %off, %dst, %a#1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            scf.yield %v : i64
          }
          scf.yield %rr : i64
        } else {
          scf.yield %err : i64
        }
        scf.yield %e2 : i64
      }
      %rok = arith.cmpi eq, %re, %c0 : i64
      %we = scf.if %rok -> (i64) {
        %w = llvm.call @obj_write(%st, %id, %a0#0, %buf, %span) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %wneg = arith.cmpi slt, %w, %c0 : i64
        %v = arith.select %wneg, %w, %c0 : i64
        scf.yield %v : i64
      } else {
        scf.yield %re : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %we : i64
    }
    return %r : i64
  }

  func.func @r0mv_write(%trk: !llvm.ptr, %src: !llvm.ptr, %st: !llvm.ptr, %shard: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c36 = arith.constant 36 : i64
    %c40 = arith.constant 40 : i64
    %c44 = arith.constant 44 : i64
    %c48 = arith.constant 48 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %c80 = arith.constant 80 : i64
    %c88 = arith.constant 88 : i64
    %c96 = arith.constant 96 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %trk, @vtrack::@n : !llvm.ptr -> i64
    %an = layout.load %trk, @vtrack::@an : !llvm.ptr -> i64
    %plen = layout.load %trk, @vtrack::@priv_len : !llvm.ptr -> i64
    %tot = arith.addi %n, %an : i64
    %ib = arith.muli %tot, %c32 : i64
    %pe = arith.addi %c96, %plen : i64
    %pe7 = arith.addi %pe, %c7 : i64
    %m8 = arith.constant -8 : i64
    %ioff = arith.andi %pe7, %m8 : i64
    %data = arith.addi %ioff, %ib : i64
    %hdr = llvm.call @alloc_zeroed(%data) : (i64) -> !llvm.ptr
    %ob0 = arith.muli %tot, %c8 : i64
    %ob = arith.maxui %ob0, %c8 : i64
    %buf = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %h0 = llvm.icmp "eq" %hdr, %null : !llvm.ptr
    %b0 = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %oom = arith.ori %h0, %b0 : i1
    cf.cond_br %oom, ^done(%enomem : i64), ^build
  ^build:
    %idx = func.call @at(%hdr, %ioff) : (!llvm.ptr, i64) -> !llvm.ptr
    %c0p = llvm.mlir.zero : !llvm.ptr
    %fsize = func.call @place_units(%trk, %data, %idx, %buf) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %mg = llvm.mlir.addressof @r0mv_magic : !llvm.ptr
    %mc = llvm.call @memcpy(%hdr, %mg, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %codec = layout.load %trk, @vtrack::@codec : !llvm.ptr -> i64
    %w = layout.load %trk, @vtrack::@w : !llvm.ptr -> i64
    %h = layout.load %trk, @vtrack::@h : !llvm.ptr -> i64
    %ar = layout.load %trk, @vtrack::@arate : !llvm.ptr -> i64
    %ach = layout.load %trk, @vtrack::@ach : !llvm.ptr -> i64
    %abits = layout.load %trk, @vtrack::@abits : !llvm.ptr -> i64
    %loop = layout.load %trk, @vtrack::@loop : !llvm.ptr -> i64
    %dur = layout.load %trk, @vtrack::@duration : !llvm.ptr -> i64
    func.call @w16(%hdr, %c4, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @w16(%hdr, %c6, %c96) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c8, %codec) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c12, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c16, %h) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c20, %n) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c24, %an) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c28, %ar) : (!llvm.ptr, i64, i64) -> ()
    func.call @w16(%hdr, %c32, %ach) : (!llvm.ptr, i64, i64) -> ()
    func.call @w16(%hdr, %c34, %abits) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c36, %loop) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c40, %plen) : (!llvm.ptr, i64, i64) -> ()
    func.call @w32(%hdr, %c44, %c32) : (!llvm.ptr, i64, i64) -> ()
    func.call @w64(%hdr, %c48, %c96) : (!llvm.ptr, i64, i64) -> ()
    func.call @w64(%hdr, %c56, %ioff) : (!llvm.ptr, i64, i64) -> ()
    func.call @w64(%hdr, %c64, %data) : (!llvm.ptr, i64, i64) -> ()
    func.call @w64(%hdr, %c72, %dur) : (!llvm.ptr, i64, i64) -> ()
    func.call @w64(%hdr, %c80, %fsize) : (!llvm.ptr, i64, i64) -> ()
    func.call @w64(%hdr, %c88, %c0) : (!llvm.ptr, i64, i64) -> ()
    %priv = layout.load %trk, @vtrack::@priv : !llvm.ptr -> !llvm.ptr
    %pdst = func.call @at(%hdr, %c96) : (!llvm.ptr, i64) -> !llvm.ptr
    %hasp = arith.cmpi ugt, %plen, %c0 : i64
    scf.if %hasp {
      %m = llvm.call @memcpy(%pdst, %priv, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %id = llvm.call @obj_create(%st, %shard, %hdr, %data) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %idok = arith.cmpi sge, %id, %c0 : i64
    cf.cond_br %idok, ^copy, ^done(%id : i64)
  ^copy:
    %rc = func.call @copy_units(%trk, %idx, %buf, %tot, %src, %st, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %cok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %cok, ^done(%id : i64), ^undo(%rc : i64)
  ^undo(%e: i64):
    %d = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
    cf.br ^done(%e : i64)
  ^done(%r: i64):
    %hn = llvm.icmp "eq" %hdr, %null : !llvm.ptr
    scf.if %hn {
    } else {
      llvm.call @free(%hdr) : (!llvm.ptr) -> ()
    }
    %bn = llvm.icmp "eq" %buf, %null : !llvm.ptr
    scf.if %bn {
    } else {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }
}
