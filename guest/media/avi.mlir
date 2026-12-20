// AVI demuxer: RIFF AVI 1.0 (Microsoft "AVI RIFF File Reference": RIFF
// 'AVI ' with LIST 'hdrl' {avih, LIST 'strl' {strh, strf, ...} per
// stream}, LIST 'movi' {stream chunks 'NNdc'/'NNdb'/'NNwb', optionally
// grouped in LIST 'rec '} and the idx1 index), with Motion JPEG video and
// optional PCM audio, read through a media source (msrc_read,
// media/player.mlir) so only the headers, the index and the chunks a
// player asks for are read.
//
// Open: the top-level chunks of the first RIFF are walked through a
// 64 KiB read window (OpenDML RIFF 'AVIX' extensions after it are not
// read); JUNK, LIST 'INFO', LIST 'odml' and unknown chunks are skipped.
// hdrl is read whole; the first 'vids' stream must be MJPG (strh
// fccHandler or BITMAPINFOHEADER biCompression) and gives the frame size
// and timing (strh dwScale / dwRate seconds per frame); the first 'auds'
// stream with a WAVEFORMATEX wFormatTag 1 (PCM) of 8 or 16 bits becomes
// the audio stream.  The chunk index comes from idx1 when present: its
// offsets are relative to the 'movi' fourcc (the common case) or absolute,
// decided by checking which one finds the first indexed chunk's id there
// (as libavformat does).  Without idx1 the movi list is scanned chunk by
// chunk (descending into LIST 'rec ', skipping JUNK) through the window.
// Video chunks of size 0 ("drop" frames: the previous picture stays) are
// counted for timing but not listed.  O(header + index) reads and time,
// or O(movi / 64 KiB) reads when scanning; O(chunks) memory.
//
// Motion JPEG (OpenDML "Motion JPEG" AVI format): a frame may omit DHT and
// then uses the default tables of ITU-T T.81 Annex K.3; mjpeg_dht_inject
// inserts that DHT segment right after SOI in place, so the baseline
// decoder (jpeg_decode) sees a complete JPEG.  Two-field interlaced AVI1
// frames decode as their first field (half height) and are rejected by
// the player's size check.
//
// API (errors negative errno):
//   avi_open(src, out) -> 0 | -EINVAL | -ENOMEM | read error   *out = avi
//   avi_info(a, out)   out = 12 x i64: [0] width [1] height [2] listed
//       video frames [3] dwScale [4] dwRate [5] audio chunks (0 without
//       audio) [6] audio rate [7] channels [8] bits per sample [9] block
//       align [10] audio bytes [11] video fourcc
//   avi_frame(a, i, out) -> 0 | -EINVAL   out = 3 x i64 {payload offset,
//       bytes, presentation time ns = ordinal * dwScale / dwRate s
//       (timeline_ticks_ns)}
//   avi_audio(a, i, out) -> 0 | -EINVAL   out = 3 x i64 {payload offset,
//       bytes, stream byte position}
//   avi_close(a)
//   mjpeg_dht_inject(buf, len, cap) -> new len | -EINVAL (not a JPEG up to
//       SOS) | -ENOSPC (cap < len + 420): a frame with a DHT before SOS is
//       left as it is (len returned).  O(markers + len).
// State: @avi, @avi_ent (guest/layout/player.mlir).
module {
  // ITU-T T.81 Annex K.3 Huffman tables (Tables K.3-K.6) as one DHT
  // segment: luminance DC (class 0, id 0), luminance AC (1, 0), chrominance
  // DC (0, 1), chrominance AC (1, 1); 420 bytes.
  llvm.mlir.global internal constant @mjpeg_dht("\FF\C4\01\A2\00\00\01\05\01\01\01\01\01\01\00\00\00\00\00\00\00\00\01\02\03\04\05\06\07\08\09\0A\0B\10\00\02\01\03\03\02\04\03\05\05\04\04\00\00\01}\01\02\03\00\04\11\05\12!1A\06\13Qa\07\22q\142\81\91\A1\08#B\B1\C1\15R\D1\F0$3br\82\09\0A\16\17\18\19\1A%&'()*456789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\83\84\85\86\87\88\89\8A\92\93\94\95\96\97\98\99\9A\A2\A3\A4\A5\A6\A7\A8\A9\AA\B2\B3\B4\B5\B6\B7\B8\B9\BA\C2\C3\C4\C5\C6\C7\C8\C9\CA\D2\D3\D4\D5\D6\D7\D8\D9\DA\E1\E2\E3\E4\E5\E6\E7\E8\E9\EA\F1\F2\F3\F4\F5\F6\F7\F8\F9\FA\01\00\03\01\01\01\01\01\01\01\01\01\00\00\00\00\00\00\01\02\03\04\05\06\07\08\09\0A\0B\11\00\02\01\02\04\04\03\04\07\05\04\04\00\01\02w\00\01\02\03\11\04\05!1\06\12AQ\07aq\13\222\81\08\14B\91\A1\B1\C1\09#3R\F0\15br\D1\0A\16$4\E1%\F1\17\18\19\1A&'()*56789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\82\83\84\85\86\87\88\89\8A\92\93\94\95\96\97\98\99\9A\A2\A3\A4\A5\A6\A7\A8\A9\AA\B2\B3\B4\B5\B6\B7\B8\B9\BA\C2\C3\C4\C5\C6\C7\C8\C9\CA\D2\D3\D4\D5\D6\D7\D8\D9\DA\E2\E3\E4\E5\E6\E7\E8\E9\EA\F2\F3\F4\F5\F6\F7\F8\F9\FA")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @le16_ld(!llvm.ptr) -> i64
  func.func private @le32_ld(!llvm.ptr) -> i64
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @msrc_read(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @timeline_ticks_ns(i64, i64, i64) -> i64

  func.func private @freep(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %is = llvm.icmp "eq" %p, %null : !llvm.ptr
    scf.if %is {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @u32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @le32_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @u16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @le16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  // Padded size of a chunk with an n-byte payload (header included).
  func.func private @span(%n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %odd = arith.andi %n, %c1 : i64
    %a = arith.addi %n, %c8 : i64
    %r = arith.addi %a, %odd : i64
    return %r : i64
  }

  // Stream number of a chunk id "NNxx", or -1.
  func.func private @stream_of(%id: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c255 = arith.constant 255 : i64
    %c48 = arith.constant 48 : i64
    %cm1 = arith.constant -1 : i64
    %d0b = arith.andi %id, %c255 : i64
    %s1 = arith.shrui %id, %c8 : i64
    %d1b = arith.andi %s1, %c255 : i64
    %d0 = arith.subi %d0b, %c48 : i64
    %d1 = arith.subi %d1b, %c48 : i64
    %ok0 = arith.cmpi ult, %d0, %c10 : i64
    %ok1 = arith.cmpi ult, %d1, %c10 : i64
    %ok = arith.andi %ok0, %ok1 : i1
    %t = arith.muli %d0, %c10 : i64
    %n = arith.addi %t, %d1 : i64
    %r = arith.select %ok, %n, %cm1 : i64
    return %r : i64
  }

  // The two type characters of a chunk id ("dc", "db", "wb") as le16.
  func.func private @kind_of(%id: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %r = arith.shrui %id, %c16 : i64
    return %r : i64
  }

  //===-- read window ---------------------------------------------------===//

  // Address of the n bytes at file offset off (n <= AVI_WIN), refilling
  // the window from off when they are not inside it; null past the RIFF
  // end or after a read error (kept in @err).
  func.func private @at(%a: !llvm.ptr, %off: i64, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %end = layout.load %a, @avi::@end : !llvm.ptr -> i64
    %last = arith.addi %off, %n : i64
    %inside = arith.cmpi ule, %last, %end : i64
    cf.cond_br %inside, ^cached, ^ret(%null : !llvm.ptr)
  ^cached:
    %win = layout.load %a, @avi::@win : !llvm.ptr -> !llvm.ptr
    %wo = layout.load %a, @avi::@win_off : !llvm.ptr -> i64
    %wl = layout.load %a, @avi::@win_len : !llvm.ptr -> i64
    %we = arith.addi %wo, %wl : i64
    %ge = arith.cmpi uge, %off, %wo : i64
    %le = arith.cmpi ule, %last, %we : i64
    %hit = arith.andi %ge, %le : i1
    cf.cond_br %hit, ^hit, ^fill
  ^hit:
    %d = arith.subi %off, %wo : i64
    %p = llvm.getelementptr %win[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.br ^ret(%p : !llvm.ptr)
  ^fill:
    %wmax = layout.constant @AVI_WIN
    %left = arith.subi %end, %off : i64
    %k = arith.minui %left, %wmax : i64
    %src = layout.load %a, @avi::@src : !llvm.ptr -> !llvm.ptr
    %r = func.call @msrc_read(%src, %off, %win, %k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %r, %k : i64
    cf.cond_br %full, ^filled, ^fail(%r : i64)
  ^filled:
    layout.store %off, %a, @avi::@win_off : i64, !llvm.ptr
    layout.store %k, %a, @avi::@win_len : i64, !llvm.ptr
    cf.br ^ret(%win : !llvm.ptr)
  ^fail(%e: i64):
    %neg = arith.cmpi slt, %e, %c0 : i64
    %err = arith.select %neg, %e, %eio : i64
    layout.store %err, %a, @avi::@err : i64, !llvm.ptr
    layout.store %c0, %a, @avi::@win_len : i64, !llvm.ptr
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  //===-- chunk lists ---------------------------------------------------===//

  // Appends {off, size, ord} to the list at (ptr field, count field, cap
  // field); false when out of memory.  Amortised O(1).
  func.func private @push(%pp: !llvm.ptr, %np: !llvm.ptr, %cp: !llvm.ptr, %off: i64, %size: i64, %ord: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %t = arith.constant true
    %n = llvm.load %np : !llvm.ptr -> i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %esz = layout.size @avi_ent
    %full = arith.cmpi uge, %n, %cap : i64
    %ok = scf.if %full -> (i1) {
      %d = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %d, %c64 : i64
      %bytes = arith.muli %ncap, %esz : i64
      %q = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %got = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.if %got {
        %old = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %ob = arith.muli %n, %esz : i64
        %oldnz = llvm.icmp "ne" %old, %null : !llvm.ptr
        scf.if %oldnz {
          %m = llvm.call @memcpy(%q, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        llvm.store %q, %pp : !llvm.ptr, !llvm.ptr
        llvm.store %ncap, %cp : i64, !llvm.ptr
      }
      scf.yield %got : i1
    } else {
      scf.yield %t : i1
    }
    scf.if %ok {
      %base = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %o = arith.muli %n, %esz : i64
      %e = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %off, %e, @avi_ent::@off : i64, !llvm.ptr
      layout.store %size, %e, @avi_ent::@size : i64, !llvm.ptr
      layout.store %ord, %e, @avi_ent::@ord : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np : i64, !llvm.ptr
    }
    return %ok : i1
  }

  // Records the chunk with id `id` whose payload (size bytes) starts at
  // off when it belongs to the video or audio stream; false when out of
  // memory.
  func.func private @chunk(%a: !llvm.ptr, %id: i64, %off: i64, %size: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %dc = arith.constant 25444 : i64     // "dc"
    %db = arith.constant 25188 : i64     // "db"
    %wb = arith.constant 25207 : i64     // "wb"
    %sn = func.call @stream_of(%id) : (i64) -> i64
    %kind = func.call @kind_of(%id) : (i64) -> i64
    %vnum = layout.load %a, @avi::@vnum : !llvm.ptr -> i64
    %anum = layout.load %a, @avi::@anum : !llvm.ptr -> i64
    %isv = arith.cmpi eq, %sn, %vnum : i64
    %kdc = arith.cmpi eq, %kind, %dc : i64
    %kdb = arith.cmpi eq, %kind, %db : i64
    %kv = arith.ori %kdc, %kdb : i1
    %video = arith.andi %isv, %kv : i1
    %isa = arith.cmpi eq, %sn, %anum : i64
    %kwb = arith.cmpi eq, %kind, %wb : i64
    %hasa = arith.cmpi sge, %anum, %c0 : i64
    %a0 = arith.andi %isa, %kwb : i1
    %audio = arith.andi %a0, %hasa : i1
    %r = scf.if %video -> (i1) {
      %ord = layout.load %a, @avi::@vord : !llvm.ptr -> i64
      %o1 = arith.addi %ord, %c1 : i64
      layout.store %o1, %a, @avi::@vord : i64, !llvm.ptr
      %empty = arith.cmpi eq, %size, %c0 : i64
      %v = scf.if %empty -> (i1) {
        scf.yield %t : i1
      } else {
        %pp = layout.addr %a, @avi::@vidx : !llvm.ptr
        %np = layout.addr %a, @avi::@vn : !llvm.ptr
        %cp = layout.addr %a, @avi::@vcap : !llvm.ptr
        %ok = func.call @push(%pp, %np, %cp, %off, %size, %ord) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
        scf.yield %ok : i1
      }
      scf.yield %v : i1
    } else {
      %v = scf.if %audio -> (i1) {
        %pos = layout.load %a, @avi::@abytes : !llvm.ptr -> i64
        %p1 = arith.addi %pos, %size : i64
        layout.store %p1, %a, @avi::@abytes : i64, !llvm.ptr
        %pp = layout.addr %a, @avi::@aidx : !llvm.ptr
        %np = layout.addr %a, @avi::@an : !llvm.ptr
        %cp = layout.addr %a, @avi::@acap : !llvm.ptr
        %ok = func.call @push(%pp, %np, %cp, %off, %size, %pos) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
        scf.yield %ok : i1
      } else {
        scf.yield %t : i1
      }
      scf.yield %v : i1
    }
    return %r : i1
  }

  //===-- headers -------------------------------------------------------===//

  // One strl list's payload [p, end) of the hdrl buffer h; stream number n.
  func.func private @strl(%a: !llvm.ptr, %h: !llvm.ptr, %p0: i64, %end: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %strh = arith.constant 1752331379 : i64
    %strf = arith.constant 1718776947 : i64
    %vids = arith.constant 1935960438 : i64
    %auds = arith.constant 1935963489 : i64
    %mjpg = arith.constant 1196444237 : i64
    %mjpgl = arith.constant 1735420525 : i64
    // (type, handler, scale, rate) from strh; then strf.
    %s:5 = scf.while (%p = %p0, %type = %c0, %hand = %c0, %scale = %c0, %rate = %c0)
        : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %hdr = arith.addi %p, %c8 : i64
      %more = arith.cmpi ule, %hdr, %end : i64
      scf.condition(%more) %p, %type, %hand, %scale, %rate : i64, i64, i64, i64, i64
    } do {
    ^bb0(%p: i64, %type: i64, %hand: i64, %scale: i64, %rate: i64):
      %fcc = func.call @u32(%h, %p) : (!llvm.ptr, i64) -> i64
      %p4 = arith.addi %p, %c4 : i64
      %sz = func.call @u32(%h, %p4) : (!llvm.ptr, i64) -> i64
      %body = arith.addi %p, %c8 : i64
      %bend = arith.addi %body, %sz : i64
      %fits = arith.cmpi ule, %bend, %end : i64
      %ish = arith.cmpi eq, %fcc, %strh : i64
      %isf = arith.cmpi eq, %fcc, %strf : i64
      %h48 = arith.cmpi uge, %sz, %c48 : i64
      %useh0 = arith.andi %ish, %fits : i1
      %useh = arith.andi %useh0, %h48 : i1
      %r:4 = scf.if %useh -> (i64, i64, i64, i64) {
        %t = func.call @u32(%h, %body) : (!llvm.ptr, i64) -> i64
        %b4 = arith.addi %body, %c4 : i64
        %hd = func.call @u32(%h, %b4) : (!llvm.ptr, i64) -> i64
        %b20 = arith.addi %body, %c20 : i64
        %sc = func.call @u32(%h, %b20) : (!llvm.ptr, i64) -> i64
        %b24 = arith.addi %body, %c24 : i64
        %rt = func.call @u32(%h, %b24) : (!llvm.ptr, i64) -> i64
        scf.yield %t, %hd, %sc, %rt : i64, i64, i64, i64
      } else {
        scf.yield %type, %hand, %scale, %rate : i64, i64, i64, i64
      }
      %usef = arith.andi %isf, %fits : i1
      scf.if %usef {
        %isv = arith.cmpi eq, %r#0, %vids : i64
        %isa = arith.cmpi eq, %r#0, %auds : i64
        %vnum = layout.load %a, @avi::@vnum : !llvm.ptr -> i64
        %anum = layout.load %a, @avi::@anum : !llvm.ptr -> i64
        %nov = arith.cmpi slt, %vnum, %c0 : i64
        %noa = arith.cmpi slt, %anum, %c0 : i64
        %bmi = arith.cmpi uge, %sz, %c20 : i64
        %v0 = arith.andi %isv, %nov : i1
        %v1 = arith.andi %v0, %bmi : i1
        scf.if %v1 {
          // BITMAPINFOHEADER: biWidth (4), biHeight (8, negative =
          // top-down), biCompression (16).
          %b4 = arith.addi %body, %c4 : i64
          %w = func.call @u32(%h, %b4) : (!llvm.ptr, i64) -> i64
          %b8 = arith.addi %body, %c8 : i64
          %hraw = func.call @u32(%h, %b8) : (!llvm.ptr, i64) -> i64
          %h32 = arith.trunci %hraw : i64 to i32
          %hs = arith.extsi %h32 : i32 to i64
          %hneg = arith.subi %c0, %hs : i64
          %neg = arith.cmpi slt, %hs, %c0 : i64
          %hh = arith.select %neg, %hneg, %hs : i64
          %b16 = arith.addi %body, %c16 : i64
          %comp = func.call @u32(%h, %b16) : (!llvm.ptr, i64) -> i64
          %hm = arith.cmpi eq, %r#1, %mjpg : i64
          %hml = arith.cmpi eq, %r#1, %mjpgl : i64
          %cm = arith.cmpi eq, %comp, %mjpg : i64
          %cml = arith.cmpi eq, %comp, %mjpgl : i64
          %m0 = arith.ori %hm, %hml : i1
          %m1 = arith.ori %cm, %cml : i1
          %ism = arith.ori %m0, %m1 : i1
          %codec = arith.select %ism, %mjpg, %comp : i64
          layout.store %n, %a, @avi::@vnum : i64, !llvm.ptr
          layout.store %w, %a, @avi::@w : i64, !llvm.ptr
          layout.store %hh, %a, @avi::@h : i64, !llvm.ptr
          layout.store %codec, %a, @avi::@codec : i64, !llvm.ptr
          layout.store %r#2, %a, @avi::@scale : i64, !llvm.ptr
          layout.store %r#3, %a, @avi::@rate : i64, !llvm.ptr
        }
        %wfx = arith.cmpi uge, %sz, %c16 : i64
        %a0 = arith.andi %isa, %noa : i1
        %a1 = arith.andi %a0, %wfx : i1
        scf.if %a1 {
          // WAVEFORMATEX: wFormatTag, nChannels, nSamplesPerSec,
          // nAvgBytesPerSec, nBlockAlign, wBitsPerSample.
          %fmt = func.call @u16(%h, %body) : (!llvm.ptr, i64) -> i64
          %b2 = arith.addi %body, %c4 : i64
          %c2 = arith.constant 2 : i64
          %bc = arith.addi %body, %c2 : i64
          %ch = func.call @u16(%h, %bc) : (!llvm.ptr, i64) -> i64
          %rt = func.call @u32(%h, %b2) : (!llvm.ptr, i64) -> i64
          %b12 = arith.addi %body, %c12 : i64
          %al = func.call @u16(%h, %b12) : (!llvm.ptr, i64) -> i64
          %b14 = arith.addi %body, %c14 : i64
          %bits = func.call @u16(%h, %b14) : (!llvm.ptr, i64) -> i64
          %c1 = arith.constant 1 : i64
          %c8b = arith.constant 8 : i64
          %c16b = arith.constant 16 : i64
          %pcm = arith.cmpi eq, %fmt, %c1 : i64
          %b8ok = arith.cmpi eq, %bits, %c8b : i64
          %b16ok = arith.cmpi eq, %bits, %c16b : i64
          %bok = arith.ori %b8ok, %b16ok : i1
          %chok = arith.cmpi ugt, %ch, %c0 : i64
          %rok = arith.cmpi ugt, %rt, %c0 : i64
          %bytes = arith.divui %bits, %c8b : i64
          %want = arith.muli %ch, %bytes : i64
          %alok = arith.cmpi eq, %al, %want : i64
          %g0 = arith.andi %pcm, %bok : i1
          %g1 = arith.andi %chok, %rok : i1
          %g2 = arith.andi %g0, %g1 : i1
          %good = arith.andi %g2, %alok : i1
          scf.if %good {
            layout.store %n, %a, @avi::@anum : i64, !llvm.ptr
            layout.store %fmt, %a, @avi::@afmt : i64, !llvm.ptr
            layout.store %ch, %a, @avi::@ach : i64, !llvm.ptr
            layout.store %rt, %a, @avi::@arate : i64, !llvm.ptr
            layout.store %bits, %a, @avi::@abits : i64, !llvm.ptr
            layout.store %al, %a, @avi::@aalign : i64, !llvm.ptr
          }
        }
      }
      %sp = func.call @span(%sz) : (i64) -> i64
      %np = arith.addi %p, %sp : i64
      scf.yield %np, %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64, i64
    }
    return
  }

  // hdrl payload h[0, n): the strl lists in order (stream numbers 0, 1, ...).
  func.func private @hdrl(%a: !llvm.ptr, %h: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %list = arith.constant 1414744396 : i64
    %strlid = arith.constant 1819440243 : i64
    %s:2 = scf.while (%p = %c0, %sn = %c0) : (i64, i64) -> (i64, i64) {
      %hdr = arith.addi %p, %c12 : i64
      %more = arith.cmpi ule, %hdr, %n : i64
      scf.condition(%more) %p, %sn : i64, i64
    } do {
    ^bb0(%p: i64, %sn: i64):
      %fcc = func.call @u32(%h, %p) : (!llvm.ptr, i64) -> i64
      %p4 = arith.addi %p, %c4 : i64
      %sz = func.call @u32(%h, %p4) : (!llvm.ptr, i64) -> i64
      %p8 = arith.addi %p, %c8 : i64
      %lt = func.call @u32(%h, %p8) : (!llvm.ptr, i64) -> i64
      %isl = arith.cmpi eq, %fcc, %list : i64
      %iss = arith.cmpi eq, %lt, %strlid : i64
      %is = arith.andi %isl, %iss : i1
      %body = arith.addi %p, %c12 : i64
      %e0 = arith.addi %p8, %sz : i64
      %end = arith.minui %e0, %n : i64
      %sn1 = scf.if %is -> (i64) {
        func.call @strl(%a, %h, %body, %end, %sn) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
        %x = arith.addi %sn, %c1 : i64
        scf.yield %x : i64
      } else {
        scf.yield %sn : i64
      }
      %sp = func.call @span(%sz) : (i64) -> i64
      %np = arith.addi %p, %sp : i64
      scf.yield %np, %sn1 : i64, i64
    }
    return
  }

  //===-- index -------------------------------------------------------===//

  // idx1: 16-byte entries {ckid, dwFlags, dwChunkOffset, dwChunkLength}.
  // Returns 0, -EINVAL (offsets that fit neither base) or -ENOMEM.
  func.func private @idx1(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z32 = arith.constant 0 : i32
    %pos = layout.load %a, @avi::@idx1 : !llvm.ptr -> i64
    %len = layout.load %a, @avi::@idx1_len : !llvm.ptr -> i64
    %movi = layout.load %a, @avi::@movi : !llvm.ptr -> i64
    %mend = layout.load %a, @avi::@movi_end : !llvm.ptr -> i64
    %n = arith.divui %len, %c16 : i64
    // state: entry, base (-1 undecided), result (1 running)
    %c1 = arith.constant 1 : i64
    %s:3 = scf.while (%i = %c0, %base = %cm1, %res = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      %run = arith.cmpi eq, %res, %c1 : i64
      %go = arith.andi %more, %run : i1
      scf.condition(%go) %i, %base, %res : i64, i64, i64
    } do {
    ^bb0(%i: i64, %base: i64, %res: i64):
      %eo0 = arith.muli %i, %c16 : i64
      %eo = arith.addi %pos, %eo0 : i64
      %e = func.call @at(%a, %eo, %c16) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %bad = llvm.icmp "eq" %e, %null : !llvm.ptr
      %r:2 = scf.if %bad -> (i64, i64) {
        %err = layout.load %a, @avi::@err : !llvm.ptr -> i64
        scf.yield %base, %err : i64, i64
      } else {
        %id = func.call @u32(%e, %c0) : (!llvm.ptr, i64) -> i64
        %off = func.call @u32(%e, %c8) : (!llvm.ptr, i64) -> i64
        %size = func.call @u32(%e, %c12) : (!llvm.ptr, i64) -> i64
        %sn = func.call @stream_of(%id) : (i64) -> i64
        %ours = arith.cmpi sge, %sn, %c0 : i64
        %r2:2 = scf.if %ours -> (i64, i64) {
          // The first stream chunk decides the base: relative to 'movi'
          // when the chunk id is found there, else absolute.
          %undec = arith.cmpi slt, %base, %c0 : i64
          %b = scf.if %undec -> (i64) {
            %rel = arith.addi %movi, %off : i64
            %hp = func.call @at(%a, %rel, %c4) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            %hnull = llvm.icmp "eq" %hp, %null : !llvm.ptr
            %relid = scf.if %hnull -> (i64) {
              scf.yield %cm1 : i64
            } else {
              %v = func.call @u32(%hp, %c0) : (!llvm.ptr, i64) -> i64
              scf.yield %v : i64
            }
            %isrel = arith.cmpi eq, %relid, %id : i64
            %bv = arith.select %isrel, %movi, %c0 : i64
            scf.yield %bv : i64
          } else {
            scf.yield %base : i64
          }
          %hdr = arith.addi %b, %off : i64
          %payload = arith.addi %hdr, %c8 : i64
          %pend = arith.addi %payload, %size : i64
          %inmovi = arith.cmpi ule, %pend, %mend : i64
          %after = arith.cmpi ugt, %hdr, %movi : i64
          %valid = arith.andi %inmovi, %after : i1
          %res2 = scf.if %valid -> (i64) {
            %ok = func.call @chunk(%a, %id, %payload, %size) : (!llvm.ptr, i64, i64, i64) -> i1
            %v = arith.select %ok, %c1, %enomem : i64
            scf.yield %v : i64
          } else {
            scf.yield %einval : i64
          }
          scf.yield %b, %res2 : i64, i64
        } else {
          scf.yield %base, %c1 : i64, i64
        }
        scf.yield %r2#0, %r2#1 : i64, i64
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %r#0, %r#1 : i64, i64, i64
    }
    %done = arith.cmpi eq, %s#2, %c1 : i64
    %ret = arith.select %done, %c0, %s#2 : i64
    return %ret : i64
  }

  // No idx1: walks movi's chunks, descending into LIST 'rec '.
  func.func private @scan(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %enomem = arith.constant -12 : i64
    %list = arith.constant 1414744396 : i64
    %movi = layout.load %a, @avi::@movi : !llvm.ptr -> i64
    %mend = layout.load %a, @avi::@movi_end : !llvm.ptr -> i64
    %p0 = arith.addi %movi, %c4 : i64
    %s:2 = scf.while (%p = %p0, %res = %c1) : (i64, i64) -> (i64, i64) {
      %hdr = arith.addi %p, %c8 : i64
      %more = arith.cmpi ule, %hdr, %mend : i64
      %run = arith.cmpi eq, %res, %c1 : i64
      %go = arith.andi %more, %run : i1
      scf.condition(%go) %p, %res : i64, i64
    } do {
    ^bb0(%p: i64, %res: i64):
      %h = func.call @at(%a, %p, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %bad = llvm.icmp "eq" %h, %null : !llvm.ptr
      %r:2 = scf.if %bad -> (i64, i64) {
        %err = layout.load %a, @avi::@err : !llvm.ptr -> i64
        scf.yield %p, %err : i64, i64
      } else {
        %id = func.call @u32(%h, %c0) : (!llvm.ptr, i64) -> i64
        %sz = func.call @u32(%h, %c4) : (!llvm.ptr, i64) -> i64
        %isl = arith.cmpi eq, %id, %list : i64
        %r2:2 = scf.if %isl -> (i64, i64) {
          // Into the list: its chunks follow its type fourcc.
          %np = arith.addi %p, %c12 : i64
          scf.yield %np, %c1 : i64, i64
        } else {
          %payload = arith.addi %p, %c8 : i64
          %pend = arith.addi %payload, %sz : i64
          %fits = arith.cmpi ule, %pend, %mend : i64
          %ok = scf.if %fits -> (i1) {
            %k = func.call @chunk(%a, %id, %payload, %sz) : (!llvm.ptr, i64, i64, i64) -> i1
            scf.yield %k : i1
          } else {
            %t = arith.constant true
            scf.yield %t : i1
          }
          %sp = func.call @span(%sz) : (i64) -> i64
          %np = arith.addi %p, %sp : i64
          %v = arith.select %ok, %c1, %enomem : i64
          scf.yield %np, %v : i64, i64
        }
        scf.yield %r2#0, %r2#1 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %done = arith.cmpi eq, %s#1, %c1 : i64
    %ret = arith.select %done, %c0, %s#1 : i64
    return %ret : i64
  }

  //===-- API -----------------------------------------------------------===//

  func.func @avi_close(%a: !llvm.ptr) {
    %v = layout.load %a, @avi::@vidx : !llvm.ptr -> !llvm.ptr
    %au = layout.load %a, @avi::@aidx : !llvm.ptr -> !llvm.ptr
    %w = layout.load %a, @avi::@win : !llvm.ptr -> !llvm.ptr
    func.call @freep(%v) : (!llvm.ptr) -> ()
    func.call @freep(%au) : (!llvm.ptr) -> ()
    func.call @freep(%w) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return
  }

  // Walks the top-level chunks: hdrl (parsed), movi and idx1 (located).
  // 0 | -EINVAL | -ENOMEM | read error.
  func.func private @top(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %maxh = arith.constant 1048576 : i64
    %list = arith.constant 1414744396 : i64
    %hdrlid = arith.constant 1819436136 : i64
    %moviid = arith.constant 1769369453 : i64
    %idx1id = arith.constant 829973609 : i64
    %end = layout.load %a, @avi::@end : !llvm.ptr -> i64
    %s:2 = scf.while (%p = %c12, %res = %c1) : (i64, i64) -> (i64, i64) {
      %hdr = arith.addi %p, %c8 : i64
      %more = arith.cmpi ule, %hdr, %end : i64
      %run = arith.cmpi eq, %res, %c1 : i64
      %go = arith.andi %more, %run : i1
      scf.condition(%go) %p, %res : i64, i64
    } do {
    ^bb0(%p: i64, %res: i64):
      %h = func.call @at(%a, %p, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %bad = llvm.icmp "eq" %h, %null : !llvm.ptr
      %r:2 = scf.if %bad -> (i64, i64) {
        %err = layout.load %a, @avi::@err : !llvm.ptr -> i64
        scf.yield %err, %c0 : i64, i64
      } else {
        %id = func.call @u32(%h, %c0) : (!llvm.ptr, i64) -> i64
        %sz = func.call @u32(%h, %c4) : (!llvm.ptr, i64) -> i64
        %body = arith.addi %p, %c8 : i64
        %isl = arith.cmpi eq, %id, %list : i64
        %isi = arith.cmpi eq, %id, %idx1id : i64
        scf.if %isi {
          layout.store %body, %a, @avi::@idx1 : i64, !llvm.ptr
          layout.store %sz, %a, @avi::@idx1_len : i64, !llvm.ptr
        }
        %big = arith.cmpi uge, %sz, %c4 : i64
        %l4 = arith.andi %isl, %big : i1
        %r2 = scf.if %l4 -> (i64) {
          %tp = func.call @at(%a, %body, %c4) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %tnull = llvm.icmp "eq" %tp, %null : !llvm.ptr
          %r3 = scf.if %tnull -> (i64) {
            %err = layout.load %a, @avi::@err : !llvm.ptr -> i64
            scf.yield %err : i64
          } else {
            %lt = func.call @u32(%tp, %c0) : (!llvm.ptr, i64) -> i64
            %ism = arith.cmpi eq, %lt, %moviid : i64
            %ish = arith.cmpi eq, %lt, %hdrlid : i64
            scf.if %ism {
              %mend = arith.addi %body, %sz : i64
              %mclip = arith.minui %mend, %end : i64
              layout.store %body, %a, @avi::@movi : i64, !llvm.ptr
              layout.store %mclip, %a, @avi::@movi_end : i64, !llvm.ptr
            }
            %r4 = scf.if %ish -> (i64) {
              // The whole list payload after its type, read in one go.
              %hn = arith.subi %sz, %c4 : i64
              %lend = arith.addi %body, %sz : i64
              %inriff = arith.cmpi ule, %lend, %end : i64
              %fitsh = arith.cmpi ule, %hn, %maxh : i64
              %small = arith.andi %fitsh, %inriff : i1
              %r5 = scf.if %small -> (i64) {
                %hb = llvm.call @alloc(%hn) : (i64) -> !llvm.ptr
                %hbn = llvm.icmp "eq" %hb, %null : !llvm.ptr
                %r6 = scf.if %hbn -> (i64) {
                  scf.yield %enomem : i64
                } else {
                  %src = layout.load %a, @avi::@src : !llvm.ptr -> !llvm.ptr
                  %from = arith.addi %body, %c4 : i64
                  %got = func.call @msrc_read(%src, %from, %hb, %hn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
                  %full = arith.cmpi eq, %got, %hn : i64
                  scf.if %full {
                    func.call @hdrl(%a, %hb, %hn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
                  }
                  llvm.call @free(%hb) : (!llvm.ptr) -> ()
                  %neg = arith.cmpi slt, %got, %c0 : i64
                  %eio = arith.constant -5 : i64
                  %e = arith.select %neg, %got, %eio : i64
                  %v = arith.select %full, %c1, %e : i64
                  scf.yield %v : i64
                }
                scf.yield %r6 : i64
              } else {
                scf.yield %einval : i64
              }
              scf.yield %r5 : i64
            } else {
              scf.yield %c1 : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %c1 : i64
        }
        scf.yield %r2, %sz : i64, i64
      }
      %sp = func.call @span(%r#1) : (i64) -> i64
      %np = arith.addi %p, %sp : i64
      scf.yield %np, %r#0 : i64, i64
    }
    %done = arith.cmpi eq, %s#1, %c1 : i64
    %ret = arith.select %done, %c0, %s#1 : i64
    return %ret : i64
  }

  func.func @avi_open(%src: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %riff = arith.constant 1179011410 : i64
    %aviid = arith.constant 541677121 : i64
    %mjpg = arith.constant 1196444237 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.load %src, @msrc::@size : !llvm.ptr -> i64
    %asz = layout.size @avi
    %a = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
    %anull = llvm.icmp "eq" %a, %null : !llvm.ptr
    cf.cond_br %anull, ^ret(%enomem : i64), ^win
  ^win:
    %wsz = layout.constant @AVI_WIN
    %w = llvm.call @alloc(%wsz) : (i64) -> !llvm.ptr
    layout.store %w, %a, @avi::@win : !llvm.ptr, !llvm.ptr
    layout.store %src, %a, @avi::@src : !llvm.ptr, !llvm.ptr
    layout.store %size, %a, @avi::@end : i64, !llvm.ptr
    layout.store %cm1, %a, @avi::@vnum : i64, !llvm.ptr
    layout.store %cm1, %a, @avi::@anum : i64, !llvm.ptr
    layout.store %cm1, %a, @avi::@idx1 : i64, !llvm.ptr
    layout.store %cm1, %a, @avi::@movi : i64, !llvm.ptr
    %wnull = llvm.icmp "eq" %w, %null : !llvm.ptr
    cf.cond_br %wnull, ^fail(%enomem : i64), ^riff
  ^riff:
    %h = func.call @at(%a, %c0, %c12) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %hnull = llvm.icmp "eq" %h, %null : !llvm.ptr
    cf.cond_br %hnull, ^short, ^sig
  ^short:
    %err = layout.load %a, @avi::@err : !llvm.ptr -> i64
    %rerr = arith.cmpi slt, %err, %c0 : i64
    %e = arith.select %rerr, %err, %einval : i64
    cf.br ^fail(%e : i64)
  ^sig:
    %f0 = func.call @u32(%h, %c0) : (!llvm.ptr, i64) -> i64
    %rs = func.call @u32(%h, %c4) : (!llvm.ptr, i64) -> i64
    %f8 = func.call @u32(%h, %c8) : (!llvm.ptr, i64) -> i64
    %isr = arith.cmpi eq, %f0, %riff : i64
    %isa = arith.cmpi eq, %f8, %aviid : i64
    %ok = arith.andi %isr, %isa : i1
    cf.cond_br %ok, ^walk, ^fail(%einval : i64)
  ^walk:
    %rend0 = arith.addi %rs, %c8 : i64
    %rend = arith.minui %rend0, %size : i64
    layout.store %rend, %a, @avi::@end : i64, !llvm.ptr
    %rt = func.call @top(%a) : (!llvm.ptr) -> i64
    %tok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %tok, ^check, ^fail(%rt : i64)
  ^check:
    %vnum = layout.load %a, @avi::@vnum : !llvm.ptr -> i64
    %movi = layout.load %a, @avi::@movi : !llvm.ptr -> i64
    %codec = layout.load %a, @avi::@codec : !llvm.ptr -> i64
    %wd = layout.load %a, @avi::@w : !llvm.ptr -> i64
    %ht = layout.load %a, @avi::@h : !llvm.ptr -> i64
    %sc = layout.load %a, @avi::@scale : !llvm.ptr -> i64
    %rate = layout.load %a, @avi::@rate : !llvm.ptr -> i64
    %hv = arith.cmpi sge, %vnum, %c0 : i64
    %hm = arith.cmpi sge, %movi, %c0 : i64
    %ism = arith.cmpi eq, %codec, %mjpg : i64
    %wok = arith.cmpi ugt, %wd, %c0 : i64
    %hok = arith.cmpi ugt, %ht, %c0 : i64
    %sok = arith.cmpi ugt, %sc, %c0 : i64
    %rok = arith.cmpi ugt, %rate, %c0 : i64
    %g0 = arith.andi %hv, %hm : i1
    %g1 = arith.andi %ism, %wok : i1
    %g2 = arith.andi %hok, %sok : i1
    %g3 = arith.andi %g0, %g1 : i1
    %g4 = arith.andi %g2, %rok : i1
    %good = arith.andi %g3, %g4 : i1
    cf.cond_br %good, ^index, ^fail(%einval : i64)
  ^index:
    %ix = layout.load %a, @avi::@idx1 : !llvm.ptr -> i64
    %hasix = arith.cmpi sge, %ix, %c0 : i64
    %ri = scf.if %hasix -> (i64) {
      %r = func.call @idx1(%a) : (!llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      %r = func.call @scan(%a) : (!llvm.ptr) -> i64
      scf.yield %r : i64
    }
    %iok = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %iok, ^frames, ^fail(%ri : i64)
  ^frames:
    %vn = layout.load %a, @avi::@vn : !llvm.ptr -> i64
    %any = arith.cmpi ugt, %vn, %c0 : i64
    cf.cond_br %any, ^done, ^fail(%einval : i64)
  ^done:
    llvm.store %a, %out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fail(%x: i64):
    func.call @avi_close(%a) : (!llvm.ptr) -> ()
    cf.br ^ret(%x : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @avi_info(%a: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %w = layout.load %a, @avi::@w : !llvm.ptr -> i64
    %h = layout.load %a, @avi::@h : !llvm.ptr -> i64
    %vn = layout.load %a, @avi::@vn : !llvm.ptr -> i64
    %sc = layout.load %a, @avi::@scale : !llvm.ptr -> i64
    %rt = layout.load %a, @avi::@rate : !llvm.ptr -> i64
    %an = layout.load %a, @avi::@an : !llvm.ptr -> i64
    %ar = layout.load %a, @avi::@arate : !llvm.ptr -> i64
    %ach = layout.load %a, @avi::@ach : !llvm.ptr -> i64
    %ab = layout.load %a, @avi::@abits : !llvm.ptr -> i64
    %aal = layout.load %a, @avi::@aalign : !llvm.ptr -> i64
    %abytes = layout.load %a, @avi::@abytes : !llvm.ptr -> i64
    %codec = layout.load %a, @avi::@codec : !llvm.ptr -> i64
    func.call @st(%out, %c0, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %vn) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c3, %sc) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c4, %rt) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c5, %an) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c6, %ar) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c7, %ach) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c8, %ab) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c9, %aal) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c10, %abytes) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c11, %codec) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Entry i of the list (ptr, count); null when out of range.
  func.func private @ent(%base: !llvm.ptr, %n: i64, %i: i64) -> !llvm.ptr {
    %in = arith.cmpi ult, %i, %n : i64
    %r = scf.if %in -> (!llvm.ptr) {
      %esz = layout.size @avi_ent
      %o = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %e : !llvm.ptr
    } else {
      %null = llvm.mlir.zero : !llvm.ptr
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @avi_frame(%a: !llvm.ptr, %i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %base = layout.load %a, @avi::@vidx : !llvm.ptr -> !llvm.ptr
    %n = layout.load %a, @avi::@vn : !llvm.ptr -> i64
    %e = func.call @ent(%base, %n, %i) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %e, %null : !llvm.ptr
    cf.cond_br %none, ^bad, ^get
  ^get:
    %off = layout.load %e, @avi_ent::@off : !llvm.ptr -> i64
    %sz = layout.load %e, @avi_ent::@size : !llvm.ptr -> i64
    %ord = layout.load %e, @avi_ent::@ord : !llvm.ptr -> i64
    %sc = layout.load %a, @avi::@scale : !llvm.ptr -> i64
    %rt = layout.load %a, @avi::@rate : !llvm.ptr -> i64
    %pts = func.call @timeline_ticks_ns(%ord, %sc, %rt) : (i64, i64, i64) -> i64
    func.call @st(%out, %c0, %off) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %sz) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %pts) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @avi_audio(%a: !llvm.ptr, %i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %base = layout.load %a, @avi::@aidx : !llvm.ptr -> !llvm.ptr
    %n = layout.load %a, @avi::@an : !llvm.ptr -> i64
    %e = func.call @ent(%base, %n, %i) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %e, %null : !llvm.ptr
    cf.cond_br %none, ^bad, ^get
  ^get:
    %off = layout.load %e, @avi_ent::@off : !llvm.ptr -> i64
    %sz = layout.load %e, @avi_ent::@size : !llvm.ptr -> i64
    %ord = layout.load %e, @avi_ent::@ord : !llvm.ptr -> i64
    func.call @st(%out, %c0, %off) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %sz) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %ord) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  //===-- Motion JPEG ---------------------------------------------------===//

  func.func @mjpeg_dht_inject(%buf: !llvm.ptr, %len: i64, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %c420 = arith.constant 420 : i64
    %soi = arith.constant 216 : i64
    %sos = arith.constant 218 : i64
    %dht = arith.constant 196 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %long = arith.cmpi uge, %len, %c4 : i64
    cf.cond_br %long, ^soi, ^ret(%einval : i64)
  ^soi:
    %b0 = func.call @byte(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @byte(%buf, %c1) : (!llvm.ptr, i64) -> i64
    %f0 = arith.cmpi eq, %b0, %c255 : i64
    %f1 = arith.cmpi eq, %b1, %soi : i64
    %isj = arith.andi %f0, %f1 : i1
    cf.cond_br %isj, ^walk(%c2 : i64), ^ret(%einval : i64)
  ^walk(%p: i64):
    // Marker segments up to SOS (B.1.1.4: optional 0xFF fill bytes).
    %p2 = arith.addi %p, %c2 : i64
    %in = arith.cmpi ule, %p2, %len : i64
    cf.cond_br %in, ^marker, ^ret(%einval : i64)
  ^marker:
    %ff = func.call @byte(%buf, %p) : (!llvm.ptr, i64) -> i64
    %p1 = arith.addi %p, %c1 : i64
    %m = func.call @byte(%buf, %p1) : (!llvm.ptr, i64) -> i64
    %isff = arith.cmpi eq, %ff, %c255 : i64
    cf.cond_br %isff, ^kind, ^ret(%einval : i64)
  ^kind:
    %fill = arith.cmpi eq, %m, %c255 : i64
    cf.cond_br %fill, ^walk(%p1 : i64), ^seg
  ^seg:
    %ishuff = arith.cmpi eq, %m, %dht : i64
    %isscan = arith.cmpi eq, %m, %sos : i64
    cf.cond_br %ishuff, ^ret(%len : i64), ^scan
  ^scan:
    cf.cond_br %isscan, ^inject, ^skip
  ^skip:
    %l4 = arith.addi %p, %c4 : i64
    %lin = arith.cmpi ule, %l4, %len : i64
    cf.cond_br %lin, ^next, ^ret(%einval : i64)
  ^next:
    %lp = llvm.getelementptr %buf[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sl = func.call @be16_ld(%lp) : (!llvm.ptr) -> i64
    %np = arith.addi %p2, %sl : i64
    cf.br ^walk(%np : i64)
  ^inject:
    %nl = arith.addi %len, %c420 : i64
    %room = arith.cmpi ule, %nl, %cap : i64
    cf.cond_br %room, ^move, ^ret(%enospc : i64)
  ^move:
    %from = llvm.getelementptr %buf[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %to = llvm.getelementptr %buf[422] : (!llvm.ptr) -> !llvm.ptr, i8
    %rest = arith.subi %len, %c2 : i64
    %mv = llvm.call @memmove(%to, %from, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tab = llvm.mlir.addressof @mjpeg_dht : !llvm.ptr
    %cp = llvm.call @memcpy(%from, %tab, %c420) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^ret(%nl : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func private @byte(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
}
