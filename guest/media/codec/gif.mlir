// GIF decoder (CompuServe/W3C "Graphics Interchange Format Version 89a",
// 1990; section numbers are that spec's; GIF87a files are the same without
// extensions).  All multi-byte fields are little-endian.
//
// Stream walk: Header (17), Logical Screen Descriptor (18) and Global Color
// Table (19); then blocks until the Trailer (27): Extension Introducer 0x21
// with a Graphic Control Extension (23: transparency flag and index), a
// NETSCAPE2.0 Application Extension (26: loop count) or any other label
// (sub-blocks skipped, 15), and Image Descriptors 0x2C (20) with an optional
// Local Color Table (21), the LZW minimum code size and the image data
// sub-blocks (22).
//
// Decoding renders the first image onto the logical screen: its data
// sub-blocks are concatenated, then expanded by variable-length-code LZW
// (Appendix F): codes are read LSB first, starting at min + 1 bits and
// growing after code 2^width - 1 is assigned (at most 12 bits); Clear resets
// the table, End of Information stops; a table of 4096 (prefix, suffix,
// length, first byte) entries writes each string backwards from its end, so
// every code costs O(string length) and a new entry O(1).  Interlaced
// images (20, Appendix E) store rows in the order 0, 8, ...; 4, 12, ...;
// 2, 6, ...; 1, 3, ....  Each string is placed run by run (a run ends at
// its row's end) and only the part of the image on the logical screen is
// written, through a 256-word palette, straight into the screen: the
// descriptor's 65535 x 65535 cannot size any buffer.  Pixels outside the
// image, or whose index is the transparent one, stay transparent black;
// indices past the colour table are black.  Data that ends early leaves the
// remaining pixels transparent (as decoders conventionally do).
//
// gif_info(buf, len, info) -> 0 | -EINVAL
//   info is 4 x i64: [0] screen width  [1] screen height  [2] number of
//   images  [3] NETSCAPE loop count (0 = forever), -1 without the extension.
// gif_decode(buf, len, out, cap) -> width * height | -EINVAL | -ENOMEM
//   writes the screen as 0xAARRGGBB i32 words (cap words).  -EINVAL for a
//   bad signature, a block running past len, no image, an LZW minimum code
//   size outside 2..8, or width * height > cap.
//
// Animation (23.c Graphic Control Extension; the frame iterator of an
// animated GIF).  Every image is a frame composited onto a persistent
// canvas (the logical screen, initially transparent black): its pixels
// other than the GCE's transparent index replace the canvas, with its
// local colour table or the global one; interlacing as above.  Before the
// next frame the previous frame's disposal method acts on its rectangle:
// 0 (none) and 1 (keep) leave it, 2 (restore to background) clears it to
// transparent black, as browsers do (the spec's background colour index is
// not shown by them; Pillow instead fills an opaque palette colour), 3
// (restore to previous) puts back the pixels saved from that rectangle
// just before the frame was drawn.  A GCE applies only to the next image
// (23.c), so a frame without one has delay 0 and disposal 0.
// A frame's coded unit is the byte range from the end of the previous
// image (or of the global colour table) through its image data: decoding
// the units and composing them in order reproduces the animation, so
// containers (media/r0mv.mlir) and the player (media/player.mlir) move
// frames as independent chunks.  A frame is a key frame when it decodes
// identically from a cleared canvas: the first, one covering the screen
// without a transparent index, or one after a full-screen frame with
// disposal 2.
// gif_anim_new(buf, len) -> a | null   walks the stream once (O(len)),
//   recording every frame's unit, delay, disposal and key flag; zero
//   images allowed (a header followed by units decoded and composed).
//   buf is not kept.  null for malformed input or no memory.
// gif_anim_info(a, out)   out = 4 x i64 {width, height, frames, loop
//   count (0 forever, -1 none)}
// gif_anim_unit(a, i, out) -> 0 | -EINVAL   out = 4 x i64 {offset, length,
//   delay in 1/100 s, key 0/1} of frame i in buf
// Frames: only compositing depends on the canvas; each image block has
// its own LZW stream, so decoding runs out of order (media/player.mlir).
//   gif_dec_new() -> d | null; gif_dec_free(d): a decoder record
//   (@gif_dec: LZW table, scratch and the last decoded image).
//   gif_anim_decode_unit(a, unit, len, d) -> 0 | -EINVAL | -ENOMEM: the
//     walk of the unit (extensions, then its first image), LZW,
//     deinterlacing and the colour table lookup into d (words in display
//     order, 0 where transparent or past the data), with its rectangle
//     clipped to the screen, delay and disposal.  Reads only a's global colour table, so any
//     number run concurrently on distinct records, in any order; the
//     unit is not needed afterwards.
//   gif_anim_compose(a, d, px) -> delay (1/100 s): applies the pending
//     disposal, saves the frame's rectangle for its own disposal 3, draws
//     d's image over the canvas (its non-zero words) and, when px is not
//     null, copies the canvas to px (width * height words 0xAARRGGBB;
//     transparent pixels 0, opaque ones 0xFFRRGGBB, i.e. premultiplied).
//     px null composites only (a dropped frame still updates the canvas
//     for the next).  In frame order.
// gif_anim_free(a)
// State: @gif_anim / @gif_unit / @gif_dec (guest/layout/player.mlir).
//
// O(len + screen pixels + image pixels) time per still decode; an animated
// frame costs O(unit + image pixels) to decode and O(visible pixels +
// screen pixels when copied out) to compose, with O(screen pixels) for the
// canvas and the disposal-3 save area plus O(visible pixels + unit + 4096
// table entries) reused scratch per decoder.
module {
  llvm.mlir.global internal constant @gf_netscape("NETSCAPE2.0")
  llvm.mlir.global internal constant @gf_sig87("GIF87a")
  llvm.mlir.global internal constant @gf_sig89("GIF89a")
  // Interlaced row passes (Appendix E): first row and step.
  llvm.mlir.global internal constant @gf_passes(dense<[0, 8, 4, 8, 2, 4, 1, 2]> : tensor<8xi64>) : !llvm.array<8 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @le16(%p: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %lo = func.call @b8(%p, %i) : (!llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %hi = func.call @b8(%p, %i1) : (!llvm.ptr, i64) -> i64
    %hs = arith.shli %hi, %c8 : i64
    %v = arith.ori %hs, %lo : i64
    return %v : i64
  }

  // Position after the sub-blocks starting at pos (terminator included), and
  // their total data length; position -1 when they run past len.
  func.func private @skip_blocks(%buf: !llvm.ptr, %len: i64, %pos0: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    // state: position, data bytes, 0 walking / 1 done / -1 error
    %s:3 = scf.while (%p = %pos0, %n = %c0, %st = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%go) %p, %n, %st : i64, i64, i64
    } do {
    ^bb0(%p: i64, %n: i64, %st: i64):
      %inb = arith.cmpi ult, %p, %len : i64
      %r:3 = scf.if %inb -> (i64, i64, i64) {
        %sz = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
        %p1 = arith.addi %p, %c1 : i64
        %end = arith.addi %p1, %sz : i64
        %term = arith.cmpi eq, %sz, %c0 : i64
        %fits = arith.cmpi ule, %end, %len : i64
        %n1 = arith.addi %n, %sz : i64
        %stf = arith.select %fits, %c0, %cm1 : i64
        %stt = arith.select %term, %c1, %stf : i64
        scf.yield %end, %n1, %stt : i64, i64, i64
      } else {
        scf.yield %p, %n, %cm1 : i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
    }
    %ok = arith.cmpi eq, %s#2, %c1 : i64
    %pos = arith.select %ok, %s#0, %cm1 : i64
    return %pos, %s#1 : i64, i64
  }

  // Copies the data of the sub-blocks at pos (already validated) to dst.
  func.func private @copy_blocks(%buf: !llvm.ptr, %pos0: i64, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s:2 = scf.while (%p = %pos0, %n = %c0) : (i64, i64) -> (i64, i64) {
      %sz = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
      %more = arith.cmpi ne, %sz, %c0 : i64
      scf.condition(%more) %p, %n : i64, i64
    } do {
    ^bb0(%p: i64, %n: i64):
      %sz = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
      %p1 = arith.addi %p, %c1 : i64
      %src = llvm.getelementptr %buf[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.getelementptr %dst[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%d, %src, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %end = arith.addi %p1, %sz : i64
      %n1 = arith.addi %n, %sz : i64
      scf.yield %end, %n1 : i64, i64
    }
    return
  }

  // Bytes of a colour table from a packed field (flag in bit 7, size in
  // bits 0-2): 3 * 2^(size + 1), or 0 without the flag.
  func.func private @table_bytes(%packed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c128 = arith.constant 128 : i64
    %flag = arith.andi %packed, %c128 : i64
    %has = arith.cmpi ne, %flag, %c0 : i64
    %sz = arith.andi %packed, %c7 : i64
    %e = arith.addi %sz, %c1 : i64
    %n = arith.shli %c1, %e : i64
    %b = arith.muli %n, %c3 : i64
    %r = arith.select %has, %b, %c0 : i64
    return %r : i64
  }

  // The walk.  Returns 0 or -EINVAL; fills info (as gif_info, image count
  // 0 allowed) and, for the first image, img (8 x i64): [0] descriptor
  // position [1] colour table position [2] colour table entries
  // [3] transparent index (-1 none) [4] position of the LZW minimum code
  // size byte [5] data bytes; [6] the position after the global colour
  // table (where unit 0 starts).  When units is not null it receives one
  // @gif_unit per image (key left 0).
  func.func private @walk(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr, %img: !llvm.ptr, %units: !llvm.ptr) -> i64 {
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
    %c13 = arith.constant 13 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %z32 = arith.constant 0 : i32
    %long = arith.cmpi sge, %len, %c13 : i64
    cf.cond_br %long, ^sig, ^bad
  ^sig:
    %s87 = llvm.mlir.addressof @gf_sig87 : !llvm.ptr
    %s89 = llvm.mlir.addressof @gf_sig89 : !llvm.ptr
    %m87 = llvm.call @memcmp(%buf, %s87, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %m89 = llvm.call @memcmp(%buf, %s89, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e87 = arith.cmpi eq, %m87, %z32 : i32
    %e89 = arith.cmpi eq, %m89, %z32 : i32
    %sig = arith.ori %e87, %e89 : i1
    cf.cond_br %sig, ^lsd, ^bad
  ^lsd:
    %sw = func.call @le16(%buf, %c6) : (!llvm.ptr, i64) -> i64
    %sh = func.call @le16(%buf, %c8) : (!llvm.ptr, i64) -> i64
    %packed = func.call @b8(%buf, %c10) : (!llvm.ptr, i64) -> i64
    %gct = func.call @table_bytes(%packed) : (i64) -> i64
    %first = arith.addi %c13, %gct : i64
    %gfits = arith.cmpi ule, %first, %len : i64
    %wnz = arith.cmpi ugt, %sw, %c0 : i64
    %hnz = arith.cmpi ugt, %sh, %c0 : i64
    %dims = arith.andi %wnz, %hnz : i1
    %okl = arith.andi %gfits, %dims : i1
    cf.cond_br %okl, ^init, ^bad
  ^init:
    %gcn = arith.divui %gct, %c3 : i64
    func.call @st(%img, %c0, %cm1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%img, %c1, %c13) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%img, %c2, %gcn) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%img, %c3, %cm1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%img, %c6, %first) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c0, %sw) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c1, %sh) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c3, %cm1) : (!llvm.ptr, i64, i64) -> ()
    // state: position, images, transparent index, delay and disposal of the
    // pending GCE, start of the current unit
    cf.br ^loop(%first, %c0, %cm1, %c0, %c0, %first : i64, i64, i64, i64, i64, i64)
  ^loop(%pos: i64, %nimg: i64, %trans: i64, %delay: i64, %disp: i64, %ustart: i64):
    %inb = arith.cmpi ult, %pos, %len : i64
    // A stream that simply ends after an image counts as terminated.
    cf.cond_br %inb, ^block, ^end(%nimg : i64)
  ^block:
    %intro = func.call @b8(%buf, %pos) : (!llvm.ptr, i64) -> i64
    %p1 = arith.addi %pos, %c1 : i64
    cf.switch %intro : i64, [
      default: ^bad,
      59: ^end(%nimg : i64),
      33: ^ext,
      44: ^image
    ]
  ^ext:
    %lin = arith.cmpi ult, %p1, %len : i64
    cf.cond_br %lin, ^label, ^bad
  ^label:
    %label = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
    %p2 = arith.addi %p1, %c1 : i64
    %sk:2 = func.call @skip_blocks(%buf, %len, %p2) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %skbad = arith.cmpi slt, %sk#0, %c0 : i64
    cf.cond_br %skbad, ^bad, ^extkind
  ^extkind:
    %gce = arith.constant 249 : i64
    %app = arith.constant 255 : i64
    %isgce = arith.cmpi eq, %label, %gce : i64
    %isapp = arith.cmpi eq, %label, %app : i64
    cf.cond_br %isgce, ^gce, ^maybeapp
  ^gce:
    %g:3 = func.call @gce_fields(%buf, %p2) : (!llvm.ptr, i64) -> (i64, i64, i64)
    cf.br ^loop(%sk#0, %nimg, %g#0, %g#1, %g#2, %ustart : i64, i64, i64, i64, i64, i64)
  ^maybeapp:
    cf.cond_br %isapp, ^app, ^loop(%sk#0, %nimg, %trans, %delay, %disp, %ustart : i64, i64, i64, i64, i64, i64)
  ^app:
    // "NETSCAPE2.0" (11 bytes), then sub-block {1, loop count}.
    %asz = func.call @b8(%buf, %p2) : (!llvm.ptr, i64) -> i64
    %a11 = arith.cmpi eq, %asz, %c11 : i64
    %ap = arith.addi %p2, %c1 : i64
    %idp = llvm.getelementptr %buf[%ap] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ns = llvm.mlir.addressof @gf_netscape : !llvm.ptr
    %sub = arith.addi %ap, %c11 : i64
    %subend = arith.addi %sub, %c4 : i64
    %subin = arith.cmpi ule, %subend, %len : i64
    %chk = arith.andi %a11, %subin : i1
    cf.cond_br %chk, ^appid, ^loop(%sk#0, %nimg, %trans, %delay, %disp, %ustart : i64, i64, i64, i64, i64, i64)
  ^appid:
    %mc = llvm.call @memcmp(%idp, %ns, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %isns = arith.cmpi eq, %mc, %z32 : i32
    %ssz = func.call @b8(%buf, %sub) : (!llvm.ptr, i64) -> i64
    %s1 = arith.addi %sub, %c1 : i64
    %sid = func.call @b8(%buf, %s1) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %sub, %c2 : i64
    %loops = func.call @le16(%buf, %s2) : (!llvm.ptr, i64) -> i64
    %sz3 = arith.cmpi sge, %ssz, %c3 : i64
    %id1 = arith.cmpi eq, %sid, %c1 : i64
    %l1 = arith.andi %isns, %sz3 : i1
    %l2 = arith.andi %l1, %id1 : i1
    scf.if %l2 {
      func.call @st(%info, %c3, %loops) : (!llvm.ptr, i64, i64) -> ()
    }
    cf.br ^loop(%sk#0, %nimg, %trans, %delay, %disp, %ustart : i64, i64, i64, i64, i64, i64)
  ^image:
    // Descriptor: left, top, width, height, packed (9 bytes after 0x2C).
    %dend = arith.addi %p1, %c10 : i64
    %din = arith.cmpi ule, %dend, %len : i64
    cf.cond_br %din, ^desc, ^bad
  ^desc:
    %pk = arith.addi %p1, %c8 : i64
    %ipacked = func.call @b8(%buf, %pk) : (!llvm.ptr, i64) -> i64
    %lct = func.call @table_bytes(%ipacked) : (i64) -> i64
    %ctab = arith.addi %pk, %c1 : i64
    %mcs = arith.addi %ctab, %lct : i64
    %mcsin = arith.cmpi ult, %mcs, %len : i64
    cf.cond_br %mcsin, ^data, ^bad
  ^data:
    %d0 = arith.addi %mcs, %c1 : i64
    %ib:2 = func.call @skip_blocks(%buf, %len, %d0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ibbad = arith.cmpi slt, %ib#0, %c0 : i64
    cf.cond_br %ibbad, ^bad, ^record
  ^record:
    %isfirst = arith.cmpi eq, %nimg, %c0 : i64
    scf.if %isfirst {
      func.call @st(%img, %c0, %p1) : (!llvm.ptr, i64, i64) -> ()
      %haslct = arith.cmpi ne, %lct, %c0 : i64
      scf.if %haslct {
        %ln = arith.divui %lct, %c3 : i64
        func.call @st(%img, %c1, %ctab) : (!llvm.ptr, i64, i64) -> ()
        func.call @st(%img, %c2, %ln) : (!llvm.ptr, i64, i64) -> ()
      }
      func.call @st(%img, %c3, %trans) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%img, %c4, %mcs) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%img, %c5, %ib#1) : (!llvm.ptr, i64, i64) -> ()
    }
    %nul = llvm.mlir.zero : !llvm.ptr
    %rec = llvm.icmp "ne" %units, %nul : !llvm.ptr
    scf.if %rec {
      %u = func.call @unit_at(%units, %nimg) : (!llvm.ptr, i64) -> !llvm.ptr
      %ulen = arith.subi %ib#0, %ustart : i64
      layout.store %ustart, %u, @gif_unit::@off : i64, !llvm.ptr
      layout.store %ulen, %u, @gif_unit::@len : i64, !llvm.ptr
      layout.store %delay, %u, @gif_unit::@delay_cs : i64, !llvm.ptr
      layout.store %disp, %u, @gif_unit::@disposal : i64, !llvm.ptr
      layout.store %trans, %u, @gif_unit::@trans : i64, !llvm.ptr
      layout.store %p1, %u, @gif_unit::@desc : i64, !llvm.ptr
      layout.store %c0, %u, @gif_unit::@key : i64, !llvm.ptr
    }
    %n1 = arith.addi %nimg, %c1 : i64
    // A Graphic Control Extension applies to the next image only (23.c).
    cf.br ^loop(%ib#0, %n1, %cm1, %c0, %c0, %ib#0 : i64, i64, i64, i64, i64, i64)
  ^end(%count: i64):
    func.call @st(%info, %c2, %count) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  // Graphic Control Extension at p (its block size byte; 23): transparent
  // index (-1 without the flag), delay in 1/100 s and disposal method
  // (packed bits 2-4); all neutral for a block shorter than 4 bytes.
  func.func private @gce_fields(%buf: !llvm.ptr, %p: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %cm1 = arith.constant -1 : i64
    %gsz = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
    %g4 = arith.cmpi sge, %gsz, %c4 : i64
    // The fields are read only from a sub-block that holds them (the walk
    // checked that it lies inside the buffer).
    %r:3 = scf.if %g4 -> (i64, i64, i64) {
      %gp = arith.addi %p, %c1 : i64
      %gpk = func.call @b8(%buf, %gp) : (!llvm.ptr, i64) -> i64
      %tflag = arith.andi %gpk, %c1 : i64
      %hast = arith.cmpi ne, %tflag, %c0 : i64
      %gt = arith.addi %p, %c4 : i64
      %tix = func.call @b8(%buf, %gt) : (!llvm.ptr, i64) -> i64
      %nt = arith.select %hast, %tix, %cm1 : i64
      %gd = arith.addi %p, %c2 : i64
      %dl = func.call @le16(%buf, %gd) : (!llvm.ptr, i64) -> i64
      %ds0 = arith.shrui %gpk, %c2 : i64
      %ds = arith.andi %ds0, %c7 : i64
      scf.yield %nt, %dl, %ds : i64, i64, i64
    } else {
      scf.yield %cm1, %c0, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  func.func private @unit_at(%units: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @gif_unit
    %o = arith.muli %i, %sz : i64
    %u = llvm.getelementptr %units[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %u : !llvm.ptr
  }

  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // The walk for a still image: -EINVAL also without any image.
  func.func private @walk_still(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %nul = llvm.mlir.zero : !llvm.ptr
    %r = func.call @walk(%buf, %len, %info, %img, %nul) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %n = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
      %some = arith.cmpi ugt, %n, %c0 : i64
      %v = arith.select %some, %c0, %einval : i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }

  func.func @gif_info(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %img = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %r = func.call @walk_still(%buf, %len, %info, %img) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // LZW table entry k: 4 x i16 {prefix code, suffix byte, string length,
  // first byte of the string}.  Keeping the first byte (as giflib and
  // Wuffs do) makes a new entry O(1) instead of a walk down its prefixes.
  func.func private @t_ld(%t: !llvm.ptr, %k: i64, %f: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %i0 = arith.shli %k, %c2 : i64
    %i = arith.addi %i0, %f : i64
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %p : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @t_set(%t: !llvm.ptr, %k: i64, %prefix: i64, %suffix: i64, %n: i64, %first: i64) {
    %c2 = arith.constant 2 : i64
    %i0 = arith.shli %k, %c2 : i64
    %p0 = llvm.getelementptr %t[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i16
    %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i16
    %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i16
    %v0 = arith.trunci %prefix : i64 to i16
    %v1 = arith.trunci %suffix : i64 to i16
    %v2 = arith.trunci %n : i64 to i16
    %v3 = arith.trunci %first : i64 to i16
    llvm.store %v0, %p0 : i16, !llvm.ptr
    llvm.store %v1, %p1 : i16, !llvm.ptr
    llvm.store %v2, %p2 : i16, !llvm.ptr
    llvm.store %v3, %p3 : i16, !llvm.ptr
    return
  }

  // Writes code k's string into s[0, length), last byte first; returns
  // its length (below 4096: every entry is one byte longer than a code
  // assigned before it).
  func.func private @emit(%t: !llvm.ptr, %k: i64, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %slen = func.call @t_ld(%t, %k, %c2) : (!llvm.ptr, i64, i64) -> i64
    %r:2 = scf.while (%c = %k, %i = %slen) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ugt, %i, %c0 : i64
      scf.condition(%more) %c, %i : i64, i64
    } do {
    ^bb0(%c: i64, %i: i64):
      %i1 = arith.subi %i, %c1 : i64
      %sv = func.call @t_ld(%t, %c, %c1) : (!llvm.ptr, i64, i64) -> i64
      %p = llvm.getelementptr %s[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s8 = arith.trunci %sv : i64 to i8
      llvm.store %s8, %p : i8, !llvm.ptr
      %pre = func.call @t_ld(%t, %c, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %pre, %i1 : i64, i64
    }
    return %slen : i64
  }

  // The words colour indices map to: 0xFFRRGGBB for the ncol entries at
  // ctab, opaque black past them, 0 (transparent) for the index trans.
  func.func private @pal_words(%ctab: !llvm.ptr, %ncol: i64, %trans: i64, %pal: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %opaque = arith.constant 4278190080 : i64
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %incol = arith.cmpi ult, %i, %ncol : i64
      %rgb = scf.if %incol -> (i64) {
        %e = arith.muli %i, %c3 : i64
        %rr = func.call @b8(%ctab, %e) : (!llvm.ptr, i64) -> i64
        %e1 = arith.addi %e, %c1 : i64
        %gg = func.call @b8(%ctab, %e1) : (!llvm.ptr, i64) -> i64
        %e2 = arith.addi %e, %c2 : i64
        %bb = func.call @b8(%ctab, %e2) : (!llvm.ptr, i64) -> i64
        %rs = arith.shli %rr, %c16 : i64
        %gs = arith.shli %gg, %c8 : i64
        %x1 = arith.ori %rs, %gs : i64
        %x2 = arith.ori %x1, %bb : i64
        scf.yield %x2 : i64
      } else {
        scf.yield %c0 : i64
      }
      %argb = arith.ori %rgb, %opaque : i64
      %istr = arith.cmpi eq, %i, %trans : i64
      %v = arith.select %istr, %c0, %argb : i64
      %v32 = arith.trunci %v : i64 to i32
      %pp = llvm.getelementptr %pal[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v32, %pp : i32, !llvm.ptr
    }
    return
  }

  // The visible part of an fw x fh image at (left, top) of an sw x sh
  // screen: (width, height), 0 when it lies off the screen.
  func.func private @visible(%left: i64, %top: i64, %fw: i64, %fh: i64, %sw: i64, %sh: i64) -> (i64, i64) {
    %r = arith.addi %left, %fw : i64
    %b = arith.addi %top, %fh : i64
    %xe = arith.minui %r, %sw : i64
    %ye = arith.minui %b, %sh : i64
    %xe1 = arith.maxui %xe, %left : i64
    %ye1 = arith.maxui %ye, %top : i64
    %cw = arith.subi %xe1, %left : i64
    %ch = arith.subi %ye1, %top : i64
    return %cw, %ch : i64, i64
  }

  // Appends the n indices at s to an fw x fh image whose next stored pixel
  // is (x, r): runs inside the visible cw x ch corner go through pal to
  // dst (row stride `stride`, display rows by row_of), the rest is
  // dropped.  Returns the next (r, x).
  func.func private @put_run(%s: !llvm.ptr, %n: i64, %dst: !llvm.ptr, %stride: i64, %fw: i64, %fh: i64,
                             %cw: i64, %ch: i64, %il: i1, %pal: !llvm.ptr, %r0: i64, %x0: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w:3 = scf.while (%i = %c0, %r = %r0, %x = %x0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      %rows = arith.cmpi ult, %r, %fh : i64
      %go = arith.andi %more, %rows : i1
      scf.condition(%go) %i, %r, %x : i64, i64, i64
    } do {
    ^bb0(%i: i64, %r: i64, %x: i64):
      %left = arith.subi %n, %i : i64
      %room = arith.subi %fw, %x : i64
      %k = arith.minui %left, %room : i64
      %y = func.call @row_of(%r, %fh, %il) : (i64, i64, i1) -> i64
      %yin = arith.cmpi ult, %y, %ch : i64
      %xin = arith.cmpi ult, %x, %cw : i64
      %vis = arith.andi %yin, %xin : i1
      scf.if %vis {
        %vw = arith.subi %cw, %x : i64
        %m = arith.minui %k, %vw : i64
        %yo = arith.muli %y, %stride : i64
        %o = arith.addi %yo, %x : i64
        %drow = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %src = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.for %j = %c0 to %m step %c1 : i64 {
          %ix = func.call @b8(%src, %j) : (!llvm.ptr, i64) -> i64
          %pp = llvm.getelementptr %pal[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %v = llvm.load %pp : !llvm.ptr -> i32
          %dp = llvm.getelementptr %drow[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %v, %dp : i32, !llvm.ptr
        }
      }
      %ni = arith.addi %i, %k : i64
      %nx0 = arith.addi %x, %k : i64
      %wrap = arith.cmpi eq, %nx0, %fw : i64
      %r1 = arith.addi %r, %c1 : i64
      %nr = arith.select %wrap, %r1, %r : i64
      %nx = arith.select %wrap, %c0, %nx0 : i64
      scf.yield %ni, %nr, %nx : i64, i64, i64
    }
    return %w#1, %w#2 : i64, i64
  }

  // LZW expansion (Appendix F) of data[0, dlen) with minimum code size min
  // into an fw x fh image (stored rows interlaced or not) through put_run:
  // only its visible cw x ch corner is written, at dst with row stride
  // `stride`, as pal's words.  t is the 4096-entry table.  Stops at End of
  // Information, an invalid code, the end of the data or the last pixel;
  // pixels never decoded are left as they were.
  func.func private @lzw(%data: !llvm.ptr, %dlen: i64, %min: i64, %t: !llvm.ptr, %dst: !llvm.ptr, %stride: i64,
                         %fw: i64, %fh: i64, %cw: i64, %ch: i64, %il: i1, %pal: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %cm1 = arith.constant -1 : i64
    %s = llvm.alloca %c4096 x i8 : (i64) -> !llvm.ptr
    %clear = arith.shli %c1, %min : i64
    %eoi = arith.addi %clear, %c1 : i64
    %first = arith.addi %clear, %c2 : i64
    %w0 = arith.addi %min, %c1 : i64
    scf.for %k = %c0 to %clear step %c1 : i64 {
      func.call @t_set(%t, %k, %c0, %k, %c1, %k) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    %totalbits = arith.muli %dlen, %c8 : i64
    // state: bit position, width, next code, previous code (-1 after
    // Clear), stored row and column of the next pixel, done
    %st:7 = scf.while (%bit = %c0, %w = %w0, %next = %first, %prev = %cm1, %r = %c0, %x = %c0, %done = %c0)
        : (i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64) {
      %endb = arith.addi %bit, %w : i64
      %fits = arith.cmpi ule, %endb, %totalbits : i64
      %live = arith.cmpi eq, %done, %c0 : i64
      %rows = arith.cmpi ult, %r, %fh : i64
      %g0 = arith.andi %fits, %live : i1
      %go = arith.andi %g0, %rows : i1
      scf.condition(%go) %bit, %w, %next, %prev, %r, %x, %done : i64, i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%bit: i64, %w: i64, %next: i64, %prev: i64, %r: i64, %x: i64, %done: i64):
      // Code: w bits LSB first from bit position `bit` (at most 3 bytes).
      %byte = arith.shrui %bit, %c3 : i64
      %sh = arith.andi %bit, %c7 : i64
      %b0 = func.call @b8(%data, %byte) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %byte, %c1 : i64
      %i2 = arith.addi %byte, %c2 : i64
      %in1 = arith.cmpi ult, %i1, %dlen : i64
      %in2 = arith.cmpi ult, %i2, %dlen : i64
      %b1 = scf.if %in1 -> (i64) {
        %v = func.call @b8(%data, %i1) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %b2 = scf.if %in2 -> (i64) {
        %v = func.call @b8(%data, %i2) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %b1s = arith.shli %b1, %c8 : i64
      %b2s = arith.shli %b2, %c16 : i64
      %acc0 = arith.ori %b0, %b1s : i64
      %acc = arith.ori %acc0, %b2s : i64
      %v0 = arith.shrui %acc, %sh : i64
      %one = arith.shli %c1, %w : i64
      %mask = arith.subi %one, %c1 : i64
      %code = arith.andi %v0, %mask : i64
      %nbit = arith.addi %bit, %w : i64
      %isclear = arith.cmpi eq, %code, %clear : i64
      %iseoi = arith.cmpi eq, %code, %eoi : i64
      %res:7 = scf.if %isclear -> (i64, i64, i64, i64, i64, i64, i64) {
        scf.yield %nbit, %w0, %first, %cm1, %r, %x, %c0 : i64, i64, i64, i64, i64, i64, i64
      } else {
        %e:7 = scf.if %iseoi -> (i64, i64, i64, i64, i64, i64, i64) {
          scf.yield %nbit, %w, %next, %prev, %r, %x, %c1 : i64, i64, i64, i64, i64, i64, i64
        } else {
          %noprev = arith.cmpi slt, %prev, %c0 : i64
          %known = arith.cmpi ult, %code, %next : i64
          %kwk0 = arith.cmpi eq, %code, %next : i64
          %roomk = arith.cmpi ult, %next, %c4096 : i64
          %kwk = arith.andi %kwk0, %roomk : i1
          %valid0 = arith.ori %known, %kwk : i1
          %notnew = arith.cmpi ult, %code, %clear : i64
          // After Clear the first code must be a root.
          %valid1 = arith.select %noprev, %notnew, %valid0 : i1
          %q:7 = scf.if %valid1 -> (i64, i64, i64, i64, i64, i64, i64) {
            %nn, %nw = scf.if %noprev -> (i64, i64) {
              scf.yield %next, %w : i64, i64
            } else {
              // New entry: prev's string + the first byte of code's string
              // (of prev's own string for the KwKwK case code == next).
              %src = arith.select %known, %code, %prev : i64
              %fb = func.call @t_ld(%t, %src, %c3) : (!llvm.ptr, i64, i64) -> i64
              %full = arith.cmpi uge, %next, %c4096 : i64
              %n1 = scf.if %full -> (i64) {
                scf.yield %next : i64
              } else {
                %pl = func.call @t_ld(%t, %prev, %c2) : (!llvm.ptr, i64, i64) -> i64
                %pf = func.call @t_ld(%t, %prev, %c3) : (!llvm.ptr, i64, i64) -> i64
                %pl1 = arith.addi %pl, %c1 : i64
                func.call @t_set(%t, %next, %prev, %fb, %pl1, %pf) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
                %nx1 = arith.addi %next, %c1 : i64
                scf.yield %nx1 : i64
              }
              // Width grows once code 2^w - 1 has been assigned.
              %lim = arith.shli %c1, %w : i64
              %grow0 = arith.cmpi uge, %n1, %lim : i64
              %grow1 = arith.cmpi ult, %w, %c12 : i64
              %grow = arith.andi %grow0, %grow1 : i1
              %w1 = arith.addi %w, %c1 : i64
              %w2 = arith.select %grow, %w1, %w : i64
              scf.yield %n1, %w2 : i64, i64
            }
            %l = func.call @emit(%t, %code, %s) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            %pr:2 = func.call @put_run(%s, %l, %dst, %stride, %fw, %fh, %cw, %ch, %il, %pal, %r, %x)
                : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i1, !llvm.ptr, i64, i64) -> (i64, i64)
            scf.yield %nbit, %nw, %nn, %code, %pr#0, %pr#1, %c0 : i64, i64, i64, i64, i64, i64, i64
          } else {
            scf.yield %nbit, %w, %next, %prev, %r, %x, %c1 : i64, i64, i64, i64, i64, i64, i64
          }
          scf.yield %q#0, %q#1, %q#2, %q#3, %q#4, %q#5, %q#6 : i64, i64, i64, i64, i64, i64, i64
        }
        scf.yield %e#0, %e#1, %e#2, %e#3, %e#4, %e#5, %e#6 : i64, i64, i64, i64, i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3, %res#4, %res#5, %res#6 : i64, i64, i64, i64, i64, i64, i64
    }
    return
  }

  // Displayed row of stored row r of an h-row image.
  func.func private @row_of(%r: i64, %h: i64, %interlaced: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %res = scf.if %interlaced -> (i64) {
      %tab = llvm.mlir.addressof @gf_passes : !llvm.ptr
      // Walk the passes, subtracting each pass's row count.
      %s:3 = scf.for %p = %c0 to %c4 step %c1 iter_args(%left = %r, %row = %c0, %found = %c0) -> (i64, i64, i64) : i64 {
        %i0 = arith.muli %p, %c2 : i64
        %i1 = arith.addi %i0, %c1 : i64
        %start = func.call @ld(%tab, %i0) : (!llvm.ptr, i64) -> i64
        %step = func.call @ld(%tab, %i1) : (!llvm.ptr, i64) -> i64
        %more = arith.cmpi ugt, %h, %start : i64
        %span = arith.subi %h, %start : i64
        %s1 = arith.subi %step, %c1 : i64
        %up = arith.addi %span, %s1 : i64
        %cnt0 = arith.divui %up, %step : i64
        %cnt = arith.select %more, %cnt0, %c0 : i64
        %open = arith.cmpi eq, %found, %c0 : i64
        %here = arith.cmpi ult, %left, %cnt : i64
        %take = arith.andi %open, %here : i1
        %ls = arith.muli %left, %step : i64
        %rv = arith.addi %start, %ls : i64
        %nrow = arith.select %take, %rv, %row : i64
        %nf = arith.select %take, %c1, %found : i64
        %sub = arith.subi %left, %cnt : i64
        %nl = arith.select %open, %sub, %left : i64
        %nl2 = arith.select %take, %left, %nl : i64
        scf.yield %nl2, %nrow, %nf : i64, i64, i64
      }
      scf.yield %s#1 : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @gif_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    // 4096 entries of 4 x i16 (t_set).
    %tbytes = arith.constant 32768 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %img = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %pal = llvm.alloca %c256 x i32 : (i64) -> !llvm.ptr
    %rw = func.call @walk_still(%buf, %len, %info, %img) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %wok = arith.cmpi eq, %rw, %c0 : i64
    cf.cond_br %wok, ^size, ^ret(%einval : i64)
  ^size:
    %sw = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %sh = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %n = arith.muli %sw, %sh : i64
    %room = arith.cmpi ule, %n, %cap : i64
    %mcsat = func.call @ld(%img, %c4) : (!llvm.ptr, i64) -> i64
    %min = func.call @b8(%buf, %mcsat) : (!llvm.ptr, i64) -> i64
    %m2 = arith.cmpi uge, %min, %c2 : i64
    %m8 = arith.cmpi ule, %min, %c8 : i64
    %mok = arith.andi %m2, %m8 : i1
    %ok = arith.andi %room, %mok : i1
    cf.cond_br %ok, ^alloc, ^ret(%einval : i64)
  ^alloc:
    %desc = func.call @ld(%img, %c0) : (!llvm.ptr, i64) -> i64
    %left = func.call @le16(%buf, %desc) : (!llvm.ptr, i64) -> i64
    %d2 = arith.addi %desc, %c2 : i64
    %top = func.call @le16(%buf, %d2) : (!llvm.ptr, i64) -> i64
    %d4 = arith.addi %desc, %c4 : i64
    %fw = func.call @le16(%buf, %d4) : (!llvm.ptr, i64) -> i64
    %d6 = arith.addi %desc, %c6 : i64
    %fh = func.call @le16(%buf, %d6) : (!llvm.ptr, i64) -> i64
    %d8 = arith.addi %desc, %c8 : i64
    %pk = func.call @b8(%buf, %d8) : (!llvm.ptr, i64) -> i64
    %ilb = arith.andi %pk, %c64 : i64
    %interlaced = arith.cmpi ne, %ilb, %c0 : i64
    %ctab = func.call @ld(%img, %c1) : (!llvm.ptr, i64) -> i64
    %ncol = func.call @ld(%img, %c2) : (!llvm.ptr, i64) -> i64
    %trans = func.call @ld(%img, %c3) : (!llvm.ptr, i64) -> i64
    %dlen = func.call @ld(%img, %c5) : (!llvm.ptr, i64) -> i64
    %data = llvm.call @alloc(%dlen) : (i64) -> !llvm.ptr
    %table = llvm.call @alloc(%tbytes) : (i64) -> !llvm.ptr
    %e1 = llvm.icmp "eq" %data, %null : !llvm.ptr
    %e3 = llvm.icmp "eq" %table, %null : !llvm.ptr
    %anyn = arith.ori %e1, %e3 : i1
    cf.cond_br %anyn, ^done(%enomem : i64), ^decode
  ^decode:
    // Transparent screen, then the image's visible pixels decoded straight
    // into it (the image's words outside the screen are dropped, so the
    // scratch is bounded by the data, not by the descriptor's size).
    %bytes = arith.muli %n, %c4 : i64
    %ms = llvm.call @memset(%out, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %d0 = arith.addi %mcsat, %c1 : i64
    func.call @copy_blocks(%buf, %d0, %data) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ctp = llvm.getelementptr %buf[%ctab] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @pal_words(%ctp, %ncol, %trans, %pal) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %cw, %ch = func.call @visible(%left, %top, %fw, %fh, %sw, %sh) : (i64, i64, i64, i64, i64, i64) -> (i64, i64)
    %ty = arith.muli %top, %sw : i64
    %o = arith.addi %ty, %left : i64
    %dst = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %vis0 = arith.cmpi ne, %cw, %c0 : i64
    %vis1 = arith.cmpi ne, %ch, %c0 : i64
    %vis = arith.andi %vis0, %vis1 : i1
    scf.if %vis {
      func.call @lzw(%data, %dlen, %min, %table, %dst, %sw, %fw, %fh, %cw, %ch, %interlaced, %pal)
          : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i1, !llvm.ptr) -> ()
    }
    cf.br ^done(%n : i64)
  ^done(%res: i64):
    func.call @freep(%data) : (!llvm.ptr) -> ()
    func.call @freep(%table) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func private @freep(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %is = llvm.icmp "eq" %p, %null : !llvm.ptr
    scf.if %is {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // Draws the fw x fh words at rgba (a decoded image) at (left, top) of the
  // sw x sh screen `out`, clipped to it: 0 words (transparent) leave the
  // screen's pixel.  O(fw fh).
  func.func private @blit(%rgba: !llvm.ptr, %fw: i64, %fh: i64, %left: i64, %top: i64,
                          %out: !llvm.ptr, %sw: i64, %sh: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %r = arith.addi %left, %fw : i64
    %b = arith.addi %top, %fh : i64
    %xe = arith.minui %r, %sw : i64
    %ye = arith.minui %b, %sh : i64
    %xe1 = arith.maxui %xe, %left : i64
    %ye1 = arith.maxui %ye, %top : i64
    %cw = arith.subi %xe1, %left : i64
    scf.for %y = %top to %ye1 step %c1 : i64 {
      %ry = arith.subi %y, %top : i64
      %srow = arith.muli %ry, %fw : i64
      %drow0 = arith.muli %y, %sw : i64
      %drow = arith.addi %drow0, %left : i64
      scf.for %x = %c0 to %cw step %c1 : i64 {
        %si = arith.addi %srow, %x : i64
        %sp = llvm.getelementptr %rgba[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %sp : !llvm.ptr -> i32
        %set = arith.cmpi ne, %v, %z32 : i32
        scf.if %set {
          %di = arith.addi %drow, %x : i64
          %dp = llvm.getelementptr %out[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %v, %dp : i32, !llvm.ptr
        }
      }
    }
    return
  }

  //===-- animation -------------------------------------------------------===//

  // The fw x fh image at (left, top) clipped to the screen: (x0, y0, x1, y1).
  func.func private @clip(%a: !llvm.ptr, %left: i64, %top: i64, %fw: i64, %fh: i64) -> (i64, i64, i64, i64) {
    %sw = layout.load %a, @gif_anim::@sw : !llvm.ptr -> i64
    %sh = layout.load %a, @gif_anim::@sh : !llvm.ptr -> i64
    %r = arith.addi %left, %fw : i64
    %b = arith.addi %top, %fh : i64
    %x0 = arith.minui %left, %sw : i64
    %y0 = arith.minui %top, %sh : i64
    %x1 = arith.minui %r, %sw : i64
    %y1 = arith.minui %b, %sh : i64
    return %x0, %y0, %x1, %y1 : i64, i64, i64, i64
  }

  // Copies the clipped rectangle between the canvas and the compact saved
  // region (row stride x1 - x0): to_saved true saves, false restores.
  func.func private @rect_copy(%a: !llvm.ptr, %left: i64, %top: i64, %fw: i64, %fh: i64, %to_saved: i1) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %x0, %y0, %x1, %y1 = func.call @clip(%a, %left, %top, %fw, %fh) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %sw = layout.load %a, @gif_anim::@sw : !llvm.ptr -> i64
    %cv = layout.load %a, @gif_anim::@canvas : !llvm.ptr -> !llvm.ptr
    %sv = layout.load %a, @gif_anim::@saved : !llvm.ptr -> !llvm.ptr
    %cw = arith.subi %x1, %x0 : i64
    %rb = arith.muli %cw, %c4 : i64
    scf.for %y = %y0 to %y1 step %c1 : i64 {
      %row = arith.muli %y, %sw : i64
      %ci = arith.addi %row, %x0 : i64
      %cp = llvm.getelementptr %cv[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %ry = arith.subi %y, %y0 : i64
      %si = arith.muli %ry, %cw : i64
      %sp = llvm.getelementptr %sv[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      scf.if %to_saved {
        %m = llvm.call @memcpy(%sp, %cp, %rb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      } else {
        %m = llvm.call @memcpy(%cp, %sp, %rb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    return
  }

  // Clears the clipped rectangle of the canvas to transparent black.
  func.func private @rect_clear(%a: !llvm.ptr, %left: i64, %top: i64, %fw: i64, %fh: i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %x0, %y0, %x1, %y1 = func.call @clip(%a, %left, %top, %fw, %fh) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %sw = layout.load %a, @gif_anim::@sw : !llvm.ptr -> i64
    %cv = layout.load %a, @gif_anim::@canvas : !llvm.ptr -> !llvm.ptr
    %cw = arith.subi %x1, %x0 : i64
    %rb = arith.muli %cw, %c4 : i64
    scf.for %y = %y0 to %y1 step %c1 : i64 {
      %row = arith.muli %y, %sw : i64
      %ci = arith.addi %row, %x0 : i64
      %cp = llvm.getelementptr %cv[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %m = llvm.call @memset(%cp, %z8, %rb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    return
  }

  // Makes the scratch buffer at field (pointer, capacity) hold n bytes;
  // false when out of memory.
  func.func private @reserve(%pp: !llvm.ptr, %capp: !llvm.ptr, %n: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %cap = llvm.load %capp : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %n, %cap : i64
    %r = scf.if %fits -> (i1) {
      scf.yield %t : i1
    } else {
      %old = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      func.call @freep(%old) : (!llvm.ptr) -> ()
      %nb = arith.maxui %n, %c1 : i64
      %p = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %ok = llvm.icmp "ne" %p, %null : !llvm.ptr
      %c0 = arith.constant 0 : i64
      %ncap = arith.select %ok, %nb, %c0 : i64
      llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
      llvm.store %ncap, %capp : i64, !llvm.ptr
      scf.yield %ok : i1
    }
    return %r : i1
  }

  func.func @gif_anim_free(%a: !llvm.ptr) {
    %u = layout.load %a, @gif_anim::@units : !llvm.ptr -> !llvm.ptr
    %cv = layout.load %a, @gif_anim::@canvas : !llvm.ptr -> !llvm.ptr
    %sv = layout.load %a, @gif_anim::@saved : !llvm.ptr -> !llvm.ptr
    func.call @freep(%u) : (!llvm.ptr) -> ()
    func.call @freep(%cv) : (!llvm.ptr) -> ()
    func.call @freep(%sv) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return
  }

  // Whether the image whose descriptor fields start at desc covers the
  // whole sw x sh screen.
  func.func private @full(%buf: !llvm.ptr, %desc: i64, %sw: i64, %sh: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %l = func.call @le16(%buf, %desc) : (!llvm.ptr, i64) -> i64
    %d2 = arith.addi %desc, %c2 : i64
    %t = func.call @le16(%buf, %d2) : (!llvm.ptr, i64) -> i64
    %d4 = arith.addi %desc, %c4 : i64
    %w = func.call @le16(%buf, %d4) : (!llvm.ptr, i64) -> i64
    %d6 = arith.addi %desc, %c6 : i64
    %h = func.call @le16(%buf, %d6) : (!llvm.ptr, i64) -> i64
    %l0 = arith.cmpi eq, %l, %c0 : i64
    %t0 = arith.cmpi eq, %t, %c0 : i64
    %wf = arith.cmpi uge, %w, %sw : i64
    %hf = arith.cmpi uge, %h, %sh : i64
    %a = arith.andi %l0, %t0 : i1
    %b = arith.andi %wf, %hf : i1
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @gif_anim_new(%buf: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %img = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %r0 = func.call @walk(%buf, %len, %info, %img, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ok0 = arith.cmpi eq, %r0, %c0 : i64
    cf.cond_br %ok0, ^alloc, ^none
  ^alloc:
    %sw = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %sh = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %frames = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %loop = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %asz = layout.size @gif_anim
    %a = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
    %anull = llvm.icmp "eq" %a, %null : !llvm.ptr
    cf.cond_br %anull, ^none, ^bufs
  ^bufs:
    %usz = layout.size @gif_unit
    %nu = arith.maxui %frames, %c1 : i64
    %ub = arith.muli %nu, %usz : i64
    %units = llvm.call @alloc_zeroed(%ub) : (i64) -> !llvm.ptr
    %n = arith.muli %sw, %sh : i64
    %nb = arith.muli %n, %c4 : i64
    %canvas = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %saved = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    layout.store %units, %a, @gif_anim::@units : !llvm.ptr, !llvm.ptr
    layout.store %canvas, %a, @gif_anim::@canvas : !llvm.ptr, !llvm.ptr
    layout.store %saved, %a, @gif_anim::@saved : !llvm.ptr, !llvm.ptr
    %e1 = llvm.icmp "eq" %units, %null : !llvm.ptr
    %e2 = llvm.icmp "eq" %canvas, %null : !llvm.ptr
    %e3 = llvm.icmp "eq" %saved, %null : !llvm.ptr
    %e12 = arith.ori %e1, %e2 : i1
    %oom = arith.ori %e12, %e3 : i1
    cf.cond_br %oom, ^fail(%a : !llvm.ptr), ^index
  ^index:
    %r1 = func.call @walk(%buf, %len, %info, %img, %units) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    layout.store %sw, %a, @gif_anim::@sw : i64, !llvm.ptr
    layout.store %sh, %a, @gif_anim::@sh : i64, !llvm.ptr
    layout.store %loop, %a, @gif_anim::@loop : i64, !llvm.ptr
    layout.store %frames, %a, @gif_anim::@frames : i64, !llvm.ptr
    // The global colour table (the walk checked it lies inside len).
    %packed = func.call @b8(%buf, %c10) : (!llvm.ptr, i64) -> i64
    %gct = func.call @table_bytes(%packed) : (i64) -> i64
    %gcn = arith.divui %gct, %c3 : i64
    layout.store %gcn, %a, @gif_anim::@gct_n : i64, !llvm.ptr
    %gdst = layout.addr %a, @gif_anim::@gct : !llvm.ptr
    %gsrc = llvm.getelementptr %buf[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%gdst, %gsrc, %gct) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Key frames: the first; one that covers the screen without a
    // transparent index; one after a full-screen image disposed to the
    // background (the canvas is then clear).
    %f = arith.constant false
    %last:2 = scf.for %i = %c0 to %frames step %c1 iter_args(%pfull = %f, %pdisp = %c0) -> (i1, i64) : i64 {
      %u = func.call @unit_at(%units, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %desc = layout.load %u, @gif_unit::@desc : !llvm.ptr -> i64
      %tr = layout.load %u, @gif_unit::@trans : !llvm.ptr -> i64
      %ds = layout.load %u, @gif_unit::@disposal : !llvm.ptr -> i64
      %full = func.call @full(%buf, %desc, %sw, %sh) : (!llvm.ptr, i64, i64, i64) -> i1
      %opq = arith.cmpi slt, %tr, %c0 : i64
      %cover = arith.andi %full, %opq : i1
      %p2 = arith.cmpi eq, %pdisp, %c2 : i64
      %cleared = arith.andi %pfull, %p2 : i1
      %first = arith.cmpi eq, %i, %c0 : i64
      %k0 = arith.ori %first, %cover : i1
      %k1 = arith.ori %k0, %cleared : i1
      %key = arith.extui %k1 : i1 to i64
      layout.store %key, %u, @gif_unit::@key : i64, !llvm.ptr
      scf.yield %full, %ds : i1, i64
    }
    return %a : !llvm.ptr
  ^fail(%x: !llvm.ptr):
    func.call @gif_anim_free(%x) : (!llvm.ptr) -> ()
    cf.br ^none
  ^none:
    return %null : !llvm.ptr
  }

  func.func @gif_anim_info(%a: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %sw = layout.load %a, @gif_anim::@sw : !llvm.ptr -> i64
    %sh = layout.load %a, @gif_anim::@sh : !llvm.ptr -> i64
    %n = layout.load %a, @gif_anim::@frames : !llvm.ptr -> i64
    %l = layout.load %a, @gif_anim::@loop : !llvm.ptr -> i64
    func.call @st(%out, %c0, %sw) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %sh) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %n) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c3, %l) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @gif_anim_unit(%a: !llvm.ptr, %i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %n = layout.load %a, @gif_anim::@frames : !llvm.ptr -> i64
    %in = arith.cmpi ult, %i, %n : i64
    cf.cond_br %in, ^get, ^bad
  ^get:
    %units = layout.load %a, @gif_anim::@units : !llvm.ptr -> !llvm.ptr
    %u = func.call @unit_at(%units, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %off = layout.load %u, @gif_unit::@off : !llvm.ptr -> i64
    %len = layout.load %u, @gif_unit::@len : !llvm.ptr -> i64
    %d = layout.load %u, @gif_unit::@delay_cs : !llvm.ptr -> i64
    %k = layout.load %u, @gif_unit::@key : !llvm.ptr -> i64
    func.call @st(%out, %c0, %off) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %len) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %d) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c3, %k) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @gif_dec_new() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %dsz = layout.size @gif_dec
    %d = llvm.call @alloc_zeroed(%dsz) : (i64) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %dn, ^ret(%null : !llvm.ptr), ^table
  ^table:
    %ok = func.call @dec_table(%d) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^ret(%d : !llvm.ptr), ^fail
  ^fail:
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @gif_dec_free(%d: !llvm.ptr) {
    func.call @dec_release(%d) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  // The LZW table of a zeroed decoder record; false when out of memory.
  func.func private @dec_table(%d: !llvm.ptr) -> i1 {
    // 4096 entries of 4 x i16 (t_set).
    %tbytes = arith.constant 32768 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @alloc(%tbytes) : (i64) -> !llvm.ptr
    layout.store %t, %d, @gif_dec::@table : !llvm.ptr, !llvm.ptr
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    return %ok : i1
  }

  // Frees a decoder record's buffers (not the record).
  func.func private @dec_release(%d: !llvm.ptr) {
    %tb = layout.load %d, @gif_dec::@table : !llvm.ptr -> !llvm.ptr
    %dt = layout.load %d, @gif_dec::@data : !llvm.ptr -> !llvm.ptr
    %rg = layout.load %d, @gif_dec::@rgba : !llvm.ptr -> !llvm.ptr
    func.call @freep(%tb) : (!llvm.ptr) -> ()
    func.call @freep(%dt) : (!llvm.ptr) -> ()
    func.call @freep(%rg) : (!llvm.ptr) -> ()
    return
  }

  func.func @gif_anim_decode_unit(%a: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    cf.br ^loop(%c0, %cm1, %c0, %c0 : i64, i64, i64, i64)
  ^loop(%pos: i64, %trans: i64, %delay: i64, %disp: i64):
    %inb = arith.cmpi ult, %pos, %len : i64
    cf.cond_br %inb, ^block, ^ret(%einval : i64)
  ^block:
    %intro = func.call @b8(%buf, %pos) : (!llvm.ptr, i64) -> i64
    %p1 = arith.addi %pos, %c1 : i64
    cf.switch %intro : i64, [
      default: ^ret(%einval : i64),
      33: ^ext,
      44: ^image
    ]
  ^ext:
    %lin = arith.cmpi ult, %p1, %len : i64
    cf.cond_br %lin, ^label, ^ret(%einval : i64)
  ^label:
    %label = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
    %p2 = arith.addi %p1, %c1 : i64
    %sk:2 = func.call @skip_blocks(%buf, %len, %p2) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %skbad = arith.cmpi slt, %sk#0, %c0 : i64
    cf.cond_br %skbad, ^ret(%einval : i64), ^extkind
  ^extkind:
    %gce = arith.constant 249 : i64
    %isgce = arith.cmpi eq, %label, %gce : i64
    cf.cond_br %isgce, ^gce, ^loop(%sk#0, %trans, %delay, %disp : i64, i64, i64, i64)
  ^gce:
    %g:3 = func.call @gce_fields(%buf, %p2) : (!llvm.ptr, i64) -> (i64, i64, i64)
    cf.br ^loop(%sk#0, %g#0, %g#1, %g#2 : i64, i64, i64, i64)
  ^image:
    %dend = arith.addi %p1, %c10 : i64
    %din = arith.cmpi ule, %dend, %len : i64
    cf.cond_br %din, ^desc, ^ret(%einval : i64)
  ^desc:
    %left = func.call @le16(%buf, %p1) : (!llvm.ptr, i64) -> i64
    %d2 = arith.addi %p1, %c2 : i64
    %top = func.call @le16(%buf, %d2) : (!llvm.ptr, i64) -> i64
    %d4 = arith.addi %p1, %c4 : i64
    %fw = func.call @le16(%buf, %d4) : (!llvm.ptr, i64) -> i64
    %d6 = arith.addi %p1, %c6 : i64
    %fh = func.call @le16(%buf, %d6) : (!llvm.ptr, i64) -> i64
    %pk = arith.addi %p1, %c8 : i64
    %ipacked = func.call @b8(%buf, %pk) : (!llvm.ptr, i64) -> i64
    %ilb = arith.andi %ipacked, %c64 : i64
    %interlaced = arith.cmpi ne, %ilb, %c0 : i64
    %lct = func.call @table_bytes(%ipacked) : (i64) -> i64
    %ct = arith.addi %pk, %c1 : i64
    %mcs = arith.addi %ct, %lct : i64
    %mcsin = arith.cmpi ult, %mcs, %len : i64
    cf.cond_br %mcsin, ^data, ^ret(%einval : i64)
  ^data:
    %min = func.call @b8(%buf, %mcs) : (!llvm.ptr, i64) -> i64
    %m2 = arith.cmpi uge, %min, %c2 : i64
    %m8 = arith.cmpi ule, %min, %c8 : i64
    %mok = arith.andi %m2, %m8 : i1
    %d0 = arith.addi %mcs, %c1 : i64
    %ib:2 = func.call @skip_blocks(%buf, %len, %d0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ibok = arith.cmpi sge, %ib#0, %c0 : i64
    %vok = arith.andi %mok, %ibok : i1
    cf.cond_br %vok, ^scratch, ^ret(%einval : i64)
  ^scratch:
    // Only the part of the image on the screen is kept: the scratch is
    // bounded by the screen gif_anim_new accepted, not by the descriptor.
    %sw = layout.load %a, @gif_anim::@sw : !llvm.ptr -> i64
    %sh = layout.load %a, @gif_anim::@sh : !llvm.ptr -> i64
    %cw, %ch = func.call @visible(%left, %top, %fw, %fh, %sw, %sh) : (i64, i64, i64, i64, i64, i64) -> (i64, i64)
    %fn = arith.muli %cw, %ch : i64
    %fb = arith.muli %fn, %c4 : i64
    %dp = layout.addr %d, @gif_dec::@data : !llvm.ptr
    %dc = layout.addr %d, @gif_dec::@data_cap : !llvm.ptr
    %rp = layout.addr %d, @gif_dec::@rgba : !llvm.ptr
    %rcap = layout.addr %d, @gif_dec::@rgba_cap : !llvm.ptr
    %okd = func.call @reserve(%dp, %dc, %ib#1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %okp = func.call @reserve(%rp, %rcap, %fb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %okr = arith.andi %okd, %okp : i1
    cf.cond_br %okr, ^decode, ^ret(%enomem : i64)
  ^decode:
    %data = llvm.load %dp : !llvm.ptr -> !llvm.ptr
    %rgba = llvm.load %rp : !llvm.ptr -> !llvm.ptr
    %table = layout.load %d, @gif_dec::@table : !llvm.ptr -> !llvm.ptr
    func.call @copy_blocks(%buf, %d0, %data) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %haslct = arith.cmpi ne, %lct, %c0 : i64
    %lctp = llvm.getelementptr %buf[%ct] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %gctp = layout.addr %a, @gif_anim::@gct : !llvm.ptr
    %gn = layout.load %a, @gif_anim::@gct_n : !llvm.ptr -> i64
    %ln = arith.divui %lct, %c3 : i64
    %ctab = arith.select %haslct, %lctp, %gctp : !llvm.ptr
    %ncol = arith.select %haslct, %ln, %gn : i64
    %c256 = arith.constant 256 : i64
    %pal = llvm.alloca %c256 x i32 : (i64) -> !llvm.ptr
    func.call @pal_words(%ctab, %ncol, %trans, %pal) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    // Pixels past the data stay transparent.
    %z8 = arith.constant 0 : i8
    %clr = llvm.call @memset(%rgba, %z8, %fb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %some = arith.cmpi ne, %fn, %c0 : i64
    scf.if %some {
      func.call @lzw(%data, %ib#1, %min, %table, %rgba, %cw, %fw, %fh, %cw, %ch, %interlaced, %pal)
          : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i1, !llvm.ptr) -> ()
    }
    layout.store %left, %d, @gif_dec::@left : i64, !llvm.ptr
    layout.store %top, %d, @gif_dec::@top : i64, !llvm.ptr
    layout.store %cw, %d, @gif_dec::@fw : i64, !llvm.ptr
    layout.store %ch, %d, @gif_dec::@fh : i64, !llvm.ptr
    layout.store %delay, %d, @gif_dec::@delay : i64, !llvm.ptr
    layout.store %disp, %d, @gif_dec::@disp : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @gif_anim_compose(%a: !llvm.ptr, %d: !llvm.ptr, %px: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %t = arith.constant true
    %f = arith.constant false
    // The previous frame's disposal (23.c.iv): 2 restores its area to the
    // background, shown transparent as browsers do; 3 to what was there
    // before it.  0 (none) and 1 (keep) leave the canvas.
    %pd = layout.load %a, @gif_anim::@pdisp : !llvm.ptr -> i64
    %ppx = layout.load %a, @gif_anim::@px : !llvm.ptr -> i64
    %ppy = layout.load %a, @gif_anim::@py : !llvm.ptr -> i64
    %ppw = layout.load %a, @gif_anim::@pw : !llvm.ptr -> i64
    %pph = layout.load %a, @gif_anim::@ph : !llvm.ptr -> i64
    %is2 = arith.cmpi eq, %pd, %c2 : i64
    %is3 = arith.cmpi eq, %pd, %c3 : i64
    scf.if %is2 {
      func.call @rect_clear(%a, %ppx, %ppy, %ppw, %pph) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    scf.if %is3 {
      func.call @rect_copy(%a, %ppx, %ppy, %ppw, %pph, %f) : (!llvm.ptr, i64, i64, i64, i64, i1) -> ()
    }
    %left = layout.load %d, @gif_dec::@left : !llvm.ptr -> i64
    %top = layout.load %d, @gif_dec::@top : !llvm.ptr -> i64
    %fw = layout.load %d, @gif_dec::@fw : !llvm.ptr -> i64
    %fh = layout.load %d, @gif_dec::@fh : !llvm.ptr -> i64
    %disp = layout.load %d, @gif_dec::@disp : !llvm.ptr -> i64
    %delay = layout.load %d, @gif_dec::@delay : !llvm.ptr -> i64
    %rgba = layout.load %d, @gif_dec::@rgba : !llvm.ptr -> !llvm.ptr
    %save = arith.cmpi eq, %disp, %c3 : i64
    scf.if %save {
      func.call @rect_copy(%a, %left, %top, %fw, %fh, %t) : (!llvm.ptr, i64, i64, i64, i64, i1) -> ()
    }
    %sw = layout.load %a, @gif_anim::@sw : !llvm.ptr -> i64
    %sh = layout.load %a, @gif_anim::@sh : !llvm.ptr -> i64
    %cv = layout.load %a, @gif_anim::@canvas : !llvm.ptr -> !llvm.ptr
    func.call @blit(%rgba, %fw, %fh, %left, %top, %cv, %sw, %sh) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> ()
    layout.store %disp, %a, @gif_anim::@pdisp : i64, !llvm.ptr
    layout.store %left, %a, @gif_anim::@px : i64, !llvm.ptr
    layout.store %top, %a, @gif_anim::@py : i64, !llvm.ptr
    layout.store %fw, %a, @gif_anim::@pw : i64, !llvm.ptr
    layout.store %fh, %a, @gif_anim::@ph : i64, !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.icmp "ne" %px, %null : !llvm.ptr
    scf.if %out {
      %n = arith.muli %sw, %sh : i64
      %nb = arith.muli %n, %c4 : i64
      %m = llvm.call @memcpy(%px, %cv, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %delay : i64
  }
}
