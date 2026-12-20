// Piece table: an editable byte string kept as a sequence of pieces, each
// a span of either an immutable source text or an append-only add buffer
// (J. Strother Moore's and Bravo's structure; C. Crowley, "Data
// Structures for Text Sequences", 1998, §6; the piece tree of VS Code,
// 2018, is the same with the pieces in a balanced tree).  The shell's line
// editor holds its line in one (apps/lineedit.mlir): recalling a history
// entry of any length is one piece pointing at the entry (no copy),
// typing at the end of the last insertion extends its piece, and an edit
// anywhere splits at most one piece.
//
// The pieces are a flat array: an edit that finds more than
// PT_PIECES_MAX first compacts the text into one new add-buffer piece
// (O(len); an edit adds at most two pieces), so locating a position is a scan of at most PT_PIECES_MAX
// pieces and an edit costs O(PT_PIECES_MAX + n) plus the compaction,
// amortised O(len / PT_PIECES_MAX) per edit.  A command line has few
// pieces; the bound replaces the tree, keeping one structure for short
// and long lines alike.
//
// Layout: @piecetab, @piece (guest/layout/piecetab.mlir).
//
// API (errors negative errno):
//   pt_create() -> pt | null          pt_destroy(pt)
//   pt_clear(pt)                      empty text
//   pt_load(pt, src, n)               the text becomes src[0, n), held by
//       reference (no copy, no allocation): src must stay unchanged until
//       the next pt_load, pt_clear or compaction drops it (pt_insert /
//       pt_delete may compact)
//   pt_len(pt) -> length
//   pt_insert(pt, pos, p, n) -> 0 | -ENOMEM (text unchanged) | -EINVAL
//       (pos > len)
//   pt_delete(pt, pos, n) -> 0 | -EINVAL (range past the end) | -ENOMEM
//       (compaction failed; the text is unchanged)
//   pt_copy(pt, from, to, out) -> to - from   text[from, to) into out
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func private @piece(%pt: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %arr = layout.load %pt, @piecetab::@pieces : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, i64)>
    return %p : !llvm.ptr
  }

  // Address of the piece's first byte.
  func.func private @piece_data(%pt: !llvm.ptr, %pc: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %base = layout.load %pc, @piece::@base : !llvm.ptr -> !llvm.ptr
    %off = layout.load %pc, @piece::@off : !llvm.ptr -> i64
    %isadd = llvm.icmp "eq" %base, %null : !llvm.ptr
    %add = layout.load %pt, @piecetab::@add : !llvm.ptr -> !llvm.ptr
    %b = arith.select %isadd, %add, %base : !llvm.ptr
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @set_piece(%pc: !llvm.ptr, %base: !llvm.ptr, %off: i64, %len: i64) {
    layout.store %base, %pc, @piece::@base : !llvm.ptr, !llvm.ptr
    layout.store %off, %pc, @piece::@off : i64, !llvm.ptr
    layout.store %len, %pc, @piece::@len : i64, !llvm.ptr
    return
  }

  // Opens k free entries at index i (entries i.. move up by k).
  func.func private @open_at(%pt: !llvm.ptr, %i: i64, %k: i64) {
    %c24 = arith.constant 24 : i64
    %n = layout.load %pt, @piecetab::@count : !llvm.ptr -> i64
    %src = func.call @piece(%pt, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %j = arith.addi %i, %k : i64
    %dst = func.call @piece(%pt, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = arith.subi %n, %i : i64
    %bytes = arith.muli %m, %c24 : i64
    %x = llvm.call @memmove(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n2 = arith.addi %n, %k : i64
    layout.store %n2, %pt, @piecetab::@count : i64, !llvm.ptr
    return
  }

  // Removes entry i.
  func.func private @remove_at(%pt: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %n = layout.load %pt, @piecetab::@count : !llvm.ptr -> i64
    %dst = func.call @piece(%pt, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %j = arith.addi %i, %c1 : i64
    %src = func.call @piece(%pt, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = arith.subi %n, %j : i64
    %bytes = arith.muli %m, %c24 : i64
    %x = llvm.call @memmove(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n2 = arith.subi %n, %c1 : i64
    layout.store %n2, %pt, @piecetab::@count : i64, !llvm.ptr
    return
  }

  // (piece index, offset in it) of text position pos; (count, 0) at the
  // end.  O(count).
  func.func private @locate(%pt: !llvm.ptr, %pos: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %pt, @piecetab::@count : !llvm.ptr -> i64
    %r:2 = scf.while (%i = %c0, %start = %c0) : (i64, i64) -> (i64, i64) {
      %in = arith.cmpi ult, %i, %n : i64
      %go = scf.if %in -> (i1) {
        %pc = func.call @piece(%pt, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %l = layout.load %pc, @piece::@len : !llvm.ptr -> i64
        %end = arith.addi %start, %l : i64
        %past = arith.cmpi uge, %pos, %end : i64
        scf.yield %past : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i, %start : i64, i64
    } do {
    ^bb0(%i2: i64, %s2: i64):
      %pc = func.call @piece(%pt, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = layout.load %pc, @piece::@len : !llvm.ptr -> i64
      %i3 = arith.addi %i2, %c1 : i64
      %s3 = arith.addi %s2, %l : i64
      scf.yield %i3, %s3 : i64, i64
    }
    %o = arith.subi %pos, %r#1 : i64
    return %r#0, %o : i64, i64
  }

  // Appends p[0, n) to the add buffer (doubling it); its offset or -ENOMEM.
  func.func private @add_bytes(%pt: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = layout.load %pt, @piecetab::@add_len : !llvm.ptr -> i64
    %cap = layout.load %pt, @piecetab::@add_cap : !llvm.ptr -> i64
    %need = arith.addi %len, %n : i64
    %grow = arith.cmpi ugt, %need, %cap : i64
    cf.cond_br %grow, ^grow, ^copy
  ^grow:
    %c0cap = arith.maxui %cap, %c64 : i64
    %ncap = scf.while (%c = %c0cap) : (i64) -> i64 {
      %small = arith.cmpi ult, %c, %need : i64
      scf.condition(%small) %c : i64
    } do {
    ^bb0(%c2: i64):
      %d = arith.shli %c2, %c1 : i64
      scf.yield %d : i64
    }
    %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^move
  ^move:
    %ob = layout.load %pt, @piecetab::@add : !llvm.ptr -> !llvm.ptr
    %x = llvm.call @memcpy(%nb, %ob, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    layout.store %nb, %pt, @piecetab::@add : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %pt, @piecetab::@add_cap : i64, !llvm.ptr
    cf.br ^copy
  ^copy:
    %b = layout.load %pt, @piecetab::@add : !llvm.ptr -> !llvm.ptr
    %d = llvm.getelementptr %b[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %y = llvm.call @memcpy(%d, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %need, %pt, @piecetab::@add_len : i64, !llvm.ptr
    cf.br ^ret(%len : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @pt_create() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.size @piecetab
    %cap = layout.constant @PT_PIECES_CAP
    %psize = layout.size @piece
    %abytes = arith.muli %cap, %psize : i64
    %pt = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %arr = llvm.call @alloc(%abytes) : (i64) -> !llvm.ptr
    %o1 = llvm.icmp "ne" %pt, %null : !llvm.ptr
    %o2 = llvm.icmp "ne" %arr, %null : !llvm.ptr
    %ok = arith.andi %o1, %o2 : i1
    %r = scf.if %ok -> (!llvm.ptr) {
      layout.store %arr, %pt, @piecetab::@pieces : !llvm.ptr, !llvm.ptr
      scf.yield %pt : !llvm.ptr
    } else {
      llvm.call @free(%pt) : (!llvm.ptr) -> ()
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @pt_destroy(%pt: !llvm.ptr) {
    %add = layout.load %pt, @piecetab::@add : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%add) : (!llvm.ptr) -> ()
    %arr = layout.load %pt, @piecetab::@pieces : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%arr) : (!llvm.ptr) -> ()
    llvm.call @free(%pt) : (!llvm.ptr) -> ()
    return
  }

  func.func @pt_clear(%pt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %pt, @piecetab::@count : i64, !llvm.ptr
    layout.store %c0, %pt, @piecetab::@len : i64, !llvm.ptr
    layout.store %c0, %pt, @piecetab::@add_len : i64, !llvm.ptr
    return
  }

  func.func @pt_load(%pt: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @pt_clear(%pt) : (!llvm.ptr) -> ()
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      %pc = func.call @piece(%pt, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_piece(%pc, %src, %c0, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      layout.store %c1, %pt, @piecetab::@count : i64, !llvm.ptr
      layout.store %n, %pt, @piecetab::@len : i64, !llvm.ptr
    }
    return
  }

  func.func @pt_len(%pt: !llvm.ptr) -> i64 {
    %n = layout.load %pt, @piecetab::@len : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @pt_copy(%pt: !llvm.ptr, %from: i64, %to: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %pt, @piecetab::@count : !llvm.ptr -> i64
    %loc:2 = func.call @locate(%pt, %from) : (!llvm.ptr, i64) -> (i64, i64)
    %want = arith.subi %to, %from : i64
    // (piece, offset in it, bytes copied)
    %r:3 = scf.while (%i = %loc#0, %o = %loc#1, %done = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %done, %want : i64
      %in = arith.cmpi ult, %i, %n : i64
      %go = arith.andi %more, %in : i1
      scf.condition(%go) %i, %o, %done : i64, i64, i64
    } do {
    ^bb0(%i2: i64, %o2: i64, %d2: i64):
      %pc = func.call @piece(%pt, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = layout.load %pc, @piece::@len : !llvm.ptr -> i64
      %data = func.call @piece_data(%pt, %pc) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %avail = arith.subi %l, %o2 : i64
      %left = arith.subi %want, %d2 : i64
      %k = arith.minui %avail, %left : i64
      %src = llvm.getelementptr %data[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.getelementptr %out[%d2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @memcpy(%dst, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %i3 = arith.addi %i2, %c1 : i64
      %d3 = arith.addi %d2, %k : i64
      scf.yield %i3, %c0, %d3 : i64, i64, i64
    }
    return %r#2 : i64
  }

  // More than PT_PIECES_MAX pieces: the whole text becomes one piece of a
  // fresh add buffer.  0 or -ENOMEM (the table is unchanged then).
  func.func private @compact(%pt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @PT_PIECES_MAX
    %n = layout.load %pt, @piecetab::@count : !llvm.ptr -> i64
    %many = arith.cmpi ugt, %n, %max : i64
    cf.cond_br %many, ^copy, ^ret(%c0 : i64)
  ^copy:
    %len = layout.load %pt, @piecetab::@len : !llvm.ptr -> i64
    %cap = arith.maxui %len, %c1 : i64
    %nb = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^swap
  ^swap:
    %k = func.call @pt_copy(%pt, %c0, %len, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ob = layout.load %pt, @piecetab::@add : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    layout.store %nb, %pt, @piecetab::@add : !llvm.ptr, !llvm.ptr
    layout.store %len, %pt, @piecetab::@add_len : i64, !llvm.ptr
    layout.store %cap, %pt, @piecetab::@add_cap : i64, !llvm.ptr
    %pc = func.call @piece(%pt, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @set_piece(%pc, %null, %c0, %len) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    layout.store %c1, %pt, @piecetab::@count : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @pt_insert(%pt: !llvm.ptr, %pos: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = layout.load %pt, @piecetab::@len : !llvm.ptr -> i64
    %bad = arith.cmpi ugt, %pos, %len : i64
    cf.cond_br %bad, ^ret(%einval : i64), ^empty
  ^empty:
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^room
  ^room:
    %cpt = func.call @compact(%pt) : (!llvm.ptr) -> i64
    %cbad = arith.cmpi ne, %cpt, %c0 : i64
    cf.cond_br %cbad, ^ret(%cpt : i64), ^add
  ^add:
    %addlen0 = layout.load %pt, @piecetab::@add_len : !llvm.ptr -> i64
    %off = func.call @add_bytes(%pt, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %oom = arith.cmpi slt, %off, %c0 : i64
    cf.cond_br %oom, ^ret(%off : i64), ^place
  ^place:
    %loc:2 = func.call @locate(%pt, %pos) : (!llvm.ptr, i64) -> (i64, i64)
    %atstart = arith.cmpi eq, %loc#1, %c0 : i64
    %hasprev = arith.cmpi ugt, %loc#0, %c0 : i64
    %canjoin = arith.andi %atstart, %hasprev : i1
    cf.cond_br %canjoin, ^tryjoin, ^split
  ^tryjoin:
    // Typing on: the piece before ends where the add buffer ended.
    %im1 = arith.subi %loc#0, %c1 : i64
    %prev = func.call @piece(%pt, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
    %pb = layout.load %prev, @piece::@base : !llvm.ptr -> !llvm.ptr
    %po = layout.load %prev, @piece::@off : !llvm.ptr -> i64
    %pl = layout.load %prev, @piece::@len : !llvm.ptr -> i64
    %pend = arith.addi %po, %pl : i64
    %isadd = llvm.icmp "eq" %pb, %null : !llvm.ptr
    %tail = arith.cmpi eq, %pend, %addlen0 : i64
    %join = arith.andi %isadd, %tail : i1
    cf.cond_br %join, ^extend, ^split
  ^extend:
    %pl2 = arith.addi %pl, %n : i64
    layout.store %pl2, %prev, @piece::@len : i64, !llvm.ptr
    cf.br ^done
  ^split:
    cf.cond_br %atstart, ^before, ^middle
  ^before:
    func.call @open_at(%pt, %loc#0, %c1) : (!llvm.ptr, i64, i64) -> ()
    %np = func.call @piece(%pt, %loc#0) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @set_piece(%np, %null, %off, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^done
  ^middle:
    // Piece i splits into [0, o) and [o, len) around the new piece.
    func.call @open_at(%pt, %loc#0, %c2) : (!llvm.ptr, i64, i64) -> ()
    %left = func.call @piece(%pt, %loc#0) : (!llvm.ptr, i64) -> !llvm.ptr
    %i2 = arith.addi %loc#0, %c2 : i64
    %right = func.call @piece(%pt, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
    %lb = layout.load %left, @piece::@base : !llvm.ptr -> !llvm.ptr
    %lo = layout.load %left, @piece::@off : !llvm.ptr -> i64
    %ll = layout.load %left, @piece::@len : !llvm.ptr -> i64
    %ro = arith.addi %lo, %loc#1 : i64
    %rl = arith.subi %ll, %loc#1 : i64
    func.call @set_piece(%right, %lb, %ro, %rl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    layout.store %loc#1, %left, @piece::@len : i64, !llvm.ptr
    %i1 = arith.addi %loc#0, %c1 : i64
    %mid = func.call @piece(%pt, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @set_piece(%mid, %null, %off, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^done
  ^done:
    %len2 = arith.addi %len, %n : i64
    layout.store %len2, %pt, @piecetab::@len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @pt_delete(%pt: !llvm.ptr, %pos: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %len = layout.load %pt, @piecetab::@len : !llvm.ptr -> i64
    %end = arith.addi %pos, %n : i64
    %bad0 = arith.cmpi ugt, %end, %len : i64
    %wrap = arith.cmpi ult, %end, %pos : i64
    %bad = arith.ori %bad0, %wrap : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^room
  ^room:
    %cpt = func.call @compact(%pt) : (!llvm.ptr) -> i64
    %cbad = arith.cmpi ne, %cpt, %c0 : i64
    cf.cond_br %cbad, ^ret(%cpt : i64), ^find
  ^find:
    %loc:2 = func.call @locate(%pt, %pos) : (!llvm.ptr, i64) -> (i64, i64)
    cf.br ^loop(%loc#0, %loc#1, %n : i64, i64, i64)
  ^loop(%i: i64, %o: i64, %left: i64):
    %more = arith.cmpi ugt, %left, %c0 : i64
    cf.cond_br %more, ^cut, ^done
  ^cut:
    %pc = func.call @piece(%pt, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %pl = layout.load %pc, @piece::@len : !llvm.ptr -> i64
    %po = layout.load %pc, @piece::@off : !llvm.ptr -> i64
    %avail = arith.subi %pl, %o : i64
    %k = arith.minui %avail, %left : i64
    %left2 = arith.subi %left, %k : i64
    %front = arith.cmpi eq, %o, %c0 : i64
    %all = arith.cmpi eq, %k, %pl : i64
    %whole = arith.andi %front, %all : i1
    cf.cond_br %whole, ^drop, ^partial
  ^drop:
    func.call @remove_at(%pt, %i) : (!llvm.ptr, i64) -> ()
    cf.br ^loop(%i, %c0, %left2 : i64, i64, i64)
  ^partial:
    cf.cond_br %front, ^head, ^notfront
  ^head:
    %no = arith.addi %po, %k : i64
    %nl = arith.subi %pl, %k : i64
    layout.store %no, %pc, @piece::@off : i64, !llvm.ptr
    layout.store %nl, %pc, @piece::@len : i64, !llvm.ptr
    cf.br ^loop(%i, %c0, %left2 : i64, i64, i64)
  ^notfront:
    %oe = arith.addi %o, %k : i64
    %totail = arith.cmpi eq, %oe, %pl : i64
    cf.cond_br %totail, ^tail, ^hole
  ^tail:
    layout.store %o, %pc, @piece::@len : i64, !llvm.ptr
    %i1 = arith.addi %i, %c1 : i64
    cf.br ^loop(%i1, %c0, %left2 : i64, i64, i64)
  ^hole:
    // Inside one piece: it splits into [0, o) and [o + k, len).
    %pb = layout.load %pc, @piece::@base : !llvm.ptr -> !llvm.ptr
    %i1b = arith.addi %i, %c1 : i64
    func.call @open_at(%pt, %i1b, %c1) : (!llvm.ptr, i64, i64) -> ()
    %pc2 = func.call @piece(%pt, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %o, %pc2, @piece::@len : i64, !llvm.ptr
    %rp = func.call @piece(%pt, %i1b) : (!llvm.ptr, i64) -> !llvm.ptr
    %ro = arith.addi %po, %oe : i64
    %rl = arith.subi %pl, %oe : i64
    func.call @set_piece(%rp, %pb, %ro, %rl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^done
  ^done:
    %len2 = arith.subi %len, %n : i64
    layout.store %len2, %pt, @piecetab::@len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
