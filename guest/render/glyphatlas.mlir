// Glyph atlas: allocated caches of rasterised glyph coverage masks, kept
// in several pages separated by mask format and size class, keyed by (font,
// glyph, pixel size, subpixel phase).
//
// Pages (spec §16.3): grayscale masks (format 0, one byte per pixel) and
// subpixel masks (format 1: R, G, B display order; format 2: B, G, R;
// three bytes per pixel, render/glyphoutline.mlir) never share a page, and
// each format has a page for text up to 32 pixels per em (512 x 512, 1024
// entries) and one for larger sizes (1024 x 1024, 256 entries).  Pages are
// created on first use and published with a compare-and-swap.  Every page
// is an independent cache with its own lock, so eviction is local to the
// page that is full: other pages, formats and sizes keep their glyphs.
//
// Placement within a page is shelf packing (the "shelf next fit" family
// surveyed in J. Jylänki, "A Thousand Ways to Pack the Bin", 2010; used
// for glyph atlases by e.g. Mozilla's etagere): the page is cut into
// horizontal shelves whose height is the first glyph's height rounded up
// to 4 pixels; a glyph goes at the free end of the lowest shelf (best
// height fit) that is tall enough and has room, else on a new shelf below
// the last one.  Eviction is least-recently-used at shelf granularity, as
// Skia's GrDrawOpAtlas evicts whole plots: every hit or insertion stamps
// the glyph's shelf with a use clock, and when nothing fits, the unpinned
// shelf with the oldest stamp that is tall enough is emptied (its glyphs
// leave the cache) and refilled from its left end.  A glyph taller than
// every shelf reclaims page height by emptying unpinned shelves from the
// bottom of the page.  Running out of entry slots evicts the oldest
// unpinned shelf as well.
//
// Lookup is a hash table (keys mixed by mix64, lib/hash/mix.mlir) with
// separate chaining through the entries; buckets are a power of two at
// least twice the entry count, so chains are O(1) expected.  The key
// (glyph_key) is glyph | phase << 16 | num << 18 | den << 40 | font id <<
// 56 (glyph < 2^16, phase < 4, num < 2^22, den < 2^16, id < 2^8): a font
// unit is num / den pixels and the pen sits phase / 4 pixel right of a
// pixel boundary.
//
// Concurrency: a spin lock guards each page's tables, and no
// rasterisation happens under it (the tile pass draws text from every
// CPU at once; a miss under the lock serialised all of them on the
// page).  Acquire returns with the glyph's shelf pinned (its pin count
// raised), so the mask stays valid after the lock is released, while the
// caller composites it; release unpins it.  Pinned shelves are never
// evicted.  A miss fetches the decoded outline and its bounds outside the
// lock (render/glyphoutline.mlir's outline cache), then under the lock
// reserves an entry and its shelf region, links it into the hash as
// pending and pins its shelf, then rasterises outside the lock straight
// into the reserved region (disjoint from every other glyph's) with an
// accumulation buffer of its own, and publishes the entry with a release
// store of its ready flag (the WebRender / Skia pattern: placement
// serialised, rasterisation concurrent).  Another caller that finds the
// key pending yields until it is ready, so a glyph is still rasterised
// once per (glyph, size, format) while cached; two callers missing the
// same key at once both decode, and the second to take the lock takes the
// first one's entry.  Misses of different glyphs rasterise in parallel,
// e.g. the tiles of a frame of new text.
//
//   glyph_atlas_new(w, h, entries, format) -> page, or null when out of
//       memory or w, h, entries not positive, h not a multiple of 4 or
//       format not 0..2
//   glyph_key(font, g, num, den, phase) -> the key of that mask (the name
//       glyph_visit's callbacks get)
//   glyph_atlas_acquire(a, font, g, num, den, phase, m) -> entry >= 0 with the
//       mask in m (@glyph_mask in guest/layout/glyph.mlir: px, stride, w,
//       h, left, top; w pixels of 1 or 3 bytes per row), or -EINVAL (key
//       out of range or malformed glyph), -ENOENT (no pixels), -ENOMEM, or
//       -ENOSPC: larger than the page, or every evictable shelf pinned
//   glyph_atlas_release(a, entry)
//   glyph_pages_acquire(font, g, px, phase, format, m) -> handle >= 0
//       from the shared page for format and the size class of px pixels
//       per em (a font unit is px / unitsPerEm pixels), or -errno as
//       glyph_atlas_acquire
//   glyph_pages_release(handle)
// Hits are O(1) expected; a miss adds O(shelves) placement and the
// evicted shelf's entries under the lock, and the glyph's rasterisation
// outside it.  Space per page:
// w h bpp bytes plus O(entries + h / 4).
module {
  // The shared pages: index format * 2 + size class.
  llvm.mlir.global internal @text_pages() {alignment = 8 : i64} : !llvm.array<6 x ptr> {
    %0 = llvm.mlir.zero : !llvm.array<6 x ptr>
    llvm.return %0 : !llvm.array<6 x ptr>
  }
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  func.func private @mix64(i64) -> i64
  func.func private @go_outline_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @go_outline_release(i64, !llvm.ptr)
  func.func private @go_bounds(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @go_raster(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr)

  func.func private @shelf(%a: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %base = layout.load %a, @glyph_atlas::@shelves : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @glyph_shelf
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @entry(%a: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %base = layout.load %a, @glyph_atlas::@entries : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @glyph_entry
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @bucket(%a: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %bs = layout.load %a, @glyph_atlas::@buckets : !llvm.ptr -> !llvm.ptr
    %mask = layout.load %a, @glyph_atlas::@mask : !llvm.ptr -> i64
    %hv = func.call @mix64(%key) : (i64) -> i64
    %i = arith.andi %hv, %mask : i64
    %p = llvm.getelementptr %bs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @glyph_atlas_new(%w: i64, %h: i64, %n: i64, %fmt: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %np = arith.cmpi sgt, %n, %c0 : i64
    %h3 = arith.andi %h, %c3 : i64
    %h4 = arith.cmpi eq, %h3, %c0 : i64
    %v1 = arith.andi %wp, %hp : i1
    %v2 = arith.andi %np, %h4 : i1
    %f0 = arith.cmpi sge, %fmt, %c0 : i64
    %f2 = arith.cmpi sle, %fmt, %c2 : i64
    %fok = arith.andi %f0, %f2 : i1
    %v3 = arith.andi %v1, %v2 : i1
    %valid = arith.andi %v3, %fok : i1
    %r = scf.if %valid -> (!llvm.ptr) {
      %asz = layout.size @glyph_atlas
      %lcd = arith.cmpi ne, %fmt, %c0 : i64
      %bpp = arith.select %lcd, %c3, %c1 : i64
      %wb = arith.muli %w, %bpp : i64
      %ssz = layout.size @glyph_shelf
      %esz = layout.size @glyph_entry
      %ncap = arith.shrui %h, %c2 : i64
      %pbytes = arith.muli %wb, %h : i64
      %sbytes = arith.muli %ncap, %ssz : i64
      %ebytes = arith.muli %n, %esz : i64
      // Buckets: the power of two >= 2 n.
      %n2 = arith.muli %n, %c2 : i64
      %nb = scf.while (%b = %c1) : (i64) -> i64 {
        %small = arith.cmpi ult, %b, %n2 : i64
        scf.condition(%small) %b : i64
      } do {
      ^bb0(%b: i64):
        %b2 = arith.shli %b, %c1 : i64
        scf.yield %b2 : i64
      }
      %bbytes = arith.muli %nb, %c8 : i64
      %a = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
      %page = llvm.call @alloc_zeroed(%pbytes) : (i64) -> !llvm.ptr
      %shelves = llvm.call @alloc(%sbytes) : (i64) -> !llvm.ptr
      %entries = llvm.call @alloc(%ebytes) : (i64) -> !llvm.ptr
      %buckets = llvm.call @alloc(%bbytes) : (i64) -> !llvm.ptr
      %k1 = llvm.icmp "ne" %a, %null : !llvm.ptr
      %k2 = llvm.icmp "ne" %page, %null : !llvm.ptr
      %k3 = llvm.icmp "ne" %shelves, %null : !llvm.ptr
      %k4 = llvm.icmp "ne" %entries, %null : !llvm.ptr
      %k5 = llvm.icmp "ne" %buckets, %null : !llvm.ptr
      %k12 = arith.andi %k1, %k2 : i1
      %k34 = arith.andi %k3, %k4 : i1
      %k1234 = arith.andi %k12, %k34 : i1
      %all = arith.andi %k1234, %k5 : i1
      %res = scf.if %all -> (!llvm.ptr) {
        %mask = arith.subi %nb, %c1 : i64
        layout.store %page, %a, @glyph_atlas::@page : !llvm.ptr, !llvm.ptr
        layout.store %w, %a, @glyph_atlas::@width : i64, !llvm.ptr
        layout.store %bpp, %a, @glyph_atlas::@bpp : i64, !llvm.ptr
        layout.store %fmt, %a, @glyph_atlas::@format : i64, !llvm.ptr
        layout.store %h, %a, @glyph_atlas::@height : i64, !llvm.ptr
        layout.store %shelves, %a, @glyph_atlas::@shelves : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %a, @glyph_atlas::@shelf_cap : i64, !llvm.ptr
        layout.store %entries, %a, @glyph_atlas::@entries : !llvm.ptr, !llvm.ptr
        layout.store %n, %a, @glyph_atlas::@entry_cap : i64, !llvm.ptr
        layout.store %c0, %a, @glyph_atlas::@free : i64, !llvm.ptr
        layout.store %buckets, %a, @glyph_atlas::@buckets : !llvm.ptr, !llvm.ptr
        layout.store %mask, %a, @glyph_atlas::@mask : i64, !llvm.ptr
        scf.for %i = %c0 to %nb step %c1 : i64 {
          %bp = llvm.getelementptr %buckets[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %cm1, %bp : i64, !llvm.ptr
        }
        // Free list 0 -> 1 -> ... -> n - 1.
        %last = arith.subi %n, %c1 : i64
        scf.for %i = %c0 to %n step %c1 : i64 {
          %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %i1 = arith.addi %i, %c1 : i64
          %end = arith.cmpi eq, %i, %last : i64
          %nx = arith.select %end, %cm1, %i1 : i64
          layout.store %nx, %e, @glyph_entry::@snext : i64, !llvm.ptr
        }
        scf.yield %a : !llvm.ptr
      } else {
        scf.if %k1 {
          llvm.call @free(%a) : (!llvm.ptr) -> ()
        }
        scf.if %k2 {
          llvm.call @free(%page) : (!llvm.ptr) -> ()
        }
        scf.if %k3 {
          llvm.call @free(%shelves) : (!llvm.ptr) -> ()
        }
        scf.if %k4 {
          llvm.call @free(%entries) : (!llvm.ptr) -> ()
        }
        scf.if %k5 {
          llvm.call @free(%buckets) : (!llvm.ptr) -> ()
        }
        scf.yield %null : !llvm.ptr
      }
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @glyph_atlas_free(%a: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %page = layout.load %a, @glyph_atlas::@page : !llvm.ptr -> !llvm.ptr
    %shelves = layout.load %a, @glyph_atlas::@shelves : !llvm.ptr -> !llvm.ptr
    %entries = layout.load %a, @glyph_atlas::@entries : !llvm.ptr -> !llvm.ptr
    %buckets = layout.load %a, @glyph_atlas::@buckets : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%page) : (!llvm.ptr) -> ()
    llvm.call @free(%shelves) : (!llvm.ptr) -> ()
    llvm.call @free(%entries) : (!llvm.ptr) -> ()
    llvm.call @free(%buckets) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return
  }

  //===-- hash ----------------------------------------------------------===//

  // Entry holding key, or -1.
  func.func private @lookup(%a: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %bp = func.call @bucket(%a, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %first = llvm.load %bp : !llvm.ptr -> i64
    %r = scf.while (%i = %first) : (i64) -> i64 {
      %live = arith.cmpi sge, %i, %c0 : i64
      %miss = scf.if %live -> (i1) {
        %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = layout.load %e, @glyph_entry::@key : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %k, %key : i64
        scf.yield %ne : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      scf.condition(%miss) %i : i64
    } do {
    ^bb0(%i: i64):
      %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx = layout.load %e, @glyph_entry::@hnext : !llvm.ptr -> i64
      scf.yield %nx : i64
    }
    return %r : i64
  }

  // Unlinks entry i (present) from its bucket chain.
  func.func private @unhash(%a: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %key = layout.load %e, @glyph_entry::@key : !llvm.ptr -> i64
    %next = layout.load %e, @glyph_entry::@hnext : !llvm.ptr -> i64
    %bp = func.call @bucket(%a, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %first = llvm.load %bp : !llvm.ptr -> i64
    %head = arith.cmpi eq, %first, %i : i64
    scf.if %head {
      llvm.store %next, %bp : i64, !llvm.ptr
    } else {
      // The predecessor of i on the chain.
      %pred = scf.while (%j = %first) : (i64) -> i64 {
        %ej = func.call @entry(%a, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %nj = layout.load %ej, @glyph_entry::@hnext : !llvm.ptr -> i64
        %go = arith.cmpi ne, %nj, %i : i64
        scf.condition(%go) %j : i64
      } do {
      ^bb0(%j: i64):
        %ej = func.call @entry(%a, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %nj = layout.load %ej, @glyph_entry::@hnext : !llvm.ptr -> i64
        scf.yield %nj : i64
      }
      %ep = func.call @entry(%a, %pred) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %next, %ep, @glyph_entry::@hnext : i64, !llvm.ptr
    }
    return
  }

  //===-- shelves -------------------------------------------------------===//

  // Empties shelf s: its entries leave the hash and join the free list.
  func.func private @evict(%a: !llvm.ptr, %s: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %sp = func.call @shelf(%a, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %first = layout.load %sp, @glyph_shelf::@first : !llvm.ptr -> i64
    %done = scf.while (%i = %first) : (i64) -> i64 {
      %live = arith.cmpi sge, %i, %c0 : i64
      scf.condition(%live) %i : i64
    } do {
    ^bb0(%i: i64):
      %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx = layout.load %e, @glyph_entry::@snext : !llvm.ptr -> i64
      func.call @unhash(%a, %i) : (!llvm.ptr, i64) -> ()
      %fr = layout.load %a, @glyph_atlas::@free : !llvm.ptr -> i64
      layout.store %fr, %e, @glyph_entry::@snext : i64, !llvm.ptr
      layout.store %i, %a, @glyph_atlas::@free : i64, !llvm.ptr
      scf.yield %nx : i64
    }
    layout.store %cm1, %sp, @glyph_shelf::@first : i64, !llvm.ptr
    layout.store %c0, %sp, @glyph_shelf::@x : i64, !llvm.ptr
    return
  }

  // The unpinned shelf with the oldest stamp among those at least minh
  // tall (and, when used_only, holding entries), or -1.
  func.func private @lru(%a: !llvm.ptr, %minh: i64, %used_only: i1) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ns = layout.load %a, @glyph_atlas::@nshelves : !llvm.ptr -> i64
    %r:2 = scf.for %i = %c0 to %ns step %c1 iter_args(%best = %cm1, %bst = %c0) -> (i64, i64) : i64 {
      %sp = func.call @shelf(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sh = layout.load %sp, @glyph_shelf::@height : !llvm.ptr -> i64
      %pins = layout.load %sp, @glyph_shelf::@pins : !llvm.ptr -> i64
      %stamp = layout.load %sp, @glyph_shelf::@stamp : !llvm.ptr -> i64
      %first = layout.load %sp, @glyph_shelf::@first : !llvm.ptr -> i64
      %tall = arith.cmpi sge, %sh, %minh : i64
      %free = arith.cmpi eq, %pins, %c0 : i64
      %used = arith.cmpi sge, %first, %c0 : i64
      %nu = arith.xori %used_only, %true : i1
      %usable = arith.ori %used, %nu : i1
      %k0 = arith.andi %tall, %free : i1
      %k = arith.andi %k0, %usable : i1
      %none = arith.cmpi slt, %best, %c0 : i64
      %older = arith.cmpi ult, %stamp, %bst : i64
      %better = arith.ori %none, %older : i1
      %take = arith.andi %k, %better : i1
      %nb = arith.select %take, %i, %best : i64
      %ns2 = arith.select %take, %stamp, %bst : i64
      scf.yield %nb, %ns2 : i64, i64
    }
    return %r#0 : i64
  }

  // A shelf with room for a w x h glyph, or -1 (see the header).
  func.func private @place(%a: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %m4 = arith.constant -4 : i64
    %false = arith.constant false
    %pw = layout.load %a, @glyph_atlas::@width : !llvm.ptr -> i64
    %ph = layout.load %a, @glyph_atlas::@height : !llvm.ptr -> i64
    %ns = layout.load %a, @glyph_atlas::@nshelves : !llvm.ptr -> i64
    %h3 = arith.addi %h, %c3 : i64
    %hs = arith.andi %h3, %m4 : i64
    // Best height fit among shelves with room at their free end.
    %fit:2 = scf.for %i = %c0 to %ns step %c1 iter_args(%best = %cm1, %bh = %c0) -> (i64, i64) : i64 {
      %sp = func.call @shelf(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sh = layout.load %sp, @glyph_shelf::@height : !llvm.ptr -> i64
      %sx = layout.load %sp, @glyph_shelf::@x : !llvm.ptr -> i64
      %tall = arith.cmpi sge, %sh, %h : i64
      %right = arith.addi %sx, %w : i64
      %room = arith.cmpi sle, %right, %pw : i64
      %ok = arith.andi %tall, %room : i1
      %none = arith.cmpi slt, %best, %c0 : i64
      %lower = arith.cmpi slt, %sh, %bh : i64
      %better = arith.ori %none, %lower : i1
      %take = arith.andi %ok, %better : i1
      %nb = arith.select %take, %i, %best : i64
      %nh = arith.select %take, %sh, %bh : i64
      scf.yield %nb, %nh : i64, i64
    }
    %found = arith.cmpi sge, %fit#0, %c0 : i64
    %r = scf.if %found -> (i64) {
      scf.yield %fit#0 : i64
    } else {
      %old = func.call @lru(%a, %h, %false) : (!llvm.ptr, i64, i1) -> i64
      %grow = func.call @open_shelf(%a, %hs) : (!llvm.ptr, i64) -> i64
      %opened = arith.cmpi sge, %grow, %c0 : i64
      %r2 = scf.if %opened -> (i64) {
        scf.yield %grow : i64
      } else {
        %reuse = arith.cmpi sge, %old, %c0 : i64
        %r3 = scf.if %reuse -> (i64) {
          func.call @evict(%a, %old) : (!llvm.ptr, i64) -> ()
          scf.yield %old : i64
        } else {
          // Reclaim height from the bottom of the page.
          %r4 = scf.while (%k = %c0) : (i64) -> i64 {
            %n = layout.load %a, @glyph_atlas::@nshelves : !llvm.ptr -> i64
            %ny = layout.load %a, @glyph_atlas::@next_y : !llvm.ptr -> i64
            %bottom = arith.addi %ny, %hs : i64
            %short = arith.cmpi sgt, %bottom, %ph : i64
            %any = arith.cmpi sgt, %n, %c0 : i64
            %lastp = arith.subi %n, %c1 : i64
            %li = arith.select %any, %lastp, %c0 : i64
            %sp = func.call @shelf(%a, %li) : (!llvm.ptr, i64) -> !llvm.ptr
            %pins = layout.load %sp, @glyph_shelf::@pins : !llvm.ptr -> i64
            %unpinned = arith.cmpi eq, %pins, %c0 : i64
            %can = arith.andi %any, %unpinned : i1
            %go = arith.andi %short, %can : i1
            scf.condition(%go) %k : i64
          } do {
          ^bb0(%k: i64):
            %n = layout.load %a, @glyph_atlas::@nshelves : !llvm.ptr -> i64
            %li = arith.subi %n, %c1 : i64
            func.call @evict(%a, %li) : (!llvm.ptr, i64) -> ()
            %sp = func.call @shelf(%a, %li) : (!llvm.ptr, i64) -> !llvm.ptr
            %sy = layout.load %sp, @glyph_shelf::@y : !llvm.ptr -> i64
            layout.store %li, %a, @glyph_atlas::@nshelves : i64, !llvm.ptr
            layout.store %sy, %a, @glyph_atlas::@next_y : i64, !llvm.ptr
            scf.yield %k : i64
          }
          %again = func.call @open_shelf(%a, %hs) : (!llvm.ptr, i64) -> i64
          scf.yield %again : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // A new empty shelf of height hs below the last one, or -1 when the
  // page has no room for it.
  func.func private @open_shelf(%a: !llvm.ptr, %hs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ph = layout.load %a, @glyph_atlas::@height : !llvm.ptr -> i64
    %ns = layout.load %a, @glyph_atlas::@nshelves : !llvm.ptr -> i64
    %cap = layout.load %a, @glyph_atlas::@shelf_cap : !llvm.ptr -> i64
    %ny = layout.load %a, @glyph_atlas::@next_y : !llvm.ptr -> i64
    %bottom = arith.addi %ny, %hs : i64
    %fits = arith.cmpi sle, %bottom, %ph : i64
    %slot = arith.cmpi slt, %ns, %cap : i64
    %ok = arith.andi %fits, %slot : i1
    %r = scf.if %ok -> (i64) {
      %sp = func.call @shelf(%a, %ns) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %ny, %sp, @glyph_shelf::@y : i64, !llvm.ptr
      layout.store %hs, %sp, @glyph_shelf::@height : i64, !llvm.ptr
      layout.store %c0, %sp, @glyph_shelf::@x : i64, !llvm.ptr
      layout.store %c0, %sp, @glyph_shelf::@stamp : i64, !llvm.ptr
      layout.store %c0, %sp, @glyph_shelf::@pins : i64, !llvm.ptr
      layout.store %cm1, %sp, @glyph_shelf::@first : i64, !llvm.ptr
      %ns1 = arith.addi %ns, %c1 : i64
      layout.store %ns1, %a, @glyph_atlas::@nshelves : i64, !llvm.ptr
      layout.store %bottom, %a, @glyph_atlas::@next_y : i64, !llvm.ptr
      scf.yield %ns : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  //===-- acquire / release ---------------------------------------------===//

  // Fills m from entry i, pins its shelf and stamps it.
  func.func private @hand_out(%a: !llvm.ptr, %i: i64, %m: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %s = layout.load %e, @glyph_entry::@shelf : !llvm.ptr -> i64
    %x = layout.load %e, @glyph_entry::@x : !llvm.ptr -> i64
    %y = layout.load %e, @glyph_entry::@y : !llvm.ptr -> i64
    %w = layout.load %e, @glyph_entry::@w : !llvm.ptr -> i64
    %h = layout.load %e, @glyph_entry::@h : !llvm.ptr -> i64
    %left = layout.load %e, @glyph_entry::@left : !llvm.ptr -> i64
    %top = layout.load %e, @glyph_entry::@top : !llvm.ptr -> i64
    %page = layout.load %a, @glyph_atlas::@page : !llvm.ptr -> !llvm.ptr
    %pw0 = layout.load %a, @glyph_atlas::@width : !llvm.ptr -> i64
    %bpp = layout.load %a, @glyph_atlas::@bpp : !llvm.ptr -> i64
    %pw = arith.muli %pw0, %bpp : i64
    %row = arith.muli %y, %pw : i64
    %xb = arith.muli %x, %bpp : i64
    %o = arith.addi %row, %xb : i64
    %px = llvm.getelementptr %page[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %px, %m, @glyph_mask::@px : !llvm.ptr, !llvm.ptr
    layout.store %pw, %m, @glyph_mask::@stride : i64, !llvm.ptr
    layout.store %w, %m, @glyph_mask::@w : i64, !llvm.ptr
    layout.store %h, %m, @glyph_mask::@h : i64, !llvm.ptr
    layout.store %left, %m, @glyph_mask::@left : i64, !llvm.ptr
    layout.store %top, %m, @glyph_mask::@top : i64, !llvm.ptr
    %sp = func.call @shelf(%a, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %pins = layout.load %sp, @glyph_shelf::@pins : !llvm.ptr -> i64
    %p1 = arith.addi %pins, %c1 : i64
    layout.store %p1, %sp, @glyph_shelf::@pins : i64, !llvm.ptr
    %clk = layout.load %a, @glyph_atlas::@clock : !llvm.ptr -> i64
    %t = arith.addi %clk, %c1 : i64
    layout.store %t, %a, @glyph_atlas::@clock : i64, !llvm.ptr
    layout.store %t, %sp, @glyph_shelf::@stamp : i64, !llvm.ptr
    return
  }

  // A free entry (evicting the oldest unpinned used shelf when none is
  // free), or -1.
  func.func private @take_entry(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %fr = layout.load %a, @glyph_atlas::@free : !llvm.ptr -> i64
    %none = arith.cmpi slt, %fr, %c0 : i64
    %got = scf.if %none -> (i64) {
      %v = func.call @lru(%a, %c0, %true) : (!llvm.ptr, i64, i1) -> i64
      %ok = arith.cmpi sge, %v, %c0 : i64
      scf.if %ok {
        func.call @evict(%a, %v) : (!llvm.ptr, i64) -> ()
      }
      %f2 = layout.load %a, @glyph_atlas::@free : !llvm.ptr -> i64
      scf.yield %f2 : i64
    } else {
      scf.yield %fr : i64
    }
    %has = arith.cmpi sge, %got, %c0 : i64
    scf.if %has {
      %e = func.call @entry(%a, %got) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx = layout.load %e, @glyph_entry::@snext : !llvm.ptr -> i64
      layout.store %nx, %a, @glyph_atlas::@free : i64, !llvm.ptr
    }
    return %got : i64
  }

  // The miss path's reservation (under the lock): a free entry and a
  // place for the w x h glyph (bounds b: left, top, w, h), linked into the
  // hash as pending (@ready 0) and handed out (its shelf pinned, so the
  // region stays the glyph's while it is rasterised outside the lock).
  // The page address of the glyph's top-left pixel goes to dst.  The entry,
  // or -ENOSPC.
  func.func private @reserve(%a: !llvm.ptr, %key: i64, %b: !llvm.ptr, %m: !llvm.ptr, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enospc = arith.constant -28 : i64
    %p1 = llvm.getelementptr %b[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %left = llvm.load %b : !llvm.ptr -> i64
    %top = llvm.load %p1 : !llvm.ptr -> i64
    %w = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    %ei = func.call @take_entry(%a) : (!llvm.ptr) -> i64
    %eok = arith.cmpi sge, %ei, %c0 : i64
    cf.cond_br %eok, ^place, ^out(%enospc : i64)
  ^place:
    %s = func.call @place(%a, %w, %h) : (!llvm.ptr, i64, i64) -> i64
    %sok = arith.cmpi sge, %s, %c0 : i64
    %e = func.call @entry(%a, %ei) : (!llvm.ptr, i64) -> !llvm.ptr
    cf.cond_br %sok, ^link, ^noroom
  ^noroom:
    func.call @give_back(%a, %ei) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%enospc : i64)
  ^link:
    %sp = func.call @shelf(%a, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %sx = layout.load %sp, @glyph_shelf::@x : !llvm.ptr -> i64
    %sy = layout.load %sp, @glyph_shelf::@y : !llvm.ptr -> i64
    %page = layout.load %a, @glyph_atlas::@page : !llvm.ptr -> !llvm.ptr
    %pw = layout.load %a, @glyph_atlas::@width : !llvm.ptr -> i64
    %bpp = layout.load %a, @glyph_atlas::@bpp : !llvm.ptr -> i64
    %stride = arith.muli %pw, %bpp : i64
    %row = arith.muli %sy, %stride : i64
    %sxb = arith.muli %sx, %bpp : i64
    %po = arith.addi %row, %sxb : i64
    %d = llvm.getelementptr %page[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %d, %dst : !llvm.ptr, !llvm.ptr
    %nx = arith.addi %sx, %w : i64
    layout.store %nx, %sp, @glyph_shelf::@x : i64, !llvm.ptr
    %sfirst = layout.load %sp, @glyph_shelf::@first : !llvm.ptr -> i64
    layout.store %ei, %sp, @glyph_shelf::@first : i64, !llvm.ptr
    layout.store %key, %e, @glyph_entry::@key : i64, !llvm.ptr
    layout.store %sx, %e, @glyph_entry::@x : i64, !llvm.ptr
    layout.store %sy, %e, @glyph_entry::@y : i64, !llvm.ptr
    layout.store %w, %e, @glyph_entry::@w : i64, !llvm.ptr
    layout.store %h, %e, @glyph_entry::@h : i64, !llvm.ptr
    layout.store %left, %e, @glyph_entry::@left : i64, !llvm.ptr
    layout.store %top, %e, @glyph_entry::@top : i64, !llvm.ptr
    layout.store %s, %e, @glyph_entry::@shelf : i64, !llvm.ptr
    layout.store %sfirst, %e, @glyph_entry::@snext : i64, !llvm.ptr
    layout.store %c0, %e, @glyph_entry::@ready : i64, !llvm.ptr
    %bkt = func.call @bucket(%a, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %bh = llvm.load %bkt : !llvm.ptr -> i64
    layout.store %bh, %e, @glyph_entry::@hnext : i64, !llvm.ptr
    llvm.store %ei, %bkt : i64, !llvm.ptr
    func.call @hand_out(%a, %ei, %m) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    cf.br ^out(%ei : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Returns an unused entry to the free list.
  func.func private @give_back(%a: !llvm.ptr, %i: i64) {
    %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %fr = layout.load %a, @glyph_atlas::@free : !llvm.ptr -> i64
    layout.store %fr, %e, @glyph_entry::@snext : i64, !llvm.ptr
    layout.store %i, %a, @glyph_atlas::@free : i64, !llvm.ptr
    return
  }

  func.func @glyph_key(%f: !llvm.ptr, %g: i64, %num: i64, %den: i64, %phase: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %id = layout.load %f, @font::@id : !llvm.ptr -> i64
    %ps = arith.shli %phase, %c16 : i64
    %ns = arith.shli %num, %c18 : i64
    %ds = arith.shli %den, %c40 : i64
    %is = arith.shli %id, %c56 : i64
    %k0 = arith.ori %g, %ps : i64
    %k1 = arith.ori %k0, %ns : i64
    %k2 = arith.ori %k1, %ds : i64
    %key = arith.ori %k2, %is : i64
    return %key : i64
  }

  func.func @glyph_atlas_acquire(%a: !llvm.ptr, %f: !llvm.ptr, %g: i64, %num: i64, %den: i64, %phase: i64, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %gmax = arith.constant 65536 : i64
    %nmax = arith.constant 4194304 : i64
    %einval = arith.constant -22 : i64
    %k1 = arith.cmpi ult, %g, %gmax : i64
    %k2 = arith.cmpi sgt, %num, %c0 : i64
    %k3 = arith.cmpi slt, %num, %nmax : i64
    %k4 = arith.cmpi sgt, %den, %c0 : i64
    %k5 = arith.cmpi slt, %den, %gmax : i64
    %k6 = arith.cmpi ult, %phase, %c4 : i64
    %k12 = arith.andi %k1, %k2 : i1
    %k34 = arith.andi %k3, %k4 : i1
    %k56 = arith.andi %k5, %k6 : i1
    %k1234 = arith.andi %k12, %k34 : i1
    %valid = arith.andi %k1234, %k56 : i1
    cf.cond_br %valid, ^key, ^out(%einval : i64)
  ^key:
    %key = func.call @glyph_key(%f, %g, %num, %den, %phase) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %lock = layout.addr %a, @glyph_atlas::@lock : !llvm.ptr
    cf.br ^look
  ^look:
    // Hit: hand out a rasterised entry; a pending one is being
    // rasterised by another caller: let it finish and look again.
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    %hit = func.call @lookup(%a, %key) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %hit, %c0 : i64
    cf.cond_br %found, ^present, ^miss
  ^present:
    %he = func.call @entry(%a, %hit) : (!llvm.ptr, i64) -> !llvm.ptr
    %rdy = layout.load %he, @glyph_entry::@ready atomic acquire : !llvm.ptr -> i64
    %isrdy = arith.cmpi ne, %rdy, %c0 : i64
    cf.cond_br %isrdy, ^give, ^pending
  ^give:
    func.call @hand_out(%a, %hit, %m) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    cf.br ^out(%hit : i64)
  ^pending:
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    work.yield
    cf.br ^look
  ^miss:
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    %r = func.call @miss(%a, %f, %g, %num, %den, %phase, %key, %m) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    // Another caller reserved the key meanwhile: take its entry.
    %eagain = arith.constant -11 : i64
    %again = arith.cmpi eq, %r, %eagain : i64
    cf.cond_br %again, ^look, ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // A miss: the outline and bounds, then (under the lock) the
  // reservation, then the rasterisation outside the lock, straight into
  // the reserved page region with a private accumulation buffer; the
  // entry becomes ready with a release store.  The entry, -EAGAIN when the
  // key was reserved by another caller in the meantime, or -errno.
  func.func private @miss(%a: !llvm.ptr, %f: !llvm.ptr, %g: i64, %num: i64, %den: i64, %phase: i64, %key: i64, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %dp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %fmt = layout.load %a, @glyph_atlas::@format : !llvm.ptr -> i64
    %bpp = layout.load %a, @glyph_atlas::@bpp : !llvm.ptr -> i64
    %slot = func.call @go_outline_get(%f, %g, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %have = arith.cmpi sge, %slot, %cm1 : i64
    cf.cond_br %have, ^bounds, ^out(%slot : i64)
  ^bounds:
    %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %rc = func.call @go_bounds(%o, %num, %den, %fmt, %phase, %b) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %bok, ^sized, ^done(%rc : i64)
  ^sized:
    %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    %pw = layout.load %a, @glyph_atlas::@width : !llvm.ptr -> i64
    %ph = layout.load %a, @glyph_atlas::@height : !llvm.ptr -> i64
    %wok = arith.cmpi sle, %w, %pw : i64
    %hok = arith.cmpi sle, %h, %ph : i64
    %fits = arith.andi %wok, %hok : i1
    cf.cond_br %fits, ^scratch, ^done(%enospc : i64)
  ^scratch:
    // The accumulation buffer: (bpp w) h + 4 f32, this caller's own.
    %ws = arith.muli %w, %bpp : i64
    %wh = arith.muli %ws, %h : i64
    %cells = arith.addi %wh, %c4 : i64
    %bytes = arith.muli %cells, %c4 : i64
    %acc = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %aok = llvm.icmp "ne" %acc, %null : !llvm.ptr
    cf.cond_br %aok, ^lock, ^done(%enomem : i64)
  ^lock:
    %lock = layout.addr %a, @glyph_atlas::@lock : !llvm.ptr
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    %raced = func.call @lookup(%a, %key) : (!llvm.ptr, i64) -> i64
    %isr = arith.cmpi sge, %raced, %c0 : i64
    %ei = scf.if %isr -> (i64) {
      scf.yield %eagain : i64
    } else {
      %x = func.call @reserve(%a, %key, %b, %m, %dp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    %got = arith.cmpi sge, %ei, %c0 : i64
    scf.if %got {
      %dst = llvm.load %dp : !llvm.ptr -> !llvm.ptr
      %pw2 = layout.load %a, @glyph_atlas::@width : !llvm.ptr -> i64
      %stride = arith.muli %pw2, %bpp : i64
      func.call @go_raster(%o, %num, %den, %fmt, %phase, %b, %dst, %stride, %acc) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      %e = func.call @entry(%a, %ei) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c1, %e, @glyph_entry::@ready atomic release : i64, !llvm.ptr
    }
    llvm.call @free(%acc) : (!llvm.ptr) -> ()
    cf.br ^done(%ei : i64)
  ^done(%r: i64):
    func.call @go_outline_release(%slot, %o) : (i64, !llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @glyph_atlas_release(%a: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %lock = layout.addr %a, @glyph_atlas::@lock : !llvm.ptr
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    %e = func.call @entry(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %s = layout.load %e, @glyph_entry::@shelf : !llvm.ptr -> i64
    %sp = func.call @shelf(%a, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %pins = layout.load %sp, @glyph_shelf::@pins : !llvm.ptr -> i64
    %p1 = arith.subi %pins, %c1 : i64
    layout.store %p1, %sp, @glyph_shelf::@pins : i64, !llvm.ptr
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    return
  }

  //===-- shared pages --------------------------------------------------===//

  // The shared page i (format i / 2, size class i % 2), created on first
  // use; null when out of memory.
  func.func private @page(%i: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = llvm.mlir.addressof @text_pages : !llvm.ptr
    %g = llvm.getelementptr %base[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %cur = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %null : !llvm.ptr
    cf.cond_br %have, ^done(%cur : !llvm.ptr), ^mk
  ^mk:
    %fmt = arith.divui %i, %c2 : i64
    %cls = arith.remui %i, %c2 : i64
    %large = arith.cmpi eq, %cls, %c1 : i64
    %s512 = arith.constant 512 : i64
    %s1024 = arith.constant 1024 : i64
    %e256 = arith.constant 256 : i64
    %side = arith.select %large, %s1024, %s512 : i64
    %ne = arith.select %large, %e256, %s1024 : i64
    %a = func.call @glyph_atlas_new(%side, %side, %ne, %fmt) : (i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %a, %null : !llvm.ptr
    cf.cond_br %ok, ^pub, ^done(%null : !llvm.ptr)
  ^pub:
    %pair = llvm.cmpxchg %g, %null, %a acq_rel acquire : !llvm.ptr, !llvm.ptr
    %old = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %won, ^done(%a : !llvm.ptr), ^lost
  ^lost:
    func.call @glyph_atlas_free(%a) : (!llvm.ptr) -> ()
    cf.br ^done(%old : !llvm.ptr)
  ^done(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @glyph_pages_acquire(%f: !llvm.ptr, %g: i64, %px: i64, %phase: i64, %fmt: i64, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f0 = arith.cmpi sge, %fmt, %c0 : i64
    %f2 = arith.cmpi sle, %fmt, %c2 : i64
    %fok = arith.andi %f0, %f2 : i1
    cf.cond_br %fok, ^pick, ^bad
  ^pick:
    %big = arith.cmpi sgt, %px, %c32 : i64
    %cls = arith.extui %big : i1 to i64
    %f2x = arith.muli %fmt, %c2 : i64
    %i = arith.addi %f2x, %cls : i64
    %a = func.call @page(%i) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %a, %null : !llvm.ptr
    cf.cond_br %ok, ^acq, ^nomem
  ^acq:
    %den = layout.load %f, @font::@upem : !llvm.ptr -> i64
    %e = func.call @glyph_atlas_acquire(%a, %f, %g, %px, %den, %phase, %m) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi sge, %e, %c0 : i64
    %ish = arith.shli %i, %c32 : i64
    %hd = arith.ori %ish, %e : i64
    %r = arith.select %hit, %hd, %e : i64
    return %r : i64
  ^nomem:
    return %enomem : i64
  ^bad:
    return %einval : i64
  }

  func.func @glyph_pages_release(%h: i64) {
    %c32 = arith.constant 32 : i64
    %lo = arith.constant 4294967295 : i64
    %i = arith.shrui %h, %c32 : i64
    %e = arith.andi %h, %lo : i64
    %a = func.call @page(%i) : (i64) -> !llvm.ptr
    func.call @glyph_atlas_release(%a, %e) : (!llvm.ptr, i64) -> ()
    return
  }
}
