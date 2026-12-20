// Records of the outline text renderer: parsed TrueType fonts
// (render/font.mlir), the glyph atlas cache (render/glyphatlas.mlir) and
// the coverage masks it hands out.  Field meanings are documented in the
// owning modules' headers.
module {
  // render/font.mlir: a parsed font; offsets are bytes from @data.  id is
  // the font id (guest/layout/text.mlir @FONT_*); gdef/gsub/gpos are 0
  // (and their lengths 0) when the table is absent; plans is the font's
  // list of cached shaping plans (render/otlayout.mlir @ot_plan, null when
  // opened).
  layout.struct @font expect_size 168 {
    layout.field @data : !llvm.ptr
    layout.field @len : i64
    layout.field @id : i64
    layout.field @glyphs : i64
    layout.field @upem : i64
    layout.field @loca : i64
    layout.field @loca_long : i64
    layout.field @glyf : i64
    layout.field @glyf_len : i64
    layout.field @hmtx : i64
    layout.field @hmetrics : i64
    layout.field @ascender : i64
    layout.field @descender : i64
    layout.field @line_gap : i64
    layout.field @gdef : i64
    layout.field @gdef_len : i64
    layout.field @gsub : i64
    layout.field @gsub_len : i64
    layout.field @gpos : i64
    layout.field @gpos_len : i64
    layout.field @plans : !llvm.ptr
  }

  // render/glyphatlas.mlir: one page (pixels, shelves, entries, hash);
  // width in pixels of bpp bytes (1: grayscale, 3: subpixel format 1/2).
  layout.struct @glyph_atlas expect_size 128 {
    layout.field @lock : i64
    layout.field @page : !llvm.ptr
    layout.field @width : i64
    layout.field @bpp : i64
    layout.field @format : i64
    layout.field @height : i64
    layout.field @shelves : !llvm.ptr
    layout.field @nshelves : i64
    layout.field @shelf_cap : i64
    layout.field @next_y : i64
    layout.field @entries : !llvm.ptr
    layout.field @entry_cap : i64
    layout.field @free : i64
    layout.field @buckets : !llvm.ptr
    layout.field @mask : i64
    layout.field @clock : i64
  }

  // render/glyphatlas.mlir: a horizontal shelf of the page.
  layout.struct @glyph_shelf expect_size 48 {
    layout.field @y : i64
    layout.field @height : i64
    layout.field @x : i64
    layout.field @stamp : i64
    layout.field @pins : i64
    layout.field @first : i64
  }

  // render/glyphatlas.mlir: a cached glyph mask.
  layout.struct @glyph_entry expect_size 88 {
    layout.field @key : i64
    layout.field @x : i64
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @left : i64
    layout.field @top : i64
    layout.field @shelf : i64
    layout.field @hnext : i64
    layout.field @snext : i64
    layout.field @ready : i64            // 0 pending (being rasterised), 1 ready
  }

  // A coverage mask: w x h pixels of 1 byte (grayscale) or 3 bytes
  // (subpixel), stride bytes per row, placed at (left, top) from the pen
  // position on the baseline.
  layout.struct @glyph_mask expect_size 48 {
    layout.field @px : !llvm.ptr
    layout.field @stride : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @left : i64
    layout.field @top : i64
  }

  // render/glyphrun.mlir: glyph_blend's context.
  layout.struct @glyph_blend_ctx expect_size 24 {
    layout.field @canvas : !llvm.ptr
    layout.field @color : i64
    layout.field @format : i64
  }

  // render/textcache.mlir: a cache of @tc_shard shards (mask + 1 of them,
  // a power of two), each holding per slots.
  layout.struct @text_cache expect_size 24 {
    layout.field @mask : i64
    layout.field @per : i64
    layout.field @shards : !llvm.ptr     // mask + 1 shard pointers
  }
  // render/textcache.mlir: one shard, a bounded SIEVE cache of pinned
  // values (@hand: the eviction hand, -1 = start at the tail).
  layout.struct @tc_shard align 64 expect_size 128 {
    layout.field @lock : i64
    layout.field @index : !llvm.ptr
    layout.field @cap : i64
    layout.field @max_bytes : i64
    layout.field @bytes : i64
    layout.field @count : i64
    layout.field @head : i64
    layout.field @tail : i64
    layout.field @free : i64
    layout.field @slots : !llvm.ptr
    layout.field @hand : i64
  }

  // render/textcache.mlir: one entry (or a free slot, linked by @next).
  layout.struct @tc_slot expect_size 64 {
    layout.field @hash : i64
    layout.field @key : !llvm.ptr
    layout.field @klen : i32
    layout.field @visited : i32         // SIEVE: hit since the hand passed
    layout.field @value : !llvm.ptr
    layout.field @vbytes : i64
    layout.field @refs : i64
    layout.field @prev : i64
    layout.field @next : i64
  }

  // render/glyphoutline.mlir: a decoded outline in font units; pts holds
  // npts (x, y) f32 pairs, ends ncont i32 last-point indices, flags npts
  // on-curve bytes, all in the same allocation; the box is the record's.
  layout.struct @glyph_outline expect_size 72 {
    layout.field @npts : i64
    layout.field @ncont : i64
    layout.field @xmin : i64
    layout.field @ymin : i64
    layout.field @xmax : i64
    layout.field @ymax : i64
    layout.field @pts : !llvm.ptr
    layout.field @ends : !llvm.ptr
    layout.field @flags : !llvm.ptr
  }

  // render/shaper.mlir: one glyph of a shaping buffer.  cp is the code
  // point, cluster its byte offset in the text; gprops the glyph
  // properties (GDEF class bits 2 base, 4 ligature, 8 mark, mark
  // attachment class << 8, 0x10 substituted, 0x20 ligated, 0x40
  // multiplied); lig the ligature id << 5 | 0x10 (the ligature itself) |
  // component; flags 1 default ignorable, 2 ZWNJ, 4 ZWJ, 8 hidden, 16
  // general category M*, 32 Mn, 64 grapheme continuation; mcc the
  // modified combining class; action the Arabic joining form (render/
  // shaper.mlir); space the space fallback type of a space the font does
  // not map (shaper.mlir @space_type, 0: none); xa, xo, yo the advance and
  // offset in font units; chain / atype the mark attachment (render/
  // otlayout.mlir).
  layout.struct @shape_glyph expect_size 64 {
    layout.field @gid : i32
    layout.field @cp : i32
    layout.field @cluster : i32
    layout.field @mask : i32
    layout.field @gprops : i32
    layout.field @lig : i32
    layout.field @gc : i32
    layout.field @flags : i32
    layout.field @mcc : i32
    layout.field @action : i32
    layout.field @xa : i32
    layout.field @space : i32
    layout.field @xo : i32
    layout.field @yo : i32
    layout.field @chain : i32
    layout.field @atype : i32
  }

  // render/shaper.mlir: a shaping buffer of len @shape_glyph records (capacity
  // cap), rtl when the run is right-to-left; serial numbers ligature ids.
  layout.struct @shape_buf expect_size 40 {
    layout.field @info : !llvm.ptr
    layout.field @len : i64
    layout.field @cap : i64
    layout.field @rtl : i64
    layout.field @serial : i64
  }

  // render/otlayout.mlir: a shaping plan, cached in its font's list
  // (@font::@plans, linked by next) under (script, lang, kind, rtl): the
  // @ot_entry lookups of GSUB (sub, nsub) and GPOS (pos, npos).
  layout.struct @ot_plan expect_size 72 {
    layout.field @next : !llvm.ptr
    layout.field @script : i64
    layout.field @lang : i64
    layout.field @kind : i64
    layout.field @rtl : i64
    layout.field @sub : !llvm.ptr
    layout.field @nsub : i64
    layout.field @pos : !llvm.ptr
    layout.field @npos : i64
  }

  // render/otlayout.mlir: one lookup of a plan: its index, feature mask,
  // joiner flags and stage, and the set digest of the glyphs its
  // subtables' first coverage holds (three 64-bit Bloom words, glyph bits
  // 4.., 0.., 9..; HarfBuzz hb_set_digest_t).
  layout.struct @ot_entry expect_size 40 {
    layout.field @lookup : i32
    layout.field @mask : i32
    layout.field @flags : i32
    layout.field @stage : i32
    layout.field @d4 : i64
    layout.field @d0 : i64
    layout.field @d9 : i64
  }

  // render/otlayout.mlir: the state of a GSUB / GPOS application; ops
  // is the remaining nested-lookup budget and max_len the buffer length
  // GSUB may not exceed (HarfBuzz's max_ops / max_len).
  layout.struct @ot_ctx expect_size 128 {
    layout.field @buf : !llvm.ptr
    layout.field @t : !llvm.ptr
    layout.field @n : i64
    layout.field @table : i64
    layout.field @gd : !llvm.ptr
    layout.field @gdn : i64
    layout.field @classes : i64
    layout.field @mask : i64
    layout.field @props : i64
    layout.field @zwj : i64
    layout.field @zwnj : i64
    layout.field @idx : i64
    layout.field @depth : i64
    layout.field @ops : i64
    layout.field @max_len : i64
    layout.field @err : i64
  }

  // render/shaper.mlir: a shaped glyph: glyph id, font (font id),
  // cluster (byte offset), advance, x and y offset (font units from
  // shape_font, 1/64 pixel in a @shaped_run).
  layout.struct @run_glyph expect_size 24 {
    layout.field @gid : i32
    layout.field @font : i32
    layout.field @cluster : i32
    layout.field @xa : i32
    layout.field @xo : i32
    layout.field @yo : i32
  }

  // render/shaper.mlir: a shaped run: n @run_glyph records in visual
  // order follow this header; width is the sum of their advances (1/64
  // pixel).
  layout.struct @shaped_run expect_size 16 {
    layout.field @n : i64
    layout.field @width : i64
  }

  // render/textlayout.mlir: a laid-out text (reference counted): its own
  // copy of the text, npara (paragraph, start byte) pairs at paras, the
  // parameters (face, px, the requested line height lh, 0: natural),
  // the line height and baseline offset (ascent) in pixels; relaid counts
  // the paragraphs this layout laid out itself.
  layout.struct @text_layout expect_size 112 {
    layout.field @refs : i64
    layout.field @text : !llvm.ptr
    layout.field @len : i64
    layout.field @face : i64
    layout.field @px : i64
    layout.field @lh : i64
    layout.field @width : i64
    layout.field @dir : i64
    layout.field @lang : i64
    layout.field @paras : !llvm.ptr
    layout.field @npara : i64
    layout.field @relaid : i64
    layout.field @line_h : i64
    layout.field @ascent : i64
  }

  // render/textlayout.mlir: a laid-out paragraph (reference counted,
  // shared by layouts): len bytes at its paragraph level, nlines lines
  // over nruns visual runs, its widest line (1/64 pixel).
  layout.struct @tl_para expect_size 64 {
    layout.field @refs : i64
    layout.field @len : i64
    layout.field @level : i64
    layout.field @lines : !llvm.ptr
    layout.field @nlines : i64
    layout.field @runs : !llvm.ptr
    layout.field @nruns : i64
    layout.field @width : i64
  }

  // render/textlayout.mlir: a line: runs first .. first + nruns - 1 in
  // visual order, its width and start offset x0 (1/64 pixel), bytes
  // [start, end) of the paragraph.
  layout.struct @tl_line expect_size 48 {
    layout.field @first : i64
    layout.field @nruns : i64
    layout.field @width : i64
    layout.field @start : i64
    layout.field @end : i64
    layout.field @x0 : i64
  }

  // render/textlayout.mlir: a visual run: its shaped run (cache slot or
  // -1, -2 when shaping failed and run is null), x in the line (1/64
  // pixel), bytes [start, end) of the paragraph, bidi level.
  layout.struct @tl_run expect_size 48 {
    layout.field @run : !llvm.ptr
    layout.field @slot : i64
    layout.field @x : i64
    layout.field @start : i64
    layout.field @end : i64
    layout.field @level : i64
  }
}
