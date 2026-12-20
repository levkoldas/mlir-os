// Desktop icons (guest/desktop/icon.mlir): the SVG path parser's state,
// and the cache of icon paths built per (icon, pixel size, stroke hint).
module {
  // Icons are drawn on a 24 x 24 unit grid (Lucide's view box).
  layout.const @ICON_GRID = 24
  // Largest icon edge in device pixels icon_path accepts.
  layout.const @ICON_PX_MAX = 1024
  // Cached icon paths (least recently used replaced).
  layout.const @ICON_CACHE = 64

  // One cache entry: key = icon << 32 | px << 1 | hint (0: empty), its
  // path (one reference held by the cache) and the tick of its last use.
  layout.struct @icon_slot expect_size 24 {
    layout.field @key : i64
    layout.field @path : !llvm.ptr
    layout.field @used : i64
  }

  // The cache (one static instance): spinlock, use counter, entries.
  layout.struct @icon_cache expect_size 1552 {
    layout.field @lock : i32
    layout.field @tick : i64
    layout.field @slots : @icon_slot count @ICON_CACHE
  }

  // svg_path_parse's state (on the caller's stack): the text and read
  // position, the output path and the map x' = scale x + ox, y' = scale y
  // + oy, the current point, the subpath's start, the last control point
  // (reflected by S and T), the previous segment's command (upper case
  // ASCII, 0 none), whether the subpath was closed (the next drawing
  // command starts at the subpath's start), and the arguments of the
  // segment being read.
  layout.struct @svg_parse {
    layout.field @d : !llvm.ptr
    layout.field @len : i64
    layout.field @pos : i64
    layout.field @path : !llvm.ptr
    layout.field @scale : f64
    layout.field @ox : f64
    layout.field @oy : f64
    layout.field @cx : f64
    layout.field @cy : f64
    layout.field @sx : f64
    layout.field @sy : f64
    layout.field @kx : f64
    layout.field @ky : f64
    layout.field @prev : i64
    layout.field @closed : i64
    layout.field @a : f64 count 7
  }
}
