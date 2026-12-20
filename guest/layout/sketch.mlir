// Streaming sketches (guest/lib/sketch/ddsketch.mlir, kll.mlir, cms.mlir) and
// similarity sketch constants (guest/lib/compress/sketch.mlir).
module {
  //===-- DDSketch ------------------------------------------------------===//
  // Relative accuracy alpha = 1%: gamma = 1.01 / 0.99, bucket i > 0 holds
  // (gamma^(i-1), gamma^i]; indexes 0 .. ceil(64 / log2 gamma) = 2218 cover
  // every positive u64.
  layout.const @DDS_BUCKETS = 2219
  layout.const @DDS_PEND = 4           // samples indexed together (vector<4xf64>)

  // One sketch, written by one owner; other CPUs may read it (relaxed
  // atomic fields).  An all-zero block is an empty sketch.
  layout.struct @dds align 64 expect_size 17856 {
    layout.field @count : i64          // samples added, zeros included
    layout.field @zero : i64           // indexed zeros
    layout.field @min : i64            // exact extremes (valid when count > 0)
    layout.field @max : i64
    layout.field @npend : i64          // samples buffered, not yet indexed
    layout.field @pend : i64 count @DDS_PEND
    layout.field @pad : i64 count 4
    layout.field @bins : i64 count @DDS_BUCKETS
  }

  //===-- KLL ------------------------------------------------------------===//
  layout.const @KLL_K = 256            // top-level capacity
  layout.const @KLL_M = 8              // minimum level capacity
  layout.const @KLL_MAX_LEVELS = 62    // n < 2^63 needs at most 61 levels
  layout.const @KLL_ITEMS = 1184       // >= the total capacity at any height

  // One KLL sketch.  Level h holds items[lvl[h], lvl[h + 1]) of weight
  // 2^h, levels >= 1 sorted; lvl[levels] = KLL_ITEMS and items[0, lvl[0])
  // is free.
  layout.struct @kll expect_size 10024 {
    layout.field @n : i64              // values added (total weight)
    layout.field @min : i64            // exact extremes (valid when n > 0)
    layout.field @max : i64
    layout.field @levels : i64
    layout.field @rng : i64 count 2    // pcg32 state (lib/math/pcg32.mlir)
    layout.field @lvl : i64 count 63
    layout.field @items : i64 count @KLL_ITEMS
  }

  //===-- Count-Min ------------------------------------------------------===//
  // A sketch: per-CPU counter blocks of depth rows x width u64 counters
  // (lib/sketch/cms.mlir); CPU 0's is allocated with the sketch, the
  // others on their CPU's first add (published with a CAS).
  layout.struct @cms expect_size 552 {
    layout.field @width : i64          // a power of two
    layout.field @depth : i64
    layout.field @total : i64          // N, the stream weight (atomic)
    layout.field @k0 : i64             // SipHash key
    layout.field @k1 : i64
    layout.field @cells : !llvm.ptr count @MAX_CPUS
  }

  //===-- Similarity sketches (lib/compress/sketch.mlir) ------------------===//
  layout.const @SK_FEATURES = 12              // features per sketch
  layout.const @SK_ANCHOR_BITS = 5            // anchors: rolling hash low 5 bits zero
}
