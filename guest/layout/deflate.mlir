// DEFLATE (RFC 1951) decoder state, guest/lib/compress/deflate.mlir, and
// the segment records of zlib streams, guest/lib/compress/zlib.mlir.
module {
  // Inflate bit reader and output cursor (stack-allocated per call).
  layout.struct @inflate_state expect_size 48 {
    layout.field @len : i64             // input bytes
    layout.field @pos : i64             // next input byte to load
    layout.field @bitbuf : i64          // buffered input bits, LSB first
    layout.field @bitcnt : i64          // bits in bitbuf
    layout.field @cap : i64             // output capacity
    layout.field @out : i64             // output position
  }

  // Inflate decoding tables (heap, one per call; lib/compress/deflate.mlir:
  // u32 entries, main tables of 2^11 / 2^10 / 2^7 entries plus subtables of
  // 2^(maxlen - 11) / 2^(maxlen - 10) entries for at most 288 / 30 long
  // codes).
  layout.struct @inflate_tables expect_size 36168 {
    layout.field @lit : i32 count 6656      // literal/length table and subtables
    layout.field @dist : i32 count 1984     // distance table and subtables
    layout.field @cl : i32 count 128        // code-length code table
    layout.field @lcount : i16 count 16     // literal/length codes per length
    layout.field @dcount : i16 count 16
    layout.field @ccount : i16 count 16
    layout.field @sorted : i16 count 320    // build scratch: symbols in canonical order
    layout.field @offs : i16 count 16       // build scratch: first index per length
    layout.field @lens : i8 count 320       // code lengths being decoded
    layout.field @fixed : i64               // 1: lit / dist hold the fixed codes
  }

  // One segment of a zlib stream compressed in independent pieces
  // (zlib_encode, zlib_decode): where it ends in the compressed stream and
  // in the data.
  layout.struct @zlib_seg expect_size 16 {
    layout.field @zend : i64            // end offset in the zlib stream
    layout.field @dend : i64            // end offset in the data
  }
}
