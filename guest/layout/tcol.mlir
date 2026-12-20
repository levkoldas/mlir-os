// Typed column extents (guest/store/tcol.mlir, codec @CODEC_TCOL): the
// stored bytes of one column chunk of up to 8192 values.
//
//   @tcol_hdr | @tcol_blk x nblk | per block: packed words (16 w words,
//   lib/compress/ffor.mlir), then for f64 blocks the tail at @xoff: ALP
//   the exceptions (nexc raw 64-bit patterns, nexc u16 positions); ALP-RD
//   (@ef & @TCOL_RD) 8 u16 dictionary left parts, the codes (16 x
//   ceil(log2 d) words), nexc u16 left parts, nexc u16 positions; zero
//   padded to 8 bytes
//
// A chunk of a typed table (an i64 column of k-value rows,
// store/tcoltab.mlir) holds the row-major values split into its k columns
// (@tcol_hdr type @TCOL_TAB):
//
//   @tcol_hdr | @tcol_thdr | @tcol_tcol x k | @tcol_tblk x nblk | packed
//   words of every column's blocks, column after column
//
// Every offset is from the start of the stored bytes and a multiple of 8.
module {
  layout.const @TCOL_MAGIC = 1280262996        // "TCOL"
  layout.const @TCOL_I64 = 1                   // frame-of-reference i64 blocks
  layout.const @TCOL_F64 = 2                   // ALP f64 blocks
  layout.const @TCOL_RD = 32768                // @tcol_blk::@ef flag: ALP-RD block
  layout.const @TCOL_BLOCK = 1024              // values per block
  layout.const @TCOL_CHUNK = 8192              // values per 64 KiB chunk
  // CPU windows (store/tcol.mlir, store/tcoltab.mlir): chunks per window
  // and per chunk task (grain).  test_store_tcol_par_bench, 32 chunks, 4
  // vCPUs pinned to host E-cores 12-15, all SCHED_RR, 3 boots, serial /
  // parallel for ops 0-3 (i64 scan, i64 sum, f64 scan, f64 sum): grain 1
  // 2.93/2.75/1.49/2.80, 2.86/2.65/1.48/2.72, 2.56/2.72/1.52/2.68; grain 0
  // (the runtime's sampled grain, which first runs one chunk alone) 2.69/
  // 2.43/1.55/2.83, 1.58/0.95/1.10/2.12, 2.54/2.35/1.41/2.47.  A chunk is
  // 25-55 us of work, enough for a task of its own.
  layout.const @TCOL_CPU_WINDOW = 32
  layout.const @TCOL_CPU_GRAIN = 1
  // A chunk task's result slot.
  layout.struct @tcol_cslot expect_size 64 {
    layout.field @res : i64             // matches | partial i64 sum
    layout.field @err : i64
    layout.field @cap : i64             // positions the chunk may keep
    layout.field @have : i64            // f64 values decoded into its slot
    layout.field @zadd : i64            // f64: the chunk has a zero tail
    layout.field @tns : i64             // ns on a typed i64 extent
    layout.field @ans : i64             // ns of the whole task
    layout.field @elig : i64            // eligible i64 blocks (cost model)
  }
  layout.const @TCOL_TAB = 3                   // typed table chunk: k columns
  layout.const @TCOL_TAB_MAXK = 16             // most columns of a table row
  layout.const @TCOL_XPLAIN = 0                // column packed as its values
  layout.const @TCOL_XDIFF = 1                 // column packed as value - reference column's value
  // Unpack CPU ns per 1024-value block the table cost model assumes before
  // the first measured reference decode (store/tcoltab.mlir).
  layout.const @TCOL_UNPACK_PRIOR = 1000

  layout.struct @tcol_hdr expect_size 16 {
    layout.field @magic : i32
    layout.field @type : i32              // @TCOL_I64 | @TCOL_F64 | @TCOL_TAB
    layout.field @count : i32             // values (logical bytes / 8)
    layout.field @nblk : i32              // ceil(count / @TCOL_BLOCK); table: blocks of every column
  }
  // Block summary and frame.  i64: min/max of the values (the frame base
  // and range); f64: of the ALP digits (ALP-RD: of the right parts), with the range of the non-NaN
  // values in fmin/fmax (+inf/-inf when there is none) and the NaN count.
  layout.struct @tcol_blk expect_size 48 {
    layout.field @min : i64
    layout.field @max : i64
    layout.field @fmin : f64
    layout.field @fmax : f64
    layout.field @off : i32               // packed words
    layout.field @xoff : i32              // exceptions (f64), else 0
    layout.field @width : i16             // bits per code, 0..64
    layout.field @nexc : i16              // exceptions (f64)
    layout.field @ef : i16                // ALP e | f << 8; ALP-RD @TCOL_RD | d << 8 | r (f64)
    layout.field @nnan : i16              // NaN values (f64)
  }

  // Table chunk header after @tcol_hdr.  Value i of the chunk is in column
  // (phase + i) mod k of row (phase + i) / k counted from the chunk's first
  // row; column j's values are at i = (j - phase) mod k, +k, ...
  layout.struct @tcol_thdr expect_size 8 {
    layout.field @k : i16                 // columns, 2..@TCOL_TAB_MAXK
    layout.field @phase : i16             // column of value 0: (chunk x 8192) mod k
    layout.field @pad : i32
  }
  // One table column of the chunk.
  layout.struct @tcol_tcol expect_size 16 {
    layout.field @xform : i16             // @TCOL_XPLAIN | @TCOL_XDIFF
    layout.field @ref : i16               // @TCOL_XDIFF: the reference column (itself plain)
    layout.field @nblk : i16              // ceil(rows / @TCOL_BLOCK)
    layout.field @first : i16             // index of its first @tcol_tblk
    layout.field @rows : i32              // values of the column in the chunk
    layout.field @pad : i32
  }
  // Table block summary: the column values' range (whatever the transform,
  // so a scan decides blocks without the reference) and the frame of the
  // packed codes (values, or differences from the reference).
  layout.struct @tcol_tblk expect_size 40 {
    layout.field @vmin : i64
    layout.field @vmax : i64
    layout.field @cmin : i64              // frame base
    layout.field @cmax : i64
    layout.field @off : i32               // packed words
    layout.field @width : i16             // bits per code, 0..64
    layout.field @pad : i16
  }

  // Per-store column counters (@store::@tcol; store_stat 38-41, 79-82).
  layout.struct @tcol_stats expect_size 64 {
    layout.field @rejected : i64          // blocks rejected by their summary
    layout.field @accepted : i64          // blocks accepted whole by their summary
    layout.field @compared : i64          // blocks compared after unpacking
    layout.field @decoded : i64           // chunks scanned in decoded form
    layout.field @tails : i64             // appended partial chunks kept raw (the mutable tail)
    layout.field @tchunks : i64           // table chunks encoded
    layout.field @xcols : i64             // table columns encoded as differences
    layout.field @refdec : i64            // reference columns decoded for one-column scans and sums
  }
}
