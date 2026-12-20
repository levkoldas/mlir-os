// JPEG entropy-coded-segment reader, the decoder's band tasks and its
// progressive scan DAG (guest/media/codec/jpeg.mlir, "Pipeline").
module {
  // Least scan data per speculative entropy segment: the resynchronisation
  // decode (typically a few blocks) stays a small fraction of a segment.
  layout.const @JPEG_SPEC_MIN_BYTES = 65536
  // Progressive scan DAG (jpeg.mlir, @sdag_run): at most JPEG_SCAN_BATCH
  // scans are pending at a time (a scan's dependencies are one i64 mask),
  // and a wave of independent scans gets one task per JPEG_SCAN_MIN_BYTES
  // of its scan data.  Measured per scan on 4 vCPUs (test_jpegpar_prog's
  // 640x480 frame, timed around each scan's decode): first scans decode in
  // 60-160 ns per byte, refinement scans in 170-340 ns, so 1 KiB is at
  // least ~60 us of decoding per task against a spawn, steal and join of
  // microseconds.
  layout.const @JPEG_SCAN_BATCH = 64
  layout.const @JPEG_SCAN_MIN_BYTES = 1024
  // Reader of one entropy-coded segment (T.81 F.2.2.5): `bits` holds
  // `nbits` unread bits MSB-aligned; `marker` is 1 once a marker stopped
  // the byte feed (zeros are fed after it).  `pred` are the DC predictions
  // of the frame's components (F.2.1.3.1) and `eobrun` the end-of-band run
  // (G.1.2.2); a restart resets both.  The operand of
  // `algo.huffman_decode jpeg_block`.
  layout.struct @jpeg_rd {
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @pos : i64
    layout.field @bits : i64
    layout.field @nbits : i64
    layout.field @marker : i64
    layout.field @eobrun : i64
    layout.field @pred : i64 count 4
    // Bits fed into `bits` since the reader started (stuffing removed):
    // fed - nbits is the reader's position in entropy-coded bits.
    layout.field @fed : i64
  }

  // Speculative entropy decoding (jpeg.mlir, @spec_store): segment j of
  // the scan data starts at byte s (bit l0 of the unstuffed data) and
  // ends at bit lend.  `tab` holds bit position * 16 + block phase after
  // every block its speculative decode parsed (ntab entries, cap
  // allocated), `phase` the phase it ended in.  After synchronisation,
  // `sidx` is the entry where the
  // true decode enters the segment and [g, gend) the blocks (in coding
  // order) it owns; `dc` the sums of its DC differences per component;
  // `err` its decode status; `rd` its reader.
  layout.struct @jpeg_spec {
    layout.field @s : i64
    layout.field @l0 : i64
    layout.field @lend : i64
    layout.field @tab : !llvm.ptr
    layout.field @ntab : i64
    layout.field @cap : i64
    layout.field @phase : i64
    layout.field @sidx : i64
    layout.field @g : i64
    layout.field @gend : i64
    layout.field @err : i64
    layout.field @dc : i64 count 4
    layout.field @rd : @jpeg_rd
  }

  // One band of unit rows [u0, u1) (MCU rows, or block rows of a
  // one-component frame).  With `entropy` set its scan data starts at
  // byte `start` (just after an RSTn marker, or the scan's first byte).
  // The band emits destination rows [y0, y1); `status` is 0 or -errno.
  // `scratch` holds the upsampled component rows, a destination-format
  // row and one MCU of coefficients.
  layout.struct @jpeg_band {
    layout.field @dec : !llvm.ptr
    layout.field @u0 : i64
    layout.field @u1 : i64
    layout.field @entropy : i64
    layout.field @start : i64
    layout.field @y0 : i64
    layout.field @y1 : i64
    layout.field @status : i64
    layout.field @scratch : !llvm.ptr
    layout.field @task : !llvm.ptr
    layout.field @rd : @jpeg_rd
  }

  // Pending progressive scans (jpeg.mlir, "Pipeline"): `scan` holds n
  // decoder snapshots (a @jpeg_dec copy taken at each SOS: its tables,
  // scan header and restart interval, sharing the frame's coefficients)
  // in stream order; bit j of deps[i] is set when scan j < i touches a
  // coefficient scan i touches (a shared component with overlapping
  // spectral bands), so scan i decodes after it.  bytes[i] is scan i's
  // data size up to the next scan (or the parser's position), for the
  // task count.  A wave is the `nwave` scans in `wave` whose dependencies
  // are all decoded; its tasks (`task`, null where none was spawned)
  // claim them by `next` (atomic) and store each scan's decode status in
  // `status`.
  layout.struct @jpeg_sdag {
    layout.field @n : i64
    layout.field @scan : !llvm.ptr count @JPEG_SCAN_BATCH
    layout.field @deps : i64 count @JPEG_SCAN_BATCH
    layout.field @bytes : i64 count @JPEG_SCAN_BATCH
    layout.field @status : i64 count @JPEG_SCAN_BATCH
    layout.field @wave : i64 count @JPEG_SCAN_BATCH
    layout.field @nwave : i64
    layout.field @next : i64
    layout.field @task : !llvm.ptr count @JPEG_SCAN_BATCH
  }
}
