// Data-parallel library kernels (guest/lib): the serial cutoffs and piece
// sizes of the routines that split their input over work.parallel_for.
//
// Measurement (2026-12-03): the benches of guest/test/lib (*_par_bench,
// base case, 4 vCPUs, KVM on a 20-core host under load 50-120, the guest
// reporting about 30% steal time per vCPU) in a build with every cutoff
// lowered to one piece, so the parallel form ran at every size; serial =
// the same call with preemption disabled.  Each figure is the median over
// 3 boots of the best of 3 runs.  Rule: the cutoff is the smallest size
// whose median speedup is at least 1 and from which the geometric mean of
// the speedups of all larger sizes is at least 1.  Where no size satisfied
// it the cutoff is the largest size measured (no crossover was observed up
// to it; under this contention even ips4o's sort_u64_par measured 0.27x to
// 1.26x); the tests run every kernel at or above its cutoff against its
// serial result.  Per-module figures are in the modules' headers.
//
// Re-measurement (2026-12-03, after work.parallel_for's coarse-loop grain
// fix) of the kernels the method above left without a crossover (scan,
// fletcher16, integral, js_index, lz4 decode, re_match, roaring
// from_sorted) and of kahan_sum_f64: 4 vCPUs pinned to host E-cores 16-19
// (PIN_CPUS) with every vCPU thread SCHED_RR priority 1, so the host
// never preempts them (no steal time; the host's 20 CPUs stayed busy at
// load 25-40), cutoffs lowered to one piece in a measurement build, the
// same rule over the medians of 3 boots.  Every one of them now has a
// crossover at the first or second size split into several pieces; the
// load-induced steal, not the kernels, made them lose before.  Under host
// steal sched_parallel_width (sched/width.mlir) keeps the callers that ask
// it sequential.
module {
  // Checksums with an O(1) combine (hash/fletcher16.mlir,
  // hash/adler32.mlir): bytes per piece and the smallest input split.
  layout.const @CHK_PIECE = 65536
  layout.const @F16_PAR_MIN = 131072
  layout.const @ADLER_PAR_MIN = 65536
  // MSB-first CRCs (crc/crcmsb.mlir: CRC-64/ECMA-182, CRC-16/CCITT-FALSE):
  // the smallest input split into chunks and the bytes per chunk at least
  // (2026-12-18 measurement in crc/crcmsb.mlir).
  layout.const @CRC_MSB_PAR_MIN = 262144
  layout.const @CRC_MSB_PAR_CHUNK = 65536
  // zlib segments (compress/zlib.mlir zlib_encode): the smallest input
  // whose segments deflate in parallel.
  layout.const @DEFLATE_PAR_MIN = 1048576
  // Prefix sums (algo/scan.mlir): elements per block and the smallest
  // array scanned in three parallel phases.
  layout.const @SCAN_BLOCK = 16384
  layout.const @SCAN_PAR_MIN = 131072
  // Float sums (algo/reduce.mlir): elements per block and the smallest
  // array summed in parallel.
  layout.const @FSUM_BLOCK = 8192
  layout.const @FSUM_PAR_MIN = 16384
  // Run-length aggregates (compress/runagg.mlir): runs per reduction grain
  // and the smallest run array reduced in parallel.
  layout.const @RUNAGG_GRAIN = 16384
  layout.const @RUNAGG_PAR_MIN = 524288
  // Box blur (math/boxblur.mlir): pixels per row or column band and the
  // smallest image blurred in parallel bands.
  layout.const @BLUR_BAND_PX = 16384
  layout.const @BLUR_PAR_MIN = 16384
  // Integral image (math/integral.mlir): pixels per band and the smallest
  // image built in parallel bands.
  layout.const @II_BAND_PX = 32768
  layout.const @II_PAR_MIN = 65536
  // Sharded LRU map (container/lru_map.mlir): entries per shard at least.
  layout.const @LRU_SHARD_MIN = 16
  // UTF-8 validation (text/utf8codec.mlir): bytes per chunk and the
  // smallest input checked in parallel chunks.
  layout.const @UTF8_CHUNK = 65536
  layout.const @UTF8_PAR_MIN = 131072
  // Base64 (text/base64.mlir): 3-byte groups per chunk, the smallest input
  // encoded in chunks (bytes) and decoded in chunks (characters).
  layout.const @B64_CHUNK_GROUPS = 16384
  layout.const @B64_ENC_PAR_MIN = 262144
  layout.const @B64_DEC_PAR_MIN = 174764
  // LCS table (text/lcs.mlir): tile side and the smallest table (cells)
  // filled as a parallel wavefront of tiles.
  layout.const @LCS_TILE = 256
  layout.const @LCS_PAR_MIN = 2125764
  // Roaring bitmaps (container/roaring.mlir): output containers from which
  // AND / OR compute them in parallel; keys per chunk of from_sorted's
  // group scan and the smallest key array it builds in parallel.
  layout.const @ROAR_PAR_MIN = 32
  layout.const @ROAR_KEY_CHUNK = 65536
  layout.const @ROAR_FROM_PAR_MIN = 113360
  // Substring and multi-pattern search (text/twoway.mlir,
  // text/ahocorasick.mlir): bytes per chunk and the smallest text searched
  // in parallel chunks.
  layout.const @SEARCH_CHUNK = 65536
  layout.const @SEARCH_PAR_MIN = 65536
  layout.const @AC_CHUNK = 65536
  layout.const @AC_PAR_MIN = 262144
  // Regular expressions (text/regex.mlir): bytes per speculative chunk,
  // the smallest text searched in parallel, and the lockstep budget of the
  // serial fix-up per chunk.
  layout.const @RE_CHUNK = 262144
  layout.const @RE_PAR_MIN = 524288
  layout.const @RE_CONVERGE = 4096
  // JSON stage 1 (parse/jsontok.mlir): bytes per chunk (a multiple of 64)
  // and the smallest text indexed in parallel.
  layout.const @JS_CHUNK = 262144
  layout.const @JS_PAR_MIN = 1048576
  // Zstandard (compress/zstdenc.mlir, zstd.mlir): bytes per independent
  // frame (job) of the parallel encoder and the smallest input split; the
  // decoder splits inputs of at least @ZSTD_DEC_PAR_MIN decoded bytes.
  layout.const @ZSTD_JOB = 1048576
  layout.const @ZSTD_PAR_MIN = 2097152
  layout.const @ZSTD_DEC_PAR_MIN = 8388608
  // LZ4 (compress/lz4.mlir): block size of the frame form (64 KiB, 256
  // KiB, 1 MiB or 4 MiB), the smallest input lz4_encode emits as a frame
  // of independent blocks (one task each), and the smallest frame (blocks
  // x block size, capped by the output room) decoded in parallel.
  layout.const @LZ4_BLOCK = 262144
  layout.const @LZ4_FRAME_MIN = 1048576
  layout.const @LZ4_DEC_PAR_MIN = 1048576
  // Dictionary training (compress/zdict.mlir): training bytes per d-mer
  // counting task (each into its own table, merged after) and the smallest
  // training set counted in parallel.
  layout.const @ZDICT_PIECE = 65536
  layout.const @ZDICT_PAR_MIN = 2097152
}
