// Encoder records: DEFLATE (guest/lib/compress/deflate_enc.mlir), baseline
// JPEG (guest/media/codec/jpegenc.mlir), GIF (guest/media/codec/gifenc.mlir)
// and the `encode` shell command's job (guest/apps/cmd_encode.mlir).
module {
  // QOI encoder chunk (guest/media/codec/qoienc.mlir parallel form): the
  // last pixel coded by QOI_OP_INDEX/DIFF/LUMA/RGB/RGBA per hash slot in
  // the chunk (@last, slots set in @mask), whether every pixel repeats its
  // predecessor (@allrun) and the repeats ending the chunk (@trail); then
  // the encoder state at its first pixel (@index, @run) and its coded
  // bytes (@buf, @len).
  layout.struct @qoi_part expect_size 560 {
    layout.field @last : i32 count 64
    layout.field @index : i32 count 64
    layout.field @mask : i64
    layout.field @allrun : i64
    layout.field @trail : i64
    layout.field @run : i64
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
  }
  // Pixels per QOI encoder chunk and the smallest image split into chunks
  // (2026-12-18 measurement in qoienc.mlir).
  layout.const @QOI_CHUNK = 262144
  layout.const @QOI_PAR_MIN = 524288
  layout.struct @deflate_enc repr "auto" {
    layout.field @src : !llvm.ptr
    layout.field @len : i64
    // Output bit writer: bytes go to out[pos] while pos < cap; bits holds
    // nbits (< 8 between calls) pending bits, LSB first.
    layout.field @out : !llvm.ptr
    layout.field @cap : i64
    layout.field @pos : i64
    layout.field @bits : i64
    layout.field @nbits : i64
    // LZ77 hash chains: head[hash] and prev[position & 32767] hold
    // 1-based input positions (0 = none).
    layout.field @head : !llvm.ptr           // u32[32768]
    layout.field @prev : !llvm.ptr           // u32[32768]
    // Parse of the current block: literal = byte, match = distance << 8 |
    // (length - 3).
    layout.field @sym : !llvm.ptr            // u32[DEFLATE_SYMS]
    layout.field @nsym : i64
    layout.field @blk : i64                  // input offset of the block's first byte
    // Level parameters (zlib configuration_table).
    layout.field @good : i64
    layout.field @lazy : i64
    layout.field @nice : i64
    layout.field @chain : i64
    // Block entropy coding: frequencies, lengths and LSB-first codes of the
    // literal/length, distance and code-length alphabets.
    layout.field @lfreq : i32 count 288
    layout.field @dfreq : i32 count 32
    layout.field @cfreq : i32 count 20
    layout.field @llen : i8 count 288
    layout.field @dlen : i8 count 32
    layout.field @clen : i8 count 24
    layout.field @lcode : i16 count 288
    layout.field @dcode : i16 count 32
    layout.field @ccode : i16 count 20
    // HLIT + HDIST code lengths and their run-length coding: code-length
    // symbol | repeat extra << 5.
    layout.field @lens : i8 count 320
    layout.field @rle : i16 count 320
    layout.field @nrle : i64
    layout.field @err : i64                  // 0, or -7 when a code build ran out of memory
  }
  // Symbols per block (zlib's lit_bufsize - 1 at memLevel 8).
  layout.const @DEFLATE_SYMS = 16383
  // A PNG is cut into mARK segments of about this many filtered bytes
  // (media/codec/pngenc.mlir).
  layout.const @PNG_SEG_BYTES = 262144

  // Baseline JPEG encoder state (jpeg_encode).  Huffman tables t: 0 DC
  // luminance, 1 DC chrominance, 2 AC luminance, 3 AC chrominance.
  layout.struct @jpeg_enc {
    // Output: MSB-first bit accumulator with 0xFF byte stuffing.
    layout.field @out : !llvm.ptr
    layout.field @cap : i64
    layout.field @pos : i64
    layout.field @bits : i64
    layout.field @nbits : i64
    // Geometry: image size, 1 for 4:2:0 (else 4:4:4), MCU grid, restart
    // interval in MCUs (0 none).
    layout.field @w : i64
    layout.field @h : i64
    layout.field @sub : i64
    layout.field @mcux : i64
    layout.field @mcuy : i64
    layout.field @restart : i64
    // Quantised coefficients in zigzag order, 64 x i16 per block, blocks in
    // MCU order.
    layout.field @coef : !llvm.ptr
    layout.field @pred : i64 count 3              // DC predictions per component
    layout.field @qdiv : i16 count 128
    layout.field @qmul : i16 count 128
    // Huffman tables: symbol frequencies (index 256 is the reserved
    // all-ones dummy of K.2), lengths, codes, BITS and HUFFVAL.
    layout.field @freq : i32 count 1028
    layout.field @hlen : i8 count 1028
    layout.field @hcode : i16 count 1024
    layout.field @hbits : i8 count 68
    layout.field @hvals : i8 count 1024
    layout.field @nvals : i64 count 4
    layout.field @count : i64                     // 1: frequency pass, 0: output pass
    // Scan segments (jpegenc.mlir @scan): 0 the caller's state (output into
    // the caller's buffer up to cap), 1 a segment with byte stuffing, 2 a
    // raw segment (bits unstuffed); segments own out and grow it, setting
    // oom when that fails.
    layout.field @seg : i64
    layout.field @oom : i64
  }

  // GIF encoder state (gif_encode, gif_encode_anim).
  layout.struct @gif_enc {
    layout.field @out : !llvm.ptr
    layout.field @cap : i64
    layout.field @pos : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @flags : i64
    // Palette of the current frame (0xRRGGBB), its colours (excluding the
    // transparent entry) and the transparent index (-1 none).
    layout.field @pal : i32 count 256
    layout.field @ncol : i64
    layout.field @trans : i64
    layout.field @idx : !llvm.ptr            // w * h palette indices
    // LZW: the code stream before sub-block packing, and the segment
    // encoders (@gif_lzw, one per GIF_LZW_SEG indices) with their scratch.
    layout.field @lzw : !llvm.ptr
    layout.field @lzwn : i64
    layout.field @segs : !llvm.ptr
    layout.field @nseg : i64
    layout.field @scratch : !llvm.ptr
  }
  // One LZW segment's encoder (media/codec/gifenc.mlir @lzw_seg): code
  // table hash (key = prefix << 8 | byte, plus 1; 0 empty), bit
  // accumulator and the segment's code stream (its bits: 8 outn + nbits).
  layout.struct @gif_lzw {
    layout.field @hkey : !llvm.ptr           // u32[GIF_HASH]
    layout.field @hval : !llvm.ptr           // u16[GIF_HASH]
    layout.field @out : !llvm.ptr
    layout.field @outn : i64                 // whole bytes in out
    layout.field @bits : i64
    layout.field @nbits : i64
    layout.field @width : i64                // current code width
    layout.field @at : i64                   // first bit in the image's stream
  }
  // LZW hash table slots (prime, compress(1)'s HSIZE for 12-bit codes).
  layout.const @GIF_HASH = 5003
  // Palette indices per independently coded LZW segment.
  layout.const @GIF_LZW_SEG = 32768

  // One `encode` command: options (-1 when not given), the source object
  // words and the decoded source (filled by the format row's prep function,
  // released by its fin function): image frames or S16 audio.
  layout.struct @enc_job {
    layout.field @quality : i64
    layout.field @restart : i64
    layout.field @delay : i64
    layout.field @level : i64
    layout.field @first : i64                // word index of the first id
    layout.field @nids : i64
    layout.field @hint : i64                 // first output buffer size
    layout.field @frames : !llvm.ptr         // nids pointers to w * h words 0xAARRGGBB
    layout.field @w : i64
    layout.field @h : i64
    layout.field @pcm : !llvm.ptr            // interleaved S16
    layout.field @nframes : i64
    layout.field @channels : i64
    layout.field @rate : i64
  }
}
