// Zstandard codec records (guest/lib/compress/zstd.mlir decoder,
// zstdenc.mlir encoder, zstdmatch.mlir match finders).
module {
  // Decoder work area, allocated per decoder call.  FSE table entries
  // are baseline | extra bits << 32 | state bits << 40 | next-state base << 48.
  layout.struct @zstd_dws expect_size 148912 {
    layout.field @huf : i16 count 2048          // Huffman decoding table, symbol | length << 8
    layout.field @ll_table : i64 count 512      // Literals_Length FSE table
    layout.field @of_table : i64 count 256      // Offset FSE table
    layout.field @ml_table : i64 count 512      // Match_Length FSE table
    layout.field @hw_table : i64 count 64       // Huffman-weight FSE table
    layout.field @norm : i32 count 256          // normalized counts
    layout.field @next : i32 count 256          // next-state counters
    layout.field @spread : i8 count 512         // symbol spread
    layout.field @weights : i8 count 256        // Huffman weights
    // Frame context.
    layout.field @huf_valid : i64               // nonzero: Huffman table usable by treeless literals
    layout.field @table_log : i64 count 3       // LL / OF / ML table accuracy, -1 none
    layout.field @tables : !llvm.ptr count 3    // LL / OF / ML decoding tables in use
    layout.field @rep : i64 count 3             // repeat offsets 1..3
    // Dictionary (RFC 8878 section 5), fixed for the whole call.
    layout.field @dict : !llvm.ptr              // dictionary bytes, null: none
    layout.field @dlen : i64                    // dictionary length
    layout.field @dict_id : i64                 // Dictionary_ID, 0 for raw content
    layout.field @dict_content : i64            // offset of the content, 0 for raw content
    layout.field @lit : i8 count 131136         // one block of literals + 64 bytes of copy slack
  }

  // Encoder context (zstd_encode), shared with the match finders.
  layout.struct @zstd_cctx expect_size 448 {
    // Adjusted compression parameters.
    layout.field @strat : i64
    layout.field @wlog : i64
    layout.field @clog : i64
    layout.field @hlog : i64
    layout.field @slog : i64
    layout.field @mml : i64
    layout.field @tlen : i64
    layout.field @hlog3 : i64
    // Input; match positions are 1-based indices from base = src - 1.
    layout.field @src : !llvm.ptr
    layout.field @len : i64
    layout.field @base : !llvm.ptr
    // Match finder tables.
    layout.field @hash : !llvm.ptr              // u32[1 << hlog]
    layout.field @chain : !llvm.ptr             // u32[(1 << clog) + 2]
    layout.field @hash3 : !llvm.ptr             // u32[1 << hlog3]
    layout.field @next : i64                    // next position to index
    // Sequence store of the current block.
    layout.field @seq : !llvm.ptr               // {u32 lit_len, u32 match_len, u32 distance}
    layout.field @nseq : i64
    layout.field @lit : !llvm.ptr
    layout.field @nlit : i64
    layout.field @rep : i64 count 3             // repeat-offset history
    // Optimal parser.
    layout.field @opt : !llvm.ptr
    layout.field @matches : !llvm.ptr
    layout.field @stats : !llvm.ptr
    layout.field @litsum : i64
    layout.field @llsum : i64
    layout.field @mlsum : i64
    layout.field @ofsum : i64
    layout.field @litbp : i64
    layout.field @llbp : i64
    layout.field @mlbp : i64
    layout.field @ofbp : i64
    layout.field @predef : i64
    layout.field @optlevel : i64
    layout.field @lazyskip : i64
    layout.field @next3 : i64
    layout.field @pad0 : i64 count 3
    // Entropy stage.
    layout.field @es : !llvm.ptr                // @zstd_es committed by compressed blocks
    layout.field @es2 : !llvm.ptr               // @zstd_es scratch for trial encodings
    layout.field @out : !llvm.ptr
    layout.field @codes : !llvm.ptr             // LL / OF / ML codes, u8[3][MAXSEQ]
    layout.field @vals : !llvm.ptr              // u32 {ll, offset value, ml - 3} per sequence
    layout.field @ct : !llvm.ptr                // @zstd_ct[4]: LL, OF, ML, Huffman weights
    layout.field @count : !llvm.ptr             // u32[512]
    layout.field @norm : !llvm.ptr              // i16[64]
    layout.field @fsetmp : !llvm.ptr
    layout.field @huf : !llvm.ptr               // @zstd_huf_ws
    layout.field @splits : !llvm.ptr            // u32 block split points
    layout.field @nsplits : i64
    layout.field @es3 : !llvm.ptr               // @zstd_es snapshot for split estimates
    layout.field @outcap : i64
    layout.field @ws_base : !llvm.ptr           // workspace tables start (null: measuring)
    layout.field @ws_pos : i64                  // bytes carved so far
  }

  // Encoder FSE table state of one sequence stream.
  layout.struct @zstd_fse_state expect_size 24 {
    layout.field @valid : i64                   // nonzero: reusable in Repeat mode
    layout.field @log : i64                     // table log
    layout.field @maxsym : i64
  }

  // Encoder entropy state as the decoder sees it after the last compressed
  // block.
  layout.struct @zstd_es expect_size 1280 {
    layout.field @rep : i64 count 3
    layout.field @huf_valid : i64
    layout.field @fse : @zstd_fse_state count 3 // LL, OF, ML
    layout.field @pad : i64 count 3
    layout.field @huf_bits : i8 count 256
    layout.field @huf_code : i16 count 256
    layout.field @norm : i16 count 192          // 64 normalized counts per stream
  }

  // Forward bit writer.
  layout.struct @zstd_bw expect_size 48 {
    layout.field @buf : !llvm.ptr
    layout.field @pos : i64
    layout.field @cap : i64
    layout.field @acc : i64
    layout.field @nb : i64                      // bits held in acc
    layout.field @ovf : i64                     // nonzero: a write did not fit
  }

  // FSE compression table (FSE_buildCTable).
  layout.struct @zstd_ct expect_size 1544 {
    layout.field @log : i64
    layout.field @state : i16 count 512         // next-state table
    layout.field @tt : i32 count 128            // {deltaNbBits, deltaFindState} per symbol
  }

  // Huffman construction work area.
  layout.struct @zstd_huf_ws expect_size 10752 {
    layout.field @nodes : i32 count 2112        // {count, parent, symbol, nbBits} from node -1
    layout.field @bits : i8 count 256
    layout.field @codes : i16 count 256
    layout.field @weights : i8 count 256
    layout.field @hdr : i8 count 304
    layout.field @rank : i32 count 16
    layout.field @nbpr : i16 count 16           // codes per length
    layout.field @valpr : i16 count 16          // first code per length
    layout.field @bits2 : i8 count 256          // trial table of HUF_optimalTableLog
    layout.field @codes2 : i16 count 256
    layout.field @pad : i8 count 80
  }
}
