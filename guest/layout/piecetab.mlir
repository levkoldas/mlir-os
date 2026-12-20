// Piece table (guest/lib/container/piecetab.mlir).
module {
  // A piece: len bytes at base + off, or at add buffer + off when base is
  // null (the add buffer moves when it grows).
  layout.struct @piece expect_size 24 {
    layout.field @base : !llvm.ptr
    layout.field @off : i64
    layout.field @len : i64
  }
  layout.const @PT_PIECES_MAX = 64      // more pieces: compacted into one
  layout.const @PT_PIECES_CAP = 68      // array entries (an edit adds at most 2)
  layout.struct @piecetab expect_size 56 {
    layout.field @add : !llvm.ptr       // append-only add buffer
    layout.field @add_len : i64
    layout.field @add_cap : i64
    layout.field @pieces : !llvm.ptr    // PT_PIECES_CAP @piece entries
    layout.field @count : i64           // pieces in use
    layout.field @len : i64             // text length
    layout.field @pad : i64
  }
}
