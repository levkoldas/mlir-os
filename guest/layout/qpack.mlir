// QPACK encoder and decoder records (net/quic/qpack.mlir, RFC 9204).
module {
  // Pending QPACK stream output.
  layout.struct @qp_out expect_size 24 {
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @cap : i64
  }

  // QPACK dynamic table (RFC 9204 §3.2).
  layout.struct @qp_table expect_size 48 {
    layout.field @slots : !llvm.ptr  // qp_entry ring
    layout.field @nslots : i64
    layout.field @cap : i64
    layout.field @size : i64
    layout.field @inserts : i64
    layout.field @oldest : i64
  }

  // Dynamic table entry.
  layout.struct @qp_entry expect_size 32 {
    layout.field @data : !llvm.ptr  // name then value
    layout.field @nlen : i64
    layout.field @vlen : i64
    layout.field @refs : i64
  }

  // Blocked field section.
  layout.struct @qp_blocked expect_size 16 {
    layout.field @sid : i64
    layout.field @ric : i64
  }

  // Outstanding encoded section; absolute indices[n] follow.
  layout.struct @qp_section expect_size 32 {
    layout.field @next : !llvm.ptr
    layout.field @sid : i64
    layout.field @ric : i64
    layout.field @n : i64
  }

  // QPACK decoder (QPACK_DEC_BYTES).
  layout.struct @qp_dec expect_size 168 {
    layout.field @out : @qp_out
    layout.field @table : @qp_table
    layout.field @max_cap : i64
    layout.field @max_blocked : i64
    layout.field @krc : i64
    layout.field @pend : !llvm.ptr
    layout.field @pend_len : i64
    layout.field @blocked : !llvm.ptr  // qp_blocked x max_blocked
    layout.field @nblocked : i64
    layout.field @stats : i64 count 5  // qpack_dec_stat
  }

  // QPACK encoder (QPACK_ENC_BYTES).
  layout.struct @qp_enc expect_size 192 {
    layout.field @out : @qp_out
    layout.field @table : @qp_table
    layout.field @peer_cap : i64
    layout.field @peer_blocked : i64
    layout.field @krc : i64
    layout.field @flags : i64
    layout.field @sections : !llvm.ptr  // qp_section list
    layout.field @partial_len : i64
    layout.field @partial : i8 count 16
    layout.field @stats : i64 count 6  // qpack_enc_stat
    layout.field @applied : i64
  }
}
