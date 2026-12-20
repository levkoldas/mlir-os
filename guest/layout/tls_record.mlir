// TLS 1.3 record protection state of guest/net/tls/record.mlir, embedded
// twice in @tls_conn.
module {
  // Records per AEAD batch (net/tls/record.mlir tls_record_seal_batch /
  // tls_record_open_batch; net/tls/conn.mlir's input buffer holds as many
  // maximal records).
  layout.const @TLS_BATCH_RECORDS = 8
  layout.struct @tls_aead expect_size 40 {
    layout.field @suite : i64           // 0 = no protection yet
    layout.field @seq : i64
    layout.field @iv : i8 count 12
    layout.field @pad0 : i8 count 4
    layout.field @ctx : !llvm.ptr       // algo.aead_init context, null without protection
  }
}
