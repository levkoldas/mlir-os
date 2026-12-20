// Read-optimised key/value table (net/seqtab.mlir): a header line, then
// the slots, each a @seqtab_slot followed by the table's value words.
module {
  layout.const @SEQTAB_PROBE = 8        // slots a key may occupy
  layout.struct @seqtab align 64 expect_size 64 {
    layout.field @lock : i32            // writers (spin_lock_irqsave)
    layout.field @pad0 : i32
    layout.field @mask : i64            // slots - 1
    layout.field @vwords : i64          // value words per slot
    layout.field @live : i64            // used slots (read: empty fast path)
    layout.field @pad1 : i64 count 4
  }
  layout.struct @seqtab_slot expect_size 32 {
    layout.field @seq : i64             // odd while a writer changes it
    layout.field @used : i64            // 1: holds key
    layout.field @key : i64
    layout.field @stamp : i64           // eviction order: lowest goes first
  }
}
