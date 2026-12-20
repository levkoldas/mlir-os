// Pipe (guest/sync/pipe.mlir): single-producer single-consumer ring that
// carries bytes or typed records.
module {
  layout.struct @pipe expect_size 112 {
    layout.field @head : i64            // writer index (release store)
    layout.field @tail : i64            // reader index (release store)
    layout.field @cap : i64             // capacity, power of two
    layout.field @buf : !llvm.ptr
    layout.field @flags : i64           // bit 0 writer closed, bit 1 reader
                                        // closed, bit 2 cancelled
    layout.field @refs : i64
    layout.field @readable : i64 count 4   // wait object (sched/wait.mlir)
    layout.field @writable : i64 count 4   // wait object
  }
  // Record types (shell pipelines, spec §17.2); a record is a u64 header
  // (type in the low byte, payload length above it) and the payload.
  layout.const @REC_LINE = 1            // a text line, without its newline
  layout.const @REC_TEXT = 2            // text that the next record continues
  layout.const @REC_INT = 3             // i64
  layout.const @REC_OBJ = 4             // u64 store object id
  layout.const @REC_SPAN = 5            // {object id, offset, length} u64s
  layout.const @REC_MAX = 4096          // largest payload
}
