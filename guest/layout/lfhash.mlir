// Lock-free hash set records (guest/lib/container/lfhash.mlir).
module {
  // Reservation slots of a traversal (SCOT's Hp0..Hp3).
  layout.const @LFH_NEXT = 0
  layout.const @LFH_CURR = 1
  layout.const @LFH_PREV = 2             // the last safe node
  layout.const @LFH_UNSAFE = 3           // the first logically deleted one
  // Node, embedded in each member; next's bit 0 marks the member deleted.
  layout.struct @lfh_node expect_size 64 {
    layout.field @next : !llvm.ptr
    layout.field @key : i64
    layout.field @cr : @cr_node
  }
  // Set header; 2^bits bucket heads follow.
  layout.struct @lfh expect_size 32 {
    layout.field @dom : !llvm.ptr       // the set's reclamation domain
    layout.field @bits : i64
    layout.field @fn : !llvm.ptr        // fn(obj) after a removal's grace
    layout.field @count : i64           // members
  }
}
