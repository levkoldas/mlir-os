// Intrusive doubly linked list (guest/lib/container/ilist.mlir).
module {
  // List head and list node share one record: a head is the sentinel of a
  // circular list; an all-zero head is an empty list too.
  layout.struct @ilist_node expect_size 16 {
    layout.field @next : !llvm.ptr
    layout.field @prev : !llvm.ptr
  }
}
