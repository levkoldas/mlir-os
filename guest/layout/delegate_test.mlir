// Flat-combining test blocks (guest/test/core/delegate_test.mlir).
module {
  // apply_task argument: fc_apply(op 1, a0) on s, then set *flag.
  layout.struct @fct_args expect_size 24 {
    layout.field @s : !llvm.ptr
    layout.field @a0 : i64
    layout.field @flag : !llvm.ptr
  }
  // Adaptive-delegation tests (delegate_adapt_test.mlir): one requester.
  layout.struct @fct_req expect_size 32 {
    layout.field @s : !llvm.ptr         // the shared block (@fct_shared)
    layout.field @job : !llvm.ptr       // job to work for (null: inherit)
    layout.field @a0 : i64              // argument (microseconds to burn)
    layout.field @op : i64
  }
  // Shared block of the counter and lock tests.
  layout.struct @fct_shared expect_size 320 {
    layout.field @fc : @fc
    layout.field @counter : i64
    layout.field @violations : i64      // exclusion violations
    layout.field @inside : i64          // fn-inside flag
    layout.field @bitmap : !llvm.ptr
    layout.field @total : i64
    layout.field @b_done : i64
    layout.field @c_locked : i64
    layout.field @d_done : i64
    layout.field @go : @wait
    layout.field @c_locked_w : @wait
    layout.field @b_args : @fct_args
    layout.field @d_args : @fct_args
    layout.field @pad : i64 count 2
  }
  // order_task argument.
  layout.struct @fct_order_arg expect_size 16 {
    layout.field @block : !llvm.ptr
    layout.field @index : i64
  }
  // Order test block.
  layout.struct @fct_order expect_size 448 {
    layout.field @fc : @fc
    layout.field @len : i64             // log length
    layout.field @calls : i64           // fn calls
    layout.field @log : i64 count 8
    layout.field @pad : i64 count 14
    layout.field @args : @fct_order_arg count 8
  }
}
