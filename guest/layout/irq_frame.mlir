// Interrupt frame passed to native.interrupt_entry handlers: every general
// register the stub pushes (compiler/lib/Conversion/LowerNative.cpp
// isrStubAsm; the last pushed comes first), the error code (0 for vectors
// without one) and the hardware frame.  The interrupted rbp is the i64
// just below the frame (the stub's frame pointer slot).
module {
  layout.struct @irq_frame expect_size 160 {
    layout.field @r15 : i64
    layout.field @r14 : i64
    layout.field @r13 : i64
    layout.field @r12 : i64
    layout.field @rbx : i64
    layout.field @r11 : i64
    layout.field @r10 : i64
    layout.field @r9 : i64
    layout.field @r8 : i64
    layout.field @rdi : i64
    layout.field @rsi : i64
    layout.field @rdx : i64
    layout.field @rcx : i64
    layout.field @rax : i64
    layout.field @error_code : i64
    layout.field @rip : i64
    layout.field @cs : i64
    layout.field @rflags : i64
    layout.field @rsp : i64
    layout.field @ss : i64
  }
}
