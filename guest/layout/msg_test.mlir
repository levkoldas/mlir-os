// Contexts of the private message transport tests
// (guest/test/net/msg_test.mlir).
module {
  // The wire tests: endpoint b under test and the test's own IK initiator
  // X on a plain UDP socket (session keys, transport counter, buffers).
  layout.struct @msg_wt expect_size 176 {
    layout.field @ep : !llvm.ptr              // endpoint b
    layout.field @sock : !llvm.ptr            // X's socket
    layout.field @me : i8 count 16            // our address
    layout.field @port_b : i64
    layout.field @bidx : i64                  // b's session index for X
    layout.field @xsa : !llvm.ptr             // X -> b AEAD context
    layout.field @xra : !llvm.ptr             // b -> X AEAD context
    layout.field @ctr : i64                   // X's next transport counter
    layout.field @inc : i64                   // X's incarnation
    layout.field @plen : i64                  // payload bytes of the last DATA received
    layout.field @pkt : !llvm.ptr             // 2 KiB send buffer
    layout.field @rx : !llvm.ptr              // 2 KiB receive buffer
    layout.field @xpub : i8 count 32
    layout.field @bpub : i8 count 32
    layout.field @init : !llvm.ptr            // X's init message (113 bytes)
  }

  // Argument of a sending task: msg_send(ep, pub, buf, len, timeout).
  layout.struct @msg_wt_send expect_size 40 {
    layout.field @ep : !llvm.ptr
    layout.field @pub : !llvm.ptr
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @timeout : i64
  }
}
