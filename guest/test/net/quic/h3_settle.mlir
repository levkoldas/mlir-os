// Shared by the HTTP/3 loopback tests (h3_loop_test, h3_blocked_test):
//
//   t_h3_settle()   after a test's connections to the guest's HTTP/3
//       server (net/quic/h3.mlir) closed: waits (up to 3 s, polling every
//       10 ms) until the server freed its side of them (closing / draining
//       last three PTOs, RFC 9000 §10.2), so no connection memory is
//       returned while later tests measure free pages.  Returns at once
//       before h3_start.
module {
  llvm.func @sleep_ns(i64) -> i1
  func.func private @h3_endpoint() -> !llvm.ptr
  func.func private @quic_ep_stat(!llvm.ptr, i64) -> i64

  func.func @t_h3_settle() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c300 = arith.constant 300 : i64
    %ms10 = arith.constant 10000000 : i64
    %ep = func.call @h3_endpoint() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %ep, %null : !llvm.ptr
    scf.if %has {
      %r = scf.while (%i = %c0) : (i64) -> i64 {
        %n = func.call @quic_ep_stat(%ep, %c3) : (!llvm.ptr, i64) -> i64
        %busy = arith.cmpi sgt, %n, %c0 : i64
        %more = arith.cmpi slt, %i, %c300 : i64
        %go = arith.andi %busy, %more : i1
        scf.condition(%go) %i : i64
      } do {
      ^bb0(%i: i64):
        %s = llvm.call @sleep_ns(%ms10) : (i64) -> i1
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      }
    }
    return
  }
}
