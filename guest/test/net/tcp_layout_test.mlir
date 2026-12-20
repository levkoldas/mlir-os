// TCB layout (guest/layout/tcp_conn.mlir, spec §11.4): the hot part that
// per-segment processing touches is at most 16 cache lines and keeps its
// groups on line boundaries; rare options live in the cold block.
//
// test_tcp_tcb_hot_cold  layout.size @tcp_conn <= 1024 (the single
//                        1464-byte TCB failed this); the lookup line, the
//                        deadline array, the timer and the congestion controller
//                        start cache lines; the cold block holds the
//                        listener, keepalive, undo and ECN details and is
//                        reachable from a TCB that tcp_tcb_new built (the
//                        connection-state wait there, the bucket -1).
module {
  llvm.func @tcp_tcb_new() -> !llvm.ptr
  llvm.func @tcp_tcb_discard(!llvm.ptr)
  llvm.func @tcpi_wait(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_tcp_tcb_hot_cold() -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c63 = arith.constant 63 : i64
    %m1 = arith.constant -1 : i64
    %lim = arith.constant 1024 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %hot = layout.size @tcp_conn
    %small = arith.cmpi ule, %hot, %lim : i64
    %e1 = func.call @t_expect(%c0, %small, %k1) : (i64, i1, i64) -> i64
    %o1 = layout.offset @tcp_conn::@rto_due
    %o2 = layout.offset @tcp_conn::@node
    %o3 = layout.offset @tcp_conn::@cc
    %o4 = layout.offset @tcp_conn::@rx_wait
    %a1 = arith.ori %o1, %o2 : i64
    %a2 = arith.ori %a1, %o3 : i64
    %a3 = arith.ori %a2, %o4 : i64
    %mis = arith.andi %a3, %c63 : i64
    %e2 = func.call @t_expect_eq(%e1, %mis, %c0, %k2) : (i64, i64, i64, i64) -> i64
    %ol = layout.offset @tcp_conn::@lock
    %e3 = func.call @t_expect_eq(%e2, %ol, %c0, %k3) : (i64, i64, i64, i64) -> i64
    %t = llvm.call @tcp_tcb_new() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    %e4 = func.call @t_expect(%e3, %ok, %k4) : (i64, i1, i64) -> i64
    %r = scf.if %ok -> (i64) {
      %cb = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %b = layout.load %cb, @tcp_cold::@bucket : !llvm.ptr -> i64
      %e5 = func.call @t_expect_eq(%e4, %b, %m1, %k5) : (i64, i64, i64, i64) -> i64
      %sw = llvm.call @tcpi_wait(%t, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %want = layout.addr %cb, @tcp_cold::@state_wait : !llvm.ptr
      %same = llvm.icmp "eq" %sw, %want : !llvm.ptr
      %e6 = func.call @t_expect(%e5, %same, %k6) : (i64, i1, i64) -> i64
      llvm.call @tcp_tcb_discard(%t) : (!llvm.ptr) -> ()
      scf.yield %e6 : i64
    } else {
      scf.yield %e4 : i64
    }
    return %r : i64
  }
}
