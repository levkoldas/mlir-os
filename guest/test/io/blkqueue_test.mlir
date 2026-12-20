// io/blkqueue.mlir: depth limit, in-flight list order (oldest first) and
// counters under out-of-order completion.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @bq_init(!llvm.ptr, i64)
  llvm.func @bq_full(!llvm.ptr) -> i1
  llvm.func @bq_start(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @bq_finish(!llvm.ptr, !llvm.ptr)
  llvm.func @bq_oldest(!llvm.ptr) -> i64
  llvm.func @bq_inflight(!llvm.ptr) -> i64
  llvm.func @bq_completed(!llvm.ptr) -> i64
  llvm.func @bq_peak(!llvm.ptr) -> i64

  func.func @test_blkqueue_depth_and_age() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %nodesz = layout.size @bq_node
    %bqsz = layout.size @bq
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %bq = llvm.call @alloc_zeroed(%bqsz) : (i64) -> !llvm.ptr
    %a = llvm.call @alloc_zeroed(%nodesz) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%nodesz) : (i64) -> !llvm.ptr
    %c = llvm.call @alloc_zeroed(%nodesz) : (i64) -> !llvm.ptr
    llvm.call @bq_init(%bq, %c2) : (!llvm.ptr, i64) -> ()
    %e0 = llvm.call @bq_oldest(%bq) : (!llvm.ptr) -> i64
    %k0 = arith.cmpi eq, %e0, %m1 : i64
    llvm.call @bq_start(%bq, %a, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f1 = llvm.call @bq_full(%bq) : (!llvm.ptr) -> i1
    %k1 = arith.xori %f1, %true : i1
    llvm.call @bq_start(%bq, %b, %c200) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f2 = llvm.call @bq_full(%bq) : (!llvm.ptr) -> i1
    // The newer one finishes first: the oldest stays a and a slot opens.
    llvm.call @bq_finish(%bq, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    %o2 = llvm.call @bq_oldest(%bq) : (!llvm.ptr) -> i64
    %k5 = arith.cmpi eq, %o2, %c100 : i64
    %f3 = llvm.call @bq_full(%bq) : (!llvm.ptr) -> i1
    %k3 = arith.xori %f3, %true : i1
    llvm.call @bq_start(%bq, %c, %c300) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %o1 = llvm.call @bq_oldest(%bq) : (!llvm.ptr) -> i64
    %k4 = arith.cmpi eq, %o1, %c100 : i64
    llvm.call @bq_finish(%bq, %a) : (!llvm.ptr, !llvm.ptr) -> ()
    %o3 = llvm.call @bq_oldest(%bq) : (!llvm.ptr) -> i64
    %k6 = arith.cmpi eq, %o3, %c300 : i64
    %n = llvm.call @bq_inflight(%bq) : (!llvm.ptr) -> i64
    %k7 = arith.cmpi eq, %n, %c1 : i64
    llvm.call @bq_finish(%bq, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    %o4 = llvm.call @bq_oldest(%bq) : (!llvm.ptr) -> i64
    %k8 = arith.cmpi eq, %o4, %m1 : i64
    %done = llvm.call @bq_completed(%bq) : (!llvm.ptr) -> i64
    %k9 = arith.cmpi eq, %done, %c3 : i64
    %peak = llvm.call @bq_peak(%bq) : (!llvm.ptr) -> i64
    %k10 = arith.cmpi eq, %peak, %c2 : i64
    // Reuse after the list emptied.
    llvm.call @bq_start(%bq, %b, %c300) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %o5 = llvm.call @bq_oldest(%bq) : (!llvm.ptr) -> i64
    %k11 = arith.cmpi eq, %o5, %c300 : i64
    llvm.call @bq_finish(%bq, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    %a1 = arith.andi %k0, %k1 : i1
    %a2 = arith.andi %a1, %f2 : i1
    %a3 = arith.andi %a2, %k3 : i1
    %a4 = arith.andi %a3, %k4 : i1
    %a5 = arith.andi %a4, %k5 : i1
    %a6 = arith.andi %a5, %k6 : i1
    %a7 = arith.andi %a6, %k7 : i1
    %a8 = arith.andi %a7, %k8 : i1
    %a9 = arith.andi %a8, %k9 : i1
    %a10 = arith.andi %a9, %k10 : i1
    %ok = arith.andi %a10, %k11 : i1
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    llvm.call @free(%bq) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }
}
