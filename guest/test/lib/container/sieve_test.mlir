// SIEVE tests.  A recorder installed as the eviction callback context logs
// every evicted key: word 0 holds the count, words 1.. the keys in order.
//
// test_sieve_kat: the trace 1 2 3 4 1 2 5 6 1 7 3 1 2 8 9 on a 4-entry
//   cache (NSDI 2024 Algorithm 1 semantics).  Hits are exactly the second
//   accesses of 1 and 2, the third of 1 and the last 1 and 2; evictions
//   are 3, 4, 5, 6, 7, 3: on 5 the hand sweeps from the tail clearing the
//   visited bits of 1 and 2 and evicts 3; it then stays put, so 6 evicts
//   4, 7 evicts 5, 3 evicts 6 and 8 evicts 7 without revisiting 1 and 2;
//   the hand then rests on 3 (inserted after 7), which 9 evicts.  Keys
//   1, 2, 8, 9 end up resident.  Capacity 0 is rejected.
// test_sieve_scan: 10 hot keys interleaved 1:1 with 5000 never-repeated
//   keys on a 32-entry cache: after warm-up every hot access hits (the
//   one-hit wonders are evicted instead), and at every step the resident
//   count (misses - evictions) stays <= 32 with evictions occurring.
module {
  llvm.func @sieve_create(i64) -> !llvm.ptr
  llvm.func @sieve_destroy(!llvm.ptr)
  llvm.func @sieve_access(!llvm.ptr, i64) -> i64
  llvm.func @sieve_set_evict(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @sv_trace(dense<[1, 2, 3, 4, 1, 2, 5, 6, 1, 7, 3, 1, 2, 8, 9]> : tensor<15xi64>) {addr_space = 0 : i32} : !llvm.array<15 x i64>
  llvm.mlir.global internal constant @sv_hits(dense<[0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0]> : tensor<15xi64>) {addr_space = 0 : i32} : !llvm.array<15 x i64>
  llvm.mlir.global internal constant @sv_evicted(dense<[3, 4, 5, 6, 7, 3]> : tensor<6xi64>) {addr_space = 0 : i32} : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @sv_final(dense<[1, 2, 8, 9]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>

  // Eviction callback: appends key to the recorder (at most 4095 kept).
  func.func private @rec_evicted(%rec: !llvm.ptr, %key: i64) {
    %c1 = arith.constant 1 : i64
    %lim = arith.constant 4095 : i64
    %n = llvm.load %rec : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %lim : i64
    scf.if %room {
      %i = arith.addi %n, %c1 : i64
      %p = llvm.getelementptr %rec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %key, %p : i64, !llvm.ptr
    }
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %rec : i64, !llvm.ptr
    return
  }

  func.func @test_sieve_kat() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c15 = arith.constant 15 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %c32k = arith.constant 32768 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad = llvm.call @sieve_create(%c0) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %bad, %null : !llvm.ptr
    %r0 = func.call @t_expect(%c0, %isnull, %c1) : (i64, i1, i64) -> i64
    %s = llvm.call @sieve_create(%c4) : (i64) -> !llvm.ptr
    %rec = llvm.call @alloc_zeroed(%c32k) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @rec_evicted
    llvm.call @sieve_set_evict(%s, %fp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %tr = llvm.mlir.addressof @sv_trace : !llvm.ptr
    %hw = llvm.mlir.addressof @sv_hits : !llvm.ptr
    %r1 = scf.for %i = %c0 to %c15 step %c1 iter_args(%acc = %r0) -> (i64) : i64 {
      %kp = llvm.getelementptr %tr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %wp = llvm.getelementptr %hw[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %h = llvm.call @sieve_access(%s, %k) : (!llvm.ptr, i64) -> i64
      %code = arith.addi %c100, %i : i64
      %a = func.call @t_expect_eq(%acc, %h, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    }
    %n = llvm.load %rec : !llvm.ptr -> i64
    %r2 = func.call @t_expect_eq(%r1, %n, %c6, %c2) : (i64, i64, i64, i64) -> i64
    %ew = llvm.mlir.addressof @sv_evicted : !llvm.ptr
    %r3 = scf.for %i = %c0 to %c6 step %c1 iter_args(%acc = %r2) -> (i64) : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %gp = llvm.getelementptr %rec[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %g = llvm.load %gp : !llvm.ptr -> i64
      %wp = llvm.getelementptr %ew[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %code = arith.addi %c200, %i : i64
      %a = func.call @t_expect_eq(%acc, %g, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    }
    // The final residents hit; hits evict nothing.
    %fw = llvm.mlir.addressof @sv_final : !llvm.ptr
    %r4 = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %r3) -> (i64) : i64 {
      %kp = llvm.getelementptr %fw[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %h = llvm.call @sieve_access(%s, %k) : (!llvm.ptr, i64) -> i64
      %code = arith.addi %c300, %i : i64
      %a = func.call @t_expect_eq(%acc, %h, %c1, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    }
    %n2 = llvm.load %rec : !llvm.ptr -> i64
    %r5 = func.call @t_expect_eq(%r4, %n2, %c6, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @sieve_destroy(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    return %r5 : i64
  }

  func.func @test_sieve_scan() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c100 = arith.constant 100 : i64
    %c5000 = arith.constant 5000 : i64
    %c32k = arith.constant 32768 : i64
    %scan0 = arith.constant 1000000 : i64
    %s = llvm.call @sieve_create(%c32) : (i64) -> !llvm.ptr
    %rec = llvm.call @alloc_zeroed(%c32k) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @rec_evicted
    llvm.call @sieve_set_evict(%s, %fp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // (acc, misses)
    %r:2 = scf.for %i = %c0 to %c5000 step %c1 iter_args(%acc = %c0, %miss = %c0) -> (i64, i64) : i64 {
      %hot = arith.remui %i, %c10 : i64
      %h = llvm.call @sieve_access(%s, %hot) : (!llvm.ptr, i64) -> i64
      %hit = arith.cmpi eq, %h, %c1 : i64
      %nwarm = arith.cmpi ult, %i, %c100 : i64
      %okh = arith.ori %hit, %nwarm : i1
      %a1 = func.call @t_expect(%acc, %okh, %c1) : (i64, i1, i64) -> i64
      %m1 = arith.subi %c1, %h : i64
      %miss1 = arith.addi %miss, %m1 : i64
      %sk = arith.addi %scan0, %i : i64
      %h2 = llvm.call @sieve_access(%s, %sk) : (!llvm.ptr, i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %h2, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %miss2 = arith.addi %miss1, %c1 : i64
      %ev = llvm.load %rec : !llvm.ptr -> i64
      %res = arith.subi %miss2, %ev : i64
      %fits = arith.cmpi ule, %res, %c32 : i64
      %a3 = func.call @t_expect(%a2, %fits, %c3) : (i64, i1, i64) -> i64
      scf.yield %a3, %miss2 : i64, i64
    }
    %ev = llvm.load %rec : !llvm.ptr -> i64
    %some = arith.cmpi ugt, %ev, %c100 : i64
    %c4 = arith.constant 4 : i64
    %r2 = func.call @t_expect(%r#0, %some, %c4) : (i64, i1, i64) -> i64
    llvm.call @sieve_destroy(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    return %r2 : i64
  }
}
