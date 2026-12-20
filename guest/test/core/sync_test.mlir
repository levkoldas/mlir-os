// Lock tests (core/sync.mlir).
//
// test_sync_mcs: one batch task per CPU takes the MCS lock 20000 times,
//   each with its own on-stack node, and increments a plain counter inside;
//   the counter ends at tasks * 20000 and the tail is null again.
// test_sync_seq: one writer publishes 20000 versions of a two-word payload
//   {v, ~v} under seq_write_begin/end while one reader task per other CPU
//   reads it through seq_read_begin/seq_read_retry until the writer is
//   done; every accepted read is consistent (b == ~a), and the counter
//   advanced by 2 * 20000.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @mcs_tail() {alignment = 64 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @mcs_count(0 : i64) {alignment = 64 : i64} : i64
  // Seqlock payload: counter (i32), a, b.
  llvm.mlir.global internal @seq_ctr(0 : i32) {alignment = 64 : i64} : i32
  llvm.mlir.global internal @seq_a(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @seq_b(-1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @seq_done(0 : i64) {alignment = 64 : i64} : i64
  llvm.func @mcs_lock(!llvm.ptr, !llvm.ptr)
  llvm.func @mcs_unlock(!llvm.ptr, !llvm.ptr)
  llvm.func @seq_read_begin(!llvm.ptr) -> i32
  llvm.func @seq_read_retry(!llvm.ptr, i32) -> i1
  llvm.func @seq_write_begin(!llvm.ptr)
  llvm.func @seq_write_end(!llvm.ptr)
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @mcs_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rounds = arith.constant 20000 : i64
    %nsz = layout.size @mcs_node
    %node = llvm.alloca %nsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lock = llvm.mlir.addressof @mcs_tail : !llvm.ptr
    %cg = llvm.mlir.addressof @mcs_count : !llvm.ptr
    scf.for %i = %c0 to %rounds step %c1 : i64 {
      llvm.call @mcs_lock(%lock, %node) : (!llvm.ptr, !llvm.ptr) -> ()
      %v = llvm.load %cg : !llvm.ptr -> i64
      %v1 = arith.addi %v, %c1 : i64
      llvm.store %v1, %cg : i64, !llvm.ptr
      llvm.call @mcs_unlock(%lock, %node) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  func.func @test_sync_mcs() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %rounds = arith.constant 20000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cpg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cpg : !llvm.ptr -> i64
    %tasks = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    %cg0 = llvm.mlir.addressof @mcs_count : !llvm.ptr
    llvm.store %c0, %cg0 : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = work.spawn @mcs_worker(%null) batch
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %e = work.join %t
    }
    %cg = llvm.mlir.addressof @mcs_count : !llvm.ptr
    %got = llvm.load %cg : !llvm.ptr -> i64
    %want = arith.muli %n, %rounds : i64
    %lock = llvm.mlir.addressof @mcs_tail : !llvm.ptr
    %tl = llvm.load %lock : !llvm.ptr -> !llvm.ptr
    %free = llvm.icmp "eq" %tl, %null : !llvm.ptr
    %e1 = llvm.call @t_expect_eq(%c0, %got, %want, %c1) : (i64, i64, i64, i64) -> i64
    %c2 = arith.constant 2 : i64
    %e2 = llvm.call @t_expect(%e1, %free, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }

  // Reads the payload until the writer is done; returns the number of
  // inconsistent reads.
  func.func private @seq_reader(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %sq = llvm.mlir.addressof @seq_ctr : !llvm.ptr
    %ga = llvm.mlir.addressof @seq_a : !llvm.ptr
    %gb = llvm.mlir.addressof @seq_b : !llvm.ptr
    %gd = llvm.mlir.addressof @seq_done : !llvm.ptr
    %bad = scf.while (%errs = %c0) : (i64) -> i64 {
      %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %more = arith.cmpi eq, %d, %c0 : i64
      scf.condition(%more) %errs : i64
    } do {
    ^bb0(%errs: i64):
      %ab:2 = scf.while : () -> (i64, i64) {
        %s = llvm.call @seq_read_begin(%sq) : (!llvm.ptr) -> i32
        %a = llvm.load %ga atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %b = llvm.load %gb atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %r = llvm.call @seq_read_retry(%sq, %s) : (!llvm.ptr, i32) -> i1
        scf.condition(%r) %a, %b : i64, i64
      } do {
      ^bb0(%a: i64, %b: i64):
        scf.yield
      }
      %na = arith.xori %ab#0, %m1 : i64
      %ok = arith.cmpi eq, %na, %ab#1 : i64
      %e = arith.select %ok, %c0, %c1 : i64
      %errs1 = arith.addi %errs, %e : i64
      scf.yield %errs1 : i64
    }
    return %bad : i64
  }

  func.func @test_sync_seq() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %rounds = arith.constant 20000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cpg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cpg : !llvm.ptr -> i64
    %readers = arith.maxui %n, %c1 : i64
    %nr = arith.subi %readers, %c1 : i64
    %tasks = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    %sq = llvm.mlir.addressof @seq_ctr : !llvm.ptr
    %gd = llvm.mlir.addressof @seq_done : !llvm.ptr
    llvm.store %c0, %gd atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %ctr0 = llvm.load %sq : !llvm.ptr -> i32
    scf.for %i = %c0 to %nr step %c1 : i64 {
      %t = work.spawn @seq_reader(%null) batch
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
    }
    %ga = llvm.mlir.addressof @seq_a : !llvm.ptr
    %gb = llvm.mlir.addressof @seq_b : !llvm.ptr
    scf.for %i = %c0 to %rounds step %c1 : i64 {
      llvm.call @preempt_disable() : () -> ()
      llvm.call @seq_write_begin(%sq) : (!llvm.ptr) -> ()
      %v = arith.addi %i, %c1 : i64
      llvm.store %v, %ga atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      %nv = arith.xori %v, %m1 : i64
      llvm.store %nv, %gb atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.call @seq_write_end(%sq) : (!llvm.ptr) -> ()
      llvm.call @preempt_enable() : () -> ()
    }
    llvm.store %c1, %gd atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %errs = scf.for %i = %c0 to %nr step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %e = work.join %t
      %a = arith.addi %acc, %e : i64
      scf.yield %a : i64
    }
    %e1 = llvm.call @t_expect_eq(%c0, %errs, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %ctr1 = llvm.load %sq : !llvm.ptr -> i32
    %ctr = arith.subi %ctr1, %ctr0 : i32
    %ctr64 = arith.extui %ctr : i32 to i64
    %c2 = arith.constant 2 : i64
    %want = arith.muli %rounds, %c2 : i64
    %e2 = llvm.call @t_expect_eq(%e1, %ctr64, %want, %c2) : (i64, i64, i64, i64) -> i64
    return %e2 : i64
  }
}
