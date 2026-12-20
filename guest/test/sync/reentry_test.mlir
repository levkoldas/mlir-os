// Regression tests of sync/hazard.mlir and sync/pipe.mlir edge cases.
//
// test_hp_retire_in_scan: a retired object whose free function retires
//   another object (fn runs inside the scan, interrupts off): the second
//   object must reach a later scan and be freed.  A scan that stored its
//   kept list over the list head lost every retirement made by a free
//   function.  Codes: 1 the first object not freed, 2 the nested one not
//   freed by the next scan.
// test_pipe_get_skip: a record whose payload does not fit the caller's
//   buffer is skipped with -EMSGSIZE and the next record is read intact,
//   also with a zero-length buffer (whose skip used to stop at once and
//   leave the payload in the pipe, read next as a header), and the end of
//   the stream met while skipping is -EIO, as when the record is read
//   (it was reported as -EMSGSIZE).  Codes: 1 the skip, 2 the next
//   record, 4 the cut-short skip.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @hp_retire(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @hp_reclaim() -> i64
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pipe_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @pipe_write(!llvm.ptr, !llvm.ptr, i64) -> i64

  // Objects freed by the free functions below (scan counts).
  llvm.mlir.global internal @freed_outer(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @freed_inner(0 : i64) {alignment = 8 : i64} : i64
  // The object free_outer retires (null once retired).
  llvm.mlir.global internal @pending() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }

  // Objects are 64 zeroed bytes whose start is their @hp_node.
  func.func private @free_inner(%o: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @freed_inner : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    %v1 = arith.addi %v, %c1 : i64
    llvm.store %v1, %g : i64, !llvm.ptr
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return
  }

  func.func private @free_outer(%o: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @freed_outer : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    %v1 = arith.addi %v, %c1 : i64
    llvm.store %v1, %g : i64, !llvm.ptr
    %pg = llvm.mlir.addressof @pending : !llvm.ptr
    %n = llvm.load %pg : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %n, %z : !llvm.ptr
    scf.if %has {
      llvm.store %z, %pg : !llvm.ptr, !llvm.ptr
      %fi = work.fn_addr @free_inner
      llvm.call @hp_retire(%n, %n, %fi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_hp_retire_in_scan() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %go = llvm.mlir.addressof @freed_outer : !llvm.ptr
    %gi = llvm.mlir.addressof @freed_inner : !llvm.ptr
    llvm.store %c0, %go : i64, !llvm.ptr
    llvm.store %c0, %gi : i64, !llvm.ptr
    %a = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %pg = llvm.mlir.addressof @pending : !llvm.ptr
    llvm.store %b, %pg : !llvm.ptr, !llvm.ptr
    // Retire lists are per CPU: stay on this one for both scans.
    %fl = native.irq_save
    %fo = work.fn_addr @free_outer
    llvm.call @hp_retire(%a, %a, %fo) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %n1 = llvm.call @hp_reclaim() : () -> i64
    %n2 = llvm.call @hp_reclaim() : () -> i64
    native.irq_restore %fl
    %vo = llvm.load %go : !llvm.ptr -> i64
    %vi = llvm.load %gi : !llvm.ptr -> i64
    %ok1 = arith.cmpi eq, %vo, %c1 : i64
    %ok2 = arith.cmpi eq, %vi, %c1 : i64
    %r1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
    return %r2 : i64
  }

  func.func @test_pipe_get_skip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %emsgsize = arith.constant -90 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %src = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %b7 = arith.constant 7 : i8
    llvm.store %b7, %src : i8, !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %p = llvm.call @pipe_create(%c64) : (i64) -> !llvm.ptr
    // A 16-byte record of type 9, then a 1-byte record of type 7.
    %w1 = llvm.call @pipe_put(%p, %c9, %src, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %w2 = llvm.call @pipe_put(%p, %c7, %src, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %g1 = llvm.call @pipe_get(%p, %z, %c0, %lenp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %skip = arith.cmpi eq, %g1, %emsgsize : i64
    %g2 = llvm.call @pipe_get(%p, %buf, %c64, %lenp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %len = llvm.load %lenp : !llvm.ptr -> i64
    %byte = llvm.load %buf : !llvm.ptr -> i8
    %t7 = arith.cmpi eq, %g2, %c7 : i64
    %l1 = arith.cmpi eq, %len, %c1 : i64
    %v7 = arith.cmpi eq, %byte, %b7 : i8
    %n0 = arith.andi %t7, %l1 : i1
    %next = arith.andi %n0, %v7 : i1
    %r1 = func.call @t_expect(%c0, %skip, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @t_expect(%r1, %next, %c2) : (i64, i1, i64) -> i64
    // A record of 4096 payload bytes cut short by the end of the stream
    // while it is skipped: -EIO, as when it is read whole.
    %hdr = arith.constant 1048585 : i64
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %hdr, %hp : i64, !llvm.ptr
    %c8 = arith.constant 8 : i64
    %w3 = llvm.call @pipe_write(%p, %hp, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %w4 = llvm.call @pipe_write(%p, %src, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
    %g3 = llvm.call @pipe_get(%p, %buf, %c4, %lenp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %eio = arith.constant -5 : i64
    %cut = arith.cmpi eq, %g3, %eio : i64
    %r3 = func.call @t_expect(%r2, %cut, %c4) : (i64, i1, i64) -> i64
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    return %r3 : i64
  }
}
