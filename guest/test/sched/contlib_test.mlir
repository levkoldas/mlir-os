// Parallel library ops inside a continuation (ring0-expand-work).
//
// test_work_continuation_library: a continuation (work.start, I/O class)
// computes algo.crc crc32c over 4 MiB and algo.sort over 512 Ki random
// keys, both above the library cutoffs (crc_par_chunks > 1 from 1 MiB,
// IPS4o from 2 * IPS_STRIPE_MIN = 128 Ki keys), so each runs the parallel
// entry as a group child task while the frame is suspended in
// work.group_wait instead of blocking its executor.  The CRC must equal
// crc32c_seq's and the keys sort_u64's result, both computed on the test
// task first.  Prints
//   contlib: crc 4MiB seq_us <a> cont_us <b> sort 512Ki seq_us <c> cont_us <d>
// (sequential reference against the continuation's parallel form).
module {
  llvm.mlir.global internal constant @m_head("contlib: crc 4MiB seq_us \00")
  llvm.mlir.global internal constant @m_cc(" cont_us \00")
  llvm.mlir.global internal constant @m_sort(" sort 512Ki seq_us \00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @sort_u64(!llvm.ptr, i64)
  func.func private @crc32c_seq(i32, !llvm.ptr, i64) -> i32

  // Record words: 0 data, 1 bytes, 2 keys, 3 key count, 4 crc, 5 crc ns,
  // 6 sort ns; the wait object at byte 64.
  func.func private @word(%r: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @lib_cont(%r: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %p0 = func.call @word(%r, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %buf = llvm.load %p0 : !llvm.ptr -> !llvm.ptr
    %p1 = func.call @word(%r, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = func.call @word(%r, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %keys = llvm.load %p2 : !llvm.ptr -> !llvm.ptr
    %p3 = func.call @word(%r, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %nk = llvm.load %p3 : !llvm.ptr -> i64
    %seed = arith.constant 0 : i32
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %crc = algo.crc crc32c %seed, %buf, %n
    %t1 = llvm.call @monotonic_ns() : () -> i64
    algo.sort %keys, %nk
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %cz = arith.extui %crc : i32 to i64
    %p4 = func.call @word(%r, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %cz, %p4 : i64, !llvm.ptr
    %dc = arith.subi %t1, %t0 : i64
    %p5 = func.call @word(%r, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %dc, %p5 : i64, !llvm.ptr
    %ds = arith.subi %t2, %t1 : i64
    %p6 = func.call @word(%r, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %ds, %p6 : i64, !llvm.ptr
    %obj = func.call @word(%r, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    work.wake %obj, %c1
    return
  }

  // n words of xorshift64 from seed s.
  func.func private @fill(%p: !llvm.ptr, %n: i64, %s: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%x = %s) -> (i64) : i64 {
      %a = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %d = arith.shli %x2, %c9 : i64
      %x3 = arith.xori %x2, %d : i64
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %x3, %q : i64, !llvm.ptr
      scf.yield %x3 : i64
    }
    return
  }

  func.func private @us(%ns: i64) {
    %k = arith.constant 1000 : i64
    %u = arith.divui %ns, %k : i64
    llvm.call @putu64(%u) : (i64) -> ()
    return
  }

  func.func @test_work_continuation_library() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %nb = arith.constant 4194304 : i64
    %nw = arith.constant 524288 : i64
    %nk = arith.constant 524288 : i64
    %kb = arith.constant 4194304 : i64
    %rb = arith.constant 128 : i64
    %z32 = arith.constant 0 : i32
    %buf = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %keys = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
    %ref = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
    %r = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %s1 = arith.constant 88172645463325252 : i64
    %s2 = arith.constant 2463534242 : i64
    func.call @fill(%buf, %nw, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @fill(%keys, %nk, %s2) : (!llvm.ptr, i64, i64) -> ()
    %u = llvm.call @memcpy(%ref, %keys, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Sequential references on this task.
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %want = func.call @crc32c_seq(%z32, %buf, %nb) : (i32, !llvm.ptr, i64) -> i32
    %t1 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @sort_u64(%ref, %nk) : (!llvm.ptr, i64) -> ()
    %t2 = llvm.call @monotonic_ns() : () -> i64
    // The continuation.
    %p0 = func.call @word(%r, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %buf, %p0 : !llvm.ptr, !llvm.ptr
    %p1 = func.call @word(%r, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %nb, %p1 : i64, !llvm.ptr
    %p2 = func.call @word(%r, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %keys, %p2 : !llvm.ptr, !llvm.ptr
    %p3 = func.call @word(%r, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %nk, %p3 : i64, !llvm.ptr
    %obj = func.call @word(%r, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @wait_init(%obj) : (!llvm.ptr) -> ()
    %started = work.start @lib_cont(%r) io
    %res = scf.if %started -> (i64) {
      %v = work.wait %obj
      %p4 = func.call @word(%r, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
      %got = llvm.load %p4 : !llvm.ptr -> i64
      %wz = arith.extui %want : i32 to i64
      %crcok = arith.cmpi eq, %got, %wz : i64
      %d = llvm.call @memcmp(%keys, %ref, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %sortok = arith.cmpi eq, %d, %z32 : i32
      %p5 = func.call @word(%r, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
      %cc = llvm.load %p5 : !llvm.ptr -> i64
      %p6 = func.call @word(%r, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
      %cs = llvm.load %p6 : !llvm.ptr -> i64
      %h = llvm.mlir.addressof @m_head : !llvm.ptr
      %mcc = llvm.mlir.addressof @m_cc : !llvm.ptr
      %ms = llvm.mlir.addressof @m_sort : !llvm.ptr
      %sc = arith.subi %t1, %t0 : i64
      %ss = arith.subi %t2, %t1 : i64
      llvm.call @puts(%h) : (!llvm.ptr) -> ()
      func.call @us(%sc) : (i64) -> ()
      llvm.call @puts(%mcc) : (!llvm.ptr) -> ()
      func.call @us(%cc) : (i64) -> ()
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      func.call @us(%ss) : (i64) -> ()
      llvm.call @puts(%mcc) : (!llvm.ptr) -> ()
      func.call @us(%cs) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      // Codes: 1 the continuation did not start, 2 wrong CRC, 3 keys
      // differ from sort_u64's.
      %e3 = arith.select %sortok, %c0, %c3 : i64
      %e2 = arith.select %crcok, %e3, %c2 : i64
      scf.yield %e2 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    return %res : i64
  }
}
