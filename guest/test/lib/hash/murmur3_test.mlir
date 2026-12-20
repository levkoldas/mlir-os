// MurmurHash3 x86_32 (lib/hash/murmur3.mlir) and the serial throughput of
// the sequential digests of the shell `hash` command.
//
// test_murmur3_mm: SMHasher known answers: "" seed 0 -> 0, "" seed 1 ->
//   0x514E28B7, "hello" seed 0 -> 0x248BFA47, "The quick brown fox jumps
//   over the lazy dog" seed 0 -> 0x2E4FF723 (every tail length 0-3 is
//   among them).
// test_hash_seq_bench: best-of-3 time of murmur3_32, xxh32 and xxh64 over
//   1 MiB and 8 MiB of pseudo-random bytes, printed as "hashseq <name> n
//   <bytes> us <t> MBps <bytes / us>" (the figures lib/hash/murmur3.mlir
//   and xxh32.mlir quote).
module {
  func.func private @murmur3_32(!llvm.ptr, i64, i32) -> i32
  func.func private @xxh32(!llvm.ptr, i64, i32) -> i32
  func.func private @xxh64(!llvm.ptr, i64, i64) -> i64
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @hello("hello")
  llvm.mlir.global internal constant @fox("The quick brown fox jumps over the lazy dog")
  llvm.mlir.global internal constant @m_hs("hashseq \00")
  llvm.mlir.global internal constant @m_n(" n \00")
  llvm.mlir.global internal constant @m_us(" us \00")
  llvm.mlir.global internal constant @m_mb(" MBps \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @n_mm("murmur3\00")
  llvm.mlir.global internal constant @n_x32("xxh32\00")
  llvm.mlir.global internal constant @n_x64("xxh64\00")
  llvm.mlir.global internal @sink(0 : i64) {addr_space = 0 : i32} : i64

  func.func private @mm(%p: !llvm.ptr, %n: i64, %seed: i32) -> i64 {
    %h = func.call @murmur3_32(%p, %n, %seed) : (!llvm.ptr, i64, i32) -> i32
    %v = arith.extui %h : i32 to i64
    return %v : i64
  }

  func.func @test_murmur3_mm() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c43 = arith.constant 43 : i64
    %s0 = arith.constant 0 : i32
    %s1 = arith.constant 1 : i32
    %h = llvm.mlir.addressof @hello : !llvm.ptr
    %f = llvm.mlir.addressof @fox : !llvm.ptr
    %a = func.call @mm(%h, %c0, %s0) : (!llvm.ptr, i64, i32) -> i64
    %e1 = func.call @t_expect_eq(%c0, %a, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %b = func.call @mm(%h, %c0, %s1) : (!llvm.ptr, i64, i32) -> i64
    %wb = arith.constant 1364076727 : i64 // 0x514E28B7
    %e2 = func.call @t_expect_eq(%e1, %b, %wb, %c2) : (i64, i64, i64, i64) -> i64
    %c = func.call @mm(%h, %c5, %s0) : (!llvm.ptr, i64, i32) -> i64
    %wc = arith.constant 613153351 : i64 // 0x248BFA47
    %e3 = func.call @t_expect_eq(%e2, %c, %wc, %c3) : (i64, i64, i64, i64) -> i64
    %d = func.call @mm(%f, %c43, %s0) : (!llvm.ptr, i64, i32) -> i64
    %wd = arith.constant 776992547 : i64 // 0x2E4FF723
    %e4 = func.call @t_expect_eq(%e3, %d, %wd, %c4) : (i64, i64, i64, i64) -> i64
    return %e4 : i64
  }

  // Bench bodies over ctx = {buf, n}.
  func.func private @b_mm(%ctx: !llvm.ptr) {
    %b = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %z = arith.constant 0 : i32
    %v = func.call @mm(%b, %n, %z) : (!llvm.ptr, i64, i32) -> i64
    %s = llvm.mlir.addressof @sink : !llvm.ptr
    llvm.store volatile %v, %s : i64, !llvm.ptr
    return
  }
  func.func private @b_x32(%ctx: !llvm.ptr) {
    %b = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %z = arith.constant 0 : i32
    %h = func.call @xxh32(%b, %n, %z) : (!llvm.ptr, i64, i32) -> i32
    %v = arith.extui %h : i32 to i64
    %s = llvm.mlir.addressof @sink : !llvm.ptr
    llvm.store volatile %v, %s : i64, !llvm.ptr
    return
  }
  func.func private @b_x64(%ctx: !llvm.ptr) {
    %b = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %z = arith.constant 0 : i64
    %v = func.call @xxh64(%b, %n, %z) : (!llvm.ptr, i64, i64) -> i64
    %s = llvm.mlir.addressof @sink : !llvm.ptr
    llvm.store volatile %v, %s : i64, !llvm.ptr
    return
  }

  func.func private @line(%name: !llvm.ptr, %n: i64, %ns: i64) {
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %a = llvm.mlir.addressof @m_hs : !llvm.ptr
    llvm.call @puts(%a) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %b = llvm.mlir.addressof @m_n : !llvm.ptr
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %c = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%c) : (!llvm.ptr) -> ()
    %us = arith.divui %ns, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %d = llvm.mlir.addressof @m_mb : !llvm.ptr
    llvm.call @puts(%d) : (!llvm.ptr) -> ()
    %us1 = arith.maxui %us, %c1 : i64
    %mb = arith.divui %n, %us1 : i64
    llvm.call @putu64(%mb) : (i64) -> ()
    %e = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%e) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_hash_seq_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %lo = arith.constant 1048576 : i64
    %top = arith.constant 8388608 : i64
    %seed = arith.constant 7046029254386353131 : i64
    %buf = func.call @alloc(%top) : (i64) -> !llvm.ptr
    func.call @t_fill_bytes(%buf, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %buf, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %fm = work.fn_addr @b_mm
    %f32 = work.fn_addr @b_x32
    %f64 = work.fn_addr @b_x64
    %nm = llvm.mlir.addressof @n_mm : !llvm.ptr
    %n32 = llvm.mlir.addressof @n_x32 : !llvm.ptr
    %n64 = llvm.mlir.addressof @n_x64 : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_ns(%fm, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @line(%nm, %n, %t1) : (!llvm.ptr, i64, i64) -> ()
      %t2 = func.call @t_best3_ns(%f32, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @line(%n32, %n, %t2) : (!llvm.ptr, i64, i64) -> ()
      %t3 = func.call @t_best3_ns(%f64, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @line(%n64, %n, %t3) : (!llvm.ptr, i64, i64) -> ()
      %n2 = arith.muli %n, %c8 : i64
      scf.yield %n2 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
