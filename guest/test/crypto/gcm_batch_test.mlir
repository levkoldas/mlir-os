// Multi-buffer AES-GCM (crypto/gcm.mlir gcm_seal_batch) against gcm_seal,
// whose known answers gcm_test.mlir checks: records of every length class
// around the 16-byte block and the two-blocks-per-lane step (0, 1, 15, 16,
// 17, 31, 32, 33, 64, 100, 255, 1000 bytes), each with its own nonce and
// AAD, one sealed in place, plus a record beyond the 2^32 - 2 block
// counter space that must be refused without touching its buffers while
// the others are sealed.  test_gcm_mb_rate prints the seal rate of one
// 16 KiB record and of 64 queued 64-byte records sealed one by one and as
// one batch ("gcm: ...").
// test_gcm_open_batch_matches_single opens the same lengths with
// gcm_open_batch against gcm_open: authentic jobs bit-identical to it (and
// to the plaintext), three tampered jobs (a ciphertext bit, a tag bit, the
// tag of the tag-only record) and one shorter than a tag rejected in their
// @status with their outputs untouched, the rest still opened.
module {
  llvm.func @gcm_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @gcm_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @gcm_seal_batch(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @gcm_open_batch(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @gcm_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @lens(dense<[0, 1, 15, 16, 17, 31, 32, 33, 64, 100, 255, 1000]> : tensor<12xi64>) : !llvm.array<12 x i64>
  llvm.mlir.global internal constant @key("\FE\FF\E9\92\86\65\73\1C\6D\6A\8F\94\67\30\83\08") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_one("gcm: seal 16KiB record \00")
  llvm.mlir.global internal constant @m_seq(" MB/s; 64 x 64 B one by one \00")
  llvm.mlir.global internal constant @m_batch(" ns, batched \00")
  llvm.mlir.global internal constant @m_ns(" ns\0A\00")

  // buf[i] = (i * 7 + seed) mod 256
  func.func private @fill(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = arith.muli %i, %c7 : i64
      %b = arith.addi %a, %seed : i64
      %v = arith.trunci %b : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %q : i8, !llvm.ptr
    }
    return
  }

  // Job i: nonce = 12 bytes of (i + 1), aad = 13 bytes at aad + 16 i,
  // in = src + 1040 i, out = dst + 1040 i.
  func.func private @mkjob(%jobs: !llvm.ptr, %i: i64, %len: i64, %aad: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr) {
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %stride = arith.constant 1040 : i64
    %jsz = layout.size @aead_job
    %o = arith.muli %i, %jsz : i64
    %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %i1 = arith.addi %i, %c1 : i64
    %b = arith.trunci %i1 : i64 to i8
    "llvm.intr.memset"(%np, %b, %c12) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %ao = arith.muli %i, %c16 : i64
    %ap = llvm.getelementptr %aad[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %ap, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
    layout.store %c13, %j, @aead_job::@aad_len : i64, !llvm.ptr
    %so = arith.muli %i, %stride : i64
    %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dp = llvm.getelementptr %dst[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %sp, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
    layout.store %len, %j, @aead_job::@len : i64, !llvm.ptr
    layout.store %dp, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @test_gcm_batch_matches_single() -> i64 attributes {test.cases = "base,cpu-novex,cpu-legacy", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %stride = arith.constant 1040 : i64
    %n = arith.constant 13 : i64
    %ctxb = arith.constant 376 : i64
    %ctx = llvm.call @alloc_zeroed(%ctxb) : (i64) -> !llvm.ptr
    %big = arith.muli %n, %stride : i64
    %src = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
    %da = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
    %db = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
    %aadn = arith.constant 256 : i64
    %aad = llvm.call @alloc_zeroed(%aadn) : (i64) -> !llvm.ptr
    %jsz = layout.size @aead_job
    %jb = arith.muli %n, %jsz : i64
    %jobs = llvm.call @alloc_zeroed(%jb) : (i64) -> !llvm.ptr
    %c3 = arith.constant 3 : i64
    func.call @fill(%src, %big, %c3) : (!llvm.ptr, i64, i64) -> ()
    %c5 = arith.constant 5 : i64
    func.call @fill(%aad, %aadn, %c5) : (!llvm.ptr, i64, i64) -> ()
    %k = llvm.mlir.addressof @key : !llvm.ptr
    %ir = llvm.call @gcm_init(%ctx, %k, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %lt = llvm.mlir.addressof @lens : !llvm.ptr
    %twelve = arith.constant 12 : i64
    // Jobs 0..11 out of place; job 7 (33 bytes) is made in place below;
    // job 12 exceeds the counter space.
    scf.for %i = %c0 to %twelve step %c1 : i64 {
      %lp = llvm.getelementptr %lt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %len = llvm.load %lp : !llvm.ptr -> i64
      func.call @mkjob(%jobs, %i, %len, %aad, %src, %da) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    // Reference: one gcm_seal per record into db.
    scf.for %i = %c0 to %twelve step %c1 : i64 {
      %lp = llvm.getelementptr %lt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %len = llvm.load %lp : !llvm.ptr -> i64
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      %ap = layout.load %j, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
      %so = arith.muli %i, %stride : i64
      %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dp = llvm.getelementptr %db[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @gcm_seal(%ctx, %np, %ap, %c13, %sp, %len, %dp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    }
    // Job 7 in place: its input copied to da first.
    %s7o = arith.constant 7280 : i64
    %s7 = llvm.getelementptr %src[%s7o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d7 = llvm.getelementptr %da[%s7o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c33 = arith.constant 33 : i64
    "llvm.intr.memcpy"(%d7, %s7, %c33) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %seven = arith.constant 7 : i64
    %j7off = arith.muli %seven, %jsz : i64
    %j7 = llvm.getelementptr %jobs[%j7off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %d7, %j7, @aead_job::@in : !llvm.ptr, !llvm.ptr
    // Job 12: 2^37 bytes from null; refused before any access.
    %huge = arith.constant 137438953472 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @mkjob(%jobs, %twelve, %huge, %aad, %src, %da) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %j12off = arith.muli %twelve, %jsz : i64
    %j12 = llvm.getelementptr %jobs[%j12off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %null, %j12, @aead_job::@in : !llvm.ptr, !llvm.ptr
    layout.store %null, %j12, @aead_job::@out : !llvm.ptr, !llvm.ptr
    %br = func.call @gcm_seal_batch(%ctx, %jobs, %c0, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %ir, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %m1 = arith.constant -1 : i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %br, %m1, %c2) : (i64, i64, i64, i64) -> i64
    %acc = scf.for %i = %c0 to %twelve step %c1 iter_args(%a = %a1) -> (i64) : i64 {
      %lp = llvm.getelementptr %lt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %len = llvm.load %lp : !llvm.ptr -> i64
      %tot = arith.addi %len, %c16 : i64
      %so = arith.muli %i, %stride : i64
      %pa = llvm.getelementptr %da[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %db[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eq = func.call @t_memeq(%pa, %pb, %tot) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %code = arith.addi %i, %c3 : i64
      %a2 = func.call @t_expect(%a, %eq, %code) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    llvm.call @free(%jobs) : (!llvm.ptr) -> ()
    llvm.call @free(%aad) : (!llvm.ptr) -> ()
    llvm.call @free(%db) : (!llvm.ptr) -> ()
    llvm.call @free(%da) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    return %acc : i64
  }

  func.func @test_gcm_mb_rate() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %stride = arith.constant 1040 : i64
    %ctxb = arith.constant 376 : i64
    %ctx = llvm.call @alloc_zeroed(%ctxb) : (i64) -> !llvm.ptr
    %k = llvm.mlir.addressof @key : !llvm.ptr
    %ir = llvm.call @gcm_init(%ctx, %k, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // One 16 KiB record, 64 times.
    %big = arith.constant 16384 : i64
    %bigo = arith.constant 16400 : i64
    %buf = llvm.call @alloc_zeroed(%bigo) : (i64) -> !llvm.ptr
    %nonce = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %c7 = arith.constant 7 : i64
    func.call @fill(%nonce, %c16, %c7) : (!llvm.ptr, i64, i64) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %r = llvm.call @gcm_seal(%ctx, %nonce, %nonce, %c13, %buf, %big, %buf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %one = arith.maxui %dt, %c1 : i64
    // MB/s = 64 * 16384 bytes / dt ns * 1000
    %bytes = arith.muli %big, %c64 : i64
    %bk = arith.muli %bytes, %c1000 : i64
    %mbs = arith.divui %bk, %one : i64
    // 64 records of 64 bytes.
    %n = arith.constant 64 : i64
    %area = arith.muli %n, %stride : i64
    %src = llvm.call @alloc_zeroed(%area) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc_zeroed(%area) : (i64) -> !llvm.ptr
    %aad = llvm.call @alloc_zeroed(%area) : (i64) -> !llvm.ptr
    %jsz = layout.size @aead_job
    %jb = arith.muli %n, %jsz : i64
    %jobs = llvm.call @alloc_zeroed(%jb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      func.call @mkjob(%jobs, %i, %c64, %aad, %src, %dst) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %reps = arith.constant 32 : i64
    %s0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %r = %c0 to %reps step %c1 : i64 {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
        %ap = layout.load %j, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
        %sp = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
        %dp = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
        %x = llvm.call @gcm_seal(%ctx, %np, %ap, %c13, %sp, %c64, %dp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      }
    }
    %s1 = llvm.call @monotonic_ns() : () -> i64
    scf.for %r = %c0 to %reps step %c1 : i64 {
      %x = func.call @gcm_seal_batch(%ctx, %jobs, %c0, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    }
    %s2 = llvm.call @monotonic_ns() : () -> i64
    %seq0 = arith.subi %s1, %s0 : i64
    %bat0 = arith.subi %s2, %s1 : i64
    %seq = arith.divui %seq0, %reps : i64
    %bat = arith.divui %bat0, %reps : i64
    %m = llvm.mlir.addressof @m_one : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mbs) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_seq : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%seq) : (i64) -> ()
    %mb = llvm.mlir.addressof @m_batch : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%bat) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    llvm.call @free(%jobs) : (!llvm.ptr) -> ()
    llvm.call @free(%aad) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    %a = func.call @t_expect_eq(%c0, %ir, %c0, %c1) : (i64, i64, i64, i64) -> i64
    return %a : i64
  }

  // Flips bit 0 of p[off].
  func.func private @flip(%p: !llvm.ptr, %off: i64) {
    %one = arith.constant 1 : i8
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %x = arith.xori %v, %one : i8
    llvm.store %x, %q : i8, !llvm.ptr
    return
  }

  func.func @test_gcm_open_batch_matches_single() -> i64 attributes {test.cases = "base,cpu-novex,cpu-legacy", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %stride = arith.constant 1040 : i64
    %n = arith.constant 13 : i64
    %twelve = arith.constant 12 : i64
    %ctxb = arith.constant 376 : i64
    %ctx = llvm.call @alloc_zeroed(%ctxb) : (i64) -> !llvm.ptr
    %big = arith.muli %n, %stride : i64
    %src = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
    %ct = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
    %ref = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
    %aadn = arith.constant 256 : i64
    %aad = llvm.call @alloc_zeroed(%aadn) : (i64) -> !llvm.ptr
    %jsz = layout.size @aead_job
    %jb = arith.muli %n, %jsz : i64
    %jobs = llvm.call @alloc_zeroed(%jb) : (i64) -> !llvm.ptr
    %c3 = arith.constant 3 : i64
    func.call @fill(%src, %big, %c3) : (!llvm.ptr, i64, i64) -> ()
    %c5 = arith.constant 5 : i64
    func.call @fill(%aad, %aadn, %c5) : (!llvm.ptr, i64, i64) -> ()
    %pat = arith.constant -18 : i8
    "llvm.intr.memset"(%out, %pat, %big) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %k = llvm.mlir.addressof @key : !llvm.ptr
    %ir = llvm.call @gcm_init(%ctx, %k, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %lt = llvm.mlir.addressof @lens : !llvm.ptr
    // Seal every record into ct with gcm_seal, then make it an opening
    // job ct -> out of len + 16 bytes.
    scf.for %i = %c0 to %twelve step %c1 : i64 {
      %lp = llvm.getelementptr %lt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %len = llvm.load %lp : !llvm.ptr -> i64
      func.call @mkjob(%jobs, %i, %len, %aad, %src, %ct) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      %ap = layout.load %j, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
      %so = arith.muli %i, %stride : i64
      %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = llvm.getelementptr %ct[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @gcm_seal(%ctx, %np, %ap, %c13, %sp, %len, %cp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %tl = arith.addi %len, %c16 : i64
      layout.store %cp, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
      layout.store %tl, %j, @aead_job::@len : i64, !llvm.ptr
      layout.store %op, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
      layout.store %c9, %j, @aead_job::@status : i64, !llvm.ptr
    }
    // Tampering: job 4 (17 bytes) a ciphertext bit, job 9 (100 bytes) a
    // tag bit, job 0 (tag only) its tag; job 12 is 8 bytes, shorter than
    // a tag.
    %o4 = arith.constant 4166 : i64
    func.call @flip(%ct, %o4) : (!llvm.ptr, i64) -> ()
    %o9 = arith.constant 9465 : i64
    func.call @flip(%ct, %o9) : (!llvm.ptr, i64) -> ()
    func.call @flip(%ct, %c4) : (!llvm.ptr, i64) -> ()
    func.call @mkjob(%jobs, %twelve, %c8, %aad, %ct, %out) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // Reference: gcm_open per job into ref.
    %refst = scf.for %i = %c0 to %n step %c1 iter_args(%bits = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      %ap = layout.load %j, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
      %ip = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
      %len = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
      %so = arith.muli %i, %stride : i64
      %rp = llvm.getelementptr %ref[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @gcm_open(%ctx, %np, %ap, %c13, %ip, %len, %rp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %z = arith.constant 0 : i32
      %bad = arith.cmpi ne, %r, %z : i32
      %bit = arith.shli %c1, %i : i64
      %b2 = arith.ori %bits, %bit : i64
      %nb = arith.select %bad, %b2, %bits : i64
      scf.yield %nb : i64
    }
    %br = func.call @gcm_open_batch(%ctx, %jobs, %c0, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %ir, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %br, %m1, %c2) : (i64, i64, i64, i64) -> i64
    // gcm_open rejects exactly jobs 0, 4, 9, 12.
    %want = arith.constant 4625 : i64
    %a2 = func.call @t_expect_eq(%a1, %refst, %want, %c3) : (i64, i64, i64, i64) -> i64
    %acc = scf.for %i = %c0 to %n step %c1 iter_args(%a = %a2) -> (i64) : i64 {
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = layout.load %j, @aead_job::@status : !llvm.ptr -> i64
      %len = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
      %pl0 = arith.subi %len, %c16 : i64
      %pl = arith.maxsi %pl0, %c0 : i64
      %so = arith.muli %i, %stride : i64
      %op = llvm.getelementptr %out[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rp = llvm.getelementptr %ref[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bit = arith.shli %c1, %i : i64
      %rb = arith.andi %refst, %bit : i64
      %rejected = arith.cmpi ne, %rb, %c0 : i64
      %wst = arith.select %rejected, %m1, %c0 : i64
      %c20 = arith.constant 20 : i64
      %code0 = arith.muli %i, %c4 : i64
      %code = arith.addi %code0, %c20 : i64
      %x0 = func.call @t_expect_eq(%a, %st, %wst, %code) : (i64, i64, i64, i64) -> i64
      %ok = scf.if %rejected -> (i1) {
        // Untouched: still the fill pattern (one stride byte past it too).
        %p1 = arith.addi %pl, %c1 : i64
        %t = scf.for %b = %c0 to %p1 step %c1 iter_args(%e = %rejected) -> (i1) : i64 {
          %q = llvm.getelementptr %op[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %q : !llvm.ptr -> i8
          %same = arith.cmpi eq, %v, %pat : i8
          %e2 = arith.andi %e, %same : i1
          scf.yield %e2 : i1
        }
        scf.yield %t : i1
      } else {
        %e1 = func.call @t_memeq(%op, %rp, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e2 = func.call @t_memeq(%op, %sp, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e = arith.andi %e1, %e2 : i1
        scf.yield %e : i1
      }
      %code1 = arith.addi %code, %c1 : i64
      %x1 = func.call @t_expect(%x0, %ok, %code1) : (i64, i1, i64) -> i64
      scf.yield %x1 : i64
    }
    llvm.call @free(%jobs) : (!llvm.ptr) -> ()
    llvm.call @free(%aad) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%ct) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    return %acc : i64
  }
}
