// AEAD batch offload selection (crypto/offload.mlir).
//
// test_offload_choose     the decision with given calibrations: one
//                         message stays inline; eight 16 KiB messages go
//                         to parallel tasks when a handoff costs 20 us and
//                         stay inline when it costs 100 us; two stay
//                         inline; a cheap device wins; uncalibrated or
//                         unavailable paths are never chosen; opening
//                         uses its own calibrated costs
// test_offload_device_queues  the asynchronous device model: 8 x 16 KiB
//                         with a 50 us round trip, 1 us issue and 4
//                         queues costs 50 + 7 + 3.2 us and beats the
//                         parallel path that a synchronous device loses to
// test_offload_open       aead_open_batch against aead_open for both
//                         kinds under forced inline and parallel models,
//                         out of place and in place: every output
//                         bit-identical; with messages 3 (ciphertext bit)
//                         and 6 (tag bit) tampered, exactly those report
//                         @status -1 with untouched outputs, the batch -1,
//                         the others opened; then the global model
// test_offload_open_rate  single-flow decrypt throughput, serial
//                         (aead_open per record) vs aead_open_batch on the
//                         calibrated global model and forced inline
//                         (multi-buffer), 64 x 16 KiB AES-128-GCM records
//                         ("offload: open ..."), for the record in
//                         crypto/offload.mlir and docs/SPEC.md §11.3
// test_offload_frag_rate  the same for message-transport fragments
//                         (net/msg.mlir): 64 x 1400-byte ChaCha20-Poly1305
//                         records one by one, as batches of 16 on the
//                         calibrated model and on a model that forces the
//                         parallel path ("offload: frag ..."), for the
//                         receive-batching record in net/msg.mlir
// test_offload_parallel   AES-128-GCM and ChaCha20-Poly1305 batches of 8
//                         messages (lengths 1000 + 2999 i, AAD 5, sealed
//                         in place) under a model that makes the parallel
//                         path cheapest: the batch reports path 1 and every
//                         output equals aead_seal's; the same under an
//                         inline model (path 0); the calibrated global
//                         model seals a 2-message batch correctly too
// test_offload_device     (vcrypto-aead) the same batches out of place
//                         under a model that makes virtio-crypto cheapest:
//                         path 2 and outputs equal to the CPU's; then the
//                         global model (calibrating the device too) seals
//                         a batch equal to the CPU's; then the open batches
//                         and tamper detection of test_offload_open on the
//                         device path (path 2, rejected outputs wiped);
//                         an in-place open batch stays on the CPU (path 0)
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @vcrypto_services() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_rate("offload: open 64 x 16 KiB AES-128-GCM one by one \00")
  llvm.mlir.global internal constant @m_rate2(" MB/s, batches of 8 \00")
  llvm.mlir.global internal constant @m_rate3(" MB/s (calibrated model: path \00")
  llvm.mlir.global internal constant @m_rate4(", one batch \00")
  llvm.mlir.global internal constant @m_rate5(" ns), forced inline multi-buffer \00")
  llvm.mlir.global internal constant @m_rate6(" MB/s\00")
  llvm.mlir.global internal constant @m_frag("offload: frag 64 x 1400 B ChaCha20-Poly1305 one by one \00")
  llvm.mlir.global internal constant @m_frag2(" MB/s, batches of 16 \00")
  llvm.mlir.global internal constant @m_frag3(" MB/s (calibrated path \00")
  llvm.mlir.global internal constant @m_frag4("), forced parallel \00")
  func.func private @aead_new(i64, !llvm.ptr) -> !llvm.ptr
  func.func private @aead_free(!llvm.ptr)
  func.func private @aead_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @aead_seal_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @aead_offload_choose(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  func.func private @aead_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @aead_open_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

  // A zeroed model on the heap.
  func.func private @model() -> !llvm.ptr {
    %sz = layout.size @aead_model
    %m = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %m : !llvm.ptr
  }
  // CPU of kind: a ns per message, b ns per KiB.
  func.func private @set_cpu(%m: !llvm.ptr, %k: i64, %a: i64, %b: i64) {
    %c2 = arith.constant 2 : i64
    layout.store %c2, %m, @aead_model::@cpu_state[%k] : i64, !llvm.ptr
    layout.store %a, %m, @aead_model::@cpu_a[%k] : i64, !llvm.ptr
    layout.store %b, %m, @aead_model::@cpu_b[%k] : i64, !llvm.ptr
    return
  }
  // Opening costs of kind k (model index 3 + k).
  func.func private @set_cpu_open(%m: !llvm.ptr, %k: i64, %a: i64, %b: i64) {
    %c3 = arith.constant 3 : i64
    %ok = arith.addi %k, %c3 : i64
    layout.store %a, %m, @aead_model::@cpu_a[%ok] : i64, !llvm.ptr
    layout.store %b, %m, @aead_model::@cpu_b[%ok] : i64, !llvm.ptr
    return
  }
  func.func private @set_dev_open(%m: !llvm.ptr, %k: i64, %a: i64, %b: i64) {
    %c3 = arith.constant 3 : i64
    %ok = arith.addi %k, %c3 : i64
    layout.store %a, %m, @aead_model::@dev_a[%ok] : i64, !llvm.ptr
    layout.store %b, %m, @aead_model::@dev_b[%ok] : i64, !llvm.ptr
    return
  }
  func.func private @set_dev(%m: !llvm.ptr, %k: i64, %st: i64, %a: i64, %b: i64) {
    layout.store %st, %m, @aead_model::@dev_state[%k] : i64, !llvm.ptr
    layout.store %a, %m, @aead_model::@dev_a[%k] : i64, !llvm.ptr
    layout.store %b, %m, @aead_model::@dev_b[%k] : i64, !llvm.ptr
    // Each further request of a batch costs a full round trip, on one
    // queue: the synchronous device (test_offload_device_queues covers
    // cheaper issue and more queues).
    layout.store %a, %m, @aead_model::@dev_issue[%k] : i64, !llvm.ptr
    %c1 = arith.constant 1 : i64
    layout.store %c1, %m, @aead_model::@dev_queues : i64, !llvm.ptr
    return
  }
  func.func private @set_spawn(%m: !llvm.ptr, %st: i64, %ns: i64, %w: i64) {
    layout.store %st, %m, @aead_model::@spawn_state : i64, !llvm.ptr
    layout.store %ns, %m, @aead_model::@spawn_ns : i64, !llvm.ptr
    layout.store %w, %m, @aead_model::@workers : i64, !llvm.ptr
    return
  }

  func.func @test_offload_choose() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %k16 = arith.constant 16384 : i64
    %k32 = arith.constant 32768 : i64
    %k128 = arith.constant 131072 : i64
    %n1000 = arith.constant 1000 : i64
    %m = func.call @model() : () -> !llvm.ptr
    // Nothing calibrated: inline.
    %r0 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // CPU 500 ns + 1 ns/B; 4 workers, 20 us per handoff; device 50 us +
    // 0.1 ns/B.
    %a500 = arith.constant 500 : i64
    %b1024 = arith.constant 1024 : i64
    func.call @set_cpu(%m, %c0, %a500, %b1024) : (!llvm.ptr, i64, i64, i64) -> ()
    %h20 = arith.constant 20000 : i64
    func.call @set_spawn(%m, %c2, %h20, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %d50 = arith.constant 50000 : i64
    %b100 = arith.constant 100 : i64
    func.call @set_dev(%m, %c0, %c2, %d50, %b100) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    // One 1000-byte message: 1.5 us inline.
    %r1 = func.call @aead_offload_choose(%m, %c0, %c0, %c1, %n1000, %n1000, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // 8 x 16 KiB: inline 135 us, parallel 3 * 20 + 1 + 32.8 = 93.8 us,
    // device 412.8 us.
    %r2 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c1, %c3) : (i64, i64, i64, i64) -> i64
    // The same batch with no other CPU free to take a chunk (width 1):
    // one chunk, inline.
    %r2w = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t12 = arith.constant 12 : i64
    %a2w = func.call @t_expect_eq(%a2, %r2w, %c0, %t12) : (i64, i64, i64, i64) -> i64
    // 2 x 16 KiB: inline 33.8 us, parallel 20 + 0.5 + 16.4 = 36.9 us.
    %r3 = func.call @aead_offload_choose(%m, %c0, %c0, %c2, %k32, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2w, %r3, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // Handoffs of 100 us: 8 x 16 KiB stays inline.
    %h100 = arith.constant 100000 : i64
    func.call @set_spawn(%m, %c2, %h100, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %r4 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t5 = arith.constant 5 : i64
    %a4x = func.call @t_expect_eq(%a3, %r4, %c0, %t5) : (i64, i64, i64, i64) -> i64
    // ... but opening at 4 ns/B (inline 516 us, parallel 3 * 100 + 1 +
    // 128 = 429 us) goes parallel: the operations have their own costs.
    %b4096 = arith.constant 4096 : i64
    func.call @set_cpu_open(%m, %c0, %a500, %b4096) : (!llvm.ptr, i64, i64, i64) -> ()
    // (no device for this check: its synchronous model would win)
    func.call @set_dev(%m, %c0, %c3, %d50, %b100) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %r4o = func.call @aead_offload_choose(%m, %c1, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t11 = arith.constant 11 : i64
    %a4 = func.call @t_expect_eq(%a4x, %r4o, %c1, %t11) : (i64, i64, i64, i64) -> i64
    // A device of 1 us + 0.01 ns/B: 8.1 us for 8 x 16 KiB.
    %d1 = arith.constant 1000 : i64
    %b10 = arith.constant 10 : i64
    func.call @set_dev(%m, %c0, %c2, %d1, %b10) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %r5 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %r5, %c2, %t6) : (i64, i64, i64, i64) -> i64
    // ... but not while it is unavailable (3) or being calibrated (1).
    func.call @set_dev(%m, %c0, %c3, %d1, %b10) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %r6 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %r6, %c0, %t7) : (i64, i64, i64, i64) -> i64
    func.call @set_dev(%m, %c0, %c1, %d1, %b10) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %r7 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t8 = arith.constant 8 : i64
    %a7 = func.call @t_expect_eq(%a6, %r7, %c0, %t8) : (i64, i64, i64, i64) -> i64
    // Cheap handoffs but tasks unavailable (one CPU): inline.
    %h1 = arith.constant 1 : i64
    func.call @set_spawn(%m, %c3, %h1, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %r8 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t9 = arith.constant 9 : i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %c0, %t9) : (i64, i64, i64, i64) -> i64
    // Another kind is not calibrated: inline.
    func.call @set_spawn(%m, %c2, %h1, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %r9 = func.call @aead_offload_choose(%m, %c0, %c2, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %t10 = arith.constant 10 : i64
    %a9 = func.call @t_expect_eq(%a8, %r9, %c0, %t10) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  // A batch of 8 messages of 1000 + 2999 i bytes (AAD 5 each) in one
  // buffer: in place (inplace = 1) or into a second region.  Seals it
  // with model m (null: the global one) and with aead_seal; acc, else
  // base when the path differs from want (-1: any), base + 1 when an
  // output differs.  nmsg messages.
  func.func private @check_batch(%acc: i64, %base: i64, %kind: i64, %m: !llvm.ptr, %want: i64, %inplace: i64, %nmsg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %step = arith.constant 2999 : i64
    %first = arith.constant 1000 : i64
    %slot = arith.constant 24576 : i64
    %jsz = layout.size @aead_job
    %c8 = arith.constant 8 : i64
    %region = arith.muli %slot, %c8 : i64
    %three = arith.constant 3 : i64
    %all = arith.muli %region, %three : i64
    %buf = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %key = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%key, %c32) : (!llvm.ptr, i64) -> ()
    %ctx = func.call @aead_new(%kind, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    %jall = arith.muli %jsz, %c8 : i64
    %jobs = llvm.alloca %jall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %aad = llvm.alloca %c5 x i8 : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%aad, %c5) : (!llvm.ptr, i64) -> ()
    %refr = llvm.getelementptr %buf[%region] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = arith.muli %region, %c1 : i64
    %outr0 = llvm.getelementptr %refr[%r2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ip = arith.cmpi ne, %inplace, %c0 : i64
    %outr = llvm.select %ip, %buf, %outr0 : i1, !llvm.ptr
    scf.for %i = %c0 to %nmsg step %c1 : i64 {
      %o = arith.muli %i, %slot : i64
      %len0 = arith.muli %i, %step : i64
      %len = arith.addi %len0, %first : i64
      %in = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ref = llvm.getelementptr %refr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %out = llvm.getelementptr %outr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @rng_bytes(%in, %len) : (!llvm.ptr, i64) -> ()
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nonce = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      %c12 = arith.constant 12 : i64
      llvm.call @rng_bytes(%nonce, %c12) : (!llvm.ptr, i64) -> ()
      layout.store %aad, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
      layout.store %c5, %j, @aead_job::@aad_len : i64, !llvm.ptr
      layout.store %in, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
      layout.store %len, %j, @aead_job::@len : i64, !llvm.ptr
      layout.store %out, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
      // The reference, before an in-place batch overwrites the input.
      %s = func.call @aead_seal(%ctx, %nonce, %aad, %c5, %in, %len, %ref) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    }
    %path = func.call @aead_seal_batch(%ctx, %jobs, %nmsg, %m) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %any = arith.cmpi slt, %want, %c0 : i64
    %pok0 = arith.cmpi eq, %path, %want : i64
    %pos = arith.cmpi sge, %path, %c0 : i64
    %pany = arith.andi %any, %pos : i1
    %pok = arith.ori %pok0, %pany : i1
    %a0 = func.call @t_expect(%acc, %pok, %base) : (i64, i1, i64) -> i64
    %same = scf.for %i = %c0 to %nmsg step %c1 iter_args(%ok = %pok) -> (i1) : i64 {
      %o = arith.muli %i, %slot : i64
      %len0 = arith.muli %i, %step : i64
      %len = arith.addi %len0, %first : i64
      %tl = arith.addi %len, %c16 : i64
      %ref = llvm.getelementptr %refr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %out = llvm.getelementptr %outr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = func.call @t_memeq(%ref, %out, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %ok2 = arith.andi %ok, %e : i1
      scf.yield %ok2 : i1
    }
    %b1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect(%a0, %same, %b1) : (i64, i1, i64) -> i64
    func.call @aead_free(%ctx) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a1 : i64
  }

  func.func @test_offload_parallel() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Parallel model: messages cost 1 ms each on one CPU, handoffs 1 ns.
    %par = func.call @model() : () -> !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %b = arith.constant 1024 : i64
    %h = arith.constant 1 : i64
    func.call @set_cpu(%par, %c0, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_cpu(%par, %c2, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_spawn(%par, %c2, %h, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %inl = func.call @model() : () -> !llvm.ptr
    func.call @set_cpu(%inl, %c0, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_cpu(%inl, %c2, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    %b10 = arith.constant 10 : i64
    %a0 = func.call @check_batch(%c0, %b10, %c0, %par, %c1, %c1, %c8) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %b20 = arith.constant 20 : i64
    %a1 = func.call @check_batch(%a0, %b20, %c2, %par, %c1, %c1, %c8) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %b30 = arith.constant 30 : i64
    %a2 = func.call @check_batch(%a1, %b30, %c0, %inl, %c0, %c1, %c8) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %b40 = arith.constant 40 : i64
    %a3 = func.call @check_batch(%a2, %b40, %c2, %inl, %c0, %c0, %c8) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    // The calibrated global model, whatever it picks.
    %m1 = arith.constant -1 : i64
    %b50 = arith.constant 50 : i64
    %a4 = func.call @check_batch(%a3, %b50, %c1, %null, %m1, %c1, %c2) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%par) : (!llvm.ptr) -> ()
    llvm.call @free(%inl) : (!llvm.ptr) -> ()
    return %a4 : i64
  }

  // All len bytes at p equal v.
  func.func private @all_eq(%p: !llvm.ptr, %len: i64, %v: i8) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %r = scf.for %i = %c0 to %len step %c1 iter_args(%e = %t) -> (i1) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.load %q : !llvm.ptr -> i8
      %s = arith.cmpi eq, %x, %v : i8
      %e2 = arith.andi %e, %s : i1
      scf.yield %e2 : i1
    }
    return %r : i1
  }

  // Opening counterpart of check_batch: nmsg messages of 1000 + 2999 i
  // bytes (AAD 5) sealed by aead_seal, optionally tampered (message 3: a
  // ciphertext bit, message 6: a tag bit), opened by aead_open (the
  // reference) and by aead_open_batch with model m, out of place (output
  // prefilled with 0xA5) or in place.  Codes: base path (want; -1 when
  // tampered; any >= 0 for want -1), base + 1 an authentic output differs
  // from aead_open's or the plaintext, base + 2 a @status differs, base +
  // 3 aead_open disagrees on which are rejected, base + 4 a rejected
  // output was written (CPU paths: still 0xA5; device: wiped to 0).
  func.func private @check_open(%acc: i64, %base: i64, %kind: i64, %m: !llvm.ptr, %want: i64, %inplace: i64, %nmsg: i64, %tamper: i64, %dev: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %step = arith.constant 2999 : i64
    %first = arith.constant 1000 : i64
    %slot = arith.constant 24576 : i64
    %jsz = layout.size @aead_job
    %region = arith.muli %slot, %c8 : i64
    %all = arith.muli %region, %c4 : i64
    %buf = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %ctr = llvm.getelementptr %buf[%region] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %outr = llvm.getelementptr %ctr[%region] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %refr = llvm.getelementptr %outr[%region] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a5 = arith.constant -91 : i8
    "llvm.intr.memset"(%outr, %a5, %region) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %key = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%key, %c32) : (!llvm.ptr, i64) -> ()
    %ctx = func.call @aead_new(%kind, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    %jall = arith.muli %jsz, %c8 : i64
    %jobs = llvm.alloca %jall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %aad = llvm.alloca %c5 x i8 : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%aad, %c5) : (!llvm.ptr, i64) -> ()
    %ip = arith.cmpi ne, %inplace, %c0 : i64
    %tp = arith.cmpi ne, %tamper, %c0 : i64
    %refbits = scf.for %i = %c0 to %nmsg step %c1 iter_args(%bits = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %slot : i64
      %len0 = arith.muli %i, %step : i64
      %len = arith.addi %len0, %first : i64
      %tl = arith.addi %len, %c16 : i64
      %pl = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ct = llvm.getelementptr %ctr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ou = llvm.getelementptr %outr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rf = llvm.getelementptr %refr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @rng_bytes(%pl, %len) : (!llvm.ptr, i64) -> ()
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nonce = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      llvm.call @rng_bytes(%nonce, %c12) : (!llvm.ptr, i64) -> ()
      %s = func.call @aead_seal(%ctx, %nonce, %aad, %c5, %pl, %len, %ct) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %is3 = arith.cmpi eq, %i, %c3 : i64
      %is6 = arith.cmpi eq, %i, %c6 : i64
      %t3 = arith.andi %tp, %is3 : i1
      %t6 = arith.andi %tp, %is6 : i1
      %one = arith.constant 1 : i8
      scf.if %t3 {
        %q = llvm.getelementptr %ct[7] : (!llvm.ptr) -> !llvm.ptr, i8
        %v = llvm.load %q : !llvm.ptr -> i8
        %x = arith.xori %v, %one : i8
        llvm.store %x, %q : i8, !llvm.ptr
      }
      scf.if %t6 {
        %to = arith.addi %len, %c2 : i64
        %q = llvm.getelementptr %ct[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %q : !llvm.ptr -> i8
        %x = arith.xori %v, %one : i8
        llvm.store %x, %q : i8, !llvm.ptr
      }
      %r = func.call @aead_open(%ctx, %nonce, %aad, %c5, %ct, %tl, %rf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      layout.store %aad, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
      layout.store %c5, %j, @aead_job::@aad_len : i64, !llvm.ptr
      layout.store %ct, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
      layout.store %tl, %j, @aead_job::@len : i64, !llvm.ptr
      %dst = llvm.select %ip, %ct, %ou : i1, !llvm.ptr
      layout.store %dst, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
      layout.store %c9, %j, @aead_job::@status : i64, !llvm.ptr
      %z = arith.constant 0 : i32
      %bad = arith.cmpi ne, %r, %z : i32
      %bit = arith.shli %c1, %i : i64
      %b2 = arith.ori %bits, %bit : i64
      %nb = arith.select %bad, %b2, %bits : i64
      scf.yield %nb : i64
    }
    %path = func.call @aead_open_batch(%ctx, %jobs, %nmsg, %m) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %any = arith.cmpi slt, %want, %c0 : i64
    %pos = arith.cmpi sge, %path, %c0 : i64
    %pany = arith.andi %any, %pos : i1
    %pwant = arith.cmpi eq, %path, %want : i64
    %pok0 = arith.ori %pwant, %pany : i1
    %prej = arith.cmpi eq, %path, %m1 : i64
    %pok = arith.select %tp, %prej, %pok0 : i1
    %a0 = func.call @t_expect(%acc, %pok, %base) : (i64, i1, i64) -> i64
    // 72 = bits 3 and 6.
    %c72 = arith.constant 72 : i64
    %wbits = arith.select %tp, %c72, %c0 : i64
    %b3 = arith.addi %base, %c3 : i64
    %a1 = func.call @t_expect_eq(%a0, %refbits, %wbits, %b3) : (i64, i64, i64, i64) -> i64
    %isdev = arith.cmpi ne, %dev, %c0 : i64
    %zero8 = arith.constant 0 : i8
    %wipe = arith.select %isdev, %zero8, %a5 : i8
    %b1 = arith.addi %base, %c1 : i64
    %b2c = arith.addi %base, %c2 : i64
    %b4 = arith.addi %base, %c4 : i64
    %res = scf.for %i = %c0 to %nmsg step %c1 iter_args(%a = %a1) -> (i64) : i64 {
      %o = arith.muli %i, %slot : i64
      %len0 = arith.muli %i, %step : i64
      %len = arith.addi %len0, %first : i64
      %pl = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ct = llvm.getelementptr %ctr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ou = llvm.getelementptr %outr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rf = llvm.getelementptr %refr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.select %ip, %ct, %ou : i1, !llvm.ptr
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = layout.load %j, @aead_job::@status : !llvm.ptr -> i64
      %bit = arith.shli %c1, %i : i64
      %rb = arith.andi %wbits, %bit : i64
      %rej = arith.cmpi ne, %rb, %c0 : i64
      %wst = arith.select %rej, %m1, %c0 : i64
      %x0 = func.call @t_expect_eq(%a, %st, %wst, %b2c) : (i64, i64, i64, i64) -> i64
      %x1 = scf.if %rej -> (i64) {
        %y = scf.if %ip -> (i64) {
          scf.yield %x0 : i64
        } else {
          %e = func.call @all_eq(%ou, %len, %wipe) : (!llvm.ptr, i64, i8) -> i1
          %v = func.call @t_expect(%x0, %e, %b4) : (i64, i1, i64) -> i64
          scf.yield %v : i64
        }
        scf.yield %y : i64
      } else {
        %e1 = func.call @t_memeq(%dst, %rf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e2 = func.call @t_memeq(%dst, %pl, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e = arith.andi %e1, %e2 : i1
        %v = func.call @t_expect(%x0, %e, %b1) : (i64, i1, i64) -> i64
        scf.yield %v : i64
      }
      scf.yield %x1 : i64
    }
    func.call @aead_free(%ctx) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %res : i64
  }

  func.func @test_offload_device_queues() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %k16 = arith.constant 16384 : i64
    %k128 = arith.constant 131072 : i64
    %m = func.call @model() : () -> !llvm.ptr
    // CPU 500 ns + 1 ns/B; 4 workers, 20 us handoffs (parallel 93.8 us).
    %a500 = arith.constant 500 : i64
    %b1024 = arith.constant 1024 : i64
    func.call @set_cpu(%m, %c0, %a500, %b1024) : (!llvm.ptr, i64, i64, i64) -> ()
    %h20 = arith.constant 20000 : i64
    func.call @set_spawn(%m, %c2, %h20, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    // Device 50 us + 0.1 ns/B, synchronous (issue 50 us, one queue):
    // 412.8 us, parallel wins.
    %d50 = arith.constant 50000 : i64
    %b100 = arith.constant 100 : i64
    func.call @set_dev(%m, %c0, %c2, %d50, %b100) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %r0 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %c1, %c1) : (i64, i64, i64, i64) -> i64
    // Asynchronous: issue 1 us, 4 queues: 50 + 7 + 12.8 / 4 = 60.2 us.
    %us = arith.constant 1000 : i64
    layout.store %us, %m, @aead_model::@dev_issue[%c0] : i64, !llvm.ptr
    layout.store %c4, %m, @aead_model::@dev_queues : i64, !llvm.ptr
    %r1 = func.call @aead_offload_choose(%m, %c0, %c0, %c8, %k128, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %c2, %c2) : (i64, i64, i64, i64) -> i64
    // One message: 50 us on the device, 16.9 us inline.
    %r2 = func.call @aead_offload_choose(%m, %c0, %c0, %c1, %k16, %k16, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  func.func @test_offload_open() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %b = arith.constant 1024 : i64
    %h = arith.constant 1 : i64
    %par = func.call @model() : () -> !llvm.ptr
    func.call @set_cpu(%par, %c0, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_cpu(%par, %c2, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_cpu_open(%par, %c0, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_cpu_open(%par, %c2, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_spawn(%par, %c2, %h, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %inl = func.call @model() : () -> !llvm.ptr
    func.call @set_cpu(%inl, %c0, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_cpu(%inl, %c2, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
    // kind, model, path, in place, tampered
    %x0 = func.call @check_open(%c0, %c0, %c0, %inl, %c0, %c0, %c8, %c0, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b10 = arith.constant 10 : i64
    %x1 = func.call @check_open(%x0, %b10, %c2, %inl, %c0, %c1, %c8, %c0, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b20 = arith.constant 20 : i64
    %x2 = func.call @check_open(%x1, %b20, %c0, %par, %c1, %c1, %c8, %c0, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b30 = arith.constant 30 : i64
    %x3 = func.call @check_open(%x2, %b30, %c2, %par, %c1, %c0, %c8, %c0, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // Tampered, every kind and path.
    %b40 = arith.constant 40 : i64
    %x4 = func.call @check_open(%x3, %b40, %c0, %inl, %c0, %c0, %c8, %c1, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b50 = arith.constant 50 : i64
    %x5 = func.call @check_open(%x4, %b50, %c2, %inl, %c0, %c0, %c8, %c1, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b60 = arith.constant 60 : i64
    %x6 = func.call @check_open(%x5, %b60, %c0, %par, %c1, %c0, %c8, %c1, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b70 = arith.constant 70 : i64
    %x7 = func.call @check_open(%x6, %b70, %c2, %par, %c1, %c1, %c8, %c1, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // AES-256-GCM on the calibrated global model, whatever it picks.
    %b80 = arith.constant 80 : i64
    %x8 = func.call @check_open(%x7, %b80, %c1, %null, %m1, %c1, %c8, %c0, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    llvm.call @free(%par) : (!llvm.ptr) -> ()
    llvm.call @free(%inl) : (!llvm.ptr) -> ()
    return %x8 : i64
  }

  // Single-flow decrypt throughput: 64 records of 16 KiB under one
  // AES-128-GCM key opened one by one (the former receive path) and as
  // batches of 8 (TLS's buffered-record batch) on the calibrated model.
  func.func @test_offload_open_rate() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %len = arith.constant 16384 : i64
    %tl = arith.constant 16400 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @aead_job
    %area = arith.muli %tl, %c64 : i64
    %ct = llvm.call @alloc_zeroed(%area) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%area) : (i64) -> !llvm.ptr
    %jb = arith.muli %jsz, %c64 : i64
    %jobs = llvm.call @alloc_zeroed(%jb) : (i64) -> !llvm.ptr
    %key = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%key, %c16) : (!llvm.ptr, i64) -> ()
    %ctx = func.call @aead_new(%c0, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    %aad = llvm.alloca %c5 x i8 : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%aad, %c5) : (!llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %o = arith.muli %i, %tl : i64
      %cp = llvm.getelementptr %ct[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @rng_bytes(%cp, %len) : (!llvm.ptr, i64) -> ()
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      llvm.call @rng_bytes(%np, %c12) : (!llvm.ptr, i64) -> ()
      %s = func.call @aead_seal(%ctx, %np, %aad, %c5, %cp, %len, %cp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      layout.store %aad, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
      layout.store %c5, %j, @aead_job::@aad_len : i64, !llvm.ptr
      layout.store %cp, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
      layout.store %tl, %j, @aead_job::@len : i64, !llvm.ptr
      layout.store %op, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
    }
    // Warm the calibration up outside the timing.
    %w = func.call @aead_open_batch(%ctx, %jobs, %c8, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %bad1 = scf.for %i = %c0 to %c64 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      %cp = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
      %op = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
      %r = func.call @aead_open(%ctx, %np, %aad, %c5, %cp, %tl, %op) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %r64 = arith.extsi %r : i32 to i64
      %b2 = arith.ori %b, %r64 : i64
      scf.yield %b2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %bad2 = scf.for %g = %c0 to %c64 step %c8 iter_args(%b = %c0) -> (i64) : i64 {
      %jo = arith.muli %g, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = func.call @aead_open_batch(%ctx, %j, %c8, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %neg = arith.cmpi slt, %r, %c0 : i64
      %b2 = arith.select %neg, %r, %b : i64
      scf.yield %b2 : i64
    }
    %t2 = llvm.call @monotonic_ns() : () -> i64
    // The same batches forced inline (multi-buffer on this CPU).
    %inl = func.call @model() : () -> !llvm.ptr
    %one = arith.constant 1 : i64
    func.call @set_cpu(%inl, %c0, %one, %one) : (!llvm.ptr, i64, i64, i64) -> ()
    %bad3 = scf.for %g = %c0 to %c64 step %c8 iter_args(%b = %c0) -> (i64) : i64 {
      %jo = arith.muli %g, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = func.call @aead_open_batch(%ctx, %j, %c8, %inl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %neg = arith.cmpi ne, %r, %c0 : i64
      %b2 = arith.select %neg, %r, %b : i64
      scf.yield %b2 : i64
    }
    %t3 = llvm.call @monotonic_ns() : () -> i64
    // The calibrated model's path for one batch of 8, timed alone.
    %t4 = llvm.call @monotonic_ns() : () -> i64
    %gp = func.call @aead_open_batch(%ctx, %jobs, %c8, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %t5 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @free(%inl) : (!llvm.ptr) -> ()
    // MB/s = 64 * 16384 bytes * 1000 / ns
    %bytes = arith.muli %len, %c64 : i64
    %bk = arith.muli %bytes, %c1000 : i64
    %d1 = arith.subi %t1, %t0 : i64
    %d2 = arith.subi %t2, %t1 : i64
    %e1 = arith.maxui %d1, %c1 : i64
    %e2 = arith.maxui %d2, %c1 : i64
    %s1 = arith.divui %bk, %e1 : i64
    %s2 = arith.divui %bk, %e2 : i64
    %m0 = llvm.mlir.addressof @m_rate : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s1) : (i64) -> ()
    %m1s = llvm.mlir.addressof @m_rate2 : !llvm.ptr
    llvm.call @puts(%m1s) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s2) : (i64) -> ()
    %d3 = arith.subi %t3, %t2 : i64
    %e3 = arith.maxui %d3, %c1 : i64
    %s3 = arith.divui %bk, %e3 : i64
    %m2s = llvm.mlir.addressof @m_rate3 : !llvm.ptr
    llvm.call @puts(%m2s) : (!llvm.ptr) -> ()
    llvm.call @putu64(%gp) : (i64) -> ()
    %m3s = llvm.mlir.addressof @m_rate4 : !llvm.ptr
    llvm.call @puts(%m3s) : (!llvm.ptr) -> ()
    %d5 = arith.subi %t5, %t4 : i64
    llvm.call @putu64(%d5) : (i64) -> ()
    %m4s = llvm.mlir.addressof @m_rate5 : !llvm.ptr
    llvm.call @puts(%m4s) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s3) : (i64) -> ()
    %m5s = llvm.mlir.addressof @m_rate6 : !llvm.ptr
    llvm.call @puts(%m5s) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    func.call @aead_free(%ctx) : (!llvm.ptr) -> ()
    llvm.call @free(%jobs) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%ct) : (!llvm.ptr) -> ()
    %a0 = func.call @t_expect_eq(%c0, %bad1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %bad2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %pos = arith.cmpi sge, %w, %c0 : i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect(%a1, %pos, %c3) : (i64, i1, i64) -> i64
    %c4 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %bad3, %c0, %c4) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }

  func.func @test_offload_device() -> i64 attributes {test.cases = "vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sv = llvm.call @vcrypto_services() : () -> i64
    %aead = arith.andi %sv, %c8 : i64
    %has = arith.cmpi ne, %aead, %c0 : i64
    %a0 = func.call @t_expect(%c0, %has, %c1) : (i64, i1, i64) -> i64
    %ok = arith.cmpi eq, %a0, %c0 : i64
    %r = scf.if %ok -> (i64) {
      // Device model: CPU 1 ms per message, device 1 us.
      %dev = func.call @model() : () -> !llvm.ptr
      %ms = arith.constant 1000000 : i64
      %b = arith.constant 1024 : i64
      %us = arith.constant 1000 : i64
      %b1 = arith.constant 1 : i64
      func.call @set_cpu(%dev, %c0, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set_cpu(%dev, %c2, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set_dev(%dev, %c0, %c2, %us, %b1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @set_dev(%dev, %c2, %c2, %us, %b1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %b10 = arith.constant 10 : i64
      %x0 = func.call @check_batch(%a0, %b10, %c0, %dev, %c2, %c0, %c4) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      %b20 = arith.constant 20 : i64
      %x1 = func.call @check_batch(%x0, %b20, %c2, %dev, %c2, %c0, %c4) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      // The global model, calibrating the device for AES-128-GCM.
      %m1 = arith.constant -1 : i64
      %b30 = arith.constant 30 : i64
      %x2 = func.call @check_batch(%x1, %b30, %c0, %null, %m1, %c1, %c2) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      // Opening on the device: authentic, then tampered (wiped outputs).
      func.call @set_cpu_open(%dev, %c0, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set_cpu_open(%dev, %c2, %ms, %b) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set_dev_open(%dev, %c0, %us, %b1) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set_dev_open(%dev, %c2, %us, %b1) : (!llvm.ptr, i64, i64, i64) -> ()
      %c8x = arith.constant 8 : i64
      %b40 = arith.constant 40 : i64
      %x3 = func.call @check_open(%x2, %b40, %c0, %dev, %c2, %c0, %c8x, %c0, %c1) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %b50 = arith.constant 50 : i64
      %x4 = func.call @check_open(%x3, %b50, %c2, %dev, %c2, %c0, %c8x, %c0, %c1) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %b60 = arith.constant 60 : i64
      %x5 = func.call @check_open(%x4, %b60, %c0, %dev, %c2, %c0, %c8x, %c1, %c1) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %b70 = arith.constant 70 : i64
      %x6 = func.call @check_open(%x5, %b70, %c2, %dev, %c2, %c1, %c8x, %c1, %c1) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      // In place: the device would be cheapest, but opens in place stay
      // on the CPU (inline here).
      %b80 = arith.constant 80 : i64
      %x7 = func.call @check_open(%x6, %b80, %c0, %dev, %c0, %c1, %c8x, %c0, %c0) : (i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      llvm.call @free(%dev) : (!llvm.ptr) -> ()
      scf.yield %x7 : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  // Opens the n records of jobs[0, n) in batches of 16 with model m (null:
  // the global one): the first negative batch result | 0, and the path of
  // the last batch in *path.
  func.func private @open_batches(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %n: i64, %m: !llvm.ptr, %path: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %jsz = layout.size @aead_job
    %bad = scf.for %g = %c0 to %n step %c16 iter_args(%b = %c0) -> (i64) : i64 {
      %jo = arith.muli %g, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = func.call @aead_open_batch(%ctx, %j, %c16, %m) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.store %r, %path : i64, !llvm.ptr
      %neg = arith.cmpi slt, %r, %c0 : i64
      %b2 = arith.select %neg, %r, %b : i64
      scf.yield %b2 : i64
    }
    return %bad : i64
  }

  // Message-fragment decrypt throughput (net/msg.mlir receive side): 64
  // records of 1400 bytes under one ChaCha20-Poly1305 key, opened one by
  // one (the receive path, one datagram per callback), as batches of 16
  // on the calibrated model, and as batches of 16 forced onto the
  // parallel path.
  func.func @test_offload_frag_rate() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %len = arith.constant 1400 : i64
    %tl = arith.constant 1416 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @aead_job
    %area = arith.muli %tl, %c64 : i64
    %ct = llvm.call @alloc_zeroed(%area) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%area) : (i64) -> !llvm.ptr
    %jb = arith.muli %jsz, %c64 : i64
    %jobs = llvm.call @alloc_zeroed(%jb) : (i64) -> !llvm.ptr
    %key = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%key, %c32) : (!llvm.ptr, i64) -> ()
    %ctx = func.call @aead_new(%c2, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    %aad = llvm.alloca %c5 x i8 : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%aad, %c5) : (!llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %o = arith.muli %i, %tl : i64
      %cp = llvm.getelementptr %ct[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @rng_bytes(%cp, %len) : (!llvm.ptr, i64) -> ()
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      llvm.call @rng_bytes(%np, %c12) : (!llvm.ptr, i64) -> ()
      %s = func.call @aead_seal(%ctx, %np, %aad, %c5, %cp, %len, %cp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      layout.store %aad, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
      layout.store %c5, %j, @aead_job::@aad_len : i64, !llvm.ptr
      layout.store %cp, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
      layout.store %tl, %j, @aead_job::@len : i64, !llvm.ptr
      layout.store %op, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
    }
    %path = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // Warm the calibration up outside the timing.
    %w = func.call @open_batches(%ctx, %jobs, %c64, %null, %path) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %bad1 = scf.for %i = %c0 to %c64 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      %cp = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
      %op = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
      %r = func.call @aead_open(%ctx, %np, %aad, %c5, %cp, %tl, %op) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %r64 = arith.extsi %r : i32 to i64
      %b2 = arith.ori %b, %r64 : i64
      scf.yield %b2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %bad2 = func.call @open_batches(%ctx, %jobs, %c64, %null, %path) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %gp = llvm.load %path : !llvm.ptr -> i64
    // Forced parallel: CPU cost 1 ms + 1 ns/B per message, 1 ns handoffs.
    %par = func.call @model() : () -> !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %bk1 = arith.constant 1024 : i64
    func.call @set_cpu(%par, %c2, %ms, %bk1) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_cpu_open(%par, %c2, %ms, %bk1) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_spawn(%par, %c2, %c1, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %t3 = llvm.call @monotonic_ns() : () -> i64
    %bad3 = func.call @open_batches(%ctx, %jobs, %c64, %par, %path) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %t4 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @free(%par) : (!llvm.ptr) -> ()
    // MB/s = 64 * 1400 bytes * 1000 / ns
    %bytes = arith.muli %len, %c64 : i64
    %bk = arith.muli %bytes, %c1000 : i64
    %d1 = arith.subi %t1, %t0 : i64
    %d2 = arith.subi %t2, %t1 : i64
    %d3 = arith.subi %t4, %t3 : i64
    %e1 = arith.maxui %d1, %c1 : i64
    %e2 = arith.maxui %d2, %c1 : i64
    %e3 = arith.maxui %d3, %c1 : i64
    %s1 = arith.divui %bk, %e1 : i64
    %s2 = arith.divui %bk, %e2 : i64
    %s3 = arith.divui %bk, %e3 : i64
    %m0 = llvm.mlir.addressof @m_frag : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s1) : (i64) -> ()
    %m1s = llvm.mlir.addressof @m_frag2 : !llvm.ptr
    llvm.call @puts(%m1s) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s2) : (i64) -> ()
    %m2s = llvm.mlir.addressof @m_frag3 : !llvm.ptr
    llvm.call @puts(%m2s) : (!llvm.ptr) -> ()
    llvm.call @putu64(%gp) : (i64) -> ()
    %m3s = llvm.mlir.addressof @m_frag4 : !llvm.ptr
    llvm.call @puts(%m3s) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s3) : (i64) -> ()
    %m4s = llvm.mlir.addressof @m_rate6 : !llvm.ptr
    llvm.call @puts(%m4s) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    func.call @aead_free(%ctx) : (!llvm.ptr) -> ()
    llvm.call @free(%jobs) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%ct) : (!llvm.ptr) -> ()
    %a0 = func.call @t_expect_eq(%c0, %bad1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %bad2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %bad3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %wok = arith.cmpi sge, %w, %c0 : i64
    %a4 = func.call @t_expect(%a2, %wok, %c5) : (i64, i1, i64) -> i64
    return %a4 : i64
  }
}
