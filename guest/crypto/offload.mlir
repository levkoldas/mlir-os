// AEAD batch sealing and opening with the execution regime chosen by a
// calibrated cost model (spec §11.3, §39.9): a batch of independent
// messages under one key (crypto/aead.mlir context) is sealed or opened
//   0 inline     on the calling CPU: AES-GCM batches through the
//                multi-buffer kernels (crypto/gcm.mlir gcm_seal_batch /
//                gcm_open_batch, four records interleaved per eight-block
//                AES step), ChaCha20-Poly1305 message after message;
//   1 parallel   split into P contiguous chunks run as one
//                work.parallel_reduce minsi of grain 1 (lazy binary
//                splitting, spec §32.4: idle CPUs steal halves of the
//                chunk range from this CPU's deque, a chunk nobody stole
//                runs here in order);
//   2 device     through virtio-crypto (virtio 1.2 §5.9.7.7): all n AEAD
//                requests posted asynchronously round-robin over the
//                device's per-CPU data queues, then awaited
//                (virtio/crypto.mlir vcrypto_aead_batch).
// Every path writes each message's output to its own buffer and returns
// only when the whole batch is done, so the caller transmits or delivers
// in order afterwards (TLS records, QUIC packets, message fragments): the
// ordered parallel crypto pipeline of WireGuard (wg_packet_encrypt_worker
// / decrypt_worker: per-packet crypto spread over CPUs, completion in
// per-peer order) and Linux kTLS RX batching, with the order kept by the
// batch boundary instead of a ring.
//
// Opening: in = ciphertext || tag (len includes the tag), out = len - 16
// bytes; each job's verdict is its @status (0 authentic, -1 rejected,
// else a device errno).  A rejected job does not stop the others; the CPU
// paths never write its output (tags are checked before decryption) and
// the device path wipes it.  A device may write the plaintext before it
// checks the tag, so a batch opening any job in place stays on the CPU:
// a rejected in-place job keeps its ciphertext there.
//
// Model (@aead_model, guest/layout/aead.mlir): per operation (seal, open;
// they differ: opening checks the tag before decrypting, so a GCM open
// reads the ciphertext twice) and kind, a message costs t(len) = a + b *
// len (a: fixed submission/setup time, b: time per byte; the LogP/Hockney
// "latency + size / bandwidth" model, as used for offload decisions by
// e.g. Kim et al., "SSLShader", NSDI 2011, whose CPU/GPU crossover by
// batch size this follows).  For n messages of S bytes in total, the
// largest Lmax:
//   inline    n * a_cpu + b_cpu * S
//   parallel  (P - 1) * h + ceil(n / P) * a_cpu + b_cpu * min(S, ceil(n / P) * Lmax)
//             with P = min(n, workers, width) and h the cost of one extra
//             task (spawn, start on another CPU, join): the slowest chunk
//             plus the handoffs.  On the calibrated global model workers =
//             cpu_count (up to MAX_CPUS) and width =
//             sched_parallel_width() at the batch (1 + the CPUs idle or
//             searching now, 1 under host steal: sched/width.mlir), so P
//             follows the CPUs that can take a chunk rather than a fixed
//             cap; a caller-supplied model's workers is its width
//   device    a_dev + (n - 1) * issue + b_dev * S / min(n, queues)
//             (one round trip for the batch, each further request its
//             issue cost, the bytes spread over the data queues)
// aead_offload_choose takes the cheapest path (inline on ties, then
// parallel); an uncalibrated or unavailable path is never chosen.  This is
// the one shared "fork only if it pays" decision for AEAD batches (QUIC
// datagrams, TLS records, message fragments); its crossover replaces
// per-caller thresholds.
// Calibration: on the first batch of each AEAD kind (the global model),
// short measurements on the calling CPU, minima of repeated runs:
//   cpu     seal and open 64 B and 16 KiB messages (3 runs each), a and b
//           of each operation from its two points
//   tasks   spawn a batch task that only flags its start, spin until
//           another CPU started it (at most 2 ms), join (3 runs); one CPU
//           or no task makes the path unavailable
//   device  with an AEAD-capable virtio-crypto device advertising the
//           kind's algorithm (GCM 1, ChaCha20-Poly1305 3): create an
//           encrypt and a decrypt session, seal and open 64 B and 16 KiB
//           (2 runs each), one asynchronous batch of eight 64 B seals
//           (issue = (t8 - t1) / 7), the data queue count; destroy both
// so a 2-record batch pays it once.  A caller-supplied model (tests,
// fixed policies) is used as given, its workers included: the live
// width does not cap it.
//
// Device sessions: the first device batch of a context per operation
// creates an AEAD encrypt or decrypt session (tag 16, AAD up to 64 bytes)
// from the context's raw key, kept in @aead_ctx::@dev_sess[op] and
// destroyed by aead_free (aead_offload_release); a batch that finds it
// being created by another task, or whose AAD is longer, runs on the CPU.
// A request may work in place (in = out: the device reads the source
// before it writes the destination).
//
//   aead_seal_batch(ctx, jobs, n, model | null) -> path (0, 1, 2) | -1 (a
//       message exceeds the counter space) | -errno (device failure)
//   aead_open_batch(ctx, jobs, n, model | null) -> path (0, 1, 2) | -1 (a
//       job was rejected: see the @status of each) | -errno (device
//       failure; the jobs' @status say which)
//       jobs: n @aead_job records; model null = the calibrated global one
//   aead_offload_choose(model, op, kind, n, total, maxlen, width) -> path
//   aead_offload_release(ctx)    destroy ctx's device sessions, if any
// Costs: the decision O(1) after an O(n) scan of the batch; calibration
// O(1) per kind (about 0.2 ms on the CPU, a few device round trips);
// sealing or opening O(S) work spread over P CPUs on the parallel path,
// over the device's queues on the device path.  Space: O(1) on the
// parallel path; the device path n request records on the heap.
//
// Measured (test_offload_open_rate, QEMU/KVM 4 vCPUs on a heavily loaded
// host, load average ~120, so absolute numbers vary several-fold between
// runs): single-flow decrypt of 64 x 16 KiB AES-128-GCM records, one
// aead_open per record 2651 MB/s, aead_open_batch in batches of 8 (TLS's
// buffered records) on the calibrated model 2195 MB/s (it chose inline:
// on this host a stolen task costs more than 8 x 16 KiB of AES-GCM),
// forced inline multi-buffer 2656 MB/s; records of 16 KiB fill the AES
// pipeline alone, so inline batching equals the serial rate and the gain
// comes from the parallel path wherever idle CPUs steal promptly.
module {
  llvm.mlir.global internal @model(dense<0> : tensor<38xi64>) {alignment = 8 : i64} : !llvm.array<38 x i64>
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @aead_new(i64, !llvm.ptr) -> !llvm.ptr
  func.func private @aead_free(!llvm.ptr)
  func.func private @aead_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @aead_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @gcm_seal_batch(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @gcm_open_batch(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @vcrypto_queues() -> !llvm.ptr
  func.func private @vqset_count(!llvm.ptr) -> i64
  func.func private @vcrypto_services() -> i64
  func.func private @vcrypto_aead_algos() -> i64
  func.func private @vcrypto_aead_session(i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @vcrypto_session_destroy(i64, i64) -> i64
  func.func private @vcrypto_aead(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @vcrypto_aead_batch(i64, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @sched_parallel_width() -> i64

  // a + b * bytes / 1024 (b in ns per KiB).
  func.func private @cost(%a: i64, %b: i64, %bytes: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %p = arith.muli %b, %bytes : i64
    %q = arith.shrui %p, %c10 : i64
    %t = arith.addi %a, %q : i64
    return %t : i64
  }

  // virtio-crypto AEAD algorithm of a kind: GCM 1, ChaCha20-Poly1305 3.
  func.func private @dev_algo(%kind: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cha = arith.cmpi eq, %kind, %c2 : i64
    %a = arith.select %cha, %c3, %c1 : i64
    return %a : i64
  }

  func.func @aead_offload_choose(%m: !llvm.ptr, %op: i64, %kind: i64, %n: i64, %total: i64, %maxlen: i64, %width: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %ok0 = arith.muli %op, %c3 : i64
    %ok = arith.addi %ok0, %kind : i64
    %cst = layout.load %m, @aead_model::@cpu_state[%kind] : !llvm.ptr -> i64
    %cpu = arith.cmpi eq, %cst, %c2 : i64
    cf.cond_br %cpu, ^model, ^ret(%c0 : i64)
  ^model:
    %ca = layout.load %m, @aead_model::@cpu_a[%ok] : !llvm.ptr -> i64
    %cb = layout.load %m, @aead_model::@cpu_b[%ok] : !llvm.ptr -> i64
    %na = arith.muli %n, %ca : i64
    %t_in = func.call @cost(%na, %cb, %total) : (i64, i64, i64) -> i64
    // Parallel: the slowest of P chunks plus P - 1 handoffs.
    %sst = layout.load %m, @aead_model::@spawn_state : !llvm.ptr -> i64
    %h = layout.load %m, @aead_model::@spawn_ns : !llvm.ptr -> i64
    %w = layout.load %m, @aead_model::@workers : !llvm.ptr -> i64
    %pw = arith.minsi %n, %w : i64
    %p0 = arith.minsi %pw, %width : i64
    %p = arith.maxsi %p0, %c1 : i64
    %pm1 = arith.subi %p, %c1 : i64
    %nr = arith.addi %n, %pm1 : i64
    %per = arith.divui %nr, %p : i64
    %pb0 = arith.muli %per, %maxlen : i64
    %pb = arith.minui %pb0, %total : i64
    %hand = arith.muli %pm1, %h : i64
    %pa = arith.muli %per, %ca : i64
    %pa2 = arith.addi %pa, %hand : i64
    %t_par = func.call @cost(%pa2, %cb, %pb) : (i64, i64, i64) -> i64
    %sok = arith.cmpi eq, %sst, %c2 : i64
    %two = arith.cmpi sge, %p, %c2 : i64
    %par_ok = arith.andi %sok, %two : i1
    %par_win = arith.cmpi slt, %t_par, %t_in : i64
    %use_par = arith.andi %par_ok, %par_win : i1
    %best = arith.select %use_par, %c1, %c0 : i64
    %tbest = arith.select %use_par, %t_par, %t_in : i64
    // Device: one asynchronous batch over the data queues,
    // a + (n - 1) * issue + b * S / min(n, queues).
    %dst = layout.load %m, @aead_model::@dev_state[%kind] : !llvm.ptr -> i64
    %da = layout.load %m, @aead_model::@dev_a[%ok] : !llvm.ptr -> i64
    %db = layout.load %m, @aead_model::@dev_b[%ok] : !llvm.ptr -> i64
    %iss = layout.load %m, @aead_model::@dev_issue[%kind] : !llvm.ptr -> i64
    %dq = layout.load %m, @aead_model::@dev_queues : !llvm.ptr -> i64
    %q0 = arith.minsi %n, %dq : i64
    %q = arith.maxsi %q0, %c1 : i64
    %nm1 = arith.subi %n, %c1 : i64
    %ni = arith.muli %nm1, %iss : i64
    %fixed = arith.addi %da, %ni : i64
    %by = arith.muli %db, %total : i64
    %bk = arith.shrui %by, %c10 : i64
    %bq = arith.divui %bk, %q : i64
    %t_dev = arith.addi %fixed, %bq : i64
    %dok = arith.cmpi eq, %dst, %c2 : i64
    %dwin = arith.cmpi slt, %t_dev, %tbest : i64
    %use_dev = arith.andi %dok, %dwin : i1
    %r = arith.select %use_dev, %c2, %best : i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- execution ---------------------------------------------------===//

  // Runs jobs [lo, hi) on this CPU: 0 | -1 (a record exceeded the counter
  // space when sealing; a job rejected when opening, see its @status).
  // AES-GCM batches of two or more go through the multi-buffer kernels
  // (crypto/gcm.mlir gcm_seal_batch / gcm_open_batch); others message
  // after message.
  func.func private @run(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %lo: i64, %hi: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %jsz = layout.size @aead_job
    %kind = layout.load %ctx, @aead_ctx::@kind : !llvm.ptr -> i64
    %n = arith.subi %hi, %lo : i64
    %gcm = arith.cmpi ne, %kind, %c2 : i64
    %many = arith.cmpi sge, %n, %c2 : i64
    %multi = arith.andi %gcm, %many : i1
    %open = arith.cmpi eq, %op, %c1 : i64
    %r = scf.if %multi -> (i64) {
      %st = layout.addr %ctx, @aead_ctx::@state : !llvm.ptr
      %x = scf.if %open -> (i64) {
        %y = func.call @gcm_open_batch(%st, %jobs, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = func.call @gcm_seal_batch(%st, %jobs, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %x = scf.for %i = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %o = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nonce = layout.addr %j, @aead_job::@nonce : !llvm.ptr
        %aad = layout.load %j, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
        %al = layout.load %j, @aead_job::@aad_len : !llvm.ptr -> i64
        %in = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
        %len = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
        %out = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
        %s = scf.if %open -> (i32) {
          %y = func.call @aead_open(%ctx, %nonce, %aad, %al, %in, %len, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
          scf.yield %y : i32
        } else {
          %y = func.call @aead_seal(%ctx, %nonce, %aad, %al, %in, %len, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
          scf.yield %y : i32
        }
        %s64 = arith.extsi %s : i32 to i64
        scf.if %open {
          layout.store %s64, %j, @aead_job::@status : i64, !llvm.ptr
        }
        %bad = arith.cmpi ne, %s64, %c0 : i64
        %a2 = arith.select %bad, %m1, %acc : i64
        scf.yield %a2 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // P contiguous chunks [w n / P, (w + 1) n / P) as one parallel_reduce
  // minsi of grain 1.  0 | -1.
  func.func private @run_parallel(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %n: i64, %p: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = work.parallel_reduce minsi %c0 to %p grain %c1 {
    ^bb0(%w: i64):
      %lo0 = arith.muli %w, %n : i64
      %lo = arith.divui %lo0, %p : i64
      %w1 = arith.addi %w, %c1 : i64
      %hi0 = arith.muli %w1, %n : i64
      %hi = arith.divui %hi0, %p : i64
      %x = func.call @run(%ctx, %jobs, %lo, %hi, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      work.reduce_yield %x
    }
    return %r : i64
  }

  // The context's device session for op (0 encrypt, 1 decrypt): id |
  // -errno (-EBUSY while another task creates it).
  func.func private @dev_session(%ctx: !llvm.ptr, %op: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %ebusy = arith.constant -16 : i64
    %sp = layout.addr %ctx, @aead_ctx::@dev_sess[%op] : !llvm.ptr
    %v = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %have = arith.cmpi sge, %v, %c0 : i64
    cf.cond_br %have, ^ret(%v : i64), ^claim
  ^claim:
    %pair = llvm.cmpxchg %sp, %m1, %m2 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^create, ^ret(%ebusy : i64)
  ^create:
    %kind = layout.load %ctx, @aead_ctx::@kind : !llvm.ptr -> i64
    %algo = func.call @dev_algo(%kind) : (i64) -> i64
    %key = layout.addr %ctx, @aead_ctx::@key : !llvm.ptr
    %klen = layout.load %ctx, @aead_ctx::@key_len : !llvm.ptr -> i64
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %vop = arith.addi %op, %c1 : i64
    %s = func.call @vcrypto_aead_session(%algo, %key, %klen, %c16, %c64, %vop, %idp) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %s, %c0 : i64
    %id = llvm.load %idp : !llvm.ptr -> i64
    %keep = arith.select %ok, %id, %m1 : i64
    llvm.store %keep, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %r = arith.select %ok, %id, %s : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @aead_offload_release(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    scf.for %op = %c0 to %c2 step %c1 : i64 {
      %id = layout.load %ctx, @aead_ctx::@dev_sess[%op] : !llvm.ptr -> i64
      %have = arith.cmpi sge, %id, %c0 : i64
      scf.if %have {
        %r = func.call @vcrypto_session_destroy(%c3, %id) : (i64, i64) -> i64
        layout.store %m1, %ctx, @aead_ctx::@dev_sess[%op] : i64, !llvm.ptr
      }
    }
    return
  }

  // Runs every job as one asynchronous virtio-crypto batch with session
  // sid: 0 | -1 (opening: a job rejected) | -errno.  A rejected opening
  // (-EBADMSG) gets @status -1 and its output wiped (the device may have
  // written it before checking the tag), unless it is opened in place.
  func.func private @run_device(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %n: i64, %sid: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %ebadmsg = arith.constant -74 : i64
    %jsz = layout.size @aead_job
    %kind = layout.load %ctx, @aead_ctx::@kind : !llvm.ptr -> i64
    %algo = func.call @dev_algo(%kind) : (i64) -> i64
    %vop = arith.addi %op, %c1 : i64
    %e = func.call @vcrypto_aead_batch(%sid, %algo, %vop, %jobs, %n) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    %open = arith.cmpi eq, %op, %c1 : i64
    %rej = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s = layout.load %j, @aead_job::@status : !llvm.ptr -> i64
      %bad = arith.cmpi ne, %s, %c0 : i64
      %wipe = arith.andi %bad, %open : i1
      scf.if %wipe {
        %in = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
        %out = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
        %len = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
        %pl0 = arith.subi %len, %c16 : i64
        %pl = arith.maxsi %pl0, %c0 : i64
        %apart = llvm.icmp "ne" %in, %out : !llvm.ptr
        scf.if %apart {
          llvm.call @ct_wipe(%out, %pl) : (!llvm.ptr, i64) -> ()
        }
        %auth = arith.cmpi eq, %s, %ebadmsg : i64
        scf.if %auth {
          layout.store %m1, %j, @aead_job::@status : i64, !llvm.ptr
        }
      }
      %a2 = arith.select %bad, %m1, %acc : i64
      scf.yield %a2 : i64
    }
    %failed = arith.cmpi slt, %e, %c0 : i64
    %r = arith.select %failed, %e, %rej : i64
    return %r : i64
  }

  // Seal (op 0) or open (op 1) batch: path | -1 | -errno.
  func.func private @batch(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %n: i64, %mod: !llvm.ptr, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @aead_job
    %kind = layout.load %ctx, @aead_ctx::@kind : !llvm.ptr -> i64
    %global = llvm.mlir.addressof @model : !llvm.ptr
    %own = llvm.icmp "eq" %mod, %null : !llvm.ptr
    %m = llvm.select %own, %global, %mod : i1, !llvm.ptr
    scf.if %own {
      func.call @calibrate(%m, %kind) : (!llvm.ptr, i64) -> ()
    }
    %open = arith.cmpi eq, %op, %c1 : i64
    %false = arith.constant false
    %sums:4 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %c0, %l = %c0, %a = %c0, %ip = %false) -> (i64, i64, i64, i1) : i64 {
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %len = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
      %al = layout.load %j, @aead_job::@aad_len : !llvm.ptr -> i64
      %in = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
      %out = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
      %same = llvm.icmp "eq" %in, %out : !llvm.ptr
      %s2 = arith.addi %s, %len : i64
      %l2 = arith.maxui %l, %len : i64
      %a2 = arith.maxui %a, %al : i64
      %ip2 = arith.ori %ip, %same : i1
      scf.yield %s2, %l2, %a2, %ip2 : i64, i64, i64, i1
    }
    // The live width caps only the calibrated model; a caller's model
    // states its own workers.
    %width = scf.if %own -> (i64) {
      %lw = func.call @sched_parallel_width() : () -> i64
      scf.yield %lw : i64
    } else {
      %mw = layout.load %m, @aead_model::@workers : !llvm.ptr -> i64
      scf.yield %mw : i64
    }
    %path = func.call @aead_offload_choose(%m, %op, %kind, %n, %sums#0, %sums#1, %width) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // The device needs a session that takes the batch's AAD, and opens
    // only out of place: it may write a plaintext before it checks the
    // tag, while a rejected in-place job must keep its ciphertext (the CPU
    // paths verify first; a TLS reader re-opens records under a new key).
    %wantdev = arith.cmpi eq, %path, %c2 : i64
    %aadok = arith.cmpi ule, %sums#2, %c64 : i64
    %inplace_open = arith.andi %open, %sums#3 : i1
    %t = arith.constant true
    %placeok = arith.xori %inplace_open, %t : i1
    %devok = arith.andi %aadok, %placeok : i1
    %trydev = arith.andi %wantdev, %devok : i1
    %sid = scf.if %trydev -> (i64) {
      %s = func.call @dev_session(%ctx, %op) : (!llvm.ptr, i64) -> i64
      scf.yield %s : i64
    } else {
      %m1 = arith.constant -1 : i64
      scf.yield %m1 : i64
    }
    %hasdev = arith.cmpi sge, %sid, %c0 : i64
    %nodev = arith.select %wantdev, %c0, %path : i64
    %eff = arith.select %hasdev, %c2, %nodev : i64
    %ei = arith.index_cast %eff : i64 to index
    %r = scf.index_switch %ei -> i64
    case 1 {
      %w = layout.load %m, @aead_model::@workers : !llvm.ptr -> i64
      %pw = arith.minsi %n, %w : i64
      %p0 = arith.minsi %pw, %width : i64
      %p = arith.maxsi %p0, %c1 : i64
      %x = func.call @run_parallel(%ctx, %jobs, %n, %p, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %x = func.call @run_device(%ctx, %jobs, %n, %sid, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    default {
      %x = func.call @run(%ctx, %jobs, %c0, %n, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %bad = arith.cmpi slt, %r, %c0 : i64
    %res = arith.select %bad, %r, %eff : i64
    return %res : i64
  }

  func.func @aead_seal_batch(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %n: i64, %mod: !llvm.ptr) -> i64 {
    %op = layout.constant @AEAD_SEAL
    %r = func.call @batch(%ctx, %jobs, %n, %mod, %op) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @aead_open_batch(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %n: i64, %mod: !llvm.ptr) -> i64 {
    %op = layout.constant @AEAD_OPEN
    %r = func.call @batch(%ctx, %jobs, %n, %mod, %op) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  //===-- calibration -------------------------------------------------===//

  // Claims a state word for calibration (0 -> 1); true when won.
  func.func private @claim(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %v, %c0 : i64
    %r = scf.if %fresh -> (i1) {
      %pair = llvm.cmpxchg %p, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      scf.yield %won : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // (a, b) of the line through (small, ts) and (large, tl), both >= 0.
  func.func private @fit(%ts: i64, %tl: i64, %small: i64, %large: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %d0 = arith.subi %tl, %ts : i64
    %d = arith.maxsi %d0, %c0 : i64
    %ds = arith.shli %d, %c10 : i64
    %span = arith.subi %large, %small : i64
    %b = arith.divui %ds, %span : i64
    %bs = arith.muli %b, %small : i64
    %bss = arith.shrui %bs, %c10 : i64
    %a0 = arith.subi %ts, %bss : i64
    %a = arith.maxsi %a0, %c0 : i64
    return %a, %b : i64, i64
  }

  // Fastest of `runs` seals of len bytes (in place in buf).
  func.func private @time_seal(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %runs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %max = arith.constant 9223372036854775807 : i64
    %nonce = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %r = scf.for %i = %c0 to %runs step %c1 iter_args(%best = %max) -> (i64) : i64 {
      llvm.store %i, %nonce {alignment = 1 : i64} : i64, !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %s = func.call @aead_seal(%ctx, %nonce, %null, %c0, %buf, %len, %buf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b2 = arith.minsi %best, %d : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  // Seals len bytes of ct in place under the all-zero nonce, then returns
  // the fastest of `runs` authentic opens of it into out.
  func.func private @time_open(%ctx: !llvm.ptr, %ct: !llvm.ptr, %out: !llvm.ptr, %len: i64, %runs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %z = arith.constant 0 : i8
    %max = arith.constant 9223372036854775807 : i64
    %nonce = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%nonce, %z, %c12) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %s = func.call @aead_seal(%ctx, %nonce, %null, %c0, %ct, %len, %ct) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    %tl = arith.addi %len, %c16 : i64
    %r = scf.for %i = %c0 to %runs step %c1 iter_args(%best = %max) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %o = func.call @aead_open(%ctx, %nonce, %null, %c0, %ct, %tl, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b2 = arith.minsi %best, %d : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  // Fastest of `runs` device operations (vop 1 encrypt, 2 decrypt) of
  // src (srclen bytes) into dst (dstlen) under the all-zero nonce: ns |
  // -errno.
  func.func private @time_dev(%sid: i64, %algo: i64, %vop: i64, %src: !llvm.ptr, %srclen: i64, %dst: !llvm.ptr, %dstlen: i64, %runs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %z = arith.constant 0 : i8
    %max = arith.constant 9223372036854775807 : i64
    %nonce = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%nonce, %z, %c12) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %r = scf.for %i = %c0 to %runs step %c1 iter_args(%best = %max) -> (i64) : i64 {
      %ok = arith.cmpi sge, %best, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %e = func.call @vcrypto_aead(%sid, %algo, %vop, %nonce, %c12, %null, %c0, %src, %srclen, %dst, %dstlen, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %t1 = llvm.call @monotonic_ns() : () -> i64
        %d = arith.subi %t1, %t0 : i64
        %b2 = arith.minsi %best, %d : i64
        %bad = arith.cmpi ne, %e, %c0 : i64
        %v = arith.select %bad, %e, %b2 : i64
        scf.yield %v : i64
      } else {
        scf.yield %best : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Fastest of `runs` asynchronous device batches of eight 64-byte seals
  // (in place, 80-byte slots of buf): ns | -errno.
  func.func private @time_dev8(%sid: i64, %algo: i64, %buf: !llvm.ptr, %runs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %max = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @aead_job
    %all = arith.muli %jsz, %c8 : i64
    %jobs = llvm.alloca %all x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%jobs, %z, %all) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bo = arith.muli %i, %c80 : i64
      %b = llvm.getelementptr %buf[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
      llvm.store %i, %np {alignment = 1 : i64} : i64, !llvm.ptr
      layout.store %null, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
      layout.store %b, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
      layout.store %c64, %j, @aead_job::@len : i64, !llvm.ptr
      layout.store %b, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
    }
    %r = scf.for %i = %c0 to %runs step %c1 iter_args(%best = %max) -> (i64) : i64 {
      %ok = arith.cmpi sge, %best, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %e = func.call @vcrypto_aead_batch(%sid, %algo, %c1, %jobs, %c8) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %t1 = llvm.call @monotonic_ns() : () -> i64
        %d = arith.subi %t1, %t0 : i64
        %b2 = arith.minsi %best, %d : i64
        %bad = arith.cmpi ne, %e, %c0 : i64
        %v = arith.select %bad, %e, %b2 : i64
        scf.yield %v : i64
      } else {
        scf.yield %best : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // CPU: seal and open of 64 B and 16 KiB.  Buffer: message [0, 16400),
  // opened output [16400, 32784), the all-zero key at 32800.
  func.func private @cal_cpu(%m: !llvm.ptr, %kind: i64) {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %big = arith.constant 16384 : i64
    %cap = arith.constant 32832 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %ctx = scf.if %nb -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %key = llvm.getelementptr %buf[32800] : (!llvm.ptr) -> !llvm.ptr, i8
      %x = func.call @aead_new(%kind, %key) : (i64, !llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %nc = llvm.icmp "eq" %ctx, %null : !llvm.ptr
    %fail = arith.ori %nb, %nc : i1
    %st = scf.if %fail -> (i64) {
      // Out of memory: retried by a later batch.
      %c0 = arith.constant 0 : i64
      scf.yield %c0 : i64
    } else {
      %out = llvm.getelementptr %buf[16400] : (!llvm.ptr) -> !llvm.ptr, i8
      %ts = func.call @time_seal(%ctx, %buf, %c64, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %tl = func.call @time_seal(%ctx, %buf, %big, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ab:2 = func.call @fit(%ts, %tl, %c64, %big) : (i64, i64, i64, i64) -> (i64, i64)
      layout.store %ab#0, %m, @aead_model::@cpu_a[%kind] : i64, !llvm.ptr
      layout.store %ab#1, %m, @aead_model::@cpu_b[%kind] : i64, !llvm.ptr
      %os = func.call @time_open(%ctx, %buf, %out, %c64, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ol = func.call @time_open(%ctx, %buf, %out, %big, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ob:2 = func.call @fit(%os, %ol, %c64, %big) : (i64, i64, i64, i64) -> (i64, i64)
      %ok = arith.addi %kind, %c3 : i64
      layout.store %ob#0, %m, @aead_model::@cpu_a[%ok] : i64, !llvm.ptr
      layout.store %ob#1, %m, @aead_model::@cpu_b[%ok] : i64, !llvm.ptr
      scf.yield %c2 : i64
    }
    func.call @aead_free(%ctx) : (!llvm.ptr) -> ()
    scf.if %nb {
    } else {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    %sp = layout.addr %m, @aead_model::@cpu_state[%kind] : !llvm.ptr
    llvm.store %st, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Calibration task: flags that it started.
  func.func private @probe_main(%flag: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    llvm.store %c1, %flag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func private @cal_spawn(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %limit = arith.constant 2000000 : i64
    %max = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    layout.store %ncpu, %m, @aead_model::@workers : i64, !llvm.ptr
    %flag = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %multi = arith.cmpi sge, %ncpu, %c2 : i64
    %best = scf.if %multi -> (i64) {
      %b = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %max) -> (i64) : i64 {
        llvm.store %c0, %flag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %t = work.spawn @probe_main(%flag) batch
        %none = llvm.icmp "eq" %t, %null : !llvm.ptr
        %d = scf.if %none -> (i64) {
          scf.yield %max : i64
        } else {
          // Wait for another CPU to steal and start it (bounded).
          %stolen = scf.while (%go = %c0) : (i64) -> i64 {
            %f = llvm.load %flag atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
            %now = llvm.call @monotonic_ns() : () -> i64
            %el = arith.subi %now, %t0 : i64
            %wait = arith.cmpi slt, %el, %limit : i64
            %unset = arith.cmpi eq, %f, %c0 : i64
            %more = arith.andi %wait, %unset : i1
            scf.condition(%more) %f : i64
          } do {
          ^bb0(%f: i64):
            native.pause
            scf.yield %f : i64
          }
          %j = work.join %t
          %t1 = llvm.call @monotonic_ns() : () -> i64
          %el = arith.subi %t1, %t0 : i64
          %yes = arith.cmpi ne, %stolen, %c0 : i64
          %v = arith.select %yes, %el, %max : i64
          scf.yield %v : i64
        }
        %a2 = arith.minsi %acc, %d : i64
        scf.yield %a2 : i64
      }
      scf.yield %b : i64
    } else {
      scf.yield %max : i64
    }
    %ok = arith.cmpi slt, %best, %max : i64
    %st = arith.select %ok, %c2, %c3 : i64
    layout.store %best, %m, @aead_model::@spawn_ns : i64, !llvm.ptr
    %sp = layout.addr %m, @aead_model::@spawn_state : !llvm.ptr
    llvm.store %st, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Device: with an encrypt and a decrypt session of the all-zero key,
  // seal (in place) and open (sealed copy -> output) of 64 B and 16 KiB,
  // then one asynchronous batch of eight 64-byte seals for the issue
  // cost.  Buffer: message [0, 16400), sealed copy [16400, 32800), output
  // [32800, 49184), the key at 49200.
  func.func private @cal_dev(%m: !llvm.ptr, %kind: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %big = arith.constant 16384 : i64
    %bigt = arith.constant 16400 : i64
    %cap = arith.constant 49232 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = layout.addr %m, @aead_model::@dev_state[%kind] : !llvm.ptr
    %q = func.call @vcrypto_queues() : () -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    cf.cond_br %noq, ^off, ^svc
  ^svc:
    %sv = func.call @vcrypto_services() : () -> i64
    %aead = arith.andi %sv, %c8 : i64
    %algo = func.call @dev_algo(%kind) : (i64) -> i64
    %algos = func.call @vcrypto_aead_algos() : () -> i64
    %bit = arith.shli %c1, %algo : i64
    %has = arith.andi %algos, %bit : i64
    %s1 = arith.cmpi ne, %aead, %c0 : i64
    %s2 = arith.cmpi ne, %has, %c0 : i64
    %usable = arith.andi %s1, %s2 : i1
    cf.cond_br %usable, ^buf, ^off
  ^buf:
    %buf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nb, ^retry, ^session(%buf : !llvm.ptr)
  ^session(%b: !llvm.ptr):
    %key = llvm.getelementptr %b[49200] : (!llvm.ptr) -> !llvm.ptr, i8
    %is128 = arith.cmpi eq, %kind, %c0 : i64
    %klen = arith.select %is128, %c16, %c32 : i64
    %idp = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %idp2 = llvm.getelementptr %idp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %s = func.call @vcrypto_aead_session(%algo, %key, %klen, %c16, %c64, %c1, %idp) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %sok = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %sok, ^dsession(%b : !llvm.ptr), ^offbuf(%b : !llvm.ptr)
  ^dsession(%bd: !llvm.ptr):
    %sd = func.call @vcrypto_aead_session(%algo, %key, %klen, %c16, %c64, %c2, %idp2) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %sdok = arith.cmpi eq, %sd, %c0 : i64
    %sid0 = llvm.load %idp : !llvm.ptr -> i64
    cf.cond_br %sdok, ^measure(%bd : !llvm.ptr), ^offenc(%bd : !llvm.ptr)
  ^offenc(%be: !llvm.ptr):
    %d0 = func.call @vcrypto_session_destroy(%c3, %sid0) : (i64, i64) -> i64
    cf.br ^offbuf(%be : !llvm.ptr)
  ^measure(%b2: !llvm.ptr):
    %sid = llvm.load %idp : !llvm.ptr -> i64
    %did = llvm.load %idp2 : !llvm.ptr -> i64
    %sealed = llvm.getelementptr %b2[16400] : (!llvm.ptr) -> !llvm.ptr, i8
    %outp = llvm.getelementptr %b2[32800] : (!llvm.ptr) -> !llvm.ptr, i8
    %c64t = arith.constant 80 : i64
    %ts = func.call @time_dev(%sid, %algo, %c1, %b2, %c64, %b2, %c64t, %c2) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tl = func.call @time_dev(%sid, %algo, %c1, %b2, %big, %b2, %bigt, %c2) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // Sealed copies to open: 64 B, then 16 KiB (one run each).
    %e1 = func.call @time_dev(%sid, %algo, %c1, %outp, %c64, %sealed, %c64t, %c1) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %os = func.call @time_dev(%did, %algo, %c2, %sealed, %c64t, %outp, %c64, %c2) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @time_dev(%sid, %algo, %c1, %outp, %big, %sealed, %bigt, %c1) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ol = func.call @time_dev(%did, %algo, %c2, %sealed, %bigt, %outp, %big, %c2) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %t8 = func.call @time_dev8(%sid, %algo, %b2, %c2) : (i64, i64, !llvm.ptr, i64) -> i64
    %dd = func.call @vcrypto_session_destroy(%c3, %did) : (i64, i64) -> i64
    %d = func.call @vcrypto_session_destroy(%c3, %sid) : (i64, i64) -> i64
    %m0 = arith.minsi %ts, %tl : i64
    %m1 = arith.minsi %os, %ol : i64
    %m2 = arith.minsi %e1, %e2 : i64
    %m3 = arith.minsi %m0, %m1 : i64
    %m4 = arith.minsi %m2, %m3 : i64
    %m5 = arith.minsi %m4, %t8 : i64
    %err = arith.cmpi slt, %m5, %c0 : i64
    cf.cond_br %err, ^offbuf(%b2 : !llvm.ptr), ^store(%b2 : !llvm.ptr)
  ^store(%b3: !llvm.ptr):
    %ab:2 = func.call @fit(%ts, %tl, %c64, %big) : (i64, i64, i64, i64) -> (i64, i64)
    layout.store %ab#0, %m, @aead_model::@dev_a[%kind] : i64, !llvm.ptr
    layout.store %ab#1, %m, @aead_model::@dev_b[%kind] : i64, !llvm.ptr
    %ob:2 = func.call @fit(%os, %ol, %c64, %big) : (i64, i64, i64, i64) -> (i64, i64)
    %ok = arith.addi %kind, %c3 : i64
    layout.store %ob#0, %m, @aead_model::@dev_a[%ok] : i64, !llvm.ptr
    layout.store %ob#1, %m, @aead_model::@dev_b[%ok] : i64, !llvm.ptr
    // Seven requests more than one: issue = (t8 - t1) / 7.
    %more0 = arith.subi %t8, %ts : i64
    %more = arith.maxsi %more0, %c0 : i64
    %iss = arith.divui %more, %c7 : i64
    layout.store %iss, %m, @aead_model::@dev_issue[%kind] : i64, !llvm.ptr
    %nq = func.call @vqset_count(%q) : (!llvm.ptr) -> i64
    layout.store %nq, %m, @aead_model::@dev_queues : i64, !llvm.ptr
    %sess = arith.subi %t1, %t0 : i64
    layout.store %sess, %m, @aead_model::@dev_sess_ns : i64, !llvm.ptr
    llvm.call @free(%b3) : (!llvm.ptr) -> ()
    llvm.store %c2, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  ^offbuf(%b4: !llvm.ptr):
    llvm.call @free(%b4) : (!llvm.ptr) -> ()
    cf.br ^off
  ^off:
    llvm.store %c3, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  ^retry:
    llvm.store %c0, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Calibrates the paths of kind not calibrated yet (at most once each;
  // a batch meeting a calibration in progress elsewhere leaves that path
  // out).
  func.func private @calibrate(%m: !llvm.ptr, %kind: i64) {
    %cp = layout.addr %m, @aead_model::@cpu_state[%kind] : !llvm.ptr
    %c = func.call @claim(%cp) : (!llvm.ptr) -> i1
    scf.if %c {
      func.call @cal_cpu(%m, %kind) : (!llvm.ptr, i64) -> ()
    }
    %spp = layout.addr %m, @aead_model::@spawn_state : !llvm.ptr
    %s = func.call @claim(%spp) : (!llvm.ptr) -> i1
    scf.if %s {
      func.call @cal_spawn(%m) : (!llvm.ptr) -> ()
    }
    %dp = layout.addr %m, @aead_model::@dev_state[%kind] : !llvm.ptr
    %d = func.call @claim(%dp) : (!llvm.ptr) -> i1
    scf.if %d {
      func.call @cal_dev(%m, %kind) : (!llvm.ptr, i64) -> ()
    }
    return
  }
}
