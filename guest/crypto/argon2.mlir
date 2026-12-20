// Argon2id (RFC 9106; Biryukov, Dinu, Khovratovich, "Argon2: New
// Generation of Memory-Hard Functions for Password Hashing and Other
// Applications", IEEE EuroS&P 2016), version 0x13: the passphrase hash
// behind the object store's key-encryption key (store/crypt.mlir).
//
//   argon2id(out, T, pwd, plen, salt, slen, secret, klen, ad, alen, m, t,
//            p, par_min) -> 0 | -EINVAL | -ENOMEM
//       out = the T-byte tag of RFC 9106 §3.2 for password pwd, salt,
//       secret value K, associated data X, m KiB of memory, t passes and
//       p lanes.  -EINVAL (nothing written) unless 4 <= T, 8 <= slen,
//       1 <= p < 2^24, 8p <= m, 1 <= t and every length and m below 2^32;
//       -ENOMEM when the page allocator cannot supply the memory.  par_min
//       is the segment length (blocks) from which the lanes run in
//       parallel (@ARGON2_PAR_MIN; 0 always, -1 never); the tag does not
//       depend on it.
//
// Memory.  m' = 4p floor(m / 4p) blocks of 1 KiB, p lanes of q = m' / p
// blocks, each lane 4 segments (slices) of q / 4 blocks.  The blocks come
// from the page allocator (mm/phys.mlir) in chunks of 2048 blocks (one 2
// MiB buddy block, so no larger contiguous run is needed) named by a chunk
// table; block (lane, column) is block lane * q + column of the chunk
// sequence.  They are wiped and returned before argon2id returns.
//
// Parallelism (RFC 9106 §3.4 "the segments of the same slice can be
// computed in parallel"): a block references only blocks of its own lane
// computed before it, or blocks of other lanes in slices that are finished,
// so the p segments of one slice are independent.  The lanes are split
// into W = min(p, online CPUs) contiguous groups, one persistent worker
// each: the caller spawns W - 1 workers once into a fork/join group
// (work.group_spawn, sched/group.mlir), runs the first group itself and
// joins once at the end.  Between slices the workers meet at a barrier
// (a2_arrive): an arrival counter and a wait object per step, the last
// arriver signalling it; the others spin up to @ARGON2_SPIN_NS for the
// signal and then block on it.  The barriers rotate over three records:
// the last arriver of step k re-arms step k + 1's record, whose previous
// use (step k - 2) every worker left before it arrived at step k - 1.
// Spawning per slice instead (4 t fork/joins) paid a task start and,
// for an idle CPU, a vCPU wake-up per slice and worker.  All W workers
// start at once (lazy splitting, work.parallel_for, would keep half the
// lanes in the caller while the split-off half waits to be stolen, a 2x
// cap for 4 lanes).  The worker of lanes l computes their first two
// blocks from H0 in pass 0 slice 0.  The tag is the same for every
// schedule and CPU count: p is a parameter of the hash (stored with the
// volume), not the machine's CPU count.  Segments shorter than par_min
// blocks are filled lane after lane by the caller; @ARGON2_PAR_MIN
// (guest/layout/argon2.mlir) records the measured crossover.
//
// Compression G (RFC 9106 §3.5-3.6): R = X ^ Y, the BLAKE2b round P with
// the BlaMka multiply (a + b + 2 lo32(a) lo32(b)) over the 8 rows and then
// the 8 columns of R viewed as 8 x 8 128-bit registers, out = P(R) ^ R (^
// out in passes after the first, version 0x13).  P runs on 2-lane 64-bit
// vectors (SSE2, the baseline; the 32 x 32 -> 64 multiply is pmuludq), two
// independent G mixings per vector operation.  The data-independent
// addressing of the first half of pass 0 (Argon2id, RFC 9106 §3.4.1.1)
// draws 128 (J1, J2) pairs per G(0, G(0, Z || counter)).  H' (RFC 9106
// §3.3) chains BLAKE2b-512 (crypto/blake2b.mlir).
//
// Costs: O(t m) compressions (each 16 BLAKE2b rounds over 1 KiB) and
// O(t p) BLAKE2b calls; span O(t m / W) plus 4t barriers and one join; m
// KiB of pages, 24 W bytes of jobs, 192 bytes of barriers and 5 KiB of
// stack per worker.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @sched_online_count() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @wait_signalled(!llvm.ptr) -> i1
  func.func private @blake2b_init(!llvm.ptr, i64)
  func.func private @blake2b_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake2b_final(!llvm.ptr, !llvm.ptr)
  func.func private @blake2b(!llvm.ptr, i64, !llvm.ptr, i64)

  // BlaMka: x + y + 2 lo32(x) lo32(y), per 64-bit lane.
  func.func private @a2_bm(%x: vector<2xi64>, %y: vector<2xi64>) -> vector<2xi64> {
    %lo = arith.constant dense<4294967295> : vector<2xi64>
    %xl = arith.andi %x, %lo : vector<2xi64>
    %yl = arith.andi %y, %lo : vector<2xi64>
    %m = arith.muli %xl, %yl : vector<2xi64>
    %m2 = arith.addi %m, %m : vector<2xi64>
    %s = arith.addi %x, %y : vector<2xi64>
    %r = arith.addi %s, %m2 : vector<2xi64>
    return %r : vector<2xi64>
  }

  // GB (RFC 9106 §3.6) on two columns at once.
  func.func private @a2_gq(%a: vector<2xi64>, %b: vector<2xi64>, %c: vector<2xi64>, %d: vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) {
    %r32 = arith.constant dense<32> : vector<2xi64>
    %r24 = arith.constant dense<24> : vector<2xi64>
    %r16 = arith.constant dense<16> : vector<2xi64>
    %r63 = arith.constant dense<63> : vector<2xi64>
    %a1 = func.call @a2_bm(%a, %b) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %d0 = arith.xori %d, %a1 : vector<2xi64>
    %d1 = llvm.intr.fshr(%d0, %d0, %r32) : (vector<2xi64>, vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %c1 = func.call @a2_bm(%c, %d1) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %b0 = arith.xori %b, %c1 : vector<2xi64>
    %b1 = llvm.intr.fshr(%b0, %b0, %r24) : (vector<2xi64>, vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %a2 = func.call @a2_bm(%a1, %b1) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %d2 = arith.xori %d1, %a2 : vector<2xi64>
    %d3 = llvm.intr.fshr(%d2, %d2, %r16) : (vector<2xi64>, vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %c2 = func.call @a2_bm(%c1, %d3) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %b2 = arith.xori %b1, %c2 : vector<2xi64>
    %b3 = llvm.intr.fshr(%b2, %b2, %r63) : (vector<2xi64>, vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    return %a2, %b3, %c2, %d3 : vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>
  }

  // P (RFC 9106 §3.6) on the 16 words v0..v15 held as (v0 v1) (v2 v3) |
  // (v4 v5) (v6 v7) | (v8 v9) (v10 v11) | (v12 v13) (v14 v15): the column
  // step GB(v0, v4, v8, v12) .. GB(v3, v7, v11, v15), then the diagonal
  // step GB(v0, v5, v10, v15) .. GB(v3, v4, v9, v14) on lanes rotated by
  // 1, 2 and 3 words, rotated back.
  func.func private @a2_p(%a0: vector<2xi64>, %a1: vector<2xi64>, %b0: vector<2xi64>, %b1: vector<2xi64>, %c0: vector<2xi64>, %c1: vector<2xi64>, %d0: vector<2xi64>, %d1: vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) {
    %g1:4 = func.call @a2_gq(%a0, %b0, %c0, %d0) : (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>)
    %g2:4 = func.call @a2_gq(%a1, %b1, %c1, %d1) : (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>)
    %e0 = vector.shuffle %g1#1, %g2#1 [1, 2] : vector<2xi64>, vector<2xi64>
    %e1 = vector.shuffle %g2#1, %g1#1 [1, 2] : vector<2xi64>, vector<2xi64>
    %f0 = vector.shuffle %g2#3, %g1#3 [1, 2] : vector<2xi64>, vector<2xi64>
    %f1 = vector.shuffle %g1#3, %g2#3 [1, 2] : vector<2xi64>, vector<2xi64>
    %g3:4 = func.call @a2_gq(%g1#0, %e0, %g2#2, %f0) : (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>)
    %g4:4 = func.call @a2_gq(%g2#0, %e1, %g1#2, %f1) : (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>)
    %nb0 = vector.shuffle %g4#1, %g3#1 [1, 2] : vector<2xi64>, vector<2xi64>
    %nb1 = vector.shuffle %g3#1, %g4#1 [1, 2] : vector<2xi64>, vector<2xi64>
    %nd0 = vector.shuffle %g3#3, %g4#3 [1, 2] : vector<2xi64>, vector<2xi64>
    %nd1 = vector.shuffle %g4#3, %g3#3 [1, 2] : vector<2xi64>, vector<2xi64>
    return %g3#0, %g4#0, %nb0, %nb1, %g4#2, %g3#2, %nd0, %nd1 : vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>
  }

  // out = G(x, y), or out ^= G(x, y) when acc (passes after the first).
  // out may alias x or y; tmp is 2 KiB of 16-byte aligned scratch (R, Q).
  func.func private @a2_g(%out: !llvm.ptr, %x: !llvm.ptr, %y: !llvm.ptr, %acc: i1, %tmp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %rk0 = arith.constant 0 : i64
    %rk1 = arith.constant 16 : i64
    %rk2 = arith.constant 32 : i64
    %rk3 = arith.constant 48 : i64
    %rk4 = arith.constant 64 : i64
    %rk5 = arith.constant 80 : i64
    %rk6 = arith.constant 96 : i64
    %rk7 = arith.constant 112 : i64
    %ck0 = arith.constant 0 : i64
    %ck1 = arith.constant 128 : i64
    %ck2 = arith.constant 256 : i64
    %ck3 = arith.constant 384 : i64
    %ck4 = arith.constant 512 : i64
    %ck5 = arith.constant 640 : i64
    %ck6 = arith.constant 768 : i64
    %ck7 = arith.constant 896 : i64
    %rb = llvm.getelementptr %tmp[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    scf.for %k = %c0 to %c64 step %c1 : i64 {
      %o = arith.muli %k, %c16 : i64
      %xp = llvm.getelementptr %x[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %yp = llvm.getelementptr %y[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xv = llvm.load %xp {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %yv = llvm.load %yp {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %r = arith.xori %xv, %yv : vector<2xi64>
      %rp = llvm.getelementptr %rb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %qp = llvm.getelementptr %tmp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %r, %rp {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %r, %qp {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
    }
    // Rows: registers 8i .. 8i + 7 (bytes 128 i + 16 j).
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %rbase = arith.muli %i, %c128 : i64
      %ro0 = arith.addi %rbase, %rk0 : i64
      %rp0 = llvm.getelementptr %tmp[%ro0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv0 = llvm.load %rp0 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %ro1 = arith.addi %rbase, %rk1 : i64
      %rp1 = llvm.getelementptr %tmp[%ro1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv1 = llvm.load %rp1 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %ro2 = arith.addi %rbase, %rk2 : i64
      %rp2 = llvm.getelementptr %tmp[%ro2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv2 = llvm.load %rp2 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %ro3 = arith.addi %rbase, %rk3 : i64
      %rp3 = llvm.getelementptr %tmp[%ro3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv3 = llvm.load %rp3 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %ro4 = arith.addi %rbase, %rk4 : i64
      %rp4 = llvm.getelementptr %tmp[%ro4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv4 = llvm.load %rp4 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %ro5 = arith.addi %rbase, %rk5 : i64
      %rp5 = llvm.getelementptr %tmp[%ro5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv5 = llvm.load %rp5 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %ro6 = arith.addi %rbase, %rk6 : i64
      %rp6 = llvm.getelementptr %tmp[%ro6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv6 = llvm.load %rp6 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %ro7 = arith.addi %rbase, %rk7 : i64
      %rp7 = llvm.getelementptr %tmp[%ro7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rv7 = llvm.load %rp7 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %rr:8 = func.call @a2_p(%rv0, %rv1, %rv2, %rv3, %rv4, %rv5, %rv6, %rv7) : (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>)
      llvm.store %rr#0, %rp0 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %rr#1, %rp1 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %rr#2, %rp2 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %rr#3, %rp3 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %rr#4, %rp4 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %rr#5, %rp5 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %rr#6, %rp6 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %rr#7, %rp7 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
    }
    // Columns: registers i, i + 8, .., i + 56 (bytes 16 i + 128 j).
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %cbase = arith.muli %i, %c16 : i64
      %co0 = arith.addi %cbase, %ck0 : i64
      %cp0 = llvm.getelementptr %tmp[%co0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0 = llvm.load %cp0 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %co1 = arith.addi %cbase, %ck1 : i64
      %cp1 = llvm.getelementptr %tmp[%co1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1 = llvm.load %cp1 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %co2 = arith.addi %cbase, %ck2 : i64
      %cp2 = llvm.getelementptr %tmp[%co2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv2 = llvm.load %cp2 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %co3 = arith.addi %cbase, %ck3 : i64
      %cp3 = llvm.getelementptr %tmp[%co3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv3 = llvm.load %cp3 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %co4 = arith.addi %cbase, %ck4 : i64
      %cp4 = llvm.getelementptr %tmp[%co4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv4 = llvm.load %cp4 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %co5 = arith.addi %cbase, %ck5 : i64
      %cp5 = llvm.getelementptr %tmp[%co5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv5 = llvm.load %cp5 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %co6 = arith.addi %cbase, %ck6 : i64
      %cp6 = llvm.getelementptr %tmp[%co6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv6 = llvm.load %cp6 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %co7 = arith.addi %cbase, %ck7 : i64
      %cp7 = llvm.getelementptr %tmp[%co7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv7 = llvm.load %cp7 {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %cr:8 = func.call @a2_p(%cv0, %cv1, %cv2, %cv3, %cv4, %cv5, %cv6, %cv7) : (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>)
      llvm.store %cr#0, %cp0 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %cr#1, %cp1 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %cr#2, %cp2 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %cr#3, %cp3 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %cr#4, %cp4 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %cr#5, %cp5 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %cr#6, %cp6 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
      llvm.store %cr#7, %cp7 {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
    }
    scf.for %k = %c0 to %c64 step %c1 : i64 {
      %o = arith.muli %k, %c16 : i64
      %qp = llvm.getelementptr %tmp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rp = llvm.getelementptr %rb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %qv = llvm.load %qp {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %rv = llvm.load %rp {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %v = arith.xori %qv, %rv : vector<2xi64>
      %w = scf.if %acc -> (vector<2xi64>) {
        %ov = llvm.load %op {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
        %x2 = arith.xori %v, %ov : vector<2xi64>
        scf.yield %x2 : vector<2xi64>
      } else {
        scf.yield %v : vector<2xi64>
      }
      llvm.store %w, %op {alignment = 16 : i64} : vector<2xi64>, !llvm.ptr
    }
    return
  }

  // H'^T(a) (RFC 9106 §3.3) into out (T >= 1 bytes).
  func.func private @a2_hprime(%out: !llvm.ptr, %T: i64, %a: !llvm.ptr, %alen: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %csz = layout.size @blake2b_ctx
    %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lt = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %v = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t32 = arith.trunci %T : i64 to i32
    llvm.store %t32, %lt {alignment = 4 : i64} : i32, !llvm.ptr
    %short = arith.cmpi ule, %T, %c64 : i64
    %first = arith.select %short, %T, %c64 : i64
    func.call @blake2b_init(%ctx, %first) : (!llvm.ptr, i64) -> ()
    func.call @blake2b_update(%ctx, %lt, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake2b_update(%ctx, %a, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.if %short {
      func.call @blake2b_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      // V1 = H^64(LE32(T) || a), V(i+1) = H^64(Vi); out = the first 32
      // bytes of V1 .. Vr, then V(r+1) = H^(T-32r)(Vr), r = ceil(T/32) - 2.
      func.call @blake2b_final(%ctx, %v) : (!llvm.ptr, !llvm.ptr) -> ()
      %m0 = llvm.call @memcpy(%out, %v, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t31 = arith.addi %T, %c31 : i64
      %nb = arith.shrui %t31, %c5 : i64
      %r = arith.subi %nb, %c2 : i64
      scf.for %i = %c1 to %r step %c1 : i64 {
        func.call @blake2b(%v, %c64, %v, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %o = arith.muli %i, %c32 : i64
        %d = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m1 = llvm.call @memcpy(%d, %v, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %ro = arith.muli %r, %c32 : i64
      %last = arith.subi %T, %ro : i64
      %d = llvm.getelementptr %out[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blake2b(%d, %last, %v, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%v, %c64) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Address of block (lane, col): block lane * q + col of the chunks.
  func.func private @a2_blk(%run: !llvm.ptr, %lane: i64, %col: i64) -> !llvm.ptr {
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c2047 = arith.constant 2047 : i64
    %q = layout.load %run, @a2_run::@q : !llvm.ptr -> i64
    %tab = layout.load %run, @a2_run::@tab : !llvm.ptr -> !llvm.ptr
    %lq = arith.muli %lane, %q : i64
    %idx = arith.addi %lq, %col : i64
    %c = arith.shrui %idx, %c11 : i64
    %cp = llvm.getelementptr %tab[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %chunk = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %w = arith.andi %idx, %c2047 : i64
    %o = arith.shli %w, %c10 : i64
    %b = llvm.getelementptr %chunk[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %b : !llvm.ptr
  }

  // B[l][0] = H'^1024(H0 || LE32(0) || LE32(l)), B[l][1] likewise with 1
  // (RFC 9106 §3.2 steps 3-4).
  func.func private @a2_lane_init(%run: !llvm.ptr, %l: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %c1024 = arith.constant 1024 : i64
    %buf = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %h0 = layout.addr %run, @a2_run::@h0 : !llvm.ptr
    %m = llvm.call @memcpy(%buf, %h0, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %jp = llvm.getelementptr %buf[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %buf[68] : (!llvm.ptr) -> !llvm.ptr, i8
    %l32 = arith.trunci %l : i64 to i32
    llvm.store %l32, %lp {alignment = 4 : i64} : i32, !llvm.ptr
    %z32 = arith.constant 0 : i32
    %o32 = arith.constant 1 : i32
    llvm.store %z32, %jp {alignment = 4 : i64} : i32, !llvm.ptr
    %b0 = func.call @a2_blk(%run, %l, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    func.call @a2_hprime(%b0, %c1024, %buf, %c72) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    llvm.store %o32, %jp {alignment = 4 : i64} : i32, !llvm.ptr
    %b1 = func.call @a2_blk(%run, %l, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    func.call @a2_hprime(%b1, %c1024, %buf, %c72) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%buf, %c72) : (!llvm.ptr, i64) -> ()
    return
  }

  // Next address block: counter (input word 6) + 1, addr = G(0, G(0,
  // input)) (RFC 9106 §3.4.1.1).  zero and inp are consecutive 1 KiB
  // blocks.
  func.func private @a2_next_addr(%zero: !llvm.ptr, %addr: !llvm.ptr, %tmp: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %inp = llvm.getelementptr %zero[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    %cp = llvm.getelementptr %inp[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %cp : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %cp : i64, !llvm.ptr
    func.call @a2_g(%addr, %zero, %inp, %false, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1, !llvm.ptr) -> ()
    func.call @a2_g(%addr, %zero, %addr, %false, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1, !llvm.ptr) -> ()
    return
  }

  // Fills segment (pass r, lane l, slice s) (RFC 9106 §3.2 steps 5-6,
  // §3.4): reference lane and index from J1, J2 (the address blocks in the
  // data-independent half of pass 0, else the first word of the previous
  // block), then B[l][j] = G(B[l][j-1], ref) (^ B[l][j] after pass 0).
  func.func private @a2_segment(%run: !llvm.ptr, %r: i64, %l: i64, %s: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c127 = arith.constant 127 : i64
    %c2048 = arith.constant 2048 : i64
    %c3072 = arith.constant 3072 : i64
    %lo32 = arith.constant 4294967295 : i64
    %z8 = arith.constant 0 : i8
    %q = layout.load %run, @a2_run::@q : !llvm.ptr -> i64
    %seg = layout.load %run, @a2_run::@seg : !llvm.ptr -> i64
    %mp = layout.load %run, @a2_run::@mp : !llvm.ptr -> i64
    %t = layout.load %run, @a2_run::@t : !llvm.ptr -> i64
    %p = layout.load %run, @a2_run::@p : !llvm.ptr -> i64
    %tmp = llvm.alloca %c2048 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    // zero block, input block, address block.
    %zia = llvm.alloca %c3072 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %inp = llvm.getelementptr %zia[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    %addr = llvm.getelementptr %zia[2048] : (!llvm.ptr) -> !llvm.ptr, i8
    %r0 = arith.cmpi eq, %r, %c0 : i64
    %s0 = arith.cmpi eq, %s, %c0 : i64
    %slow = arith.cmpi ult, %s, %c2 : i64
    %first = arith.andi %r0, %s0 : i1
    %di = arith.andi %r0, %slow : i1
    %acc = arith.cmpi ne, %r, %c0 : i64
    scf.if %first {
      func.call @a2_lane_init(%run, %l) : (!llvm.ptr, i64) -> ()
    }
    scf.if %di {
      %m = llvm.call @memset(%zia, %z8, %c2048) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %w1 = llvm.getelementptr %inp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %w2 = llvm.getelementptr %inp[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %w3 = llvm.getelementptr %inp[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %w4 = llvm.getelementptr %inp[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %w5 = llvm.getelementptr %inp[5] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %r, %inp : i64, !llvm.ptr
      llvm.store %l, %w1 : i64, !llvm.ptr
      llvm.store %s, %w2 : i64, !llvm.ptr
      llvm.store %mp, %w3 : i64, !llvm.ptr
      llvm.store %t, %w4 : i64, !llvm.ptr
      llvm.store %c2, %w5 : i64, !llvm.ptr
      scf.if %first {
        func.call @a2_next_addr(%zia, %addr, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
    }
    %start = arith.select %first, %c2, %c0 : i64
    %sseg = arith.muli %s, %seg : i64
    %qms = arith.subi %q, %seg : i64
    // Reference area base: the finished slices (pass 0: s segments; later
    // passes: the other three slices, q - seg blocks).
    %bas = arith.select %r0, %sseg, %qms : i64
    // First block of the area: 0 in pass 0, else the next slice's start.
    %s3 = arith.cmpi eq, %s, %c3 : i64
    %s1 = arith.addi %s, %c1 : i64
    %nxt = arith.muli %s1, %seg : i64
    %st0 = arith.select %s3, %c0, %nxt : i64
    %st = arith.select %r0, %c0, %st0 : i64
    %qm1 = arith.subi %q, %c1 : i64
    scf.for %i = %start to %seg step %c1 : i64 {
      %col = arith.addi %sseg, %i : i64
      %col0 = arith.cmpi eq, %col, %c0 : i64
      %colm1 = arith.subi %col, %c1 : i64
      %pcol = arith.select %col0, %qm1, %colm1 : i64
      %cur = func.call @a2_blk(%run, %l, %col) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %prev = func.call @a2_blk(%run, %l, %pcol) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %pr = scf.if %di -> (i64) {
        %im = arith.andi %i, %c127 : i64
        %fresh = arith.cmpi eq, %im, %c0 : i64
        scf.if %fresh {
          func.call @a2_next_addr(%zia, %addr, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        }
        %ap = llvm.getelementptr %addr[%im] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %ap : !llvm.ptr -> i64
        scf.yield %a : i64
      } else {
        %a = llvm.load %prev : !llvm.ptr -> i64
        scf.yield %a : i64
      }
      %j1 = arith.andi %pr, %lo32 : i64
      %j2 = arith.shrui %pr, %c32 : i64
      %rl0 = arith.remui %j2, %p : i64
      %rl = arith.select %first, %l, %rl0 : i64
      %same = arith.cmpi eq, %rl, %l : i64
      // Own lane: every finished block but the previous; other lanes: the
      // finished slices, less their last block when this is the first
      // block of the segment (RFC 9106 §3.4.2).
      %bi = arith.addi %bas, %i : i64
      %a_same = arith.subi %bi, %c1 : i64
      %i0 = arith.cmpi eq, %i, %c0 : i64
      %dec = arith.extui %i0 : i1 to i64
      %a_other = arith.subi %bas, %dec : i64
      %area = arith.select %same, %a_same, %a_other : i64
      %x0 = arith.muli %j1, %j1 : i64
      %x = arith.shrui %x0, %c32 : i64
      %y0 = arith.muli %area, %x : i64
      %y = arith.shrui %y0, %c32 : i64
      %am1 = arith.subi %area, %c1 : i64
      %rel = arith.subi %am1, %y : i64
      %pos = arith.addi %st, %rel : i64
      %rcol = arith.remui %pos, %q : i64
      %ref = func.call @a2_blk(%run, %rl, %rcol) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      func.call @a2_g(%cur, %prev, %ref, %acc, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1, !llvm.ptr) -> ()
    }
    llvm.call @ct_wipe(%tmp, %c2048) : (!llvm.ptr, i64) -> ()
    return
  }

  // Slice worker (task entry): lanes [lo, hi) of the run's current slice.
  // Barrier after step k: the last of the W workers to arrive re-arms
  // step k + 1's record and signals step k's; the others spin for the
  // signal up to @ARGON2_SPIN_NS, then block on it.
  func.func private @a2_arrive(%run: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %nw = layout.load %run, @a2_run::@nw : !llvm.ptr -> i64
    %bars = layout.load %run, @a2_run::@bar : !llvm.ptr -> !llvm.ptr
    %bsz = layout.size @a2_bar
    %i = arith.remui %k, %c3 : i64
    %io = arith.muli %i, %bsz : i64
    %b = llvm.getelementptr %bars[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %obj = layout.addr %b, @a2_bar::@obj : !llvm.ptr
    %cp = layout.addr %b, @a2_bar::@count : !llvm.ptr
    %old = llvm.atomicrmw add %cp, %c1 acq_rel : !llvm.ptr, i64
    %n = arith.addi %old, %c1 : i64
    %last = arith.cmpi eq, %n, %nw : i64
    scf.if %last {
      %k1 = arith.addi %k, %c1 : i64
      %j = arith.remui %k1, %c3 : i64
      %jo = arith.muli %j, %bsz : i64
      %nb = llvm.getelementptr %bars[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %c0, %nb, @a2_bar::@count atomic release : i64, !llvm.ptr
      %nobj = layout.addr %nb, @a2_bar::@obj : !llvm.ptr
      llvm.call @wait_reset(%nobj) : (!llvm.ptr) -> ()
      work.wake %obj, %c0
    } else {
      %spin = layout.constant @ARGON2_SPIN_NS
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %t0, %spin : i64
      %done = scf.while : () -> i1 {
        %sig = llvm.call @wait_signalled(%obj) : (!llvm.ptr) -> i1
        %now = llvm.call @monotonic_ns() : () -> i64
        %left = arith.cmpi slt, %now, %end : i64
        %nsig = arith.xori %sig, %left : i1
        %more = arith.andi %nsig, %left : i1
        scf.condition(%more) %sig : i1
      } do {
      ^bb0(%sig: i1):
        native.pause
        scf.yield
      }
      scf.if %done {
      } else {
        %v = work.wait %obj
      }
    }
    return
  }

  // One worker: lanes [lo, hi) of every slice of every pass, meeting the
  // other workers at the barrier after each slice but the last (the
  // caller's join ends the run).  With one worker there is no barrier.
  func.func private @a2_worker(%job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %run = layout.load %job, @a2_job::@run : !llvm.ptr -> !llvm.ptr
    %lo = layout.load %job, @a2_job::@lo : !llvm.ptr -> i64
    %hi = layout.load %job, @a2_job::@hi : !llvm.ptr -> i64
    %t = layout.load %run, @a2_run::@t : !llvm.ptr -> i64
    %nw = layout.load %run, @a2_run::@nw : !llvm.ptr -> i64
    %par = arith.cmpi ugt, %nw, %c1 : i64
    %steps = arith.shli %t, %c2 : i64
    %lastk = arith.subi %steps, %c1 : i64
    scf.for %k = %c0 to %steps step %c1 : i64 {
      %r = arith.shrui %k, %c2 : i64
      %s = arith.andi %k, %c3 : i64
      scf.for %l = %lo to %hi step %c1 : i64 {
        func.call @a2_segment(%run, %r, %l, %s) : (!llvm.ptr, i64, i64, i64) -> ()
      }
      %inner = arith.cmpi ult, %k, %lastk : i64
      %bar = arith.andi %par, %inner : i1
      scf.if %bar {
        func.call @a2_arrive(%run, %k) : (!llvm.ptr, i64) -> ()
      }
    }
    return %c0 : i64
  }

  // Bytes of chunk c (2048 blocks, the last one m' mod 2048 when nonzero).
  func.func private @a2_chunk_bytes(%mp: i64, %c: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c2048 = arith.constant 2048 : i64
    %b0 = arith.shli %c, %c11 : i64
    %left = arith.subi %mp, %b0 : i64
    %n = arith.minui %left, %c2048 : i64
    %b = arith.shli %n, %c10 : i64
    return %b : i64
  }

  // Wipes the chunks (in parallel when par) and returns them and the table
  // to the allocators; null entries (a failed allocation) are skipped.
  func.func private @a2_release(%tab: !llvm.ptr, %nch: i64, %mp: i64, %par: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    scf.if %par {
      work.parallel_for %c0 to %nch grain %c1 {
      ^bb0(%c: i64):
        %cp = llvm.getelementptr %tab[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %chunk = llvm.load %cp : !llvm.ptr -> !llvm.ptr
        %n = func.call @a2_chunk_bytes(%mp, %c) : (i64, i64) -> i64
        llvm.call @ct_wipe(%chunk, %n) : (!llvm.ptr, i64) -> ()
        work.parallel_yield
      }
    } else {
      scf.for %c = %c0 to %nch step %c1 : i64 {
        %cp = llvm.getelementptr %tab[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %chunk = llvm.load %cp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %chunk, %null : !llvm.ptr
        scf.if %has {
          %n = func.call @a2_chunk_bytes(%mp, %c) : (i64, i64) -> i64
          llvm.call @ct_wipe(%chunk, %n) : (!llvm.ptr, i64) -> ()
        }
      }
    }
    scf.for %c = %c0 to %nch step %c1 : i64 {
      %cp = llvm.getelementptr %tab[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %chunk = llvm.load %cp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %chunk, %null : !llvm.ptr
      scf.if %has {
        llvm.call @phys_free(%chunk) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%tab) : (!llvm.ptr) -> ()
    return
  }

  // Absorbs LE32(n) || p[0..n) into the H0 hash.
  func.func private @a2_absorb(%ctx: !llvm.ptr, %w: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c4 = arith.constant 4 : i64
    %n32 = arith.trunci %n : i64 to i32
    llvm.store %n32, %w {alignment = 4 : i64} : i32, !llvm.ptr
    func.call @blake2b_update(%ctx, %w, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake2b_update(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @argon2id(%out: !llvm.ptr, %T: i64, %pwd: !llvm.ptr, %plen: i64, %salt: !llvm.ptr, %slen: i64, %key: !llvm.ptr, %klen: i64, %ad: !llvm.ptr, %alen: i64, %m: i64, %t: i64, %p: i64, %par_min: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c127 = arith.constant 127 : i64
    %c1024 = arith.constant 1024 : i64
    %c2047 = arith.constant 2047 : i64
    %c4095 = arith.constant 4095 : i64
    %u32 = arith.constant 4294967295 : i64
    %pmax = arith.constant 16777215 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p8 = arith.muli %p, %c8 : i64
    %b0 = arith.cmpi ult, %T, %c4 : i64
    %b1 = arith.cmpi ugt, %T, %u32 : i64
    %b2 = arith.cmpi eq, %p, %c0 : i64
    %b3 = arith.cmpi ugt, %p, %pmax : i64
    %b4 = arith.cmpi ult, %m, %p8 : i64
    %b5 = arith.cmpi ugt, %m, %u32 : i64
    %b6 = arith.cmpi eq, %t, %c0 : i64
    %b7 = arith.cmpi ugt, %t, %u32 : i64
    %b8 = arith.cmpi ult, %slen, %c8 : i64
    %b9 = arith.cmpi ugt, %slen, %u32 : i64
    %b10 = arith.cmpi ugt, %plen, %u32 : i64
    %b11 = arith.cmpi ugt, %klen, %u32 : i64
    %b12 = arith.cmpi ugt, %alen, %u32 : i64
    %o0 = arith.ori %b0, %b1 : i1
    %o1 = arith.ori %o0, %b2 : i1
    %o2 = arith.ori %o1, %b3 : i1
    %o3 = arith.ori %o2, %b4 : i1
    %o4 = arith.ori %o3, %b5 : i1
    %o5 = arith.ori %o4, %b6 : i1
    %o6 = arith.ori %o5, %b7 : i1
    %o7 = arith.ori %o6, %b8 : i1
    %o8 = arith.ori %o7, %b9 : i1
    %o9 = arith.ori %o8, %b10 : i1
    %o10 = arith.ori %o9, %b11 : i1
    %bad = arith.ori %o10, %b12 : i1
    %res = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %p4 = arith.muli %p, %c4 : i64
      %m4 = arith.divui %m, %p4 : i64
      %mp = arith.muli %m4, %p4 : i64
      %q = arith.divui %mp, %p : i64
      %seg = arith.divui %q, %c4 : i64
      %rsz = layout.size @a2_run
      %run = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %q, %run, @a2_run::@q : i64, !llvm.ptr
      layout.store %seg, %run, @a2_run::@seg : i64, !llvm.ptr
      layout.store %mp, %run, @a2_run::@mp : i64, !llvm.ptr
      layout.store %t, %run, @a2_run::@t : i64, !llvm.ptr
      layout.store %p, %run, @a2_run::@p : i64, !llvm.ptr
      // H0 = H^64(LE32(p) || LE32(T) || LE32(m) || LE32(t) || LE32(v) ||
      // LE32(y = 2) || LE32(|P|) || P || LE32(|S|) || S || LE32(|K|) || K
      // || LE32(|X|) || X).
      %csz = layout.size @blake2b_ctx
      %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %hdr = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %ver = layout.constant @ARGON2_VERSION
      %fields = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %f1 = llvm.getelementptr %fields[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %f2 = llvm.getelementptr %fields[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %f3 = llvm.getelementptr %fields[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %f4 = llvm.getelementptr %fields[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %f5 = llvm.getelementptr %fields[5] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %p, %fields : i64, !llvm.ptr
      llvm.store %T, %f1 : i64, !llvm.ptr
      llvm.store %m, %f2 : i64, !llvm.ptr
      llvm.store %t, %f3 : i64, !llvm.ptr
      llvm.store %ver, %f4 : i64, !llvm.ptr
      llvm.store %c2, %f5 : i64, !llvm.ptr
      %c6 = arith.constant 6 : i64
      scf.for %k = %c0 to %c6 step %c1 : i64 {
        %fp = llvm.getelementptr %fields[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %fp : !llvm.ptr -> i64
        %v32 = arith.trunci %v : i64 to i32
        %hp = llvm.getelementptr %hdr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %hp {alignment = 4 : i64} : i32, !llvm.ptr
      }
      %c24 = arith.constant 24 : i64
      func.call @blake2b_init(%ctx, %c64) : (!llvm.ptr, i64) -> ()
      func.call @blake2b_update(%ctx, %hdr, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @a2_absorb(%ctx, %hdr, %pwd, %plen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @a2_absorb(%ctx, %hdr, %salt, %slen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @a2_absorb(%ctx, %hdr, %key, %klen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @a2_absorb(%ctx, %hdr, %ad, %alen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %h0 = layout.addr %run, @a2_run::@h0 : !llvm.ptr
      func.call @blake2b_final(%ctx, %h0) : (!llvm.ptr, !llvm.ptr) -> ()
      // Memory: ceil(m' / 2048) chunks from the page allocator.
      %mpc = arith.addi %mp, %c2047 : i64
      %nch = arith.shrui %mpc, %c11 : i64
      %tb = arith.muli %nch, %c8 : i64
      %tab = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
      %tok = llvm.icmp "ne" %tab, %null : !llvm.ptr
      %np = work.percpu_ref @percpu::@node
      %node = llvm.load %np : !llvm.ptr -> i64
      %got = scf.if %tok -> (i1) {
        %all = scf.for %c = %c0 to %nch step %c1 iter_args(%ok = %tok) -> (i1) : i64 {
          %ok2 = scf.if %ok -> (i1) {
            %n = func.call @a2_chunk_bytes(%mp, %c) : (i64, i64) -> i64
            // Smallest order with 2^order pages >= n.
            %n1 = arith.addi %n, %c4095 : i64
            %pg = arith.shrui %n1, %c12 : i64
            %pm = arith.subi %pg, %c1 : i64
            %lz = math.ctlz %pm : i64
            %ord = arith.subi %c64, %lz : i64
            %b = llvm.call @phys_alloc(%ord, %node) : (i64, i64) -> !llvm.ptr
            %cp = llvm.getelementptr %tab[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %b, %cp : !llvm.ptr, !llvm.ptr
            %bok = llvm.icmp "ne" %b, %null : !llvm.ptr
            scf.yield %bok : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.yield %ok2 : i1
        }
        scf.yield %all : i1
      } else {
        scf.yield %tok : i1
      }
      // Workers: W = min(p, online CPUs) lane groups, one when the
      // segments are below the cutoff; group w holds lanes [w p / W,
      // (w + 1) p / W).
      %ncpu = llvm.call @sched_online_count() : () -> i64
      %wmax = arith.minui %p, %ncpu : i64
      %long = arith.cmpi uge, %seg, %par_min : i64
      %nw = arith.select %long, %wmax, %c1 : i64
      %jsz = layout.size @a2_job
      %jb = arith.muli %nw, %jsz : i64
      %jobs = llvm.call @alloc_zeroed(%jb) : (i64) -> !llvm.ptr
      %jok = llvm.icmp "ne" %jobs, %null : !llvm.ptr
      %ready = arith.andi %got, %jok : i1
      %r = scf.if %ready -> (i64) {
        layout.store %tab, %run, @a2_run::@tab : !llvm.ptr, !llvm.ptr
        scf.for %w = %c0 to %nw step %c1 : i64 {
          %jo = arith.muli %w, %jsz : i64
          %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %wp = arith.muli %w, %p : i64
          %lo = arith.divui %wp, %nw : i64
          %w1 = arith.addi %w, %c1 : i64
          %w1p = arith.muli %w1, %p : i64
          %hi = arith.divui %w1p, %nw : i64
          layout.store %run, %j, @a2_job::@run : !llvm.ptr, !llvm.ptr
          layout.store %lo, %j, @a2_job::@lo : i64, !llvm.ptr
          layout.store %hi, %j, @a2_job::@hi : i64, !llvm.ptr
        }
        layout.store %nw, %run, @a2_run::@nw : i64, !llvm.ptr
        %par = arith.cmpi ugt, %nw, %c1 : i64
        scf.if %par {
          %bsz = layout.size @a2_bar
          %bb = arith.muli %bsz, %c3 : i64
          %bars = llvm.alloca %bb x i8 {alignment = 64 : i64} : (i64) -> !llvm.ptr
          %z8 = arith.constant 0 : i8
          %ms = llvm.call @memset(%bars, %z8, %bb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          scf.for %i = %c0 to %c3 step %c1 : i64 {
            %io = arith.muli %i, %bsz : i64
            %b = llvm.getelementptr %bars[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %o = layout.addr %b, @a2_bar::@obj : !llvm.ptr
            llvm.call @wait_init(%o) : (!llvm.ptr) -> ()
          }
          layout.store %bars, %run, @a2_run::@bar : !llvm.ptr, !llvm.ptr
          %g = work.group_new
          scf.for %w = %c1 to %nw step %c1 : i64 {
            %jo = arith.muli %w, %jsz : i64
            %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            work.group_spawn %g, @a2_worker(%j) io
          }
          %y = func.call @a2_worker(%jobs) : (!llvm.ptr) -> i64
          work.group_wait %g
        } else {
          %y = func.call @a2_worker(%jobs) : (!llvm.ptr) -> i64
        }
        // C = XOR of every lane's last block; tag = H'^T(C).
        %cb = llvm.alloca %c1024 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %qm1 = arith.subi %q, %c1 : i64
        %last0 = func.call @a2_blk(%run, %c0, %qm1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %mc = llvm.call @memcpy(%cb, %last0, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.for %l = %c1 to %p step %c1 : i64 {
          %lb = func.call @a2_blk(%run, %l, %qm1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %c128 = arith.constant 128 : i64
          scf.for %k = %c0 to %c128 step %c1 : i64 {
            %sp = llvm.getelementptr %lb[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %dp = llvm.getelementptr %cb[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %sv = llvm.load %sp : !llvm.ptr -> i64
            %dv = llvm.load %dp : !llvm.ptr -> i64
            %x = arith.xori %sv, %dv : i64
            llvm.store %x, %dp : i64, !llvm.ptr
          }
        }
        func.call @a2_hprime(%out, %T, %cb, %c1024) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        llvm.call @ct_wipe(%cb, %c1024) : (!llvm.ptr, i64) -> ()
        func.call @a2_release(%tab, %nch, %mp, %par) : (!llvm.ptr, i64, i64, i1) -> ()
        scf.yield %c0 : i64
      } else {
        scf.if %tok {
          %f = arith.constant false
          func.call @a2_release(%tab, %nch, %mp, %f) : (!llvm.ptr, i64, i64, i1) -> ()
        }
        scf.yield %enomem : i64
      }
      scf.if %jok {
        llvm.call @free(%jobs) : (!llvm.ptr) -> ()
      }
      llvm.call @ct_wipe(%h0, %c64) : (!llvm.ptr, i64) -> ()
      scf.yield %r : i64
    }
    return %res : i64
  }
}
