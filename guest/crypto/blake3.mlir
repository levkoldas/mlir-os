// BLAKE3 (O'Connor, Aumasson, Neves, Wilcox-O'Hearn, "BLAKE3: one function,
// fast everywhere", 2020; structure follows the reference implementation
// reference_impl/reference_impl.rs in github.com/BLAKE3-team/BLAKE3).
// Hash, key derivation and extendable output.
//
// Input is split into 1 KiB chunks (16 blocks of 64 bytes, chained through
// the compression function); chunk chaining values are merged into a binary
// tree with a stack of at most 54 subtree CVs (2^54 chunks = 2^64 bytes):
// after chunk k completes, one parent is merged per trailing zero bit of
// k+1.  The root node is compressed with ROOT and its output counter
// incremented per 64-byte output block (XOF).
//
// Tree parallelism (BLAKE3 paper §5.2-5.3; the reference "hash_many" /
// "compress_subtree_wide" structure): when an update starts at a chunk
// boundary with more than two chunks of input left, the largest
// power-of-two run of 2^k whole chunks that is aligned to the chunk counter
// and leaves at least one byte (so it is never the root) is hashed as one
// subtree and its CV pushed at level k (one parent per trailing zero bit of
// (counter + 2^k) >> k).  Inside a subtree, chunks are hashed in SIMD lanes
// (chunks8: eight chunks in 256-bit registers when the CPU has AVX2,
// core/cpufeat.mlir; chunks4: four in the baseline 128-bit registers), each
// lane one chunk with its message words transposed from the eight inputs;
// subtrees of more than B3_LEAF_MAX = 64 chunks split in halves.  A top
// subtree of at least B3_PAR_MIN = 256 chunks (256 KiB) is hashed as a
// tree of tasks: at every split of 128 chunks or more the left half
// becomes a stealable batch task (work.spawn) and the right half is hashed
// by the caller, joined before their parent, but only where the caller
// may block and has a parallel width of at least 2 at that moment
// (sched_parallel_ok, sched/width.mlir: a task with interrupts and
// preemption enabled, an idle or searching CPU to take the half, host
// steal below 20 %); everywhere else both halves run on the calling CPU.
// blake3_digest_seq never forks: algo.hash blake3 in a continuation runs it
// inline below B3_PAR_MIN KiB and blake3_digest as a group child above it
// (ring0-expand-work), since a continuation must not block its executor on
// a join; blake3_digest takes it for inputs of at most
// B3_PAR_MIN KiB, which hold no top subtree of B3_PAR_MIN chunks.  Small
// inputs stay on the sequential path with no task or lane setup.  Time
// O(n + outlen) work, O(n / P + log n) span over P CPUs; space O(1) per
// hasher plus a 2 KiB CV buffer per subtree leaf group and one job record
// per task.
//
// B3_PAR_MIN, measured by test_blake3_par_bench
// (guest/test/crypto/blake3_par_test.mlir: blake3_digest against
// blake3_digest_seq, best of 5, 64 KiB to 8 MiB) with 4 vCPUs pinned to
// host CPUs 16-19 running SCHED_RR, 4 rounds per variant alternating, no
// steal: forking from 128-chunk top subtrees lost at 256 KiB (0.90x-0.98x:
// the one 128-chunk subtree split into two 64 KiB tasks) and gained from
// 512 KiB on (1.59x-1.68x at 512 KiB, 1.54x-1.98x at 1 MiB, 2.29x-2.66x at
// 2 MiB, 2.88x-3.03x at 8 MiB); forking only at splits of 256 chunks or
// more was even at 256 KiB (0.99x-1.01x) but lost the gain at 512 KiB
// (0.97x-0.98x: its one 256-chunk subtree split into two 128 KiB tasks,
// too few to keep the other CPUs) and reached 1.77x-1.81x at 1 MiB,
// 2.60x-2.99x at 8 MiB.  So the tree forks when its top subtree has at
// least 256 chunks, and then at every split down to 128 chunks; that rule,
// 3 rounds: 0.99x-1.00x at 256 KiB, 1.37x-1.41x at 512 KiB, 1.59x-1.84x at
// 1 MiB, 2.03x-2.12x at 2 MiB, 2.75x-2.81x at 8 MiB.
//
//   hasher layout (1896 bytes, align 8):
//     [0,32) key words  [32,64) chunk CV  [64] chunk counter  [72] buffered
//     bytes  [80] blocks compressed in chunk  [88] mode flags  [96] CV stack
//     depth  [104,168) block buffer  [168,1896) CV stack (54 x 32 bytes)
//   blake3_init(h)
//   blake3_init_keyed(h, key32)       keyed_hash mode (paper §2.3, KEYED_HASH)
//   blake3_init_derive_key(h, context, context_len)
//   blake3_update(h, data, len)
//   blake3_finalize(h, out, outlen)   (does not modify h)
//   blake3_digest(out32, data, len)
//   blake3_keyed_hash(out32, key32, data, len)   (hasher wiped)
//   blake3_derive_key(context, context_len, key_material, len, out, outlen)
module {
  llvm.mlir.global internal constant @b3_iv(dense<[1779033703, -1150833019, 1013904242, -1521486534, 1359893119, -1694144372, 528734635, 1541459225]> : tensor<8xi32>) {alignment = 32 : i64} : !llvm.array<8 x i32>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @cpu_features() -> i64
  func.func private @sched_parallel_ok() -> i1

  func.func private @rotr(%x: i32, %n: i32) -> i32 {
    %r = llvm.intr.fshr(%x, %x, %n) : (i32, i32, i32) -> i32
    return %r : i32
  }

  // Quarter-round G (BLAKE3 spec section 2.2).
  func.func private @b3_g(%a: i32, %b: i32, %c: i32, %d: i32, %mx: i32, %my: i32) -> (i32, i32, i32, i32) {
    %r16 = arith.constant 16 : i32
    %r12 = arith.constant 12 : i32
    %r8 = arith.constant 8 : i32
    %r7 = arith.constant 7 : i32
    %a0 = arith.addi %a, %b : i32
    %a1 = arith.addi %a0, %mx : i32
    %d0 = arith.xori %d, %a1 : i32
    %d1 = func.call @rotr(%d0, %r16) : (i32, i32) -> i32
    %c1 = arith.addi %c, %d1 : i32
    %b0 = arith.xori %b, %c1 : i32
    %b1 = func.call @rotr(%b0, %r12) : (i32, i32) -> i32
    %a2 = arith.addi %a1, %b1 : i32
    %a3 = arith.addi %a2, %my : i32
    %d2 = arith.xori %d1, %a3 : i32
    %d3 = func.call @rotr(%d2, %r8) : (i32, i32) -> i32
    %c2 = arith.addi %c1, %d3 : i32
    %b2 = arith.xori %b1, %c2 : i32
    %b3 = func.call @rotr(%b2, %r7) : (i32, i32) -> i32
    return %a3, %b3, %c2, %d3 : i32, i32, i32, i32
  }

  // One round: columns then diagonals.  The caller permutes the message
  // words between rounds (MSG_PERMUTATION = 2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8).
  func.func private @b3_round(%v0: i32, %v1: i32, %v2: i32, %v3: i32, %v4: i32, %v5: i32, %v6: i32, %v7: i32, %v8: i32, %v9: i32, %v10: i32, %v11: i32, %v12: i32, %v13: i32, %v14: i32, %v15: i32, %m0: i32, %m1: i32, %m2: i32, %m3: i32, %m4: i32, %m5: i32, %m6: i32, %m7: i32, %m8: i32, %m9: i32, %m10: i32, %m11: i32, %m12: i32, %m13: i32, %m14: i32, %m15: i32) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) {
    %g0:4 = func.call @b3_g(%v0, %v4, %v8, %v12, %m0, %m1) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %g1:4 = func.call @b3_g(%v1, %v5, %v9, %v13, %m2, %m3) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %g2:4 = func.call @b3_g(%v2, %v6, %v10, %v14, %m4, %m5) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %g3:4 = func.call @b3_g(%v3, %v7, %v11, %v15, %m6, %m7) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %g4:4 = func.call @b3_g(%g0#0, %g1#1, %g2#2, %g3#3, %m8, %m9) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %g5:4 = func.call @b3_g(%g1#0, %g2#1, %g3#2, %g0#3, %m10, %m11) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %g6:4 = func.call @b3_g(%g2#0, %g3#1, %g0#2, %g1#3, %m12, %m13) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %g7:4 = func.call @b3_g(%g3#0, %g0#1, %g1#2, %g2#3, %m14, %m15) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    return %g4#0, %g5#0, %g6#0, %g7#0, %g7#1, %g4#1, %g5#1, %g6#1, %g6#2, %g7#2, %g4#2, %g5#2, %g5#3, %g6#3, %g7#3, %g4#3 : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32
  }

  // Compression function: the 16-word state after 7 rounds, already
  // folded (words 0-7 = v[i] ^ v[i+8], words 8-15 = v[i+8] ^ cv[i]).
  func.func private @b3_core(%cv: !llvm.ptr, %block: !llvm.ptr, %counter: i64, %blen: i32, %flags: i32) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %iv = llvm.mlir.addressof @b3_iv : !llvm.ptr
    %cp0 = llvm.getelementptr %cv[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %h0 = llvm.load %cp0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %cp1 = llvm.getelementptr %cv[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %h1 = llvm.load %cp1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %cp2 = llvm.getelementptr %cv[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %h2 = llvm.load %cp2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %cp3 = llvm.getelementptr %cv[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %h3 = llvm.load %cp3 {alignment = 1 : i64} : !llvm.ptr -> i32
    %cp4 = llvm.getelementptr %cv[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %h4 = llvm.load %cp4 {alignment = 1 : i64} : !llvm.ptr -> i32
    %cp5 = llvm.getelementptr %cv[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %h5 = llvm.load %cp5 {alignment = 1 : i64} : !llvm.ptr -> i32
    %cp6 = llvm.getelementptr %cv[6] : (!llvm.ptr) -> !llvm.ptr, i32
    %h6 = llvm.load %cp6 {alignment = 1 : i64} : !llvm.ptr -> i32
    %cp7 = llvm.getelementptr %cv[7] : (!llvm.ptr) -> !llvm.ptr, i32
    %h7 = llvm.load %cp7 {alignment = 1 : i64} : !llvm.ptr -> i32
    %ip0 = llvm.getelementptr %iv[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %iw0 = llvm.load %ip0 : !llvm.ptr -> i32
    %ip1 = llvm.getelementptr %iv[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %iw1 = llvm.load %ip1 : !llvm.ptr -> i32
    %ip2 = llvm.getelementptr %iv[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %iw2 = llvm.load %ip2 : !llvm.ptr -> i32
    %ip3 = llvm.getelementptr %iv[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %iw3 = llvm.load %ip3 : !llvm.ptr -> i32
    %mp0 = llvm.getelementptr %block[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw0 = llvm.load %mp0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp1 = llvm.getelementptr %block[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw1 = llvm.load %mp1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp2 = llvm.getelementptr %block[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw2 = llvm.load %mp2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp3 = llvm.getelementptr %block[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw3 = llvm.load %mp3 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp4 = llvm.getelementptr %block[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw4 = llvm.load %mp4 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp5 = llvm.getelementptr %block[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw5 = llvm.load %mp5 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp6 = llvm.getelementptr %block[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw6 = llvm.load %mp6 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp7 = llvm.getelementptr %block[28] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw7 = llvm.load %mp7 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp8 = llvm.getelementptr %block[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw8 = llvm.load %mp8 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp9 = llvm.getelementptr %block[36] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw9 = llvm.load %mp9 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp10 = llvm.getelementptr %block[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw10 = llvm.load %mp10 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp11 = llvm.getelementptr %block[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw11 = llvm.load %mp11 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp12 = llvm.getelementptr %block[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw12 = llvm.load %mp12 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp13 = llvm.getelementptr %block[52] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw13 = llvm.load %mp13 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp14 = llvm.getelementptr %block[56] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw14 = llvm.load %mp14 {alignment = 1 : i64} : !llvm.ptr -> i32
    %mp15 = llvm.getelementptr %block[60] : (!llvm.ptr) -> !llvm.ptr, i8
    %mw15 = llvm.load %mp15 {alignment = 1 : i64} : !llvm.ptr -> i32
    %clo = arith.trunci %counter : i64 to i32
    %chs = arith.shrui %counter, %c32 : i64
    %chi = arith.trunci %chs : i64 to i32
    %s:32 = scf.for %r = %c0 to %c7 step %c1 iter_args(%a0 = %h0, %a1 = %h1, %a2 = %h2, %a3 = %h3, %a4 = %h4, %a5 = %h5, %a6 = %h6, %a7 = %h7, %a8 = %iw0, %a9 = %iw1, %a10 = %iw2, %a11 = %iw3, %a12 = %clo, %a13 = %chi, %a14 = %blen, %a15 = %flags, %n0 = %mw0, %n1 = %mw1, %n2 = %mw2, %n3 = %mw3, %n4 = %mw4, %n5 = %mw5, %n6 = %mw6, %n7 = %mw7, %n8 = %mw8, %n9 = %mw9, %n10 = %mw10, %n11 = %mw11, %n12 = %mw12, %n13 = %mw13, %n14 = %mw14, %n15 = %mw15) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) : i64 {
      %o:16 = func.call @b3_round(%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %a8, %a9, %a10, %a11, %a12, %a13, %a14, %a15, %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7, %n8, %n9, %n10, %n11, %n12, %n13, %n14, %n15) : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)
      scf.yield %o#0, %o#1, %o#2, %o#3, %o#4, %o#5, %o#6, %o#7, %o#8, %o#9, %o#10, %o#11, %o#12, %o#13, %o#14, %o#15, %n2, %n6, %n3, %n10, %n7, %n0, %n4, %n13, %n1, %n11, %n12, %n5, %n9, %n14, %n15, %n8 : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32
    }
    %f0 = arith.xori %s#0, %s#8 : i32
    %f1 = arith.xori %s#1, %s#9 : i32
    %f2 = arith.xori %s#2, %s#10 : i32
    %f3 = arith.xori %s#3, %s#11 : i32
    %f4 = arith.xori %s#4, %s#12 : i32
    %f5 = arith.xori %s#5, %s#13 : i32
    %f6 = arith.xori %s#6, %s#14 : i32
    %f7 = arith.xori %s#7, %s#15 : i32
    %f8 = arith.xori %s#8, %h0 : i32
    %f9 = arith.xori %s#9, %h1 : i32
    %f10 = arith.xori %s#10, %h2 : i32
    %f11 = arith.xori %s#11, %h3 : i32
    %f12 = arith.xori %s#12, %h4 : i32
    %f13 = arith.xori %s#13, %h5 : i32
    %f14 = arith.xori %s#14, %h6 : i32
    %f15 = arith.xori %s#15, %h7 : i32
    return %f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8, %f9, %f10, %f11, %f12, %f13, %f14, %f15 : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32
  }

  // %out[0..8) = chaining value of the node (may alias %cv).
  func.func private @b3_compress_cv(%cv: !llvm.ptr, %block: !llvm.ptr, %counter: i64, %blen: i32, %flags: i32, %out: !llvm.ptr) {
    %w:16 = func.call @b3_core(%cv, %block, %counter, %blen, %flags) : (!llvm.ptr, !llvm.ptr, i64, i32, i32) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)
    %sp0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#0, %sp0 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp1 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#1, %sp1 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp2 = llvm.getelementptr %out[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#2, %sp2 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp3 = llvm.getelementptr %out[12] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#3, %sp3 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp4 = llvm.getelementptr %out[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#4, %sp4 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp5 = llvm.getelementptr %out[20] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#5, %sp5 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp6 = llvm.getelementptr %out[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#6, %sp6 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp7 = llvm.getelementptr %out[28] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#7, %sp7 {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }

  // %out[0..64) = full 64-byte output block of the node.
  func.func private @b3_compress_xof(%cv: !llvm.ptr, %block: !llvm.ptr, %counter: i64, %blen: i32, %flags: i32, %out: !llvm.ptr) {
    %w:16 = func.call @b3_core(%cv, %block, %counter, %blen, %flags) : (!llvm.ptr, !llvm.ptr, i64, i32, i32) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)
    %sp0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#0, %sp0 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp1 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#1, %sp1 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp2 = llvm.getelementptr %out[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#2, %sp2 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp3 = llvm.getelementptr %out[12] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#3, %sp3 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp4 = llvm.getelementptr %out[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#4, %sp4 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp5 = llvm.getelementptr %out[20] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#5, %sp5 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp6 = llvm.getelementptr %out[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#6, %sp6 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp7 = llvm.getelementptr %out[28] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#7, %sp7 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp8 = llvm.getelementptr %out[32] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#8, %sp8 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp9 = llvm.getelementptr %out[36] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#9, %sp9 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp10 = llvm.getelementptr %out[40] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#10, %sp10 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp11 = llvm.getelementptr %out[44] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#11, %sp11 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp12 = llvm.getelementptr %out[48] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#12, %sp12 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp13 = llvm.getelementptr %out[52] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#13, %sp13 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp14 = llvm.getelementptr %out[56] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#14, %sp14 {alignment = 1 : i64} : i32, !llvm.ptr
    %sp15 = llvm.getelementptr %out[60] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w#15, %sp15 {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }

  // Starts chunk %counter: CV = key, empty zeroed buffer.
  func.func private @b3_chunk_reset(%h: !llvm.ptr, %counter: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %z = arith.constant 0 : i8
    %cv = llvm.getelementptr %h[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %r0 = llvm.call @memcpy(%cv, %h, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ccp = llvm.getelementptr %h[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %blp = llvm.getelementptr %h[72] : (!llvm.ptr) -> !llvm.ptr, i8
    %bcp = llvm.getelementptr %h[80] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %counter, %ccp : i64, !llvm.ptr
    llvm.store %c0, %blp : i64, !llvm.ptr
    llvm.store %c0, %bcp : i64, !llvm.ptr
    %buf = llvm.getelementptr %h[104] : (!llvm.ptr) -> !llvm.ptr, i8
    %r1 = llvm.call @memset(%buf, %z, %c64) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  // CHUNK_START (1) while no block of the current chunk is compressed.
  func.func private @b3_start_flag(%h: !llvm.ptr) -> i32 {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    %bcp = llvm.getelementptr %h[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %bc = llvm.load %bcp : !llvm.ptr -> i64
    %first = arith.cmpi eq, %bc, %c0 : i64
    %f = arith.select %first, %one, %zero : i32
    return %f : i32
  }

  func.func private @b3_mode(%h: !llvm.ptr) -> i32 {
    %fp = llvm.getelementptr %h[88] : (!llvm.ptr) -> !llvm.ptr, i8
    %f64 = llvm.load %fp : !llvm.ptr -> i64
    %f = arith.trunci %f64 : i64 to i32
    return %f : i32
  }

  // Absorbs %n bytes into the current chunk; the caller keeps the chunk at
  // most 1024 bytes.  A full buffer is compressed only when more input
  // arrives, so the last block of a chunk stays buffered for its output.
  func.func private @b3_chunk_update(%h: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %b64 = arith.constant 64 : i32
    %z = arith.constant 0 : i8
    %cv = llvm.getelementptr %h[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %ccp = llvm.getelementptr %h[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %blp = llvm.getelementptr %h[72] : (!llvm.ptr) -> !llvm.ptr, i8
    %bcp = llvm.getelementptr %h[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %h[104] : (!llvm.ptr) -> !llvm.ptr, i8
    %end:2 = scf.while (%src = %p, %left = %n) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = arith.cmpi ne, %left, %c0 : i64
      scf.condition(%more) %src, %left : !llvm.ptr, i64
    } do {
    ^bb0(%src: !llvm.ptr, %left: i64):
      %bl = llvm.load %blp : !llvm.ptr -> i64
      %full = arith.cmpi eq, %bl, %c64 : i64
      scf.if %full {
        %ctr = llvm.load %ccp : !llvm.ptr -> i64
        %mode = func.call @b3_mode(%h) : (!llvm.ptr) -> i32
        %st = func.call @b3_start_flag(%h) : (!llvm.ptr) -> i32
        %fl = arith.ori %mode, %st : i32
        func.call @b3_compress_cv(%cv, %buf, %ctr, %b64, %fl, %cv) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr) -> ()
        %bc = llvm.load %bcp : !llvm.ptr -> i64
        %bc1 = arith.addi %bc, %c1 : i64
        llvm.store %bc1, %bcp : i64, !llvm.ptr
        llvm.store %c0, %blp : i64, !llvm.ptr
        %r = llvm.call @memset(%buf, %z, %c64) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      }
      %bl2 = llvm.load %blp : !llvm.ptr -> i64
      %room = arith.subi %c64, %bl2 : i64
      %take = arith.minui %room, %left : i64
      %dst = llvm.getelementptr %buf[%bl2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r2 = llvm.call @memcpy(%dst, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %bl3 = arith.addi %bl2, %take : i64
      llvm.store %bl3, %blp : i64, !llvm.ptr
      %src2 = llvm.getelementptr %src[%take] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left2 = arith.subi %left, %take : i64
      scf.yield %src2, %left2 : !llvm.ptr, i64
    }
    return
  }

  // Output node (112 bytes): [0,32) input CV, [32,96) block, [96] counter,
  // [104] block length (u32), [108] flags (u32).
  func.func private @b3_chunk_output(%h: !llvm.ptr, %o: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %cend = arith.constant 2 : i32
    %cv = llvm.getelementptr %h[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %ccp = llvm.getelementptr %h[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %blp = llvm.getelementptr %h[72] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %h[104] : (!llvm.ptr) -> !llvm.ptr, i8
    %r0 = llvm.call @memcpy(%o, %cv, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ob = llvm.getelementptr %o[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %r1 = llvm.call @memcpy(%ob, %buf, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ctr = llvm.load %ccp : !llvm.ptr -> i64
    %ocp = llvm.getelementptr %o[96] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ctr, %ocp : i64, !llvm.ptr
    %bl = llvm.load %blp : !llvm.ptr -> i64
    %bl32 = arith.trunci %bl : i64 to i32
    %olp = llvm.getelementptr %o[104] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %bl32, %olp : i32, !llvm.ptr
    %mode = func.call @b3_mode(%h) : (!llvm.ptr) -> i32
    %st = func.call @b3_start_flag(%h) : (!llvm.ptr) -> i32
    %f0 = arith.ori %mode, %st : i32
    %f1 = arith.ori %f0, %cend : i32
    %ofp = llvm.getelementptr %o[108] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %f1, %ofp : i32, !llvm.ptr
    return
  }

  func.func private @b3_output_cv(%o: !llvm.ptr, %out: !llvm.ptr) {
    %ob = llvm.getelementptr %o[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %ocp = llvm.getelementptr %o[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %olp = llvm.getelementptr %o[104] : (!llvm.ptr) -> !llvm.ptr, i8
    %ofp = llvm.getelementptr %o[108] : (!llvm.ptr) -> !llvm.ptr, i8
    %ctr = llvm.load %ocp : !llvm.ptr -> i64
    %bl = llvm.load %olp : !llvm.ptr -> i32
    %fl = llvm.load %ofp : !llvm.ptr -> i32
    func.call @b3_compress_cv(%o, %ob, %ctr, %bl, %fl, %out) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr) -> ()
    return
  }

  // Parent node over the 64 bytes at %children with input CV = key.
  func.func private @b3_parent_output(%h: !llvm.ptr, %children: !llvm.ptr, %o: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %b64 = arith.constant 64 : i32
    %parent = arith.constant 4 : i32
    %r0 = llvm.call @memcpy(%o, %h, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ob = llvm.getelementptr %o[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %r1 = llvm.call @memcpy(%ob, %children, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ocp = llvm.getelementptr %o[96] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %c0, %ocp : i64, !llvm.ptr
    %olp = llvm.getelementptr %o[104] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b64, %olp : i32, !llvm.ptr
    %mode = func.call @b3_mode(%h) : (!llvm.ptr) -> i32
    %fl = arith.ori %mode, %parent : i32
    %ofp = llvm.getelementptr %o[108] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %fl, %ofp : i32, !llvm.ptr
    return
  }

  // Pushes the CV of a completed chunk, first merging one parent per
  // trailing zero bit of %total (the number of chunks completed so far).
  func.func private @b3_add_chunk_cv(%h: !llvm.ptr, %cv: !llvm.ptr, %total: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c112 = arith.constant 112 : i64
    %slp = llvm.getelementptr %h[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %stack = llvm.getelementptr %h[168] : (!llvm.ptr) -> !llvm.ptr, i8
    %pair = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %o = llvm.alloca %c112 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %right = llvm.getelementptr %pair[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %r0 = llvm.call @memcpy(%right, %cv, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %last = scf.while (%t = %total) : (i64) -> i64 {
      %bit = arith.andi %t, %c1 : i64
      %even = arith.cmpi eq, %bit, %c0 : i64
      scf.condition(%even) %t : i64
    } do {
    ^bb0(%t: i64):
      %sl = llvm.load %slp : !llvm.ptr -> i64
      %sl1 = arith.subi %sl, %c1 : i64
      llvm.store %sl1, %slp : i64, !llvm.ptr
      %off = arith.shli %sl1, %c5 : i64
      %left = llvm.getelementptr %stack[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r1 = llvm.call @memcpy(%pair, %left, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @b3_parent_output(%h, %pair, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @b3_output_cv(%o, %right) : (!llvm.ptr, !llvm.ptr) -> ()
      %t1 = arith.shrui %t, %c1 : i64
      scf.yield %t1 : i64
    }
    %sl = llvm.load %slp : !llvm.ptr -> i64
    %off = arith.shli %sl, %c5 : i64
    %top = llvm.getelementptr %stack[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.call @memcpy(%top, %right, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %sl2 = arith.addi %sl, %c1 : i64
    llvm.store %sl2, %slp : i64, !llvm.ptr
    return
  }


  //===-- SIMD lanes -----------------------------------------------===//

  // G on 4 lanes.
  func.func private @g4(%a: vector<4xi32>, %b: vector<4xi32>, %c: vector<4xi32>, %d: vector<4xi32>, %mx: vector<4xi32>, %my: vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) {
    %r16 = arith.constant dense<16> : vector<4xi32>
    %r12 = arith.constant dense<12> : vector<4xi32>
    %r8 = arith.constant dense<8> : vector<4xi32>
    %r7 = arith.constant dense<7> : vector<4xi32>
    %a0 = arith.addi %a, %b : vector<4xi32>
    %a1 = arith.addi %a0, %mx : vector<4xi32>
    %d0 = arith.xori %d, %a1 : vector<4xi32>
    %d1 = llvm.intr.fshr(%d0, %d0, %r16) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    %c1 = arith.addi %c, %d1 : vector<4xi32>
    %b0 = arith.xori %b, %c1 : vector<4xi32>
    %b1 = llvm.intr.fshr(%b0, %b0, %r12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    %a2 = arith.addi %a1, %b1 : vector<4xi32>
    %a3 = arith.addi %a2, %my : vector<4xi32>
    %d2 = arith.xori %d1, %a3 : vector<4xi32>
    %d3 = llvm.intr.fshr(%d2, %d2, %r8) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    %c2 = arith.addi %c1, %d3 : vector<4xi32>
    %b2 = arith.xori %b1, %c2 : vector<4xi32>
    %b3 = llvm.intr.fshr(%b2, %b2, %r7) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    return %a3, %b3, %c2, %d3 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
  }

  // One 64-byte block compressed in each of 4 lanes; returns the new
  // chaining values (BLAKE3 §2.2, words 0-7 of the folded output).
  func.func private @compress4(%h0: vector<4xi32>, %h1: vector<4xi32>, %h2: vector<4xi32>, %h3: vector<4xi32>, %h4: vector<4xi32>, %h5: vector<4xi32>, %h6: vector<4xi32>, %h7: vector<4xi32>, %m0: vector<4xi32>, %m1: vector<4xi32>, %m2: vector<4xi32>, %m3: vector<4xi32>, %m4: vector<4xi32>, %m5: vector<4xi32>, %m6: vector<4xi32>, %m7: vector<4xi32>, %m8: vector<4xi32>, %m9: vector<4xi32>, %m10: vector<4xi32>, %m11: vector<4xi32>, %m12: vector<4xi32>, %m13: vector<4xi32>, %m14: vector<4xi32>, %m15: vector<4xi32>, %clo: vector<4xi32>, %chi: vector<4xi32>, %fl: vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) {
    %iv0s = arith.constant 1779033703 : i32
    %iv0 = vector.broadcast %iv0s : i32 to vector<4xi32>
    %iv1s = arith.constant -1150833019 : i32
    %iv1 = vector.broadcast %iv1s : i32 to vector<4xi32>
    %iv2s = arith.constant 1013904242 : i32
    %iv2 = vector.broadcast %iv2s : i32 to vector<4xi32>
    %iv3s = arith.constant -1521486534 : i32
    %iv3 = vector.broadcast %iv3s : i32 to vector<4xi32>
    %blen = arith.constant dense<64> : vector<4xi32>
    %G1:4 = func.call @g4(%h0, %h4, %iv0, %clo, %m0, %m1) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G2:4 = func.call @g4(%h1, %h5, %iv1, %chi, %m2, %m3) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G3:4 = func.call @g4(%h2, %h6, %iv2, %blen, %m4, %m5) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G4:4 = func.call @g4(%h3, %h7, %iv3, %fl, %m6, %m7) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G5:4 = func.call @g4(%G1#0, %G2#1, %G3#2, %G4#3, %m8, %m9) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G6:4 = func.call @g4(%G2#0, %G3#1, %G4#2, %G1#3, %m10, %m11) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G7:4 = func.call @g4(%G3#0, %G4#1, %G1#2, %G2#3, %m12, %m13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G8:4 = func.call @g4(%G4#0, %G1#1, %G2#2, %G3#3, %m14, %m15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G9:4 = func.call @g4(%G5#0, %G8#1, %G7#2, %G6#3, %m2, %m6) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G10:4 = func.call @g4(%G6#0, %G5#1, %G8#2, %G7#3, %m3, %m10) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G11:4 = func.call @g4(%G7#0, %G6#1, %G5#2, %G8#3, %m7, %m0) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G12:4 = func.call @g4(%G8#0, %G7#1, %G6#2, %G5#3, %m4, %m13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G13:4 = func.call @g4(%G9#0, %G10#1, %G11#2, %G12#3, %m1, %m11) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G14:4 = func.call @g4(%G10#0, %G11#1, %G12#2, %G9#3, %m12, %m5) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G15:4 = func.call @g4(%G11#0, %G12#1, %G9#2, %G10#3, %m9, %m14) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G16:4 = func.call @g4(%G12#0, %G9#1, %G10#2, %G11#3, %m15, %m8) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G17:4 = func.call @g4(%G13#0, %G16#1, %G15#2, %G14#3, %m3, %m4) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G18:4 = func.call @g4(%G14#0, %G13#1, %G16#2, %G15#3, %m10, %m12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G19:4 = func.call @g4(%G15#0, %G14#1, %G13#2, %G16#3, %m13, %m2) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G20:4 = func.call @g4(%G16#0, %G15#1, %G14#2, %G13#3, %m7, %m14) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G21:4 = func.call @g4(%G17#0, %G18#1, %G19#2, %G20#3, %m6, %m5) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G22:4 = func.call @g4(%G18#0, %G19#1, %G20#2, %G17#3, %m9, %m0) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G23:4 = func.call @g4(%G19#0, %G20#1, %G17#2, %G18#3, %m11, %m15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G24:4 = func.call @g4(%G20#0, %G17#1, %G18#2, %G19#3, %m8, %m1) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G25:4 = func.call @g4(%G21#0, %G24#1, %G23#2, %G22#3, %m10, %m7) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G26:4 = func.call @g4(%G22#0, %G21#1, %G24#2, %G23#3, %m12, %m9) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G27:4 = func.call @g4(%G23#0, %G22#1, %G21#2, %G24#3, %m14, %m3) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G28:4 = func.call @g4(%G24#0, %G23#1, %G22#2, %G21#3, %m13, %m15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G29:4 = func.call @g4(%G25#0, %G26#1, %G27#2, %G28#3, %m4, %m0) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G30:4 = func.call @g4(%G26#0, %G27#1, %G28#2, %G25#3, %m11, %m2) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G31:4 = func.call @g4(%G27#0, %G28#1, %G25#2, %G26#3, %m5, %m8) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G32:4 = func.call @g4(%G28#0, %G25#1, %G26#2, %G27#3, %m1, %m6) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G33:4 = func.call @g4(%G29#0, %G32#1, %G31#2, %G30#3, %m12, %m13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G34:4 = func.call @g4(%G30#0, %G29#1, %G32#2, %G31#3, %m9, %m11) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G35:4 = func.call @g4(%G31#0, %G30#1, %G29#2, %G32#3, %m15, %m10) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G36:4 = func.call @g4(%G32#0, %G31#1, %G30#2, %G29#3, %m14, %m8) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G37:4 = func.call @g4(%G33#0, %G34#1, %G35#2, %G36#3, %m7, %m2) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G38:4 = func.call @g4(%G34#0, %G35#1, %G36#2, %G33#3, %m5, %m3) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G39:4 = func.call @g4(%G35#0, %G36#1, %G33#2, %G34#3, %m0, %m1) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G40:4 = func.call @g4(%G36#0, %G33#1, %G34#2, %G35#3, %m6, %m4) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G41:4 = func.call @g4(%G37#0, %G40#1, %G39#2, %G38#3, %m9, %m14) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G42:4 = func.call @g4(%G38#0, %G37#1, %G40#2, %G39#3, %m11, %m5) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G43:4 = func.call @g4(%G39#0, %G38#1, %G37#2, %G40#3, %m8, %m12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G44:4 = func.call @g4(%G40#0, %G39#1, %G38#2, %G37#3, %m15, %m1) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G45:4 = func.call @g4(%G41#0, %G42#1, %G43#2, %G44#3, %m13, %m3) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G46:4 = func.call @g4(%G42#0, %G43#1, %G44#2, %G41#3, %m0, %m10) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G47:4 = func.call @g4(%G43#0, %G44#1, %G41#2, %G42#3, %m2, %m6) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G48:4 = func.call @g4(%G44#0, %G41#1, %G42#2, %G43#3, %m4, %m7) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G49:4 = func.call @g4(%G45#0, %G48#1, %G47#2, %G46#3, %m11, %m15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G50:4 = func.call @g4(%G46#0, %G45#1, %G48#2, %G47#3, %m5, %m0) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G51:4 = func.call @g4(%G47#0, %G46#1, %G45#2, %G48#3, %m1, %m9) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G52:4 = func.call @g4(%G48#0, %G47#1, %G46#2, %G45#3, %m8, %m6) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G53:4 = func.call @g4(%G49#0, %G50#1, %G51#2, %G52#3, %m14, %m10) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G54:4 = func.call @g4(%G50#0, %G51#1, %G52#2, %G49#3, %m2, %m12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G55:4 = func.call @g4(%G51#0, %G52#1, %G49#2, %G50#3, %m3, %m4) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %G56:4 = func.call @g4(%G52#0, %G49#1, %G50#2, %G51#3, %m7, %m13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
    %o0 = arith.xori %G53#0, %G55#2 : vector<4xi32>
    %o1 = arith.xori %G54#0, %G56#2 : vector<4xi32>
    %o2 = arith.xori %G55#0, %G53#2 : vector<4xi32>
    %o3 = arith.xori %G56#0, %G54#2 : vector<4xi32>
    %o4 = arith.xori %G56#1, %G54#3 : vector<4xi32>
    %o5 = arith.xori %G53#1, %G55#3 : vector<4xi32>
    %o6 = arith.xori %G54#1, %G56#3 : vector<4xi32>
    %o7 = arith.xori %G55#1, %G53#3 : vector<4xi32>
    return %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
  }

  // Chaining values of the 4 whole chunks at %data (1024 bytes each,
  // chunk counters counter .. counter + 3) under the key words at %key,
  // written to %out (4 x 32 bytes).  Lane i hashes chunk i; each block's
  // message words are transposed from the 4 chunks into lanes.
  func.func private @chunks4(%key: !llvm.ptr, %mode: i32, %data: !llvm.ptr, %counter: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %kp0 = llvm.getelementptr %key[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw0 = llvm.load %kp0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k0 = vector.broadcast %kw0 : i32 to vector<4xi32>
    %kp1 = llvm.getelementptr %key[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw1 = llvm.load %kp1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k1 = vector.broadcast %kw1 : i32 to vector<4xi32>
    %kp2 = llvm.getelementptr %key[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw2 = llvm.load %kp2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k2 = vector.broadcast %kw2 : i32 to vector<4xi32>
    %kp3 = llvm.getelementptr %key[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw3 = llvm.load %kp3 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k3 = vector.broadcast %kw3 : i32 to vector<4xi32>
    %kp4 = llvm.getelementptr %key[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw4 = llvm.load %kp4 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k4 = vector.broadcast %kw4 : i32 to vector<4xi32>
    %kp5 = llvm.getelementptr %key[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw5 = llvm.load %kp5 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k5 = vector.broadcast %kw5 : i32 to vector<4xi32>
    %kp6 = llvm.getelementptr %key[6] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw6 = llvm.load %kp6 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k6 = vector.broadcast %kw6 : i32 to vector<4xi32>
    %kp7 = llvm.getelementptr %key[7] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw7 = llvm.load %kp7 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k7 = vector.broadcast %kw7 : i32 to vector<4xi32>
    %lanes = arith.constant dense<[0, 1, 2, 3]> : vector<4xi64>
    %cb = vector.broadcast %counter : i64 to vector<4xi64>
    %ctr = arith.addi %cb, %lanes : vector<4xi64>
    %clo = arith.trunci %ctr : vector<4xi64> to vector<4xi32>
    %s32 = arith.constant dense<32> : vector<4xi64>
    %ctrh = arith.shrui %ctr, %s32 : vector<4xi64>
    %chi = arith.trunci %ctrh : vector<4xi64> to vector<4xi32>
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %z32 = arith.constant 0 : i32
    %c15 = arith.constant 15 : i64
    %h:8 = scf.for %b = %c0 to %c16 step %c1 iter_args(%x0 = %k0, %x1 = %k1, %x2 = %k2, %x3 = %k3, %x4 = %k4, %x5 = %k5, %x6 = %k6, %x7 = %k7) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) : i64 {
      %boff = arith.muli %b, %c64 : i64
      %first = arith.cmpi eq, %b, %c0 : i64
      %last = arith.cmpi eq, %b, %c15 : i64
      %fs = arith.select %first, %one, %z32 : i32
      %fe = arith.select %last, %two, %z32 : i32
      %f0 = arith.ori %mode, %fs : i32
      %f1 = arith.ori %f0, %fe : i32
      %fl = vector.broadcast %f1 : i32 to vector<4xi32>
      %co0_0 = arith.constant 0 : i64
      %ca0_0 = arith.addi %boff, %co0_0 : i64
      %cp0_0 = llvm.getelementptr %data[%ca0_0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_0 = llvm.load %cp0_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co0_1 = arith.constant 1024 : i64
      %ca0_1 = arith.addi %boff, %co0_1 : i64
      %cp0_1 = llvm.getelementptr %data[%ca0_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_1 = llvm.load %cp0_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co0_2 = arith.constant 2048 : i64
      %ca0_2 = arith.addi %boff, %co0_2 : i64
      %cp0_2 = llvm.getelementptr %data[%ca0_2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_2 = llvm.load %cp0_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co0_3 = arith.constant 3072 : i64
      %ca0_3 = arith.addi %boff, %co0_3 : i64
      %cp0_3 = llvm.getelementptr %data[%ca0_3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_3 = llvm.load %cp0_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %T0_a0 = llvm.shufflevector %cv0_0, %cv0_1 [0, 4, 1, 5] : vector<4xi32>
      %T0_a1 = llvm.shufflevector %cv0_0, %cv0_1 [2, 6, 3, 7] : vector<4xi32>
      %T0_a2 = llvm.shufflevector %cv0_2, %cv0_3 [0, 4, 1, 5] : vector<4xi32>
      %T0_a3 = llvm.shufflevector %cv0_2, %cv0_3 [2, 6, 3, 7] : vector<4xi32>
      %T0_q0 = llvm.bitcast %T0_a0 : vector<4xi32> to vector<2xi64>
      %T0_q1 = llvm.bitcast %T0_a1 : vector<4xi32> to vector<2xi64>
      %T0_q2 = llvm.bitcast %T0_a2 : vector<4xi32> to vector<2xi64>
      %T0_q3 = llvm.bitcast %T0_a3 : vector<4xi32> to vector<2xi64>
      %T0_u0 = llvm.shufflevector %T0_q0, %T0_q2 [0, 2] : vector<2xi64>
      %T0_u1 = llvm.shufflevector %T0_q0, %T0_q2 [1, 3] : vector<2xi64>
      %T0_u2 = llvm.shufflevector %T0_q1, %T0_q3 [0, 2] : vector<2xi64>
      %T0_u3 = llvm.shufflevector %T0_q1, %T0_q3 [1, 3] : vector<2xi64>
      %T0_t0 = llvm.bitcast %T0_u0 : vector<2xi64> to vector<4xi32>
      %T0_t1 = llvm.bitcast %T0_u1 : vector<2xi64> to vector<4xi32>
      %T0_t2 = llvm.bitcast %T0_u2 : vector<2xi64> to vector<4xi32>
      %T0_t3 = llvm.bitcast %T0_u3 : vector<2xi64> to vector<4xi32>
      %co1_0 = arith.constant 16 : i64
      %ca1_0 = arith.addi %boff, %co1_0 : i64
      %cp1_0 = llvm.getelementptr %data[%ca1_0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_0 = llvm.load %cp1_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co1_1 = arith.constant 1040 : i64
      %ca1_1 = arith.addi %boff, %co1_1 : i64
      %cp1_1 = llvm.getelementptr %data[%ca1_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_1 = llvm.load %cp1_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co1_2 = arith.constant 2064 : i64
      %ca1_2 = arith.addi %boff, %co1_2 : i64
      %cp1_2 = llvm.getelementptr %data[%ca1_2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_2 = llvm.load %cp1_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co1_3 = arith.constant 3088 : i64
      %ca1_3 = arith.addi %boff, %co1_3 : i64
      %cp1_3 = llvm.getelementptr %data[%ca1_3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_3 = llvm.load %cp1_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %T1_a0 = llvm.shufflevector %cv1_0, %cv1_1 [0, 4, 1, 5] : vector<4xi32>
      %T1_a1 = llvm.shufflevector %cv1_0, %cv1_1 [2, 6, 3, 7] : vector<4xi32>
      %T1_a2 = llvm.shufflevector %cv1_2, %cv1_3 [0, 4, 1, 5] : vector<4xi32>
      %T1_a3 = llvm.shufflevector %cv1_2, %cv1_3 [2, 6, 3, 7] : vector<4xi32>
      %T1_q0 = llvm.bitcast %T1_a0 : vector<4xi32> to vector<2xi64>
      %T1_q1 = llvm.bitcast %T1_a1 : vector<4xi32> to vector<2xi64>
      %T1_q2 = llvm.bitcast %T1_a2 : vector<4xi32> to vector<2xi64>
      %T1_q3 = llvm.bitcast %T1_a3 : vector<4xi32> to vector<2xi64>
      %T1_u0 = llvm.shufflevector %T1_q0, %T1_q2 [0, 2] : vector<2xi64>
      %T1_u1 = llvm.shufflevector %T1_q0, %T1_q2 [1, 3] : vector<2xi64>
      %T1_u2 = llvm.shufflevector %T1_q1, %T1_q3 [0, 2] : vector<2xi64>
      %T1_u3 = llvm.shufflevector %T1_q1, %T1_q3 [1, 3] : vector<2xi64>
      %T1_t0 = llvm.bitcast %T1_u0 : vector<2xi64> to vector<4xi32>
      %T1_t1 = llvm.bitcast %T1_u1 : vector<2xi64> to vector<4xi32>
      %T1_t2 = llvm.bitcast %T1_u2 : vector<2xi64> to vector<4xi32>
      %T1_t3 = llvm.bitcast %T1_u3 : vector<2xi64> to vector<4xi32>
      %co2_0 = arith.constant 32 : i64
      %ca2_0 = arith.addi %boff, %co2_0 : i64
      %cp2_0 = llvm.getelementptr %data[%ca2_0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv2_0 = llvm.load %cp2_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co2_1 = arith.constant 1056 : i64
      %ca2_1 = arith.addi %boff, %co2_1 : i64
      %cp2_1 = llvm.getelementptr %data[%ca2_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv2_1 = llvm.load %cp2_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co2_2 = arith.constant 2080 : i64
      %ca2_2 = arith.addi %boff, %co2_2 : i64
      %cp2_2 = llvm.getelementptr %data[%ca2_2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv2_2 = llvm.load %cp2_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co2_3 = arith.constant 3104 : i64
      %ca2_3 = arith.addi %boff, %co2_3 : i64
      %cp2_3 = llvm.getelementptr %data[%ca2_3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv2_3 = llvm.load %cp2_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %T2_a0 = llvm.shufflevector %cv2_0, %cv2_1 [0, 4, 1, 5] : vector<4xi32>
      %T2_a1 = llvm.shufflevector %cv2_0, %cv2_1 [2, 6, 3, 7] : vector<4xi32>
      %T2_a2 = llvm.shufflevector %cv2_2, %cv2_3 [0, 4, 1, 5] : vector<4xi32>
      %T2_a3 = llvm.shufflevector %cv2_2, %cv2_3 [2, 6, 3, 7] : vector<4xi32>
      %T2_q0 = llvm.bitcast %T2_a0 : vector<4xi32> to vector<2xi64>
      %T2_q1 = llvm.bitcast %T2_a1 : vector<4xi32> to vector<2xi64>
      %T2_q2 = llvm.bitcast %T2_a2 : vector<4xi32> to vector<2xi64>
      %T2_q3 = llvm.bitcast %T2_a3 : vector<4xi32> to vector<2xi64>
      %T2_u0 = llvm.shufflevector %T2_q0, %T2_q2 [0, 2] : vector<2xi64>
      %T2_u1 = llvm.shufflevector %T2_q0, %T2_q2 [1, 3] : vector<2xi64>
      %T2_u2 = llvm.shufflevector %T2_q1, %T2_q3 [0, 2] : vector<2xi64>
      %T2_u3 = llvm.shufflevector %T2_q1, %T2_q3 [1, 3] : vector<2xi64>
      %T2_t0 = llvm.bitcast %T2_u0 : vector<2xi64> to vector<4xi32>
      %T2_t1 = llvm.bitcast %T2_u1 : vector<2xi64> to vector<4xi32>
      %T2_t2 = llvm.bitcast %T2_u2 : vector<2xi64> to vector<4xi32>
      %T2_t3 = llvm.bitcast %T2_u3 : vector<2xi64> to vector<4xi32>
      %co3_0 = arith.constant 48 : i64
      %ca3_0 = arith.addi %boff, %co3_0 : i64
      %cp3_0 = llvm.getelementptr %data[%ca3_0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv3_0 = llvm.load %cp3_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co3_1 = arith.constant 1072 : i64
      %ca3_1 = arith.addi %boff, %co3_1 : i64
      %cp3_1 = llvm.getelementptr %data[%ca3_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv3_1 = llvm.load %cp3_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co3_2 = arith.constant 2096 : i64
      %ca3_2 = arith.addi %boff, %co3_2 : i64
      %cp3_2 = llvm.getelementptr %data[%ca3_2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv3_2 = llvm.load %cp3_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %co3_3 = arith.constant 3120 : i64
      %ca3_3 = arith.addi %boff, %co3_3 : i64
      %cp3_3 = llvm.getelementptr %data[%ca3_3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv3_3 = llvm.load %cp3_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
      %T3_a0 = llvm.shufflevector %cv3_0, %cv3_1 [0, 4, 1, 5] : vector<4xi32>
      %T3_a1 = llvm.shufflevector %cv3_0, %cv3_1 [2, 6, 3, 7] : vector<4xi32>
      %T3_a2 = llvm.shufflevector %cv3_2, %cv3_3 [0, 4, 1, 5] : vector<4xi32>
      %T3_a3 = llvm.shufflevector %cv3_2, %cv3_3 [2, 6, 3, 7] : vector<4xi32>
      %T3_q0 = llvm.bitcast %T3_a0 : vector<4xi32> to vector<2xi64>
      %T3_q1 = llvm.bitcast %T3_a1 : vector<4xi32> to vector<2xi64>
      %T3_q2 = llvm.bitcast %T3_a2 : vector<4xi32> to vector<2xi64>
      %T3_q3 = llvm.bitcast %T3_a3 : vector<4xi32> to vector<2xi64>
      %T3_u0 = llvm.shufflevector %T3_q0, %T3_q2 [0, 2] : vector<2xi64>
      %T3_u1 = llvm.shufflevector %T3_q0, %T3_q2 [1, 3] : vector<2xi64>
      %T3_u2 = llvm.shufflevector %T3_q1, %T3_q3 [0, 2] : vector<2xi64>
      %T3_u3 = llvm.shufflevector %T3_q1, %T3_q3 [1, 3] : vector<2xi64>
      %T3_t0 = llvm.bitcast %T3_u0 : vector<2xi64> to vector<4xi32>
      %T3_t1 = llvm.bitcast %T3_u1 : vector<2xi64> to vector<4xi32>
      %T3_t2 = llvm.bitcast %T3_u2 : vector<2xi64> to vector<4xi32>
      %T3_t3 = llvm.bitcast %T3_u3 : vector<2xi64> to vector<4xi32>
      %n:8 = func.call @compress4(%x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %T0_t0, %T0_t1, %T0_t2, %T0_t3, %T1_t0, %T1_t1, %T1_t2, %T1_t3, %T2_t0, %T2_t1, %T2_t2, %T2_t3, %T3_t0, %T3_t1, %T3_t2, %T3_t3, %clo, %chi, %fl) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      scf.yield %n#0, %n#1, %n#2, %n#3, %n#4, %n#5, %n#6, %n#7 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
    }
    %OL_a0 = llvm.shufflevector %h#0, %h#1 [0, 4, 1, 5] : vector<4xi32>
    %OL_a1 = llvm.shufflevector %h#0, %h#1 [2, 6, 3, 7] : vector<4xi32>
    %OL_a2 = llvm.shufflevector %h#2, %h#3 [0, 4, 1, 5] : vector<4xi32>
    %OL_a3 = llvm.shufflevector %h#2, %h#3 [2, 6, 3, 7] : vector<4xi32>
    %OL_q0 = llvm.bitcast %OL_a0 : vector<4xi32> to vector<2xi64>
    %OL_q1 = llvm.bitcast %OL_a1 : vector<4xi32> to vector<2xi64>
    %OL_q2 = llvm.bitcast %OL_a2 : vector<4xi32> to vector<2xi64>
    %OL_q3 = llvm.bitcast %OL_a3 : vector<4xi32> to vector<2xi64>
    %OL_u0 = llvm.shufflevector %OL_q0, %OL_q2 [0, 2] : vector<2xi64>
    %OL_u1 = llvm.shufflevector %OL_q0, %OL_q2 [1, 3] : vector<2xi64>
    %OL_u2 = llvm.shufflevector %OL_q1, %OL_q3 [0, 2] : vector<2xi64>
    %OL_u3 = llvm.shufflevector %OL_q1, %OL_q3 [1, 3] : vector<2xi64>
    %OL_t0 = llvm.bitcast %OL_u0 : vector<2xi64> to vector<4xi32>
    %OL_t1 = llvm.bitcast %OL_u1 : vector<2xi64> to vector<4xi32>
    %OL_t2 = llvm.bitcast %OL_u2 : vector<2xi64> to vector<4xi32>
    %OL_t3 = llvm.bitcast %OL_u3 : vector<2xi64> to vector<4xi32>
    %OH_a0 = llvm.shufflevector %h#4, %h#5 [0, 4, 1, 5] : vector<4xi32>
    %OH_a1 = llvm.shufflevector %h#4, %h#5 [2, 6, 3, 7] : vector<4xi32>
    %OH_a2 = llvm.shufflevector %h#6, %h#7 [0, 4, 1, 5] : vector<4xi32>
    %OH_a3 = llvm.shufflevector %h#6, %h#7 [2, 6, 3, 7] : vector<4xi32>
    %OH_q0 = llvm.bitcast %OH_a0 : vector<4xi32> to vector<2xi64>
    %OH_q1 = llvm.bitcast %OH_a1 : vector<4xi32> to vector<2xi64>
    %OH_q2 = llvm.bitcast %OH_a2 : vector<4xi32> to vector<2xi64>
    %OH_q3 = llvm.bitcast %OH_a3 : vector<4xi32> to vector<2xi64>
    %OH_u0 = llvm.shufflevector %OH_q0, %OH_q2 [0, 2] : vector<2xi64>
    %OH_u1 = llvm.shufflevector %OH_q0, %OH_q2 [1, 3] : vector<2xi64>
    %OH_u2 = llvm.shufflevector %OH_q1, %OH_q3 [0, 2] : vector<2xi64>
    %OH_u3 = llvm.shufflevector %OH_q1, %OH_q3 [1, 3] : vector<2xi64>
    %OH_t0 = llvm.bitcast %OH_u0 : vector<2xi64> to vector<4xi32>
    %OH_t1 = llvm.bitcast %OH_u1 : vector<2xi64> to vector<4xi32>
    %OH_t2 = llvm.bitcast %OH_u2 : vector<2xi64> to vector<4xi32>
    %OH_t3 = llvm.bitcast %OH_u3 : vector<2xi64> to vector<4xi32>
    %opl0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %oph0 = llvm.getelementptr %out[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %OL_t0, %opl0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    llvm.store %OH_t0, %oph0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %opl1 = llvm.getelementptr %out[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %oph1 = llvm.getelementptr %out[48] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %OL_t1, %opl1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    llvm.store %OH_t1, %oph1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %opl2 = llvm.getelementptr %out[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %oph2 = llvm.getelementptr %out[80] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %OL_t2, %opl2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    llvm.store %OH_t2, %oph2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %opl3 = llvm.getelementptr %out[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %oph3 = llvm.getelementptr %out[112] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %OL_t3, %opl3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    llvm.store %OH_t3, %oph3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    return
  }

  // G on 8 lanes.
  func.func private @g8(%a: vector<8xi32>, %b: vector<8xi32>, %c: vector<8xi32>, %d: vector<8xi32>, %mx: vector<8xi32>, %my: vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %r16 = arith.constant dense<16> : vector<8xi32>
    %r12 = arith.constant dense<12> : vector<8xi32>
    %r8 = arith.constant dense<8> : vector<8xi32>
    %r7 = arith.constant dense<7> : vector<8xi32>
    %a0 = arith.addi %a, %b : vector<8xi32>
    %a1 = arith.addi %a0, %mx : vector<8xi32>
    %d0 = arith.xori %d, %a1 : vector<8xi32>
    %d1 = llvm.intr.fshr(%d0, %d0, %r16) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %c1 = arith.addi %c, %d1 : vector<8xi32>
    %b0 = arith.xori %b, %c1 : vector<8xi32>
    %b1 = llvm.intr.fshr(%b0, %b0, %r12) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %a2 = arith.addi %a1, %b1 : vector<8xi32>
    %a3 = arith.addi %a2, %my : vector<8xi32>
    %d2 = arith.xori %d1, %a3 : vector<8xi32>
    %d3 = llvm.intr.fshr(%d2, %d2, %r8) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %c2 = arith.addi %c1, %d3 : vector<8xi32>
    %b2 = arith.xori %b1, %c2 : vector<8xi32>
    %b3 = llvm.intr.fshr(%b2, %b2, %r7) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    return %a3, %b3, %c2, %d3 : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // One 64-byte block compressed in each of 8 lanes; returns the new
  // chaining values (BLAKE3 §2.2, words 0-7 of the folded output).
  func.func private @compress8(%h0: vector<8xi32>, %h1: vector<8xi32>, %h2: vector<8xi32>, %h3: vector<8xi32>, %h4: vector<8xi32>, %h5: vector<8xi32>, %h6: vector<8xi32>, %h7: vector<8xi32>, %m0: vector<8xi32>, %m1: vector<8xi32>, %m2: vector<8xi32>, %m3: vector<8xi32>, %m4: vector<8xi32>, %m5: vector<8xi32>, %m6: vector<8xi32>, %m7: vector<8xi32>, %m8: vector<8xi32>, %m9: vector<8xi32>, %m10: vector<8xi32>, %m11: vector<8xi32>, %m12: vector<8xi32>, %m13: vector<8xi32>, %m14: vector<8xi32>, %m15: vector<8xi32>, %clo: vector<8xi32>, %chi: vector<8xi32>, %fl: vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %iv0s = arith.constant 1779033703 : i32
    %iv0 = vector.broadcast %iv0s : i32 to vector<8xi32>
    %iv1s = arith.constant -1150833019 : i32
    %iv1 = vector.broadcast %iv1s : i32 to vector<8xi32>
    %iv2s = arith.constant 1013904242 : i32
    %iv2 = vector.broadcast %iv2s : i32 to vector<8xi32>
    %iv3s = arith.constant -1521486534 : i32
    %iv3 = vector.broadcast %iv3s : i32 to vector<8xi32>
    %blen = arith.constant dense<64> : vector<8xi32>
    %G1:4 = func.call @g8(%h0, %h4, %iv0, %clo, %m0, %m1) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G2:4 = func.call @g8(%h1, %h5, %iv1, %chi, %m2, %m3) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G3:4 = func.call @g8(%h2, %h6, %iv2, %blen, %m4, %m5) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G4:4 = func.call @g8(%h3, %h7, %iv3, %fl, %m6, %m7) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G5:4 = func.call @g8(%G1#0, %G2#1, %G3#2, %G4#3, %m8, %m9) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G6:4 = func.call @g8(%G2#0, %G3#1, %G4#2, %G1#3, %m10, %m11) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G7:4 = func.call @g8(%G3#0, %G4#1, %G1#2, %G2#3, %m12, %m13) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G8:4 = func.call @g8(%G4#0, %G1#1, %G2#2, %G3#3, %m14, %m15) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G9:4 = func.call @g8(%G5#0, %G8#1, %G7#2, %G6#3, %m2, %m6) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G10:4 = func.call @g8(%G6#0, %G5#1, %G8#2, %G7#3, %m3, %m10) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G11:4 = func.call @g8(%G7#0, %G6#1, %G5#2, %G8#3, %m7, %m0) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G12:4 = func.call @g8(%G8#0, %G7#1, %G6#2, %G5#3, %m4, %m13) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G13:4 = func.call @g8(%G9#0, %G10#1, %G11#2, %G12#3, %m1, %m11) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G14:4 = func.call @g8(%G10#0, %G11#1, %G12#2, %G9#3, %m12, %m5) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G15:4 = func.call @g8(%G11#0, %G12#1, %G9#2, %G10#3, %m9, %m14) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G16:4 = func.call @g8(%G12#0, %G9#1, %G10#2, %G11#3, %m15, %m8) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G17:4 = func.call @g8(%G13#0, %G16#1, %G15#2, %G14#3, %m3, %m4) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G18:4 = func.call @g8(%G14#0, %G13#1, %G16#2, %G15#3, %m10, %m12) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G19:4 = func.call @g8(%G15#0, %G14#1, %G13#2, %G16#3, %m13, %m2) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G20:4 = func.call @g8(%G16#0, %G15#1, %G14#2, %G13#3, %m7, %m14) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G21:4 = func.call @g8(%G17#0, %G18#1, %G19#2, %G20#3, %m6, %m5) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G22:4 = func.call @g8(%G18#0, %G19#1, %G20#2, %G17#3, %m9, %m0) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G23:4 = func.call @g8(%G19#0, %G20#1, %G17#2, %G18#3, %m11, %m15) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G24:4 = func.call @g8(%G20#0, %G17#1, %G18#2, %G19#3, %m8, %m1) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G25:4 = func.call @g8(%G21#0, %G24#1, %G23#2, %G22#3, %m10, %m7) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G26:4 = func.call @g8(%G22#0, %G21#1, %G24#2, %G23#3, %m12, %m9) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G27:4 = func.call @g8(%G23#0, %G22#1, %G21#2, %G24#3, %m14, %m3) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G28:4 = func.call @g8(%G24#0, %G23#1, %G22#2, %G21#3, %m13, %m15) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G29:4 = func.call @g8(%G25#0, %G26#1, %G27#2, %G28#3, %m4, %m0) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G30:4 = func.call @g8(%G26#0, %G27#1, %G28#2, %G25#3, %m11, %m2) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G31:4 = func.call @g8(%G27#0, %G28#1, %G25#2, %G26#3, %m5, %m8) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G32:4 = func.call @g8(%G28#0, %G25#1, %G26#2, %G27#3, %m1, %m6) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G33:4 = func.call @g8(%G29#0, %G32#1, %G31#2, %G30#3, %m12, %m13) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G34:4 = func.call @g8(%G30#0, %G29#1, %G32#2, %G31#3, %m9, %m11) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G35:4 = func.call @g8(%G31#0, %G30#1, %G29#2, %G32#3, %m15, %m10) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G36:4 = func.call @g8(%G32#0, %G31#1, %G30#2, %G29#3, %m14, %m8) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G37:4 = func.call @g8(%G33#0, %G34#1, %G35#2, %G36#3, %m7, %m2) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G38:4 = func.call @g8(%G34#0, %G35#1, %G36#2, %G33#3, %m5, %m3) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G39:4 = func.call @g8(%G35#0, %G36#1, %G33#2, %G34#3, %m0, %m1) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G40:4 = func.call @g8(%G36#0, %G33#1, %G34#2, %G35#3, %m6, %m4) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G41:4 = func.call @g8(%G37#0, %G40#1, %G39#2, %G38#3, %m9, %m14) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G42:4 = func.call @g8(%G38#0, %G37#1, %G40#2, %G39#3, %m11, %m5) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G43:4 = func.call @g8(%G39#0, %G38#1, %G37#2, %G40#3, %m8, %m12) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G44:4 = func.call @g8(%G40#0, %G39#1, %G38#2, %G37#3, %m15, %m1) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G45:4 = func.call @g8(%G41#0, %G42#1, %G43#2, %G44#3, %m13, %m3) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G46:4 = func.call @g8(%G42#0, %G43#1, %G44#2, %G41#3, %m0, %m10) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G47:4 = func.call @g8(%G43#0, %G44#1, %G41#2, %G42#3, %m2, %m6) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G48:4 = func.call @g8(%G44#0, %G41#1, %G42#2, %G43#3, %m4, %m7) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G49:4 = func.call @g8(%G45#0, %G48#1, %G47#2, %G46#3, %m11, %m15) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G50:4 = func.call @g8(%G46#0, %G45#1, %G48#2, %G47#3, %m5, %m0) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G51:4 = func.call @g8(%G47#0, %G46#1, %G45#2, %G48#3, %m1, %m9) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G52:4 = func.call @g8(%G48#0, %G47#1, %G46#2, %G45#3, %m8, %m6) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G53:4 = func.call @g8(%G49#0, %G50#1, %G51#2, %G52#3, %m14, %m10) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G54:4 = func.call @g8(%G50#0, %G51#1, %G52#2, %G49#3, %m2, %m12) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G55:4 = func.call @g8(%G51#0, %G52#1, %G49#2, %G50#3, %m3, %m4) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %G56:4 = func.call @g8(%G52#0, %G49#1, %G50#2, %G51#3, %m7, %m13) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %o0 = arith.xori %G53#0, %G55#2 : vector<8xi32>
    %o1 = arith.xori %G54#0, %G56#2 : vector<8xi32>
    %o2 = arith.xori %G55#0, %G53#2 : vector<8xi32>
    %o3 = arith.xori %G56#0, %G54#2 : vector<8xi32>
    %o4 = arith.xori %G56#1, %G54#3 : vector<8xi32>
    %o5 = arith.xori %G53#1, %G55#3 : vector<8xi32>
    %o6 = arith.xori %G54#1, %G56#3 : vector<8xi32>
    %o7 = arith.xori %G55#1, %G53#3 : vector<8xi32>
    return %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7 : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // Chaining values of the 8 whole chunks at %data (1024 bytes each,
  // chunk counters counter .. counter + 7) under the key words at %key,
  // written to %out (8 x 32 bytes).  Lane i hashes chunk i; each block's
  // message words are transposed from the 8 chunks into lanes.
  func.func private @chunks8(%key: !llvm.ptr, %mode: i32, %data: !llvm.ptr, %counter: i64, %out: !llvm.ptr) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %kp0 = llvm.getelementptr %key[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw0 = llvm.load %kp0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k0 = vector.broadcast %kw0 : i32 to vector<8xi32>
    %kp1 = llvm.getelementptr %key[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw1 = llvm.load %kp1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k1 = vector.broadcast %kw1 : i32 to vector<8xi32>
    %kp2 = llvm.getelementptr %key[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw2 = llvm.load %kp2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k2 = vector.broadcast %kw2 : i32 to vector<8xi32>
    %kp3 = llvm.getelementptr %key[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw3 = llvm.load %kp3 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k3 = vector.broadcast %kw3 : i32 to vector<8xi32>
    %kp4 = llvm.getelementptr %key[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw4 = llvm.load %kp4 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k4 = vector.broadcast %kw4 : i32 to vector<8xi32>
    %kp5 = llvm.getelementptr %key[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw5 = llvm.load %kp5 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k5 = vector.broadcast %kw5 : i32 to vector<8xi32>
    %kp6 = llvm.getelementptr %key[6] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw6 = llvm.load %kp6 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k6 = vector.broadcast %kw6 : i32 to vector<8xi32>
    %kp7 = llvm.getelementptr %key[7] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw7 = llvm.load %kp7 {alignment = 1 : i64} : !llvm.ptr -> i32
    %k7 = vector.broadcast %kw7 : i32 to vector<8xi32>
    %lanes = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xi64>
    %cb = vector.broadcast %counter : i64 to vector<8xi64>
    %ctr = arith.addi %cb, %lanes : vector<8xi64>
    %clo = arith.trunci %ctr : vector<8xi64> to vector<8xi32>
    %s32 = arith.constant dense<32> : vector<8xi64>
    %ctrh = arith.shrui %ctr, %s32 : vector<8xi64>
    %chi = arith.trunci %ctrh : vector<8xi64> to vector<8xi32>
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %z32 = arith.constant 0 : i32
    %c15 = arith.constant 15 : i64
    %h:8 = scf.for %b = %c0 to %c16 step %c1 iter_args(%x0 = %k0, %x1 = %k1, %x2 = %k2, %x3 = %k3, %x4 = %k4, %x5 = %k5, %x6 = %k6, %x7 = %k7) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) : i64 {
      %boff = arith.muli %b, %c64 : i64
      %first = arith.cmpi eq, %b, %c0 : i64
      %last = arith.cmpi eq, %b, %c15 : i64
      %fs = arith.select %first, %one, %z32 : i32
      %fe = arith.select %last, %two, %z32 : i32
      %f0 = arith.ori %mode, %fs : i32
      %f1 = arith.ori %f0, %fe : i32
      %fl = vector.broadcast %f1 : i32 to vector<8xi32>
      %co0_0 = arith.constant 0 : i64
      %ca0_0 = arith.addi %boff, %co0_0 : i64
      %cp0_0 = llvm.getelementptr %data[%ca0_0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_0 = llvm.load %cp0_0 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co0_1 = arith.constant 1024 : i64
      %ca0_1 = arith.addi %boff, %co0_1 : i64
      %cp0_1 = llvm.getelementptr %data[%ca0_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_1 = llvm.load %cp0_1 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co0_2 = arith.constant 2048 : i64
      %ca0_2 = arith.addi %boff, %co0_2 : i64
      %cp0_2 = llvm.getelementptr %data[%ca0_2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_2 = llvm.load %cp0_2 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co0_3 = arith.constant 3072 : i64
      %ca0_3 = arith.addi %boff, %co0_3 : i64
      %cp0_3 = llvm.getelementptr %data[%ca0_3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_3 = llvm.load %cp0_3 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co0_4 = arith.constant 4096 : i64
      %ca0_4 = arith.addi %boff, %co0_4 : i64
      %cp0_4 = llvm.getelementptr %data[%ca0_4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_4 = llvm.load %cp0_4 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co0_5 = arith.constant 5120 : i64
      %ca0_5 = arith.addi %boff, %co0_5 : i64
      %cp0_5 = llvm.getelementptr %data[%ca0_5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_5 = llvm.load %cp0_5 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co0_6 = arith.constant 6144 : i64
      %ca0_6 = arith.addi %boff, %co0_6 : i64
      %cp0_6 = llvm.getelementptr %data[%ca0_6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_6 = llvm.load %cp0_6 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co0_7 = arith.constant 7168 : i64
      %ca0_7 = arith.addi %boff, %co0_7 : i64
      %cp0_7 = llvm.getelementptr %data[%ca0_7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv0_7 = llvm.load %cp0_7 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %T0_a0 = llvm.shufflevector %cv0_0, %cv0_1 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T0_b0 = llvm.shufflevector %cv0_0, %cv0_1 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T0_a1 = llvm.shufflevector %cv0_2, %cv0_3 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T0_b1 = llvm.shufflevector %cv0_2, %cv0_3 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T0_a2 = llvm.shufflevector %cv0_4, %cv0_5 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T0_b2 = llvm.shufflevector %cv0_4, %cv0_5 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T0_a3 = llvm.shufflevector %cv0_6, %cv0_7 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T0_b3 = llvm.shufflevector %cv0_6, %cv0_7 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T0_A0 = llvm.bitcast %T0_a0 : vector<8xi32> to vector<4xi64>
      %T0_B0 = llvm.bitcast %T0_b0 : vector<8xi32> to vector<4xi64>
      %T0_A1 = llvm.bitcast %T0_a1 : vector<8xi32> to vector<4xi64>
      %T0_B1 = llvm.bitcast %T0_b1 : vector<8xi32> to vector<4xi64>
      %T0_A2 = llvm.bitcast %T0_a2 : vector<8xi32> to vector<4xi64>
      %T0_B2 = llvm.bitcast %T0_b2 : vector<8xi32> to vector<4xi64>
      %T0_A3 = llvm.bitcast %T0_a3 : vector<8xi32> to vector<4xi64>
      %T0_B3 = llvm.bitcast %T0_b3 : vector<8xi32> to vector<4xi64>
      %T0_pAl = llvm.shufflevector %T0_A0, %T0_A1 [0, 4, 2, 6] : vector<4xi64>
      %T0_pAh = llvm.shufflevector %T0_A0, %T0_A1 [1, 5, 3, 7] : vector<4xi64>
      %T0_pBl = llvm.shufflevector %T0_B0, %T0_B1 [0, 4, 2, 6] : vector<4xi64>
      %T0_pBh = llvm.shufflevector %T0_B0, %T0_B1 [1, 5, 3, 7] : vector<4xi64>
      %T0_qAl = llvm.shufflevector %T0_A2, %T0_A3 [0, 4, 2, 6] : vector<4xi64>
      %T0_qAh = llvm.shufflevector %T0_A2, %T0_A3 [1, 5, 3, 7] : vector<4xi64>
      %T0_qBl = llvm.shufflevector %T0_B2, %T0_B3 [0, 4, 2, 6] : vector<4xi64>
      %T0_qBh = llvm.shufflevector %T0_B2, %T0_B3 [1, 5, 3, 7] : vector<4xi64>
      %T0_r0 = llvm.shufflevector %T0_pAl, %T0_qAl [0, 1, 4, 5] : vector<4xi64>
      %T0_r4 = llvm.shufflevector %T0_pAl, %T0_qAl [2, 3, 6, 7] : vector<4xi64>
      %T0_r1 = llvm.shufflevector %T0_pAh, %T0_qAh [0, 1, 4, 5] : vector<4xi64>
      %T0_r5 = llvm.shufflevector %T0_pAh, %T0_qAh [2, 3, 6, 7] : vector<4xi64>
      %T0_r2 = llvm.shufflevector %T0_pBl, %T0_qBl [0, 1, 4, 5] : vector<4xi64>
      %T0_r6 = llvm.shufflevector %T0_pBl, %T0_qBl [2, 3, 6, 7] : vector<4xi64>
      %T0_r3 = llvm.shufflevector %T0_pBh, %T0_qBh [0, 1, 4, 5] : vector<4xi64>
      %T0_r7 = llvm.shufflevector %T0_pBh, %T0_qBh [2, 3, 6, 7] : vector<4xi64>
      %T0_t0 = llvm.bitcast %T0_r0 : vector<4xi64> to vector<8xi32>
      %T0_t1 = llvm.bitcast %T0_r1 : vector<4xi64> to vector<8xi32>
      %T0_t2 = llvm.bitcast %T0_r2 : vector<4xi64> to vector<8xi32>
      %T0_t3 = llvm.bitcast %T0_r3 : vector<4xi64> to vector<8xi32>
      %T0_t4 = llvm.bitcast %T0_r4 : vector<4xi64> to vector<8xi32>
      %T0_t5 = llvm.bitcast %T0_r5 : vector<4xi64> to vector<8xi32>
      %T0_t6 = llvm.bitcast %T0_r6 : vector<4xi64> to vector<8xi32>
      %T0_t7 = llvm.bitcast %T0_r7 : vector<4xi64> to vector<8xi32>
      %co1_0 = arith.constant 32 : i64
      %ca1_0 = arith.addi %boff, %co1_0 : i64
      %cp1_0 = llvm.getelementptr %data[%ca1_0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_0 = llvm.load %cp1_0 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co1_1 = arith.constant 1056 : i64
      %ca1_1 = arith.addi %boff, %co1_1 : i64
      %cp1_1 = llvm.getelementptr %data[%ca1_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_1 = llvm.load %cp1_1 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co1_2 = arith.constant 2080 : i64
      %ca1_2 = arith.addi %boff, %co1_2 : i64
      %cp1_2 = llvm.getelementptr %data[%ca1_2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_2 = llvm.load %cp1_2 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co1_3 = arith.constant 3104 : i64
      %ca1_3 = arith.addi %boff, %co1_3 : i64
      %cp1_3 = llvm.getelementptr %data[%ca1_3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_3 = llvm.load %cp1_3 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co1_4 = arith.constant 4128 : i64
      %ca1_4 = arith.addi %boff, %co1_4 : i64
      %cp1_4 = llvm.getelementptr %data[%ca1_4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_4 = llvm.load %cp1_4 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co1_5 = arith.constant 5152 : i64
      %ca1_5 = arith.addi %boff, %co1_5 : i64
      %cp1_5 = llvm.getelementptr %data[%ca1_5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_5 = llvm.load %cp1_5 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co1_6 = arith.constant 6176 : i64
      %ca1_6 = arith.addi %boff, %co1_6 : i64
      %cp1_6 = llvm.getelementptr %data[%ca1_6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_6 = llvm.load %cp1_6 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %co1_7 = arith.constant 7200 : i64
      %ca1_7 = arith.addi %boff, %co1_7 : i64
      %cp1_7 = llvm.getelementptr %data[%ca1_7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cv1_7 = llvm.load %cp1_7 {alignment = 1 : i64} : !llvm.ptr -> vector<8xi32>
      %T1_a0 = llvm.shufflevector %cv1_0, %cv1_1 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T1_b0 = llvm.shufflevector %cv1_0, %cv1_1 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T1_a1 = llvm.shufflevector %cv1_2, %cv1_3 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T1_b1 = llvm.shufflevector %cv1_2, %cv1_3 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T1_a2 = llvm.shufflevector %cv1_4, %cv1_5 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T1_b2 = llvm.shufflevector %cv1_4, %cv1_5 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T1_a3 = llvm.shufflevector %cv1_6, %cv1_7 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
      %T1_b3 = llvm.shufflevector %cv1_6, %cv1_7 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
      %T1_A0 = llvm.bitcast %T1_a0 : vector<8xi32> to vector<4xi64>
      %T1_B0 = llvm.bitcast %T1_b0 : vector<8xi32> to vector<4xi64>
      %T1_A1 = llvm.bitcast %T1_a1 : vector<8xi32> to vector<4xi64>
      %T1_B1 = llvm.bitcast %T1_b1 : vector<8xi32> to vector<4xi64>
      %T1_A2 = llvm.bitcast %T1_a2 : vector<8xi32> to vector<4xi64>
      %T1_B2 = llvm.bitcast %T1_b2 : vector<8xi32> to vector<4xi64>
      %T1_A3 = llvm.bitcast %T1_a3 : vector<8xi32> to vector<4xi64>
      %T1_B3 = llvm.bitcast %T1_b3 : vector<8xi32> to vector<4xi64>
      %T1_pAl = llvm.shufflevector %T1_A0, %T1_A1 [0, 4, 2, 6] : vector<4xi64>
      %T1_pAh = llvm.shufflevector %T1_A0, %T1_A1 [1, 5, 3, 7] : vector<4xi64>
      %T1_pBl = llvm.shufflevector %T1_B0, %T1_B1 [0, 4, 2, 6] : vector<4xi64>
      %T1_pBh = llvm.shufflevector %T1_B0, %T1_B1 [1, 5, 3, 7] : vector<4xi64>
      %T1_qAl = llvm.shufflevector %T1_A2, %T1_A3 [0, 4, 2, 6] : vector<4xi64>
      %T1_qAh = llvm.shufflevector %T1_A2, %T1_A3 [1, 5, 3, 7] : vector<4xi64>
      %T1_qBl = llvm.shufflevector %T1_B2, %T1_B3 [0, 4, 2, 6] : vector<4xi64>
      %T1_qBh = llvm.shufflevector %T1_B2, %T1_B3 [1, 5, 3, 7] : vector<4xi64>
      %T1_r0 = llvm.shufflevector %T1_pAl, %T1_qAl [0, 1, 4, 5] : vector<4xi64>
      %T1_r4 = llvm.shufflevector %T1_pAl, %T1_qAl [2, 3, 6, 7] : vector<4xi64>
      %T1_r1 = llvm.shufflevector %T1_pAh, %T1_qAh [0, 1, 4, 5] : vector<4xi64>
      %T1_r5 = llvm.shufflevector %T1_pAh, %T1_qAh [2, 3, 6, 7] : vector<4xi64>
      %T1_r2 = llvm.shufflevector %T1_pBl, %T1_qBl [0, 1, 4, 5] : vector<4xi64>
      %T1_r6 = llvm.shufflevector %T1_pBl, %T1_qBl [2, 3, 6, 7] : vector<4xi64>
      %T1_r3 = llvm.shufflevector %T1_pBh, %T1_qBh [0, 1, 4, 5] : vector<4xi64>
      %T1_r7 = llvm.shufflevector %T1_pBh, %T1_qBh [2, 3, 6, 7] : vector<4xi64>
      %T1_t0 = llvm.bitcast %T1_r0 : vector<4xi64> to vector<8xi32>
      %T1_t1 = llvm.bitcast %T1_r1 : vector<4xi64> to vector<8xi32>
      %T1_t2 = llvm.bitcast %T1_r2 : vector<4xi64> to vector<8xi32>
      %T1_t3 = llvm.bitcast %T1_r3 : vector<4xi64> to vector<8xi32>
      %T1_t4 = llvm.bitcast %T1_r4 : vector<4xi64> to vector<8xi32>
      %T1_t5 = llvm.bitcast %T1_r5 : vector<4xi64> to vector<8xi32>
      %T1_t6 = llvm.bitcast %T1_r6 : vector<4xi64> to vector<8xi32>
      %T1_t7 = llvm.bitcast %T1_r7 : vector<4xi64> to vector<8xi32>
      %n:8 = func.call @compress8(%x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %T0_t0, %T0_t1, %T0_t2, %T0_t3, %T0_t4, %T0_t5, %T0_t6, %T0_t7, %T1_t0, %T1_t1, %T1_t2, %T1_t3, %T1_t4, %T1_t5, %T1_t6, %T1_t7, %clo, %chi, %fl) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      scf.yield %n#0, %n#1, %n#2, %n#3, %n#4, %n#5, %n#6, %n#7 : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
    }
    %O_a0 = llvm.shufflevector %h#0, %h#1 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %O_b0 = llvm.shufflevector %h#0, %h#1 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %O_a1 = llvm.shufflevector %h#2, %h#3 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %O_b1 = llvm.shufflevector %h#2, %h#3 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %O_a2 = llvm.shufflevector %h#4, %h#5 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %O_b2 = llvm.shufflevector %h#4, %h#5 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %O_a3 = llvm.shufflevector %h#6, %h#7 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %O_b3 = llvm.shufflevector %h#6, %h#7 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %O_A0 = llvm.bitcast %O_a0 : vector<8xi32> to vector<4xi64>
    %O_B0 = llvm.bitcast %O_b0 : vector<8xi32> to vector<4xi64>
    %O_A1 = llvm.bitcast %O_a1 : vector<8xi32> to vector<4xi64>
    %O_B1 = llvm.bitcast %O_b1 : vector<8xi32> to vector<4xi64>
    %O_A2 = llvm.bitcast %O_a2 : vector<8xi32> to vector<4xi64>
    %O_B2 = llvm.bitcast %O_b2 : vector<8xi32> to vector<4xi64>
    %O_A3 = llvm.bitcast %O_a3 : vector<8xi32> to vector<4xi64>
    %O_B3 = llvm.bitcast %O_b3 : vector<8xi32> to vector<4xi64>
    %O_pAl = llvm.shufflevector %O_A0, %O_A1 [0, 4, 2, 6] : vector<4xi64>
    %O_pAh = llvm.shufflevector %O_A0, %O_A1 [1, 5, 3, 7] : vector<4xi64>
    %O_pBl = llvm.shufflevector %O_B0, %O_B1 [0, 4, 2, 6] : vector<4xi64>
    %O_pBh = llvm.shufflevector %O_B0, %O_B1 [1, 5, 3, 7] : vector<4xi64>
    %O_qAl = llvm.shufflevector %O_A2, %O_A3 [0, 4, 2, 6] : vector<4xi64>
    %O_qAh = llvm.shufflevector %O_A2, %O_A3 [1, 5, 3, 7] : vector<4xi64>
    %O_qBl = llvm.shufflevector %O_B2, %O_B3 [0, 4, 2, 6] : vector<4xi64>
    %O_qBh = llvm.shufflevector %O_B2, %O_B3 [1, 5, 3, 7] : vector<4xi64>
    %O_r0 = llvm.shufflevector %O_pAl, %O_qAl [0, 1, 4, 5] : vector<4xi64>
    %O_r4 = llvm.shufflevector %O_pAl, %O_qAl [2, 3, 6, 7] : vector<4xi64>
    %O_r1 = llvm.shufflevector %O_pAh, %O_qAh [0, 1, 4, 5] : vector<4xi64>
    %O_r5 = llvm.shufflevector %O_pAh, %O_qAh [2, 3, 6, 7] : vector<4xi64>
    %O_r2 = llvm.shufflevector %O_pBl, %O_qBl [0, 1, 4, 5] : vector<4xi64>
    %O_r6 = llvm.shufflevector %O_pBl, %O_qBl [2, 3, 6, 7] : vector<4xi64>
    %O_r3 = llvm.shufflevector %O_pBh, %O_qBh [0, 1, 4, 5] : vector<4xi64>
    %O_r7 = llvm.shufflevector %O_pBh, %O_qBh [2, 3, 6, 7] : vector<4xi64>
    %O_t0 = llvm.bitcast %O_r0 : vector<4xi64> to vector<8xi32>
    %O_t1 = llvm.bitcast %O_r1 : vector<4xi64> to vector<8xi32>
    %O_t2 = llvm.bitcast %O_r2 : vector<4xi64> to vector<8xi32>
    %O_t3 = llvm.bitcast %O_r3 : vector<4xi64> to vector<8xi32>
    %O_t4 = llvm.bitcast %O_r4 : vector<4xi64> to vector<8xi32>
    %O_t5 = llvm.bitcast %O_r5 : vector<4xi64> to vector<8xi32>
    %O_t6 = llvm.bitcast %O_r6 : vector<4xi64> to vector<8xi32>
    %O_t7 = llvm.bitcast %O_r7 : vector<4xi64> to vector<8xi32>
    %op0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t0, %op0 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    %op1 = llvm.getelementptr %out[32] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t1, %op1 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    %op2 = llvm.getelementptr %out[64] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t2, %op2 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    %op3 = llvm.getelementptr %out[96] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t3, %op3 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    %op4 = llvm.getelementptr %out[128] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t4, %op4 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    %op5 = llvm.getelementptr %out[160] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t5, %op5 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    %op6 = llvm.getelementptr %out[192] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t6, %op6 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    %op7 = llvm.getelementptr %out[224] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %O_t7, %op7 {alignment = 1 : i64} : vector<8xi32>, !llvm.ptr
    return
  }

  //===-- tree parallelism --------------------------------------------===//

  // CV of the whole chunk at %data with chunk counter %ctr (sequential).
  func.func private @chunk_cv1(%key: !llvm.ptr, %mode: i32, %data: !llvm.ptr, %ctr: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %b64 = arith.constant 64 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %z32 = arith.constant 0 : i32
    %r = llvm.call @memcpy(%out, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.for %b = %c0 to %c16 step %c1 : i64 {
      %o = arith.muli %b, %c64 : i64
      %blk = llvm.getelementptr %data[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %first = arith.cmpi eq, %b, %c0 : i64
      %last = arith.cmpi eq, %b, %c15 : i64
      %fs = arith.select %first, %one, %z32 : i32
      %fe = arith.select %last, %two, %z32 : i32
      %f0 = arith.ori %mode, %fs : i32
      %f1 = arith.ori %f0, %fe : i32
      func.call @b3_compress_cv(%out, %blk, %ctr, %b64, %f1, %out) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr) -> ()
    }
    return
  }

  // CVs of %n whole chunks (32 bytes each to %out): eight lanes while
  // eight remain and the CPU has AVX2, then four lanes, then one by one.
  func.func private @chunks_cv(%key: !llvm.ptr, %mode: i32, %data: !llvm.ptr, %n: i64, %counter: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c5 = arith.constant 5 : i64
    %avx2b = layout.constant @CPUF_AVX2
    %f = func.call @cpu_features() : () -> i64
    %fa = arith.andi %f, %avx2b : i64
    %avx2 = arith.cmpi ne, %fa, %c0 : i64
    %m8 = arith.constant -8 : i64
    %n8a = arith.andi %n, %m8 : i64
    %n8 = arith.select %avx2, %n8a, %c0 : i64
    scf.for %i = %c0 to %n8 step %c8 : i64 {
      %d = arith.shli %i, %c10 : i64
      %dp = llvm.getelementptr %data[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o = arith.shli %i, %c5 : i64
      %op = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ctr = arith.addi %counter, %i : i64
      func.call @chunks8(%key, %mode, %dp, %ctr, %op) : (!llvm.ptr, i32, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    %rest = arith.subi %n, %n8 : i64
    %m4 = arith.constant -4 : i64
    %r4 = arith.andi %rest, %m4 : i64
    %n4 = arith.addi %n8, %r4 : i64
    scf.for %i = %n8 to %n4 step %c4 : i64 {
      %d = arith.shli %i, %c10 : i64
      %dp = llvm.getelementptr %data[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o = arith.shli %i, %c5 : i64
      %op = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ctr = arith.addi %counter, %i : i64
      func.call @chunks4(%key, %mode, %dp, %ctr, %op) : (!llvm.ptr, i32, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    scf.for %i = %n4 to %n step %c1 : i64 {
      %d = arith.shli %i, %c10 : i64
      %dp = llvm.getelementptr %data[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o = arith.shli %i, %c5 : i64
      %op = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ctr = arith.addi %counter, %i : i64
      func.call @chunk_cv1(%key, %mode, %dp, %ctr, %op) : (!llvm.ptr, i32, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    return
  }

  // CV of the parent of the two CVs at %children (64 bytes).
  func.func private @parent_cv(%key: !llvm.ptr, %mode: i32, %children: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %b64 = arith.constant 64 : i32
    %parent = arith.constant 4 : i32
    %fl = arith.ori %mode, %parent : i32
    func.call @b3_compress_cv(%key, %children, %c0, %b64, %fl, %out) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr) -> ()
    return
  }

  // CV of the (non-root) subtree of %n = 2^k >= 2 whole chunks at %data
  // whose first chunk has counter %counter.  Subtrees of B3_LEAF_MAX = 64
  // chunks or fewer are hashed in one leaf group; larger ones split in
  // halves (which bounds the leaf group's CV buffer on the stack).  With
  // %par (b3_update: the tree's top subtree has at least B3_PAR_MIN
  // chunks), every split forks its left half as a stealable task when
  // sched_parallel_ok() holds at that moment; otherwise both halves run
  // here.
  func.func private @b3_subtree(%key: !llvm.ptr, %mode: i32, %data: !llvm.ptr, %n: i64, %counter: i64, %out: !llvm.ptr, %par: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %split = arith.constant 128 : i64 // 2 * B3_LEAF_MAX
    %big = arith.cmpi uge, %n, %split : i64
    scf.if %big {
      %pair = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %right = llvm.getelementptr %pair[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %half = arith.shrui %n, %c1 : i64
      %rb = arith.shli %half, %c10 : i64
      %rd = llvm.getelementptr %data[%rb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rc = arith.addi %counter, %half : i64
      %fork = scf.if %par -> (i1) {
        %ok = func.call @sched_parallel_ok() : () -> i1
        scf.yield %ok : i1
      } else {
        %no = arith.constant false
        scf.yield %no : i1
      }
      scf.if %fork {
        %jsz = layout.size @b3_job
        %job = llvm.alloca %jsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %mode64 = arith.extui %mode : i32 to i64
        layout.store %key, %job, @b3_job::@key : !llvm.ptr, !llvm.ptr
        layout.store %data, %job, @b3_job::@data : !llvm.ptr, !llvm.ptr
        layout.store %half, %job, @b3_job::@nchunks : i64, !llvm.ptr
        layout.store %counter, %job, @b3_job::@counter : i64, !llvm.ptr
        layout.store %mode64, %job, @b3_job::@mode : i64, !llvm.ptr
        layout.store %pair, %job, @b3_job::@out : !llvm.ptr, !llvm.ptr
        %t = work.spawn @b3_subtree_task(%job) batch
        func.call @b3_subtree(%key, %mode, %rd, %half, %rc, %right, %par) : (!llvm.ptr, i32, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
        %null = llvm.mlir.zero : !llvm.ptr
        %none = llvm.icmp "eq" %t, %null : !llvm.ptr
        // No memory for a task: the left half runs here.
        scf.if %none {
          func.call @b3_subtree(%key, %mode, %data, %half, %counter, %pair, %par) : (!llvm.ptr, i32, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
        } else {
          %x = work.join %t
        }
      } else {
        func.call @b3_subtree(%key, %mode, %data, %half, %counter, %pair, %par) : (!llvm.ptr, i32, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
        func.call @b3_subtree(%key, %mode, %rd, %half, %rc, %right, %par) : (!llvm.ptr, i32, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
      }
      func.call @parent_cv(%key, %mode, %pair, %out) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> ()
    } else {
      %bytes = arith.shli %n, %c5 : i64
      %cvs = llvm.alloca %bytes x i8 {alignment = 32 : i64} : (i64) -> !llvm.ptr
      func.call @chunks_cv(%key, %mode, %data, %n, %counter, %cvs) : (!llvm.ptr, i32, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
      // Pairwise parents, level by level, in place.
      %fin = scf.while (%m = %n) : (i64) -> i64 {
        %more = arith.cmpi ugt, %m, %c1 : i64
        scf.condition(%more) %m : i64
      } do {
      ^bb0(%m: i64):
        %h = arith.shrui %m, %c1 : i64
        scf.for %j = %c0 to %h step %c1 : i64 {
          %src0 = arith.muli %j, %c64 : i64
          %sp = llvm.getelementptr %cvs[%src0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d = arith.shli %j, %c5 : i64
          %dp = llvm.getelementptr %cvs[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @parent_cv(%key, %mode, %sp, %dp) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %h : i64
      }
      %r = llvm.call @memcpy(%out, %cvs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // Task body: the left half of a forked subtree (which may fork again).
  func.func private @b3_subtree_task(%job: !llvm.ptr) -> i64 {
    %key = layout.load %job, @b3_job::@key : !llvm.ptr -> !llvm.ptr
    %data = layout.load %job, @b3_job::@data : !llvm.ptr -> !llvm.ptr
    %n = layout.load %job, @b3_job::@nchunks : !llvm.ptr -> i64
    %ctr = layout.load %job, @b3_job::@counter : !llvm.ptr -> i64
    %mode64 = layout.load %job, @b3_job::@mode : !llvm.ptr -> i64
    %out = layout.load %job, @b3_job::@out : !llvm.ptr -> !llvm.ptr
    %mode = arith.trunci %mode64 : i64 to i32
    %par = arith.constant true
    func.call @b3_subtree(%key, %mode, %data, %n, %ctr, %out, %par) : (!llvm.ptr, i32, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  // At a chunk boundary with %left bytes to come: the number of chunks of
  // the subtree to hash now (a power of two aligned to the chunk counter,
  // leaving at least one byte), or 0 or 1 for the sequential path.
  func.func private @subtree_chunks(%counter: i64, %left: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c63 = arith.constant 63 : i64
    %l1 = arith.subi %left, %c1 : i64
    %nch = arith.shrui %l1, %c10 : i64
    %none = arith.cmpi eq, %nch, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %lz = math.ctlz %nch : i64
      %lg = arith.subi %c63, %lz : i64
      %p = arith.shli %c1, %lg : i64
      %fit = scf.while (%s = %p) : (i64) -> i64 {
        %m = arith.subi %s, %c1 : i64
        %mis = arith.andi %m, %counter : i64
        %bad = arith.cmpi ne, %mis, %c0 : i64
        scf.condition(%bad) %s : i64
      } do {
      ^bb0(%s: i64):
        %h = arith.shrui %s, %c1 : i64
        scf.yield %h : i64
      }
      scf.yield %fit : i64
    }
    return %r : i64
  }

  // Hasher with the 32-byte key %key (little-endian words) and mode flags.
  func.func private @b3_setup(%h: !llvm.ptr, %key: !llvm.ptr, %mode: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %r = llvm.call @memcpy(%h, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %fp = llvm.getelementptr %h[88] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %mode, %fp : i64, !llvm.ptr
    %slp = llvm.getelementptr %h[96] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %c0, %slp : i64, !llvm.ptr
    func.call @b3_chunk_reset(%h, %c0) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @blake3_init(%h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %iv = llvm.mlir.addressof @b3_iv : !llvm.ptr
    func.call @b3_setup(%h, %iv, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // keyed_hash: the 32-byte key, as eight little-endian words, replaces the
  // IV and every compression carries KEYED_HASH (16).  The hasher then holds
  // the key; callers wipe it.
  func.func @blake3_init_keyed(%h: !llvm.ptr, %key: !llvm.ptr) {
    %kh = arith.constant 16 : i64
    func.call @b3_setup(%h, %key, %kh) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Context key = hash of the context string under DERIVE_KEY_CONTEXT (32);
  // key material is then hashed with that key under DERIVE_KEY_MATERIAL (64).
  func.func @blake3_init_derive_key(%h: !llvm.ptr, %context: !llvm.ptr, %clen: i64) {
    %c32 = arith.constant 32 : i64
    %dkc = arith.constant 32 : i64
    %dkm = arith.constant 64 : i64
    %z = arith.constant 0 : i8
    %iv = llvm.mlir.addressof @b3_iv : !llvm.ptr
    %ck = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @b3_setup(%h, %iv, %dkc) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_update(%h, %context, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%h, %ck, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @b3_setup(%h, %ck, %dkm) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%ck, %c32) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @blake3_update(%h: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %par = arith.constant true
    func.call @b3_update(%h, %data, %n, %par) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return
  }

  // blake3_update; with %par a subtree of at least B3_PAR_MIN chunks is
  // hashed as a tree of tasks (b3_subtree).
  func.func private @b3_update(%h: !llvm.ptr, %data: !llvm.ptr, %n: i64, %par: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c112 = arith.constant 112 : i64
    %c1024 = arith.constant 1024 : i64
    %c10 = arith.constant 10 : i64
    %ccp = llvm.getelementptr %h[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %blp = llvm.getelementptr %h[72] : (!llvm.ptr) -> !llvm.ptr, i8
    %bcp = llvm.getelementptr %h[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %o = llvm.alloca %c112 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %cv = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %end:2 = scf.while (%src = %data, %left = %n) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = arith.cmpi ne, %left, %c0 : i64
      scf.condition(%more) %src, %left : !llvm.ptr, i64
    } do {
    ^bb0(%src: !llvm.ptr, %left: i64):
      %bc = llvm.load %bcp : !llvm.ptr -> i64
      %bl = llvm.load %blp : !llvm.ptr -> i64
      %bcb = arith.shli %bc, %c6 : i64
      %clen = arith.addi %bcb, %bl : i64
      %full = arith.cmpi eq, %clen, %c1024 : i64
      %len2 = scf.if %full -> (i64) {
        func.call @b3_chunk_output(%h, %o) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @b3_output_cv(%o, %cv) : (!llvm.ptr, !llvm.ptr) -> ()
        %ctr = llvm.load %ccp : !llvm.ptr -> i64
        %total = arith.addi %ctr, %c1 : i64
        func.call @b3_add_chunk_cv(%h, %cv, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @b3_chunk_reset(%h, %total) : (!llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %clen : i64
      }
      // At a chunk boundary, a whole subtree at once (tree parallelism).
      %boundary = arith.cmpi eq, %len2, %c0 : i64
      %ctr0 = llvm.load %ccp : !llvm.ptr -> i64
      %sub0 = func.call @subtree_chunks(%ctr0, %left) : (i64, i64) -> i64
      %c2s = arith.constant 2 : i64
      %wide = arith.cmpi uge, %sub0, %c2s : i64
      %tree = arith.andi %boundary, %wide : i1
      %take = scf.if %tree -> (i64) {
        %mode = func.call @b3_mode(%h) : (!llvm.ptr) -> i32
        %parmin = layout.constant @B3_PAR_MIN
        %big = arith.cmpi uge, %sub0, %parmin : i64
        %fork = arith.andi %par, %big : i1
        func.call @b3_subtree(%h, %mode, %src, %sub0, %ctr0, %cv, %fork) : (!llvm.ptr, i32, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
        %c63 = arith.constant 63 : i64
        %lz = math.ctlz %sub0 : i64
        %k = arith.subi %c63, %lz : i64
        %total = arith.addi %ctr0, %sub0 : i64
        %lvl = arith.shrui %total, %k : i64
        func.call @b3_add_chunk_cv(%h, %cv, %lvl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @b3_chunk_reset(%h, %total) : (!llvm.ptr, i64) -> ()
        %bytes = arith.shli %sub0, %c10 : i64
        scf.yield %bytes : i64
      } else {
        %want = arith.subi %c1024, %len2 : i64
        %t = arith.minui %want, %left : i64
        func.call @b3_chunk_update(%h, %src, %t) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield %t : i64
      }
      %src2 = llvm.getelementptr %src[%take] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left2 = arith.subi %left, %take : i64
      scf.yield %src2, %left2 : !llvm.ptr, i64
    }
    return
  }

  func.func @blake3_finalize(%h: !llvm.ptr, %out: !llvm.ptr, %outlen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c112 = arith.constant 112 : i64
    %root = arith.constant 8 : i32
    %slp = llvm.getelementptr %h[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %stack = llvm.getelementptr %h[168] : (!llvm.ptr) -> !llvm.ptr, i8
    %o = llvm.alloca %c112 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %pair = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %blk = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %right = llvm.getelementptr %pair[32] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @b3_chunk_output(%h, %o) : (!llvm.ptr, !llvm.ptr) -> ()
    %sl = llvm.load %slp : !llvm.ptr -> i64
    scf.for %i = %c0 to %sl step %c1 : i64 {
      %top = arith.subi %sl, %i : i64
      %idx = arith.subi %top, %c1 : i64
      %off = arith.shli %idx, %c5 : i64
      %left = llvm.getelementptr %stack[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @b3_output_cv(%o, %right) : (!llvm.ptr, !llvm.ptr) -> ()
      %r = llvm.call @memcpy(%pair, %left, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @b3_parent_output(%h, %pair, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %ob = llvm.getelementptr %o[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %olp = llvm.getelementptr %o[104] : (!llvm.ptr) -> !llvm.ptr, i8
    %ofp = llvm.getelementptr %o[108] : (!llvm.ptr) -> !llvm.ptr, i8
    %bl = llvm.load %olp : !llvm.ptr -> i32
    %fl = llvm.load %ofp : !llvm.ptr -> i32
    %rfl = arith.ori %fl, %root : i32
    %o63 = arith.constant 63 : i64
    %ol63 = arith.addi %outlen, %o63 : i64
    %c6 = arith.constant 6 : i64
    %nblk = arith.shrui %ol63, %c6 : i64
    scf.for %k = %c0 to %nblk step %c1 : i64 {
      func.call @b3_compress_xof(%o, %ob, %k, %bl, %rfl, %blk) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr) -> ()
      %off = arith.shli %k, %c6 : i64
      %rem = arith.subi %outlen, %off : i64
      %n = arith.minui %rem, %c64 : i64
      %dst = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @memcpy(%dst, %blk, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // One-shot hash.  An input too short to hold a subtree of B3_PAR_MIN
  // chunks (at most B3_PAR_MIN KiB: the subtree must leave a byte for the
  // root) can never fork and takes the sequential entry.
  func.func @blake3_digest(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %pm = layout.constant @B3_PAR_MIN
    %c10 = arith.constant 10 : i64
    %min = arith.shli %pm, %c10 : i64
    %small = arith.cmpi ule, %n, %min : i64
    scf.if %small {
      func.call @blake3_digest_seq(%out, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      %par = arith.constant true
      func.call @b3_digest(%out, %data, %n, %par) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    }
    return
  }

  // blake3_digest on the calling CPU only (algo.hash blake3 in a
  // continuation below B3_PAR_MIN KiB, ring0-expand-work).
  func.func @blake3_digest_seq(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %par = arith.constant false
    func.call @b3_digest(%out, %data, %n, %par) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return
  }

  func.func private @b3_digest(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64, %par: i1) {
    %c32 = arith.constant 32 : i64
    %c1896 = arith.constant 1896 : i64
    %h = llvm.alloca %c1896 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blake3_init(%h) : (!llvm.ptr) -> ()
    func.call @b3_update(%h, %data, %n, %par) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    func.call @blake3_finalize(%h, %out, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // One-shot keyed_hash (32-byte output), forking like blake3_digest; the
  // hasher, which holds the key, is wiped.
  func.func @blake3_keyed_hash(%out: !llvm.ptr, %key: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c32 = arith.constant 32 : i64
    %c1896 = arith.constant 1896 : i64
    %pm = layout.constant @B3_PAR_MIN
    %c10 = arith.constant 10 : i64
    %min = arith.shli %pm, %c10 : i64
    %par = arith.cmpi ugt, %n, %min : i64
    %h = llvm.alloca %c1896 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blake3_init_keyed(%h, %key) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @b3_update(%h, %data, %n, %par) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    func.call @blake3_finalize(%h, %out, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%h, %c1896) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @blake3_derive_key(%context: !llvm.ptr, %clen: i64, %km: !llvm.ptr, %kmlen: i64, %out: !llvm.ptr, %outlen: i64) {
    %c1896 = arith.constant 1896 : i64
    %h = llvm.alloca %c1896 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blake3_init_derive_key(%h, %context, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_update(%h, %km, %kmlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%h, %out, %outlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%h, %c1896) : (!llvm.ptr, i64) -> ()
    return
  }
}
