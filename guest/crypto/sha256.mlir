// SHA-256 (FIPS 180-4 section 6.2).  Streaming API over an explicit
// 112-byte context plus a one-shot helper; digests are the FIPS byte string
// (big-endian words).
//
//   context: [0,32) H0..H7 (u32), [32] total input bytes (u64),
//            [40] buffered byte count (u64), [48,112) partial block
//   sha256_init(ctx)
//   sha256_update(ctx, data, len)
//   sha256_final(ctx, out32)      pads, writes the digest, wipes ctx
//   sha256_digest(out32, data, len)
//
// Compression selects its implementation by CPU feature (core/cpufeat.mlir,
// CPUF_SHA): the SHA extensions (SHA256RNDS2/MSG1/MSG2, two rounds per
// instruction, the message schedule four words per step) or the scalar
// FIPS 180-4 round function.  Time O(n) (64 rounds per 64-byte block),
// space O(1): a 64-word message schedule on the stack on the scalar path.
// Messages up to 2^61 - 1 bytes.
module {
  llvm.mlir.global internal constant @sha256_k(dense<[1116352408, 1899447441, -1245643825, -373957723, 961987163, 1508970993, -1841331548, -1424204075, -670586216, 310598401, 607225278, 1426881987, 1925078388, -2132889090, -1680079193, -1046744716, -459576895, -272742522, 264347078, 604807628, 770255983, 1249150122, 1555081692, 1996064986, -1740746414, -1473132947, -1341970488, -1084653625, -958395405, -710438585, 113926993, 338241895, 666307205, 773529912, 1294757372, 1396182291, 1695183700, 1986661051, -2117940946, -1838011259, -1564481375, -1474664885, -1035236496, -949202525, -778901479, -694614492, -200395387, 275423344, 430227734, 506948616, 659060556, 883997877, 958139571, 1322822218, 1537002063, 1747873779, 1955562222, 2024104815, -2067236844, -1933114872, -1866530822, -1538233109, -1090935817, -965641998]> : tensor<64xi32>) {alignment = 64 : i64} : !llvm.array<64 x i32>
  llvm.mlir.global internal constant @sha256_iv(dense<[1779033703, -1150833019, 1013904242, -1521486534, 1359893119, -1694144372, 528734635, 1541459225]> : tensor<8xi32>) {alignment = 32 : i64} : !llvm.array<8 x i32>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @cpu_features() -> i64

  func.func private @rotr(%x: i32, %n: i32) -> i32 {
    %r = llvm.intr.fshr(%x, %x, %n) : (i32, i32, i32) -> i32
    return %r : i32
  }

  // Compresses %nblk consecutive 64-byte blocks at %p into the state %h.
  func.func private @sha256_blocks(%h: !llvm.ptr, %p: !llvm.ptr, %nblk: i64) {
    %bit = layout.constant @CPUF_SHA
    %f = func.call @cpu_features() : () -> i64
    %m = arith.andi %f, %bit : i64
    %c0 = arith.constant 0 : i64
    %ni = arith.cmpi ne, %m, %c0 : i64
    scf.if %ni {
      llvm.call @sha256_blocks_ni(%h, %p, %nblk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      func.call @sha256_blocks_scalar(%h, %p, %nblk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // Compresses %nblk blocks with the SHA extensions (Gulley et al., "Intel
  // SHA Extensions: New Instructions Supporting the Secure Hash Algorithm
  // on Intel Architecture Processors", Intel 2013): the state is held as
  // the lane vectors {F,E,B,A} and {H,G,D,C} that SHA256RNDS2 updates two
  // rounds at a time, and SHA256MSG1/MSG2 compute four message-schedule
  // words per step.
  llvm.func internal @sha256_blocks_ni(%h: !llvm.ptr, %p: !llvm.ptr, %nblk: i64) attributes {target_features = #llvm.target_features<["+sha", "+ssse3"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %k = llvm.mlir.addressof @sha256_k : !llvm.ptr
    %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %hv0 = llvm.load %h {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %hv1 = llvm.load %h4 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %st0 = llvm.shufflevector %hv0, %hv1 [5, 4, 1, 0] : vector<4xi32>
    %st1 = llvm.shufflevector %hv0, %hv1 [7, 6, 3, 2] : vector<4xi32>
    %kp0 = llvm.getelementptr %k[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv0 = llvm.load %kp0 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp1 = llvm.getelementptr %k[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv1 = llvm.load %kp1 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp2 = llvm.getelementptr %k[8] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv2 = llvm.load %kp2 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp3 = llvm.getelementptr %k[12] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv3 = llvm.load %kp3 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp4 = llvm.getelementptr %k[16] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv4 = llvm.load %kp4 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp5 = llvm.getelementptr %k[20] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv5 = llvm.load %kp5 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp6 = llvm.getelementptr %k[24] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv6 = llvm.load %kp6 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp7 = llvm.getelementptr %k[28] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv7 = llvm.load %kp7 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp8 = llvm.getelementptr %k[32] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv8 = llvm.load %kp8 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp9 = llvm.getelementptr %k[36] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv9 = llvm.load %kp9 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp10 = llvm.getelementptr %k[40] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv10 = llvm.load %kp10 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp11 = llvm.getelementptr %k[44] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv11 = llvm.load %kp11 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp12 = llvm.getelementptr %k[48] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv12 = llvm.load %kp12 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp13 = llvm.getelementptr %k[52] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv13 = llvm.load %kp13 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp14 = llvm.getelementptr %k[56] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv14 = llvm.load %kp14 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %kp15 = llvm.getelementptr %k[60] : (!llvm.ptr) -> !llvm.ptr, i32
    %kv15 = llvm.load %kp15 {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %fin:2 = scf.for %b = %c0 to %nblk step %c1 iter_args(%s0 = %st0, %s1 = %st1) -> (vector<4xi32>, vector<4xi32>) : i64 {
      %boff = arith.muli %b, %c64 : i64
      %blk = llvm.getelementptr %p[%boff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mp0 = llvm.getelementptr %blk[0] : (!llvm.ptr) -> !llvm.ptr, i8
      %mb0 = llvm.load %mp0 {alignment = 1 : i64} : !llvm.ptr -> vector<16xi8>
      %ms0 = llvm.shufflevector %mb0, %mb0 [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12] : vector<16xi8>
      %x0 = llvm.bitcast %ms0 : vector<16xi8> to vector<4xi32>
      %wk0 = arith.addi %x0, %kv0 : vector<4xi32>
      %n1_0 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%s1, %s0, %wk0) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh0 = llvm.shufflevector %wk0, %wk0 [2, 3, 0, 0] : vector<4xi32>
      %n0_0 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%s0, %n1_0, %wh0) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %mp1 = llvm.getelementptr %blk[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %mb1 = llvm.load %mp1 {alignment = 1 : i64} : !llvm.ptr -> vector<16xi8>
      %ms1 = llvm.shufflevector %mb1, %mb1 [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12] : vector<16xi8>
      %x1 = llvm.bitcast %ms1 : vector<16xi8> to vector<4xi32>
      %wk1 = arith.addi %x1, %kv1 : vector<4xi32>
      %n1_1 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_0, %n0_0, %wk1) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh1 = llvm.shufflevector %wk1, %wk1 [2, 3, 0, 0] : vector<4xi32>
      %n0_1 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_0, %n1_1, %wh1) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %mp2 = llvm.getelementptr %blk[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %mb2 = llvm.load %mp2 {alignment = 1 : i64} : !llvm.ptr -> vector<16xi8>
      %ms2 = llvm.shufflevector %mb2, %mb2 [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12] : vector<16xi8>
      %x2 = llvm.bitcast %ms2 : vector<16xi8> to vector<4xi32>
      %wk2 = arith.addi %x2, %kv2 : vector<4xi32>
      %n1_2 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_1, %n0_1, %wk2) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh2 = llvm.shufflevector %wk2, %wk2 [2, 3, 0, 0] : vector<4xi32>
      %n0_2 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_1, %n1_2, %wh2) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %mp3 = llvm.getelementptr %blk[48] : (!llvm.ptr) -> !llvm.ptr, i8
      %mb3 = llvm.load %mp3 {alignment = 1 : i64} : !llvm.ptr -> vector<16xi8>
      %ms3 = llvm.shufflevector %mb3, %mb3 [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12] : vector<16xi8>
      %x3 = llvm.bitcast %ms3 : vector<16xi8> to vector<4xi32>
      %wk3 = arith.addi %x3, %kv3 : vector<4xi32>
      %n1_3 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_2, %n0_2, %wk3) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh3 = llvm.shufflevector %wk3, %wk3 [2, 3, 0, 0] : vector<4xi32>
      %n0_3 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_2, %n1_3, %wh3) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_4 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x0, %x1) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_4 = llvm.shufflevector %x2, %x3 [1, 2, 3, 4] : vector<4xi32>
      %sum_4 = arith.addi %m1_4, %al_4 : vector<4xi32>
      %x4 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_4, %x3) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk4 = arith.addi %x4, %kv4 : vector<4xi32>
      %n1_4 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_3, %n0_3, %wk4) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh4 = llvm.shufflevector %wk4, %wk4 [2, 3, 0, 0] : vector<4xi32>
      %n0_4 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_3, %n1_4, %wh4) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_5 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x1, %x2) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_5 = llvm.shufflevector %x3, %x4 [1, 2, 3, 4] : vector<4xi32>
      %sum_5 = arith.addi %m1_5, %al_5 : vector<4xi32>
      %x5 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_5, %x4) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk5 = arith.addi %x5, %kv5 : vector<4xi32>
      %n1_5 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_4, %n0_4, %wk5) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh5 = llvm.shufflevector %wk5, %wk5 [2, 3, 0, 0] : vector<4xi32>
      %n0_5 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_4, %n1_5, %wh5) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_6 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x2, %x3) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_6 = llvm.shufflevector %x4, %x5 [1, 2, 3, 4] : vector<4xi32>
      %sum_6 = arith.addi %m1_6, %al_6 : vector<4xi32>
      %x6 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_6, %x5) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk6 = arith.addi %x6, %kv6 : vector<4xi32>
      %n1_6 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_5, %n0_5, %wk6) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh6 = llvm.shufflevector %wk6, %wk6 [2, 3, 0, 0] : vector<4xi32>
      %n0_6 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_5, %n1_6, %wh6) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_7 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x3, %x4) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_7 = llvm.shufflevector %x5, %x6 [1, 2, 3, 4] : vector<4xi32>
      %sum_7 = arith.addi %m1_7, %al_7 : vector<4xi32>
      %x7 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_7, %x6) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk7 = arith.addi %x7, %kv7 : vector<4xi32>
      %n1_7 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_6, %n0_6, %wk7) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh7 = llvm.shufflevector %wk7, %wk7 [2, 3, 0, 0] : vector<4xi32>
      %n0_7 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_6, %n1_7, %wh7) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_8 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x4, %x5) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_8 = llvm.shufflevector %x6, %x7 [1, 2, 3, 4] : vector<4xi32>
      %sum_8 = arith.addi %m1_8, %al_8 : vector<4xi32>
      %x8 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_8, %x7) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk8 = arith.addi %x8, %kv8 : vector<4xi32>
      %n1_8 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_7, %n0_7, %wk8) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh8 = llvm.shufflevector %wk8, %wk8 [2, 3, 0, 0] : vector<4xi32>
      %n0_8 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_7, %n1_8, %wh8) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_9 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x5, %x6) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_9 = llvm.shufflevector %x7, %x8 [1, 2, 3, 4] : vector<4xi32>
      %sum_9 = arith.addi %m1_9, %al_9 : vector<4xi32>
      %x9 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_9, %x8) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk9 = arith.addi %x9, %kv9 : vector<4xi32>
      %n1_9 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_8, %n0_8, %wk9) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh9 = llvm.shufflevector %wk9, %wk9 [2, 3, 0, 0] : vector<4xi32>
      %n0_9 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_8, %n1_9, %wh9) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_10 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x6, %x7) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_10 = llvm.shufflevector %x8, %x9 [1, 2, 3, 4] : vector<4xi32>
      %sum_10 = arith.addi %m1_10, %al_10 : vector<4xi32>
      %x10 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_10, %x9) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk10 = arith.addi %x10, %kv10 : vector<4xi32>
      %n1_10 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_9, %n0_9, %wk10) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh10 = llvm.shufflevector %wk10, %wk10 [2, 3, 0, 0] : vector<4xi32>
      %n0_10 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_9, %n1_10, %wh10) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_11 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x7, %x8) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_11 = llvm.shufflevector %x9, %x10 [1, 2, 3, 4] : vector<4xi32>
      %sum_11 = arith.addi %m1_11, %al_11 : vector<4xi32>
      %x11 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_11, %x10) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk11 = arith.addi %x11, %kv11 : vector<4xi32>
      %n1_11 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_10, %n0_10, %wk11) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh11 = llvm.shufflevector %wk11, %wk11 [2, 3, 0, 0] : vector<4xi32>
      %n0_11 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_10, %n1_11, %wh11) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_12 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x8, %x9) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_12 = llvm.shufflevector %x10, %x11 [1, 2, 3, 4] : vector<4xi32>
      %sum_12 = arith.addi %m1_12, %al_12 : vector<4xi32>
      %x12 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_12, %x11) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk12 = arith.addi %x12, %kv12 : vector<4xi32>
      %n1_12 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_11, %n0_11, %wk12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh12 = llvm.shufflevector %wk12, %wk12 [2, 3, 0, 0] : vector<4xi32>
      %n0_12 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_11, %n1_12, %wh12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_13 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x9, %x10) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_13 = llvm.shufflevector %x11, %x12 [1, 2, 3, 4] : vector<4xi32>
      %sum_13 = arith.addi %m1_13, %al_13 : vector<4xi32>
      %x13 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_13, %x12) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk13 = arith.addi %x13, %kv13 : vector<4xi32>
      %n1_13 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_12, %n0_12, %wk13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh13 = llvm.shufflevector %wk13, %wk13 [2, 3, 0, 0] : vector<4xi32>
      %n0_13 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_12, %n1_13, %wh13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_14 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x10, %x11) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_14 = llvm.shufflevector %x12, %x13 [1, 2, 3, 4] : vector<4xi32>
      %sum_14 = arith.addi %m1_14, %al_14 : vector<4xi32>
      %x14 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_14, %x13) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk14 = arith.addi %x14, %kv14 : vector<4xi32>
      %n1_14 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_13, %n0_13, %wk14) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh14 = llvm.shufflevector %wk14, %wk14 [2, 3, 0, 0] : vector<4xi32>
      %n0_14 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_13, %n1_14, %wh14) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %m1_15 = llvm.call_intrinsic "llvm.x86.sha256msg1"(%x11, %x12) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %al_15 = llvm.shufflevector %x13, %x14 [1, 2, 3, 4] : vector<4xi32>
      %sum_15 = arith.addi %m1_15, %al_15 : vector<4xi32>
      %x15 = llvm.call_intrinsic "llvm.x86.sha256msg2"(%sum_15, %x14) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wk15 = arith.addi %x15, %kv15 : vector<4xi32>
      %n1_15 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n1_14, %n0_14, %wk15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %wh15 = llvm.shufflevector %wk15, %wk15 [2, 3, 0, 0] : vector<4xi32>
      %n0_15 = llvm.call_intrinsic "llvm.x86.sha256rnds2"(%n0_14, %n1_15, %wh15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
      %f0 = arith.addi %n0_15, %s0 : vector<4xi32>
      %f1 = arith.addi %n1_15, %s1 : vector<4xi32>
      scf.yield %f0, %f1 : vector<4xi32>, vector<4xi32>
    }
    %o0 = llvm.shufflevector %fin#0, %fin#1 [3, 2, 7, 6] : vector<4xi32>
    %o1 = llvm.shufflevector %fin#0, %fin#1 [1, 0, 5, 4] : vector<4xi32>
    llvm.store %o0, %h {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
    llvm.store %o1, %h4 {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
    llvm.return
  }

  // The FIPS 180-4 §6.2.2 round function, one round per step.
  func.func private @sha256_blocks_scalar(%h: !llvm.ptr, %p: !llvm.ptr, %nblk: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %r2 = arith.constant 2 : i32
    %r3 = arith.constant 3 : i32
    %r6 = arith.constant 6 : i32
    %r7 = arith.constant 7 : i32
    %r10 = arith.constant 10 : i32
    %r11 = arith.constant 11 : i32
    %r13 = arith.constant 13 : i32
    %r17 = arith.constant 17 : i32
    %r18 = arith.constant 18 : i32
    %r19 = arith.constant 19 : i32
    %r22 = arith.constant 22 : i32
    %r25 = arith.constant 25 : i32
    %ones = arith.constant -1 : i32
    %k = llvm.mlir.addressof @sha256_k : !llvm.ptr
    %w = llvm.alloca %c64 x i32 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h1p = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %h2p = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %h3p = llvm.getelementptr %h[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %h4p = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %h5p = llvm.getelementptr %h[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %h6p = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i32
    %h7p = llvm.getelementptr %h[7] : (!llvm.ptr) -> !llvm.ptr, i32
    scf.for %b = %c0 to %nblk step %c1 : i64 {
      %boff = arith.muli %b, %c64 : i64
      %blk = llvm.getelementptr %p[%boff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %t = %c0 to %c16 step %c1 : i64 {
        %off = arith.muli %t, %c4 : i64
        %src = llvm.getelementptr %blk[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %le = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i32
        %be = llvm.intr.bswap(%le) : (i32) -> i32
        %dst = llvm.getelementptr %w[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %be, %dst : i32, !llvm.ptr
      }
      scf.for %t = %c16 to %c64 step %c1 : i64 {
        %i15 = arith.subi %t, %c15 : i64
        %i2 = arith.subi %t, %c2 : i64
        %i16 = arith.subi %t, %c16 : i64
        %i7 = arith.subi %t, %c7 : i64
        %p15 = llvm.getelementptr %w[%i15] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p2 = llvm.getelementptr %w[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p16 = llvm.getelementptr %w[%i16] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p7 = llvm.getelementptr %w[%i7] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %w15 = llvm.load %p15 : !llvm.ptr -> i32
        %w2 = llvm.load %p2 : !llvm.ptr -> i32
        %w16 = llvm.load %p16 : !llvm.ptr -> i32
        %w7 = llvm.load %p7 : !llvm.ptr -> i32
        %a0 = func.call @rotr(%w15, %r7) : (i32, i32) -> i32
        %a1 = func.call @rotr(%w15, %r18) : (i32, i32) -> i32
        %a2 = arith.shrui %w15, %r3 : i32
        %a01 = arith.xori %a0, %a1 : i32
        %s0 = arith.xori %a01, %a2 : i32
        %b0 = func.call @rotr(%w2, %r17) : (i32, i32) -> i32
        %b1 = func.call @rotr(%w2, %r19) : (i32, i32) -> i32
        %b2 = arith.shrui %w2, %r10 : i32
        %b01 = arith.xori %b0, %b1 : i32
        %s1 = arith.xori %b01, %b2 : i32
        %u0 = arith.addi %w16, %s0 : i32
        %u1 = arith.addi %u0, %w7 : i32
        %u2 = arith.addi %u1, %s1 : i32
        %dst = llvm.getelementptr %w[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %u2, %dst : i32, !llvm.ptr
      }
      %a = llvm.load %h : !llvm.ptr -> i32
      %bb = llvm.load %h1p : !llvm.ptr -> i32
      %c = llvm.load %h2p : !llvm.ptr -> i32
      %d = llvm.load %h3p : !llvm.ptr -> i32
      %e = llvm.load %h4p : !llvm.ptr -> i32
      %f = llvm.load %h5p : !llvm.ptr -> i32
      %g = llvm.load %h6p : !llvm.ptr -> i32
      %hh = llvm.load %h7p : !llvm.ptr -> i32
      %r:8 = scf.for %t = %c0 to %c64 step %c1 iter_args(%va = %a, %vb = %bb, %vc = %c, %vd = %d, %ve = %e, %vf = %f, %vg = %g, %vh = %hh) -> (i32, i32, i32, i32, i32, i32, i32, i32) : i64 {
        %e6 = func.call @rotr(%ve, %r6) : (i32, i32) -> i32
        %e11 = func.call @rotr(%ve, %r11) : (i32, i32) -> i32
        %e25 = func.call @rotr(%ve, %r25) : (i32, i32) -> i32
        %ex = arith.xori %e6, %e11 : i32
        %bs1 = arith.xori %ex, %e25 : i32
        %fg = arith.xori %vf, %vg : i32
        %efg = arith.andi %ve, %fg : i32
        %ch = arith.xori %vg, %efg : i32
        %kp = llvm.getelementptr %k[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %kt = llvm.load %kp : !llvm.ptr -> i32
        %wp = llvm.getelementptr %w[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %wt = llvm.load %wp : !llvm.ptr -> i32
        %t0 = arith.addi %vh, %bs1 : i32
        %t1a = arith.addi %t0, %ch : i32
        %t1b = arith.addi %t1a, %kt : i32
        %t1 = arith.addi %t1b, %wt : i32
        %a2r = func.call @rotr(%va, %r2) : (i32, i32) -> i32
        %a13 = func.call @rotr(%va, %r13) : (i32, i32) -> i32
        %a22 = func.call @rotr(%va, %r22) : (i32, i32) -> i32
        %ax = arith.xori %a2r, %a13 : i32
        %bs0 = arith.xori %ax, %a22 : i32
        %aob = arith.ori %va, %vb : i32
        %caob = arith.andi %vc, %aob : i32
        %aab = arith.andi %va, %vb : i32
        %maj = arith.ori %aab, %caob : i32
        %t2 = arith.addi %bs0, %maj : i32
        %na = arith.addi %t1, %t2 : i32
        %ne = arith.addi %vd, %t1 : i32
        scf.yield %na, %va, %vb, %vc, %ne, %ve, %vf, %vg : i32, i32, i32, i32, i32, i32, i32, i32
      }
      %n0 = arith.addi %a, %r#0 : i32
      %n1 = arith.addi %bb, %r#1 : i32
      %n2 = arith.addi %c, %r#2 : i32
      %n3 = arith.addi %d, %r#3 : i32
      %n4 = arith.addi %e, %r#4 : i32
      %n5 = arith.addi %f, %r#5 : i32
      %n6 = arith.addi %g, %r#6 : i32
      %n7 = arith.addi %hh, %r#7 : i32
      llvm.store %n0, %h : i32, !llvm.ptr
      llvm.store %n1, %h1p : i32, !llvm.ptr
      llvm.store %n2, %h2p : i32, !llvm.ptr
      llvm.store %n3, %h3p : i32, !llvm.ptr
      llvm.store %n4, %h4p : i32, !llvm.ptr
      llvm.store %n5, %h5p : i32, !llvm.ptr
      llvm.store %n6, %h6p : i32, !llvm.ptr
      llvm.store %n7, %h7p : i32, !llvm.ptr
    }
    return
  }

  func.func @sha256_init(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %iv = llvm.mlir.addressof @sha256_iv : !llvm.ptr
    %r = llvm.call @memcpy(%ctx, %iv, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tp = llvm.getelementptr %ctx[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[40] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %c0, %tp : i64, !llvm.ptr
    llvm.store %c0, %lp : i64, !llvm.ptr
    return
  }

  func.func @sha256_update(%ctx: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %tp = llvm.getelementptr %ctx[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %ctx[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %total = llvm.load %tp : !llvm.ptr -> i64
    %total1 = arith.addi %total, %n : i64
    llvm.store %total1, %tp : i64, !llvm.ptr
    %have = llvm.load %lp : !llvm.ptr -> i64
    // Top up a partial block first; %mid is the buffered count afterwards.
    %partial = arith.cmpi ne, %have, %c0 : i64
    %room = arith.subi %c64, %have : i64
    %fill = arith.minui %room, %n : i64
    %take = arith.select %partial, %fill, %c0 : i64
    %mid = scf.if %partial -> (i64) {
      %dst = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @memcpy(%dst, %data, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %now = arith.addi %have, %take : i64
      %full = arith.cmpi eq, %now, %c64 : i64
      %one = arith.constant 1 : i64
      %left = scf.if %full -> (i64) {
        func.call @sha256_blocks(%ctx, %buf, %one) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %now : i64
      }
      scf.yield %left : i64
    } else {
      scf.yield %c0 : i64
    }
    %rest = arith.subi %n, %take : i64
    %src = llvm.getelementptr %data[%take] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nblk = arith.shrui %rest, %c6 : i64
    func.call @sha256_blocks(%ctx, %src, %nblk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tail = arith.andi %rest, %c63 : i64
    %done = arith.subi %rest, %tail : i64
    %tsrc = llvm.getelementptr %src[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tdst = llvm.getelementptr %buf[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.call @memcpy(%tdst, %tsrc, %tail) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %left2 = arith.addi %mid, %tail : i64
    llvm.store %left2, %lp : i64, !llvm.ptr
    return
  }

  func.func @sha256_final(%ctx: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c112 = arith.constant 112 : i64
    %z = arith.constant 0 : i8
    %x80 = arith.constant -128 : i8
    %tp = llvm.getelementptr %ctx[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %ctx[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %total = llvm.load %tp : !llvm.ptr -> i64
    %have = llvm.load %lp : !llvm.ptr -> i64
    %mp = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %x80, %mp : i8, !llvm.ptr
    %pos = arith.addi %have, %c1 : i64
    %spill = arith.cmpi ugt, %pos, %c56 : i64
    %start = scf.if %spill -> (i64) {
      %zp = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %zn = arith.subi %c64, %pos : i64
      %r = llvm.call @memset(%zp, %z, %zn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      func.call @sha256_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %pos : i64
    }
    %zp2 = llvm.getelementptr %buf[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %zn2 = arith.subi %c56, %start : i64
    %r2 = llvm.call @memset(%zp2, %z, %zn2) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %bits = arith.shli %total, %c3 : i64
    %bitsbe = llvm.intr.bswap(%bits) : (i64) -> i64
    %lenp = llvm.getelementptr %buf[56] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %bitsbe, %lenp {alignment = 1 : i64} : i64, !llvm.ptr
    func.call @sha256_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %hp = llvm.getelementptr %ctx[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %hv = llvm.load %hp : !llvm.ptr -> i32
      %be = llvm.intr.bswap(%hv) : (i32) -> i32
      %off = arith.muli %i, %c4 : i64
      %op = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %be, %op {alignment = 1 : i64} : i32, !llvm.ptr
    }
    llvm.call @ct_wipe(%ctx, %c112) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @sha256_digest(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c112 = arith.constant 112 : i64
    %ctx = llvm.alloca %c112 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha256_update(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha256_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
}
