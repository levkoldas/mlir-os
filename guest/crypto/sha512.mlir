// SHA-512 and SHA-384 (FIPS 180-4 sections 6.4 and 6.5).  Streaming API
// over an explicit 208-byte context plus one-shot helpers; digests are the
// FIPS byte string (big-endian words).  SHA-384 is SHA-512 with its own
// initial value, truncated to 48 bytes.
//
//   context: [0,64) H0..H7 (u64), [64] total input bytes (u64),
//            [72] buffered byte count (u64), [80,208) partial block
//   sha512_init(ctx) / sha384_init(ctx)
//   sha512_update(ctx, data, len)             (both variants)
//   sha512_final(ctx, out64) / sha384_final(ctx, out48)   wipe ctx
//   sha512_digest(out64, data, len) / sha384_digest(out48, data, len)
//
// Time O(n) (80 rounds per 128-byte block), space O(1): the message
// schedules of two blocks and their K_t + W_t, 2 x 40 256-bit vectors
// (2560 bytes) on the stack.  Messages up to 2^64 - 1 bytes.
// Compression: consecutive blocks in pairs whose two schedules share the
// halves of 256-bit vectors (four schedule words per operation on AVX2,
// two SSE2 halves on baseline x86-64), computed two round groups ahead
// inside the first block's rounds (Gueron and Krasnov, "Fast SHA-512
// Implementations on Intel Architecture Processors", 2012; OpenSSL
// sha512-x86_64.pl AVX2 path); rounds eight per loop iteration with the
// working variables renamed.
module {
  llvm.mlir.global internal constant @sha512_k(dense<[4794697086780616226, 8158064640168781261, -5349999486874862801, -1606136188198331460, 4131703408338449720, 6480981068601479193, -7908458776815382629, -6116909921290321640, -2880145864133508542, 1334009975649890238, 2608012711638119052, 6128411473006802146, 8268148722764581231, -9160688886553864527, -7215885187991268811, -4495734319001033068, -1973867731355612462, -1171420211273849373, 1135362057144423861, 2597628984639134821, 3308224258029322869, 5365058923640841347, 6679025012923562964, 8573033837759648693, -7476448914759557205, -6327057829258317296, -5763719355590565569, -4658551843659510044, -4116276920077217854, -3051310485924567259, 489312712824947311, 1452737877330783856, 2861767655752347644, 3322285676063803686, 5560940570517711597, 5996557281743188959, 7280758554555802590, 8532644243296465576, -9096487096722542874, -7894198246740708037, -6719396339535248540, -6333637450476146687, -4446306890439682159, -4076793802049405392, -3345356375505022440, -2983346525034927856, -860691631967231958, 1182934255886127544, 1847814050463011016, 2177327727835720531, 2830643537854262169, 3796741975233480872, 4115178125766777443, 5681478168544905931, 6601373596472566643, 7507060721942968483, 8399075790359081724, 8693463985226723168, -8878714635349349518, -8302665154208450068, -8016688836872298968, -6606660893046293015, -4685533653050689259, -4147400797238176981, -3880063495543823972, -3348786107499101689, -1523767162380948706, -757361751448694408, 500013540394364858, 748580250866718886, 1242879168328830382, 1977374033974150939, 2944078676154940804, 3659926193048069267, 4368137639120453308, 4836135668995329356, 5532061633213252278, 6448918945643986474, 6902733635092675308, 7801388544844847127]> : tensor<80xi64>) {alignment = 64 : i64} : !llvm.array<80 x i64>
  llvm.mlir.global internal constant @sha512_iv(dense<[7640891576956012808, -4942790177534073029, 4354685564936845355, -6534734903238641935, 5840696475078001361, -7276294671716946913, 2270897969802886507, 6620516959819538809]> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @sha384_iv(dense<[-3766243637369397544, 7105036623409894663, -7973340178411365097, 1526699215303891257, 7436329637833083697, -8163818279084223215, -2662702644619276377, 5167115440072839076]> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)

  func.func private @rotr(%x: i64, %n: i64) -> i64 {
    %r = llvm.intr.fshr(%x, %x, %n) : (i64, i64, i64) -> i64
    return %r : i64
  }

  // One round (FIPS 180-4 §6.4.2 step 3) with K_t + W_t = wk[i], returning
  // (d + T1, T1 + T2), the new e and a; the caller renames the other six.
  func.func private @rnd(%a: i64, %b: i64, %c: i64, %d: i64, %e: i64, %f: i64, %g: i64, %h: i64, %wk: !llvm.ptr, %i: i64) -> (i64, i64) {
    %c14 = arith.constant 14 : i64
    %c18 = arith.constant 18 : i64
    %c28 = arith.constant 28 : i64
    %c34 = arith.constant 34 : i64
    %c39 = arith.constant 39 : i64
    %c41 = arith.constant 41 : i64
    %e14 = func.call @rotr(%e, %c14) : (i64, i64) -> i64
    %e18 = func.call @rotr(%e, %c18) : (i64, i64) -> i64
    %e41 = func.call @rotr(%e, %c41) : (i64, i64) -> i64
    %ex = arith.xori %e14, %e18 : i64
    %bs1 = arith.xori %ex, %e41 : i64
    %fg = arith.xori %f, %g : i64
    %efg = arith.andi %e, %fg : i64
    %ch = arith.xori %g, %efg : i64
    %kp = llvm.getelementptr %wk[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %kw = llvm.load %kp : !llvm.ptr -> i64
    %t0 = arith.addi %h, %bs1 : i64
    %t1a = arith.addi %t0, %ch : i64
    %t1 = arith.addi %t1a, %kw : i64
    %a28 = func.call @rotr(%a, %c28) : (i64, i64) -> i64
    %a34 = func.call @rotr(%a, %c34) : (i64, i64) -> i64
    %a39 = func.call @rotr(%a, %c39) : (i64, i64) -> i64
    %ax = arith.xori %a28, %a34 : i64
    %bs0 = arith.xori %ax, %a39 : i64
    %ab = arith.xori %a, %b : i64
    %bc = arith.xori %b, %c : i64
    %m = arith.andi %ab, %bc : i64
    %maj = arith.xori %m, %b : i64
    %t2 = arith.addi %bs0, %maj : i64
    %na = arith.addi %t1, %t2 : i64
    %ne = arith.addi %d, %t1 : i64
    return %ne, %na : i64, i64
  }

  // Schedule pair j (8 <= j < 40) of two blocks at once (FIPS 180-4
  // §6.4.2 step 1): wv[j] = {W0_2j, W0_2j+1, W1_2j, W1_2j+1} from wv[j-8],
  // wv[j-7], wv[j-4], wv[j-3], wv[j-1] (W_t-16 / W_t-15 / W_t-7 / W_t-2;
  // the odd-offset pairs by a per-half lane shift, vpalignr), and wk[j] =
  // wv[j] + {K_2j, K_2j+1} in both halves.
  func.func private @vsched(%wv: !llvm.ptr, %wk: !llvm.ptr, %k: !llvm.ptr, %j: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %v1 = arith.constant dense<1> : vector<4xi64>
    %v3 = arith.constant dense<3> : vector<4xi64>
    %v6 = arith.constant dense<6> : vector<4xi64>
    %v7 = arith.constant dense<7> : vector<4xi64>
    %v8 = arith.constant dense<8> : vector<4xi64>
    %v19 = arith.constant dense<19> : vector<4xi64>
    %v45 = arith.constant dense<45> : vector<4xi64>
    %v56 = arith.constant dense<56> : vector<4xi64>
    %v61 = arith.constant dense<61> : vector<4xi64>
    %v63 = arith.constant dense<63> : vector<4xi64>
    %j8 = arith.subi %j, %c8 : i64
    %j7 = arith.subi %j, %c7 : i64
    %j4 = arith.subi %j, %c4 : i64
    %j3 = arith.subi %j, %c3 : i64
    %j1 = arith.subi %j, %c1 : i64
    %p16 = llvm.getelementptr %wv[%j8] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
    %p14 = llvm.getelementptr %wv[%j7] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
    %p8 = llvm.getelementptr %wv[%j4] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
    %p6 = llvm.getelementptr %wv[%j3] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
    %p2 = llvm.getelementptr %wv[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
    %x16 = llvm.load %p16 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %x14 = llvm.load %p14 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %x8 = llvm.load %p8 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %x6 = llvm.load %p6 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %x2 = llvm.load %p2 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %y = vector.shuffle %x16, %x14 [1, 4, 3, 6] : vector<4xi64>, vector<4xi64>
    %z = vector.shuffle %x8, %x6 [1, 4, 3, 6] : vector<4xi64>, vector<4xi64>
    // s0(y) = ROTR1 ^ ROTR8 ^ SHR7
    %ya = arith.shrui %y, %v1 : vector<4xi64>
    %yb = arith.shli %y, %v63 : vector<4xi64>
    %yr1 = arith.ori %ya, %yb : vector<4xi64>
    %yc = arith.shrui %y, %v8 : vector<4xi64>
    %yd = arith.shli %y, %v56 : vector<4xi64>
    %yr8 = arith.ori %yc, %yd : vector<4xi64>
    %ye = arith.shrui %y, %v7 : vector<4xi64>
    %s0a = arith.xori %yr1, %yr8 : vector<4xi64>
    %s0 = arith.xori %s0a, %ye : vector<4xi64>
    // s1(x2) = ROTR19 ^ ROTR61 ^ SHR6
    %xa = arith.shrui %x2, %v19 : vector<4xi64>
    %xb = arith.shli %x2, %v45 : vector<4xi64>
    %xr19 = arith.ori %xa, %xb : vector<4xi64>
    %xc = arith.shrui %x2, %v61 : vector<4xi64>
    %xd = arith.shli %x2, %v3 : vector<4xi64>
    %xr61 = arith.ori %xc, %xd : vector<4xi64>
    %xe = arith.shrui %x2, %v6 : vector<4xi64>
    %s1a = arith.xori %xr19, %xr61 : vector<4xi64>
    %s1 = arith.xori %s1a, %xe : vector<4xi64>
    %u0 = arith.addi %x16, %s0 : vector<4xi64>
    %u1 = arith.addi %z, %s1 : vector<4xi64>
    %w = arith.addi %u0, %u1 : vector<4xi64>
    %pw = llvm.getelementptr %wv[%j] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
    llvm.store %w, %pw {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    func.call @addk(%wk, %k, %j, %w) : (!llvm.ptr, !llvm.ptr, i64, vector<4xi64>) -> ()
    return
  }

  // wk[j] = w + {K_2j, K_2j+1, K_2j, K_2j+1}.
  func.func private @addk(%wk: !llvm.ptr, %k: !llvm.ptr, %j: i64, %w: vector<4xi64>) {
    %c2 = arith.constant 2 : i64
    %j2 = arith.muli %j, %c2 : i64
    %kp = llvm.getelementptr %k[%j2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k2 = llvm.load %kp {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
    %k4 = vector.shuffle %k2, %k2 [0, 1, 0, 1] : vector<2xi64>, vector<2xi64>
    %s = arith.addi %w, %k4 : vector<4xi64>
    %p = llvm.getelementptr %wk[%j] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
    llvm.store %s, %p {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    return
  }

  // 80 rounds of the block in half %lane (0 or 2) of wk on the state %h,
  // then h += state.  Eight rounds per iteration with the variables
  // renamed instead of shifted, so the loop carries no register moves;
  // round t's b ^ c is round t - 1's a ^ b, which LLVM reuses (Maj =
  // ((a ^ b) & (b ^ c)) ^ b).  K_t + W_t of round t is i64 word
  // 2 t - (t & 1) + lane of wk.  With %sched the iteration for rounds
  // t..t+7 also computes schedule pairs t/2 + 8 .. t/2 + 11 (two
  // iterations ahead, independent of the working variables, so they fill
  // issue slots the round chain leaves idle).
  func.func private @rounds(%h: !llvm.ptr, %wv: !llvm.ptr, %wk: !llvm.ptr, %k: !llvm.ptr, %lane: i64, %sched: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %h1p = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %h2p = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %h3p = llvm.getelementptr %h[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %h4p = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %h5p = llvm.getelementptr %h[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %h6p = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %h7p = llvm.getelementptr %h[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %a = llvm.load %h : !llvm.ptr -> i64
    %bb = llvm.load %h1p : !llvm.ptr -> i64
    %c = llvm.load %h2p : !llvm.ptr -> i64
    %d = llvm.load %h3p : !llvm.ptr -> i64
    %e = llvm.load %h4p : !llvm.ptr -> i64
    %f = llvm.load %h5p : !llvm.ptr -> i64
    %g = llvm.load %h6p : !llvm.ptr -> i64
    %hh = llvm.load %h7p : !llvm.ptr -> i64
    %r:8 = scf.for %t = %c0 to %c80 step %c8 iter_args(%va = %a, %vb = %bb, %vc = %c, %vd = %d, %ve = %e, %vf = %f, %vg = %g, %vh = %hh) -> (i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %early = arith.cmpi ult, %t, %c64 : i64
      %ahead = arith.andi %sched, %early : i1
      scf.if %ahead {
        %th = arith.shrui %t, %c1 : i64
        %j0 = arith.addi %th, %c8 : i64
        %j1 = arith.addi %j0, %c4 : i64
        scf.for %j = %j0 to %j1 step %c1 : i64 {
          func.call @vsched(%wv, %wk, %k, %j) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
      %t2 = arith.muli %t, %c2 : i64
      %i0 = arith.addi %t2, %lane : i64
      %i1 = arith.addi %i0, %c1 : i64
      %i2 = arith.addi %i0, %c4 : i64
      %i3 = arith.addi %i0, %c5 : i64
      %i4 = arith.addi %i0, %c8 : i64
      %i5 = arith.addi %i0, %c9 : i64
      %i6 = arith.addi %i0, %c12 : i64
      %i7 = arith.addi %i0, %c13 : i64
      %d0, %h0 = func.call @rnd(%va, %vb, %vc, %vd, %ve, %vf, %vg, %vh, %wk, %i0) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %c1n, %g1 = func.call @rnd(%h0, %va, %vb, %vc, %d0, %ve, %vf, %vg, %wk, %i1) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %b2, %f2 = func.call @rnd(%g1, %h0, %va, %vb, %c1n, %d0, %ve, %vf, %wk, %i2) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %a3, %e3 = func.call @rnd(%f2, %g1, %h0, %va, %b2, %c1n, %d0, %ve, %wk, %i3) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %h4, %d4 = func.call @rnd(%e3, %f2, %g1, %h0, %a3, %b2, %c1n, %d0, %wk, %i4) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %g5, %c5n = func.call @rnd(%d4, %e3, %f2, %g1, %h4, %a3, %b2, %c1n, %wk, %i5) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %f6, %b6 = func.call @rnd(%c5n, %d4, %e3, %f2, %g5, %h4, %a3, %b2, %wk, %i6) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %e7, %a7 = func.call @rnd(%b6, %c5n, %d4, %e3, %f6, %g5, %h4, %a3, %wk, %i7) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      scf.yield %a7, %b6, %c5n, %d4, %e7, %f6, %g5, %h4 : i64, i64, i64, i64, i64, i64, i64, i64
    }
    %n0 = arith.addi %a, %r#0 : i64
    %n1 = arith.addi %bb, %r#1 : i64
    %n2 = arith.addi %c, %r#2 : i64
    %n3 = arith.addi %d, %r#3 : i64
    %n4 = arith.addi %e, %r#4 : i64
    %n5 = arith.addi %f, %r#5 : i64
    %n6 = arith.addi %g, %r#6 : i64
    %n7 = arith.addi %hh, %r#7 : i64
    llvm.store %n0, %h : i64, !llvm.ptr
    llvm.store %n1, %h1p : i64, !llvm.ptr
    llvm.store %n2, %h2p : i64, !llvm.ptr
    llvm.store %n3, %h3p : i64, !llvm.ptr
    llvm.store %n4, %h4p : i64, !llvm.ptr
    llvm.store %n5, %h5p : i64, !llvm.ptr
    llvm.store %n6, %h6p : i64, !llvm.ptr
    llvm.store %n7, %h7p : i64, !llvm.ptr
    return
  }

  // Compresses %nblk consecutive 128-byte blocks at %p into the state %h,
  // two at a time: the message schedules of blocks 2i and 2i + 1 share
  // 256-bit vectors (block 2i in the low half), computed during block 2i's
  // rounds; block 2i + 1's rounds then only read wk.  A last odd block
  // fills both halves with itself.  The two-block vector schedule is the
  // structure of Gueron and Krasnov's AVX2 SHA-512 (OpenSSL
  // sha512-x86_64.pl, "AVX2" path).
  func.func private @sha512_blocks(%h: !llvm.ptr, %p: !llvm.ptr, %nblk: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c256 = arith.constant 256 : i64
    %lane1 = arith.constant 2 : i64
    %true = arith.constant true
    %false = arith.constant false
    %k = llvm.mlir.addressof @sha512_k : !llvm.ptr
    %wv = llvm.alloca %c40 x vector<4xi64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %wk = llvm.alloca %c40 x vector<4xi64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %n1 = arith.addi %nblk, %c1 : i64
    %npair = arith.shrui %n1, %c1 : i64
    scf.for %q = %c0 to %npair step %c1 : i64 {
      %qo = arith.muli %q, %c256 : i64
      %b0 = llvm.getelementptr %p[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q2 = arith.muli %q, %c2 : i64
      %q21 = arith.addi %q2, %c1 : i64
      %two = arith.cmpi ult, %q21, %nblk : i64
      %b1n = llvm.getelementptr %b0[128] : (!llvm.ptr) -> !llvm.ptr, i8
      %b1 = llvm.select %two, %b1n, %b0 : i1, !llvm.ptr
      scf.for %j = %c0 to %c8 step %c1 : i64 {
        %o = arith.muli %j, %c16 : i64
        %s0 = llvm.getelementptr %b0[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s1 = llvm.getelementptr %b1[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l0 = llvm.load %s0 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
        %l1 = llvm.load %s1 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
        %l = vector.shuffle %l0, %l1 [0, 1, 2, 3] : vector<2xi64>, vector<2xi64>
        %w = llvm.intr.bswap(%l) : (vector<4xi64>) -> vector<4xi64>
        %pw = llvm.getelementptr %wv[%j] : (!llvm.ptr, i64) -> !llvm.ptr, vector<4xi64>
        llvm.store %w, %pw {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
        func.call @addk(%wk, %k, %j, %w) : (!llvm.ptr, !llvm.ptr, i64, vector<4xi64>) -> ()
      }
      func.call @rounds(%h, %wv, %wk, %k, %c0, %true) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> ()
      scf.if %two {
        func.call @rounds(%h, %wv, %wk, %k, %lane1, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> ()
      }
    }
    return
  }

  func.func private @sha512_start(%ctx: !llvm.ptr, %iv: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %r = llvm.call @memcpy(%ctx, %iv, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tp = llvm.getelementptr %ctx[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[72] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %c0, %tp : i64, !llvm.ptr
    llvm.store %c0, %lp : i64, !llvm.ptr
    return
  }

  func.func @sha512_init(%ctx: !llvm.ptr) {
    %iv = llvm.mlir.addressof @sha512_iv : !llvm.ptr
    func.call @sha512_start(%ctx, %iv) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @sha384_init(%ctx: !llvm.ptr) {
    %iv = llvm.mlir.addressof @sha384_iv : !llvm.ptr
    func.call @sha512_start(%ctx, %iv) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @sha512_update(%ctx: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %tp = llvm.getelementptr %ctx[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[72] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %ctx[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %total = llvm.load %tp : !llvm.ptr -> i64
    %total1 = arith.addi %total, %n : i64
    llvm.store %total1, %tp : i64, !llvm.ptr
    %have = llvm.load %lp : !llvm.ptr -> i64
    // Top up a partial block first; %mid is the buffered count afterwards.
    %partial = arith.cmpi ne, %have, %c0 : i64
    %room = arith.subi %c128, %have : i64
    %fill = arith.minui %room, %n : i64
    %take = arith.select %partial, %fill, %c0 : i64
    %mid = scf.if %partial -> (i64) {
      %dst = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @memcpy(%dst, %data, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %now = arith.addi %have, %take : i64
      %full = arith.cmpi eq, %now, %c128 : i64
      %one = arith.constant 1 : i64
      %left = scf.if %full -> (i64) {
        func.call @sha512_blocks(%ctx, %buf, %one) : (!llvm.ptr, !llvm.ptr, i64) -> ()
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
    %nblk = arith.shrui %rest, %c7 : i64
    func.call @sha512_blocks(%ctx, %src, %nblk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tail = arith.andi %rest, %c127 : i64
    %done = arith.subi %rest, %tail : i64
    %tsrc = llvm.getelementptr %src[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tdst = llvm.getelementptr %buf[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.call @memcpy(%tdst, %tsrc, %tail) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %left2 = arith.addi %mid, %tail : i64
    llvm.store %left2, %lp : i64, !llvm.ptr
    return
  }

  // Pads, writes the first %words big-endian state words to %out, wipes ctx.
  func.func private @sha512_finish(%ctx: !llvm.ptr, %out: !llvm.ptr, %words: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c61 = arith.constant 61 : i64
    %c112 = arith.constant 112 : i64
    %c128 = arith.constant 128 : i64
    %c208 = arith.constant 208 : i64
    %z = arith.constant 0 : i8
    %x80 = arith.constant -128 : i8
    %tp = llvm.getelementptr %ctx[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[72] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %ctx[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %total = llvm.load %tp : !llvm.ptr -> i64
    %have = llvm.load %lp : !llvm.ptr -> i64
    %mp = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %x80, %mp : i8, !llvm.ptr
    %pos = arith.addi %have, %c1 : i64
    %spill = arith.cmpi ugt, %pos, %c112 : i64
    %start = scf.if %spill -> (i64) {
      %zp = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %zn = arith.subi %c128, %pos : i64
      %r = llvm.call @memset(%zp, %z, %zn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      func.call @sha512_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %pos : i64
    }
    %zp2 = llvm.getelementptr %buf[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %zn2 = arith.subi %c112, %start : i64
    %r2 = llvm.call @memset(%zp2, %z, %zn2) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    // 128-bit big-endian bit length: high word total >> 61, low word total << 3.
    %hi = arith.shrui %total, %c61 : i64
    %lo = arith.shli %total, %c3 : i64
    %hibe = llvm.intr.bswap(%hi) : (i64) -> i64
    %lobe = llvm.intr.bswap(%lo) : (i64) -> i64
    %hip = llvm.getelementptr %buf[112] : (!llvm.ptr) -> !llvm.ptr, i8
    %lop = llvm.getelementptr %buf[120] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %hibe, %hip {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %lobe, %lop {alignment = 1 : i64} : i64, !llvm.ptr
    func.call @sha512_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %words step %c1 : i64 {
      %hp = llvm.getelementptr %ctx[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %hv = llvm.load %hp : !llvm.ptr -> i64
      %be = llvm.intr.bswap(%hv) : (i64) -> i64
      %off = arith.muli %i, %c8 : i64
      %op = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %be, %op {alignment = 1 : i64} : i64, !llvm.ptr
    }
    llvm.call @ct_wipe(%ctx, %c208) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @sha512_final(%ctx: !llvm.ptr, %out: !llvm.ptr) {
    %c8 = arith.constant 8 : i64
    func.call @sha512_finish(%ctx, %out, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @sha384_final(%ctx: !llvm.ptr, %out: !llvm.ptr) {
    %c6 = arith.constant 6 : i64
    func.call @sha512_finish(%ctx, %out, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @sha512_digest(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c208 = arith.constant 208 : i64
    %ctx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha512_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha512_update(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha512_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @sha384_digest(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c208 = arith.constant 208 : i64
    %ctx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha384_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha512_update(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha384_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
}
