// SHA-1 (FIPS 180-4 sections 5.1.1, 5.3.1, 6.1).  Streaming API over an
// explicit 104-byte context plus a one-shot helper; digests are the FIPS
// byte string (big-endian words).  SHA-1 is broken for collision
// resistance; it is here for protocols that fix it, e.g. the WebSocket
// accept key (RFC 6455 section 4.2.2).
//
//   context: [0,20) H0..H4 (u32), [24] total input bytes (u64),
//            [32] buffered byte count (u64), [40,104) partial block
//   sha1_init(ctx)
//   sha1_update(ctx, data, len)
//   sha1_final(ctx, out20)        pads, writes the digest, wipes ctx
//   sha1_digest(out20, data, len)
//
// Time O(n) (80 rounds per 64-byte block, section 6.1.2), space O(1): an
// 80-word message schedule on the stack.  Messages up to 2^61 - 1 bytes.
module {
  // Section 5.3.1 initial hash value.
  llvm.mlir.global internal constant @sha1_iv(dense<[1732584193, -271733879, -1732584194, 271733878, -1009589776]> : tensor<5xi32>) {alignment = 32 : i64} : !llvm.array<5 x i32>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)

  func.func private @rotl(%x: i32, %n: i32) -> i32 {
    %r = llvm.intr.fshl(%x, %x, %n) : (i32, i32, i32) -> i32
    return %r : i32
  }

  // f_t(b, c, d) + K_t for round t (section 4.1.1, 4.2.1).
  func.func private @fk(%t: i64, %b: i32, %c: i32, %d: i32) -> i32 {
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c60 = arith.constant 60 : i64
    %k0 = arith.constant 1518500249 : i32
    %k1 = arith.constant 1859775393 : i32
    %k2 = arith.constant -1894007588 : i32
    %k3 = arith.constant -899497514 : i32
    // Ch(b, c, d) = (b & c) ^ (~b & d) = d ^ (b & (c ^ d))
    %cd = arith.xori %c, %d : i32
    %bcd = arith.andi %b, %cd : i32
    %ch = arith.xori %d, %bcd : i32
    // Parity(b, c, d)
    %par = arith.xori %b, %cd : i32
    // Maj(b, c, d) = (b & c) | (d & (b | c))
    %bc = arith.andi %b, %c : i32
    %borc = arith.ori %b, %c : i32
    %dbc = arith.andi %d, %borc : i32
    %maj = arith.ori %bc, %dbc : i32
    %r0 = arith.addi %ch, %k0 : i32
    %r1 = arith.addi %par, %k1 : i32
    %r2 = arith.addi %maj, %k2 : i32
    %r3 = arith.addi %par, %k3 : i32
    %lt20 = arith.cmpi ult, %t, %c20 : i64
    %lt40 = arith.cmpi ult, %t, %c40 : i64
    %lt60 = arith.cmpi ult, %t, %c60 : i64
    %s60 = arith.select %lt60, %r2, %r3 : i32
    %s40 = arith.select %lt40, %r1, %s60 : i32
    %s20 = arith.select %lt20, %r0, %s40 : i32
    return %s20 : i32
  }

  // Compresses %nblk consecutive 64-byte blocks at %p into the state %h
  // (section 6.1.2).
  func.func private @sha1_blocks(%h: !llvm.ptr, %p: !llvm.ptr, %nblk: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %r1 = arith.constant 1 : i32
    %r5 = arith.constant 5 : i32
    %r30 = arith.constant 30 : i32
    %w = llvm.alloca %c80 x i32 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h1p = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %h2p = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %h3p = llvm.getelementptr %h[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %h4p = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i32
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
      // W_t = ROTL1(W_t-3 ^ W_t-8 ^ W_t-14 ^ W_t-16)
      scf.for %t = %c16 to %c80 step %c1 : i64 {
        %i3 = arith.subi %t, %c3 : i64
        %i8 = arith.subi %t, %c8 : i64
        %i14 = arith.subi %t, %c14 : i64
        %i16 = arith.subi %t, %c16 : i64
        %p3 = llvm.getelementptr %w[%i3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p8 = llvm.getelementptr %w[%i8] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p14 = llvm.getelementptr %w[%i14] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p16 = llvm.getelementptr %w[%i16] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %w3 = llvm.load %p3 : !llvm.ptr -> i32
        %w8 = llvm.load %p8 : !llvm.ptr -> i32
        %w14 = llvm.load %p14 : !llvm.ptr -> i32
        %w16 = llvm.load %p16 : !llvm.ptr -> i32
        %x0 = arith.xori %w3, %w8 : i32
        %x1 = arith.xori %x0, %w14 : i32
        %x2 = arith.xori %x1, %w16 : i32
        %x3 = func.call @rotl(%x2, %r1) : (i32, i32) -> i32
        %dst = llvm.getelementptr %w[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %x3, %dst : i32, !llvm.ptr
      }
      %a = llvm.load %h : !llvm.ptr -> i32
      %bb = llvm.load %h1p : !llvm.ptr -> i32
      %c = llvm.load %h2p : !llvm.ptr -> i32
      %d = llvm.load %h3p : !llvm.ptr -> i32
      %e = llvm.load %h4p : !llvm.ptr -> i32
      %r:5 = scf.for %t = %c0 to %c80 step %c1 iter_args(%va = %a, %vb = %bb, %vc = %c, %vd = %d, %ve = %e) -> (i32, i32, i32, i32, i32) : i64 {
        %a5 = func.call @rotl(%va, %r5) : (i32, i32) -> i32
        %f = func.call @fk(%t, %vb, %vc, %vd) : (i64, i32, i32, i32) -> i32
        %wp = llvm.getelementptr %w[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %wt = llvm.load %wp : !llvm.ptr -> i32
        %t0 = arith.addi %a5, %f : i32
        %t1 = arith.addi %t0, %ve : i32
        %tt = arith.addi %t1, %wt : i32
        %b30 = func.call @rotl(%vb, %r30) : (i32, i32) -> i32
        scf.yield %tt, %va, %b30, %vc, %vd : i32, i32, i32, i32, i32
      }
      %n0 = arith.addi %a, %r#0 : i32
      %n1 = arith.addi %bb, %r#1 : i32
      %n2 = arith.addi %c, %r#2 : i32
      %n3 = arith.addi %d, %r#3 : i32
      %n4 = arith.addi %e, %r#4 : i32
      llvm.store %n0, %h : i32, !llvm.ptr
      llvm.store %n1, %h1p : i32, !llvm.ptr
      llvm.store %n2, %h2p : i32, !llvm.ptr
      llvm.store %n3, %h3p : i32, !llvm.ptr
      llvm.store %n4, %h4p : i32, !llvm.ptr
    }
    return
  }

  func.func @sha1_init(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c20 = arith.constant 20 : i64
    %iv = llvm.mlir.addressof @sha1_iv : !llvm.ptr
    %r = llvm.call @memcpy(%ctx, %iv, %c20) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tp = llvm.getelementptr %ctx[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[32] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %c0, %tp : i64, !llvm.ptr
    llvm.store %c0, %lp : i64, !llvm.ptr
    return
  }

  func.func @sha1_update(%ctx: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %tp = llvm.getelementptr %ctx[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %ctx[40] : (!llvm.ptr) -> !llvm.ptr, i8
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
      %left = scf.if %full -> (i64) {
        func.call @sha1_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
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
    func.call @sha1_blocks(%ctx, %src, %nblk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tail = arith.andi %rest, %c63 : i64
    %done = arith.subi %rest, %tail : i64
    %tsrc = llvm.getelementptr %src[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tdst = llvm.getelementptr %buf[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.call @memcpy(%tdst, %tsrc, %tail) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %left2 = arith.addi %mid, %tail : i64
    llvm.store %left2, %lp : i64, !llvm.ptr
    return
  }

  // Section 5.1.1 padding: 0x80, zeros to 56 mod 64, 64-bit big-endian
  // bit length.
  func.func @sha1_final(%ctx: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c104 = arith.constant 104 : i64
    %z = arith.constant 0 : i8
    %x80 = arith.constant -128 : i8
    %tp = llvm.getelementptr %ctx[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %ctx[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %ctx[40] : (!llvm.ptr) -> !llvm.ptr, i8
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
      func.call @sha1_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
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
    func.call @sha1_blocks(%ctx, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %c5 step %c1 : i64 {
      %hp = llvm.getelementptr %ctx[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %hv = llvm.load %hp : !llvm.ptr -> i32
      %be = llvm.intr.bswap(%hv) : (i32) -> i32
      %off = arith.muli %i, %c4 : i64
      %op = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %be, %op {alignment = 1 : i64} : i32, !llvm.ptr
    }
    llvm.call @ct_wipe(%ctx, %c104) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @sha1_digest(%out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c104 = arith.constant 104 : i64
    %ctx = llvm.alloca %c104 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha1_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha1_update(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha1_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
}
