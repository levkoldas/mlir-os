// Noise_IK_25519_ChaChaPoly_SHA256 (guest/net/noise.mlir) against the
// cacophony test vector (github.com/haskell-cryptography/cacophony,
// vectors/cacophony.txt; prologue "John Galt"): both handshake messages,
// the handshake hash (@noise_hs::@h) and four transport messages byte for
// byte.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @x25519(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_w1("noise: write1 serial \00")
  llvm.mlir.global internal constant @m_w1c(" ns, forked (cache miss) \00")
  llvm.mlir.global internal constant @m_w1w(" ns, forked (cache hit) \00")
  llvm.mlir.global internal constant @m_ns(" ns\00")
  llvm.mlir.global internal constant @m_w2("noise: write2 serial \00")
  llvm.mlir.global internal constant @m_r2(" ns; read2 serial \00")
  llvm.mlir.global internal constant @m_fk(" ns, forked \00")
  llvm.func @noise_ik_init(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @noise_ik_write1(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_read1(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_write2(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_read2(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_split(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @noise_hs_remote_static(!llvm.ptr) -> !llvm.ptr
  llvm.func @noise_hs_wipe(!llvm.ptr)
  llvm.func @noise_cs_init(!llvm.ptr, !llvm.ptr)
  llvm.func @noise_cs_encrypt(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_cs_decrypt(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_cs_clear(!llvm.ptr)
  llvm.mlir.global internal constant @prologue("\4A\6F\68\6E\20\47\61\6C\74")
  llvm.mlir.global internal constant @init_static("\E6\1E\F9\91\9C\DE\45\DD\5F\82\16\64\04\BD\08\E3\8B\CE\B5\DF\DF\DE\D0\A3\4C\8D\F7\ED\54\22\14\D1")
  llvm.mlir.global internal constant @init_ephemeral("\89\3E\28\B9\DC\6C\A8\D6\11\AB\66\47\54\B8\CE\B7\BA\C5\11\73\49\A4\43\9A\6B\05\69\DA\97\7C\46\4A")
  llvm.mlir.global internal constant @init_remote_static("\31\E0\30\3F\D6\41\8D\2F\8C\0E\78\B9\1F\22\E8\CA\ED\0F\BE\48\65\6D\CF\47\67\E4\83\4F\70\1B\8F\62")
  llvm.mlir.global internal constant @resp_static("\4A\3A\CB\FD\B1\63\DE\C6\51\DF\A3\19\4D\EC\E6\76\D4\37\02\9C\62\A4\08\B4\C5\EA\91\14\24\6E\48\93")
  llvm.mlir.global internal constant @resp_ephemeral("\BB\DB\4C\DB\D3\09\F1\A1\F2\E1\45\69\67\FE\28\8C\AD\D6\F7\12\D6\5D\C7\B7\79\3D\5E\63\DA\6B\37\5B")
  llvm.mlir.global internal constant @handshake_hash("\0B\0F\68\FB\0C\27\E0\3C\E9\B9\75\65\99\5E\D4\83\8C\C0\58\1B\76\2E\F7\2B\06\2F\6A\54\64\19\FA\D7")
  llvm.mlir.global internal constant @p0("\4C\75\64\77\69\67\20\76\6F\6E\20\4D\69\73\65\73")
  llvm.mlir.global internal constant @c0("\CA\35\DE\F5\AE\56\CE\C3\3D\C2\03\67\31\AB\14\89\6B\C4\C7\5D\BB\07\A6\1F\87\9F\8E\3A\FA\4C\79\44\71\8D\A7\98\EF\BC\D9\15\28\52\02\04\F9\04\B9\BD\6C\74\13\DC\CD\C2\14\D9\51\E1\52\53\E3\99\87\F1\81\46\E8\CD\08\73\65\42\07\14\83\33\47\9D\4D\16\C2\89\F0\29\4B\29\96\0A\72\F4\8E\0B\7B\BA\2E\89\08\31\69\82\5E\59\64\21\48\D4\92\02\06\64\CC\F7")
  llvm.mlir.global internal constant @p1("\4D\75\72\72\61\79\20\52\6F\74\68\62\61\72\64")
  llvm.mlir.global internal constant @c1("\95\EB\C6\0D\2B\1F\A6\72\C1\F4\6A\8A\A2\65\EF\51\BF\E3\8E\7C\CB\39\EC\5B\E3\40\69\F1\44\80\88\43\53\61\E7\0B\2E\D4\46\E6\C9\EC\38\7D\1D\6B\3B\84\0F\19\4E\37\39\79\D2\41\B2\03\C4\AC\AF\CC\F5")
  llvm.mlir.global internal constant @p2("\46\2E\20\41\2E\20\48\61\79\65\6B")
  llvm.mlir.global internal constant @c2("\05\0E\9F\3C\8F\AC\16\B6\8D\BC\E8\F8\C4\BF\BF\66\17\C8\97\F9\AD\A4\AA\29\AA\19\C8")
  llvm.mlir.global internal constant @p3("\43\61\72\6C\20\4D\65\6E\67\65\72")
  llvm.mlir.global internal constant @c3("\34\42\33\A6\CA\BB\71\41\D8\0F\3D\A2\FE\DC\31\1D\96\46\BB\B0\F5\05\AF\E4\03\A6\67")
  llvm.mlir.global internal constant @p4("\4A\65\61\6E\2D\42\61\70\74\69\73\74\65\20\53\61\79")
  llvm.mlir.global internal constant @c4("\62\CD\EE\B1\72\AD\7A\DE\7A\A7\D9\E0\69\DA\57\90\F1\23\31\BF\A0\01\77\78\7A\1D\08\10\C6\7D\C3\B2\B4")
  llvm.mlir.global internal constant @p5("\45\75\67\65\6E\20\42\F6\68\6D\20\76\6F\6E\20\42\61\77\65\72\6B")
  llvm.mlir.global internal constant @c5("\02\9B\EA\D1\B4\09\92\32\70\44\D4\09\D9\A1\F3\AD\8F\36\C3\C4\52\77\5D\55\7E\18\BB\EB\2E\8D\FC\EA\D3\2D\51\40\24")
  llvm.mlir.global internal constant @k1("\08\74\74\99\EC\59\0F\2E\D8\E1\68\D1\25\14\00\6B\66\F5\0A\67\03\23\D8\6C\BB\1F\53\FF\E6\B7\B5\1A")
  llvm.mlir.global internal constant @flip_at(dense<[5, 40, 111]> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>

  func.func private @same(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %r = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %e = arith.cmpi eq, %r, %z : i32
    return %e : i1
  }

  func.func private @check_eq(%acc: i64, %code: i64, %got: i64, %want: i64) -> i64 {
    %e = arith.cmpi eq, %got, %want : i64
    %r = func.call @t_expect(%acc, %e, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // One transport message: src encrypts p (plen bytes) to exactly c, dst
  // decrypts it back to p.  Codes code, code + 1, code + 2, code + 3.
  func.func private @transport(%acc: i64, %code: i64, %src: !llvm.ptr, %dst: !llvm.ptr, %p: !llvm.ptr, %plen: i64, %c: !llvm.ptr, %buf: !llvm.ptr, %buf2: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %clen = arith.addi %plen, %c16 : i64
    %n = llvm.call @noise_cs_encrypt(%src, %null, %c0, %p, %plen, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @check_eq(%acc, %code, %n, %clen) : (i64, i64, i64, i64) -> i64
    %s1 = func.call @same(%buf, %c, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k1 = arith.addi %code, %c1 : i64
    %r2 = func.call @t_expect(%r1, %s1, %k1) : (i64, i1, i64) -> i64
    %m = llvm.call @noise_cs_decrypt(%dst, %null, %c0, %buf, %clen, %buf2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k2 = arith.addi %code, %c2 : i64
    %r3 = func.call @check_eq(%r2, %k2, %m, %plen) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @same(%buf2, %p, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k3 = arith.addi %code, %c3 : i64
    %r4 = func.call @t_expect(%r3, %s2, %k3) : (i64, i1, i64) -> i64
    return %r4 : i64
  }

  func.func @test_noise_ik_cacophony() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c112 = arith.constant 112 : i64
    %hssz = layout.size @noise_hs
    %c512 = arith.constant 512 : i64
    %ini = llvm.call @alloc_zeroed(%hssz) : (i64) -> !llvm.ptr
    %rsp = llvm.call @alloc_zeroed(%hssz) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %buf2 = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %cs = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pro = llvm.mlir.addressof @prologue : !llvm.ptr
    %is = llvm.mlir.addressof @init_static : !llvm.ptr
    %ie = llvm.mlir.addressof @init_ephemeral : !llvm.ptr
    %irs = llvm.mlir.addressof @init_remote_static : !llvm.ptr
    %rs = llvm.mlir.addressof @resp_static : !llvm.ptr
    %re = llvm.mlir.addressof @resp_ephemeral : !llvm.ptr
    %e1 = llvm.call @noise_ik_init(%ini, %c1, %pro, %c9, %is, %irs, %ie) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
    %e2 = llvm.call @noise_ik_init(%rsp, %c0, %pro, %c9, %rs, %null, %re) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %e12 = arith.ori %e1, %e2 : i64
    %r1 = func.call @check_eq(%c0, %c1, %e12, %c0) : (i64, i64, i64, i64) -> i64
    // Message 1.
    %p0 = llvm.mlir.addressof @p0 : !llvm.ptr
    %m0 = llvm.mlir.addressof @c0 : !llvm.ptr
    %n1 = llvm.call @noise_ik_write1(%ini, %p0, %c16, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k2 = arith.constant 2 : i64
    %r2 = func.call @check_eq(%r1, %k2, %n1, %c112) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @same(%buf, %m0, %c112) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k3 = arith.constant 3 : i64
    %r3 = func.call @t_expect(%r2, %s3, %k3) : (i64, i1, i64) -> i64
    %n2 = llvm.call @noise_ik_read1(%rsp, %buf, %c112, %buf2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k4 = arith.constant 4 : i64
    %r4 = func.call @check_eq(%r3, %k4, %n2, %c16) : (i64, i64, i64, i64) -> i64
    %s5 = func.call @same(%buf2, %p0, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k5 = arith.constant 5 : i64
    %r5 = func.call @t_expect(%r4, %s5, %k5) : (i64, i1, i64) -> i64
    // The responder learned the initiator's static public key.
    %ipub = llvm.getelementptr %cs[256] : (!llvm.ptr) -> !llvm.ptr, i8
    %x = llvm.call @x25519_base(%ipub, %is) : (!llvm.ptr, !llvm.ptr) -> i64
    %learned = llvm.call @noise_hs_remote_static(%rsp) : (!llvm.ptr) -> !llvm.ptr
    %s6 = func.call @same(%learned, %ipub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k6 = arith.constant 6 : i64
    %r6 = func.call @t_expect(%r5, %s6, %k6) : (i64, i1, i64) -> i64
    // Message 2.
    %p1 = llvm.mlir.addressof @p1 : !llvm.ptr
    %m1 = llvm.mlir.addressof @c1 : !llvm.ptr
    %n3 = llvm.call @noise_ik_write2(%rsp, %p1, %c15, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k7 = arith.constant 7 : i64
    %r7 = func.call @check_eq(%r6, %k7, %n3, %c63) : (i64, i64, i64, i64) -> i64
    %s8 = func.call @same(%buf, %m1, %c63) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k8 = arith.constant 8 : i64
    %r8 = func.call @t_expect(%r7, %s8, %k8) : (i64, i1, i64) -> i64
    %n4 = llvm.call @noise_ik_read2(%ini, %buf, %c63, %buf2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k9 = arith.constant 9 : i64
    %r9 = func.call @check_eq(%r8, %k9, %n4, %c15) : (i64, i64, i64, i64) -> i64
    %s10 = func.call @same(%buf2, %p1, %c15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k10 = arith.constant 10 : i64
    %r10 = func.call @t_expect(%r9, %s10, %k10) : (i64, i1, i64) -> i64
    // Handshake hash on both sides.
    %hh = llvm.mlir.addressof @handshake_hash : !llvm.ptr
    %hi = layout.addr %ini, @noise_hs::@h : !llvm.ptr
    %hr = layout.addr %rsp, @noise_hs::@h : !llvm.ptr
    %s11 = func.call @same(%hi, %hh, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r11 = func.call @t_expect(%r10, %s11, %c11) : (i64, i1, i64) -> i64
    %s12 = func.call @same(%hr, %hh, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k12 = arith.constant 12 : i64
    %r12 = func.call @t_expect(%r11, %s12, %k12) : (i64, i1, i64) -> i64
    // Split: cs+0 initiator send, +64 initiator receive, +128 responder
    // send, +192 responder receive.
    %isend = llvm.getelementptr %cs[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %irecv = llvm.getelementptr %cs[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %rsend = llvm.getelementptr %cs[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %rrecv = llvm.getelementptr %cs[192] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @noise_split(%ini, %isend, %irecv) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @noise_split(%rsp, %rsend, %rrecv) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %k1v = llvm.mlir.addressof @k1 : !llvm.ptr
    %s13 = func.call @same(%isend, %k1v, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k13 = arith.constant 13 : i64
    %r13 = func.call @t_expect(%r12, %s13, %k13) : (i64, i1, i64) -> i64
    // Transport messages 3-6 alternate initiator -> responder and back.
    %p2 = llvm.mlir.addressof @p2 : !llvm.ptr
    %q2 = llvm.mlir.addressof @c2 : !llvm.ptr
    %k20 = arith.constant 20 : i64
    %r20 = func.call @transport(%r13, %k20, %isend, %rrecv, %p2, %c11, %q2, %buf, %buf2) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %p3 = llvm.mlir.addressof @p3 : !llvm.ptr
    %q3 = llvm.mlir.addressof @c3 : !llvm.ptr
    %k24 = arith.constant 24 : i64
    %r24 = func.call @transport(%r20, %k24, %rsend, %irecv, %p3, %c11, %q3, %buf, %buf2) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %p4 = llvm.mlir.addressof @p4 : !llvm.ptr
    %q4 = llvm.mlir.addressof @c4 : !llvm.ptr
    %k28 = arith.constant 28 : i64
    %r28 = func.call @transport(%r24, %k28, %isend, %rrecv, %p4, %c17, %q4, %buf, %buf2) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %p5 = llvm.mlir.addressof @p5 : !llvm.ptr
    %q5 = llvm.mlir.addressof @c5 : !llvm.ptr
    %k32 = arith.constant 32 : i64
    %r32 = func.call @transport(%r28, %k32, %rsend, %irecv, %p5, %c21, %q5, %buf, %buf2) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @noise_hs_wipe(%ini) : (!llvm.ptr) -> ()
    llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
    llvm.call @noise_cs_clear(%isend) : (!llvm.ptr) -> ()
    llvm.call @noise_cs_clear(%irecv) : (!llvm.ptr) -> ()
    llvm.call @noise_cs_clear(%rsend) : (!llvm.ptr) -> ()
    llvm.call @noise_cs_clear(%rrecv) : (!llvm.ptr) -> ()
    llvm.call @free(%ini) : (!llvm.ptr) -> ()
    llvm.call @free(%rsp) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%buf2) : (!llvm.ptr) -> ()
    llvm.call @free(%cs) : (!llvm.ptr) -> ()
    return %r32 : i64
  }

  // Rejections: a flipped bit anywhere in message 1 (-EBADMSG), a short
  // message (-EINVAL), a transport message under the wrong nonce
  // (-EBADMSG, nonce not advanced) and the reserved nonce 2^64 - 1
  // (-EOVERFLOW).
  func.func @test_noise_reject() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c27 = arith.constant 27 : i64
    %c40 = arith.constant 40 : i64
    %c95 = arith.constant 95 : i64
    %c112 = arith.constant 112 : i64
    %hssz = layout.size @noise_hs
    %c512 = arith.constant 512 : i64
    %ebadmsg = arith.constant -74 : i64
    %einval = arith.constant -22 : i64
    %eoverflow = arith.constant -75 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsp = llvm.call @alloc_zeroed(%hssz) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %pro = llvm.mlir.addressof @prologue : !llvm.ptr
    %rs = llvm.mlir.addressof @resp_static : !llvm.ptr
    %re = llvm.mlir.addressof @resp_ephemeral : !llvm.ptr
    %m0 = llvm.mlir.addressof @c0 : !llvm.ptr
    // Bit flips in e, in the encrypted static key and in the payload tag.
    %offs = llvm.mlir.addressof @flip_at : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %rf = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
      %e = llvm.call @noise_ik_init(%rsp, %c0, %pro, %c9, %rs, %null, %re) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %u = llvm.call @memcpy(%buf, %m0, %c112) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %op = llvm.getelementptr %offs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %op : !llvm.ptr -> i64
      %bp = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %one = arith.constant 1 : i8
      %fb = arith.xori %b, %one : i8
      llvm.store %fb, %bp : i8, !llvm.ptr
      %n = llvm.call @noise_ik_read1(%rsp, %buf, %c112, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %k = arith.addi %i, %c1 : i64
      %a = func.call @check_eq(%acc, %k, %n, %ebadmsg) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    }
    llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
    %e2 = llvm.call @noise_ik_init(%rsp, %c0, %pro, %c9, %rs, %null, %re) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %n2 = llvm.call @noise_ik_read1(%rsp, %m0, %c95, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k4 = arith.constant 4 : i64
    %r4 = func.call @check_eq(%rf, %k4, %n2, %einval) : (i64, i64, i64, i64) -> i64
    // Transport message 3 (nonce 0) offered to a receiver expecting nonce 1.
    %cs = llvm.getelementptr %buf[256] : (!llvm.ptr) -> !llvm.ptr, i8
    %k1 = llvm.mlir.addressof @k1 : !llvm.ptr
    llvm.call @noise_cs_init(%cs, %k1) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %c1, %cs, @noise_cs::@n : i64, !llvm.ptr
    %q2 = llvm.mlir.addressof @c2 : !llvm.ptr
    %n3 = llvm.call @noise_cs_decrypt(%cs, %null, %c0, %q2, %c27, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k5 = arith.constant 5 : i64
    %r5 = func.call @check_eq(%r4, %k5, %n3, %ebadmsg) : (i64, i64, i64, i64) -> i64
    %nv = layout.load %cs, @noise_cs::@n : !llvm.ptr -> i64
    %k6 = arith.constant 6 : i64
    %r6 = func.call @check_eq(%r5, %k6, %nv, %c1) : (i64, i64, i64, i64) -> i64
    layout.store %c0, %cs, @noise_cs::@n : i64, !llvm.ptr
    %n4 = llvm.call @noise_cs_decrypt(%cs, %null, %c0, %q2, %c27, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k7 = arith.constant 7 : i64
    %r7 = func.call @check_eq(%r6, %k7, %n4, %c11) : (i64, i64, i64, i64) -> i64
    %max = arith.constant -1 : i64
    layout.store %max, %cs, @noise_cs::@n : i64, !llvm.ptr
    %n5 = llvm.call @noise_cs_encrypt(%cs, %null, %c0, %q2, %c11, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k8 = arith.constant 8 : i64
    %r8 = func.call @check_eq(%r7, %k8, %n5, %eoverflow) : (i64, i64, i64, i64) -> i64
    llvm.call @noise_cs_clear(%cs) : (!llvm.ptr) -> ()
    llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
    llvm.call @free(%rsp) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r8 : i64
  }

  // Forked handshake operations and the static-static cache: the
  // cacophony handshake three times (the first may fill the cache, the
  // others hit it) must give message 1 and message 2 byte for byte and
  // both sides must reach the vector's handshake hash.  Then message 1
  // with a fresh random static key (cache miss: four X25519 operations
  // forked) and again (hit: two), against the same four operations one
  // after another; then message 2 written (e.pub, ee and se forked three
  // ways) and read (ee and se forked two ways) against their X25519
  // operations one after another; fastest of 5.
  func.func @test_noise_ik_fork() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c112 = arith.constant 112 : i64
    %c512 = arith.constant 512 : i64
    %big = arith.constant 9223372036854775807 : i64
    %hssz = layout.size @noise_hs
    %ini = llvm.call @alloc_zeroed(%hssz) : (i64) -> !llvm.ptr
    %rsp = llvm.call @alloc_zeroed(%hssz) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %buf2 = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pro = llvm.mlir.addressof @prologue : !llvm.ptr
    %is = llvm.mlir.addressof @init_static : !llvm.ptr
    %ie = llvm.mlir.addressof @init_ephemeral : !llvm.ptr
    %irs = llvm.mlir.addressof @init_remote_static : !llvm.ptr
    %rs = llvm.mlir.addressof @resp_static : !llvm.ptr
    %re = llvm.mlir.addressof @resp_ephemeral : !llvm.ptr
    %p0 = llvm.mlir.addressof @p0 : !llvm.ptr
    %m0 = llvm.mlir.addressof @c0 : !llvm.ptr
    %p1 = llvm.mlir.addressof @p1 : !llvm.ptr
    %m1 = llvm.mlir.addressof @c1 : !llvm.ptr
    %hh = llvm.mlir.addressof @handshake_hash : !llvm.ptr
    %err = scf.for %round = %c0 to %c3 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      llvm.call @noise_hs_wipe(%ini) : (!llvm.ptr) -> ()
      llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
      %e1 = llvm.call @noise_ik_init(%ini, %c1, %pro, %c9, %is, %irs, %ie) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %e2 = llvm.call @noise_ik_init(%rsp, %c0, %pro, %c9, %rs, %null, %re) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %e12 = arith.ori %e1, %e2 : i64
      %a1 = func.call @check_eq(%e, %c1, %e12, %c0) : (i64, i64, i64, i64) -> i64
      %n1 = llvm.call @noise_ik_write1(%ini, %p0, %c16, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %k2 = arith.constant 2 : i64
      %a2 = func.call @check_eq(%a1, %k2, %n1, %c112) : (i64, i64, i64, i64) -> i64
      %s3 = func.call @same(%buf, %m0, %c112) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %a3 = func.call @t_expect(%a2, %s3, %c3) : (i64, i1, i64) -> i64
      %n2 = llvm.call @noise_ik_read1(%rsp, %buf, %c112, %buf2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %k4 = arith.constant 4 : i64
      %a4 = func.call @check_eq(%a3, %k4, %n2, %c16) : (i64, i64, i64, i64) -> i64
      %n3 = llvm.call @noise_ik_write2(%rsp, %p1, %c15, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %a5 = func.call @check_eq(%a4, %c5, %n3, %c63) : (i64, i64, i64, i64) -> i64
      %s6 = func.call @same(%buf, %m1, %c63) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %k6 = arith.constant 6 : i64
      %a6 = func.call @t_expect(%a5, %s6, %k6) : (i64, i1, i64) -> i64
      %n4 = llvm.call @noise_ik_read2(%ini, %buf, %c63, %buf2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %k7 = arith.constant 7 : i64
      %a7 = func.call @check_eq(%a6, %k7, %n4, %c15) : (i64, i64, i64, i64) -> i64
      %hi = layout.addr %ini, @noise_hs::@h : !llvm.ptr
      %hr = layout.addr %rsp, @noise_hs::@h : !llvm.ptr
      %s8a = func.call @same(%hi, %hh, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %s8b = func.call @same(%hr, %hh, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %s8 = arith.andi %s8a, %s8b : i1
      %k8 = arith.constant 8 : i64
      %a8 = func.call @t_expect(%a7, %s8, %k8) : (i64, i1, i64) -> i64
      scf.yield %a8 : i64
    }
    // Cost.
    %sk = llvm.getelementptr %buf2[256] : (!llvm.ptr) -> !llvm.ptr, i8
    %ek = llvm.getelementptr %buf2[288] : (!llvm.ptr) -> !llvm.ptr, i8
    %t = llvm.getelementptr %buf2[320] : (!llvm.ptr) -> !llvm.ptr, i8
    %times:8 = scf.for %rep = %c0 to %c5 step %c1 iter_args(%a = %big, %b = %big, %c = %big, %w2s = %big, %w2f = %big, %r2s = %big, %r2f = %big, %bad2 = %c0) -> (i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      llvm.call @rng_bytes(%sk, %c32) : (!llvm.ptr, i64) -> ()
      llvm.call @rng_bytes(%ek, %c32) : (!llvm.ptr, i64) -> ()
      llvm.call @noise_hs_wipe(%ini) : (!llvm.ptr) -> ()
      %i1 = llvm.call @noise_ik_init(%ini, %c1, %pro, %c9, %sk, %irs, %ek) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %w1 = llvm.call @noise_ik_write1(%ini, %p0, %c16, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @noise_hs_wipe(%ini) : (!llvm.ptr) -> ()
      %i2 = llvm.call @noise_ik_init(%ini, %c1, %pro, %c9, %sk, %irs, %ek) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %w2 = llvm.call @noise_ik_write1(%ini, %p0, %c16, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %x1 = llvm.call @x25519_base(%t, %ek) : (!llvm.ptr, !llvm.ptr) -> i64
      %x2 = llvm.call @x25519(%t, %ek, %irs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %x3 = llvm.call @x25519_base(%t, %sk) : (!llvm.ptr, !llvm.ptr) -> i64
      %x4 = llvm.call @x25519(%t, %sk, %irs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t4 = llvm.call @monotonic_ns() : () -> i64
      // Message 2: the responder reads message 1 (in buf), writes message
      // 2 to buf2[384, 447) and the initiator reads it (payload at 448).
      llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
      %i3 = llvm.call @noise_ik_init(%rsp, %c0, %pro, %c9, %rs, %null, %re) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %rd1 = llvm.call @noise_ik_read1(%rsp, %buf, %c112, %buf2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %m2 = llvm.getelementptr %buf2[384] : (!llvm.ptr) -> !llvm.ptr, i8
      %pl2 = llvm.getelementptr %buf2[448] : (!llvm.ptr) -> !llvm.ptr, i8
      %t5 = llvm.call @monotonic_ns() : () -> i64
      %wr2 = llvm.call @noise_ik_write2(%rsp, %p1, %c15, %m2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t6 = llvm.call @monotonic_ns() : () -> i64
      %rd2 = llvm.call @noise_ik_read2(%ini, %m2, %c63, %pl2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t7 = llvm.call @monotonic_ns() : () -> i64
      // write2's operations one after another (e.pub, ee, se), then read2's
      // (ee, se).
      %y1 = llvm.call @x25519_base(%t, %ek) : (!llvm.ptr, !llvm.ptr) -> i64
      %y2 = llvm.call @x25519(%t, %ek, %irs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %y3 = llvm.call @x25519(%t, %sk, %irs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t8 = llvm.call @monotonic_ns() : () -> i64
      %y4 = llvm.call @x25519(%t, %ek, %irs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %y5 = llvm.call @x25519(%t, %sk, %irs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t9 = llvm.call @monotonic_ns() : () -> i64
      %ok2a = arith.cmpi eq, %wr2, %c63 : i64
      %ok2b = arith.cmpi eq, %rd2, %c15 : i64
      %ok2 = arith.andi %ok2a, %ok2b : i1
      %dcold = arith.subi %t1, %t0 : i64
      %dwarm = arith.subi %t3, %t2 : i64
      %dser = arith.subi %t4, %t3 : i64
      %dw2 = arith.subi %t6, %t5 : i64
      %dr2 = arith.subi %t7, %t6 : i64
      %dw2s = arith.subi %t8, %t7 : i64
      %dr2s = arith.subi %t9, %t8 : i64
      %bad2n = arith.select %ok2, %bad2, %c1 : i64
      %a2 = arith.minsi %a, %dser : i64
      %b2 = arith.minsi %b, %dcold : i64
      %c2 = arith.minsi %c, %dwarm : i64
      %w2s1 = arith.minsi %w2s, %dw2s : i64
      %dw2min = arith.minsi %w2f, %dw2 : i64
      %r2s1 = arith.minsi %r2s, %dr2s : i64
      %dr2min = arith.minsi %r2f, %dr2 : i64
      scf.yield %a2, %b2, %c2, %w2s1, %dw2min, %r2s1, %dr2min, %bad2n : i64, i64, i64, i64, i64, i64, i64, i64
    }
    %mw = llvm.mlir.addressof @m_w1 : !llvm.ptr
    %mc = llvm.mlir.addressof @m_w1c : !llvm.ptr
    %mh = llvm.mlir.addressof @m_w1w : !llvm.ptr
    %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%mw) : (!llvm.ptr) -> ()
    llvm.call @putu64(%times#0) : (i64) -> ()
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%times#1) : (i64) -> ()
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    llvm.call @putu64(%times#2) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %mw2 = llvm.mlir.addressof @m_w2 : !llvm.ptr
    %mr2 = llvm.mlir.addressof @m_r2 : !llvm.ptr
    %mfk = llvm.mlir.addressof @m_fk : !llvm.ptr
    llvm.call @puts(%mw2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%times#3) : (i64) -> ()
    llvm.call @puts(%mfk) : (!llvm.ptr) -> ()
    llvm.call @putu64(%times#4) : (i64) -> ()
    llvm.call @puts(%mr2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%times#5) : (i64) -> ()
    llvm.call @puts(%mfk) : (!llvm.ptr) -> ()
    llvm.call @putu64(%times#6) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    // Message 2 was written and read in every round.
    %m2ok = arith.cmpi eq, %times#7, %c0 : i64
    %k9 = arith.constant 9 : i64
    %err2 = func.call @t_expect(%err, %m2ok, %k9) : (i64, i1, i64) -> i64
    llvm.call @noise_hs_wipe(%ini) : (!llvm.ptr) -> ()
    llvm.call @noise_hs_wipe(%rsp) : (!llvm.ptr) -> ()
    llvm.call @free(%ini) : (!llvm.ptr) -> ()
    llvm.call @free(%rsp) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%buf2) : (!llvm.ptr) -> ()
    return %err2 : i64
  }
}
