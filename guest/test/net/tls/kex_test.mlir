// TLS key exchange forks (net/tls/hs_common.mlir tls_hs_kex_client,
// tls_hs_kex_server, tls_hs_kex_client_finish): every share the client
// offers (X25519MLKEM768, X25519, secp256r1) is checked against the serial
// primitives on the same secrets, each group's server share and client
// finish must agree on the shared secret, and the forked calls are timed
// against the same operations run one after another in one task.
// test_tls_th_fixed: the transcript hash (net/tls/keysched.mlir) fixed to
// SHA-256 or SHA-384 after a first message equals that hash of all the
// messages; the cost of absorbing 16 KiB with both hashes and fixed.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_groups(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @tls_hs_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_free(!llvm.ptr)
  func.func private @tls_hs_kex_client(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_kex_server(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_kex_client_finish(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_wr_init(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_th_init(!llvm.ptr)
  func.func private @tls_th_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_th_fix(!llvm.ptr, i64)
  func.func private @tls_th_hash(!llvm.ptr, i64, !llvm.ptr)
  func.func private @sha256_init(!llvm.ptr)
  func.func private @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha256_final(!llvm.ptr, !llvm.ptr)
  func.func private @sha384_init(!llvm.ptr)
  func.func private @sha512_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha384_final(!llvm.ptr, !llvm.ptr)
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.mlir.global internal constant @m_th("kex: transcript 16 KiB, both hashes \00")
  llvm.mlir.global internal constant @m_th2(" ns, fixed \00")
  func.func private @tls_wr_pos(!llvm.ptr) -> i64
  func.func private @x25519(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_pubkey(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_keygen(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdh_p256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @mlkem768_keypair_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @mlkem768_encaps_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @mlkem768_decaps(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  // X25519MLKEM768, X25519, secp256r1 (native u16 each).
  llvm.mlir.global internal constant @kx_groups("\EC\11\1D\00\17\00")
  llvm.mlir.global internal constant @m_cli("kex: client shares, serial \00")
  llvm.mlir.global internal constant @m_srv("kex: server hybrid, serial \00")
  llvm.mlir.global internal constant @m_srvp("kex: server secp256r1, serial \00")
  llvm.mlir.global internal constant @m_fin("kex: client finish hybrid, serial \00")
  llvm.mlir.global internal constant @m_fork(" ns, forked \00")
  llvm.mlir.global internal constant @m_ns(" ns\00")

  func.func private @report(%m: !llvm.ptr, %ser: i64, %par: i64) {
    %mf = llvm.mlir.addressof @m_fork : !llvm.ptr
    %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ser) : (i64) -> ()
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    llvm.call @putu64(%par) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Client shares into buf (writer record wr): its length.
  func.func private @client_shares(%hs: !llvm.ptr, %wr: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %cap = arith.constant 4096 : i64
    func.call @tls_wr_init(%wr, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r = func.call @tls_hs_kex_client(%hs, %wr) : (!llvm.ptr, !llvm.ptr) -> i64
    %n = func.call @tls_wr_pos(%wr) : (!llvm.ptr) -> i64
    return %n : i64
  }

  // Server share for group g from the client share at cs (len cl) into
  // sbuf; shared secret into ss.  Returns the secret length.
  func.func private @server(%g: i64, %cs: !llvm.ptr, %cl: i64, %wr: !llvm.ptr, %sbuf: !llvm.ptr, %ss: !llvm.ptr) -> i64 {
    %cap = arith.constant 4096 : i64
    func.call @tls_wr_init(%wr, %sbuf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %n = func.call @tls_hs_kex_server(%g, %cs, %cl, %wr, %ss) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %n : i64
  }

  func.func @test_tls_kex_fork() -> i64 attributes {test.cases = "base"} {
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
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c1216 = arith.constant 1216 : i64
    %gx = arith.constant 29 : i64
    %gp = arith.constant 23 : i64
    %ghyb = arith.constant 4588 : i64
    %big = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bsz = arith.constant 16384 : i64
    %mem = llvm.call @alloc_zeroed(%bsz) : (i64) -> !llvm.ptr
    %cbuf = llvm.getelementptr %mem[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %sbuf = llvm.getelementptr %mem[4096] : (!llvm.ptr) -> !llvm.ptr, i8
    %wr = llvm.getelementptr %mem[8192] : (!llvm.ptr) -> !llvm.ptr, i8
    %ss = llvm.getelementptr %mem[8256] : (!llvm.ptr) -> !llvm.ptr, i8
    %cs = llvm.getelementptr %mem[8320] : (!llvm.ptr) -> !llvm.ptr, i8
    %tmp = llvm.getelementptr %mem[8384] : (!llvm.ptr) -> !llvm.ptr, i8
    %seed = llvm.getelementptr %mem[8512] : (!llvm.ptr) -> !llvm.ptr, i8
    %ref = llvm.getelementptr %mem[8640] : (!llvm.ptr) -> !llvm.ptr, i8
    %dk = llvm.getelementptr %mem[10240] : (!llvm.ptr) -> !llvm.ptr, i8
    %cfg = func.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    %gl = llvm.mlir.addressof @kx_groups : !llvm.ptr
    %sg = func.call @tls_config_set_groups(%cfg, %gl, %c3, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %hs = func.call @tls_hs_new(%cfg, %null, %null, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %e0 = func.call @t_expect_eq(%c0, %sg, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Correctness, 4 rounds of fresh secrets.  Wire: hybrid entry at 0
    // (ek 4..1188, X25519 1188..1220), X25519 entry at 1220 (1224..1256),
    // P-256 entry at 1256 (1260..1325).
    %err = scf.for %round = %c0 to %c4 step %c1 iter_args(%e = %e0) -> (i64) : i64 {
      %n = func.call @client_shares(%hs, %wr, %cbuf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %c1325 = arith.constant 1325 : i64
      %ea = func.call @t_expect_eq(%e, %n, %c1325, %c2) : (i64, i64, i64, i64) -> i64
      %kex = layout.load %hs, @tls_hs::@kex : !llvm.ptr -> !llvm.ptr
      %xh = llvm.getelementptr %cbuf[1188] : (!llvm.ptr) -> !llvm.ptr, i8
      %xx = llvm.getelementptr %cbuf[1224] : (!llvm.ptr) -> !llvm.ptr, i8
      %pp = llvm.getelementptr %cbuf[1260] : (!llvm.ptr) -> !llvm.ptr, i8
      %xr = func.call @x25519_base(%tmp, %kex) : (!llvm.ptr, !llvm.ptr) -> i64
      %m1 = func.call @t_memeq(%tmp, %xh, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %m2 = func.call @t_memeq(%tmp, %xx, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %m12 = arith.andi %m1, %m2 : i1
      %eb = func.call @t_expect(%ea, %m12, %c3) : (i64, i1, i64) -> i64
      %kp = layout.addr %kex, @tls_hs_kex::@p256 : !llvm.ptr
      %pr = func.call @ecdsa_p256_pubkey(%kp, %tmp) : (!llvm.ptr, !llvm.ptr) -> i64
      %m3 = func.call @t_memeq(%tmp, %pp, %c65) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %ec = func.call @t_expect(%eb, %m3, %c4) : (i64, i1, i64) -> i64
      // Each group: server share and secret, then the client's secret.
      %ch = llvm.getelementptr %cbuf[4] : (!llvm.ptr) -> !llvm.ptr, i8
      %ln = func.call @server(%ghyb, %ch, %c1216, %wr, %sbuf, %ss) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %ed = func.call @t_expect_eq(%ec, %ln, %c64, %c5) : (i64, i64, i64, i64) -> i64
      %c1120 = arith.constant 1120 : i64
      %lf = func.call @tls_hs_kex_client_finish(%hs, %ghyb, %sbuf, %c1120, %cs) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %m4 = func.call @t_memeq(%ss, %cs, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %okh = arith.cmpi eq, %lf, %c64 : i64
      %m4b = arith.andi %m4, %okh : i1
      %ee = func.call @t_expect(%ed, %m4b, %c6) : (i64, i1, i64) -> i64
      %lx = func.call @server(%gx, %xx, %c32, %wr, %sbuf, %ss) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %lxf = func.call @tls_hs_kex_client_finish(%hs, %gx, %sbuf, %c32, %cs) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %m5 = func.call @t_memeq(%ss, %cs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %okx0 = arith.cmpi eq, %lx, %c32 : i64
      %okx1 = arith.cmpi eq, %lxf, %c32 : i64
      %okx2 = arith.andi %okx0, %okx1 : i1
      %okx = arith.andi %okx2, %m5 : i1
      %ef = func.call @t_expect(%ee, %okx, %c7) : (i64, i1, i64) -> i64
      %lp = func.call @server(%gp, %pp, %c65, %wr, %sbuf, %ss) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %lpf = func.call @tls_hs_kex_client_finish(%hs, %gp, %sbuf, %c65, %cs) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %m6 = func.call @t_memeq(%ss, %cs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %okp0 = arith.cmpi eq, %lp, %c32 : i64
      %okp1 = arith.cmpi eq, %lpf, %c32 : i64
      %okp2 = arith.andi %okp0, %okp1 : i1
      %okp = arith.andi %okp2, %m6 : i1
      %eg = func.call @t_expect(%ef, %okp, %c8) : (i64, i1, i64) -> i64
      // A bad X25519MLKEM768 share length is illegal_parameter.
      %c1215 = arith.constant 1215 : i64
      %lbad = func.call @server(%ghyb, %ch, %c1215, %wr, %sbuf, %ss) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %neg = arith.cmpi slt, %lbad, %c0 : i64
      %eh = func.call @t_expect(%eg, %neg, %c9) : (i64, i1, i64) -> i64
      scf.yield %eh : i64
    }
    // Cost: fastest of 5 runs each, forked call against the same
    // primitives one after another in this task.
    %n0 = func.call @client_shares(%hs, %wr, %cbuf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ch2 = llvm.getelementptr %cbuf[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %pp2 = llvm.getelementptr %cbuf[1260] : (!llvm.ptr) -> !llvm.ptr, i8
    %kex2 = layout.load %hs, @tls_hs::@kex : !llvm.ptr -> !llvm.ptr
    %times:8 = scf.for %rep = %c0 to %c5 step %c1 iter_args(%a = %big, %b = %big, %c = %big, %d = %big, %f = %big, %g = %big, %h = %big, %i = %big) -> (i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %n1 = func.call @client_shares(%hs, %wr, %cbuf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %kg = func.call @ecdsa_p256_keygen(%tmp, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
      %z = llvm.getelementptr %seed[32] : (!llvm.ptr) -> !llvm.ptr, i8
      func.call @mlkem768_keypair_derand(%ref, %dk, %seed, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %xb = func.call @x25519_base(%tmp, %seed) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %ln = func.call @server(%ghyb, %ch2, %c1216, %wr, %sbuf, %ss) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %en = func.call @mlkem768_encaps_derand(%ref, %cs, %ch2, %seed) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %xc = llvm.getelementptr %ch2[1184] : (!llvm.ptr) -> !llvm.ptr, i8
      %x1 = func.call @x25519(%tmp, %seed, %xc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %x2 = func.call @x25519_base(%tmp, %seed) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = llvm.call @monotonic_ns() : () -> i64
      %c1120 = arith.constant 1120 : i64
      %lf = func.call @tls_hs_kex_client_finish(%hs, %ghyb, %sbuf, %c1120, %cs) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t5 = llvm.call @monotonic_ns() : () -> i64
      %dkk = layout.addr %kex2, @tls_hs_kex::@mlkem_dk : !llvm.ptr
      %dc = func.call @mlkem768_decaps(%cs, %sbuf, %dkk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %sx = llvm.getelementptr %sbuf[1088] : (!llvm.ptr) -> !llvm.ptr, i8
      %x3 = func.call @x25519(%tmp, %kex2, %sx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t6 = llvm.call @monotonic_ns() : () -> i64
      %lp = func.call @server(%gp, %pp2, %c65, %wr, %sbuf, %ss) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t7 = llvm.call @monotonic_ns() : () -> i64
      %pk = func.call @ecdsa_p256_keygen(%tmp, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
      %pe = func.call @ecdh_p256(%tmp, %pp2, %c65, %cs) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t8 = llvm.call @monotonic_ns() : () -> i64
      %d01 = arith.subi %t1, %t0 : i64
      %d12 = arith.subi %t2, %t1 : i64
      %d23 = arith.subi %t3, %t2 : i64
      %d34 = arith.subi %t4, %t3 : i64
      %d45 = arith.subi %t5, %t4 : i64
      %d56 = arith.subi %t6, %t5 : i64
      %d67 = arith.subi %t7, %t6 : i64
      %d78 = arith.subi %t8, %t7 : i64
      %a2 = arith.minsi %a, %d01 : i64
      %b2 = arith.minsi %b, %d12 : i64
      %c2b = arith.minsi %c, %d23 : i64
      %d2 = arith.minsi %d, %d34 : i64
      %f2 = arith.minsi %f, %d45 : i64
      %g2 = arith.minsi %g, %d56 : i64
      %h2 = arith.minsi %h, %d67 : i64
      %i2 = arith.minsi %i, %d78 : i64
      scf.yield %a2, %b2, %c2b, %d2, %f2, %g2, %h2, %i2 : i64, i64, i64, i64, i64, i64, i64, i64
    }
    %mc = llvm.mlir.addressof @m_cli : !llvm.ptr
    %ms = llvm.mlir.addressof @m_srv : !llvm.ptr
    %mf = llvm.mlir.addressof @m_fin : !llvm.ptr
    %mp = llvm.mlir.addressof @m_srvp : !llvm.ptr
    func.call @report(%mc, %times#1, %times#0) : (!llvm.ptr, i64, i64) -> ()
    func.call @report(%ms, %times#3, %times#2) : (!llvm.ptr, i64, i64) -> ()
    func.call @report(%mf, %times#5, %times#4) : (!llvm.ptr, i64, i64) -> ()
    func.call @report(%mp, %times#7, %times#6) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_hs_free(%hs) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    llvm.call @free(%mem) : (!llvm.ptr) -> ()
    return %err : i64
  }

  // Transcript hash of 1 KiB, fix, then 16 KiB more: equal to the plain
  // hash of all 17 KiB for both lengths; timing of the 16 KiB part (both
  // hashes running against fixed, fastest of 5).
  func.func @test_tls_th_fixed() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c1024 = arith.constant 1024 : i64
    %c16384 = arith.constant 16384 : i64
    %c17408 = arith.constant 17408 : i64
    %big = arith.constant 9223372036854775807 : i64
    %msz = arith.constant 20480 : i64
    %mem = llvm.call @alloc_zeroed(%msz) : (i64) -> !llvm.ptr
    %data = llvm.getelementptr %mem[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %th = llvm.getelementptr %mem[17408] : (!llvm.ptr) -> !llvm.ptr, i8
    %ctx = llvm.getelementptr %mem[17824] : (!llvm.ptr) -> !llvm.ptr, i8
    %h1 = llvm.getelementptr %mem[18080] : (!llvm.ptr) -> !llvm.ptr, i8
    %h2 = llvm.getelementptr %mem[18144] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @rng_bytes(%data, %c17408) : (!llvm.ptr, i64) -> ()
    %rest = llvm.getelementptr %data[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    // SHA-256.
    func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
    func.call @tls_th_update(%th, %data, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_fix(%th, %c32) : (!llvm.ptr, i64) -> ()
    func.call @tls_th_update(%th, %rest, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c32, %h1) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha256_update(%ctx, %data, %c17408) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha256_final(%ctx, %h2) : (!llvm.ptr, !llvm.ptr) -> ()
    %s1 = func.call @t_memeq(%h1, %h2, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect(%c0, %s1, %c1) : (i64, i1, i64) -> i64
    // SHA-384.
    func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
    func.call @tls_th_update(%th, %data, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_fix(%th, %c48) : (!llvm.ptr, i64) -> ()
    func.call @tls_th_update(%th, %rest, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c48, %h1) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @sha384_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha512_update(%ctx, %data, %c17408) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha384_final(%ctx, %h2) : (!llvm.ptr, !llvm.ptr) -> ()
    %s2 = func.call @t_memeq(%h1, %h2, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2 = func.call @t_expect(%e1, %s2, %c2) : (i64, i1, i64) -> i64
    %t:2 = scf.for %rep = %c0 to %c5 step %c1 iter_args(%tb = %big, %tf = %big) -> (i64, i64) : i64 {
      func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      func.call @tls_th_update(%th, %rest, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %t1 = llvm.call @monotonic_ns() : () -> i64
      func.call @tls_th_fix(%th, %c32) : (!llvm.ptr, i64) -> ()
      %t2 = llvm.call @monotonic_ns() : () -> i64
      func.call @tls_th_update(%th, %rest, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %db = arith.subi %t1, %t0 : i64
      %df = arith.subi %t3, %t2 : i64
      %a = arith.minsi %tb, %db : i64
      %b = arith.minsi %tf, %df : i64
      scf.yield %a, %b : i64, i64
    }
    %m1 = llvm.mlir.addressof @m_th : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_th2 : !llvm.ptr
    %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#0) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#1) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @free(%mem) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
