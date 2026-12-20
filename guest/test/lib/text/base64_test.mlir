// base64 tests: RFC 4648 sec. 10 test vectors ("", f, fo, foo, foob,
// fooba, foobar) for encode and decode (decode returns the decoded byte
// count and writes exactly that many bytes), strict rejections, and a
// random encode/decode round trip.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @b64_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @b64_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @foobar("foobar") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @enc1("Zg==") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @enc2("Zm8=") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @enc3("Zm9v") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @enc4("Zm9vYg==") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @enc5("Zm9vYmE=") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @enc6("Zm9vYmFy") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej0("Zg=") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej1("Zm9vYmFy=") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej2("Zg==Zg==") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej3("Zg==Zm9v") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej4("Zm8=Zm9v") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej5("Zm9=") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej6("Zh==") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej7("Z===") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej8("=Zg=") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej9("Zg=v") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej10("====") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej11("Zm9v!g==") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej12("Zm9\0AZg==") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej13("Zm 9") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej14("Zm9v\FFg==") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rej15("Zm-_") {addr_space = 0 : i32}

  func.func private @xorshift(%s: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %s, %c13 : i64
    %s1 = arith.xori %s, %a : i64
    %b = arith.shrui %s1, %c7 : i64
    %s2 = arith.xori %s1, %b : i64
    %c = arith.shli %s2, %c17 : i64
    %s3 = arith.xori %s2, %c : i64
    return %s3 : i64
  }

  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i8 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    return %b : i8
  }

  func.func private @stb(%p: !llvm.ptr, %i: i64, %b: i8) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }

  // Buffer of m + 1 bytes, all 0xA5 (byte m is the overrun sentinel).
  func.func private @mkbuf(%m: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = arith.constant -91 : i8
    %m1 = arith.addi %m, %c1 : i64
    %p = llvm.call @alloc(%m1) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %m1 step %c1 : i64 {
      func.call @stb(%p, %i, %s) : (!llvm.ptr, i64, i8) -> ()
    }
    return %p : !llvm.ptr
  }

  func.func private @sentinel_ok(%p: !llvm.ptr, %m: i64) -> i1 {
    %s = arith.constant -91 : i8
    %b = func.call @ldb(%p, %m) : (!llvm.ptr, i64) -> i8
    %ok = arith.cmpi eq, %b, %s : i8
    return %ok : i1
  }

  // encode(src, n) returns m, equals exp[0..m) and writes nothing past m.
  func.func private @enc_case(%src: !llvm.ptr, %n: i64, %exp: !llvm.ptr, %m: i64) -> i1 {
    %out = func.call @mkbuf(%m) : (i64) -> !llvm.ptr
    %r = llvm.call @b64_encode(%src, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %len = arith.cmpi eq, %r, %m : i64
    %eq = func.call @t_memeq(%out, %exp, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %sen = func.call @sentinel_ok(%out, %m) : (!llvm.ptr, i64) -> i1
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %a = arith.andi %len, %eq : i1
    %ok = arith.andi %a, %sen : i1
    return %ok : i1
  }

  // decode(src, n) returns m, equals exp[0..m) and writes nothing past m.
  func.func private @dec_case(%src: !llvm.ptr, %n: i64, %exp: !llvm.ptr, %m: i64) -> i1 {
    %out = func.call @mkbuf(%m) : (i64) -> !llvm.ptr
    %r = llvm.call @b64_decode(%src, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %len = arith.cmpi eq, %r, %m : i64
    %eq = func.call @t_memeq(%out, %exp, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %sen = func.call @sentinel_ok(%out, %m) : (!llvm.ptr, i64) -> i1
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %a = arith.andi %len, %eq : i1
    %ok = arith.andi %a, %sen : i1
    return %ok : i1
  }

  // decode(src, n) returns -1.
  func.func private @rej_case(%src: !llvm.ptr, %n: i64) -> i1 {
    %cm1 = arith.constant -1 : i64
    %out = func.call @mkbuf(%n) : (i64) -> !llvm.ptr
    %r = llvm.call @b64_decode(%src, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %r, %cm1 : i64
    return %ok : i1
  }

  // Keeps the first nonzero error code: acc if set, else c if bad, else 0.
  func.func private @code(%acc: i64, %bad: i1, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %none = arith.cmpi eq, %acc, %c0 : i64
    %first = arith.andi %none, %bad : i1
    %r = arith.select %first, %c, %acc : i64
    return %r : i64
  }

  // RFC 4648 sec. 10: BASE64("") = "", ("f") = "Zg==", ("fo") = "Zm8=",
  // ("foo") = "Zm9v", ("foob") = "Zm9vYg==", ("fooba") = "Zm9vYmE=",
  // ("foobar") = "Zm9vYmFy".  Vector k: encode code 10 + k, decode 20 + k.
  func.func @test_base64_rfc4648() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %foobar = llvm.mlir.addressof @foobar : !llvm.ptr
    %ce0 = arith.constant 0 : i64
    %cm0 = arith.constant 0 : i64
    %ge0 = func.call @enc_case(%foobar, %ce0, %foobar, %cm0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %gd0 = func.call @dec_case(%foobar, %cm0, %foobar, %ce0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e1 = llvm.mlir.addressof @enc1 : !llvm.ptr
    %ce1 = arith.constant 1 : i64
    %cm1 = arith.constant 4 : i64
    %ge1 = func.call @enc_case(%foobar, %ce1, %e1, %cm1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %gd1 = func.call @dec_case(%e1, %cm1, %foobar, %ce1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e2 = llvm.mlir.addressof @enc2 : !llvm.ptr
    %ce2 = arith.constant 2 : i64
    %cm2 = arith.constant 4 : i64
    %ge2 = func.call @enc_case(%foobar, %ce2, %e2, %cm2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %gd2 = func.call @dec_case(%e2, %cm2, %foobar, %ce2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e3 = llvm.mlir.addressof @enc3 : !llvm.ptr
    %ce3 = arith.constant 3 : i64
    %cm3 = arith.constant 4 : i64
    %ge3 = func.call @enc_case(%foobar, %ce3, %e3, %cm3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %gd3 = func.call @dec_case(%e3, %cm3, %foobar, %ce3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e4 = llvm.mlir.addressof @enc4 : !llvm.ptr
    %ce4 = arith.constant 4 : i64
    %cm4 = arith.constant 8 : i64
    %ge4 = func.call @enc_case(%foobar, %ce4, %e4, %cm4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %gd4 = func.call @dec_case(%e4, %cm4, %foobar, %ce4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e5 = llvm.mlir.addressof @enc5 : !llvm.ptr
    %ce5 = arith.constant 5 : i64
    %cm5 = arith.constant 8 : i64
    %ge5 = func.call @enc_case(%foobar, %ce5, %e5, %cm5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %gd5 = func.call @dec_case(%e5, %cm5, %foobar, %ce5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e6 = llvm.mlir.addressof @enc6 : !llvm.ptr
    %ce6 = arith.constant 6 : i64
    %cm6 = arith.constant 8 : i64
    %ge6 = func.call @enc_case(%foobar, %ce6, %e6, %cm6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %gd6 = func.call @dec_case(%e6, %cm6, %foobar, %ce6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %codege0 = arith.constant 10 : i64
    %badge0 = arith.xori %ge0, %true : i1
    %accge0 = func.call @code(%c0, %badge0, %codege0) : (i64, i1, i64) -> i64
    %codegd0 = arith.constant 20 : i64
    %badgd0 = arith.xori %gd0, %true : i1
    %accgd0 = func.call @code(%accge0, %badgd0, %codegd0) : (i64, i1, i64) -> i64
    %codege1 = arith.constant 11 : i64
    %badge1 = arith.xori %ge1, %true : i1
    %accge1 = func.call @code(%accgd0, %badge1, %codege1) : (i64, i1, i64) -> i64
    %codegd1 = arith.constant 21 : i64
    %badgd1 = arith.xori %gd1, %true : i1
    %accgd1 = func.call @code(%accge1, %badgd1, %codegd1) : (i64, i1, i64) -> i64
    %codege2 = arith.constant 12 : i64
    %badge2 = arith.xori %ge2, %true : i1
    %accge2 = func.call @code(%accgd1, %badge2, %codege2) : (i64, i1, i64) -> i64
    %codegd2 = arith.constant 22 : i64
    %badgd2 = arith.xori %gd2, %true : i1
    %accgd2 = func.call @code(%accge2, %badgd2, %codegd2) : (i64, i1, i64) -> i64
    %codege3 = arith.constant 13 : i64
    %badge3 = arith.xori %ge3, %true : i1
    %accge3 = func.call @code(%accgd2, %badge3, %codege3) : (i64, i1, i64) -> i64
    %codegd3 = arith.constant 23 : i64
    %badgd3 = arith.xori %gd3, %true : i1
    %accgd3 = func.call @code(%accge3, %badgd3, %codegd3) : (i64, i1, i64) -> i64
    %codege4 = arith.constant 14 : i64
    %badge4 = arith.xori %ge4, %true : i1
    %accge4 = func.call @code(%accgd3, %badge4, %codege4) : (i64, i1, i64) -> i64
    %codegd4 = arith.constant 24 : i64
    %badgd4 = arith.xori %gd4, %true : i1
    %accgd4 = func.call @code(%accge4, %badgd4, %codegd4) : (i64, i1, i64) -> i64
    %codege5 = arith.constant 15 : i64
    %badge5 = arith.xori %ge5, %true : i1
    %accge5 = func.call @code(%accgd4, %badge5, %codege5) : (i64, i1, i64) -> i64
    %codegd5 = arith.constant 25 : i64
    %badgd5 = arith.xori %gd5, %true : i1
    %accgd5 = func.call @code(%accge5, %badgd5, %codegd5) : (i64, i1, i64) -> i64
    %codege6 = arith.constant 16 : i64
    %badge6 = arith.xori %ge6, %true : i1
    %accge6 = func.call @code(%accgd5, %badge6, %codege6) : (i64, i1, i64) -> i64
    %codegd6 = arith.constant 26 : i64
    %badgd6 = arith.xori %gd6, %true : i1
    %accgd6 = func.call @code(%accge6, %badgd6, %codegd6) : (i64, i1, i64) -> i64
    return %accgd6 : i64
  }

  // Inputs that must be rejected (code):
  //   30: "Zg="
  //   31: "Zm9vYmFy="
  //   32: "Zg==Zg=="
  //   33: "Zg==Zm9v"
  //   34: "Zm8=Zm9v"
  //   35: "Zm9="
  //   36: "Zh=="
  //   37: "Z==="
  //   38: "=Zg="
  //   39: "Zg=v"
  //   40: "===="
  //   41: "Zm9v!g=="
  //   42: "Zm9\nZg=="
  //   43: "Zm 9"
  //   44: "Zm9v\xffg=="
  //   45: "Zm-_"
  // i.e. bad lengths, padding outside the final quantum, '=' in the first
  // two positions or followed by data, non-zero discarded bits, and
  // characters outside the alphabet (whitespace, 0xFF, URL-safe "-_").
  func.func @test_base64_reject() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %r0 = llvm.mlir.addressof @rej0 : !llvm.ptr
    %n0 = arith.constant 3 : i64
    %g0 = func.call @rej_case(%r0, %n0) : (!llvm.ptr, i64) -> i1
    %code0 = arith.constant 30 : i64
    %bad0 = arith.xori %g0, %true : i1
    %acc0 = func.call @code(%c0, %bad0, %code0) : (i64, i1, i64) -> i64
    %r1 = llvm.mlir.addressof @rej1 : !llvm.ptr
    %n1 = arith.constant 9 : i64
    %g1 = func.call @rej_case(%r1, %n1) : (!llvm.ptr, i64) -> i1
    %code1 = arith.constant 31 : i64
    %bad1 = arith.xori %g1, %true : i1
    %acc1 = func.call @code(%acc0, %bad1, %code1) : (i64, i1, i64) -> i64
    %r2 = llvm.mlir.addressof @rej2 : !llvm.ptr
    %n2 = arith.constant 8 : i64
    %g2 = func.call @rej_case(%r2, %n2) : (!llvm.ptr, i64) -> i1
    %code2 = arith.constant 32 : i64
    %bad2 = arith.xori %g2, %true : i1
    %acc2 = func.call @code(%acc1, %bad2, %code2) : (i64, i1, i64) -> i64
    %r3 = llvm.mlir.addressof @rej3 : !llvm.ptr
    %n3 = arith.constant 8 : i64
    %g3 = func.call @rej_case(%r3, %n3) : (!llvm.ptr, i64) -> i1
    %code3 = arith.constant 33 : i64
    %bad3 = arith.xori %g3, %true : i1
    %acc3 = func.call @code(%acc2, %bad3, %code3) : (i64, i1, i64) -> i64
    %r4 = llvm.mlir.addressof @rej4 : !llvm.ptr
    %n4 = arith.constant 8 : i64
    %g4 = func.call @rej_case(%r4, %n4) : (!llvm.ptr, i64) -> i1
    %code4 = arith.constant 34 : i64
    %bad4 = arith.xori %g4, %true : i1
    %acc4 = func.call @code(%acc3, %bad4, %code4) : (i64, i1, i64) -> i64
    %r5 = llvm.mlir.addressof @rej5 : !llvm.ptr
    %n5 = arith.constant 4 : i64
    %g5 = func.call @rej_case(%r5, %n5) : (!llvm.ptr, i64) -> i1
    %code5 = arith.constant 35 : i64
    %bad5 = arith.xori %g5, %true : i1
    %acc5 = func.call @code(%acc4, %bad5, %code5) : (i64, i1, i64) -> i64
    %r6 = llvm.mlir.addressof @rej6 : !llvm.ptr
    %n6 = arith.constant 4 : i64
    %g6 = func.call @rej_case(%r6, %n6) : (!llvm.ptr, i64) -> i1
    %code6 = arith.constant 36 : i64
    %bad6 = arith.xori %g6, %true : i1
    %acc6 = func.call @code(%acc5, %bad6, %code6) : (i64, i1, i64) -> i64
    %r7 = llvm.mlir.addressof @rej7 : !llvm.ptr
    %n7 = arith.constant 4 : i64
    %g7 = func.call @rej_case(%r7, %n7) : (!llvm.ptr, i64) -> i1
    %code7 = arith.constant 37 : i64
    %bad7 = arith.xori %g7, %true : i1
    %acc7 = func.call @code(%acc6, %bad7, %code7) : (i64, i1, i64) -> i64
    %r8 = llvm.mlir.addressof @rej8 : !llvm.ptr
    %n8 = arith.constant 4 : i64
    %g8 = func.call @rej_case(%r8, %n8) : (!llvm.ptr, i64) -> i1
    %code8 = arith.constant 38 : i64
    %bad8 = arith.xori %g8, %true : i1
    %acc8 = func.call @code(%acc7, %bad8, %code8) : (i64, i1, i64) -> i64
    %r9 = llvm.mlir.addressof @rej9 : !llvm.ptr
    %n9 = arith.constant 4 : i64
    %g9 = func.call @rej_case(%r9, %n9) : (!llvm.ptr, i64) -> i1
    %code9 = arith.constant 39 : i64
    %bad9 = arith.xori %g9, %true : i1
    %acc9 = func.call @code(%acc8, %bad9, %code9) : (i64, i1, i64) -> i64
    %r10 = llvm.mlir.addressof @rej10 : !llvm.ptr
    %n10 = arith.constant 4 : i64
    %g10 = func.call @rej_case(%r10, %n10) : (!llvm.ptr, i64) -> i1
    %code10 = arith.constant 40 : i64
    %bad10 = arith.xori %g10, %true : i1
    %acc10 = func.call @code(%acc9, %bad10, %code10) : (i64, i1, i64) -> i64
    %r11 = llvm.mlir.addressof @rej11 : !llvm.ptr
    %n11 = arith.constant 8 : i64
    %g11 = func.call @rej_case(%r11, %n11) : (!llvm.ptr, i64) -> i1
    %code11 = arith.constant 41 : i64
    %bad11 = arith.xori %g11, %true : i1
    %acc11 = func.call @code(%acc10, %bad11, %code11) : (i64, i1, i64) -> i64
    %r12 = llvm.mlir.addressof @rej12 : !llvm.ptr
    %n12 = arith.constant 8 : i64
    %g12 = func.call @rej_case(%r12, %n12) : (!llvm.ptr, i64) -> i1
    %code12 = arith.constant 42 : i64
    %bad12 = arith.xori %g12, %true : i1
    %acc12 = func.call @code(%acc11, %bad12, %code12) : (i64, i1, i64) -> i64
    %r13 = llvm.mlir.addressof @rej13 : !llvm.ptr
    %n13 = arith.constant 4 : i64
    %g13 = func.call @rej_case(%r13, %n13) : (!llvm.ptr, i64) -> i1
    %code13 = arith.constant 43 : i64
    %bad13 = arith.xori %g13, %true : i1
    %acc13 = func.call @code(%acc12, %bad13, %code13) : (i64, i1, i64) -> i64
    %r14 = llvm.mlir.addressof @rej14 : !llvm.ptr
    %n14 = arith.constant 8 : i64
    %g14 = func.call @rej_case(%r14, %n14) : (!llvm.ptr, i64) -> i1
    %code14 = arith.constant 44 : i64
    %bad14 = arith.xori %g14, %true : i1
    %acc14 = func.call @code(%acc13, %bad14, %code14) : (i64, i1, i64) -> i64
    %r15 = llvm.mlir.addressof @rej15 : !llvm.ptr
    %n15 = arith.constant 4 : i64
    %g15 = func.call @rej_case(%r15, %n15) : (!llvm.ptr, i64) -> i1
    %code15 = arith.constant 45 : i64
    %bad15 = arith.xori %g15, %true : i1
    %acc15 = func.call @code(%acc14, %bad15, %code15) : (i64, i1, i64) -> i64
    return %acc15 : i64
  }

  // 500 random byte strings of length 0..63: decode(encode(x)) == x and
  // the lengths are 4 * ceil(n / 3) and n.  Codes 1, 2.
  func.func @test_base64_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %c500 = arith.constant 500 : i64
    %seed = arith.constant 88172645463325252 : i64
    %r:2 = scf.for %it = %c0 to %c500 step %c1 iter_args(%acc = %c0, %s = %seed) -> (i64, i64) : i64 {
      %s1 = func.call @xorshift(%s) : (i64) -> i64
      %n = arith.remui %s1, %c64 : i64
      %src = func.call @mkbuf(%n) : (i64) -> !llvm.ptr
      %s2 = scf.for %i = %c0 to %n step %c1 iter_args(%t = %s1) -> (i64) : i64 {
        %t1 = func.call @xorshift(%t) : (i64) -> i64
        %b = arith.trunci %t1 : i64 to i8
        func.call @stb(%src, %i, %b) : (!llvm.ptr, i64, i8) -> ()
        scf.yield %t1 : i64
      }
      %n2 = arith.addi %n, %c2 : i64
      %g = arith.divui %n2, %c3 : i64
      %m = arith.muli %g, %c4 : i64
      %enc = func.call @mkbuf(%m) : (i64) -> !llvm.ptr
      %dec = func.call @mkbuf(%n) : (i64) -> !llvm.ptr
      %me = llvm.call @b64_encode(%src, %n, %enc) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %md = llvm.call @b64_decode(%enc, %me, %dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %eq = func.call @t_memeq(%src, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      llvm.call @free(%src) : (!llvm.ptr) -> ()
      llvm.call @free(%enc) : (!llvm.ptr) -> ()
      llvm.call @free(%dec) : (!llvm.ptr) -> ()
      %bme = arith.cmpi ne, %me, %m : i64
      %bmd = arith.cmpi ne, %md, %n : i64
      %blen = arith.ori %bme, %bmd : i1
      %true = arith.constant true
      %beq = arith.xori %eq, %true : i1
      %e1 = func.call @code(%acc, %blen, %c1) : (i64, i1, i64) -> i64
      %e2 = func.call @code(%e1, %beq, %c2) : (i64, i1, i64) -> i64
      scf.yield %e2, %s2 : i64, i64
    }
    return %r#0 : i64
  }
}
