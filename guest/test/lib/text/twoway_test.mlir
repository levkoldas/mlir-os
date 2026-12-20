// twoway_search tests.  Haystacks and needles live in heap buffers of
// exactly their length, so a read past either end leaves the allocation.
// Fixed cases plus a randomized comparison against naive search with
// periodic needles (a^k b, (ab)^k) and matches placed at the very end of
// the haystack.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @twoway_search(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @s0("abcabdabcababcabd") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s1("abcabd") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s2("aaaaaaaaaaaaaaaaab") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s3("aaaaaaaaab") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s4("ababababababababca") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s5("ababababca") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s6("mississippi") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s7("issip") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s8("ppi") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s9("i") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s10("mississippix") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s11("ssx") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s12("abc") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s13("a") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s14("aaaaab") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s15("aab") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s16("abababababc") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s17("ababc") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s18("xyzzyxyzzyz") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s19("zyz") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s20("GCATCGCAGAGAGTATACAGTACG") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s21("GCAGAGAG") {addr_space = 0 : i32}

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

  // Heap buffer of exactly max(n, 1) bytes.
  func.func private @buf(%n: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %m = arith.maxui %n, %c1 : i64
    %p = llvm.call @alloc(%m) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Copy of src[0..n) in a buffer of exactly n bytes.
  func.func private @dup(%src: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = func.call @buf(%n) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = func.call @ldb(%src, %i) : (!llvm.ptr, i64) -> i8
      func.call @stb(%p, %i, %b) : (!llvm.ptr, i64, i8) -> ()
    }
    return %p : !llvm.ptr
  }

  // Keeps the first nonzero error code: acc if set, else c if bad, else 0.
  func.func private @code(%acc: i64, %bad: i1, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %none = arith.cmpi eq, %acc, %c0 : i64
    %first = arith.andi %none, %bad : i1
    %r = arith.select %first, %c, %acc : i64
    return %r : i64
  }

  // First j with hay[j..j+m) == needle, 0 if m == 0, -1 if none.
  func.func private @naive(%hay: !llvm.ptr, %n: i64, %needle: !llvm.ptr, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %fits = arith.cmpi ule, %m, %n : i64
    %r = scf.if %fits -> (i64) {
      %d = arith.subi %n, %m : i64
      %end = arith.addi %d, %c1 : i64
      %f = scf.for %j = %c0 to %end step %c1 iter_args(%w = %cm1) -> (i64) : i64 {
        %eq = scf.for %i = %c0 to %m step %c1 iter_args(%ok = %true) -> (i1) : i64 {
          %hj = arith.addi %i, %j : i64
          %a = func.call @ldb(%needle, %i) : (!llvm.ptr, i64) -> i8
          %b = func.call @ldb(%hay, %hj) : (!llvm.ptr, i64) -> i8
          %e = arith.cmpi eq, %a, %b : i8
          %ok1 = arith.andi %ok, %e : i1
          scf.yield %ok1 : i1
        }
        %unset = arith.cmpi eq, %w, %cm1 : i64
        %take = arith.andi %eq, %unset : i1
        %w1 = arith.select %take, %j, %w : i64
        scf.yield %w1 : i64
      }
      scf.yield %f : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Fixed cases, haystack / needle -> expected (code):
  //   1: "abcabdabcababcabd" / "abcabd" -> 0
  //   2: "aaaaaaaaaaaaaaaaab" / "aaaaaaaaab" -> 8
  //   3: "ababababababababca" / "ababababca" -> 8
  //   4: "mississippi" / "issip" -> 4
  //   5: "mississippi" / "ppi" -> 8
  //   6: "mississippi" / "i" -> 1
  //   7: "mississippi" / "mississippi" -> 0
  //   8: "mississippi" / "mississippix" -> -1
  //   9: "mississippi" / "ssx" -> -1
  //   10: "abc" / "" -> 0
  //   11: "" / "" -> 0
  //   12: "" / "a" -> -1
  //   13: "aaaaab" / "aab" -> 3
  //   14: "abababababc" / "ababc" -> 6
  //   15: "xyzzyxyzzyz" / "zyz" -> 8
  //   16: "GCATCGCAGAGAGTATACAGTACG" / "GCAGAGAG" -> 5
  func.func @test_twoway_fixed() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hg0 = llvm.mlir.addressof @s0 : !llvm.ptr
    %hl0 = arith.constant 17 : i64
    %h0 = func.call @dup(%hg0, %hl0) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg0 = llvm.mlir.addressof @s1 : !llvm.ptr
    %ndl0 = arith.constant 6 : i64
    %nd0 = func.call @dup(%ndg0, %ndl0) : (!llvm.ptr, i64) -> !llvm.ptr
    %r0 = llvm.call @twoway_search(%h0, %hl0, %nd0, %ndl0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x0 = arith.constant 0 : i64
    %b0 = arith.cmpi ne, %r0, %x0 : i64
    %k0 = arith.constant 1 : i64
    %a0 = func.call @code(%c0, %b0, %k0) : (i64, i1, i64) -> i64
    llvm.call @free(%h0) : (!llvm.ptr) -> ()
    llvm.call @free(%nd0) : (!llvm.ptr) -> ()
    %hg1 = llvm.mlir.addressof @s2 : !llvm.ptr
    %hl1 = arith.constant 18 : i64
    %h1 = func.call @dup(%hg1, %hl1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg1 = llvm.mlir.addressof @s3 : !llvm.ptr
    %ndl1 = arith.constant 10 : i64
    %nd1 = func.call @dup(%ndg1, %ndl1) : (!llvm.ptr, i64) -> !llvm.ptr
    %r1 = llvm.call @twoway_search(%h1, %hl1, %nd1, %ndl1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x1 = arith.constant 8 : i64
    %b1 = arith.cmpi ne, %r1, %x1 : i64
    %k1 = arith.constant 2 : i64
    %a1 = func.call @code(%a0, %b1, %k1) : (i64, i1, i64) -> i64
    llvm.call @free(%h1) : (!llvm.ptr) -> ()
    llvm.call @free(%nd1) : (!llvm.ptr) -> ()
    %hg2 = llvm.mlir.addressof @s4 : !llvm.ptr
    %hl2 = arith.constant 18 : i64
    %h2 = func.call @dup(%hg2, %hl2) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg2 = llvm.mlir.addressof @s5 : !llvm.ptr
    %ndl2 = arith.constant 10 : i64
    %nd2 = func.call @dup(%ndg2, %ndl2) : (!llvm.ptr, i64) -> !llvm.ptr
    %r2 = llvm.call @twoway_search(%h2, %hl2, %nd2, %ndl2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x2 = arith.constant 8 : i64
    %b2 = arith.cmpi ne, %r2, %x2 : i64
    %k2 = arith.constant 3 : i64
    %a2 = func.call @code(%a1, %b2, %k2) : (i64, i1, i64) -> i64
    llvm.call @free(%h2) : (!llvm.ptr) -> ()
    llvm.call @free(%nd2) : (!llvm.ptr) -> ()
    %hg3 = llvm.mlir.addressof @s6 : !llvm.ptr
    %hl3 = arith.constant 11 : i64
    %h3 = func.call @dup(%hg3, %hl3) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg3 = llvm.mlir.addressof @s7 : !llvm.ptr
    %ndl3 = arith.constant 5 : i64
    %nd3 = func.call @dup(%ndg3, %ndl3) : (!llvm.ptr, i64) -> !llvm.ptr
    %r3 = llvm.call @twoway_search(%h3, %hl3, %nd3, %ndl3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x3 = arith.constant 4 : i64
    %b3 = arith.cmpi ne, %r3, %x3 : i64
    %k3 = arith.constant 4 : i64
    %a3 = func.call @code(%a2, %b3, %k3) : (i64, i1, i64) -> i64
    llvm.call @free(%h3) : (!llvm.ptr) -> ()
    llvm.call @free(%nd3) : (!llvm.ptr) -> ()
    %hg4 = llvm.mlir.addressof @s6 : !llvm.ptr
    %hl4 = arith.constant 11 : i64
    %h4 = func.call @dup(%hg4, %hl4) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg4 = llvm.mlir.addressof @s8 : !llvm.ptr
    %ndl4 = arith.constant 3 : i64
    %nd4 = func.call @dup(%ndg4, %ndl4) : (!llvm.ptr, i64) -> !llvm.ptr
    %r4 = llvm.call @twoway_search(%h4, %hl4, %nd4, %ndl4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x4 = arith.constant 8 : i64
    %b4 = arith.cmpi ne, %r4, %x4 : i64
    %k4 = arith.constant 5 : i64
    %a4 = func.call @code(%a3, %b4, %k4) : (i64, i1, i64) -> i64
    llvm.call @free(%h4) : (!llvm.ptr) -> ()
    llvm.call @free(%nd4) : (!llvm.ptr) -> ()
    %hg5 = llvm.mlir.addressof @s6 : !llvm.ptr
    %hl5 = arith.constant 11 : i64
    %h5 = func.call @dup(%hg5, %hl5) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg5 = llvm.mlir.addressof @s9 : !llvm.ptr
    %ndl5 = arith.constant 1 : i64
    %nd5 = func.call @dup(%ndg5, %ndl5) : (!llvm.ptr, i64) -> !llvm.ptr
    %r5 = llvm.call @twoway_search(%h5, %hl5, %nd5, %ndl5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x5 = arith.constant 1 : i64
    %b5 = arith.cmpi ne, %r5, %x5 : i64
    %k5 = arith.constant 6 : i64
    %a5 = func.call @code(%a4, %b5, %k5) : (i64, i1, i64) -> i64
    llvm.call @free(%h5) : (!llvm.ptr) -> ()
    llvm.call @free(%nd5) : (!llvm.ptr) -> ()
    %hg6 = llvm.mlir.addressof @s6 : !llvm.ptr
    %hl6 = arith.constant 11 : i64
    %h6 = func.call @dup(%hg6, %hl6) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg6 = llvm.mlir.addressof @s6 : !llvm.ptr
    %ndl6 = arith.constant 11 : i64
    %nd6 = func.call @dup(%ndg6, %ndl6) : (!llvm.ptr, i64) -> !llvm.ptr
    %r6 = llvm.call @twoway_search(%h6, %hl6, %nd6, %ndl6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x6 = arith.constant 0 : i64
    %b6 = arith.cmpi ne, %r6, %x6 : i64
    %k6 = arith.constant 7 : i64
    %a6 = func.call @code(%a5, %b6, %k6) : (i64, i1, i64) -> i64
    llvm.call @free(%h6) : (!llvm.ptr) -> ()
    llvm.call @free(%nd6) : (!llvm.ptr) -> ()
    %hg7 = llvm.mlir.addressof @s6 : !llvm.ptr
    %hl7 = arith.constant 11 : i64
    %h7 = func.call @dup(%hg7, %hl7) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg7 = llvm.mlir.addressof @s10 : !llvm.ptr
    %ndl7 = arith.constant 12 : i64
    %nd7 = func.call @dup(%ndg7, %ndl7) : (!llvm.ptr, i64) -> !llvm.ptr
    %r7 = llvm.call @twoway_search(%h7, %hl7, %nd7, %ndl7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x7 = arith.constant -1 : i64
    %b7 = arith.cmpi ne, %r7, %x7 : i64
    %k7 = arith.constant 8 : i64
    %a7 = func.call @code(%a6, %b7, %k7) : (i64, i1, i64) -> i64
    llvm.call @free(%h7) : (!llvm.ptr) -> ()
    llvm.call @free(%nd7) : (!llvm.ptr) -> ()
    %hg8 = llvm.mlir.addressof @s6 : !llvm.ptr
    %hl8 = arith.constant 11 : i64
    %h8 = func.call @dup(%hg8, %hl8) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg8 = llvm.mlir.addressof @s11 : !llvm.ptr
    %ndl8 = arith.constant 3 : i64
    %nd8 = func.call @dup(%ndg8, %ndl8) : (!llvm.ptr, i64) -> !llvm.ptr
    %r8 = llvm.call @twoway_search(%h8, %hl8, %nd8, %ndl8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x8 = arith.constant -1 : i64
    %b8 = arith.cmpi ne, %r8, %x8 : i64
    %k8 = arith.constant 9 : i64
    %a8 = func.call @code(%a7, %b8, %k8) : (i64, i1, i64) -> i64
    llvm.call @free(%h8) : (!llvm.ptr) -> ()
    llvm.call @free(%nd8) : (!llvm.ptr) -> ()
    %hg9 = llvm.mlir.addressof @s12 : !llvm.ptr
    %hl9 = arith.constant 3 : i64
    %h9 = func.call @dup(%hg9, %hl9) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndl9 = arith.constant 0 : i64
    %nd9 = func.call @dup(%null, %ndl9) : (!llvm.ptr, i64) -> !llvm.ptr
    %r9 = llvm.call @twoway_search(%h9, %hl9, %nd9, %ndl9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x9 = arith.constant 0 : i64
    %b9 = arith.cmpi ne, %r9, %x9 : i64
    %k9 = arith.constant 10 : i64
    %a9 = func.call @code(%a8, %b9, %k9) : (i64, i1, i64) -> i64
    llvm.call @free(%h9) : (!llvm.ptr) -> ()
    llvm.call @free(%nd9) : (!llvm.ptr) -> ()
    %hl10 = arith.constant 0 : i64
    %h10 = func.call @dup(%null, %hl10) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndl10 = arith.constant 0 : i64
    %nd10 = func.call @dup(%null, %ndl10) : (!llvm.ptr, i64) -> !llvm.ptr
    %r10 = llvm.call @twoway_search(%h10, %hl10, %nd10, %ndl10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x10 = arith.constant 0 : i64
    %b10 = arith.cmpi ne, %r10, %x10 : i64
    %k10 = arith.constant 11 : i64
    %a10 = func.call @code(%a9, %b10, %k10) : (i64, i1, i64) -> i64
    llvm.call @free(%h10) : (!llvm.ptr) -> ()
    llvm.call @free(%nd10) : (!llvm.ptr) -> ()
    %hl11 = arith.constant 0 : i64
    %h11 = func.call @dup(%null, %hl11) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg11 = llvm.mlir.addressof @s13 : !llvm.ptr
    %ndl11 = arith.constant 1 : i64
    %nd11 = func.call @dup(%ndg11, %ndl11) : (!llvm.ptr, i64) -> !llvm.ptr
    %r11 = llvm.call @twoway_search(%h11, %hl11, %nd11, %ndl11) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x11 = arith.constant -1 : i64
    %b11 = arith.cmpi ne, %r11, %x11 : i64
    %k11 = arith.constant 12 : i64
    %a11 = func.call @code(%a10, %b11, %k11) : (i64, i1, i64) -> i64
    llvm.call @free(%h11) : (!llvm.ptr) -> ()
    llvm.call @free(%nd11) : (!llvm.ptr) -> ()
    %hg12 = llvm.mlir.addressof @s14 : !llvm.ptr
    %hl12 = arith.constant 6 : i64
    %h12 = func.call @dup(%hg12, %hl12) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg12 = llvm.mlir.addressof @s15 : !llvm.ptr
    %ndl12 = arith.constant 3 : i64
    %nd12 = func.call @dup(%ndg12, %ndl12) : (!llvm.ptr, i64) -> !llvm.ptr
    %r12 = llvm.call @twoway_search(%h12, %hl12, %nd12, %ndl12) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x12 = arith.constant 3 : i64
    %b12 = arith.cmpi ne, %r12, %x12 : i64
    %k12 = arith.constant 13 : i64
    %a12 = func.call @code(%a11, %b12, %k12) : (i64, i1, i64) -> i64
    llvm.call @free(%h12) : (!llvm.ptr) -> ()
    llvm.call @free(%nd12) : (!llvm.ptr) -> ()
    %hg13 = llvm.mlir.addressof @s16 : !llvm.ptr
    %hl13 = arith.constant 11 : i64
    %h13 = func.call @dup(%hg13, %hl13) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg13 = llvm.mlir.addressof @s17 : !llvm.ptr
    %ndl13 = arith.constant 5 : i64
    %nd13 = func.call @dup(%ndg13, %ndl13) : (!llvm.ptr, i64) -> !llvm.ptr
    %r13 = llvm.call @twoway_search(%h13, %hl13, %nd13, %ndl13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x13 = arith.constant 6 : i64
    %b13 = arith.cmpi ne, %r13, %x13 : i64
    %k13 = arith.constant 14 : i64
    %a13 = func.call @code(%a12, %b13, %k13) : (i64, i1, i64) -> i64
    llvm.call @free(%h13) : (!llvm.ptr) -> ()
    llvm.call @free(%nd13) : (!llvm.ptr) -> ()
    %hg14 = llvm.mlir.addressof @s18 : !llvm.ptr
    %hl14 = arith.constant 11 : i64
    %h14 = func.call @dup(%hg14, %hl14) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg14 = llvm.mlir.addressof @s19 : !llvm.ptr
    %ndl14 = arith.constant 3 : i64
    %nd14 = func.call @dup(%ndg14, %ndl14) : (!llvm.ptr, i64) -> !llvm.ptr
    %r14 = llvm.call @twoway_search(%h14, %hl14, %nd14, %ndl14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x14 = arith.constant 8 : i64
    %b14 = arith.cmpi ne, %r14, %x14 : i64
    %k14 = arith.constant 15 : i64
    %a14 = func.call @code(%a13, %b14, %k14) : (i64, i1, i64) -> i64
    llvm.call @free(%h14) : (!llvm.ptr) -> ()
    llvm.call @free(%nd14) : (!llvm.ptr) -> ()
    %hg15 = llvm.mlir.addressof @s20 : !llvm.ptr
    %hl15 = arith.constant 24 : i64
    %h15 = func.call @dup(%hg15, %hl15) : (!llvm.ptr, i64) -> !llvm.ptr
    %ndg15 = llvm.mlir.addressof @s21 : !llvm.ptr
    %ndl15 = arith.constant 8 : i64
    %nd15 = func.call @dup(%ndg15, %ndl15) : (!llvm.ptr, i64) -> !llvm.ptr
    %r15 = llvm.call @twoway_search(%h15, %hl15, %nd15, %ndl15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x15 = arith.constant 5 : i64
    %b15 = arith.cmpi ne, %r15, %x15 : i64
    %k15 = arith.constant 16 : i64
    %a15 = func.call @code(%a14, %b15, %k15) : (i64, i1, i64) -> i64
    llvm.call @free(%h15) : (!llvm.ptr) -> ()
    llvm.call @free(%nd15) : (!llvm.ptr) -> ()
    return %a15 : i64
  }

  // 4000 random cases vs naive search.  Needle kind (it mod 4): random
  // over {a, b} (length 1..12), a^(m-1) b, (ab)^* truncated to m, random
  // over {a, b, c} (length 1..6).  Haystack (length 0..99, kind (it / 4)
  // mod 3): random over {a, b}, mostly a with sparse b, mostly ab
  // alternating with sparse a.  Half of the cases plant the needle at the
  // very end of the haystack, a third of the others at a random offset.
  // Code 1.
  func.func @test_twoway_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c100 = arith.constant 100 : i64
    %c4000 = arith.constant 4000 : i64
    %ch_a = arith.constant 97 : i64
    %seed = arith.constant 88172645463325252 : i64
    %r:2 = scf.for %it = %c0 to %c4000 step %c1 iter_args(%acc = %c0, %s = %seed) -> (i64, i64) : i64 {
      %nk = arith.remui %it, %c4 : i64
      %itq = arith.divui %it, %c4 : i64
      %hk = arith.remui %itq, %c3 : i64
      %s1 = func.call @xorshift(%s) : (i64) -> i64
      %short = arith.cmpi eq, %nk, %c3 : i64
      %mmax = arith.select %short, %c6, %c12 : i64
      %mr = arith.remui %s1, %mmax : i64
      %m = arith.addi %mr, %c1 : i64
      %s2 = func.call @xorshift(%s1) : (i64) -> i64
      %n = arith.remui %s2, %c100 : i64
      %needle = func.call @buf(%m) : (i64) -> !llvm.ptr
      %mlast = arith.subi %m, %c1 : i64
      %s3 = scf.for %i = %c0 to %m step %c1 iter_args(%t = %s2) -> (i64) : i64 {
        %t1 = func.call @xorshift(%t) : (i64) -> i64
        %bit = arith.andi %t1, %c1 : i64
        %tri = arith.remui %t1, %c3 : i64
        %islast = arith.cmpi eq, %i, %mlast : i64
        %v1 = arith.extui %islast : i1 to i64
        %v2 = arith.andi %i, %c1 : i64
        %is0 = arith.cmpi eq, %nk, %c0 : i64
        %is1 = arith.cmpi eq, %nk, %c1 : i64
        %is2 = arith.cmpi eq, %nk, %c2 : i64
        %x2 = arith.select %is2, %v2, %tri : i64
        %x1 = arith.select %is1, %v1, %x2 : i64
        %x0 = arith.select %is0, %bit, %x1 : i64
        %ch = arith.addi %x0, %ch_a : i64
        %b = arith.trunci %ch : i64 to i8
        func.call @stb(%needle, %i, %b) : (!llvm.ptr, i64, i8) -> ()
        scf.yield %t1 : i64
      }
      %hay = func.call @buf(%n) : (i64) -> !llvm.ptr
      %s4 = scf.for %i = %c0 to %n step %c1 iter_args(%t = %s3) -> (i64) : i64 {
        %t1 = func.call @xorshift(%t) : (i64) -> i64
        %bit = arith.andi %t1, %c1 : i64
        %r8 = arith.andi %t1, %c7 : i64
        %rare = arith.cmpi eq, %r8, %c0 : i64
        %rare64 = arith.extui %rare : i1 to i64
        %alt = arith.andi %i, %c1 : i64
        %alt2 = arith.select %rare, %c0, %alt : i64
        %is0 = arith.cmpi eq, %hk, %c0 : i64
        %is1 = arith.cmpi eq, %hk, %c1 : i64
        %x1 = arith.select %is1, %rare64, %alt2 : i64
        %x0 = arith.select %is0, %bit, %x1 : i64
        %ch = arith.addi %x0, %ch_a : i64
        %b = arith.trunci %ch : i64 to i8
        func.call @stb(%hay, %i, %b) : (!llvm.ptr, i64, i8) -> ()
        scf.yield %t1 : i64
      }
      %s5 = func.call @xorshift(%s4) : (i64) -> i64
      %fits = arith.cmpi ule, %m, %n : i64
      %room = arith.subi %n, %m : i64
      %room1 = arith.addi %room, %c1 : i64
      %pick2 = arith.remui %s5, %c2 : i64
      %pick6 = arith.remui %s5, %c6 : i64
      %atend = arith.cmpi eq, %pick2, %c0 : i64
      %atrand = arith.cmpi eq, %pick6, %c1 : i64
      %plant0 = arith.ori %atend, %atrand : i1
      %plant = arith.andi %plant0, %fits : i1
      scf.if %plant {
        %s6 = func.call @xorshift(%s5) : (i64) -> i64
        %rp = arith.remui %s6, %room1 : i64
        %pos = arith.select %atend, %room, %rp : i64
        scf.for %i = %c0 to %m step %c1 : i64 {
          %b = func.call @ldb(%needle, %i) : (!llvm.ptr, i64) -> i8
          %hp = arith.addi %pos, %i : i64
          func.call @stb(%hay, %hp, %b) : (!llvm.ptr, i64, i8) -> ()
        }
      }
      %want = func.call @naive(%hay, %n, %needle, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %got = llvm.call @twoway_search(%hay, %n, %needle, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%hay) : (!llvm.ptr) -> ()
      llvm.call @free(%needle) : (!llvm.ptr) -> ()
      %bad = arith.cmpi ne, %got, %want : i64
      %e = func.call @code(%acc, %bad, %c1) : (i64, i1, i64) -> i64
      scf.yield %e, %s5 : i64, i64
    }
    return %r#0 : i64
  }
}
