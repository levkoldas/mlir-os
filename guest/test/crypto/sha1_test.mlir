// Known-answer tests for crypto/sha1: the FIPS 180-4 / RFC 3174 section 7.3
// examples ("abc", the 448-bit two-block message, one million 'a') and the
// empty message.  Each test returns the 1-based index of the first failing
// check, 0 when all pass.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @sha1_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha1_init(!llvm.ptr)
  func.func private @sha1_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha1_final(!llvm.ptr, !llvm.ptr)
  llvm.mlir.global internal constant @m_abc("abc")
  llvm.mlir.global internal constant @d_abc("\A9\99\3E\36\47\06\81\6A\BA\3E\25\71\78\50\C2\6C\9C\D0\D8\9D")
  llvm.mlir.global internal constant @m_448("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
  llvm.mlir.global internal constant @d_448("\84\98\3E\44\1C\3B\D2\6E\BA\AE\4A\A1\F9\51\29\E5\E5\46\70\F1")
  llvm.mlir.global internal constant @d_million("\34\AA\97\3C\D4\C4\DA\A4\F6\1E\EB\2B\DB\AD\27\31\65\34\01\6F")
  llvm.mlir.global internal constant @d_empty("\DA\39\A3\EE\5E\6B\4B\0D\32\55\BF\EF\95\60\18\90\AF\D8\07\09")

  func.func @test_sha1_fips() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %c56 = arith.constant 56 : i64
    %c104 = arith.constant 104 : i64
    %out = llvm.alloca %c20 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ctx = llvm.alloca %c104 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %abc = llvm.mlir.addressof @m_abc : !llvm.ptr
    %dabc = llvm.mlir.addressof @d_abc : !llvm.ptr
    func.call @sha1_digest(%out, %abc, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a1_n = arith.constant 20 : i64
    %a1_eq = func.call @t_memeq(%out, %dabc, %a1_n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%c0, %a1_eq, %c1) : (i64, i1, i64) -> i64
    %m448 = llvm.mlir.addressof @m_448 : !llvm.ptr
    %d448 = llvm.mlir.addressof @d_448 : !llvm.ptr
    func.call @sha1_digest(%out, %m448, %c56) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a2_n = arith.constant 20 : i64
    %a2_eq = func.call @t_memeq(%out, %d448, %a2_n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %c2) : (i64, i1, i64) -> i64
    %dempty = llvm.mlir.addressof @d_empty : !llvm.ptr
    func.call @sha1_digest(%out, %abc, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a3_n = arith.constant 20 : i64
    %a3_eq = func.call @t_memeq(%out, %dempty, %a3_n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect(%a2, %a3_eq, %c3) : (i64, i1, i64) -> i64
    // The 448-bit message fed one byte at a time.
    func.call @sha1_init(%ctx) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %c56 step %c1 : i64 {
      %p = llvm.getelementptr %m448[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sha1_update(%ctx, %p, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @sha1_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %a4_n = arith.constant 20 : i64
    %a4_eq = func.call @t_memeq(%out, %d448, %a4_n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %a4_eq, %c4) : (i64, i1, i64) -> i64
    // Empty updates leave the state alone.
    func.call @sha1_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha1_update(%ctx, %abc, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha1_update(%ctx, %abc, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha1_update(%ctx, %abc, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha1_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %a5_n = arith.constant 20 : i64
    %a5_eq = func.call @t_memeq(%out, %dabc, %a5_n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a5 = func.call @t_expect(%a4, %a5_eq, %c5) : (i64, i1, i64) -> i64
    return %a5 : i64
  }

  // One million 'a': one shot, then streamed in chunks of 1, 63, 64, 65 and
  // 1000 bytes (cycling) so every buffering path is taken.
  func.func @test_sha1_million() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %c104 = arith.constant 104 : i64
    %n = arith.constant 1000000 : i64
    %ach = arith.constant 97 : i8
    %out = llvm.alloca %c20 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ctx = llvm.alloca %c104 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %buf = func.call @alloc(%n) : (i64) -> !llvm.ptr
    %s = llvm.call @memset(%buf, %ach, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %want = llvm.mlir.addressof @d_million : !llvm.ptr
    func.call @sha1_digest(%out, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a1_n = arith.constant 20 : i64
    %a1_eq = func.call @t_memeq(%out, %want, %a1_n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%c0, %a1_eq, %c1) : (i64, i1, i64) -> i64
    func.call @sha1_init(%ctx) : (!llvm.ptr) -> ()
    %r:2 = scf.while (%done = %c0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %done, %n : i64
      scf.condition(%more) %done, %k : i64, i64
    } do {
    ^bb0(%d0: i64, %k0: i64):
      %sel = arith.remui %k0, %c5 : i64
      %s1 = arith.constant 1 : i64
      %s63 = arith.constant 63 : i64
      %s64 = arith.constant 64 : i64
      %s65 = arith.constant 65 : i64
      %s1000 = arith.constant 1000 : i64
      %is0 = arith.cmpi eq, %sel, %c0 : i64
      %is1 = arith.cmpi eq, %sel, %c1 : i64
      %is2 = arith.cmpi eq, %sel, %c2 : i64
      %is3 = arith.cmpi eq, %sel, %c3 : i64
      %z3 = arith.select %is3, %s65, %s1000 : i64
      %z2 = arith.select %is2, %s64, %z3 : i64
      %z1 = arith.select %is1, %s63, %z2 : i64
      %want_n = arith.select %is0, %s1, %z1 : i64
      %left = arith.subi %n, %d0 : i64
      %take = arith.minui %want_n, %left : i64
      %p = llvm.getelementptr %buf[%d0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sha1_update(%ctx, %p, %take) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %d1 = arith.addi %d0, %take : i64
      %k1 = arith.addi %k0, %c1 : i64
      scf.yield %d1, %k1 : i64, i64
    }
    func.call @sha1_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %a2_n = arith.constant 20 : i64
    %a2_eq = func.call @t_memeq(%out, %want, %a2_n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %c2) : (i64, i1, i64) -> i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %a2 : i64
  }
}
