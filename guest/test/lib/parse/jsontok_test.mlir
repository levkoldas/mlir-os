// jsontok tests (lib/parse/jsontok.mlir).  Expectations come from a host
// reference implementation of the documented stage-1 index and js_next
// semantics.  Inputs are copied to heap buffers of exactly their length.
//   stream       33 inputs lexed to the end through js_index + js_next:
//                every token's kind (and offset/length of strings and
//                numbers), the token count, the final cursor and the index
//                size.  Covers whitespace runs, literals and strings cut
//                off by the end, scalar runs that are no token ("truex",
//                "1.5e", "01"), FF/SUB in the op class, UTF-8 in strings,
//                escaped quotes and backslash runs longer than a 64-byte
//                block.  Fails with 1000 * case + 1 (count), + 2 (cursor),
//                + 3 (index size), + 10 + token.
//   index        6 crafted inputs with their exact structural index from
//                both stage-1 paths: escaped quotes and odd/even backslash
//                runs across the 64-byte block boundary, UTF-8, FF/SUB.
//   simd_fuzz    3000 xorshift-generated inputs (0-299 bytes over quotes,
//                backslashes, operators, whitespace, letters, digits,
//                UTF-8 and control bytes): js_index_avx2 == js_index_scalar.
//                Skipped without AVX2 + PCLMULQDQ.
//   stage1_speed prints "jsontok: stage1 1 MiB scalar <MB/s> avx2 <MB/s>"
//                and per-call ns of both paths at 2..128 bytes (the
//                js_index threshold).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_skip(!llvm.ptr) -> i64
  llvm.func @js_index(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @js_index_scalar(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @js_index_avx2(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @js_next(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @js_text("{\22a\22:[1,true,null]} { \22a\22 : [ 1 , true , null ] } { \22a\22: 1} \09\0A\0D \09\0A\0D \09\0A\0D{{ \22key with space\22 :  \22v\5C\22q\22 ,\0A \22n\22: -12.5e+3 }  [false ,true\09,null\0A][1, 2, 3]\0A[tru[falsnult\22abc\22ab\5C   \0A123{\22x\22: @}\22\5C\5C\22truefalse null\0C1[\0B]truex[1.5e][01][-0, 0.5, -1E-2]\1A\22\C3\A9t\C3\A9\22ab\22cd\22[1\222\22]{\22k\22: \22xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\5C\22yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy\22}{\22\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\22: 1}[\22\5C\5C\5C\22\22, 2][\22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, \22\5Cu00e9\22, null]") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @js_len(dense<[19, 31, 9, 13, 49, 20, 10, 4, 5, 3, 1, 4, 4, 4, 0, 3, 8, 4, 14, 2, 3, 5, 6, 4, 16, 1, 7, 6, 6, 141, 87, 11, 126]> : tensor<33xi64>) {addr_space = 0 : i32} : !llvm.array<33 x i64>
  llvm.mlir.global internal constant @js_meta(dense<[11, 12, 12, 0, 11, 12, 12, 11, 5, 6, 6, 22, 1, 1, 1, 27, 9, 12, 12, 28, 7, 7, 7, 37, 7, 7, 7, 44, 1, 1, 2, 51, 1, 1, 2, 52, 0, 0, 1, 53, 0, 0, 1, 53, 0, 0, 1, 53, 0, 0, 1, 53, 0, 0, 0, 53, 0, 0, 0, 53, 1, 1, 1, 53, 3, 4, 6, 54, 1, 2, 2, 57, 0, 0, 2, 58, 0, 0, 2, 58, 1, 1, 3, 58, 0, 0, 1, 59, 1, 1, 3, 59, 1, 1, 3, 60, 7, 7, 7, 61, 0, 0, 1, 68, 1, 2, 2, 68, 0, 0, 3, 69, 4, 5, 5, 69, 5, 7, 7, 73, 5, 6, 6, 78, 5, 6, 6, 83, 27, 39, 39, 88]> : tensor<132xi64>) {addr_space = 0 : i32} : !llvm.array<132 x i64>
  llvm.mlir.global internal constant @js_tok(dense<[1, 0, 0, 5, 2, 1, 10, 0, 0, 3, 0, 0, 6, 6, 1, 11, 0, 0, 7, 0, 0, 11, 0, 0, 9, 0, 0, 4, 0, 0, 2, 0, 0, 1, 0, 0, 5, 4, 1, 10, 0, 0, 3, 0, 0, 6, 11, 1, 11, 0, 0, 7, 0, 0, 11, 0, 0, 9, 0, 0, 4, 0, 0, 2, 0, 0, 1, 0, 0, 5, 3, 1, 10, 0, 0, 6, 7, 1, 2, 0, 0, 1, 0, 0, 1, 0, 0, 5, 3, 14, 10, 0, 0, 5, 23, 4, 11, 0, 0, 5, 33, 1, 10, 0, 0, 6, 37, 8, 2, 0, 0, 3, 0, 0, 8, 0, 0, 11, 0, 0, 7, 0, 0, 11, 0, 0, 9, 0, 0, 4, 0, 0, 3, 0, 0, 6, 1, 1, 11, 0, 0, 6, 4, 1, 11, 0, 0, 6, 7, 1, 4, 0, 0, 3, 0, 0, 3, 0, 0, 6, 0, 3, 1, 0, 0, 5, 2, 1, 10, 0, 0, 5, 1, 2, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 6, 1, 2, 11, 0, 0, 6, 5, 3, 11, 0, 0, 6, 10, 5, 4, 0, 0, 5, 1, 5, 3, 0, 0, 6, 1, 1, 5, 3, 1, 4, 0, 0, 1, 0, 0, 5, 2, 1, 10, 0, 0, 5, 7, 132, 2, 0, 0, 1, 0, 0, 5, 2, 80, 10, 0, 0, 6, 85, 1, 2, 0, 0, 3, 0, 0, 5, 2, 4, 11, 0, 0, 6, 9, 1, 4, 0, 0, 3, 0, 0, 5, 2, 6, 11, 0, 0, 5, 12, 6, 11, 0, 0, 5, 22, 6, 11, 0, 0, 5, 32, 6, 11, 0, 0, 5, 42, 6, 11, 0, 0, 5, 52, 6, 11, 0, 0, 5, 62, 6, 11, 0, 0, 5, 72, 6, 11, 0, 0, 5, 82, 6, 11, 0, 0, 5, 92, 6, 11, 0, 0, 5, 102, 6, 11, 0, 0, 5, 112, 6, 11, 0, 0, 9, 0, 0, 4, 0, 0]> : tensor<345xi64>) {addr_space = 0 : i32} : !llvm.array<345 x i64>
  llvm.mlir.global internal constant @s1_text("{\22a\5C\22b\22:[1,\22\5C\5C\22],\22c\22:\22\C3\A9\22}                                                               \22\5C\5C\5C\22x\22 ab\22aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\5C\22\22tail 1\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\22q\22 7xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\22\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\5C\22y{\22\0C\1A\22:\0C\1A 1}") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s1_meta(dense<[26, 17, 0, 73, 3, 17, 72, 4, 20, 70, 2, 24, 129, 4, 26, 11, 8, 30]> : tensor<18xi64>) {addr_space = 0 : i32} : !llvm.array<18 x i64>
  llvm.mlir.global internal constant @s1_idx(dense<[0, 1, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 19, 20, 21, 24, 25, 63, 69, 71, 0, 65, 66, 71, 0, 67, 0, 64, 127, 128, 0, 1, 4, 5, 6, 7, 9, 10]> : tensor<38xi64>) {addr_space = 0 : i32} : !llvm.array<38 x i64>
  llvm.mlir.global internal constant @m_noavx("no AVX2/PCLMULQDQ\00")
  llvm.mlir.global internal constant @m_s1("jsontok: stage1 1 MiB scalar \00")
  llvm.mlir.global internal constant @m_avx(" MB/s avx2 \00")
  llvm.mlir.global internal constant @m_mbs(" MB/s\00")
  llvm.mlir.global internal constant @m_n("jsontok: stage1 n=\00")
  llvm.mlir.global internal constant @m_sc(" scalar \00")
  llvm.mlir.global internal constant @m_av(" ns avx2 \00")
  llvm.mlir.global internal constant @m_ns(" ns\00")
  llvm.mlir.global internal constant @rec("{\22id\22: 12345, \22name\22: \22some \5C\22quoted\5C\22 text\22, \22tags\22: [\22a\22, \22b\22, \22c\22], \22v\22: -1.25e3, \22ok\22: true}\0A\00")
  llvm.mlir.global internal constant @alpha("\22\5C\5C\5C{}[]:, \09\0A\0Dabc0123456789-.eE+tfnul\0C\1A\C3\A9\80\00")

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %w = arith.extui %v : i32 to i64
    return %w : i64
  }

  // Copy of src[0..n) in a heap buffer of exactly max(n, 1) bytes.
  func.func private @dup(%src: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %m = arith.maxui %n, %c1 : i64
    %p = llvm.call @alloc(%m) : (i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%p, %src, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %p : !llvm.ptr
  }

  // 1 when CPUID reports AVX2 and PCLMULQDQ (js_index_avx2 runs).
  func.func private @have_avx2() -> i1 {
    %z = arith.constant 0 : i32
    %l1 = arith.constant 1 : i32
    %l7 = arith.constant 7 : i32
    %need1 = arith.constant 402653186 : i32
    %need7 = arith.constant 32 : i32
    %max, %b0, %c0, %d0 = native.cpuid %z, %z
    %a1, %b1, %c1, %d1 = native.cpuid %l1, %z
    %f1 = arith.andi %c1, %need1 : i32
    %ok1 = arith.cmpi eq, %f1, %need1 : i32
    %has7 = arith.cmpi uge, %max, %l7 : i32
    %ok7 = scf.if %has7 -> (i1) {
      %a7, %b7, %c7, %d7 = native.cpuid %l7, %z
      %f7 = arith.andi %b7, %need7 : i32
      %o = arith.cmpi ne, %f7, %z : i32
      scf.yield %o : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = arith.andi %ok1, %ok7 : i1
    return %r : i1
  }

  func.func @test_jsontok_stream() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %ncase = arith.constant 33 : i64
    %text = llvm.mlir.addressof @js_text : !llvm.ptr
    %lens = llvm.mlir.addressof @js_len : !llvm.ptr
    %meta = llvm.mlir.addressof @js_meta : !llvm.ptr
    %toks = llvm.mlir.addressof @js_tok : !llvm.ptr
    %curp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %kindp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tokp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.for %k = %c0 to %ncase step %c1 iter_args(%off = %c0, %acc = %c0) -> (i64, i64) : i64 {
      %n = func.call @ld64(%lens, %k) : (!llvm.ptr, i64) -> i64
      %src = llvm.getelementptr %text[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %buf = func.call @dup(%src, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %n1 = arith.maxui %n, %c1 : i64
      %ib = arith.muli %n1, %c4 : i64
      %idx = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
      %count = llvm.call @js_index(%buf, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %m0 = arith.muli %k, %c4 : i64
      %wt = func.call @ld64(%meta, %m0) : (!llvm.ptr, i64) -> i64
      %m1 = arith.addi %m0, %c1 : i64
      %wcur = func.call @ld64(%meta, %m1) : (!llvm.ptr, i64) -> i64
      %m2 = arith.addi %m0, %c2 : i64
      %wcnt = func.call @ld64(%meta, %m2) : (!llvm.ptr, i64) -> i64
      %m3 = arith.addi %m0, %c3 : i64
      %wfirst = func.call @ld64(%meta, %m3) : (!llvm.ptr, i64) -> i64
      %base = arith.muli %k, %c1000 : i64
      llvm.store %c0, %curp : i64, !llvm.ptr
      %base_i = llvm.ptrtoint %buf : !llvm.ptr to i64
      // (tokens, error)
      %lx:2 = scf.while (%t = %c0, %e = %acc) : (i64, i64) -> (i64, i64) {
        %room = arith.cmpi ult, %t, %c64 : i64
        %rc = scf.if %room -> (i64) {
          %x = llvm.call @js_next(%buf, %n, %idx, %count, %curp, %kindp, %tokp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          %m = arith.constant -1 : i64
          scf.yield %m : i64
        }
        %ok = arith.cmpi eq, %rc, %c0 : i64
        scf.condition(%ok) %t, %e : i64, i64
      } do {
      ^bb0(%t0: i64, %e0: i64):
        %kind = llvm.load %kindp : !llvm.ptr -> i64
        %is_s = arith.cmpi eq, %kind, %c5 : i64
        %is_n = arith.cmpi eq, %kind, %c6 : i64
        %has = arith.ori %is_s, %is_n : i1
        %tok = llvm.load %tokp : !llvm.ptr -> !llvm.ptr
        %ti = llvm.ptrtoint %tok : !llvm.ptr to i64
        %toff0 = arith.subi %ti, %base_i : i64
        %tlen0 = llvm.load %lenp : !llvm.ptr -> i64
        %toff = arith.select %has, %toff0, %c0 : i64
        %tlen = arith.select %has, %tlen0, %c0 : i64
        %inr = arith.cmpi ult, %t0, %wt : i64
        %same = scf.if %inr -> (i1) {
          %slot0 = arith.addi %wfirst, %t0 : i64
          %slot = arith.muli %slot0, %c3 : i64
          %ek = func.call @ld64(%toks, %slot) : (!llvm.ptr, i64) -> i64
          %s1 = arith.addi %slot, %c1 : i64
          %eo = func.call @ld64(%toks, %s1) : (!llvm.ptr, i64) -> i64
          %s2 = arith.addi %slot, %c2 : i64
          %el = func.call @ld64(%toks, %s2) : (!llvm.ptr, i64) -> i64
          %q0 = arith.cmpi eq, %ek, %kind : i64
          %q1 = arith.cmpi eq, %eo, %toff : i64
          %q2 = arith.cmpi eq, %el, %tlen : i64
          %q01 = arith.andi %q0, %q1 : i1
          %q = arith.andi %q01, %q2 : i1
          scf.yield %q : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %c10t = arith.addi %base, %c10 : i64
        %code = arith.addi %c10t, %t0 : i64
        %e1 = func.call @t_expect(%e0, %same, %code) : (i64, i1, i64) -> i64
        %t1 = arith.addi %t0, %c1 : i64
        scf.yield %t1, %e1 : i64, i64
      }
      %cur = llvm.load %curp : !llvm.ptr -> i64
      %k1 = arith.cmpi eq, %lx#0, %wt : i64
      %k2 = arith.cmpi eq, %cur, %wcur : i64
      %k3 = arith.cmpi eq, %count, %wcnt : i64
      %b1 = arith.addi %base, %c1 : i64
      %b2 = arith.addi %base, %c2 : i64
      %b3 = arith.addi %base, %c3 : i64
      %a1 = func.call @t_expect(%lx#1, %k1, %b1) : (i64, i1, i64) -> i64
      %a2 = func.call @t_expect(%a1, %k2, %b2) : (i64, i1, i64) -> i64
      %a3 = func.call @t_expect(%a2, %k3, %b3) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%idx) : (!llvm.ptr) -> ()
      %off1 = arith.addi %off, %n : i64
      scf.yield %off1, %a3 : i64, i64
    }
    return %r#1 : i64
  }

  // 0 when js_index_scalar (and js_index_avx2 when present) give each
  // crafted input its expected index; else 100 * case + 1 (scalar) or + 2.
  func.func @test_jsontok_index() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %ncase = arith.constant 6 : i64
    %true = arith.constant true
    %text = llvm.mlir.addressof @s1_text : !llvm.ptr
    %meta = llvm.mlir.addressof @s1_meta : !llvm.ptr
    %want = llvm.mlir.addressof @s1_idx : !llvm.ptr
    %avx = func.call @have_avx2() : () -> i1
    %r:2 = scf.for %k = %c0 to %ncase step %c1 iter_args(%off = %c0, %acc = %c0) -> (i64, i64) : i64 {
      %m0 = arith.muli %k, %c3 : i64
      %n = func.call @ld64(%meta, %m0) : (!llvm.ptr, i64) -> i64
      %m1 = arith.addi %m0, %c1 : i64
      %wc = func.call @ld64(%meta, %m1) : (!llvm.ptr, i64) -> i64
      %m2 = arith.addi %m0, %c2 : i64
      %wf = func.call @ld64(%meta, %m2) : (!llvm.ptr, i64) -> i64
      %src = llvm.getelementptr %text[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %buf = func.call @dup(%src, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %ib = arith.muli %n, %c4 : i64
      %idx = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
      %ks = llvm.call @js_index_scalar(%buf, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %oks = func.call @same_index(%idx, %ks, %want, %wf, %wc) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
      %oka = scf.if %avx -> (i1) {
        %ka = llvm.call @js_index_avx2(%buf, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %o = func.call @same_index(%idx, %ka, %want, %wf, %wc) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
        scf.yield %o : i1
      } else {
        scf.yield %true : i1
      }
      %base = arith.muli %k, %c100 : i64
      %b1 = arith.addi %base, %c1 : i64
      %b2 = arith.addi %base, %c2 : i64
      %a1 = func.call @t_expect(%acc, %oks, %b1) : (i64, i1, i64) -> i64
      %a2 = func.call @t_expect(%a1, %oka, %b2) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%idx) : (!llvm.ptr) -> ()
      %off1 = arith.addi %off, %n : i64
      scf.yield %off1, %a2 : i64, i64
    }
    return %r#1 : i64
  }

  // idx[0..k) == want[first .. first + wc) (i64 table) and k == wc.
  func.func private @same_index(%idx: !llvm.ptr, %k: i64, %want: !llvm.ptr, %first: i64, %wc: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %samec = arith.cmpi eq, %k, %wc : i64
    %r = scf.for %i = %c0 to %wc step %c1 iter_args(%ok = %samec) -> (i1) : i64 {
      %a = func.call @ld32(%idx, %i) : (!llvm.ptr, i64) -> i64
      %wi = arith.addi %first, %i : i64
      %b = func.call @ld64(%want, %wi) : (!llvm.ptr, i64) -> i64
      %e = arith.cmpi eq, %a, %b : i64
      %ok1 = arith.andi %ok, %e : i1
      scf.yield %ok1 : i1
    }
    return %r : i1
  }

  func.func private @xorshift(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // Fails with 1 + iteration of the first input whose indices differ.
  func.func @test_jsontok_simd_fuzz() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c300 = arith.constant 300 : i64
    %c3000 = arith.constant 3000 : i64
    %nalpha = arith.constant 42 : i64
    %seed = arith.constant 88172645463325252 : i64
    %avx = func.call @have_avx2() : () -> i1
    %r = scf.if %avx -> (i64) {
      %alpha = llvm.mlir.addressof @alpha : !llvm.ptr
      %buf = llvm.call @alloc(%c300) : (i64) -> !llvm.ptr
      %ib = arith.muli %c300, %c4 : i64
      %ia = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
      %ibb = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
      %res:2 = scf.for %it = %c0 to %c3000 step %c1 iter_args(%s = %seed, %acc = %c0) -> (i64, i64) : i64 {
        %s1 = func.call @xorshift(%s) : (i64) -> i64
        %n = arith.remui %s1, %c300 : i64
        %s2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %s1) -> (i64) : i64 {
          %x1 = func.call @xorshift(%x) : (i64) -> i64
          %j = arith.remui %x1, %nalpha : i64
          %pa = llvm.getelementptr %alpha[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %pa : !llvm.ptr -> i8
          %pb = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %ch, %pb : i8, !llvm.ptr
          scf.yield %x1 : i64
        }
        %ka = llvm.call @js_index_scalar(%buf, %n, %ia) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %kb = llvm.call @js_index_avx2(%buf, %n, %ibb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %same = arith.cmpi eq, %ka, %kb : i64
        %eq = scf.for %i = %c0 to %ka step %c1 iter_args(%ok = %same) -> (i1) : i64 {
          %a = func.call @ld32(%ia, %i) : (!llvm.ptr, i64) -> i64
          %b = func.call @ld32(%ibb, %i) : (!llvm.ptr, i64) -> i64
          %e = arith.cmpi eq, %a, %b : i64
          %ok1 = arith.andi %ok, %e : i1
          scf.yield %ok1 : i1
        }
        %code = arith.addi %it, %c1 : i64
        %a1 = func.call @t_expect(%acc, %eq, %code) : (i64, i1, i64) -> i64
        scf.yield %s2, %a1 : i64, i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%ia) : (!llvm.ptr) -> ()
      llvm.call @free(%ibb) : (!llvm.ptr) -> ()
      scf.yield %res#1 : i64
    } else {
      %m = llvm.mlir.addressof @m_noavx : !llvm.ptr
      %sk = func.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  // ns for reps calls of the chosen path (0 scalar, 1 avx2) on buf[0, n).
  func.func private @time_index(%which: i64, %buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr, %reps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %avx = arith.cmpi eq, %which, %c1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %sum = scf.for %i = %c0 to %reps step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %k = scf.if %avx -> (i64) {
        %x = llvm.call @js_index_avx2(%buf, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = llvm.call @js_index_scalar(%buf, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      }
      %s1 = arith.addi %s, %k : i64
      scf.yield %s1 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %c1n = arith.constant 1 : i64
    %d = arith.maxsi %dt, %c1n : i64
    return %d : i64
  }

  // Prints "jsontok: stage1 n=<n> scalar <ns> ns avx2 <ns> ns" per call.
  func.func private @time_small(%buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr, %reps: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %ts = func.call @time_index(%c0, %buf, %n, %idx, %reps) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ta = func.call @time_index(%c1, %buf, %n, %idx, %reps) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ps = arith.divui %ts, %reps : i64
    %pa = arith.divui %ta, %reps : i64
    %mn = llvm.mlir.addressof @m_n : !llvm.ptr
    %msc = llvm.mlir.addressof @m_sc : !llvm.ptr
    %mav = llvm.mlir.addressof @m_av : !llvm.ptr
    %mns = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    llvm.call @puts(%msc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ps) : (i64) -> ()
    llvm.call @puts(%mav) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pa) : (i64) -> ()
    llvm.call @puts(%mns) : (!llvm.ptr) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  func.func @test_jsontok_stage1_speed() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c129 = arith.constant 129 : i64
    %c1000 = arith.constant 1000 : i64
    %mib = arith.constant 1048576 : i64
    %reps = arith.constant 20000 : i64
    %nl = arith.constant 10 : i8
    %avx = func.call @have_avx2() : () -> i1
    %r = scf.if %avx -> (i64) {
      %rec = llvm.mlir.addressof @rec : !llvm.ptr
      %rl = arith.constant 97 : i64
      %buf = llvm.call @alloc(%mib) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %mib step %c1 : i64 {
        %j = arith.remui %i, %rl : i64
        %p = llvm.getelementptr %rec[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %q : i8, !llvm.ptr
      }
      %ib = arith.muli %mib, %c4 : i64
      %idx = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
      %ds = func.call @time_index(%c0, %buf, %mib, %idx, %c4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %da = func.call @time_index(%c1, %buf, %mib, %idx, %c4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %bytes = arith.muli %mib, %c4 : i64
      %sc = arith.muli %bytes, %c1000 : i64
      %mbs = arith.divui %sc, %ds : i64
      %mba = arith.divui %sc, %da : i64
      %m1 = llvm.mlir.addressof @m_s1 : !llvm.ptr
      %m2 = llvm.mlir.addressof @m_avx : !llvm.ptr
      %m3 = llvm.mlir.addressof @m_mbs : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%mbs) : (i64) -> ()
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%mba) : (i64) -> ()
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
      // Small inputs: 2, 4, ... 16 bytes, then 24, 32, ... 128.
      %c17 = arith.constant 17 : i64
      %c24 = arith.constant 24 : i64
      scf.for %n = %c2 to %c17 step %c2 : i64 {
        func.call @time_small(%buf, %n, %idx, %reps) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
      scf.for %n = %c24 to %c129 step %c8 : i64 {
        func.call @time_small(%buf, %n, %idx, %reps) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%idx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %m = llvm.mlir.addressof @m_noavx : !llvm.ptr
      %sk = func.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }
}
