// JSON tokenizer (RFC 8259 lexical level) in two stages, after simdjson
// (G. Langdale and D. Lemire, "Parsing Gigabytes of JSON per Second", VLDB
// Journal 28(6), 2019): stage 1 builds a structural index of the whole
// text in one pass, stage 2 (js_next) walks it one token per call.  The
// tokenizer does not check grammar (nesting, comma placement).
//
// Stage 1 marks, per byte position (u32 offsets in ascending order):
//   - every unescaped quote '"' (opening and closing quotes alike, so the
//     entry after an opening quote is its closing quote; an unterminated
//     string has no entry after its opening quote);
//   - outside strings, every operator byte (class `op` below) and the
//     first byte of every maximal run of `scalar` bytes (neither op nor
//     whitespace nor an unescaped quote: numbers, literals, garbage).
// A byte is escaped when it follows an odd-length run of backslashes
// (anywhere: a backslash outside a string is a scalar byte).  Classes,
// for c < 0x80 (bytes >= 0x80 are scalar):
//   whitespace  space, \t, \n, \r (RFC 8259 sec. 2)
//   op          c | 0x20 is one of , : { } -- i.e. , : [ ] { } plus the
//               control bytes FF (0x0C) and SUB (0x1A), which the nibble
//               lookup cannot tell apart from , and : (simdjson's
//               classification); js_next rejects them as tokens.
//
// AVX2 path (js_index_avx2; Langdale & Lemire sec. 3-4): 64-byte blocks
// (the last one copied into a space-padded stack block) are compared as
// two 32-byte vectors and reduced to 64-bit masks (vpmovmskb).  Escapes:
// odd-length backslash runs are found branch-free by adding the run starts
// at odd positions to the backslash mask (carry into the next block).  The
// in-string mask is the prefix XOR of the unescaped quotes, one carry-less
// multiply by all-ones (PCLMULQDQ), XORed with the previous block's state.
// Whitespace and op classes come from one vpshufb lookup each on the low
// nibble (simdjson's tables).  Scalar starts are scalar bytes not
// following a non-quote scalar byte.  Index entries are written with
// tzcnt / blsr per set bit.  Needs AVX2 and PCLMULQDQ (CPUID.7.0:EBX[5],
// CPUID.1:ECX[1, 28]), probed once and cached in @js_path.
//
// The byte-at-a-time js_index_scalar computes the same index.  js_index
// uses it below JS_SIMD_MIN = 12 bytes, where it measured faster: it costs
// ~4-5 ns per byte against ~40 ns for one AVX2 block with its padding
// copy (test_jsontok_stage1_speed in the guest, KVM -cpu host: 8 bytes 38
// vs 45 ns, 10 bytes 48 vs 54 ns, 14 bytes 66 vs 44 ns, 16 bytes 75 vs 46
// ns; 1 MiB of record JSON 165 vs 1224-2096 MB/s).
//
// API:
//   js_index(buf, n, idx) -> count
//   js_index_scalar(buf, n, idx) -> count
//   js_index_avx2(buf, n, idx) -> count     (only with AVX2 + PCLMULQDQ)
//       Write the structural index of buf[0, n) (n < 2^32) to idx (room for
//       n u32 entries) and return the entry count.
//   js_next(buf, n, idx, count, *cur, *kind, *tok, *tok_len) -> i64
//       Lexes the token at index entry *cur, advances *cur past it and
//       returns 0.  Returns -1 at the end (*cur = count) or on a lexical
//       error (*cur unchanged, at the offending token): an op byte that is
//       FF or SUB, a string without closing quote, a scalar run that is
//       neither a literal nor an RFC 8259 sec. 6 number (checked by
//       lib/parse/decbin f64_parse).
//       *kind:  1 '{'  2 '}'  3 '['  4 ']'  10 ':'  11 ','
//               5 string  (*tok/*tok_len = bytes between the quotes,
//                          escapes left undecoded; control bytes are not
//                          rejected)
//               6 number  (*tok/*tok_len = its bytes)
//               7 true  8 false  9 null  (the whole scalar run must be
//                          the literal: "truex" is an error)
//       *tok/*tok_len are written for strings and numbers only.
//
// Parallel stage 1 (the two-pass scheme of simdjson's multithreaded
// stage 1 and of P. Li et al. / Langdale & Lemire's chunked carries): from
// @JS_PAR_MIN bytes on, js_index cuts the text into @JS_CHUNK-byte chunks
// (a multiple of 64, so AVX2 blocks keep their alignment) indexed by
// work.parallel_for, each into idx from its own offset (a chunk has at
// most one entry per byte).  The escape carry at a chunk start is the
// parity of the backslash run before it and the scalar carry follows from
// the byte before it, both local; the in-string carry is guessed outside,
// and the chunk reports its quote parity.  An exclusive XOR scan of the
// parities gives the true in-string carry of every chunk, the chunks that
// start inside a string are indexed again in parallel, and the entries are
// moved down in chunk order (memmove).  The index equals the serial one.
// Smaller texts, callers that may not block or find no parallel width (sched_parallel_ok), and a failed allocation of
// the chunk table run the one-pass kernels.  Measured
// (test_jsontok_par_bench, RR-pinned vCPUs, method in
// guest/layout/libpar.mlir; speedup = serial / parallel time by input size,
// median of 3 boots): 256K 0.95 (one chunk), 512K 0.83, 1M 1.82, 2M 1.89,
// 4M 1.80, 8M 1.82 (the chunks' entries are moved together afterwards, a
// serial memmove).  Crossover, the cutoff: 1 MiB (@JS_PAR_MIN).
//
// Only buf[0..n) is read.
// Complexity: stage 1 O(n) time (n / 64 constant-work blocks plus one
// step per entry), O(entries) space in idx; js_next O(1) per op or string
// token, O(token length) for scalars.
module {
  func.func private @sched_parallel_ok() -> i1
  llvm.func @f64_parse(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  // 0 unknown, 1 AVX2 + PCLMULQDQ, 2 scalar only.
  llvm.mlir.global internal @js_path(0 : i64) {alignment = 8 : i64} : i64
  // simdjson's nibble tables: ws_tab[c & 15] == c exactly for the four
  // whitespace bytes; op_tab[c & 15] == (c | 0x20) for the op class.
  llvm.mlir.global internal constant @js_ws_tab(dense<[32, 100, 100, 100, 17, 100, 113, 2, 100, 9, 10, 112, 100, 13, 100, 100]> : tensor<16xi8>) {addr_space = 0 : i32} : !llvm.array<16 x i8>
  llvm.mlir.global internal constant @js_op_tab(dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 58, 123, 44, 125, 0, 0]> : tensor<16xi8>) {addr_space = 0 : i32} : !llvm.array<16 x i8>

  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  // (whitespace, op) class of byte c, by the nibble tables.
  func.func private @js_class(%c: i64) -> (i1, i1) {
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %false = arith.constant false
    %ascii = arith.cmpi ult, %c, %c128 : i64
    %r:2 = scf.if %ascii -> (i1, i1) {
      %nib = arith.andi %c, %c15 : i64
      %wt = llvm.mlir.addressof @js_ws_tab : !llvm.ptr
      %ot = llvm.mlir.addressof @js_op_tab : !llvm.ptr
      %w = func.call @ldb(%wt, %nib) : (!llvm.ptr, i64) -> i64
      %o = func.call @ldb(%ot, %nib) : (!llvm.ptr, i64) -> i64
      %ws = arith.cmpi eq, %w, %c : i64
      %cu = arith.ori %c, %c32 : i64
      %op = arith.cmpi eq, %o, %cu : i64
      scf.yield %ws, %op : i1, i1
    } else {
      scf.yield %false, %false : i1, i1
    }
    return %r#0, %r#1 : i1, i1
  }

  func.func private @js_put(%idx: !llvm.ptr, %k: i64, %pos: i64) {
    %v = arith.trunci %pos : i64 to i32
    %p = llvm.getelementptr %idx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %v, %p : i32, !llvm.ptr
    return
  }

  func.func private @js_get(%idx: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %idx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %w = arith.extui %v : i32 to i64
    return %w : i64
  }

  // The byte-at-a-time index of buf[lo, hi) from entry k0 and the carries
  // (in string, escape pending, previous byte a non-quote scalar); returns
  // the entry count and the carries after hi.
  func.func private @js_scalar_run(%buf: !llvm.ptr, %lo: i64, %hi: i64, %idx: !llvm.ptr, %k0: i64,
                                   %ins0: i1, %pend0: i1, %pnq0: i1) -> (i64, i1, i1, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c34 = arith.constant 34 : i64
    %c92 = arith.constant 92 : i64
    %true = arith.constant true
    %false = arith.constant false
    // (count, in string, escape pending, previous byte a non-quote scalar)
    %r:4 = scf.for %i = %lo to %hi step %c1 iter_args(%k = %k0, %ins = %ins0, %pend = %pend0, %pnq = %pnq0) -> (i64, i1, i1, i1) : i64 {
      %c = func.call @ldb(%buf, %i) : (!llvm.ptr, i64) -> i64
      %isbs = arith.cmpi eq, %c, %c92 : i64
      %isq = arith.cmpi eq, %c, %c34 : i64
      %nesc = arith.xori %pend, %true : i1
      %pend1 = arith.andi %isbs, %nesc : i1
      %qreal = arith.andi %isq, %nesc : i1
      %ins1 = arith.xori %ins, %qreal : i1
      %cls:2 = func.call @js_class(%c) : (i64) -> (i1, i1)
      %wo = arith.ori %cls#0, %cls#1 : i1
      %scalar = arith.xori %wo, %true : i1
      %nq = arith.xori %qreal, %true : i1
      %nqs = arith.andi %scalar, %nq : i1
      %npnq = arith.xori %pnq, %true : i1
      %start = arith.andi %scalar, %npnq : i1
      %os = arith.ori %cls#1, %start : i1
      %outside = arith.xori %ins1, %true : i1
      %s0 = arith.andi %os, %outside : i1
      %st = arith.ori %s0, %qreal : i1
      scf.if %st {
        func.call @js_put(%idx, %k, %i) : (!llvm.ptr, i64, i64) -> ()
      }
      %ki = arith.extui %st : i1 to i64
      %k1 = arith.addi %k, %ki : i64
      scf.yield %k1, %ins1, %pend1, %nqs : i64, i1, i1, i1
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i1, i1, i1
  }

  func.func @js_index_scalar(%buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %r:4 = func.call @js_scalar_run(%buf, %c0, %n, %idx, %c0, %false, %false, %false) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i1) -> (i64, i1, i1, i1)
    return %r#0 : i64
  }

  // 64-bit mask of the bytes of the 64 at p equal to their lane of
  // (t0 at p, t1 at p + 32), as vectors.
  func.func private @js_mask(%a: vector<32xi8>, %b: vector<32xi8>, %ta: vector<32xi8>, %tb: vector<32xi8>) -> i64 attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %c32 = arith.constant 32 : i64
    %ea = arith.cmpi eq, %a, %ta : vector<32xi8>
    %eb = arith.cmpi eq, %b, %tb : vector<32xi8>
    %ma = llvm.bitcast %ea : vector<32xi1> to i32
    %mb = llvm.bitcast %eb : vector<32xi1> to i32
    %la = arith.extui %ma : i32 to i64
    %lb = arith.extui %mb : i32 to i64
    %hb = arith.shli %lb, %c32 : i64
    %m = arith.ori %la, %hb : i64
    return %m : i64
  }

  // The AVX2 index of the 64-byte blocks starting in [lo, hi) (lo a
  // multiple of 64; a block reaching past n is padded) from entry k0 and
  // the carries (escape, in string as all-ones or 0, non-quote scalar);
  // returns the entry count and the carries after the last block.
  func.func private @js_avx2_run(%buf: !llvm.ptr, %lo: i64, %hi: i64, %n: i64, %idx: !llvm.ptr, %kin: i64,
                                 %escin: i64, %insin: i64, %nqin: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+avx2", "+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %ones = arith.constant -1 : i64
    %even = arith.constant 6148914691236517205 : i64
    %sp8 = arith.constant 32 : i8
    %vq = arith.constant dense<34> : vector<32xi8>
    %vbs = arith.constant dense<92> : vector<32xi8>
    %v20 = arith.constant dense<32> : vector<32xi8>
    %wst = arith.constant dense<[32, 100, 100, 100, 17, 100, 113, 2, 100, 9, 10, 112, 100, 13, 100, 100, 32, 100, 100, 100, 17, 100, 113, 2, 100, 9, 10, 112, 100, 13, 100, 100]> : vector<32xi8>
    %opt = arith.constant dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 58, 123, 44, 125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 58, 123, 44, 125, 0, 0]> : vector<32xi8>
    %allones = arith.constant dense<[-1, 0]> : vector<2xi64>
    %imm0 = llvm.mlir.constant(0 : i8) : i8
    %pad = llvm.alloca %c64 x i8 {alignment = 32 : i64} : (i64) -> !llvm.ptr
    // (block start, count, escape carry, in-string carry, non-quote scalar carry)
    %r:5 = scf.while (%b = %lo, %k = %kin, %pesc = %escin, %pins = %insin, %pnq = %nqin) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %more = arith.cmpi ult, %b, %hi : i64
      scf.condition(%more) %b, %k, %pesc, %pins, %pnq : i64, i64, i64, i64, i64
    } do {
    ^bb0(%b0: i64, %k0: i64, %esc0: i64, %ins0: i64, %nq0: i64):
      %b64 = arith.addi %b0, %c64 : i64
      %full = arith.cmpi ule, %b64, %n : i64
      %at = llvm.getelementptr %buf[%b0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = scf.if %full -> (!llvm.ptr) {
        scf.yield %at : !llvm.ptr
      } else {
        "llvm.intr.memset"(%pad, %sp8, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        %rem = arith.subi %n, %b0 : i64
        %u = llvm.call @memcpy(%pad, %at, %rem) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %pad : !llvm.ptr
      }
      %src2 = llvm.getelementptr %src[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %va = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> vector<32xi8>
      %vb = llvm.load %src2 {alignment = 1 : i64} : !llvm.ptr -> vector<32xi8>
      %quote = func.call @js_mask(%va, %vb, %vq, %vq) : (vector<32xi8>, vector<32xi8>, vector<32xi8>, vector<32xi8>) -> i64
      %bsl0 = func.call @js_mask(%va, %vb, %vbs, %vbs) : (vector<32xi8>, vector<32xi8>, vector<32xi8>, vector<32xi8>) -> i64
      %wsa = llvm.call_intrinsic "llvm.x86.avx2.pshuf.b"(%wst, %va) : (vector<32xi8>, vector<32xi8>) -> vector<32xi8>
      %wsb = llvm.call_intrinsic "llvm.x86.avx2.pshuf.b"(%wst, %vb) : (vector<32xi8>, vector<32xi8>) -> vector<32xi8>
      %ws = func.call @js_mask(%va, %vb, %wsa, %wsb) : (vector<32xi8>, vector<32xi8>, vector<32xi8>, vector<32xi8>) -> i64
      %opa = llvm.call_intrinsic "llvm.x86.avx2.pshuf.b"(%opt, %va) : (vector<32xi8>, vector<32xi8>) -> vector<32xi8>
      %opb = llvm.call_intrinsic "llvm.x86.avx2.pshuf.b"(%opt, %vb) : (vector<32xi8>, vector<32xi8>) -> vector<32xi8>
      %cua = arith.ori %va, %v20 : vector<32xi8>
      %cub = arith.ori %vb, %v20 : vector<32xi8>
      %op = func.call @js_mask(%cua, %cub, %opa, %opb) : (vector<32xi8>, vector<32xi8>, vector<32xi8>, vector<32xi8>) -> i64
      // Escaped bytes (simdjson find_escaped): drop a first backslash that
      // is itself escaped, then flip parity for runs starting on odd bits.
      %nesc0 = arith.xori %esc0, %ones : i64
      %bsl = arith.andi %bsl0, %nesc0 : i64
      %bsl1 = arith.shli %bsl, %c1 : i64
      %fol = arith.ori %bsl1, %esc0 : i64
      %nfol = arith.xori %fol, %ones : i64
      %neven = arith.xori %even, %ones : i64
      %oddst0 = arith.andi %bsl, %neven : i64
      %oddst = arith.andi %oddst0, %nfol : i64
      %seq = arith.addi %oddst, %bsl : i64
      %ovf = arith.cmpi ult, %seq, %oddst : i64
      %esc1 = arith.extui %ovf : i1 to i64
      %inv = arith.shli %seq, %c1 : i64
      %flip = arith.xori %even, %inv : i64
      %escaped = arith.andi %flip, %fol : i64
      %nescd = arith.xori %escaped, %ones : i64
      %qreal = arith.andi %quote, %nescd : i64
      // In-string mask: prefix XOR of the real quotes (clmul by all ones).
      %qw = arith.extui %qreal : i64 to i128
      %qv = llvm.bitcast %qw : i128 to vector<2xi64>
      %px = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%qv, %allones, %imm0) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
      %pw = llvm.bitcast %px : vector<2xi64> to i128
      %pl = arith.trunci %pw : i128 to i64
      %ins = arith.xori %pl, %ins0 : i64
      %ins1 = arith.shrsi %ins, %c63 : i64
      // Scalar starts outside strings.
      %wo = arith.ori %ws, %op : i64
      %scalar = arith.xori %wo, %ones : i64
      %nqr = arith.xori %qreal, %ones : i64
      %nqs = arith.andi %scalar, %nqr : i64
      %nqs1 = arith.shli %nqs, %c1 : i64
      %follows = arith.ori %nqs1, %nq0 : i64
      %nq1 = arith.shrui %nqs, %c63 : i64
      %nfollows = arith.xori %follows, %ones : i64
      %start = arith.andi %scalar, %nfollows : i64
      %os = arith.ori %op, %start : i64
      %nins = arith.xori %ins, %ones : i64
      %s0 = arith.andi %os, %nins : i64
      %st = arith.ori %s0, %qreal : i64
      // Flatten: one entry per set bit.
      %w:2 = scf.while (%bits = %st, %kk = %k0) : (i64, i64) -> (i64, i64) {
        %nz = arith.cmpi ne, %bits, %c0 : i64
        scf.condition(%nz) %bits, %kk : i64, i64
      } do {
      ^bb0(%bits0: i64, %kk0: i64):
        %tz = math.cttz %bits0 : i64
        %pos = arith.addi %b0, %tz : i64
        func.call @js_put(%idx, %kk0, %pos) : (!llvm.ptr, i64, i64) -> ()
        %m1 = arith.subi %bits0, %c1 : i64
        %bits1 = arith.andi %bits0, %m1 : i64
        %kk1 = arith.addi %kk0, %c1 : i64
        scf.yield %bits1, %kk1 : i64, i64
      }
      scf.yield %b64, %w#1, %esc1, %ins1, %nq1 : i64, i64, i64, i64, i64
    }
    return %r#1, %r#2, %r#3, %r#4 : i64, i64, i64, i64
  }

  func.func @js_index_avx2(%buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr) -> i64 attributes {llvm.target_features = #llvm.target_features<["+avx2", "+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %r:4 = func.call @js_avx2_run(%buf, %c0, %n, %n, %idx, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %r#0 : i64
  }

  // 1 when the CPU has AVX2 (with OS-enabled AVX state: XCR0 is set up by
  // core/xstate.mlir whenever CPUID reports AVX) and PCLMULQDQ.
  func.func private @js_use_avx2() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = arith.constant 0 : i32
    %l1 = arith.constant 1 : i32
    %l7 = arith.constant 7 : i32
    // CPUID.1:ECX PCLMULQDQ (bit 1), OSXSAVE (27), AVX (28)
    %need1 = arith.constant 402653186 : i32
    // CPUID.7.0:EBX AVX2 (bit 5)
    %need7 = arith.constant 32 : i32
    %pp = llvm.mlir.addressof @js_path : !llvm.ptr
    %cur = llvm.load %pp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %unknown = arith.cmpi eq, %cur, %c0 : i64
    %path = scf.if %unknown -> (i64) {
      %max, %b0, %c0r, %d0 = native.cpuid %z, %z
      %a1, %b1, %ecx1, %d1 = native.cpuid %l1, %z
      %f1 = arith.andi %ecx1, %need1 : i32
      %ok1 = arith.cmpi eq, %f1, %need1 : i32
      %has7 = arith.cmpi uge, %max, %l7 : i32
      %ok7 = scf.if %has7 -> (i1) {
        %a7, %ebx7, %c7, %d7 = native.cpuid %l7, %z
        %f7 = arith.andi %ebx7, %need7 : i32
        %o = arith.cmpi ne, %f7, %z : i32
        scf.yield %o : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %has = arith.andi %ok1, %ok7 : i1
      %v = arith.select %has, %c1, %c2 : i64
      llvm.store %v, %pp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %v : i64
    } else {
      scf.yield %cur : i64
    }
    %hw = arith.cmpi eq, %path, %c1 : i64
    return %hw : i1
  }

  // Number of consecutive backslashes ending at buf[p - 1] (p >= 0).
  func.func private @js_bs_run(%buf: !llvm.ptr, %p: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c92 = arith.constant 92 : i64
    %r = scf.while (%q = %p) : (i64) -> i64 {
      %pos = arith.cmpi sgt, %q, %c0 : i64
      %bs = scf.if %pos -> (i1) {
        %qm = arith.subi %q, %c1 : i64
        %c = func.call @ldb(%buf, %qm) : (!llvm.ptr, i64) -> i64
        %e = arith.cmpi eq, %c, %c92 : i64
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%bs) %q : i64
    } do {
    ^bb0(%q: i64):
      %qm = arith.subi %q, %c1 : i64
      scf.yield %qm : i64
    }
    %run = arith.subi %p, %r : i64
    return %run : i64
  }

  // The escape and non-quote-scalar carries at lo > 0, from the bytes
  // before it alone (a backslash run is maximal, so its parity decides).
  func.func private @js_local_carries(%buf: !llvm.ptr, %lo: i64) -> (i1, i1) {
    %c1 = arith.constant 1 : i64
    %c34 = arith.constant 34 : i64
    %t = arith.constant true
    %r = func.call @js_bs_run(%buf, %lo) : (!llvm.ptr, i64) -> i64
    %odd0 = arith.andi %r, %c1 : i64
    %esc = arith.cmpi ne, %odd0, %c1 : i64
    %escb = arith.xori %esc, %t : i1
    %pm = arith.subi %lo, %c1 : i64
    %c = func.call @ldb(%buf, %pm) : (!llvm.ptr, i64) -> i64
    %cls:2 = func.call @js_class(%c) : (i64) -> (i1, i1)
    %wo = arith.ori %cls#0, %cls#1 : i1
    %scalar = arith.xori %wo, %t : i1
    %isq = arith.cmpi eq, %c, %c34 : i64
    %r2 = func.call @js_bs_run(%buf, %pm) : (!llvm.ptr, i64) -> i64
    %odd2 = arith.andi %r2, %c1 : i64
    %qesc = arith.cmpi eq, %odd2, %c1 : i64
    %nqesc = arith.xori %qesc, %t : i1
    %qreal = arith.andi %isq, %nqesc : i1
    %nqr = arith.xori %qreal, %t : i1
    %nqs = arith.andi %scalar, %nqr : i1
    return %escb, %nqs : i1, i1
  }

  // One chunk [lo, hi) of the parallel index into idx from entry lo, with
  // the in-string carry ins0 (escape and scalar carries are local):
  // (entries, in string after hi).
  func.func private @js_chunk(%buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr, %lo: i64, %hi: i64, %avx: i1, %ins0: i1) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ones = arith.constant -1 : i64
    %false = arith.constant false
    %first = arith.cmpi eq, %lo, %c0 : i64
    %lc:2 = scf.if %first -> (i1, i1) {
      scf.yield %false, %false : i1, i1
    } else {
      %x:2 = func.call @js_local_carries(%buf, %lo) : (!llvm.ptr, i64) -> (i1, i1)
      scf.yield %x#0, %x#1 : i1, i1
    }
    %r:2 = scf.if %avx -> (i64, i1) {
      %e = arith.extui %lc#0 : i1 to i64
      %q = arith.extui %lc#1 : i1 to i64
      %iv = arith.select %ins0, %ones, %c0 : i64
      %x:4 = func.call @js_avx2_run(%buf, %lo, %hi, %n, %idx, %lo, %e, %iv, %q) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %ins = arith.cmpi ne, %x#2, %c0 : i64
      %cnt = arith.subi %x#0, %lo : i64
      scf.yield %cnt, %ins : i64, i1
    } else {
      %x:4 = func.call @js_scalar_run(%buf, %lo, %hi, %idx, %lo, %ins0, %lc#0, %lc#1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i1) -> (i64, i1, i1, i1)
      %cnt = arith.subi %x#0, %lo : i64
      scf.yield %cnt, %x#1 : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  // The parallel stage 1 (header); -1 when the chunk table cannot be
  // allocated (nothing written).
  func.func private @js_index_par(%buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr, %avx: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chunk = layout.constant @JS_CHUNK
    %nc0 = arith.addi %n, %chunk : i64
    %nc1 = arith.subi %nc0, %c1 : i64
    %nch = arith.divui %nc1, %chunk : i64
    // Per chunk: entries, in-string after it (from in-string 0).
    %tb = arith.muli %nch, %c16 : i64
    %tab = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %tab, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      work.parallel_for %c0 to %nch grain %c1 {
      ^bb0(%k: i64):
        %lo = arith.muli %k, %chunk : i64
        %hi0 = arith.addi %lo, %chunk : i64
        %hi = arith.minui %hi0, %n : i64
        %f = arith.constant false
        %x:2 = func.call @js_chunk(%buf, %n, %idx, %lo, %hi, %avx, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1, i1) -> (i64, i1)
        %k2 = arith.muli %k, %c2 : i64
        %k21 = arith.addi %k2, %c1 : i64
        %pc = llvm.getelementptr %tab[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pi = llvm.getelementptr %tab[%k21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %iv = arith.extui %x#1 : i1 to i64
        llvm.store %x#0, %pc : i64, !llvm.ptr
        llvm.store %iv, %pi : i64, !llvm.ptr
        work.parallel_yield
      }
      // Exclusive XOR scan of the chunks' quote parities: the true
      // in-string carry at each chunk start (stored in place).
      %fin = scf.for %k = %c0 to %nch step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %k2 = arith.muli %k, %c2 : i64
        %k21 = arith.addi %k2, %c1 : i64
        %pi = llvm.getelementptr %tab[%k21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p = llvm.load %pi : !llvm.ptr -> i64
        llvm.store %acc, %pi : i64, !llvm.ptr
        %a1 = arith.xori %acc, %p : i64
        scf.yield %a1 : i64
      }
      // Chunks that start inside a string were indexed under the wrong
      // assumption: index them again.
      work.parallel_for %c0 to %nch grain %c1 {
      ^bb0(%k: i64):
        %k2 = arith.muli %k, %c2 : i64
        %k21 = arith.addi %k2, %c1 : i64
        %pi = llvm.getelementptr %tab[%k21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %iv = llvm.load %pi : !llvm.ptr -> i64
        %redo = arith.cmpi ne, %iv, %c0 : i64
        scf.if %redo {
          %lo = arith.muli %k, %chunk : i64
          %hi0 = arith.addi %lo, %chunk : i64
          %hi = arith.minui %hi0, %n : i64
          %t = arith.constant true
          %x:2 = func.call @js_chunk(%buf, %n, %idx, %lo, %hi, %avx, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1, i1) -> (i64, i1)
          %pc = llvm.getelementptr %tab[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %x#0, %pc : i64, !llvm.ptr
        }
        work.parallel_yield
      }
      // Compact: chunk k's entries move down to the running total (in
      // chunk order, so a destination never overlaps an unmoved source).
      %tot = scf.for %k = %c0 to %nch step %c1 iter_args(%at = %c0) -> (i64) : i64 {
        %k2 = arith.muli %k, %c2 : i64
        %pc = llvm.getelementptr %tab[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cnt = llvm.load %pc : !llvm.ptr -> i64
        %lo = arith.muli %k, %chunk : i64
        %moved = arith.cmpi ne, %lo, %at : i64
        scf.if %moved {
          %d = llvm.getelementptr %idx[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %sp = llvm.getelementptr %idx[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %bytes = arith.muli %cnt, %c4 : i64
          %u = llvm.call @memmove(%d, %sp, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %at1 = arith.addi %at, %cnt : i64
        scf.yield %at1 : i64
      }
      llvm.call @free(%tab) : (!llvm.ptr) -> ()
      scf.yield %tot : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @js_index(%buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr) -> i64 {
    %simd_min = arith.constant 12 : i64
    %cm1 = arith.constant -1 : i64
    %big = arith.cmpi uge, %n, %simd_min : i64
    %use = scf.if %big -> (i1) {
      %hw = func.call @js_use_avx2() : () -> i1
      scf.yield %hw : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %min = layout.constant @JS_PAR_MIN
    %large = arith.cmpi uge, %n, %min : i64
    %par = scf.if %large -> (i1) {
      %m = func.call @sched_parallel_ok() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %p = scf.if %par -> (i64) {
      %x = func.call @js_index_par(%buf, %n, %idx, %use) : (!llvm.ptr, i64, !llvm.ptr, i1) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %cm1 : i64
    }
    %done = arith.cmpi ne, %p, %cm1 : i64
    %r = scf.if %done -> (i64) {
      scf.yield %p : i64
    } else {
      %r2 = scf.if %use -> (i64) {
        %k = func.call @js_index_avx2(%buf, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %k : i64
      } else {
        %k = func.call @js_index_scalar(%buf, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %k : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // true iff buf[p..p+len) equals the len (<= 8) bytes of word, least
  // significant byte first.
  func.func private @js_lit(%buf: !llvm.ptr, %p: i64, %word: i64, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %true = arith.constant true
    %eq = scf.for %i = %c0 to %len step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %at = arith.addi %p, %i : i64
      %c = func.call @ldb(%buf, %at) : (!llvm.ptr, i64) -> i64
      %sh = arith.muli %i, %c8 : i64
      %w = arith.shrui %word, %sh : i64
      %e = arith.andi %w, %c255 : i64
      %same = arith.cmpi eq, %c, %e : i64
      %ok1 = arith.andi %ok, %same : i1
      scf.yield %ok1 : i1
    }
    return %eq : i1
  }

  // End of the scalar run at p: the first whitespace byte before lim (the
  // next index entry or n), else lim.
  func.func private @js_run_end(%buf: !llvm.ptr, %p: i64, %lim: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %r = scf.while (%i = %p) : (i64) -> i64 {
      %in = arith.cmpi ult, %i, %lim : i64
      %go = scf.if %in -> (i1) {
        %c = func.call @ldb(%buf, %i) : (!llvm.ptr, i64) -> i64
        %cls:2 = func.call @js_class(%c) : (i64) -> (i1, i1)
        %t = arith.constant true
        %nws = arith.xori %cls#0, %t : i1
        scf.yield %nws : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i0: i64):
      %i1 = arith.addi %i0, %c1 : i64
      scf.yield %i1 : i64
    }
    return %r : i64
  }

  func.func @js_next(%buf: !llvm.ptr, %n: i64, %idx: !llvm.ptr, %count: i64, %curp: !llvm.ptr, %kindp: !llvm.ptr, %tokp: !llvm.ptr, %lenp: !llvm.ptr) -> i64 {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %cm1 = arith.constant -1 : i64
    %lbrace = arith.constant 123 : i64
    %rbrace = arith.constant 125 : i64
    %lbrack = arith.constant 91 : i64
    %rbrack = arith.constant 93 : i64
    %colon = arith.constant 58 : i64
    %comma = arith.constant 44 : i64
    %quote = arith.constant 34 : i64
    %minus = arith.constant 45 : i64
    %c0ch = arith.constant 48 : i64
    %c9ch = arith.constant 57 : i64
    %ch_t = arith.constant 116 : i64
    %ch_f = arith.constant 102 : i64
    %ch_n = arith.constant 110 : i64
    // "true", "false", "null", least significant byte first.
    %w_true = arith.constant 0x65757274 : i64
    %w_false = arith.constant 0x65736C6166 : i64
    %w_null = arith.constant 0x6C6C756E : i64
    %cur = llvm.load %curp : !llvm.ptr -> i64
    %more = arith.cmpi ult, %cur, %count : i64
    %res = scf.if %more -> (i64) {
      %p = func.call @js_get(%idx, %cur) : (!llvm.ptr, i64) -> i64
      %c = func.call @ldb(%buf, %p) : (!llvm.ptr, i64) -> i64
      %cur1 = arith.addi %cur, %c1 : i64
      %is_lbrace = arith.cmpi eq, %c, %lbrace : i64
      %is_rbrace = arith.cmpi eq, %c, %rbrace : i64
      %is_lbrack = arith.cmpi eq, %c, %lbrack : i64
      %is_rbrack = arith.cmpi eq, %c, %rbrack : i64
      %is_colon = arith.cmpi eq, %c, %colon : i64
      %is_comma = arith.cmpi eq, %c, %comma : i64
      %k0 = arith.select %is_comma, %c11, %c0 : i64
      %k1 = arith.select %is_colon, %c10, %k0 : i64
      %k2 = arith.select %is_rbrack, %c4, %k1 : i64
      %k3 = arith.select %is_lbrack, %c3, %k2 : i64
      %k4 = arith.select %is_rbrace, %c2, %k3 : i64
      %kpunct = arith.select %is_lbrace, %c1, %k4 : i64
      %punct = arith.cmpi ne, %kpunct, %c0 : i64
      %cls:2 = func.call @js_class(%c) : (i64) -> (i1, i1)
      %is_quote = arith.cmpi eq, %c, %quote : i64
      %r1 = scf.if %punct -> (i64) {
        llvm.store %kpunct, %kindp : i64, !llvm.ptr
        llvm.store %cur1, %curp : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        %r2 = scf.if %is_quote -> (i64) {
          // The next entry is the closing quote, if the string closes.
          %closed = arith.cmpi ult, %cur1, %count : i64
          %rs = scf.if %closed -> (i64) {
            %q = func.call @js_get(%idx, %cur1) : (!llvm.ptr, i64) -> i64
            %p1 = arith.addi %p, %c1 : i64
            %tok = llvm.getelementptr %buf[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %len = arith.subi %q, %p1 : i64
            %cur2 = arith.addi %cur, %c2 : i64
            llvm.store %c5, %kindp : i64, !llvm.ptr
            llvm.store %tok, %tokp : !llvm.ptr, !llvm.ptr
            llvm.store %len, %lenp : i64, !llvm.ptr
            llvm.store %cur2, %curp : i64, !llvm.ptr
            scf.yield %c0 : i64
          } else {
            scf.yield %cm1 : i64
          }
          scf.yield %rs : i64
        } else {
          %r3 = scf.if %cls#1 -> (i64) {
            // FF or SUB: op class, no token.
            scf.yield %cm1 : i64
          } else {
            // A scalar run up to the next whitespace or index entry.
            %has_next = arith.cmpi ult, %cur1, %count : i64
            %lim = scf.if %has_next -> (i64) {
              %x = func.call @js_get(%idx, %cur1) : (!llvm.ptr, i64) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %n : i64
            }
            %e = func.call @js_run_end(%buf, %p, %lim) : (!llvm.ptr, i64, i64) -> i64
            %len = arith.subi %e, %p : i64
            %tok = llvm.getelementptr %buf[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %is_minus = arith.cmpi eq, %c, %minus : i64
            %d0 = arith.cmpi uge, %c, %c0ch : i64
            %d1 = arith.cmpi ule, %c, %c9ch : i64
            %is_digit = arith.andi %d0, %d1 : i1
            %is_num = arith.ori %is_minus, %is_digit : i1
            %r4 = scf.if %is_num -> (i64) {
              %vp = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
              %pe = llvm.call @f64_parse(%tok, %len, %c1, %vp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
              %valid = arith.cmpi eq, %pe, %c0 : i64
              %rn = scf.if %valid -> (i64) {
                llvm.store %c6, %kindp : i64, !llvm.ptr
                llvm.store %tok, %tokp : !llvm.ptr, !llvm.ptr
                llvm.store %len, %lenp : i64, !llvm.ptr
                llvm.store %cur1, %curp : i64, !llvm.ptr
                scf.yield %c0 : i64
              } else {
                scf.yield %cm1 : i64
              }
              scf.yield %rn : i64
            } else {
              // Literals: (word, length, kind) selected by the first byte;
              // kind 0 means no literal starts with it.
              %is_t = arith.cmpi eq, %c, %ch_t : i64
              %is_f = arith.cmpi eq, %c, %ch_f : i64
              %is_n = arith.cmpi eq, %c, %ch_n : i64
              %wl0 = arith.select %is_n, %w_null, %c0 : i64
              %wl1 = arith.select %is_f, %w_false, %wl0 : i64
              %word = arith.select %is_t, %w_true, %wl1 : i64
              %ll0 = arith.select %is_f, %c5, %c4 : i64
              %ll = arith.select %is_t, %c4, %ll0 : i64
              %kl0 = arith.select %is_n, %c9, %c0 : i64
              %kl1 = arith.select %is_f, %c8, %kl0 : i64
              %kl = arith.select %is_t, %c7, %kl1 : i64
              %is_lit = arith.cmpi ne, %kl, %c0 : i64
              %fits = arith.cmpi eq, %len, %ll : i64
              %cand = arith.andi %is_lit, %fits : i1
              %rl = scf.if %cand -> (i64) {
                %ok = func.call @js_lit(%buf, %p, %word, %ll) : (!llvm.ptr, i64, i64, i64) -> i1
                %rk = scf.if %ok -> (i64) {
                  llvm.store %kl, %kindp : i64, !llvm.ptr
                  llvm.store %cur1, %curp : i64, !llvm.ptr
                  scf.yield %c0 : i64
                } else {
                  scf.yield %cm1 : i64
                }
                scf.yield %rk : i64
              } else {
                scf.yield %cm1 : i64
              }
              scf.yield %rl : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
