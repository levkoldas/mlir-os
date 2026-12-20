// Base64 encoder/decoder, RFC 4648 sec. 4 (alphabet A-Z a-z 0-9 + /, '='
// padding).
//
// API:
//   b64_encode(in, n, out) -> i64
//       Encodes 3-byte groups to 4 characters, padding the final quantum
//       with '=' (sec. 4 cases (2) and (3)); writes and returns
//       4 * ceil(n / 3) characters.
//   b64_decode(in, n, out) -> i64
//       Strict decoder; returns the number of decoded bytes written to out
//       (3 * n / 4 minus the number of '=' characters), or -1 if
//         * n is not a multiple of 4 (no implicit padding, sec. 3.2),
//         * a character is outside the alphabet (including whitespace and
//           line breaks, sec. 3.3),
//         * '=' appears anywhere but as the last one or two characters of
//           the final quantum ("xx==" or "xxx="; sec. 3.3, 4),
//         * the bits discarded by padding are non-zero (non-canonical
//           encoding; sec. 3.5 permits rejecting it).
//       On error out may hold decoded data of well-formed quanta (a prefix
//       on the serial path).
//
// From @B64_ENC_PAR_MIN input bytes (encode) or @B64_DEC_PAR_MIN input
// characters (decode) on, both directions split the full groups
// (3 bytes / 4 characters) into chunks of @B64_CHUNK_GROUPS groups that a
// work.parallel_for (encode) or a work.parallel_reduce andi (decode: the
// well-formedness of every quantum but the last) processes in parallel;
// every group maps to fixed offsets, so the output equals the serial one.
// The final (padded) quantum, smaller inputs and callers that may not
// block take the serial path.  Measured (test_text_par_bench, method in
// guest/layout/libpar.mlir; speedup = serial / parallel by input bytes):
// encode 64K 0.97, 128K 0.93, 256K 1.66, 512K 0.96, 1M 1.24, 2M 0.92, 4M
// 1.00, 8M 1.40; decode (of the encoding of n bytes) 64K 0.95, 128K 1.43,
// 256K 0.84, 512K 1.01, 1M 1.92, 2M 0.56, 4M 1.36, 8M 1.04.  Crossovers, the
// cutoffs: encode 256 KiB (@B64_ENC_PAR_MIN), decode 128 KiB of bytes, 174764
// characters (@B64_DEC_PAR_MIN).
//
// Complexity: O(n) time, span O(n / P + chunk), O(1) extra space.  out needs 4 * ceil(n / 3)
// bytes for encode and at most 3 * n / 4 bytes for decode (exactly the
// returned count is written).
module {
  llvm.func @sched_may_block() -> i1
  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  func.func private @stb(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }

  // Alphabet character of the 6-bit value v (sec. 4, Table 1).
  func.func private @b64_char(%v: i64) -> i64 {
    %c26 = arith.constant 26 : i64
    %c52 = arith.constant 52 : i64
    %c62 = arith.constant 62 : i64
    %upper = arith.constant 65 : i64
    %lower = arith.constant 71 : i64
    %digit = arith.constant -4 : i64
    %plus = arith.constant 43 : i64
    %slash = arith.constant 47 : i64
    %u = arith.addi %v, %upper : i64
    %l = arith.addi %v, %lower : i64
    %d = arith.addi %v, %digit : i64
    %is62 = arith.cmpi eq, %v, %c62 : i64
    %ps = arith.select %is62, %plus, %slash : i64
    %lt62 = arith.cmpi ult, %v, %c62 : i64
    %r62 = arith.select %lt62, %d, %ps : i64
    %lt52 = arith.cmpi ult, %v, %c52 : i64
    %r52 = arith.select %lt52, %l, %r62 : i64
    %lt26 = arith.cmpi ult, %v, %c26 : i64
    %r26 = arith.select %lt26, %u, %r52 : i64
    return %r26 : i64
  }

  // 6-bit value of character c, or -1 if c is not in the alphabet.
  func.func private @b64_value(%c: i64) -> i64 {
    %cA = arith.constant 65 : i64
    %cZ = arith.constant 90 : i64
    %ca = arith.constant 97 : i64
    %cz = arith.constant 122 : i64
    %c0ch = arith.constant 48 : i64
    %c9ch = arith.constant 57 : i64
    %plus = arith.constant 43 : i64
    %slash = arith.constant 47 : i64
    %c26 = arith.constant 26 : i64
    %c52 = arith.constant 52 : i64
    %c62 = arith.constant 62 : i64
    %c63 = arith.constant 63 : i64
    %cm1 = arith.constant -1 : i64
    %u0 = arith.cmpi uge, %c, %cA : i64
    %u1 = arith.cmpi ule, %c, %cZ : i64
    %isu = arith.andi %u0, %u1 : i1
    %l0 = arith.cmpi uge, %c, %ca : i64
    %l1 = arith.cmpi ule, %c, %cz : i64
    %isl = arith.andi %l0, %l1 : i1
    %d0 = arith.cmpi uge, %c, %c0ch : i64
    %d1 = arith.cmpi ule, %c, %c9ch : i64
    %isd = arith.andi %d0, %d1 : i1
    %isp = arith.cmpi eq, %c, %plus : i64
    %iss = arith.cmpi eq, %c, %slash : i64
    %uv = arith.subi %c, %cA : i64
    %la = arith.subi %c, %ca : i64
    %lv = arith.addi %la, %c26 : i64
    %da = arith.subi %c, %c0ch : i64
    %dv = arith.addi %da, %c52 : i64
    %r0 = arith.select %iss, %c63, %cm1 : i64
    %r1 = arith.select %isp, %c62, %r0 : i64
    %r2 = arith.select %isd, %dv, %r1 : i64
    %r3 = arith.select %isl, %lv, %r2 : i64
    %r4 = arith.select %isu, %uv, %r3 : i64
    return %r4 : i64
  }

  // Full 3-byte groups [g0, g1) of in to characters [4 g0, 4 g1) of out.
  func.func private @enc_groups(%in: !llvm.ptr, %out: !llvm.ptr, %g0: i64, %g1: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    scf.for %g = %g0 to %g1 step %c1 : i64 {
      %i0 = arith.muli %g, %c3 : i64
      %i1 = arith.addi %i0, %c1 : i64
      %i2 = arith.addi %i0, %c2 : i64
      %b0 = func.call @ldb(%in, %i0) : (!llvm.ptr, i64) -> i64
      %b1 = func.call @ldb(%in, %i1) : (!llvm.ptr, i64) -> i64
      %b2 = func.call @ldb(%in, %i2) : (!llvm.ptr, i64) -> i64
      %h0 = arith.shli %b0, %c16 : i64
      %h1 = arith.shli %b1, %c8 : i64
      %h01 = arith.ori %h0, %h1 : i64
      %w = arith.ori %h01, %b2 : i64
      %v0 = arith.shrui %w, %c18 : i64
      %s1 = arith.shrui %w, %c12 : i64
      %v1 = arith.andi %s1, %c63 : i64
      %s2 = arith.shrui %w, %c6 : i64
      %v2 = arith.andi %s2, %c63 : i64
      %v3 = arith.andi %w, %c63 : i64
      %ch0 = func.call @b64_char(%v0) : (i64) -> i64
      %ch1 = func.call @b64_char(%v1) : (i64) -> i64
      %ch2 = func.call @b64_char(%v2) : (i64) -> i64
      %ch3 = func.call @b64_char(%v3) : (i64) -> i64
      %o0 = arith.muli %g, %c4 : i64
      %o1 = arith.addi %o0, %c1 : i64
      %o2 = arith.addi %o0, %c2 : i64
      %o3 = arith.addi %o0, %c3 : i64
      func.call @stb(%out, %o0, %ch0) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%out, %o1, %ch1) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%out, %o2, %ch2) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%out, %o3, %ch3) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @b64_encode(%in: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %pad = arith.constant 61 : i64
    %groups = arith.divui %n, %c3 : i64
    %min = layout.constant @B64_ENC_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %m = llvm.call @sched_may_block() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %par {
      %cg = layout.constant @B64_CHUNK_GROUPS
      %nc0 = arith.addi %groups, %cg : i64
      %nc1 = arith.subi %nc0, %c1 : i64
      %nc = arith.divui %nc1, %cg : i64
      work.parallel_for %c0 to %nc grain %c1 {
      ^bb0(%k: i64):
        %a = arith.muli %k, %cg : i64
        %b0 = arith.addi %a, %cg : i64
        %b = arith.minui %b0, %groups : i64
        func.call @enc_groups(%in, %out, %a, %b) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        work.parallel_yield
      }
    } else {
      func.call @enc_groups(%in, %out, %c0, %groups) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    %done = arith.muli %groups, %c3 : i64
    %rem = arith.subi %n, %done : i64
    %obase = arith.muli %groups, %c4 : i64
    %tail = arith.cmpi ne, %rem, %c0 : i64
    %olen = scf.if %tail -> (i64) {
      // Final quantum of 8 or 16 bits (sec. 4 cases (2), (3)).
      %two = arith.cmpi eq, %rem, %c2 : i64
      %b0 = func.call @ldb(%in, %done) : (!llvm.ptr, i64) -> i64
      %j1 = arith.addi %done, %c1 : i64
      %b1 = scf.if %two -> (i64) {
        %x = func.call @ldb(%in, %j1) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %h0 = arith.shli %b0, %c16 : i64
      %h1 = arith.shli %b1, %c8 : i64
      %w = arith.ori %h0, %h1 : i64
      %v0 = arith.shrui %w, %c18 : i64
      %s1 = arith.shrui %w, %c12 : i64
      %v1 = arith.andi %s1, %c63 : i64
      %s2 = arith.shrui %w, %c6 : i64
      %v2 = arith.andi %s2, %c63 : i64
      %ch0 = func.call @b64_char(%v0) : (i64) -> i64
      %ch1 = func.call @b64_char(%v1) : (i64) -> i64
      %ch2v = func.call @b64_char(%v2) : (i64) -> i64
      %ch2 = arith.select %two, %ch2v, %pad : i64
      %o1 = arith.addi %obase, %c1 : i64
      %o2 = arith.addi %obase, %c2 : i64
      %o3 = arith.addi %obase, %c3 : i64
      func.call @stb(%out, %obase, %ch0) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%out, %o1, %ch1) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%out, %o2, %ch2) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%out, %o3, %pad) : (!llvm.ptr, i64, i64) -> ()
      %ol = arith.addi %obase, %c4 : i64
      scf.yield %ol : i64
    } else {
      scf.yield %obase : i64
    }
    return %olen : i64
  }

  // Decodes quantum q (is_last: padding allowed) to out[o0..]: (bytes
  // written, well-formed); nothing is written when it is not.
  func.func private @dec_quantum(%in: !llvm.ptr, %out: !llvm.ptr, %q0: i64, %is_last: i1, %o0: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c12 = arith.constant 12 : i64
    %c255 = arith.constant 255 : i64
    %pad = arith.constant 61 : i64
    %true = arith.constant true
    %i0 = arith.muli %q0, %c4 : i64
    %i1 = arith.addi %i0, %c1 : i64
    %i2 = arith.addi %i0, %c2 : i64
    %i3 = arith.addi %i0, %c3 : i64
    %ch0 = func.call @ldb(%in, %i0) : (!llvm.ptr, i64) -> i64
    %ch1 = func.call @ldb(%in, %i1) : (!llvm.ptr, i64) -> i64
    %ch2 = func.call @ldb(%in, %i2) : (!llvm.ptr, i64) -> i64
    %ch3 = func.call @ldb(%in, %i3) : (!llvm.ptr, i64) -> i64
    %v0 = func.call @b64_value(%ch0) : (i64) -> i64
    %v1 = func.call @b64_value(%ch1) : (i64) -> i64
    %v2 = func.call @b64_value(%ch2) : (i64) -> i64
    %v3 = func.call @b64_value(%ch3) : (i64) -> i64
    %p2c = arith.cmpi eq, %ch2, %pad : i64
    %p3c = arith.cmpi eq, %ch3, %pad : i64
    // Padding counts only in the final quantum; elsewhere '=' is an
    // invalid character.
    %p2 = arith.andi %p2c, %is_last : i1
    %p3 = arith.andi %p3c, %is_last : i1
    %ok0 = arith.cmpi sge, %v0, %c0 : i64
    %ok1 = arith.cmpi sge, %v1, %c0 : i64
    %ok2v = arith.cmpi sge, %v2, %c0 : i64
    %ok3v = arith.cmpi sge, %v3, %c0 : i64
    %ok2 = arith.ori %ok2v, %p2 : i1
    %ok3 = arith.ori %ok3v, %p3 : i1
    // "x=y" is invalid: padding at 2 requires padding at 3.
    %np3 = arith.xori %p3, %true : i1
    %gap = arith.andi %p2, %np3 : i1
    %nogap = arith.xori %gap, %true : i1
    // Discarded bits must be zero.
    %c15 = arith.constant 15 : i64
    %lo1 = arith.andi %v1, %c15 : i64
    %lo2 = arith.andi %v2, %c3 : i64
    %nz1 = arith.cmpi ne, %lo1, %c0 : i64
    %nz2 = arith.cmpi ne, %lo2, %c0 : i64
    %junk1 = arith.andi %p2, %nz1 : i1
    %np2 = arith.xori %p2, %true : i1
    %p3only = arith.andi %p3, %np2 : i1
    %junk2 = arith.andi %p3only, %nz2 : i1
    %junk = arith.ori %junk1, %junk2 : i1
    %clean = arith.xori %junk, %true : i1
    %a0 = arith.andi %ok0, %ok1 : i1
    %a1 = arith.andi %a0, %ok2 : i1
    %a2 = arith.andi %a1, %ok3 : i1
    %a3 = arith.andi %a2, %nogap : i1
    %good = arith.andi %a3, %clean : i1
    %o1 = scf.if %good -> (i64) {
      %v2z = arith.select %p2, %c0, %v2 : i64
      %v3z = arith.select %p3, %c0, %v3 : i64
      %h0 = arith.shli %v0, %c18 : i64
      %h1 = arith.shli %v1, %c12 : i64
      %h2 = arith.shli %v2z, %c6 : i64
      %h01 = arith.ori %h0, %h1 : i64
      %h012 = arith.ori %h01, %h2 : i64
      %w = arith.ori %h012, %v3z : i64
      %b0 = arith.shrui %w, %c16 : i64
      %b1s = arith.shrui %w, %c8 : i64
      %b1 = arith.andi %b1s, %c255 : i64
      %b2 = arith.andi %w, %c255 : i64
      func.call @stb(%out, %o0, %b0) : (!llvm.ptr, i64, i64) -> ()
      %oa = arith.addi %o0, %c1 : i64
      scf.if %np2 {
        func.call @stb(%out, %oa, %b1) : (!llvm.ptr, i64, i64) -> ()
      }
      %ob = arith.addi %oa, %c1 : i64
      scf.if %np3 {
        func.call @stb(%out, %ob, %b2) : (!llvm.ptr, i64, i64) -> ()
      }
      %d2 = arith.extui %np2 : i1 to i64
      %d3 = arith.extui %np3 : i1 to i64
      %oc = arith.addi %oa, %d2 : i64
      %od = arith.addi %oc, %d3 : i64
      scf.yield %od : i64
    } else {
      scf.yield %o0 : i64
    }
    %w = arith.subi %o1, %o0 : i64
    return %w, %good : i64, i1
  }

  // Quanta [q0, q1), none the last: true when all are well-formed.
  func.func private @dec_full(%in: !llvm.ptr, %out: !llvm.ptr, %q0: i64, %q1: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %false = arith.constant false
    %r:2 = scf.while (%q = %q0, %ok = %true) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi ult, %q, %q1 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %q, %ok : i64, i1
    } do {
    ^bb0(%q: i64, %ok0: i1):
      %o = arith.muli %q, %c3 : i64
      %d:2 = func.call @dec_quantum(%in, %out, %q, %false, %o) : (!llvm.ptr, !llvm.ptr, i64, i1, i64) -> (i64, i1)
      %q2 = arith.addi %q, %c1 : i64
      scf.yield %q2, %d#1 : i64, i1
    }
    return %r#1 : i1
  }

  func.func @b64_decode(%in: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %r4 = arith.remui %n, %c4 : i64
    %lenok = arith.cmpi eq, %r4, %c0 : i64
    %nq = arith.divui %n, %c4 : i64
    %empty = arith.cmpi eq, %nq, %c0 : i64
    %r = scf.if %lenok -> (i64) {
      %r2 = scf.if %empty -> (i64) {
        scf.yield %c0 : i64
      } else {
        %full = arith.subi %nq, %c1 : i64
        %min = layout.constant @B64_DEC_PAR_MIN
        %big = arith.cmpi uge, %n, %min : i64
        %par = scf.if %big -> (i1) {
          %m = llvm.call @sched_may_block() : () -> i1
          scf.yield %m : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %okf = scf.if %par -> (i1) {
          %cq = layout.constant @B64_CHUNK_GROUPS
          %nc0 = arith.addi %full, %cq : i64
          %nc1 = arith.subi %nc0, %c1 : i64
          %nc = arith.divui %nc1, %cq : i64
          %all = work.parallel_reduce andi %c0 to %nc grain %c1 {
          ^bb0(%k: i64):
            %a = arith.muli %k, %cq : i64
            %b0 = arith.addi %a, %cq : i64
            %b = arith.minui %b0, %full : i64
            %v = func.call @dec_full(%in, %out, %a, %b) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
            %v64 = arith.extui %v : i1 to i64
            work.reduce_yield %v64
          }
          %ok = arith.cmpi ne, %all, %c0 : i64
          scf.yield %ok : i1
        } else {
          %ok = func.call @dec_full(%in, %out, %c0, %full) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
          scf.yield %ok : i1
        }
        %r3 = scf.if %okf -> (i64) {
          %o = arith.muli %full, %c3 : i64
          %d:2 = func.call @dec_quantum(%in, %out, %full, %true, %o) : (!llvm.ptr, !llvm.ptr, i64, i1, i64) -> (i64, i1)
          %tot = arith.addi %o, %d#0 : i64
          %v = arith.select %d#1, %tot, %cm1 : i64
          scf.yield %v : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
