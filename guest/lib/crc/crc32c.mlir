// CRC-32C (Castagnoli, reflected polynomial 0x82F63B78, init and final
// XOR 0xFFFFFFFF; check value of "123456789" is 0xE3069283).
//
//   crc32c(seed, data, len) -> crc   zlib convention: seed 0 starts a CRC,
//                                    passing a previous result continues it;
//                                    chunks in parallel from 1 MiB on
//                                    when CPUs are free (crc_par_chunks,
//                                    crc_parallel, lib/crc/crc32)
//   crc32c_seq(seed, data, len) -> crc
//                                    the same on the calling CPU (algo.crc
//                                    in a continuation; each chunk)
//
// With the SSE4.2 CRC32 instruction (CPUID.01H:ECX.SSE4_2[bit 20]) and
// PCLMULQDQ, three independent CRC32 streams run over the three thirds of
// each 3 x 8 KiB (then 3 x 256 B) block, so the instruction's 3-cycle
// latency is hidden behind its 1-per-cycle throughput, and the three
// register values are combined with two carry-less multiplications and one
// CRC32: shifting a register C over L zero bytes is C x^(8L) mod P =
// crc32_u64(0, clmul(C, x^(8L-33) mod P)) (the clmul of two reflected
// 32-bit values is the 64-bit reflected C K x; the instruction multiplies
// by x^32 and reduces).  This is the 3-way interleave of Gopal et al.,
// "Fast CRC Computation for iSCSI Polynomial Using CRC32 Instruction"
// (Intel, 2011), as Linux crc32c-pcl-intel-asm_64.S and M. Adler's crc32c.c
// do it.  The rest of the input (and every input on a CPU without
// PCLMULQDQ) takes one stream of 8-byte CRC32s, the last < 8 bytes one
// CRC32 each.  Without SSE4.2, slicing-by-8 over the r0-gen tables
// @CRC32C_T (crc32_slice8 in lib/crc/crc32).  The CPU checks are tests of
// the boot-time feature mask (core/cpufeat.mlir; before cpufeat_init the
// table path runs).  Measured by test_codec_seq_bench (cache-resident
// 256 KiB passes, one CPU of a loaded host, xxh64 8.3 / 7.9 GB/s as the
// control): one stream 5.6 GB/s, three streams 16.3 GB/s.  Time O(n),
// space O(1).
module {
  llvm.mlir.global external constant @CRC32C_T() {addr_space = 0 : i32} : !llvm.array<2048 x i32>
  func.func private @crc32_slice8(!llvm.ptr, i32, !llvm.ptr, i64) -> i32
  func.func private @cpu_features() -> i64
  llvm.mlir.global external constant @CRC32C_X2N() {addr_space = 0 : i32} : !llvm.array<32 x i32>
  func.func private @crc_par_chunks(i64) -> i64
  func.func private @crc_parallel(!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i64, i64) -> i32

  // One CRC32 stream over the n bytes at p from register crc: 8 bytes per
  // instruction, then the last < 8 bytewise.
  func.func private @crc32c_sse42(%crc: i64, %p: !llvm.ptr, %n: i64) -> i64 attributes {llvm.target_features = #llvm.target_features<["+sse4.2", "+crc32"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %nblk = arith.shrui %n, %c3 : i64
    %mid = scf.for %i = %c0 to %nblk step %c1 iter_args(%c = %crc) -> (i64) : i64 {
      %off = arith.shli %i, %c3 : i64
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
      %r = llvm.call_intrinsic "llvm.x86.sse42.crc32.64.64"(%c, %v) : (i64, i64) -> i64
      scf.yield %r : i64
    }
    %mid32 = arith.trunci %mid : i64 to i32
    %done = arith.shli %nblk, %c3 : i64
    %res = scf.for %i = %done to %n step %c1 iter_args(%c = %mid32) -> (i32) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %r = llvm.call_intrinsic "llvm.x86.sse42.crc32.32.8"(%c, %b) : (i32, i8) -> i32
      scf.yield %r : i32
    }
    %r64 = arith.extui %res : i32 to i64
    return %r64 : i64
  }

  // The carry-less product of the 32-bit values a and b (< 2^63).
  func.func private @clmul32(%a: i64, %b: i64) -> i64 attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %imm = arith.constant 0 : i8
    %a128 = arith.extui %a : i64 to i128
    %b128 = arith.extui %b : i64 to i128
    %av = llvm.bitcast %a128 : i128 to vector<2xi64>
    %bv = llvm.bitcast %b128 : i128 to vector<2xi64>
    %pv = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%av, %bv, %imm) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %pw = llvm.bitcast %pv : vector<2xi64> to i128
    %p = arith.trunci %pw : i128 to i64
    return %p : i64
  }

  // Three streams over the nblk blocks of 3 l bytes at p (l a multiple of
  // 8): per block, registers over [0, l), [l, 2l), [2l, 3l) from crc, 0, 0,
  // combined as shift(a, 2l) ^ shift(b, l) ^ c with k2 = x^(16l-33) mod P
  // and k1 = x^(8l-33) mod P.  Returns the register after the blocks.
  func.func private @crc32c_x3(%crc: i64, %p: !llvm.ptr, %nblk: i64, %l: i64, %k2: i64, %k1: i64) -> i64 attributes {llvm.target_features = #llvm.target_features<["+sse4.2", "+crc32", "+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %words = arith.shrui %l, %c3 : i64
    %l2 = arith.addi %l, %l : i64
    %blk = arith.addi %l2, %l : i64
    %r = scf.for %k = %c0 to %nblk step %c1 iter_args(%c = %crc) -> (i64) : i64 {
      %base = arith.muli %k, %blk : i64
      %pa = llvm.getelementptr %p[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %pa[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pc = llvm.getelementptr %pa[%l2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s:3 = scf.for %i = %c0 to %words step %c1 iter_args(%a = %c, %b = %c0, %d = %c0) -> (i64, i64, i64) : i64 {
        %off = arith.muli %i, %c8 : i64
        %qa = llvm.getelementptr %pa[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %qb = llvm.getelementptr %pb[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %qc = llvm.getelementptr %pc[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %va = llvm.load %qa {alignment = 1 : i64} : !llvm.ptr -> i64
        %vb = llvm.load %qb {alignment = 1 : i64} : !llvm.ptr -> i64
        %vc = llvm.load %qc {alignment = 1 : i64} : !llvm.ptr -> i64
        %a1 = llvm.call_intrinsic "llvm.x86.sse42.crc32.64.64"(%a, %va) : (i64, i64) -> i64
        %b1 = llvm.call_intrinsic "llvm.x86.sse42.crc32.64.64"(%b, %vb) : (i64, i64) -> i64
        %d1 = llvm.call_intrinsic "llvm.x86.sse42.crc32.64.64"(%d, %vc) : (i64, i64) -> i64
        scf.yield %a1, %b1, %d1 : i64, i64, i64
      }
      %ma = func.call @clmul32(%s#0, %k2) : (i64, i64) -> i64
      %mb = func.call @clmul32(%s#1, %k1) : (i64, i64) -> i64
      %m = arith.xori %ma, %mb : i64
      %sh = llvm.call_intrinsic "llvm.x86.sse42.crc32.64.64"(%c0, %m) : (i64, i64) -> i64
      %c1n = arith.xori %sh, %s#2 : i64
      scf.yield %c1n : i64
    }
    return %r : i64
  }

  // Register update over p[0, n) with the CRC32 instruction: 3 x 8 KiB
  // blocks, then 3 x 256-byte blocks when PCLMULQDQ is there, then one
  // stream.
  func.func private @crc32c_hw(%crc: i64, %p: !llvm.ptr, %n: i64, %x3: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %c768 = arith.constant 768 : i64
    %c8192 = arith.constant 8192 : i64
    %c24576 = arith.constant 24576 : i64
    %kl2 = arith.constant 499385292 : i64   // x^(8 * 16384 - 33) mod P
    %kl1 = arith.constant 1420321574 : i64  // x^(8 * 8192 - 33) mod P
    %ks2 = arith.constant 3716037388 : i64  // x^(8 * 512 - 33) mod P
    %ks1 = arith.constant 3118476166 : i64  // x^(8 * 256 - 33) mod P
    %r:2 = scf.if %x3 -> (i64, i64) {
      %nl = arith.divui %n, %c24576 : i64
      %a = func.call @crc32c_x3(%crc, %p, %nl, %c8192, %kl2, %kl1) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %dl = arith.muli %nl, %c24576 : i64
      %rest = arith.subi %n, %dl : i64
      %ns = arith.divui %rest, %c768 : i64
      %ps = llvm.getelementptr %p[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = func.call @crc32c_x3(%a, %ps, %ns, %c256, %ks2, %ks1) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %ds = arith.muli %ns, %c768 : i64
      %done = arith.addi %dl, %ds : i64
      scf.yield %b, %done : i64, i64
    } else {
      scf.yield %crc, %c0 : i64, i64
    }
    %pt = llvm.getelementptr %p[%r#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nt = arith.subi %n, %r#1 : i64
    %t = func.call @crc32c_sse42(%r#0, %pt, %nt) : (i64, !llvm.ptr, i64) -> i64
    return %t : i64
  }

  func.func private @crc32c_use_sse42() -> i1 {
    %bit = layout.constant @CPUF_SSE42
    %f = func.call @cpu_features() : () -> i64
    %m = arith.andi %f, %bit : i64
    %c0 = arith.constant 0 : i64
    %hw = arith.cmpi ne, %m, %c0 : i64
    return %hw : i1
  }

  func.func private @crc32c_use_pclmul() -> i1 {
    %bit = layout.constant @CPUF_PCLMUL
    %f = func.call @cpu_features() : () -> i64
    %m = arith.andi %f, %bit : i64
    %c0 = arith.constant 0 : i64
    %hw = arith.cmpi ne, %m, %c0 : i64
    return %hw : i1
  }

  func.func @crc32c(%seed: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %t = func.call @crc_par_chunks(%n) : (i64) -> i64
    %c1 = arith.constant 1 : i64
    %par = arith.cmpi ugt, %t, %c1 : i64
    %r = scf.if %par -> (i32) {
      %k = work.fn_addr @crc32c_seq
      %x2n = llvm.mlir.addressof @CRC32C_X2N : !llvm.ptr
      %poly = arith.constant -2097792136 : i32 // 0x82F63B78
      %v = func.call @crc_parallel(%k, %x2n, %poly, %seed, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i64, i64) -> i32
      scf.yield %v : i32
    } else {
      %v = func.call @crc32c_seq(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %v : i32
    }
    return %r : i32
  }

  func.func @crc32c_seq(%seed: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %ones = arith.constant -1 : i32
    %c = arith.xori %seed, %ones : i32
    %hw = func.call @crc32c_use_sse42() : () -> i1
    %r = scf.if %hw -> (i32) {
      %x3 = func.call @crc32c_use_pclmul() : () -> i1
      %c64 = arith.extui %c : i32 to i64
      %h = func.call @crc32c_hw(%c64, %p, %n, %x3) : (i64, !llvm.ptr, i64, i1) -> i64
      %h32 = arith.trunci %h : i64 to i32
      scf.yield %h32 : i32
    } else {
      %t = llvm.mlir.addressof @CRC32C_T : !llvm.ptr
      %s = func.call @crc32_slice8(%t, %c, %p, %n) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
      scf.yield %s : i32
    }
    %f = arith.xori %r, %ones : i32
    return %f : i32
  }
}
