// MSB-first CRCs (lib/crc/crc16, crc64, crcmsb): the slicing-by-8 kernels
// against a bit-at-a-time reference, their combination and the parallel
// driver against the sequential kernels, and the serial-versus-parallel
// timings the cutoff in guest/layout/libpar.mlir comes from.
//
// test_crcmsb_vectors: check values of "123456789" (CRC-16/CCITT-FALSE
//   0x29B1, FLAC's CRC-16 = CRC-16/UMTS 0xFEE8, CRC-64/ECMA-182
//   0x6C40DF5F0B497347, CRC-64/WE 0x62EC59E3F1A4F00A); then crc64_seq,
//   crc16_ccitt_raw and flac_crc16 from a nonzero register over every
//   length 0..80 and 1000 + 3 of pseudo-random bytes (every tail length and
//   block alignment) equal the bitwise register update.
// test_crcmsb_combine: for both widths and splits of a 9000-byte buffer at
//   0, 1, 7, 64, 4096, 8999 and 9000 bytes, crc_msb_combine(reg(start, A),
//   reg(0, B), |B|) equals reg(start, A || B).
// test_crcmsb_par: crc64 / crc16_ccitt (the chunk count of the moment)
//   and crc_msb_parallel with 3 chunks (whatever the CPUs' load) over
//   lengths around CRC_MSB_PAR_MIN and uneven splits up to 3 MiB + 13 equal
//   the sequential kernels.
// test_crcmsb_par_bench: 16 KiB .. 8 MiB (doubling): "bench crc64 ..." and
//   "bench crc16 ..." lines of the sequential kernel against
//   crc_msb_parallel forced to 4 chunks, and "bench crc64_entry ..." of the
//   sequential kernel with preemption disabled against crc64 (the adaptive
//   entry), each the best of three (t_bench_line).
module {
  func.func private @crc64_seq(i64, !llvm.ptr, i64) -> i64
  func.func private @crc64(i64, !llvm.ptr, i64) -> i64
  func.func private @crc64_ones(!llvm.ptr, i64) -> i64
  func.func private @crc16_ccitt_raw(i64, !llvm.ptr, i64) -> i64
  func.func private @crc16_ccitt(!llvm.ptr, i64) -> i64
  func.func private @flac_crc16(i64, !llvm.ptr, i64) -> i64
  func.func private @crc_msb_combine(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  func.func private @crc_msb_parallel(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global external constant @CRC16_CCITT_X2N() {addr_space = 0 : i32} : !llvm.array<64 x i64>
  llvm.mlir.global external constant @CRC64_ECMA_X2N() {addr_space = 0 : i32} : !llvm.array<64 x i64>
  llvm.mlir.global internal constant @msg("123456789")
  llvm.mlir.global internal constant @splits(dense<[0, 1, 7, 64, 4096, 8999, 9000]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @n_c64("crc64\00")
  llvm.mlir.global internal constant @n_c16("crc16\00")
  llvm.mlir.global internal constant @n_c64e("crc64_entry\00")
  llvm.mlir.global internal @sink(0 : i64) {addr_space = 0 : i32} : i64

  // Bitwise MSB-first register update, the register and polynomial
  // left-aligned in 64 bits (a w-bit CRC's register is reg << (64 - w)).
  func.func private @ref(%lpoly: i64, %reg: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c63 = arith.constant 63 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%c = %reg) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %q : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %bs = arith.shli %b, %c56 : i64
      %x = arith.xori %c, %bs : i64
      %y = scf.for %k = %c0 to %c8 step %c1 iter_args(%v = %x) -> (i64) : i64 {
        %top = arith.shrui %v, %c63 : i64
        %sl = arith.shli %v, %c1 : i64
        %hi = arith.cmpi ne, %top, %c0 : i64
        %sx = arith.xori %sl, %lpoly : i64
        %nv = arith.select %hi, %sx, %sl : i64
        scf.yield %nv : i64
      }
      scf.yield %y : i64
    }
    return %r : i64
  }

  // Reference of a 16-bit CRC with polynomial poly from register reg.
  func.func private @ref16(%poly: i64, %reg: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c48 = arith.constant 48 : i64
    %lp = arith.shli %poly, %c48 : i64
    %lr = arith.shli %reg, %c48 : i64
    %r = func.call @ref(%lp, %lr, %p, %n) : (i64, i64, !llvm.ptr, i64) -> i64
    %o = arith.shrui %r, %c48 : i64
    return %o : i64
  }

  func.func @test_crcmsb_vectors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c81 = arith.constant 81 : i64
    %m = llvm.mlir.addressof @msg : !llvm.ptr
    %ffff = arith.constant 65535 : i64
    %a = func.call @crc16_ccitt(%m, %c9) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 10673 : i64 // 0x29B1
    %e1 = func.call @t_expect_eq(%c0, %a, %w1, %c1) : (i64, i64, i64, i64) -> i64
    %b = func.call @flac_crc16(%c0, %m, %c9) : (i64, !llvm.ptr, i64) -> i64
    %w2 = arith.constant 65256 : i64 // 0xFEE8
    %c2 = arith.constant 2 : i64
    %e2 = func.call @t_expect_eq(%e1, %b, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %c = func.call @crc64(%c0, %m, %c9) : (i64, !llvm.ptr, i64) -> i64
    %w3 = arith.constant 7800480153909949255 : i64 // 0x6C40DF5F0B497347
    %c3 = arith.constant 3 : i64
    %e3 = func.call @t_expect_eq(%e2, %c, %w3, %c3) : (i64, i64, i64, i64) -> i64
    %d = func.call @crc64_ones(%m, %c9) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 7128171145767219210 : i64 // 0x62EC59E3F1A4F00A
    %c4 = arith.constant 4 : i64
    %e4 = func.call @t_expect_eq(%e3, %d, %w4, %c4) : (i64, i64, i64, i64) -> i64
    // Every length 0..80 and one long buffer, from nonzero registers.
    %big = arith.constant 1003 : i64
    %buf = func.call @alloc(%big) : (i64) -> !llvm.ptr
    %seed = arith.constant 6364136223846793005 : i64
    func.call @t_fill_bytes(%buf, %big, %seed) : (!llvm.ptr, i64, i64) -> ()
    %p64 = arith.constant 4823603603198064275 : i64
    %r64 = arith.constant -6148914691236517206 : i64
    %pc = arith.constant 4129 : i64
    %pf = arith.constant 32773 : i64
    %r16 = arith.constant 43981 : i64
    %c82 = arith.constant 82 : i64
    %e5 = scf.for %k = %c0 to %c82 step %c1 iter_args(%acc = %e4) -> (i64) : i64 {
      %last = arith.cmpi eq, %k, %c81 : i64
      %n = arith.select %last, %big, %k : i64
      %x = func.call @crc64_seq(%r64, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
      %xr = func.call @ref(%p64, %r64, %buf, %n) : (i64, i64, !llvm.ptr, i64) -> i64
      %k3 = arith.muli %k, %c3 : i64
      %code = arith.addi %k3, %c4 : i64
      %a1 = func.call @t_expect_eq(%acc, %x, %xr, %code) : (i64, i64, i64, i64) -> i64
      %y = func.call @crc16_ccitt_raw(%r16, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
      %yr = func.call @ref16(%pc, %r16, %buf, %n) : (i64, i64, !llvm.ptr, i64) -> i64
      %code2 = arith.addi %code, %c1 : i64
      %a2 = func.call @t_expect_eq(%a1, %y, %yr, %code2) : (i64, i64, i64, i64) -> i64
      %z = func.call @flac_crc16(%r16, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
      %zr = func.call @ref16(%pf, %r16, %buf, %n) : (i64, i64, !llvm.ptr, i64) -> i64
      %code3 = arith.addi %code, %c2 : i64
      %a3 = func.call @t_expect_eq(%a2, %z, %zr, %code3) : (i64, i64, i64, i64) -> i64
      scf.yield %a3 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  // Raw register of width w (64 or 16) from reg over p[0, n).
  func.func private @seq(%w: i64, %reg: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %is64 = arith.cmpi eq, %w, %c64 : i64
    %r = scf.if %is64 -> (i64) {
      %x = func.call @crc64_seq(%reg, %p, %n) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @crc16_ccitt_raw(%reg, %p, %n) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // crc_msb_parallel of width w with t chunks.
  func.func private @par(%w: i64, %reg: i64, %p: !llvm.ptr, %n: i64, %t: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %is64 = arith.cmpi eq, %w, %c64 : i64
    %r = scf.if %is64 -> (i64) {
      %k = work.fn_addr @crc64_seq
      %x2n = llvm.mlir.addressof @CRC64_ECMA_X2N : !llvm.ptr
      %poly = arith.constant 4823603603198064275 : i64
      %x = func.call @crc_msb_parallel(%k, %x2n, %poly, %w, %reg, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %k = work.fn_addr @crc16_ccitt_raw
      %x2n = llvm.mlir.addressof @CRC16_CCITT_X2N : !llvm.ptr
      %poly = arith.constant 4129 : i64
      %x = func.call @crc_msb_parallel(%k, %x2n, %poly, %w, %reg, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @test_crcmsb_combine() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %n = arith.constant 9000 : i64
    %buf = func.call @alloc(%n) : (i64) -> !llvm.ptr
    %seed = arith.constant 1442695040888963407 : i64
    func.call @t_fill_bytes(%buf, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %sp = llvm.mlir.addressof @splits : !llvm.ptr
    %x64 = llvm.mlir.addressof @CRC64_ECMA_X2N : !llvm.ptr
    %x16 = llvm.mlir.addressof @CRC16_CCITT_X2N : !llvm.ptr
    %p64 = arith.constant 4823603603198064275 : i64
    %p16 = arith.constant 4129 : i64
    %s64 = arith.constant 81985529216486895 : i64
    %s16 = arith.constant 65535 : i64
    %r = scf.for %v = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %is64 = arith.cmpi eq, %v, %c0 : i64
      %w = arith.select %is64, %c64, %c16 : i64
      %x2n = arith.select %is64, %x64, %x16 : !llvm.ptr
      %poly = arith.select %is64, %p64, %p16 : i64
      %start = arith.select %is64, %s64, %s16 : i64
      %whole = func.call @seq(%w, %start, %buf, %n) : (i64, i64, !llvm.ptr, i64) -> i64
      %a = scf.for %k = %c0 to %c7 step %c1 iter_args(%ac = %acc) -> (i64) : i64 {
        %q = llvm.getelementptr %sp[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<7 x i64>
        %s = llvm.load %q : !llvm.ptr -> i64
        %bp = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lb = arith.subi %n, %s : i64
        %ra = func.call @seq(%w, %start, %buf, %s) : (i64, i64, !llvm.ptr, i64) -> i64
        %rb = func.call @seq(%w, %c0, %bp, %lb) : (i64, i64, !llvm.ptr, i64) -> i64
        %cab = func.call @crc_msb_combine(%x2n, %poly, %w, %ra, %rb, %lb) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %v7 = arith.muli %v, %c7 : i64
        %kc = arith.addi %v7, %k : i64
        %code = arith.addi %kc, %c1 : i64
        %e = func.call @t_expect_eq(%ac, %cab, %whole, %code) : (i64, i64, i64, i64) -> i64
        scf.yield %e : i64
      }
      scf.yield %a : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_crcmsb_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %min = layout.constant @CRC_MSB_PAR_MIN
    %top = arith.constant 3145741 : i64 // 3 MiB + 13
    %buf = func.call @alloc(%top) : (i64) -> !llvm.ptr
    %seed = arith.constant 3935559000370003845 : i64
    func.call @t_fill_bytes(%buf, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %lens = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %l0 = arith.subi %min, %c1 : i64
    %l2 = arith.addi %min, %c1 : i64
    %l3 = arith.constant 2097159 : i64 // 2 MiB + 7
    llvm.store %l0, %lens : i64, !llvm.ptr
    %q1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %min, %q1 : i64, !llvm.ptr
    %q2 = llvm.getelementptr %lens[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %l2, %q2 : i64, !llvm.ptr
    %q3 = llvm.getelementptr %lens[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %l3, %q3 : i64, !llvm.ptr
    %q4 = llvm.getelementptr %lens[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %top, %q4 : i64, !llvm.ptr
    %start = arith.constant -81985529216486896 : i64
    %ffff = arith.constant 65535 : i64
    %r = scf.for %k = %c0 to %c5 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %lp : !llvm.ptr -> i64
      %k4 = arith.muli %k, %c4 : i64
      %code = arith.addi %k4, %c1 : i64
      %want64 = func.call @crc64_seq(%start, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
      %got64 = func.call @crc64(%start, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
      %a1 = func.call @t_expect_eq(%acc, %got64, %want64, %code) : (i64, i64, i64, i64) -> i64
      %p64 = func.call @par(%c64, %start, %buf, %n, %c3) : (i64, i64, !llvm.ptr, i64, i64) -> i64
      %code2 = arith.addi %code, %c1 : i64
      %a2 = func.call @t_expect_eq(%a1, %p64, %want64, %code2) : (i64, i64, i64, i64) -> i64
      %want16 = func.call @crc16_ccitt_raw(%ffff, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
      %got16 = func.call @crc16_ccitt(%buf, %n) : (!llvm.ptr, i64) -> i64
      %code3 = arith.addi %code2, %c1 : i64
      %a3 = func.call @t_expect_eq(%a2, %got16, %want16, %code3) : (i64, i64, i64, i64) -> i64
      %p16 = func.call @par(%c16, %ffff, %buf, %n, %c3) : (i64, i64, !llvm.ptr, i64, i64) -> i64
      %code4 = arith.addi %code3, %c1 : i64
      %a4 = func.call @t_expect_eq(%a3, %p16, %want16, %code4) : (i64, i64, i64, i64) -> i64
      scf.yield %a4 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Bench bodies over ctx = {buf, n}; the result goes to @sink.
  func.func private @ctx_args(%ctx: !llvm.ptr) -> (!llvm.ptr, i64) {
    %b = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    return %b, %n : !llvm.ptr, i64
  }
  func.func private @keep(%v: i64) {
    %s = llvm.mlir.addressof @sink : !llvm.ptr
    llvm.store volatile %v, %s : i64, !llvm.ptr
    return
  }
  func.func private @b64_seq(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %b, %n = func.call @ctx_args(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %v = func.call @crc64_seq(%c0, %b, %n) : (i64, !llvm.ptr, i64) -> i64
    func.call @keep(%v) : (i64) -> ()
    return
  }
  func.func private @b64_par4(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %b, %n = func.call @ctx_args(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %v = func.call @par(%c64, %c0, %b, %n, %c4) : (i64, i64, !llvm.ptr, i64, i64) -> i64
    func.call @keep(%v) : (i64) -> ()
    return
  }
  func.func private @b64_entry(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %b, %n = func.call @ctx_args(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %v = func.call @crc64(%c0, %b, %n) : (i64, !llvm.ptr, i64) -> i64
    func.call @keep(%v) : (i64) -> ()
    return
  }
  func.func private @b16_seq(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %b, %n = func.call @ctx_args(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %v = func.call @crc16_ccitt_raw(%c0, %b, %n) : (i64, !llvm.ptr, i64) -> i64
    func.call @keep(%v) : (i64) -> ()
    return
  }
  func.func private @b16_par4(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %b, %n = func.call @ctx_args(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %v = func.call @par(%c16, %c0, %b, %n, %c4) : (i64, i64, !llvm.ptr, i64, i64) -> i64
    func.call @keep(%v) : (i64) -> ()
    return
  }

  func.func @test_crcmsb_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %lo = arith.constant 16384 : i64
    %top = arith.constant 8388608 : i64
    %seed = arith.constant 2862933555777941757 : i64
    %buf = func.call @alloc(%top) : (i64) -> !llvm.ptr
    func.call @t_fill_bytes(%buf, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %buf, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %f64s = work.fn_addr @b64_seq
    %f64p = work.fn_addr @b64_par4
    %f64e = work.fn_addr @b64_entry
    %f16s = work.fn_addr @b16_seq
    %f16p = work.fn_addr @b16_par4
    %n64 = llvm.mlir.addressof @n_c64 : !llvm.ptr
    %n16 = llvm.mlir.addressof @n_c16 : !llvm.ptr
    %n64e = llvm.mlir.addressof @n_c64e : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_ns(%f64s, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%f64p, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%n64, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_ns(%f16s, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = func.call @t_best3_ns(%f16p, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%n16, %n, %t3, %t4) : (!llvm.ptr, i64, i64, i64) -> ()
      %t5 = func.call @t_best3_serial_ns(%f64s, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t6 = func.call @t_best3_ns(%f64e, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%n64e, %n, %t5, %t6) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
