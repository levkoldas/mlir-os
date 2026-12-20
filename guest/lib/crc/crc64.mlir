// CRC-64/ECMA-182 (polynomial 0x42F0E1EBA9EA3693, MSB-first; with init 0
// and no final XOR the check value of "123456789" is 0x6C40DF5F0B497347,
// CRC-64/WE with init and final XOR all ones 0x62EC59E3F1A4F00A) by
// slicing-by-8 (Kounavis & Berry, ISCC 2005, non-reflected form) over the
// r0-gen tables @CRC64_ECMA_T (8 x 256 u64, table k entry b = the register
// after byte b followed by k zero bytes).
//
//   crc64_seq(reg, data, len) -> reg raw register update on the calling CPU
//   crc64(reg, data, len) -> reg     the same; chunks in parallel from
//                                    CRC_MSB_PAR_MIN on when CPUs are free
//                                    (crc_msb_chunks, crc_msb_parallel,
//                                    lib/crc/crcmsb)
//   crc64_ones(data, len) -> crc     CRC-64/WE: ~crc64(~0, data, len)
//
// Sequential: time O(n), one 64-bit load, a byte swap and 8 table lookups
// per 8 bytes; space O(1) beyond the 16 KiB table.  Parallel:
// lib/crc/crcmsb.
module {
  llvm.mlir.global external constant @CRC64_ECMA_T() {addr_space = 0 : i32} : !llvm.array<2048 x i64>
  llvm.mlir.global external constant @CRC64_ECMA_X2N() {addr_space = 0 : i32} : !llvm.array<64 x i64>
  func.func private @crc_msb_chunks(i64) -> i64
  func.func private @crc_msb_parallel(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64

  func.func @crc64_seq(%reg: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %t = llvm.mlir.addressof @CRC64_ECMA_T : !llvm.ptr
    %nblk = arith.shrui %n, %c3 : i64
    %mid = scf.for %b = %c0 to %nblk step %c1 iter_args(%c = %reg) -> (i64) : i64 {
      %off = arith.shli %b, %c3 : i64
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %le = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
      // The first byte becomes the top byte, which meets table 7.
      %be = llvm.intr.bswap(%le) : (i64) -> i64
      %x = arith.xori %c, %be : i64
      %r = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %sh = arith.shli %j, %c3 : i64
        %xs = arith.shrui %x, %sh : i64
        %byte = arith.andi %xs, %c255 : i64
        %js = arith.shli %j, %c8 : i64
        %i = arith.addi %js, %byte : i64
        %tp = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tv = llvm.load %tp : !llvm.ptr -> i64
        %a = arith.xori %acc, %tv : i64
        scf.yield %a : i64
      }
      scf.yield %r : i64
    }
    %done = arith.shli %nblk, %c3 : i64
    %res = scf.for %i = %done to %n step %c1 iter_args(%c = %mid) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %q : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %top = arith.shrui %c, %c56 : i64
      %x = arith.xori %top, %b : i64
      %tp = llvm.getelementptr %t[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %tv = llvm.load %tp : !llvm.ptr -> i64
      %sl = arith.shli %c, %c8 : i64
      %nc = arith.xori %sl, %tv : i64
      scf.yield %nc : i64
    }
    return %res : i64
  }

  func.func @crc64(%reg: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %t = func.call @crc_msb_chunks(%n) : (i64) -> i64
    %par = arith.cmpi ugt, %t, %c1 : i64
    %r = scf.if %par -> (i64) {
      %k = work.fn_addr @crc64_seq
      %x2n = llvm.mlir.addressof @CRC64_ECMA_X2N : !llvm.ptr
      %poly = arith.constant 4823603603198064275 : i64 // 0x42F0E1EBA9EA3693
      %w = arith.constant 64 : i64
      %v = func.call @crc_msb_parallel(%k, %x2n, %poly, %w, %reg, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      %v = func.call @crc64_seq(%reg, %p, %n) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @crc64_ones(%p: !llvm.ptr, %n: i64) -> i64 {
    %ones = arith.constant -1 : i64
    %r = func.call @crc64(%ones, %p, %n) : (i64, !llvm.ptr, i64) -> i64
    %f = arith.xori %r, %ones : i64
    return %f : i64
  }
}
