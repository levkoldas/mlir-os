// 16-bit MSB-first (non-reflected) CRCs by slicing-by-8 (Kounavis & Berry,
// "A Systematic Approach to Building High Performance Software-based CRC
// Generators", ISCC 2005, in the non-reflected form libFLAC 1.4 uses) over
// r0-gen tables of 8 x 256 u16 (table k entry b = the register after byte
// b followed by k zero bytes).
//
//   crc16_slice8(tables, crc, data, len) -> crc
//                                    raw register update (no init, no
//                                    final XOR) of any 16-bit MSB-first CRC
//                                    over its table set; FLAC's CRC-16
//                                    (media/codec/flacframe.mlir
//                                    flac_crc16, @FLAC_CRC16_T) runs on it
//   crc16_ccitt_raw(crc, data, len) -> crc
//                                    the same over @CRC16_CCITT_T
//                                    (polynomial 0x1021)
//   crc16_ccitt(data, len) -> crc    CRC-16/CCITT-FALSE (init 0xFFFF, no
//                                    final XOR; check value of "123456789"
//                                    is 0x29B1): chunks in parallel from
//                                    CRC_MSB_PAR_MIN on when CPUs are free
//                                    (crc_msb_chunks, crc_msb_parallel,
//                                    lib/crc/crcmsb)
//
// Sequential: time O(n), one 64-bit load and 8 table lookups per 8 bytes;
// space O(1) beyond the 4 KiB table.  Parallel: lib/crc/crcmsb.
module {
  llvm.mlir.global external constant @CRC16_CCITT_T() {addr_space = 0 : i32} : !llvm.array<2048 x i16>
  llvm.mlir.global external constant @CRC16_CCITT_X2N() {addr_space = 0 : i32} : !llvm.array<64 x i64>
  func.func private @crc_msb_chunks(i64) -> i64
  func.func private @crc_msb_parallel(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64

  func.func @crc16_slice8(%t: !llvm.ptr, %crc: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %nblk = arith.shrui %n, %c3 : i64
    %c16 = arith.andi %crc, %c65535 : i64
    %mid = scf.for %b = %c0 to %nblk step %c1 iter_args(%c = %c16) -> (i64) : i64 {
      %off = arith.shli %b, %c3 : i64
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w0 = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
      // Byte j of the block is bits 8j..8j+7 of the little-endian load;
      // the register's high byte meets byte 0, its low byte byte 1.
      %hi = arith.shrui %c, %c8 : i64
      %lo = arith.andi %c, %c255 : i64
      %pre = arith.shli %lo, %c8 : i64
      %cw = arith.ori %hi, %pre : i64
      %w = arith.xori %w0, %cw : i64
      %r = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %sh = arith.shli %j, %c3 : i64
        %ws = arith.shrui %w, %sh : i64
        %byte = arith.andi %ws, %c255 : i64
        %k = arith.subi %c7, %j : i64
        %ks = arith.shli %k, %c8 : i64
        %i = arith.addi %ks, %byte : i64
        %tp = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %v16 = llvm.load %tp : !llvm.ptr -> i16
        %tv = arith.extui %v16 : i16 to i64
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
      %hi = arith.shrui %c, %c8 : i64
      %x = arith.xori %hi, %b : i64
      %tp = llvm.getelementptr %t[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v16 = llvm.load %tp : !llvm.ptr -> i16
      %tv = arith.extui %v16 : i16 to i64
      %sl = arith.shli %c, %c8 : i64
      %slm = arith.andi %sl, %c65535 : i64
      %nc = arith.xori %slm, %tv : i64
      scf.yield %nc : i64
    }
    return %res : i64
  }

  func.func @crc16_ccitt_raw(%crc: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %t = llvm.mlir.addressof @CRC16_CCITT_T : !llvm.ptr
    %r = func.call @crc16_slice8(%t, %crc, %p, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @crc16_ccitt(%p: !llvm.ptr, %n: i64) -> i64 {
    %init = arith.constant 65535 : i64
    %c1 = arith.constant 1 : i64
    %t = func.call @crc_msb_chunks(%n) : (i64) -> i64
    %par = arith.cmpi ugt, %t, %c1 : i64
    %r = scf.if %par -> (i64) {
      %k = work.fn_addr @crc16_ccitt_raw
      %x2n = llvm.mlir.addressof @CRC16_CCITT_X2N : !llvm.ptr
      %poly = arith.constant 4129 : i64 // 0x1021
      %w = arith.constant 16 : i64
      %v = func.call @crc_msb_parallel(%k, %x2n, %poly, %w, %init, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      %v = func.call @crc16_ccitt_raw(%init, %p, %n) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
