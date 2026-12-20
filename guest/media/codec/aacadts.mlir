// AAC ADTS frame header (ISO/IEC 13818-7:2006, 6.2 adts_fixed_header /
// adts_variable_header; ISO/IEC 14496-3:2009, 1.6.3.4
// sampling_frequency_index table), for the `media` shell command
// (apps/cmd_media.mlir).
//
// aac_adts_parse(buf, len, info) reads the 56-bit header (needs len >= 7)
// and checks syncword 0xFFF, layer 0, sampling_frequency_index < 13 and
// aac_frame_length >= header size.  info is 6 x i64:
//   [0] profile (object type - 1)  [1] sampling_frequency_index
//   [2] sample rate in Hz          [3] channel_configuration
//   [4] aac_frame_length           [5] raw data blocks in frame (1..4)
// Returns the header size (7, or 9 with the CRC word: protection_absent 0),
// or -1.  O(56) bit reads, O(1) space.
module {
  llvm.mlir.global internal constant @aa_rates(dense<[96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]> : tensor<13xi64>) : !llvm.array<13 x i64>

  // Bit `pos` (MSB-first) of buf.
  func.func private @bit_at(%buf: !llvm.ptr, %pos: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %bi = arith.shrui %pos, %c3 : i64
    %bp = llvm.getelementptr %buf[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b8 = llvm.load %bp : !llvm.ptr -> i8
    %b = arith.extui %b8 : i8 to i64
    %lo = arith.andi %pos, %c7 : i64
    %sh = arith.subi %c7, %lo : i64
    %v = arith.shrui %b, %sh : i64
    %r = arith.andi %v, %c1 : i64
    return %r : i64
  }

  // n bits MSB-first from bit `pos` of buf[0..len); returns (value, pos + n),
  // value -1 when the field runs past len bytes.
  func.func private @field(%buf: !llvm.ptr, %len: i64, %pos: i64, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %res:3 = scf.for unsigned %i = %c0 to %n step %c1 iter_args(%acc = %c0, %p = %pos, %ok = %true) -> (i64, i64, i1) : i64 {
      %bi = arith.shrui %p, %c3 : i64
      %in = arith.cmpi ult, %bi, %len : i64
      %go = arith.andi %ok, %in : i1
      %r:2 = scf.if %go -> (i64, i64) {
        %bit = func.call @bit_at(%buf, %p) : (!llvm.ptr, i64) -> i64
        %sh = arith.shli %acc, %c1 : i64
        %na = arith.ori %sh, %bit : i64
        %np = arith.addi %p, %c1 : i64
        scf.yield %na, %np : i64, i64
      } else {
        scf.yield %acc, %p : i64, i64
      }
      scf.yield %r#0, %r#1, %go : i64, i64, i1
    }
    %v = arith.select %res#2, %res#0, %m1 : i64
    return %v, %res#1 : i64, i64
  }

  func.func @aac_adts_parse(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %sync_want = arith.constant 4095 : i64
    %m1 = arith.constant -1 : i64
    %big = arith.cmpi uge, %len, %c7 : i64
    %r = scf.if %big -> (i64) {
      %sync, %p1 = func.call @field(%buf, %len, %c0, %c12) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %id, %p2 = func.call @field(%buf, %len, %p1, %c1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %layer, %p3 = func.call @field(%buf, %len, %p2, %c2) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %noprot, %p4 = func.call @field(%buf, %len, %p3, %c1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %profile, %p5 = func.call @field(%buf, %len, %p4, %c2) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %sfi, %p6 = func.call @field(%buf, %len, %p5, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %priv, %p7 = func.call @field(%buf, %len, %p6, %c1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %chcfg, %p8 = func.call @field(%buf, %len, %p7, %c3) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      // original_copy, home, copyright_identification_bit/_start: 4 bits.
      %flags, %p9 = func.call @field(%buf, %len, %p8, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %flen, %p10 = func.call @field(%buf, %len, %p9, %c13) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %fullness, %p11 = func.call @field(%buf, %len, %p10, %c11) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %blocks, %p12 = func.call @field(%buf, %len, %p11, %c2) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %sync_ok = arith.cmpi eq, %sync, %sync_want : i64
      %layer_ok = arith.cmpi eq, %layer, %c0 : i64
      %sfi_ok = arith.cmpi ult, %sfi, %c13 : i64
      %crc = arith.cmpi ne, %noprot, %c0 : i64
      %hdr = arith.select %crc, %c7, %c9 : i64
      %len_ok = arith.cmpi uge, %flen, %hdr : i64
      %a = arith.andi %sync_ok, %layer_ok : i1
      %b = arith.andi %a, %sfi_ok : i1
      %ok = arith.andi %b, %len_ok : i1
      %rr = scf.if %ok -> (i64) {
        %rates = llvm.mlir.addressof @aa_rates : !llvm.ptr
        %rp = llvm.getelementptr %rates[%c0, %sfi] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<13 x i64>
        %rate = llvm.load %rp : !llvm.ptr -> i64
        %nblk = arith.addi %blocks, %c1 : i64
        %i0 = llvm.getelementptr %info[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %profile, %i0 : i64, !llvm.ptr
        %i1 = llvm.getelementptr %info[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %sfi, %i1 : i64, !llvm.ptr
        %i2 = llvm.getelementptr %info[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %rate, %i2 : i64, !llvm.ptr
        %i3 = llvm.getelementptr %info[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %chcfg, %i3 : i64, !llvm.ptr
        %i4 = llvm.getelementptr %info[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %flen, %i4 : i64, !llvm.ptr
        %i5 = llvm.getelementptr %info[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %nblk, %i5 : i64, !llvm.ptr
        scf.yield %hdr : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }
}
