// MPEG-2 transport stream packets (ISO/IEC 13818-1 section 2.4.3): the
// 4-byte packet header and the adaptation field's program clock reference.
//
// mpegts_parse(pkt, len, out[4]) -> 4 | -1
//   Needs a full 188-byte packet starting with sync byte 0x47 and an
//   adaptation_field_control other than the reserved 0.  Stores
//   out = {PID, payload_unit_start_indicator, adaptation_field_control,
//          continuity_counter}.
// mpegts_parse_adaptation(pkt, len, out[3]) -> 3 | -1
//   Needs a full packet with an adaptation field (control 2 or 3) of length
//   >= 7 that fits in the packet.  Stores out = {adaptation flags,
//   PCR base (33 bits), PCR extension (9 bits)}; the PCR fields are 0 when
//   PCR_flag (0x10) is clear.
// Both are fixed-offset field extraction: O(1) time and space.
module {
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64

  func.func @mpegts_parse(%pkt: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c31 = arith.constant 31 : i64
    %c64 = arith.constant 64 : i64
    %c188 = arith.constant 188 : i64
    %cm1 = arith.constant -1 : i64
    %sync = arith.constant 71 : i8
    %full = arith.cmpi uge, %len, %c188 : i64
    %r = scf.if %full -> (i64) {
      %b0 = llvm.load %pkt : !llvm.ptr -> i8
      %synced = arith.cmpi eq, %b0, %sync : i8
      %r1 = scf.if %synced -> (i64) {
        %p1 = llvm.getelementptr %pkt[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p2 = llvm.getelementptr %pkt[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p3 = llvm.getelementptr %pkt[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v1 = llvm.load %p1 : !llvm.ptr -> i8
        %v2 = llvm.load %p2 : !llvm.ptr -> i8
        %v3 = llvm.load %p3 : !llvm.ptr -> i8
        %b1 = arith.extui %v1 : i8 to i64
        %b2 = arith.extui %v2 : i8 to i64
        %b3 = arith.extui %v3 : i8 to i64
        %pid_hi = arith.andi %b1, %c31 : i64
        %pid_sh = arith.shli %pid_hi, %c8 : i64
        %pid = arith.ori %pid_sh, %b2 : i64
        %pusi_bit = arith.andi %b1, %c64 : i64
        %pusi = arith.shrui %pusi_bit, %c6 : i64
        %afc_sh = arith.shrui %b3, %c4 : i64
        %afc = arith.andi %afc_sh, %c3 : i64
        %cc = arith.andi %b3, %c15 : i64
        %valid = arith.cmpi ne, %afc, %c0 : i64
        %r2 = scf.if %valid -> (i64) {
          %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %pid, %out : i64, !llvm.ptr
          llvm.store %pusi, %o1 : i64, !llvm.ptr
          llvm.store %afc, %o2 : i64, !llvm.ptr
          llvm.store %cc, %o3 : i64, !llvm.ptr
          scf.yield %c4 : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @mpegts_parse_adaptation(%pkt: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c188 = arith.constant 188 : i64
    %c511 = arith.constant 511 : i64
    %cm1 = arith.constant -1 : i64
    %sync = arith.constant 71 : i8
    %full = arith.cmpi uge, %len, %c188 : i64
    %r = scf.if %full -> (i64) {
      %b0 = llvm.load %pkt : !llvm.ptr -> i8
      %synced = arith.cmpi eq, %b0, %sync : i8
      %r1 = scf.if %synced -> (i64) {
        %p3 = llvm.getelementptr %pkt[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v3 = llvm.load %p3 : !llvm.ptr -> i8
        %b3 = arith.extui %v3 : i8 to i64
        %afc_sh = arith.shrui %b3, %c4 : i64
        %afc = arith.andi %afc_sh, %c3 : i64
        %has_af = arith.cmpi uge, %afc, %c2 : i64
        %r2 = scf.if %has_af -> (i64) {
          %p4 = llvm.getelementptr %pkt[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v4 = llvm.load %p4 : !llvm.ptr -> i8
          %alen = arith.extui %v4 : i8 to i64
          %long = arith.cmpi uge, %alen, %c7 : i64
          %end = arith.addi %alen, %c5 : i64
          %fits = arith.cmpi ule, %end, %c188 : i64
          %ok = arith.andi %long, %fits : i1
          %r3 = scf.if %ok -> (i64) {
            %p5 = llvm.getelementptr %pkt[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %v5 = llvm.load %p5 : !llvm.ptr -> i8
            %flags = arith.extui %v5 : i8 to i64
            %pcr_bit = arith.andi %flags, %c16 : i64
            %has_pcr = arith.cmpi ne, %pcr_bit, %c0 : i64
            %base, %ext = scf.if %has_pcr -> (i64, i64) {
              // 48-bit field: 33-bit base, 6 reserved bits, 9-bit extension.
              %pcr = llvm.getelementptr %pkt[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %pcr_lo = llvm.getelementptr %pkt[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %hi = func.call @be16_ld(%pcr) : (!llvm.ptr) -> i64
              %lo = func.call @be32_ld(%pcr_lo) : (!llvm.ptr) -> i64
              %hi_sh = arith.shli %hi, %c32 : i64
              %v = arith.ori %hi_sh, %lo : i64
              %b = arith.shrui %v, %c15 : i64
              %e = arith.andi %v, %c511 : i64
              scf.yield %b, %e : i64, i64
            } else {
              scf.yield %c0, %c0 : i64, i64
            }
            %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %flags, %out : i64, !llvm.ptr
            llvm.store %base, %o1 : i64, !llvm.ptr
            llvm.store %ext, %o2 : i64, !llvm.ptr
            scf.yield %c3 : i64
          } else {
            scf.yield %cm1 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
