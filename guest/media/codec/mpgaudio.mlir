// MPEG-1 Layer III audio frame header (ISO/IEC 11172-3 section 2.4.2.3).
//
// mpgaudio_parse(buf, len, out[4]) -> 4 | -1
//   Needs len >= 4, the 11-bit frame sync, version MPEG-1 and layer III, and
//   a bitrate index and sampling-frequency index that are neither "free",
//   "bad" (index 15) nor reserved.  Stores
//   out = {bitrate in bit/s, sample rate in Hz, channels (1 for single
//          channel mode, else 2), frame length = 144 * bitrate / rate +
//          padding bytes}.
// Algorithm: fixed-offset bit-field extraction and two table lookups; O(1).
module {
  // Layer III bitrates by index; 0 marks free format (0) and bad (15).
  llvm.mlir.global internal constant @mpg_br(dense<[0, 32000, 40000, 48000, 56000, 64000, 80000, 96000, 112000, 128000, 160000, 192000, 224000, 256000, 320000, 0]> : tensor<16xi64>) : !llvm.array<16 x i64>
  // MPEG-1 sampling frequencies; 0 marks the reserved index 3.
  llvm.mlir.global internal constant @mpg_sr(dense<[44100, 48000, 32000, 0]> : tensor<4xi64>) : !llvm.array<4 x i64>

  func.func @mpgaudio_parse(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c144 = arith.constant 144 : i64
    %c224 = arith.constant 224 : i64
    %cm1 = arith.constant -1 : i64
    %ff = arith.constant -1 : i8
    %has_hdr = arith.cmpi uge, %len, %c4 : i64
    %r = scf.if %has_hdr -> (i64) {
      %p1 = llvm.getelementptr %buf[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v0 = llvm.load %buf : !llvm.ptr -> i8
      %v1 = llvm.load %p1 : !llvm.ptr -> i8
      %sync0 = arith.cmpi eq, %v0, %ff : i8
      %b1 = arith.extui %v1 : i8 to i64
      %sync_bits = arith.andi %b1, %c224 : i64
      %sync1 = arith.cmpi eq, %sync_bits, %c224 : i64
      %synced = arith.andi %sync0, %sync1 : i1
      %r1 = scf.if %synced -> (i64) {
        %ver_sh = arith.shrui %b1, %c3 : i64
        %ver = arith.andi %ver_sh, %c3 : i64
        %lay_sh = arith.shrui %b1, %c1 : i64
        %layer = arith.andi %lay_sh, %c3 : i64
        %mpeg1 = arith.cmpi eq, %ver, %c3 : i64
        %layer3 = arith.cmpi eq, %layer, %c1 : i64
        %kind_ok = arith.andi %mpeg1, %layer3 : i1
        %r2 = scf.if %kind_ok -> (i64) {
          %p2 = llvm.getelementptr %buf[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %p3 = llvm.getelementptr %buf[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v2 = llvm.load %p2 : !llvm.ptr -> i8
          %v3 = llvm.load %p3 : !llvm.ptr -> i8
          %b2 = arith.extui %v2 : i8 to i64
          %b3 = arith.extui %v3 : i8 to i64
          %bri = arith.shrui %b2, %c4 : i64
          %sri_sh = arith.shrui %b2, %c2 : i64
          %sri = arith.andi %sri_sh, %c3 : i64
          %pad_sh = arith.shrui %b2, %c1 : i64
          %pad = arith.andi %pad_sh, %c1 : i64
          %mode = arith.shrui %b3, %c6 : i64
          %brt = llvm.mlir.addressof @mpg_br : !llvm.ptr
          %srt = llvm.mlir.addressof @mpg_sr : !llvm.ptr
          %pbr = llvm.getelementptr %brt[%bri] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %psr = llvm.getelementptr %srt[%sri] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %br = llvm.load %pbr : !llvm.ptr -> i64
          %sr = llvm.load %psr : !llvm.ptr -> i64
          %br_ok = arith.cmpi ne, %br, %c0 : i64
          %sr_ok = arith.cmpi ne, %sr, %c0 : i64
          %rates_ok = arith.andi %br_ok, %sr_ok : i1
          %r3 = scf.if %rates_ok -> (i64) {
            %mono = arith.cmpi eq, %mode, %c3 : i64
            %ch = arith.select %mono, %c1, %c2 : i64
            %bits = arith.muli %br, %c144 : i64
            %bytes = arith.divui %bits, %sr : i64
            %flen = arith.addi %bytes, %pad : i64
            %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %br, %out : i64, !llvm.ptr
            llvm.store %sr, %o1 : i64, !llvm.ptr
            llvm.store %ch, %o2 : i64, !llvm.ptr
            llvm.store %flen, %o3 : i64, !llvm.ptr
            scf.yield %c4 : i64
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
