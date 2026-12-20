// FLAC frames (RFC 9639 sections 9-9.3): frame header with CRC-8, the
// CONSTANT / VERBATIM / FIXED / LPC subframes with wasted bits, partitioned
// Rice and Rice2 residuals with escape partitions, stereo decorrelation and
// the frame footer CRC-16; plus the two CRCs, shared with the encoder
// (media/codec/flacenc.mlir).
//
//   flac_crc8(p, n) -> crc              CRC-8, polynomial x^8+x^2+x+1, init 0
//   flac_crc16(crc, p, n) -> crc        CRC-16, polynomial 0x8005, init 0
//                                       (crc = 0 starts, a result continues)
//   flac_frame_header(buf, len, si_rate, si_bps, hdr) -> header bytes | -errno
//   flac_parse_frame(buf, len, info) -> 5 | -1   (media inspector summary)
//   flac_frame_decode(buf, len, si_rate, si_bps, si_ch, out, stride, hdr)
//                                       -> frame bytes | -errno
//
// flac_frame_header decodes every header field: the 15-bit sync code with
// the reserved bit clear, blocking strategy, block size codes 1-15 (codes 6
// and 7 read an 8- or 16-bit size - 1 after the coded number), sample rate
// codes 0-14 (0 takes si_rate; 12-14 read kHz / Hz / tens of Hz), channel
// assignments 0-10, sample size codes 0 (si_bps), 1, 2, 4, 5, 6 and 7
// (8/12/16/20/24/32 bits), the UTF-8-style coded frame or sample number
// (1-7 bytes, up to 36 bits; a first byte of 0xFF or 10xxxxxx is
// malformed) and the CRC-8 of all preceding header bytes.
// hdr is 7 x i64: [0] blocking strategy (0 fixed, 1 variable) [1] block size
// [2] sample rate [3] channels [4] bits per sample [5] coded number
// [6] channel assignment.  Malformed, reserved or truncated headers and a
// CRC-8 mismatch return -EBADMSG (-74).  flac_parse_frame is the same
// decode reported as info = hdr[0..5) (rate / bits 0 when they come from
// STREAMINFO), returning 5 or -1.
//
// flac_frame_decode decodes one whole frame into channel c's samples at
// out[c * stride + i] (i64 each, c < si_ch, i < block size <= stride), at
// the stream's bit depth, after undoing left/side, side/right or mid/side coding (the
// side channel is decoded with one extra bit).  It checks every subframe
// field (zero padding bit, reserved types, predictor order <= block size,
// precision 1-15, non-negative shift, partition order dividing the block
// with the first partition holding at least the predictor order, wasted
// bits below the sample size, reads inside the frame), the byte-aligned
// footer and its CRC-16 over the whole frame; any failure, a block size
// above stride, or a channel count or bit depth other than the stream's
// (si_ch, si_bps: checked before any sample is written, so out needs only
// si_ch * stride words) returns -EBADMSG.  Bits per sample up to 32 (33 for a side
// channel): every sample and prediction is i64.
//
// Bit reads use a 64-bit window: the 8 bytes at bit position bp >> 3,
// byte-swapped and shifted left by bp & 7, hold at least 57 valid bits
// (bytes past the buffer read as zero, and a read that ends past the frame
// fails the CRC/length check).  A Rice code word whose unary prefix, stop
// bit and k low bits fit the window costs one count-leading-zeros and two
// shifts; longer prefixes take the counting loop.  LPC and FIXED restoration
// run in place: residuals are stored first and each sample adds the
// prediction from the already restored ones, s[i] += (sum_j c[j]
// s[i-1-j]) >> shift.
//
// CRC-16 runs the shared 16-bit slicing-by-8 kernel (lib/crc/crc16.mlir
// crc16_slice8) over the r0-gen tables @FLAC_CRC16_T, CRC-8 a byte
// table.  Time: O(n) for the CRCs, O(block size x (predictor
// order + 1)) per subframe; space O(1) beyond the caller's sample buffer.
module {
  llvm.mlir.global external constant @FLAC_CRC16_T() {addr_space = 0 : i32} : !llvm.array<2048 x i16>
  func.func private @crc16_slice8(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @flac_crc8_t(dense<[0, 7, 14, 9, 28, 27, 18, 21, 56, 63, 54, 49, 36, 35, 42, 45, 112, 119, 126, 121, 108, 107, 98, 101, 72, 79, 70, 65, 84, 83, 90, 93, -32, -25, -18, -23, -4, -5, -14, -11, -40, -33, -42, -47, -60, -61, -54, -51, -112, -105, -98, -103, -116, -117, -126, -123, -88, -81, -90, -95, -76, -77, -70, -67, -57, -64, -55, -50, -37, -36, -43, -46, -1, -8, -15, -10, -29, -28, -19, -22, -73, -80, -71, -66, -85, -84, -91, -94, -113, -120, -127, -122, -109, -108, -99, -102, 39, 32, 41, 46, 59, 60, 53, 50, 31, 24, 17, 22, 3, 4, 13, 10, 87, 80, 89, 94, 75, 76, 69, 66, 111, 104, 97, 102, 115, 116, 125, 122, -119, -114, -121, -128, -107, -110, -101, -100, -79, -74, -65, -72, -83, -86, -93, -92, -7, -2, -9, -16, -27, -30, -21, -20, -63, -58, -49, -56, -35, -38, -45, -44, 105, 110, 103, 96, 117, 114, 123, 124, 81, 86, 95, 88, 77, 74, 67, 68, 25, 30, 23, 16, 5, 2, 11, 12, 33, 38, 47, 40, 61, 58, 51, 52, 78, 73, 64, 71, 82, 85, 92, 91, 118, 113, 120, 127, 106, 109, 100, 99, 62, 57, 48, 55, 34, 37, 44, 43, 6, 1, 8, 15, 26, 29, 20, 19, -82, -87, -96, -89, -78, -75, -68, -69, -106, -111, -104, -97, -118, -115, -124, -125, -34, -39, -48, -41, -62, -59, -52, -53, -26, -31, -24, -17, -6, -3, -12, -13]> : tensor<256xi8>) : !llvm.array<256 x i8>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.mlir.global internal constant @ff_block(dense<[0, 192, 576, 1152, 2304, 4608, 0, 0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]> : tensor<16xi64>) : !llvm.array<16 x i64>
  llvm.mlir.global internal constant @ff_rate(dense<[0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000, 0, 0, 0, -1]> : tensor<16xi64>) : !llvm.array<16 x i64>
  llvm.mlir.global internal constant @ff_bits(dense<[0, 8, 12, -1, 16, 20, 24, 32]> : tensor<8xi64>) : !llvm.array<8 x i64>
  // FIXED predictor coefficients for orders 0-4 (RFC 9639 section 9.2.5),
  // four per order.
  llvm.mlir.global internal constant @ff_fixed(dense<[0, 0, 0, 0, 1, 0, 0, 0, 2, -1, 0, 0, 3, -3, 1, 0, 4, -6, 4, -1]> : tensor<20xi64>) : !llvm.array<20 x i64>

  // Byte at p + off as an unsigned value; 0 at or past len.
  func.func private @byte_at(%p: !llvm.ptr, %len: i64, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %in = arith.cmpi ult, %off, %len : i64
    %r = scf.if %in -> (i64) {
      %bp = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func private @tab(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @flac_crc8(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %t = llvm.mlir.addressof @flac_crc8_t : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%c = %c0) -> (i64) : i64 {
      %bp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %x = arith.xori %c, %b : i64
      %tp = llvm.getelementptr %t[%c0, %x] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<256 x i8>
      %v8 = llvm.load %tp : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @flac_crc16(%crc: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %t = llvm.mlir.addressof @FLAC_CRC16_T : !llvm.ptr
    %r = func.call @crc16_slice8(%t, %crc, %p, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @flac_frame_header(%buf: !llvm.ptr, %len: i64, %si_rate: i64, %si_bps: i64, %hdr: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c56 = arith.constant 56 : i64
    %c63 = arith.constant 63 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c248 = arith.constant 248 : i64
    %c254 = arith.constant 254 : i64
    %c255 = arith.constant 255 : i64
    %c1000 = arith.constant 1000 : i64
    %ebadmsg = arith.constant -74 : i64
    %b0 = func.call @byte_at(%buf, %len, %c0) : (!llvm.ptr, i64, i64) -> i64
    %b1 = func.call @byte_at(%buf, %len, %c1) : (!llvm.ptr, i64, i64) -> i64
    %b2 = func.call @byte_at(%buf, %len, %c2) : (!llvm.ptr, i64, i64) -> i64
    %b3 = func.call @byte_at(%buf, %len, %c3) : (!llvm.ptr, i64, i64) -> i64
    %b4 = func.call @byte_at(%buf, %len, %c4) : (!llvm.ptr, i64, i64) -> i64
    %s0 = arith.cmpi eq, %b0, %c255 : i64
    %s1m = arith.andi %b1, %c254 : i64
    %s1 = arith.cmpi eq, %s1m, %c248 : i64
    %blocking = arith.andi %b1, %c1 : i64
    %bcode = arith.shrui %b2, %c4 : i64
    %rcode = arith.andi %b2, %c15 : i64
    %assign = arith.shrui %b3, %c4 : i64
    %dm = arith.shrui %b3, %c1 : i64
    %dcode = arith.andi %dm, %c7 : i64
    %resv = arith.andi %b3, %c1 : i64
    // Coded number: k leading one bits give a k-byte sequence (k = 0: one
    // byte), 10xxxxxx continuation bytes.
    %nb4 = arith.xori %b4, %c255 : i64
    %top = arith.shli %nb4, %c56 : i64
    %ones = math.ctlz %top : i64
    %bt = llvm.mlir.addressof @ff_block : !llvm.ptr
    %rt = llvm.mlir.addressof @ff_rate : !llvm.ptr
    %dt = llvm.mlir.addressof @ff_bits : !llvm.ptr
    %block0 = func.call @tab(%bt, %bcode) : (!llvm.ptr, i64) -> i64
    %rate0 = func.call @tab(%rt, %rcode) : (!llvm.ptr, i64) -> i64
    %bits0 = func.call @tab(%dt, %dcode) : (!llvm.ptr, i64) -> i64
    %v0 = arith.andi %s0, %s1 : i1
    %rz = arith.cmpi eq, %resv, %c0 : i64
    %v1 = arith.andi %v0, %rz : i1
    %aok = arith.cmpi ule, %assign, %c10 : i64
    %v2 = arith.andi %v1, %aok : i1
    %bnz = arith.cmpi ne, %bcode, %c0 : i64
    %v3 = arith.andi %v2, %bnz : i1
    %rok = arith.cmpi ne, %rcode, %c15 : i64
    %v4 = arith.andi %v3, %rok : i1
    %dok = arith.cmpi ne, %dcode, %c3 : i64
    %v5 = arith.andi %v4, %dok : i1
    // 0 (one byte) or 2..7 leading ones; b4 = 0xFF gives ones = 64.
    %one1 = arith.cmpi ne, %ones, %c1 : i64
    %one8 = arith.cmpi ule, %ones, %c7 : i64
    %oneok = arith.andi %one1, %one8 : i1
    %v6 = arith.andi %v5, %oneok : i1
    // Sequence length and the value bits of its first byte.
    %ones7 = arith.minui %ones, %c7 : i64
    %single = arith.cmpi eq, %ones7, %c0 : i64
    %nbytes = arith.select %single, %c1, %ones7 : i64
    %fm = arith.shrui %c127, %ones7 : i64
    %first = arith.andi %b4, %fm : i64
    %num:2 = scf.for %j = %c1 to %nbytes step %c1 iter_args(%v = %first, %ok = %v6) -> (i64, i1) : i64 {
      %o = arith.addi %c4, %j : i64
      %cb = func.call @byte_at(%buf, %len, %o) : (!llvm.ptr, i64, i64) -> i64
      %tag = arith.andi %cb, %c192 : i64
      %cont = arith.cmpi eq, %tag, %c128 : i64
      %vs = arith.shli %v, %c6 : i64
      %low = arith.andi %cb, %c63 : i64
      %nv = arith.ori %vs, %low : i64
      %nok = arith.andi %ok, %cont : i1
      scf.yield %nv, %nok : i64, i1
    }
    %p0 = arith.addi %c4, %nbytes : i64
    // Block size after the number: code 6 one byte, code 7 two bytes.
    %bs6 = arith.cmpi eq, %bcode, %c6 : i64
    %bs7 = arith.cmpi eq, %bcode, %c7 : i64
    %e0 = func.call @byte_at(%buf, %len, %p0) : (!llvm.ptr, i64, i64) -> i64
    %p0a = arith.addi %p0, %c1 : i64
    %e1 = func.call @byte_at(%buf, %len, %p0a) : (!llvm.ptr, i64, i64) -> i64
    %e0s = arith.shli %e0, %c8 : i64
    %e01 = arith.ori %e0s, %e1 : i64
    %bs6v = arith.addi %e0, %c1 : i64
    %bs7v = arith.addi %e01, %c1 : i64
    %block1 = arith.select %bs6, %bs6v, %block0 : i64
    %block = arith.select %bs7, %bs7v, %block1 : i64
    %padd1 = arith.select %bs6, %c1, %c0 : i64
    %padd = arith.select %bs7, %c2, %padd1 : i64
    %p1 = arith.addi %p0, %padd : i64
    // Sample rate: code 12 one byte in kHz, 13 two bytes in Hz, 14 two
    // bytes in tens of Hz; 0 from STREAMINFO.
    %r0 = func.call @byte_at(%buf, %len, %p1) : (!llvm.ptr, i64, i64) -> i64
    %p1a = arith.addi %p1, %c1 : i64
    %r1 = func.call @byte_at(%buf, %len, %p1a) : (!llvm.ptr, i64, i64) -> i64
    %r0s = arith.shli %r0, %c8 : i64
    %r01 = arith.ori %r0s, %r1 : i64
    %is12 = arith.cmpi eq, %rcode, %c12 : i64
    %is13 = arith.cmpi eq, %rcode, %c13 : i64
    %is14 = arith.cmpi eq, %rcode, %c14 : i64
    %isr0 = arith.cmpi eq, %rcode, %c0 : i64
    %khz = arith.muli %r0, %c1000 : i64
    %tens = arith.muli %r01, %c10 : i64
    %rate1 = arith.select %is12, %khz, %rate0 : i64
    %rate2 = arith.select %is13, %r01, %rate1 : i64
    %rate3 = arith.select %is14, %tens, %rate2 : i64
    %rate = arith.select %isr0, %si_rate, %rate3 : i64
    %radd1 = arith.select %is12, %c1, %c0 : i64
    %two = arith.ori %is13, %is14 : i1
    %radd = arith.select %two, %c2, %radd1 : i64
    %p2 = arith.addi %p1, %radd : i64
    %isb0 = arith.cmpi eq, %dcode, %c0 : i64
    %bits = arith.select %isb0, %si_bps, %bits0 : i64
    // CRC-8 of every byte before it.
    %p3 = arith.addi %p2, %c1 : i64
    %fits = arith.cmpi ule, %p3, %len : i64
    %ok1 = arith.andi %num#1, %fits : i1
    %r = scf.if %ok1 -> (i64) {
      %crc = func.call @flac_crc8(%buf, %p2) : (!llvm.ptr, i64) -> i64
      %want = func.call @byte_at(%buf, %len, %p2) : (!llvm.ptr, i64, i64) -> i64
      %cok = arith.cmpi eq, %crc, %want : i64
      %rr = scf.if %cok -> (i64) {
        %indep = arith.cmpi ult, %assign, %c8 : i64
        %an = arith.addi %assign, %c1 : i64
        %chans = arith.select %indep, %an, %c2 : i64
        %h0 = llvm.getelementptr %hdr[0] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %blocking, %h0 : i64, !llvm.ptr
        %h1 = llvm.getelementptr %hdr[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %block, %h1 : i64, !llvm.ptr
        %h2 = llvm.getelementptr %hdr[2] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %rate, %h2 : i64, !llvm.ptr
        %h3 = llvm.getelementptr %hdr[3] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %chans, %h3 : i64, !llvm.ptr
        %h4 = llvm.getelementptr %hdr[4] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %bits, %h4 : i64, !llvm.ptr
        %h5 = llvm.getelementptr %hdr[5] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %num#0, %h5 : i64, !llvm.ptr
        %h6 = llvm.getelementptr %hdr[6] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %assign, %h6 : i64, !llvm.ptr
        scf.yield %p3 : i64
      } else {
        scf.yield %ebadmsg : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %ebadmsg : i64
    }
    return %r : i64
  }

  func.func @flac_parse_frame(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c40 = arith.constant 40 : i64
    %m1 = arith.constant -1 : i64
    %c1 = arith.constant 1 : i64
    %hdr = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
    %n = func.call @flac_frame_header(%buf, %len, %c0, %c0, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %cp = llvm.call @memcpy(%info, %hdr, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c5 : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  //===-- bit reader ------------------------------------------------------===//

  // 64 bits from bit position bp, MSB first; at least 57 of them valid,
  // bytes past len read as zero.
  func.func private @peek(%buf: !llvm.ptr, %len: i64, %bp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %byte = arith.shrui %bp, %c3 : i64
    %end = arith.addi %byte, %c8 : i64
    %fast = arith.cmpi ule, %end, %len : i64
    %w = scf.if %fast -> (i64) {
      %p = llvm.getelementptr %buf[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
      %b = llvm.intr.bswap(%v) : (i64) -> i64
      scf.yield %b : i64
    } else {
      %acc = scf.for %j = %c0 to %c8 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %o = arith.addi %byte, %j : i64
        %b = func.call @byte_at(%buf, %len, %o) : (!llvm.ptr, i64, i64) -> i64
        %as = arith.shli %a, %c8 : i64
        %na = arith.ori %as, %b : i64
        scf.yield %na : i64
      }
      scf.yield %acc : i64
    }
    %sh = arith.andi %bp, %c7 : i64
    %r = arith.shli %w, %sh : i64
    return %r : i64
  }

  // n (0..57) bits as an unsigned value, and the new position.
  func.func private @getu(%buf: !llvm.ptr, %len: i64, %bp: i64, %n: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %w = func.call @peek(%buf, %len, %bp) : (!llvm.ptr, i64, i64) -> i64
    %h = arith.shrui %w, %c1 : i64
    %sh = arith.subi %c63, %n : i64
    %v = arith.shrui %h, %sh : i64
    %nb = arith.addi %bp, %n : i64
    return %v, %nb : i64, i64
  }

  // n (0..57) bits as a two's complement value, and the new position.
  func.func private @gets(%buf: !llvm.ptr, %len: i64, %bp: i64, %n: i64) -> (i64, i64) {
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %u:2 = func.call @getu(%buf, %len, %bp, %n) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %s0 = arith.subi %c64, %n : i64
    %sh = arith.andi %s0, %c63 : i64
    %up = arith.shli %u#0, %sh : i64
    %v = arith.shrsi %up, %sh : i64
    return %v, %u#1 : i64, i64
  }

  // Unary code: zeros up to a one bit; (count, position after the one).
  // Stops once past endbits (the caller's length check then fails).
  func.func private @unary(%buf: !llvm.ptr, %len: i64, %bp: i64, %endbits: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c57 = arith.constant 57 : i64
    %true = arith.constant true
    %r:3 = scf.while (%b = %bp, %q = %c0, %go = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      scf.condition(%go) %b, %q, %go : i64, i64, i1
    } do {
    ^bb0(%b: i64, %q: i64, %g: i1):
      %w = func.call @peek(%buf, %len, %b) : (!llvm.ptr, i64, i64) -> i64
      %z = math.ctlz %w : i64
      %none = arith.cmpi uge, %z, %c57 : i64
      %b57 = arith.addi %b, %c57 : i64
      %z1 = arith.addi %z, %c1 : i64
      %bz = arith.addi %b, %z1 : i64
      %nb = arith.select %none, %b57, %bz : i64
      %step = arith.select %none, %c57, %z : i64
      %nq = arith.addi %q, %step : i64
      %inside = arith.cmpi ule, %nb, %endbits : i64
      %more = arith.andi %none, %inside : i1
      scf.yield %nb, %nq, %more : i64, i64, i1
    }
    return %r#1, %r#0 : i64, i64
  }

  //===-- residual and subframes ------------------------------------------===//

  // Rice-coded samples out[from, to) with parameter k (0..30); returns the
  // new position.
  func.func private @rice(%buf: !llvm.ptr, %len: i64, %bp: i64, %out: !llvm.ptr, %from: i64, %to: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c57 = arith.constant 57 : i64
    %c63 = arith.constant 63 : i64
    %endbits = arith.shli %len, %c3 : i64
    %sh = arith.subi %c63, %k : i64
    %r = scf.for %i = %from to %to step %c1 iter_args(%b = %bp) -> (i64) : i64 {
      %w = func.call @peek(%buf, %len, %b) : (!llvm.ptr, i64, i64) -> i64
      %z = math.ctlz %w : i64
      %z1 = arith.addi %z, %c1 : i64
      %total = arith.addi %z1, %k : i64
      %fast = arith.cmpi ule, %total, %c57 : i64
      %uq:2 = scf.if %fast -> (i64, i64) {
        %ws = arith.shli %w, %z1 : i64
        %wh = arith.shrui %ws, %c1 : i64
        %lo = arith.shrui %wh, %sh : i64
        %hi = arith.shli %z, %k : i64
        %u = arith.ori %hi, %lo : i64
        %nb = arith.addi %b, %total : i64
        scf.yield %u, %nb : i64, i64
      } else {
        %q:2 = func.call @unary(%buf, %len, %b, %endbits) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %lo:2 = func.call @getu(%buf, %len, %q#1, %k) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %hi = arith.shli %q#0, %k : i64
        %u = arith.ori %hi, %lo#0 : i64
        scf.yield %u, %lo#1 : i64, i64
      }
      %half = arith.shrui %uq#0, %c1 : i64
      %sign = arith.andi %uq#0, %c1 : i64
      %neg = arith.subi %c0, %sign : i64
      %v = arith.xori %half, %neg : i64
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %op : i64, !llvm.ptr
      scf.yield %uq#1 : i64
    }
    return %r : i64
  }

  // Partitioned Rice / Rice2 residual (RFC 9639 section 9.2.7) of samples
  // out[order, n); returns the new position, or -1 when malformed.
  func.func private @residual(%buf: !llvm.ptr, %len: i64, %bp: i64, %out: !llvm.ptr, %n: i64, %order: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %c31 = arith.constant 31 : i64
    %m1 = arith.constant -1 : i64
    %m:2 = func.call @getu(%buf, %len, %bp, %c2) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %po:2 = func.call @getu(%buf, %len, %m#1, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %psize = arith.shrui %n, %po#0 : i64
    %back = arith.shli %psize, %po#0 : i64
    %whole = arith.cmpi eq, %back, %n : i64
    %room = arith.cmpi uge, %psize, %order : i64
    %mok = arith.cmpi ule, %m#0, %c1 : i64
    %ok0 = arith.andi %whole, %room : i1
    %ok = arith.andi %ok0, %mok : i1
    %r = scf.if %ok -> (i64) {
      %rice2 = arith.cmpi eq, %m#0, %c1 : i64
      %pbits = arith.select %rice2, %c5, %c4 : i64
      %esc = arith.select %rice2, %c31, %c15 : i64
      %nparts = arith.shli %c1, %po#0 : i64
      %e = scf.for %p = %c0 to %nparts step %c1 iter_args(%b = %po#1) -> (i64) : i64 {
        %first = arith.cmpi eq, %p, %c0 : i64
        %pstart = arith.muli %p, %psize : i64
        %start = arith.select %first, %order, %pstart : i64
        %stop = arith.addi %pstart, %psize : i64
        %k:2 = func.call @getu(%buf, %len, %b, %pbits) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %isesc = arith.cmpi eq, %k#0, %esc : i64
        %nb = scf.if %isesc -> (i64) {
          %w:2 = func.call @getu(%buf, %len, %k#1, %c5) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
          %eb = scf.for %i = %start to %stop step %c1 iter_args(%bb = %w#1) -> (i64) : i64 {
            %v:2 = func.call @gets(%buf, %len, %bb, %w#0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
            %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %v#0, %op : i64, !llvm.ptr
            scf.yield %v#1 : i64
          }
          scf.yield %eb : i64
        } else {
          %rb = func.call @rice(%buf, %len, %k#1, %out, %start, %stop, %k#0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
          scf.yield %rb : i64
        }
        scf.yield %nb : i64
      }
      scf.yield %e : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  // s[i] += (sum_{j < order} c[j] s[i-1-j]) >> shift for i in [order, n).
  func.func private @restore(%out: !llvm.ptr, %n: i64, %order: i64, %coef: !llvm.ptr, %shift: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %order to %n step %c1 : i64 {
      %base = arith.subi %i, %c1 : i64
      %acc = scf.for %j = %c0 to %order step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %cp = llvm.getelementptr %coef[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cv = llvm.load %cp : !llvm.ptr -> i64
        %si = arith.subi %base, %j : i64
        %sp = llvm.getelementptr %out[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %sv = llvm.load %sp : !llvm.ptr -> i64
        %pr = arith.muli %cv, %sv : i64
        %na = arith.addi %a, %pr : i64
        scf.yield %na : i64
      }
      %pred = arith.shrsi %acc, %shift : i64
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %res = llvm.load %op : !llvm.ptr -> i64
      %v = arith.addi %res, %pred : i64
      llvm.store %v, %op : i64, !llvm.ptr
    }
    return
  }

  // count signed sbps-bit values into out[0, count); returns the position.
  func.func private @warmup(%buf: !llvm.ptr, %len: i64, %bp: i64, %out: !llvm.ptr, %count: i64, %bps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %count step %c1 iter_args(%b = %bp) -> (i64) : i64 {
      %v:2 = func.call @gets(%buf, %len, %b, %bps) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v#0, %op : i64, !llvm.ptr
      scf.yield %v#1 : i64
    }
    return %r : i64
  }

  // One subframe (RFC 9639 section 9.2) of n samples at sbps bits into
  // out[0, n); returns the new position, or -1 when malformed.
  func.func private @subframe(%buf: !llvm.ptr, %len: i64, %bp: i64, %out: !llvm.ptr, %n: i64, %sbps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %m1 = arith.constant -1 : i64
    %endbits = arith.shli %len, %c3 : i64
    %h:2 = func.call @getu(%buf, %len, %bp, %c8) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %pad = arith.shrui %h#0, %c7 : i64
    %t1 = arith.shrui %h#0, %c1 : i64
    %type = arith.andi %t1, %c63 : i64
    %wflag = arith.andi %h#0, %c1 : i64
    %hasw = arith.cmpi ne, %wflag, %c0 : i64
    %w:2 = scf.if %hasw -> (i64, i64) {
      %u:2 = func.call @unary(%buf, %len, %h#1, %endbits) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %k = arith.addi %u#0, %c1 : i64
      scf.yield %k, %u#1 : i64, i64
    } else {
      scf.yield %c0, %h#1 : i64, i64
    }
    %bps = arith.subi %sbps, %w#0 : i64
    %padok = arith.cmpi eq, %pad, %c0 : i64
    %bpsok = arith.cmpi slt, %w#0, %sbps : i64
    %hok = arith.andi %padok, %bpsok : i1
    %coef = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
    cf.cond_br %hok, ^dispatch, ^bad
  ^dispatch:
    %isconst = arith.cmpi eq, %type, %c0 : i64
    cf.cond_br %isconst, ^constant, ^notconst
  ^constant:
    %cv:2 = func.call @gets(%buf, %len, %w#1, %bps) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    scf.for %i = %c0 to %n step %c1 : i64 {
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cv#0, %op : i64, !llvm.ptr
    }
    cf.br ^wasted(%cv#1 : i64)
  ^notconst:
    %isverb = arith.cmpi eq, %type, %c1 : i64
    cf.cond_br %isverb, ^verbatim, ^notverb
  ^verbatim:
    %vb = func.call @warmup(%buf, %len, %w#1, %out, %n, %bps) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    cf.br ^wasted(%vb : i64)
  ^notverb:
    %fo = arith.subi %type, %c8 : i64
    %isfixed = arith.cmpi ule, %fo, %c4 : i64
    %islpc = arith.cmpi uge, %type, %c32 : i64
    %lo = arith.subi %type, %c31 : i64
    %order = arith.select %isfixed, %fo, %lo : i64
    %known = arith.ori %isfixed, %islpc : i1
    %fitsn = arith.cmpi ule, %order, %n : i64
    %pok = arith.andi %known, %fitsn : i1
    cf.cond_br %pok, ^predict, ^bad
  ^predict:
    %wb = func.call @warmup(%buf, %len, %w#1, %out, %order, %bps) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    cf.cond_br %isfixed, ^fixed, ^lpc
  ^fixed:
    %ft = llvm.mlir.addressof @ff_fixed : !llvm.ptr
    %frow = arith.muli %order, %c4 : i64
    %fc = llvm.getelementptr %ft[%frow] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    cf.br ^resid(%wb, %fc, %c0 : i64, !llvm.ptr, i64)
  ^lpc:
    %pr:2 = func.call @getu(%buf, %len, %wb, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %sh:2 = func.call @gets(%buf, %len, %pr#1, %c5) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %prok = arith.cmpi ne, %pr#0, %c15 : i64
    %shok = arith.cmpi sge, %sh#0, %c0 : i64
    %lok = arith.andi %prok, %shok : i1
    %prec = arith.addi %pr#0, %c1 : i64
    cf.cond_br %lok, ^coefs, ^bad
  ^coefs:
    %cb = func.call @warmup(%buf, %len, %sh#1, %coef, %order, %prec) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    cf.br ^resid(%cb, %coef, %sh#0 : i64, !llvm.ptr, i64)
  ^resid(%rb: i64, %cp: !llvm.ptr, %shift: i64):
    %eb = func.call @residual(%buf, %len, %rb, %out, %n, %order) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %rok = arith.cmpi sge, %eb, %c0 : i64
    cf.cond_br %rok, ^rest, ^bad
  ^rest:
    func.call @restore(%out, %n, %order, %cp, %shift) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    cf.br ^wasted(%eb : i64)
  ^wasted(%fb: i64):
    %anyw = arith.cmpi ne, %w#0, %c0 : i64
    scf.if %anyw {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %op : !llvm.ptr -> i64
        %s = arith.shli %v, %w#0 : i64
        llvm.store %s, %op : i64, !llvm.ptr
      }
    }
    %inside = arith.cmpi ule, %fb, %endbits : i64
    %res = arith.select %inside, %fb, %m1 : i64
    return %res : i64
  ^bad:
    return %m1 : i64
  }

  func.func @flac_frame_decode(%buf: !llvm.ptr, %len: i64, %si_rate: i64, %si_bps: i64, %si_ch: i64, %out: !llvm.ptr, %stride: i64, %hdr: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c255 = arith.constant 255 : i64
    %ebadmsg = arith.constant -74 : i64
    %hl = func.call @flac_frame_header(%buf, %len, %si_rate, %si_bps, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %hok = arith.cmpi sgt, %hl, %c0 : i64
    cf.cond_br %hok, ^body, ^ret(%hl : i64)
  ^body:
    %bsp = llvm.getelementptr %hdr[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %bs = llvm.load %bsp : !llvm.ptr -> i64
    %chp = llvm.getelementptr %hdr[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %nch = llvm.load %chp : !llvm.ptr -> i64
    %bpp = llvm.getelementptr %hdr[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %bps = llvm.load %bpp : !llvm.ptr -> i64
    %asp = llvm.getelementptr %hdr[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %assign = llvm.load %asp : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %bs, %stride : i64
    %bpsok = arith.cmpi eq, %bps, %si_bps : i64
    %chok = arith.cmpi eq, %nch, %si_ch : i64
    %sok0 = arith.andi %fits, %bpsok : i1
    %sok = arith.andi %sok0, %chok : i1
    cf.cond_br %sok, ^subs, ^ret(%ebadmsg : i64)
  ^subs:
    %bp0 = arith.shli %hl, %c3 : i64
    %ls = arith.cmpi eq, %assign, %c8 : i64
    %sr = arith.cmpi eq, %assign, %c9 : i64
    %ms = arith.cmpi eq, %assign, %c10 : i64
    %side1 = arith.ori %ls, %ms : i1
    %end = scf.for %ch = %c0 to %nch step %c1 iter_args(%b = %bp0) -> (i64) : i64 {
      %good = arith.cmpi sge, %b, %c0 : i64
      %nb = scf.if %good -> (i64) {
        %is0 = arith.cmpi eq, %ch, %c0 : i64
        %is1 = arith.cmpi eq, %ch, %c1 : i64
        %a = arith.andi %side1, %is1 : i1
        %s = arith.andi %sr, %is0 : i1
        %side = arith.ori %a, %s : i1
        %extra = arith.extui %side : i1 to i64
        %sbps = arith.addi %bps, %extra : i64
        %off = arith.muli %ch, %stride : i64
        %dst = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r = func.call @subframe(%buf, %len, %b, %dst, %bs, %sbps) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
        scf.yield %r : i64
      } else {
        scf.yield %b : i64
      }
      scf.yield %nb : i64
    }
    %sgood = arith.cmpi sge, %end, %c0 : i64
    %e7 = arith.addi %end, %c7 : i64
    %ebytes = arith.shrui %e7, %c3 : i64
    %total = arith.addi %ebytes, %c2 : i64
    %inbuf = arith.cmpi ule, %total, %len : i64
    %fok = arith.andi %sgood, %inbuf : i1
    cf.cond_br %fok, ^crc, ^ret(%ebadmsg : i64)
  ^crc:
    %crc = func.call @flac_crc16(%c0, %buf, %ebytes) : (i64, !llvm.ptr, i64) -> i64
    %f0 = func.call @byte_at(%buf, %len, %ebytes) : (!llvm.ptr, i64, i64) -> i64
    %e1 = arith.addi %ebytes, %c1 : i64
    %f1 = func.call @byte_at(%buf, %len, %e1) : (!llvm.ptr, i64, i64) -> i64
    %f0s = arith.shli %f0, %c8 : i64
    %want = arith.ori %f0s, %f1 : i64
    %cok = arith.cmpi eq, %crc, %want : i64
    cf.cond_br %cok, ^decorrelate, ^ret(%ebadmsg : i64)
  ^decorrelate:
    %right = llvm.getelementptr %out[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %stereo = arith.cmpi uge, %assign, %c8 : i64
    %dn = arith.select %stereo, %bs, %c0 : i64
    scf.for %i = %c0 to %dn step %c1 : i64 {
      %p0 = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %right[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p0 : !llvm.ptr -> i64
      %b = llvm.load %p1 : !llvm.ptr -> i64
      scf.if %ls {
        %r = arith.subi %a, %b : i64
        llvm.store %r, %p1 : i64, !llvm.ptr
      }
      scf.if %sr {
        %l = arith.addi %a, %b : i64
        llvm.store %l, %p0 : i64, !llvm.ptr
      }
      scf.if %ms {
        %m2 = arith.shli %a, %c1 : i64
        %lsb = arith.andi %b, %c1 : i64
        %m = arith.ori %m2, %lsb : i64
        %sum = arith.addi %m, %b : i64
        %dif = arith.subi %m, %b : i64
        %l = arith.shrsi %sum, %c1 : i64
        %r = arith.shrsi %dif, %c1 : i64
        llvm.store %l, %p0 : i64, !llvm.ptr
        llvm.store %r, %p1 : i64, !llvm.ptr
      }
    }
    cf.br ^ret(%total : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }
}
