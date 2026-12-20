// AIFF (Apple "Audio Interchange File Format" 1.3, 1989): COMM and SSND
// chunk parsing.  All fields are big-endian.
//
// aiff_parse_comm(buf, len, info) needs len >= 38 and a file that starts
// "FORM" <size> "AIFF" with a "COMM" chunk of size 18.  It
// requires numChannels > 0 and sampleSize <= 64 and fills info, 5 x i64:
//   [0] numChannels  [1] numSampleFrames  [2] sampleSize
//   [3] sampleRate exponent (sign + 15-bit biased exponent of the 80-bit
//       IEEE 754 extended value)  [4] sampleRate 64-bit mantissa
// Returns 5, or -1.
//
// aiff_parse_ssnd(buf, len, info) walks the chunks after "AIFF" (each
// padded to an even length) up to the FORM end, which must lie inside buf,
// to the "SSND" chunk; the chunk must hold its 8-byte offset/blockSize
// header, fit in the FORM and its offset must lie inside its sound data.
// info is 4 x i64: [0] offset  [1] blockSize  [2] sound data bytes
// including the offset padding (chunk size - 8)  [3] position of the first
// sample frame in buf (the chunk's data + 8 + offset).  Returns 4, or -1.
//
// aiff_rate(exponent, mantissa) -> Hz: the integer sample rate of COMM's
// 80-bit extended value (mantissa >> (16383 + 63 - exponent)); 0 when out of
// range.  O(1).
//
// aiff_decode_s16(buf, len, fmt, out) -> 0 | -EINVAL | -ENOMEM: 8, 16 or
// 24-bit signed big-endian PCM to interleaved S16 (the top 16 bits; 8-bit
// samples << 8) in a new buffer *out (caller frees); fmt is 3 x i64
// {channels, frames, rate}; frames are clamped to the SSND chunk's sample
// data.
// -EINVAL for a file the parsers reject, another sample size or rate 0.
// O(samples) work in 64 Ki-sample chunks in parallel (10 s stereo,
// test_encpar_pcm, KVM with RT-pinned vCPUs: T1 1.53 ms / T4 0.87 ms,
// 1.8x),
// O(samples) space for the output.  aiff_rate is also used
// by media/source.mlir (streaming) and the shell's `media` command.
//
module {
  llvm.mlir.global internal constant @af_form("FORM")
  llvm.mlir.global internal constant @af_aiff("AIFF")
  llvm.mlir.global internal constant @af_comm("COMM")
  llvm.mlir.global internal constant @af_ssnd("SSND")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @be64_ld(!llvm.ptr) -> i64

  // The 4-byte tag at buf + off equals tag.
  func.func private @tag_is(%buf: !llvm.ptr, %off: i64, %tag: !llvm.ptr) -> i1 {
    %c4 = arith.constant 4 : i64
    %z = arith.constant 0 : i32
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @memcmp(%p, %tag, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r = arith.cmpi eq, %d, %z : i32
    return %r : i1
  }

  // Big-endian 16/32/64-bit field at buf + off.
  func.func private @be16_at(%buf: !llvm.ptr, %off: i64) -> i64 {
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be16_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @be32_at(%buf: !llvm.ptr, %off: i64) -> i64 {
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be32_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }

  // "FORM" at 0 and "AIFF" at 8.
  func.func private @is_aiff(%buf: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %form = llvm.mlir.addressof @af_form : !llvm.ptr
    %aiff = llvm.mlir.addressof @af_aiff : !llvm.ptr
    %f = func.call @tag_is(%buf, %c0, %form) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a = func.call @tag_is(%buf, %c8, %aiff) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = arith.andi %f, %a : i1
    return %r : i1
  }

  func.func private @find_chunk(%buf: !llvm.ptr, %len: i64, %tag: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %big = arith.cmpi sge, %len, %c12 : i64
    cf.cond_br %big, ^form, ^bad
  ^form:
    %aiff = func.call @is_aiff(%buf) : (!llvm.ptr) -> i1
    %fsz = func.call @be32_at(%buf, %c4) : (!llvm.ptr, i64) -> i64
    %end = arith.addi %fsz, %c8 : i64
    %limit = arith.minui %end, %len : i64
    cf.cond_br %aiff, ^walk(%c12 : i64), ^bad
  ^walk(%at: i64):
    %body = arith.addi %at, %c8 : i64
    %room = arith.cmpi ule, %body, %limit : i64
    cf.cond_br %room, ^chunk, ^bad
  ^chunk:
    %hdr = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %size = func.call @be32_at(%hdr, %c4) : (!llvm.ptr, i64) -> i64
    %stop = arith.addi %body, %size : i64
    %fits = arith.cmpi ule, %stop, %end : i64
    cf.cond_br %fits, ^match, ^bad
  ^match:
    %hit = func.call @tag_is(%buf, %at, %tag) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %odd = arith.andi %size, %c1 : i64
    %next = arith.addi %stop, %odd : i64
    cf.cond_br %hit, ^found, ^walk(%next : i64)
  ^found:
    return %body, %size, %end : i64, i64, i64
  ^bad:
    return %c0, %c0, %c0 : i64, i64, i64
  }

  func.func @aiff_parse_comm(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c18 = arith.constant 18 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %comm = llvm.mlir.addressof @af_comm : !llvm.ptr
    %body, %size, %end = func.call @find_chunk(%buf, %len, %comm) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %last = arith.addi %body, %c18 : i64
    %room = arith.cmpi ule, %last, %len : i64
    %exact = arith.cmpi eq, %size, %c18 : i64
    %ok = arith.andi %room, %exact : i1
    cf.cond_br %ok, ^fields, ^bad
  ^fields:
    %p = llvm.getelementptr %buf[%body] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %chans = func.call @be16_at(%p, %c0) : (!llvm.ptr, i64) -> i64
    %bits = func.call @be16_at(%p, %c6) : (!llvm.ptr, i64) -> i64
    %chok = arith.cmpi ugt, %chans, %c0 : i64
    %bok = arith.cmpi ule, %bits, %c64 : i64
    %valid = arith.andi %chok, %bok : i1
    cf.cond_br %valid, ^store, ^bad
  ^store:
    %frames = func.call @be32_at(%p, %c2) : (!llvm.ptr, i64) -> i64
    %exp = func.call @be16_at(%p, %c8) : (!llvm.ptr, i64) -> i64
    %mp = llvm.getelementptr %p[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mant = func.call @be64_ld(%mp) : (!llvm.ptr) -> i64
    func.call @put(%info, %c0, %chans) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%info, %c1, %frames) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%info, %c2, %bits) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%info, %c3, %exp) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%info, %c4, %mant) : (!llvm.ptr, i64, i64) -> ()
    return %c5 : i64
  ^bad:
    return %m1 : i64
  }

  func.func @aiff_parse_ssnd(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %r = func.call @aiff_ssnd_header(%buf, %len, %len, %info) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @aiff_ssnd_header(%buf: !llvm.ptr, %hlen: i64, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %ssnd = llvm.mlir.addressof @af_ssnd : !llvm.ptr
    %body, %size, %end = func.call @find_chunk(%buf, %hlen, %ssnd) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %start = arith.addi %body, %c8 : i64
    %room = arith.cmpi ule, %start, %hlen : i64
    %hasoff = arith.cmpi uge, %size, %c8 : i64
    %fits = arith.cmpi ule, %end, %len : i64
    %hdr = arith.andi %room, %hasoff : i1
    %ok = arith.andi %hdr, %fits : i1
    cf.cond_br %ok, ^fields, ^bad
  ^fields:
    %p = llvm.getelementptr %buf[%body] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %off = func.call @be32_at(%p, %c0) : (!llvm.ptr, i64) -> i64
    %data = arith.subi %size, %c8 : i64
    %inside = arith.cmpi ule, %off, %data : i64
    cf.cond_br %inside, ^store, ^bad
  ^store:
    %blk = func.call @be32_at(%p, %c4) : (!llvm.ptr, i64) -> i64
    %first = arith.addi %start, %off : i64
    func.call @put(%info, %c0, %off) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%info, %c1, %blk) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%info, %c2, %data) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%info, %c3, %first) : (!llvm.ptr, i64, i64) -> ()
    return %c4 : i64
  ^bad:
    return %m1 : i64
  }

  func.func @aiff_rate(%exp: i64, %mant: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %bias = arith.constant 16446 : i64
    %m15 = arith.constant 32767 : i64
    %e = arith.andi %exp, %m15 : i64
    %sh = arith.subi %bias, %e : i64
    %ok0 = arith.cmpi sge, %sh, %c0 : i64
    %ok1 = arith.cmpi sle, %sh, %c63 : i64
    %ok = arith.andi %ok0, %ok1 : i1
    %shc = arith.select %ok, %sh, %c0 : i64
    %v = arith.shrui %mant, %shc : i64
    %r = arith.select %ok, %v, %c0 : i64
    return %r : i64
  }

  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @get(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @put(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }

  func.func @aiff_decode_s16(%buf: !llvm.ptr, %len: i64, %fmt: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %comm = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %ssnd = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @aiff_parse_comm(%buf, %len, %comm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %cok = arith.cmpi eq, %rc, %c5 : i64
    cf.cond_br %cok, ^ssnd, ^ret(%einval : i64)
  ^ssnd:
    %rs = func.call @aiff_parse_ssnd(%buf, %len, %ssnd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c4 : i64
    cf.cond_br %sok, ^fmt, ^ret(%einval : i64)
  ^fmt:
    %ch = func.call @get(%comm, %c0) : (!llvm.ptr, i64) -> i64
    %frames0 = func.call @get(%comm, %c1) : (!llvm.ptr, i64) -> i64
    %bits = func.call @get(%comm, %c2) : (!llvm.ptr, i64) -> i64
    %exp = func.call @get(%comm, %c3) : (!llvm.ptr, i64) -> i64
    %mant = func.call @get(%comm, %c4) : (!llvm.ptr, i64) -> i64
    %rate = func.call @aiff_rate(%exp, %mant) : (i64, i64) -> i64
    %first = func.call @get(%ssnd, %c3) : (!llvm.ptr, i64) -> i64
    %soff = func.call @get(%ssnd, %c0) : (!llvm.ptr, i64) -> i64
    %sdata = func.call @get(%ssnd, %c2) : (!llvm.ptr, i64) -> i64
    %b7 = arith.addi %bits, %c7 : i64
    %bps = arith.shrui %b7, %c3 : i64
    %fb = arith.muli %bps, %ch : i64
    // The sample frames present in the SSND chunk (bps * ch >= 1 once the
    // sample size below is accepted).
    %avail = arith.subi %sdata, %soff : i64
    %fb1 = arith.maxui %fb, %c1 : i64
    %have = arith.divui %avail, %fb1 : i64
    %frames = arith.minui %frames0, %have : i64
    %b8 = arith.cmpi eq, %bits, %c8 : i64
    %b16 = arith.cmpi eq, %bits, %c16 : i64
    %b24 = arith.cmpi eq, %bits, %c24 : i64
    %b816 = arith.ori %b8, %b16 : i1
    %bok = arith.ori %b816, %b24 : i1
    %rok = arith.cmpi ugt, %rate, %c0 : i64
    %ok2 = arith.andi %bok, %rok : i1
    cf.cond_br %ok2, ^alloc, ^ret(%einval : i64)
  ^alloc:
    %count = arith.muli %frames, %ch : i64
    %bytes0 = arith.muli %count, %c2 : i64
    %bytes = arith.maxui %bytes0, %c2 : i64
    %s16 = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %s16, %null : !llvm.ptr
    cf.cond_br %isnull, ^ret(%enomem : i64), ^loop
  ^loop:
    // Chunks of 64 Ki samples in parallel.
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %nr = arith.addi %count, %chunk1 : i64
    %nch = arith.divui %nr, %chunk : i64
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %klo = arith.muli %k, %chunk : i64
      %khi0 = arith.addi %klo, %chunk : i64
      %khi = arith.minui %khi0, %count : i64
      scf.for %i = %klo to %khi step %c1 : i64 {
        %o = arith.muli %i, %bps : i64
        %at = arith.addi %first, %o : i64
        %hi = func.call @ldb(%buf, %at) : (!llvm.ptr, i64) -> i64
        %at1 = arith.addi %at, %c1 : i64
        %lo = scf.if %b8 -> (i64) {
          scf.yield %c0 : i64
        } else {
          %x = func.call @ldb(%buf, %at1) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        %hs = arith.shli %hi, %c8 : i64
        %v = arith.ori %hs, %lo : i64
        %v16 = arith.trunci %v : i64 to i16
        %p = llvm.getelementptr %s16[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %v16, %p : i16, !llvm.ptr
      }
      work.parallel_yield
    }
    func.call @put(%fmt, %c0, %ch) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%fmt, %c1, %frames) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%fmt, %c2, %rate) : (!llvm.ptr, i64, i64) -> ()
    llvm.store %s16, %out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
