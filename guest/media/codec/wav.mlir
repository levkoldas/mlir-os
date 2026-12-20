// RIFF/WAVE audio: parse and decode (Microsoft/IBM "Multimedia Programming
// Interface and Data Specifications 1.0", 1991, WAVE chapter;
// WAVE_FORMAT_EXTENSIBLE per Microsoft "Multiple Channel Audio Data and WAVE
// Files", 2001; RFC 2361 for the format tags).
//
// Supported formats (info[0]): 1 integer PCM with 8 (unsigned, offset 128),
// 16, 24 or 32 bits per sample, plain WAVE_FORMAT_PCM or
// WAVE_FORMAT_EXTENSIBLE (tag 0xFFFE) with KSDATAFORMAT_SUBTYPE_PCM;
// 6 A-law and 7 mu-law (8 bits, block align = channels; G.711, media/codec/
// g711.mlir); 0x11 IMA ADPCM (4 bits, blocks of block-align bytes holding a
// 4-byte header per channel and 4-byte groups of 8 samples per channel;
// media/codec/adpcm.mlir).  Any channel count.
//
// wav_parse(buf, len, info) walks the RIFF chunk list (chunks are padded to
// even length) until the "data" chunk, which must follow "fmt ".  Every chunk
// before "data" must lie inside the buffer; the data length is clamped to the
// bytes present, so a truncated file yields the complete samples it holds.
// info is 9 x i64:
//   [0] format (1, 6, 7 or 0x11)     [1] channels        [2] sample rate
//   [3] bits per sample (container)  [4] valid bits      [5] channel mask
//   [6] data offset in buf           [7] data length in bytes
//   [8] block align
// Returns 0, or -1 for a malformed or unsupported file.
//
// wav_decode_s16(buf, info, out, max) converts up to max interleaved PCM
// samples (format 1) to signed 16-bit full scale (wider samples shifted
// right, truncating; narrower ones left) and returns the number stored
// (whole samples present, capped by max); 0 for the other formats, which
// au_pcm_from_wav (media/audio.mlir) decodes.
//
// wav_encode_s16(dst, cap, channels, rate, bits, samples, n) writes a
// complete plain WAVE_FORMAT_PCM file (44-byte header) from n interleaved
// signed 16-bit samples (n a multiple of channels, 1..2 channels), stored
// at `bits` (8, 16, 24 or 32; rescaled from 16-bit full scale, 8-bit with
// the 128 offset), and returns its size, or -1 when the format is
// unsupported or the file does not fit in cap bytes.  Used by the shell's
// `snd rec`.
//
// Parsing is O(number of chunks before "data"); coding is O(n) work.
// wav_decode_s16 and the G.711 body convert 64 Ki-sample chunks in
// parallel; wav_encode_ima encodes its blocks in parallel with a
// speculated start step index per block, repaired in block order (rank
// convergence, see "IMA ADPCM blocks in parallel"; O(n) work, span
// O(n / P + blocks x repair)); wav_encode_s16 runs one typed
// little-endian store per sample in the caller (memory-bound: the
// parallel form measured 0.75x, see wav_encode_s16).  The
// files are byte-identical to the serial encoder's (test_encpar_audio,
// test_encpar_pcm).  O(1) extra space for decoding, O(blocks
// x channels) words and one block per task for IMA.
// Measured, test_encpar_bench / test_encpar_pcm, 10 s stereo (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR so the loaded host does not deschedule them, T1 = CPUS=1, T4 = CPUS=4, mean of 2 boots of the in-guest median of 3):
// wav_encode_ima T1 33.3 ms / T4 24.1 ms (1.4x: the speculated step
// indices are repaired serially); wav_decode_s16 (24-bit) T1 9.8 ms / T4 3.8 ms (2.6x).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @g711_encode(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @adpcm_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64

  // Unsigned little-endian load of n <= 8 bytes at p + off.
  func.func private @ld_le(%p: !llvm.ptr, %off: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %v = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.addi %off, %i : i64
      %bp = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %bz = arith.extui %b : i8 to i64
      %sh = arith.muli %i, %c8 : i64
      %bs = arith.shli %bz, %sh : i64
      %r = arith.ori %acc, %bs : i64
      scf.yield %r : i64
    }
    return %v : i64
  }

  func.func private @info_set(%info: !llvm.ptr, %k: i64, %v: i64) {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  func.func private @info_get(%info: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // 8, 16, 24 or 32.
  func.func private @bits_ok(%bits: i64) -> i1 {
    %c7 = arith.constant 7 : i64
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %low = arith.andi %bits, %c7 : i64
    %whole = arith.cmpi eq, %low, %c0 : i64
    %ge = arith.cmpi uge, %bits, %c8 : i64
    %le = arith.cmpi ule, %bits, %c32 : i64
    %a = arith.andi %whole, %ge : i1
    %r = arith.andi %a, %le : i1
    return %r : i1
  }

  func.func @wav_parse(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %cm1 = arith.constant -1 : i64
    %riff = arith.constant 1179011410 : i64
    %wave = arith.constant 1163280727 : i64
    %fmt = arith.constant 544501094 : i64
    %data = arith.constant 1635017060 : i64
    %big = arith.cmpi uge, %len, %c12 : i64
    %r = scf.if %big -> (i64) {
      %t0 = func.call @ld_le(%buf, %c0, %c4) : (!llvm.ptr, i64, i64) -> i64
      %t8 = func.call @ld_le(%buf, %c8, %c4) : (!llvm.ptr, i64, i64) -> i64
      %isriff = arith.cmpi eq, %t0, %riff : i64
      %iswave = arith.cmpi eq, %t8, %wave : i64
      %hdr = arith.andi %isriff, %iswave : i1
      %rr = scf.if %hdr -> (i64) {
        // state: 0 walking, 1 data chunk found, 2 malformed.
        %w:5 = scf.while (%pos = %c12, %st = %c0, %fo = %cm1, %fs = %c0, %dl = %c0)
            : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
          %walking = arith.cmpi eq, %st, %c0 : i64
          %end = arith.addi %pos, %c8 : i64
          %room = arith.cmpi ule, %end, %len : i64
          %go = arith.andi %walking, %room : i1
          scf.condition(%go) %pos, %st, %fo, %fs, %dl : i64, i64, i64, i64, i64
        } do {
        ^bb0(%pos: i64, %st: i64, %fo: i64, %fs: i64, %dl: i64):
          %id = func.call @ld_le(%buf, %pos, %c4) : (!llvm.ptr, i64, i64) -> i64
          %szo = arith.addi %pos, %c4 : i64
          %size = func.call @ld_le(%buf, %szo, %c4) : (!llvm.ptr, i64, i64) -> i64
          %body = arith.addi %pos, %c8 : i64
          %bend = arith.addi %body, %size : i64
          %inside = arith.cmpi ule, %bend, %len : i64
          %pad = arith.andi %size, %c1 : i64
          %next = arith.addi %bend, %pad : i64
          %isdata = arith.cmpi eq, %id, %data : i64
          %out:5 = scf.if %isdata -> (i64, i64, i64, i64, i64) {
            %avail = arith.subi %len, %body : i64
            %dlen = arith.minui %size, %avail : i64
            scf.yield %body, %c1, %fo, %fs, %dlen : i64, i64, i64, i64, i64
          } else {
            %isfmt = arith.cmpi eq, %id, %fmt : i64
            %nfo = arith.select %isfmt, %body, %fo : i64
            %nfs = arith.select %isfmt, %size, %fs : i64
            %nst = arith.select %inside, %c0, %c2 : i64
            scf.yield %next, %nst, %nfo, %nfs, %dl : i64, i64, i64, i64, i64
          }
          scf.yield %out#0, %out#1, %out#2, %out#3, %out#4 : i64, i64, i64, i64, i64
        }
        %found = arith.cmpi eq, %w#1, %c1 : i64
        %c16 = arith.constant 16 : i64
        %hasfmt = arith.cmpi uge, %w#3, %c16 : i64
        %fmtfirst = arith.cmpi ne, %w#2, %cm1 : i64
        %f1 = arith.andi %found, %hasfmt : i1
        %usable = arith.andi %f1, %fmtfirst : i1
        %res = scf.if %usable -> (i64) {
          %tag = func.call @ld_le(%buf, %w#2, %c2) : (!llvm.ptr, i64, i64) -> i64
          %o2 = arith.addi %w#2, %c2 : i64
          %ch = func.call @ld_le(%buf, %o2, %c2) : (!llvm.ptr, i64, i64) -> i64
          %o4 = arith.addi %w#2, %c4 : i64
          %rate = func.call @ld_le(%buf, %o4, %c4) : (!llvm.ptr, i64, i64) -> i64
          %o12 = arith.addi %w#2, %c12 : i64
          %align = func.call @ld_le(%buf, %o12, %c2) : (!llvm.ptr, i64, i64) -> i64
          %c14 = arith.constant 14 : i64
          %o14 = arith.addi %w#2, %c14 : i64
          %bits = func.call @ld_le(%buf, %o14, %c2) : (!llvm.ptr, i64, i64) -> i64
          %ext = arith.constant 65534 : i64
          %isext = arith.cmpi eq, %tag, %ext : i64
          // {accepted, valid bits, channel mask}
          %x:3 = scf.if %isext -> (i1, i64, i64) {
            %c18 = arith.constant 18 : i64
            %c20 = arith.constant 20 : i64
            %c22 = arith.constant 22 : i64
            %c24 = arith.constant 24 : i64
            %c32 = arith.constant 32 : i64
            %c40 = arith.constant 40 : i64
            %big40 = arith.cmpi uge, %w#3, %c40 : i64
            %ex:3 = scf.if %big40 -> (i1, i64, i64) {
              %o16 = arith.addi %w#2, %c16 : i64
              %cb = func.call @ld_le(%buf, %o16, %c2) : (!llvm.ptr, i64, i64) -> i64
              %o18 = arith.addi %w#2, %c18 : i64
              %valid = func.call @ld_le(%buf, %o18, %c2) : (!llvm.ptr, i64, i64) -> i64
              %o20 = arith.addi %w#2, %c20 : i64
              %mask = func.call @ld_le(%buf, %o20, %c4) : (!llvm.ptr, i64, i64) -> i64
              %o24 = arith.addi %w#2, %c24 : i64
              %g0 = func.call @ld_le(%buf, %o24, %c8) : (!llvm.ptr, i64, i64) -> i64
              %o32 = arith.addi %w#2, %c32 : i64
              %g1 = func.call @ld_le(%buf, %o32, %c8) : (!llvm.ptr, i64, i64) -> i64
              // KSDATAFORMAT_SUBTYPE_PCM {00000001-0000-0010-8000-00AA00389B71}.
              %pcm0 = arith.constant 4503599627370497 : i64
              %pcm1 = arith.constant 8186198323179290752 : i64
              %cbok = arith.cmpi uge, %cb, %c22 : i64
              %vnz = arith.cmpi ne, %valid, %c0 : i64
              %vle = arith.cmpi ule, %valid, %bits : i64
              %e0 = arith.cmpi eq, %g0, %pcm0 : i64
              %e1 = arith.cmpi eq, %g1, %pcm1 : i64
              %a0 = arith.andi %cbok, %vnz : i1
              %a1 = arith.andi %a0, %vle : i1
              %a2 = arith.andi %a1, %e0 : i1
              %a3 = arith.andi %a2, %e1 : i1
              scf.yield %a3, %valid, %mask : i1, i64, i64
            } else {
              %no = arith.constant false
              scf.yield %no, %c0, %c0 : i1, i64, i64
            }
            scf.yield %ex#0, %ex#1, %ex#2 : i1, i64, i64
          } else {
            %ispcm = arith.cmpi eq, %tag, %c1 : i64
            %isa = arith.cmpi eq, %tag, %c6 : i64
            %ism = arith.cmpi eq, %tag, %c7 : i64
            %c17 = arith.constant 17 : i64
            %isi = arith.cmpi eq, %tag, %c17 : i64
            %k01 = arith.ori %ispcm, %isa : i1
            %k02 = arith.ori %ism, %isi : i1
            %known = arith.ori %k01, %k02 : i1
            scf.yield %known, %bits, %c0 : i1, i64, i64
          }
          %c17 = arith.constant 17 : i64
          %pcmtag = arith.select %isext, %c1, %tag : i64
          %ispcmf = arith.cmpi eq, %pcmtag, %c1 : i64
          %islaw0 = arith.cmpi eq, %pcmtag, %c6 : i64
          %islaw1 = arith.cmpi eq, %pcmtag, %c7 : i64
          %islaw = arith.ori %islaw0, %islaw1 : i1
          %isima = arith.cmpi eq, %pcmtag, %c17 : i64
          // PCM: whole bytes of 8..32 bits, block align = one frame.
          %bok = func.call @bits_ok(%bits) : (i64) -> i1
          %bytes = arith.shrui %bits, %c3 : i64
          %frame = arith.muli %ch, %bytes : i64
          %aok = arith.cmpi eq, %align, %frame : i64
          %pcmok = arith.andi %bok, %aok : i1
          // G.711: 8 bits, one byte per channel.
          %b8 = arith.cmpi eq, %bits, %c8 : i64
          %a1 = arith.cmpi eq, %align, %ch : i64
          %lawok = arith.andi %b8, %a1 : i1
          // IMA ADPCM: 4 bits; headers of 4 bytes per channel, then whole
          // 4-byte groups per channel.
          %b4 = arith.cmpi eq, %bits, %c4 : i64
          %hdrs = arith.muli %ch, %c4 : i64
          %more = arith.cmpi ugt, %align, %hdrs : i64
          %body = arith.subi %align, %hdrs : i64
          %hdrs1 = arith.maxui %hdrs, %c1 : i64
          %rem = arith.remui %body, %hdrs1 : i64
          %whole = arith.cmpi eq, %rem, %c0 : i64
          %im0 = arith.andi %b4, %more : i1
          %imaok = arith.andi %im0, %whole : i1
          %fok0 = arith.andi %ispcmf, %pcmok : i1
          %fok1 = arith.andi %islaw, %lawok : i1
          %fok2 = arith.andi %isima, %imaok : i1
          %fok01 = arith.ori %fok0, %fok1 : i1
          %fok = arith.ori %fok01, %fok2 : i1
          %chok = arith.cmpi ne, %ch, %c0 : i64
          %rok = arith.cmpi ne, %rate, %c0 : i64
          %k0 = arith.andi %x#0, %fok : i1
          %k1 = arith.andi %k0, %chok : i1
          %k3 = arith.andi %k1, %rok : i1
          %acc = scf.if %k3 -> (i64) {
            %c8i = arith.constant 8 : i64
            func.call @info_set(%info, %c8i, %align) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c0, %pcmtag) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c1, %ch) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c2, %rate) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c3, %bits) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c4, %x#1) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c5, %x#2) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c6, %w#0) : (!llvm.ptr, i64, i64) -> ()
            func.call @info_set(%info, %c7, %w#4) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %c0 : i64
          } else {
            scf.yield %cm1 : i64
          }
          scf.yield %acc : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @wav_decode_s16(%buf: !llvm.ptr, %info: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %tag = func.call @info_get(%info, %c0) : (!llvm.ptr, i64) -> i64
    %bits = func.call @info_get(%info, %c3) : (!llvm.ptr, i64) -> i64
    %off = func.call @info_get(%info, %c6) : (!llvm.ptr, i64) -> i64
    %dlen = func.call @info_get(%info, %c7) : (!llvm.ptr, i64) -> i64
    %bps = arith.shrui %bits, %c3 : i64
    %pcm = arith.cmpi eq, %tag, %c1 : i64
    %bps1 = arith.maxui %bps, %c1 : i64
    %avail = arith.divui %dlen, %bps1 : i64
    %n0 = arith.minui %avail, %max : i64
    %n = arith.select %pcm, %n0, %c0 : i64
    // Chunks of 64 Ki samples in parallel.
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %nr = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %nr, %chunk : i64
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      // The top 16 bits of a little-endian sample of bps bytes are its
      // last two bytes (8-bit: the offset byte, shifted up): one load per
      // sample, a loop per width.
      %src = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bi = arith.index_cast %bps : i64 to index
      scf.index_switch %bi
      case 1 {
        scf.for %i = %lo to %hi step %c1 : i64 {
          %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %sp : !llvm.ptr -> i8
          %x = arith.extui %b : i8 to i16
          %c128 = arith.constant 128 : i16
          %c8h = arith.constant 8 : i16
          %u = arith.subi %x, %c128 : i16
          %h = arith.shli %u, %c8h : i16
          %hp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.store %h, %hp : i16, !llvm.ptr
        }
        scf.yield
      }
      default {
        %top = arith.subi %bps, %c2 : i64
        %hi16 = llvm.getelementptr %src[%top] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.for %i = %lo to %hi step %c1 : i64 {
          %rel = arith.muli %i, %bps : i64
          %sp = llvm.getelementptr %hi16[%rel] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %h = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i16
          %hp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.store %h, %hp : i16, !llvm.ptr
        }
        scf.yield
      }
      work.parallel_yield
    }
    return %n : i64
  }

  // Little-endian store of the low n <= 8 bytes of v at p + off.
  func.func private @st_le(%p: !llvm.ptr, %off: i64, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sh = arith.muli %i, %c8 : i64
      %b = arith.shrui %v, %sh : i64
      %t = arith.trunci %b : i64 to i8
      %o = arith.addi %off, %i : i64
      %bp = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t, %bp : i8, !llvm.ptr
    }
    return
  }

  // Samples [lo, hi) of src (signed 16-bit) into body at bps bytes each:
  // 1 unsigned 8-bit with the 128 offset, 2 as they are, 3 and 4 scaled up
  // to 24 / 32 bits; little-endian, unaligned.
  func.func private @enc_s16_range(%body: !llvm.ptr, %src: !llvm.ptr, %lo: i64, %hi: i64, %bps: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %bi = arith.index_cast %bps : i64 to index
    scf.index_switch %bi
    case 1 {
      scf.for %i = %lo to %hi step %c1 : i64 {
        %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %s16 = llvm.load %sp : !llvm.ptr -> i16
        %s = arith.extsi %s16 : i16 to i64
        %v0 = arith.shrsi %s, %c8 : i64
        %v = arith.addi %v0, %c128 : i64
        %b = arith.trunci %v : i64 to i8
        %dp = llvm.getelementptr %body[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %dp : i8, !llvm.ptr
      }
      scf.yield
    }
    case 2 {
      scf.for %i = %lo to %hi step %c1 : i64 {
        %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %s16 = llvm.load %sp : !llvm.ptr -> i16
        %dp = llvm.getelementptr %body[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %s16, %dp {alignment = 1 : i64} : i16, !llvm.ptr
      }
      scf.yield
    }
    case 3 {
      scf.for %i = %lo to %hi step %c1 : i64 {
        %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %s16 = llvm.load %sp : !llvm.ptr -> i16
        %s = arith.extsi %s16 : i16 to i64
        %v = arith.shli %s, %c8 : i64
        %lo16 = arith.trunci %v : i64 to i16
        %hi0 = arith.shrui %v, %c16 : i64
        %hi8 = arith.trunci %hi0 : i64 to i8
        %o = arith.muli %i, %c3 : i64
        %dp = llvm.getelementptr %body[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %lo16, %dp {alignment = 1 : i64} : i16, !llvm.ptr
        %dh = llvm.getelementptr %dp[2] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %hi8, %dh : i8, !llvm.ptr
      }
      scf.yield
    }
    default {
      scf.for %i = %lo to %hi step %c1 : i64 {
        %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %s16 = llvm.load %sp : !llvm.ptr -> i16
        %s = arith.extsi %s16 : i16 to i32
        %c16i = arith.constant 16 : i32
        %v = arith.shli %s, %c16i : i32
        %dp = llvm.getelementptr %body[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %dp {alignment = 1 : i64} : i32, !llvm.ptr
      }
      scf.yield
    }
    return
  }

  func.func @wav_encode_s16(%dst: !llvm.ptr, %cap: i64, %ch: i64, %rate: i64, %bits: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c36 = arith.constant 36 : i64
    %c40 = arith.constant 40 : i64
    %c44 = arith.constant 44 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %riff = arith.constant 1179011410 : i64     // "RIFF"
    %wave = arith.constant 1163280727 : i64     // "WAVE"
    %fmt = arith.constant 544501094 : i64       // "fmt "
    %data = arith.constant 1635017060 : i64     // "data"
    %bok = func.call @bits_ok(%bits) : (i64) -> i1
    %ch1 = arith.cmpi uge, %ch, %c1 : i64
    %ch2 = arith.cmpi ule, %ch, %c2 : i64
    %chok = arith.andi %ch1, %ch2 : i1
    %chs = arith.select %chok, %ch, %c1 : i64
    %rem = arith.remui %n, %chs : i64
    %whole = arith.cmpi eq, %rem, %c0 : i64
    %bps = arith.divui %bits, %c8 : i64
    %dbytes = arith.muli %n, %bps : i64
    %total = arith.addi %dbytes, %c44 : i64
    %fits = arith.cmpi ule, %total, %cap : i64
    %g0 = arith.andi %bok, %chok : i1
    %g1 = arith.andi %g0, %whole : i1
    %good = arith.andi %g1, %fits : i1
    %r = scf.if %good -> (i64) {
      %align = arith.muli %chs, %bps : i64
      %brate = arith.muli %rate, %align : i64
      %rsize = arith.addi %dbytes, %c36 : i64
      func.call @st_le(%dst, %c0, %riff, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c4, %rsize, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c8, %wave, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      %c12 = arith.constant 12 : i64
      func.call @st_le(%dst, %c12, %fmt, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c16, %c16, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c20, %c1, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c22, %chs, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c24, %rate, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c28, %brate, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c32, %align, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c34, %bits, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c36, %data, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @st_le(%dst, %c40, %dbytes, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
      // One typed little-endian store per sample, in the caller: the
      // pass is memory-bound, and 64 Ki-sample chunks as a parallel loop
      // measured 0.75x (test_encpar_pcm, 10 s stereo 24-bit, 882000
      // samples: 912 us serial, 1208 us parallel; 4 vCPUs pinned to host
      // E-cores 12-15 under SCHED_RR, host load 33-37, 2026-12-18).
      %body = llvm.getelementptr %dst[44] : (!llvm.ptr) -> !llvm.ptr, i8
      func.call @enc_s16_range(%body, %src, %c0, %n, %bps) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      scf.yield %total : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // RIFF/WAVE header up to and including the data chunk header for a
  // non-PCM format: fmt chunk of fmtlen bytes (tag, channels, rate,
  // avg bytes/s, align, bits, cbSize = fmtlen - 18, then ext when
  // fmtlen = 20), fact chunk with frames, data chunk of dlen bytes.
  // Returns the data offset.
  func.func private @hdr_nonpcm(%dst: !llvm.ptr, %total: i64, %tag: i64, %ch: i64, %rate: i64, %avg: i64, %align: i64, %bits: i64, %fmtlen: i64, %ext: i64, %frames: i64, %dlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %riff = arith.constant 1179011410 : i64     // "RIFF"
    %wave = arith.constant 1163280727 : i64     // "WAVE"
    %fmt = arith.constant 544501094 : i64       // "fmt "
    %fact = arith.constant 1952670054 : i64     // "fact"
    %data = arith.constant 1635017060 : i64     // "data"
    %rsize = arith.subi %total, %c8 : i64
    func.call @st_le(%dst, %c0, %riff, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st_le(%dst, %c4, %rsize, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st_le(%dst, %c8, %wave, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st_le(%dst, %c12, %fmt, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st_le(%dst, %c16, %fmtlen, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %f = arith.constant 20 : i64
    func.call @st_le(%dst, %f, %tag, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %o22 = arith.constant 22 : i64
    func.call @st_le(%dst, %o22, %ch, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %o24 = arith.constant 24 : i64
    func.call @st_le(%dst, %o24, %rate, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %o28 = arith.constant 28 : i64
    func.call @st_le(%dst, %o28, %avg, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %o32 = arith.constant 32 : i64
    func.call @st_le(%dst, %o32, %align, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %o34 = arith.constant 34 : i64
    func.call @st_le(%dst, %o34, %bits, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %cb = arith.subi %fmtlen, %c18 : i64
    %o36 = arith.constant 36 : i64
    func.call @st_le(%dst, %o36, %cb, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %o38 = arith.constant 38 : i64
    %hasext = arith.cmpi eq, %fmtlen, %c20 : i64
    scf.if %hasext {
      func.call @st_le(%dst, %o38, %ext, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %fe = arith.addi %c20, %fmtlen : i64
    func.call @st_le(%dst, %fe, %fact, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %fe4 = arith.addi %fe, %c4 : i64
    func.call @st_le(%dst, %fe4, %c4, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %fe8 = arith.addi %fe, %c8 : i64
    func.call @st_le(%dst, %fe8, %frames, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %de = arith.addi %fe, %c12 : i64
    func.call @st_le(%dst, %de, %data, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %de4 = arith.addi %de, %c4 : i64
    func.call @st_le(%dst, %de4, %dlen, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %body = arith.addi %de, %c8 : i64
    return %body : i64
  }

  // 1-8 channels, rate 1..2^32 - 1.
  func.func private @enc_args_ok(%ch: i64, %rate: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant 4294967295 : i64
    %a = arith.cmpi uge, %ch, %c1 : i64
    %b = arith.cmpi ule, %ch, %c8 : i64
    %c = arith.cmpi uge, %rate, %c1 : i64
    %d = arith.cmpi ule, %rate, %max : i64
    %ab = arith.andi %a, %b : i1
    %cd = arith.andi %c, %d : i1
    %r = arith.andi %ab, %cd : i1
    return %r : i1
  }

  func.func @wav_encode_g711(%src: !llvm.ptr, %frames: i64, %ch: i64, %rate: i64, %law: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c18 = arith.constant 18 : i64
    %c58 = arith.constant 58 : i64
    %max = arith.constant 4294967295 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %z8 = arith.constant 0 : i8
    %aok = func.call @enc_args_ok(%ch, %rate) : (i64, i64) -> i1
    %lok = arith.cmpi ule, %law, %c1 : i64
    %dlen = arith.muli %frames, %ch : i64
    %pad = arith.andi %dlen, %c1 : i64
    %t0 = arith.addi %dlen, %pad : i64
    %total = arith.addi %t0, %c58 : i64
    %small = arith.cmpi ule, %total, %max : i64
    %k0 = arith.andi %aok, %lok : i1
    %ok = arith.andi %k0, %small : i1
    cf.cond_br %ok, ^room, ^ret(%einval : i64)
  ^room:
    %fits = arith.cmpi ule, %total, %cap : i64
    cf.cond_br %fits, ^write, ^ret(%enospc : i64)
  ^write:
    %isa = arith.cmpi eq, %law, %c1 : i64
    %tag = arith.select %isa, %c6, %c7 : i64
    %avg = arith.muli %rate, %ch : i64
    %body = func.call @hdr_nonpcm(%out, %total, %tag, %ch, %rate, %avg, %ch, %c8, %c18, %c0, %frames, %dlen) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %dp = llvm.getelementptr %out[%body] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = func.call @g711_encode(%src, %dlen, %law, %dp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %haspad = arith.cmpi ne, %pad, %c0 : i64
    scf.if %haspad {
      %pp = llvm.getelementptr %dp[%dlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z8, %pp : i8, !llvm.ptr
    }
    cf.br ^ret(%total : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // ---- IMA ADPCM blocks in parallel -----------------------------------------
  //
  // A block's header restarts the predictor at its first sample but carries
  // the step index over from the previous block, a sequential dependence.
  // It is broken speculatively (rank convergence: Maleki, Musuvathi and
  // Mytkowicz, "Parallelizing Dynamic Programming through Rank
  // Convergence", PPoPP 2014): every block is encoded in parallel from a
  // guessed start index per channel, the index the encoder reaches over the
  // last IMA_WARM samples of the previous block started from index 0 (the
  // index adapts within a few samples); then, in block order, a channel
  // whose guess differs from the actual carried index is re-encoded from
  // the block start, group by group alongside the guessed run, until both
  // reach the same (predictor, index) state, after which the guessed run's
  // output is already right.  The file equals the serial encoder's.

  // Block b's frames into blk (spb frames x ch, the last input frame
  // repeated past the input).
  func.func private @ima_fill(%blk: !llvm.ptr, %src: !llvm.ptr, %frames: i64, %ch: i64, %spb: i64, %b: i64) {
    %c1 = arith.constant 1 : i64
    %fbytes = arith.shli %ch, %c1 : i64
    %first = arith.muli %b, %spb : i64
    %left = arith.subi %frames, %first : i64
    %have = arith.minui %left, %spb : i64
    %so = arith.muli %first, %ch : i64
    %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %hb = arith.muli %have, %fbytes : i64
    "llvm.intr.memcpy"(%blk, %sp, %hb) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lastf = arith.subi %have, %c1 : i64
    %lo = arith.muli %lastf, %ch : i64
    %lp = llvm.getelementptr %blk[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    scf.for %f = %have to %spb step %c1 : i64 {
      %fo = arith.muli %f, %ch : i64
      %fp = llvm.getelementptr %blk[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      "llvm.intr.memcpy"(%fp, %lp, %fbytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // Guessed step index of channel c at the start of block b >= 1: the
  // encoder's index after the last IMA_WARM (32) samples of block b - 1
  // (which lies wholly in the input), started from index 0.
  func.func private @ima_guess(%src: !llvm.ptr, %ch: i64, %spb: i64, %b: i64, %c: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m2 = arith.constant -2 : i64
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %spbm1 = arith.subi %spb, %c1 : i64
    %w0 = arith.minui %spbm1, %c32 : i64
    %w = arith.andi %w0, %m2 : i64
    %end = arith.muli %b, %spb : i64
    %st = arith.subi %end, %w : i64
    %stm1 = arith.subi %st, %c1 : i64
    %po = arith.muli %stm1, %ch : i64
    %pi = arith.addi %po, %c : i64
    %pp = llvm.getelementptr %src[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %p16 = llvm.load %pp : !llvm.ptr -> i16
    %pred = arith.extsi %p16 : i16 to i64
    %state = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %pred, %state : i64, !llvm.ptr
    %ip = llvm.getelementptr %state[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %ip : i64, !llvm.ptr
    %scratch = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %so = arith.muli %st, %ch : i64
    %si = arith.addi %so, %c : i64
    %sp = llvm.getelementptr %src[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %n = func.call @adpcm_encode(%sp, %w, %ch, %scratch, %state) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %idx = llvm.load %ip : !llvm.ptr -> i64
    return %idx : i64
  }

  // Block b from blk: per channel the header {first sample, start index
  // idx0[c]} and the groups; the end index of each channel into idx1[c].
  func.func private @ima_block(%out: !llvm.ptr, %body: i64, %blk: !llvm.ptr, %ch: i64, %spb: i64, %align: i64, %b: i64,
                               %idx0: !llvm.ptr, %idx1: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %state = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %hdrs = arith.muli %ch, %c4 : i64
    %twice = arith.subi %spb, %c1 : i64
    %groups = arith.divui %twice, %c8 : i64
    %bo0 = arith.muli %b, %align : i64
    %bo = arith.addi %body, %bo0 : i64
    scf.for %c = %c0 to %ch step %c1 : i64 {
      %xp = llvm.getelementptr %blk[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %x16 = llvm.load %xp : !llvm.ptr -> i16
      %x = arith.extsi %x16 : i16 to i64
      %c2c = arith.shli %c, %c1 : i64
      %pp = llvm.getelementptr %state[%c2c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %x, %pp : i64, !llvm.ptr
      %i0p = llvm.getelementptr %idx0[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %idx = llvm.load %i0p : !llvm.ptr -> i64
      %ip = llvm.getelementptr %pp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %idx, %ip : i64, !llvm.ptr
      %ho = arith.shli %c, %c2 : i64
      %h = arith.addi %bo, %ho : i64
      func.call @st_le(%out, %h, %x, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
      %h2 = arith.addi %h, %c2 : i64
      func.call @st_le(%out, %h2, %idx, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %gbase = arith.addi %bo, %hdrs : i64
    scf.for %g = %c0 to %groups step %c1 : i64 {
      %g8 = arith.muli %g, %c8 : i64
      %f1 = arith.addi %g8, %c1 : i64
      %fo = arith.muli %f1, %ch : i64
      %go = arith.muli %g, %hdrs : i64
      %gd = arith.addi %gbase, %go : i64
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %si = arith.addi %fo, %c : i64
        %xs = llvm.getelementptr %blk[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %co = arith.shli %c, %c2 : i64
        %d = arith.addi %gd, %co : i64
        %dp = llvm.getelementptr %out[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c2c = arith.shli %c, %c1 : i64
        %st = llvm.getelementptr %state[%c2c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %n = func.call @adpcm_encode(%xs, %c8, %ch, %dp, %st) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      }
    }
    scf.for %c = %c0 to %ch step %c1 : i64 {
      %c2c = arith.shli %c, %c1 : i64
      %c2c1 = arith.addi %c2c, %c1 : i64
      %ip = llvm.getelementptr %state[%c2c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %idx = llvm.load %ip : !llvm.ptr -> i64
      %o = llvm.getelementptr %idx1[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %idx, %o : i64, !llvm.ptr
    }
    return
  }

  // Channel c of block b (in blk) re-encoded from the actual start index
  // act next to the guessed run from guess, until their states meet; the
  // channel's actual end index into *end when they never do.
  func.func private @ima_fix(%out: !llvm.ptr, %body: i64, %blk: !llvm.ptr, %ch: i64, %spb: i64, %align: i64, %b: i64,
                             %c: i64, %act: i64, %guess: i64, %end: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %hdrs = arith.muli %ch, %c4 : i64
    %twice = arith.subi %spb, %c1 : i64
    %groups = arith.divui %twice, %c8 : i64
    %bo0 = arith.muli %b, %align : i64
    %bo = arith.addi %body, %bo0 : i64
    %ho = arith.shli %c, %c2 : i64
    %h = arith.addi %bo, %ho : i64
    %h2 = arith.addi %h, %c2 : i64
    func.call @st_le(%out, %h2, %act, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %xp = llvm.getelementptr %blk[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %x16 = llvm.load %xp : !llvm.ptr -> i16
    %x = arith.extsi %x16 : i16 to i64
    %sa = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %sg = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %scratch = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    llvm.store %x, %sa : i64, !llvm.ptr
    llvm.store %x, %sg : i64, !llvm.ptr
    %sai = llvm.getelementptr %sa[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sgi = llvm.getelementptr %sg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %act, %sai : i64, !llvm.ptr
    llvm.store %guess, %sgi : i64, !llvm.ptr
    %gbase = arith.addi %bo, %hdrs : i64
    %r:2 = scf.while (%g = %c0, %met = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %g, %groups : i64
      %apart = arith.cmpi eq, %met, %c0 : i64
      %go = arith.andi %more, %apart : i1
      scf.condition(%go) %g, %met : i64, i64
    } do {
    ^bb0(%g: i64, %met: i64):
      %g8 = arith.muli %g, %c8 : i64
      %f1 = arith.addi %g8, %c1 : i64
      %fo = arith.muli %f1, %ch : i64
      %si = arith.addi %fo, %c : i64
      %xs = llvm.getelementptr %blk[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %go = arith.muli %g, %hdrs : i64
      %gd = arith.addi %gbase, %go : i64
      %d = arith.addi %gd, %ho : i64
      %dp = llvm.getelementptr %out[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n1 = func.call @adpcm_encode(%xs, %c8, %ch, %dp, %sa) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %n2 = func.call @adpcm_encode(%xs, %c8, %ch, %scratch, %sg) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %pa = llvm.load %sa : !llvm.ptr -> i64
      %pg = llvm.load %sg : !llvm.ptr -> i64
      %ia = llvm.load %sai : !llvm.ptr -> i64
      %ig = llvm.load %sgi : !llvm.ptr -> i64
      %ep = arith.cmpi eq, %pa, %pg : i64
      %ei = arith.cmpi eq, %ia, %ig : i64
      %same = arith.andi %ep, %ei : i1
      %m = arith.extui %same : i1 to i64
      %g1 = arith.addi %g, %c1 : i64
      scf.yield %g1, %m : i64, i64
    }
    %never = arith.cmpi eq, %r#1, %c0 : i64
    scf.if %never {
      %ia = llvm.load %sai : !llvm.ptr -> i64
      llvm.store %ia, %end : i64, !llvm.ptr
    }
    return
  }

  // Every block of an IMA file body (at out[body]); 0 or -ENOMEM.
  func.func private @ima_blocks(%out: !llvm.ptr, %body: i64, %src: !llvm.ptr, %frames: i64, %ch: i64, %spb: i64,
                                %align: i64, %nblk: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nc = arith.muli %nblk, %ch : i64
    %ib0 = arith.shli %nc, %c3 : i64
    %ib = arith.maxui %ib0, %c1 : i64
    %guess = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %ends = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %bsamp = arith.muli %spb, %ch : i64
    %bbytes = arith.shli %bsamp, %c1 : i64
    %fixb = llvm.call @alloc(%bbytes) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %guess, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %ends, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %fixb, %null : !llvm.ptr
    %o0 = arith.ori %n0, %n1 : i1
    %oom = arith.ori %o0, %n2 : i1
    cf.cond_br %oom, ^free(%enomem : i64), ^encode
  ^encode:
    %err = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %err : i64, !llvm.ptr
    work.parallel_for %c0 to %nblk {
    ^bb0(%b: i64):
      %blk = llvm.call @alloc(%bbytes) : (i64) -> !llvm.ptr
      %noblk = llvm.icmp "eq" %blk, %null : !llvm.ptr
      scf.if %noblk {
        llvm.store %enomem, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        func.call @ima_fill(%blk, %src, %frames, %ch, %spb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
        %bc = arith.muli %b, %ch : i64
        %gp = llvm.getelementptr %guess[%bc] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ep = llvm.getelementptr %ends[%bc] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %first = arith.cmpi eq, %b, %c0 : i64
        scf.for %c = %c0 to %ch step %c1 : i64 {
          %g = scf.if %first -> (i64) {
            scf.yield %c0 : i64
          } else {
            %v = func.call @ima_guess(%src, %ch, %spb, %b, %c) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            scf.yield %v : i64
          }
          %gq = llvm.getelementptr %gp[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %g, %gq : i64, !llvm.ptr
        }
        func.call @ima_block(%out, %body, %blk, %ch, %spb, %align, %b, %gp, %ep) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        llvm.call @free(%blk) : (!llvm.ptr) -> ()
      }
      work.parallel_yield
    }
    %e = llvm.load %err atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^fix(%c1 : i64), ^free(%e : i64)
  ^fix(%b: i64):
    // Block order: the carried index is final once block b - 1 is.
    %more = arith.cmpi ult, %b, %nblk : i64
    cf.cond_br %more, ^fixone, ^free(%c0 : i64)
  ^fixone:
    %bc = arith.muli %b, %ch : i64
    %bm1 = arith.subi %b, %c1 : i64
    %pc = arith.muli %bm1, %ch : i64
    %filled = scf.for %c = %c0 to %ch step %c1 iter_args(%fl = %c0) -> (i64) : i64 {
      %pi = arith.addi %pc, %c : i64
      %ap = llvm.getelementptr %ends[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %act = llvm.load %ap : !llvm.ptr -> i64
      %gi = arith.addi %bc, %c : i64
      %gq = llvm.getelementptr %guess[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %g = llvm.load %gq : !llvm.ptr -> i64
      %wrong = arith.cmpi ne, %act, %g : i64
      %fl2 = scf.if %wrong -> (i64) {
        %need = arith.cmpi eq, %fl, %c0 : i64
        scf.if %need {
          func.call @ima_fill(%fixb, %src, %frames, %ch, %spb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
        }
        %eq = llvm.getelementptr %ends[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        func.call @ima_fix(%out, %body, %fixb, %ch, %spb, %align, %b, %c, %act, %g, %eq) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
        scf.yield %c1 : i64
      } else {
        scf.yield %fl : i64
      }
      scf.yield %fl2 : i64
    }
    %b1 = arith.addi %b, %c1 : i64
    cf.br ^fix(%b1 : i64)
  ^free(%r: i64):
    llvm.call @free(%guess) : (!llvm.ptr) -> ()
    llvm.call @free(%ends) : (!llvm.ptr) -> ()
    llvm.call @free(%fixb) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @wav_encode_ima(%src: !llvm.ptr, %frames: i64, %ch: i64, %rate: i64, %align0: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c60 = arith.constant 60 : i64
    %c256 = arith.constant 256 : i64
    %c65535 = arith.constant 65535 : i64
    %max = arith.constant 4294967295 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %aok = func.call @enc_args_ok(%ch, %rate) : (i64, i64) -> i1
    cf.cond_br %aok, ^geometry, ^ret(%einval : i64)
  ^geometry:
    %dflt = arith.muli %ch, %c256 : i64
    %auto = arith.cmpi eq, %align0, %c0 : i64
    %align = arith.select %auto, %dflt, %align0 : i64
    %hdrs = arith.muli %ch, %c4 : i64
    %more = arith.cmpi ugt, %align, %hdrs : i64
    %body0 = arith.subi %align, %hdrs : i64
    %rem = arith.remui %body0, %hdrs : i64
    %whole = arith.cmpi eq, %rem, %c0 : i64
    %a16 = arith.cmpi ule, %align, %c65535 : i64
    %g0 = arith.andi %more, %whole : i1
    %gok = arith.andi %g0, %a16 : i1
    cf.cond_br %gok, ^size, ^ret(%einval : i64)
  ^size:
    %perch = arith.divui %body0, %ch : i64
    %twice = arith.shli %perch, %c1 : i64
    %spb = arith.addi %twice, %c1 : i64
    %f0 = arith.addi %frames, %twice : i64
    %nblk = arith.divui %f0, %spb : i64
    %dlen = arith.muli %nblk, %align : i64
    %total = arith.addi %dlen, %c60 : i64
    %small = arith.cmpi ule, %total, %max : i64
    cf.cond_br %small, ^room, ^ret(%einval : i64)
  ^room:
    %fits = arith.cmpi ule, %total, %cap : i64
    cf.cond_br %fits, ^write, ^ret(%enospc : i64)
  ^write:
    %ar = arith.muli %rate, %align : i64
    %avg = arith.divui %ar, %spb : i64
    %body = func.call @hdr_nonpcm(%out, %total, %c17, %ch, %rate, %avg, %align, %c4, %c20, %spb, %frames, %dlen) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %rb = func.call @ima_blocks(%out, %body, %src, %frames, %ch, %spb, %align, %nblk) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %bok = arith.cmpi eq, %rb, %c0 : i64
    %res = arith.select %bok, %total, %rb : i64
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
