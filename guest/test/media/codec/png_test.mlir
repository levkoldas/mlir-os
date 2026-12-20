// media/codec/png: png_info and png_decode on images written by a Python
// reference encoder: every colour type at several bit depths, tRNS (palette
// alpha and colour keys), Adam7 interlacing, IDAT data split over several
// chunks and scanlines cycling through all five filter types.  The
// expected value is FNV-1a 64 over the 0xAARRGGBB words (little-endian
// bytes) computed from the source samples (16-bit samples keep the high
// byte, low-depth gray scales by 255 / (2^depth - 1)).  Also rejects a
// corrupted CRC, an index past the palette, a missing IEND and a too-small
// output.  Each test returns 0 or the number of the first failed check.
// test_png_8bit_rows: the per-colour-type 8-bit row converters on a 3x2
// palette image with tRNS alpha (zlib-compressed by Python) and a 2x2 RGB
// image with a tRNS colour key, against words computed by the generator.
// test_png_decode_bench: a 1024 x 768 opaque gradient with noise, written
// by png_encode at level 0 (stored deflate blocks, so inflating is a copy)
// with its mARK chunk removed (the IDATs stay one zlib stream, read as an
// ordinary PNG), decodes to its pixels exactly through png.mlir @emit, the
// unfilter / conversion pipeline; prints the best of 5 decodes.
module {
  llvm.func @png_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @png_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @p8_pal("\89\50\4E\47\0D\0A\1A\0A\00\00\00\0D\49\48\44\52\00\00\00\03\00\00\00\02\08\03\00\00\00\AA\AA\96\28\00\00\00\0C\50\4C\54\45\FF\00\00\00\FF\00\00\00\FF\0A\14\1E\22\88\29\04\00\00\00\02\74\52\4E\53\00\80\9B\2B\4E\18\00\00\00\10\49\44\41\54\78\9C\63\60\60\64\62\60\66\64\00\00\00\23\00\08\0B\98\DD\92\00\00\00\00\49\45\4E\44\AE\42\60\82")
  llvm.mlir.global internal constant @p8_pal_px(dense<[16711680, -2147418368, -16776961, -16116706, -2147418368, 16711680]> : tensor<6xi32>) : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @p8_key("\89\50\4E\47\0D\0A\1A\0A\00\00\00\0D\49\48\44\52\00\00\00\02\00\00\00\02\08\02\00\00\00\FD\D4\9A\73\00\00\00\06\74\52\4E\53\00\05\00\06\00\07\3C\AF\61\F0\00\00\00\16\49\44\41\54\78\9C\63\60\65\63\67\64\62\66\60\65\63\67\65\E3\00\00\01\93\00\3E\06\4E\8F\7F\00\00\00\00\49\45\4E\44\AE\42\60\82")
  llvm.mlir.global internal constant @p8_key_px(dense<[329223, -16711165, 329223, -16447992]> : tensor<4xi32>) : !llvm.array<4 x i32>

  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_dec("png: decode 1024x768 RGB unsegmented (emit), best of 5 us \00")
  llvm.mlir.global internal constant @m_mark("mARK")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // 3x2 RGBA 8-bit, IDAT split in three.
  llvm.mlir.global internal constant @png_rgba8("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\03\00\00\00\02\08\06\00\00\00\9Dtf\1A\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\0BIDATx\DAcX\EA{JB\D5`\B7\DD\07\A90\00\00\00\0CIDATl\AE\B0\CE=\C6k\CA\D5z\CC\BF>\F2t\A7\00\00\00\0CIDAT\8F\B8\B8\AD\BD\F5\1F\00~3\0B\01\85f$S\00\00\00\00IEND\AEB`\82") : !llvm.array<138 x i8>
  // 5x3 grayscale 1-bit.
  llvm.mlir.global internal constant @png_gray1("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\05\00\00\00\03\01\00\00\00\00sM\F8U\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\0EIDATx\DAc0`t`r\00\00\01\FE\00\B4\AEY\96,\00\00\00\00IEND\AEB`\82") : !llvm.array<93 x i8>
  // 4x2 indexed 2-bit, tRNS alpha for two entries.
  llvm.mlir.global internal constant @png_pal2("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\04\00\00\00\02\02\03\00\00\00\02\C6\95\F0\00\00\00\0CPLTE\0A\14\1E(2<FPZ\C8d\00\B2\1B\C2_\00\00\00\02tRNS\00\80\9B+N\18\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\0CIDATx\DAc\F8\CD\F8\12\00\03\E0\01\E6\81\FD\F3A\00\00\00\00IEND\AEB`\82") : !llvm.array<129 x i8>
  // 3x3 grayscale 16-bit, tRNS key = the centre pixel.
  llvm.mlir.global internal constant @png_gray16("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\03\00\00\00\03\10\00\00\00\00#\D36 \00\00\00\02tRNS\FD\7F\17;>e\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\1EIDATx\DAc\88\E1\AA\F9\A5\F9\82q\E6\AE\94\A3\9Bb\99|\84\A7\BD-\9B\07\00`\0E\09rSRi<\00\00\00\00IEND\AEB`\82") : !llvm.array<123 x i8>
  // 9x9 RGB 8-bit, Adam7 interlaced.
  llvm.mlir.global internal constant @png_rgb8i("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\09\00\00\00\09\08\02\00\00\01\18\F4\A1\D1\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\01\11IDATx\DA\01\06\01\F9\FE\00<\D6T\B1\0B\EC\01\1D\7Fa\84\A6\1A\02\FE\E9#\03\0Es\E3\04I4\AF\E5Q\0C8w\FB\00\D7\14'!\1F\9E\01\0Bi\B9\9D\09\AA\02\DC\A5g=\D4r\03Mvw`U\C7`\F8\1A{\A9(\FB\BEP\04\0Eh3GMO\80\C3\F9\F6\1C\BD b\D9\00\AFM\FA\A0\AE\B3/\8A\F2\E4\91\C5\01\06\F8]D\DE`\9F\F2\0E\0D\05T\02\81\FD\F5\017\DBl\EE\A7\84\00U\03\E9P\C4\1C\D6L\9C8\0F~\87}\04aKEU\91X\8C\D1\01\0A\81\04\00\B5V;\FC\1Eo\93B~\CB\C8\FE)U\E5\CD\8EF\DC\8E\D4\B7\C2vM*Z\01\E1S8\CD\C7\FCR3\FF\BA\C0\F1\B0\B3(\17\F1nq\8D\81\07\B0\BA\FE\B16\02-\BBWCj/\B0\97\7F\00\1CL\CA\B4\A4\E3\FB\AE\05\C2\BA\B7=H\CF\C7\C9\03yeN\C3.\08A~\84\ED\B4\90\CE\9E&\8E\E1\CA`*\CDt\FC\DD\CA\A6\AD\93E{\C9\C6\D2\C0\B6\00\00\00\00IEND\AEB`\82") : !llvm.array<352 x i8>
  // 2x2 grayscale+alpha 16-bit.
  llvm.mlir.global internal constant @png_ga16("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\02\00\00\00\02\10\04\00\00\00\88/\19\EC\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\1AIDATx\DAc\B8\ED\AFZ\90\F3t6+\A3\DD\12\7F\E1\DA\1B\BF\14\01B*\07f\C4@\19[\00\00\00\00IEND\AEB`\82") : !llvm.array<105 x i8>
  // 3x1 RGB 16-bit, tRNS key = the last pixel.
  llvm.mlir.global internal constant @png_rgb16k("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\03\00\00\00\01\10\02\00\00\00\C4\12_\A0\00\00\00\06tRNS\F9zSYr\8AE\E8s\17\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\1BIDATx\DAch\9C\EE\E6\F6\BE\BA \D7\C0\F0\F4\8B\9FU\C1\91E]\00U,\09\1B\EE\82<5\00\00\00\00IEND\AEB`\82") : !llvm.array<124 x i8>
  // 5x5 grayscale 4-bit, Adam7 interlaced.
  llvm.mlir.global internal constant @png_gray4i("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\05\00\00\00\05\04\00\00\00\01\1A\F3\A4\AE\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00$IDATx\DAc\08`\BC\C0T\C1|\80%\81\81\8F\81\F1\16\D3\15\E6\87,\D9\E6|\0C\A7&\19\00\00b'\07\A60\DB\C8\7F\00\00\00\00IEND\AEB`\82") : !llvm.array<115 x i8>
  // The first image with iend's crc corrupted.
  llvm.mlir.global internal constant @png_badcrc("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\03\00\00\00\02\08\06\00\00\00\9Dtf\1A\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\0BIDATx\DAcX\EA{JB\D5`\B7\DD\07\A90\00\00\00\0CIDATl\AE\B0\CE=\C6k\CA\D5z\CC\BF>\F2t\A7\00\00\00\0CIDAT\8F\B8\B8\AD\BD\F5\1F\00~3\0B\01\85f$S\00\00\00\00IENE\AEB`\82") : !llvm.array<138 x i8>
  // 1x1 indexed, index 1 with a one-entry palette.
  llvm.mlir.global internal constant @png_badidx("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\01\00\00\00\01\08\03\00\00\00(\CB4\BB\00\00\00\03PLTE\01\02\03\0D\87d\D5\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\0AIDATx\DAc`\04\00\00\03\00\02\E6}\A7g\00\00\00\00IEND\AEB`\82") : !llvm.array<104 x i8>
  // The first image without its iend chunk.
  llvm.mlir.global internal constant @png_short("\89PNG\0D\0A\1A\0A\00\00\00\0DIHDR\00\00\00\03\00\00\00\02\08\06\00\00\00\9Dtf\1A\00\00\00\0AtEXtComment\00r0\008K\ED\00\00\00\0BIDATx\DAcX\EA{JB\D5`\B7\DD\07\A90\00\00\00\0CIDATl\AE\B0\CE=\C6k\CA\D5z\CC\BF>\F2t\A7\00\00\00\0CIDAT\8F\B8\B8\AD\BD\F5\1F\00~3\0B\01\85f$S") : !llvm.array<126 x i8>

  // Decodes and hashes; codes base + 1 (pixel count), base + 2 (hash).
  func.func private @check(%acc: i64, %buf: !llvm.ptr, %len: i64, %n: i64, %want: i64, %base: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %bytes = arith.muli %n, %c4 : i64
    %out = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %r = llvm.call @png_decode(%buf, %len, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect_eq(%acc, %r, %n, %k1) : (i64, i64, i64, i64) -> i64
    %h = llvm.call @fnv1a64(%out, %bytes) : (!llvm.ptr, i64) -> i64
    %k2 = arith.addi %base, %c2 : i64
    %a2 = func.call @t_expect_eq(%a1, %h, %want, %k2) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  func.func @test_png_rgba8() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_rgba8 : !llvm.ptr
    %len = arith.constant 138 : i64
    %n = arith.constant 6 : i64
    %want = arith.constant 9125647525060106186 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_gray1() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_gray1 : !llvm.ptr
    %len = arith.constant 93 : i64
    %n = arith.constant 15 : i64
    %want = arith.constant 2482766914007354080 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_pal2() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_pal2 : !llvm.ptr
    %len = arith.constant 129 : i64
    %n = arith.constant 8 : i64
    %want = arith.constant 4405764758610162374 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_gray16() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_gray16 : !llvm.ptr
    %len = arith.constant 123 : i64
    %n = arith.constant 9 : i64
    %want = arith.constant -7839144371971919706 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_rgb8i() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_rgb8i : !llvm.ptr
    %len = arith.constant 352 : i64
    %n = arith.constant 81 : i64
    %want = arith.constant -2377671427805276160 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_ga16() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_ga16 : !llvm.ptr
    %len = arith.constant 105 : i64
    %n = arith.constant 4 : i64
    %want = arith.constant -5718086119170151481 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_rgb16k() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_rgb16k : !llvm.ptr
    %len = arith.constant 124 : i64
    %n = arith.constant 3 : i64
    %want = arith.constant 2751290449042821508 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_gray4i() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @png_gray4i : !llvm.ptr
    %len = arith.constant 115 : i64
    %n = arith.constant 25 : i64
    %want = arith.constant -5438885954520772495 : i64
    %r = func.call @check(%c0, %buf, %len, %n, %want, %c0) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_png_reject() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %out = llvm.alloca %c1 x !llvm.array<6 x i32> : (i64) -> !llvm.ptr
    %bc = llvm.mlir.addressof @png_badcrc : !llvm.ptr
    %bcl = arith.constant 138 : i64
    %r1 = llvm.call @png_decode(%bc, %bcl, %out, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %bi = llvm.mlir.addressof @png_badidx : !llvm.ptr
    %bil = arith.constant 104 : i64
    %r2 = llvm.call @png_decode(%bi, %bil, %out, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %sh = llvm.mlir.addressof @png_short : !llvm.ptr
    %shl = arith.constant 126 : i64
    %r3 = llvm.call @png_decode(%sh, %shl, %out, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %einval, %c3) : (i64, i64, i64, i64) -> i64
    // The 3x2 image with room for 5 pixels.
    %ok = llvm.mlir.addressof @png_rgba8 : !llvm.ptr
    %okl = arith.constant 138 : i64
    %r4 = llvm.call @png_decode(%ok, %okl, %out, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %einval, %c4) : (i64, i64, i64, i64) -> i64
    // png_info: 3 x 2, depth 8, colour type 6, not interlaced.
    %info = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %ri = llvm.call @png_info(%ok, %okl, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %ri, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %w = llvm.load %info : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ct = llvm.load %p3 : !llvm.ptr -> i64
    %a6 = func.call @t_expect_eq(%a5, %w, %c3, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %ct, %c6, %c6) : (i64, i64, i64, i64) -> i64
    return %a7 : i64
  }

  func.func @test_png_decode_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c33 = arith.constant 33 : i64
    %c15 = arith.constant 15 : i64
    %c255 = arith.constant 255 : i64
    %c1000 = arith.constant 1000 : i64
    %w = arith.constant 1024 : i64
    %h = arith.constant 768 : i64
    %cap = arith.constant 8388608 : i64
    %opaque = arith.constant 4278190080 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %max = arith.constant 9223372036854775807 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %src = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %png = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    // Gradient rows (r by x, g by y, b by x + y) with 4 bits of noise.
    %xe = scf.for %i = %c0 to %n step %c1 iter_args(%x = %c1) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %nz = arith.shrui %x2, %c33 : i64
      %noise = arith.andi %nz, %c15 : i64
      %px = arith.remui %i, %w : i64
      %py = arith.divui %i, %w : i64
      %r0 = arith.shrui %px, %c2 : i64
      %g0 = arith.divui %py, %c3 : i64
      %b0 = arith.addi %r0, %g0 : i64
      %r1 = arith.addi %r0, %noise : i64
      %r = arith.andi %r1, %c255 : i64
      %g = arith.andi %g0, %c255 : i64
      %b = arith.andi %b0, %c255 : i64
      %rs = arith.shli %r, %c16 : i64
      %gs = arith.shli %g, %c8 : i64
      %rg = arith.ori %rs, %gs : i64
      %rgb = arith.ori %rg, %b : i64
      %v = arith.ori %rgb, %opaque : i64
      %v32 = arith.trunci %v : i64 to i32
      %q = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v32, %q : i32, !llvm.ptr
      scf.yield %x2 : i64
    }
    %len0 = llvm.call @png_encode(%src, %w, %h, %c0, %png, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %eok = arith.cmpi sgt, %len0, %c0 : i64
    %a0 = arith.select %eok, %c0, %c1 : i64
    // Signature (8) and IHDR (25), then the 18-byte mARK chunk (its type
    // at 37): removed.
    %c18 = arith.constant 18 : i64
    %c37 = arith.constant 37 : i64
    %c51 = arith.constant 51 : i64
    %tp = llvm.getelementptr %png[%c37] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mk = llvm.mlir.addressof @m_mark : !llvm.ptr
    %d = llvm.call @memcmp(%tp, %mk, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %marked0 = arith.cmpi eq, %d, %z32 : i32
    %marked = arith.andi %eok, %marked0 : i1
    %a1 = func.call @t_expect(%a0, %marked, %c4) : (i64, i1, i64) -> i64
    %lenp = scf.if %marked -> (i64) {
      %to = llvm.getelementptr %png[%c33] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %from = llvm.getelementptr %png[%c51] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rest = arith.subi %len0, %c51 : i64
      %mv = llvm.call @memmove(%to, %from, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %l = arith.subi %len0, %c18 : i64
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    %want = llvm.call @fnv1a64(%src, %nb) : (!llvm.ptr, i64) -> i64
    %bt:2 = scf.for %k = %c0 to %c5 step %c1 iter_args(%best = %max, %acc = %a1) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %got = llvm.call @png_decode(%png, %lenp, %dst, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %best, %dt : i64
      %e2 = func.call @t_expect_eq(%acc, %got, %n, %c2) : (i64, i64, i64, i64) -> i64
      %hh = llvm.call @fnv1a64(%dst, %nb) : (!llvm.ptr, i64) -> i64
      %e3 = func.call @t_expect_eq(%e2, %hh, %want, %c3) : (i64, i64, i64, i64) -> i64
      scf.yield %b1, %e3 : i64, i64
    }
    %m0 = llvm.mlir.addressof @m_dec : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    %us = arith.divui %bt#0, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%png) : (!llvm.ptr) -> ()
    return %bt#1 : i64
  }

  func.func @test_png_8bit_rows() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c97 = arith.constant 97 : i64
    %c111 = arith.constant 111 : i64
    %out = llvm.alloca %c6 x i32 : (i64) -> !llvm.ptr
    %pp = llvm.mlir.addressof @p8_pal : !llvm.ptr
    %pw = llvm.mlir.addressof @p8_pal_px : !llvm.ptr
    %n1 = llvm.call @png_decode(%pp, %c111, %out, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c6, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @t_memeq(%out, %pw, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %e1, %c2) : (i64, i1, i64) -> i64
    %kp = llvm.mlir.addressof @p8_key : !llvm.ptr
    %kw = llvm.mlir.addressof @p8_key_px : !llvm.ptr
    %n2 = llvm.call @png_decode(%kp, %c97, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %n2, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_memeq(%out, %kw, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %e2, %c4) : (i64, i1, i64) -> i64
    return %a4 : i64
  }
}
