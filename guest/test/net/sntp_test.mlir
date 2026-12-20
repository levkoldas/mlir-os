// Tests for net/sntp: NTP timestamp conversion, SNTPv4 message encoding
// and validation, offset/delay arithmetic and the civil clock's step/slew
// and frequency estimation driven with synthetic monotonic times.  Vectors
// were computed on the host in Python; each test returns the 1-based index
// of its first failing check, 0 when all pass.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @ntp_from_unix_ns(i64) -> i64
  func.func private @ntp_to_unix_ns(i64) -> i64
  func.func private @sntp_build_query(!llvm.ptr, i64, i64) -> i64
  func.func private @sntp_parse_reply(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @sntp_offset(i64, i64, i64, i64) -> i64
  func.func private @sntp_delay(i64, i64, i64, i64) -> i64
  func.func private @civil_apply(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @civil_at(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @q_expect("\23\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\23\45\67\89\AB\CD\EF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_ok("\24\02\06\EC\00\00\01\23\00\00\04\56\47\50\53\00\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_org("\24\02\06\EC\00\00\01\23\00\00\04\56\47\50\53\00\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EE\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_mode3("\23\02\06\EC\00\00\01\23\00\00\04\56\47\50\53\00\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_li3("\E4\02\06\EC\00\00\01\23\00\00\04\56\47\50\53\00\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_kod("\24\00\06\EC\00\00\01\23\00\00\04\56\47\50\53\00\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_deny("\E4\00\06\EC\00\00\01\23\00\00\04\56\44\45\4E\59\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_rstr("\E4\00\06\EC\00\00\01\23\00\00\04\56\52\53\54\52\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_rate("\E4\00\06\EC\00\00\01\23\00\00\04\56\52\41\54\45\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_s16("\24\10\06\EC\00\00\01\23\00\00\04\56\47\50\53\00\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\E8\FE\6F\80\0D\0E\56\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rp_t3z("\24\02\06\EC\00\00\01\23\00\00\04\56\47\50\53\00\E8\FE\6F\00\00\00\00\00\E8\FE\6F\80\00\AB\CD\EF\E8\FE\6F\80\0C\CC\CC\CD\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}

  func.func private @memeq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i32
    %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %d, %c0 : i32
    return %e : i1
  }

  // NTP <-> Unix ns (RFC 5905 §6): 1700000000.123456789 s = 0xE8FE6F801F9ADD37 and back; era 1 (seconds 1, fraction 1/2) = 2085978497.5 s; 0xFFFFFFFF.0 = 2085978495 s; Unix 0 = 2208988800 << 32.
  func.func @test_sntp_timestamps() -> i64 attributes {test.pure} {
    %f0 = arith.constant 0 : i64
    %k1 = arith.constant 1700000000123456789 : i64
    %r2 = func.call @ntp_from_unix_ns(%k1) : (i64) -> i64
    %k3 = arith.constant -1657765016749023945 : i64
    %c4 = arith.cmpi eq, %r2, %k3 : i64
    %k5 = arith.constant 1 : i64
    %f6 = func.call @t_expect(%f0, %c4, %k5) : (i64, i1, i64) -> i64
    %k7 = arith.constant -1657765016749023945 : i64
    %r8 = func.call @ntp_to_unix_ns(%k7) : (i64) -> i64
    %k9 = arith.constant 1700000000123456789 : i64
    %c10 = arith.cmpi eq, %r8, %k9 : i64
    %k11 = arith.constant 2 : i64
    %f12 = func.call @t_expect(%f6, %c10, %k11) : (i64, i1, i64) -> i64
    %k13 = arith.constant 6442450944 : i64
    %r14 = func.call @ntp_to_unix_ns(%k13) : (i64) -> i64
    %k15 = arith.constant 2085978497500000000 : i64
    %c16 = arith.cmpi eq, %r14, %k15 : i64
    %k17 = arith.constant 3 : i64
    %f18 = func.call @t_expect(%f12, %c16, %k17) : (i64, i1, i64) -> i64
    %k19 = arith.constant -4294967296 : i64
    %r20 = func.call @ntp_to_unix_ns(%k19) : (i64) -> i64
    %k21 = arith.constant 2085978495000000000 : i64
    %c22 = arith.cmpi eq, %r20, %k21 : i64
    %k23 = arith.constant 4 : i64
    %f24 = func.call @t_expect(%f18, %c22, %k23) : (i64, i1, i64) -> i64
    %k25 = arith.constant 0 : i64
    %r26 = func.call @ntp_from_unix_ns(%k25) : (i64) -> i64
    %k27 = arith.constant -8959209420479266816 : i64
    %c28 = arith.cmpi eq, %r26, %k27 : i64
    %k29 = arith.constant 5 : i64
    %f30 = func.call @t_expect(%f24, %c28, %k29) : (i64, i1, i64) -> i64
    %k31 = arith.constant -8959209420479266816 : i64
    %r32 = func.call @ntp_to_unix_ns(%k31) : (i64) -> i64
    %k33 = arith.constant 0 : i64
    %c34 = arith.cmpi eq, %r32, %k33 : i64
    %k35 = arith.constant 6 : i64
    %f36 = func.call @t_expect(%f30, %c34, %k35) : (i64, i1, i64) -> i64
    return %f36 : i64
  }

  // sntp_build_query: 0x23 (LI 0, VN 4, mode 3), zeros, transmit timestamp at 40 (RFC 5905 §8); cap 47 -> -EMSGSIZE.
  func.func @test_sntp_query() -> i64 attributes {test.pure} {
    %f0 = arith.constant 0 : i64
    %k1 = arith.constant 64 : i64
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 170 : i8
    %k4 = arith.constant 64 : i64
    %x5 = llvm.call @memset(%r2, %k3, %k4) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %k6 = arith.constant 64 : i64
    %k7 = arith.constant 81985529216486895 : i64
    %r8 = func.call @sntp_build_query(%r2, %k6, %k7) : (!llvm.ptr, i64, i64) -> i64
    %k9 = arith.constant 48 : i64
    %c10 = arith.cmpi eq, %r8, %k9 : i64
    %k11 = arith.constant 1 : i64
    %f12 = func.call @t_expect(%f0, %c10, %k11) : (i64, i1, i64) -> i64
    %a13 = llvm.mlir.addressof @q_expect : !llvm.ptr
    %k14 = arith.constant 48 : i64
    %r15 = func.call @memeq(%r2, %a13, %k14) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k16 = arith.constant 2 : i64
    %f17 = func.call @t_expect(%f12, %r15, %k16) : (i64, i1, i64) -> i64
    %k18 = arith.constant 47 : i64
    %k19 = arith.constant 1 : i64
    %r20 = func.call @sntp_build_query(%r2, %k18, %k19) : (!llvm.ptr, i64, i64) -> i64
    %k21 = arith.constant -90 : i64
    %c22 = arith.cmpi eq, %r20, %k21 : i64
    %k23 = arith.constant 3 : i64
    %f24 = func.call @t_expect(%f17, %c22, %k23) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    return %f24 : i64
  }

  // sntp_parse_reply: valid mode-4 reply yields T2/T3; foreign (origin mismatch, mode 3, 47 bytes) -> -EAGAIN; LI 3, stratum 0 with an unknown kiss code, stratum 16, zero transmit -> -EIO; kiss codes DENY / RSTR -> -EACCES, RATE -> -EBUSY.
  func.func @test_sntp_reply() -> i64 attributes {test.pure} {
    %f0 = arith.constant 0 : i64
    %k1 = layout.size @sntp_times
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %a3 = llvm.mlir.addressof @rp_ok : !llvm.ptr
    %k4 = arith.constant 48 : i64
    %k5 = arith.constant -1657765017268007441 : i64
    %r6 = func.call @sntp_parse_reply(%a3, %k4, %k5, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k7 = arith.constant 0 : i64
    %c8 = arith.cmpi eq, %r6, %k7 : i64
    %k9 = arith.constant 1 : i64
    %f10 = func.call @t_expect(%f0, %c8, %k9) : (i64, i1, i64) -> i64
    %l11 = layout.load %r2, @sntp_times::@t2 : !llvm.ptr -> i64
    %k12 = arith.constant -1657765017064518451 : i64
    %c13 = arith.cmpi eq, %l11, %k12 : i64
    %k14 = arith.constant 2 : i64
    %f15 = func.call @t_expect(%f10, %c13, %k14) : (i64, i1, i64) -> i64
    %l18 = layout.load %r2, @sntp_times::@t3 : !llvm.ptr -> i64
    %k19 = arith.constant -1657765017060223484 : i64
    %c20 = arith.cmpi eq, %l18, %k19 : i64
    %k21 = arith.constant 3 : i64
    %f22 = func.call @t_expect(%f15, %c20, %k21) : (i64, i1, i64) -> i64
    %a23 = llvm.mlir.addressof @rp_ok : !llvm.ptr
    %k24 = arith.constant 47 : i64
    %k25 = arith.constant -1657765017268007441 : i64
    %r26 = func.call @sntp_parse_reply(%a23, %k24, %k25, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k27 = arith.constant -11 : i64
    %c28 = arith.cmpi eq, %r26, %k27 : i64
    %k29 = arith.constant 4 : i64
    %f30 = func.call @t_expect(%f22, %c28, %k29) : (i64, i1, i64) -> i64
    %a31 = llvm.mlir.addressof @rp_org : !llvm.ptr
    %k32 = arith.constant 48 : i64
    %k33 = arith.constant -1657765017268007441 : i64
    %r34 = func.call @sntp_parse_reply(%a31, %k32, %k33, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k35 = arith.constant -11 : i64
    %c36 = arith.cmpi eq, %r34, %k35 : i64
    %k37 = arith.constant 5 : i64
    %f38 = func.call @t_expect(%f30, %c36, %k37) : (i64, i1, i64) -> i64
    %a39 = llvm.mlir.addressof @rp_mode3 : !llvm.ptr
    %k40 = arith.constant 48 : i64
    %k41 = arith.constant -1657765017268007441 : i64
    %r42 = func.call @sntp_parse_reply(%a39, %k40, %k41, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k43 = arith.constant -11 : i64
    %c44 = arith.cmpi eq, %r42, %k43 : i64
    %k45 = arith.constant 6 : i64
    %f46 = func.call @t_expect(%f38, %c44, %k45) : (i64, i1, i64) -> i64
    %a47 = llvm.mlir.addressof @rp_li3 : !llvm.ptr
    %k48 = arith.constant 48 : i64
    %k49 = arith.constant -1657765017268007441 : i64
    %r50 = func.call @sntp_parse_reply(%a47, %k48, %k49, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k51 = arith.constant -5 : i64
    %c52 = arith.cmpi eq, %r50, %k51 : i64
    %k53 = arith.constant 7 : i64
    %f54 = func.call @t_expect(%f46, %c52, %k53) : (i64, i1, i64) -> i64
    %a55 = llvm.mlir.addressof @rp_kod : !llvm.ptr
    %k56 = arith.constant 48 : i64
    %k57 = arith.constant -1657765017268007441 : i64
    %r58 = func.call @sntp_parse_reply(%a55, %k56, %k57, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k59 = arith.constant -5 : i64
    %c60 = arith.cmpi eq, %r58, %k59 : i64
    %k61 = arith.constant 8 : i64
    %f62 = func.call @t_expect(%f54, %c60, %k61) : (i64, i1, i64) -> i64
    %a63 = llvm.mlir.addressof @rp_s16 : !llvm.ptr
    %k64 = arith.constant 48 : i64
    %k65 = arith.constant -1657765017268007441 : i64
    %r66 = func.call @sntp_parse_reply(%a63, %k64, %k65, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k67 = arith.constant -5 : i64
    %c68 = arith.cmpi eq, %r66, %k67 : i64
    %k69 = arith.constant 9 : i64
    %f70 = func.call @t_expect(%f62, %c68, %k69) : (i64, i1, i64) -> i64
    %a71 = llvm.mlir.addressof @rp_t3z : !llvm.ptr
    %k72 = arith.constant 48 : i64
    %k73 = arith.constant -1657765017268007441 : i64
    %r74 = func.call @sntp_parse_reply(%a71, %k72, %k73, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k75 = arith.constant -5 : i64
    %c76 = arith.cmpi eq, %r74, %k75 : i64
    %k77 = arith.constant 10 : i64
    %f78 = func.call @t_expect(%f70, %c76, %k77) : (i64, i1, i64) -> i64
    // Kiss-o'-Death codes (LI 3, stratum 0, RFC 5905 §7.4): DENY and RSTR
    // stop the client (-EACCES), RATE slows it (-EBUSY).
    %a79 = llvm.mlir.addressof @rp_deny : !llvm.ptr
    %r80 = func.call @sntp_parse_reply(%a79, %k72, %k73, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k81 = arith.constant -13 : i64
    %c82 = arith.cmpi eq, %r80, %k81 : i64
    %k83 = arith.constant 11 : i64
    %f84 = func.call @t_expect(%f78, %c82, %k83) : (i64, i1, i64) -> i64
    %a85 = llvm.mlir.addressof @rp_rstr : !llvm.ptr
    %r86 = func.call @sntp_parse_reply(%a85, %k72, %k73, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %c87 = arith.cmpi eq, %r86, %k81 : i64
    %k88 = arith.constant 12 : i64
    %f89 = func.call @t_expect(%f84, %c87, %k88) : (i64, i1, i64) -> i64
    %a90 = llvm.mlir.addressof @rp_rate : !llvm.ptr
    %r91 = func.call @sntp_parse_reply(%a90, %k72, %k73, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k92 = arith.constant -16 : i64
    %c93 = arith.cmpi eq, %r91, %k92 : i64
    %k94 = arith.constant 13 : i64
    %f95 = func.call @t_expect(%f89, %c93, %k94) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    return %f95 : i64
  }

  // RFC 5905 §8 offset ((T2-T1)+(T3-T4))/2 and delay (T4-T1)-(T3-T2) in ns, truncating toward zero.
  func.func @test_sntp_offset_delay() -> i64 attributes {test.pure} {
    %f0 = arith.constant 0 : i64
    %k1 = arith.constant 1700000000000000000 : i64
    %k2 = arith.constant 1700000000050000007 : i64
    %k3 = arith.constant 1700000000051000007 : i64
    %k4 = arith.constant 1700000000030000000 : i64
    %r5 = func.call @sntp_offset(%k1, %k2, %k3, %k4) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 35500007 : i64
    %c7 = arith.cmpi eq, %r5, %k6 : i64
    %k8 = arith.constant 1 : i64
    %f9 = func.call @t_expect(%f0, %c7, %k8) : (i64, i1, i64) -> i64
    %r10 = func.call @sntp_delay(%k1, %k2, %k3, %k4) : (i64, i64, i64, i64) -> i64
    %k11 = arith.constant 29000000 : i64
    %c12 = arith.cmpi eq, %r10, %k11 : i64
    %k13 = arith.constant 2 : i64
    %f14 = func.call @t_expect(%f9, %c12, %k13) : (i64, i1, i64) -> i64
    %k15 = arith.constant 1700000000000000000 : i64
    %k16 = arith.constant 1699999999919999999 : i64
    %k17 = arith.constant 1699999999920249999 : i64
    %k18 = arith.constant 1700000000020000000 : i64
    %r19 = func.call @sntp_offset(%k15, %k16, %k17, %k18) : (i64, i64, i64, i64) -> i64
    %k20 = arith.constant -89875001 : i64
    %c21 = arith.cmpi eq, %r19, %k20 : i64
    %k22 = arith.constant 3 : i64
    %f23 = func.call @t_expect(%f14, %c21, %k22) : (i64, i1, i64) -> i64
    %r24 = func.call @sntp_delay(%k15, %k16, %k17, %k18) : (i64, i64, i64, i64) -> i64
    %k25 = arith.constant 19750000 : i64
    %c26 = arith.cmpi eq, %r24, %k25 : i64
    %k27 = arith.constant 4 : i64
    %f28 = func.call @t_expect(%f23, %c26, %k27) : (i64, i1, i64) -> i64
    %k29 = arith.constant 0 : i64
    %k30 = arith.constant -3 : i64
    %k31 = arith.constant 10 : i64
    %k32 = arith.constant 12 : i64
    %r33 = func.call @sntp_offset(%k29, %k30, %k31, %k32) : (i64, i64, i64, i64) -> i64
    %k34 = arith.constant -2 : i64
    %c35 = arith.cmpi eq, %r33, %k34 : i64
    %k36 = arith.constant 5 : i64
    %f37 = func.call @t_expect(%f28, %c35, %k36) : (i64, i1, i64) -> i64
    %r38 = func.call @sntp_delay(%k29, %k30, %k31, %k32) : (i64, i64, i64, i64) -> i64
    %k39 = arith.constant -1 : i64
    %c40 = arith.cmpi eq, %r38, %k39 : i64
    %k41 = arith.constant 6 : i64
    %f42 = func.call @t_expect(%f37, %c40, %k41) : (i64, i1, i64) -> i64
    return %f42 : i64
  }

  // Civil clock: unsynchronised -> -ENODATA; first update steps; 64 us offset after 64 s slews at 500 ppm and sets freq 1000 ppb; 200 ms steps; 100 ms after 64 s clamps freq to 500 ppm; -10 ms during an unfinished slew keeps freq and slews down.  Reference values from a Python model.
  func.func @test_sntp_civil() -> i64 attributes {test.pure} {
    %f0 = arith.constant 0 : i64
    %k1 = layout.size @sntp_civil
    %r2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 5000000000 : i64
    %r4 = func.call @civil_at(%r2, %k3) : (!llvm.ptr, i64) -> i64
    %k5 = arith.constant -61 : i64
    %c6 = arith.cmpi eq, %r4, %k5 : i64
    %k7 = arith.constant 1 : i64
    %f8 = func.call @t_expect(%f0, %c6, %k7) : (i64, i1, i64) -> i64
    %k9 = arith.constant 10000000000 : i64
    %k10 = arith.constant 10000000000 : i64
    %k11 = arith.constant 1700000000000000000 : i64
    %r12 = func.call @civil_apply(%r2, %k9, %k10, %k11) : (!llvm.ptr, i64, i64, i64) -> i64
    %k13 = arith.constant 0 : i64
    %c14 = arith.cmpi eq, %r12, %k13 : i64
    %k15 = arith.constant 2 : i64
    %f16 = func.call @t_expect(%f8, %c14, %k15) : (i64, i1, i64) -> i64
    %k17 = arith.constant 10000000000 : i64
    %r18 = func.call @civil_at(%r2, %k17) : (!llvm.ptr, i64) -> i64
    %k19 = arith.constant 1700000010000000000 : i64
    %c20 = arith.cmpi eq, %r18, %k19 : i64
    %k21 = arith.constant 3 : i64
    %f22 = func.call @t_expect(%f16, %c20, %k21) : (i64, i1, i64) -> i64
    %k23 = arith.constant 11000000000 : i64
    %r24 = func.call @civil_at(%r2, %k23) : (!llvm.ptr, i64) -> i64
    %k25 = arith.constant 1700000011000000000 : i64
    %c26 = arith.cmpi eq, %r24, %k25 : i64
    %k27 = arith.constant 4 : i64
    %f28 = func.call @t_expect(%f22, %c26, %k27) : (i64, i1, i64) -> i64
    %k29 = arith.constant 74000000000 : i64
    %k30 = arith.constant 1700000074000000000 : i64
    %k31 = arith.constant 64000 : i64
    %r32 = func.call @civil_apply(%r2, %k29, %k30, %k31) : (!llvm.ptr, i64, i64, i64) -> i64
    %k33 = arith.constant 1 : i64
    %c34 = arith.cmpi eq, %r32, %k33 : i64
    %k35 = arith.constant 5 : i64
    %f36 = func.call @t_expect(%f28, %c34, %k35) : (i64, i1, i64) -> i64
    %k37 = arith.constant 74064000000 : i64
    %r38 = func.call @civil_at(%r2, %k37) : (!llvm.ptr, i64) -> i64
    %k39 = arith.constant 1700000074064032064 : i64
    %c40 = arith.cmpi eq, %r38, %k39 : i64
    %k41 = arith.constant 6 : i64
    %f42 = func.call @t_expect(%f36, %c40, %k41) : (i64, i1, i64) -> i64
    %k43 = arith.constant 75000000000 : i64
    %r44 = func.call @civil_at(%r2, %k43) : (!llvm.ptr, i64) -> i64
    %k45 = arith.constant 1700000075000065000 : i64
    %c46 = arith.cmpi eq, %r44, %k45 : i64
    %k47 = arith.constant 7 : i64
    %f48 = func.call @t_expect(%f42, %c46, %k47) : (i64, i1, i64) -> i64
    %k49 = arith.constant 74128000000 : i64
    %r50 = func.call @civil_at(%r2, %k49) : (!llvm.ptr, i64) -> i64
    %k51 = arith.constant 1700000074128064128 : i64
    %c52 = arith.cmpi eq, %r50, %k51 : i64
    %k53 = arith.constant 8 : i64
    %f54 = func.call @t_expect(%f48, %c52, %k53) : (i64, i1, i64) -> i64
    %k55 = arith.constant 84000000000 : i64
    %r56 = func.call @civil_at(%r2, %k55) : (!llvm.ptr, i64) -> i64
    %k57 = arith.constant 1700000084000074000 : i64
    %c58 = arith.cmpi eq, %r56, %k57 : i64
    %k59 = arith.constant 9 : i64
    %f60 = func.call @t_expect(%f54, %c58, %k59) : (i64, i1, i64) -> i64
    %k61 = arith.constant 138000000000 : i64
    %k62 = arith.constant 1700000138000128000 : i64
    %k63 = arith.constant 200000000 : i64
    %r64 = func.call @civil_apply(%r2, %k61, %k62, %k63) : (!llvm.ptr, i64, i64, i64) -> i64
    %k65 = arith.constant 0 : i64
    %c66 = arith.cmpi eq, %r64, %k65 : i64
    %k67 = arith.constant 10 : i64
    %f68 = func.call @t_expect(%f60, %c66, %k67) : (i64, i1, i64) -> i64
    %k69 = arith.constant 138000000000 : i64
    %r70 = func.call @civil_at(%r2, %k69) : (!llvm.ptr, i64) -> i64
    %k71 = arith.constant 1700000138200128000 : i64
    %c72 = arith.cmpi eq, %r70, %k71 : i64
    %k73 = arith.constant 11 : i64
    %f74 = func.call @t_expect(%f68, %c72, %k73) : (i64, i1, i64) -> i64
    %k75 = arith.constant 202000000000 : i64
    %k76 = arith.constant 1700000202200192000 : i64
    %k77 = arith.constant 100000000 : i64
    %r78 = func.call @civil_apply(%r2, %k75, %k76, %k77) : (!llvm.ptr, i64, i64, i64) -> i64
    %k79 = arith.constant 1 : i64
    %c80 = arith.cmpi eq, %r78, %k79 : i64
    %k81 = arith.constant 12 : i64
    %f82 = func.call @t_expect(%f74, %c80, %k81) : (i64, i1, i64) -> i64
    %k83 = arith.constant 203000000000 : i64
    %r84 = func.call @civil_at(%r2, %k83) : (!llvm.ptr, i64) -> i64
    %k85 = arith.constant 1700000203201192000 : i64
    %c86 = arith.cmpi eq, %r84, %k85 : i64
    %k87 = arith.constant 13 : i64
    %f88 = func.call @t_expect(%f82, %c86, %k87) : (i64, i1, i64) -> i64
    %k89 = arith.constant 266000000000 : i64
    %k90 = arith.constant 1700000266264192000 : i64
    %k91 = arith.constant -10000000 : i64
    %r92 = func.call @civil_apply(%r2, %k89, %k90, %k91) : (!llvm.ptr, i64, i64, i64) -> i64
    %k93 = arith.constant 1 : i64
    %c94 = arith.cmpi eq, %r92, %k93 : i64
    %k95 = arith.constant 14 : i64
    %f96 = func.call @t_expect(%f88, %c94, %k95) : (i64, i1, i64) -> i64
    %k97 = arith.constant 267000000000 : i64
    %r98 = func.call @civil_at(%r2, %k97) : (!llvm.ptr, i64) -> i64
    %k99 = arith.constant 1700000267264192000 : i64
    %c100 = arith.cmpi eq, %r98, %k99 : i64
    %k101 = arith.constant 15 : i64
    %f102 = func.call @t_expect(%f96, %c100, %k101) : (i64, i1, i64) -> i64
    %k103 = arith.constant 300000000000 : i64
    %r104 = func.call @civil_at(%r2, %k103) : (!llvm.ptr, i64) -> i64
    %k105 = arith.constant 1700000300271192000 : i64
    %c106 = arith.cmpi eq, %r104, %k105 : i64
    %k107 = arith.constant 16 : i64
    %f108 = func.call @t_expect(%f102, %c106, %k107) : (i64, i1, i64) -> i64
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    return %f108 : i64
  }
}
