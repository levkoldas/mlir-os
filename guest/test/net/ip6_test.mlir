// IPv6 / ICMPv6 / ND tests (net/ip6.mlir).  Each returns 0 on success or
// the number of the first failed check.  Reference values were computed on
// the host (Python, RFC 1071 sum over the RFC 8200 §8.1 pseudo-header).
//
// test_ip6_walk      extension header walk (RFC 8200 §4): HBH + DestOpts
//                    with an unknown skippable option + atomic fragment
//                    -> UDP at 64 named by the byte at 56; a real fragment
//                    stops at 56 named at 48; unknown option actions 01 /
//                    10 / 11 / 00 (discard, Parameter Problem code 2 at 42
//                    always / unless multicast, skip); Routing with
//                    segments left 1 (code 0 at 42) and 0 (skipped); HBH
//                    after DestOpts (code 1 at 40); a header past the end;
//                    an overrunning PadN; No Next Header.
// test_ip6_nd        NS with SLLA, NA (S|O) with TLLA, RS with SLLA and a
//                    DAD NS: exact bytes and checksums 0x7222, 0x8bea,
//                    0x71b5, 0xc402; a filled-in checksum verifies to 0;
//                    solicited-node groups; nd_opt_find hits, misses and
//                    malformed options (length 0, truncated, overrun).
// test_ip6_csum      ICMPv6 echo 2001:db8::1 -> ::2, id 0x0102, seq 1,
//                    "ring0-ping0\0": checksum 0x036a, verifies, detects a
//                    flipped bit; UDP 1234 -> 5678 "ring0-udp6": 0x92bc.
// test_ip6_stable_addr  RFC 7217 identifiers for MAC 52:54:00:12:34:56 and
//                    the secret 00..1f: fe80::379f:b303:4358:eb91,
//                    2001:db8:1:2:ad3c:7d23:dbfe:e00d (DAD_Counter 0) and
//                    ...:171c:c9a4:619b:fec1 (1), /48 rejected; the
//                    solicited-node group and its MAC.
// test_ip6_mld       MLDv2 group record bytes; multicast filtering in ip6_rx.
// test_ip6_nd_live   (case net) prefix lifetimes, NUD to unreachable and
//                    an answer to an MLD General Query on the live stack.
// test_ip6_hdr       fixed header bytes; walk of a bare UDP packet.
// test_ip6_reasm     three fragments of a 40-byte UDP datagram fe80::1 ->
//                    ff02::1 delivered 3rd, 1st, 2nd through ip6_rx: the
//                    first two are held, the last returns the 94-byte frame
//                    with the exact IPv6 header + datagram, l4_off 54,
//                    proto 17, l4_len 40, nh_off 20, flags IPv6 |
//                    reassembled | multicast.
// test_ip6_secret_stored (case https) the RFC 7217 secret is the stored
//                    system object although the network starts next to
//                    the store mount.
// test_ip6_overlap   fragments [0,16) [8,24) [24,40) of one datagram: the
//                    overlap discards it (RFC 5722), nothing is returned.
module {
  llvm.func @pkt_pullup(!llvm.ptr) -> !llvm.ptr
  llvm.mlir.global internal constant @wA("\60\00\00\00\00\24\00\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\3C\00\01\00\00\00\00\00\2C\00\07\02\AA\BB\01\00\11\00\00\00\12\34\56\78\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wB("\60\00\00\00\00\24\00\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\3C\00\01\00\00\00\00\00\2C\00\07\02\AA\BB\01\00\11\00\00\09\12\34\56\78\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wC1("\60\00\00\00\00\14\00\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\00\47\00\01\02\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wC2("\60\00\00\00\00\14\00\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\00\87\00\01\02\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wC3("\60\00\00\00\00\14\00\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\00\C7\00\01\02\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wC4("\60\00\00\00\00\14\00\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\00\07\00\01\02\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wD1("\60\00\00\00\00\14\2B\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\00\04\01\00\00\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wD2("\60\00\00\00\00\14\2B\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\00\04\00\00\00\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wE("\60\00\00\00\00\1C\3C\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\04\00\00\00\00\11\00\01\04\00\00\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wF("\60\00\00\00\00\0C\3C\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\01\01\04\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wG("\60\00\00\00\00\14\3C\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\11\00\01\05\00\00\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @wH("\60\00\00\00\00\0C\3B\40\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\02\03\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @f1("\33\33\00\00\00\01\52\54\00\AA\BB\CC\86\DD\60\00\00\00\00\18\2C\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\11\00\00\01\A1\B2\C3\D4\03\E8\07\D0\00\28\00\00\40\41\42\43\44\45\46\47") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @f2("\33\33\00\00\00\01\52\54\00\AA\BB\CC\86\DD\60\00\00\00\00\18\2C\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\11\00\00\11\A1\B2\C3\D4\48\49\4A\4B\4C\4D\4E\4F\50\51\52\53\54\55\56\57") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @f3("\33\33\00\00\00\01\52\54\00\AA\BB\CC\86\DD\60\00\00\00\00\10\2C\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\11\00\00\20\A1\B2\C3\D4\58\59\5A\5B\5C\5D\5E\5F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @whole("\60\00\00\00\00\28\11\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\03\E8\07\D0\00\28\00\00\40\41\42\43\44\45\46\47\48\49\4A\4B\4C\4D\4E\4F\50\51\52\53\54\55\56\57\58\59\5A\5B\5C\5D\5E\5F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o1("\33\33\00\00\00\01\52\54\00\AA\BB\CC\86\DD\60\00\00\00\00\18\2C\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\11\00\00\01\0B\AD\F0\0D\03\E8\07\D0\00\28\00\00\40\41\42\43\44\45\46\47") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o2("\33\33\00\00\00\01\52\54\00\AA\BB\CC\86\DD\60\00\00\00\00\18\2C\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\11\00\00\09\0B\AD\F0\0D\40\41\42\43\44\45\46\47\48\49\4A\4B\4C\4D\4E\4F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @o3("\33\33\00\00\00\01\52\54\00\AA\BB\CC\86\DD\60\00\00\00\00\18\2C\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\11\00\00\18\0B\AD\F0\0D\50\51\52\53\54\55\56\57\58\59\5A\5B\5C\5D\5E\5F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @mac("\52\54\00\12\34\56") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @t1("\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ll("\FE\80\00\00\00\00\00\00\50\54\00\FF\FE\12\34\56") {addr_space = 0 : i32}
  // RFC 7217 identifiers for @mac and the secret 00 01 .. 1f (SHA-256 of
  // prefix || MAC || DAD_Counter || secret, computed on the host).
  llvm.mlir.global internal constant @sec7217("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ll7217("\FE\80\00\00\00\00\00\00\37\9F\B3\03\43\58\EB\91") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @g7217("\20\01\0D\B8\00\01\00\02\AD\3C\7D\23\DB\FE\E0\0D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @g7217b("\20\01\0D\B8\00\01\00\02\17\1C\C9\A4\61\9B\FE\C1") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @snm7217("\FF\02\00\00\00\00\00\00\00\00\00\01\FF\58\EB\91") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @mmac7217("\33\33\FF\58\EB\91") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @mld1("\04\00\00\00\FF\02\00\00\00\00\00\00\00\00\00\01\FF\58\EB\91") {addr_space = 0 : i32}
  // Frames from fe80::99 (52:54:00:99:99:99): an RA (router lifetime 0,
  // SLLA, PIO 2001:db8:ffff:1::/64 L A valid 4 s preferred 2 s), an
  // MLDv2 General Query (Maximum Response Code 100 ms), UDP to the
  // unjoined group ff02::1:ff00:abcd and to all-nodes.
  llvm.mlir.global internal constant @ra99("\33\33\00\00\00\01\52\54\00\99\99\99\86\DD\60\00\00\00\00\38\3A\FF\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\99\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\86\00\00\00\40\00\00\00\00\00\00\00\00\00\00\00\01\01\52\54\00\99\99\99\03\04\40\C0\00\00\00\04\00\00\00\02\00\00\00\00\20\01\0D\B8\FF\FF\00\01\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @q99("\33\33\00\00\00\01\52\54\00\99\99\99\86\DD\60\00\00\00\00\1C\3A\01\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\99\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\82\00\00\00\00\64\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\02\7D\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @u_nojoin("\33\33\FF\00\AB\CD\52\54\00\99\99\99\86\DD\60\00\00\00\00\10\11\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\99\FF\02\00\00\00\00\00\00\00\00\00\01\FF\00\AB\CD\03\E8\07\D0\00\10\00\00\41\42\43\44\45\46\47\48") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @u_all("\33\33\FF\00\AB\CD\52\54\00\99\99\99\86\DD\60\00\00\00\00\10\11\40\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\99\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01\03\E8\07\D0\00\10\00\00\41\42\43\44\45\46\47\48") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ll99("\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\99") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @in99("\20\01\0D\B8\FF\FF\00\01\00\00\00\00\00\00\00\05") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @snm_t1("\FF\02\00\00\00\00\00\00\00\00\00\01\FF\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @snm_ll("\FF\02\00\00\00\00\00\00\00\00\00\01\FF\12\34\56") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @allr("\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @unspec("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ns("\87\00\00\00\00\00\00\00\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01\01\01\52\54\00\12\34\56") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @na("\88\00\00\00\60\00\00\00\FE\80\00\00\00\00\00\00\50\54\00\FF\FE\12\34\56\02\01\52\54\00\12\34\56") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rs("\85\00\00\00\00\00\00\00\01\01\52\54\00\12\34\56") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dad("\87\00\00\00\00\00\00\00\FE\80\00\00\00\00\00\00\50\54\00\FF\FE\12\34\56") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bad1("\01\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bad3("\03\04\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @opts2("\05\01\00\00\00\00\05\DC\01\01\52\54\00\12\34\56") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @src("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dst("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @payload("\72\69\6E\67\30\2D\70\69\6E\67\30\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @echo_hdr("\80\00\00\00\01\02\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @udp("\04\D2\16\2E\00\12\00\00\72\69\6E\67\30\2D\75\64\70\36") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hdrv("\60\00\00\00\00\08\11\40\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\01\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @llpfx("\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @gpfx("\20\01\0D\B8\00\01\00\02\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}

  llvm.func @ip6_walk(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ip6_rx(!llvm.ptr) -> !llvm.ptr
  llvm.func @ip6_hdr_build(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @ip6_l4_csum(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @ip6_stable_addr(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mc_record(i1, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ip6_stat(i64) -> i64
  llvm.func @icmp6_input(!llvm.ptr)
  llvm.func @ip6_wait_ll(i64) -> i64
  llvm.func @icmp6_ping(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @net_addr_at(i64, !llvm.ptr) -> i64
  llvm.func @route_lookup(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_diag("ip6 nd_live: NUD probes, unreachable: \00") {addr_space = 0 : i32}
  llvm.func @ip6_snm(!llvm.ptr, !llvm.ptr)
  llvm.func @ip6_mcast_mac(!llvm.ptr, !llvm.ptr)
  llvm.func @icmp6_echo_build(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @nd_build_ns(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @nd_build_na(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @nd_build_rs(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @nd_opt_find(!llvm.ptr, i64, i64) -> i64
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @sysobj_get(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @k_secret6("ip6.secret")
  llvm.mlir.global internal constant @skip_nostore("ip6: no store\00")

  // Keeps the first failure: acc if already set, else code when !ok.
  func.func private @t_chk(%acc: i64, %ok: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %fresh = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.xori %ok, %t : i1
    %set = arith.andi %fresh, %bad : i1
    %r = arith.select %set, %code, %acc : i64
    return %r : i64
  }

  func.func private @t_eq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %z = arith.constant 0 : i32
    %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r = arith.cmpi eq, %d, %z : i32
    return %r : i1
  }

  func.func private @t_ld(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // ip6_walk(p, len) == want and, by mode, out[0..2] == (w0, w1, w2)
  // (mode 1) or out[3..4] == (w3, w4) (mode 2).
  func.func private @t_walk(%p: !llvm.ptr, %len: i64, %want: i64, %mode: i64, %w0: i64, %w1: i64, %w2: i64, %w3: i64, %w4: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %out = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %r = llvm.call @ip6_walk(%p, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %o0 = func.call @t_ld(%out, %c0) : (!llvm.ptr, i64) -> i64
    %o1 = func.call @t_ld(%out, %c8) : (!llvm.ptr, i64) -> i64
    %o2 = func.call @t_ld(%out, %c16) : (!llvm.ptr, i64) -> i64
    %o3 = func.call @t_ld(%out, %c24) : (!llvm.ptr, i64) -> i64
    %o4 = func.call @t_ld(%out, %c32) : (!llvm.ptr, i64) -> i64
    %e0 = arith.cmpi eq, %o0, %w0 : i64
    %e1 = arith.cmpi eq, %o1, %w1 : i64
    %e2 = arith.cmpi eq, %o2, %w2 : i64
    %e3 = arith.cmpi eq, %o3, %w3 : i64
    %e4 = arith.cmpi eq, %o4, %w4 : i64
    %a01 = arith.andi %e0, %e1 : i1
    %a012 = arith.andi %a01, %e2 : i1
    %a34 = arith.andi %e3, %e4 : i1
    %m1 = arith.cmpi eq, %mode, %c1 : i64
    %m2 = arith.cmpi eq, %mode, %c2 : i64
    %t = arith.constant true
    %s1 = arith.select %m1, %a012, %t : i1
    %s2 = arith.select %m2, %a34, %t : i1
    %er = arith.cmpi eq, %r, %want : i64
    %x = arith.andi %er, %s1 : i1
    %ok = arith.andi %x, %s2 : i1
    return %ok : i1
  }

  // A received frame: copy of g (n bytes) with l3_off 14.
  func.func private @t_frame(%g: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %d = llvm.call @pkt_put(%p, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %u = llvm.call @memcpy(%d, %g, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %q = llvm.getelementptr %p[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c14, %q : i64, !llvm.ptr
    return %p : !llvm.ptr
  }

  // ip6_rx of a copy of g is null (held or discarded).
  func.func private @t_rx_null(%g: !llvm.ptr, %n: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @t_frame(%g, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @ip6_rx(%p) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %r, %null : !llvm.ptr
    %some = llvm.icmp "ne" %r, %null : !llvm.ptr
    scf.if %some {
      llvm.call @pkt_free(%r) : (!llvm.ptr) -> ()
    }
    return %none : i1
  }

  func.func @test_ip6_walk() -> i64 {
    %k0 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %k11 = arith.constant 11 : i64
    %k12 = arith.constant 12 : i64
    %k17 = arith.constant 17 : i64
    %k40 = arith.constant 40 : i64
    %k42 = arith.constant 42 : i64
    %k44 = arith.constant 44 : i64
    %k48 = arith.constant 48 : i64
    %k52 = arith.constant 52 : i64
    %k56 = arith.constant 56 : i64
    %k60 = arith.constant 60 : i64
    %k64 = arith.constant 64 : i64
    %k68 = arith.constant 68 : i64
    %k76 = arith.constant 76 : i64
    %acc0 = arith.constant 0 : i64
    %g1 = llvm.mlir.addressof @wA : !llvm.ptr
    %ok1 = func.call @t_walk(%g1, %k76, %k0, %k1, %k17, %k64, %k56, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc1 = func.call @t_chk(%acc0, %ok1, %k1) : (i64, i1, i64) -> i64
    %g2 = llvm.mlir.addressof @wB : !llvm.ptr
    %ok2 = func.call @t_walk(%g2, %k76, %k1, %k1, %k44, %k56, %k48, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc2 = func.call @t_chk(%acc1, %ok2, %k2) : (i64, i1, i64) -> i64
    %g3 = llvm.mlir.addressof @wC1 : !llvm.ptr
    %ok3 = func.call @t_walk(%g3, %k60, %k2, %k0, %k0, %k0, %k0, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc3 = func.call @t_chk(%acc2, %ok3, %k3) : (i64, i1, i64) -> i64
    %g4 = llvm.mlir.addressof @wC2 : !llvm.ptr
    %ok4 = func.call @t_walk(%g4, %k60, %k3, %k2, %k0, %k0, %k0, %k42, %k2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc4 = func.call @t_chk(%acc3, %ok4, %k4) : (i64, i1, i64) -> i64
    %g5 = llvm.mlir.addressof @wC3 : !llvm.ptr
    %ok5 = func.call @t_walk(%g5, %k60, %k4, %k2, %k0, %k0, %k0, %k42, %k2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc5 = func.call @t_chk(%acc4, %ok5, %k5) : (i64, i1, i64) -> i64
    %g6 = llvm.mlir.addressof @wC4 : !llvm.ptr
    %ok6 = func.call @t_walk(%g6, %k60, %k0, %k1, %k17, %k48, %k40, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc6 = func.call @t_chk(%acc5, %ok6, %k6) : (i64, i1, i64) -> i64
    %g7 = llvm.mlir.addressof @wD1 : !llvm.ptr
    %ok7 = func.call @t_walk(%g7, %k60, %k3, %k2, %k0, %k0, %k0, %k42, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc7 = func.call @t_chk(%acc6, %ok7, %k7) : (i64, i1, i64) -> i64
    %g8 = llvm.mlir.addressof @wD2 : !llvm.ptr
    %ok8 = func.call @t_walk(%g8, %k60, %k0, %k1, %k17, %k48, %k40, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc8 = func.call @t_chk(%acc7, %ok8, %k8) : (i64, i1, i64) -> i64
    %g9 = llvm.mlir.addressof @wE : !llvm.ptr
    %ok9 = func.call @t_walk(%g9, %k68, %k3, %k2, %k0, %k0, %k0, %k40, %k1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc9 = func.call @t_chk(%acc8, %ok9, %k9) : (i64, i1, i64) -> i64
    %g10 = llvm.mlir.addressof @wF : !llvm.ptr
    %ok10 = func.call @t_walk(%g10, %k52, %k5, %k0, %k0, %k0, %k0, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc10 = func.call @t_chk(%acc9, %ok10, %k10) : (i64, i1, i64) -> i64
    %g11 = llvm.mlir.addressof @wG : !llvm.ptr
    %ok11 = func.call @t_walk(%g11, %k60, %k2, %k0, %k0, %k0, %k0, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc11 = func.call @t_chk(%acc10, %ok11, %k11) : (i64, i1, i64) -> i64
    %g12 = llvm.mlir.addressof @wH : !llvm.ptr
    %ok12 = func.call @t_walk(%g12, %k52, %k2, %k0, %k0, %k0, %k0, %k0, %k0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %acc12 = func.call @t_chk(%acc11, %ok12, %k12) : (i64, i1, i64) -> i64
    return %acc12 : i64
  }

  // Writes checksum cs into buf+2 and recomputes over the message.
  func.func private @t_fill_verify(%s: !llvm.ptr, %d: !llvm.ptr, %proto: i64, %buf: !llvm.ptr, %n: i64, %cs: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %p2 = llvm.getelementptr %buf[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%p2, %cs) : (!llvm.ptr, i64) -> ()
    %v = llvm.call @ip6_l4_csum(%s, %d, %proto, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    return %ok : i1
  }

  // Builder result n == want_len, bytes == g, checksum from s to d == cs
  // and the filled-in message verifies.
  func.func private @t_msg(%buf: !llvm.ptr, %n: i64, %want_len: i64, %g: !llvm.ptr, %s: !llvm.ptr, %d: !llvm.ptr, %cs: i64) -> i1 {
    %c58 = arith.constant 58 : i64
    %false = arith.constant false
    %el = arith.cmpi eq, %n, %want_len : i64
    %r = scf.if %el -> (i1) {
      %eb = func.call @t_eq(%buf, %g, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v = llvm.call @ip6_l4_csum(%s, %d, %c58, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ec = arith.cmpi eq, %v, %cs : i64
      %fv = func.call @t_fill_verify(%s, %d, %c58, %buf, %n, %cs) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
      %a = arith.andi %eb, %ec : i1
      %b = arith.andi %a, %fv : i1
      scf.yield %b : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func @test_ip6_nd() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c96 = arith.constant 96 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %cs_ns = arith.constant 29218 : i64
    %cs_na = arith.constant 35818 : i64
    %cs_rs = arith.constant 29109 : i64
    %cs_dad = arith.constant 50178 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %snm = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %mac = llvm.mlir.addressof @mac : !llvm.ptr
    %t1 = llvm.mlir.addressof @t1 : !llvm.ptr
    %ll = llvm.mlir.addressof @ll : !llvm.ptr
    %allr = llvm.mlir.addressof @allr : !llvm.ptr
    %unspec = llvm.mlir.addressof @unspec : !llvm.ptr
    // NS for fe80::1 from our link-local address, to ff02::1:ff00:1.
    llvm.call @ip6_snm(%t1, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
    %gst1 = llvm.mlir.addressof @snm_t1 : !llvm.ptr
    %ok1 = func.call @t_eq(%snm, %gst1, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_chk(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %n2 = llvm.call @nd_build_ns(%buf, %t1, %mac) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %gns = llvm.mlir.addressof @ns : !llvm.ptr
    %ok2 = func.call @t_msg(%buf, %n2, %c32, %gns, %ll, %snm, %cs_ns) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_chk(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    %opts = llvm.getelementptr %buf[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %f3 = llvm.call @nd_opt_find(%opts, %c8, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %f3, %c0 : i64
    %a3 = func.call @t_chk(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    %f4 = llvm.call @nd_opt_find(%opts, %c8, %c2) : (!llvm.ptr, i64, i64) -> i64
    %ok4 = arith.cmpi eq, %f4, %m1 : i64
    %a4 = func.call @t_chk(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
    // Solicited, override NA for our address to fe80::1.
    %n5 = llvm.call @nd_build_na(%buf, %ll, %c96, %mac) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %gna = llvm.mlir.addressof @na : !llvm.ptr
    %ok5 = func.call @t_msg(%buf, %n5, %c32, %gna, %ll, %t1, %cs_na) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %a5 = func.call @t_chk(%a4, %ok5, %c5) : (i64, i1, i64) -> i64
    // RS to all-routers.
    %n6 = llvm.call @nd_build_rs(%buf, %mac) : (!llvm.ptr, !llvm.ptr) -> i64
    %grs = llvm.mlir.addressof @rs : !llvm.ptr
    %ok6 = func.call @t_msg(%buf, %n6, %c16, %grs, %ll, %allr, %cs_rs) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %a6 = func.call @t_chk(%a5, %ok6, %c6) : (i64, i1, i64) -> i64
    // DAD probe: from ::, no SLLA, to ff02::1:ff12:3456.
    llvm.call @ip6_snm(%ll, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
    %gsll = llvm.mlir.addressof @snm_ll : !llvm.ptr
    %ok7 = func.call @t_eq(%snm, %gsll, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a7 = func.call @t_chk(%a6, %ok7, %c7) : (i64, i1, i64) -> i64
    %n8 = llvm.call @nd_build_ns(%buf, %ll, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %gdad = llvm.mlir.addressof @dad : !llvm.ptr
    %ok8 = func.call @t_msg(%buf, %n8, %c24, %gdad, %unspec, %snm, %cs_dad) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %a8 = func.call @t_chk(%a7, %ok8, %c8) : (i64, i1, i64) -> i64
    // Options: MTU then SLLA; malformed lists.
    %o2 = llvm.mlir.addressof @opts2 : !llvm.ptr
    %f9 = llvm.call @nd_opt_find(%o2, %c16, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ok9 = arith.cmpi eq, %f9, %c8 : i64
    %a9 = func.call @t_chk(%a8, %ok9, %c9) : (i64, i1, i64) -> i64
    %f10 = llvm.call @nd_opt_find(%o2, %c16, %c5) : (!llvm.ptr, i64, i64) -> i64
    %ok10 = arith.cmpi eq, %f10, %c0 : i64
    %a10 = func.call @t_chk(%a9, %ok10, %c10) : (i64, i1, i64) -> i64
    %f11 = llvm.call @nd_opt_find(%o2, %c16, %c3) : (!llvm.ptr, i64, i64) -> i64
    %ok11 = arith.cmpi eq, %f11, %m1 : i64
    %a11 = func.call @t_chk(%a10, %ok11, %c11) : (i64, i1, i64) -> i64
    %b1 = llvm.mlir.addressof @bad1 : !llvm.ptr
    %f12 = llvm.call @nd_opt_find(%b1, %c2, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ok12 = arith.cmpi eq, %f12, %einval : i64
    %a12 = func.call @t_chk(%a11, %ok12, %c12) : (i64, i1, i64) -> i64
    %f13 = llvm.call @nd_opt_find(%b1, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ok13 = arith.cmpi eq, %f13, %einval : i64
    %a13 = func.call @t_chk(%a12, %ok13, %c13) : (i64, i1, i64) -> i64
    %b3 = llvm.mlir.addressof @bad3 : !llvm.ptr
    %f14 = llvm.call @nd_opt_find(%b3, %c8, %c3) : (!llvm.ptr, i64, i64) -> i64
    %ok14 = arith.cmpi eq, %f14, %einval : i64
    %a14 = func.call @t_chk(%a13, %ok14, %c14) : (i64, i1, i64) -> i64
    // The SLLA of a valid list is found even after a malformed search.
    %f15 = llvm.call @nd_opt_find(%o2, %c16, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ok15 = arith.cmpi eq, %f15, %c8 : i64
    %a15 = func.call @t_chk(%a14, %ok15, %c15) : (i64, i1, i64) -> i64
    return %a15 : i64
  }

  func.func @test_ip6_csum() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c58 = arith.constant 58 : i64
    %id = arith.constant 258 : i64
    %cs_echo = arith.constant 874 : i64
    %cs_udp = arith.constant 37564 : i64
    %buf = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %src = llvm.mlir.addressof @src : !llvm.ptr
    %dst = llvm.mlir.addressof @dst : !llvm.ptr
    %pl = llvm.mlir.addressof @payload : !llvm.ptr
    %n = llvm.call @icmp6_echo_build(%buf, %id, %c1, %pl, %c12) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi eq, %n, %c20 : i64
    %a1 = func.call @t_chk(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %eh = llvm.mlir.addressof @echo_hdr : !llvm.ptr
    %ok2 = func.call @t_eq(%buf, %eh, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_chk(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    %v = llvm.call @ip6_l4_csum(%src, %dst, %c58, %buf, %c20) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok3 = arith.cmpi eq, %v, %cs_echo : i64
    %a3 = func.call @t_chk(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    %ok4 = func.call @t_fill_verify(%src, %dst, %c58, %buf, %c20, %v) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
    %a4 = func.call @t_chk(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
    // One flipped bit in the payload no longer verifies.
    %p19 = llvm.getelementptr %buf[%c19] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p19 : !llvm.ptr -> i8
    %one = arith.constant 1 : i8
    %bx = arith.xori %b, %one : i8
    llvm.store %bx, %p19 : i8, !llvm.ptr
    %v2 = llvm.call @ip6_l4_csum(%src, %dst, %c58, %buf, %c20) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok5 = arith.cmpi ne, %v2, %c0 : i64
    %a5 = func.call @t_chk(%a4, %ok5, %c5) : (i64, i1, i64) -> i64
    %udp = llvm.mlir.addressof @udp : !llvm.ptr
    %u = llvm.call @ip6_l4_csum(%src, %dst, %c17, %udp, %c18) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok6 = arith.cmpi eq, %u, %cs_udp : i64
    %c6 = arith.constant 6 : i64
    %a6 = func.call @t_chk(%a5, %ok6, %c6) : (i64, i1, i64) -> i64
    return %a6 : i64
  }

  func.func @test_ip6_stable_addr() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %buf = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %snm = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %mac = llvm.mlir.addressof @mac : !llvm.ptr
    %sec = llvm.mlir.addressof @sec7217 : !llvm.ptr
    %llp = llvm.mlir.addressof @llpfx : !llvm.ptr
    %r1 = llvm.call @ip6_stable_addr(%llp, %c64, %mac, %c0, %sec, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ll = llvm.mlir.addressof @ll7217 : !llvm.ptr
    %e1 = func.call @t_eq(%buf, %ll, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %z1 = arith.cmpi eq, %r1, %c0 : i64
    %ok1 = arith.andi %e1, %z1 : i1
    %a1 = func.call @t_chk(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %gp = llvm.mlir.addressof @gpfx : !llvm.ptr
    %r2 = llvm.call @ip6_stable_addr(%gp, %c64, %mac, %c0, %sec, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ga = llvm.mlir.addressof @g7217 : !llvm.ptr
    %ok2 = func.call @t_eq(%buf, %ga, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_chk(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    // The next DAD_Counter gives another identifier.
    %r3 = llvm.call @ip6_stable_addr(%gp, %c64, %mac, %c1, %sec, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %gb = llvm.mlir.addressof @g7217b : !llvm.ptr
    %ok3 = func.call @t_eq(%buf, %gb, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_chk(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    %r4 = llvm.call @ip6_stable_addr(%gp, %c48, %mac, %c0, %sec, %snm) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok4 = arith.cmpi eq, %r4, %einval : i64
    %a4 = func.call @t_chk(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
    llvm.call @ip6_snm(%ll, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
    %gs = llvm.mlir.addressof @snm7217 : !llvm.ptr
    %ok5 = func.call @t_eq(%snm, %gs, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a5 = func.call @t_chk(%a4, %ok5, %c5) : (i64, i1, i64) -> i64
    llvm.call @ip6_mcast_mac(%snm, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    %mm = llvm.mlir.addressof @mmac7217 : !llvm.ptr
    %ok6 = func.call @t_eq(%buf, %mm, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a6 = func.call @t_chk(%a5, %ok6, %c6) : (i64, i1, i64) -> i64
    return %a6 : i64
  }

  // MLDv2 group record bytes (RFC 3810 §5.2.4, net/igmp.mlir mc_record):
  // CHANGE_TO_EXCLUDE_MODE for ff02::1:ff58:eb91, no sources.  ip6_rx drops a datagram for a group not
  // joined (ip6_stat 23) and keeps one for all-nodes.
  func.func @test_ip6_mld() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c23 = arith.constant 23 : i64
    %c28 = arith.constant 28 : i64
    %c70 = arith.constant 70 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<32 x i8> : (i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @snm7217 : !llvm.ptr
    %true6 = arith.constant true
    %c20r = arith.constant 20 : i64
    %n = llvm.call @mc_record(%true6, %buf, %c4, %g, %null, %c0) : (i1, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %want = llvm.mlir.addressof @mld1 : !llvm.ptr
    %l28 = arith.cmpi eq, %n, %c20r : i64
    %eq = func.call @t_eq(%buf, %want, %c20r) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok1 = arith.andi %l28, %eq : i1
    %a1 = func.call @t_chk(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %d0 = llvm.call @ip6_stat(%c23) : (i64) -> i64
    %u1 = llvm.mlir.addressof @u_nojoin : !llvm.ptr
    %ok2 = func.call @t_rx_null(%u1, %c70) : (!llvm.ptr, i64) -> i1
    %a2 = func.call @t_chk(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    %d1 = llvm.call @ip6_stat(%c23) : (i64) -> i64
    %dd = arith.subi %d1, %d0 : i64
    %ok3 = arith.cmpi eq, %dd, %c1 : i64
    %a3 = func.call @t_chk(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    %u2 = llvm.mlir.addressof @u_all : !llvm.ptr
    %kept = func.call @t_rx_null(%u2, %c70) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %ok4 = arith.xori %kept, %true : i1
    %a4 = func.call @t_chk(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
    return %a4 : i64
  }

  // A crafted ICMPv6 frame (Ethernet + IPv6 + ICMPv6, n bytes) through
  // icmp6_input, checksum marked valid.
  func.func private @t_icmp(%g: !llvm.ptr, %n: i64) {
    %c9 = arith.constant 9 : i64
    %c54 = arith.constant 54 : i64
    %c58 = arith.constant 58 : i64
    %p = func.call @t_frame(%g, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %l4len = arith.subi %n, %c54 : i64
    layout.store %c54, %p, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c58, %p, @pkt::@proto : i64, !llvm.ptr
    layout.store %l4len, %p, @pkt::@l4_len : i64, !llvm.ptr
    layout.store %c9, %p, @pkt::@flags : i64, !llvm.ptr
    llvm.call @icmp6_input(%p) : (!llvm.ptr) -> ()
    return
  }

  // Index of an address in 2001:db8:ffff:1::/64, -1 when none.
  func.func private @t_pfx_addr(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %n = arith.constant 8 : i64
    %want = llvm.mlir.addressof @in99 : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %pl = llvm.call @net_addr_at(%i, %out) : (i64, !llvm.ptr) -> i64
      %live = arith.cmpi sge, %pl, %c0 : i64
      %same = func.call @t_eq(%out, %want, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %hit0 = arith.andi %live, %same : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = arith.andi %hit0, %none : i1
      %x = arith.select %hit, %i, %f : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // On the live interface (verify case net): an RA from fe80::99 with its
  // SLLA and the prefix 2001:db8:ffff:1::/64 (L, A; valid 4 s, preferred
  // 2 s) installs the on-link route and an RFC 7217 address (not EUI-64:
  // the identifier differs from fe80::99's link-layer form) that is
  // removed with the route once the valid lifetime ends; a ping to
  // fe80::99 (STALE from the SLLA) starts NUD: DELAY 5 s, three unicast
  // probes, then the neighbor is unreachable (ip6_stat 24 + 3, 25 + 1);
  // a General Query draws a report within its 100 ms (ip6_stat 22).  It
  // first waits for the link-local address (ip6_wait_ll, check 8) and
  // requires the ping to have been sent (-ETIMEDOUT, check 9).
  func.func @test_ip6_nd_live() -> i64 attributes {test.cases = "net", test.timeout_ms = 30000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c22 = arith.constant 22 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c82 = arith.constant 82 : i64
    %c110 = arith.constant 110 : i64
    %ms50 = arith.constant 50000000 : i64
    %ms100 = arith.constant 100000000 : i64
    %ms500 = arith.constant 500000000 : i64
    %limit = arith.constant 14000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %np = llvm.call @net_pairs() : () -> i64
    %dev = arith.cmpi ne, %np, %c0 : i64
    %r = scf.if %dev -> (i64) {
      %a = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %nh = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      // The ping below needs a link-local source: wait until DAD assigned
      // it (soon after boot it is still tentative, and the ping fails with
      // -EADDRNOTAVAIL without sending anything).
      %llto = arith.constant 10000000000 : i64
      %llw = llvm.call @ip6_wait_ll(%llto) : (i64) -> i64
      %okll = arith.cmpi eq, %llw, %c0 : i64
      %c8 = arith.constant 8 : i64
      %a0 = func.call @t_chk(%c0, %okll, %c8) : (i64, i1, i64) -> i64
      %s24 = llvm.call @ip6_stat(%c24) : (i64) -> i64
      %s25 = llvm.call @ip6_stat(%c25) : (i64) -> i64
      %ra = llvm.mlir.addressof @ra99 : !llvm.ptr
      func.call @t_icmp(%ra, %c110) : (!llvm.ptr, i64) -> ()
      %in = llvm.mlir.addressof @in99 : !llvm.ptr
      %rt = llvm.call @route_lookup(%in, %nh, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %ok1 = arith.cmpi eq, %rt, %c0 : i64
      %a1a = func.call @t_chk(%a0, %ok1, %c1) : (i64, i1, i64) -> i64
      %ll99 = llvm.mlir.addressof @ll99 : !llvm.ptr
      %pg = llvm.call @icmp6_ping(%ll99, %c1, %c1, %null, %c0, %ms100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      // Sent (nobody answers for fe80::99): -ETIMEDOUT, not an output error.
      %etime = arith.constant -110 : i64
      %okpg = arith.cmpi eq, %pg, %etime : i64
      %c9 = arith.constant 9 : i64
      %a1 = func.call @t_chk(%a1a, %okpg, %c9) : (i64, i1, i64) -> i64
      // Poll: (address seen, address gone after it was seen).
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %st:3 = scf.while (%seen = %c0, %gone = %c0, %nud = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %time = arith.cmpi slt, %el, %limit : i64
        %g1 = arith.cmpi eq, %gone, %c0 : i64
        %n1 = arith.cmpi eq, %nud, %c0 : i64
        %pend = arith.ori %g1, %n1 : i1
        %go = arith.andi %time, %pend : i1
        scf.condition(%go) %seen, %gone, %nud : i64, i64, i64
      } do {
      ^bb0(%seen: i64, %gone: i64, %nud: i64):
        %sl = llvm.call @sleep_ns(%ms50) : (i64) -> i1
        %i = func.call @t_pfx_addr(%a) : (!llvm.ptr) -> i64
        %has = arith.cmpi sge, %i, %c0 : i64
        %hasi = arith.extui %has : i1 to i64
        %seen2 = arith.ori %seen, %hasi : i64
        %was = arith.cmpi ne, %seen, %c0 : i64
        %nhas = arith.xori %has, %true : i1
        %gnow = arith.andi %was, %nhas : i1
        %gi = arith.extui %gnow : i1 to i64
        %gone2 = arith.ori %gone, %gi : i64
        %u = llvm.call @ip6_stat(%c25) : (i64) -> i64
        %ud = arith.subi %u, %s25 : i64
        %unr = arith.cmpi sge, %ud, %c1 : i64
        %ui = arith.extui %unr : i1 to i64
        scf.yield %seen2, %gone2, %ui : i64, i64, i64
      }
      %okseen = arith.cmpi ne, %st#0, %c0 : i64
      %a2 = func.call @t_chk(%a1, %okseen, %c2) : (i64, i1, i64) -> i64
      %okgone = arith.cmpi ne, %st#1, %c0 : i64
      %a3 = func.call @t_chk(%a2, %okgone, %c3) : (i64, i1, i64) -> i64
      %rt2 = llvm.call @route_lookup(%in, %nh, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %ok4 = arith.cmpi ne, %rt2, %c0 : i64
      %a4 = func.call @t_chk(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
      %oknud = arith.cmpi ne, %st#2, %c0 : i64
      %a5 = func.call @t_chk(%a4, %oknud, %c5) : (i64, i1, i64) -> i64
      %p24 = llvm.call @ip6_stat(%c24) : (i64) -> i64
      %d24 = arith.subi %p24, %s24 : i64
      %p25 = llvm.call @ip6_stat(%c25) : (i64) -> i64
      %d25 = arith.subi %p25, %s25 : i64
      %mdiag = llvm.mlir.addressof @m_diag : !llvm.ptr
      llvm.call @puts(%mdiag) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d24) : (i64) -> ()
      %sp = arith.constant 32 : i8
      llvm.call @putc(%sp) : (i8) -> ()
      llvm.call @putu64(%d25) : (i64) -> ()
      %nlc = arith.constant 10 : i8
      llvm.call @putc(%nlc) : (i8) -> ()
      %ok6 = arith.cmpi eq, %d24, %c3 : i64
      %a6 = func.call @t_chk(%a5, %ok6, %c6) : (i64, i1, i64) -> i64
      %s22 = llvm.call @ip6_stat(%c22) : (i64) -> i64
      %q = llvm.mlir.addressof @q99 : !llvm.ptr
      func.call @t_icmp(%q, %c82) : (!llvm.ptr, i64) -> ()
      %w = llvm.call @sleep_ns(%ms500) : (i64) -> i1
      %p22 = llvm.call @ip6_stat(%c22) : (i64) -> i64
      %ok7 = arith.cmpi sgt, %p22, %s22 : i64
      %a7 = func.call @t_chk(%a6, %ok7, %c7) : (i64, i1, i64) -> i64
      scf.yield %a7 : i64
    } else {
      %skip = arith.constant -1 : i64
      scf.yield %skip : i64
    }
    return %r : i64
  }

  func.func @test_ip6_hdr() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %buf = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %src = llvm.mlir.addressof @src : !llvm.ptr
    %dst = llvm.mlir.addressof @dst : !llvm.ptr
    %tc0 = arith.constant 0 : i64
    llvm.call @ip6_hdr_build(%buf, %src, %dst, %c17, %c8, %c64, %tc0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    %hv = llvm.mlir.addressof @hdrv : !llvm.ptr
    %ok1 = func.call @t_eq(%buf, %hv, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_chk(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %ok2 = func.call @t_walk(%buf, %c48, %c0, %c1, %c17, %c40, %c6, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %a2 = func.call @t_chk(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  func.func @test_ip6_reasm() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c14 = arith.constant 14 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c54 = arith.constant 54 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c70 = arith.constant 70 : i64
    %c78 = arith.constant 78 : i64
    %c80 = arith.constant 80 : i64
    %c88 = arith.constant 88 : i64
    %c94 = arith.constant 94 : i64
    %c96 = arith.constant 96 : i64
    %c120 = arith.constant 120 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g3 = llvm.mlir.addressof @f3 : !llvm.ptr
    %ok1 = func.call @t_rx_null(%g3, %c70) : (!llvm.ptr, i64) -> i1
    %a1 = func.call @t_chk(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %g1 = llvm.mlir.addressof @f1 : !llvm.ptr
    %ok2 = func.call @t_rx_null(%g1, %c78) : (!llvm.ptr, i64) -> i1
    %a2 = func.call @t_chk(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    %g2 = llvm.mlir.addressof @f2 : !llvm.ptr
    %p = func.call @t_frame(%g2, %c78) : (!llvm.ptr, i64) -> !llvm.ptr
    %q0 = llvm.call @ip6_rx(%p) : (!llvm.ptr) -> !llvm.ptr
    %got = llvm.icmp "ne" %q0, %null : !llvm.ptr
    %a3 = func.call @t_chk(%a2, %got, %c3) : (i64, i1, i64) -> i64
    // The datagram arrives as a fragment chain (no payload copy); its
    // bytes are checked on a linear copy.
    %q = scf.if %got -> (!llvm.ptr) {
      %x = llvm.call @pkt_pullup(%q0) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %r = scf.if %got -> (i64) {
      %len = llvm.call @pkt_len(%q) : (!llvm.ptr) -> i64
      %ok4 = arith.cmpi eq, %len, %c94 : i64
      %b4 = func.call @t_chk(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
      %f = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
      %ip = llvm.getelementptr %f[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %gw = llvm.mlir.addressof @whole : !llvm.ptr
      %ok5 = func.call @t_eq(%ip, %gw, %c80) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %b5 = func.call @t_chk(%b4, %ok5, %c5) : (i64, i1, i64) -> i64
      %l4 = func.call @t_ld(%q, %c40) : (!llvm.ptr, i64) -> i64
      %pr = func.call @t_ld(%q, %c56) : (!llvm.ptr, i64) -> i64
      %ll4 = func.call @t_ld(%q, %c96) : (!llvm.ptr, i64) -> i64
      %e1 = arith.cmpi eq, %l4, %c54 : i64
      %e2 = arith.cmpi eq, %pr, %c17 : i64
      %e3 = arith.cmpi eq, %ll4, %c40 : i64
      %e12 = arith.andi %e1, %e2 : i1
      %ok6 = arith.andi %e12, %e3 : i1
      %b6 = func.call @t_chk(%b5, %ok6, %c6) : (i64, i1, i64) -> i64
      %nho = func.call @t_ld(%q, %c120) : (!llvm.ptr, i64) -> i64
      %ok7 = arith.cmpi eq, %nho, %c20 : i64
      %b7 = func.call @t_chk(%b6, %ok7, %c7) : (i64, i1, i64) -> i64
      %fl = func.call @t_ld(%q, %c64) : (!llvm.ptr, i64) -> i64
      %fm = arith.andi %fl, %c88 : i64
      %ok8 = arith.cmpi eq, %fm, %c88 : i64
      %b8 = func.call @t_chk(%b7, %ok8, %c8) : (i64, i1, i64) -> i64
      llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
      scf.yield %b8 : i64
    } else {
      scf.yield %a3 : i64
    }
    return %r : i64
  }

  func.func @test_ip6_overlap() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c78 = arith.constant 78 : i64
    %g1 = llvm.mlir.addressof @o1 : !llvm.ptr
    %ok1 = func.call @t_rx_null(%g1, %c78) : (!llvm.ptr, i64) -> i1
    %a1 = func.call @t_chk(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %g2 = llvm.mlir.addressof @o2 : !llvm.ptr
    %ok2 = func.call @t_rx_null(%g2, %c78) : (!llvm.ptr, i64) -> i1
    %a2 = func.call @t_chk(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    %g3 = llvm.mlir.addressof @o3 : !llvm.ptr
    %ok3 = func.call @t_rx_null(%g3, %c78) : (!llvm.ptr, i64) -> i1
    %a3 = func.call @t_chk(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    return %a3 : i64
  }

  // The network starts next to the store's mount (core/kernel.mlir
  // system_start runs them as concurrent lanes) and the RFC 7217 secret is
  // loaded once both are done (ip6_secret_load), so with a store (case
  // https: a disk, fresh on the first boot) the secret is the stored
  // system object "ip6.secret" -- read within 10 s -- and not a
  // per-boot one (which a load before the mount would make: sysobj_get
  // answers -EAGAIN then and nothing is stored).
  func.func @test_ip6_secret_stored() -> i64 attributes {test.cases = "https"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 1000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %z : !llvm.ptr
    %r = scf.if %nost -> (i64) {
      %why = llvm.mlir.addressof @skip_nostore : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %k = llvm.mlir.addressof @k_secret6 : !llvm.ptr
      %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      %w:2 = scf.while (%i = %c0, %last = %c0) : (i64, i64) -> (i64, i64) {
        %g = llvm.call @sysobj_get(%k, %c10, %buf, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %got = arith.cmpi eq, %g, %c32 : i64
        %late = arith.cmpi uge, %i, %limit : i64
        %stop = arith.ori %got, %late : i1
        %true = arith.constant true
        %more = arith.xori %stop, %true : i1
        scf.if %more {
          %s = llvm.call @sleep_ns(%step) : (i64) -> i1
        }
        scf.condition(%more) %i, %g : i64, i64
      } do {
      ^bb0(%i: i64, %g: i64):
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %g : i64, i64
      }
      %ok = arith.cmpi eq, %w#1, %c32 : i64
      %v = arith.select %ok, %c0, %c1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
