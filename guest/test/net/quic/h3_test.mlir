// net/quic/h3: HTTP/3 frame headers, request field-section validation
// (method code and the copied path), SETTINGS payloads and response
// HEADERS frames with and without the peer's dynamic table.  Routing is
// tested in net/httproute_test.mlir.
//
// Request vectors were computed once on the host with a short independent
// Python encoder written from the RFCs (RFC 9000 §16 varints, RFC 9114 §7.1
// frame layout, RFC 9204 / RFC 7541 field-line encoding with the RFC 7541
// Appendix B Huffman code, cross-checked against the RFC 7541 C.4
// examples).  Request
// blocks are curl/nghttp3-style: static :method/:scheme/:path/accept lines
// and Huffman-coded :authority, :path and user-agent values.  Response
// frames come from the host model of the QPACK encoder policy (see
// qpack_test.mlir) and every field section was decoded with pylsqpack
// 0.3.24; in test_h3_response_dynamic its decoder's acknowledgments are
// fed back.  The connection callbacks are exercised end to end by
// h3_loop_test.mlir and against curl / aioquic in the verify cases quic
// and h3-client.  Each test returns the first failing check (1-based), 0
// when all pass.
module {
  llvm.mlir.global internal constant @t_path_root("/")
  llvm.mlir.global internal constant @t_path_b5("/bytes/5")
  llvm.mlir.global internal constant @t_path_big("/bytes/67108865")
  llvm.mlir.global internal constant @t_req_curl("\00\00\D1\D7P\8B\08\9D\5C\0B\81p\DC\0B\CD4\D7\C1_P\88%\B6P\C3\CB\84+\87\DD/\02\F2\B5\86\AA`,\92\A1?\0Chuffman-name%x-raw\87\DA?\0Aq\1D\16\97")
  llvm.mlir.global internal constant @t_req_post("\00\00\D4\D7P\8B\08\9D\5C\0B\81p\DC\0B\CD4\D7Q\86b?I*\18o_P\88%\B6P\C3\CB\84+\87\DD")
  llvm.mlir.global internal constant @t_req_put("\00\00\D5\D7P\8B\08\9D\5C\0B\81p\DC\0B\CD4\D7Q\86b?I*\18o_P\88%\B6P\C3\CB\84+\87\DD")
  llvm.mlir.global internal constant @t_req_headbig("\00\00\D2\D7P\8B\08\9D\5C\0B\81p\DC\0B\CD4\D7Q\8Bb?I*\18q\D0\81\E7\9Co_P\88%\B6P\C3\CB\84+\87\DD")
  llvm.mlir.global internal constant @t_req_nopath("\00\00\D1\D7P\8B\08\9D\5C\0B\81p\DC\0B\CD4\D7_P\88%\B6P\C3\CB\84+\87\DD")
  llvm.mlir.global internal constant @t_req_dupmethod("\00\00\D1\D1\D7\C1")
  llvm.mlir.global internal constant @t_req_late("\00\00\D1\D7\DD\C1")
  llvm.mlir.global internal constant @t_req_upper("\00\00\D1\D7\C1$X-Up\011")
  // GET https / with "connection: close", "te: gzip" (both malformed,
  // RFC 9114 §4.2) and "te: trailers" (allowed).
  llvm.mlir.global internal constant @t_req_conn("\00\00\D1\D7\C1\27\03connection\05close")
  llvm.mlir.global internal constant @t_req_te_gzip("\00\00\D1\D7\C1\22te\04gzip")
  llvm.mlir.global internal constant @t_req_te_ok("\00\00\D1\D7\C1\22te\08trailers")
  llvm.mlir.global internal constant @t_req_status("\00\00\D1\D7\C1\D9")
  llvm.mlir.global internal constant @t_req_emptypath("\00\00\D1\D7Q\00")
  llvm.mlir.global internal constant @t_req_qpack("\01\00\D1")
  llvm.mlir.global internal constant @t_resp0("\01#\00\00\D9_\1D\90\1Du\D0b\0D&=L\1C\89*VBl(\E9T\84\08\00\00\03_M\84\B0\D5L\0F\00\80\01\86\A0")
  llvm.mlir.global internal constant @t_resp1("\01\14\00\00_\09\03405\F5T\0219_M\84\B0\D5L\0F\00\13")
  llvm.mlir.global internal constant @t_resp2("\01\0F\00\00\DB\F5T\0210_M\84\B0\D5L\0F\00\0A")
  llvm.mlir.global internal constant @t_resp3("\01!\00\00\D9_\1D\90\1Du\D0b\0D&=L\1C\89*VBl(\E9T\0210_M\84\B0\D5L\0F")
  llvm.mlir.global internal constant @t_resp4("\01\0C\00\00\D9\F4\C4_M\84\B0\D5L\0F")
  llvm.mlir.global internal constant @t_resp5("\01\10\00\00\D9\F4T\83x/\8B_M\84\B0\D5L\0F\00`\00")
  llvm.mlir.global internal constant @t_resp6("\01\0E\00\00\DC\F5T\013_M\84\B0\D5L\0F\00\03")
  llvm.mlir.global internal constant @t_frame_a("\01A,")
  llvm.mlir.global internal constant @t_frame_b("@~\02")
  llvm.mlir.global internal constant @t_frame_c("\00\80\01\86\A0")

  llvm.mlir.global internal constant @h3t_g0("\01P\00\07\10\06\80\00@\00")
  llvm.mlir.global internal constant @h3t_g1("\00")
  llvm.mlir.global internal constant @h3t_g2("!\01\01@d")
  llvm.mlir.global internal constant @h3t_g3("\02\00")
  llvm.mlir.global internal constant @h3t_g4("\05\00")
  llvm.mlir.global internal constant @h3t_g5("\01\01\01\02")
  llvm.mlir.global internal constant @h3t_g6("\07\01\07\02")
  llvm.mlir.global internal constant @h3t_g7("!\01!\01\07\10")
  llvm.mlir.global internal constant @h3t_g8("\01P")
  llvm.mlir.global internal constant @h3t_g9("\07")
  llvm.mlir.global internal constant @h3t_dg1("\33\01")
  llvm.mlir.global internal constant @h3t_dg2("\33\02")
  llvm.mlir.global internal constant @h3t_dg3("\33\01\33\01")
  llvm.mlir.global internal constant @h3t_g10("?\E1\1F")
  llvm.mlir.global internal constant @h3t_g11("\01\0A\03\81\D9\10T\83\08\00\0F\11\00C\E8")
  llvm.mlir.global internal constant @h3t_g12("\EC\90\1Du\D0b\0D&=L\1C\89*VBl(\E9\FF\1D\84\B0\D5L\0F")
  llvm.mlir.global internal constant @h3t_g13("\80")
  llvm.mlir.global internal constant @h3t_g14("\01\08\03\00\D9\81T\015\80\00\05")
  llvm.mlir.global internal constant @h3t_g15("\84")
  llvm.mlir.global internal constant @h3t_g16("\01\0A\03\00\D9\F4T\83x/\8B\80\00`\00")
  llvm.mlir.global internal constant @h3t_g17("\88")

  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @h3_frame_put(!llvm.ptr, i64, i64) -> i64
  func.func private @h3_frame_parse(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_scratch() -> !llvm.ptr
  llvm.func @arena_mark(!llvm.ptr) -> i64
  llvm.func @arena_release(!llvm.ptr, i64)
  func.func private @h3_request_parse(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @h3_response_head(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @h3_settings_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @qpack_dec_new(i64, i64) -> !llvm.ptr
  func.func private @qpack_dec_free(!llvm.ptr)
  func.func private @qpack_enc_new(i64) -> !llvm.ptr
  func.func private @qpack_enc_free(!llvm.ptr)
  func.func private @qpack_enc_settings(!llvm.ptr, i64, i64) -> i64
  func.func private @qpack_enc_decoder_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_out(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_enc_stat(!llvm.ptr, i64) -> i64
  func.func private @qpack_out_consume(!llvm.ptr, i64)

  func.func private @h3t_same(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i1 {
    %z = arith.constant 0 : i32
    %eq = arith.cmpi eq, %al, %bl : i64
    %r = scf.if %eq -> (i1) {
      %d = llvm.call @memcmp(%a, %b, %al) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %s = arith.cmpi eq, %d, %z : i32
      scf.yield %s : i1
    } else {
      scf.yield %eq : i1
    }
    return %r : i1
  }
  // h3_frame_put(type, len) writes exactly want.
  func.func private @h3t_put(%type: i64, %len: i64, %want: !llvm.ptr, %wl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %n = func.call @h3_frame_put(%buf, %type, %len) : (!llvm.ptr, i64, i64) -> i64
    %ok = func.call @h3t_same(%buf, %n, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    return %ok : i1
  }
  // h3_frame_parse(p, avail) == rc and, on success, type and length match.
  func.func private @h3t_parse(%p: !llvm.ptr, %avail: i64, %rc: i64, %wt: i64, %wl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ts = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ls = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = func.call @h3_frame_parse(%p, %avail, %ts, %ls) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %okr = arith.cmpi eq, %r, %rc : i64
    %failed = arith.cmpi slt, %rc, %c0 : i64
    %ok = scf.if %failed -> (i1) {
      scf.yield %okr : i1
    } else {
      %t = llvm.load %ts : !llvm.ptr -> i64
      %l = llvm.load %ls : !llvm.ptr -> i64
      %okt = arith.cmpi eq, %t, %wt : i64
      %okl = arith.cmpi eq, %l, %wl : i64
      %a = arith.andi %okr, %okt : i1
      %b = arith.andi %a, %okl : i1
      scf.yield %b : i1
    }
    return %ok : i1
  }
  // h3_request_parse == rc; on success the pseudo-header flags, method
  // code and path (up to '?') match.
  func.func private @h3t_req(%blk: !llvm.ptr, %len: i64, %rc: i64, %wf: i64, %wm: i64, %wp: !llvm.ptr, %wpl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %dec = func.call @qpack_dec_new(%c0, %c0) : (i64, i64) -> !llvm.ptr
    %scr = llvm.call @sched_scratch() : () -> !llvm.ptr
    %mark = llvm.call @arena_mark(%scr) : (!llvm.ptr) -> i64
    %r = func.call @h3_request_parse(%dec, %c0, %blk, %len, %info) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @qpack_dec_free(%dec) : (!llvm.ptr) -> ()
    %okr = arith.cmpi eq, %r, %rc : i64
    %failed = arith.cmpi ne, %rc, %c0 : i64
    %path = layout.load %info, @h3_req_info::@path : !llvm.ptr -> !llvm.ptr
    %ok = scf.if %failed -> (i1) {
      scf.yield %okr : i1
    } else {
      %f = layout.load %info, @h3_req_info::@pseudo : !llvm.ptr -> i64
      %m = layout.load %info, @h3_req_info::@method : !llvm.ptr -> i64
      %pl = layout.load %info, @h3_req_info::@path_len : !llvm.ptr -> i64
      %e0 = arith.cmpi eq, %f, %wf : i64
      %e1 = arith.cmpi eq, %m, %wm : i64
      %e2 = func.call @h3t_same(%path, %pl, %wp, %wpl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %a0 = arith.andi %okr, %e0 : i1
      %a1 = arith.andi %a0, %e1 : i1
      %a2 = arith.andi %a1, %e2 : i1
      scf.yield %a2 : i1
    }
    llvm.call @arena_release(%scr, %mark) : (!llvm.ptr, i64) -> ()
    return %ok : i1
  }
  // Response head from an encoder without peer SETTINGS (static table only).
  func.func private @h3t_resp(%status: i64, %ctype: i64, %clen: i64, %data: i64, %want: !llvm.ptr, %wl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %enc = func.call @qpack_enc_new(%c0) : (i64) -> !llvm.ptr
    %ok = func.call @h3t_resp_enc(%enc, %c0, %status, %ctype, %clen, %data, %want, %wl, %want, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_enc_free(%enc) : (!llvm.ptr) -> ()
    return %ok : i1
  }
  // Response head on stream sid equals want and the encoder stream bytes
  // it produced equal wenc (consumed).
  func.func private @h3t_resp_enc(%enc: !llvm.ptr, %sid: i64, %status: i64, %ctype: i64, %clen: i64, %data: i64, %want: !llvm.ptr, %wl: i64, %wenc: !llvm.ptr, %wel: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<288 x i8> : (i64) -> !llvm.ptr
    %n = func.call @h3_response_head(%enc, %sid, %buf, %status, %ctype, %clen, %data) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok0 = func.call @h3t_same(%buf, %n, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ok1 = func.call @h3t_encout(%enc, %wenc, %wel) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok = arith.andi %ok0, %ok1 : i1
    return %ok : i1
  }
  func.func private @h3t_encout(%enc: !llvm.ptr, %want: !llvm.ptr, %wl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %m = func.call @qpack_enc_out(%enc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ok = func.call @h3t_same(%p, %m, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_out_consume(%enc, %m) : (!llvm.ptr, i64) -> ()
    return %ok : i1
  }
  func.func private @h3t_din(%enc: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %r = func.call @qpack_enc_decoder_input(%enc, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    return %ok : i1
  }
  // h3_settings_parse == rc; on 0 the QPACK settings match.
  func.func private @h3t_settings(%p: !llvm.ptr, %len: i64, %rc: i64, %wcap: i64, %wblk: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %osz = layout.size @h3_settings
    %out = llvm.alloca %osz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = func.call @h3_settings_parse(%p, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %okr = arith.cmpi eq, %r, %rc : i64
    %cap = layout.load %out, @h3_settings::@qpack_cap : !llvm.ptr -> i64
    %blk = layout.load %out, @h3_settings::@qpack_blocked : !llvm.ptr -> i64
    %a = arith.cmpi eq, %cap, %wcap : i64
    %b = arith.cmpi eq, %blk, %wblk : i64
    %ab = arith.andi %a, %b : i1
    %isok = arith.cmpi eq, %rc, %c0 : i64
    %t = arith.constant true
    %need = arith.select %isok, %ab, %t : i1
    %ok = arith.andi %okr, %need : i1
    return %ok : i1
  }

  // Frame header encode/parse (RFC 9114 §7.1, RFC 9000 §16 varints).
  func.func @test_h3_frame() -> i64 {
    %a1 = arith.constant 1 : i64
    %a2 = arith.constant 300 : i64
    %a3 = llvm.mlir.addressof @t_frame_a : !llvm.ptr
    %a4 = arith.constant 3 : i64
    %ok5 = func.call @h3t_put(%a1, %a2, %a3, %a4) : (i64, i64, !llvm.ptr, i64) -> i1
    %a6 = arith.constant 126 : i64
    %a7 = arith.constant 2 : i64
    %a8 = llvm.mlir.addressof @t_frame_b : !llvm.ptr
    %a9 = arith.constant 3 : i64
    %ok10 = func.call @h3t_put(%a6, %a7, %a8, %a9) : (i64, i64, !llvm.ptr, i64) -> i1
    %a11 = arith.constant 0 : i64
    %a12 = arith.constant 100000 : i64
    %a13 = llvm.mlir.addressof @t_frame_c : !llvm.ptr
    %a14 = arith.constant 5 : i64
    %ok15 = func.call @h3t_put(%a11, %a12, %a13, %a14) : (i64, i64, !llvm.ptr, i64) -> i1
    %a16 = llvm.mlir.addressof @t_frame_a : !llvm.ptr
    %a17 = arith.constant 3 : i64
    %a18 = arith.constant 3 : i64
    %a19 = arith.constant 1 : i64
    %a20 = arith.constant 300 : i64
    %ok21 = func.call @h3t_parse(%a16, %a17, %a18, %a19, %a20) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a22 = llvm.mlir.addressof @t_frame_a : !llvm.ptr
    %a23 = arith.constant 2 : i64
    %a24 = arith.constant -1 : i64
    %a25 = arith.constant -1 : i64
    %a26 = arith.constant -1 : i64
    %ok27 = func.call @h3t_parse(%a22, %a23, %a24, %a25, %a26) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a28 = llvm.mlir.addressof @t_frame_a : !llvm.ptr
    %a29 = arith.constant 0 : i64
    %a30 = arith.constant -1 : i64
    %a31 = arith.constant -1 : i64
    %a32 = arith.constant -1 : i64
    %ok33 = func.call @h3t_parse(%a28, %a29, %a30, %a31, %a32) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a34 = llvm.mlir.addressof @t_frame_b : !llvm.ptr
    %a35 = arith.constant 3 : i64
    %a36 = arith.constant 3 : i64
    %a37 = arith.constant 126 : i64
    %a38 = arith.constant 2 : i64
    %ok39 = func.call @h3t_parse(%a34, %a35, %a36, %a37, %a38) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a40 = llvm.mlir.addressof @t_frame_c : !llvm.ptr
    %a41 = arith.constant 5 : i64
    %a42 = arith.constant 5 : i64
    %a43 = arith.constant 0 : i64
    %a44 = arith.constant 100000 : i64
    %ok45 = func.call @h3t_parse(%a40, %a41, %a42, %a43, %a44) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a46 = llvm.mlir.addressof @t_frame_c : !llvm.ptr
    %a47 = arith.constant 4 : i64
    %a48 = arith.constant -1 : i64
    %a49 = arith.constant -1 : i64
    %a50 = arith.constant -1 : i64
    %ok51 = func.call @h3t_parse(%a46, %a47, %a48, %a49, %a50) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %r_end = arith.constant 0 : i64
    %rk8 = arith.constant 9 : i64
    %rs8 = arith.select %ok51, %r_end, %rk8 : i64
    %rk7 = arith.constant 8 : i64
    %rs7 = arith.select %ok45, %rs8, %rk7 : i64
    %rk6 = arith.constant 7 : i64
    %rs6 = arith.select %ok39, %rs7, %rk6 : i64
    %rk5 = arith.constant 6 : i64
    %rs5 = arith.select %ok33, %rs6, %rk5 : i64
    %rk4 = arith.constant 5 : i64
    %rs4 = arith.select %ok27, %rs5, %rk4 : i64
    %rk3 = arith.constant 4 : i64
    %rs3 = arith.select %ok21, %rs4, %rk3 : i64
    %rk2 = arith.constant 3 : i64
    %rs2 = arith.select %ok15, %rs3, %rk2 : i64
    %rk1 = arith.constant 2 : i64
    %rs1 = arith.select %ok10, %rs2, %rk1 : i64
    %rk0 = arith.constant 1 : i64
    %rs0 = arith.select %ok5, %rs1, %rk0 : i64
    return %rs0 : i64
  }

  // Request field sections: pseudo-header rules (RFC 9114 §4.3.1) and QPACK errors.
  func.func @test_h3_request() -> i64 {
    %a10001 = llvm.mlir.addressof @t_req_curl : !llvm.ptr
    %a10002 = arith.constant 68 : i64
    %a10003 = arith.constant 0 : i64
    %a10004 = arith.constant 31 : i64
    %a10005 = arith.constant 1 : i64
    %a10006 = arith.constant 0 : i64
    %a10007 = arith.constant 0 : i64
    %ok10008_wm = arith.constant 1 : i64
    %ok10008_p = llvm.mlir.addressof @t_path_root : !llvm.ptr
    %ok10008_pl = arith.constant 1 : i64
    %ok10008 = func.call @h3t_req(%a10001, %a10002, %a10003, %a10004, %ok10008_wm, %ok10008_p, %ok10008_pl) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10009 = llvm.mlir.addressof @t_req_post : !llvm.ptr
    %a10010 = arith.constant 37 : i64
    %a10011 = arith.constant 0 : i64
    %a10012 = arith.constant 31 : i64
    %a10013 = arith.constant 4 : i64
    %a10014 = arith.constant 1 : i64
    %a10015 = arith.constant 5 : i64
    %ok10016_wm = arith.constant 3 : i64
    %ok10016_p = llvm.mlir.addressof @t_path_b5 : !llvm.ptr
    %ok10016_pl = arith.constant 8 : i64
    %ok10016 = func.call @h3t_req(%a10009, %a10010, %a10011, %a10012, %ok10016_wm, %ok10016_p, %ok10016_pl) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10017 = llvm.mlir.addressof @t_req_headbig : !llvm.ptr
    %a10018 = arith.constant 42 : i64
    %a10019 = arith.constant 0 : i64
    %a10020 = arith.constant 31 : i64
    %a10021 = arith.constant 2 : i64
    %a10022 = arith.constant 2 : i64
    %a10023 = arith.constant 0 : i64
    %ok10024_wm = arith.constant 2 : i64
    %ok10024_p = llvm.mlir.addressof @t_path_big : !llvm.ptr
    %ok10024_pl = arith.constant 15 : i64
    %ok10024 = func.call @h3t_req(%a10017, %a10018, %a10019, %a10020, %ok10024_wm, %ok10024_p, %ok10024_pl) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10025 = llvm.mlir.addressof @t_req_nopath : !llvm.ptr
    %a10026 = arith.constant 29 : i64
    %a10027 = arith.constant -74 : i64
    %a10028 = arith.constant -1 : i64
    %a10029 = arith.constant -1 : i64
    %a10030 = arith.constant -1 : i64
    %a10031 = arith.constant -1 : i64
    %ok10032_p = llvm.mlir.zero : !llvm.ptr
    %ok10032 = func.call @h3t_req(%a10025, %a10026, %a10027, %a10028, %a10029, %ok10032_p, %a10031) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10033 = llvm.mlir.addressof @t_req_dupmethod : !llvm.ptr
    %a10034 = arith.constant 6 : i64
    %a10035 = arith.constant -74 : i64
    %a10036 = arith.constant -1 : i64
    %a10037 = arith.constant -1 : i64
    %a10038 = arith.constant -1 : i64
    %a10039 = arith.constant -1 : i64
    %ok10040_p = llvm.mlir.zero : !llvm.ptr
    %ok10040 = func.call @h3t_req(%a10033, %a10034, %a10035, %a10036, %a10037, %ok10040_p, %a10039) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10041 = llvm.mlir.addressof @t_req_late : !llvm.ptr
    %a10042 = arith.constant 6 : i64
    %a10043 = arith.constant -74 : i64
    %a10044 = arith.constant -1 : i64
    %a10045 = arith.constant -1 : i64
    %a10046 = arith.constant -1 : i64
    %a10047 = arith.constant -1 : i64
    %ok10048_p = llvm.mlir.zero : !llvm.ptr
    %ok10048 = func.call @h3t_req(%a10041, %a10042, %a10043, %a10044, %a10045, %ok10048_p, %a10047) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10049 = llvm.mlir.addressof @t_req_upper : !llvm.ptr
    %a10050 = arith.constant 12 : i64
    %a10051 = arith.constant -74 : i64
    %a10052 = arith.constant -1 : i64
    %a10053 = arith.constant -1 : i64
    %a10054 = arith.constant -1 : i64
    %a10055 = arith.constant -1 : i64
    %ok10056_p = llvm.mlir.zero : !llvm.ptr
    %ok10056 = func.call @h3t_req(%a10049, %a10050, %a10051, %a10052, %a10053, %ok10056_p, %a10055) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10057 = llvm.mlir.addressof @t_req_status : !llvm.ptr
    %a10058 = arith.constant 6 : i64
    %a10059 = arith.constant -74 : i64
    %a10060 = arith.constant -1 : i64
    %a10061 = arith.constant -1 : i64
    %a10062 = arith.constant -1 : i64
    %a10063 = arith.constant -1 : i64
    %ok10064_p = llvm.mlir.zero : !llvm.ptr
    %ok10064 = func.call @h3t_req(%a10057, %a10058, %a10059, %a10060, %a10061, %ok10064_p, %a10063) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10065 = llvm.mlir.addressof @t_req_emptypath : !llvm.ptr
    %a10066 = arith.constant 6 : i64
    %a10067 = arith.constant -74 : i64
    %a10068 = arith.constant -1 : i64
    %a10069 = arith.constant -1 : i64
    %a10070 = arith.constant -1 : i64
    %a10071 = arith.constant -1 : i64
    %ok10072_p = llvm.mlir.zero : !llvm.ptr
    %ok10072 = func.call @h3t_req(%a10065, %a10066, %a10067, %a10068, %a10069, %ok10072_p, %a10071) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a10073 = llvm.mlir.addressof @t_req_qpack : !llvm.ptr
    %a10074 = arith.constant 3 : i64
    %a10075 = arith.constant -71 : i64
    %a10076 = arith.constant -1 : i64
    %a10077 = arith.constant -1 : i64
    %a10078 = arith.constant -1 : i64
    %a10079 = arith.constant -1 : i64
    %ok10080_p = llvm.mlir.zero : !llvm.ptr
    %ok10080 = func.call @h3t_req(%a10073, %a10074, %a10075, %a10076, %a10077, %ok10080_p, %a10079) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    // PUT (static index 21): method code 4.
    %aput = llvm.mlir.addressof @t_req_put : !llvm.ptr
    %lput = arith.constant 37 : i64
    %zput = arith.constant 0 : i64
    %fput = arith.constant 31 : i64
    %mput = arith.constant 3 : i64
    %kput = arith.constant 1 : i64
    %nput = arith.constant 5 : i64
    %okput_wm = arith.constant 4 : i64
    %okput_p = llvm.mlir.addressof @t_path_b5 : !llvm.ptr
    %okput_pl = arith.constant 8 : i64
    %okput = func.call @h3t_req(%aput, %lput, %zput, %fput, %okput_wm, %okput_p, %okput_pl) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    // Connection-specific fields (RFC 9114 §4.2).
    %m74 = arith.constant -74 : i64
    %m1c = arith.constant -1 : i64
    %nop = llvm.mlir.zero : !llvm.ptr
    %aconn = llvm.mlir.addressof @t_req_conn : !llvm.ptr
    %lconn = arith.constant 23 : i64
    %okconn = func.call @h3t_req(%aconn, %lconn, %m74, %m1c, %m1c, %nop, %m1c) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %agz = llvm.mlir.addressof @t_req_te_gzip : !llvm.ptr
    %lgz = arith.constant 13 : i64
    %okgz = func.call @h3t_req(%agz, %lgz, %m74, %m1c, %m1c, %nop, %m1c) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %ate = llvm.mlir.addressof @t_req_te_ok : !llvm.ptr
    %lte = arith.constant 17 : i64
    %zte = arith.constant 0 : i64
    %fte = arith.constant 23 : i64
    %mte = arith.constant 1 : i64
    %pte = llvm.mlir.addressof @t_path_root : !llvm.ptr
    %plte = arith.constant 1 : i64
    %okte = func.call @h3t_req(%ate, %lte, %zte, %fte, %mte, %pte, %plte) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %r_ok = arith.constant 0 : i64
    %rk14 = arith.constant 14 : i64
    %r14 = arith.select %okte, %r_ok, %rk14 : i64
    %rk13 = arith.constant 13 : i64
    %r13 = arith.select %okgz, %r14, %rk13 : i64
    %rk12 = arith.constant 12 : i64
    %r12 = arith.select %okconn, %r13, %rk12 : i64
    %rkput = arith.constant 11 : i64
    %r_end = arith.select %okput, %r12, %rkput : i64
    %rk9 = arith.constant 10 : i64
    %rs9 = arith.select %ok10080, %r_end, %rk9 : i64
    %rk8 = arith.constant 9 : i64
    %rs8 = arith.select %ok10072, %rs9, %rk8 : i64
    %rk7 = arith.constant 8 : i64
    %rs7 = arith.select %ok10064, %rs8, %rk7 : i64
    %rk6 = arith.constant 7 : i64
    %rs6 = arith.select %ok10056, %rs7, %rk6 : i64
    %rk5 = arith.constant 6 : i64
    %rs5 = arith.select %ok10048, %rs6, %rk5 : i64
    %rk4 = arith.constant 5 : i64
    %rs4 = arith.select %ok10040, %rs5, %rk4 : i64
    %rk3 = arith.constant 4 : i64
    %rs3 = arith.select %ok10032, %rs4, %rk3 : i64
    %rk2 = arith.constant 3 : i64
    %rs2 = arith.select %ok10024, %rs3, %rk2 : i64
    %rk1 = arith.constant 2 : i64
    %rs1 = arith.select %ok10016, %rs2, %rk1 : i64
    %rk0 = arith.constant 1 : i64
    %rs0 = arith.select %ok10008, %rs1, %rk0 : i64
    return %rs0 : i64
  }

  // Response HEADERS (+ DATA header) bytes against host-encoded frames.
  func.func @test_h3_response() -> i64 {
    %a204 = arith.constant 200 : i64
    %a205 = arith.constant 1 : i64
    %a206 = arith.constant 100000 : i64
    %a207 = arith.constant 1 : i64
    %a208 = llvm.mlir.addressof @t_resp0 : !llvm.ptr
    %a209 = arith.constant 42 : i64
    %ok210 = func.call @h3t_resp(%a204, %a205, %a206, %a207, %a208, %a209) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a211 = arith.constant 405 : i64
    %a212 = arith.constant 2 : i64
    %a213 = arith.constant 19 : i64
    %a214 = arith.constant 1 : i64
    %a215 = llvm.mlir.addressof @t_resp1 : !llvm.ptr
    %a216 = arith.constant 24 : i64
    %ok217 = func.call @h3t_resp(%a211, %a212, %a213, %a214, %a215, %a216) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a218 = arith.constant 404 : i64
    %a219 = arith.constant 2 : i64
    %a220 = arith.constant 10 : i64
    %a221 = arith.constant 1 : i64
    %a222 = llvm.mlir.addressof @t_resp2 : !llvm.ptr
    %a223 = arith.constant 19 : i64
    %ok224 = func.call @h3t_resp(%a218, %a219, %a220, %a221, %a222, %a223) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a225 = arith.constant 200 : i64
    %a226 = arith.constant 1 : i64
    %a227 = arith.constant 10 : i64
    %a228 = arith.constant 0 : i64
    %a229 = llvm.mlir.addressof @t_resp3 : !llvm.ptr
    %a230 = arith.constant 35 : i64
    %ok231 = func.call @h3t_resp(%a225, %a226, %a227, %a228, %a229, %a230) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a232 = arith.constant 200 : i64
    %a233 = arith.constant 0 : i64
    %a234 = arith.constant 0 : i64
    %a235 = arith.constant 1 : i64
    %a236 = llvm.mlir.addressof @t_resp4 : !llvm.ptr
    %a237 = arith.constant 14 : i64
    %ok238 = func.call @h3t_resp(%a232, %a233, %a234, %a235, %a236, %a237) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a239 = arith.constant 200 : i64
    %a240 = arith.constant 0 : i64
    %a241 = arith.constant 8192 : i64
    %a242 = arith.constant 1 : i64
    %a243 = llvm.mlir.addressof @t_resp5 : !llvm.ptr
    %a244 = arith.constant 21 : i64
    %ok245 = func.call @h3t_resp(%a239, %a240, %a241, %a242, %a243, %a244) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %a246 = arith.constant 503 : i64
    %a247 = arith.constant 2 : i64
    %a248 = arith.constant 3 : i64
    %a249 = arith.constant 1 : i64
    %a250 = llvm.mlir.addressof @t_resp6 : !llvm.ptr
    %a251 = arith.constant 18 : i64
    %ok252 = func.call @h3t_resp(%a246, %a247, %a248, %a249, %a250, %a251) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i1
    %r_end = arith.constant 0 : i64
    %rk6 = arith.constant 7 : i64
    %rs6 = arith.select %ok252, %r_end, %rk6 : i64
    %rk5 = arith.constant 6 : i64
    %rs5 = arith.select %ok245, %rs6, %rk5 : i64
    %rk4 = arith.constant 5 : i64
    %rs4 = arith.select %ok238, %rs5, %rk4 : i64
    %rk3 = arith.constant 4 : i64
    %rs3 = arith.select %ok231, %rs4, %rk3 : i64
    %rk2 = arith.constant 3 : i64
    %rs2 = arith.select %ok224, %rs3, %rk2 : i64
    %rk1 = arith.constant 2 : i64
    %rs1 = arith.select %ok217, %rs2, %rk1 : i64
    %rk0 = arith.constant 1 : i64
    %rs0 = arith.select %ok210, %rs1, %rk0 : i64
    return %rs0 : i64
  }

  // SETTINGS_H3_DATAGRAM (RFC 9297 §2.1.1): h3_settings_parse == rc; on 0
  // the parsed value is want.
  func.func private @h3t_dgset(%p: !llvm.ptr, %len: i64, %rc: i64, %want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %osz = layout.size @h3_settings
    %out = llvm.alloca %osz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = func.call @h3_settings_parse(%p, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %okr = arith.cmpi eq, %r, %rc : i64
    %dg = layout.load %out, @h3_settings::@h3_datagram : !llvm.ptr -> i64
    %okv = arith.cmpi eq, %dg, %want : i64
    %isok = arith.cmpi eq, %rc, %c0 : i64
    %t = arith.constant true
    %need = arith.select %isok, %okv, %t : i1
    %all = arith.andi %okr, %need : i1
    return %all : i1
  }

  // SETTINGS payloads (RFC 9114 §7.2.4): our own, defaults, unknown identifiers, HTTP/2 identifiers, duplicates, truncation; SETTINGS_H3_DATAGRAM 1, 2 (H3_SETTINGS_ERROR) and repeated (H3_SETTINGS_ERROR).
  func.func @test_h3_settings() -> i64 {
    %a1 = llvm.mlir.addressof @h3t_g0 : !llvm.ptr
    %k2 = arith.constant 10 : i64
    %k3 = arith.constant 0 : i64
    %k4 = arith.constant 4096 : i64
    %k5 = arith.constant 16 : i64
    %r6 = func.call @h3t_settings(%a1, %k2, %k3, %k4, %k5) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a7 = llvm.mlir.addressof @h3t_g1 : !llvm.ptr
    %k8 = arith.constant 0 : i64
    %k9 = arith.constant 0 : i64
    %k10 = arith.constant 0 : i64
    %k11 = arith.constant 0 : i64
    %r12 = func.call @h3t_settings(%a7, %k8, %k9, %k10, %k11) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a13 = llvm.mlir.addressof @h3t_g2 : !llvm.ptr
    %k14 = arith.constant 5 : i64
    %k15 = arith.constant 0 : i64
    %k16 = arith.constant 100 : i64
    %k17 = arith.constant 0 : i64
    %r18 = func.call @h3t_settings(%a13, %k14, %k15, %k16, %k17) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a19 = llvm.mlir.addressof @h3t_g3 : !llvm.ptr
    %k20 = arith.constant 2 : i64
    %k21 = arith.constant 265 : i64
    %k22 = arith.constant 0 : i64
    %k23 = arith.constant 0 : i64
    %r24 = func.call @h3t_settings(%a19, %k20, %k21, %k22, %k23) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a25 = llvm.mlir.addressof @h3t_g4 : !llvm.ptr
    %k26 = arith.constant 2 : i64
    %k27 = arith.constant 265 : i64
    %k28 = arith.constant 0 : i64
    %k29 = arith.constant 0 : i64
    %r30 = func.call @h3t_settings(%a25, %k26, %k27, %k28, %k29) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a31 = llvm.mlir.addressof @h3t_g5 : !llvm.ptr
    %k32 = arith.constant 4 : i64
    %k33 = arith.constant 265 : i64
    %k34 = arith.constant 0 : i64
    %k35 = arith.constant 0 : i64
    %r36 = func.call @h3t_settings(%a31, %k32, %k33, %k34, %k35) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a37 = llvm.mlir.addressof @h3t_g6 : !llvm.ptr
    %k38 = arith.constant 4 : i64
    %k39 = arith.constant 265 : i64
    %k40 = arith.constant 0 : i64
    %k41 = arith.constant 0 : i64
    %r42 = func.call @h3t_settings(%a37, %k38, %k39, %k40, %k41) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a43 = llvm.mlir.addressof @h3t_g7 : !llvm.ptr
    %k44 = arith.constant 6 : i64
    %k45 = arith.constant 0 : i64
    %k46 = arith.constant 0 : i64
    %k47 = arith.constant 16 : i64
    %r48 = func.call @h3t_settings(%a43, %k44, %k45, %k46, %k47) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a49 = llvm.mlir.addressof @h3t_g8 : !llvm.ptr
    %k50 = arith.constant 2 : i64
    %k51 = arith.constant 262 : i64
    %k52 = arith.constant 0 : i64
    %k53 = arith.constant 0 : i64
    %r54 = func.call @h3t_settings(%a49, %k50, %k51, %k52, %k53) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a55 = llvm.mlir.addressof @h3t_g9 : !llvm.ptr
    %k56 = arith.constant 1 : i64
    %k57 = arith.constant 262 : i64
    %k58 = arith.constant 0 : i64
    %k59 = arith.constant 0 : i64
    %r60 = func.call @h3t_settings(%a55, %k56, %k57, %k58, %k59) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a10 = llvm.mlir.addressof @h3t_dg1 : !llvm.ptr
    %a11 = llvm.mlir.addressof @h3t_dg2 : !llvm.ptr
    %a12 = llvm.mlir.addressof @h3t_dg3 : !llvm.ptr
    %l2 = arith.constant 2 : i64
    %l4 = arith.constant 4 : i64
    %e0 = arith.constant 0 : i64
    %e265 = arith.constant 265 : i64
    %one = arith.constant 1 : i64
    %d11 = func.call @h3t_dgset(%a10, %l2, %e0, %one) : (!llvm.ptr, i64, i64, i64) -> i1
    %d12 = func.call @h3t_dgset(%a11, %l2, %e265, %e0) : (!llvm.ptr, i64, i64, i64) -> i1
    %d13 = func.call @h3t_dgset(%a12, %l4, %e265, %e0) : (!llvm.ptr, i64, i64, i64) -> i1
    %z61 = arith.constant 0 : i64
    %i13 = arith.constant 13 : i64
    %i12 = arith.constant 12 : i64
    %i11 = arith.constant 11 : i64
    %s13 = arith.select %d13, %z61, %i13 : i64
    %s12 = arith.select %d12, %s13, %i12 : i64
    %s11 = arith.select %d11, %s12, %i11 : i64
    %i62 = arith.constant 10 : i64
    %s63 = arith.select %r60, %s11, %i62 : i64
    %i64 = arith.constant 9 : i64
    %s65 = arith.select %r54, %s63, %i64 : i64
    %i66 = arith.constant 8 : i64
    %s67 = arith.select %r48, %s65, %i66 : i64
    %i68 = arith.constant 7 : i64
    %s69 = arith.select %r42, %s67, %i68 : i64
    %i70 = arith.constant 6 : i64
    %s71 = arith.select %r36, %s69, %i70 : i64
    %i72 = arith.constant 5 : i64
    %s73 = arith.select %r30, %s71, %i72 : i64
    %i74 = arith.constant 4 : i64
    %s75 = arith.select %r24, %s73, %i74 : i64
    %i76 = arith.constant 3 : i64
    %s77 = arith.select %r18, %s75, %i76 : i64
    %i78 = arith.constant 2 : i64
    %s79 = arith.select %r12, %s77, %i78 : i64
    %i80 = arith.constant 1 : i64
    %s81 = arith.select %r6, %s79, %i80 : i64
    return %s81 : i64
  }

  // Responses once the peer allows a 4096-byte table with 16 blocked streams: the first inserts content-type and server (post-Base references), later ones reference them; acknowledgments come from pylsqpack.
  func.func @test_h3_response_dynamic() -> i64 {
    %k1 = arith.constant 0 : i64
    %r2 = func.call @qpack_enc_new(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 4096 : i64
    %k4 = arith.constant 16 : i64
    %r5 = func.call @qpack_enc_settings(%r2, %k3, %k4) : (!llvm.ptr, i64, i64) -> i64
    %k7 = arith.constant 0 : i64
    %c6 = arith.cmpi eq, %r5, %k7 : i64
    %a8 = llvm.mlir.addressof @h3t_g10 : !llvm.ptr
    %k9 = arith.constant 3 : i64
    %r10 = func.call @h3t_encout(%r2, %a8, %k9) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a11 = llvm.mlir.addressof @h3t_g11 : !llvm.ptr
    %k12 = arith.constant 15 : i64
    %a13 = llvm.mlir.addressof @h3t_g12 : !llvm.ptr
    %k14 = arith.constant 25 : i64
    %k15 = arith.constant 0 : i64
    %k16 = arith.constant 200 : i64
    %k17 = arith.constant 1 : i64
    %k18 = arith.constant 1000 : i64
    %k19 = arith.constant 1 : i64
    %r20 = func.call @h3t_resp_enc(%r2, %k15, %k16, %k17, %k18, %k19, %a11, %k12, %a13, %k14) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a21 = llvm.mlir.addressof @h3t_g13 : !llvm.ptr
    %k22 = arith.constant 1 : i64
    %r23 = func.call @h3t_din(%r2, %a21, %k22) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a24 = llvm.mlir.addressof @h3t_g14 : !llvm.ptr
    %k25 = arith.constant 12 : i64
    %a26 = llvm.mlir.addressof @h3t_g1 : !llvm.ptr
    %k27 = arith.constant 0 : i64
    %k28 = arith.constant 4 : i64
    %k29 = arith.constant 200 : i64
    %k30 = arith.constant 1 : i64
    %k31 = arith.constant 5 : i64
    %k32 = arith.constant 1 : i64
    %r33 = func.call @h3t_resp_enc(%r2, %k28, %k29, %k30, %k31, %k32, %a24, %k25, %a26, %k27) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a34 = llvm.mlir.addressof @h3t_g15 : !llvm.ptr
    %k35 = arith.constant 1 : i64
    %r36 = func.call @h3t_din(%r2, %a34, %k35) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a37 = llvm.mlir.addressof @h3t_g16 : !llvm.ptr
    %k38 = arith.constant 15 : i64
    %a39 = llvm.mlir.addressof @h3t_g1 : !llvm.ptr
    %k40 = arith.constant 0 : i64
    %k41 = arith.constant 8 : i64
    %k42 = arith.constant 200 : i64
    %k43 = arith.constant 0 : i64
    %k44 = arith.constant 8192 : i64
    %k45 = arith.constant 1 : i64
    %r46 = func.call @h3t_resp_enc(%r2, %k41, %k42, %k43, %k44, %k45, %a37, %k38, %a39, %k40) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a47 = llvm.mlir.addressof @h3t_g17 : !llvm.ptr
    %k48 = arith.constant 1 : i64
    %r49 = func.call @h3t_din(%r2, %a47, %k48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k50 = arith.constant 0 : i64
    %r51 = func.call @qpack_enc_stat(%r2, %k50) : (!llvm.ptr, i64) -> i64
    %k53 = arith.constant 2 : i64
    %c52 = arith.cmpi eq, %r51, %k53 : i64
    %k54 = arith.constant 1 : i64
    %r55 = func.call @qpack_enc_stat(%r2, %k54) : (!llvm.ptr, i64) -> i64
    %k57 = arith.constant 5 : i64
    %c56 = arith.cmpi eq, %r55, %k57 : i64
    %k58 = arith.constant 4 : i64
    %r59 = func.call @qpack_enc_stat(%r2, %k58) : (!llvm.ptr, i64) -> i64
    %k61 = arith.constant 3 : i64
    %c60 = arith.cmpi eq, %r59, %k61 : i64
    func.call @qpack_enc_free(%r2) : (!llvm.ptr) -> ()
    %z62 = arith.constant 0 : i64
    %i63 = arith.constant 11 : i64
    %s64 = arith.select %c60, %z62, %i63 : i64
    %i65 = arith.constant 10 : i64
    %s66 = arith.select %c56, %s64, %i65 : i64
    %i67 = arith.constant 9 : i64
    %s68 = arith.select %c52, %s66, %i67 : i64
    %i69 = arith.constant 8 : i64
    %s70 = arith.select %r49, %s68, %i69 : i64
    %i71 = arith.constant 7 : i64
    %s72 = arith.select %r46, %s70, %i71 : i64
    %i73 = arith.constant 6 : i64
    %s74 = arith.select %r36, %s72, %i73 : i64
    %i75 = arith.constant 5 : i64
    %s76 = arith.select %r33, %s74, %i75 : i64
    %i77 = arith.constant 4 : i64
    %s78 = arith.select %r23, %s76, %i77 : i64
    %i79 = arith.constant 3 : i64
    %s80 = arith.select %r20, %s78, %i79 : i64
    %i81 = arith.constant 2 : i64
    %s82 = arith.select %r10, %s80, %i81 : i64
    %i83 = arith.constant 1 : i64
    %s84 = arith.select %c6, %s82, %i83 : i64
    return %s84 : i64
  }
}
