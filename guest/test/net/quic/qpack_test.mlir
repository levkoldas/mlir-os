// net/quic/qpack: RFC 9204 decoder and encoder with the dynamic table, and
// the RFC 7541 Appendix B Huffman code.
//
// Vectors: RFC 9204 Appendix B (B.1-B.5) verbatim; the older static-table
// vectors were computed with an independent Python encoder written from
// the RFC tables (curl/nghttp3-style request, Huffman C.4 strings).
// Encoder expectations come from a host Python model of this encoder's
// policy (single pass, Base = insert count at section start); every
// decoder vector and every encoder output was decoded on the host with
// pylsqpack 0.3.24 (ls-qpack, an independent implementation) before
// embedding, and error vectors were checked to be rejected by it.  The
// encoder tests also decode every section with this decoder and compare
// the decoder-stream bytes it emits.  Each test returns the first failing
// check (1-based), 0 when all pass.  test_qpack_huffman_bench prints the
// TSC cycles of one Huffman decode of a 248-byte header text.
module {
  llvm.mlir.global internal constant @qt_g0("www.example.com")
  llvm.mlir.global internal constant @qt_g1("\F1\E3\C2\E5\F2:k\A0\AB\90\F4\FF")
  llvm.mlir.global internal constant @qt_g2("no-cache")
  llvm.mlir.global internal constant @qt_g3("\A8\EB\10d\9C\BF")
  llvm.mlir.global internal constant @qt_g4("custom-key")
  llvm.mlir.global internal constant @qt_g5("%\A8I\E9[\A9}\7F")
  llvm.mlir.global internal constant @qt_g6("custom-value")
  llvm.mlir.global internal constant @qt_g7("%\A8I\E9[\B8\E8\B4\BF")
  llvm.mlir.global internal constant @qt_g8("\00\00P\81\1F")
  llvm.mlir.global internal constant @qt_g9(":authority: a\0A")
  llvm.mlir.global internal constant @qt_g10("\00\00\D1\D7P\8B\08\9D\5C\0B\81p\DC\0B\CD4\D7\C1_P\88%\B6P\C3\CB\84+\87\DD/\02\F2\B5\86\AA`,\92\A1?\0Chuffman-name%x-raw\87\DA?\0Aq\1D\16\97")
  llvm.mlir.global internal constant @qt_g11(":method: GET\0A:scheme: https\0A:authority: 127.0.0.1:18444\0A:path: /\0Auser-agent: curl/8.11.1\0Aaccept: */*\0Ax-ring0-test: huffman-name\0Ax-raw: Raw Value\0A")
  llvm.mlir.global internal constant @qt_g12("\00")
  llvm.mlir.global internal constant @qt_g13("\00\00\C0\D1\D9\F4\FF#")
  llvm.mlir.global internal constant @qt_g14(":authority: \0A:method: GET\0A:status: 200\0Acontent-type: text/html; charset=utf-8\0Ax-frame-options: sameorigin\0A")
  llvm.mlir.global internal constant @qt_g15(":method")
  llvm.mlir.global internal constant @qt_g16("GET")
  llvm.mlir.global internal constant @qt_g17(":authority")
  llvm.mlir.global internal constant @qt_g18("content-type")
  llvm.mlir.global internal constant @qt_g19("text/html; charset=utf-8")
  llvm.mlir.global internal constant @qt_g20("application/octet-stream")
  llvm.mlir.global internal constant @qt_g21("x-frame-options")
  llvm.mlir.global internal constant @qt_g22("sameorigin")
  llvm.mlir.global internal constant @qt_g23("foo")
  llvm.mlir.global internal constant @qt_g24("\01\00\D1")
  llvm.mlir.global internal constant @qt_g25("\00\80\D1")
  llvm.mlir.global internal constant @qt_g26("\00\00\80")
  llvm.mlir.global internal constant @qt_g27("\00\00@\00")
  llvm.mlir.global internal constant @qt_g28("\00\00\10")
  llvm.mlir.global internal constant @qt_g29("\00\00\00\00")
  llvm.mlir.global internal constant @qt_g30("\00\00\FF$")
  llvm.mlir.global internal constant @qt_g31("\00\00P\81\18")
  llvm.mlir.global internal constant @qt_g32("\00\00P\82\1F\FF")
  llvm.mlir.global internal constant @qt_g33("\00\00P\84\FF\FF\FF\FF")
  llvm.mlir.global internal constant @qt_g34("\00\00\FF")
  llvm.mlir.global internal constant @qt_g35("\00\00P\85ab")
  llvm.mlir.global internal constant @qt_g36("\00\00\D1\D7P\8B\08\9D\5C\0B\81p\DC\0B\CD4\D7\C1_P\88%\B6P\C3\CB\84+\87\DD/\02\F2\B5\86\AA`,\92\A1?\0Chuffman-name%x-raw\87\DA?\0Aq\1D\16")
  llvm.mlir.global internal constant @qt_g37("\00\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\7F")
  llvm.mlir.global internal constant @qt_g38("\00")
  llvm.mlir.global internal constant @qt_g39("\00\00Q\0B/index.html")
  llvm.mlir.global internal constant @qt_g40(":path: /index.html\0A")
  llvm.mlir.global internal constant @qt_g41("?\BD\01\C0\0Fwww.example.com\C1\0C/sample/path")
  llvm.mlir.global internal constant @qt_g42("\03\81\10\11")
  llvm.mlir.global internal constant @qt_g43(":authority: www.example.com\0A:path: /sample/path\0A")
  llvm.mlir.global internal constant @qt_g44("\84")
  llvm.mlir.global internal constant @qt_g45("Jcustom-key\0Ccustom-value")
  llvm.mlir.global internal constant @qt_g46("\01")
  llvm.mlir.global internal constant @qt_g47("\05\00\80\C1\81")
  llvm.mlir.global internal constant @qt_g48("H")
  llvm.mlir.global internal constant @qt_g49("\02")
  llvm.mlir.global internal constant @qt_g50(":authority: www.example.com\0A:path: /\0Acustom-key: custom-value\0A")
  llvm.mlir.global internal constant @qt_g51("\8C")
  llvm.mlir.global internal constant @qt_g52("\81\0Dcustom-value2")
  llvm.mlir.global internal constant @qt_g53("\06\00\84\80")
  llvm.mlir.global internal constant @qt_g54("\06\00\80")
  llvm.mlir.global internal constant @qt_g55("custom-key: custom-value2\0A")
  llvm.mlir.global internal constant @qt_g56("\90")
  llvm.mlir.global internal constant @qt_g57("?\BE\01")
  llvm.mlir.global internal constant @qt_g58("?A")
  llvm.mlir.global internal constant @qt_g59("\03\00\80")
  llvm.mlir.global internal constant @qt_g60(":path: /sample/path\0A")
  llvm.mlir.global internal constant @qt_g61("Jcustom-keyFvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv")
  llvm.mlir.global internal constant @qt_g62("\85\00")
  llvm.mlir.global internal constant @qt_g63("\05")
  llvm.mlir.global internal constant @qt_g64("?\BD\01")
  llvm.mlir.global internal constant @qt_g65("a\00\00")
  llvm.mlir.global internal constant @qt_g66("?\BD\01\C0\0F")
  llvm.mlir.global internal constant @qt_g67("www.")
  llvm.mlir.global internal constant @qt_g68("example.com\C1\0C/sample/path")
  llvm.mlir.global internal constant @qt_g69("\03\82\10")
  llvm.mlir.global internal constant @qt_g70("\03\81\10")
  llvm.mlir.global internal constant @qt_g71("?E@\00@\00@\00@\00@\00@\00@\00@\00@\00@\00")
  llvm.mlir.global internal constant @qt_g72("\04\00\80")
  llvm.mlir.global internal constant @qt_g73(": \0A")
  llvm.mlir.global internal constant @qt_g74("\80\01")
  llvm.mlir.global internal constant @qt_g75("\07\00")
  llvm.mlir.global internal constant @qt_g76("\05\00")
  llvm.mlir.global internal constant @qt_g77(":path")
  llvm.mlir.global internal constant @qt_g78("/index.html")
  llvm.mlir.global internal constant @qt_g79("/sample/path")
  llvm.mlir.global internal constant @qt_g80("\C0\0Fwww.example.com\C1\0C/sample/path")
  llvm.mlir.global internal constant @qt_g81("\04\80\10")
  llvm.mlir.global internal constant @qt_g82("custom-key: custom-value\0A")
  llvm.mlir.global internal constant @qt_g83("\88")
  llvm.mlir.global internal constant @qt_g84("/")
  llvm.mlir.global internal constant @qt_g85("\04\00\82\C1\80")
  llvm.mlir.global internal constant @qt_g86("custom-value2")
  llvm.mlir.global internal constant @qt_g87("\05\80\10")
  llvm.mlir.global internal constant @qt_g88("\80\0Dcustom-value2")
  llvm.mlir.global internal constant @qt_g89("x-long")
  llvm.mlir.global internal constant @qt_g90("vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv")
  llvm.mlir.global internal constant @qt_g91("\06\80\10")
  llvm.mlir.global internal constant @qt_g92("Fx-long<vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv")
  llvm.mlir.global internal constant @qt_g93("x-long: vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv\0A")
  llvm.mlir.global internal constant @qt_g94("\90\94")
  llvm.mlir.global internal constant @qt_g95("\07\80\10")
  llvm.mlir.global internal constant @qt_g96("content-length")
  llvm.mlir.global internal constant @qt_g97("1234")
  llvm.mlir.global internal constant @qt_g98("\00\00T\041234")
  llvm.mlir.global internal constant @qt_g99("content-length: 1234\0A")
  llvm.mlir.global internal constant @qt_g100("\98")
  llvm.mlir.global internal constant @qt_g101("?\E1\1F")
  llvm.mlir.global internal constant @qt_g102("example.org")
  llvm.mlir.global internal constant @qt_g103("user-agent")
  llvm.mlir.global internal constant @qt_g104("ring0-test")
  llvm.mlir.global internal constant @qt_g105("\03\81\D1\10\11")
  llvm.mlir.global internal constant @qt_g106("\C0\88/\91\D3]\05\5C\F6M\FF \87\B0\D5L\05\92T'")
  llvm.mlir.global internal constant @qt_g107(":method: GET\0A:authority: example.org\0Auser-agent: ring0-test\0A")
  llvm.mlir.global internal constant @qt_g108("\00\00P\88/\91\D3]\05\5C\F6M")
  llvm.mlir.global internal constant @qt_g109(":authority: example.org\0A")
  llvm.mlir.global internal constant @qt_g110("\80")
  llvm.mlir.global internal constant @qt_g111("\03\00\81\80")
  llvm.mlir.global internal constant @qt_g112(":authority: example.org\0Auser-agent: ring0-test\0A")
  llvm.mlir.global internal constant @qt_g113("?a")
  llvm.mlir.global internal constant @qt_g114("x-a")
  llvm.mlir.global internal constant @qt_g115("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
  llvm.mlir.global internal constant @qt_g116("\02\80\10")
  llvm.mlir.global internal constant @qt_g117("Cx-a(aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
  llvm.mlir.global internal constant @qt_g118("x-a: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\0A")
  llvm.mlir.global internal constant @qt_g119("x-b")
  llvm.mlir.global internal constant @qt_g120("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
  llvm.mlir.global internal constant @qt_g121("\00\00#x-b(bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
  llvm.mlir.global internal constant @qt_g122("x-b: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\0A")
  llvm.mlir.global internal constant @qt_g123("\03\80\10")
  llvm.mlir.global internal constant @qt_g124("Cx-b(bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
  llvm.mlir.global internal constant @qt_g125("\81")
  llvm.mlir.global internal constant @qt_g126("x-c")
  llvm.mlir.global internal constant @qt_g127("c")
  llvm.mlir.global internal constant @qt_g128("Cx-c\01c")
  llvm.mlir.global internal constant @qt_g129("\FF")
  llvm.mlir.global internal constant @qt_g130("I")
  llvm.mlir.global internal constant @qt_g131("x-d")
  llvm.mlir.global internal constant @qt_g132("dddddddddddddddddddddddddddddddddddddddd")

  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @qpack_dec_new(i64, i64) -> !llvm.ptr
  func.func private @qpack_dec_free(!llvm.ptr)
  func.func private @qpack_dec_encoder_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_dec_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_dec_unblocked(!llvm.ptr) -> i64
  func.func private @qpack_dec_cancel(!llvm.ptr, i64) -> i64
  func.func private @qpack_dec_out(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_dec_stat(!llvm.ptr, i64) -> i64
  func.func private @qpack_enc_new(i64) -> !llvm.ptr
  func.func private @qpack_enc_free(!llvm.ptr)
  func.func private @qpack_enc_settings(!llvm.ptr, i64, i64) -> i64
  func.func private @qpack_enc_decoder_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_out(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_enc_stat(!llvm.ptr, i64) -> i64
  func.func private @qpack_out_consume(!llvm.ptr, i64)
  func.func private @qpack_huff_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @qt_hb_text("Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0 text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8 en-US,en;q=0.5 gzip, deflate, br, zstd /assets/js/app.min.js?v=20261220 https://www.example.com/search?q=quic+tls") {alignment = 8 : i64}
  llvm.mlir.global internal constant @qt_hb_msg("bench: qpack huffman decode 248 bytes \00")
  llvm.mlir.global internal constant @qt_hb_cyc(" cycles\0A\00")
  func.func private @qpack_huff_len(!llvm.ptr, i64) -> i64
  func.func private @qpack_huff_encode(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_static_find(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64

  func.func private @qt_same(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i1 {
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
  // Field-line callback: appends "name: value\n" to the {buf, len, cap}
  // record at ctx; -28 when it does not fit.
  func.func private @qt_collect(%ctx: !llvm.ptr, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enospc = arith.constant -28 : i64
    %colon = arith.constant 58 : i8
    %space = arith.constant 32 : i8
    %nl8 = arith.constant 10 : i8
    %buf = layout.load %ctx, @qt_collect::@buf : !llvm.ptr -> !llvm.ptr
    %pos = layout.load %ctx, @qt_collect::@pos : !llvm.ptr -> i64
    %cap = layout.load %ctx, @qt_collect::@cap : !llvm.ptr -> i64
    %t0 = arith.addi %pos, %nl : i64
    %t1 = arith.addi %t0, %vl : i64
    %need = arith.addi %t1, %c3 : i64
    %over = arith.cmpi ugt, %need, %cap : i64
    %r = scf.if %over -> (i64) {
      scf.yield %enospc : i64
    } else {
      %d0 = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x0 = llvm.call @memcpy(%d0, %n, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %d1 = llvm.getelementptr %buf[%t0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %colon, %d1 : i8, !llvm.ptr
      %d2 = llvm.getelementptr %d1[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %space, %d2 : i8, !llvm.ptr
      %d3 = llvm.getelementptr %d1[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x1 = llvm.call @memcpy(%d3, %v, %vl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t2 = arith.addi %t1, %c2 : i64
      %d4 = llvm.getelementptr %buf[%t2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nl8, %d4 : i8, !llvm.ptr
      layout.store %need, %ctx, @qt_collect::@pos : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // qpack_dec_section with a cap-byte text buffer == rc and, when rc is 0,
  // the text equals want.
  func.func private @qt_dec_sec_text(%d: !llvm.ptr, %sid: i64, %blk: !llvm.ptr, %len: i64, %rc: i64, %cap: i64, %want: !llvm.ptr, %wl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x !llvm.array<2048 x i8> : (i64) -> !llvm.ptr
    %ctx = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    layout.store %out, %ctx, @qt_collect::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %ctx, @qt_collect::@pos : i64, !llvm.ptr
    layout.store %cap, %ctx, @qt_collect::@cap : i64, !llvm.ptr
    %fp = work.fn_addr @qt_collect
    %r = func.call @qpack_dec_section(%d, %sid, %blk, %len, %fp, %ctx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %okr = arith.cmpi eq, %r, %rc : i64
    %ol = layout.load %ctx, @qt_collect::@pos : !llvm.ptr -> i64
    %same = func.call @qt_same(%out, %ol, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %isok = arith.cmpi eq, %rc, %c0 : i64
    %t = arith.constant true
    %need = arith.select %isok, %same, %t : i1
    %ok = arith.andi %okr, %need : i1
    return %ok : i1
  }
  func.func private @qt_dec_sec(%d: !llvm.ptr, %sid: i64, %blk: !llvm.ptr, %len: i64, %rc: i64, %want: !llvm.ptr, %wl: i64) -> i1 {
    %cap = arith.constant 2048 : i64
    %ok = func.call @qt_dec_sec_text(%d, %sid, %blk, %len, %rc, %cap, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i1
    return %ok : i1
  }
  func.func private @qt_dec_sec_cap(%d: !llvm.ptr, %sid: i64, %blk: !llvm.ptr, %len: i64, %rc: i64, %cap: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %ok = func.call @qt_dec_sec_text(%d, %sid, %blk, %len, %rc, %cap, %blk, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i1
    return %ok : i1
  }
  func.func private @qt_dec_enc(%d: !llvm.ptr, %p: !llvm.ptr, %n: i64, %rc: i64) -> i1 {
    %r = func.call @qpack_dec_encoder_input(%d, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %rc : i64
    return %ok : i1
  }
  // The pending decoder-stream bytes equal want; they are consumed.
  func.func private @qt_dec_out(%d: !llvm.ptr, %want: !llvm.ptr, %wl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @qpack_dec_out(%d, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ok = func.call @qt_same(%p, %n, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %c0 = arith.constant 0 : i64
    %pos = arith.cmpi sgt, %n, %c0 : i64
    scf.if %pos {
      func.call @qpack_out_consume(%d, %n) : (!llvm.ptr, i64) -> ()
    }
    return %ok : i1
  }
  func.func private @qt_enc_out(%e: !llvm.ptr, %want: !llvm.ptr, %wl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @qpack_enc_out(%e, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ok = func.call @qt_same(%p, %n, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %c0 = arith.constant 0 : i64
    %pos = arith.cmpi sgt, %n, %c0 : i64
    scf.if %pos {
      func.call @qpack_out_consume(%e, %n) : (!llvm.ptr, i64) -> ()
    }
    return %ok : i1
  }
  func.func private @qt_enc_din(%e: !llvm.ptr, %p: !llvm.ptr, %n: i64, %rc: i64) -> i1 {
    %r = func.call @qpack_enc_decoder_input(%e, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %rc : i64
    return %ok : i1
  }
  // qpack_enc_section into a cap-byte buffer produces exactly want.
  func.func private @qt_enc_sec(%e: !llvm.ptr, %sid: i64, %f: !llvm.ptr, %n: i64, %cap: i64, %want: !llvm.ptr, %wl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<512 x i8> : (i64) -> !llvm.ptr
    %r = func.call @qpack_enc_section(%e, %sid, %f, %n, %buf, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = func.call @qt_same(%buf, %r, %want, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    return %ok : i1
  }
  func.func private @qt_enc_sec_rc(%e: !llvm.ptr, %sid: i64, %f: !llvm.ptr, %n: i64, %cap: i64, %rc: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<512 x i8> : (i64) -> !llvm.ptr
    %r = func.call @qpack_enc_section(%e, %sid, %f, %n, %buf, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %rc : i64
    return %ok : i1
  }
  // Huffman: plain encodes to enc (length and bytes) and enc decodes back.
  func.func private @qt_huff(%p: !llvm.ptr, %pl: i64, %h: !llvm.ptr, %hl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %l = func.call @qpack_huff_len(%p, %pl) : (!llvm.ptr, i64) -> i64
    %n = func.call @qpack_huff_encode(%buf, %p, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %okl = arith.cmpi eq, %l, %hl : i64
    %oke = func.call @qt_same(%buf, %n, %h, %hl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %m = func.call @qpack_huff_decode(%h, %hl, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %okd = func.call @qt_same(%out, %m, %p, %pl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a = arith.andi %okl, %oke : i1
    %ok = arith.andi %a, %okd : i1
    return %ok : i1
  }
  // qpack_static_find(name, value) == want and the stored name index == wn.
  func.func private @qt_find(%n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64, %want: i64, %wn: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = func.call @qpack_static_find(%n, %nl, %v, %vl, %slot) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %got = llvm.load %slot : !llvm.ptr -> i64
    %a = arith.cmpi eq, %r, %want : i64
    %b = arith.cmpi eq, %got, %wn : i64
    %ok = arith.andi %a, %b : i1
    return %ok : i1
  }

  // Every octet 0..255 (codes of 5 to 30 bits) round-trips through
  // qpack_huff_encode / qpack_huff_decode, ascending and descending (each
  // symbol then follows a different neighbour); the encoding without its
  // last octet is invalid (a cut symbol, not padding).
  func.func @test_qpack_huffman_all() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c1024 = arith.constant 1024 : i64
    %eproto = arith.constant -71 : i64
    %src = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %enc = llvm.alloca %c1024 x i8 : (i64) -> !llvm.ptr
    %dec = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %r:1 = scf.for %pass = %c0 to %c2 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      scf.for %i = %c0 to %c256 step %c1 : i64 {
        %down = arith.subi %c255, %i : i64
        %asc = arith.cmpi eq, %pass, %c0 : i64
        %v = arith.select %asc, %i, %down : i64
        %b = arith.trunci %v : i64 to i8
        %q = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %q : i8, !llvm.ptr
      }
      %hl = func.call @qpack_huff_len(%src, %c256) : (!llvm.ptr, i64) -> i64
      %hn = func.call @qpack_huff_encode(%enc, %src, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %okn = arith.cmpi eq, %hl, %hn : i64
      %e1 = func.call @t_expect(%e, %okn, %c1) : (i64, i1, i64) -> i64
      %m = func.call @qpack_huff_decode(%enc, %hn, %dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %same = func.call @qt_same(%dec, %m, %src, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %e2 = func.call @t_expect(%e1, %same, %c2) : (i64, i1, i64) -> i64
      // The 256 codes take 4658 bits (6 padding bits): without the last
      // octet the last symbol's code (26 bits for 255, 13 for 0) is cut
      // to 24 or 11 bits, longer than padding may be: invalid.
      %hm1 = arith.subi %hn, %c1 : i64
      %t = func.call @qpack_huff_decode(%enc, %hm1, %dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi eq, %t, %eproto : i64
      %e3 = func.call @t_expect(%e2, %bad, %c3) : (i64, i1, i64) -> i64
      scf.yield %e3 : i64
    }
    return %r#0 : i64
  }

  // TSC cycles to Huffman-decode a 248-byte header text (user agent, accept
  // lists, a path and a URL), best of 16 runs of 64 decodes each.
  func.func @test_qpack_huffman_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %max = arith.constant 9223372036854775807 : i64
    %n = arith.constant 248 : i64
    %src = llvm.mlir.addressof @qt_hb_text : !llvm.ptr
    %enc = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %dec = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %hn = func.call @qpack_huff_encode(%enc, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // The decoded lengths feed the verdict, so no timed call is dead code.
    %t:2 = scf.for %k = %c0 to %c16 step %c1 iter_args(%best = %max, %sum = %c0) -> (i64, i64) : i64 {
      %s0 = native.rdtsc
      %acc = scf.for %j = %c0 to %c64 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %m = func.call @qpack_huff_decode(%enc, %hn, %dec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %a1 = arith.addi %a, %m : i64
        scf.yield %a1 : i64
      }
      %s1 = native.rdtsc
      %d = arith.subi %s1, %s0 : i64
      %nb = arith.minui %best, %d : i64
      %ns = arith.addi %sum, %acc : i64
      scf.yield %nb, %ns : i64, i64
    }
    %per = arith.divui %t#0, %c64 : i64
    %mb = llvm.mlir.addressof @qt_hb_msg : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%per) : (i64) -> ()
    %mc = llvm.mlir.addressof @qt_hb_cyc : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %c1024 = arith.constant 1024 : i64
    %want = arith.muli %n, %c1024 : i64
    %oks = arith.cmpi eq, %t#1, %want : i64
    %e1 = func.call @t_expect(%c0, %oks, %c1) : (i64, i1, i64) -> i64
    %same = func.call @qt_same(%dec, %n, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %c2 = arith.constant 2 : i64
    %e2 = func.call @t_expect(%e1, %same, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }

  // RFC 7541 C.4 Huffman strings both ways and the shortest valid padding.
  func.func @test_qpack_huffman() -> i64 attributes {test.pure} {
    %a1 = llvm.mlir.addressof @qt_g0 : !llvm.ptr
    %k2 = arith.constant 15 : i64
    %a3 = llvm.mlir.addressof @qt_g1 : !llvm.ptr
    %k4 = arith.constant 12 : i64
    %r5 = func.call @qt_huff(%a1, %k2, %a3, %k4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a6 = llvm.mlir.addressof @qt_g2 : !llvm.ptr
    %k7 = arith.constant 8 : i64
    %a8 = llvm.mlir.addressof @qt_g3 : !llvm.ptr
    %k9 = arith.constant 6 : i64
    %r10 = func.call @qt_huff(%a6, %k7, %a8, %k9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a11 = llvm.mlir.addressof @qt_g4 : !llvm.ptr
    %k12 = arith.constant 10 : i64
    %a13 = llvm.mlir.addressof @qt_g5 : !llvm.ptr
    %k14 = arith.constant 8 : i64
    %r15 = func.call @qt_huff(%a11, %k12, %a13, %k14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a16 = llvm.mlir.addressof @qt_g6 : !llvm.ptr
    %k17 = arith.constant 12 : i64
    %a18 = llvm.mlir.addressof @qt_g7 : !llvm.ptr
    %k19 = arith.constant 9 : i64
    %r20 = func.call @qt_huff(%a16, %k17, %a18, %k19) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %k21 = arith.constant 0 : i64
    %k22 = arith.constant 0 : i64
    %r23 = func.call @qpack_dec_new(%k21, %k22) : (i64, i64) -> !llvm.ptr
    %a24 = llvm.mlir.addressof @qt_g8 : !llvm.ptr
    %k25 = arith.constant 5 : i64
    %a26 = llvm.mlir.addressof @qt_g9 : !llvm.ptr
    %k27 = arith.constant 14 : i64
    %k28 = arith.constant 0 : i64
    %k29 = arith.constant 0 : i64
    %r30 = func.call @qt_dec_sec(%r23, %k28, %a24, %k25, %k29, %a26, %k27) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_dec_free(%r23) : (!llvm.ptr) -> ()
    %z31 = arith.constant 0 : i64
    %i32 = arith.constant 5 : i64
    %s33 = arith.select %r30, %z31, %i32 : i64
    %i34 = arith.constant 4 : i64
    %s35 = arith.select %r20, %s33, %i34 : i64
    %i36 = arith.constant 3 : i64
    %s37 = arith.select %r15, %s35, %i36 : i64
    %i38 = arith.constant 2 : i64
    %s39 = arith.select %r10, %s37, %i38 : i64
    %i40 = arith.constant 1 : i64
    %s41 = arith.select %r5, %s39, %i40 : i64
    return %s41 : i64
  }

  // curl/nghttp3-style GET request field section; a callback error stops decoding.
  func.func @test_qpack_request() -> i64 attributes {test.pure} {
    %k1 = arith.constant 0 : i64
    %k2 = arith.constant 0 : i64
    %r3 = func.call @qpack_dec_new(%k1, %k2) : (i64, i64) -> !llvm.ptr
    %a4 = llvm.mlir.addressof @qt_g10 : !llvm.ptr
    %k5 = arith.constant 68 : i64
    %a6 = llvm.mlir.addressof @qt_g11 : !llvm.ptr
    %k7 = arith.constant 145 : i64
    %k8 = arith.constant 0 : i64
    %k9 = arith.constant 0 : i64
    %r10 = func.call @qt_dec_sec(%r3, %k8, %a4, %k5, %k9, %a6, %k7) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a11 = llvm.mlir.addressof @qt_g10 : !llvm.ptr
    %k12 = arith.constant 68 : i64
    %a13 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k15 = arith.constant 0 : i64
    %k16 = arith.constant -28 : i64
    %k17 = arith.constant 40 : i64
    %r18 = func.call @qt_dec_sec_cap(%r3, %k15, %a11, %k12, %k16, %k17) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    func.call @qpack_dec_free(%r3) : (!llvm.ptr) -> ()
    %z19 = arith.constant 0 : i64
    %i20 = arith.constant 2 : i64
    %s21 = arith.select %r18, %z19, %i20 : i64
    %i22 = arith.constant 1 : i64
    %s23 = arith.select %r10, %s21, %i22 : i64
    return %s23 : i64
  }

  // Static table spot checks: indexed lines and qpack_static_find.
  func.func @test_qpack_static() -> i64 attributes {test.pure} {
    %k1 = arith.constant 0 : i64
    %k2 = arith.constant 0 : i64
    %r3 = func.call @qpack_dec_new(%k1, %k2) : (i64, i64) -> !llvm.ptr
    %a4 = llvm.mlir.addressof @qt_g13 : !llvm.ptr
    %k5 = arith.constant 8 : i64
    %a6 = llvm.mlir.addressof @qt_g14 : !llvm.ptr
    %k7 = arith.constant 106 : i64
    %k8 = arith.constant 0 : i64
    %k9 = arith.constant 0 : i64
    %r10 = func.call @qt_dec_sec(%r3, %k8, %a4, %k5, %k9, %a6, %k7) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a11 = llvm.mlir.addressof @qt_g15 : !llvm.ptr
    %k12 = arith.constant 7 : i64
    %a13 = llvm.mlir.addressof @qt_g16 : !llvm.ptr
    %k14 = arith.constant 3 : i64
    %k15 = arith.constant 17 : i64
    %k16 = arith.constant 15 : i64
    %r17 = func.call @qt_find(%a11, %k12, %a13, %k14, %k15, %k16) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    %a18 = llvm.mlir.addressof @qt_g17 : !llvm.ptr
    %k19 = arith.constant 10 : i64
    %a20 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k21 = arith.constant 0 : i64
    %k22 = arith.constant 0 : i64
    %k23 = arith.constant 0 : i64
    %r24 = func.call @qt_find(%a18, %k19, %a20, %k21, %k22, %k23) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    %a25 = llvm.mlir.addressof @qt_g18 : !llvm.ptr
    %k26 = arith.constant 12 : i64
    %a27 = llvm.mlir.addressof @qt_g19 : !llvm.ptr
    %k28 = arith.constant 24 : i64
    %k29 = arith.constant 52 : i64
    %k30 = arith.constant 44 : i64
    %r31 = func.call @qt_find(%a25, %k26, %a27, %k28, %k29, %k30) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    %a32 = llvm.mlir.addressof @qt_g18 : !llvm.ptr
    %k33 = arith.constant 12 : i64
    %a34 = llvm.mlir.addressof @qt_g20 : !llvm.ptr
    %k35 = arith.constant 24 : i64
    %k36 = arith.constant -1 : i64
    %k37 = arith.constant 44 : i64
    %r38 = func.call @qt_find(%a32, %k33, %a34, %k35, %k36, %k37) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    %a39 = llvm.mlir.addressof @qt_g21 : !llvm.ptr
    %k40 = arith.constant 15 : i64
    %a41 = llvm.mlir.addressof @qt_g22 : !llvm.ptr
    %k42 = arith.constant 10 : i64
    %k43 = arith.constant 98 : i64
    %k44 = arith.constant 97 : i64
    %r45 = func.call @qt_find(%a39, %k40, %a41, %k42, %k43, %k44) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    %a46 = llvm.mlir.addressof @qt_g23 : !llvm.ptr
    %k47 = arith.constant 3 : i64
    %a48 = llvm.mlir.addressof @qt_g23 : !llvm.ptr
    %k49 = arith.constant 3 : i64
    %k50 = arith.constant -1 : i64
    %k51 = arith.constant -1 : i64
    %r52 = func.call @qt_find(%a46, %k47, %a48, %k49, %k50, %k51) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    func.call @qpack_dec_free(%r3) : (!llvm.ptr) -> ()
    %z53 = arith.constant 0 : i64
    %i54 = arith.constant 7 : i64
    %s55 = arith.select %r52, %z53, %i54 : i64
    %i56 = arith.constant 6 : i64
    %s57 = arith.select %r45, %s55, %i56 : i64
    %i58 = arith.constant 5 : i64
    %s59 = arith.select %r38, %s57, %i58 : i64
    %i60 = arith.constant 4 : i64
    %s61 = arith.select %r31, %s59, %i60 : i64
    %i62 = arith.constant 3 : i64
    %s63 = arith.select %r24, %s61, %i62 : i64
    %i64 = arith.constant 2 : i64
    %s65 = arith.select %r17, %s63, %i64 : i64
    %i66 = arith.constant 1 : i64
    %s67 = arith.select %r10, %s65, %i66 : i64
    return %s67 : i64
  }

  // Malformed field sections without a dynamic table are decompression failures (-71).
  func.func @test_qpack_reject() -> i64 attributes {test.pure} {
    %k1 = arith.constant 0 : i64
    %k2 = arith.constant 0 : i64
    %r3 = func.call @qpack_dec_new(%k1, %k2) : (i64, i64) -> !llvm.ptr
    %a4 = llvm.mlir.addressof @qt_g24 : !llvm.ptr
    %k5 = arith.constant 3 : i64
    %a6 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k7 = arith.constant 0 : i64
    %k8 = arith.constant 0 : i64
    %k9 = arith.constant -71 : i64
    %r10 = func.call @qt_dec_sec(%r3, %k8, %a4, %k5, %k9, %a6, %k7) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a11 = llvm.mlir.addressof @qt_g25 : !llvm.ptr
    %k12 = arith.constant 3 : i64
    %a13 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k14 = arith.constant 0 : i64
    %k15 = arith.constant 0 : i64
    %k16 = arith.constant -71 : i64
    %r17 = func.call @qt_dec_sec(%r3, %k15, %a11, %k12, %k16, %a13, %k14) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a18 = llvm.mlir.addressof @qt_g26 : !llvm.ptr
    %k19 = arith.constant 3 : i64
    %a20 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k21 = arith.constant 0 : i64
    %k22 = arith.constant 0 : i64
    %k23 = arith.constant -71 : i64
    %r24 = func.call @qt_dec_sec(%r3, %k22, %a18, %k19, %k23, %a20, %k21) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a25 = llvm.mlir.addressof @qt_g27 : !llvm.ptr
    %k26 = arith.constant 4 : i64
    %a27 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k28 = arith.constant 0 : i64
    %k29 = arith.constant 0 : i64
    %k30 = arith.constant -71 : i64
    %r31 = func.call @qt_dec_sec(%r3, %k29, %a25, %k26, %k30, %a27, %k28) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a32 = llvm.mlir.addressof @qt_g28 : !llvm.ptr
    %k33 = arith.constant 3 : i64
    %a34 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k35 = arith.constant 0 : i64
    %k36 = arith.constant 0 : i64
    %k37 = arith.constant -71 : i64
    %r38 = func.call @qt_dec_sec(%r3, %k36, %a32, %k33, %k37, %a34, %k35) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a39 = llvm.mlir.addressof @qt_g29 : !llvm.ptr
    %k40 = arith.constant 4 : i64
    %a41 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k42 = arith.constant 0 : i64
    %k43 = arith.constant 0 : i64
    %k44 = arith.constant -71 : i64
    %r45 = func.call @qt_dec_sec(%r3, %k43, %a39, %k40, %k44, %a41, %k42) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a46 = llvm.mlir.addressof @qt_g30 : !llvm.ptr
    %k47 = arith.constant 4 : i64
    %a48 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k49 = arith.constant 0 : i64
    %k50 = arith.constant 0 : i64
    %k51 = arith.constant -71 : i64
    %r52 = func.call @qt_dec_sec(%r3, %k50, %a46, %k47, %k51, %a48, %k49) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a53 = llvm.mlir.addressof @qt_g31 : !llvm.ptr
    %k54 = arith.constant 5 : i64
    %a55 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k56 = arith.constant 0 : i64
    %k57 = arith.constant 0 : i64
    %k58 = arith.constant -71 : i64
    %r59 = func.call @qt_dec_sec(%r3, %k57, %a53, %k54, %k58, %a55, %k56) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a60 = llvm.mlir.addressof @qt_g32 : !llvm.ptr
    %k61 = arith.constant 6 : i64
    %a62 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k63 = arith.constant 0 : i64
    %k64 = arith.constant 0 : i64
    %k65 = arith.constant -71 : i64
    %r66 = func.call @qt_dec_sec(%r3, %k64, %a60, %k61, %k65, %a62, %k63) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a67 = llvm.mlir.addressof @qt_g33 : !llvm.ptr
    %k68 = arith.constant 8 : i64
    %a69 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k70 = arith.constant 0 : i64
    %k71 = arith.constant 0 : i64
    %k72 = arith.constant -71 : i64
    %r73 = func.call @qt_dec_sec(%r3, %k71, %a67, %k68, %k72, %a69, %k70) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a74 = llvm.mlir.addressof @qt_g34 : !llvm.ptr
    %k75 = arith.constant 3 : i64
    %a76 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k77 = arith.constant 0 : i64
    %k78 = arith.constant 0 : i64
    %k79 = arith.constant -71 : i64
    %r80 = func.call @qt_dec_sec(%r3, %k78, %a74, %k75, %k79, %a76, %k77) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a81 = llvm.mlir.addressof @qt_g35 : !llvm.ptr
    %k82 = arith.constant 6 : i64
    %a83 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k84 = arith.constant 0 : i64
    %k85 = arith.constant 0 : i64
    %k86 = arith.constant -71 : i64
    %r87 = func.call @qt_dec_sec(%r3, %k85, %a81, %k82, %k86, %a83, %k84) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a88 = llvm.mlir.addressof @qt_g36 : !llvm.ptr
    %k89 = arith.constant 67 : i64
    %a90 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k91 = arith.constant 0 : i64
    %k92 = arith.constant 0 : i64
    %k93 = arith.constant -71 : i64
    %r94 = func.call @qt_dec_sec(%r3, %k92, %a88, %k89, %k93, %a90, %k91) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a95 = llvm.mlir.addressof @qt_g37 : !llvm.ptr
    %k96 = arith.constant 14 : i64
    %a97 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k98 = arith.constant 0 : i64
    %k99 = arith.constant 0 : i64
    %k100 = arith.constant -71 : i64
    %r101 = func.call @qt_dec_sec(%r3, %k99, %a95, %k96, %k100, %a97, %k98) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a102 = llvm.mlir.addressof @qt_g38 : !llvm.ptr
    %k103 = arith.constant 1 : i64
    %a104 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k105 = arith.constant 0 : i64
    %k106 = arith.constant 0 : i64
    %k107 = arith.constant -71 : i64
    %r108 = func.call @qt_dec_sec(%r3, %k106, %a102, %k103, %k107, %a104, %k105) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a109 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k110 = arith.constant 0 : i64
    %a111 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k112 = arith.constant 0 : i64
    %k113 = arith.constant 0 : i64
    %k114 = arith.constant -71 : i64
    %r115 = func.call @qt_dec_sec(%r3, %k113, %a109, %k110, %k114, %a111, %k112) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_dec_free(%r3) : (!llvm.ptr) -> ()
    %z116 = arith.constant 0 : i64
    %i117 = arith.constant 16 : i64
    %s118 = arith.select %r115, %z116, %i117 : i64
    %i119 = arith.constant 15 : i64
    %s120 = arith.select %r108, %s118, %i119 : i64
    %i121 = arith.constant 14 : i64
    %s122 = arith.select %r101, %s120, %i121 : i64
    %i123 = arith.constant 13 : i64
    %s124 = arith.select %r94, %s122, %i123 : i64
    %i125 = arith.constant 12 : i64
    %s126 = arith.select %r87, %s124, %i125 : i64
    %i127 = arith.constant 11 : i64
    %s128 = arith.select %r80, %s126, %i127 : i64
    %i129 = arith.constant 10 : i64
    %s130 = arith.select %r73, %s128, %i129 : i64
    %i131 = arith.constant 9 : i64
    %s132 = arith.select %r66, %s130, %i131 : i64
    %i133 = arith.constant 8 : i64
    %s134 = arith.select %r59, %s132, %i133 : i64
    %i135 = arith.constant 7 : i64
    %s136 = arith.select %r52, %s134, %i135 : i64
    %i137 = arith.constant 6 : i64
    %s138 = arith.select %r45, %s136, %i137 : i64
    %i139 = arith.constant 5 : i64
    %s140 = arith.select %r38, %s138, %i139 : i64
    %i141 = arith.constant 4 : i64
    %s142 = arith.select %r31, %s140, %i141 : i64
    %i143 = arith.constant 3 : i64
    %s144 = arith.select %r24, %s142, %i143 : i64
    %i145 = arith.constant 2 : i64
    %s146 = arith.select %r17, %s144, %i145 : i64
    %i147 = arith.constant 1 : i64
    %s148 = arith.select %r10, %s146, %i147 : i64
    return %s148 : i64
  }

  // RFC 9204 B.1-B.5 through the decoder: fields and decoder-stream bytes.
  func.func @test_qpack_rfc_decoder() -> i64 attributes {test.pure} {
    %k1 = arith.constant 220 : i64
    %k2 = arith.constant 16 : i64
    %r3 = func.call @qpack_dec_new(%k1, %k2) : (i64, i64) -> !llvm.ptr
    %a4 = llvm.mlir.addressof @qt_g39 : !llvm.ptr
    %k5 = arith.constant 15 : i64
    %a6 = llvm.mlir.addressof @qt_g40 : !llvm.ptr
    %k7 = arith.constant 19 : i64
    %k8 = arith.constant 0 : i64
    %k9 = arith.constant 0 : i64
    %r10 = func.call @qt_dec_sec(%r3, %k8, %a4, %k5, %k9, %a6, %k7) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a11 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k12 = arith.constant 0 : i64
    %r13 = func.call @qt_dec_out(%r3, %a11, %k12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a14 = llvm.mlir.addressof @qt_g41 : !llvm.ptr
    %k15 = arith.constant 34 : i64
    %k16 = arith.constant 0 : i64
    %r17 = func.call @qt_dec_enc(%r3, %a14, %k15, %k16) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a18 = llvm.mlir.addressof @qt_g42 : !llvm.ptr
    %k19 = arith.constant 4 : i64
    %a20 = llvm.mlir.addressof @qt_g43 : !llvm.ptr
    %k21 = arith.constant 48 : i64
    %k22 = arith.constant 4 : i64
    %k23 = arith.constant 0 : i64
    %r24 = func.call @qt_dec_sec(%r3, %k22, %a18, %k19, %k23, %a20, %k21) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a25 = llvm.mlir.addressof @qt_g44 : !llvm.ptr
    %k26 = arith.constant 1 : i64
    %r27 = func.call @qt_dec_out(%r3, %a25, %k26) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a28 = llvm.mlir.addressof @qt_g45 : !llvm.ptr
    %k29 = arith.constant 24 : i64
    %k30 = arith.constant 0 : i64
    %r31 = func.call @qt_dec_enc(%r3, %a28, %k29, %k30) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a32 = llvm.mlir.addressof @qt_g46 : !llvm.ptr
    %k33 = arith.constant 1 : i64
    %r34 = func.call @qt_dec_out(%r3, %a32, %k33) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a35 = llvm.mlir.addressof @qt_g47 : !llvm.ptr
    %k36 = arith.constant 5 : i64
    %a37 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k38 = arith.constant 0 : i64
    %k39 = arith.constant 8 : i64
    %k40 = arith.constant 1 : i64
    %r41 = func.call @qt_dec_sec(%r3, %k39, %a35, %k36, %k40, %a37, %k38) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %k42 = arith.constant 8 : i64
    %r43 = func.call @qpack_dec_cancel(%r3, %k42) : (!llvm.ptr, i64) -> i64
    %k45 = arith.constant 0 : i64
    %c44 = arith.cmpi eq, %r43, %k45 : i64
    %a46 = llvm.mlir.addressof @qt_g48 : !llvm.ptr
    %k47 = arith.constant 1 : i64
    %r48 = func.call @qt_dec_out(%r3, %a46, %k47) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r49 = func.call @qpack_dec_unblocked(%r3) : (!llvm.ptr) -> i64
    %k51 = arith.constant -1 : i64
    %c50 = arith.cmpi eq, %r49, %k51 : i64
    %a52 = llvm.mlir.addressof @qt_g47 : !llvm.ptr
    %k53 = arith.constant 5 : i64
    %a54 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k55 = arith.constant 0 : i64
    %k56 = arith.constant 12 : i64
    %k57 = arith.constant 1 : i64
    %r58 = func.call @qt_dec_sec(%r3, %k56, %a52, %k53, %k57, %a54, %k55) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %r59 = func.call @qpack_dec_unblocked(%r3) : (!llvm.ptr) -> i64
    %k61 = arith.constant -1 : i64
    %c60 = arith.cmpi eq, %r59, %k61 : i64
    %a62 = llvm.mlir.addressof @qt_g49 : !llvm.ptr
    %k63 = arith.constant 1 : i64
    %k64 = arith.constant 0 : i64
    %r65 = func.call @qt_dec_enc(%r3, %a62, %k63, %k64) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %r66 = func.call @qpack_dec_unblocked(%r3) : (!llvm.ptr) -> i64
    %k68 = arith.constant 12 : i64
    %c67 = arith.cmpi eq, %r66, %k68 : i64
    %r69 = func.call @qpack_dec_unblocked(%r3) : (!llvm.ptr) -> i64
    %k71 = arith.constant -1 : i64
    %c70 = arith.cmpi eq, %r69, %k71 : i64
    %a72 = llvm.mlir.addressof @qt_g47 : !llvm.ptr
    %k73 = arith.constant 5 : i64
    %a74 = llvm.mlir.addressof @qt_g50 : !llvm.ptr
    %k75 = arith.constant 62 : i64
    %k76 = arith.constant 12 : i64
    %k77 = arith.constant 0 : i64
    %r78 = func.call @qt_dec_sec(%r3, %k76, %a72, %k73, %k77, %a74, %k75) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a79 = llvm.mlir.addressof @qt_g51 : !llvm.ptr
    %k80 = arith.constant 1 : i64
    %r81 = func.call @qt_dec_out(%r3, %a79, %k80) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a82 = llvm.mlir.addressof @qt_g52 : !llvm.ptr
    %k83 = arith.constant 15 : i64
    %k84 = arith.constant 0 : i64
    %r85 = func.call @qt_dec_enc(%r3, %a82, %k83, %k84) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a86 = llvm.mlir.addressof @qt_g46 : !llvm.ptr
    %k87 = arith.constant 1 : i64
    %r88 = func.call @qt_dec_out(%r3, %a86, %k87) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a89 = llvm.mlir.addressof @qt_g53 : !llvm.ptr
    %k90 = arith.constant 4 : i64
    %a91 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k92 = arith.constant 0 : i64
    %k93 = arith.constant 16 : i64
    %k94 = arith.constant -71 : i64
    %r95 = func.call @qt_dec_sec(%r3, %k93, %a89, %k90, %k94, %a91, %k92) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a96 = llvm.mlir.addressof @qt_g54 : !llvm.ptr
    %k97 = arith.constant 3 : i64
    %a98 = llvm.mlir.addressof @qt_g55 : !llvm.ptr
    %k99 = arith.constant 26 : i64
    %k100 = arith.constant 16 : i64
    %k101 = arith.constant 0 : i64
    %r102 = func.call @qt_dec_sec(%r3, %k100, %a96, %k97, %k101, %a98, %k99) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a103 = llvm.mlir.addressof @qt_g56 : !llvm.ptr
    %k104 = arith.constant 1 : i64
    %r105 = func.call @qt_dec_out(%r3, %a103, %k104) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k106 = arith.constant 0 : i64
    %r107 = func.call @qpack_dec_stat(%r3, %k106) : (!llvm.ptr, i64) -> i64
    %k109 = arith.constant 5 : i64
    %c108 = arith.cmpi eq, %r107, %k109 : i64
    %k110 = arith.constant 1 : i64
    %r111 = func.call @qpack_dec_stat(%r3, %k110) : (!llvm.ptr, i64) -> i64
    %k113 = arith.constant 5 : i64
    %c112 = arith.cmpi eq, %r111, %k113 : i64
    %k114 = arith.constant 2 : i64
    %r115 = func.call @qpack_dec_stat(%r3, %k114) : (!llvm.ptr, i64) -> i64
    %k117 = arith.constant 2 : i64
    %c116 = arith.cmpi eq, %r115, %k117 : i64
    %k118 = arith.constant 3 : i64
    %r119 = func.call @qpack_dec_stat(%r3, %k118) : (!llvm.ptr, i64) -> i64
    %k121 = arith.constant 3 : i64
    %c120 = arith.cmpi eq, %r119, %k121 : i64
    %k122 = arith.constant 4 : i64
    %r123 = func.call @qpack_dec_stat(%r3, %k122) : (!llvm.ptr, i64) -> i64
    %k125 = arith.constant 1 : i64
    %c124 = arith.cmpi eq, %r123, %k125 : i64
    func.call @qpack_dec_free(%r3) : (!llvm.ptr) -> ()
    %z126 = arith.constant 0 : i64
    %i127 = arith.constant 28 : i64
    %s128 = arith.select %c124, %z126, %i127 : i64
    %i129 = arith.constant 27 : i64
    %s130 = arith.select %c120, %s128, %i129 : i64
    %i131 = arith.constant 26 : i64
    %s132 = arith.select %c116, %s130, %i131 : i64
    %i133 = arith.constant 25 : i64
    %s134 = arith.select %c112, %s132, %i133 : i64
    %i135 = arith.constant 24 : i64
    %s136 = arith.select %c108, %s134, %i135 : i64
    %i137 = arith.constant 23 : i64
    %s138 = arith.select %r105, %s136, %i137 : i64
    %i139 = arith.constant 22 : i64
    %s140 = arith.select %r102, %s138, %i139 : i64
    %i141 = arith.constant 21 : i64
    %s142 = arith.select %r95, %s140, %i141 : i64
    %i143 = arith.constant 20 : i64
    %s144 = arith.select %r88, %s142, %i143 : i64
    %i145 = arith.constant 19 : i64
    %s146 = arith.select %r85, %s144, %i145 : i64
    %i147 = arith.constant 18 : i64
    %s148 = arith.select %r81, %s146, %i147 : i64
    %i149 = arith.constant 17 : i64
    %s150 = arith.select %r78, %s148, %i149 : i64
    %i151 = arith.constant 16 : i64
    %s152 = arith.select %c70, %s150, %i151 : i64
    %i153 = arith.constant 15 : i64
    %s154 = arith.select %c67, %s152, %i153 : i64
    %i155 = arith.constant 14 : i64
    %s156 = arith.select %r65, %s154, %i155 : i64
    %i157 = arith.constant 13 : i64
    %s158 = arith.select %c60, %s156, %i157 : i64
    %i159 = arith.constant 12 : i64
    %s160 = arith.select %r58, %s158, %i159 : i64
    %i161 = arith.constant 11 : i64
    %s162 = arith.select %c50, %s160, %i161 : i64
    %i163 = arith.constant 10 : i64
    %s164 = arith.select %r48, %s162, %i163 : i64
    %i165 = arith.constant 9 : i64
    %s166 = arith.select %c44, %s164, %i165 : i64
    %i167 = arith.constant 8 : i64
    %s168 = arith.select %r41, %s166, %i167 : i64
    %i169 = arith.constant 7 : i64
    %s170 = arith.select %r34, %s168, %i169 : i64
    %i171 = arith.constant 6 : i64
    %s172 = arith.select %r31, %s170, %i171 : i64
    %i173 = arith.constant 5 : i64
    %s174 = arith.select %r27, %s172, %i173 : i64
    %i175 = arith.constant 4 : i64
    %s176 = arith.select %r24, %s174, %i175 : i64
    %i177 = arith.constant 3 : i64
    %s178 = arith.select %r17, %s176, %i177 : i64
    %i179 = arith.constant 2 : i64
    %s180 = arith.select %r13, %s178, %i179 : i64
    %i181 = arith.constant 1 : i64
    %s182 = arith.select %r10, %s180, %i181 : i64
    return %s182 : i64
  }

  // Decoder: capacity, eviction, encoder-stream errors, partial instructions, blocked-stream limit, Required Insert Count wrap and Base checks.
  func.func @test_qpack_dec_errors() -> i64 attributes {test.pure} {
    %k1 = arith.constant 220 : i64
    %k2 = arith.constant 16 : i64
    %r3 = func.call @qpack_dec_new(%k1, %k2) : (i64, i64) -> !llvm.ptr
    %a4 = llvm.mlir.addressof @qt_g57 : !llvm.ptr
    %k5 = arith.constant 3 : i64
    %k6 = arith.constant -71 : i64
    %r7 = func.call @qt_dec_enc(%r3, %a4, %k5, %k6) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    func.call @qpack_dec_free(%r3) : (!llvm.ptr) -> ()
    %k8 = arith.constant 220 : i64
    %k9 = arith.constant 16 : i64
    %r10 = func.call @qpack_dec_new(%k8, %k9) : (i64, i64) -> !llvm.ptr
    %a11 = llvm.mlir.addressof @qt_g41 : !llvm.ptr
    %k12 = arith.constant 34 : i64
    %k13 = arith.constant 0 : i64
    %r14 = func.call @qt_dec_enc(%r10, %a11, %k12, %k13) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a15 = llvm.mlir.addressof @qt_g58 : !llvm.ptr
    %k16 = arith.constant 2 : i64
    %k17 = arith.constant 0 : i64
    %r18 = func.call @qt_dec_enc(%r10, %a15, %k16, %k17) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a19 = llvm.mlir.addressof @qt_g42 : !llvm.ptr
    %k20 = arith.constant 4 : i64
    %a21 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k22 = arith.constant 0 : i64
    %k23 = arith.constant 0 : i64
    %k24 = arith.constant -71 : i64
    %r25 = func.call @qt_dec_sec(%r10, %k23, %a19, %k20, %k24, %a21, %k22) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a26 = llvm.mlir.addressof @qt_g59 : !llvm.ptr
    %k27 = arith.constant 3 : i64
    %a28 = llvm.mlir.addressof @qt_g60 : !llvm.ptr
    %k29 = arith.constant 20 : i64
    %k30 = arith.constant 4 : i64
    %k31 = arith.constant 0 : i64
    %r32 = func.call @qt_dec_sec(%r10, %k30, %a26, %k27, %k31, %a28, %k29) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a33 = llvm.mlir.addressof @qt_g44 : !llvm.ptr
    %k34 = arith.constant 1 : i64
    %r35 = func.call @qt_dec_out(%r10, %a33, %k34) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a36 = llvm.mlir.addressof @qt_g61 : !llvm.ptr
    %k37 = arith.constant 82 : i64
    %k38 = arith.constant -71 : i64
    %r39 = func.call @qt_dec_enc(%r10, %a36, %k37, %k38) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    func.call @qpack_dec_free(%r10) : (!llvm.ptr) -> ()
    %k40 = arith.constant 220 : i64
    %k41 = arith.constant 16 : i64
    %r42 = func.call @qpack_dec_new(%k40, %k41) : (i64, i64) -> !llvm.ptr
    %a43 = llvm.mlir.addressof @qt_g41 : !llvm.ptr
    %k44 = arith.constant 34 : i64
    %k45 = arith.constant 0 : i64
    %r46 = func.call @qt_dec_enc(%r42, %a43, %k44, %k45) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a47 = llvm.mlir.addressof @qt_g62 : !llvm.ptr
    %k48 = arith.constant 2 : i64
    %k49 = arith.constant -71 : i64
    %r50 = func.call @qt_dec_enc(%r42, %a47, %k48, %k49) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    func.call @qpack_dec_free(%r42) : (!llvm.ptr) -> ()
    %k51 = arith.constant 220 : i64
    %k52 = arith.constant 16 : i64
    %r53 = func.call @qpack_dec_new(%k51, %k52) : (i64, i64) -> !llvm.ptr
    %a54 = llvm.mlir.addressof @qt_g41 : !llvm.ptr
    %k55 = arith.constant 34 : i64
    %k56 = arith.constant 0 : i64
    %r57 = func.call @qt_dec_enc(%r53, %a54, %k55, %k56) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a58 = llvm.mlir.addressof @qt_g63 : !llvm.ptr
    %k59 = arith.constant 1 : i64
    %k60 = arith.constant -71 : i64
    %r61 = func.call @qt_dec_enc(%r53, %a58, %k59, %k60) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    func.call @qpack_dec_free(%r53) : (!llvm.ptr) -> ()
    %k62 = arith.constant 220 : i64
    %k63 = arith.constant 16 : i64
    %r64 = func.call @qpack_dec_new(%k62, %k63) : (i64, i64) -> !llvm.ptr
    %a65 = llvm.mlir.addressof @qt_g64 : !llvm.ptr
    %k66 = arith.constant 3 : i64
    %k67 = arith.constant 0 : i64
    %r68 = func.call @qt_dec_enc(%r64, %a65, %k66, %k67) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a69 = llvm.mlir.addressof @qt_g65 : !llvm.ptr
    %k70 = arith.constant 3 : i64
    %k71 = arith.constant -71 : i64
    %r72 = func.call @qt_dec_enc(%r64, %a69, %k70, %k71) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    func.call @qpack_dec_free(%r64) : (!llvm.ptr) -> ()
    %k73 = arith.constant 220 : i64
    %k74 = arith.constant 16 : i64
    %r75 = func.call @qpack_dec_new(%k73, %k74) : (i64, i64) -> !llvm.ptr
    %a76 = llvm.mlir.addressof @qt_g66 : !llvm.ptr
    %k77 = arith.constant 5 : i64
    %k78 = arith.constant 0 : i64
    %r79 = func.call @qt_dec_enc(%r75, %a76, %k77, %k78) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a80 = llvm.mlir.addressof @qt_g67 : !llvm.ptr
    %k81 = arith.constant 4 : i64
    %k82 = arith.constant 0 : i64
    %r83 = func.call @qt_dec_enc(%r75, %a80, %k81, %k82) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k84 = arith.constant 0 : i64
    %r85 = func.call @qpack_dec_stat(%r75, %k84) : (!llvm.ptr, i64) -> i64
    %k87 = arith.constant 0 : i64
    %c86 = arith.cmpi eq, %r85, %k87 : i64
    %a88 = llvm.mlir.addressof @qt_g68 : !llvm.ptr
    %k89 = arith.constant 25 : i64
    %k90 = arith.constant 0 : i64
    %r91 = func.call @qt_dec_enc(%r75, %a88, %k89, %k90) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k92 = arith.constant 0 : i64
    %r93 = func.call @qpack_dec_stat(%r75, %k92) : (!llvm.ptr, i64) -> i64
    %k95 = arith.constant 2 : i64
    %c94 = arith.cmpi eq, %r93, %k95 : i64
    %a96 = llvm.mlir.addressof @qt_g42 : !llvm.ptr
    %k97 = arith.constant 4 : i64
    %a98 = llvm.mlir.addressof @qt_g43 : !llvm.ptr
    %k99 = arith.constant 48 : i64
    %k100 = arith.constant 4 : i64
    %k101 = arith.constant 0 : i64
    %r102 = func.call @qt_dec_sec(%r75, %k100, %a96, %k97, %k101, %a98, %k99) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a103 = llvm.mlir.addressof @qt_g69 : !llvm.ptr
    %k104 = arith.constant 3 : i64
    %a105 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k106 = arith.constant 0 : i64
    %k107 = arith.constant 8 : i64
    %k108 = arith.constant -71 : i64
    %r109 = func.call @qt_dec_sec(%r75, %k107, %a103, %k104, %k108, %a105, %k106) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a110 = llvm.mlir.addressof @qt_g70 : !llvm.ptr
    %k111 = arith.constant 3 : i64
    %a112 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k113 = arith.constant 0 : i64
    %k114 = arith.constant 8 : i64
    %k115 = arith.constant -71 : i64
    %r116 = func.call @qt_dec_sec(%r75, %k114, %a110, %k111, %k115, %a112, %k113) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_dec_free(%r75) : (!llvm.ptr) -> ()
    %k117 = arith.constant 220 : i64
    %k118 = arith.constant 1 : i64
    %r119 = func.call @qpack_dec_new(%k117, %k118) : (i64, i64) -> !llvm.ptr
    %a120 = llvm.mlir.addressof @qt_g42 : !llvm.ptr
    %k121 = arith.constant 4 : i64
    %a122 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k123 = arith.constant 0 : i64
    %k124 = arith.constant 0 : i64
    %k125 = arith.constant 1 : i64
    %r126 = func.call @qt_dec_sec(%r119, %k124, %a120, %k121, %k125, %a122, %k123) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a127 = llvm.mlir.addressof @qt_g42 : !llvm.ptr
    %k128 = arith.constant 4 : i64
    %a129 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k130 = arith.constant 0 : i64
    %k131 = arith.constant 4 : i64
    %k132 = arith.constant -71 : i64
    %r133 = func.call @qt_dec_sec(%r119, %k131, %a127, %k128, %k132, %a129, %k130) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_dec_free(%r119) : (!llvm.ptr) -> ()
    %k134 = arith.constant 100 : i64
    %k135 = arith.constant 16 : i64
    %r136 = func.call @qpack_dec_new(%k134, %k135) : (i64, i64) -> !llvm.ptr
    %a137 = llvm.mlir.addressof @qt_g71 : !llvm.ptr
    %k138 = arith.constant 22 : i64
    %k139 = arith.constant 0 : i64
    %r140 = func.call @qt_dec_enc(%r136, %a137, %k138, %k139) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k141 = arith.constant 0 : i64
    %r142 = func.call @qpack_dec_stat(%r136, %k141) : (!llvm.ptr, i64) -> i64
    %k144 = arith.constant 10 : i64
    %c143 = arith.cmpi eq, %r142, %k144 : i64
    %a145 = llvm.mlir.addressof @qt_g72 : !llvm.ptr
    %k146 = arith.constant 3 : i64
    %a147 = llvm.mlir.addressof @qt_g73 : !llvm.ptr
    %k148 = arith.constant 3 : i64
    %k149 = arith.constant 0 : i64
    %k150 = arith.constant 0 : i64
    %r151 = func.call @qt_dec_sec(%r136, %k149, %a145, %k146, %k150, %a147, %k148) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a152 = llvm.mlir.addressof @qt_g74 : !llvm.ptr
    %k153 = arith.constant 2 : i64
    %r154 = func.call @qt_dec_out(%r136, %a152, %k153) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a155 = llvm.mlir.addressof @qt_g75 : !llvm.ptr
    %k156 = arith.constant 2 : i64
    %a157 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k158 = arith.constant 0 : i64
    %k159 = arith.constant 4 : i64
    %k160 = arith.constant -71 : i64
    %r161 = func.call @qt_dec_sec(%r136, %k159, %a155, %k156, %k160, %a157, %k158) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_dec_free(%r136) : (!llvm.ptr) -> ()
    %k162 = arith.constant 100 : i64
    %k163 = arith.constant 16 : i64
    %r164 = func.call @qpack_dec_new(%k162, %k163) : (i64, i64) -> !llvm.ptr
    %a165 = llvm.mlir.addressof @qt_g76 : !llvm.ptr
    %k166 = arith.constant 2 : i64
    %a167 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k168 = arith.constant 0 : i64
    %k169 = arith.constant 0 : i64
    %k170 = arith.constant -71 : i64
    %r171 = func.call @qt_dec_sec(%r164, %k169, %a165, %k166, %k170, %a167, %k168) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    func.call @qpack_dec_free(%r164) : (!llvm.ptr) -> ()
    %z172 = arith.constant 0 : i64
    %i173 = arith.constant 29 : i64
    %s174 = arith.select %r171, %z172, %i173 : i64
    %i175 = arith.constant 28 : i64
    %s176 = arith.select %r161, %s174, %i175 : i64
    %i177 = arith.constant 27 : i64
    %s178 = arith.select %r154, %s176, %i177 : i64
    %i179 = arith.constant 26 : i64
    %s180 = arith.select %r151, %s178, %i179 : i64
    %i181 = arith.constant 25 : i64
    %s182 = arith.select %c143, %s180, %i181 : i64
    %i183 = arith.constant 24 : i64
    %s184 = arith.select %r140, %s182, %i183 : i64
    %i185 = arith.constant 23 : i64
    %s186 = arith.select %r133, %s184, %i185 : i64
    %i187 = arith.constant 22 : i64
    %s188 = arith.select %r126, %s186, %i187 : i64
    %i189 = arith.constant 21 : i64
    %s190 = arith.select %r116, %s188, %i189 : i64
    %i191 = arith.constant 20 : i64
    %s192 = arith.select %r109, %s190, %i191 : i64
    %i193 = arith.constant 19 : i64
    %s194 = arith.select %r102, %s192, %i193 : i64
    %i195 = arith.constant 18 : i64
    %s196 = arith.select %c94, %s194, %i195 : i64
    %i197 = arith.constant 17 : i64
    %s198 = arith.select %r91, %s196, %i197 : i64
    %i199 = arith.constant 16 : i64
    %s200 = arith.select %c86, %s198, %i199 : i64
    %i201 = arith.constant 15 : i64
    %s202 = arith.select %r83, %s200, %i201 : i64
    %i203 = arith.constant 14 : i64
    %s204 = arith.select %r79, %s202, %i203 : i64
    %i205 = arith.constant 13 : i64
    %s206 = arith.select %r72, %s204, %i205 : i64
    %i207 = arith.constant 12 : i64
    %s208 = arith.select %r68, %s206, %i207 : i64
    %i209 = arith.constant 11 : i64
    %s210 = arith.select %r61, %s208, %i209 : i64
    %i211 = arith.constant 10 : i64
    %s212 = arith.select %r57, %s210, %i211 : i64
    %i213 = arith.constant 9 : i64
    %s214 = arith.select %r50, %s212, %i213 : i64
    %i215 = arith.constant 8 : i64
    %s216 = arith.select %r46, %s214, %i215 : i64
    %i217 = arith.constant 7 : i64
    %s218 = arith.select %r39, %s216, %i217 : i64
    %i219 = arith.constant 6 : i64
    %s220 = arith.select %r35, %s218, %i219 : i64
    %i221 = arith.constant 5 : i64
    %s222 = arith.select %r32, %s220, %i221 : i64
    %i223 = arith.constant 4 : i64
    %s224 = arith.select %r25, %s222, %i223 : i64
    %i225 = arith.constant 3 : i64
    %s226 = arith.select %r18, %s224, %i225 : i64
    %i227 = arith.constant 2 : i64
    %s228 = arith.select %r14, %s226, %i227 : i64
    %i229 = arith.constant 1 : i64
    %s230 = arith.select %r7, %s228, %i229 : i64
    return %s230 : i64
  }

  // Encoder without Huffman: byte-exact RFC 9204 B.1, B.2 (Set Dynamic Table Capacity, inserts with static name references, post-Base references) and B.3 (literal-name insert), then dynamic name reference, eviction and Duplicate of a draining entry; each step decoded back.
  func.func @test_qpack_rfc_encoder() -> i64 attributes {test.pure} {
    %k1 = arith.constant 1 : i64
    %r2 = func.call @qpack_enc_new(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 220 : i64
    %k4 = arith.constant 16 : i64
    %r5 = func.call @qpack_dec_new(%k3, %k4) : (i64, i64) -> !llvm.ptr
    %k7 = arith.constant 1 : i64
    %f6 = llvm.alloca %k7 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a8 = llvm.mlir.addressof @qt_g77 : !llvm.ptr
    %k9 = arith.constant 5 : i64
    %a10 = llvm.mlir.addressof @qt_g78 : !llvm.ptr
    %k11 = arith.constant 11 : i64
    %q12 = layout.addr %f6, @qpack_fields::@f : !llvm.ptr
    llvm.store %a8, %q12 : !llvm.ptr, !llvm.ptr
    %ly2 = arith.constant 0 : i64
    %ly1 = layout.addr %f6, @qpack_fields::@f[%ly2] : !llvm.ptr
    %q13 = layout.addr %ly1, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k9, %q13 : i64, !llvm.ptr
    %ly4 = arith.constant 0 : i64
    %ly3 = layout.addr %f6, @qpack_fields::@f[%ly4] : !llvm.ptr
    %q14 = layout.addr %ly3, @qpack_field::@value : !llvm.ptr
    llvm.store %a10, %q14 : !llvm.ptr, !llvm.ptr
    %ly6 = arith.constant 0 : i64
    %ly5 = layout.addr %f6, @qpack_fields::@f[%ly6] : !llvm.ptr
    %q15 = layout.addr %ly5, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k11, %q15 : i64, !llvm.ptr
    %k16 = arith.constant 1 : i64
    %a17 = llvm.mlir.addressof @qt_g39 : !llvm.ptr
    %k18 = arith.constant 15 : i64
    %k19 = arith.constant 0 : i64
    %k20 = arith.constant 512 : i64
    %r21 = func.call @qt_enc_sec(%r2, %k19, %f6, %k16, %k20, %a17, %k18) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a22 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k23 = arith.constant 0 : i64
    %r24 = func.call @qt_enc_out(%r2, %a22, %k23) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a25 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k26 = arith.constant 0 : i64
    %k27 = arith.constant 0 : i64
    %r28 = func.call @qt_dec_enc(%r5, %a25, %k26, %k27) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a29 = llvm.mlir.addressof @qt_g39 : !llvm.ptr
    %k30 = arith.constant 15 : i64
    %a31 = llvm.mlir.addressof @qt_g40 : !llvm.ptr
    %k32 = arith.constant 19 : i64
    %k33 = arith.constant 0 : i64
    %k34 = arith.constant 0 : i64
    %r35 = func.call @qt_dec_sec(%r5, %k33, %a29, %k30, %k34, %a31, %k32) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %k36 = arith.constant 220 : i64
    %k37 = arith.constant 16 : i64
    %r38 = func.call @qpack_enc_settings(%r2, %k36, %k37) : (!llvm.ptr, i64, i64) -> i64
    %k40 = arith.constant 0 : i64
    %c39 = arith.cmpi eq, %r38, %k40 : i64
    %a41 = llvm.mlir.addressof @qt_g64 : !llvm.ptr
    %k42 = arith.constant 3 : i64
    %r43 = func.call @qt_enc_out(%r2, %a41, %k42) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a44 = llvm.mlir.addressof @qt_g64 : !llvm.ptr
    %k45 = arith.constant 3 : i64
    %k46 = arith.constant 0 : i64
    %r47 = func.call @qt_dec_enc(%r5, %a44, %k45, %k46) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k49 = arith.constant 1 : i64
    %f48 = llvm.alloca %k49 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %a50 = llvm.mlir.addressof @qt_g17 : !llvm.ptr
    %k51 = arith.constant 10 : i64
    %a52 = llvm.mlir.addressof @qt_g0 : !llvm.ptr
    %k53 = arith.constant 15 : i64
    %q54 = layout.addr %f48, @qpack_fields::@f : !llvm.ptr
    llvm.store %a50, %q54 : !llvm.ptr, !llvm.ptr
    %ly8 = arith.constant 0 : i64
    %ly7 = layout.addr %f48, @qpack_fields::@f[%ly8] : !llvm.ptr
    %q55 = layout.addr %ly7, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k51, %q55 : i64, !llvm.ptr
    %ly10 = arith.constant 0 : i64
    %ly9 = layout.addr %f48, @qpack_fields::@f[%ly10] : !llvm.ptr
    %q56 = layout.addr %ly9, @qpack_field::@value : !llvm.ptr
    llvm.store %a52, %q56 : !llvm.ptr, !llvm.ptr
    %ly12 = arith.constant 0 : i64
    %ly11 = layout.addr %f48, @qpack_fields::@f[%ly12] : !llvm.ptr
    %q57 = layout.addr %ly11, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k53, %q57 : i64, !llvm.ptr
    %a58 = llvm.mlir.addressof @qt_g77 : !llvm.ptr
    %k59 = arith.constant 5 : i64
    %a60 = llvm.mlir.addressof @qt_g79 : !llvm.ptr
    %k61 = arith.constant 12 : i64
    %ly13 = arith.constant 1 : i64
    %q62 = layout.addr %f48, @qpack_fields::@f[%ly13] : !llvm.ptr
    llvm.store %a58, %q62 : !llvm.ptr, !llvm.ptr
    %ly15 = arith.constant 1 : i64
    %ly14 = layout.addr %f48, @qpack_fields::@f[%ly15] : !llvm.ptr
    %q63 = layout.addr %ly14, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k59, %q63 : i64, !llvm.ptr
    %ly17 = arith.constant 1 : i64
    %ly16 = layout.addr %f48, @qpack_fields::@f[%ly17] : !llvm.ptr
    %q64 = layout.addr %ly16, @qpack_field::@value : !llvm.ptr
    llvm.store %a60, %q64 : !llvm.ptr, !llvm.ptr
    %ly19 = arith.constant 1 : i64
    %ly18 = layout.addr %f48, @qpack_fields::@f[%ly19] : !llvm.ptr
    %q65 = layout.addr %ly18, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k61, %q65 : i64, !llvm.ptr
    %k66 = arith.constant 2 : i64
    %a67 = llvm.mlir.addressof @qt_g42 : !llvm.ptr
    %k68 = arith.constant 4 : i64
    %k69 = arith.constant 4 : i64
    %k70 = arith.constant 512 : i64
    %r71 = func.call @qt_enc_sec(%r2, %k69, %f48, %k66, %k70, %a67, %k68) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a72 = llvm.mlir.addressof @qt_g80 : !llvm.ptr
    %k73 = arith.constant 31 : i64
    %r74 = func.call @qt_enc_out(%r2, %a72, %k73) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a75 = llvm.mlir.addressof @qt_g80 : !llvm.ptr
    %k76 = arith.constant 31 : i64
    %k77 = arith.constant 0 : i64
    %r78 = func.call @qt_dec_enc(%r5, %a75, %k76, %k77) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a79 = llvm.mlir.addressof @qt_g42 : !llvm.ptr
    %k80 = arith.constant 4 : i64
    %a81 = llvm.mlir.addressof @qt_g43 : !llvm.ptr
    %k82 = arith.constant 48 : i64
    %k83 = arith.constant 4 : i64
    %k84 = arith.constant 0 : i64
    %r85 = func.call @qt_dec_sec(%r5, %k83, %a79, %k80, %k84, %a81, %k82) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a86 = llvm.mlir.addressof @qt_g44 : !llvm.ptr
    %k87 = arith.constant 1 : i64
    %r88 = func.call @qt_dec_out(%r5, %a86, %k87) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a89 = llvm.mlir.addressof @qt_g44 : !llvm.ptr
    %k90 = arith.constant 1 : i64
    %k91 = arith.constant 0 : i64
    %r92 = func.call @qt_enc_din(%r2, %a89, %k90, %k91) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k94 = arith.constant 1 : i64
    %f93 = llvm.alloca %k94 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a95 = llvm.mlir.addressof @qt_g4 : !llvm.ptr
    %k96 = arith.constant 10 : i64
    %a97 = llvm.mlir.addressof @qt_g6 : !llvm.ptr
    %k98 = arith.constant 12 : i64
    %q99 = layout.addr %f93, @qpack_fields::@f : !llvm.ptr
    llvm.store %a95, %q99 : !llvm.ptr, !llvm.ptr
    %ly21 = arith.constant 0 : i64
    %ly20 = layout.addr %f93, @qpack_fields::@f[%ly21] : !llvm.ptr
    %q100 = layout.addr %ly20, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k96, %q100 : i64, !llvm.ptr
    %ly23 = arith.constant 0 : i64
    %ly22 = layout.addr %f93, @qpack_fields::@f[%ly23] : !llvm.ptr
    %q101 = layout.addr %ly22, @qpack_field::@value : !llvm.ptr
    llvm.store %a97, %q101 : !llvm.ptr, !llvm.ptr
    %ly25 = arith.constant 0 : i64
    %ly24 = layout.addr %f93, @qpack_fields::@f[%ly25] : !llvm.ptr
    %q102 = layout.addr %ly24, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k98, %q102 : i64, !llvm.ptr
    %k103 = arith.constant 1 : i64
    %a104 = llvm.mlir.addressof @qt_g81 : !llvm.ptr
    %k105 = arith.constant 3 : i64
    %k106 = arith.constant 8 : i64
    %k107 = arith.constant 512 : i64
    %r108 = func.call @qt_enc_sec(%r2, %k106, %f93, %k103, %k107, %a104, %k105) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a109 = llvm.mlir.addressof @qt_g45 : !llvm.ptr
    %k110 = arith.constant 24 : i64
    %r111 = func.call @qt_enc_out(%r2, %a109, %k110) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a112 = llvm.mlir.addressof @qt_g45 : !llvm.ptr
    %k113 = arith.constant 24 : i64
    %k114 = arith.constant 0 : i64
    %r115 = func.call @qt_dec_enc(%r5, %a112, %k113, %k114) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a116 = llvm.mlir.addressof @qt_g81 : !llvm.ptr
    %k117 = arith.constant 3 : i64
    %a118 = llvm.mlir.addressof @qt_g82 : !llvm.ptr
    %k119 = arith.constant 25 : i64
    %k120 = arith.constant 8 : i64
    %k121 = arith.constant 0 : i64
    %r122 = func.call @qt_dec_sec(%r5, %k120, %a116, %k117, %k121, %a118, %k119) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a123 = llvm.mlir.addressof @qt_g83 : !llvm.ptr
    %k124 = arith.constant 1 : i64
    %r125 = func.call @qt_dec_out(%r5, %a123, %k124) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a126 = llvm.mlir.addressof @qt_g83 : !llvm.ptr
    %k127 = arith.constant 1 : i64
    %k128 = arith.constant 0 : i64
    %r129 = func.call @qt_enc_din(%r2, %a126, %k127, %k128) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k131 = arith.constant 1 : i64
    %f130 = llvm.alloca %k131 x !llvm.array<12 x i64> : (i64) -> !llvm.ptr
    %a132 = llvm.mlir.addressof @qt_g17 : !llvm.ptr
    %k133 = arith.constant 10 : i64
    %a134 = llvm.mlir.addressof @qt_g0 : !llvm.ptr
    %k135 = arith.constant 15 : i64
    %q136 = layout.addr %f130, @qpack_fields::@f : !llvm.ptr
    llvm.store %a132, %q136 : !llvm.ptr, !llvm.ptr
    %ly27 = arith.constant 0 : i64
    %ly26 = layout.addr %f130, @qpack_fields::@f[%ly27] : !llvm.ptr
    %q137 = layout.addr %ly26, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k133, %q137 : i64, !llvm.ptr
    %ly29 = arith.constant 0 : i64
    %ly28 = layout.addr %f130, @qpack_fields::@f[%ly29] : !llvm.ptr
    %q138 = layout.addr %ly28, @qpack_field::@value : !llvm.ptr
    llvm.store %a134, %q138 : !llvm.ptr, !llvm.ptr
    %ly31 = arith.constant 0 : i64
    %ly30 = layout.addr %f130, @qpack_fields::@f[%ly31] : !llvm.ptr
    %q139 = layout.addr %ly30, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k135, %q139 : i64, !llvm.ptr
    %a140 = llvm.mlir.addressof @qt_g77 : !llvm.ptr
    %k141 = arith.constant 5 : i64
    %a142 = llvm.mlir.addressof @qt_g84 : !llvm.ptr
    %k143 = arith.constant 1 : i64
    %ly32 = arith.constant 1 : i64
    %q144 = layout.addr %f130, @qpack_fields::@f[%ly32] : !llvm.ptr
    llvm.store %a140, %q144 : !llvm.ptr, !llvm.ptr
    %ly34 = arith.constant 1 : i64
    %ly33 = layout.addr %f130, @qpack_fields::@f[%ly34] : !llvm.ptr
    %q145 = layout.addr %ly33, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k141, %q145 : i64, !llvm.ptr
    %ly36 = arith.constant 1 : i64
    %ly35 = layout.addr %f130, @qpack_fields::@f[%ly36] : !llvm.ptr
    %q146 = layout.addr %ly35, @qpack_field::@value : !llvm.ptr
    llvm.store %a142, %q146 : !llvm.ptr, !llvm.ptr
    %ly38 = arith.constant 1 : i64
    %ly37 = layout.addr %f130, @qpack_fields::@f[%ly38] : !llvm.ptr
    %q147 = layout.addr %ly37, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k143, %q147 : i64, !llvm.ptr
    %a148 = llvm.mlir.addressof @qt_g4 : !llvm.ptr
    %k149 = arith.constant 10 : i64
    %a150 = llvm.mlir.addressof @qt_g6 : !llvm.ptr
    %k151 = arith.constant 12 : i64
    %ly39 = arith.constant 2 : i64
    %q152 = layout.addr %f130, @qpack_fields::@f[%ly39] : !llvm.ptr
    llvm.store %a148, %q152 : !llvm.ptr, !llvm.ptr
    %ly41 = arith.constant 2 : i64
    %ly40 = layout.addr %f130, @qpack_fields::@f[%ly41] : !llvm.ptr
    %q153 = layout.addr %ly40, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k149, %q153 : i64, !llvm.ptr
    %ly43 = arith.constant 2 : i64
    %ly42 = layout.addr %f130, @qpack_fields::@f[%ly43] : !llvm.ptr
    %q154 = layout.addr %ly42, @qpack_field::@value : !llvm.ptr
    llvm.store %a150, %q154 : !llvm.ptr, !llvm.ptr
    %ly45 = arith.constant 2 : i64
    %ly44 = layout.addr %f130, @qpack_fields::@f[%ly45] : !llvm.ptr
    %q155 = layout.addr %ly44, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k151, %q155 : i64, !llvm.ptr
    %k156 = arith.constant 3 : i64
    %a157 = llvm.mlir.addressof @qt_g85 : !llvm.ptr
    %k158 = arith.constant 5 : i64
    %k159 = arith.constant 12 : i64
    %k160 = arith.constant 512 : i64
    %r161 = func.call @qt_enc_sec(%r2, %k159, %f130, %k156, %k160, %a157, %k158) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a162 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k163 = arith.constant 0 : i64
    %r164 = func.call @qt_enc_out(%r2, %a162, %k163) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a165 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k166 = arith.constant 0 : i64
    %k167 = arith.constant 0 : i64
    %r168 = func.call @qt_dec_enc(%r5, %a165, %k166, %k167) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a169 = llvm.mlir.addressof @qt_g85 : !llvm.ptr
    %k170 = arith.constant 5 : i64
    %a171 = llvm.mlir.addressof @qt_g50 : !llvm.ptr
    %k172 = arith.constant 62 : i64
    %k173 = arith.constant 12 : i64
    %k174 = arith.constant 0 : i64
    %r175 = func.call @qt_dec_sec(%r5, %k173, %a169, %k170, %k174, %a171, %k172) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a176 = llvm.mlir.addressof @qt_g51 : !llvm.ptr
    %k177 = arith.constant 1 : i64
    %r178 = func.call @qt_dec_out(%r5, %a176, %k177) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a179 = llvm.mlir.addressof @qt_g51 : !llvm.ptr
    %k180 = arith.constant 1 : i64
    %k181 = arith.constant 0 : i64
    %r182 = func.call @qt_enc_din(%r2, %a179, %k180, %k181) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k184 = arith.constant 1 : i64
    %f183 = llvm.alloca %k184 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a185 = llvm.mlir.addressof @qt_g4 : !llvm.ptr
    %k186 = arith.constant 10 : i64
    %a187 = llvm.mlir.addressof @qt_g86 : !llvm.ptr
    %k188 = arith.constant 13 : i64
    %q189 = layout.addr %f183, @qpack_fields::@f : !llvm.ptr
    llvm.store %a185, %q189 : !llvm.ptr, !llvm.ptr
    %ly47 = arith.constant 0 : i64
    %ly46 = layout.addr %f183, @qpack_fields::@f[%ly47] : !llvm.ptr
    %q190 = layout.addr %ly46, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k186, %q190 : i64, !llvm.ptr
    %ly49 = arith.constant 0 : i64
    %ly48 = layout.addr %f183, @qpack_fields::@f[%ly49] : !llvm.ptr
    %q191 = layout.addr %ly48, @qpack_field::@value : !llvm.ptr
    llvm.store %a187, %q191 : !llvm.ptr, !llvm.ptr
    %ly51 = arith.constant 0 : i64
    %ly50 = layout.addr %f183, @qpack_fields::@f[%ly51] : !llvm.ptr
    %q192 = layout.addr %ly50, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k188, %q192 : i64, !llvm.ptr
    %k193 = arith.constant 1 : i64
    %a194 = llvm.mlir.addressof @qt_g87 : !llvm.ptr
    %k195 = arith.constant 3 : i64
    %k196 = arith.constant 16 : i64
    %k197 = arith.constant 512 : i64
    %r198 = func.call @qt_enc_sec(%r2, %k196, %f183, %k193, %k197, %a194, %k195) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a199 = llvm.mlir.addressof @qt_g88 : !llvm.ptr
    %k200 = arith.constant 15 : i64
    %r201 = func.call @qt_enc_out(%r2, %a199, %k200) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a202 = llvm.mlir.addressof @qt_g88 : !llvm.ptr
    %k203 = arith.constant 15 : i64
    %k204 = arith.constant 0 : i64
    %r205 = func.call @qt_dec_enc(%r5, %a202, %k203, %k204) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a206 = llvm.mlir.addressof @qt_g87 : !llvm.ptr
    %k207 = arith.constant 3 : i64
    %a208 = llvm.mlir.addressof @qt_g55 : !llvm.ptr
    %k209 = arith.constant 26 : i64
    %k210 = arith.constant 16 : i64
    %k211 = arith.constant 0 : i64
    %r212 = func.call @qt_dec_sec(%r5, %k210, %a206, %k207, %k211, %a208, %k209) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %k214 = arith.constant 1 : i64
    %f213 = llvm.alloca %k214 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a215 = llvm.mlir.addressof @qt_g89 : !llvm.ptr
    %k216 = arith.constant 6 : i64
    %a217 = llvm.mlir.addressof @qt_g90 : !llvm.ptr
    %k218 = arith.constant 60 : i64
    %q219 = layout.addr %f213, @qpack_fields::@f : !llvm.ptr
    llvm.store %a215, %q219 : !llvm.ptr, !llvm.ptr
    %ly53 = arith.constant 0 : i64
    %ly52 = layout.addr %f213, @qpack_fields::@f[%ly53] : !llvm.ptr
    %q220 = layout.addr %ly52, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k216, %q220 : i64, !llvm.ptr
    %ly55 = arith.constant 0 : i64
    %ly54 = layout.addr %f213, @qpack_fields::@f[%ly55] : !llvm.ptr
    %q221 = layout.addr %ly54, @qpack_field::@value : !llvm.ptr
    llvm.store %a217, %q221 : !llvm.ptr, !llvm.ptr
    %ly57 = arith.constant 0 : i64
    %ly56 = layout.addr %f213, @qpack_fields::@f[%ly57] : !llvm.ptr
    %q222 = layout.addr %ly56, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k218, %q222 : i64, !llvm.ptr
    %k223 = arith.constant 1 : i64
    %a224 = llvm.mlir.addressof @qt_g91 : !llvm.ptr
    %k225 = arith.constant 3 : i64
    %k226 = arith.constant 20 : i64
    %k227 = arith.constant 512 : i64
    %r228 = func.call @qt_enc_sec(%r2, %k226, %f213, %k223, %k227, %a224, %k225) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a229 = llvm.mlir.addressof @qt_g92 : !llvm.ptr
    %k230 = arith.constant 68 : i64
    %r231 = func.call @qt_enc_out(%r2, %a229, %k230) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a232 = llvm.mlir.addressof @qt_g92 : !llvm.ptr
    %k233 = arith.constant 68 : i64
    %k234 = arith.constant 0 : i64
    %r235 = func.call @qt_dec_enc(%r5, %a232, %k233, %k234) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a236 = llvm.mlir.addressof @qt_g91 : !llvm.ptr
    %k237 = arith.constant 3 : i64
    %a238 = llvm.mlir.addressof @qt_g93 : !llvm.ptr
    %k239 = arith.constant 69 : i64
    %k240 = arith.constant 20 : i64
    %k241 = arith.constant 0 : i64
    %r242 = func.call @qt_dec_sec(%r5, %k240, %a236, %k237, %k241, %a238, %k239) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a243 = llvm.mlir.addressof @qt_g94 : !llvm.ptr
    %k244 = arith.constant 2 : i64
    %r245 = func.call @qt_dec_out(%r5, %a243, %k244) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a246 = llvm.mlir.addressof @qt_g94 : !llvm.ptr
    %k247 = arith.constant 2 : i64
    %k248 = arith.constant 0 : i64
    %r249 = func.call @qt_enc_din(%r2, %a246, %k247, %k248) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k251 = arith.constant 1 : i64
    %f250 = llvm.alloca %k251 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a252 = llvm.mlir.addressof @qt_g4 : !llvm.ptr
    %k253 = arith.constant 10 : i64
    %a254 = llvm.mlir.addressof @qt_g6 : !llvm.ptr
    %k255 = arith.constant 12 : i64
    %q256 = layout.addr %f250, @qpack_fields::@f : !llvm.ptr
    llvm.store %a252, %q256 : !llvm.ptr, !llvm.ptr
    %ly59 = arith.constant 0 : i64
    %ly58 = layout.addr %f250, @qpack_fields::@f[%ly59] : !llvm.ptr
    %q257 = layout.addr %ly58, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k253, %q257 : i64, !llvm.ptr
    %ly61 = arith.constant 0 : i64
    %ly60 = layout.addr %f250, @qpack_fields::@f[%ly61] : !llvm.ptr
    %q258 = layout.addr %ly60, @qpack_field::@value : !llvm.ptr
    llvm.store %a254, %q258 : !llvm.ptr, !llvm.ptr
    %ly63 = arith.constant 0 : i64
    %ly62 = layout.addr %f250, @qpack_fields::@f[%ly63] : !llvm.ptr
    %q259 = layout.addr %ly62, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k255, %q259 : i64, !llvm.ptr
    %k260 = arith.constant 1 : i64
    %a261 = llvm.mlir.addressof @qt_g95 : !llvm.ptr
    %k262 = arith.constant 3 : i64
    %k263 = arith.constant 24 : i64
    %k264 = arith.constant 512 : i64
    %r265 = func.call @qt_enc_sec(%r2, %k263, %f250, %k260, %k264, %a261, %k262) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a266 = llvm.mlir.addressof @qt_g49 : !llvm.ptr
    %k267 = arith.constant 1 : i64
    %r268 = func.call @qt_enc_out(%r2, %a266, %k267) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a269 = llvm.mlir.addressof @qt_g49 : !llvm.ptr
    %k270 = arith.constant 1 : i64
    %k271 = arith.constant 0 : i64
    %r272 = func.call @qt_dec_enc(%r5, %a269, %k270, %k271) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a273 = llvm.mlir.addressof @qt_g95 : !llvm.ptr
    %k274 = arith.constant 3 : i64
    %a275 = llvm.mlir.addressof @qt_g82 : !llvm.ptr
    %k276 = arith.constant 25 : i64
    %k277 = arith.constant 24 : i64
    %k278 = arith.constant 0 : i64
    %r279 = func.call @qt_dec_sec(%r5, %k277, %a273, %k274, %k278, %a275, %k276) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %k281 = arith.constant 1 : i64
    %f280 = llvm.alloca %k281 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a282 = llvm.mlir.addressof @qt_g96 : !llvm.ptr
    %k283 = arith.constant 14 : i64
    %a284 = llvm.mlir.addressof @qt_g97 : !llvm.ptr
    %k285 = arith.constant 4 : i64
    %q286 = layout.addr %f280, @qpack_fields::@f : !llvm.ptr
    llvm.store %a282, %q286 : !llvm.ptr, !llvm.ptr
    %ly65 = arith.constant 0 : i64
    %ly64 = layout.addr %f280, @qpack_fields::@f[%ly65] : !llvm.ptr
    %q287 = layout.addr %ly64, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k283, %q287 : i64, !llvm.ptr
    %ly67 = arith.constant 0 : i64
    %ly66 = layout.addr %f280, @qpack_fields::@f[%ly67] : !llvm.ptr
    %q288 = layout.addr %ly66, @qpack_field::@value : !llvm.ptr
    llvm.store %a284, %q288 : !llvm.ptr, !llvm.ptr
    %ly69 = arith.constant 0 : i64
    %ly68 = layout.addr %f280, @qpack_fields::@f[%ly69] : !llvm.ptr
    %q289 = layout.addr %ly68, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k285, %q289 : i64, !llvm.ptr
    %k290 = arith.constant 1 : i64
    %a291 = llvm.mlir.addressof @qt_g98 : !llvm.ptr
    %k292 = arith.constant 8 : i64
    %k293 = arith.constant 28 : i64
    %k294 = arith.constant 512 : i64
    %r295 = func.call @qt_enc_sec(%r2, %k293, %f280, %k290, %k294, %a291, %k292) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a296 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k297 = arith.constant 0 : i64
    %r298 = func.call @qt_enc_out(%r2, %a296, %k297) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a299 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k300 = arith.constant 0 : i64
    %k301 = arith.constant 0 : i64
    %r302 = func.call @qt_dec_enc(%r5, %a299, %k300, %k301) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a303 = llvm.mlir.addressof @qt_g98 : !llvm.ptr
    %k304 = arith.constant 8 : i64
    %a305 = llvm.mlir.addressof @qt_g99 : !llvm.ptr
    %k306 = arith.constant 21 : i64
    %k307 = arith.constant 28 : i64
    %k308 = arith.constant 0 : i64
    %r309 = func.call @qt_dec_sec(%r5, %k307, %a303, %k304, %k308, %a305, %k306) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a310 = llvm.mlir.addressof @qt_g100 : !llvm.ptr
    %k311 = arith.constant 1 : i64
    %r312 = func.call @qt_dec_out(%r5, %a310, %k311) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k313 = arith.constant 0 : i64
    %r314 = func.call @qpack_enc_stat(%r2, %k313) : (!llvm.ptr, i64) -> i64
    %k316 = arith.constant 6 : i64
    %c315 = arith.cmpi eq, %r314, %k316 : i64
    %k317 = arith.constant 1 : i64
    %r318 = func.call @qpack_enc_stat(%r2, %k317) : (!llvm.ptr, i64) -> i64
    %k320 = arith.constant 8 : i64
    %c319 = arith.cmpi eq, %r318, %k320 : i64
    %k321 = arith.constant 2 : i64
    %r322 = func.call @qpack_enc_stat(%r2, %k321) : (!llvm.ptr, i64) -> i64
    %k324 = arith.constant 5 : i64
    %c323 = arith.cmpi eq, %r322, %k324 : i64
    %k325 = arith.constant 3 : i64
    %r326 = func.call @qpack_enc_stat(%r2, %k325) : (!llvm.ptr, i64) -> i64
    %k328 = arith.constant 1 : i64
    %c327 = arith.cmpi eq, %r326, %k328 : i64
    %k329 = arith.constant 4 : i64
    %r330 = func.call @qpack_enc_stat(%r2, %k329) : (!llvm.ptr, i64) -> i64
    %k332 = arith.constant 5 : i64
    %c331 = arith.cmpi eq, %r330, %k332 : i64
    %k333 = arith.constant 5 : i64
    %r334 = func.call @qpack_enc_stat(%r2, %k333) : (!llvm.ptr, i64) -> i64
    %k336 = arith.constant 0 : i64
    %c335 = arith.cmpi eq, %r334, %k336 : i64
    func.call @qpack_enc_free(%r2) : (!llvm.ptr) -> ()
    func.call @qpack_dec_free(%r5) : (!llvm.ptr) -> ()
    %z337 = arith.constant 0 : i64
    %i338 = arith.constant 50 : i64
    %s339 = arith.select %c335, %z337, %i338 : i64
    %i340 = arith.constant 49 : i64
    %s341 = arith.select %c331, %s339, %i340 : i64
    %i342 = arith.constant 48 : i64
    %s343 = arith.select %c327, %s341, %i342 : i64
    %i344 = arith.constant 47 : i64
    %s345 = arith.select %c323, %s343, %i344 : i64
    %i346 = arith.constant 46 : i64
    %s347 = arith.select %c319, %s345, %i346 : i64
    %i348 = arith.constant 45 : i64
    %s349 = arith.select %c315, %s347, %i348 : i64
    %i350 = arith.constant 44 : i64
    %s351 = arith.select %r312, %s349, %i350 : i64
    %i352 = arith.constant 43 : i64
    %s353 = arith.select %r309, %s351, %i352 : i64
    %i354 = arith.constant 42 : i64
    %s355 = arith.select %r302, %s353, %i354 : i64
    %i356 = arith.constant 41 : i64
    %s357 = arith.select %r298, %s355, %i356 : i64
    %i358 = arith.constant 40 : i64
    %s359 = arith.select %r295, %s357, %i358 : i64
    %i360 = arith.constant 39 : i64
    %s361 = arith.select %r279, %s359, %i360 : i64
    %i362 = arith.constant 38 : i64
    %s363 = arith.select %r272, %s361, %i362 : i64
    %i364 = arith.constant 37 : i64
    %s365 = arith.select %r268, %s363, %i364 : i64
    %i366 = arith.constant 36 : i64
    %s367 = arith.select %r265, %s365, %i366 : i64
    %i368 = arith.constant 35 : i64
    %s369 = arith.select %r249, %s367, %i368 : i64
    %i370 = arith.constant 34 : i64
    %s371 = arith.select %r245, %s369, %i370 : i64
    %i372 = arith.constant 33 : i64
    %s373 = arith.select %r242, %s371, %i372 : i64
    %i374 = arith.constant 32 : i64
    %s375 = arith.select %r235, %s373, %i374 : i64
    %i376 = arith.constant 31 : i64
    %s377 = arith.select %r231, %s375, %i376 : i64
    %i378 = arith.constant 30 : i64
    %s379 = arith.select %r228, %s377, %i378 : i64
    %i380 = arith.constant 29 : i64
    %s381 = arith.select %r212, %s379, %i380 : i64
    %i382 = arith.constant 28 : i64
    %s383 = arith.select %r205, %s381, %i382 : i64
    %i384 = arith.constant 27 : i64
    %s385 = arith.select %r201, %s383, %i384 : i64
    %i386 = arith.constant 26 : i64
    %s387 = arith.select %r198, %s385, %i386 : i64
    %i388 = arith.constant 25 : i64
    %s389 = arith.select %r182, %s387, %i388 : i64
    %i390 = arith.constant 24 : i64
    %s391 = arith.select %r178, %s389, %i390 : i64
    %i392 = arith.constant 23 : i64
    %s393 = arith.select %r175, %s391, %i392 : i64
    %i394 = arith.constant 22 : i64
    %s395 = arith.select %r168, %s393, %i394 : i64
    %i396 = arith.constant 21 : i64
    %s397 = arith.select %r164, %s395, %i396 : i64
    %i398 = arith.constant 20 : i64
    %s399 = arith.select %r161, %s397, %i398 : i64
    %i400 = arith.constant 19 : i64
    %s401 = arith.select %r129, %s399, %i400 : i64
    %i402 = arith.constant 18 : i64
    %s403 = arith.select %r125, %s401, %i402 : i64
    %i404 = arith.constant 17 : i64
    %s405 = arith.select %r122, %s403, %i404 : i64
    %i406 = arith.constant 16 : i64
    %s407 = arith.select %r115, %s405, %i406 : i64
    %i408 = arith.constant 15 : i64
    %s409 = arith.select %r111, %s407, %i408 : i64
    %i410 = arith.constant 14 : i64
    %s411 = arith.select %r108, %s409, %i410 : i64
    %i412 = arith.constant 13 : i64
    %s413 = arith.select %r92, %s411, %i412 : i64
    %i414 = arith.constant 12 : i64
    %s415 = arith.select %r88, %s413, %i414 : i64
    %i416 = arith.constant 11 : i64
    %s417 = arith.select %r85, %s415, %i416 : i64
    %i418 = arith.constant 10 : i64
    %s419 = arith.select %r78, %s417, %i418 : i64
    %i420 = arith.constant 9 : i64
    %s421 = arith.select %r74, %s419, %i420 : i64
    %i422 = arith.constant 8 : i64
    %s423 = arith.select %r71, %s421, %i422 : i64
    %i424 = arith.constant 7 : i64
    %s425 = arith.select %r47, %s423, %i424 : i64
    %i426 = arith.constant 6 : i64
    %s427 = arith.select %r43, %s425, %i426 : i64
    %i428 = arith.constant 5 : i64
    %s429 = arith.select %c39, %s427, %i428 : i64
    %i430 = arith.constant 4 : i64
    %s431 = arith.select %r35, %s429, %i430 : i64
    %i432 = arith.constant 3 : i64
    %s433 = arith.select %r28, %s431, %i432 : i64
    %i434 = arith.constant 2 : i64
    %s435 = arith.select %r24, %s433, %i434 : i64
    %i436 = arith.constant 1 : i64
    %s437 = arith.select %r21, %s435, %i436 : i64
    return %s437 : i64
  }

  // Huffman encoder with SETTINGS_QPACK_BLOCKED_STREAMS 1: the second section may not block and uses literals; after the acknowledgment the entries are referenced; Stream Cancellation releases references.
  func.func @test_qpack_encoder_blocking() -> i64 attributes {test.pure} {
    %k1 = arith.constant 0 : i64
    %r2 = func.call @qpack_enc_new(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 4096 : i64
    %k4 = arith.constant 16 : i64
    %r5 = func.call @qpack_dec_new(%k3, %k4) : (i64, i64) -> !llvm.ptr
    %k6 = arith.constant 4096 : i64
    %k7 = arith.constant 1 : i64
    %r8 = func.call @qpack_enc_settings(%r2, %k6, %k7) : (!llvm.ptr, i64, i64) -> i64
    %k10 = arith.constant 0 : i64
    %c9 = arith.cmpi eq, %r8, %k10 : i64
    %a11 = llvm.mlir.addressof @qt_g101 : !llvm.ptr
    %k12 = arith.constant 3 : i64
    %r13 = func.call @qt_enc_out(%r2, %a11, %k12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a14 = llvm.mlir.addressof @qt_g101 : !llvm.ptr
    %k15 = arith.constant 3 : i64
    %k16 = arith.constant 0 : i64
    %r17 = func.call @qt_dec_enc(%r5, %a14, %k15, %k16) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k19 = arith.constant 1 : i64
    %f18 = llvm.alloca %k19 x !llvm.array<12 x i64> : (i64) -> !llvm.ptr
    %a20 = llvm.mlir.addressof @qt_g15 : !llvm.ptr
    %k21 = arith.constant 7 : i64
    %a22 = llvm.mlir.addressof @qt_g16 : !llvm.ptr
    %k23 = arith.constant 3 : i64
    %q24 = layout.addr %f18, @qpack_fields::@f : !llvm.ptr
    llvm.store %a20, %q24 : !llvm.ptr, !llvm.ptr
    %ly71 = arith.constant 0 : i64
    %ly70 = layout.addr %f18, @qpack_fields::@f[%ly71] : !llvm.ptr
    %q25 = layout.addr %ly70, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k21, %q25 : i64, !llvm.ptr
    %ly73 = arith.constant 0 : i64
    %ly72 = layout.addr %f18, @qpack_fields::@f[%ly73] : !llvm.ptr
    %q26 = layout.addr %ly72, @qpack_field::@value : !llvm.ptr
    llvm.store %a22, %q26 : !llvm.ptr, !llvm.ptr
    %ly75 = arith.constant 0 : i64
    %ly74 = layout.addr %f18, @qpack_fields::@f[%ly75] : !llvm.ptr
    %q27 = layout.addr %ly74, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k23, %q27 : i64, !llvm.ptr
    %a28 = llvm.mlir.addressof @qt_g17 : !llvm.ptr
    %k29 = arith.constant 10 : i64
    %a30 = llvm.mlir.addressof @qt_g102 : !llvm.ptr
    %k31 = arith.constant 11 : i64
    %ly76 = arith.constant 1 : i64
    %q32 = layout.addr %f18, @qpack_fields::@f[%ly76] : !llvm.ptr
    llvm.store %a28, %q32 : !llvm.ptr, !llvm.ptr
    %ly78 = arith.constant 1 : i64
    %ly77 = layout.addr %f18, @qpack_fields::@f[%ly78] : !llvm.ptr
    %q33 = layout.addr %ly77, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k29, %q33 : i64, !llvm.ptr
    %ly80 = arith.constant 1 : i64
    %ly79 = layout.addr %f18, @qpack_fields::@f[%ly80] : !llvm.ptr
    %q34 = layout.addr %ly79, @qpack_field::@value : !llvm.ptr
    llvm.store %a30, %q34 : !llvm.ptr, !llvm.ptr
    %ly82 = arith.constant 1 : i64
    %ly81 = layout.addr %f18, @qpack_fields::@f[%ly82] : !llvm.ptr
    %q35 = layout.addr %ly81, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k31, %q35 : i64, !llvm.ptr
    %a36 = llvm.mlir.addressof @qt_g103 : !llvm.ptr
    %k37 = arith.constant 10 : i64
    %a38 = llvm.mlir.addressof @qt_g104 : !llvm.ptr
    %k39 = arith.constant 10 : i64
    %ly83 = arith.constant 2 : i64
    %q40 = layout.addr %f18, @qpack_fields::@f[%ly83] : !llvm.ptr
    llvm.store %a36, %q40 : !llvm.ptr, !llvm.ptr
    %ly85 = arith.constant 2 : i64
    %ly84 = layout.addr %f18, @qpack_fields::@f[%ly85] : !llvm.ptr
    %q41 = layout.addr %ly84, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k37, %q41 : i64, !llvm.ptr
    %ly87 = arith.constant 2 : i64
    %ly86 = layout.addr %f18, @qpack_fields::@f[%ly87] : !llvm.ptr
    %q42 = layout.addr %ly86, @qpack_field::@value : !llvm.ptr
    llvm.store %a38, %q42 : !llvm.ptr, !llvm.ptr
    %ly89 = arith.constant 2 : i64
    %ly88 = layout.addr %f18, @qpack_fields::@f[%ly89] : !llvm.ptr
    %q43 = layout.addr %ly88, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k39, %q43 : i64, !llvm.ptr
    %k44 = arith.constant 3 : i64
    %a45 = llvm.mlir.addressof @qt_g105 : !llvm.ptr
    %k46 = arith.constant 5 : i64
    %k47 = arith.constant 0 : i64
    %k48 = arith.constant 512 : i64
    %r49 = func.call @qt_enc_sec(%r2, %k47, %f18, %k44, %k48, %a45, %k46) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a50 = llvm.mlir.addressof @qt_g106 : !llvm.ptr
    %k51 = arith.constant 20 : i64
    %r52 = func.call @qt_enc_out(%r2, %a50, %k51) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a53 = llvm.mlir.addressof @qt_g106 : !llvm.ptr
    %k54 = arith.constant 20 : i64
    %k55 = arith.constant 0 : i64
    %r56 = func.call @qt_dec_enc(%r5, %a53, %k54, %k55) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a57 = llvm.mlir.addressof @qt_g105 : !llvm.ptr
    %k58 = arith.constant 5 : i64
    %a59 = llvm.mlir.addressof @qt_g107 : !llvm.ptr
    %k60 = arith.constant 60 : i64
    %k61 = arith.constant 0 : i64
    %k62 = arith.constant 0 : i64
    %r63 = func.call @qt_dec_sec(%r5, %k61, %a57, %k58, %k62, %a59, %k60) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %k65 = arith.constant 1 : i64
    %f64 = llvm.alloca %k65 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a66 = llvm.mlir.addressof @qt_g17 : !llvm.ptr
    %k67 = arith.constant 10 : i64
    %a68 = llvm.mlir.addressof @qt_g102 : !llvm.ptr
    %k69 = arith.constant 11 : i64
    %q70 = layout.addr %f64, @qpack_fields::@f : !llvm.ptr
    llvm.store %a66, %q70 : !llvm.ptr, !llvm.ptr
    %ly91 = arith.constant 0 : i64
    %ly90 = layout.addr %f64, @qpack_fields::@f[%ly91] : !llvm.ptr
    %q71 = layout.addr %ly90, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k67, %q71 : i64, !llvm.ptr
    %ly93 = arith.constant 0 : i64
    %ly92 = layout.addr %f64, @qpack_fields::@f[%ly93] : !llvm.ptr
    %q72 = layout.addr %ly92, @qpack_field::@value : !llvm.ptr
    llvm.store %a68, %q72 : !llvm.ptr, !llvm.ptr
    %ly95 = arith.constant 0 : i64
    %ly94 = layout.addr %f64, @qpack_fields::@f[%ly95] : !llvm.ptr
    %q73 = layout.addr %ly94, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k69, %q73 : i64, !llvm.ptr
    %k74 = arith.constant 1 : i64
    %a75 = llvm.mlir.addressof @qt_g108 : !llvm.ptr
    %k76 = arith.constant 12 : i64
    %k77 = arith.constant 4 : i64
    %k78 = arith.constant 512 : i64
    %r79 = func.call @qt_enc_sec(%r2, %k77, %f64, %k74, %k78, %a75, %k76) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a80 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k81 = arith.constant 0 : i64
    %r82 = func.call @qt_enc_out(%r2, %a80, %k81) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a83 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k84 = arith.constant 0 : i64
    %k85 = arith.constant 0 : i64
    %r86 = func.call @qt_dec_enc(%r5, %a83, %k84, %k85) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a87 = llvm.mlir.addressof @qt_g108 : !llvm.ptr
    %k88 = arith.constant 12 : i64
    %a89 = llvm.mlir.addressof @qt_g109 : !llvm.ptr
    %k90 = arith.constant 24 : i64
    %k91 = arith.constant 4 : i64
    %k92 = arith.constant 0 : i64
    %r93 = func.call @qt_dec_sec(%r5, %k91, %a87, %k88, %k92, %a89, %k90) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a94 = llvm.mlir.addressof @qt_g110 : !llvm.ptr
    %k95 = arith.constant 1 : i64
    %r96 = func.call @qt_dec_out(%r5, %a94, %k95) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a97 = llvm.mlir.addressof @qt_g110 : !llvm.ptr
    %k98 = arith.constant 1 : i64
    %k99 = arith.constant 0 : i64
    %r100 = func.call @qt_enc_din(%r2, %a97, %k98, %k99) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k102 = arith.constant 1 : i64
    %f101 = llvm.alloca %k102 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %a103 = llvm.mlir.addressof @qt_g17 : !llvm.ptr
    %k104 = arith.constant 10 : i64
    %a105 = llvm.mlir.addressof @qt_g102 : !llvm.ptr
    %k106 = arith.constant 11 : i64
    %q107 = layout.addr %f101, @qpack_fields::@f : !llvm.ptr
    llvm.store %a103, %q107 : !llvm.ptr, !llvm.ptr
    %ly97 = arith.constant 0 : i64
    %ly96 = layout.addr %f101, @qpack_fields::@f[%ly97] : !llvm.ptr
    %q108 = layout.addr %ly96, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k104, %q108 : i64, !llvm.ptr
    %ly99 = arith.constant 0 : i64
    %ly98 = layout.addr %f101, @qpack_fields::@f[%ly99] : !llvm.ptr
    %q109 = layout.addr %ly98, @qpack_field::@value : !llvm.ptr
    llvm.store %a105, %q109 : !llvm.ptr, !llvm.ptr
    %ly101 = arith.constant 0 : i64
    %ly100 = layout.addr %f101, @qpack_fields::@f[%ly101] : !llvm.ptr
    %q110 = layout.addr %ly100, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k106, %q110 : i64, !llvm.ptr
    %a111 = llvm.mlir.addressof @qt_g103 : !llvm.ptr
    %k112 = arith.constant 10 : i64
    %a113 = llvm.mlir.addressof @qt_g104 : !llvm.ptr
    %k114 = arith.constant 10 : i64
    %ly102 = arith.constant 1 : i64
    %q115 = layout.addr %f101, @qpack_fields::@f[%ly102] : !llvm.ptr
    llvm.store %a111, %q115 : !llvm.ptr, !llvm.ptr
    %ly104 = arith.constant 1 : i64
    %ly103 = layout.addr %f101, @qpack_fields::@f[%ly104] : !llvm.ptr
    %q116 = layout.addr %ly103, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k112, %q116 : i64, !llvm.ptr
    %ly106 = arith.constant 1 : i64
    %ly105 = layout.addr %f101, @qpack_fields::@f[%ly106] : !llvm.ptr
    %q117 = layout.addr %ly105, @qpack_field::@value : !llvm.ptr
    llvm.store %a113, %q117 : !llvm.ptr, !llvm.ptr
    %ly108 = arith.constant 1 : i64
    %ly107 = layout.addr %f101, @qpack_fields::@f[%ly108] : !llvm.ptr
    %q118 = layout.addr %ly107, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k114, %q118 : i64, !llvm.ptr
    %k119 = arith.constant 2 : i64
    %a120 = llvm.mlir.addressof @qt_g111 : !llvm.ptr
    %k121 = arith.constant 4 : i64
    %k122 = arith.constant 8 : i64
    %k123 = arith.constant 512 : i64
    %r124 = func.call @qt_enc_sec(%r2, %k122, %f101, %k119, %k123, %a120, %k121) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a125 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k126 = arith.constant 0 : i64
    %r127 = func.call @qt_enc_out(%r2, %a125, %k126) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a128 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k129 = arith.constant 0 : i64
    %k130 = arith.constant 0 : i64
    %r131 = func.call @qt_dec_enc(%r5, %a128, %k129, %k130) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a132 = llvm.mlir.addressof @qt_g111 : !llvm.ptr
    %k133 = arith.constant 4 : i64
    %a134 = llvm.mlir.addressof @qt_g112 : !llvm.ptr
    %k135 = arith.constant 47 : i64
    %k136 = arith.constant 8 : i64
    %k137 = arith.constant 0 : i64
    %r138 = func.call @qt_dec_sec(%r5, %k136, %a132, %k133, %k137, %a134, %k135) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a139 = llvm.mlir.addressof @qt_g83 : !llvm.ptr
    %k140 = arith.constant 1 : i64
    %r141 = func.call @qt_dec_out(%r5, %a139, %k140) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a142 = llvm.mlir.addressof @qt_g48 : !llvm.ptr
    %k143 = arith.constant 1 : i64
    %k144 = arith.constant 0 : i64
    %r145 = func.call @qt_enc_din(%r2, %a142, %k143, %k144) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k146 = arith.constant 0 : i64
    %r147 = func.call @qpack_enc_stat(%r2, %k146) : (!llvm.ptr, i64) -> i64
    %k149 = arith.constant 2 : i64
    %c148 = arith.cmpi eq, %r147, %k149 : i64
    %k150 = arith.constant 1 : i64
    %r151 = func.call @qpack_enc_stat(%r2, %k150) : (!llvm.ptr, i64) -> i64
    %k153 = arith.constant 4 : i64
    %c152 = arith.cmpi eq, %r151, %k153 : i64
    %k154 = arith.constant 2 : i64
    %r155 = func.call @qpack_enc_stat(%r2, %k154) : (!llvm.ptr, i64) -> i64
    %k157 = arith.constant 1 : i64
    %c156 = arith.cmpi eq, %r155, %k157 : i64
    %k158 = arith.constant 3 : i64
    %r159 = func.call @qpack_enc_stat(%r2, %k158) : (!llvm.ptr, i64) -> i64
    %k161 = arith.constant 0 : i64
    %c160 = arith.cmpi eq, %r159, %k161 : i64
    %k162 = arith.constant 4 : i64
    %r163 = func.call @qpack_enc_stat(%r2, %k162) : (!llvm.ptr, i64) -> i64
    %k165 = arith.constant 1 : i64
    %c164 = arith.cmpi eq, %r163, %k165 : i64
    %k166 = arith.constant 5 : i64
    %r167 = func.call @qpack_enc_stat(%r2, %k166) : (!llvm.ptr, i64) -> i64
    %k169 = arith.constant 1 : i64
    %c168 = arith.cmpi eq, %r167, %k169 : i64
    func.call @qpack_enc_free(%r2) : (!llvm.ptr) -> ()
    func.call @qpack_dec_free(%r5) : (!llvm.ptr) -> ()
    %z170 = arith.constant 0 : i64
    %i171 = arith.constant 25 : i64
    %s172 = arith.select %c168, %z170, %i171 : i64
    %i173 = arith.constant 24 : i64
    %s174 = arith.select %c164, %s172, %i173 : i64
    %i175 = arith.constant 23 : i64
    %s176 = arith.select %c160, %s174, %i175 : i64
    %i177 = arith.constant 22 : i64
    %s178 = arith.select %c156, %s176, %i177 : i64
    %i179 = arith.constant 21 : i64
    %s180 = arith.select %c152, %s178, %i179 : i64
    %i181 = arith.constant 20 : i64
    %s182 = arith.select %c148, %s180, %i181 : i64
    %i183 = arith.constant 19 : i64
    %s184 = arith.select %r145, %s182, %i183 : i64
    %i185 = arith.constant 18 : i64
    %s186 = arith.select %r141, %s184, %i185 : i64
    %i187 = arith.constant 17 : i64
    %s188 = arith.select %r138, %s186, %i187 : i64
    %i189 = arith.constant 16 : i64
    %s190 = arith.select %r131, %s188, %i189 : i64
    %i191 = arith.constant 15 : i64
    %s192 = arith.select %r127, %s190, %i191 : i64
    %i193 = arith.constant 14 : i64
    %s194 = arith.select %r124, %s192, %i193 : i64
    %i195 = arith.constant 13 : i64
    %s196 = arith.select %r100, %s194, %i195 : i64
    %i197 = arith.constant 12 : i64
    %s198 = arith.select %r96, %s196, %i197 : i64
    %i199 = arith.constant 11 : i64
    %s200 = arith.select %r93, %s198, %i199 : i64
    %i201 = arith.constant 10 : i64
    %s202 = arith.select %r86, %s200, %i201 : i64
    %i203 = arith.constant 9 : i64
    %s204 = arith.select %r82, %s202, %i203 : i64
    %i205 = arith.constant 8 : i64
    %s206 = arith.select %r79, %s204, %i205 : i64
    %i207 = arith.constant 7 : i64
    %s208 = arith.select %r63, %s206, %i207 : i64
    %i209 = arith.constant 6 : i64
    %s210 = arith.select %r56, %s208, %i209 : i64
    %i211 = arith.constant 5 : i64
    %s212 = arith.select %r52, %s210, %i211 : i64
    %i213 = arith.constant 4 : i64
    %s214 = arith.select %r49, %s212, %i213 : i64
    %i215 = arith.constant 3 : i64
    %s216 = arith.select %r17, %s214, %i215 : i64
    %i217 = arith.constant 2 : i64
    %s218 = arith.select %r13, %s216, %i217 : i64
    %i219 = arith.constant 1 : i64
    %s220 = arith.select %c9, %s218, %i219 : i64
    return %s220 : i64
  }

  // The encoder never evicts an unacknowledged or referenced entry (literal instead) and evicts it once acknowledged.
  func.func @test_qpack_eviction() -> i64 attributes {test.pure} {
    %k1 = arith.constant 1 : i64
    %r2 = func.call @qpack_enc_new(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 128 : i64
    %k4 = arith.constant 16 : i64
    %r5 = func.call @qpack_dec_new(%k3, %k4) : (i64, i64) -> !llvm.ptr
    %k6 = arith.constant 128 : i64
    %k7 = arith.constant 16 : i64
    %r8 = func.call @qpack_enc_settings(%r2, %k6, %k7) : (!llvm.ptr, i64, i64) -> i64
    %k10 = arith.constant 0 : i64
    %c9 = arith.cmpi eq, %r8, %k10 : i64
    %a11 = llvm.mlir.addressof @qt_g113 : !llvm.ptr
    %k12 = arith.constant 2 : i64
    %r13 = func.call @qt_enc_out(%r2, %a11, %k12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a14 = llvm.mlir.addressof @qt_g113 : !llvm.ptr
    %k15 = arith.constant 2 : i64
    %k16 = arith.constant 0 : i64
    %r17 = func.call @qt_dec_enc(%r5, %a14, %k15, %k16) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k19 = arith.constant 1 : i64
    %f18 = llvm.alloca %k19 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a20 = llvm.mlir.addressof @qt_g114 : !llvm.ptr
    %k21 = arith.constant 3 : i64
    %a22 = llvm.mlir.addressof @qt_g115 : !llvm.ptr
    %k23 = arith.constant 40 : i64
    %q24 = layout.addr %f18, @qpack_fields::@f : !llvm.ptr
    llvm.store %a20, %q24 : !llvm.ptr, !llvm.ptr
    %ly110 = arith.constant 0 : i64
    %ly109 = layout.addr %f18, @qpack_fields::@f[%ly110] : !llvm.ptr
    %q25 = layout.addr %ly109, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k21, %q25 : i64, !llvm.ptr
    %ly112 = arith.constant 0 : i64
    %ly111 = layout.addr %f18, @qpack_fields::@f[%ly112] : !llvm.ptr
    %q26 = layout.addr %ly111, @qpack_field::@value : !llvm.ptr
    llvm.store %a22, %q26 : !llvm.ptr, !llvm.ptr
    %ly114 = arith.constant 0 : i64
    %ly113 = layout.addr %f18, @qpack_fields::@f[%ly114] : !llvm.ptr
    %q27 = layout.addr %ly113, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k23, %q27 : i64, !llvm.ptr
    %k28 = arith.constant 1 : i64
    %a29 = llvm.mlir.addressof @qt_g116 : !llvm.ptr
    %k30 = arith.constant 3 : i64
    %k31 = arith.constant 0 : i64
    %k32 = arith.constant 512 : i64
    %r33 = func.call @qt_enc_sec(%r2, %k31, %f18, %k28, %k32, %a29, %k30) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a34 = llvm.mlir.addressof @qt_g117 : !llvm.ptr
    %k35 = arith.constant 45 : i64
    %r36 = func.call @qt_enc_out(%r2, %a34, %k35) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a37 = llvm.mlir.addressof @qt_g117 : !llvm.ptr
    %k38 = arith.constant 45 : i64
    %k39 = arith.constant 0 : i64
    %r40 = func.call @qt_dec_enc(%r5, %a37, %k38, %k39) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a41 = llvm.mlir.addressof @qt_g116 : !llvm.ptr
    %k42 = arith.constant 3 : i64
    %a43 = llvm.mlir.addressof @qt_g118 : !llvm.ptr
    %k44 = arith.constant 46 : i64
    %k45 = arith.constant 0 : i64
    %k46 = arith.constant 0 : i64
    %r47 = func.call @qt_dec_sec(%r5, %k45, %a41, %k42, %k46, %a43, %k44) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %k49 = arith.constant 1 : i64
    %f48 = llvm.alloca %k49 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a50 = llvm.mlir.addressof @qt_g119 : !llvm.ptr
    %k51 = arith.constant 3 : i64
    %a52 = llvm.mlir.addressof @qt_g120 : !llvm.ptr
    %k53 = arith.constant 40 : i64
    %q54 = layout.addr %f48, @qpack_fields::@f : !llvm.ptr
    llvm.store %a50, %q54 : !llvm.ptr, !llvm.ptr
    %ly116 = arith.constant 0 : i64
    %ly115 = layout.addr %f48, @qpack_fields::@f[%ly116] : !llvm.ptr
    %q55 = layout.addr %ly115, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k51, %q55 : i64, !llvm.ptr
    %ly118 = arith.constant 0 : i64
    %ly117 = layout.addr %f48, @qpack_fields::@f[%ly118] : !llvm.ptr
    %q56 = layout.addr %ly117, @qpack_field::@value : !llvm.ptr
    llvm.store %a52, %q56 : !llvm.ptr, !llvm.ptr
    %ly120 = arith.constant 0 : i64
    %ly119 = layout.addr %f48, @qpack_fields::@f[%ly120] : !llvm.ptr
    %q57 = layout.addr %ly119, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k53, %q57 : i64, !llvm.ptr
    %k58 = arith.constant 1 : i64
    %a59 = llvm.mlir.addressof @qt_g121 : !llvm.ptr
    %k60 = arith.constant 47 : i64
    %k61 = arith.constant 4 : i64
    %k62 = arith.constant 512 : i64
    %r63 = func.call @qt_enc_sec(%r2, %k61, %f48, %k58, %k62, %a59, %k60) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a64 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k65 = arith.constant 0 : i64
    %r66 = func.call @qt_enc_out(%r2, %a64, %k65) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a67 = llvm.mlir.addressof @qt_g12 : !llvm.ptr
    %k68 = arith.constant 0 : i64
    %k69 = arith.constant 0 : i64
    %r70 = func.call @qt_dec_enc(%r5, %a67, %k68, %k69) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a71 = llvm.mlir.addressof @qt_g121 : !llvm.ptr
    %k72 = arith.constant 47 : i64
    %a73 = llvm.mlir.addressof @qt_g122 : !llvm.ptr
    %k74 = arith.constant 46 : i64
    %k75 = arith.constant 4 : i64
    %k76 = arith.constant 0 : i64
    %r77 = func.call @qt_dec_sec(%r5, %k75, %a71, %k72, %k76, %a73, %k74) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a78 = llvm.mlir.addressof @qt_g110 : !llvm.ptr
    %k79 = arith.constant 1 : i64
    %r80 = func.call @qt_dec_out(%r5, %a78, %k79) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a81 = llvm.mlir.addressof @qt_g110 : !llvm.ptr
    %k82 = arith.constant 1 : i64
    %k83 = arith.constant 0 : i64
    %r84 = func.call @qt_enc_din(%r2, %a81, %k82, %k83) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k86 = arith.constant 1 : i64
    %f85 = llvm.alloca %k86 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a87 = llvm.mlir.addressof @qt_g119 : !llvm.ptr
    %k88 = arith.constant 3 : i64
    %a89 = llvm.mlir.addressof @qt_g120 : !llvm.ptr
    %k90 = arith.constant 40 : i64
    %q91 = layout.addr %f85, @qpack_fields::@f : !llvm.ptr
    llvm.store %a87, %q91 : !llvm.ptr, !llvm.ptr
    %ly122 = arith.constant 0 : i64
    %ly121 = layout.addr %f85, @qpack_fields::@f[%ly122] : !llvm.ptr
    %q92 = layout.addr %ly121, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k88, %q92 : i64, !llvm.ptr
    %ly124 = arith.constant 0 : i64
    %ly123 = layout.addr %f85, @qpack_fields::@f[%ly124] : !llvm.ptr
    %q93 = layout.addr %ly123, @qpack_field::@value : !llvm.ptr
    llvm.store %a89, %q93 : !llvm.ptr, !llvm.ptr
    %ly126 = arith.constant 0 : i64
    %ly125 = layout.addr %f85, @qpack_fields::@f[%ly126] : !llvm.ptr
    %q94 = layout.addr %ly125, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k90, %q94 : i64, !llvm.ptr
    %k95 = arith.constant 1 : i64
    %a96 = llvm.mlir.addressof @qt_g123 : !llvm.ptr
    %k97 = arith.constant 3 : i64
    %k98 = arith.constant 8 : i64
    %k99 = arith.constant 512 : i64
    %r100 = func.call @qt_enc_sec(%r2, %k98, %f85, %k95, %k99, %a96, %k97) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a101 = llvm.mlir.addressof @qt_g124 : !llvm.ptr
    %k102 = arith.constant 45 : i64
    %r103 = func.call @qt_enc_out(%r2, %a101, %k102) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a104 = llvm.mlir.addressof @qt_g124 : !llvm.ptr
    %k105 = arith.constant 45 : i64
    %k106 = arith.constant 0 : i64
    %r107 = func.call @qt_dec_enc(%r5, %a104, %k105, %k106) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a108 = llvm.mlir.addressof @qt_g123 : !llvm.ptr
    %k109 = arith.constant 3 : i64
    %a110 = llvm.mlir.addressof @qt_g122 : !llvm.ptr
    %k111 = arith.constant 46 : i64
    %k112 = arith.constant 8 : i64
    %k113 = arith.constant 0 : i64
    %r114 = func.call @qt_dec_sec(%r5, %k112, %a108, %k109, %k113, %a110, %k111) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %k115 = arith.constant 0 : i64
    %r116 = func.call @qpack_enc_stat(%r2, %k115) : (!llvm.ptr, i64) -> i64
    %k118 = arith.constant 2 : i64
    %c117 = arith.cmpi eq, %r116, %k118 : i64
    %k119 = arith.constant 1 : i64
    %r120 = func.call @qpack_enc_stat(%r2, %k119) : (!llvm.ptr, i64) -> i64
    %k122 = arith.constant 2 : i64
    %c121 = arith.cmpi eq, %r120, %k122 : i64
    %k123 = arith.constant 2 : i64
    %r124 = func.call @qpack_enc_stat(%r2, %k123) : (!llvm.ptr, i64) -> i64
    %k126 = arith.constant 2 : i64
    %c125 = arith.cmpi eq, %r124, %k126 : i64
    %k127 = arith.constant 3 : i64
    %r128 = func.call @qpack_enc_stat(%r2, %k127) : (!llvm.ptr, i64) -> i64
    %k130 = arith.constant 0 : i64
    %c129 = arith.cmpi eq, %r128, %k130 : i64
    %k131 = arith.constant 4 : i64
    %r132 = func.call @qpack_enc_stat(%r2, %k131) : (!llvm.ptr, i64) -> i64
    %k134 = arith.constant 1 : i64
    %c133 = arith.cmpi eq, %r132, %k134 : i64
    %k135 = arith.constant 5 : i64
    %r136 = func.call @qpack_enc_stat(%r2, %k135) : (!llvm.ptr, i64) -> i64
    %k138 = arith.constant 0 : i64
    %c137 = arith.cmpi eq, %r136, %k138 : i64
    func.call @qpack_enc_free(%r2) : (!llvm.ptr) -> ()
    func.call @qpack_dec_free(%r5) : (!llvm.ptr) -> ()
    %z139 = arith.constant 0 : i64
    %i140 = arith.constant 23 : i64
    %s141 = arith.select %c137, %z139, %i140 : i64
    %i142 = arith.constant 22 : i64
    %s143 = arith.select %c133, %s141, %i142 : i64
    %i144 = arith.constant 21 : i64
    %s145 = arith.select %c129, %s143, %i144 : i64
    %i146 = arith.constant 20 : i64
    %s147 = arith.select %c125, %s145, %i146 : i64
    %i148 = arith.constant 19 : i64
    %s149 = arith.select %c121, %s147, %i148 : i64
    %i150 = arith.constant 18 : i64
    %s151 = arith.select %c117, %s149, %i150 : i64
    %i152 = arith.constant 17 : i64
    %s153 = arith.select %r114, %s151, %i152 : i64
    %i154 = arith.constant 16 : i64
    %s155 = arith.select %r107, %s153, %i154 : i64
    %i156 = arith.constant 15 : i64
    %s157 = arith.select %r103, %s155, %i156 : i64
    %i158 = arith.constant 14 : i64
    %s159 = arith.select %r100, %s157, %i158 : i64
    %i160 = arith.constant 13 : i64
    %s161 = arith.select %r84, %s159, %i160 : i64
    %i162 = arith.constant 12 : i64
    %s163 = arith.select %r80, %s161, %i162 : i64
    %i164 = arith.constant 11 : i64
    %s165 = arith.select %r77, %s163, %i164 : i64
    %i166 = arith.constant 10 : i64
    %s167 = arith.select %r70, %s165, %i166 : i64
    %i168 = arith.constant 9 : i64
    %s169 = arith.select %r66, %s167, %i168 : i64
    %i170 = arith.constant 8 : i64
    %s171 = arith.select %r63, %s169, %i170 : i64
    %i172 = arith.constant 7 : i64
    %s173 = arith.select %r47, %s171, %i172 : i64
    %i174 = arith.constant 6 : i64
    %s175 = arith.select %r40, %s173, %i174 : i64
    %i176 = arith.constant 5 : i64
    %s177 = arith.select %r36, %s175, %i176 : i64
    %i178 = arith.constant 4 : i64
    %s179 = arith.select %r33, %s177, %i178 : i64
    %i180 = arith.constant 3 : i64
    %s181 = arith.select %r17, %s179, %i180 : i64
    %i182 = arith.constant 2 : i64
    %s183 = arith.select %r13, %s181, %i182 : i64
    %i184 = arith.constant 1 : i64
    %s185 = arith.select %c9, %s183, %i184 : i64
    return %s185 : i64
  }

  // Decoder-stream errors, a partial instruction across inputs, settings twice and a too small output buffer.
  func.func @test_qpack_encoder_errors() -> i64 attributes {test.pure} {
    %k1 = arith.constant 0 : i64
    %r2 = func.call @qpack_enc_new(%k1) : (i64) -> !llvm.ptr
    %k3 = arith.constant 4096 : i64
    %k4 = arith.constant 16 : i64
    %r5 = func.call @qpack_enc_settings(%r2, %k3, %k4) : (!llvm.ptr, i64, i64) -> i64
    %k7 = arith.constant 0 : i64
    %c6 = arith.cmpi eq, %r5, %k7 : i64
    %a8 = llvm.mlir.addressof @qt_g125 : !llvm.ptr
    %k9 = arith.constant 1 : i64
    %k10 = arith.constant -71 : i64
    %r11 = func.call @qt_enc_din(%r2, %a8, %k9, %k10) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    func.call @qpack_enc_free(%r2) : (!llvm.ptr) -> ()
    %k12 = arith.constant 0 : i64
    %r13 = func.call @qpack_enc_new(%k12) : (i64) -> !llvm.ptr
    %k14 = arith.constant 4096 : i64
    %k15 = arith.constant 16 : i64
    %r16 = func.call @qpack_enc_settings(%r13, %k14, %k15) : (!llvm.ptr, i64, i64) -> i64
    %k18 = arith.constant 0 : i64
    %c17 = arith.cmpi eq, %r16, %k18 : i64
    %a19 = llvm.mlir.addressof @qt_g38 : !llvm.ptr
    %k20 = arith.constant 1 : i64
    %k21 = arith.constant -71 : i64
    %r22 = func.call @qt_enc_din(%r13, %a19, %k20, %k21) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    func.call @qpack_enc_free(%r13) : (!llvm.ptr) -> ()
    %k23 = arith.constant 0 : i64
    %r24 = func.call @qpack_enc_new(%k23) : (i64) -> !llvm.ptr
    %k25 = arith.constant 4096 : i64
    %k26 = arith.constant 16 : i64
    %r27 = func.call @qpack_enc_settings(%r24, %k25, %k26) : (!llvm.ptr, i64, i64) -> i64
    %k29 = arith.constant 0 : i64
    %c28 = arith.cmpi eq, %r27, %k29 : i64
    %a30 = llvm.mlir.addressof @qt_g46 : !llvm.ptr
    %k31 = arith.constant 1 : i64
    %k32 = arith.constant -71 : i64
    %r33 = func.call @qt_enc_din(%r24, %a30, %k31, %k32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k34 = arith.constant 4096 : i64
    %k35 = arith.constant 16 : i64
    %r36 = func.call @qpack_enc_settings(%r24, %k34, %k35) : (!llvm.ptr, i64, i64) -> i64
    %k38 = arith.constant -22 : i64
    %c37 = arith.cmpi eq, %r36, %k38 : i64
    func.call @qpack_enc_free(%r24) : (!llvm.ptr) -> ()
    %k39 = arith.constant 1 : i64
    %r40 = func.call @qpack_enc_new(%k39) : (i64) -> !llvm.ptr
    %k41 = arith.constant 4096 : i64
    %k42 = arith.constant 16 : i64
    %r43 = func.call @qpack_enc_settings(%r40, %k41, %k42) : (!llvm.ptr, i64, i64) -> i64
    %k45 = arith.constant 0 : i64
    %c44 = arith.cmpi eq, %r43, %k45 : i64
    %a46 = llvm.mlir.addressof @qt_g101 : !llvm.ptr
    %k47 = arith.constant 3 : i64
    %r48 = func.call @qt_enc_out(%r40, %a46, %k47) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k50 = arith.constant 1 : i64
    %f49 = llvm.alloca %k50 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a51 = llvm.mlir.addressof @qt_g126 : !llvm.ptr
    %k52 = arith.constant 3 : i64
    %a53 = llvm.mlir.addressof @qt_g127 : !llvm.ptr
    %k54 = arith.constant 1 : i64
    %q55 = layout.addr %f49, @qpack_fields::@f : !llvm.ptr
    llvm.store %a51, %q55 : !llvm.ptr, !llvm.ptr
    %ly128 = arith.constant 0 : i64
    %ly127 = layout.addr %f49, @qpack_fields::@f[%ly128] : !llvm.ptr
    %q56 = layout.addr %ly127, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k52, %q56 : i64, !llvm.ptr
    %ly130 = arith.constant 0 : i64
    %ly129 = layout.addr %f49, @qpack_fields::@f[%ly130] : !llvm.ptr
    %q57 = layout.addr %ly129, @qpack_field::@value : !llvm.ptr
    llvm.store %a53, %q57 : !llvm.ptr, !llvm.ptr
    %ly132 = arith.constant 0 : i64
    %ly131 = layout.addr %f49, @qpack_fields::@f[%ly132] : !llvm.ptr
    %q58 = layout.addr %ly131, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k54, %q58 : i64, !llvm.ptr
    %k59 = arith.constant 1 : i64
    %a60 = llvm.mlir.addressof @qt_g116 : !llvm.ptr
    %k61 = arith.constant 3 : i64
    %k62 = arith.constant 200 : i64
    %k63 = arith.constant 512 : i64
    %r64 = func.call @qt_enc_sec(%r40, %k62, %f49, %k59, %k63, %a60, %k61) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %a65 = llvm.mlir.addressof @qt_g128 : !llvm.ptr
    %k66 = arith.constant 6 : i64
    %r67 = func.call @qt_enc_out(%r40, %a65, %k66) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a68 = llvm.mlir.addressof @qt_g129 : !llvm.ptr
    %k69 = arith.constant 1 : i64
    %k70 = arith.constant 0 : i64
    %r71 = func.call @qt_enc_din(%r40, %a68, %k69, %k70) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k72 = arith.constant 4 : i64
    %r73 = func.call @qpack_enc_stat(%r40, %k72) : (!llvm.ptr, i64) -> i64
    %k75 = arith.constant 0 : i64
    %c74 = arith.cmpi eq, %r73, %k75 : i64
    %a76 = llvm.mlir.addressof @qt_g130 : !llvm.ptr
    %k77 = arith.constant 1 : i64
    %k78 = arith.constant 0 : i64
    %r79 = func.call @qt_enc_din(%r40, %a76, %k77, %k78) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k80 = arith.constant 4 : i64
    %r81 = func.call @qpack_enc_stat(%r40, %k80) : (!llvm.ptr, i64) -> i64
    %k83 = arith.constant 1 : i64
    %c82 = arith.cmpi eq, %r81, %k83 : i64
    %k85 = arith.constant 1 : i64
    %f84 = llvm.alloca %k85 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %a86 = llvm.mlir.addressof @qt_g131 : !llvm.ptr
    %k87 = arith.constant 3 : i64
    %a88 = llvm.mlir.addressof @qt_g132 : !llvm.ptr
    %k89 = arith.constant 40 : i64
    %q90 = layout.addr %f84, @qpack_fields::@f : !llvm.ptr
    llvm.store %a86, %q90 : !llvm.ptr, !llvm.ptr
    %ly134 = arith.constant 0 : i64
    %ly133 = layout.addr %f84, @qpack_fields::@f[%ly134] : !llvm.ptr
    %q91 = layout.addr %ly133, @qpack_field::@nlen : !llvm.ptr
    llvm.store %k87, %q91 : i64, !llvm.ptr
    %ly136 = arith.constant 0 : i64
    %ly135 = layout.addr %f84, @qpack_fields::@f[%ly136] : !llvm.ptr
    %q92 = layout.addr %ly135, @qpack_field::@value : !llvm.ptr
    llvm.store %a88, %q92 : !llvm.ptr, !llvm.ptr
    %ly138 = arith.constant 0 : i64
    %ly137 = layout.addr %f84, @qpack_fields::@f[%ly138] : !llvm.ptr
    %q93 = layout.addr %ly137, @qpack_field::@vlen : !llvm.ptr
    llvm.store %k89, %q93 : i64, !llvm.ptr
    %k94 = arith.constant 1 : i64
    %k95 = arith.constant 4 : i64
    %k96 = arith.constant 60 : i64
    %k97 = arith.constant -105 : i64
    %r98 = func.call @qt_enc_sec_rc(%r40, %k95, %f84, %k94, %k96, %k97) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    %k100 = arith.constant 1 : i64
    %f99 = llvm.alloca %k100 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %k101 = arith.constant 0 : i64
    %k102 = arith.constant 4 : i64
    %k103 = arith.constant 10 : i64
    %k104 = arith.constant -105 : i64
    %r105 = func.call @qt_enc_sec_rc(%r40, %k102, %f99, %k101, %k103, %k104) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i1
    func.call @qpack_enc_free(%r40) : (!llvm.ptr) -> ()
    %z106 = arith.constant 0 : i64
    %i107 = arith.constant 17 : i64
    %s108 = arith.select %r105, %z106, %i107 : i64
    %i109 = arith.constant 16 : i64
    %s110 = arith.select %r98, %s108, %i109 : i64
    %i111 = arith.constant 15 : i64
    %s112 = arith.select %c82, %s110, %i111 : i64
    %i113 = arith.constant 14 : i64
    %s114 = arith.select %r79, %s112, %i113 : i64
    %i115 = arith.constant 13 : i64
    %s116 = arith.select %c74, %s114, %i115 : i64
    %i117 = arith.constant 12 : i64
    %s118 = arith.select %r71, %s116, %i117 : i64
    %i119 = arith.constant 11 : i64
    %s120 = arith.select %r67, %s118, %i119 : i64
    %i121 = arith.constant 10 : i64
    %s122 = arith.select %r64, %s120, %i121 : i64
    %i123 = arith.constant 9 : i64
    %s124 = arith.select %r48, %s122, %i123 : i64
    %i125 = arith.constant 8 : i64
    %s126 = arith.select %c44, %s124, %i125 : i64
    %i127 = arith.constant 7 : i64
    %s128 = arith.select %c37, %s126, %i127 : i64
    %i129 = arith.constant 6 : i64
    %s130 = arith.select %r33, %s128, %i129 : i64
    %i131 = arith.constant 5 : i64
    %s132 = arith.select %c28, %s130, %i131 : i64
    %i133 = arith.constant 4 : i64
    %s134 = arith.select %r22, %s132, %i133 : i64
    %i135 = arith.constant 3 : i64
    %s136 = arith.select %c17, %s134, %i135 : i64
    %i137 = arith.constant 2 : i64
    %s138 = arith.select %r11, %s136, %i137 : i64
    %i139 = arith.constant 1 : i64
    %s140 = arith.select %c6, %s138, %i139 : i64
    return %s140 : i64
  }
}
