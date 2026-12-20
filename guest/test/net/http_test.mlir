// net/http: request/response head parsing (table of valid and malformed
// heads: CL/TE conflicts, duplicate Content-Length, overflow, obs-fold,
// bare LF, version, Host rules, Connection persistence, response framing),
// pipelining and header lookup, byte-by-byte incremental parsing, the
// 8 KiB / 16 KiB / 64-field limits, the chunked decoder (the classic
// "Wikipedia" vector, extensions, trailers, in-place and incremental
// decoding, malformed input, a size followed by anything but BWS and
// ';' (RFC 9112 7.1.1)) and the response builder (RFC 9110 5.6.7
// IMF-fixdate examples).  Each test returns the first failing step, 0 when
// all pass.
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @http_msg_init(!llvm.ptr, i64)
  func.func private @http_msg_parse(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @http_msg_field(!llvm.ptr, i64) -> i64
  func.func private @http_msg_header(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @http_chunk_init(!llvm.ptr)
  func.func private @http_chunk_decode(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @http_chunk_done(!llvm.ptr) -> i1
  func.func private @http_resp_head(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @http_put_date(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @http_put_dec(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @http_status_line(!llvm.ptr, i64, i64) -> i64
  llvm.mlir.global internal constant @blob("GET / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: 5\0D\0ATransfer-Encoding: chunked\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0A Folded: x\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost : a\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: 5\0D\0AContent-Length: 6\0D\0A\0D\0APOST / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: 5\0D\0AContent-Length: 5\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: 99999999999999999999\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: 9223372036854775808\0D\0A\0D\0APUT / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: 9223372036854775807\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: +5\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AContent-Length: \0D\0A\0D\0AGET / HTTP/2.0\0D\0AHost: a\0D\0A\0D\0AGET / HTTX/1.1\0D\0AHost: a\0D\0A\0D\0AGET / HTTP/1.1\0D\0A\0D\0AGET / HTTP/1.0\0D\0A\0D\0AHEAD / HTTP/1.0\0D\0AConnection: Keep-Alive\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AConnection: x, close\0D\0A\0D\0APOST / HTTP/1.1\0D\0AHost: a\0D\0ATransfer-Encoding: gzip, chunked\0D\0A\0D\0APOST / HTTP/1.1\0D\0AHost: a\0D\0ATransfer-Encoding: chunked, gzip\0D\0A\0D\0APOST / HTTP/1.1\0D\0AHost: a\0D\0ATransfer-Encoding: chunked\0D\0ATransfer-Encoding: chunked\0D\0A\0D\0APOST / HTTP/1.1\0D\0AHost: a\0D\0ATransfer-Encoding: Chunked\0D\0A\0D\0APOST / HTTP/1.1\0D\0AHost: a\0D\0ATransfer-Encoding: ,  chunked ,\0D\0A\0D\0AGET / HTTP/1.1\0AHost: a\0A\0AGET / HTTP/1.1\0D\0AHost: a\0AX: y\0D\0A\0D\0AG@T / HTTP/1.1\0D\0AHost: a\0D\0A\0D\0AGET  / HTTP/1.1\0D\0AHost: a\0D\0A\0D\0AGET / HTTP/1.1 \0D\0AHost: a\0D\0A\0D\0AGET /\7F HTTP/1.1\0D\0AHost: a\0D\0A\0D\0A\0D\0A\0D\0AOPTIONS * HTTP/1.1\0D\0AHost: a\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AHost: b\0D\0A\0D\0ABREW /pot HTTP/1.1\0D\0AHost: a\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AX: a\01b\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AX: caf\C3\A9\09z\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0A: v\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0ANoColon\0D\0A\0D\0APOST / HTTP/1.0\0D\0ATransfer-Encoding: chunked\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a b\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: [::1]:8080\0D\0A\0D\0AGET / HTTP/1.1\0D\0AHost: a\0D\0AConnection: Upgrade\0D\0AUpgrade: websocket\0D\0A\0D\0AHTTP/1.1 200 OK\0D\0AContent-Length: 3\0D\0A\0D\0AHTTP/1.1 204 No Content\0D\0AContent-Length: 3\0D\0A\0D\0AHTTP/1.1 304 Not Modified\0D\0A\0D\0AHTTP/1.1 100 Continue\0D\0A\0D\0AHTTP/1.0 200 OK\0D\0A\0D\0AHTTP/1.1 200 OK\0D\0ATransfer-Encoding: chunked\0D\0A\0D\0AHTTP/1.1 200 OK\0D\0ATransfer-Encoding: gzip\0D\0A\0D\0AHTTP/1.1 404\0D\0AContent-Length: 0\0D\0AConnection: close\0D\0A\0D\0AHTTP/1.1 99 X\0D\0A\0D\0AHTTP/1.1 600 X\0D\0A\0D\0AHTTP/1.1 200OK\0D\0A\0D\0AHTTP/1.1 200 OK\0D\0AContent-Length: 1\0D\0ATransfer-Encoding: chunked\0D\0A\0D\0A")
  // Per case: offset, length, is_response, expected result (head length or
  // -status), body mode, keep-alive, method/status code.
  llvm.mlir.global internal constant @tab(dense<[0, 74, 0, -400, 0, 0, 0, 74, 39, 0, -400, 0, 0, 0, 113, 28, 0, -400, 0, 0, 0, 141, 65, 0, -400, 0, 0, 0, 206, 66, 0, 66, 1, 1, 3, 272, 65, 0, -400, 0, 0, 0, 337, 64, 0, -400, 0, 0, 0, 401, 64, 0, 64, 1, 1, 4, 465, 47, 0, -400, 0, 0, 0, 512, 45, 0, -400, 0, 0, 0, 557, 27, 0, -505, 0, 0, 0, 584, 27, 0, -400, 0, 0, 0, 611, 18, 0, -400, 0, 0, 0, 629, 18, 0, 18, 0, 0, 1, 647, 43, 0, 43, 0, 1, 2, 690, 49, 0, 49, 0, 0, 1, 739, 62, 0, -501, 0, 0, 0, 801, 62, 0, -400, 0, 0, 0, 863, 84, 0, -400, 0, 0, 0, 947, 56, 0, 56, 2, 1, 3, 1003, 61, 0, 61, 2, 1, 3, 1064, 24, 0, -400, 0, 0, 0, 1088, 32, 0, -400, 0, 0, 0, 1120, 27, 0, -400, 0, 0, 0, 1147, 28, 0, -400, 0, 0, 0, 1175, 28, 0, -400, 0, 0, 0, 1203, 28, 0, -400, 0, 0, 0, 1231, 35, 0, 35, 0, 1, 6, 1266, 36, 0, -400, 0, 0, 0, 1302, 31, 0, 31, 0, 1, 0, 1333, 35, 0, -400, 0, 0, 0, 1368, 39, 0, 39, 0, 1, 1, 1407, 32, 0, -400, 0, 0, 0, 1439, 36, 0, -400, 0, 0, 0, 1475, 47, 0, -400, 0, 0, 0, 1522, 29, 0, -400, 0, 0, 0, 1551, 36, 0, 36, 0, 1, 1, 1587, 68, 0, 68, 0, 1, 1, 1655, 38, 1, 38, 1, 1, 200, 1693, 46, 1, 46, 0, 1, 204, 1739, 29, 1, 29, 0, 1, 304, 1768, 25, 1, 25, 0, 1, 100, 1793, 19, 1, 19, 3, 0, 200, 1812, 47, 1, 47, 2, 1, 200, 1859, 44, 1, -501, 0, 0, 0, 1903, 54, 1, 54, 0, 0, 404, 1957, 17, 1, -400, 0, 0, 0, 1974, 18, 1, -400, 0, 0, 0, 1992, 18, 1, -400, 0, 0, 0, 2010, 66, 1, -400, 0, 0, 0]> : tensor<350xi64>) {alignment = 8 : i64} : !llvm.array<350 x i64>
  llvm.mlir.global internal constant @pipe("GET /index.html?q=1 HTTP/1.1\0D\0AHost: example.com\0D\0AUser-Agent: t\0D\0AX-Pad:  a b  \0D\0A\0D\0AGET /2 HTTP/1.1\0D\0AHost: h\0D\0AConnection: close\0D\0A\0D\0A")
  llvm.mlir.global internal constant @s_target("/index.html?q=1")
  llvm.mlir.global internal constant @s_HOST("HOST")
  llvm.mlir.global internal constant @s_example("example.com")
  llvm.mlir.global internal constant @s_xpad("x-pad")
  llvm.mlir.global internal constant @s_ab("a b")
  llvm.mlir.global internal constant @s_missing("missing")
  llvm.mlir.global internal constant @post("POST /echo HTTP/1.1\0D\0AHost: x\0D\0AContent-Length: 5\0D\0A\0D\0Ahello")
  llvm.mlir.global internal constant @s_get("GET /")
  llvm.mlir.global internal constant @s_tail(" HTTP/1.1\0D\0AHost: a\0D\0A\0D\0A")
  llvm.mlir.global internal constant @s_reqhost("GET / HTTP/1.1\0D\0AHost: a\0D\0A")
  llvm.mlir.global internal constant @s_xy("X: y\0D\0A")
  llvm.mlir.global internal constant @s_crlf("\0D\0A")
  llvm.mlir.global internal constant @wiki("4\0D\0AWiki\0D\0A5\0D\0Apedia\0D\0A0\0D\0A\0D\0A")
  llvm.mlir.global internal constant @s_wikipedia("Wikipedia")
  llvm.mlir.global internal constant @wiki_ext("4;name=val\0D\0AWiki\0D\0A5 ; x\0D\0Apedia\0D\0AE\0D\0A in\0D\0A\0D\0Achunks.\0D\0A0\0D\0ATrailer: x\0D\0AT2: y\0D\0A\0D\0ANEXT")
  llvm.mlir.global internal constant @wiki_ext_out("Wikipedia in\0D\0A\0D\0Achunks.")
  // Malformed or partial chunked bodies: text, then (length, result, done).
  llvm.mlir.global internal constant @cbad("0\0D\0A1\0D\0AA1\0D\0AAB\0D\0AG\0D\0A\0D\0AFFFFFFFFFFFFFFFFF\0D\0A4\0AWiki4;a\01\0D\0A0\0D\0AX\00\0D\0A\0D\0A5 x\0D\0A5 \0D\0A")
  llvm.mlir.global internal constant @ctab(dense<[3, 0, 0, 4, 1, 0, 7, -400, 0, 3, -400, 0, 2, -400, 0, 19, -400, 0, 6, -400, 0, 6, -400, 0, 9, -400, 0, 5, -400, 0, 4, -400, 0]> : tensor<33xi64>) {alignment = 8 : i64} : !llvm.array<33 x i64>
  llvm.mlir.global internal constant @s_html("text/html")
  llvm.mlir.global internal constant @e_head1("HTTP/1.1 200 OK\0D\0AContent-Type: text/html\0D\0AContent-Length: 5\0D\0AConnection: keep-alive\0D\0A\0D\0A")
  llvm.mlir.global internal constant @e_head2("HTTP/1.1 404 Not Found\0D\0ADate: Sun, 06 Nov 1994 08:49:37 GMT\0D\0AContent-Length: 0\0D\0AConnection: close\0D\0A\0D\0A")
  llvm.mlir.global internal constant @dates(dense<[0, 784111777, 951782400, 4107542399, 253402300799]> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @e_dates("Thu, 01 Jan 1970 00:00:00 GMTSun, 06 Nov 1994 08:49:37 GMTTue, 29 Feb 2000 00:00:00 GMTSun, 28 Feb 2100 23:59:59 GMTFri, 31 Dec 9999 23:59:59 GMT")
  llvm.mlir.global internal constant @e_max("9223372036854775807")
  llvm.mlir.global internal constant @e_299("HTTP/1.1 299 \0D\0A")

  // memcmp == 0 as 1, else 0.
  func.func private @same(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i64 {
    %z = arith.constant 0 : i32
    %r = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %r, %z : i32
    %v = arith.extui %e : i1 to i64
    return %v : i64
  }

  func.func private @tabv(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @test_http_table() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %n = arith.constant 50 : i64
    %msz = layout.size @http_msg
    %blob = llvm.mlir.addressof @blob : !llvm.ptr
    %tab = llvm.mlir.addressof @tab : !llvm.ptr
    %m = func.call @alloc(%msz) : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.muli %i, %c7 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %b3 = arith.addi %b, %c3 : i64
      %b4 = arith.addi %b, %c4 : i64
      %b5 = arith.addi %b, %c5 : i64
      %b6 = arith.addi %b, %c6 : i64
      %off = func.call @tabv(%tab, %b) : (!llvm.ptr, i64) -> i64
      %len = func.call @tabv(%tab, %b1) : (!llvm.ptr, i64) -> i64
      %resp = func.call @tabv(%tab, %b2) : (!llvm.ptr, i64) -> i64
      %want = func.call @tabv(%tab, %b3) : (!llvm.ptr, i64) -> i64
      %mode = func.call @tabv(%tab, %b4) : (!llvm.ptr, i64) -> i64
      %ka = func.call @tabv(%tab, %b5) : (!llvm.ptr, i64) -> i64
      %code = func.call @tabv(%tab, %b6) : (!llvm.ptr, i64) -> i64
      func.call @http_msg_init(%m, %resp) : (!llvm.ptr, i64) -> ()
      %p = llvm.getelementptr %blob[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %got = func.call @http_msg_parse(%m, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %step = arith.muli %i1, %c10 : i64
      %a1 = func.call @t_expect_eq(%acc, %got, %want, %step) : (i64, i64, i64, i64) -> i64
      %again = func.call @http_msg_parse(%m, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %s1 = arith.addi %step, %c1 : i64
      %a2 = func.call @t_expect_eq(%a1, %again, %got, %s1) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi sgt, %got, %c0 : i64
      %a5 = scf.if %ok -> (i64) {
        %gm = func.call @http_msg_field(%m, %c3) : (!llvm.ptr, i64) -> i64
        %gk = func.call @http_msg_field(%m, %c5) : (!llvm.ptr, i64) -> i64
        %gc = func.call @http_msg_field(%m, %c1) : (!llvm.ptr, i64) -> i64
        %s2 = arith.addi %step, %c2 : i64
        %s3 = arith.addi %step, %c3 : i64
        %s4 = arith.addi %step, %c4 : i64
        %x2 = func.call @t_expect_eq(%a2, %gm, %mode, %s2) : (i64, i64, i64, i64) -> i64
        %x3 = func.call @t_expect_eq(%x2, %gk, %ka, %s3) : (i64, i64, i64, i64) -> i64
        %x4 = func.call @t_expect_eq(%x3, %gc, %code, %s4) : (i64, i64, i64, i64) -> i64
        scf.yield %x4 : i64
      } else {
        scf.yield %a2 : i64
      }
      scf.yield %a5 : i64
    }
    func.call @free(%m) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Two pipelined requests, target and case-insensitive header lookup.
  func.func @test_http_request() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c99 = arith.constant 99 : i64
    %len1 = arith.constant 81 : i64
    %len2 = arith.constant 47 : i64
    %total = arith.constant 128 : i64
    %msz = layout.size @http_msg
    %einval = arith.constant -22 : i64
    %buf = llvm.mlir.addressof @pipe : !llvm.ptr
    %m = func.call @alloc(%msz) : (i64) -> !llvm.ptr
    %vl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    func.call @http_msg_init(%m, %c0) : (!llvm.ptr, i64) -> ()
    %r1 = func.call @http_msg_parse(%m, %buf, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %len1, %c1) : (i64, i64, i64, i64) -> i64
    %meth = func.call @http_msg_field(%m, %c1) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %meth, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %minor = func.call @http_msg_field(%m, %c2) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %minor, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %toff = func.call @http_msg_field(%m, %c8) : (!llvm.ptr, i64) -> i64
    %tlen = func.call @http_msg_field(%m, %c9) : (!llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %tlen, %c15, %c4) : (i64, i64, i64, i64) -> i64
    %tp = llvm.getelementptr %buf[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %st = llvm.mlir.addressof @s_target : !llvm.ptr
    %tsame = func.call @same(%tp, %st, %c15) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %tsame, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %nh = func.call @http_msg_field(%m, %c7) : (!llvm.ptr, i64) -> i64
    %s6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %nh, %c3, %s6) : (i64, i64, i64, i64) -> i64
    %ka = func.call @http_msg_field(%m, %c5) : (!llvm.ptr, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %ka, %c1, %c7) : (i64, i64, i64, i64) -> i64
    %mode = func.call @http_msg_field(%m, %c3) : (!llvm.ptr, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %mode, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %sh = llvm.mlir.addressof @s_HOST : !llvm.ptr
    %hv = func.call @http_msg_header(%m, %buf, %sh, %c4, %vl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %hl = llvm.load %vl : !llvm.ptr -> i64
    %a9 = func.call @t_expect_eq(%a8, %hl, %c11, %c9) : (i64, i64, i64, i64) -> i64
    %se = llvm.mlir.addressof @s_example : !llvm.ptr
    %hsame = func.call @same(%hv, %se, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %hsame, %c1, %s10) : (i64, i64, i64, i64) -> i64
    %sx = llvm.mlir.addressof @s_xpad : !llvm.ptr
    %xv = func.call @http_msg_header(%m, %buf, %sx, %c5, %vl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %xl = llvm.load %vl : !llvm.ptr -> i64
    %a11 = func.call @t_expect_eq(%a10, %xl, %c3, %c11) : (i64, i64, i64, i64) -> i64
    %sab = llvm.mlir.addressof @s_ab : !llvm.ptr
    %xsame = func.call @same(%xv, %sab, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s12 = arith.constant 12 : i64
    %a12 = func.call @t_expect_eq(%a11, %xsame, %c1, %s12) : (i64, i64, i64, i64) -> i64
    %sm = llvm.mlir.addressof @s_missing : !llvm.ptr
    %mv = func.call @http_msg_header(%m, %buf, %sm, %c7, %vl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %mvi = llvm.ptrtoint %mv : !llvm.ptr to i64
    %s13 = arith.constant 13 : i64
    %a13 = func.call @t_expect_eq(%a12, %mvi, %c0, %s13) : (i64, i64, i64, i64) -> i64
    %bad = func.call @http_msg_field(%m, %c99) : (!llvm.ptr, i64) -> i64
    %s14 = arith.constant 14 : i64
    %a14 = func.call @t_expect_eq(%a13, %bad, %einval, %s14) : (i64, i64, i64, i64) -> i64
    // The pipelined second request after consuming the first.
    func.call @http_msg_init(%m, %c0) : (!llvm.ptr, i64) -> ()
    %b2 = llvm.getelementptr %buf[%len1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rest = arith.subi %total, %len1 : i64
    %r2 = func.call @http_msg_parse(%m, %b2, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s15 = arith.constant 15 : i64
    %a15 = func.call @t_expect_eq(%a14, %r2, %len2, %s15) : (i64, i64, i64, i64) -> i64
    %ka2 = func.call @http_msg_field(%m, %c5) : (!llvm.ptr, i64) -> i64
    %s16 = arith.constant 16 : i64
    %a16 = func.call @t_expect_eq(%a15, %ka2, %c0, %s16) : (i64, i64, i64, i64) -> i64
    %tl2 = func.call @http_msg_field(%m, %c9) : (!llvm.ptr, i64) -> i64
    %s17 = arith.constant 17 : i64
    %a17 = func.call @t_expect_eq(%a16, %tl2, %c2, %s17) : (i64, i64, i64, i64) -> i64
    func.call @free(%m) : (!llvm.ptr) -> ()
    return %a17 : i64
  }

  // A POST head fed one byte at a time: 0 until its empty line, then the
  // head length (step = bytes fed).
  func.func @test_http_incremental() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %total = arith.constant 56 : i64
    %head = arith.constant 51 : i64
    %msz = layout.size @http_msg
    %buf = llvm.mlir.addressof @post : !llvm.ptr
    %m = func.call @alloc(%msz) : (i64) -> !llvm.ptr
    func.call @http_msg_init(%m, %c0) : (!llvm.ptr, i64) -> ()
    %end = arith.addi %total, %c1 : i64
    %acc = scf.for %n = %c1 to %end step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %r = func.call @http_msg_parse(%m, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %early = arith.cmpi ult, %n, %head : i64
      %want = arith.select %early, %c0, %head : i64
      %a1 = func.call @t_expect_eq(%a, %r, %want, %n) : (i64, i64, i64, i64) -> i64
      scf.yield %a1 : i64
    }
    %mode = func.call @http_msg_field(%m, %c3) : (!llvm.ptr, i64) -> i64
    %cl = func.call @http_msg_field(%m, %c4) : (!llvm.ptr, i64) -> i64
    %s1 = arith.constant 1001 : i64
    %s2 = arith.constant 1002 : i64
    %a2 = func.call @t_expect_eq(%acc, %mode, %c1, %s1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %cl, %c5, %s2) : (i64, i64, i64, i64) -> i64
    func.call @free(%m) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  // buf = "GET /" + 'a' * k + " HTTP/1.1\r\nHost: a\r\n\r\n"; returns length.
  func.func private @longline(%buf: !llvm.ptr, %k: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %c22 = arith.constant 22 : i64
    %ach = arith.constant 97 : i8
    %g = llvm.mlir.addressof @s_get : !llvm.ptr
    %t = llvm.mlir.addressof @s_tail : !llvm.ptr
    %x0 = llvm.call @memcpy(%buf, %g, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %buf[5] : (!llvm.ptr) -> !llvm.ptr, i8
    %x1 = llvm.call @memset(%p1, %ach, %k) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %o2 = arith.addi %k, %c5 : i64
    %p2 = llvm.getelementptr %buf[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x2 = llvm.call @memcpy(%p2, %t, %c22) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n = arith.addi %o2, %c22 : i64
    return %n : i64
  }

  // buf = "GET / HTTP/1.1\r\nHost: a\r\n" + "X: y\r\n" * k + "\r\n".
  func.func private @manyfields(%buf: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c25 = arith.constant 25 : i64
    %rh = llvm.mlir.addressof @s_reqhost : !llvm.ptr
    %xy = llvm.mlir.addressof @s_xy : !llvm.ptr
    %crlf = llvm.mlir.addressof @s_crlf : !llvm.ptr
    %x0 = llvm.call @memcpy(%buf, %rh, %c25) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.for %i = %c0 to %k step %c1 : i64 {
      %o = arith.muli %i, %c6 : i64
      %o1 = arith.addi %o, %c25 : i64
      %p = llvm.getelementptr %buf[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @memcpy(%p, %xy, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %ob = arith.muli %k, %c6 : i64
    %oe = arith.addi %ob, %c25 : i64
    %pe = llvm.getelementptr %buf[%oe] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x3 = llvm.call @memcpy(%pe, %crlf, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n = arith.addi %oe, %c2 : i64
    return %n : i64
  }

  // buf = "GET / HTTP/1.1\r\nHost: a\r\nX: " + 'v' * k + "\r\n\r\n".
  func.func private @bigfield(%buf: !llvm.ptr, %k: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c25 = arith.constant 25 : i64
    %c28 = arith.constant 28 : i64
    %vch = arith.constant 118 : i8
    %rh = llvm.mlir.addressof @s_reqhost : !llvm.ptr
    %xy = llvm.mlir.addressof @s_xy : !llvm.ptr
    %crlf = llvm.mlir.addressof @s_crlf : !llvm.ptr
    %x0 = llvm.call @memcpy(%buf, %rh, %c25) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %buf[25] : (!llvm.ptr) -> !llvm.ptr, i8
    %x1 = llvm.call @memcpy(%p1, %xy, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p2 = llvm.getelementptr %buf[28] : (!llvm.ptr) -> !llvm.ptr, i8
    %x2 = llvm.call @memset(%p2, %vch, %k) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %o3 = arith.addi %k, %c28 : i64
    %p3 = llvm.getelementptr %buf[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x3 = llvm.call @memcpy(%p3, %crlf, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %o4 = arith.addi %o3, %c2 : i64
    %p4 = llvm.getelementptr %buf[%o4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x4 = llvm.call @memcpy(%p4, %crlf, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n = arith.addi %o4, %c2 : i64
    return %n : i64
  }

  func.func private @parse_new(%m: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    func.call @http_msg_init(%m, %c0) : (!llvm.ptr, i64) -> ()
    %r = func.call @http_msg_parse(%m, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_http_limits() -> i64 {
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
    %c25 = arith.constant 25 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %e414 = arith.constant -414 : i64
    %e431 = arith.constant -431 : i64
    %bsz = arith.constant 40000 : i64
    %msz = layout.size @http_msg
    %buf = func.call @alloc(%bsz) : (i64) -> !llvm.ptr
    %m = func.call @alloc(%msz) : (i64) -> !llvm.ptr
    // An unterminated 8300-byte request line fails before its end.
    %k8295 = arith.constant 8295 : i64
    %n0 = func.call @longline(%buf, %k8295) : (!llvm.ptr, i64) -> i64
    %l8300 = arith.constant 8300 : i64
    %r1 = func.call @parse_new(%m, %buf, %l8300) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %e414, %c1) : (i64, i64, i64, i64) -> i64
    // A request line of exactly 8192 bytes (CRLF included) is accepted,
    // one byte more is not.
    %k8176 = arith.constant 8176 : i64
    %n2 = func.call @longline(%buf, %k8176) : (!llvm.ptr, i64) -> i64
    %r2 = func.call @parse_new(%m, %buf, %n2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %n2, %c2) : (i64, i64, i64, i64) -> i64
    %k8177 = arith.constant 8177 : i64
    %n3 = func.call @longline(%buf, %k8177) : (!llvm.ptr, i64) -> i64
    %r3 = func.call @parse_new(%m, %buf, %n3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %e414, %c3) : (i64, i64, i64, i64) -> i64
    // 64 field lines pass, 65 do not.
    %n4 = func.call @manyfields(%buf, %c63) : (!llvm.ptr, i64) -> i64
    %r4 = func.call @parse_new(%m, %buf, %n4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %n4, %c4) : (i64, i64, i64, i64) -> i64
    %c7f = arith.constant 7 : i64
    %nf = func.call @http_msg_field(%m, %c7f) : (!llvm.ptr, i64) -> i64
    %s41 = arith.constant 41 : i64
    %a41 = func.call @t_expect_eq(%a4, %nf, %c64, %s41) : (i64, i64, i64, i64) -> i64
    %n5 = func.call @manyfields(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %r5 = func.call @parse_new(%m, %buf, %n5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a41, %r5, %e431, %c5) : (i64, i64, i64, i64) -> i64
    // A 16384-byte header section passes, 16385 bytes do not; a far longer
    // one fails as soon as the limit is crossed.
    %k16368 = arith.constant 16368 : i64
    %n6 = func.call @bigfield(%buf, %k16368) : (!llvm.ptr, i64) -> i64
    %r6 = func.call @parse_new(%m, %buf, %n6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %r6, %n6, %c6) : (i64, i64, i64, i64) -> i64
    %k16369 = arith.constant 16369 : i64
    %n7 = func.call @bigfield(%buf, %k16369) : (!llvm.ptr, i64) -> i64
    %r7 = func.call @parse_new(%m, %buf, %n7) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %r7, %e431, %c7) : (i64, i64, i64, i64) -> i64
    %k20000 = arith.constant 20000 : i64
    %n8 = func.call @bigfield(%buf, %k20000) : (!llvm.ptr, i64) -> i64
    %l17000 = arith.constant 17000 : i64
    %r8 = func.call @parse_new(%m, %buf, %l17000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %e431, %c8) : (i64, i64, i64, i64) -> i64
    // An incomplete head needs more input.
    %n9 = func.call @manyfields(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %r9 = func.call @parse_new(%m, %buf, %c25) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %r9, %c0, %c9) : (i64, i64, i64, i64) -> i64
    func.call @free(%m) : (!llvm.ptr) -> ()
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_http_chunked() -> i64 {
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
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c75 = arith.constant 75 : i64
    %c79 = arith.constant 79 : i64
    %e400 = arith.constant -400 : i64
    %stsz = layout.size @http_chunk
    %st = llvm.alloca %stsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %wiki = llvm.mlir.addressof @wiki : !llvm.ptr
    %wexp = llvm.mlir.addressof @s_wikipedia : !llvm.ptr
    // 1-4: whole body at once.
    func.call @http_chunk_init(%st) : (!llvm.ptr) -> ()
    %r1 = func.call @http_chunk_decode(%st, %wiki, %c24, %out, %c64, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %c9, %c1) : (i64, i64, i64, i64) -> i64
    %u1 = llvm.load %used : !llvm.ptr -> i64
    %a2 = func.call @t_expect_eq(%a1, %u1, %c24, %c2) : (i64, i64, i64, i64) -> i64
    %d1 = func.call @http_chunk_done(%st) : (!llvm.ptr) -> i1
    %d1i = arith.extui %d1 : i1 to i64
    %a3 = func.call @t_expect_eq(%a2, %d1i, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %s1 = func.call @same(%out, %wexp, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %s1, %c1, %c4) : (i64, i64, i64, i64) -> i64
    // 5-7: one byte at a time.
    func.call @http_chunk_init(%st) : (!llvm.ptr) -> ()
    %bw:2 = scf.for %i = %c0 to %c24 step %c1 iter_args(%o = %c0, %u = %c0) -> (i64, i64) : i64 {
      %ip = llvm.getelementptr %wiki[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %room = arith.subi %c64, %o : i64
      %n = func.call @http_chunk_decode(%st, %ip, %c1, %op, %room, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %uu = llvm.load %used : !llvm.ptr -> i64
      %o1 = arith.addi %o, %n : i64
      %u2 = arith.addi %u, %uu : i64
      scf.yield %o1, %u2 : i64, i64
    }
    %a5 = func.call @t_expect_eq(%a4, %bw#0, %c9, %c5) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %bw#1, %c24, %c6) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @same(%out, %wexp, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d2 = func.call @http_chunk_done(%st) : (!llvm.ptr) -> i1
    %d2i = arith.extui %d2 : i1 to i64
    %s2d = arith.andi %s2, %d2i : i64
    %a7 = func.call @t_expect_eq(%a6, %s2d, %c1, %c7) : (i64, i64, i64, i64) -> i64
    // 8-11: extensions, trailers and a following message, decoded in place.
    %ext = llvm.mlir.addressof @wiki_ext : !llvm.ptr
    %eexp = llvm.mlir.addressof @wiki_ext_out : !llvm.ptr
    %buf = func.call @alloc(%c79) : (i64) -> !llvm.ptr
    %x0 = llvm.call @memcpy(%buf, %ext, %c79) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @http_chunk_init(%st) : (!llvm.ptr) -> ()
    %r8 = func.call @http_chunk_decode(%st, %buf, %c79, %buf, %c79, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %c23, %c8) : (i64, i64, i64, i64) -> i64
    %u8 = llvm.load %used : !llvm.ptr -> i64
    %a9 = func.call @t_expect_eq(%a8, %u8, %c75, %c9) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @same(%buf, %eexp, %c23) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %s3, %c1, %s10) : (i64, i64, i64, i64) -> i64
    %d3 = func.call @http_chunk_done(%st) : (!llvm.ptr) -> i1
    %d3i = arith.extui %d3 : i1 to i64
    %s11 = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %d3i, %c1, %s11) : (i64, i64, i64, i64) -> i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    // 12-14: output space of 3 bytes, then the rest.
    func.call @http_chunk_init(%st) : (!llvm.ptr) -> ()
    %r12 = func.call @http_chunk_decode(%st, %wiki, %c24, %out, %c3, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %s12 = arith.constant 12 : i64
    %a12 = func.call @t_expect_eq(%a11, %r12, %c3, %s12) : (i64, i64, i64, i64) -> i64
    %u12 = llvm.load %used : !llvm.ptr -> i64
    %rest = arith.subi %c24, %u12 : i64
    %ip2 = llvm.getelementptr %wiki[%u12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %op2 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %r13 = func.call @http_chunk_decode(%st, %ip2, %rest, %op2, %c32, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %s13 = arith.constant 13 : i64
    %a13 = func.call @t_expect_eq(%a12, %r13, %c6, %s13) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @same(%out, %wexp, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s14 = arith.constant 14 : i64
    %a14 = func.call @t_expect_eq(%a13, %s4, %c1, %s14) : (i64, i64, i64, i64) -> i64
    // 100 + 10 * case: partial and malformed bodies (result, then done).
    %cb = llvm.mlir.addressof @cbad : !llvm.ptr
    %ct = llvm.mlir.addressof @ctab : !llvm.ptr
    %ncases = arith.constant 11 : i64
    %res:2 = scf.for %k = %c0 to %ncases step %c1 iter_args(%acc = %a14, %off = %c0) -> (i64, i64) : i64 {
      %b = arith.muli %k, %c3 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %len = func.call @tabv(%ct, %b) : (!llvm.ptr, i64) -> i64
      %want = func.call @tabv(%ct, %b1) : (!llvm.ptr, i64) -> i64
      %wdone = func.call @tabv(%ct, %b2) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %cb[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @http_chunk_init(%st) : (!llvm.ptr) -> ()
      %r = func.call @http_chunk_decode(%st, %p, %len, %out, %c64, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %k10 = arith.muli %k, %s10 : i64
      %step = arith.addi %k10, %c64 : i64
      %step2 = arith.addi %step, %c1 : i64
      %step3 = arith.addi %step, %c2 : i64
      %x1 = func.call @t_expect_eq(%acc, %r, %want, %step) : (i64, i64, i64, i64) -> i64
      %dn = func.call @http_chunk_done(%st) : (!llvm.ptr) -> i1
      %dni = arith.extui %dn : i1 to i64
      %x2 = func.call @t_expect_eq(%x1, %dni, %wdone, %step2) : (i64, i64, i64, i64) -> i64
      // A failed decoder stays failed.
      %again = func.call @http_chunk_decode(%st, %wiki, %c24, %out, %c64, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %failed = arith.cmpi slt, %r, %c0 : i64
      %x3 = scf.if %failed -> (i64) {
        %y = func.call @t_expect_eq(%x2, %again, %e400, %step3) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %x2 : i64
      }
      %noff = arith.addi %off, %len : i64
      scf.yield %x3, %noff : i64, i64
    }
    return %res#0 : i64
  }

  func.func @test_http_build() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c15 = arith.constant 15 : i64
    %c19 = arith.constant 19 : i64
    %c29 = arith.constant 29 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c87 = arith.constant 87 : i64
    %c101 = arith.constant 101 : i64
    %c200 = arith.constant 200 : i64
    %c299 = arith.constant 299 : i64
    %c404 = arith.constant 404 : i64
    %c512 = arith.constant 512 : i64
    %cm1 = arith.constant -1 : i64
    %enospc = arith.constant -28 : i64
    %date = arith.constant 784111777 : i64
    %msz = layout.size @http_msg
    %out = func.call @alloc(%c512) : (i64) -> !llvm.ptr
    %html = llvm.mlir.addressof @s_html : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %n1 = func.call @http_resp_head(%out, %c512, %c200, %html, %c9, %c5, %c1, %cm1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c87, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = llvm.mlir.addressof @e_head1 : !llvm.ptr
    %s1 = func.call @same(%out, %e1, %c87) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %s1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    // The built head parses back as a response with a 5-byte body.
    %m = func.call @alloc(%msz) : (i64) -> !llvm.ptr
    func.call @http_msg_init(%m, %c1) : (!llvm.ptr, i64) -> ()
    %pr = func.call @http_msg_parse(%m, %out, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %pr, %c87, %c3) : (i64, i64, i64, i64) -> i64
    %pcl = func.call @http_msg_field(%m, %c4) : (!llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %pcl, %c5, %c4) : (i64, i64, i64, i64) -> i64
    func.call @free(%m) : (!llvm.ptr) -> ()
    %n2 = func.call @http_resp_head(%out, %c512, %c404, %null, %c0, %c0, %c0, %date) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %n2, %c101, %c5) : (i64, i64, i64, i64) -> i64
    %e2 = llvm.mlir.addressof @e_head2 : !llvm.ptr
    %s2 = func.call @same(%out, %e2, %c101) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %s2, %c1, %s6) : (i64, i64, i64, i64) -> i64
    %n3 = func.call @http_resp_head(%out, %c40, %c200, %html, %c9, %c5, %c1, %cm1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %n3, %enospc, %s7) : (i64, i64, i64, i64) -> i64
    // 10 + i: IMF-fixdate.
    %dates = llvm.mlir.addressof @dates : !llvm.ptr
    %edates = llvm.mlir.addressof @e_dates : !llvm.ptr
    %a8 = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %a7) -> (i64) : i64 {
      %t = func.call @tabv(%dates, %i) : (!llvm.ptr, i64) -> i64
      %n = func.call @http_put_date(%out, %c512, %c0, %t) : (!llvm.ptr, i64, i64, i64) -> i64
      %eo = arith.muli %i, %c29 : i64
      %ep = llvm.getelementptr %edates[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s = func.call @same(%out, %ep, %c29) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %s10 = arith.constant 10 : i64
      %step = arith.addi %i, %s10 : i64
      %ln = arith.addi %step, %s10 : i64
      %x1 = func.call @t_expect_eq(%acc, %n, %c29, %ln) : (i64, i64, i64, i64) -> i64
      %x2 = func.call @t_expect_eq(%x1, %s, %c1, %step) : (i64, i64, i64, i64) -> i64
      scf.yield %x2 : i64
    }
    // 30-33: decimal and status-line edge cases.
    %max = arith.constant 9223372036854775807 : i64
    %nd = func.call @http_put_dec(%out, %c32, %c0, %max) : (!llvm.ptr, i64, i64, i64) -> i64
    %s30 = arith.constant 30 : i64
    %a30 = func.call @t_expect_eq(%a8, %nd, %c19, %s30) : (i64, i64, i64, i64) -> i64
    %emax = llvm.mlir.addressof @e_max : !llvm.ptr
    %sm = func.call @same(%out, %emax, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s31 = arith.constant 31 : i64
    %a31 = func.call @t_expect_eq(%a30, %sm, %c1, %s31) : (i64, i64, i64, i64) -> i64
    %nz = func.call @http_put_dec(%out, %c32, %c2, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %s32 = arith.constant 32 : i64
    %a32 = func.call @t_expect_eq(%a31, %nz, %c3, %s32) : (i64, i64, i64, i64) -> i64
    %ns = func.call @http_status_line(%out, %c512, %c299) : (!llvm.ptr, i64, i64) -> i64
    %e299 = llvm.mlir.addressof @e_299 : !llvm.ptr
    %ss = func.call @same(%out, %e299, %c15) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ns15 = arith.cmpi eq, %ns, %c15 : i64
    %nsi = arith.extui %ns15 : i1 to i64
    %both = arith.andi %ss, %nsi : i64
    %s33 = arith.constant 33 : i64
    %a33 = func.call @t_expect_eq(%a32, %both, %c1, %s33) : (i64, i64, i64, i64) -> i64
    func.call @free(%out) : (!llvm.ptr) -> ()
    return %a33 : i64
  }
}
