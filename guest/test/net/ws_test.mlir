// net/ws: the RFC 6455 section 1.3 accept-key example, handshake
// validation (version, Upgrade/Connection tokens, key shape, method), frame
// headers (the section 5.7 examples: masked "Hello", fragments, 126/127
// length forms; masking rules, control-frame limits, reserved bits and
// opcodes, partial headers), fragmentation state, masking with a phase,
// encode/parse round trips at every length boundary, and close payloads.
// Each test returns the first failing step, 0 when all pass.
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @http_msg_init(!llvm.ptr, i64)
  func.func private @http_msg_parse(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @ws_accept_key(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ws_handshake_check(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @ws_handshake_response(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ws_frame_parse(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @ws_frame_next_state(i64, i64, i64) -> i64
  func.func private @ws_mask(!llvm.ptr, i64, i64, i64)
  func.func private @ws_frame_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @ws_close_check(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @key("dGhlIHNhbXBsZSBub25jZQ==")
  llvm.mlir.global internal constant @accept("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
  llvm.mlir.global internal constant @resp101("HTTP/1.1 101 Switching Protocols\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\0D\0A\0D\0A")
  llvm.mlir.global internal constant @hello_masked("\81\85\37\FA\21\3D\7F\9F\4D\51\58")
  llvm.mlir.global internal constant @hello("Hello")
  llvm.mlir.global internal constant @hello_frame("\81\05Hello")
  llvm.mlir.global internal constant @h256("\82\7E\01\00")
  llvm.mlir.global internal constant @h64k("\82\7F\00\00\00\00\00\01\00\00")
  llvm.mlir.global internal constant @sizes(dense<[0, 1, 125, 126, 65535, 65536, 200000]> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @hdrlen(dense<[2, 2, 2, 4, 4, 10, 10]> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @hs_blob("GET /chat HTTP/1.1\0D\0AHost: server.example.com\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0AOrigin: http://example.com\0D\0ASec-WebSocket-Protocol: chat, superchat\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: WebSocket\0D\0AConnection: keep-alive, Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0ASec-WebSocket-Version: 8\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: websocket\0D\0AConnection: keep-alive\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: h2c\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ=\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAAAAAAAA\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0AGET /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0APOST /ws HTTP/1.1\0D\0AHost: h\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0ASec-WebSocket-Version: 13\0D\0AContent-Length: 0\0D\0A\0D\0AGET /ws HTTP/1.0\0D\0AHost: h\0D\0AUpgrade: websocket\0D\0AConnection: Upgrade\0D\0ASec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\0D\0ASec-WebSocket-Version: 13\0D\0A\0D\0A")
  llvm.mlir.global internal constant @hs_tab(dense<[0, 230, 0, 230, 154, 0, 384, 141, -426, 525, 122, -426, 647, 145, -400, 792, 136, -400, 928, 141, -400, 1069, 146, -400, 1215, 97, -400, 1312, 162, -400, 1474, 142, -400]> : tensor<33xi64>) {alignment = 8 : i64} : !llvm.array<33 x i64>
  llvm.mlir.global internal constant @fr_blob("\81\857\FA!=\7F\9FMQX\81\05Hello\81\05Hello\81\857\FA!=\7F\9FMQX\01\03Hel\80\02lo\82~\01\00\82\7F\00\00\00\00\00\01\00\00\82\FE\FF\FF\01\02\03\04\82\FF\80\00\00\00\00\00\00\01\01\02\03\04\82\82~\01\81\857\FA!\89\05Hello\8A\857\FA!=\09\00\89~\00~\88}\C1\00\91\00\83\00\87\00\8B\00\8F\00")
  llvm.mlir.global internal constant @fr_tab(dense<[0, 11, 1, 6, 1, 1, 1, 5, 11, 7, 0, 2, 1, 1, 0, 5, 18, 7, 1, -1002, 0, 0, 0, 0, 25, 11, 0, -1002, 0, 0, 0, 0, 36, 5, 0, 2, 0, 1, 0, 3, 41, 4, 0, 2, 1, 0, 0, 2, 45, 4, 0, 4, 1, 2, 0, 256, 49, 10, 0, 10, 1, 2, 0, 65536, 59, 8, 1, 8, 1, 2, 1, 65535, 67, 14, 1, -1002, 0, 0, 0, 0, 81, 1, 0, 0, 0, 0, 0, 0, 82, 3, 0, 0, 0, 0, 0, 0, 85, 5, 1, 0, 0, 0, 0, 0, 90, 7, 0, 2, 1, 9, 0, 5, 97, 6, 1, 6, 1, 10, 1, 5, 103, 2, 0, -1002, 0, 0, 0, 0, 105, 4, 0, -1002, 0, 0, 0, 0, 109, 2, 0, 2, 1, 8, 0, 125, 111, 2, 0, -1002, 0, 0, 0, 0, 113, 2, 0, -1002, 0, 0, 0, 0, 115, 2, 0, -1002, 0, 0, 0, 0, 117, 2, 0, -1002, 0, 0, 0, 0, 119, 2, 0, -1002, 0, 0, 0, 0, 121, 2, 0, -1002, 0, 0, 0, 0]> : tensor<192xi64>) {alignment = 8 : i64} : !llvm.array<192 x i64>
  llvm.mlir.global internal constant @cl_blob("\03\03\E8\03\E8bye\03\ED\03\EE\03\F7\03\E7\03\EF\03\F6\0B\B8\13\87\13\88\03\E8\FF\03\E8\CE\BA\E1\BD\B9\CF\83\CE\BC\CE\B5\03\E8\ED\A0\80\03\E8\C0\AF\03\E8\E2\82")
  llvm.mlir.global internal constant @cl_tab(dense<[0, 0, 1005, 0, 1, -1002, 1, 2, 1000, 3, 5, 1000, 8, 2, -1002, 10, 2, -1002, 12, 2, -1002, 14, 2, -1002, 16, 2, 1007, 18, 2, 1014, 20, 2, 3000, 22, 2, 4999, 24, 2, -1002, 26, 3, -1007, 29, 13, 1000, 42, 5, -1007, 47, 4, -1007, 51, 4, -1007]> : tensor<54xi64>) {alignment = 8 : i64} : !llvm.array<54 x i64>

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

  func.func @test_ws_handshake() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c129 = arith.constant 129 : i64
    %c256 = arith.constant 256 : i64
    %msz = layout.size @http_msg
    %n = arith.constant 11 : i64
    %enospc = arith.constant -28 : i64
    %out = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %key = llvm.mlir.addressof @key : !llvm.ptr
    %acc = llvm.mlir.addressof @accept : !llvm.ptr
    %r1 = func.call @ws_accept_key(%key, %c24, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %c28, %c1) : (i64, i64, i64, i64) -> i64
    %s1 = func.call @same(%out, %acc, %c28) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %s1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %rb = func.call @alloc(%c256) : (i64) -> !llvm.ptr
    %rn = func.call @ws_handshake_response(%rb, %c256, %acc) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %rn, %c129, %c3) : (i64, i64, i64, i64) -> i64
    %e101 = llvm.mlir.addressof @resp101 : !llvm.ptr
    %s2 = func.call @same(%rb, %e101, %c129) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %s2, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %rs = func.call @ws_handshake_response(%rb, %c32, %acc) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %s5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %rs, %enospc, %s5) : (i64, i64, i64, i64) -> i64
    func.call @free(%rb) : (!llvm.ptr) -> ()
    // 10 * (case + 1) + k: handshake requests.
    %m = func.call @alloc(%msz) : (i64) -> !llvm.ptr
    %blob = llvm.mlir.addressof @hs_blob : !llvm.ptr
    %tab = llvm.mlir.addressof @hs_tab : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %a5) -> (i64) : i64 {
      %b = arith.muli %i, %c3 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %off = func.call @tabv(%tab, %b) : (!llvm.ptr, i64) -> i64
      %len = func.call @tabv(%tab, %b1) : (!llvm.ptr, i64) -> i64
      %want = func.call @tabv(%tab, %b2) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %blob[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @http_msg_init(%m, %c0) : (!llvm.ptr, i64) -> ()
      %hl = func.call @http_msg_parse(%m, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %step = arith.muli %i1, %c10 : i64
      %x1 = func.call @t_expect_eq(%a, %hl, %len, %step) : (i64, i64, i64, i64) -> i64
      %hr = func.call @ws_handshake_check(%m, %p, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %st1 = arith.addi %step, %c1 : i64
      %x2 = func.call @t_expect_eq(%x1, %hr, %want, %st1) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %hr, %c0 : i64
      %x3 = scf.if %ok -> (i64) {
        %sa = func.call @same(%out, %acc, %c28) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %st2 = arith.addi %step, %c2 : i64
        %y = func.call @t_expect_eq(%x2, %sa, %c1, %st2) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %x2 : i64
      }
      scf.yield %x3 : i64
    }
    func.call @free(%m) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_ws_frames() -> i64 attributes {test.pure} {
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
    %c16 = arith.constant 16 : i64
    %e1002 = arith.constant -1002 : i64
    %n = arith.constant 24 : i64
    %fsz = layout.size @ws_frame
    %f = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %blob = llvm.mlir.addressof @fr_blob : !llvm.ptr
    %tab = llvm.mlir.addressof @fr_tab : !llvm.ptr
    // 10 * (case + 1) + k: header parsing.
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %b = arith.muli %i, %c8 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %b3 = arith.addi %b, %c3 : i64
      %b4 = arith.addi %b, %c4 : i64
      %b5 = arith.addi %b, %c5 : i64
      %b6 = arith.addi %b, %c6 : i64
      %b7 = arith.addi %b, %c7 : i64
      %off = func.call @tabv(%tab, %b) : (!llvm.ptr, i64) -> i64
      %len = func.call @tabv(%tab, %b1) : (!llvm.ptr, i64) -> i64
      %client = func.call @tabv(%tab, %b2) : (!llvm.ptr, i64) -> i64
      %want = func.call @tabv(%tab, %b3) : (!llvm.ptr, i64) -> i64
      %fin = func.call @tabv(%tab, %b4) : (!llvm.ptr, i64) -> i64
      %op = func.call @tabv(%tab, %b5) : (!llvm.ptr, i64) -> i64
      %mk = func.call @tabv(%tab, %b6) : (!llvm.ptr, i64) -> i64
      %pl = func.call @tabv(%tab, %b7) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %blob[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %got = func.call @ws_frame_parse(%f, %p, %len, %client) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %step = arith.muli %i1, %c10 : i64
      %x1 = func.call @t_expect_eq(%a, %got, %want, %step) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi sgt, %got, %c0 : i64
      %x5 = scf.if %ok -> (i64) {
        %gf = layout.load %f, @ws_frame::@fin : !llvm.ptr -> i64
        %go = layout.load %f, @ws_frame::@opcode : !llvm.ptr -> i64
        %gm = layout.load %f, @ws_frame::@masked : !llvm.ptr -> i64
        %gl = layout.load %f, @ws_frame::@len : !llvm.ptr -> i64
        %s1 = arith.addi %step, %c1 : i64
        %s2 = arith.addi %step, %c2 : i64
        %s3 = arith.addi %step, %c3 : i64
        %s4 = arith.addi %step, %c4 : i64
        %y1 = func.call @t_expect_eq(%x1, %gf, %fin, %s1) : (i64, i64, i64, i64) -> i64
        %y2 = func.call @t_expect_eq(%y1, %go, %op, %s2) : (i64, i64, i64, i64) -> i64
        %y3 = func.call @t_expect_eq(%y2, %gm, %mk, %s3) : (i64, i64, i64, i64) -> i64
        %y4 = func.call @t_expect_eq(%y3, %gl, %pl, %s4) : (i64, i64, i64, i64) -> i64
        scf.yield %y4 : i64
      } else {
        scf.yield %x1 : i64
      }
      scf.yield %x5 : i64
    }
    // 1000-1001: unmask the section 5.7 "Hello" in place, whole and in
    // two pieces continuing the key phase.
    %hm = llvm.mlir.addressof @hello_masked : !llvm.ptr
    %hello = llvm.mlir.addressof @hello : !llvm.ptr
    %c11 = arith.constant 11 : i64
    %x0 = llvm.call @memcpy(%buf, %hm, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %hl = func.call @ws_frame_parse(%f, %buf, %c11, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %key = layout.load %f, @ws_frame::@key : !llvm.ptr -> i64
    %pay = llvm.getelementptr %buf[6] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @ws_mask(%pay, %c5, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %u1 = func.call @same(%pay, %hello, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s1000 = arith.constant 1000 : i64
    %a1000 = func.call @t_expect_eq(%r, %u1, %c1, %s1000) : (i64, i64, i64, i64) -> i64
    %x2 = llvm.call @memcpy(%buf, %hm, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @ws_mask(%pay, %c2, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %pay2 = llvm.getelementptr %buf[8] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @ws_mask(%pay2, %c3, %key, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %u2 = func.call @same(%pay, %hello, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s1001 = arith.constant 1001 : i64
    %a1001 = func.call @t_expect_eq(%a1000, %u2, %c1, %s1001) : (i64, i64, i64, i64) -> i64
    // 1010-1016: fragmentation state (section 5.4).
    %st1 = func.call @ws_frame_next_state(%c0, %c1, %c0) : (i64, i64, i64) -> i64
    %t1 = arith.constant 1010 : i64
    %b1010 = func.call @t_expect_eq(%a1001, %st1, %c1, %t1) : (i64, i64, i64, i64) -> i64
    %st2 = func.call @ws_frame_next_state(%c1, %c9, %c1) : (i64, i64, i64) -> i64
    %t2 = arith.constant 1011 : i64
    %b1011 = func.call @t_expect_eq(%b1010, %st2, %c1, %t2) : (i64, i64, i64, i64) -> i64
    %st3 = func.call @ws_frame_next_state(%c1, %c0, %c0) : (i64, i64, i64) -> i64
    %t3 = arith.constant 1012 : i64
    %b1012 = func.call @t_expect_eq(%b1011, %st3, %c1, %t3) : (i64, i64, i64, i64) -> i64
    %st4 = func.call @ws_frame_next_state(%c1, %c0, %c1) : (i64, i64, i64) -> i64
    %t4 = arith.constant 1013 : i64
    %b1013 = func.call @t_expect_eq(%b1012, %st4, %c0, %t4) : (i64, i64, i64, i64) -> i64
    %st5 = func.call @ws_frame_next_state(%c0, %c0, %c1) : (i64, i64, i64) -> i64
    %t5 = arith.constant 1014 : i64
    %b1014 = func.call @t_expect_eq(%b1013, %st5, %e1002, %t5) : (i64, i64, i64, i64) -> i64
    %st6 = func.call @ws_frame_next_state(%c1, %c2, %c1) : (i64, i64, i64) -> i64
    %t6 = arith.constant 1015 : i64
    %b1015 = func.call @t_expect_eq(%b1014, %st6, %e1002, %t6) : (i64, i64, i64, i64) -> i64
    %st7 = func.call @ws_frame_next_state(%c0, %c2, %c1) : (i64, i64, i64) -> i64
    %t7 = arith.constant 1016 : i64
    %b1016 = func.call @t_expect_eq(%b1015, %st7, %c0, %t7) : (i64, i64, i64, i64) -> i64
    return %b1016 : i64
  }

  func.func @test_ws_encode() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c65536 = arith.constant 65536 : i64
    %enospc = arith.constant -28 : i64
    %cap = arith.constant 200016 : i64
    %max = arith.constant 200000 : i64
    %fsz = layout.size @ws_frame
    %f = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %src = func.call @alloc(%max) : (i64) -> !llvm.ptr
    %out = func.call @alloc(%cap) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %max step %c1 : i64 {
      %v0 = arith.muli %i, %c7 : i64
      %v1 = arith.addi %v0, %c3 : i64
      %v = arith.andi %v1, %c255 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    // 1-2: server text frame, the section 5.7 unmasked "Hello".
    %hello = llvm.mlir.addressof @hello : !llvm.ptr
    %hf = llvm.mlir.addressof @hello_frame : !llvm.ptr
    %n1 = func.call @ws_frame_encode(%out, %cap, %c1, %c1, %hello, %c5, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c7, %c1) : (i64, i64, i64, i64) -> i64
    %s1 = func.call @same(%out, %hf, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %s1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    // 3-4: 256 and 65536-byte binary headers.
    %n3 = func.call @ws_frame_encode(%out, %cap, %c1, %c2, %src, %c256, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %h256 = llvm.mlir.addressof @h256 : !llvm.ptr
    %s3 = func.call @same(%out, %h256, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %s3, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %n4 = func.call @ws_frame_encode(%out, %cap, %c1, %c2, %src, %c65536, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %h64k = llvm.mlir.addressof @h64k : !llvm.ptr
    %s4 = func.call @same(%out, %h64k, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %s4, %c1, %c4) : (i64, i64, i64, i64) -> i64
    // 5: no room.
    %n5 = func.call @ws_frame_encode(%out, %c5, %c1, %c1, %hello, %c5, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %n5, %enospc, %c5) : (i64, i64, i64, i64) -> i64
    // 100 * (size index + 1) + k: masked client frames parse back, unmask
    // to the payload; server frames parse with the client-side rules.
    %sizes = llvm.mlir.addressof @sizes : !llvm.ptr
    %hdrlen = llvm.mlir.addressof @hdrlen : !llvm.ptr
    %c100 = arith.constant 100 : i64
    %r = scf.for %i = %c0 to %c7 step %c1 iter_args(%a = %a5) -> (i64) : i64 {
      %len = func.call @tabv(%sizes, %i) : (!llvm.ptr, i64) -> i64
      %hl = func.call @tabv(%hdrlen, %i) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %step = arith.muli %i1, %c100 : i64
      %n = func.call @ws_frame_encode(%out, %cap, %c1, %c2, %src, %len, %c1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      %hlm = arith.addi %hl, %c4 : i64
      %tot = arith.addi %hlm, %len : i64
      %x1 = func.call @t_expect_eq(%a, %n, %tot, %step) : (i64, i64, i64, i64) -> i64
      %ph = func.call @ws_frame_parse(%f, %out, %n, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %st1 = arith.addi %step, %c1 : i64
      %x2 = func.call @t_expect_eq(%x1, %ph, %hlm, %st1) : (i64, i64, i64, i64) -> i64
      %pl = layout.load %f, @ws_frame::@len : !llvm.ptr -> i64
      %st2 = arith.addi %step, %c2 : i64
      %x3 = func.call @t_expect_eq(%x2, %pl, %len, %st2) : (i64, i64, i64, i64) -> i64
      %key = layout.load %f, @ws_frame::@key : !llvm.ptr -> i64
      %pp = llvm.getelementptr %out[%hlm] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @ws_mask(%pp, %len, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %eq = func.call @same(%pp, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %st3 = arith.addi %step, %c3 : i64
      %x4 = func.call @t_expect_eq(%x3, %eq, %c1, %st3) : (i64, i64, i64, i64) -> i64
      %ns = func.call @ws_frame_encode(%out, %cap, %c0, %c2, %src, %len, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      %ps = func.call @ws_frame_parse(%f, %out, %ns, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %st4 = arith.addi %step, %c4 : i64
      %x5 = func.call @t_expect_eq(%x4, %ps, %hl, %st4) : (i64, i64, i64, i64) -> i64
      %fin = layout.load %f, @ws_frame::@fin : !llvm.ptr -> i64
      %st5 = arith.addi %step, %c5 : i64
      %x6 = func.call @t_expect_eq(%x5, %fin, %c0, %st5) : (i64, i64, i64, i64) -> i64
      scf.yield %x6 : i64
    }
    func.call @free(%out) : (!llvm.ptr) -> ()
    func.call @free(%src) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_ws_close() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %n = arith.constant 18 : i64
    %blob = llvm.mlir.addressof @cl_blob : !llvm.ptr
    %tab = llvm.mlir.addressof @cl_tab : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %b = arith.muli %i, %c3 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %off = func.call @tabv(%tab, %b) : (!llvm.ptr, i64) -> i64
      %len = func.call @tabv(%tab, %b1) : (!llvm.ptr, i64) -> i64
      %want = func.call @tabv(%tab, %b2) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %blob[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %got = func.call @ws_close_check(%p, %len) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %step = arith.muli %i1, %c10 : i64
      %x = func.call @t_expect_eq(%a, %got, %want, %step) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
}
