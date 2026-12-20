// WebSocket protocol (RFC 6455): opening handshake checks and accept key,
// frame header parsing and encoding, masking, close payloads.  No I/O;
// net/httpd.mlir runs the echo service on top.
//
// Handshake (section 4.2.1): the request (parsed by net/http.mlir) must be
// a GET of HTTP/1.1 or later whose Upgrade list holds "websocket", whose
// Connection list holds "upgrade", with Sec-WebSocket-Version 13 and a
// Sec-WebSocket-Key that is base64 of 16 bytes.  A missing Upgrade field
// or another version answers 426 Upgrade Required (section 4.4), anything
// else 400.  Sec-WebSocket-Accept = base64(SHA-1(key || GUID)) with the
// GUID 258EAFA5-E914-47DA-95CA-C5AB0DC85B11 (section 4.2.2, step 5.4).
//
// Frames (section 5.2): FIN, RSV1-3 (must be 0: no extension is
// negotiated), opcode (0 continuation, 1 text, 2 binary, 8 close, 9 ping,
// 10 pong; others reserved -> error), MASK, 7-bit length or 126 + 16-bit or
// 127 + 64-bit big-endian length (the 64-bit MSB must be 0; minimal
// encoding is not enforced), 4-byte masking key.  Frames from a client
// must be masked, frames from a server must not (section 5.1).  Control
// frames carry <= 125 bytes and are never fragmented (section 5.5).
// Fragmentation (section 5.4): a continuation needs a message in
// progress, a new text/binary frame needs none; control frames may be
// interleaved.  Protocol errors are -1002, the status code to close with
// (section 7.4.1); invalid UTF-8 in text is -1007.
//
// Frame (@ws_frame in guest/layout/ws.mlir, 48 B): 0 FIN, 8 RSV bits, 16 opcode, 24 masked,
// 32 masking key (the 4 key bytes in memory order in the low 32 bits),
// 40 payload length.
//
// API:
//   ws_accept_key(key, klen, out28) -> 28
//   ws_handshake_check(msg, buf, accept_out28) -> 0 | -400 | -426
//       msg/buf as parsed by http_msg_parse; writes the accept value
//   ws_handshake_response(out, cap, accept28) -> len | -28 (ENOSPC)
//       "101 Switching Protocols" with Upgrade, Connection and
//       Sec-WebSocket-Accept
//   ws_frame_parse(f, buf, len, from_client) -> header length | 0 (need
//       more) | -1002; the payload follows the header
//   ws_frame_next_state(state, opcode, fin) -> state | -1002
//       state = opcode (1/2) of the fragmented message in progress, or 0
//   ws_mask(p, n, key, phase)      XOR with the key in place, starting at
//       payload offset phase (masking == unmasking, section 5.3)
//   ws_frame_head(out, fin, opcode, len, masked, key) -> header length
//       (2..14 bytes at out)
//   ws_frame_encode(out, cap, fin, opcode, payload, len, client) -> frame
//       length | -28; client frames are masked with a fresh random key
//       (rng_bytes, section 10.3), server frames are not
//   ws_close_code_ok(code) -> i1   1000-1003, 1007-1014, 3000-4999
//   ws_close_check(p, n) -> code | 1005 (empty) | -1002 | -1007
//       validates a close payload: 2-byte code and UTF-8 reason
//       (utf8_valid, lib/text/utf8codec.mlir)
//
// Complexity: header work O(1); masking, UTF-8 checks and encoding O(n)
// (masking 8 bytes per step).
module {
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @rng_bytes(!llvm.ptr, i64)
  func.func private @utf8_valid(!llvm.ptr, i64) -> i1
  func.func private @sha1_init(!llvm.ptr)
  func.func private @sha1_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha1_final(!llvm.ptr, !llvm.ptr)
  func.func private @b64_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @b64_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @http_msg_field(!llvm.ptr, i64) -> i64
  func.func private @http_msg_header(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @http_token_in_list(!llvm.ptr, i64, !llvm.ptr, i64) -> i1
  func.func private @http_status_line(!llvm.ptr, i64, i64) -> i64
  func.func private @http_header_line(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @http_end_head(!llvm.ptr, i64, i64) -> i64

  llvm.mlir.global internal constant @ws_guid("258EAFA5-E914-47DA-95CA-C5AB0DC85B11")
  llvm.mlir.global internal constant @s_upgrade("upgrade")
  llvm.mlir.global internal constant @s_websocket("websocket")
  llvm.mlir.global internal constant @s_version("sec-websocket-version")
  llvm.mlir.global internal constant @s_key("sec-websocket-key")
  llvm.mlir.global internal constant @s_13("13")
  llvm.mlir.global internal constant @h_upgrade("Upgrade")
  llvm.mlir.global internal constant @h_connection("Connection")
  llvm.mlir.global internal constant @h_accept("Sec-WebSocket-Accept")

  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  func.func private @stb(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }

  //===-- opening handshake (section 4) ---------------------------------===//

  func.func @ws_accept_key(%key: !llvm.ptr, %klen: i64, %out: !llvm.ptr) -> i64 {
    %c20 = arith.constant 20 : i64
    %c36 = arith.constant 36 : i64
    %c104 = arith.constant 104 : i64
    %ctx = llvm.alloca %c104 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %dg = llvm.alloca %c20 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %guid = llvm.mlir.addressof @ws_guid : !llvm.ptr
    func.call @sha1_init(%ctx) : (!llvm.ptr) -> ()
    func.call @sha1_update(%ctx, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha1_update(%ctx, %guid, %c36) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @sha1_final(%ctx, %dg) : (!llvm.ptr, !llvm.ptr) -> ()
    %n = func.call @b64_encode(%dg, %c20, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %n : i64
  }

  func.func @ws_handshake_check(%m: !llvm.ptr, %buf: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c24 = arith.constant 24 : i64
    %z32 = arith.constant 0 : i32
    %e400 = arith.constant -400 : i64
    %e426 = arith.constant -426 : i64
    %vl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %raw = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %method = func.call @http_msg_field(%m, %c1) : (!llvm.ptr, i64) -> i64
    %minor = func.call @http_msg_field(%m, %c2) : (!llvm.ptr, i64) -> i64
    %isget = arith.cmpi eq, %method, %c1 : i64
    %is11 = arith.cmpi ne, %minor, %c0 : i64
    %reqok = arith.andi %isget, %is11 : i1
    cf.cond_br %reqok, ^upgrade, ^ret(%e400 : i64)
  ^upgrade:
    %su = llvm.mlir.addressof @s_upgrade : !llvm.ptr
    %uv = func.call @http_msg_header(%m, %buf, %su, %c7, %vl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %uz = llvm.mlir.zero : !llvm.ptr
    %nou = llvm.icmp "eq" %uv, %uz : !llvm.ptr
    cf.cond_br %nou, ^ret(%e426 : i64), ^upgrade2
  ^upgrade2:
    %ul = llvm.load %vl : !llvm.ptr -> i64
    %sws = llvm.mlir.addressof @s_websocket : !llvm.ptr
    %isws = func.call @http_token_in_list(%uv, %ul, %sws, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %connup = func.call @http_msg_field(%m, %c6) : (!llvm.ptr, i64) -> i64
    %hasconn = arith.cmpi ne, %connup, %c0 : i64
    %upok = arith.andi %isws, %hasconn : i1
    cf.cond_br %upok, ^version, ^ret(%e400 : i64)
  ^version:
    %sv = llvm.mlir.addressof @s_version : !llvm.ptr
    %vv = func.call @http_msg_header(%m, %buf, %sv, %c21, %vl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %vz = llvm.mlir.zero : !llvm.ptr
    %nov = llvm.icmp "eq" %vv, %vz : !llvm.ptr
    cf.cond_br %nov, ^ret(%e426 : i64), ^version2
  ^version2:
    %vlen = llvm.load %vl : !llvm.ptr -> i64
    %two = arith.cmpi eq, %vlen, %c2 : i64
    cf.cond_br %two, ^version3, ^ret(%e426 : i64)
  ^version3:
    %b0 = func.call @ldb(%vv, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @ldb(%vv, %c1) : (!llvm.ptr, i64) -> i64
    %d1 = arith.constant 49 : i64
    %d3 = arith.constant 51 : i64
    %e0 = arith.cmpi eq, %b0, %d1 : i64
    %e1 = arith.cmpi eq, %b1, %d3 : i64
    %is13 = arith.andi %e0, %e1 : i1
    cf.cond_br %is13, ^key, ^ret(%e426 : i64)
  ^key:
    %sk = llvm.mlir.addressof @s_key : !llvm.ptr
    %kv = func.call @http_msg_header(%m, %buf, %sk, %c17, %vl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %kz = llvm.mlir.zero : !llvm.ptr
    %nok = llvm.icmp "eq" %kv, %kz : !llvm.ptr
    cf.cond_br %nok, ^ret(%e400 : i64), ^key2
  ^key2:
    %klen = llvm.load %vl : !llvm.ptr -> i64
    %k24 = arith.cmpi eq, %klen, %c24 : i64
    cf.cond_br %k24, ^key3, ^ret(%e400 : i64)
  ^key3:
    %dn = func.call @b64_decode(%kv, %c24, %raw) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k16 = arith.cmpi eq, %dn, %c16 : i64
    cf.cond_br %k16, ^accept, ^ret(%e400 : i64)
  ^accept:
    %an = func.call @ws_accept_key(%kv, %c24, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @ws_handshake_response(%out: !llvm.ptr, %cap: i64, %accept: !llvm.ptr) -> i64 {
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %c101 = arith.constant 101 : i64
    %hu = llvm.mlir.addressof @h_upgrade : !llvm.ptr
    %hc = llvm.mlir.addressof @h_connection : !llvm.ptr
    %ha = llvm.mlir.addressof @h_accept : !llvm.ptr
    %ws = llvm.mlir.addressof @s_websocket : !llvm.ptr
    %p0 = func.call @http_status_line(%out, %cap, %c101) : (!llvm.ptr, i64, i64) -> i64
    %p1 = func.call @http_header_line(%out, %cap, %p0, %hu, %c7, %ws, %c9) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p2 = func.call @http_header_line(%out, %cap, %p1, %hc, %c10, %hu, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p3 = func.call @http_header_line(%out, %cap, %p2, %ha, %c20, %accept, %c28) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p4 = func.call @http_end_head(%out, %cap, %p3) : (!llvm.ptr, i64, i64) -> i64
    return %p4 : i64
  }

  //===-- frames (section 5) --------------------------------------------===//

  func.func @ws_frame_parse(%f: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %from_client: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c125 = arith.constant 125 : i64
    %c126 = arith.constant 126 : i64
    %c127 = arith.constant 127 : i64
    %e1002 = arith.constant -1002 : i64
    %short = arith.cmpi ult, %len, %c2 : i64
    cf.cond_br %short, ^ret(%c0 : i64), ^head
  ^head:
    %b0 = func.call @ldb(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @ldb(%buf, %c1) : (!llvm.ptr, i64) -> i64
    %fin = arith.shrui %b0, %c7 : i64
    %rsv0 = arith.shrui %b0, %c4 : i64
    %rsv = arith.andi %rsv0, %c7 : i64
    %op = arith.andi %b0, %c15 : i64
    %masked = arith.shrui %b1, %c7 : i64
    %l7 = arith.andi %b1, %c127 : i64
    %badrsv = arith.cmpi ne, %rsv, %c0 : i64
    // Reserved opcodes 3-7 and 11-15.
    %ctl = arith.cmpi uge, %op, %c8 : i64
    %d3 = arith.cmpi uge, %op, %c3 : i64
    %dlo = arith.cmpi ult, %op, %c8 : i64
    %resd = arith.andi %d3, %dlo : i1
    %resc = arith.cmpi ugt, %op, %c10 : i64
    %badop = arith.ori %resd, %resc : i1
    %nofin = arith.cmpi eq, %fin, %c0 : i64
    %fragctl = arith.andi %ctl, %nofin : i1
    %bigctl0 = arith.cmpi ugt, %l7, %c125 : i64
    %bigctl = arith.andi %ctl, %bigctl0 : i1
    %wantmask = arith.cmpi ne, %from_client, %c0 : i64
    %ismasked = arith.cmpi ne, %masked, %c0 : i64
    %maskbad = arith.cmpi ne, %wantmask, %ismasked : i1
    %x0 = arith.ori %badrsv, %badop : i1
    %x1 = arith.ori %x0, %fragctl : i1
    %x2 = arith.ori %x1, %bigctl : i1
    %bad = arith.ori %x2, %maskbad : i1
    %is126 = arith.cmpi eq, %l7, %c126 : i64
    %is127 = arith.cmpi eq, %l7, %c127 : i64
    %ext16 = arith.select %is126, %c2, %c0 : i64
    %ext = arith.select %is127, %c8, %ext16 : i64
    %mk = arith.muli %masked, %c4 : i64
    %h0 = arith.addi %c2, %ext : i64
    %hlen = arith.addi %h0, %mk : i64
    cf.cond_br %bad, ^ret(%e1002 : i64), ^avail
  ^avail:
    %need = arith.cmpi ult, %len, %hlen : i64
    cf.cond_br %need, ^ret(%c0 : i64), ^length
  ^length:
    %p2 = llvm.getelementptr %buf[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pl = scf.if %is126 -> (i64) {
      %w16 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> i16
      %s16 = llvm.intr.bswap(%w16) : (i16) -> i16
      %v16 = arith.extui %s16 : i16 to i64
      scf.yield %v16 : i64
    } else {
      %r64 = scf.if %is127 -> (i64) {
        %w64 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> i64
        %v64 = llvm.intr.bswap(%w64) : (i64) -> i64
        scf.yield %v64 : i64
      } else {
        scf.yield %l7 : i64
      }
      scf.yield %r64 : i64
    }
    %msb = arith.cmpi slt, %pl, %c0 : i64
    cf.cond_br %msb, ^ret(%e1002 : i64), ^store
  ^store:
    %key = scf.if %ismasked -> (i64) {
      %ko = arith.subi %hlen, %c4 : i64
      %kp = llvm.getelementptr %buf[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k32 = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> i32
      %k64 = arith.extui %k32 : i32 to i64
      scf.yield %k64 : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %fin, %f, @ws_frame::@fin : i64, !llvm.ptr
    layout.store %rsv, %f, @ws_frame::@rsv : i64, !llvm.ptr
    layout.store %op, %f, @ws_frame::@opcode : i64, !llvm.ptr
    layout.store %masked, %f, @ws_frame::@masked : i64, !llvm.ptr
    layout.store %key, %f, @ws_frame::@key : i64, !llvm.ptr
    layout.store %pl, %f, @ws_frame::@len : i64, !llvm.ptr
    cf.br ^ret(%hlen : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @ws_frame_next_state(%state: i64, %op: i64, %fin: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %e1002 = arith.constant -1002 : i64
    %ctl = arith.cmpi uge, %op, %c8 : i64
    %cont = arith.cmpi eq, %op, %c0 : i64
    %idle = arith.cmpi eq, %state, %c0 : i64
    %last = arith.cmpi ne, %fin, %c0 : i64
    // Continuation: needs a message; data frame: needs none.
    %contnext = arith.select %last, %c0, %state : i64
    %contres = arith.select %idle, %e1002, %contnext : i64
    %datanext = arith.select %last, %c0, %op : i64
    %datares = arith.select %idle, %datanext, %e1002 : i64
    %r0 = arith.select %cont, %contres, %datares : i64
    %r = arith.select %ctl, %state, %r0 : i64
    return %r : i64
  }

  func.func @ws_mask(%p: !llvm.ptr, %n: i64, %key: i64, %phase: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %lo32 = arith.constant 4294967295 : i64
    %k32 = arith.andi %key, %lo32 : i64
    %khi = arith.shli %k32, %c32 : i64
    %k64 = arith.ori %k32, %khi : i64
    %ph = arith.andi %phase, %c3 : i64
    %rot = arith.muli %ph, %c8 : i64
    %kr = llvm.intr.fshr(%k64, %k64, %rot) : (i64, i64, i64) -> i64
    %words = arith.divui %n, %c8 : i64
    scf.for %w = %c0 to %words step %c1 : i64 {
      %off = arith.muli %w, %c8 : i64
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
      %x = arith.xori %v, %kr : i64
      llvm.store %x, %q {alignment = 1 : i64} : i64, !llvm.ptr
    }
    %done = arith.muli %words, %c8 : i64
    %rest = arith.subi %n, %done : i64
    scf.for %j = %c0 to %rest step %c1 : i64 {
      %i = arith.addi %done, %j : i64
      %sh = arith.muli %j, %c8 : i64
      %kb0 = arith.shrui %kr, %sh : i64
      %kb = arith.andi %kb0, %c255 : i64
      %b = func.call @ldb(%p, %i) : (!llvm.ptr, i64) -> i64
      %x = arith.xori %b, %kb : i64
      func.call @stb(%p, %i, %x) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @ws_frame_head(%out: !llvm.ptr, %fin: i64, %op: i64, %len: i64, %masked: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c126 = arith.constant 126 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c65536 = arith.constant 65536 : i64
    %hasfin = arith.cmpi ne, %fin, %c0 : i64
    %fb = arith.select %hasfin, %c128, %c0 : i64
    %opm = arith.andi %op, %c15 : i64
    %b0 = arith.ori %fb, %opm : i64
    func.call @stb(%out, %c0, %b0) : (!llvm.ptr, i64, i64) -> ()
    %hasmask = arith.cmpi ne, %masked, %c0 : i64
    %mb = arith.select %hasmask, %c128, %c0 : i64
    %small = arith.cmpi ult, %len, %c126 : i64
    %mid = arith.cmpi ult, %len, %c65536 : i64
    %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hl = scf.if %small -> (i64) {
      %b1 = arith.ori %mb, %len : i64
      func.call @stb(%out, %c1, %b1) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c2 : i64
    } else {
      %r = scf.if %mid -> (i64) {
        %b1 = arith.ori %mb, %c126 : i64
        func.call @stb(%out, %c1, %b1) : (!llvm.ptr, i64, i64) -> ()
        %l16 = arith.trunci %len : i64 to i16
        %be = llvm.intr.bswap(%l16) : (i16) -> i16
        llvm.store %be, %p2 {alignment = 1 : i64} : i16, !llvm.ptr
        %c4h = arith.constant 4 : i64
        scf.yield %c4h : i64
      } else {
        %b1 = arith.ori %mb, %c127 : i64
        func.call @stb(%out, %c1, %b1) : (!llvm.ptr, i64, i64) -> ()
        %be = llvm.intr.bswap(%len) : (i64) -> i64
        llvm.store %be, %p2 {alignment = 1 : i64} : i64, !llvm.ptr
        scf.yield %c10 : i64
      }
      scf.yield %r : i64
    }
    %total = scf.if %hasmask -> (i64) {
      %kp = llvm.getelementptr %out[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k = arith.trunci %key : i64 to i32
      llvm.store %k, %kp {alignment = 1 : i64} : i32, !llvm.ptr
      %t = arith.addi %hl, %c4 : i64
      scf.yield %t : i64
    } else {
      scf.yield %hl : i64
    }
    return %total : i64
  }

  func.func @ws_frame_encode(%out: !llvm.ptr, %cap: i64, %fin: i64, %op: i64, %payload: !llvm.ptr, %len: i64, %client: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c126 = arith.constant 126 : i64
    %c65536 = arith.constant 65536 : i64
    %enospc = arith.constant -28 : i64
    %masked = arith.cmpi ne, %client, %c0 : i64
    %small = arith.cmpi ult, %len, %c126 : i64
    %mid = arith.cmpi ult, %len, %c65536 : i64
    %e16 = arith.select %mid, %c2, %c8 : i64
    %ext = arith.select %small, %c0, %e16 : i64
    %mk = arith.select %masked, %c4, %c0 : i64
    %h0 = arith.addi %c2, %ext : i64
    %hl = arith.addi %h0, %mk : i64
    %total = arith.addi %hl, %len : i64
    %over = arith.cmpi ugt, %total, %cap : i64
    %r = scf.if %over -> (i64) {
      scf.yield %enospc : i64
    } else {
      %kp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %kp : i64, !llvm.ptr
      scf.if %masked {
        llvm.call @rng_bytes(%kp, %c4) : (!llvm.ptr, i64) -> ()
      }
      %key = llvm.load %kp : !llvm.ptr -> i64
      %mflag = arith.extui %masked : i1 to i64
      %dst = llvm.getelementptr %out[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mv = llvm.call @memmove(%dst, %payload, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %h = func.call @ws_frame_head(%out, %fin, %op, %len, %mflag, %key) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.if %masked {
        func.call @ws_mask(%dst, %len, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      }
      scf.yield %total : i64
    }
    return %r : i64
  }

  //===-- close payloads (sections 5.5.1, 7.4) --------------------------===//

  func.func @ws_close_code_ok(%code: i64) -> i1 {
    %c1000 = arith.constant 1000 : i64
    %c1003 = arith.constant 1003 : i64
    %c1007 = arith.constant 1007 : i64
    %c1014 = arith.constant 1014 : i64
    %c3000 = arith.constant 3000 : i64
    %c4999 = arith.constant 4999 : i64
    %a0 = arith.cmpi uge, %code, %c1000 : i64
    %a1 = arith.cmpi ule, %code, %c1003 : i64
    %a = arith.andi %a0, %a1 : i1
    %b0 = arith.cmpi uge, %code, %c1007 : i64
    %b1 = arith.cmpi ule, %code, %c1014 : i64
    %b = arith.andi %b0, %b1 : i1
    %d0 = arith.cmpi uge, %code, %c3000 : i64
    %d1 = arith.cmpi ule, %code, %c4999 : i64
    %d = arith.andi %d0, %d1 : i1
    %ab = arith.ori %a, %b : i1
    %r = arith.ori %ab, %d : i1
    return %r : i1
  }

  func.func @ws_close_check(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c1005 = arith.constant 1005 : i64
    %e1002 = arith.constant -1002 : i64
    %e1007 = arith.constant -1007 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %empty, ^ret(%c1005 : i64), ^one
  ^one:
    %single = arith.cmpi eq, %n, %c1 : i64
    cf.cond_br %single, ^ret(%e1002 : i64), ^code
  ^code:
    %hi = func.call @ldb(%p, %c0) : (!llvm.ptr, i64) -> i64
    %lo = func.call @ldb(%p, %c1) : (!llvm.ptr, i64) -> i64
    %h8 = arith.shli %hi, %c8 : i64
    %code = arith.ori %h8, %lo : i64
    %ok = func.call @ws_close_code_ok(%code) : (i64) -> i1
    cf.cond_br %ok, ^reason, ^ret(%e1002 : i64)
  ^reason:
    %rp = llvm.getelementptr %p[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rn = arith.subi %n, %c2 : i64
    %valid = func.call @utf8_valid(%rp, %rn) : (!llvm.ptr, i64) -> i1
    cf.cond_br %valid, ^ret(%code : i64), ^ret(%e1007 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
