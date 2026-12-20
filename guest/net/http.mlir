// HTTP/1.1 message syntax (RFC 9112) and semantics needed for framing
// (RFC 9110): an incremental request/response head parser, a chunked body
// decoder and a response builder.  No I/O; net/httpd.mlir drives it over
// connections.
//
// Head parser.  The caller keeps a connection receive buffer and calls
// http_msg_parse(m, buf, len) after every receive with the whole unread
// prefix (buf[0] is the first byte of the message).  The scan resumes where
// the previous call stopped, so feeding a head one byte at a time costs
// O(n) in total; the head is parsed once, when its terminating empty line
// arrives.  On success the message's offsets index buf; the caller
// consumes head_len bytes plus the body and restarts with http_msg_init
// for the next pipelined message (RFC 9112 section 9.3.2).
//   * Lines end with CRLF; a bare LF is rejected (section 2.2).  Empty
//     lines before a request line are skipped (section 2.2).
//   * Limits: start line <= 8192 bytes counted from buf[0] (414 for a
//     request), header section <= 16384 bytes and <= 64 field lines (431,
//     RFC 6585 section 5).
//   * request-line = method SP request-target SP HTTP-version (section 3):
//     method a token, target 1*(0x21-0x7E), version "HTTP/" DIGIT "."
//     DIGIT; major != 1 -> 505; minor 0 is HTTP/1.0, any other 1.1.
//     status-line = HTTP-version SP 3DIGIT [SP reason-phrase] (section 4).
//   * field-line = field-name ":" OWS field-value OWS (section 5): the
//     name is a token (whitespace before the colon is rejected, 5.1), a
//     line starting with SP/HT (obs-fold) is rejected (5.2), values hold
//     HT, SP, VCHAR, obs-text only.
//   * Content-Length is 1*DIGIT without overflow; repeated field lines must
//     agree (RFC 9110 section 8.6).  Transfer-Encoding is a list of
//     codings: chunked must be final and appear once, else 400; any other
//     coding is unsupported (501, section 6.1); TE in an HTTP/1.0 request
//     or together with Content-Length is rejected with 400 (6.1, 6.3).
//   * Requests: HTTP/1.1 needs exactly one Host, HTTP/1.0 at most one,
//     with reg-name / IP-literal / port characters (section 3.2).
//   * Connection options close, keep-alive, upgrade (RFC 9110 section
//     7.6.1); persistence (RFC 9112 section 9.3): close -> no, HTTP/1.0 ->
//     only with keep-alive, HTTP/1.1 -> yes; close-delimited response
//     bodies -> no.
//   * Body length (section 6.3): requests chunked, Content-Length or none;
//     responses none for 1xx/204/304, else chunked, Content-Length or
//     until close.
//
// Errors are negative HTTP status codes: -400, -414, -431, -501, -505.  A
// message that failed keeps returning its error.
//
// Message (@http_msg in guest/layout/http.mlir, 2184 B):
//   0 is_response  8 scan position  16 current line start  24 start-line
//   offset  32 start-line LF offset (-1 before it)  40 field lines seen
//   48 head_len (0 until parsed)  56 error  64 method code | status code
//   72 version minor (0 or 1)  80 target offset  88 target length
//   96 body mode (0 none, 1 Content-Length, 2 chunked, 3 until close)
//   104 content length  112 keep-alive  120 Connection: upgrade
//   128 field count  136 fields[64] {name off, name len, value off,
//   value len} (i64, offsets into buf, values without surrounding OWS)
// Method codes: 1 GET, 2 HEAD, 3 POST, 4 PUT, 5 DELETE, 6 OPTIONS,
// 7 CONNECT, 8 TRACE, 9 PATCH, 0 any other token.
//
// Chunked decoder (section 7.1; @http_chunk, 32 B): 0 state, 8 chunk
// bytes left, 16 size digits, 24 extension/trailer bytes.  Sizes are hex
// below 2^63; the size is followed by CRLF or by optional BWS and ';'
// (chunk-ext = *( BWS ";" BWS ext ), §7.1.1: "5 x" is rejected, so the
// size a request-smuggling front end may read differently never parses);
// chunk extensions (<= 4096 bytes per chunk) and the trailer section
// (<= 16384 bytes) are validated for control characters and skipped.  Decoding in place (out == in) is allowed: output never
// overtakes input.
//
// API:
//   http_msg_init(m, is_response)
//   http_msg_parse(m, buf, len) -> head_len | 0 (need more) | -status
//   http_msg_field(m, k) -> i64 | -22: 0 head_len, 1 method/status code,
//       2 version minor, 3 body mode, 4 content length, 5 keep-alive,
//       6 Connection has "upgrade", 7 field count, 8 target offset,
//       9 target length
//   http_msg_header(m, buf, name, nlen, vlen_out) -> value ptr | null
//       first field line whose name matches case-insensitively
//   http_token_in_list(val, vlen, tok, tlen) -> i1
//       case-insensitive member of a comma-separated list (RFC 9110 5.6.1)
//   http_ieq(a, b, n) -> i1          ASCII case-insensitive equality
//   http_method_code(p, n) -> method code of the token (0 any other)
//   http_chunk_init(st)
//   http_chunk_decode(st, in, inlen, out, outcap, used_out) -> bytes
//       written | -400; *used_out = input bytes consumed (stops early when
//       out is full or the body ended)
//   http_chunk_done(st) -> i1        last chunk and trailers consumed
//   Builders append at pos and return the new pos, -28 (ENOSPC) when cap
//   would be exceeded; a negative pos passes through unchanged:
//   http_put(out, cap, pos, s, n), http_put_dec(out, cap, pos, v >= 0),
//   http_put_date(out, cap, pos, unix_s)   IMF-fixdate (RFC 9110 5.6.7)
//   http_status_line(out, cap, status) -> pos   "HTTP/1.1 NNN reason"
//   http_header_line(out, cap, pos, name, nlen, val, vlen) -> pos
//   http_end_head(out, cap, pos) -> pos        the empty line
//   http_put_allow(out, cap, pos, mask) -> pos   "Allow: GET, HEAD" CRLF for
//       the methods in mask (bit 1 << method code)
//   http_resp_head(out, cap, status, ctype|null, ctlen, content_len,
//       keep_alive, date_s) -> len | -28
//       Content-Length omitted when content_len < 0, Date when date_s < 0
//   http_reason(status, len_out) -> reason phrase ptr (empty if unknown)
//
// Complexity: parsing O(head length) plus O(fields) per header lookup;
// chunk decoding O(input); builders O(output).
module {
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @seq_write_begin(!llvm.ptr)
  llvm.func @seq_write_end(!llvm.ptr)
  llvm.func @seq_read_begin(!llvm.ptr) -> i32
  llvm.func @seq_read_retry(!llvm.ptr, i32) -> i1
  llvm.mlir.global internal @date_lock(0 : i32) {alignment = 64 : i64} : i32
  llvm.mlir.global internal @date_seq(0 : i32) {alignment = 4 : i64} : i32
  llvm.mlir.global internal @date_second(-1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @date_text(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>

  llvm.func @tz_utc(!llvm.ptr)
  llvm.func @tz_local(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @time_fmt(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32

  llvm.mlir.global internal constant @s_imf_fixdate("%a, %d %b %Y %H:%M:%S GMT\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_http("HTTP/")
  llvm.mlir.global internal constant @s_allow("Allow: ")
  llvm.mlir.global internal constant @s_comma(", ")
  llvm.mlir.global internal constant @s_methods("GETHEADPOSTPUTDELETEOPTIONSCONNECTTRACEPATCH")
  // (offset, length) of each method in @s_methods, code = index + 1.
  llvm.mlir.global internal constant @method_tab(dense<[0, 3, 3, 4, 7, 4, 11, 3, 14, 6, 20, 7, 27, 7, 34, 5, 39, 5]> : tensor<18xi64>) {alignment = 8 : i64} : !llvm.array<18 x i64>
  llvm.mlir.global internal constant @s_content_length("content-length")
  llvm.mlir.global internal constant @s_transfer_encoding("transfer-encoding")
  llvm.mlir.global internal constant @s_connection("connection")
  llvm.mlir.global internal constant @s_host("host")
  llvm.mlir.global internal constant @s_chunked("chunked")
  llvm.mlir.global internal constant @s_close("close")
  llvm.mlir.global internal constant @s_keep_alive("keep-alive")
  llvm.mlir.global internal constant @s_upgrade("upgrade")
  llvm.mlir.global internal constant @s_crlf("\0D\0A")
  llvm.mlir.global internal constant @s_http11("HTTP/1.1 ")
  llvm.mlir.global internal constant @s_colon_sp(": ")
  llvm.mlir.global internal constant @h_date("Date")
  llvm.mlir.global internal constant @h_ctype("Content-Type")
  llvm.mlir.global internal constant @h_clen("Content-Length")
  llvm.mlir.global internal constant @h_conn("Connection")
  llvm.mlir.global internal constant @v_keep_alive("keep-alive")
  llvm.mlir.global internal constant @v_close("close")
  llvm.mlir.global internal constant @r_100("Continue")
  llvm.mlir.global internal constant @r_101("Switching Protocols")
  llvm.mlir.global internal constant @r_200("OK")
  llvm.mlir.global internal constant @r_201("Created")
  llvm.mlir.global internal constant @r_204("No Content")
  llvm.mlir.global internal constant @r_301("Moved Permanently")
  llvm.mlir.global internal constant @r_302("Found")
  llvm.mlir.global internal constant @r_304("Not Modified")
  llvm.mlir.global internal constant @r_400("Bad Request")
  llvm.mlir.global internal constant @r_403("Forbidden")
  llvm.mlir.global internal constant @r_404("Not Found")
  llvm.mlir.global internal constant @r_405("Method Not Allowed")
  llvm.mlir.global internal constant @r_408("Request Timeout")
  llvm.mlir.global internal constant @r_411("Length Required")
  llvm.mlir.global internal constant @r_413("Content Too Large")
  llvm.mlir.global internal constant @r_414("URI Too Long")
  llvm.mlir.global internal constant @r_425("Too Early")
  llvm.mlir.global internal constant @r_426("Upgrade Required")
  llvm.mlir.global internal constant @r_431("Request Header Fields Too Large")
  llvm.mlir.global internal constant @r_500("Internal Server Error")
  llvm.mlir.global internal constant @r_501("Not Implemented")
  llvm.mlir.global internal constant @r_503("Service Unavailable")
  llvm.mlir.global internal constant @r_505("HTTP Version Not Supported")

  //===-- helpers -------------------------------------------------------===//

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
  func.func private @lower(%c: i64) -> i64 {
    %cA = arith.constant 65 : i64
    %cZ = arith.constant 90 : i64
    %c32 = arith.constant 32 : i64
    %ge = arith.cmpi uge, %c, %cA : i64
    %le = arith.cmpi ule, %c, %cZ : i64
    %up = arith.andi %ge, %le : i1
    %l = arith.addi %c, %c32 : i64
    %r = arith.select %up, %l, %c : i64
    return %r : i64
  }
  // Membership of byte c in a 128-bit class bitmap (lo: 0-63, hi: 64-127).
  func.func private @inmap(%c: i64, %lo: i64, %hi: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %sh = arith.andi %c, %c63 : i64
    %islo = arith.cmpi ult, %c, %c64 : i64
    %isascii = arith.cmpi ult, %c, %c128 : i64
    %w = arith.select %islo, %lo, %hi : i64
    %b = arith.shrui %w, %sh : i64
    %bit = arith.andi %b, %c1 : i64
    %has = arith.cmpi eq, %bit, %c1 : i64
    %r = arith.andi %has, %isascii : i1
    return %r : i1
  }
  // tchar (RFC 9110 section 5.6.2).
  func.func private @is_tchar(%c: i64) -> i1 {
    %lo = arith.constant 288068722172624896 : i64
    %hi = arith.constant 6341068274398134270 : i64
    %r = func.call @inmap(%c, %lo, %hi) : (i64, i64, i64) -> i1
    return %r : i1
  }
  // Host characters: unreserved, sub-delims, pct-encoded, ':', '[', ']'.
  func.func private @is_hostc(%c: i64) -> i1 {
    %lo = arith.constant 3458623716202643456 : i64
    %hi = arith.constant 5188146765093666814 : i64
    %r = func.call @inmap(%c, %lo, %hi) : (i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @is_ows(%c: i64) -> i1 {
    %sp = arith.constant 32 : i64
    %ht = arith.constant 9 : i64
    %a = arith.cmpi eq, %c, %sp : i64
    %b = arith.cmpi eq, %c, %ht : i64
    %r = arith.ori %a, %b : i1
    return %r : i1
  }
  // field-vchar / SP / HT (RFC 9110 section 5.5).
  func.func private @is_fchar(%c: i64) -> i1 {
    %ht = arith.constant 9 : i64
    %sp = arith.constant 32 : i64
    %del = arith.constant 127 : i64
    %a = arith.cmpi eq, %c, %ht : i64
    %b = arith.cmpi uge, %c, %sp : i64
    %d = arith.cmpi ne, %c, %del : i64
    %bd = arith.andi %b, %d : i1
    %r = arith.ori %a, %bd : i1
    return %r : i1
  }
  // Index of the first byte == ch in buf[from, to), or to.
  func.func private @find(%buf: !llvm.ptr, %from: i64, %to: i64, %ch: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = scf.while (%i = %from) : (i64) -> i64 {
      %in = arith.cmpi ult, %i, %to : i64
      %b = scf.if %in -> (i64) {
        %v = func.call @ldb(%buf, %i) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %ch : i64
      }
      %ne = arith.cmpi ne, %b, %ch : i64
      %go = arith.andi %in, %ne : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%j: i64):
      %n = arith.addi %j, %c1 : i64
      scf.yield %n : i64
    }
    return %r : i64
  }
  // kind 0: every byte of buf[from, to) is a tchar; 1: 0x21-0x7E;
  // 2: field characters; 3: host characters.
  func.func private @all(%buf: !llvm.ptr, %from: i64, %to: i64, %kind: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c33 = arith.constant 33 : i64
    %c126 = arith.constant 126 : i64
    %true = arith.constant true
    %r = scf.for %i = %from to %to step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %b = func.call @ldb(%buf, %i) : (!llvm.ptr, i64) -> i64
      %t = func.call @is_tchar(%b) : (i64) -> i1
      %v0 = arith.cmpi uge, %b, %c33 : i64
      %v1 = arith.cmpi ule, %b, %c126 : i64
      %v = arith.andi %v0, %v1 : i1
      %f = func.call @is_fchar(%b) : (i64) -> i1
      %h = func.call @is_hostc(%b) : (i64) -> i1
      %k0 = arith.cmpi eq, %kind, %c1 : i64
      %k1 = arith.cmpi eq, %kind, %c2 : i64
      %c0k = arith.constant 0 : i64
      %kt = arith.cmpi eq, %kind, %c0k : i64
      %s2 = arith.select %k1, %f, %h : i1
      %s1 = arith.select %k0, %v, %s2 : i1
      %s0 = arith.select %kt, %t, %s1 : i1
      %ok1 = arith.andi %ok, %s0 : i1
      scf.yield %ok1 : i1
    }
    return %r : i1
  }
  // buf[from, to) without leading and trailing OWS.
  func.func private @trim(%buf: !llvm.ptr, %from: i64, %to: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %a = scf.while (%i = %from) : (i64) -> i64 {
      %in = arith.cmpi ult, %i, %to : i64
      %w = scf.if %in -> (i1) {
        %b = func.call @ldb(%buf, %i) : (!llvm.ptr, i64) -> i64
        %o = func.call @is_ows(%b) : (i64) -> i1
        scf.yield %o : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%w) %i : i64
    } do {
    ^bb0(%j: i64):
      %n = arith.addi %j, %c1 : i64
      scf.yield %n : i64
    }
    %z = scf.while (%e = %to) : (i64) -> i64 {
      %in = arith.cmpi ugt, %e, %a : i64
      %w = scf.if %in -> (i1) {
        %pe = arith.subi %e, %c1 : i64
        %b = func.call @ldb(%buf, %pe) : (!llvm.ptr, i64) -> i64
        %o = func.call @is_ows(%b) : (i64) -> i1
        scf.yield %o : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%w) %e : i64
    } do {
    ^bb0(%e0: i64):
      %n = arith.subi %e0, %c1 : i64
      scf.yield %n : i64
    }
    return %a, %z : i64, i64
  }
  // Next comma-separated list element of v[pos, vlen): (next position,
  // element offset, element length) with OWS trimmed.
  func.func private @elem(%v: !llvm.ptr, %vlen: i64, %pos: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %comma = arith.constant 44 : i64
    %end = func.call @find(%v, %pos, %vlen, %comma) : (!llvm.ptr, i64, i64, i64) -> i64
    %t:2 = func.call @trim(%v, %pos, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %next = arith.addi %end, %c1 : i64
    %l = arith.subi %t#1, %t#0 : i64
    return %next, %t#0, %l : i64, i64, i64
  }

  func.func @http_ieq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %x = func.call @ldb(%a, %i) : (!llvm.ptr, i64) -> i64
      %y = func.call @ldb(%b, %i) : (!llvm.ptr, i64) -> i64
      %lx = func.call @lower(%x) : (i64) -> i64
      %ly = func.call @lower(%y) : (i64) -> i64
      %eq = arith.cmpi eq, %lx, %ly : i64
      %ok1 = arith.andi %ok, %eq : i1
      scf.yield %ok1 : i1
    }
    return %r : i1
  }

  // n == len(s) and s matches case-insensitively.
  func.func private @is(%p: !llvm.ptr, %n: i64, %s: !llvm.ptr, %slen: i64) -> i1 {
    %same = arith.cmpi eq, %n, %slen : i64
    %r = scf.if %same -> (i1) {
      %e = func.call @http_ieq(%p, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @http_token_in_list(%v: !llvm.ptr, %vlen: i64, %tok: !llvm.ptr, %tlen: i64) -> i1 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %s:2 = scf.while (%p = %c0, %found = %false) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi ult, %p, %vlen : i64
      %t = arith.constant true
      %nf = arith.xori %found, %t : i1
      %go = arith.andi %more, %nf : i1
      scf.condition(%go) %p, %found : i64, i1
    } do {
    ^bb0(%p0: i64, %f0: i1):
      %e:3 = func.call @elem(%v, %vlen, %p0) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
      %ep = llvm.getelementptr %v[%e#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = func.call @is(%ep, %e#2, %tok, %tlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      scf.yield %e#0, %m : i64, i1
    }
    return %s#1 : i1
  }

  // Unsigned decimal 1*DIGIT, -1 when empty, not digits or above 2^63 - 1.
  func.func private @parse_dec(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c9 = arith.constant 9 : i64
    %cm1 = arith.constant -1 : i64
    %lim = arith.constant 922337203685477580 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %init = arith.select %empty, %cm1, %c0 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%v = %init) -> (i64) : i64 {
      %b = func.call @ldb(%p, %i) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %b, %c48 : i64
      %isd = arith.cmpi ule, %d, %c9 : i64
      %ok = arith.cmpi sge, %v, %c0 : i64
      %small = arith.cmpi ule, %v, %lim : i64
      %m = arith.muli %v, %c10 : i64
      %s = arith.addi %m, %d : i64
      %nowrap = arith.cmpi sge, %s, %c0 : i64
      %g0 = arith.andi %isd, %ok : i1
      %g1 = arith.andi %g0, %small : i1
      %g2 = arith.andi %g1, %nowrap : i1
      %nv = arith.select %g2, %s, %cm1 : i64
      scf.yield %nv : i64
    }
    return %r : i64
  }

  //===-- head scanning (section 2.2 line framing and limits) ------------===//

  // Advances the scan over buf[pos, len): 0 when the head is incomplete,
  // the head length when its empty line was found, or -status.
  func.func private @scan(%m: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %lf = arith.constant 10 : i64
    %cr = arith.constant 13 : i64
    %lim_line = arith.constant 8192 : i64
    %lim_head = arith.constant 16384 : i64
    %lim_n = arith.constant 64 : i64
    %e400 = arith.constant -400 : i64
    %e414 = arith.constant -414 : i64
    %e431 = arith.constant -431 : i64
    %isresp = layout.load %m, @http_msg::@is_response : !llvm.ptr -> i64
    %resp = arith.cmpi ne, %isresp, %c0 : i64
    %eline = arith.select %resp, %e400, %e414 : i64
    %pos0 = layout.load %m, @http_msg::@scan_pos : !llvm.ptr -> i64
    %ls0 = layout.load %m, @http_msg::@line_start : !llvm.ptr -> i64
    %s0 = layout.load %m, @http_msg::@sl_start : !llvm.ptr -> i64
    %e0 = layout.load %m, @http_msg::@sl_lf : !llvm.ptr -> i64
    %n0 = layout.load %m, @http_msg::@nlines : !llvm.ptr -> i64
    cf.br ^loop(%pos0, %ls0, %s0, %e0, %n0 : i64, i64, i64, i64, i64)
  ^loop(%p: i64, %l: i64, %s: i64, %e: i64, %n: i64):
    %more = arith.cmpi ult, %p, %len : i64
    cf.cond_br %more, ^byte, ^save(%p, %l, %s, %e, %n, %c0 : i64, i64, i64, i64, i64, i64)
  ^byte:
    %b = func.call @ldb(%buf, %p) : (!llvm.ptr, i64) -> i64
    %islf = arith.cmpi eq, %b, %lf : i64
    cf.cond_br %islf, ^lf, ^limit(%p, %l, %s, %e, %n : i64, i64, i64, i64, i64)
  ^lf:
    %haschar = arith.cmpi ugt, %p, %l : i64
    %pm1 = arith.subi %p, %c1 : i64
    cf.cond_br %haschar, ^crchk, ^save(%p, %l, %s, %e, %n, %e400 : i64, i64, i64, i64, i64, i64)
  ^crchk:
    %pb = func.call @ldb(%buf, %pm1) : (!llvm.ptr, i64) -> i64
    %iscr = arith.cmpi eq, %pb, %cr : i64
    cf.cond_br %iscr, ^line, ^save(%p, %l, %s, %e, %n, %e400 : i64, i64, i64, i64, i64, i64)
  ^line:
    %p1 = arith.addi %p, %c1 : i64
    %ll = arith.subi %p1, %l : i64
    %c2 = arith.constant 2 : i64
    %empty = arith.cmpi eq, %ll, %c2 : i64
    %nosl = arith.cmpi slt, %e, %c0 : i64
    cf.cond_br %nosl, ^startline, ^fieldline
  ^startline:
    %sllong = arith.cmpi ugt, %p1, %lim_line : i64
    cf.cond_br %empty, ^limit(%p, %p1, %p1, %e, %n : i64, i64, i64, i64, i64), ^slcheck
  ^slcheck:
    cf.cond_br %sllong, ^save(%p, %l, %s, %e, %n, %eline : i64, i64, i64, i64, i64, i64), ^limit(%p, %p1, %s, %p, %n : i64, i64, i64, i64, i64)
  ^fieldline:
    cf.cond_br %empty, ^done(%p1, %s, %e, %n : i64, i64, i64, i64), ^count
  ^count:
    %n1 = arith.addi %n, %c1 : i64
    %over = arith.cmpi ugt, %n1, %lim_n : i64
    cf.cond_br %over, ^save(%p, %l, %s, %e, %n, %e431 : i64, i64, i64, i64, i64, i64), ^limit(%p, %p1, %s, %e, %n1 : i64, i64, i64, i64, i64)
  ^limit(%lp: i64, %ll2: i64, %ls: i64, %le: i64, %ln: i64):
    %lp1 = arith.addi %lp, %c1 : i64
    %innosl = arith.cmpi slt, %le, %c0 : i64
    %longline = arith.cmpi ugt, %lp1, %lim_line : i64
    %bad1 = arith.andi %innosl, %longline : i1
    %hdrbytes = arith.subi %lp, %le : i64
    %longhead = arith.cmpi sgt, %hdrbytes, %lim_head : i64
    %insl = arith.cmpi sge, %le, %c0 : i64
    %bad2 = arith.andi %insl, %longhead : i1
    cf.cond_br %bad1, ^save(%lp, %ll2, %ls, %le, %ln, %eline : i64, i64, i64, i64, i64, i64), ^limit2
  ^limit2:
    cf.cond_br %bad2, ^save(%lp, %ll2, %ls, %le, %ln, %e431 : i64, i64, i64, i64, i64, i64), ^loop(%lp1, %ll2, %ls, %le, %ln : i64, i64, i64, i64, i64)
  ^done(%h: i64, %ds: i64, %de: i64, %dn: i64):
    %hb = arith.subi %h, %de : i64
    %hb1 = arith.subi %hb, %c1 : i64
    %toolong = arith.cmpi sgt, %hb1, %lim_head : i64
    %res = arith.select %toolong, %e431, %h : i64
    cf.br ^save(%h, %h, %ds, %de, %dn, %res : i64, i64, i64, i64, i64, i64)
  ^save(%sp: i64, %sl: i64, %ss: i64, %se: i64, %sn: i64, %sr: i64):
    layout.store %sp, %m, @http_msg::@scan_pos : i64, !llvm.ptr
    layout.store %sl, %m, @http_msg::@line_start : i64, !llvm.ptr
    layout.store %ss, %m, @http_msg::@sl_start : i64, !llvm.ptr
    layout.store %se, %m, @http_msg::@sl_lf : i64, !llvm.ptr
    layout.store %sn, %m, @http_msg::@nlines : i64, !llvm.ptr
    return %sr : i64
  }

  //===-- start line ----------------------------------------------------===//

  // HTTP-version at buf[at, at + 8): minor (0 or 1), -400 or -505.
  func.func private @parse_version(%buf: !llvm.ptr, %at: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c48 = arith.constant 48 : i64
    %dot = arith.constant 46 : i64
    %z = arith.constant 0 : i32
    %e400 = arith.constant -400 : i64
    %e505 = arith.constant -505 : i64
    %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h = llvm.mlir.addressof @s_http : !llvm.ptr
    %cmp = llvm.call @memcmp(%p, %h, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %nameok = arith.cmpi eq, %cmp, %z : i32
    %i5 = arith.addi %at, %c5 : i64
    %i6 = arith.addi %at, %c6 : i64
    %i7 = arith.addi %at, %c7 : i64
    %b5 = func.call @ldb(%buf, %i5) : (!llvm.ptr, i64) -> i64
    %b6 = func.call @ldb(%buf, %i6) : (!llvm.ptr, i64) -> i64
    %b7 = func.call @ldb(%buf, %i7) : (!llvm.ptr, i64) -> i64
    %d1 = arith.subi %b5, %c48 : i64
    %d2 = arith.subi %b7, %c48 : i64
    %ok1 = arith.cmpi ule, %d1, %c9 : i64
    %ok2 = arith.cmpi ule, %d2, %c9 : i64
    %okd = arith.cmpi eq, %b6, %dot : i64
    %a0 = arith.andi %nameok, %ok1 : i1
    %a1 = arith.andi %a0, %ok2 : i1
    %syntax = arith.andi %a1, %okd : i1
    %major1 = arith.cmpi eq, %d1, %c1 : i64
    %minor1 = arith.cmpi ne, %d2, %c0 : i64
    %mi = arith.extui %minor1 : i1 to i64
    %v = arith.select %major1, %mi, %e505 : i64
    %r = arith.select %syntax, %v, %e400 : i64
    return %r : i64
  }

  func.func @http_method_code(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %z = arith.constant 0 : i32
    %tab = llvm.mlir.addressof @method_tab : !llvm.ptr
    %names = llvm.mlir.addressof @s_methods : !llvm.ptr
    %r = scf.for %i = %c0 to %c9 step %c1 iter_args(%code = %c0) -> (i64) : i64 {
      %j = arith.muli %i, %c2 : i64
      %j1 = arith.addi %j, %c1 : i64
      %op = llvm.getelementptr %tab[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %lp = llvm.getelementptr %tab[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %off = llvm.load %op : !llvm.ptr -> i64
      %l = llvm.load %lp : !llvm.ptr -> i64
      %same = arith.cmpi eq, %l, %n : i64
      %hit = scf.if %same -> (i1) {
        %np = llvm.getelementptr %names[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = llvm.call @memcmp(%p, %np, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %c, %z : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %i1 = arith.addi %i, %c1 : i64
      %nc = arith.select %hit, %i1, %code : i64
      scf.yield %nc : i64
    }
    return %r : i64
  }

  // request-line in buf[s, le) (le = the CR).
  func.func private @parse_reqline(%m: !llvm.ptr, %buf: !llvm.ptr, %s: i64, %le: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %sp = arith.constant 32 : i64
    %e400 = arith.constant -400 : i64
    %sp1 = func.call @find(%buf, %s, %le, %sp) : (!llvm.ptr, i64, i64, i64) -> i64
    %m0 = arith.cmpi eq, %sp1, %s : i64
    %m1 = arith.cmpi eq, %sp1, %le : i64
    %mbad = arith.ori %m0, %m1 : i1
    cf.cond_br %mbad, ^bad, ^method
  ^method:
    %mok = func.call @all(%buf, %s, %sp1, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %t0 = arith.addi %sp1, %c1 : i64
    %sp2 = func.call @find(%buf, %t0, %le, %sp) : (!llvm.ptr, i64, i64, i64) -> i64
    %te = arith.cmpi eq, %sp2, %t0 : i64
    %tn = arith.cmpi eq, %sp2, %le : i64
    %tbad = arith.ori %te, %tn : i1
    %true = arith.constant true
    %tgood = arith.xori %tbad, %true : i1
    %okt = arith.andi %mok, %tgood : i1
    cf.cond_br %okt, ^target, ^bad
  ^target:
    %tok = func.call @all(%buf, %t0, %sp2, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
    %v0 = arith.addi %sp2, %c1 : i64
    %vl = arith.subi %le, %v0 : i64
    %vl8 = arith.cmpi eq, %vl, %c8 : i64
    %vok = arith.andi %tok, %vl8 : i1
    cf.cond_br %vok, ^version, ^bad
  ^version:
    %minor = func.call @parse_version(%buf, %v0) : (!llvm.ptr, i64) -> i64
    %verr = arith.cmpi slt, %minor, %c0 : i64
    cf.cond_br %verr, ^ret(%minor : i64), ^store
  ^store:
    %mp = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mlen = arith.subi %sp1, %s : i64
    %code = func.call @http_method_code(%mp, %mlen) : (!llvm.ptr, i64) -> i64
    %tlen = arith.subi %sp2, %t0 : i64
    layout.store %code, %m, @http_msg::@code : i64, !llvm.ptr
    layout.store %minor, %m, @http_msg::@minor : i64, !llvm.ptr
    layout.store %t0, %m, @http_msg::@target_off : i64, !llvm.ptr
    layout.store %tlen, %m, @http_msg::@target_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^bad:
    cf.br ^ret(%e400 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // status-line in buf[s, le).
  func.func private @parse_statusline(%m: !llvm.ptr, %buf: !llvm.ptr, %s: i64, %le: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c48 = arith.constant 48 : i64
    %c100 = arith.constant 100 : i64
    %sp = arith.constant 32 : i64
    %e400 = arith.constant -400 : i64
    %n = arith.subi %le, %s : i64
    %short = arith.cmpi slt, %n, %c12 : i64
    cf.cond_br %short, ^bad, ^ver
  ^ver:
    %minor = func.call @parse_version(%buf, %s) : (!llvm.ptr, i64) -> i64
    %verr = arith.cmpi slt, %minor, %c0 : i64
    %i8 = arith.addi %s, %c8 : i64
    %b8 = func.call @ldb(%buf, %i8) : (!llvm.ptr, i64) -> i64
    %nsp = arith.cmpi ne, %b8, %sp : i64
    %vbad = arith.ori %verr, %nsp : i1
    cf.cond_br %vbad, ^bad, ^code
  ^code:
    %i9 = arith.addi %s, %c9 : i64
    %i10 = arith.addi %s, %c10 : i64
    %i11 = arith.addi %s, %c11 : i64
    %b9 = func.call @ldb(%buf, %i9) : (!llvm.ptr, i64) -> i64
    %b10 = func.call @ldb(%buf, %i10) : (!llvm.ptr, i64) -> i64
    %b11 = func.call @ldb(%buf, %i11) : (!llvm.ptr, i64) -> i64
    %d0 = arith.subi %b9, %c48 : i64
    %d1 = arith.subi %b10, %c48 : i64
    %d2 = arith.subi %b11, %c48 : i64
    %d0ok0 = arith.cmpi uge, %d0, %c1 : i64
    %d0ok1 = arith.cmpi ule, %d0, %c5 : i64
    %d1ok = arith.cmpi ule, %d1, %c9 : i64
    %d2ok = arith.cmpi ule, %d2, %c9 : i64
    %k0 = arith.andi %d0ok0, %d0ok1 : i1
    %k1 = arith.andi %k0, %d1ok : i1
    %kok = arith.andi %k1, %d2ok : i1
    %h = arith.muli %d0, %c100 : i64
    %t = arith.muli %d1, %c10 : i64
    %ht = arith.addi %h, %t : i64
    %code = arith.addi %ht, %d2 : i64
    cf.cond_br %kok, ^reason, ^bad
  ^reason:
    %bare = arith.cmpi eq, %n, %c12 : i64
    cf.cond_br %bare, ^store(%code, %minor : i64, i64), ^reason2
  ^reason2:
    %i12 = arith.addi %s, %c12 : i64
    %b12 = func.call @ldb(%buf, %i12) : (!llvm.ptr, i64) -> i64
    %rsp = arith.cmpi eq, %b12, %sp : i64
    %i13 = arith.addi %s, %c13 : i64
    %rok = func.call @all(%buf, %i13, %le, %c2) : (!llvm.ptr, i64, i64, i64) -> i1
    %rgood = arith.andi %rsp, %rok : i1
    cf.cond_br %rgood, ^store(%code, %minor : i64, i64), ^bad
  ^store(%sc: i64, %sm: i64):
    layout.store %sc, %m, @http_msg::@code : i64, !llvm.ptr
    layout.store %sm, %m, @http_msg::@minor : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %e400 : i64
  }

  //===-- field lines ---------------------------------------------------===//

  // Accumulator (@http_acc, 80 B): 0 have CL, 8 CL, 16 have TE, 24 TE final chunked,
  // 32 chunked seen, 40 other coding, 48 close, 56 keep-alive, 64 upgrade,
  // 72 Host lines.
  func.func private @field(%acc: !llvm.ptr, %buf: !llvm.ptr, %noff: i64, %nlen: i64, %voff: i64, %vlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c17 = arith.constant 17 : i64
    %e400 = arith.constant -400 : i64
    %name = llvm.getelementptr %buf[%noff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %val = llvm.getelementptr %buf[%voff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %scl = llvm.mlir.addressof @s_content_length : !llvm.ptr
    %ste = llvm.mlir.addressof @s_transfer_encoding : !llvm.ptr
    %scn = llvm.mlir.addressof @s_connection : !llvm.ptr
    %sho = llvm.mlir.addressof @s_host : !llvm.ptr
    %iscl = func.call @is(%name, %nlen, %scl, %c14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %iscl, ^cl, ^n1
  ^cl:
    %d = func.call @parse_dec(%val, %vlen) : (!llvm.ptr, i64) -> i64
    %dbad = arith.cmpi slt, %d, %c0 : i64
    %had = layout.load %acc, @http_acc::@have_cl : !llvm.ptr -> i64
    %old = layout.load %acc, @http_acc::@cl : !llvm.ptr -> i64
    %hadcl = arith.cmpi ne, %had, %c0 : i64
    %differ = arith.cmpi ne, %old, %d : i64
    %conflict = arith.andi %hadcl, %differ : i1
    %clbad = arith.ori %dbad, %conflict : i1
    cf.cond_br %clbad, ^bad, ^clset
  ^clset:
    layout.store %c1, %acc, @http_acc::@have_cl : i64, !llvm.ptr
    layout.store %d, %acc, @http_acc::@cl : i64, !llvm.ptr
    cf.br ^ok
  ^n1:
    %iste = func.call @is(%name, %nlen, %ste, %c17) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %iste, ^te, ^n2
  ^te:
    layout.store %c1, %acc, @http_acc::@have_te : i64, !llvm.ptr
    cf.br ^teloop(%c0 : i64)
  ^teloop(%tp: i64):
    %temore = arith.cmpi ult, %tp, %vlen : i64
    cf.cond_br %temore, ^teel, ^ok
  ^teel:
    %te:3 = func.call @elem(%val, %vlen, %tp) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %teempty = arith.cmpi eq, %te#2, %c0 : i64
    cf.cond_br %teempty, ^teloop(%te#0 : i64), ^tecoding
  ^tecoding:
    %tep = llvm.getelementptr %val[%te#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sch = llvm.mlir.addressof @s_chunked : !llvm.ptr
    %isch = func.call @is(%tep, %te#2, %sch, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %isch, ^tech, ^teother
  ^tech:
    %seen = layout.load %acc, @http_acc::@chunked_seen : !llvm.ptr -> i64
    %dup = arith.cmpi ne, %seen, %c0 : i64
    cf.cond_br %dup, ^bad, ^tech2
  ^tech2:
    layout.store %c1, %acc, @http_acc::@chunked_seen : i64, !llvm.ptr
    layout.store %c1, %acc, @http_acc::@te_chunked : i64, !llvm.ptr
    cf.br ^teloop(%te#0 : i64)
  ^teother:
    layout.store %c1, %acc, @http_acc::@te_other : i64, !llvm.ptr
    layout.store %c0, %acc, @http_acc::@te_chunked : i64, !llvm.ptr
    cf.br ^teloop(%te#0 : i64)
  ^n2:
    %iscn = func.call @is(%name, %nlen, %scn, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %iscn, ^conn, ^n3
  ^conn:
    %sclose = llvm.mlir.addressof @s_close : !llvm.ptr
    %ska = llvm.mlir.addressof @s_keep_alive : !llvm.ptr
    %sup = llvm.mlir.addressof @s_upgrade : !llvm.ptr
    %hclose = func.call @http_token_in_list(%val, %vlen, %sclose, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %hka = func.call @http_token_in_list(%val, %vlen, %ska, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %c7u = arith.constant 7 : i64
    %hup = func.call @http_token_in_list(%val, %vlen, %sup, %c7u) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %oclose = layout.load %acc, @http_acc::@close : !llvm.ptr -> i64
    %oka = layout.load %acc, @http_acc::@keep_alive : !llvm.ptr -> i64
    %oup = layout.load %acc, @http_acc::@upgrade : !llvm.ptr -> i64
    %xclose = arith.extui %hclose : i1 to i64
    %xka = arith.extui %hka : i1 to i64
    %xup = arith.extui %hup : i1 to i64
    %nclose = arith.ori %oclose, %xclose : i64
    %nka = arith.ori %oka, %xka : i64
    %nup = arith.ori %oup, %xup : i64
    layout.store %nclose, %acc, @http_acc::@close : i64, !llvm.ptr
    layout.store %nka, %acc, @http_acc::@keep_alive : i64, !llvm.ptr
    layout.store %nup, %acc, @http_acc::@upgrade : i64, !llvm.ptr
    cf.br ^ok
  ^n3:
    %isho = func.call @is(%name, %nlen, %sho, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %isho, ^host, ^ok
  ^host:
    %hc = layout.load %acc, @http_acc::@hosts : !llvm.ptr -> i64
    %hc1 = arith.addi %hc, %c1 : i64
    layout.store %hc1, %acc, @http_acc::@hosts : i64, !llvm.ptr
    %hend = arith.addi %voff, %vlen : i64
    %hok = func.call @all(%buf, %voff, %hend, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    cf.cond_br %hok, ^ok, ^bad
  ^ok:
    return %c0 : i64
  ^bad:
    return %e400 : i64
  }

  // Field lines from buf[from] to the empty line at hl - 2.
  func.func private @parse_fields(%m: !llvm.ptr, %acc: !llvm.ptr, %buf: !llvm.ptr, %from: i64, %hl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %lf = arith.constant 10 : i64
    %colon = arith.constant 58 : i64
    %e400 = arith.constant -400 : i64
    %last = arith.subi %hl, %c2 : i64
    cf.br ^line(%from, %c0 : i64, i64)
  ^line(%ls: i64, %i: i64):
    %end = arith.cmpi uge, %ls, %last : i64
    cf.cond_br %end, ^done(%i : i64), ^parse
  ^parse:
    %lfp = func.call @find(%buf, %ls, %hl, %lf) : (!llvm.ptr, i64, i64, i64) -> i64
    %ce = arith.subi %lfp, %c1 : i64
    %b0 = func.call @ldb(%buf, %ls) : (!llvm.ptr, i64) -> i64
    %fold = func.call @is_ows(%b0) : (i64) -> i1
    %cp = func.call @find(%buf, %ls, %ce, %colon) : (!llvm.ptr, i64, i64, i64) -> i64
    %nocolon = arith.cmpi eq, %cp, %ce : i64
    %noname = arith.cmpi eq, %cp, %ls : i64
    %nameok = func.call @all(%buf, %ls, %cp, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %b1 = arith.ori %fold, %nocolon : i1
    %b2 = arith.ori %b1, %noname : i1
    %t = arith.constant true
    %nbad = arith.xori %nameok, %t : i1
    %b3 = arith.ori %b2, %nbad : i1
    cf.cond_br %b3, ^bad, ^value
  ^value:
    %v0 = arith.addi %cp, %c1 : i64
    %vt:2 = func.call @trim(%buf, %v0, %ce) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %c2k = arith.constant 2 : i64
    %vok = func.call @all(%buf, %vt#0, %vt#1, %c2k) : (!llvm.ptr, i64, i64, i64) -> i1
    cf.cond_br %vok, ^store, ^bad
  ^store:
    %nlen = arith.subi %cp, %ls : i64
    %vlen = arith.subi %vt#1, %vt#0 : i64
    %fe = layout.addr %m, @http_msg::@fields[%i] : !llvm.ptr
    layout.store %ls, %fe, @http_field::@name_off : i64, !llvm.ptr
    layout.store %nlen, %fe, @http_field::@name_len : i64, !llvm.ptr
    layout.store %vt#0, %fe, @http_field::@val_off : i64, !llvm.ptr
    layout.store %vlen, %fe, @http_field::@val_len : i64, !llvm.ptr
    %fr = func.call @field(%acc, %buf, %ls, %nlen, %vt#0, %vlen) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ferr = arith.cmpi slt, %fr, %c0 : i64
    %nls = arith.addi %lfp, %c1 : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %ferr, ^ret(%fr : i64), ^line(%nls, %i1 : i64, i64)
  ^done(%cnt: i64):
    layout.store %cnt, %m, @http_msg::@nfields : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^bad:
    cf.br ^ret(%e400 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Framing and persistence from the accumulated fields (sections 6.1,
  // 6.3, 9.3).
  func.func private @finish(%m: !llvm.ptr, %acc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c200 = arith.constant 200 : i64
    %c204 = arith.constant 204 : i64
    %c304 = arith.constant 304 : i64
    %e400 = arith.constant -400 : i64
    %e501 = arith.constant -501 : i64
    %isresp = layout.load %m, @http_msg::@is_response : !llvm.ptr -> i64
    %code = layout.load %m, @http_msg::@code : !llvm.ptr -> i64
    %minor = layout.load %m, @http_msg::@minor : !llvm.ptr -> i64
    %hcl = layout.load %acc, @http_acc::@have_cl : !llvm.ptr -> i64
    %cl = layout.load %acc, @http_acc::@cl : !llvm.ptr -> i64
    %hte = layout.load %acc, @http_acc::@have_te : !llvm.ptr -> i64
    %tech = layout.load %acc, @http_acc::@te_chunked : !llvm.ptr -> i64
    %teo = layout.load %acc, @http_acc::@te_other : !llvm.ptr -> i64
    %close = layout.load %acc, @http_acc::@close : !llvm.ptr -> i64
    %ka = layout.load %acc, @http_acc::@keep_alive : !llvm.ptr -> i64
    %up = layout.load %acc, @http_acc::@upgrade : !llvm.ptr -> i64
    %hosts = layout.load %acc, @http_acc::@hosts : !llvm.ptr -> i64
    %has_te = arith.cmpi ne, %hte, %c0 : i64
    %has_cl = arith.cmpi ne, %hcl, %c0 : i64
    %te_ch = arith.cmpi ne, %tech, %c0 : i64
    %te_other = arith.cmpi ne, %teo, %c0 : i64
    %both = arith.andi %has_te, %has_cl : i1
    %clpos = arith.cmpi sgt, %cl, %c0 : i64
    %clmode = arith.extui %clpos : i1 to i64
    %resp = arith.cmpi ne, %isresp, %c0 : i64
    %v10 = arith.cmpi eq, %minor, %c0 : i64
    cf.cond_br %both, ^bad, ^kind
  ^kind:
    cf.cond_br %resp, ^response, ^request
  ^request:
    %h1 = arith.cmpi ne, %hosts, %c1 : i64
    %h0 = arith.cmpi ugt, %hosts, %c1 : i64
    %hbad = arith.select %v10, %h0, %h1 : i1
    cf.cond_br %hbad, ^bad, ^reqte
  ^reqte:
    cf.cond_br %has_te, ^reqchunk, ^reqcl
  ^reqchunk:
    %t = arith.constant true
    %notch = arith.xori %te_ch, %t : i1
    %tebad = arith.ori %v10, %notch : i1
    cf.cond_br %tebad, ^bad, ^reqchunk2
  ^reqchunk2:
    cf.cond_br %te_other, ^unsupported, ^framing(%c2 : i64)
  ^reqcl:
    cf.br ^framing(%clmode : i64)
  ^response:
    %lt200 = arith.cmpi ult, %code, %c200 : i64
    %is204 = arith.cmpi eq, %code, %c204 : i64
    %is304 = arith.cmpi eq, %code, %c304 : i64
    %nb0 = arith.ori %lt200, %is204 : i1
    %nobody = arith.ori %nb0, %is304 : i1
    cf.cond_br %nobody, ^framing(%c0 : i64), ^respte
  ^respte:
    cf.cond_br %has_te, ^respchunk, ^respcl
  ^respchunk:
    cf.cond_br %te_other, ^unsupported, ^respchunk2
  ^respchunk2:
    cf.cond_br %te_ch, ^framing(%c2 : i64), ^bad
  ^respcl:
    %rmode = arith.select %has_cl, %clmode, %c3 : i64
    cf.br ^framing(%rmode : i64)
  ^framing(%mode: i64):
    %closing = arith.cmpi ne, %close, %c0 : i64
    %kaset = arith.cmpi ne, %ka, %c0 : i64
    %t2 = arith.constant true
    %open = arith.xori %closing, %t2 : i1
    %p10 = arith.andi %open, %kaset : i1
    %persist0 = arith.select %v10, %p10, %open : i1
    %eof = arith.cmpi eq, %mode, %c3 : i64
    %noeof = arith.xori %eof, %t2 : i1
    %persist = arith.andi %persist0, %noeof : i1
    %pv = arith.extui %persist : i1 to i64
    %clv = arith.select %has_cl, %cl, %c0 : i64
    layout.store %mode, %m, @http_msg::@body_mode : i64, !llvm.ptr
    layout.store %clv, %m, @http_msg::@content_len : i64, !llvm.ptr
    layout.store %pv, %m, @http_msg::@keep_alive : i64, !llvm.ptr
    layout.store %up, %m, @http_msg::@upgrade : i64, !llvm.ptr
    return %c0 : i64
  ^unsupported:
    return %e501 : i64
  ^bad:
    return %e400 : i64
  }

  //===-- message API ---------------------------------------------------===//

  func.func @http_msg_init(%m: !llvm.ptr, %is_response: i64) {
    %head = layout.offset @http_msg::@fields
    %cm1 = arith.constant -1 : i64
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%m, %z, %head) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    layout.store %is_response, %m, @http_msg::@is_response : i64, !llvm.ptr
    layout.store %cm1, %m, @http_msg::@sl_lf : i64, !llvm.ptr
    return
  }

  func.func @http_msg_parse(%m: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %z = arith.constant 0 : i8
    %err = layout.load %m, @http_msg::@error : !llvm.ptr -> i64
    %hl0 = layout.load %m, @http_msg::@head_len : !llvm.ptr -> i64
    %failed = arith.cmpi ne, %err, %c0 : i64
    cf.cond_br %failed, ^ret(%err : i64), ^parsed
  ^parsed:
    %have = arith.cmpi sgt, %hl0, %c0 : i64
    cf.cond_br %have, ^ret(%hl0 : i64), ^scan
  ^scan:
    %r = func.call @scan(%m, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %zero = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %neg, ^fail(%r : i64), ^more
  ^more:
    cf.cond_br %zero, ^ret(%c0 : i64), ^head
  ^head:
    %s = layout.load %m, @http_msg::@sl_start : !llvm.ptr -> i64
    %e = layout.load %m, @http_msg::@sl_lf : !llvm.ptr -> i64
    %le = arith.subi %e, %c1 : i64
    %isresp = layout.load %m, @http_msg::@is_response : !llvm.ptr -> i64
    %resp = arith.cmpi ne, %isresp, %c0 : i64
    %sr = scf.if %resp -> (i64) {
      %x = func.call @parse_statusline(%m, %buf, %s, %le) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @parse_reqline(%m, %buf, %s, %le) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    %slbad = arith.cmpi slt, %sr, %c0 : i64
    cf.cond_br %slbad, ^fail(%sr : i64), ^fields
  ^fields:
    %accsz = layout.size @http_acc
    %acc = llvm.alloca %accsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%acc, %z, %accsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %from = arith.addi %e, %c1 : i64
    %fr = func.call @parse_fields(%m, %acc, %buf, %from, %r) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fbad = arith.cmpi slt, %fr, %c0 : i64
    cf.cond_br %fbad, ^fail(%fr : i64), ^sem
  ^sem:
    %fin = func.call @finish(%m, %acc) : (!llvm.ptr, !llvm.ptr) -> i64
    %finbad = arith.cmpi slt, %fin, %c0 : i64
    cf.cond_br %finbad, ^fail(%fin : i64), ^ok
  ^ok:
    layout.store %r, %m, @http_msg::@head_len : i64, !llvm.ptr
    cf.br ^ret(%r : i64)
  ^fail(%f: i64):
    layout.store %f, %m, @http_msg::@error : i64, !llvm.ptr
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @http_msg_field(%m: !llvm.ptr, %k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v0 = layout.load %m, @http_msg::@head_len : !llvm.ptr -> i64
      scf.yield %v0 : i64
    }
    case 1 {
      %v1 = layout.load %m, @http_msg::@code : !llvm.ptr -> i64
      scf.yield %v1 : i64
    }
    case 2 {
      %v2 = layout.load %m, @http_msg::@minor : !llvm.ptr -> i64
      scf.yield %v2 : i64
    }
    case 3 {
      %v3 = layout.load %m, @http_msg::@body_mode : !llvm.ptr -> i64
      scf.yield %v3 : i64
    }
    case 4 {
      %v4 = layout.load %m, @http_msg::@content_len : !llvm.ptr -> i64
      scf.yield %v4 : i64
    }
    case 5 {
      %v5 = layout.load %m, @http_msg::@keep_alive : !llvm.ptr -> i64
      scf.yield %v5 : i64
    }
    case 6 {
      %v6 = layout.load %m, @http_msg::@upgrade : !llvm.ptr -> i64
      scf.yield %v6 : i64
    }
    case 7 {
      %v7 = layout.load %m, @http_msg::@nfields : !llvm.ptr -> i64
      scf.yield %v7 : i64
    }
    case 8 {
      %v8 = layout.load %m, @http_msg::@target_off : !llvm.ptr -> i64
      scf.yield %v8 : i64
    }
    case 9 {
      %v9 = layout.load %m, @http_msg::@target_len : !llvm.ptr -> i64
      scf.yield %v9 : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @http_msg_header(%m: !llvm.ptr, %buf: !llvm.ptr, %name: !llvm.ptr, %nlen: i64, %vlen_out: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %m, @http_msg::@nfields : !llvm.ptr -> i64
    cf.br ^loop(%c0 : i64)
  ^loop(%i: i64):
    %more = arith.cmpi ult, %i, %n : i64
    cf.cond_br %more, ^check, ^none
  ^check:
    %fe = layout.addr %m, @http_msg::@fields[%i] : !llvm.ptr
    %no = layout.load %fe, @http_field::@name_off : !llvm.ptr -> i64
    %nl = layout.load %fe, @http_field::@name_len : !llvm.ptr -> i64
    %np = llvm.getelementptr %buf[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hit = func.call @is(%np, %nl, %name, %nlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %hit, ^found(%fe : !llvm.ptr), ^loop(%i1 : i64)
  ^found(%fv: !llvm.ptr):
    %vo = layout.load %fv, @http_field::@val_off : !llvm.ptr -> i64
    %vl = layout.load %fv, @http_field::@val_len : !llvm.ptr -> i64
    llvm.store %vl, %vlen_out : i64, !llvm.ptr
    %vp = llvm.getelementptr %buf[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %vp : !llvm.ptr
  ^none:
    %null = llvm.mlir.zero : !llvm.ptr
    return %null : !llvm.ptr
  }

  //===-- chunked transfer coding (section 7.1) -------------------------===//

  func.func @http_chunk_init(%st: !llvm.ptr) {
    %sz = layout.size @http_chunk
    %z = arith.constant 0 : i8
    %r = llvm.call @memset(%st, %z, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  func.func @http_chunk_done(%st: !llvm.ptr) -> i1 {
    %c10 = arith.constant 10 : i64
    %s = layout.load %st, @http_chunk::@state : !llvm.ptr -> i64
    %d = arith.cmpi eq, %s, %c10 : i64
    return %d : i1
  }

  // Hex digit value or -1.
  func.func private @hexval(%b: i64) -> i64 {
    %c9 = arith.constant 9 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c97 = arith.constant 97 : i64
    %cm1 = arith.constant -1 : i64
    %d = arith.subi %b, %c48 : i64
    %isd = arith.cmpi ule, %d, %c9 : i64
    %l = func.call @lower(%b) : (i64) -> i64
    %a = arith.subi %l, %c97 : i64
    %isa = arith.cmpi ule, %a, %c5 : i64
    %av = arith.addi %a, %c10 : i64
    %r0 = arith.select %isa, %av, %cm1 : i64
    %r = arith.select %isd, %d, %r0 : i64
    return %r : i64
  }

  // States: 0 size, 1 extension, 2 size LF, 3 data, 4 data CR, 5 data LF,
  // 6 trailer line start, 7 trailer line, 8 trailer LF, 9 final LF,
  // 10 done, 11 failed, 12 BWS between the size and ';'.
  func.func @http_chunk_decode(%st: !llvm.ptr, %in: !llvm.ptr, %inlen: i64, %out: !llvm.ptr, %outcap: i64, %used: !llvm.ptr) -> i64 {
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
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c59 = arith.constant 59 : i64
    %c127 = arith.constant 127 : i64
    %lf = arith.constant 10 : i64
    %cr = arith.constant 13 : i64
    %ht = arith.constant 9 : i64
    %semi = arith.constant 59 : i64
    %ext_max = arith.constant 4096 : i64
    %tr_max = arith.constant 16384 : i64
    %top = arith.constant 576460752303423488 : i64
    %e400 = arith.constant -400 : i64
    %s0 = layout.load %st, @http_chunk::@state : !llvm.ptr -> i64
    %z0 = layout.load %st, @http_chunk::@left : !llvm.ptr -> i64
    %d0 = layout.load %st, @http_chunk::@digits : !llvm.ptr -> i64
    %a0 = layout.load %st, @http_chunk::@aux : !llvm.ptr -> i64
    cf.br ^loop(%c0, %c0, %s0, %z0, %d0, %a0 : i64, i64, i64, i64, i64, i64)
  ^loop(%i: i64, %o: i64, %s: i64, %z: i64, %d: i64, %a: i64):
    %isdone = arith.cmpi eq, %s, %c10 : i64
    %isfail = arith.cmpi eq, %s, %c11 : i64
    %fin = arith.ori %isdone, %isfail : i1
    %noin = arith.cmpi uge, %i, %inlen : i64
    %stop = arith.ori %fin, %noin : i1
    cf.cond_br %stop, ^save(%i, %o, %s, %z, %d, %a : i64, i64, i64, i64, i64, i64), ^step
  ^step:
    %isdata = arith.cmpi eq, %s, %c3 : i64
    cf.cond_br %isdata, ^data, ^byte
  ^data:
    %avail = arith.subi %inlen, %i : i64
    %room = arith.subi %outcap, %o : i64
    %n0 = arith.minui %z, %avail : i64
    %n = arith.minui %n0, %room : i64
    %full = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %full, ^save(%i, %o, %s, %z, %d, %a : i64, i64, i64, i64, i64, i64), ^copy
  ^copy:
    %dst = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mv = llvm.call @memmove(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %in1 = arith.addi %i, %n : i64
    %on1 = arith.addi %o, %n : i64
    %zn = arith.subi %z, %n : i64
    %chunkend = arith.cmpi eq, %zn, %c0 : i64
    %sn = arith.select %chunkend, %c4, %c3 : i64
    cf.br ^loop(%in1, %on1, %sn, %zn, %d, %a : i64, i64, i64, i64, i64, i64)
  ^byte:
    %b = func.call @ldb(%in, %i) : (!llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %isct0 = arith.cmpi ult, %b, %c32 : i64
    %isntht = arith.cmpi ne, %b, %ht : i64
    %isct1 = arith.andi %isct0, %isntht : i1
    %isdel = arith.cmpi eq, %b, %c127 : i64
    %isctl = arith.ori %isct1, %isdel : i1
    %iscr = arith.cmpi eq, %b, %cr : i64
    %islf = arith.cmpi eq, %b, %lf : i64
    cf.switch %s : i64, [
      default: ^bad,
      0: ^size,
      1: ^ext,
      2: ^sizelf,
      4: ^datacr,
      5: ^datalf,
      6: ^trstart,
      7: ^trline,
      8: ^trlf,
      9: ^finallf,
      12: ^bws
    ]
  ^size:
    %hv = func.call @hexval(%b) : (i64) -> i64
    %ishex = arith.cmpi sge, %hv, %c0 : i64
    cf.cond_br %ishex, ^digit, ^sizeend
  ^digit:
    %big = arith.cmpi uge, %z, %top : i64
    %zs = arith.muli %z, %c16 : i64
    %zv = arith.addi %zs, %hv : i64
    %d1 = arith.addi %d, %c1 : i64
    cf.cond_br %big, ^bad, ^loop(%i1, %o, %c0, %zv, %d1, %a : i64, i64, i64, i64, i64, i64)
  ^sizeend:
    %nodig = arith.cmpi eq, %d, %c0 : i64
    cf.cond_br %nodig, ^bad, ^sizeend2
  ^sizeend2:
    // chunk-ext = *( BWS ";" BWS ext ) (RFC 9112 §7.1.1): after the size
    // only CR, ';' or BWS that a ';' then ends.
    %issemi = arith.cmpi eq, %b, %semi : i64
    %isows = func.call @is_ows(%b) : (i64) -> i1
    cf.cond_br %iscr, ^loop(%i1, %o, %c2, %z, %d, %c0 : i64, i64, i64, i64, i64, i64), ^sizeend3
  ^sizeend3:
    cf.cond_br %issemi, ^loop(%i1, %o, %c1, %z, %d, %c1 : i64, i64, i64, i64, i64, i64), ^sizeend4
  ^sizeend4:
    cf.cond_br %isows, ^loop(%i1, %o, %c12, %z, %d, %c1 : i64, i64, i64, i64, i64, i64), ^bad
  ^bws:
    %ba1 = arith.addi %a, %c1 : i64
    %bsemi = arith.cmpi eq, %b, %semi : i64
    %bows = func.call @is_ows(%b) : (i64) -> i1
    %bwsok = arith.ori %bsemi, %bows : i1
    %bwsgood = arith.cmpi ule, %ba1, %ext_max : i64
    %bwsgo = arith.andi %bwsok, %bwsgood : i1
    %bnext = arith.select %bsemi, %c1, %c12 : i64
    cf.cond_br %bwsgo, ^loop(%i1, %o, %bnext, %z, %d, %ba1 : i64, i64, i64, i64, i64, i64), ^bad
  ^ext:
    %a1 = arith.addi %a, %c1 : i64
    %extlong = arith.cmpi ugt, %a1, %ext_max : i64
    cf.cond_br %iscr, ^loop(%i1, %o, %c2, %z, %d, %a1 : i64, i64, i64, i64, i64, i64), ^ext2
  ^ext2:
    %extbad = arith.ori %isctl, %extlong : i1
    cf.cond_br %extbad, ^bad, ^loop(%i1, %o, %c1, %z, %d, %a1 : i64, i64, i64, i64, i64, i64)
  ^sizelf:
    %last = arith.cmpi eq, %z, %c0 : i64
    %next = arith.select %last, %c6, %c3 : i64
    cf.cond_br %islf, ^loop(%i1, %o, %next, %z, %d, %c0 : i64, i64, i64, i64, i64, i64), ^bad
  ^datacr:
    cf.cond_br %iscr, ^loop(%i1, %o, %c5, %z, %d, %a : i64, i64, i64, i64, i64, i64), ^bad
  ^datalf:
    cf.cond_br %islf, ^loop(%i1, %o, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64, i64), ^bad
  ^trstart:
    cf.cond_br %iscr, ^loop(%i1, %o, %c9, %z, %d, %a : i64, i64, i64, i64, i64, i64), ^trline
  ^trline:
    %ta1 = arith.addi %a, %c1 : i64
    %trlong = arith.cmpi ugt, %ta1, %tr_max : i64
    cf.cond_br %iscr, ^loop(%i1, %o, %c8, %z, %d, %ta1 : i64, i64, i64, i64, i64, i64), ^trline2
  ^trline2:
    %trbad = arith.ori %isctl, %trlong : i1
    cf.cond_br %trbad, ^bad, ^loop(%i1, %o, %c7, %z, %d, %ta1 : i64, i64, i64, i64, i64, i64)
  ^trlf:
    cf.cond_br %islf, ^loop(%i1, %o, %c6, %z, %d, %a : i64, i64, i64, i64, i64, i64), ^bad
  ^finallf:
    cf.cond_br %islf, ^loop(%i1, %o, %c10, %z, %d, %a : i64, i64, i64, i64, i64, i64), ^bad
  ^save(%si: i64, %so: i64, %ss: i64, %sz: i64, %sd: i64, %sa: i64):
    layout.store %ss, %st, @http_chunk::@state : i64, !llvm.ptr
    layout.store %sz, %st, @http_chunk::@left : i64, !llvm.ptr
    layout.store %sd, %st, @http_chunk::@digits : i64, !llvm.ptr
    layout.store %sa, %st, @http_chunk::@aux : i64, !llvm.ptr
    llvm.store %si, %used : i64, !llvm.ptr
    %failed = arith.cmpi eq, %ss, %c11 : i64
    %res = arith.select %failed, %e400, %so : i64
    return %res : i64
  ^bad:
    layout.store %c11, %st, @http_chunk::@state : i64, !llvm.ptr
    llvm.store %i, %used : i64, !llvm.ptr
    return %e400 : i64
  }

  //===-- response building ---------------------------------------------===//

  func.func @http_put(%out: !llvm.ptr, %cap: i64, %pos: i64, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enospc = arith.constant -28 : i64
    %neg = arith.cmpi slt, %pos, %c0 : i64
    %r = scf.if %neg -> (i64) {
      scf.yield %pos : i64
    } else {
      %end = arith.addi %pos, %n : i64
      %over = arith.cmpi ugt, %end, %cap : i64
      %rr = scf.if %over -> (i64) {
        scf.yield %enospc : i64
      } else {
        %d = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.call @memcpy(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %end : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @http_put_dec(%out: !llvm.ptr, %cap: i64, %pos: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c48 = arith.constant 48 : i64
    %tmp = llvm.alloca %c20 x i8 : (i64) -> !llvm.ptr
    // Digits right to left into tmp[k, 20).
    %r:2 = scf.while (%x = %v, %k = %c20) : (i64, i64) -> (i64, i64) {
      %k1 = arith.subi %k, %c1 : i64
      %q = arith.divui %x, %c10 : i64
      %rem = arith.remui %x, %c10 : i64
      %ch = arith.addi %rem, %c48 : i64
      func.call @stb(%tmp, %k1, %ch) : (!llvm.ptr, i64, i64) -> ()
      %more = arith.cmpi ne, %q, %c0 : i64
      scf.condition(%more) %q, %k1 : i64, i64
    } do {
    ^bb0(%q0: i64, %k0: i64):
      scf.yield %q0, %k0 : i64, i64
    }
    // The loop exits with %r#1 = index of the leading digit.
    %src = llvm.getelementptr %tmp[%r#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = arith.subi %c20, %r#1 : i64
    %p = func.call @http_put(%out, %cap, %pos, %src, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %p : i64
  }

  // "Allow: " and the names of the methods in mask (bit 1 << code), in
  // code order, comma-separated, then CRLF (RFC 9110 §10.2.1).
  func.func @http_put_allow(%out: !llvm.ptr, %cap: i64, %pos: i64, %mask: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %tab = llvm.mlir.addressof @method_tab : !llvm.ptr
    %names = llvm.mlir.addressof @s_methods : !llvm.ptr
    %al = llvm.mlir.addressof @s_allow : !llvm.ptr
    %cm = llvm.mlir.addressof @s_comma : !llvm.ptr
    %nl = llvm.mlir.addressof @s_crlf : !llvm.ptr
    %c7 = arith.constant 7 : i64
    %p0 = func.call @http_put(%out, %cap, %pos, %al, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %r:2 = scf.for %i = %c0 to %c9 step %c1 iter_args(%p = %p0, %first = %c1) -> (i64, i64) : i64 {
      %code = arith.addi %i, %c1 : i64
      %bit = arith.shli %c1, %code : i64
      %has0 = arith.andi %mask, %bit : i64
      %has = arith.cmpi ne, %has0, %c0 : i64
      %res:2 = scf.if %has -> (i64, i64) {
        %isfirst = arith.cmpi ne, %first, %c0 : i64
        %sep = arith.select %isfirst, %c0, %c2 : i64
        %p1 = func.call @http_put(%out, %cap, %p, %cm, %sep) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %j = arith.muli %i, %c2 : i64
        %j1 = arith.addi %j, %c1 : i64
        %op = llvm.getelementptr %tab[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %lp = llvm.getelementptr %tab[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %off = llvm.load %op : !llvm.ptr -> i64
        %l = llvm.load %lp : !llvm.ptr -> i64
        %np = llvm.getelementptr %names[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p2 = func.call @http_put(%out, %cap, %p1, %np, %l) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %p2, %c0 : i64, i64
      } else {
        scf.yield %p, %first : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    %end = func.call @http_put(%out, %cap, %r#0, %nl, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %end : i64
  }

  // "Sun, 06 Nov 1994 08:49:37 GMT" (RFC 9110 §5.6.7 IMF-fixdate) of
  // unix_s >= 0 through lib/time (tz_utc, tz_local, time_fmt); unix_s
  // comes from the wall clock, far inside tz_local's range, and the text
  // fits the buffer, so neither fails.
  func.func @http_put_date(%out: !llvm.ptr, %cap: i64, %pos: i64, %unix_s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c29 = arith.constant 29 : i64
    %c40 = arith.constant 40 : i64
    %tmp = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %seq = llvm.mlir.addressof @date_seq : !llvm.ptr
    %sec = llvm.mlir.addressof @date_second : !llvm.ptr
    %text = llvm.mlir.addressof @date_text : !llvm.ptr
    %start = llvm.call @seq_read_begin(%seq) : (!llvm.ptr) -> i32
    %key = llvm.load %sec atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %same = arith.cmpi eq, %key, %unix_s : i64
    %valid = arith.cmpi sge, %key, %c0 : i64
    %hit = arith.andi %same, %valid : i1
    cf.cond_br %hit, ^cached, ^format
  ^cached:
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %src = llvm.getelementptr %text[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %dst = llvm.getelementptr %tmp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %word = llvm.load %src atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      llvm.store %word, %dst : i64, !llvm.ptr
    }
    %changed = llvm.call @seq_read_retry(%seq, %start) : (!llvm.ptr, i32) -> i1
    cf.cond_br %changed, ^format, ^append(%c29 : i64)
  ^format:
    %tzsz = layout.size @tz
    %tmsz = layout.size @tm_local
    %tz = llvm.alloca %tzsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tail = llvm.getelementptr %tmp[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %tail : i64, !llvm.ptr
    llvm.call @tz_utc(%tz) : (!llvm.ptr) -> ()
    %e = llvm.call @tz_local(%tz, %unix_s, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f = llvm.mlir.addressof @s_imf_fixdate : !llvm.ptr
    %n = llvm.call @time_fmt(%tmp, %c40, %f, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %standard = arith.cmpi eq, %n, %c29 : i64
    scf.if %standard {
      %lock = llvm.mlir.addressof @date_lock : !llvm.ptr
      llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
      llvm.call @seq_write_begin(%seq) : (!llvm.ptr) -> ()
      llvm.store %unix_s, %sec atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        %src = llvm.getelementptr %tmp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dst = llvm.getelementptr %text[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %word = llvm.load %src : !llvm.ptr -> i64
        llvm.store %word, %dst atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      llvm.call @seq_write_end(%seq) : (!llvm.ptr) -> ()
      llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    }
    cf.br ^append(%n : i64)
  ^append(%length: i64):
    %r = func.call @http_put(%out, %cap, %pos, %tmp, %length) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @http_reason(%status: i64, %len_out: !llvm.ptr) -> !llvm.ptr {
    %r100 = llvm.mlir.addressof @r_100 : !llvm.ptr
    %r101 = llvm.mlir.addressof @r_101 : !llvm.ptr
    %r200 = llvm.mlir.addressof @r_200 : !llvm.ptr
    %r201 = llvm.mlir.addressof @r_201 : !llvm.ptr
    %r204 = llvm.mlir.addressof @r_204 : !llvm.ptr
    %r301 = llvm.mlir.addressof @r_301 : !llvm.ptr
    %r302 = llvm.mlir.addressof @r_302 : !llvm.ptr
    %r304 = llvm.mlir.addressof @r_304 : !llvm.ptr
    %r400 = llvm.mlir.addressof @r_400 : !llvm.ptr
    %r403 = llvm.mlir.addressof @r_403 : !llvm.ptr
    %r404 = llvm.mlir.addressof @r_404 : !llvm.ptr
    %r405 = llvm.mlir.addressof @r_405 : !llvm.ptr
    %r408 = llvm.mlir.addressof @r_408 : !llvm.ptr
    %r411 = llvm.mlir.addressof @r_411 : !llvm.ptr
    %r413 = llvm.mlir.addressof @r_413 : !llvm.ptr
    %r414 = llvm.mlir.addressof @r_414 : !llvm.ptr
    %r425 = llvm.mlir.addressof @r_425 : !llvm.ptr
    %r426 = llvm.mlir.addressof @r_426 : !llvm.ptr
    %r431 = llvm.mlir.addressof @r_431 : !llvm.ptr
    %r500 = llvm.mlir.addressof @r_500 : !llvm.ptr
    %r501 = llvm.mlir.addressof @r_501 : !llvm.ptr
    %r503 = llvm.mlir.addressof @r_503 : !llvm.ptr
    %r505 = llvm.mlir.addressof @r_505 : !llvm.ptr
    %l0 = arith.constant 0 : i64
    %l2 = arith.constant 2 : i64
    %l5 = arith.constant 5 : i64
    %l7 = arith.constant 7 : i64
    %l8 = arith.constant 8 : i64
    %l9 = arith.constant 9 : i64
    %l10 = arith.constant 10 : i64
    %l11 = arith.constant 11 : i64
    %l12 = arith.constant 12 : i64
    %l15 = arith.constant 15 : i64
    %l16 = arith.constant 16 : i64
    %l17 = arith.constant 17 : i64
    %l18 = arith.constant 18 : i64
    %l19 = arith.constant 19 : i64
    %l21 = arith.constant 21 : i64
    %l26 = arith.constant 26 : i64
    %l31 = arith.constant 31 : i64
    cf.switch %status : i64, [
      default: ^ret(%r200, %l0 : !llvm.ptr, i64),
      100: ^ret(%r100, %l8 : !llvm.ptr, i64),
      101: ^ret(%r101, %l19 : !llvm.ptr, i64),
      200: ^ret(%r200, %l2 : !llvm.ptr, i64),
      201: ^ret(%r201, %l7 : !llvm.ptr, i64),
      204: ^ret(%r204, %l10 : !llvm.ptr, i64),
      301: ^ret(%r301, %l17 : !llvm.ptr, i64),
      302: ^ret(%r302, %l5 : !llvm.ptr, i64),
      304: ^ret(%r304, %l12 : !llvm.ptr, i64),
      400: ^ret(%r400, %l11 : !llvm.ptr, i64),
      403: ^ret(%r403, %l9 : !llvm.ptr, i64),
      404: ^ret(%r404, %l9 : !llvm.ptr, i64),
      405: ^ret(%r405, %l18 : !llvm.ptr, i64),
      408: ^ret(%r408, %l15 : !llvm.ptr, i64),
      411: ^ret(%r411, %l15 : !llvm.ptr, i64),
      413: ^ret(%r413, %l17 : !llvm.ptr, i64),
      414: ^ret(%r414, %l12 : !llvm.ptr, i64),
      425: ^ret(%r425, %l9 : !llvm.ptr, i64),
      426: ^ret(%r426, %l16 : !llvm.ptr, i64),
      431: ^ret(%r431, %l31 : !llvm.ptr, i64),
      500: ^ret(%r500, %l21 : !llvm.ptr, i64),
      501: ^ret(%r501, %l15 : !llvm.ptr, i64),
      503: ^ret(%r503, %l19 : !llvm.ptr, i64),
      505: ^ret(%r505, %l26 : !llvm.ptr, i64)
    ]
  ^ret(%p: !llvm.ptr, %n: i64):
    llvm.store %n, %len_out : i64, !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @http_status_line(%out: !llvm.ptr, %cap: i64, %status: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %h = llvm.mlir.addressof @s_http11 : !llvm.ptr
    %crlf = llvm.mlir.addressof @s_crlf : !llvm.ptr
    %ln = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rp = func.call @http_reason(%status, %ln) : (i64, !llvm.ptr) -> !llvm.ptr
    %rl = llvm.load %ln : !llvm.ptr -> i64
    %sp = llvm.mlir.addressof @s_colon_sp : !llvm.ptr
    %spc = llvm.getelementptr %sp[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p0 = func.call @http_put(%out, %cap, %c0, %h, %c9) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %p1 = func.call @http_put_dec(%out, %cap, %p0, %status) : (!llvm.ptr, i64, i64, i64) -> i64
    %p2 = func.call @http_put(%out, %cap, %p1, %spc, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %p3 = func.call @http_put(%out, %cap, %p2, %rp, %rl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %p4 = func.call @http_put(%out, %cap, %p3, %crlf, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %p4 : i64
  }

  func.func @http_header_line(%out: !llvm.ptr, %cap: i64, %pos: i64, %name: !llvm.ptr, %nlen: i64, %val: !llvm.ptr, %vlen: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %cs = llvm.mlir.addressof @s_colon_sp : !llvm.ptr
    %crlf = llvm.mlir.addressof @s_crlf : !llvm.ptr
    %p0 = func.call @http_put(%out, %cap, %pos, %name, %nlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %p1 = func.call @http_put(%out, %cap, %p0, %cs, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %p2 = func.call @http_put(%out, %cap, %p1, %val, %vlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %p3 = func.call @http_put(%out, %cap, %p2, %crlf, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %p3 : i64
  }

  func.func @http_end_head(%out: !llvm.ptr, %cap: i64, %pos: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %crlf = llvm.mlir.addressof @s_crlf : !llvm.ptr
    %p = func.call @http_put(%out, %cap, %pos, %crlf, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %p : i64
  }

  func.func @http_resp_head(%out: !llvm.ptr, %cap: i64, %status: i64, %ctype: !llvm.ptr, %ctlen: i64, %clen: i64, %keep_alive: i64, %date_s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %cs = llvm.mlir.addressof @s_colon_sp : !llvm.ptr
    %crlf = llvm.mlir.addressof @s_crlf : !llvm.ptr
    %p0 = func.call @http_status_line(%out, %cap, %status) : (!llvm.ptr, i64, i64) -> i64
    %hasdate = arith.cmpi sge, %date_s, %c0 : i64
    %p1 = scf.if %hasdate -> (i64) {
      %hd = llvm.mlir.addressof @h_date : !llvm.ptr
      %a = func.call @http_put(%out, %cap, %p0, %hd, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b = func.call @http_put(%out, %cap, %a, %cs, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %d = func.call @http_put_date(%out, %cap, %b, %date_s) : (!llvm.ptr, i64, i64, i64) -> i64
      %e = func.call @http_put(%out, %cap, %d, %crlf, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %p0 : i64
    }
    %ci = llvm.ptrtoint %ctype : !llvm.ptr to i64
    %hasct = arith.cmpi ne, %ci, %c0 : i64
    %p2 = scf.if %hasct -> (i64) {
      %hc = llvm.mlir.addressof @h_ctype : !llvm.ptr
      %a = func.call @http_header_line(%out, %cap, %p1, %hc, %c12, %ctype, %ctlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a : i64
    } else {
      scf.yield %p1 : i64
    }
    %hascl = arith.cmpi sge, %clen, %c0 : i64
    %p3 = scf.if %hascl -> (i64) {
      %hl = llvm.mlir.addressof @h_clen : !llvm.ptr
      %a = func.call @http_put(%out, %cap, %p2, %hl, %c14) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b = func.call @http_put(%out, %cap, %a, %cs, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %d = func.call @http_put_dec(%out, %cap, %b, %clen) : (!llvm.ptr, i64, i64, i64) -> i64
      %e = func.call @http_put(%out, %cap, %d, %crlf, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %p2 : i64
    }
    %hcn = llvm.mlir.addressof @h_conn : !llvm.ptr
    %vka = llvm.mlir.addressof @v_keep_alive : !llvm.ptr
    %vcl = llvm.mlir.addressof @v_close : !llvm.ptr
    %ka = arith.cmpi ne, %keep_alive, %c0 : i64
    %cv = arith.select %ka, %vka, %vcl : !llvm.ptr
    %cvl = arith.select %ka, %c10, %c5 : i64
    %p4 = func.call @http_header_line(%out, %cap, %p3, %hcn, %c10, %cv, %cvl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p5 = func.call @http_end_head(%out, %cap, %p4) : (!llvm.ptr, i64, i64) -> i64
    return %p5 : i64
  }
}
