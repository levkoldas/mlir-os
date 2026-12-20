// HTTP/3 server (net/quic/h3.mlir) with request field sections that block
// on the QPACK encoder stream (RFC 9204 §2.1.2, §2.2.1).  A QUIC client of
// this guest (net/quic/endpoint.mlir, ALPN "h3", polled by the test task)
// talks to h3_start(443, the test certificate of test/net/tls_fixture.mlir)
// over UDP to our own address (ip4 loops it back).  Its control stream
// carries empty SETTINGS (no dynamic table for the responses); once the
// server's SETTINGS arrived its QPACK encoder (net/quic/qpack.mlir) uses the
// table the server allows.  Each request is POST /echo with a new
// x-r0-block value, which the encoder inserts and references: HEADERS, one
// DATA frame with the content and FIN go out on a new request stream while
// the encoder-stream bytes are held back until the server reports the
// section blocked (h3_stat 6 grew); then they are sent.  The server must
// leave the request's DATA alone while the section is blocked, decode it
// once the insert arrived and answer 200 with the content echoed.  Needs a
// network device with a DHCP lease (every user-network verify case);
// without one the test reports that and passes.
//
// test_h3_blocked_request, first failing check returned:
//   1 h3_start(443) and the test routes (net/http_routes.mlir)
//   2 the handshake completed and the server's SETTINGS (QPACK capacity
//     and blocked streams above 0) arrived within 10 s
//   3 request 1, 600 bytes of content (HEADERS, DATA and FIN fit in the
//     server's first read: the FIN waits with the bytes held behind the
//     blocked section): the section needs encoder-stream bytes we held
//     back and the server blocked it within 5 s
//   4 request 1 after those bytes: 200 with the content within 10 s
//   5 request 2, 20000 bytes (most of the content stays unread in the
//     stream while the section is blocked): blocked as in 3
//   6 request 2: 200 with the content
//   7 the server counted no stream or connection error (h3_stat 2) and
//     the connection is still open
// It prints "h3 blocked: check <n> statuses <s1> <s2>".
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_verify(!llvm.ptr, i64)
  func.func private @t_tls_server_cfg() -> !llvm.ptr
  func.func private @h3_start(i64, !llvm.ptr) -> i64
  func.func private @http_test_routes() -> i64
  func.func private @http_test_pattern(!llvm.ptr, i64, i64)
  func.func private @h3_stat(i64) -> i64
  func.func private @t_h3_settle()
  func.func private @h3_frame_put(!llvm.ptr, i64, i64) -> i64
  func.func private @h3_frame_parse(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @h3_settings_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_ep_new(i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @quic_ep_stop(!llvm.ptr)
  func.func private @quic_ep_poll(!llvm.ptr, i64)
  func.func private @quic_ep_connect(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @quic_stream_open(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_send(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_stream_recv(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_conn_close(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @qpack_enc_new(i64) -> !llvm.ptr
  func.func private @qpack_enc_free(!llvm.ptr)
  func.func private @qpack_enc_settings(!llvm.ptr, i64, i64) -> i64
  func.func private @qpack_enc_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_out(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_out_consume(!llvm.ptr, i64)
  func.func private @qpack_dec_new(i64, i64) -> !llvm.ptr
  func.func private @qpack_dec_free(!llvm.ptr)
  func.func private @qpack_dec_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @alpn("\02h3")
  // Control stream (type 0x00) with an empty SETTINGS frame; encoder
  // stream type (0x02).
  llvm.mlir.global internal constant @ctrl_open("\00\04\00")
  llvm.mlir.global internal constant @enc_open("\02")
  llvm.mlir.global internal constant @n_method(":method")
  llvm.mlir.global internal constant @v_post("POST")
  llvm.mlir.global internal constant @n_scheme(":scheme")
  llvm.mlir.global internal constant @v_https("https")
  llvm.mlir.global internal constant @n_authority(":authority")
  llvm.mlir.global internal constant @v_authority("h3.ring0.test")
  llvm.mlir.global internal constant @n_path(":path")
  llvm.mlir.global internal constant @v_echo("/echo")
  llvm.mlir.global internal constant @n_block("x-r0-block")
  llvm.mlir.global internal constant @v_one("one")
  llvm.mlir.global internal constant @v_two("two")
  llvm.mlir.global internal constant @n_clen("content-length")
  llvm.mlir.global internal constant @v_600("600")
  llvm.mlir.global internal constant @v_20000("20000")
  llvm.mlir.global internal constant @n_status(":status")
  llvm.mlir.global internal constant @m_skip("h3 blocked: no network device or lease, skipped\0A\00")
  llvm.mlir.global internal constant @m_head("h3 blocked: check \00")
  llvm.mlir.global internal constant @m_status(" statuses \00")
  llvm.mlir.global internal @app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>

  //===-- client callbacks (ctx = @qt_h3blk) ----------------------------===//

  func.func private @established(%x: !llvm.ptr, %c: !llvm.ptr) {
    layout.store %c, %x, @qt_h3blk::@conn : !llvm.ptr, !llvm.ptr
    return
  }

  func.func private @closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %appc: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %x, @qt_h3blk::@closed : i64, !llvm.ptr
    layout.store %code, %x, @qt_h3blk::@close_code : i64, !llvm.ptr
    return
  }

  // n bytes for the control stream's buffer (the rest is dropped: only its
  // first frame, SETTINGS, is looked at).
  func.func private @ctrl_append(%x: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %c64 = arith.constant 64 : i64
    %len = layout.load %x, @qt_h3blk::@ctrl_len : !llvm.ptr -> i64
    %room = arith.subi %c64, %len : i64
    %take = arith.minsi %room, %n : i64
    %ctrl = layout.addr %x, @qt_h3blk::@ctrl : !llvm.ptr
    %dst = llvm.getelementptr %ctrl[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%dst, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %len1 = arith.addi %len, %take : i64
    layout.store %len1, %x, @qt_h3blk::@ctrl_len : i64, !llvm.ptr
    return
  }

  // The server's first control frame once complete: SETTINGS (RFC 9114
  // §6.2.1) with its QPACK limits, else settings = -1.
  func.func private @ctrl_settings(%x: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %st = layout.load %x, @qt_h3blk::@settings : !llvm.ptr -> i64
    %open = arith.cmpi eq, %st, %c0 : i64
    scf.if %open {
      %tslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %lslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %ctrl = layout.addr %x, @qt_h3blk::@ctrl : !llvm.ptr
      %len = layout.load %x, @qt_h3blk::@ctrl_len : !llvm.ptr -> i64
      %hl = func.call @h3_frame_parse(%ctrl, %len, %tslot, %lslot) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %hdr = arith.cmpi sge, %hl, %c0 : i64
      scf.if %hdr {
        %t = llvm.load %tslot : !llvm.ptr -> i64
        %l = llvm.load %lslot : !llvm.ptr -> i64
        %end = arith.addi %hl, %l : i64
        %whole = arith.cmpi sle, %end, %len : i64
        scf.if %whole {
          %issettings = arith.cmpi eq, %t, %c4 : i64
          %osz = layout.size @h3_settings
          %out = llvm.alloca %osz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %pay = llvm.getelementptr %ctrl[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %rc = scf.if %issettings -> (i64) {
            %r = func.call @h3_settings_parse(%pay, %l, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            scf.yield %r : i64
          } else {
            scf.yield %cm1 : i64
          }
          %good = arith.cmpi eq, %rc, %c0 : i64
          %v = arith.select %good, %c1, %cm1 : i64
          scf.if %good {
            %cap = layout.load %out, @h3_settings::@qpack_cap : !llvm.ptr -> i64
            %blk = layout.load %out, @h3_settings::@qpack_blocked : !llvm.ptr -> i64
            layout.store %cap, %x, @qt_h3blk::@qpack_cap : i64, !llvm.ptr
            layout.store %blk, %x, @qt_h3blk::@qpack_blocked : i64, !llvm.ptr
          }
          layout.store %v, %x, @qt_h3blk::@settings : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // n bytes of the server's unidirectional stream sid: the first byte is
  // its type; the control stream's bytes are kept, the QPACK streams'
  // dropped (our decoder allows no dynamic table, the server's decoder
  // stream only acknowledges).
  func.func private @uni(%x: !llvm.ptr, %sid: i64, %data: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c63 = arith.constant 63 : i64
    %idx0 = arith.shrui %sid, %c2 : i64
    %idx = arith.andi %idx0, %c63 : i64
    %bit = arith.shli %c1, %idx : i64
    %seen = layout.load %x, @qt_h3blk::@uni_seen : !llvm.ptr -> i64
    %has = arith.andi %seen, %bit : i64
    %first = arith.cmpi eq, %has, %c0 : i64
    %csid = layout.load %x, @qt_h3blk::@ctrl_sid : !llvm.ptr -> i64
    %isctl = arith.cmpi eq, %sid, %csid : i64
    scf.if %first {
      %s1 = arith.ori %seen, %bit : i64
      layout.store %s1, %x, @qt_h3blk::@uni_seen : i64, !llvm.ptr
      %t8 = llvm.load %data : !llvm.ptr -> i8
      %t = arith.extui %t8 : i8 to i64
      %ctl = arith.cmpi eq, %t, %c0 : i64
      scf.if %ctl {
        layout.store %sid, %x, @qt_h3blk::@ctrl_sid : i64, !llvm.ptr
        %rest = llvm.getelementptr %data[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rn = arith.subi %n, %c1 : i64
        func.call @ctrl_append(%x, %rest, %rn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @ctrl_settings(%x) : (!llvm.ptr) -> ()
      }
    } else {
      scf.if %isctl {
        func.call @ctrl_append(%x, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @ctrl_settings(%x) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Reads stream sid until it has no data: the request stream into the
  // response buffer (its FIN noted), the server's unidirectional streams
  // through @uni.
  func.func private @readable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %rxcap = arith.constant 4096 : i64
    %respcap = arith.constant 65536 : i64
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rx = layout.load %x, @qt_h3blk::@rx : !llvm.ptr -> !llvm.ptr
    %rq = layout.load %x, @qt_h3blk::@req_sid : !llvm.ptr -> i64
    %isreq = arith.cmpi eq, %sid, %rq : i64
    %low = arith.andi %sid, %c3 : i64
    %isuni = arith.cmpi eq, %low, %c3 : i64
    cf.br ^loop
  ^loop:
    llvm.store %c0, %finp : i64, !llvm.ptr
    %r = func.call @quic_stream_recv(%c, %sid, %rx, %rxcap, %finp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %fin = llvm.load %finp : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %r, %c0 : i64
    %hasfin = arith.cmpi ne, %fin, %c0 : i64
    %reqdata = arith.andi %isreq, %some : i1
    scf.if %reqdata {
      %len = layout.load %x, @qt_h3blk::@resp_len : !llvm.ptr -> i64
      %end = arith.addi %len, %r : i64
      %fits = arith.cmpi sle, %end, %respcap : i64
      scf.if %fits {
        %resp = layout.load %x, @qt_h3blk::@resp : !llvm.ptr -> !llvm.ptr
        %dst = llvm.getelementptr %resp[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cp = llvm.call @memcpy(%dst, %rx, %r) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %end, %x, @qt_h3blk::@resp_len : i64, !llvm.ptr
      } else {
        layout.store %c1, %x, @qt_h3blk::@resp_over : i64, !llvm.ptr
      }
    }
    %reqfin = arith.andi %isreq, %hasfin : i1
    scf.if %reqfin {
      layout.store %c1, %x, @qt_h3blk::@resp_fin : i64, !llvm.ptr
    }
    %unidata = arith.andi %isuni, %some : i1
    scf.if %unidata {
      func.call @uni(%x, %sid, %rx, %r) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    cf.cond_br %some, ^loop, ^ret
  ^ret:
    return
  }

  // qpack_dec_section callback: records :status.
  func.func private @on_field(%x: !llvm.ptr, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %z32 = arith.constant 0 : i32
    %ns = llvm.mlir.addressof @n_status : !llvm.ptr
    %l7 = arith.cmpi eq, %nl, %c7 : i64
    %v3 = arith.cmpi eq, %vl, %c3 : i64
    %lens = arith.andi %l7, %v3 : i1
    scf.if %lens {
      %d = llvm.call @memcmp(%n, %ns, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %is = arith.cmpi eq, %d, %z32 : i32
      scf.if %is {
        %st = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %p = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %bi = arith.extui %b : i8 to i64
          %dg = arith.subi %bi, %c48 : i64
          %a10 = arith.muli %acc, %c10 : i64
          %a = arith.addi %a10, %dg : i64
          scf.yield %a : i64
        }
        layout.store %st, %x, @qt_h3blk::@status : i64, !llvm.ptr
      }
    }
    return %c0 : i64
  }

  func.func private @app_table(%t: !llvm.ptr, %ctx: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = work.fn_addr @established
    %rp = work.fn_addr @readable
    %cp = work.fn_addr @closed
    layout.store %ep, %t, @quic_app::@on_established : !llvm.ptr, !llvm.ptr
    layout.store %rp, %t, @quic_app::@on_readable : !llvm.ptr, !llvm.ptr
    layout.store %null, %t, @quic_app::@on_writable : !llvm.ptr, !llvm.ptr
    layout.store %cp, %t, @quic_app::@on_closed : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %t, @quic_app::@ctx : !llvm.ptr, !llvm.ptr
    return
  }

  //===-- driving the client --------------------------------------------===//

  // Polls the client endpoint (the server runs on its own tasks) until
  // the condition `what` holds, the connection closed or ms milliseconds
  // passed: whether it holds.  what: 0 connected, 1 server SETTINGS seen,
  // 2 the response ended (FIN), 3 h3_stat 6 above base.
  func.func private @poll_until(%cep: !llvm.ptr, %x: !llvm.ptr, %what: i64, %base: i64, %ms: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %k = arith.constant 1000000 : i64
    %slice = arith.constant 1000000 : i64
    %t = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %span = arith.muli %ms, %k : i64
    %dl = arith.addi %t0, %span : i64
    %r = scf.while (%go = %c0) : (i64) -> i1 {
      %null = llvm.mlir.zero : !llvm.ptr
      %conn = layout.load %x, @qt_h3blk::@conn : !llvm.ptr -> !llvm.ptr
      %up = llvm.icmp "ne" %conn, %null : !llvm.ptr
      %st = layout.load %x, @qt_h3blk::@settings : !llvm.ptr -> i64
      %seen = arith.cmpi ne, %st, %c0 : i64
      %fin = layout.load %x, @qt_h3blk::@resp_fin : !llvm.ptr -> i64
      %ended = arith.cmpi ne, %fin, %c0 : i64
      %b = func.call @h3_stat(%c6) : (i64) -> i64
      %grew = arith.cmpi sgt, %b, %base : i64
      %w0 = arith.cmpi eq, %what, %c0 : i64
      %w1 = arith.cmpi eq, %what, %c1 : i64
      %w2 = arith.cmpi eq, %what, %c2 : i64
      %s23 = arith.select %w2, %ended, %grew : i1
      %s123 = arith.select %w1, %seen, %s23 : i1
      %done = arith.select %w0, %up, %s123 : i1
      %cl = layout.load %x, @qt_h3blk::@closed : !llvm.ptr -> i64
      %isclosed = arith.cmpi ne, %cl, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %stop0 = arith.ori %done, %isclosed : i1
      %nstop = arith.xori %stop0, %t : i1
      %more = arith.andi %nstop, %early : i1
      scf.condition(%more) %done : i1
    } do {
    ^bb0(%d: i1):
      func.call @quic_ep_poll(%cep, %slice) : (!llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    }
    return %r : i1
  }

  // Field line i of the @qpack_field array f.
  func.func private @field(%f: !llvm.ptr, %i: i64, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) {
    %fsz = layout.size @qpack_field
    %o = arith.muli %i, %fsz : i64
    %r = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %n, %r, @qpack_field::@name : !llvm.ptr, !llvm.ptr
    layout.store %nl, %r, @qpack_field::@nlen : i64, !llvm.ptr
    layout.store %v, %r, @qpack_field::@value : !llvm.ptr, !llvm.ptr
    layout.store %vl, %r, @qpack_field::@vlen : i64, !llvm.ptr
    return
  }

  // POST /echo (x-r0-block: tag, content-length: clen as the decimal
  // string cs) on a new request stream: HEADERS, one DATA frame with the
  // content and FIN.  The encoder-stream bytes the section needs stay in
  // the encoder: their count | -1 (no stream, encoding failed or the
  // stream did not take everything).
  func.func private @post(%x: !llvm.ptr, %conn: !llvm.ptr, %enc: !llvm.ptr, %tag: !llvm.ptr, %cs: !llvm.ptr, %csl: i64, %content: !llvm.ptr, %clen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %c512 = arith.constant 512 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sid = func.call @quic_stream_open(%conn, %c1) : (!llvm.ptr, i64) -> i64
    %nosid = arith.cmpi slt, %sid, %c0 : i64
    cf.cond_br %nosid, ^ret(%cm1 : i64), ^fields
  ^fields:
    layout.store %sid, %x, @qt_h3blk::@req_sid : i64, !llvm.ptr
    layout.store %c0, %x, @qt_h3blk::@resp_len : i64, !llvm.ptr
    layout.store %c0, %x, @qt_h3blk::@resp_fin : i64, !llvm.ptr
    layout.store %c0, %x, @qt_h3blk::@resp_over : i64, !llvm.ptr
    layout.store %c0, %x, @qt_h3blk::@status : i64, !llvm.ptr
    %fsz = layout.size @qpack_field
    %fbytes = arith.muli %fsz, %c6 : i64
    %f = llvm.alloca %fbytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nm = llvm.mlir.addressof @n_method : !llvm.ptr
    %vp = llvm.mlir.addressof @v_post : !llvm.ptr
    %nsch = llvm.mlir.addressof @n_scheme : !llvm.ptr
    %vh = llvm.mlir.addressof @v_https : !llvm.ptr
    %na = llvm.mlir.addressof @n_authority : !llvm.ptr
    %va = llvm.mlir.addressof @v_authority : !llvm.ptr
    %np = llvm.mlir.addressof @n_path : !llvm.ptr
    %ve = llvm.mlir.addressof @v_echo : !llvm.ptr
    %nb = llvm.mlir.addressof @n_block : !llvm.ptr
    %ncl = llvm.mlir.addressof @n_clen : !llvm.ptr
    func.call @field(%f, %c0, %nm, %c7, %vp, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @field(%f, %c1, %nsch, %c7, %vh, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @field(%f, %c2, %na, %c10, %va, %c13) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @field(%f, %c3, %np, %c5, %ve, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @field(%f, %c4, %nb, %c10, %tag, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @field(%f, %c5, %ncl, %c14, %cs, %csl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %sec = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %n = func.call @qpack_enc_section(%enc, %sid, %f, %c6, %sec, %c512) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nbad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %nbad, ^ret(%cm1 : i64), ^frame
  ^frame:
    %t0 = arith.addi %n, %clen : i64
    %tcap = arith.addi %t0, %c32 : i64
    %fb = llvm.call @alloc(%tcap) : (i64) -> !llvm.ptr
    %fbnull = llvm.icmp "eq" %fb, %null : !llvm.ptr
    cf.cond_br %fbnull, ^ret(%cm1 : i64), ^send
  ^send:
    %hh = func.call @h3_frame_put(%fb, %c1, %n) : (!llvm.ptr, i64, i64) -> i64
    %sp = llvm.getelementptr %fb[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x1 = llvm.call @memcpy(%sp, %sec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %o1 = arith.addi %hh, %n : i64
    %dp = llvm.getelementptr %fb[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dh = func.call @h3_frame_put(%dp, %c0, %clen) : (!llvm.ptr, i64, i64) -> i64
    %o2 = arith.addi %o1, %dh : i64
    %cp = llvm.getelementptr %fb[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x2 = llvm.call @memcpy(%cp, %content, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tot = arith.addi %o2, %clen : i64
    %w = func.call @quic_stream_send(%conn, %sid, %fb, %tot, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%fb) : (!llvm.ptr) -> ()
    %all = arith.cmpi eq, %w, %tot : i64
    cf.cond_br %all, ^pending, ^ret(%cm1 : i64)
  ^pending:
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %pn = func.call @qpack_enc_out(%enc, %slot) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%pn : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Sends the encoder's pending bytes on our encoder stream: true when the
  // stream took all of them.
  func.func private @enc_flush(%conn: !llvm.ptr, %enc: !llvm.ptr, %esid: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @qpack_enc_out(%enc, %slot) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    %w = func.call @quic_stream_send(%conn, %esid, %p, %n, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %all = arith.cmpi eq, %w, %n : i64
    scf.if %all {
      func.call @qpack_out_consume(%enc, %n) : (!llvm.ptr, i64) -> ()
    }
    return %all : i1
  }

  // The response in the buffer: HEADERS first (decoded with dec, status
  // 200), then DATA frames whose payloads equal want[0..wlen) in order.
  func.func private @response_ok(%x: !llvm.ptr, %dec: !llvm.ptr, %want: !llvm.ptr, %wlen: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c200 = arith.constant 200 : i64
    %z32 = arith.constant 0 : i32
    %f = arith.constant false
    %t = arith.constant true
    %tslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %lslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %resp = layout.load %x, @qt_h3blk::@resp : !llvm.ptr -> !llvm.ptr
    %len = layout.load %x, @qt_h3blk::@resp_len : !llvm.ptr -> i64
    %sid = layout.load %x, @qt_h3blk::@req_sid : !llvm.ptr -> i64
    %cb = work.fn_addr @on_field
    %r:4 = scf.while (%pos = %c0, %got = %c0, %hdrs = %f, %bad = %f) : (i64, i64, i1, i1) -> (i64, i64, i1, i1) {
      %more = arith.cmpi slt, %pos, %len : i64
      %nb = arith.xori %bad, %t : i1
      %go = arith.andi %more, %nb : i1
      scf.condition(%go) %pos, %got, %hdrs, %bad : i64, i64, i1, i1
    } do {
    ^bb0(%pos: i64, %got: i64, %hdrs: i1, %bad: i1):
      %p = llvm.getelementptr %resp[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %avail = arith.subi %len, %pos : i64
      %hl = func.call @h3_frame_parse(%p, %avail, %tslot, %lslot) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ft = llvm.load %tslot : !llvm.ptr -> i64
      %fl = llvm.load %lslot : !llvm.ptr -> i64
      %hneg = arith.cmpi slt, %hl, %c0 : i64
      %hl0 = arith.select %hneg, %c0, %hl : i64
      %fl0 = arith.select %hneg, %c0, %fl : i64
      %flen = arith.addi %hl0, %fl0 : i64
      %short = arith.cmpi sgt, %flen, %avail : i64
      %broken = arith.ori %hneg, %short : i1
      %pay = llvm.getelementptr %p[%hl0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %isdata = arith.cmpi eq, %ft, %c0 : i64
      %isheaders = arith.cmpi eq, %ft, %c1 : i64
      %ok = arith.xori %broken, %t : i1
      %nh = arith.xori %hdrs, %t : i1
      %head0 = arith.andi %ok, %isheaders : i1
      %head = arith.andi %head0, %nh : i1
      %data0 = arith.andi %ok, %isdata : i1
      %data = arith.andi %data0, %hdrs : i1
      %earlydata0 = arith.andi %ok, %isdata : i1
      %earlydata = arith.andi %earlydata0, %nh : i1
      %hbad = scf.if %head -> (i1) {
        %rc = func.call @qpack_dec_section(%dec, %sid, %pay, %fl0, %cb, %x) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        %e = arith.cmpi ne, %rc, %c0 : i64
        scf.yield %e : i1
      } else {
        scf.yield %f : i1
      }
      %dres:2 = scf.if %data -> (i64, i1) {
        %end = arith.addi %got, %fl0 : i64
        %over = arith.cmpi sgt, %end, %wlen : i64
        %cmpbad = scf.if %over -> (i1) {
          scf.yield %t : i1
        } else {
          %w = llvm.getelementptr %want[%got] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d = llvm.call @memcmp(%w, %pay, %fl0) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %ne = arith.cmpi ne, %d, %z32 : i32
          scf.yield %ne : i1
        }
        scf.yield %end, %cmpbad : i64, i1
      } else {
        scf.yield %got, %f : i64, i1
      }
      %b0 = arith.ori %broken, %hbad : i1
      %b1 = arith.ori %b0, %dres#1 : i1
      %b2 = arith.ori %b1, %earlydata : i1
      %hdrs1 = arith.ori %hdrs, %head : i1
      %pos1 = arith.addi %pos, %flen : i64
      scf.yield %pos1, %dres#0, %hdrs1, %b2 : i64, i64, i1, i1
    }
    %st = layout.load %x, @qt_h3blk::@status : !llvm.ptr -> i64
    %s200 = arith.cmpi eq, %st, %c200 : i64
    %whole = arith.cmpi eq, %r#1, %wlen : i64
    %over = layout.load %x, @qt_h3blk::@resp_over : !llvm.ptr -> i64
    %fits = arith.cmpi eq, %over, %c0 : i64
    %nbad = arith.xori %r#3, %t : i1
    %a = arith.andi %s200, %whole : i1
    %b = arith.andi %a, %r#2 : i1
    %c = arith.andi %b, %nbad : i1
    %ok = arith.andi %c, %fits : i1
    return %ok : i1
  }

  // One request: posted with its insert held back (count > 0), the server
  // blocked its section, then the insert goes out and the echo comes back.
  // 0 | 1 (not blocked) | 2 (no correct response).
  func.func private @blocked_post(%cep: !llvm.ptr, %x: !llvm.ptr, %conn: !llvm.ptr, %enc: !llvm.ptr, %dec: !llvm.ptr, %esid: i64, %tag: !llvm.ptr, %cs: !llvm.ptr, %csl: i64, %content: !llvm.ptr, %clen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c5000 = arith.constant 5000 : i64
    %c10000 = arith.constant 10000 : i64
    %b0 = func.call @h3_stat(%c6) : (i64) -> i64
    %held = func.call @post(%x, %conn, %enc, %tag, %cs, %csl, %content, %clen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %needs = arith.cmpi sgt, %held, %c0 : i64
    cf.cond_br %needs, ^wait, ^ret(%c1 : i64)
  ^wait:
    %blocked = func.call @poll_until(%cep, %x, %c3, %b0, %c5000) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    cf.cond_br %blocked, ^insert, ^ret(%c1 : i64)
  ^insert:
    %sent = func.call @enc_flush(%conn, %enc, %esid) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ended = func.call @poll_until(%cep, %x, %c2, %c0, %c10000) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    %good = func.call @response_ok(%x, %dec, %content, %clen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %a = arith.andi %sent, %ended : i1
    %ok = arith.andi %a, %good : i1
    %r = arith.select %ok, %c0, %c2 : i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func private @run() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %c443 = arith.constant 443 : i64
    %c600 = arith.constant 600 : i64
    %c4096 = arith.constant 4096 : i64
    %c10000 = arith.constant 10000 : i64
    %c20000 = arith.constant 20000 : i64
    %c65536 = arith.constant 65536 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h3cfg = func.call @t_tls_server_cfg() : () -> !llvm.ptr
    %rs_s = func.call @h3_start(%c443, %h3cfg) : (i64, !llvm.ptr) -> i64
    %rs_t = func.call @http_test_routes() : () -> i64
    %rs_tbad = arith.cmpi ne, %rs_t, %c0 : i64
    %rs = arith.select %rs_tbad, %rs_t, %rs_s : i64
    %ok1 = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %ok1, ^go, ^out(%c1 : i64)
  ^go:
    %e0 = func.call @h3_stat(%c2) : (i64) -> i64
    %csz = layout.size @qt_h3blk
    %x = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %rx = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %resp = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %content = llvm.call @alloc(%c20000) : (i64) -> !llvm.ptr
    func.call @http_test_pattern(%content, %c0, %c20000) : (!llvm.ptr, i64, i64) -> ()
    layout.store %rx, %x, @qt_h3blk::@rx : !llvm.ptr, !llvm.ptr
    layout.store %resp, %x, @qt_h3blk::@resp : !llvm.ptr, !llvm.ptr
    layout.store %cm1, %x, @qt_h3blk::@req_sid : i64, !llvm.ptr
    layout.store %cm1, %x, @qt_h3blk::@ctrl_sid : i64, !llvm.ptr
    %appt = llvm.mlir.addressof @app : !llvm.ptr
    func.call @app_table(%appt, %x) : (!llvm.ptr, !llvm.ptr) -> ()
    %ccfg = func.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    func.call @tls_config_set_verify(%ccfg, %c0) : (!llvm.ptr, i64) -> ()
    %alpn = llvm.mlir.addressof @alpn : !llvm.ptr
    %ra = func.call @tls_config_set_alpn(%ccfg, %alpn, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %cep = func.call @quic_ep_new(%c0, %c0, %ccfg, %appt) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %enc = func.call @qpack_enc_new(%c0) : (i64) -> !llvm.ptr
    %dec = func.call @qpack_dec_new(%c0, %c0) : (i64, i64) -> !llvm.ptr
    %addr = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%addr, %me) : (!llvm.ptr, i64) -> ()
    %cc0 = func.call @quic_ep_connect(%cep, %addr, %c443) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // 2: handshake, our control and encoder streams, the server's SETTINGS.
    %up = func.call @poll_until(%cep, %x, %c0, %c0, %c10000) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    cf.cond_br %up, ^streams, ^done(%c2 : i64)
  ^streams:
    %conn = layout.load %x, @qt_h3blk::@conn : !llvm.ptr -> !llvm.ptr
    %csid = func.call @quic_stream_open(%conn, %c0) : (!llvm.ptr, i64) -> i64
    %co = llvm.mlir.addressof @ctrl_open : !llvm.ptr
    %wc = func.call @quic_stream_send(%conn, %csid, %co, %c3, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %esid = func.call @quic_stream_open(%conn, %c0) : (!llvm.ptr, i64) -> i64
    %eo = llvm.mlir.addressof @enc_open : !llvm.ptr
    %we = func.call @quic_stream_send(%conn, %esid, %eo, %c1, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %seen = func.call @poll_until(%cep, %x, %c1, %c0, %c10000) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    %st = layout.load %x, @qt_h3blk::@settings : !llvm.ptr -> i64
    %qcap = layout.load %x, @qt_h3blk::@qpack_cap : !llvm.ptr -> i64
    %qblk = layout.load %x, @qt_h3blk::@qpack_blocked : !llvm.ptr -> i64
    %e2a = arith.cmpi eq, %wc, %c3 : i64
    %e2b = arith.cmpi eq, %we, %c1 : i64
    %e2c = arith.cmpi eq, %st, %c1 : i64
    %e2d = arith.cmpi sgt, %qcap, %c0 : i64
    %e2e = arith.cmpi sgt, %qblk, %c0 : i64
    %e2ab = arith.andi %e2a, %e2b : i1
    %e2abc = arith.andi %e2ab, %e2c : i1
    %e2de = arith.andi %e2d, %e2e : i1
    %e2 = arith.andi %e2abc, %e2de : i1
    %ok2 = arith.andi %seen, %e2 : i1
    cf.cond_br %ok2, ^settings, ^done(%c2 : i64)
  ^settings:
    %rset = func.call @qpack_enc_settings(%enc, %qcap, %qblk) : (!llvm.ptr, i64, i64) -> i64
    // 3-4: 600 bytes; 5-6: 20000 bytes.
    %tag1 = llvm.mlir.addressof @v_one : !llvm.ptr
    %cs1 = llvm.mlir.addressof @v_600 : !llvm.ptr
    %r1 = func.call @blocked_post(%cep, %x, %conn, %enc, %dec, %esid, %tag1, %cs1, %c3, %content, %c600) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %s1 = layout.load %x, @qt_h3blk::@status : !llvm.ptr -> i64
    %ok34 = arith.cmpi eq, %r1, %c0 : i64
    %n34 = arith.addi %r1, %c2 : i64
    cf.cond_br %ok34, ^second(%s1 : i64), ^report(%n34, %s1, %c0 : i64, i64, i64)
  ^second(%s1b: i64):
    %tag2 = llvm.mlir.addressof @v_two : !llvm.ptr
    %cs2 = llvm.mlir.addressof @v_20000 : !llvm.ptr
    %r2 = func.call @blocked_post(%cep, %x, %conn, %enc, %dec, %esid, %tag2, %cs2, %c5, %content, %c20000) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %s2 = layout.load %x, @qt_h3blk::@status : !llvm.ptr -> i64
    %ok56 = arith.cmpi eq, %r2, %c0 : i64
    %c4 = arith.constant 4 : i64
    %n56b = arith.addi %r2, %c4 : i64
    cf.cond_br %ok56, ^errors(%s1b, %s2 : i64, i64), ^report(%n56b, %s1b, %s2 : i64, i64, i64)
  ^errors(%s1c: i64, %s2c: i64):
    // 7: no stream or connection error at the server, still connected.
    %e1 = func.call @h3_stat(%c2) : (i64) -> i64
    %same = arith.cmpi eq, %e1, %e0 : i64
    %cl = layout.load %x, @qt_h3blk::@closed : !llvm.ptr -> i64
    %open = arith.cmpi eq, %cl, %c0 : i64
    %ok7 = arith.andi %same, %open : i1
    %r7 = arith.select %ok7, %c0, %c7 : i64
    cf.br ^report(%r7, %s1c, %s2c : i64, i64, i64)
  ^report(%rr: i64, %sa: i64, %sb: i64):
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    llvm.call @putu64(%rr) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_status : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%sa) : (i64) -> ()
    %sp = arith.constant 32 : i8
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%sb) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    // H3_NO_ERROR (RFC 9114 §8.1).
    %noerr = arith.constant 256 : i64
    %cl2 = layout.load %x, @qt_h3blk::@closed : !llvm.ptr -> i64
    %live = arith.cmpi eq, %cl2, %c0 : i64
    scf.if %live {
      func.call @quic_conn_close(%conn, %noerr, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    cf.br ^done(%rr : i64)
  ^done(%res: i64):
    %c100 = arith.constant 100 : i64
    %drain = func.call @poll_until(%cep, %x, %c2, %c0, %c100) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    func.call @quic_ep_stop(%cep) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%ccfg) : (!llvm.ptr) -> ()
    func.call @qpack_enc_free(%enc) : (!llvm.ptr) -> ()
    func.call @qpack_dec_free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%content) : (!llvm.ptr) -> ()
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    llvm.call @free(%rx) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    func.call @t_h3_settle() : () -> ()
    cf.br ^out(%res : i64)
  ^out(%v: i64):
    return %v : i64
  }

  func.func @test_h3_blocked_request() -> i64 {
    %c0 = arith.constant 0 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %dev = arith.cmpi ne, %np, %c0 : i64
    %lease = scf.if %dev -> (i1) {
      %t = arith.constant 20000000000 : i64
      %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %lease -> (i64) {
      %v = func.call @run() : () -> i64
      scf.yield %v : i64
    } else {
      %m = llvm.mlir.addressof @m_skip : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
